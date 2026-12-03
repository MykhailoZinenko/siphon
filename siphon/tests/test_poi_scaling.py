"""What broke when the campaign grew from 8 captures to 128 (signed 8-bit weights).

Two separate failures, both pinned here because both cost real time:

1. Memory. `leak_profile` pooled every capture with np.concatenate and then took
   two boolean-mask copies of the result, once per neuron. At 128 x 500 x 10000
   float32 that is ~8 GB of anonymous memory and the machine went to swap. The
   streaming version must give the SAME profile as the pooled formula.

2. Where the points land. The crop has to be wide enough to hold the whole
   inference, but the activation reads after layer 1 leak harder than the
   accumulates, so an unrestricted search puts a layer-1 neuron's point in
   layer 2 and shifts the rest. `poi_range` has to confine the search.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np

from siphon.config import Config
from siphon.core.poi import assign_pois, leak_profile


def pooled_leak_profile(traces_by_capture, inputs_by_capture, flashed_weights):
    # The original implementation, kept only as the reference the fast one must match.
    values = np.concatenate([(w * x).astype(np.int64)
                             for x, w in zip(inputs_by_capture, flashed_weights)])
    traces = np.concatenate(traces_by_capture)
    between = np.zeros(traces.shape[1])
    within = np.zeros(traces.shape[1])
    for sign in (1, -1):
        mask = np.sign(values) == sign
        block, mags = traces[mask], np.abs(values[mask])
        present, counts = np.unique(mags, return_counts=True)
        usable = present[counts >= 2]
        if len(usable) < 3:
            continue
        groups = [block[mags == m] for m in usable]
        between += np.stack([g.mean(axis=0) for g in groups]).var(axis=0)
        within += np.stack([g.var(axis=0) for g in groups]).mean(axis=0)
    return between / np.maximum(within, 1e-12)


def synthetic_campaign(weights, traces_per_capture=40, samples=200, leak=(50, 120),
                       seed=0):
    # One leak point per neuron, amplitude in |v|, plus a per-capture offset
    # everywhere else (the weight loads of the other columns).
    rng = np.random.default_rng(seed)
    traces, inputs = [], []
    for k, row in enumerate(weights):
        x = rng.integers(-120, 121, traces_per_capture).astype(float)
        t = rng.normal(0, 0.05, (traces_per_capture, samples)) + 0.3 * k
        for neuron, w in enumerate(row):
            t[:, leak[neuron]] += 0.001 * np.abs(w * x)
        traces.append(t.astype(np.float32))
        inputs.append(x)
    return traces, inputs


def test_streaming_profile_matches_the_pooled_formula():
    # Same number per sample, so every result measured with the old code stands.
    weights = [[w, -w] for w in range(0, 32, 2)]
    traces, inputs = synthetic_campaign(weights)
    for neuron in (0, 1):
        flashed = [row[neuron] for row in weights]
        fast = leak_profile(traces, inputs, flashed)
        slow = pooled_leak_profile(traces, inputs, flashed)
        assert fast.argmax() == slow.argmax()
        assert np.abs(fast - slow).max() / slow.max() < 1e-5


def test_streaming_profile_never_copies_the_campaign():
    # The guard against the regression: a mapped campaign must stay mapped, so
    # the function may not index it in a way that materialises every capture.
    weights = [[w, -w] for w in range(0, 32, 2)]
    traces, inputs = synthetic_campaign(weights)

    class Tripwire:
        # Looks like an array to the two accesses leak_profile is allowed to make.
        def __init__(self, array):
            self._array = array
            self.shape = array.shape

        def __getitem__(self, key):
            if isinstance(key, slice) and key == slice(None):
                raise AssertionError("whole-capture copy taken")
            return self._array[key]

    wrapped = [Tripwire(t) for t in traces]
    fast = leak_profile(wrapped, inputs, [row[0] for row in weights])
    assert fast.argmax() == leak_profile(traces, inputs, [row[0] for row in weights]).argmax()


def test_poi_range_keeps_the_search_off_a_harder_later_leak():
    # Neuron 1's own accumulate is at 120, but a shared post-layer point at 170
    # leaks ten times harder - exactly the activation reads of the real target.
    weights = [[w, -w] for w in range(0, 32, 2)]
    traces, inputs = synthetic_campaign(weights)
    for k, row in enumerate(weights):
        traces[k][:, 170] += 0.01 * np.abs(row[1] * inputs[k])

    profiles = {n: leak_profile(traces, inputs, [row[n] for row in weights])
                for n in (0, 1)}
    assert profiles[1].argmax() == 170                 # the trap, unrestricted

    confined = {n: p.copy() for n, p in profiles.items()}
    for p in confined.values():
        p[150:] = -np.inf                              # what poi_range does
    assert assign_pois(confined, separation=20) == [50, 120]


def test_poi_range_is_read_from_the_config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: t\ncolumn: 0\nneurons: 6\n"
                   "profiling: data\nattack: data\nfirmware_config: f.h\n"
                   "window: [0, 10000]\npoi_range: [3800, 7700]\n")
    loaded = Config.load(cfg)
    assert loaded.poi_range == (3800, 7700)
    assert replace(loaded, poi_range=None).poi_range is None
