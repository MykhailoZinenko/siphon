"""The pooled TVLA profile must stream, and must give the concatenated answer.

`tvla_profile(scope="pooled")` used to `np.concatenate` every capture, which
is the one thing the project's memory rule forbids: the same shape of mistake
took the machine down twice at 128 captures. The moments combine exactly, so
streaming is an identity and not an approximation - this file is what says so,
the same way test_bias_align.py pins the closed-form alignment against the
dense least-squares version it replaced.
"""
from __future__ import annotations

import numpy as np

from siphon.core.poi import (_tvla_accumulate, _tvla_from_moments, _tvla_once,
                             tvla_profile)


def campaign(seed=0, captures=5, traces=40, samples=12):
    """Captures whose leak at sample 4 is graded in |v| = |w*x|."""
    rng = np.random.default_rng(seed)
    weights = [1, 2, 3, -2, 0][:captures]
    xs, rows = [], []
    for weight in weights:
        x = rng.choice([-7, -3, -1, 1, 3, 7], size=traces)
        t = rng.standard_normal((traces, samples))
        t[:, 4] += 0.5 * np.abs(weight * x)         # the planted leak
        xs.append(x)
        rows.append(t)
    return rows, xs, weights


def pooled_by_concatenation(rows, xs, weights, min_class):
    """What the old implementation computed, kept here only as the reference."""
    values = [(w * x).astype(np.int64) for x, w in zip(xs, weights)]
    return _tvla_once(np.concatenate(rows), np.concatenate(values), min_class)


def test_streaming_pooled_equals_concatenating():
    rows, xs, weights = campaign()
    reference = pooled_by_concatenation(rows, xs, weights, min_class=2)
    streamed = tvla_profile(rows, xs, weights, scope="pooled", min_class=2)
    assert np.allclose(streamed, reference, rtol=0, atol=1e-9)


def test_the_identity_holds_for_several_shapes():
    for seed, captures, traces in ((1, 2, 20), (2, 7, 15), (3, 4, 61)):
        rows, xs, weights = campaign(seed=seed, captures=captures, traces=traces)
        reference = pooled_by_concatenation(rows, xs, weights, min_class=2)
        streamed = tvla_profile(rows, xs, weights, scope="pooled", min_class=2)
        assert np.allclose(streamed, reference, rtol=0, atol=1e-9), (seed, captures)


def test_the_shift_cancels_so_its_value_does_not_matter():
    """Any shared offset must give the same t, since it cancels in both terms."""
    rows, xs, weights = campaign()
    values = [(w * x).astype(np.int64) for x, w in zip(xs, weights)]
    out = []
    for shift in (np.zeros(rows[0].shape[1]),
                  np.asarray(rows[0][0], dtype=np.float64),
                  np.full(rows[0].shape[1], 1e3)):
        counts, sums, squares = {}, {}, {}
        for capture, vals in zip(rows, values):
            _tvla_accumulate(capture, vals, shift, counts, sums, squares)
        out.append(_tvla_from_moments(counts, sums, squares,
                                      rows[0].shape[1], min_class=2))
    assert np.allclose(out[0], out[1], atol=1e-8)
    assert np.allclose(out[0], out[2], atol=1e-6)   # 1e3 costs some precision


def test_pooled_finds_the_planted_leak():
    """A sanity floor, so the identity above is not an identity between two
    equally broken computations."""
    rows, xs, weights = campaign()
    profile = tvla_profile(rows, xs, weights, scope="pooled", min_class=2)
    assert int(np.argmax(profile)) == 4


def test_per_capture_scope_is_unchanged_and_differs_from_pooled():
    """The gap between the two scopes is the flash confound, so they must not
    collapse into the same number."""
    rows, xs, weights = campaign()
    pooled = tvla_profile(rows, xs, weights, scope="pooled", min_class=2)
    per = tvla_profile(rows, xs, weights, scope="capture", min_class=2)
    assert per.shape == pooled.shape
    assert not np.allclose(per, pooled)


def test_pooled_never_calls_concatenate(monkeypatch):
    """The actual regression, stated as a tripwire rather than a size check.

    Forbid `np.concatenate` for the duration of the call: the old pooled path
    could not run without it, the streaming one must not need it. This is what
    keeps peak memory one capture wide at 128 captures instead of 7.5 GB.
    """
    import siphon.core.poi as poi

    rows, xs, weights = campaign(captures=6, traces=30)
    one_capture = max(c.nbytes for c in rows)
    real = np.concatenate

    def guarded(arrays, *args, **kwargs):
        # numpy uses concatenate internally on small arrays (np.unique does),
        # so only a join bigger than a single capture is the regression.
        joined = real(arrays, *args, **kwargs)
        assert joined.nbytes <= one_capture, (
            f"pooled TVLA built a {joined.nbytes} byte array; one capture is "
            f"{one_capture}, so the campaign was materialised together")
        return joined

    monkeypatch.setattr(poi.np, "concatenate", guarded)
    profile = tvla_profile(rows, xs, weights, scope="pooled", min_class=2)
    assert profile.shape == (rows[0].shape[1],)
    assert np.isfinite(profile).all()
