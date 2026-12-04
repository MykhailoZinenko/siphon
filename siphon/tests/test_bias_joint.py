"""The shared-offset profile likelihood, on synthetic data with known answers.

`bias_joint.profile_bias` is what turned the swept-bias pilot's blind answer
from `+0` into the victim's exact bias, so its two load-bearing properties are
pinned here rather than argued:

  * a level offset shared by every probed index is identifiable, because the
    indices disagree about everything except it;
  * the same fit with a free level PER index is not, which is why the offset is
    shared and not per index.

Synthetic throughout: a planted leakage curve, planted weights, a planted bias
and a planted offset. No capture data, so this runs anywhere.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from bias_joint import profile_bias                               # noqa: E402

QS = np.array([-15, -7, -3, -1, 1, 3, 7, 15], dtype=np.int64)
POINTS = 4


def planted(seed=0, n_idx=12, b_true=-82631, offset=None, noise=0.0,
            per_index_offset=False):
    """A curve, a bias, weights, an offset - then the group means they imply."""
    rng = np.random.default_rng(seed)
    lo, hi = b_true - 4000, b_true + 4000
    # A leakage curve with real structure: Hamming weight of the accumulator is
    # what the target actually leaks, and it is why the curve is non-monotone.
    acc = np.arange(lo, hi + 1)
    hw = np.array([bin(int(v) & 0xFFFFFFFF).count("1") for v in acc],
                  dtype=np.float64)
    T = (hw[:, None] - hw.mean()) * rng.uniform(0.002, 0.006, POINTS)
    T += rng.normal(0, 0.0005, (len(acc), POINTS))      # per-class idiosyncrasy
    have = np.ones(len(acc), dtype=bool)

    weights = rng.choice([w for w in range(-40, 41) if w != 0], n_idx)
    if offset is None:
        offset = rng.normal(0, 0.01, POINTS)
    M = np.zeros((n_idx, len(QS), POINTS))
    for i, w in enumerate(weights):
        o = rng.normal(0, 0.01, POINTS) if per_index_offset else offset
        M[i] = T[w * QS + b_true - lo] + o
        if noise:
            M[i] += rng.normal(0, noise, (len(QS), POINTS))
    return T, have, lo, M, weights, b_true


def run(T, have, lo, M, b_true, span=200, wmax=40):
    counts = np.full(len(QS), 30.0)
    bgrid = np.arange(b_true - span, b_true + span + 1, dtype=np.int64)
    wrange = np.array([w for w in range(-wmax, wmax + 1) if w != 0],
                      dtype=np.int64)
    inv = np.eye(POINTS) / (0.002 ** 2)
    total, best = profile_bias(M, counts, QS, T, have, lo, bgrid, wrange, inv)
    k = int(np.argmax(total))
    return int(bgrid[k]), best[k], total, bgrid


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_a_shared_offset_leaves_the_bias_identifiable(seed):
    T, have, lo, M, weights, b = planted(seed=seed, noise=0.0005)
    got, got_w, _total, _grid = run(T, have, lo, M, b)
    assert got == b
    assert (got_w == weights).sum() >= len(weights) - 1


def test_the_offset_can_be_large_without_moving_the_answer():
    # ten times the mismatch measured on the board, so the test bites
    T, have, lo, M, weights, b = planted(seed=7, offset=np.full(POINTS, 0.1),
                                         noise=0.0005)
    got, got_w, _t, _g = run(T, have, lo, M, b)
    assert got == b
    assert (got_w == weights).all()


def test_a_free_offset_PER_index_is_not_identifiable():
    """Why the offset is shared: per index it absorbs the weight instead."""
    T, have, lo, M, weights, b = planted(seed=3, noise=0.0005,
                                         per_index_offset=True)
    got, got_w, _t, _g = run(T, have, lo, M, b)
    # the planted per-index levels are NOT in the model, so the fit is misspecified
    assert got != b or (got_w == weights).sum() < len(weights) - 1


def test_the_peak_collapses_when_the_truth_is_off_the_grid():
    """The control that spread7's accumulator-offset fit failed."""
    T, have, lo, M, _w, b = planted(seed=2, noise=0.0005)
    _got, _gw, total, grid = run(T, have, lo, M, b)
    sd = float(np.std(total[np.isfinite(total)]))
    order = np.argsort(total)[::-1]
    with_truth = (total[order[0]] - total[order[1]]) / sd

    blanked = total.copy()
    blanked[np.abs(grid - b) <= 20] = -np.inf
    fin = np.isfinite(blanked)
    o2 = np.argsort(np.where(fin, blanked, -np.inf))[::-1]
    without = (blanked[o2[0]] - blanked[o2[1]]) / float(np.std(blanked[fin]))
    assert with_truth > 3 * without


def test_w_zero_is_never_offered():
    """A hypothesis flat in the stimulus is untestable once the level is free."""
    T, have, lo, M, _w, b = planted(seed=1, noise=0.0005)
    _got, got_w, _t, _g = run(T, have, lo, M, b)
    assert 0 not in set(got_w.tolist())
