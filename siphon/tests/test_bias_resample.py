"""The attack-trace bootstrap must keep the stimulus design, not just the count.

Three times on this project a cherry-picked configuration looked like progress
and dissolved under resampling, so `--resample` is how any single answer is
judged. A bootstrap that silently drops a stimulus value changes the hypothesis
set - a value fewer is a template class fewer, so coverage gating moves - and
would make the resampled answer incomparable with the one it is checking.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from bias_attack import resample_within                            # noqa: E402

QS = np.array([-15] * 8 + [-7] * 8 + [-1] * 9 + [1] * 8 + [7] * 8 + [15] * 7)


@pytest.mark.parametrize("seed", [1, 2, 3, 7, 11])
def test_every_stimulus_value_survives_with_its_own_count(seed):
    rows = resample_within(QS, seed)
    got = QS[rows]
    for v in np.unique(QS):
        assert (got == v).sum() == (QS == v).sum()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_draws_stay_inside_their_own_value(seed):
    rows = resample_within(QS, seed)
    # a row drawn for value v must be a row that actually held v
    for v in np.unique(QS):
        block = rows[QS[rows] == v]
        assert set(block.tolist()) <= set(np.flatnonzero(QS == v).tolist())


def test_it_actually_resamples_and_is_reproducible():
    a = resample_within(QS, 5)
    assert np.array_equal(a, resample_within(QS, 5))
    assert not np.array_equal(a, resample_within(QS, 6))
    # with replacement, so some row must repeat
    assert len(set(a.tolist())) < len(a)


def test_a_single_trace_per_value_is_not_a_crash():
    qs = np.array([-3, 0, 3])
    rows = resample_within(qs, 1)
    assert sorted(qs[rows].tolist()) == [-3, 0, 3]
