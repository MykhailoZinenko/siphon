"""The closed-form alignment fit must equal the dense one it replaced.

`align` splits a per-flash level from the shared leakage curve. It used to be a
dense least-squares solve: one free parameter per accumulator value, so at the
pilot's 4714 values the design matrix is ~9700 x 4749 and `matrix_rank` plus
`lstsq` cost ~15 minutes of BLAS per point. Profiling the curve out leaves a
graph Laplacian over flashes, which is 18 x 18 and exact. `align_dense` is kept
so the equality is a test rather than an argument - the designs here are small
so it stays fast.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from bias_attack import align, align_dense            # noqa: E402


def design(n_flash, width, step, link_every=None, connected=True, seed=7):
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0, 0.01, n_flash)
    offsets[0] = 0.0
    curve, obs = {}, []
    for k in range(n_flash):
        base = k * (step if connected else width + 50)
        vals = list(range(base, base + width))
        if link_every:
            vals += list(range(0, n_flash * step + width, link_every))
        for v in vals:
            curve.setdefault(v, rng.normal(0, 0.006))
            count = int(rng.integers(20, 50))
            obs.append((k, v, curve[v] + offsets[k]
                        + rng.normal(0, 0.01 / np.sqrt(count)), count))
    return obs


@pytest.mark.parametrize("kwargs", [
    dict(n_flash=5, width=40, step=36),                        # overlapping tiles
    dict(n_flash=5, width=40, step=36, link_every=60),         # tiles + links
    dict(n_flash=8, width=30, step=28, link_every=50),         # pilot-shaped
])
def test_closed_form_matches_the_dense_solve(kwargs):
    obs = design(**kwargs)
    n = kwargs["n_flash"]
    fast, slow = align(obs, n), align_dense(obs, n)
    assert np.abs(fast[0] - slow[0]).max() < 1e-9
    assert max(abs(fast[1][v] - slow[1][v]) for v in fast[1]) < 1e-9
    assert abs(fast[2] - slow[2]) < 1e-12
    assert fast[3:] == slow[3:]                     # shared values, observations


def test_both_refuse_flashes_that_share_no_value():
    """The pilot's nine survivors shared NOT ONE accumulator value, `lstsq`
    returned its minimum-norm answer, and the residual came out at 2e-5 because
    the model had fitted itself. A silent wrong answer in the one step the whole
    campaign design rests on."""
    obs = design(n_flash=4, width=20, step=0, connected=False)
    for fn in (align, align_dense):
        with pytest.raises(SystemExit, match="UNDERDETERMINED"):
            fn(obs, 4)


def test_a_weak_chain_is_accepted():
    """Connected through one shared value per neighbouring pair. Its Fiedler
    value is far below any fixed tolerance, so an eigenvalue threshold would
    call this underdetermined; counting components does not."""
    rng = np.random.default_rng(3)
    obs = [(k, v, float(rng.normal()), 30)
           for k in range(5) for v in range(k * 50, k * 50 + 50)]
    obs += [(k + 1, k * 50 + 25, float(rng.normal()), 1) for k in range(4)]
    d, _, _, _, _ = align(obs, 5)
    assert d[0] == 0.0 and np.isfinite(d).all()


def test_the_gauge_is_the_first_flash():
    obs = design(n_flash=4, width=30, step=26)
    d, _, _, _, _ = align(obs, 4)
    assert d[0] == 0.0
