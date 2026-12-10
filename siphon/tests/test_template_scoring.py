"""The scoring rules that two of this project's wrong answers came from.

`TemplateAttack.score` had no test at all, which is how the common-support
fallback below survived: it reversed the November fix while looking like a
harmless guard. Everything here is synthetic, so no captured traces are
needed and the properties are checked rather than the numbers.
"""
from __future__ import annotations

import numpy as np
import pytest

from siphon.core.methods import methods
from siphon.core.methods.templates import TemplateAttack
from siphon.core.templates import Template


def product(secret, xs, rest=0):
    return np.asarray(xs, dtype=np.int64) * int(secret) + int(rest)


def model_for(values, points=2, spread=1.0):
    """One template per value, mean proportional to the value it stands for."""
    eye = np.eye(points)
    return {
        int(v): Template(mean=np.full(points, spread * float(v)),
                         covariance=eye, inverse=eye, log_det=0.0)
        for v in sorted({int(v) for v in values})
    }


def traces_for(model, xs, secret, points=2, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = [model[int(v)].mean + noise * rng.standard_normal(points)
            for v in product(secret, xs)]
    return np.asarray(rows)


def test_the_truth_wins_when_every_hypothesis_is_fully_covered():
    """A sanity floor: without this, the refusal tests below prove nothing."""
    xs = np.array([-7, -3, -1, 1, 3, 7] * 6)
    hypotheses = list(range(-8, 9))
    values = [product(h, xs) for h in hypotheses]
    model = model_for(np.concatenate(values))
    method = TemplateAttack(rest_mode="product", points=2)

    got = method.score(model, traces_for(model, xs, 5), xs, hypotheses,
                       product, pois=[0, 1])

    assert got.secret == 5
    assert got.considered == len(hypotheses)
    assert got.traces_used == len(xs)


def test_every_hypothesis_is_scored_on_the_same_traces():
    """Trap 2: a candidate judged on more, easier traces is not comparable.

    `w = 0` needs one template and would be averaged over every trace, while
    a large weight needs the sparse outer classes. The support must be the
    intersection, so the reported count cannot exceed what the thinnest
    surviving candidate can use.
    """
    xs = np.array([-7, -3, -1, 1, 3, 7] * 6)
    hypotheses = [0, 1, 2]
    full = model_for(np.concatenate([product(h, xs) for h in hypotheses]))
    traces = traces_for(full, xs, 1)             # traces exist for every class
    model = dict(full)
    del model[14]        # a class only w = 2 needs, so w = 2 loses those rows
    method = TemplateAttack(rest_mode="product", points=2)

    got = method.score(model, traces, xs, hypotheses, product, pois=[0, 1],
                       min_coverage=0.5)

    # w = 0 could have used all 36 rows and w = 1 all 36; w = 2 cannot, so the
    # common support is the smaller set and that is what must be reported.
    shared = int(np.sum([int(v) in model for v in product(2, xs)]))
    assert got.traces_used == shared < len(xs)


def test_empty_common_support_is_refused_not_widened():
    """The regression this file exists for.

    Each hypothesis clears the coverage gate on its own but they are missing
    DIFFERENT stimulus values, so no trace serves all of them. Resetting the
    support to all-True here would score each candidate on its own subset and
    then report the full trace count, which is exactly the defect the
    docstring claims to have fixed.
    """
    xs = np.array([1, 2, 3, 4])
    hypotheses = [1, 2]
    # w=1 needs {1,2,3,4}; w=2 needs {2,4,6,8}. Give each three of its four,
    # dropping values so that no single x is covered for both.
    model = model_for([1, 2, 3, 4, 6, 8])
    for missing in (1, 3, 4, 6):
        model.pop(missing, None)
    method = TemplateAttack(rest_mode="product", points=2)

    with pytest.raises(RuntimeError, match="no attack trace is usable by all"):
        method.score(model, traces_for(model_for([1, 2, 3, 4, 6, 8]), xs, 1),
                     xs, hypotheses, product, pois=[0, 1], min_coverage=0.25)


def test_no_usable_hypothesis_is_refused():
    xs = np.array([1, 2, 3, 4])
    method = TemplateAttack(rest_mode="product", points=2)
    with pytest.raises(RuntimeError, match="template coverage"):
        method.score({}, np.zeros((4, 2)), xs, [1, 2], product, pois=[0, 1])


def test_a_rank_is_always_a_rank_out_of_considered():
    """Trap 1: gated candidates must not be counted in the denominator."""
    xs = np.array([-3, -1, 1, 3] * 8)
    hypotheses = list(range(-8, 9))
    model = model_for(product(1, xs))          # only w = +-1 is fully covered
    method = TemplateAttack(rest_mode="product", points=2)

    got = method.score(model, traces_for(model, xs, 1), xs, hypotheses,
                       product, pois=[0, 1])

    assert got.offered == len(hypotheses)
    assert got.considered < got.offered
    assert set(s for s, _ in got.ranking) <= set(hypotheses)


def test_margin_is_zero_when_only_one_secret_survives():
    """Not a tie: there was no competitor. `considered` is what says which."""
    xs = np.array([-3, -1, 1, 3] * 8)
    model = model_for(product(1, xs))
    method = TemplateAttack(rest_mode="product", points=2)

    got = method.score(model, traces_for(model, xs, 1), xs, [1], product,
                       pois=[0, 1])

    assert got.considered == 1
    assert got.margin == 0.0


def test_both_registered_variants_differ_only_in_how_rest_is_treated():
    product_m = methods.get("templates-product")
    sum_m = methods.get("templates-sum")
    assert product_m.rest_mode == "product"
    assert sum_m.rest_mode == "sum"
