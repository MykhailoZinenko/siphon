"""`coverage_required` existed but nothing used it, so its claim was untested.

Its docstring said a campaign "must produce all of them" and named the two
expensive campaign bugs as violations. That reads like a safeguard, and there
was none: the method was never called anywhere in the package. Rather than
delete it, this file makes the claim checkable, and pins the two bugs it
names as properties of the method's output.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from siphon.capture_plan import profile_plan
from siphon.core.methods import methods
from siphon.targets import targets
from siphon.targets.husky_mnist import HOT_SPOT

# The campaign's stimulus is the target's own probe set, not a value this test
# invents: 14 magnitude-graded values (notes/26), which is what makes the
# lattice figures below the real ones rather than an illustration.
STIMULUS = sorted(HOT_SPOT)


def product(secret, xs, rest=0):
    return np.asarray(xs, dtype=np.int64) * int(secret) + int(rest)


@pytest.fixture
def method():
    return methods.get("templates-product")


def test_a_zero_weight_needs_the_zero_class(method):
    """The bug: without a template for v = 0 a zero weight scores -inf.

    16 of the MNIST neuron's 784 weights are zero, so this is not a corner.
    """
    needed = method.coverage_required(product, [0], STIMULUS)
    assert needed == {0}
    assert 0 in method.coverage_required(product, range(-128, 128), STIMULUS)


def test_the_required_set_is_the_whole_product_lattice(method):
    """What an int8 campaign has to cover, and how sparse it is.

    This is the measured reason the product lattice cannot deliver a bias
    grid: 1507 distinct values spread over a 32513-wide range, 4.6% dense.
    """
    needed = method.coverage_required(product, range(-128, 128), STIMULUS)
    assert len(needed) == 1507
    span = max(needed) - min(needed) + 1
    assert span == 32513
    assert 0.045 < len(needed) / span < 0.047


def test_an_offset_moves_the_required_keys_off_the_lattice(method):
    """The second bug: a profiling bias that is not the victim's.

    Templates keyed on the exact product sit on a sparse lattice, so a
    non-zero rest asks for keys the campaign never produced. Computed here
    from the flashed set alone, with no traces, which is how the same result
    was established for the spread campaign.
    """
    at_zero = method.coverage_required(product, range(-128, 128), STIMULUS)
    for offset in (1, 50, 200):
        shifted = {v + offset for v in at_zero}
        kept = len(shifted & at_zero) / len(shifted)
        assert kept < 0.6, (offset, kept)
    # and a hypothesis is only scorable if EVERY key it needs is present
    scorable = sum(
        1 for w in range(-128, 128)
        if set(product(w, STIMULUS, 200)) <= at_zero)
    assert scorable <= 5


def test_a_campaign_covers_only_the_weights_it_flashed(method):
    """The contract, stated as the limit it really is.

    One capture per flashed weight value, same stimulus throughout, so the
    classes a campaign produces are exactly the products of the two sets. A
    candidate wider than the flashed set is therefore NOT covered - which is
    why the int8 campaign needs 128 flashes rather than 8, and why the
    one-flash spread campaign had to move the probe instead of the flash.
    """
    flashed = list(range(0, 8))
    produced = {int(w * q) for w in flashed for q in STIMULUS}
    assert method.coverage_required(product, flashed, STIMULUS) <= produced

    wider = method.coverage_required(product, range(-128, 128), STIMULUS)
    assert not wider <= produced
    scorable = sum(1 for w in range(-128, 128)
                   if set(product(w, STIMULUS)) <= produced)
    assert scorable < 20          # 8 flashes buy nothing like 256 candidates


def test_the_plan_refuses_a_flashed_set_without_zero():
    """Enforced for real here, unlike `coverage_required`, which only reports."""
    target = targets.get("husky_mnist")
    unit = target.units()[0]
    with pytest.raises(ValueError, match="must contain 0"):
        profile_plan(target, unit, [1, 2, 3], traces=10,
                     root=Path("/nonexistent"), resume=False)
