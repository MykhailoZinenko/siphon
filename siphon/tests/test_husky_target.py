"""The Husky MNIST target: parameter patching, probes, and leak regions.

Hardware time is expensive and a broken patcher burns a whole campaign - that
has happened once in this project already - so the patcher is exercised against
the real data.h here, including that it restores the file byte for byte.
"""
from pathlib import Path

import numpy as np
import pytest

from siphon.core.spec import Unit
from siphon.devices import devices
from siphon.targets import cheader, targets
from siphon.targets.husky_mnist import (FIXED_INPUT, HEADER, INPUTS,
                                        PRISTINE, WEIGHTS)


@pytest.fixture
def target():
    return targets.get("husky_mnist")


def test_registries_list_what_exists(target):
    assert "husky" in devices and "cwlite" in devices
    assert "husky_mnist" in targets
    with pytest.raises(ValueError, match="unknown target"):
        targets.get("no_such_target")


def test_truth_matches_the_firmware_reference(target):
    """Her data.h carries a reference accumulator; the parse must reproduce it.

    Reads the pristine copy, so this holds even while a campaign has the live
    header patched - which is exactly when it used to break.
    """
    truth = target.truth()
    w, x = truth["weights"], truth["fixed_input"]
    assert len(w) == len(x) == INPUTS
    acc = sum(a * b for a, b in zip(w, x)) + truth["corrected_bias"]
    assert acc == cheader.read_define(PRISTINE, "HUSKY_FC1_REFERENCE_ACC_INT32")


def test_the_target_has_zero_weights_so_coverage_matters(target):
    # Templates are indexed by the value at the leak point, so a campaign that
    # never flashes 0 leaves a zero weight scoring -inf and unrecoverable.
    assert 0 in target.truth()["weights"]


@pytest.mark.touches_real_header
def test_patcher_writes_then_restores_byte_for_byte(target):
    before = HEADER.read_bytes()
    original = cheader.read_array(HEADER, WEIGHTS)
    if cheader.patch_in_progress(HEADER):
        pytest.skip("a capture is patching the header right now")
    with target.flashed({"weights": {5: -100, 783: 42}}):
        patched = cheader.read_array(HEADER, WEIGHTS)
        assert (patched[5], patched[783]) == (-100, 42)
        untouched = [i for i in range(INPUTS) if i not in (5, 783)]
        assert [patched[i] for i in untouched] == [original[i] for i in untouched]
        # the other array must not move either: it is the victim's own image
        assert cheader.read_array(HEADER, FIXED_INPUT) == \
            cheader.read_array(PRISTINE, FIXED_INPUT)
    assert HEADER.read_bytes() == before


@pytest.mark.touches_real_header
def test_patcher_restores_even_when_the_body_raises(target):
    before = HEADER.read_bytes()
    with pytest.raises(RuntimeError, match="boom"):
        with target.flashed({"weights": {0: 1}}):
            raise RuntimeError("boom")
    assert HEADER.read_bytes() == before


def test_patcher_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        cheader.read_array(HEADER, "no_such_array")
    with pytest.raises(KeyError):
        cheader.read_define(HEADER, "NO_SUCH_DEFINE")


def test_write_array_round_trips_every_value(tmp_path: Path):
    header = tmp_path / "d.h"
    header.write_text("static const int8_t a[4] = {\n    1, 2, 3, 4,\n};\n"
                      "#define K 7\n")
    cheader.write_array(header, "a", [-128, 0, 127, -1])
    assert cheader.read_array(header, "a") == [-128, 0, 127, -1]
    cheader.write_define(header, "K", -82631)
    assert cheader.read_define(header, "K") == -82631


def test_probes_vary_only_the_targeted_index(target):
    rng = np.random.default_rng(0)
    unit = Unit(id=(732,), label="w[732]", hypotheses=target.hypotheses)
    probes, stimuli = target.probes(unit, 16, rng)
    assert len(probes) == len(stimuli) == 16
    for probe, x in zip(probes, stimuli.x):
        assert probe.scmd == (x & 0xFF)                       # signed q, bit pattern
        assert probe.payload == bytes((732 & 0xFF, 732 >> 8))  # little-endian index
        assert -128 <= x <= 127


def test_regions_start_at_the_unit_s_own_iteration(target):
    """Before iteration i the varied input is not in the accumulator yet.

    Pinned against the measured timing, because the first version of this test
    asserted index 0 starts at sample 0 and the period is trigger/784 = 36.6.
    Both are wrong: the trigger wraps the post-loop work too, so that period
    spread 220 samples of bias and requantisation across the loop and put the
    search 219 samples late at index 783.
    """
    units = target.units()
    assert target.regions(units[0]).span[0] == 248        # iteration 0, measured
    assert target.regions(units[0]).period == 36          # from the spike spacing
    early, late = target.regions(units[100]), target.regions(units[700])
    assert early.span[0] < late.span[0]
    assert late.span[0] == 248 + 700 * 36
    assert late.span[0] - early.span[0] == 600 * 36       # linear in the index


def test_value_is_the_affine_relation(target):
    x = np.array([-128, -1, 0, 1, 127])
    assert np.array_equal(target.value(-17, x), -17 * x)
    assert np.array_equal(target.value(-17, x, rest=1000), -17 * x + 1000)


# ------------------------------------------- pristine truth and the lock ---

@pytest.mark.touches_real_header
def test_pristine_truth_survives_a_patched_header(target):
    """The failure this prevents: scoring an attack set against a campaign's flash.

    An analysis run beside a live campaign once reported 1/6 everywhere because
    ground truth came from a patched header. Pristine truth cannot move.
    """
    before = target.truth()["weights"]
    with target.flashed({"weights": {0: 99}}):
        assert cheader.read_array(HEADER, WEIGHTS)[0] == 99      # live is patched
        assert target.truth()["weights"] == before               # pristine is not
        assert target.truth()["weights"][0] != 99


@pytest.mark.touches_real_header
def test_live_truth_refuses_while_a_patch_is_in_progress(target):
    with target.flashed({"weights": {0: 99}}):
        with pytest.raises(RuntimeError, match="being patched right now"):
            target.truth(live=True)


@pytest.mark.touches_real_header
def test_the_lock_is_advertised_and_then_cleared(target):
    assert cheader.patch_in_progress(HEADER) is None
    with target.flashed({"weights": {0: 1}}):
        assert "flashing" in (cheader.patch_in_progress(HEADER) or "")
    assert cheader.patch_in_progress(HEADER) is None
    assert not cheader.lock_path(HEADER).exists()


@pytest.mark.touches_real_header
def test_a_stale_lock_from_a_dead_process_is_ignored(target):
    lock = cheader.lock_path(HEADER)
    lock.write_text("999999\nsome dead campaign\n")       # pid that cannot exist
    try:
        assert cheader.patch_in_progress(HEADER) is None
    finally:
        lock.unlink(missing_ok=True)


@pytest.mark.touches_real_header
def test_firmware_digest_distinguishes_live_from_pristine(target):
    with target.flashed({"weights": {0: 77}}):
        assert target.firmware_digest(live=True) != target.firmware_digest(live=False)


def test_expected_digest_audits_a_flash_without_touching_the_header(target):
    """What a campaign's data.h SHOULD hash to, computed on a scratch copy.

    This is what makes a finished campaign auditable: a capture whose stamped
    digest disagrees was built from a header something else had modified
    mid-flight, which is a real hazard when the test suite also patches it.
    """
    before = HEADER.read_bytes()
    a = target.expected_digest({"weights": {0: 7}})
    b = target.expected_digest({"weights": {0: 8}})
    same = target.expected_digest({"weights": {0: 7}})
    assert a == same and a != b                      # deterministic, value-sensitive
    assert a != target.firmware_digest(live=False)   # differs from pristine
    assert target.expected_digest({}) == target.firmware_digest(live=False)
    assert HEADER.read_bytes() == before             # audit must not touch the header


# --- the post-loop constants are part of the threat model --------------------

def test_expected_digest_covers_the_bias_and_requantisation():
    """A campaign that patches the bias must hash differently from one that does not.

    The points carrying the accumulator's magnitude are inside the
    requantisation, so a campaign leaving these at the victim's values is
    assuming three numbers it should not have. The audit has to be able to tell
    the two campaigns apart, or a clone campaign cannot be distinguished from a
    matched one after the fact.
    """
    from siphon.targets.husky_mnist import HuskyMNIST

    target = HuskyMNIST()
    plain = target.expected_digest({"weights": {0: 5}})
    shifted = target.expected_digest({"weights": {0: 5}, "bias": -80000})
    rescaled = target.expected_digest({"weights": {0: 5},
                                       "requant_q31": 1800000000})
    assert plain != shifted
    assert plain != rescaled
    assert shifted != rescaled
    # and it is deterministic
    assert shifted == target.expected_digest({"weights": {0: 5}, "bias": -80000})
