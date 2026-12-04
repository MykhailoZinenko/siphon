"""The campaign's contract: coverage, grouping flashes, and never overwriting data.

The zero rule is not a style preference. Templates are labelled by the value at
the leak point; a zero weight holds that value constant, so if the campaign never
produced it the w=0 hypothesis scores -inf and cannot be recovered however good
the traces are. This target has 16 genuine zero weights.
"""
from pathlib import Path

import numpy as np
import pytest

from siphon import capture_plan
from siphon.core import dataset
from siphon.core.provenance import Stamp
from siphon.core.spec import Unit


@pytest.fixture
def unit():
    return Unit(id=(0,), label="w[0]", hypotheses=tuple(range(-128, 128)))


def test_profile_plan_refuses_a_set_without_zero(unit, tmp_path):
    with pytest.raises(ValueError, match="must contain 0"):
        capture_plan.profile_plan(None, unit, [1, 2, 3], 10, tmp_path)


def test_profile_plan_flashes_one_value_per_capture(unit, tmp_path):
    plan = capture_plan.profile_plan(None, unit, [0, 1, 7], 10, tmp_path)
    assert [c.flash["weights"][0] for c in plan] == [0, 1, 7]
    assert all(c.stage == "profile" for c in plan)
    assert len({c.out for c in plan}) == 3           # distinct directories


def test_attack_plan_flashes_nothing(tmp_path):
    units = [Unit(id=(i,), label=f"w[{i}]") for i in (0, 61)]
    plan = capture_plan.attack_plan(None, units, 100, tmp_path)
    assert all(c.flash == {} for c in plan)
    assert {c.out.name for c in plan} == {"attack_i0", "attack_i61"}


def test_captures_needing_the_same_flash_share_a_key(tmp_path):
    units = [Unit(id=(i,), label=f"w[{i}]") for i in (0, 1, 2)]
    plan = capture_plan.attack_plan(None, units, 10, tmp_path)
    assert len({c.firmware_key for c in plan}) == 1   # one flash serves all three


def test_run_refuses_to_overwrite_existing_traces(unit, tmp_path):
    plan = capture_plan.profile_plan(None, unit, [0], 10, tmp_path)
    plan[0].out.mkdir(parents=True)
    np.save(plan[0].out / "traces.npy", np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="already holds traces"):
        capture_plan.run(plan, None, None, "s", None)


class _Reporter:
    def __init__(self):
        self.lines = []

    def detail(self, text):
        self.lines.append(text)


def test_resume_skips_a_capture_whose_stamp_matches(unit, tmp_path):
    """An interrupted campaign must not have to recapture what it already has."""
    plan = capture_plan.profile_plan(None, unit, [0, 1], 4, tmp_path)
    _write_capture(plan[0].out, flashed=0)
    reporter = _Reporter()
    # the remaining capture would need a device; stop before that by emptying it
    capture_plan.run([plan[0]], None, None, "s", reporter, resume=True)
    assert any("already on disk" in line for line in reporter.lines)
    assert any("nothing left" in line for line in reporter.lines)


def test_resume_refuses_a_capture_flashed_with_another_value(unit, tmp_path):
    """Skipping is only safe if the data really is what the plan would flash."""
    plan = capture_plan.profile_plan(None, unit, [0, 7], 4, tmp_path)
    _write_capture(plan[1].out, flashed=3)        # directory w7 holds w=3
    with pytest.raises(RuntimeError, match="not"):
        capture_plan.run(plan, None, None, "s", _Reporter(), resume=True)


def test_resume_refuses_unstamped_traces(unit, tmp_path):
    plan = capture_plan.profile_plan(None, unit, [0], 4, tmp_path)
    plan[0].out.mkdir(parents=True)
    np.save(plan[0].out / "traces.npy", np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="no stamp"):
        capture_plan.run(plan, None, None, "s", _Reporter(), resume=True)


def test_resume_allows_a_set_without_zero_when_zero_is_on_disk(unit, tmp_path):
    """The zero rule is about the finished campaign, not about one invocation."""
    _write_capture(tmp_path / "profile_i0" / "w0", flashed=0)
    plan = capture_plan.profile_plan(None, unit, [25, 26], 4, tmp_path, resume=True)
    assert [c.flash["weights"][0] for c in plan] == [25, 26]


def test_resume_still_needs_zero_somewhere(unit, tmp_path):
    with pytest.raises(ValueError, match="must contain 0"):
        capture_plan.profile_plan(None, unit, [25, 26], 4, tmp_path, resume=True)


# ------------------------------------------------------------------ spread ---

def test_spread_weights_cover_the_whole_range():
    """Coverage is the point: every hypothesis needs its products produced."""
    weights = capture_plan.spread_weights(784, seed=0)
    assert len(weights) == 784
    assert set(weights.values()) == set(range(-128, 128))


def test_spread_weights_are_not_ordered_by_index():
    """Values in index order would tie each weight to the iteration loading it."""
    weights = capture_plan.spread_weights(784, seed=0)
    ordered = [weights[i] for i in range(784)]
    assert ordered != sorted(ordered)


def test_spread_probes_cover_every_value_at_two_positions():
    """Two indices per value: coverage, plus the position becomes measurable."""
    weights = capture_plan.spread_weights(784, seed=0)
    probed = capture_plan.spread_probes(weights, per_value=2, seed=0)
    assert len(probed) == 512
    seen: dict[int, int] = {}
    for index in probed:
        seen[weights[index]] = seen.get(weights[index], 0) + 1
    assert set(seen) == set(range(-128, 128))
    assert set(seen.values()) == {2}


def test_a_span_keeps_every_probed_index_in_the_first_half():
    """A point after iteration `span` is then legal for every probed index."""
    weights = capture_plan.spread_weights(784, seed=0, span=512)
    probed = capture_plan.spread_probes(weights, per_value=2, seed=0, span=512)
    assert len(probed) == 512 and max(probed) < 512
    assert {weights[i] for i in probed} == set(range(-128, 128))
    assert len(weights) == 784                     # the rest are filler, not gaps


def test_spread_plan_needs_one_flash_for_every_probed_index():
    units = [Unit(id=(i,), label=f"w[{i}]") for i in (0, 5, 783)]
    weights = capture_plan.spread_weights(784, seed=0)
    plan = capture_plan.spread_plan(None, units, 10, Path("/tmp/x"), weights, "c")
    assert len({c.firmware_key for c in plan}) == 1       # one flash, three probes
    assert [c.out.name for c in plan] == ["i0", "i5", "i783"]
    assert all(c.stage == "profile" for c in plan)


def test_spread_plan_refuses_a_probe_it_has_no_weight_for():
    units = [Unit(id=(900,), label="w[900]")]
    with pytest.raises(ValueError, match="no flashed weight"):
        capture_plan.spread_plan(None, units, 10, Path("/tmp/x"),
                                 capture_plan.spread_weights(784), "c")


def test_spread_captures_label_by_the_probed_index(tmp_path):
    root = tmp_path / "spread_c"
    _write_spread(root / "i0", probed=0, weights={0: -17, 1: 42})
    _write_spread(root / "i1", probed=1, weights={0: -17, 1: 42})
    found = dataset.spread_captures(tmp_path, "c")
    assert [(i, v) for i, v, _ in found] == [(0, -17), (1, 42)]


def _write_spread(folder, probed, weights, traces=4, samples=8):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "traces.npy",
            np.zeros((traces, samples), dtype=np.float32))
    (folder / "inputs.txt").write_text("".join(f"{i - 2}\n" for i in range(traces)))
    Stamp(setup="t", device="husky", target="husky_mnist", stage="profile",
          firmware="f", samples=samples, traces=traces,
          extra={"unit": [probed],
                 "flash": {"weights": {str(k): v for k, v in weights.items()}}},
          ).write(folder)


# ----------------------------------------------------------------- loading ---

def _write_capture(folder, flashed, traces=4, samples=8, index=0):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "traces.npy",
            np.arange(traces * samples, dtype=np.float32).reshape(traces, samples))
    (folder / "inputs.txt").write_text("".join(f"{i - 2}\n" for i in range(traces)))
    Stamp(setup="t", device="husky", target="husky_mnist", stage="profile",
          firmware="f", samples=samples, traces=traces,
          extra={"flash": {"weights": {str(index): flashed}}}).write(folder)


def test_load_capture_returns_traces_and_inputs(tmp_path):
    _write_capture(tmp_path / "c", flashed=3)
    traces, xs = dataset.load_capture(tmp_path / "c")
    assert traces.shape == (4, 8) and list(xs) == [-2, -1, 0, 1]


def test_load_capture_crops_and_limits(tmp_path):
    _write_capture(tmp_path / "c", flashed=3)
    traces, xs = dataset.load_capture(tmp_path / "c", count=2, window=(2, 5))
    assert traces.shape == (2, 3) and len(xs) == 2


def test_profile_reads_the_flashed_value_from_the_stamp_not_the_name(tmp_path):
    """A renamed or copied directory must not silently relabel a template class."""
    root = tmp_path / "profile_i0"
    _write_capture(root / "w99", flashed=7)       # name says 99, stamp says 7
    values, _, _ = dataset.load_profile(tmp_path, 0)
    assert values == [7]


def test_profile_rejects_an_unstamped_capture(tmp_path):
    root = tmp_path / "profile_i0"
    (root / "w1").mkdir(parents=True)
    np.save(root / "w1" / "traces.npy", np.zeros((2, 4), dtype=np.float32))
    (root / "w1" / "inputs.txt").write_text("0\n1\n")
    with pytest.raises(ValueError, match="no stamp"):
        dataset.load_profile(tmp_path, 0)


def test_profile_rejects_a_campaign_for_another_index(tmp_path):
    _write_capture(tmp_path / "profile_i0" / "w3", flashed=3, index=5)
    with pytest.raises(ValueError, match="did not flash index 0"):
        dataset.load_profile(tmp_path, 0)


def test_profile_returns_values_in_order(tmp_path):
    for value in (7, 0, 3):
        _write_capture(tmp_path / "profile_i0" / f"w{value}", flashed=value)
    values, traces, inputs = dataset.load_profile(tmp_path, 0)
    assert values == [0, 3, 7] and len(traces) == len(inputs) == 3


# -------------------------------------------------------------- bias sweep ---

def test_bias_levels_tile_the_needed_range_with_no_holes():
    """A hole is a value no template covers, and the gate drops it silently."""
    levels = capture_plan.bias_levels(-82631, 16256, 2048)
    covered = set()
    for b in levels:
        covered |= set(range(b - 128, b + 128))
    needed = set(range(-82631 - 16256, -82631 + 16257))
    assert not needed - covered
    # tiles must OVERLAP, not merely abut: the shared values are the only way to
    # put each flash's own DC offset on a common scale
    assert sorted(levels)[1] - sorted(levels)[0] < 256


def test_bias_levels_refuse_disjoint_tiles():
    """step == width abuts the tiles, which hides the per-flash offset."""
    with pytest.raises(ValueError, match="DISJOINT"):
        capture_plan.bias_levels(0, 1000, 0, step=256)
    with pytest.raises(ValueError, match="holes"):
        capture_plan.bias_levels(0, 1000, 0, step=300)


def test_bias_levels_without_blind_margin_still_cover_the_probe_reach():
    levels = capture_plan.bias_levels(0, 512, 0)
    covered = set()
    for b in levels:
        covered |= set(range(b - 128, b + 128))
    assert not set(range(-512, 513)) - covered


def test_bias_plan_flashes_a_unit_weight_and_zeros_the_rest(tmp_path):
    plan = capture_plan.bias_plan(None, 3, [-100, 156], per_class=2,
                                  root=tmp_path, tag="t", inputs=8,
                                  filler="zero")
    assert len(plan) == 2
    weights = plan[0].flash["weights"]
    assert weights[3] == 1 and all(v == 0 for i, v in weights.items() if i != 3)
    assert [c.flash["bias"] for c in plan] == [-100, 156]
    assert len({c.firmware_key for c in plan}) == 2        # a flash each


def test_bias_plan_fills_the_other_weights_densely_by_default(tmp_path):
    """The pilot's campaign zeroed 782 of 784 and recovered nothing (rank 162),
    while every dense campaign on disk recovers. With the inputs zeroed the
    accumulator does not depend on those weights at all, but the loop loads
    them on every inference and the post-loop points sit on top of that."""
    plan = capture_plan.bias_plan(None, 3, [-100], per_class=2, root=tmp_path,
                                  tag="t", inputs=64)
    weights = plan[0].flash["weights"]
    assert weights[3] == 1
    nonzero = sum(1 for i, v in weights.items() if i != 3 and v != 0)
    assert nonzero > 50                       # dense, not an empty loop
    assert all(-128 <= v <= 127 for v in weights.values())


def test_bias_plan_filler_is_one_fixed_set_across_flashes(tmp_path):
    """Varying it per flash would swap the context confound for a per-flash one,
    which is exactly what the alignment fit cannot absorb. spread7 used one set
    for all 512 captures."""
    plan = capture_plan.bias_plan(None, 0, [-100, 156, 412], per_class=2,
                                  root=tmp_path, tag="t", inputs=32)
    sets = {tuple(sorted(c.flash["weights"].items())) for c in plan}
    assert len(sets) == 1
    # and the flashes still differ, by the bias alone
    assert len({c.firmware_key for c in plan}) == 3


def test_bias_plan_filler_does_not_touch_the_probed_or_link_index(tmp_path):
    plan = capture_plan.bias_plan(None, 0, [-100], per_class=2, root=tmp_path,
                                  tag="t", inputs=32, link_index=5,
                                  link_weight=127, link_values=(1, -1),
                                  link_per_class=2)
    for capture in plan:
        assert capture.flash["weights"][0] == 1
        assert capture.flash["weights"][5] == 127


def test_bias_plan_rejects_an_unknown_filler(tmp_path):
    with pytest.raises(ValueError, match="filler"):
        capture_plan.bias_plan(None, 0, [0], per_class=1, root=tmp_path,
                               tag="t", inputs=4, filler="victim")


def test_bias_plan_stimulus_is_contiguous_and_repeated(tmp_path):
    """Contiguous q is the whole point: at unit weight it tiles acc with no holes."""
    plan = capture_plan.bias_plan(None, 0, [0], per_class=3, root=tmp_path,
                                  tag="t", inputs=4, lo=-2, hi=1)
    assert sorted(plan[0].stimulus) == [-2, -2, -2, -1, -1, -1, 0, 0, 0, 1, 1, 1]
    assert plan[0].traces == 12


def test_bias_plan_shuffles_the_stimulus(tmp_path):
    """Ascending q makes trace index monotone in the value, so measurement drift
    becomes a smooth fake leak and resets per capture - it looked exactly like a
    per-flash DC offset at the tile seams."""
    plan = capture_plan.bias_plan(None, 0, [0, 240], per_class=4, root=tmp_path,
                                  tag="t", inputs=4, lo=-8, hi=7)
    for capture in plan:
        assert list(capture.stimulus) != sorted(capture.stimulus)
    # and a different order per capture, so drift cannot line up across flashes
    assert plan[0].stimulus != plan[1].stimulus


def test_firmware_key_survives_a_non_dict_flash_entry(tmp_path):
    """`bias` is an int, not a map; grouping used to assume every value was a dict."""
    plan = capture_plan.bias_plan(None, 0, [-7], per_class=1, root=tmp_path,
                                  tag="t", inputs=2)
    assert plan[0].firmware_key                            # does not raise


def test_resume_refuses_a_capture_taken_at_another_bias(unit, tmp_path):
    """Matching on weights alone would skip a capture flashed at a different bias."""
    plan = capture_plan.bias_plan(None, 0, [-100], per_class=1, root=tmp_path,
                                  tag="t", inputs=2, filler="zero")
    folder = plan[0].out
    folder.mkdir(parents=True)
    np.save(folder / "traces.npy", np.zeros((2, 4), dtype=np.float32))
    (folder / "inputs.txt").write_text("0\n1\n")
    Stamp(setup="t", device="husky", target="husky_mnist", stage="profile",
          firmware="f", samples=4, traces=2,
          extra={"unit": [0], "flash": {"weights": {"0": 1, "1": 0},
                                        "bias": -999}}).write(folder)
    with pytest.raises(RuntimeError, match="bias"):
        capture_plan.run(plan, None, None, "s", _Reporter(), resume=True)


def test_probes_for_rejects_a_stimulus_outside_int8():
    from siphon.targets.husky_mnist import HuskyMNIST
    target = HuskyMNIST()
    u = target.units()[0]
    with pytest.raises(ValueError, match="int8"):
        target.probes_for(u, [0, 200])


def test_blocked_levels_never_emits_a_codegen_breaking_bias():
    """B = 0 and B = 1 change the instruction sequence; B = 2 is the floor.

    Measured by building at every candidate in two different blocks: at B = 0
    the compiler drops the `subs` and at B = 1 it emits a second `sub.w`, so
    every post-loop sample shifts - the 0.029 confound, five times the signal.
    The first pilot campaign used each block's extremes, B = 255 and B = 0, and
    lost half its flashes to this.
    """
    center = -82631
    for reach in (2048, 16256):
        levels = capture_plan.blocked_levels(center, reach, 2)
        assert levels, "no levels generated"
        for bias in levels:
            b_low = (-bias) & 0xFF
            assert 2 <= b_low <= 255, f"bias {bias} has B={b_low}"


def test_blocked_levels_stay_on_the_victims_A_grid():
    """Valid `A` step by 512 here, and a different `A` family shifts the code."""
    center = -82631
    a0 = (-center) & ~0xFF
    for bias in capture_plan.blocked_levels(center, 16256, 2):
        assert (((-bias) & ~0xFF) - a0) % 512 == 0, bias


def test_blocked_levels_flashes_overlap_within_a_block():
    """The alignment fits one constant per flash, which needs shared values.

    With B = 255 and B = 2 the two tiles of one block overlap by three
    accumulator values. Without any overlap the offsets are not identifiable at
    all: the first pilot's surviving flashes shared not one value and the fit
    silently returned a minimum-norm answer.
    """
    center = -82631
    levels = sorted(capture_plan.blocked_levels(center, 2048, 2))
    tiles = {b: set(range(b - 128, b + 128)) for b in levels}
    linked = [b for b in levels
              if any(tiles[b] & tiles[o] for o in levels if o != b)]
    assert linked == levels, f"isolated flashes: {set(levels) - set(linked)}"
