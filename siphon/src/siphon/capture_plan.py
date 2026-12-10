# Capture: a flash plan, the traces it produces, and the stamp beside them.
#
# Two stages, and only these two touch hardware:
#   profile   flash a known value into the attacked unit, many times over
#   attack    leave the target pristine and vary the input
#
# The campaign's job is coverage. A template is labelled by the value at the leak
# point, so every value any hypothesis could need must have been produced during
# profiling - including the one a ZERO weight produces, which is why the flashed
# set always contains 0. Omitting it makes a zero weight score -inf and it can
# never be recovered, however good the traces are.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core.provenance import Stamp


@dataclass
class Capture:
    """One capture: a directory, how many traces, and what to flash first."""
    out: Path
    traces: int
    stage: str                        # "profile" or "attack"
    unit_id: tuple[int, ...]
    flash: dict                       # assignment for target.flashed(); {} = pristine
    label: str = ""
    # Explicit probe values, when the campaign needs a stimulus set the target's
    # own `probes()` would not produce. The bias sweep needs CONTIGUOUS q: at
    # unit weight the post-loop value is `q + b`, so a contiguous q tiles the
    # accumulator with no holes, which the geometric HOT_SPOT cannot do (its
    # product lattice is 4.6% dense, and a bias offset of one drops the scorable
    # hypothesis set from 256 to 5).
    stimulus: tuple[int, ...] | None = None

    @property
    def firmware_key(self) -> tuple:
        """Captures sharing this need only one flash.

        Built from `flash` only - `stimulus` is deliberately left out of flash
        identity, because what is flashed and what is probed are independent.
        The bias-sweep plan relies on this: one flash produces both the
        unit-weight capture (contiguous q, `bias_plan`'s `base`) and its link
        probe (a different, sparser q set at the link weight), and both must
        group into the same flash group in `run()` even though their
        `stimulus` tuples differ.
        """
        return tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v)
                            for k, v in self.flash.items()))


def profile_plan(target, unit, values, traces: int, root: Path,
                 resume: bool = False) -> list[Capture]:
    """One capture per flashed value of the attacked weight.

    `values` must contain 0 (see the module note). The sign of the product comes
    from the sign of the input, so flashing the non-negative half is enough.

    `resume` relaxes that check when a zero capture is already on disk, which is
    what a campaign interrupted part-way needs: the rule is about what the
    FINISHED campaign contains, not about one invocation.
    """
    index, = unit.id
    if 0 not in values:
        if not (resume and (root / f"profile_i{index}" / "w0" / "traces.npy").exists()):
            raise ValueError("the flashed set must contain 0, or a zero weight "
                             "can never be recovered (see CLAUDE.md)")
    return [Capture(out=root / f"profile_i{index}" / f"w{v}", traces=traces,
                    stage="profile", unit_id=unit.id,
                    flash={"weights": {index: int(v)}}, label=f"w[{index}] = {v}")
            for v in values]


def attack_plan(target, units, traces: int, root: Path) -> list[Capture]:
    """Pristine target; one capture per attacked unit."""
    return [Capture(out=root / f"attack_i{u.id[0]}", traces=traces, stage="attack",
                    unit_id=u.id, flash={}, label=f"attack w[{u.id[0]}]")
            for u in units]


def spread_weights(count: int, seed: int = 0, lo: int = -128, hi: int = 127,
                   span: int | None = None) -> dict[int, int]:
    """One weight per index: the whole range inside `span`, filler beyond it.

    Coverage: a template is labelled by the value at the leak point, so every
    hypothesis needs its products to have been produced somewhere. Measured
    before any board time: the full range -128..127 produces all 1507 classes
    the 14 probe inputs can ask for and makes 256 of 256 hypotheses scorable,
    against 179 with the victim's own 784 weights (only 161 distinct).

    `span` keeps the covering assignment in the first `span` indices. A point in
    iteration k carries index j's product only for k >= j, so confining the
    probed indices to the first half leaves the whole second half of the loop as
    legal points for every one of them.

    Shuffled within the span, because assigning values in index order would tie
    each weight value to the iteration that loads it - the same confound as one
    flash per value, moved from flashes to positions.
    """
    values = list(range(lo, hi + 1))
    width = span or count
    rng = np.random.default_rng(seed)
    covering = (values * (width // len(values) + 1))[:width]
    rng.shuffle(covering)
    filler = rng.integers(lo, hi + 1, max(0, count - width))
    return {i: int(v) for i, v in enumerate([*covering, *filler])}


def spread_probes(weights: dict[int, int], per_value: int, seed: int = 0,
                  span: int | None = None) -> list[int]:
    """Which indices to probe: `per_value` of them for each distinct weight.

    Coverage comes from probing every weight value; probing it at more than one
    index is what keeps the value from being confounded with the ITERATION that
    loads it, the way one flash per value confounds it with the flash. Two
    indices per value also make the position's effect measurable instead of
    assumed: the same value, the same templates, two different iterations.
    """
    rng = np.random.default_rng(seed)
    limit = span if span is not None else max(weights) + 1
    by_value: dict[int, list[int]] = {}
    for index, value in sorted(weights.items()):
        if index < limit:
            by_value.setdefault(int(value), []).append(int(index))
    chosen = []
    for value in sorted(by_value):
        places = by_value[value]
        rng.shuffle(places)
        chosen.extend(places[:per_value])
    return sorted(chosen)


def spread_plan(target, units, traces: int, root: Path, weights: dict[int, int],
                tag: str) -> list[Capture]:
    """ONE flash of a chosen weight vector; one capture per probed index.

    This is the campaign that breaks the weight/flash confound. The usual
    profiling campaign flashes one value per capture, so every flash-to-flash
    difference is indistinguishable from weight dependence - and on this target
    the usable leak is SNR 2-7, where that confound dominates. Here the device is
    flashed once and the probe moves instead: with the inputs zeroed the
    accumulator holds `weights[j] * q` from iteration j to the end of the loop,
    so probing index j at a late in-loop sample yields a labelled class for that
    product. 784 known weights from one flash, at no flash cost per weight.

    It also needs nothing of the victim but the architecture: we choose every one
    of the 784 weights and the image is zero on both sides.
    """
    missing = [u.id[0] for u in units if u.id[0] not in weights]
    if missing:
        raise ValueError(f"no flashed weight for probed index/indices {missing[:8]}")
    flash = {"weights": {int(i): int(v) for i, v in weights.items()}}
    return [Capture(out=root / f"spread_{tag}" / f"i{u.id[0]}", traces=traces,
                    stage="profile", unit_id=u.id, flash=flash,
                    label=f"probe i{u.id[0]}, w = {weights[u.id[0]]}")
            for u in units]


def run(plan: list[Capture], device, target, setup_name: str, reporter,
        seed: int = 0, resume: bool = False) -> None:
    """Execute a plan, reflashing only when consecutive captures need it.

    Existing trace directories are never written into. Without `resume` that is
    an error, because silently appending to someone else's data is how this
    project lost two days. With `resume` such a capture is SKIPPED, and only
    after its stamp is checked against what this plan would have flashed - a
    directory holding the right traces is reusable, one holding different traces
    is still an error.
    """
    done = []
    for capture in plan:
        if not (capture.out / "traces.npy").exists():
            continue
        if not resume:
            raise RuntimeError(f"{capture.out} already holds traces; move it aside")
        stamp = Stamp.read(capture.out)
        if stamp is None:
            raise RuntimeError(f"{capture.out} holds traces but no stamp, so what "
                               f"was flashed cannot be checked; move it aside")
        want = capture.flash.get("weights", {})
        got = {int(k): int(v) for k, v in
               (stamp.extra.get("flash", {}).get("weights", {}) or {}).items()}
        if any(got.get(int(i)) != int(v) for i, v in want.items()):
            raise RuntimeError(
                f"{capture.out} holds traces flashed with {got}, not {want}; "
                f"move it aside rather than resuming over it")
        # The post-loop constants are part of what was flashed too. A bias-swept
        # campaign resumed against a stamp that only matched on weights would
        # happily skip a capture taken at a DIFFERENT bias.
        for key in ("bias", "requant_q31", "requant_shift"):
            if key in capture.flash:
                on_disk = stamp.extra.get("flash", {}).get(key)
                if on_disk is None or int(on_disk) != int(capture.flash[key]):
                    raise RuntimeError(
                        f"{capture.out} holds traces flashed with {key}={on_disk}, "
                        f"not {capture.flash[key]}; move it aside")
        done.append(capture)
    if done:
        reporter.detail(f"resuming: {len(done)} capture(s) already on disk, skipped")
        plan = [c for c in plan if c not in done]
    if not plan:
        reporter.detail("nothing left to capture")
        return

    groups: list[tuple[tuple, list[Capture]]] = []
    for capture in plan:
        if groups and groups[-1][0] == capture.firmware_key:
            groups[-1][1].append(capture)
        else:
            groups.append((capture.firmware_key, [capture]))

    total = sum(c.traces for c in plan)
    reporter.detail(f"{len(plan)} captures, {len(groups)} flash(es), {total} traces")
    rng = np.random.default_rng(seed)

    # The scope is opened once for the whole campaign, not once per flash: at
    # 128 flashes that re-setup was several seconds each.
    with device.connected(reporter.detail) as flash:
        for number, (_, captures) in enumerate(groups, 1):
            head = captures[0]
            reporter.stage(f"{head.label}   [dim]flash {number}/{len(groups)}[/dim]")
            with target.flashed(head.flash):
                hex_path = target.build()
                firmware = target.firmware_digest()
                capture_one = flash(hex_path)
                if hasattr(target, "prepare"):
                    target.prepare(capture_one)
            # the header is restored here: the hex is already on the device, so
            # nothing below depends on data.h still holding the patch
            for item in captures:
                _collect(item, capture_one, target, device, firmware,
                         setup_name, reporter, rng)


def _collect(item: Capture, capture_one, target, device, firmware: str,
             setup_name: str, reporter, rng) -> None:
    from .core.spec import Unit

    unit = Unit(id=item.unit_id, label=f"w[{item.unit_id[0]}]",
                hypotheses=target.hypotheses)
    if item.stimulus is not None:
        probes, stimuli = target.probes_for(unit, item.stimulus)
        if len(probes) != item.traces:
            raise RuntimeError(f"{item.out}: stimulus gives {len(probes)} probes, "
                               f"plan says {item.traces} traces")
    else:
        probes, stimuli = target.probes(unit, item.traces, rng)
    item.out.mkdir(parents=True, exist_ok=True)

    # One float32 .npy per capture, not one text file per trace. The CW-Lite
    # pipeline wrote ~250 KB of text per trace and then cached a parse of it as
    # .npy anyway: at 29200 samples that is 16 GB and hours of I/O for a
    # 128-flash campaign, and it capped the capture rate at ~9 traces/s.
    waves = np.empty((item.traces, device.samples), dtype=np.float32)
    replies = []
    batch = getattr(device, "segments", 1)
    many = getattr(capture_one, "many", None)
    if batch > 1 and many is not None:
        # One arm per batch instead of per trace; the overhead is the cost.
        done = 0
        steps = reporter.track(range(0, item.traces, batch), item.label,
                               total=(item.traces + batch - 1) // batch)
        for start in steps:
            chunk = probes[start:start + batch]
            block, answers = many(chunk)
            waves[done:done + len(chunk)] = block[:, :device.samples]
            replies.extend(int.from_bytes(a[:1], "big", signed=True) if a else 0
                           for a in answers)
            done += len(chunk)
    else:
        steps = reporter.track(range(item.traces), item.label, total=item.traces)
        for i in steps:
            wave, reply = capture_one(probes[i])
            waves[i] = wave[:device.samples]
            replies.append(int.from_bytes(reply[:1], "big", signed=True) if reply else 0)

    np.save(item.out / "traces.npy", waves)
    (item.out / "inputs.txt").write_text(
        "".join(f"{x}\n" for x in stimuli.x))
    (item.out / "outputs.txt").write_text("".join(f"{r}\n" for r in replies))
    Stamp(setup=setup_name, device=device.name, target=target.name, stage=item.stage,
          firmware=firmware, samples=device.samples, traces=item.traces,
          extra={"unit": list(item.unit_id),
                 # Where this frame starts in the trigger. A cropped capture is
                 # only comparable to a full one through this number, so it is
                 # recorded rather than remembered.
                 "offset": int(getattr(device, "offset", 0) or 0),
                 # Weight/input maps are dicts; the post-loop constants
                 # (bias, requant) are plain ints, so this cannot assume
                 # a dict - it crashed the first swept-bias flash.
                 "flash": {k: (dict(v) if isinstance(v, dict) else v)
                           for k, v in item.flash.items()}},
          ).write(item.out)


# --------------------------------------------------------------- bias sweep ---
#
# Why this campaign exists. The 93.4% MNIST result uses none of the victim's
# weights and none of its inputs, but the points that carry the accumulator's
# MAGNITUDE sit after the loop, where `acc + bias` has already been formed and
# the Q31 requantisation applied. So the templates were keyed on `w*q` and
# silently assumed the victim's bias.
#
# notes/29 solved exactly this on the CW-Lite: profile with the bias SWEPT, key
# the templates on the SUM, and make the hypothesis the pair (weight, bias).
# Two measurements fix the design here:
#
#   * The product lattice is useless for it. `w*q` over -128..127 x HOT_SPOT is
#     1507 values in a 32513-wide range (4.6%), and at a bias offset of ONE only
#     5 of 256 hypotheses keep enough coverage. A grid of spread campaigns buys
#     nothing away from offset 0.
#   * Contiguous `q` at unit weight tiles with no holes. With every other weight
#     zero and the inputs zeroed, the post-loop value is exactly `q + b`, so one
#     flash covers the 256 contiguous values [b-128, b+127] and flashes stepped
#     by 256 tile any range.
#
# The premise was measured before any of this ran (siphon/analysis/
# bias_premise_check.py): at post-loop samples the leakage-vs-value curves of two
# different flashed biases agree at a disattenuated correlation of 0.95, while
# in-loop they agree at 0.00 - which is the control, since in-loop points carry
# `acc` before the bias is added.

def bias_levels(center: int, span: int, blind: int = 0, step: int = 240,
                width: int = 256) -> list[int]:
    """Flashed biases whose 256-wide tiles cover `center` +- (span + blind).

    `span` is the half-width the probes themselves need: with |q| <= Q and
    |w| <= 128 the keys `w*q + b` reach +-128*Q from b. `blind` is extra margin,
    and it is what makes the victim's bias SEARCHED rather than pinned - without
    it only b = center keeps full coverage for the largest |w|.
    """
    reach = span + blind
    # `center - reach .. center + reach` INCLUSIVE is 2*reach + 1 values; sizing
    # for 2*reach leaves the top end uncovered, and an uncovered value is a
    # missing template class the coverage gate drops without saying so.
    #
    # `step` is deliberately SMALLER than the 256-wide tile one flash produces,
    # so consecutive tiles OVERLAP by `width - step` values. That overlap is not
    # redundancy: each flash carries its own DC offset at the leak point (a step
    # of 0.32 at a tile seam against 0.005 between adjacent values, |z| ~ 35),
    # and the shared values are the only way to measure it and put every flash
    # on one scale. With disjoint tiles the offset is unmeasurable and the
    # templates of different flashes are not comparable.
    if step > width:
        raise ValueError(f"step {step} exceeds tile width {width}: tiles would "
                         f"leave holes")
    if step == width:
        raise ValueError("step == width gives adjacent but DISJOINT tiles, so "
                         "the per-flash offset cannot be measured; use step < width")
    count = max(2, -(-(2 * reach + 1 - width) // step) + 1)
    lo = center - (width + (count - 1) * step) // 2
    return [lo + width // 2 + step * k for k in range(count)]


def blocked_levels(center: int, reach: int, per_block: int = 2,
                   width: int = 256) -> list[int]:
    """Flashed biases that tile `center` +- reach using COMPATIBLE values only.

    Not every bias compiles to the same code. The constant is applied as
    `sub.w #A` then `subs #B`, so the values sharing one `A` are `-(A + B)`,
    and in this magnitude range the valid `A` step by 512 - the only encodable
    Thumb-2 modified immediates there are the 8-bit family starting at bit 9.
    A bias on a different `A` needs one instruction MORE and shifts every later
    sample, measured at 0.029 against a 0.006 signal (notes/35).

    `B` does NOT run over 0..255. Measured by building at every value in two
    different blocks: at B = 0 the compiler drops the `subs` entirely, at B = 1
    it emits a second `sub.w` (77 instructions), and both shift the post-loop
    samples the attack reads. B = 2..255 all build the victim's own sequence,
    with only the `subs` immediate differing. The first pilot campaign used
    each block's extremes, B = 255 and B = 0, so HALF its flashes were
    confounded - which is what the pilot was for.

    Consequence for coverage. A tile is 256 wide because `q` is int8, and the
    usable biases of one block span only 254, so the blocks' tiles cover 509 of
    every 512 accumulator values: THREE values per 512 are unreachable, at
    fixed residues, and no choice of levels moves them. A hypothesis needs one
    key per probe value and loses one with probability 3/512 each, so at 14
    probes about 92% of hypotheses stay fully covered. Which ones is
    deterministic given (w, b), so compute it before spending board time
    rather than discovering it in the scores.
    """
    B_MIN = 2                                   # B = 0 and B = 1 change codegen
    if per_block < 1 or per_block > width:
        raise ValueError("per_block must be between 1 and the tile width")
    step = 512                                  # spacing of valid `A` values here
    high = (-center) & ~0xFF                    # the victim's own block's `A`
    blocks = []
    k = 0
    while True:
        moved = False
        for sign in (0,) if k == 0 else (1, -1):
            a = high + sign * step * k
            block_lo, block_hi = -(a + width - 1), -(a + B_MIN)
            # keep a block if its tiles reach anywhere inside the wanted span
            if block_hi + width // 2 >= center - reach and \
               block_lo - width // 2 <= center + reach:
                blocks.append((block_lo, block_hi))
                moved = True
        if k and not moved:
            break
        k += 1
        if k > 4096:
            raise RuntimeError("runaway block search")
    out = []
    for block_lo, block_hi in sorted(set(blocks)):
        if per_block == 1:
            out.append((block_lo + block_hi) // 2)
        else:
            span = block_hi - block_lo
            out += [block_lo + round(span * i / (per_block - 1))
                    for i in range(per_block)]
    return sorted(set(out))


def bias_plan(target, index: int, biases: list[int], per_class: int, root: Path,
              tag: str, inputs: int, lo: int = -128, hi: int = 127,
              seed: int = 0, link_index: int | None = None,
              link_weight: int = 127, link_values=(), link_per_class: int = 35,
              filler: str = "random") -> list[Capture]:
    """One capture per flashed bias: unit weight at `index`, the rest `filler`.

    Nothing of the victim is used. The weights are ours, the image is zero on
    both sides, and the bias is ours and swept - it is the quantity being
    recovered, so flashing the victim's would be the circularity this campaign
    exists to remove.

    `filler` decides what the OTHER 782 weights hold, and the pilot says it
    decides whether the campaign works at all. With the inputs zeroed,
    `acc = w[index] * q + bias` whatever those weights are, so every template
    key and every label is identical either way - but the loop still LOADS all
    784 of them on every inference, and that is what the post-loop samples sit
    on top of. Across every MNIST campaign on disk the dense ones recover and
    the empty ones do not:

        victim's own 783 (dense)            w[0] rank 1
        spread7, 781 of 784 nonzero         93.4% of 784 weights
        mid11, 782 nonzero                  works after the refit
        clone500, all 784 zero              w[0] rank 3
        bias pilot, 2 nonzero of 784        w[0] rank 162

    So "zero" reproduces the clone-profiling wall of notes/24 for a reason that
    has nothing to do with the bias. The set is FIXED across flashes, as
    spread7's was: varying it per flash would trade the context for a new
    per-flash confound, which is the one thing the alignment fit cannot absorb.
    """
    if filler not in ("zero", "random"):
        raise ValueError("filler must be 'zero' or 'random'")
    # The stimulus order is SHUFFLED, per capture. In ascending order the trace
    # index is monotone in q, so any slow drift in the measurement becomes a
    # smooth function of the accumulator value - indistinguishable from the leak,
    # and it resets at every capture, which looks exactly like a per-flash offset
    # at the tile seams. Measured before this was fixed: adjacent-value steps of
    # 0.005 against a per-value noise level of ~0.010, i.e. the curve was far
    # smoother than the noise allows, and a 0.32 step at the seam. Shuffling
    # turns drift back into noise. `target.probes()` randomises for the same
    # reason; this plan supplies its own stimulus and so has to do it too.
    base = [q for q in range(lo, hi + 1) for _ in range(per_class)]
    if filler == "random":
        # One draw, reused by every flash. Seeded off the campaign seed so the
        # set is recorded by the plan and reproducible from the stamp.
        fill = np.random.default_rng([seed, 0xB1A5]).integers(
            lo, hi + 1, inputs)
        weights = {i: (1 if i == index else int(fill[i])) for i in range(inputs)}
    else:
        weights = {i: (1 if i == index else 0) for i in range(inputs)}
    # A second probed index with a LARGE weight, flashed alongside the unit one.
    # Its 256-wide tile tells us nothing new, but `link_weight * q` reaches
    # +-16129, so every flash emits keys that overlap DISTANT flashes directly.
    # Without it the only overlaps are between neighbouring tiles, the per-flash
    # offset has to be chained along them, and the estimate random-walks: at the
    # measured residual that is ~40% of the signal by the end of 153 flashes.
    # These links turn the chain into a star, so each offset is estimated against
    # the whole campaign at once. Cost is 14 extra classes, about 12 s per flash.
    link = []
    if link_index is not None:
        if link_index == index:
            raise ValueError("the link index must differ from the probed index")
        weights[link_index] = int(link_weight)
        link = [q for q in link_values for _ in range(link_per_class)]
        if not link:
            raise ValueError("link_values is empty, so no link traces would be taken")
    plan = []
    for n, bias in enumerate(biases):
        rng = np.random.default_rng((seed, n))
        order = rng.permutation(len(base))
        plan.append(Capture(
            out=root / f"bias_{tag}" / f"b{bias}", traces=len(base), stage="profile",
            unit_id=(index,), flash={"weights": dict(weights), "bias": int(bias)},
            label=f"bias {bias:+d} at w[{index}] = 1",
            stimulus=tuple(int(base[i]) for i in order)))
        if link:
            lorder = rng.permutation(len(link))
            plan.append(Capture(
                out=root / f"bias_{tag}" / f"b{bias}_link", traces=len(link),
                stage="profile", unit_id=(link_index,),
                flash={"weights": dict(weights), "bias": int(bias)},
                label=f"bias {bias:+d} link at w[{link_index}] = {link_weight}",
                stimulus=tuple(int(link[i]) for i in lorder)))
    return plan
