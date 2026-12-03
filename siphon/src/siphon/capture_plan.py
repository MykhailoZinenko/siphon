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

    @property
    def firmware_key(self) -> tuple:
        """Captures sharing this need only one flash."""
        return tuple(sorted((k, tuple(sorted(v.items())))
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
                 "flash": {k: dict(v) for k, v in item.flash.items()}},
          ).write(item.out)
