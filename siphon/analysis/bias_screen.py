"""Pick bias levels that all build byte-identical code, and write them out.

`acc += HUSKY_FC1_CORRECTED_BIAS_INT32` compiles to a literal-pool load, so the
instruction sequence and every address inside `neuron_forward` are the same at
any bias. The pool LAYOUT is not: at -82695 and -82759 the pool carries one more
word than at -82631, so the two `ldr` instructions are encoded differently
(`4b35`/`#212` against `4b34`/`#208`).

That matters more than it sounds. A pair of flashes mixing the two layouts shows
a level difference of 0.029 at the post-loop points - five times the whole
value-dependent signal - and it is indistinguishable from an effect of the bias
itself. Both of the first two-bias comparisons in this project accidentally did
exactly that, and the campaign was nearly abandoned over it. With codegen held
identical the level difference is 0.0035.

So the campaign's bias levels are screened here, once, before any board time: a
level whose build differs from the reference is nudged by +-1, +-2, ... until it
matches, which keeps the tiling intact as long as the nudge stays well inside
the tile overlap.

    venv/bin/python siphon/analysis/bias_screen.py --out siphon/bias_levels.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon import capture_plan                                       # noqa: E402
from siphon.targets.husky_mnist import HuskyMNIST, FIRMWARE           # noqa: E402

LISTING = FIRMWARE / "network-CWHUSKY.lss"


SYMBOL = re.compile(r"^[0-9a-f]{6,8} <[^>]+>:")


def neuron_forward(listing: Path) -> list[tuple[str, str]]:
    """(encoding, instruction text) for neuron_forward only.

    Scoped by symbol on purpose. A regex that runs past the function picks up
    every later function too, and those shift whenever the literal pool changes
    size - which made an earlier screen call half the bias levels unusable and
    attribute a `subs` -> `mvn.w` change to neuron_forward when it belonged
    elsewhere in the file.
    """
    out, inside = [], False
    for line in listing.read_text().splitlines():
        if SYMBOL.match(line):
            if inside:
                break
            inside = "<neuron_forward>:" in line
            continue
        if inside:
            parts = line.split("\t")
            if len(parts) >= 3:
                out.append((parts[1].strip(), parts[2].strip()))
    if not out:
        raise RuntimeError("neuron_forward not found in the listing")
    return out


def neuron_listing(target, bias: int, weights: dict) -> str:
    """What the campaign must hold constant: the instruction SEQUENCE.

    The bias is applied as `sub.w` + `subs` with immediate operands, inside
    neuron_forward just after the loop. For most values only those two operands
    change and every address stays put. For some (-82695, -82759, -82855) the
    compiler needs `mvn.w` + `add` instead, which is one instruction MORE, so
    everything after it shifts - directly on top of the post-loop points the
    attack uses. Measured consequence of mixing the two: a level difference of
    0.029 at those points, five times the signal. The operands are allowed to
    differ, the sequence is not.
    """
    with target.flashed({"weights": weights, "bias": int(bias)}):
        target.build()
        body = neuron_forward(LISTING)
        return "\n".join(text.split()[0] for _, text in body) + f"\n#{len(body)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--span", type=int, default=16256)
    ap.add_argument("--blind", type=int, default=2048)
    ap.add_argument("--step", type=int, default=224)
    ap.add_argument("--nudge", type=int, default=8,
                    help="largest shift allowed when a level's build differs; must "
                         "stay well inside the tile overlap (256 - step)")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--link-index", type=int, default=1)
    ap.add_argument("--link-weight", type=int, default=127)
    ap.add_argument("--out", default="siphon/bias_levels.json")
    args = ap.parse_args()

    overlap = 256 - args.step
    if 2 * args.nudge >= overlap:
        raise SystemExit(f"nudge {args.nudge} too large for overlap {overlap}: "
                         f"nudging both neighbours inward could open a hole")

    target = HuskyMNIST()
    center = target.truth()["corrected_bias"]
    weights = {i: 0 for i in range(784)}
    weights[args.index] = 1
    weights[args.link_index] = args.link_weight

    wanted = capture_plan.bias_levels(center, args.span, args.blind, args.step)
    print(f"{len(wanted)} levels, step {args.step}, overlap {overlap}, "
          f"nudge <= {args.nudge}")
    reference = neuron_listing(target, center, weights)
    print(f"reference build: bias {center}\n")

    chosen, moved, failed = [], 0, []
    for n, level in enumerate(wanted, 1):
        for delta in [0] + [s * d for d in range(1, args.nudge + 1) for s in (1, -1)]:
            candidate = level + delta
            if neuron_listing(target, candidate, weights) == reference:
                chosen.append(candidate)
                moved += delta != 0
                if delta:
                    print(f"  [{n:>3}/{len(wanted)}] {level} -> {candidate} "
                          f"({delta:+d})")
                break
        else:
            failed.append(level)
            print(f"  [{n:>3}/{len(wanted)}] {level}: NO match within "
                  f"+-{args.nudge}")
        if n % 25 == 0:
            print(f"  ... {n}/{len(wanted)} screened, {moved} nudged")

    print(f"\n{len(chosen)} levels kept, {moved} nudged, {len(failed)} unmatched")
    if failed:
        raise SystemExit(f"cannot screen {len(failed)} levels: {failed[:8]}")

    # the nudges must not have opened a hole in the tiling
    covered = set()
    for b in chosen:
        covered |= set(range(b - 128, b + 128))
    needed = set(range(center - args.span, center + args.span + 1))
    holes = needed - covered
    print(f"tiling after nudges: {len(holes)} holes over the needed "
          f"+-{args.span}")
    if holes:
        raise SystemExit(f"nudging opened {len(holes)} holes; lower --step")

    gaps = [b - a for a, b in zip(chosen, chosen[1:])]
    print(f"spacing after nudges: min {min(gaps)}, max {max(gaps)} "
          f"(tile width 256)")

    out = Path(args.out)
    out.write_text(json.dumps({
        "center": center, "span": args.span, "blind": args.blind,
        "step": args.step, "nudged": moved, "index": args.index,
        "link_index": args.link_index, "link_weight": args.link_weight,
        "levels": chosen,
    }, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
