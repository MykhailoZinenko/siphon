"""Score a victim's weight AND bias against a bias-swept campaign.

The campaign (capture_plan.bias_plan) flashes a unit weight at one index, zeros
everywhere else, and a bias of its own choosing, then probes that index with
contiguous `q`. With the inputs zeroed the post-loop value is exactly `q + b_c`,
so one flash labels 256 contiguous accumulator values. Stepping the flashed bias
tiles the range, and the hypothesis becomes the pair (weight, bias) - notes/29's
construction on the CW-Lite, which recovered both.

Two things make this different from `spread_attack.py`, and both are measured
rather than assumed (notes/35):

  alignment  Each flash sits at its own level at the leak point, because the
             bias is applied by two immediate instructions right where the
             attack reads and their encoding changes with the value. At equal
             accumulator value that offset is 0.0035 against a signal of 0.006,
             so it must come out before the templates are built. It is a
             data-independent constant, which is what makes removing it legal:
             we fit one number per capture, not a curve.
  codegen    A bias outside the compatible 256-wide block changes the
             instruction COUNT (`mvn.w` + `add` for `subs`), shifting every
             later sample. Those captures are refused, not corrected: the
             offset then is 0.029, five times the signal.

    venv/bin/python siphon/analysis/bias_attack.py --tag sweep0 --index 0 --qmax 1

Memory: POI columns only, one capture at a time (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.core import dataset, templates as gauss                   # noqa: E402
from siphon.core.provenance import Stamp                              # noqa: E402
from siphon.core.methods.templates import TemplateAttack              # noqa: E402
from siphon.targets.husky_mnist import HuskyMNIST                     # noqa: E402

# The three post-loop samples whose leakage was shown to be a function of
# acc + b: each peaks at zero bias shift, while in-loop samples peak at the
# bias difference instead (notes/35).
POINTS = (28480, 28496, 28516)


def compatible_block(bias: int, center: int) -> tuple[int, int]:
    """The 256-wide band of biases that compile to the same instructions.

    The constant is applied as `sub.w #A` then `subs #B` with B in 0..255, so
    the values sharing one `A` are `-(A + 0..255)`. Derived from the victim's own
    bias, which is the layout the attack traces were captured under.
    """
    high = (-center) & ~0xFF
    return (-(high + 255), -high)


def capture_columns(folder: Path, samples: tuple[int, ...]):
    """POI columns of one capture, mapped then sliced - never materialised."""
    stamp = Stamp.read(folder)
    offset = int(stamp.extra.get("offset") or 0)
    cols = [s - offset for s in samples]
    mapped, xs = dataset.load_capture(folder, mmap=True)
    if min(cols) < 0 or max(cols) >= mapped.shape[1]:
        raise SystemExit(f"{folder.name}: points {samples} fall outside its "
                         f"frame (offset {offset}, {mapped.shape[1]} samples)")
    out = np.array(mapped[:, cols], dtype=np.float64)
    del mapped
    return out, np.asarray(xs), stamp


def find_captures(root: Path, tag: str):
    """(bias, folder) for every capture of a bias campaign, link probes aside."""
    found = []
    base = root / f"bias_{tag}"
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        stamp = Stamp.read(folder)
        if stamp is None or "bias" not in stamp.extra.get("flash", {}):
            continue
        found.append((int(stamp.extra["flash"]["bias"]), folder,
                      folder.name.endswith("_link")))
    return found


def align(observations, n_captures: int):
    """Split per-capture level from the shared leakage curve, per point.

    Observations are (capture, value, mean, count) at one sample. The model is
    mean[k, v] = g(v) + d[k]: one curve everybody shares and one constant each.
    Solved as weighted least squares with d[0] = 0 as the gauge, which is all
    that is identifiable - only differences between captures matter.

    Fitting one number per capture is the whole reason overlapping coverage is
    required. With disjoint tiles d[k] and g are not separable at all, and with
    only neighbour overlaps the chain of differences random-walks; the link
    probes give distant captures shared values so each d[k] is pinned against
    the campaign as a whole.
    """
    values = sorted({v for _, v, _, _ in observations})
    index = {v: i for i, v in enumerate(values)}
    rows = len(observations)
    A = np.zeros((rows, len(values) + n_captures - 1))
    y = np.zeros(rows)
    w = np.zeros(rows)
    for r, (k, v, mean, count) in enumerate(observations):
        A[r, index[v]] = 1.0
        if k > 0:
            A[r, len(values) + k - 1] = 1.0
        y[r] = mean
        w[r] = np.sqrt(count)
    solution, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    offsets = np.concatenate([[0.0], solution[len(values):]])
    curve = dict(zip(values, solution[:len(values)]))
    residual = (A @ solution - y)
    return offsets, curve, float(np.sqrt((w * residual) ** 2).sum() / max(w.sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", action="append", required=True,
                    help="campaign tag, i.e. data/bias_<tag>; repeatable")
    ap.add_argument("--index", type=int, default=0, help="victim index to attack")
    ap.add_argument("--data", default="siphon/data")
    ap.add_argument("--points", default=",".join(str(p) for p in POINTS))
    ap.add_argument("--qmax", type=int, default=0,
                    help="restrict the attack to |q| <= this. Needed when the "
                         "campaign tiles less than 128*max|q| around the bias")
    ap.add_argument("--traces", type=int, default=0)
    ap.add_argument("--no-align", action="store_true",
                    help="skip the per-capture offset fit, to show what it buys")
    ap.add_argument("--allow-incompatible", action="store_true",
                    help="keep captures whose bias changes the instruction count")
    args = ap.parse_args()

    samples = tuple(int(v) for v in args.points.split(","))
    root = Path(args.data)
    target = HuskyMNIST()
    truth = target.truth()
    victim_bias = int(truth["corrected_bias"])
    victim_weight = int(truth["weights"][args.index])
    lo, hi = compatible_block(victim_bias, victim_bias)
    print(f"victim: w[{args.index}] = {victim_weight}, bias = {victim_bias}")
    print(f"compatible bias block: [{lo}, {hi}]")
    print(f"points: {samples}\n")

    captures = [c for tag in args.tag for c in find_captures(root, tag)]
    kept, dropped = [], []
    for bias, folder, is_link in captures:
        if not args.allow_incompatible and not (lo <= bias <= hi):
            dropped.append((bias, folder.name))
            continue
        kept.append((bias, folder, is_link))
    print(f"{len(kept)} captures kept, {len(dropped)} refused for codegen")
    for bias, name in dropped:
        print(f"   refused {name}: bias {bias} outside the block")
    if not kept:
        raise SystemExit("no usable captures")

    # ---- per-capture, per-value means at the points -----------------------
    per_capture = []
    for n, (bias, folder, is_link) in enumerate(kept):
        col, qs, stamp = capture_columns(folder, samples)
        weight = 1
        if is_link:
            flash = stamp.extra["flash"]["weights"]
            weight = int(flash.get(str(stamp.extra["unit"][0]),
                                   flash.get(stamp.extra["unit"][0], 1)))
        values = weight * qs.astype(np.int64) + bias
        stats = {}
        for v in np.unique(values):
            rows = col[values == v]
            stats[int(v)] = (rows.mean(0), len(rows))
        per_capture.append((bias, folder.name, weight, values, col, stats))
        print(f"   {folder.name:>22}  bias {bias:>8}  w={weight:>4}  "
              f"{len(stats):>4} values  {len(qs):>6} traces")

    covered = sorted({v for *_, stats in per_capture for v in stats})
    print(f"\ntiled values: {len(covered)} distinct, "
          f"[{min(covered)}, {max(covered)}]")
    holes = set(range(min(covered), max(covered) + 1)) - set(covered)
    print(f"holes inside that span: {len(holes)}")

    # ---- alignment --------------------------------------------------------
    # One offset per FLASH, not per capture. A flash's contiguous tile and its
    # wide-range link probes run on the same firmware, so they sit at the same
    # level; giving them separate offsets would absorb exactly the cross-flash
    # information the link probes exist to provide.
    flashes = sorted({bias for bias, *_ in per_capture})
    flash_of = {bias: i for i, bias in enumerate(flashes)}
    group = [flash_of[bias] for bias, *_ in per_capture]
    offsets = np.zeros((len(per_capture), len(samples)))
    if not args.no_align:
        print(f"\noffset fit: {len(flashes)} flashes over {len(per_capture)} "
              f"captures (gauge: first flash = 0)")
        for j, s in enumerate(samples):
            obs = [(group[k], v, stats[v][0][j], stats[v][1])
                   for k, (*_, stats) in enumerate(per_capture) for v in stats]
            d, _, resid = align(obs, len(flashes))
            for k in range(len(per_capture)):
                offsets[k, j] = d[group[k]]
            print(f"   sample {s}: resid {resid:.5f}, offsets "
                  f"[{d.min():+.4f}, {d.max():+.4f}], sd {d.std():.5f}")
    else:
        print("\nalignment SKIPPED (--no-align)")

    # ---- build templates on aligned traces --------------------------------
    traces_by_capture, xs_by_capture, secrets, rests = [], [], [], []
    for k, (bias, name, weight, values, col, _) in enumerate(per_capture):
        traces_by_capture.append(col - offsets[k])
        xs_by_capture.append(values - bias)       # so value_of(weight, x, bias) matches
        secrets.append(weight)
        rests.append(bias)

    method = TemplateAttack(rest_mode="sum", points=len(samples), pooled=True)
    pois = list(range(len(samples)))
    model = method.fit(traces_by_capture, xs_by_capture, secrets, pois,
                       rests=rests, value_of=target.value)
    print(f"\ntemplates built: {len(model)} classes")

    # ---- the attack set ---------------------------------------------------
    attack = root / f"attack_i{args.index}"
    if not attack.exists():
        raise SystemExit(f"{attack} not found")
    acol, aqs, astamp = capture_columns(attack, samples)
    if args.qmax:
        keep = np.abs(aqs) <= args.qmax
        acol, aqs = acol[keep], aqs[keep]
    if args.traces:
        acol, aqs = acol[:args.traces], aqs[:args.traces]
    print(f"attack: {len(aqs)} traces, q in "
          f"{sorted(set(np.abs(aqs).tolist()))}")

    # bias candidates: those whose keys all land inside the tiled range
    reach = 128 * int(np.abs(aqs).max())
    candidates = [b for b in range(min(covered) + reach, max(covered) - reach + 1)]
    print(f"bias candidates fully inside the tiling: {len(candidates)}"
          + (f"  [{candidates[0]}, {candidates[-1]}]" if candidates else ""))
    if not candidates:
        raise SystemExit("the tiling is too narrow for this |q|; lower --qmax")
    if victim_bias not in candidates:
        print(f"   NOTE: the victim's bias {victim_bias} is NOT among them, so "
              f"the truth cannot be returned")

    method.rest_candidates = tuple(candidates)
    got = method.score(model, acol, aqs, tuple(range(-128, 128)),
                       target.value, pois=pois, truth=victim_weight)
    order = sorted(got.ranking.items(), key=lambda kv: -kv[1])
    print(f"\nrecovered weight {got.secret:+d} (truth {victim_weight:+d}), "
          f"bias {got.rest} (truth {victim_bias})")
    print(f"considered {got.considered} weights of {got.offered} offered, "
          f"gated {got.offered - got.considered}, traces used {got.traces_used}")
    best_per_w = {}
    for (w, b), v in order:
        if w not in best_per_w or v > best_per_w[w][1]:
            best_per_w[w] = (b, v)
    ranked = sorted(best_per_w.items(), key=lambda kv: -kv[1][1])
    pos = next((i + 1 for i, (w, _) in enumerate(ranked) if w == victim_weight), None)
    print(f"truth ranked {pos} of {len(ranked)} weights")
    print("\ntop 5 (weight, bias, score):")
    for w, (b, v) in ranked[:5]:
        print(f"   {w:+5d}  {b:>8}  {v:+.4f}" + ("   <- truth" if w == victim_weight else ""))


if __name__ == "__main__":
    main()
