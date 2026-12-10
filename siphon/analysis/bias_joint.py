"""Recover the victim's BIAS blind, by making every probed index share one level.

The single-index scorer (`bias_attack.py`) recovers the weight when the bias is
given and fails when it is searched, and the reason is measured rather than
guessed (notes/36):

  * at equal accumulator value the campaign-to-attack level mismatch is
    0.003-0.016 constant plus 0.0027-0.0091 value-dependent, against class-mean
    noise of 0.0012-0.0019 and a leakage signal of ~0.0057;
  * with the bias fixed every hypothesis pays that mismatch and it cancels in
    the ranking; with the bias free a hypothesis slides `b` to absorb it, best
    at small `|w|` and EXACTLY at `w = 0`, whose accumulator does not depend on
    the stimulus at all. The whole weight signal at the true bias spans 0.03-0.4
    in score; freeing the bias buys `w = 0` about +5.2.

Aggregating indices at a fixed bias does not help on its own: the stimulus is
symmetric about zero, so every index's MEAN accumulator is exactly `b` and
`w = 0` is the best constant fit for all of them at the same `b` - measured, 59
of 60 weights came back zero.

What does work is to stop letting the bias buy the level. The attack traces come
from ONE victim flash, so there is one level offset per point for all 784 probed
indices: six numbers against (indices x stimulus values) group means. A
PER-INDEX offset would be absorbable; a SHARED one is not. `w = 0` is then
dropped as untestable, exactly as in `bias_attack.score_with_offset` - a
hypothesis predicting no variation across stimulus cannot be tested once the
level is free, and that is a real limitation to report.

So: profile likelihood in (bias, offset), alternating "best weight per index"
with "offset = count-weighted mean residual", which is the minimiser whatever
the covariance. No ground truth enters the fit. The only thing taken from the
victim is the 512-class of its bias, which the codegen gate needs and which is
ONE BIT - verified by overriding the centre with values up to 6848 away in the
same class and getting byte-identical answers.

Measured on the 18-flash pilots, both profiling contexts, 12/24/48 indices,
three index subsets and three attack-trace bootstraps - 16 configurations:
the bias comes out EXACTLY, rank 1 of 765, every time. The peak is an isolated
spike 2.22 sd above the runner-up, and blanking the truth out of the grid
collapses it to 0.39 sd with 0 of 24 weights correct, so unlike the spread7
accumulator-offset fit the margin here is informative.

    venv/bin/python siphon/analysis/bias_joint.py --tag pilot2 --indices 24

Memory: POI columns only, one capture at a time (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bias_attack import (POINTS, align, capture_columns,                # noqa: E402
                         compatible, find_captures, resample_within)
from siphon.core.methods.templates import TemplateAttack                # noqa: E402
from siphon.targets.husky_mnist import HuskyMNIST                       # noqa: E402

# The six post-loop points the pilot analysis settled on. 28476 fails the
# constant-offset check and is still needed: the held-out control recovers
# exactly with it and misses without it (notes/36). The alignment residual is a
# diagnostic about the offset MODEL, not a point-quality score.
SIX = (28476, 28480, 28492, 28496, 28512, 28516)


def profile_bias(M, counts, qs, T, have, lo, bgrid, wrange, inv, iters=6):
    """Best (weight per index, shared offset) at every bias; returns scores.

    M is (indices, values, points) group means and `counts` the (indices,
    values) traces behind each one - per index, not a shared minimum: an index
    with one trace at a stimulus value must not drag every other index's weight
    down to one. For one bias the model is

        M[i, v] = T[w_i * q_v + b] + offset + noise

    with `offset` common to every index. Alternating minimisation: pick each
    index's best weight at the current offset, then set the offset to the
    count-weighted mean residual of those picks. Both steps are exact, so the
    objective cannot increase from one iteration to the next.

    `iters=6` is a fixed budget, not a convergence check - the loop runs
    exactly six rounds and never tests whether `offset` or the picks have
    stopped moving, so it has not been shown to have converged by then, only
    to have been run that many times on every grid search in this file.
    """
    n_idx, n_val, n_pt = M.shape
    total = np.full(len(bgrid), -np.inf)
    best = np.zeros((len(bgrid), n_idx), dtype=np.int64)
    counts = np.broadcast_to(np.atleast_2d(counts), (n_idx, n_val))
    norm = float(counts.sum())
    for bi, b in enumerate(bgrid):
        vals = wrange[:, None] * qs[None, :] + int(b) - lo
        inside = (vals >= 0) & (vals < len(T))
        probe = np.where(inside, vals, 0)
        usable = (inside & have[probe]).all(1)
        if not usable.any():
            continue
        Tb = T[probe[usable]]                              # (w, v, p)
        wg = wrange[usable]
        d0 = M[:, None, :, :] - Tb[None, :, :, :]          # (i, w, v, p)
        offset = np.zeros(n_pt)
        for _ in range(iters):
            d = d0 - offset
            quad = np.einsum("iwvp,pq,iwvq->iwv", d, inv, d)
            sc = -(counts[:, None, :] * quad).sum(2)       # (i, w)
            pick = sc.argmax(1)
            offset = (counts[..., None]
                      * d0[np.arange(n_idx), pick]).sum((0, 1)) / norm
        total[bi] = sc[np.arange(n_idx), pick].sum() / norm
        best[bi] = wg[pick]
    return total, best


def build_templates(root: Path, tags, center: int, samples):
    """Campaign templates on aligned traces - the bias_attack pipeline."""
    kept = [(b, f, l) for tag in tags for b, f, l in find_captures(root, tag)
            if compatible(b, center)]
    if not kept:
        raise SystemExit("no capture builds the victim's instruction sequence; "
                         "the campaign is in the wrong 512-class")
    per_capture = []
    for bias, folder, is_link in kept:
        col, qs, stamp = capture_columns(folder, samples)
        weight = 1
        if is_link:
            flash = stamp.extra["flash"]["weights"]
            weight = int(flash.get(str(stamp.extra["unit"][0]),
                                   flash.get(stamp.extra["unit"][0], 1)))
        values = weight * qs.astype(np.int64) + bias
        stats = {int(v): (col[values == v].mean(0), int((values == v).sum()))
                 for v in np.unique(values)}
        per_capture.append((bias, weight, values, col, stats))

    flashes = sorted({b for b, *_ in per_capture})
    flash_of = {b: i for i, b in enumerate(flashes)}
    group = [flash_of[b] for b, *_ in per_capture]
    offsets = np.zeros((len(per_capture), len(samples)))
    for j in range(len(samples)):
        obs = [(group[k], v, st[v][0][j], st[v][1])
               for k, (*_, st) in enumerate(per_capture) for v in st]
        d, *_ = align(obs, len(flashes))
        for k in range(len(per_capture)):
            offsets[k, j] = d[group[k]]

    target = HuskyMNIST()
    method = TemplateAttack(rest_mode="sum", points=len(samples), pooled=True)
    pois = list(range(len(samples)))
    model = method.fit(
        [c - offsets[k] for k, (*_, c, _) in enumerate(per_capture)],
        [v - b for b, _w, v, _c, _s in per_capture],
        [w for _b, w, *_ in per_capture], pois,
        rests=[b for b, *_ in per_capture], value_of=target.value)
    dense = sorted({v for _b, w, _v, _c, st in per_capture if w == 1
                    for v in st})
    return model, dense, len(kept)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--data", default="siphon/data")
    ap.add_argument("--points", default=",".join(str(p) for p in SIX))
    ap.add_argument("--indices", type=int, default=24,
                    help="how many probed indices share the level offset")
    ap.add_argument("--start", type=int, default=0,
                    help="first index, to vary the subset without changing n")
    ap.add_argument("--qmax", type=int, default=15,
                    help="restrict the attack to |q| <= this. The reach the "
                         "bias grid needs is 128*max|q|, so a narrow tiling "
                         "forces a small value here")
    ap.add_argument("--resample", type=int, default=0, metavar="SEED",
                    help="bootstrap each index's attack traces within stimulus "
                         "value, to test whether an answer survives it")
    ap.add_argument("--blank", type=int, default=0, metavar="N",
                    help="NEGATIVE CONTROL: delete every candidate within N of "
                         "the truth, so the estimator must answer off a grid "
                         "that cannot hold the right one. The peak must "
                         "collapse; on spread7 an offset fit answered a "
                         "truthless grid with a LARGER margin, which is how a "
                         "margin is shown to be worthless.")
    ap.add_argument("--score-all", action="store_true",
                    help="after locating the bias on --indices, refit the "
                         "shared offset and score the weight at EVERY one of "
                         "the 784 probed indices, at that one bias. Two stages "
                         "because the bias search costs O(biases x weights x "
                         "indices) and the final scoring costs one bias.")
    ap.add_argument("--dump", metavar="PATH",
                    help="with --score-all, store the recovered weights as "
                         "JSON (index -> weight) plus PATH.meta.json")
    ap.add_argument("--center", type=int, default=0,
                    help="override the codegen centre, which is the ONLY thing "
                         "the fit takes from the victim. Any value in the same "
                         "512-class must give the same answer.")
    args = ap.parse_args()

    samples = tuple(int(v) for v in args.points.split(","))
    root = Path(args.data)
    target = HuskyMNIST()
    truth = target.truth()
    victim_bias = int(truth["corrected_bias"])
    weights_true = np.asarray(truth["weights"], dtype=np.int64)
    center = args.center or victim_bias
    print(f"campaign {args.tag}, {args.indices} indices from {args.start}, "
          f"|q| <= {args.qmax}, points {samples}")
    if args.center:
        same = (((-args.center) & ~0xFF) - ((-victim_bias) & ~0xFF)) % 512 == 0
        print(f"codegen centre overridden with {args.center} "
              f"(same 512-class as the truth: {same})")

    model, dense, n_cap = build_templates(root, args.tag, center, samples)
    inv = next(iter(model.values())).inverse
    print(f"{n_cap} captures kept, {len(model)} template classes")

    tvals = np.array(sorted(model), dtype=np.int64)
    lo, hi = int(tvals.min()), int(tvals.max())
    T = np.zeros((hi - lo + 1, len(samples)))
    have = np.zeros(hi - lo + 1, dtype=bool)
    for v in tvals:
        T[v - lo] = model[int(v)].mean
        have[v - lo] = True

    # Group means per index, on the INTERSECTION of stimulus values: two of the
    # 784 attack sets are missing one value, and indices scored on different
    # designs are not comparable - the common-support rule applied across
    # indices instead of across hypotheses.
    indices = list(range(args.start, 784,
                         max(1, 784 // args.indices)))[:args.indices]
    raw = []
    for i in indices:
        col, qs, _ = capture_columns(root / f"attack_i{i}", samples)
        keep = np.abs(qs) <= args.qmax
        col, qs = col[keep], qs[keep]
        if args.resample:
            rows = resample_within(qs, args.resample + i)
            col, qs = col[rows], qs[rows]
        raw.append((col, qs))
    # The design is the stimulus set MOST indices have, and an index missing
    # any of it is dropped rather than shrinking the design for everybody: two
    # of the 784 sets lack one value, and intersecting would have cost that
    # value's leverage at all the others. Indices scored on different designs
    # would not be comparable, which is the common-support rule applied across
    # indices instead of across hypotheses.
    from collections import Counter
    design = Counter(tuple(sorted(set(q.tolist()))) for _c, q in raw)
    uq = np.array(design.most_common(1)[0][0], dtype=np.int64)
    usable = [(i, c, q) for (i, (c, q)) in zip(indices, raw)
              if set(uq.tolist()) <= set(q.tolist())]
    if len(usable) < len(indices):
        print(f"   dropped {len(indices) - len(usable)} index(es) missing a "
              f"stimulus value of the design")
    indices = [i for i, _c, _q in usable]
    M = np.stack([np.stack([c[q == v].mean(0) for v in uq])
                  for _i, c, q in usable])
    counts = np.array([[int((q == v).sum()) for v in uq]
                       for _i, _c, q in usable], dtype=np.float64)
    print(f"{len(indices)} attack sets, q = {uq.tolist()}, "
          f"traces per value {int(counts.min())}-{int(counts.max())}")

    wrange = np.array([w for w in range(-128, 128) if w != 0], dtype=np.int64)
    reach = 128 * int(np.abs(uq).max())
    bgrid = np.arange(min(dense) + reach, max(dense) - reach + 1,
                      dtype=np.int64)
    if not len(bgrid):
        raise SystemExit("the contiguous tiling is too narrow for this |q|")
    print(f"bias grid: {len(bgrid)} candidates "
          f"[{bgrid[0]}, {bgrid[-1]}], w = 0 excluded\n")

    total, best = profile_bias(M, counts, uq, T, have, lo, bgrid, wrange, inv)
    if args.blank:
        hidden = np.abs(bgrid - victim_bias) <= args.blank
        total[hidden] = -np.inf
        print(f"NEGATIVE CONTROL: {int(hidden.sum())} candidates within "
              f"{args.blank} of the truth deleted\n")

    finite = np.isfinite(total)
    order = np.argsort(np.where(finite, total, -np.inf))[::-1]
    print("top 8 biases:")
    for j in order[:8]:
        print(f"   {bgrid[j]:>8}  {total[j]:+.6f}  "
              f"{total[j] - total[order[0]]:+.6f}"
              + ("   <- truth" if bgrid[j] == victim_bias else ""))
    sd = float(np.std(total[finite]))
    gap = float(total[order[0]] - total[order[1]])
    print(f"\nprofile sd {sd:.6f}; best over runner-up {gap:+.6f} "
          f"= {gap / max(sd, 1e-12):.2f} sd")

    k = int(order[0])
    tru = weights_true[indices]
    print(f"\nrecovered bias {bgrid[k]} (truth {victim_bias}), "
          f"error {int(bgrid[k]) - victim_bias:+d}")
    if victim_bias in set(bgrid.tolist()):
        kt = int(np.flatnonzero(bgrid == victim_bias)[0])
        print(f"truth's bias ranked {int((total > total[kt]).sum()) + 1} "
              f"of {int(finite.sum())}")
        g = best[kt]
        print(f"weights at the TRUE bias:    {int((g == tru).sum())}/"
              f"{len(indices)} exact, mean |error| {np.abs(g - tru).mean():.2f}")
    g = best[k]
    print(f"weights at the WINNING bias: {int((g == tru).sum())}/"
          f"{len(indices)} exact, mean |error| {np.abs(g - tru).mean():.2f}")

    if args.score_all:
        b_hat = int(bgrid[k])
        print(f"\n--- every probed index at the recovered bias {b_hat} ---")
        allraw = []
        for i in range(784):
            col, qs, _ = capture_columns(root / f"attack_i{i}", samples)
            keep = np.abs(qs) <= args.qmax
            col, qs = col[keep], qs[keep]
            if args.resample:
                rows = resample_within(qs, args.resample + i)
                col, qs = col[rows], qs[rows]
            if set(uq.tolist()) <= set(qs.tolist()):
                allraw.append((i, col, qs))
        print(f"{len(allraw)} of 784 indices carry the design")
        Ma = np.stack([np.stack([c[q == v].mean(0) for v in uq])
                       for _i, c, q in allraw])
        ca = np.array([[int((q == v).sum()) for v in uq]
                       for _i, _c, q in allraw], dtype=np.float64)
        _t, ball = profile_bias(Ma, ca, uq, T, have, lo,
                                np.array([b_hat], dtype=np.int64), wrange, inv)
        got = ball[0]
        kept_idx = np.array([i for i, _c, _q in allraw])
        tr = weights_true[kept_idx]
        err = np.abs(got - tr)
        n = len(got)
        print(f"{int((err == 0).sum())}/{n} exact "
              f"({100 * (err == 0).mean():.1f}%), "
              f"{int((err <= 2).sum())} within +-2, "
              f"mean |error| {err.mean():.3f}, max {int(err.max())}")
        # Wilson interval, so the percentage is not reported bare
        ph = float((err == 0).mean())
        z = 1.96
        den = 1 + z * z / n
        mid = (ph + z * z / (2 * n)) / den
        half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        print(f"95% CI [{100 * (mid - half):.1f}, {100 * (mid + half):.1f}]")
        for lo_i, hi_i in ((0, 200), (200, 400), (400, 600), (600, 784)):
            m = (kept_idx >= lo_i) & (kept_idx < hi_i)
            if m.any():
                print(f"   indices {lo_i:>3}-{hi_i - 1:<3} "
                      f"{int((err[m] == 0).sum()):>3}/{int(m.sum()):<3} exact "
                      f"({100 * (err[m] == 0).mean():.0f}%)")
        if args.dump:
            # The answer, stored. Without this the percentages above were
            # printed, copied into prose, and could not be re-scored later.
            # Same index -> weight layout as spread7_recovered784*.json, so
            # evaluate_neuron.py reads it unchanged; the run's own settings go
            # in a sidecar next to it.
            dump = Path(args.dump)
            dump.write_text(json.dumps(
                {str(int(i)): int(w) for i, w in zip(kept_idx, got)}))
            dump.with_suffix(".meta.json").write_text(json.dumps({
                "campaign": args.tag, "data": str(args.data),
                "points": list(samples), "qmax": args.qmax,
                "resample_seed": args.resample,
                "attack_traces_max_per_index": int(counts.sum(1).max()),
                "stimulus_values": uq.tolist(),
                "bias_grid_candidates": int(len(bgrid)),
                "bias_grid_range": [int(bgrid[0]), int(bgrid[-1])],
                "recovered_bias": b_hat, "victim_bias": victim_bias,
                "margin_sd": gap / max(sd, 1e-12),
                "indices_scored": int(n),
                "exact": int((err == 0).sum())}, indent=1))
            print(f"stored {dump}")


if __name__ == "__main__":
    main()
