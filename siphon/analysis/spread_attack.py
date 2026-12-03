"""Score a victim's weights against a one-flash `spread` campaign.

The campaign flashed 784 weights of our own choosing, once, and moved the probe
instead of the flash: with the inputs zeroed, probing index j leaves `W[j]*q` in
the accumulator from iteration j to the end of the loop, so every template class
comes from the same flash. Nothing of the victim is used but the architecture.

Usage (tag, then flags):

    venv/bin/python siphon/analysis/spread_attack.py spread7 \
        --setup mnist-tail --points 12 --spacing 8 --floor 28400 \
        --indices 0:784:20 --dump recovered.json

Memory: captures are memory-mapped and only the POI columns are ever copied.
A 128-capture campaign materialised as float64 is 7.5 GB and has taken this
machine down twice (CLAUDE.md, "Analysis scripts must slice POI columns").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.core import dataset, poi                                  # noqa: E402
from siphon.core.provenance import Stamp                              # noqa: E402
from siphon.core.methods import methods as method_registry            # noqa: E402
from siphon.setup import Setup                                        # noqa: E402


def capture_columns(folder, columns):
    """One capture, POI columns only. The mapped array is never copied whole."""
    mapped, xs = dataset.load_capture(folder, mmap=True)
    out = np.array(mapped[:, list(columns)], dtype=np.float64)
    del mapped
    return out, xs


def pick_points(profile, count, spacing, lo, hi):
    """Greedy top-`count` samples at least `spacing` apart, inside [lo, hi)."""
    usable = profile.copy()
    usable[:max(0, lo)] = -np.inf
    usable[max(0, hi):] = -np.inf
    chosen = []
    while len(chosen) < count:
        best = int(usable.argmax())
        if not np.isfinite(usable[best]):
            break
        chosen.append(best)
        usable[max(0, best - spacing):best + spacing + 1] = -np.inf
    return sorted(chosen)


def parse_indices(spec, limit=784):
    if ":" in spec:
        parts = [int(v) if v else None for v in spec.split(":")]
        start = parts[0] or 0
        stop = parts[1] if len(parts) > 1 and parts[1] is not None else limit
        step = parts[2] if len(parts) > 2 and parts[2] else 1
        return list(range(start, stop, step))
    return [int(v) for v in spec.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag", help="campaign tag, i.e. data/spread_<tag>")
    ap.add_argument("--setup", default="mnist-tail",
                    help="setup whose device offset the campaign was captured at")
    ap.add_argument("--points", type=int, default=12)
    ap.add_argument("--spacing", type=int, default=8)
    ap.add_argument("--floor", type=int, default=28400,
                    help="lowest ABSOLUTE sample a point may use. Points must "
                         "follow the last probed iteration, and the magnitude of "
                         "the accumulator leaks after the loop, not inside it.")
    ap.add_argument("--ceil", type=int, default=28800)
    ap.add_argument("--indices", default="0:784:20", help="e.g. 0:784:20 or 0,80,160")
    ap.add_argument("--traces", type=int, default=0, help="attack traces, 0 = all")
    ap.add_argument("--qmin", type=int, default=0,
                    help="keep only attack traces with |q| >= this. A template is "
                         "keyed on w*q: at |q|=1 adjacent weights are one apart, "
                         "at |q|=127 they are 127 apart.")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="resamples of the PROFILING set, the only confidence "
                         "signal that needs no ground truth")
    ap.add_argument("--dump", help="write the recovered weights here as JSON")
    ap.add_argument("--rule", default="snr", choices=("snr", "resolution"),
                    help="how points are ranked. 'snr' is SNR over the "
                         "intermediate, which on this target prefers a one-bit "
                         "rounding branch. 'resolution' ranks by adjacent-class "
                         "separation over the noise, which is what telling v "
                         "from v+1 actually requires.")
    ap.add_argument("--refit", action="store_true",
                    help="two passes. Score once, then use the recovered weights "
                         "to label the attack traces by class and regress each "
                         "point's campaign template mean on the attack mean for "
                         "the classes they share, giving a per-point affine map "
                         "from the victim's device into the campaign's. Uses no "
                         "ground truth: the labels come from the first pass. This "
                         "is what pooled spread matching cannot do, because the "
                         "two devices see different distributions of weights.")
    ap.add_argument("--match-spread", action="store_true",
                    help="affinely match each point's attack distribution to the "
                         "campaign's, per point, using pooled mean and standard "
                         "deviation over ALL attacked indices. Needs no ground "
                         "truth, so an adversary has it. Measured motivation: two "
                         "campaigns match the victim's leakage curve at r=0.9998 "
                         "in shape and differ only in spread, by 2%% and 8%%, and "
                         "the 8%% one recovers 8/40 where the 2%% one gets 33/40.")
    ap.add_argument("--gain-grid", metavar="LO:HI:STEP",
                    help="fit a shared GAIN between the campaign device and the "
                         "victim, e.g. 0.85:1.20:0.01. Measured: two campaigns "
                         "match the victim's leakage-vs-value curve at r=0.9998 "
                         "in shape but differ in spread by 2%% and 8%%, and the "
                         "8%% one recovers 8/40 where the 2%% one recovers 33/40. "
                         "The templates transfer in form; only the scale is off, "
                         "and like the offset it is one number for the device.")
    ap.add_argument("--at", help="use these ABSOLUTE samples as the points, "
                         "instead of searching. Lets one campaign be scored at "
                         "another's points, which separates a difference in the "
                         "data from a difference in point selection.")
    ap.add_argument("--per-value", type=int, default=0,
                    help="keep only this many probed indices per distinct weight "
                         "value. One position per value makes the weight and the "
                         "iteration that loads it one-to-one, so 'depends on my "
                         "weight' and 'depends on which index was probed' become "
                         "the same quantity. Use it to measure that effect inside "
                         "a single campaign.")
    ap.add_argument("--rest-grid", metavar="LO:HI:STEP",
                    help="treat the accumulator offset as UNKNOWN and fit it from "
                         "this grid, scoring pairs (weight, offset) instead of "
                         "weights alone. The only difference between the victim's "
                         "device and an adversary's is the bias constant, which "
                         "enters the accumulator as a pure additive shift, so a "
                         "fit over this grid is what removes the assumption that "
                         "the campaign carries the victim's bias.")
    ap.add_argument("--shared-offset", action="store_true",
                    help="with --rest-grid, the offset is ONE number for the "
                         "device, not one per weight: pick the candidate that "
                         "maximises the total likelihood over every attacked "
                         "index, then read the weights off at that candidate. "
                         "Fitting it per index lets a spurious offset mimic a "
                         "shift in the weight; sharing it cannot.")
    ap.add_argument("--also", action="append", default=[], metavar="TAG:SETUP",
                    help="fit templates from this campaign as well, e.g. "
                         "mid11:mnist-mid. Points are chosen on the primary "
                         "campaign and then sliced at the same ABSOLUTE samples "
                         "in each extra one, which is what its own frame offset "
                         "is recorded for. The bootstrap says the templates are "
                         "the noisy part, so pooling two independent weight sets "
                         "is the lever the measurements point at.")
    args = ap.parse_args()

    setup = Setup.load(args.setup)
    device, target, _ = setup.build()
    offset = int(device.offset or 0)
    truth = np.array(target.truth()["weights"])
    root = setup.data_root

    found = dataset.spread_captures(root, args.tag)
    if args.per_value:
        kept, seen = [], {}
        for index, value, folder in found:
            if seen.get(value, 0) < args.per_value:
                seen[value] = seen.get(value, 0) + 1
                kept.append((index, value, folder))
        print(f"keeping {args.per_value} position(s) per value: "
              f"{len(found)} -> {len(kept)} captures")
        found = kept
    print(f"campaign spread_{args.tag}: {len(found)} probed indices, "
          f"{len({v for _, v, _ in found})} distinct weights, "
          f"indices {found[0][0]}..{found[-1][0]}, frame offset {offset}")

    # Pooled SNR over v. On the 128-flash campaigns this was confounded with the
    # flash (a class lived in one capture only); with one flash it is not.
    import hashlib
    fingerprint = hashlib.sha256(
        ("|".join(str(f) for _, _, f in found)
         + Path(poi.__file__).read_text()).encode()).hexdigest()[:12]
    cache = root / f"spread_{args.tag}" / f"{args.rule}_profile_{fingerprint}.npy"
    if cache.exists():
        profile = np.load(cache)
    else:
        traces, inputs, weights = [], [], []
        for _, value, folder in found:
            t, x = dataset.load_capture(folder, mmap=True)
            traces.append(t)
            inputs.append(x)
            weights.append(value)
        if args.rule == "resolution":
            profile = poi.resolution_profile(traces, inputs, weights, min_class=8)
        else:
            profile = poi.leak_profile(traces, inputs, weights, min_class=8)
        del traces
        np.save(cache, profile)
    print(f"{args.rule} profile: max {profile.max():.3f} at absolute "
          f"{int(profile.argmax()) + offset}")

    if args.at:
        chosen = sorted({int(v) - offset for v in args.at.split(",")})
        if min(chosen) < 0 or max(chosen) >= len(profile):
            raise SystemExit(f"--at falls outside this campaign's frame "
                             f"[{offset}, {offset + len(profile)})")
    else:
        chosen = pick_points(profile, args.points, args.spacing,
                             args.floor - offset, args.ceil - offset)
    if not chosen:
        raise SystemExit(f"no samples in [{args.floor}, {args.ceil}) for this frame")
    print(f"{len(chosen)} points, absolute {[c + offset for c in chosen]}")
    print(f"  {args.rule} there: {[round(float(profile[c]), 3) for c in chosen]}")

    cols, xs, ws = [], [], []
    for _, value, folder in found:
        c, x = capture_columns(folder, chosen)
        cols.append(c)
        xs.append(x)
        ws.append(value)
    for spec in args.also:
        tag = spec.partition(":")[0]
        extra = dataset.spread_captures(root, tag)
        # The offset is read from the capture's own stamp. Taking it from a setup
        # name on the command line silently pools templates from the wrong part
        # of the trace: `--also mid11:mnist-tail` would have sliced absolute
        # 19456 as if it were 28456, with no error. The stamp is recorded for
        # exactly this reason, so it is read rather than remembered.
        stamps = {Stamp.read(f).extra.get("offset") for _, _, f in extra}
        if len(stamps) != 1 or None in stamps:
            raise SystemExit(f"{tag}: captures disagree on their frame offset "
                             f"({stamps}); refusing to pool them")
        other_offset = int(stamps.pop())
        width = np.load(extra[0][2] / "traces.npy", mmap_mode="r").shape[1]
        wanted = [c + offset - other_offset for c in chosen]
        if min(wanted) < 0 or max(wanted) >= width:
            raise SystemExit(
                f"{tag} holds absolute [{other_offset}, {other_offset + width}); "
                f"it cannot supply samples "
                f"[{min(chosen) + offset}, {max(chosen) + offset}]")
        for _, value, folder in extra:
            c, x = capture_columns(folder, wanted)
            cols.append(c)
            xs.append(x)
            ws.append(value)
        print(f"  + spread_{tag}: {len(extra)} captures, stamped offset "
              f"{other_offset}, {len({v for _, v, _ in extra})} distinct weights")
    ws = np.array(ws)

    method = method_registry.get("templates-product")
    method.pooled, method.min_class = True, 8
    if args.rest_grid:
        lo, hi, step = (int(v) for v in args.rest_grid.split(":"))
        grid = tuple(range(lo, hi + 1, step))
        method.rest_mode = "sum"
        method.rest_candidates = grid
        print(f"offset fitted from {len(grid)} candidates: "
              f"{grid[0]}..{grid[-1]} step {step}")
    sub = list(range(len(chosen)))
    units = {u.id[0]: u for u in target.units()}
    model = method.fit(cols, xs, ws, sub, value_of=target.value)
    print(f"templates: {len(model)} classes from {len(cols)} captures, "
          f"{sum(len(c) for c in cols)} traces\n")
    # the campaign's own centre at each point: the gain is applied about it, so
    # that a gain of 1 is exactly the untransformed attack trace
    pooled = np.concatenate(cols)
    centre = pooled.mean(axis=0)
    camp_sd = pooled.std(axis=0)
    del pooled

    def attack(index, mdl, gain=1.0):
        folder = root / f"attack_i{index}"
        if not (folder / "traces.npy").exists():
            return None
        acols, ax = capture_columns(folder, [c + offset for c in chosen])
        if args.qmin:
            keep = np.abs(ax) >= args.qmin
            acols, ax = acols[keep], ax[keep]
        if args.traces:
            acols, ax = acols[:args.traces], ax[:args.traces]
        if not len(ax):
            return None
        if match is not None:
            if args.refit:
                acols = acols * match[1] + _icept
            else:
                acols = centre + (acols - match[0]) * match[1]
        if gain != 1.0:
            acols = centre + (acols - centre) / gain
        got = method.score(mdl, acols, ax, units[index].hypotheses, target.value,
                           unit=units[index], pois=sub, truth=int(truth[index]))
        order = sorted(got.ranking.items(), key=lambda kv: -kv[1])
        rank = next((n for n, ((s, _), _) in enumerate(order, 1)
                     if s == int(truth[index])), None)
        return got, rank, len(ax)

    probe = parse_indices(args.indices)

    match = None
    if args.refit:
        first = {}
        for index in probe:
            result = attack(index, model)
            if result is not None:
                first[index] = int(result[0].secret)
        # per-class, per-point mean of the ATTACK traces, labelled by pass one
        tot, cnt = {}, {}
        for index, guess in first.items():
            acols, ax = capture_columns(root / f"attack_i{index}",
                                        [c + offset for c in chosen])
            # the same filters scoring applies, or the map is fitted on traces
            # the attack never uses
            if args.qmin:
                keep = np.abs(ax) >= args.qmin
                acols, ax = acols[keep], ax[keep]
            if args.traces:
                acols, ax = acols[:args.traces], ax[:args.traces]
            for row, q in zip(acols, ax):
                v = int(guess) * int(q)
                tot[v] = tot.get(v, np.zeros(len(chosen))) + row
                cnt[v] = cnt.get(v, 0) + 1
        shared_cls = [v for v in tot if v in model and cnt[v] >= 8]
        if len(shared_cls) < 8:
            raise SystemExit("too few shared classes to refit the affine map")
        A = np.array([tot[v] / cnt[v] for v in shared_cls])        # attack means
        B = np.array([model[v].mean for v in shared_cls])          # campaign means
        w8 = np.array([cnt[v] for v in shared_cls], dtype=float)
        slope = np.empty(len(chosen)); icept = np.empty(len(chosen))
        for j in range(len(chosen)):
            x_, y_ = A[:, j], B[:, j]
            xm = np.average(x_, weights=w8); ym = np.average(y_, weights=w8)
            var = np.average((x_ - xm) ** 2, weights=w8)
            cov = np.average((x_ - xm) * (y_ - ym), weights=w8)
            slope[j] = cov / max(var, 1e-18)
            icept[j] = ym - slope[j] * xm
        print(f"refit on {len(shared_cls)} shared classes "
              f"({len(first)} indices from pass one)")
        print("   slope per point: " + "  ".join(f"{v:.3f}" for v in slope))
        match = (np.zeros(len(chosen)), slope)
        _icept = icept
        print()
    if args.match_spread:
        # pooled statistics of the attack side, over every attacked index
        acc = []
        for index in probe:
            folder = root / f"attack_i{index}"
            if (folder / "traces.npy").exists():
                acc.append(capture_columns(folder, [c + offset for c in chosen])[0])
        stack = np.concatenate(acc)
        atk_mean, atk_sd = stack.mean(axis=0), stack.std(axis=0)
        del stack, acc
        scale = camp_sd / np.maximum(atk_sd, 1e-12)
        match = (atk_mean, scale)
        print("per-point spread match (campaign sd / attack sd):")
        print("   " + "  ".join(f"{v:.3f}" for v in scale) + "\n")

    gain = 1.0
    if args.gain_grid:
        lo, hi, step = (float(v) for v in args.gain_grid.split(":"))
        grid, g = [], lo
        while g <= hi + 1e-9:
            grid.append(round(g, 4))
            g += step
        totals = {}
        for g in grid:
            total, seen, rows = 0.0, 0, 0
            for index in probe:
                result = attack(index, model, gain=g)
                if result is None:
                    continue
                total += max(result[0].ranking.values())
                rows += result[2]
                seen += 1
            # dividing deviations by g scales the density by g^-p per trace, and
            # the ranking is a per-trace MEAN of log-likelihoods, so the term is
            # -p*ln(g) per index. Omitting it prefers large g.
            totals[g] = total - seen * len(chosen) * np.log(g)
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        gain = ranked[0][0]
        print(f"gain shared over {len(probe)} indices: {gain:.4f} "
              f"(runner-up {ranked[1][0]:.4f}, total log-likelihood "
              f"{ranked[0][1] - ranked[1][1]:+.1f} better)\n")

    shared = None
    if args.shared_offset:
        if not args.rest_grid:
            raise SystemExit("--shared-offset needs --rest-grid")
        totals, seen = {}, 0
        for index in probe:
            result = attack(index, model, gain=gain)
            if result is None:
                continue
            seen += 1
            best = {}
            for (secret, rest), value in result[0].ranking.items():
                if rest not in best or value > best[rest]:
                    best[rest] = value
            for rest, value in best.items():
                totals[rest] = totals.get(rest, 0.0) + value
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        shared = ranked[0][0]
        spread = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 0.0
        print(f"offset shared over {seen} indices: {shared:+d} "
              f"(runner-up {ranked[1][0]:+d}, total log-likelihood "
              f"{spread:+.1f} better)")
        # Pass two. Scoring a wide grid makes the common support the traces
        # usable by every (weight, offset) pair, which judges each hypothesis on
        # fewer traces and costs accuracy for a reason that has nothing to do
        # with the device. With the offset now fitted, pin it and re-score.
        method.rest_candidates = (shared,)
        print(f"re-scoring with the offset fitted to {shared:+d}\n")

    print(f"{'index':>6} {'truth':>6} {'got':>6} {'rank':>6} {'scored':>9} {'atk':>5}")
    recovered, exact, near, total = {}, 0, 0, 0
    for index in probe:
        result = attack(index, model, gain=gain)
        if result is None:
            continue
        got, rank, used = result

        recovered[str(index)] = int(got.secret)
        total += 1
        exact += got.secret == int(truth[index])
        near += abs(got.secret - int(truth[index])) <= 2
        extra = f"  offset {got.rest:+d}" if got.rest is not None else ""
        print(f"{index:6d} {int(truth[index]):+6d} {got.secret:+6d} {str(rank):>6} "
              f"{got.considered:>4}/{got.offered:<4} {used:>5}{extra}")
    print(f"\n{exact}/{total} exact, {near}/{total} within +-2")

    if args.dump:
        Path(args.dump).write_text(json.dumps(recovered))
        print(f"wrote {len(recovered)} weights to {args.dump}")

    rng = np.random.default_rng(0)
    for draw in range(args.bootstrap):
        pick = rng.integers(0, len(cols), len(cols))
        boot = method.fit([cols[p] for p in pick], [xs[p] for p in pick],
                          ws[pick], sub, value_of=target.value)
        hits = sum(1 for i in probe
                   if (r := attack(i, boot, gain=gain)) and r[0].secret == int(truth[i]))
        print(f"bootstrap {draw + 1}: {hits}/{total} exact")


if __name__ == "__main__":
    main()
