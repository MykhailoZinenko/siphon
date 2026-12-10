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


def compatible(bias: int, center: int) -> bool:
    """Does this bias build the victim's own `neuron_forward` instructions?

    The constant is applied as `sub.w #A` then `subs #B`. Two conditions, both
    established by building at every candidate rather than reasoned from the
    encoding (notes/35):

      B in 2..255   At B = 0 the compiler drops the `subs` altogether and at
                    B = 1 it emits a second `sub.w` (77 instructions instead of
                    76). Either way every post-loop sample shifts, which is the
                    0.029 confound - five times the signal. B = 2 is the floor,
                    checked in two different blocks.
      A on the grid The only encodable Thumb-2 modified immediates in this
                    magnitude range are the 8-bit family starting at bit 9, so
                    valid `A` step by 512. Same `A` family, same instructions,
                    different `sub.w` immediate - a data-independent constant
                    that the per-flash offset fit removes.

    An earlier version of this gate admitted only the victim's own 256-wide
    block, which no swept campaign can live inside: it would have refused 16 of
    the first pilot's 18 flashes for the wrong reason.
    """
    b_low = (-bias) & 0xFF
    a_high = (-bias) & ~0xFF
    return 2 <= b_low <= 255 and (a_high - ((-center) & ~0xFF)) % 512 == 0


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


def align_dense(observations, n_captures: int):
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
    # REFUSE a system that does not determine the offsets. Without this the
    # pilot campaign fitted 8 free offsets from captures sharing NOT ONE value:
    # lstsq returned its minimum-norm answer, the offsets looked plausible
    # (sd 0.012-0.030) and the residual came out at 2e-5 because the model was
    # saturated - one free g(v) per value. A silent wrong answer, in the one
    # step the whole campaign design rests on. The offsets are identifiable
    # only when the flashes' value sets overlap, directly or through a chain.
    wanted = A.shape[1]
    rank = np.linalg.matrix_rank(A * w[:, None])
    if rank < wanted:
        raise SystemExit(
            f"alignment is UNDERDETERMINED: rank {rank} of {wanted} unknowns, "
            f"deficiency {wanted - rank}. The captures do not share enough "
            f"accumulator values to separate per-flash level from the shared "
            f"curve. Give the flashes overlapping tiles or link probes whose "
            f"weight divides the bias step.")
    solution, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    offsets = np.concatenate([[0.0], solution[len(values):]])
    curve = dict(zip(values, solution[:len(values)]))
    residual = A @ solution - y

    # Goodness of fit on the SHARED values only. The model has one free g(v)
    # per value, so at a value only one flash reaches it fits exactly and tells
    # us nothing: averaging the residual over all values dilutes it towards
    # zero and reports a 2e-5 "fit" for a model that was never tested. Only
    # values two or more flashes reach can contradict "the offset is one
    # constant per flash".
    seen = {}
    for k, v, _, _ in observations:
        seen.setdefault(v, set()).add(k)
    sharing = {v for v, ks in seen.items() if len(ks) > 1}
    mask = np.array([v in sharing for _, v, _, _ in observations])
    if mask.sum():
        rms = float(np.sqrt((residual[mask] ** 2 * w[mask] ** 2).sum()
                            / (w[mask] ** 2).sum()))
    else:
        rms = float("nan")
    return offsets, curve, rms, int(len(sharing)), int(mask.sum())



def align(observations, n_captures: int):
    """Split per-capture level from the shared leakage curve, per point.

    Same weighted least-squares fit as `align_dense` - mean[k, v] = g(v) + d[k]
    with d[0] = 0 as the gauge - solved in closed form instead of by a dense
    SVD. The curve has one free parameter per accumulator value, so with 4714
    values the dense design matrix is ~9700 x 4749 and `matrix_rank` plus
    `lstsq` cost about fifteen minutes of BLAS PER POINT: a six-point scoring
    run spent 1.5 h before printing anything.

    Profiling g out analytically leaves normal equations in the offsets alone,
    whose matrix is a GRAPH LAPLACIAN over flashes with edge weight
    sum_v n[k,v] n[l,v] / N[v] - the same object `analysis/bias_design.py`
    already uses to predict identifiability before board time. It is
    n_captures x n_captures, i.e. 18 x 18 here, so the solve is instant and
    identifiability is a component count rather than a rank of a 4749-column
    matrix. Counting components is also the stricter test: a chain of weakly
    joined pairs has a Fiedler value below any fixed tolerance but is still
    connected, and conversely a numerically borderline rank can hide a genuine
    split.

    Checked against `align_dense` on the pilot campaign and on synthetic
    designs: offsets and residual agree to ~1e-12, and the rank refusal fires
    on exactly the same designs. See scratchpad/align_check.py.
    """
    # Aggregate duplicate (flash, value) rows: two captures of the same flash
    # (its contiguous tile and its link probe) can reach the same accumulator
    # value, and they are one unknown.
    agg = {}
    for k, v, mean, count in observations:
        s, c = agg.get((k, v), (0.0, 0.0))
        agg[(k, v)] = (s + mean * count, c + count)
    keys = list(agg)
    ks = np.array([k for k, _ in keys], dtype=np.int64)
    values = sorted({v for _, v in keys})
    index = {v: i for i, v in enumerate(values)}
    vi = np.array([index[v] for _, v in keys], dtype=np.int64)
    n = np.array([agg[key][1] for key in keys], dtype=float)
    y = np.array([agg[key][0] for key in keys], dtype=float) / n

    nv = np.bincount(vi, weights=n, minlength=len(values))
    p = n / nv[vi]
    sy = np.bincount(vi, weights=n * y, minlength=len(values))
    rhs = (np.bincount(ks, weights=n * y, minlength=n_captures)
           - np.bincount(ks, weights=p * sy[vi], minlength=n_captures))

    L = np.zeros((n_captures, n_captures))
    order = np.argsort(vi, kind="stable")
    bounds = np.searchsorted(vi[order], np.arange(len(values) + 1))
    for i in range(len(values)):
        idx = order[bounds[i]:bounds[i + 1]]
        if len(idx) == 0:
            continue
        nn, kk = n[idx], ks[idx]
        L[kk, kk] += nn
        np.add.at(L, (kk[:, None], kk[None, :]), -np.outer(nn, nn) / nv[i])

    # Connectivity, by union-find over the Laplacian's off-diagonal support.
    # This is the check that the pilot needed and the dense rank test got
    # right only by accident: nine flashes sharing not one value gave rank
    # 2412 of 2420, deficiency exactly 8 - one per free offset.
    parent = list(range(n_captures))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(*np.nonzero(~np.isclose(L, 0.0))):
        if a != b:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    components = len({find(a) for a in range(n_captures)})
    if components > 1:
        raise SystemExit(
            f"alignment is UNDERDETERMINED: the flashes fall into "
            f"{components} groups that share no accumulator value, so "
            f"{components - 1} of the per-flash levels are free. The captures "
            f"do not share enough accumulator values to separate per-flash "
            f"level from the shared curve. Give the flashes overlapping tiles "
            f"or link probes whose weight divides the bias step.")

    d = np.zeros(n_captures)
    if n_captures > 1:
        d[1:] = np.linalg.solve(L[1:, 1:], rhs[1:])
    curve_arr = (sy - np.bincount(vi, weights=n * d[ks],
                                  minlength=len(values))) / nv
    curve = dict(zip(values, curve_arr))

    # Goodness of fit on the SHARED values only, over the ORIGINAL rows. The
    # model has one free g(v) per value, so at a value only one flash reaches
    # it fits exactly and tells us nothing: averaging over all values dilutes
    # the residual towards zero and reports a 2e-5 "fit" for a model that was
    # never tested.
    seen = {}
    for k, v, _, _ in observations:
        seen.setdefault(v, set()).add(k)
    sharing = {v for v, kk in seen.items() if len(kk) > 1}
    num = den = 0.0
    for k, v, mean, count in observations:
        if v in sharing:
            num += count * (curve[v] + d[k] - mean) ** 2
            den += count
    rms = float(np.sqrt(num / den)) if den else float("nan")
    n_obs = sum(1 for _, v, _, _ in observations if v in sharing)
    return d, curve, rms, int(len(sharing)), int(n_obs)


def resample_within(qs: np.ndarray, seed: int) -> np.ndarray:
    """Row indices of a bootstrap taken WITHIN each stimulus value.

    Resampling the pooled traces would let a draw lose a stimulus value
    outright, which changes the hypothesis set (a value fewer is a template
    class fewer, so coverage gating moves) rather than the evidence. Drawing
    inside each value keeps the campaign's stimulus design exactly and varies
    only which traces carry it.
    """
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(qs == v),
                                      int((qs == v).sum()), replace=True)
                           for v in np.unique(qs)])


def score_with_offset(model, acol, aqs, wrange, candidates, value_of,
                      fit: bool, min_values: int = 2):
    """Score (weight, bias) with ONE fitted level offset per point, or none.

    Measured on the pilot (scratchpad/transfer.py): at matched accumulator value
    the campaign and the attack flash sit at different levels - up to 0.0100 at
    sample 28492 against a signal of 0.005 - while the value-DEPENDENT part of
    that difference is only ~0.001-0.002 once both sides' class-mean noise is
    taken out. So the difference is mostly one constant per point, the scorer
    used to assume it was zero, and a small |w| could absorb part of it by
    sliding the bias. That is why w = 0 won, and won harder as points were added.

    The offset is a property of the attack flash, not of the hypothesis, so it is
    a profile-likelihood nuisance: with a covariance shared by every template the
    minimiser is just the count-weighted mean residual, whatever the covariance
    is. Unlike the spread7 accumulator-offset fit this one cannot change which
    template classes a hypothesis needs, so it cannot buy coverage.

    One hypothesis is lost: `w = 0` maps every stimulus to a single accumulator
    value, so a free offset fits it EXACTLY and it would always win. A hypothesis
    predicting no variation across stimulus is untestable once the level is free,
    so it is excluded rather than scored - and that is a real limitation to
    report, not a trick: this scorer cannot recover a zero weight.

    `min_values=2` is that exclusion in general form, not a special case for
    `w = 0`: ANY (weight, bias) pair whose stimulus set collapses to a single
    accumulator value is equally absorbable by the free offset, whatever
    produced the collapse - a weight of zero is simply the one way it happens
    on this target, since the stimulus range is symmetric about zero and no
    other weight maps every probed q to one value.
    """
    inv = next(iter(model.values())).inverse
    uq, inverse = np.unique(aqs, return_inverse=True)
    sums = np.zeros((len(uq), acol.shape[1]))
    np.add.at(sums, inverse, acol)
    counts = np.bincount(inverse, minlength=len(uq)).astype(float)
    means = sums / counts[:, None]

    out, gated = {}, 0
    for w in wrange:
        for b in candidates:
            vals = [int(value_of(w, int(q), b)) for q in uq]
            if any(v not in model for v in vals):
                gated += 1
                continue
            if len(set(vals)) < min_values:
                gated += 1
                continue
            d = means - np.stack([model[v].mean for v in vals])
            if fit:
                d = d - (counts[:, None] * d).sum(0) / counts.sum()
            quad = np.einsum("vi,ij,vj->v", d, inv, d)
            out[(w, b)] = float(-0.5 * (counts * quad).sum())
    return out, gated

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", action="append", required=True,
                    help="campaign tag, i.e. data/bias_<tag>; repeatable")
    ap.add_argument("--index", type=int, default=0, help="victim index to attack")
    ap.add_argument("--data", default="siphon/data")
    ap.add_argument("--fit-attack-offset", action="store_true",
                    help="fit one level offset per point for the ATTACK flash, "
                         "as a profile-likelihood nuisance. Costs the w = 0 "
                         "hypothesis, which a free offset fits exactly.")
    ap.add_argument("--dump-offsets", default="",
                    help="write the fitted per-flash offsets to this .npz, to "
                         "test whether they are a function of the bias")
    ap.add_argument("--attack", default="",
                    help="attack-set directory, when it does not live beside "
                         "the campaign under --data (a second data root keeps "
                         "a fresh capture away from the committed one)")
    ap.add_argument("--points", default=",".join(str(p) for p in POINTS))
    ap.add_argument("--qmax", type=int, default=0,
                    help="restrict the attack to |q| <= this. Needed when the "
                         "campaign tiles less than 128*max|q| around the bias")
    ap.add_argument("--traces", type=int, default=0)
    ap.add_argument("--no-align", action="store_true",
                    help="skip the per-capture offset fit, to show what it buys")
    ap.add_argument("--allow-incompatible", action="store_true",
                    help="keep captures whose bias changes the instruction count")
    ap.add_argument("--self-test", type=int, default=0, metavar="BIAS",
                    help="CONTROL, no board time: hold out traces from the "
                         "flash at this bias and attack them instead of the "
                         "victim. Truth becomes (w=+1, b=BIAS). Same campaign, "
                         "same scorer, same session - so a failure here is the "
                         "design or the scorer, and a success says the only "
                         "thing left between it and the victim is the capture "
                         "session.")
    ap.add_argument("--self-test-traces", type=int, default=8,
                    help="held-out traces per stimulus value for --self-test")
    ap.add_argument("--self-test-link", action="store_true",
                    help="hold out the LINK probe instead of the contiguous "
                         "tile, so the held-out truth is w = +127 rather than "
                         "w = +1. The unit weight is the least discriminable "
                         "case there is - the accumulator barely moves - so a "
                         "unit-weight self-test says nothing about a victim "
                         "weight of 17.")
    ap.add_argument("--resample", type=int, default=0, metavar="SEED",
                    help="bootstrap the ATTACK traces with this seed, to test "
                         "whether an answer survives resampling. Three times "
                         "on this project a cherry-picked configuration looked "
                         "like progress and dissolved under resampling, so no "
                         "single configuration is believed without it.")
    ap.add_argument("--fix-bias", type=int, default=0, metavar="B",
                    help="DIAGNOSTIC: score the weight with the bias GIVEN as "
                         "B instead of searched. This is the notes/27 setting "
                         "- a campaign that carries the victim's bias - and it "
                         "separates two failures that look alike: a weight the "
                         "templates cannot resolve, and a weight the free bias "
                         "grid absorbs. Pass the truth to answer the first "
                         "question; it is NOT a blind attack.")
    ap.add_argument("--wmax", type=int, default=128,
                    help="POWER TEST: restrict the weight hypotheses to "
                         "|w| <= this. It also shrinks the bias grid's reach to "
                         "wmax*max|q|, which is what lets a narrow tiling be "
                         "scored at full stimulus range. A restricted field is "
                         "NOT a recovery - it drops the far competitors, which "
                         "are the easy ones - so report it only as a contrast "
                         "between stimulus ranges at a FIXED hypothesis set.")
    args = ap.parse_args()

    samples = tuple(int(v) for v in args.points.split(","))
    root = Path(args.data)
    target = HuskyMNIST()
    truth = target.truth()
    victim_bias = int(truth["corrected_bias"])
    victim_weight = int(truth["weights"][args.index])
    print(f"victim: w[{args.index}] = {victim_weight}, bias = {victim_bias}")
    print(f"compatible biases: B in 2..255 on the victim's 512-step A grid")
    print(f"points: {samples}\n")

    captures = [c for tag in args.tag for c in find_captures(root, tag)]
    kept, dropped = [], []
    for bias, folder, is_link in captures:
        if not args.allow_incompatible and not compatible(bias, victim_bias):
            dropped.append((bias, folder.name))
            continue
        kept.append((bias, folder, is_link))
    print(f"{len(kept)} captures kept, {len(dropped)} refused for codegen")
    for bias, name in dropped:
        print(f"   refused {name}: bias {bias} (B={(-bias) & 0xFF}) "
                  f"builds different code")
    if not kept:
        raise SystemExit("no usable captures")

    # ---- per-capture, per-value means at the points -----------------------
    holdout = None
    if args.self_test:
        if not any(b == args.self_test and link == args.self_test_link
                   for b, _, link in kept):
            raise SystemExit(f"--self-test {args.self_test}: no "
                             f"{'link' if args.self_test_link else 'unit-weight'} "
                             f"capture at that bias among the kept ones")
        victim_bias = args.self_test
        victim_weight = 127 if args.self_test_link else 1
        print(f"SELF-TEST: truth becomes w = +1, bias = {victim_bias}\n")

    per_capture = []
    for n, (bias, folder, is_link) in enumerate(kept):
        col, qs, stamp = capture_columns(folder, samples)
        if args.self_test and bias == args.self_test \
                and is_link == args.self_test_link:
            # one held-out block per stimulus value, taken from the FRONT so the
            # choice cannot be tuned; the rest profiles as usual.
            # Match the real attack set's stimulus exactly, or the control is
            # not comparable: the campaign probes q contiguously over -128..127,
            # and a holdout carrying |q| = 127 forces reach = 16256, which no
            # pilot tiling can give a bias grid for.
            want = sorted(set(int(v) for v in (
                qs if args.self_test_link else np.atleast_1d(np.loadtxt(
                    root / f"attack_i{args.index}" / "inputs.txt",
                    dtype=np.int64)))))
            if args.qmax:
                want = [v for v in want if abs(v) <= args.qmax]
            take = np.zeros(len(qs), dtype=bool)
            for v in want:
                rows = np.flatnonzero(qs == v)[:args.self_test_traces]
                take[rows] = True
            holdout = (col[take], qs[take])
            col, qs = col[~take], qs[~take]
            print(f"   held out {int(take.sum())} traces of {len(take)} from "
                  f"{folder.name}, {len(np.unique(holdout[1]))} values")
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
    # Pooled within-class noise at each point, and the typical class size.
    # Both are needed to say whether the alignment residual is noise or model
    # error; without them a residual is just a number.
    noise_sd = np.zeros(len(samples))
    class_sizes = []
    ss, nn = np.zeros(len(samples)), 0
    for bias, name, weight, values, col, stats in per_capture:
        for v, (mean, count) in stats.items():
            class_sizes.append(count)
            if count > 1:
                rows = col[values == v]
                ss += ((rows - mean) ** 2).sum(0)
                nn += count - 1
    noise_sd = np.sqrt(ss / max(nn, 1))
    per_class_median = float(np.median(class_sizes))
    print(f"\nwithin-class noise sd at the points: "
          f"{', '.join(f'{v:.5f}' for v in noise_sd)}; "
          f"median class {per_class_median:.0f} traces")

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
            d, _, resid, n_shared, n_obs = align(obs, len(flashes))
            for k in range(len(per_capture)):
                offsets[k, j] = d[group[k]]
            # Judged against the noise on the class means themselves. If the
            # offset really is one constant per flash, the residual on shared
            # values can be no smaller and should be no larger: a residual
            # well above this says the level difference depends on the
            # accumulator value, and no per-flash constant can remove it.
            expect = noise_sd[j] / np.sqrt(per_class_median)
            print(f"   sample {s}: offsets [{d.min():+.4f}, {d.max():+.4f}], "
                  f"sd {d.std():.5f}")
            print(f"      fit on {n_shared} shared values "
                  f"({n_obs} observations): rms {resid:.5f} against "
                  f"{expect:.5f} expected from noise "
                  f"(ratio {resid / max(expect, 1e-12):.2f})")
        if args.dump_offsets:
            np.savez(args.dump_offsets, biases=np.array(flashes),
                     offsets=np.array([offsets[[group.index(i)
                                                for i in range(len(flashes))][k]]
                                       for k in range(len(flashes))]),
                     samples=np.array(samples))
            print(f"   offsets written to {args.dump_offsets}")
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
    if holdout is not None:
        acol, aqs = holdout
        print("attack set: the held-out traces (same session, same flash)")
    else:
        attack = Path(args.attack) if args.attack \
            else root / f"attack_i{args.index}"
        if not attack.exists():
            raise SystemExit(f"{attack} not found")
        acol, aqs, astamp = capture_columns(attack, samples)
    if args.qmax:
        keep = np.abs(aqs) <= args.qmax
        acol, aqs = acol[keep], aqs[keep]
    if args.traces:
        acol, aqs = acol[:args.traces], aqs[:args.traces]
    if args.resample:
        rows = resample_within(aqs, args.resample)
        acol, aqs = acol[rows], aqs[rows]
        print(f"RESAMPLED attack traces, seed {args.resample} "
              f"(within stimulus value, with replacement)")
    print(f"attack: {len(aqs)} traces, q = {sorted(set(aqs.tolist()))}")

    # ---- the bias grid ----------------------------------------------------
    # Bounded by the CONTIGUOUS tiles, not by everything covered. The link
    # probes reach +-16129 but only on a sparse lattice, and a candidate out
    # there keeps a handful of lucky classes while the honest candidates keep
    # hundreds - which is how the spread7 offset fit returned +600 with a
    # LARGER margin than the truth and 0/20 correct. Judge candidates on
    # comparable evidence or not at all.
    reach = args.wmax * int(np.abs(aqs).max())
    dense = sorted({v for bias, _, weight, _, _, stats in per_capture
                    if weight == 1 for v in stats})
    lo_b, hi_b = min(dense) + reach, max(dense) - reach
    candidates = [b for b in range(lo_b, hi_b + 1)]
    print(f"dense (unit-weight) coverage: [{min(dense)}, {max(dense)}], "
          f"reach {reach}")
    if args.fix_bias:
        if args.fix_bias not in candidates:
            print(f"   NOTE: --fix-bias {args.fix_bias} lies outside the "
                  f"tiling's own grid [{lo_b}, {hi_b}]")
        candidates = [args.fix_bias]
        print(f"BIAS GIVEN, not searched: {args.fix_bias} "
              f"(diagnostic, not a blind attack)")
    print(f"bias candidates: {len(candidates)}"
          + (f"  [{candidates[0]}, {candidates[-1]}]" if candidates else ""))
    if not candidates:
        raise SystemExit("the contiguous tiling is too narrow for this |q|; "
                         "lower --qmax or tile a wider range")
    if victim_bias not in candidates:
        print(f"   NOTE: the victim's bias {victim_bias} is NOT among them, so "
              f"the truth cannot be returned")

    # How many of the 256 weights each candidate can actually score. A
    # candidate with far fewer is being judged on easier evidence; the count is
    # printed for the winner and for the truth so that can never pass unseen.
    covered_set = set(covered)
    qs_u = sorted(set(int(q) for q in aqs))
    wrange = tuple(range(-args.wmax, args.wmax + 1)) if args.wmax < 128 \
        else tuple(range(-128, 128))
    def full_weights(b):
        return sum(all((w * q + b) in covered_set for q in qs_u)
                   for w in wrange)
    at_truth = full_weights(victim_bias) if victim_bias in candidates else 0
    print(f"weights fully covered at the victim's bias: {at_truth} "
          f"of {len(wrange)}")

    if args.fit_attack_offset:
        ranking, gated = score_with_offset(model, acol, aqs, wrange,
                                           candidates, target.value, fit=True)
        plain, _ = score_with_offset(model, acol, aqs, wrange,
                                     candidates, target.value, fit=False)
        if not ranking:
            raise SystemExit("no hypothesis survived coverage")
        (bw, bb), _ = max(ranking.items(), key=lambda kv: kv[1])
        order = sorted(ranking.items(), key=lambda kv: -kv[1])
        print(f"\nATTACK-FLASH OFFSET FITTED (one level per point, w = 0 "
              f"excluded as untestable)")
        print(f"recovered weight {bw:+d} (truth {victim_weight:+d}), "
              f"bias {bb} (truth {victim_bias})")
        print(f"weights fully covered at the winning bias: "
              f"{full_weights(int(bb))} of {len(wrange)} "
              f"(truth's bias: {at_truth})")
        print(f"gated {gated} of {len(wrange) * len(candidates)} "
              f"(weight, bias) pairs")
        (pw, pb), _ = max(plain.items(), key=lambda kv: kv[1])
        print(f"same scorer WITHOUT the offset fit: {pw:+d}, bias {pb}")
    else:
        method.rest_candidates = tuple(candidates)
        # Relies on TemplateAttack.score's default min_coverage = 0.9
        # (core/methods/templates.py), the same unexplained round number as
        # joint.score's: below it a hypothesis can be judged on a smaller,
        # easier slice of the traces than its competitors; above it a
        # hypothesis missing one structurally unreachable class (see
        # capture_plan.blocked_levels, 3 of every 512 bias-tiled values) is
        # gated out even though it is otherwise well supported.
        got = method.score(model, acol, aqs, wrange,
                           target.value, pois=pois, truth=victim_weight)
        order = sorted(got.ranking.items(), key=lambda kv: -kv[1])
        print(f"\nrecovered weight {got.secret:+d} (truth {victim_weight:+d}), "
              f"bias {got.rest} (truth {victim_bias})")
        print(f"weights fully covered at the winning bias: "
              f"{full_weights(int(got.rest))} of {len(wrange)} "
              f"(truth's bias: {at_truth})")
        print(f"considered {got.considered} weights of {got.offered} offered, "
              f"gated {got.offered - got.considered}, "
              f"traces used {got.traces_used}")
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
