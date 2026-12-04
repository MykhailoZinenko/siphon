"""Cost, coverage and IDENTIFIABILITY of a swept-bias campaign, before board time.

The campaign fits one leakage curve shared by every flash plus one constant per
flash (bias_attack.align). That is a two-way layout, so profiling out the curve
leaves normal equations in the offsets whose matrix is a graph LAPLACIAN over
flashes, with edge weight

    W[k, l] = sum_v  n[k,v] * n[l,v] / N[v]

over the accumulator values v the two flashes share. Two consequences, both
exact and both free:

  rank       the system determines the offsets only if that graph is CONNECTED.
             The first pilot's flashes shared not one value, so the graph was 9
             isolated points, and lstsq quietly returned its minimum-norm
             answer with a 2e-5 residual. A design must be checked here, not in
             the scores.
  precision  sigma^2 * diag(pinv(L)) is the variance of each fitted offset, so
             a chain topology's random walk and a star's flat error are read
             off directly rather than argued about.

    venv/bin/python siphon/analysis/bias_design.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.targets.husky_mnist import HuskyMNIST, HOT_SPOT      # noqa: E402

TRACE_S = 0.0247          # measured per-trace cost on the Husky
FLASH_S = 20.0            # build + program + power cycle
NOISE = 0.0078            # per-trace sd at the post-loop points (notes/35)
SIGNAL = 0.0058           # sd of the leakage over values at 28480


def plan_values(center, reach, b_values, link_specs, per_class, link_per_class,
                step=512):
    """(flash bias -> {value: trace count}) for a candidate design."""
    high = (-center) & ~0xFF
    a_list = []
    k = 0
    while True:
        added = False
        for sign in (0,) if k == 0 else (1, -1):
            a = high + sign * step * k
            lo, hi = -(a + max(b_values)), -(a + min(b_values))
            if hi + 128 >= center - reach and lo - 128 <= center + reach:
                a_list.append(a)
                added = True
        if k and not added:
            break
        k += 1
        if k > 4096:
            raise RuntimeError("runaway")
    flashes = sorted({-(a + b) for a in set(a_list) for b in b_values})
    out = {}
    for b in flashes:
        counts = {}
        for q in range(-128, 128):                       # contiguous, weight 1
            counts[q + b] = counts.get(q + b, 0) + per_class
        for w_l, qs in link_specs:
            for q in qs:
                v = w_l * q + b
                counts[v] = counts.get(v, 0) + link_per_class
        out[b] = counts
    return out


def laplacian(per_flash):
    flashes = sorted(per_flash)
    n = len(flashes)
    totals = {}
    for b in flashes:
        for v, c in per_flash[b].items():
            totals[v] = totals.get(v, 0) + c
    L = np.zeros((n, n))
    for i, a in enumerate(flashes):
        for j, b in enumerate(flashes):
            if j <= i:
                continue
            shared = set(per_flash[a]) & set(per_flash[b])
            w = sum(per_flash[a][v] * per_flash[b][v] / totals[v] for v in shared)
            L[i, j] = L[j, i] = -w
    for i in range(n):
        L[i, i] = -L[i].sum()
    return flashes, L


def report(name, center, reach, b_values, link_specs, per_class, link_per_class,
           qs_attack):
    per_flash = plan_values(center, reach, b_values, link_specs,
                            per_class, link_per_class)
    flashes, L = laplacian(per_flash)
    n = len(flashes)
    # Connected components by breadth-first search on the edges themselves.
    # An eigenvalue threshold was used here first and reported every design as
    # connected: a chain of 65 weakly joined pairs has a Fiedler value far
    # below any fixed tolerance but is not zero, so the test could not tell a
    # weak link from no link. Count the components, do not infer them.
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            if L[i, j] != 0.0:
                adj[i].add(j)
                adj[j].add(i)
    seen, comps = set(), 0
    for start in range(n):
        if start in seen:
            continue
        comps += 1
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur] - seen)
    # offset precision with the gauge d[0] = 0
    sd = np.zeros(n)
    if comps == 1:
        inv = np.linalg.pinv(L[1:, 1:])
        sd[1:] = NOISE * np.sqrt(np.diag(inv))
    cov = set()
    for b in flashes:
        cov |= set(per_flash[b])
    dense = set()
    for b in flashes:
        dense |= set(range(b - 128, b + 128))
    span = range(min(dense), max(dense) + 1)
    holes = sum(1 for v in span if v not in dense)
    reach_q = 128 * max(abs(q) for q in qs_attack)
    lo_b, hi_b = min(dense) + reach_q, max(dense) - reach_q
    scorable = (sum(all((w * q + center) in cov for q in qs_attack)
                    for w in range(-128, 128))
                if lo_b <= center <= hi_b else 0)
    traces = sum(sum(c for c in per_flash[b].values()) for b in flashes)
    hours = (n * FLASH_S + traces * TRACE_S) / 3600

    print(f"\n{name}")
    print(f"  B per block {sorted(b_values)}, links "
          f"{[(w, len(q)) for w, q in link_specs]}, "
          f"{per_class}/class + {link_per_class}/link class")
    print(f"  {n} flashes, {traces} traces, {hours:.1f} h")
    print(f"  connected components: {comps}"
          + ("  <- OFFSETS NOT IDENTIFIABLE" if comps > 1 else "  (identifiable)"))
    print(f"  dense span [{min(dense)}, {max(dense)}], {holes} holes "
          f"({100 * holes / len(span):.2f}%), "
          f"{holes / (len(span) / 512):.1f} per 512")
    print(f"  bias searchable: [{lo_b}, {hi_b}] "
          f"(+-{min(center - lo_b, hi_b - center)} around the victim)")
    print(f"  weights fully covered at the victim's bias: {scorable} of 256")
    if comps == 1:
        print(f"  fitted offset sd: median {np.median(sd[1:]):.5f}, "
              f"max {sd.max():.5f}  (signal {SIGNAL}, "
              f"max/signal {sd.max() / SIGNAL:.2f})")
    return hours, comps, sd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=35)
    ap.add_argument("--link-per-class", type=int, default=8)
    args = ap.parse_args()
    t = HuskyMNIST()
    center = int(t.truth()["corrected_bias"])
    full = sorted(HOT_SPOT)
    narrow = [q for q in full if abs(q) <= 63]
    print(f"victim bias {center}")
    print(f"attack stimulus: full {full}\n                 narrow {narrow}")
    L = lambda w: (w, list(range(-128, 128)))

    report("AS PLANNED: B 255/0, link w=127, full stimulus",
           center, 16256, [255, 0], [(127, full)], args.per_class,
           args.per_class, full)
    report("B 255/3, link w=127 (B fixed, link not)",
           center, 16256, [255, 3], [(127, full)], args.per_class,
           args.per_class, full)
    report("B 255/3, link w=4, full stimulus",
           center, 16256, [255, 3], [L(4)], args.per_class,
           args.link_per_class, full)
    report("B 255/3, links w=4 and w=64, full stimulus",
           center, 16256, [255, 3], [L(4), L(64)], args.per_class,
           args.link_per_class, full)
    report("B 255/3, links w=4 and w=64, |q|<=63 stimulus",
           center, 8064, [255, 3], [L(4), L(64)], args.per_class,
           args.link_per_class, narrow)


if __name__ == "__main__":
    main()
