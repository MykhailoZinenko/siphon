"""Do two bias-swept captures agree at equal accumulator value?

This is the gate on the whole swept-bias campaign (capture_plan.bias_plan). The
campaign profiles on an attacker-owned device at biases of its own choosing and
scores the victim with the pair (weight, bias) as the hypothesis. That only works
if the leakage at the chosen points is a function of `acc + b` and not of the
flashed constant separately.

Every number below has a control, because each one of them has been misread once:

  reliability   split-half within a capture, Spearman-Brown corrected. Without it
                a correlation of ~0 cannot be told from an underpowered test: at
                3 traces per value NO post-loop sample is reliable, and the first
                run of this comparison read that noise as "the premise fails".
  disattenuated across-capture correlation divided by sqrt(rel_A * rel_B). The
                raw figure is capped by the noise, so 0.86 against a ceiling of
                0.82 is full agreement, not partial.
  DC offset     the mean difference on shared values. Correlation is computed on
                CENTRED curves and is blind to it, which is how a level shift of
                5x the signal survived the first premise check.
  residual      what is left after removing that offset. If it is small the
                captures differ by a constant and overlapping tiles can align
                them; if it is the size of the signal they do not.

Two confounds are checked rather than assumed:

  codegen       the bias is loaded from the literal pool, and some values change
                the pool layout (-82695 and -82759 do, -82567 and -82503 do not).
                A pair that mixes the two differs in instruction encoding as well
                as in bias, and the two cannot be separated. `--check-codegen`
                rebuilds both and refuses a mixed pair.
  stimulus order  ascending q makes trace index monotone in the value, so
                measurement drift becomes a smooth fake leak that resets per
                capture. bias_plan shuffles; this script warns if a capture's
                inputs are sorted.

    venv/bin/python siphon/analysis/bias_transfer.py \
        data/bias_clean/b-82567 data/bias_clean/b-82503
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.core import dataset                                       # noqa: E402
from siphon.core.provenance import Stamp                              # noqa: E402

LOOP_END = 248 + 784 * 36          # 28472; the 36-sample periodicity stops here
TRIGGER_END = 28692


def load(folder: Path):
    stamp = Stamp.read(folder)
    if stamp is None:
        raise SystemExit(f"{folder} has no stamp")
    bias = stamp.extra["flash"].get("bias")
    if bias is None:
        raise SystemExit(f"{folder} was not flashed with a bias")
    offset = int(stamp.extra.get("offset") or 0)
    traces, qs = dataset.load_capture(folder, mmap=True)
    traces = np.asarray(traces, dtype=np.float64)
    if list(qs) == sorted(qs):
        print(f"  WARNING {folder.name}: inputs are sorted, so drift is "
              f"indistinguishable from leakage")
    return traces, np.asarray(qs) + int(bias), int(bias), offset


def curve(traces, values, order, half=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for v in order:
        rows = np.flatnonzero(values == v)
        if half is not None:
            p = rng.permutation(rows)
            cut = len(rows) // 2
            rows = p[:cut] if half == 0 else p[cut:]
        out.append(traces[rows].mean(0))
    return np.stack(out)


def corr(A, B):
    A0, B0 = A - A.mean(0), B - B.mean(0)
    return (A0 * B0).sum(0) / (np.sqrt((A0 ** 2).sum(0) * (B0 ** 2).sum(0)) + 1e-18)


def reliability(traces, values, order, splits=8):
    rs = [corr(curve(traces, values, order, 0, s),
               curve(traces, values, order, 1, s)) for s in range(splits)]
    r = np.mean(rs, axis=0)
    return np.clip(2 * r / (1 + r), -1, 1)       # half-length -> full length


SYMBOL = re.compile(r"^[0-9a-f]{6,8} <[^>]+>:")


def codegen_differs(biases) -> bool:
    """Rebuild at each bias and compare neuron_forward's instruction sequence.

    Scoped to the function by symbol: a regex that runs past it also picks up
    every later function, and those move whenever the literal pool changes size,
    which is not what we are asking about. The operands at `sub.w`/`subs` are
    expected to differ - that is the bias. An extra instruction is not.
    """
    from siphon.targets.husky_mnist import HuskyMNIST, FIRMWARE
    target = HuskyMNIST()
    listing = FIRMWARE / "network-CWHUSKY.lss"
    seen = []
    for bias in biases:
        with target.flashed({"weights": {0: 1}, "bias": int(bias)}):
            target.build()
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
                        out.append(parts[2].strip().split()[0])
            seen.append("|".join(out))
    return len(set(seen)) > 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--rel-floor", type=float, default=0.6)
    ap.add_argument("--check-codegen", action="store_true",
                    help="rebuild at both biases and refuse a pair whose "
                         "literal-pool layout differs")
    args = ap.parse_args()

    tA, vA, bA, offA = load(Path(args.a))
    tB, vB, bB, offB = load(Path(args.b))
    if offA != offB:
        raise SystemExit(f"frame offsets differ ({offA} vs {offB}); a cropped "
                         f"frame is comparable only through that number")
    print(f"bias {bA} vs {bB}  (difference {bB - bA:+d}), frame offset {offA}")

    if args.check_codegen:
        if codegen_differs((bA, bB)):
            raise SystemExit("REFUSED: the two biases build different code "
                             "(literal-pool layout), so a level difference "
                             "cannot be attributed to the bias value")
        print("codegen: neuron_forward identical at both biases")

    shared = np.intersect1d(np.unique(vA), np.unique(vB))
    if len(shared) < 16:
        raise SystemExit(f"only {len(shared)} shared values; the tiles must "
                         f"overlap for this comparison to mean anything")
    SA = curve(tA, vA, shared)
    SB = curve(tB, vB, shared)
    rA = reliability(tA, vA, shared)
    rB = reliability(tB, vB, shared)
    across = corr(SA, SB)
    print(f"{len(shared)} shared accumulator values "
          f"[{shared.min()}, {shared.max()}]\n")

    samples = np.arange(SA.shape[1]) + offA
    for name, lo, hi in (("POST-LOOP", LOOP_END, TRIGGER_END),
                         ("IN-LOOP (control, must NOT transfer)", offA, LOOP_END)):
        keep = (samples >= lo) & (samples < hi)
        idx = np.flatnonzero(keep & (rA > args.rel_floor) & (rB > args.rel_floor))
        print(f"{name}: {len(idx)} of {keep.sum()} samples reliable in both")
        if not len(idx):
            print()
            continue
        print(f"{'sample':>7} {'rel_A':>6} {'rel_B':>6} {'signal':>8} "
              f"{'across':>7} {'disatt':>7} {'DC':>9} {'resid/sig':>9}")
        dis, dcs, rat = [], [], []
        for i in sorted(idx, key=lambda j: -(rA[j] * rB[j]))[:12]:
            d = across[i] / np.sqrt(rA[i] * rB[i])
            diff = SB[:, i] - SA[:, i]
            sig = SA[:, i].std()
            resid = (diff - diff.mean()).std()
            dis.append(d); dcs.append(diff.mean()); rat.append(resid / (sig + 1e-18))
            print(f"{samples[i]:>7} {rA[i]:>6.3f} {rB[i]:>6.3f} {sig:>8.5f} "
                  f"{across[i]:>+7.3f} {np.clip(d, -2, 2):>+7.3f} "
                  f"{diff.mean():>+9.4f} {resid / (sig + 1e-18):>9.2f}")
        print(f"  median disattenuated {np.median(dis):+.3f} | "
              f"median |DC| {np.median(np.abs(dcs)):.4f} | "
              f"median resid/signal {np.median(rat):.2f}\n")

    print("Read it this way. Disattenuated near +1 with |DC| small compared to the")
    print("signal means the leakage is a function of acc + b and the campaign is")
    print("sound. Disattenuated near +1 with a LARGE DC means the flashed constant")
    print("shifts the level, which overlapping tiles can still align out. A low")
    print("disattenuated figure with residual at the size of the signal means the")
    print("curves genuinely differ and no alignment will rescue it.")


if __name__ == "__main__":
    main()
