"""Does the post-loop leakage depend on `acc + b` alone? Two flashes, 5 minutes.

The swept-bias campaign (notes/29 on the CW-Lite) assumes that a template built
on an attacker-owned device at a flashed bias `b_c` matches a victim at `b_v`
whenever the two produce the same accumulator value. That is the whole premise,
and nothing on disk can test it: every MNIST capture ever taken used the
victim's bias.

The test. With the inputs zeroed and a single unit weight at the probed index,
the post-loop input is exactly

    acc + b = q + b_c

so flashing `b_c = b_v + S` and probing `q - S` reproduces the victim's values
one for one. If the leakage is a function of that value, the two
leakage-vs-value curves coincide; if it carries the flashed constant separately,
they do not. Either answer is worth 5 minutes of board time against the ~1 h
campaign it gates.

It also verifies the frame offset the campaign needs, against `attack_i0`, which
was captured at full frame - a cropped frame is comparable to a full one only
through that number (CLAUDE.md).

    venv/bin/python siphon/analysis/bias_premise_check.py --out data/biascheck
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.core import dataset                                       # noqa: E402
from siphon.core.provenance import Stamp                              # noqa: E402
from siphon.devices.base import Probe                                 # noqa: E402
from siphon.devices.husky import Husky                                # noqa: E402
from siphon.targets.husky_mnist import HuskyMNIST, INPUTS             # noqa: E402

# The post-loop window: `acc += bias` and the Q31 requantisation. The points
# that carried the magnitude in the 93.4% run were 28456-28613.
OFFSET, SAMPLES = 28300, 600
INDEX = 0                      # probed index; post-loop points are index-independent
SHIFT = 64                     # bias offset between the two flashes


def probes(index: int, qs: list[int]) -> list[Probe]:
    payload = bytes((index & 0xFF, (index >> 8) & 0xFF))
    return [Probe(scmd=q & 0xFF, payload=payload) for q in qs]


def capture_set(capture_one, qs: list[int], samples: int):
    waves = np.empty((len(qs), samples), dtype=np.float32)
    for i, probe in enumerate(probes(INDEX, qs)):
        wave, _ = capture_one(probe)
        waves[i] = wave[:samples]
    return waves


def write(folder: Path, waves, qs, flash, device, target, firmware):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "traces.npy", waves)
    (folder / "inputs.txt").write_text("".join(f"{q}\n" for q in qs))
    Stamp(setup="mnist-postloop", device=device.name, target=target.name,
          stage="profile", firmware=firmware, samples=waves.shape[1],
          traces=waves.shape[0],
          extra={"unit": [INDEX], "offset": device.offset,
                 "flash": {k: (dict(v) if isinstance(v, dict) else v)
                           for k, v in flash.items()}}).write(folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="siphon/data/biascheck")
    ap.add_argument("--per-class", type=int, default=20,
                    help="traces per accumulator value, per flash")
    ap.add_argument("--span", type=int, default=64,
                    help="q runs over [-span, span) on the victim-bias flash")
    args = ap.parse_args()

    root = Path(args.out)
    if root.exists():
        raise SystemExit(f"{root} exists; move it aside (never write into existing traces)")

    target = HuskyMNIST()
    victim_bias = target.truth()["corrected_bias"]
    device = Husky(samples=SAMPLES, offset=OFFSET)

    # Same accumulator values on both sides: q + b, with b shifted by SHIFT and
    # q shifted back by the same amount.
    base = list(range(-args.span, args.span))
    plans = [
        ("victim", victim_bias, base),
        ("shifted", victim_bias + SHIFT, [q - SHIFT for q in base]),
    ]
    # one unit weight at the probed index, every other weight zero: ours, so the
    # campaign uses nothing of the victim's weights
    weights = {i: (1 if i == INDEX else 0) for i in range(INPUTS)}

    qs_align = [1, 3, 7, 15, 31, 63, 127, -1, -3, -7, -15, -31, -63, -127] * 3

    print(f"victim bias {victim_bias}, window [{OFFSET}, {OFFSET + SAMPLES})")
    with device.connected(print) as flash:
        # --- alignment: pristine firmware, same probes as attack_i0 ---------
        hex_path = target.build()
        firmware = target.firmware_digest()
        capture_one = flash(hex_path)
        target.prepare(capture_one)
        waves = capture_set(capture_one, qs_align, SAMPLES)
        write(root / "align", waves, qs_align, {}, device, target, firmware)
        print(f"alignment set captured: {waves.shape}")

        # --- the two bias flashes -------------------------------------------
        for name, bias, qs in plans:
            assert all(-128 <= q <= 127 for q in qs), (name, min(qs), max(qs))
            full = [q for q in qs for _ in range(args.per_class)]
            assignment = {"weights": weights, "bias": bias}
            with target.flashed(assignment):
                hex_path = target.build()
                firmware = target.firmware_digest()
                capture_one = flash(hex_path)
                target.prepare(capture_one)
            expected = target.expected_digest(assignment)
            if firmware != expected:
                raise SystemExit(f"{name}: flashed digest {firmware} != expected {expected}")
            waves = capture_set(capture_one, full, SAMPLES)
            write(root / name, waves, full, assignment, device, target, firmware)
            print(f"{name:>8}: bias {bias:>8}, {waves.shape[0]} traces, digest {firmware}")

    analyse(root, victim_bias)


def analyse(root: Path, victim_bias: int):
    print()
    # --- frame alignment against the full-frame attack set ------------------
    ours, _ = dataset.load_capture(root / "align", mmap=True)
    ref, _ = dataset.load_capture(Path("siphon/data/attack_i0"), mmap=True)
    a = np.asarray(ours, dtype=np.float64).mean(0)
    b = np.asarray(ref[:, OFFSET:OFFSET + SAMPLES], dtype=np.float64).mean(0)
    for lag in (-2, -1, 0, 1, 2):
        x = a[2:-2]
        y = b[2 + lag:len(b) - 2 + lag]
        r = np.corrcoef(x, y)[0, 1]
        print(f"frame alignment, lag {lag:+d}: corr {r:+.4f}" + ("   <- expected peak" if lag == 0 else ""))

    # --- the premise: same value, same leakage? ----------------------------
    curves = {}
    for name, bias in (("victim", victim_bias), ("shifted", victim_bias + SHIFT)):
        traces, qs = dataset.load_capture(root / name, mmap=True)
        traces = np.asarray(traces, dtype=np.float64)
        values = np.asarray(qs) + bias
        order = np.unique(values)
        curves[name] = (order, np.stack([traces[values == v].mean(0) for v in order]))

    (va, ca), (vb, cb) = curves["victim"], curves["shifted"]
    shared = np.intersect1d(va, vb)
    ia = np.searchsorted(va, shared)
    ib = np.searchsorted(vb, shared)
    print(f"\n{len(shared)} accumulator values produced by BOTH flashes")

    # per sample, correlate the two leakage-vs-value curves
    A, B = ca[ia], cb[ib]
    A0, B0 = A - A.mean(0), B - B.mean(0)
    num = (A0 * B0).sum(0)
    den = np.sqrt((A0 ** 2).sum(0) * (B0 ** 2).sum(0)) + 1e-18
    corr = num / den
    # a sample only has a curve worth correlating if it varies with the value
    spread = A.std(0)
    strong = np.argsort(-spread)[:20]
    print(f"top-20 value-responsive samples (by spread on the victim-bias flash):")
    print(f"  absolute samples : {sorted(OFFSET + s for s in strong)}")
    print(f"  curve corr victim vs shifted: median {np.median(corr[strong]):+.4f}, "
          f"min {corr[strong].min():+.4f}, max {corr[strong].max():+.4f}")
    print(f"  slope (shifted/victim)      : "
          f"median {np.median((B0[:, strong] * A0[:, strong]).sum(0) / (A0[:, strong] ** 2).sum(0)):+.4f}")
    print()
    print("PREMISE HOLDS if those correlations are near +1: the leakage is a")
    print("function of acc + b, so a clone's flashed bias can stand in for the")
    print("victim's. Near 0 means the campaign cannot work and should not run.")


if __name__ == "__main__":
    main()
