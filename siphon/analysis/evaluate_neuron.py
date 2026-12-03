"""What the recovered neuron computes, against what the victim computes.

Parameter accuracy is not the claim; behavioural agreement is. So the neuron is
run forward with the firmware's own arithmetic - bias, Q31 requantisation with
ties to even, the rectifying clamp and the int8 saturation, transcribed from
firmware/husky/network.c - on stimuli drawn like real ones.

Exact agreement of the output byte is a harsh summary for a 784-input layer:
784 small weight errors accumulate, and the distance in output codes describes
the reconstruction better. Both are reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from siphon.setup import Setup                                        # noqa: E402


def forward(weights, xs, bias, m0, shift, zero_point):
    """Transcribed from firmware/husky/network.c::neuron_forward().

    The output zero point is NOT optional. Omitting it was a real error here:
    it moved the reconstruction's output by 128 codes and made the behavioural
    agreement look far worse than it is. With it, this model reproduces all four
    of the reference implementation's documented answers exactly, which is the
    check that caught the mistake.
    """
    """The firmware's neuron_forward(), vectorised over rows of `xs`."""
    acc = xs.astype(np.int64) @ weights.astype(np.int64) + bias
    product = acc * np.int64(m0)
    bits = 31 - shift
    sign = np.where(product < 0, -1, 1)
    absolute = np.abs(product)
    whole = absolute >> bits
    remainder = absolute & ((np.int64(1) << bits) - 1)
    half = np.int64(1) << (bits - 1)
    whole = whole + ((remainder > half) | ((remainder == half) & (whole & 1)))
    code = sign * whole + zero_point
    code = np.maximum(code, zero_point)
    return np.clip(code, -128, 127)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recovered", help="JSON mapping index -> weight")
    ap.add_argument("--setup", default="mnist-tail")
    ap.add_argument("--inputs", type=int, default=20000)
    args = ap.parse_args()

    setup = Setup.load(args.setup)
    _, target, _ = setup.build()
    t = target.truth()
    true_w = np.array(t["weights"], dtype=np.int64)
    image = np.array(t["fixed_input"], dtype=np.int64)
    bias, m0, shift = t["corrected_bias"], t["requant_q31"], t["requant_shift"]
    from siphon.targets import cheader
    from siphon.targets.husky_mnist import PRISTINE
    zero_point = cheader.read_define(PRISTINE, "HUSKY_FC1_OUTPUT_ZP")

    got = json.loads(Path(args.recovered).read_text())
    rec = true_w.copy()
    have = [i for i in range(len(true_w)) if str(i) in got]
    for i in have:
        rec[i] = got[str(i)]
    err = rec[have] - true_w[have]
    print(f"{len(have)} of {len(true_w)} weights recovered")
    print(f"  exact {int((err == 0).sum())} ({100 * (err == 0).mean():.1f}%), "
          f"within +-1 {int((abs(err) <= 1).sum())}, "
          f"within +-2 {int((abs(err) <= 2).sum())}")
    print(f"  mean |error| {abs(err).mean():.3f}, max {int(abs(err).max())}, "
          f"signed sum {int(err.sum())}")

    code_span = 2 ** (31 - shift) // m0
    rng = np.random.default_rng(0)
    cases = (("stimuli drawn like the victim's own image",
              np.array([rng.permutation(image) for _ in range(args.inputs)])),
             ("uniform int8 stimuli",
              rng.integers(-128, 128, (args.inputs, len(true_w)))))
    for name, xs in cases:
        a = forward(true_w, xs, bias, m0, shift, zero_point)
        b = forward(rec, xs, bias, m0, shift, zero_point)
        acc_t = xs.astype(np.int64) @ true_w + bias
        acc_r = xs.astype(np.int64) @ rec + bias
        print(f"\n{name}:")
        print(f"  output agreement {100 * (a == b).mean():.2f}%  "
              f"mean |delta| {abs(a - b).mean():.3f} codes, max {int(abs(a-b).max())}")
        print(f"  accumulator mean |error| {abs(acc_t - acc_r).mean():.0f}, "
              f"one output code spans {code_span}")
        print(f"  saturated at -128: truth {100*(a==-128).mean():.1f}%, "
              f"recovered {100*(b==-128).mean():.1f}%")
    a = forward(true_w, image[None, :], bias, m0, shift, zero_point)
    b = forward(rec, image[None, :], bias, m0, shift, zero_point)
    print(f"\nthe victim's own image: truth {int(a[0])}, recovered {int(b[0])}")


if __name__ == "__main__":
    main()
