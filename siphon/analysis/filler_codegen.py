"""Does a DENSE weight array move the code the attack points sit in?

The post-loop points (28456-28613) are inside `acc + bias` and the Q31
requantisation, and notes/35 measured what happens when the instruction
sequence there differs between flashes: a level difference of 0.029, five
times the whole signal. The bias immediates were the known hazard. The
filler is a new one - 782 weights going from 0 to random changes `FC1_W`,
and if that moved the pool or the code, the dense-filler campaign would not
be comparable to anything.

Answer, measured: it does not. 76 instructions either way, all 76 encodings
identical, with 778 of 782 fillers nonzero. Rerun after any toolchain change.

    venv/bin/python siphon/analysis/filler_codegen.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from siphon.targets.husky_mnist import HuskyMNIST, FIRMWARE
from bias_screen import neuron_forward

target = HuskyMNIST()
BIAS = -82687                 # a pilot level, known codegen-compatible
INDEX, LINK, LINKW = 0, 1, 127

def weights(filler):
    if filler == "zero":
        w = {i: 0 for i in range(784)}
    else:
        fill = np.random.default_rng([0, 0xB1A5]).integers(-128, 128, 784)
        w = {i: int(v) for i, v in enumerate(fill)}
    w[INDEX], w[LINK] = 1, LINKW
    return w

bodies = {}
for filler in ("zero", "random"):
    w = weights(filler)
    nz = sum(1 for i, v in w.items() if i not in (INDEX, LINK) and v != 0)
    with target.flashed({"weights": w, "bias": BIAS}):
        target.build()
        bodies[filler] = neuron_forward(FIRMWARE / "network-CWHUSKY.lss")
    print(f"{filler:>7}: {nz} nonzero fillers, "
          f"{len(bodies[filler])} instructions in neuron_forward")

z, r = bodies["zero"], bodies["random"]
seq_z = [t.split()[0] for _, t in z]
seq_r = [t.split()[0] for _, t in r]
print(f"\nsame instruction count: {len(z) == len(r)}")
print(f"same mnemonic sequence: {seq_z == seq_r}")
same_enc = [a == b for (a, _), (b, _) in zip(z, r)]
print(f"identical encodings:   {sum(same_enc)} of {len(same_enc)}")
if not all(same_enc):
    print("\ndiffering instructions:")
    for i, ((ea, ta), (eb, tb)) in enumerate(zip(z, r)):
        if ea != eb:
            print(f"  [{i:>3}] zero  {ea:<12} {ta}")
            print(f"        random {eb:<12} {tb}")
print()
assert target.truth()["corrected_bias"]        # header restored and readable
live = FIRMWARE / "data.h"
print("data.h restored to pristine:",
      live.read_bytes() == (FIRMWARE / "data.h.pristine").read_bytes())
