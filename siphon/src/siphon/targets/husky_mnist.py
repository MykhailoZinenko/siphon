# MNIST FC1 neuron 0, signed int8, 784 inputs, on the Husky's SAM4S.
#
# Firmware is Xiaolu Hou's reference implementation (SCA_on_QNN), MODIFIED:
# it adds the 'z' command that zeroes the input vector and the input_base
# override used to probe one index. The MAC loop is instruction-identical to
# her listing, which `doctor` checks against the committed reference
# disassembly, so do not describe the binary as unmodified.
# Verified against her known answers on 16.11.2026: (q,index)->output of
# (0,747)->-87, (127,747)->-91, (-1,732)->-81, (0,0)->-84, and sum(w*x) = 290414
# plus corrected bias -82631 = 207783 = her REFERENCE_ACC_INT32.
#
# Leak structure. The compiler fuses the multiply:
#     smlabb r2, ip, r0, r2        once per iteration, 784 times
# so the product w*x never exists as a value and nothing can be keyed on it -
# the same situation as the CW-Lite net, which is why the method is forced rather
# than chosen. What does exist is the running accumulator. At a point inside
# iteration k the register holds
#     acc_k = sum_{j<=k} w_j x_j
# so for the unit at index i and any k >= i that is  w_i * q + rest, with rest
# constant in q. Unlike the CW-Lite net the bias and the Q31 requantisation are
# applied AFTER the loop, so in-loop points carry no bias and no scale - the two
# things that forced the CW-Lite campaign to match the victim (notes/27).
#
# One output code spans 2^43 / 1873603618 ~ 4694 in acc, so the firmware's own
# reply bounds `rest` to about that - useful, because `rest` is of order 1e5 here
# against -56..56 on the CW-Lite net.
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.spec import Region, Stimuli, Unit
from ..devices.base import Probe
from . import cheader
from .base import affine_value, targets

FIRMWARE = Path(__file__).resolve().parents[2].parent / "firmware" / "husky"
HEADER = FIRMWARE / "data.h"
# The parameters as the victim runs them. A campaign patches data.h, so an
# attack set - always captured pristine - must be scored against this copy,
# never against whatever the header happens to hold right now.
PRISTINE = FIRMWARE / "data.h.pristine"
HEX = FIRMWARE / "network-CWHUSKY.hex"
TOOLCHAIN = (Path.home() / "Developer/toolchains"
             / "arm-gnu-toolchain-14.2.rel1-darwin-arm64-arm-none-eabi" / "bin")

WEIGHTS = "husky_fc1_neuron0_weight_int8"
FIXED_INPUT = "husky_fixed_input_int8"
# The post-loop constants, patchable so that a campaign need not carry the
# victim's own. See HuskyMNIST.flashed().
DEFINES = {
    "bias": "HUSKY_FC1_CORRECTED_BIAS_INT32",
    "requant_q31": "HUSKY_FC1_REQUANT_Q31",
    "requant_shift": "HUSKY_FC1_REQUANT_SHIFT",
}
INPUTS = 784

# Loop timing, measured on this unit at adc_mul=4 and corrected 04.12.2026.
# The trigger wraps all of neuron_forward(), so it covers the 784 MACs AND the
# bias add, the Q31 requantisation and the ReLU. Dividing the 28692 trigger
# samples by 784 therefore spreads the post-loop work across the loop and gives
# 36.6, which is impossible: 248 + 784*36.6 = 28942 exceeds the trigger.
#
# The two landmarks that fix it, neither of them inferred from the other:
#   248  iteration 0. Before it the trace cannot depend on the varied input at
#        all, so SNR sits at the noise floor (0.06) until 248 and jumps to 4.
#   36   samples per MAC, from the spike spacing (median gap 36.0 over 747
#        detected leak events), confirmed independently from the repeating
#        pattern in the trace.
# So the loop ends at 248 + 784*36 = 28472 and the post-loop work is the
# remaining 220 samples, not the ~1700 the old arithmetic implied.
LOOP_START = 248
SAMPLES_PER_MAC = 36
LOOP_END = LOOP_START + INPUTS * SAMPLES_PER_MAC      # 28472
TRIGGER_END = 28700

# A point of interest may sit past the loop: the accumulator value survives
# into the post-loop `acc + bias` and requantisation window, and that is where
# the working point sets for both headline results live (28456-28613). So the
# searchable span runs to the end of the trigger, not to LOOP_END - but note
# the high-SNR samples out there leak the `remainder > half` BRANCH, one bit,
# while the accumulator value itself only leaks in-loop at SNR 2-7.
LOOP_SPAN = (0, TRIGGER_END)

# 14 values, geometric in magnitude so the leak is graded in |w*q| rather
# than only in its sign (notes/26), and few enough that each template class
# gets ~36 traces out of 500.
HOT_SPOT = (-127, -63, -31, -15, -7, -3, -1, 1, 3, 7, 15, 31, 63, 127)


@dataclass
class HuskyMNIST:
    """MNIST FC1 neuron 0: 784 signed-int8 weights, int32 accumulator."""
    name: str = "husky_mnist"
    device: str = "husky"
    # -128..127 is the real range; a campaign flashes the non-negative half and
    # takes the sign of the product from the sign of q.
    hypotheses: tuple[int, ...] = field(
        default_factory=lambda: tuple(range(-128, 128))
    )
    # Feed an all-zero image so the accumulator holds ONLY the probed product.
    # An int8 input of 0 contributes nothing, and a real attacker supplies whole
    # images, so this is the realistic setting - and it is what the CW-Lite hot
    # spot did (nine of ten inputs zeroed), which is why that attack saw
    # acc = w*x with nothing else in it.
    zero_inputs: bool = True

    # --- firmware -------------------------------------------------------
    def toolchain(self) -> str:
        """The compiler this target builds with.

        Not just "whatever is on PATH": homebrew's arm-none-eabi-gcc compiles but
        ships no newlib, so <stdint.h> fails. Arm's own toolchain is used when it
        is present, and `doctor` checks this same binary rather than the default.
        """
        local = TOOLCHAIN / "arm-none-eabi-gcc"
        return str(local) if local.exists() else "arm-none-eabi-gcc"

    def build(self) -> Path:
        env = dict(os.environ)
        if TOOLCHAIN.exists():
            env["PATH"] = f"{TOOLCHAIN}:{env['PATH']}"
        result = subprocess.run(["make", "PLATFORM=CWHUSKY"], cwd=FIRMWARE,
                                env=env, capture_output=True, text=True)
        if result.returncode != 0 or not HEX.exists():
            raise RuntimeError(f"firmware build failed:\n{result.stdout[-2000:]}")
        return HEX

    @contextmanager
    def flashed(self, assignment: dict):
        """Patch data.h for a campaign capture; the header is always restored.

        `assignment` may set `weights` (index -> value), `fixed_input`
        (index -> value), and the post-loop constants `bias`, `requant_q31` and
        `requant_shift`. Nothing else of the victim is touched.

        The post-loop constants matter for the threat model. The bias is added
        and the requantisation applied AFTER the loop, so in-loop points carry
        neither, but the points that carry the accumulator's MAGNITUDE are in
        the requantisation itself. A campaign that leaves these at the victim's
        values is therefore assuming three numbers it should not have; patching
        them is what lets that assumption be tested rather than argued about.
        """
        with cheader.preserved(HEADER, note=f"flashing {assignment}"):
            if "weights" in assignment:
                values = cheader.read_array(HEADER, WEIGHTS)
                for index, value in assignment["weights"].items():
                    values[int(index)] = int(value)
                cheader.write_array(HEADER, WEIGHTS, values)
            if "fixed_input" in assignment:
                values = cheader.read_array(HEADER, FIXED_INPUT)
                for index, value in assignment["fixed_input"].items():
                    values[int(index)] = int(value)
                cheader.write_array(HEADER, FIXED_INPUT, values)
            for key, define in DEFINES.items():
                if key in assignment:
                    cheader.write_define(HEADER, define, int(assignment[key]))
            yield

    def prepare(self, capture):
        """Put the device in the input mode this target wants, after flashing."""
        if hasattr(capture, "send"):
            capture.send(Probe(cmd="z", scmd=1 if self.zero_inputs else 0,
                               payload=bytes((0,))))

    def reference_cases(self):
        """Her README's known answers: (scmd, payload, expected output).

        Reproduced on this unit 16.11.2026, all four exact.
        """
        def case(q, index, expected):
            return (q & 0xFF, bytes((index & 0xFF, (index >> 8) & 0xFF)), expected)
        return [case(0, 747, -87), case(127, 747, -91),
                case(-1, 732, -81), case(0, 0, -84)]

    def listings(self) -> tuple[Path, Path]:
        """Built and reference disassembly, for the codegen check."""
        return FIRMWARE / "network-CWHUSKY.lss", FIRMWARE / "network-CWHUSKY.lss.reference"

    def expected_digest(self, assignment: dict) -> str:
        """What data.h would hash to if `assignment` were applied to pristine.

        Lets a finished campaign be audited: a capture whose stamped digest does
        not match this was built from a header something else had modified.
        """
        import hashlib
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "data.h"
            shutil.copyfile(PRISTINE, scratch)
            for name, key in (("weights", WEIGHTS), ("fixed_input", FIXED_INPUT)):
                if name in assignment:
                    values = cheader.read_array(scratch, key)
                    for i, v in assignment[name].items():
                        values[int(i)] = int(v)
                    cheader.write_array(scratch, key, values)
            for key, define in DEFINES.items():
                if key in assignment:
                    cheader.write_define(scratch, define, int(assignment[key]))
            return hashlib.sha256(scratch.read_bytes()).hexdigest()[:16]

    def firmware_digest(self, live: bool = True) -> str:
        from ..core.provenance import digest
        return digest(HEADER if live else PRISTINE)

    def truth(self, live: bool = False) -> dict:
        """The victim's parameters. `live=True` reads what is flashed right now.

        Scoring uses the pristine copy by default: it is what the attack sets were
        captured under and a campaign cannot disturb it.
        """
        header = HEADER if live else PRISTINE
        if live:
            cheader.refuse_if_patched(HEADER)
        return {
            "weights": cheader.read_array(header, WEIGHTS),
            "fixed_input": cheader.read_array(header, FIXED_INPUT),
            "corrected_bias": cheader.read_define(header, "HUSKY_FC1_CORRECTED_BIAS_INT32"),
            "requant_q31": cheader.read_define(header, "HUSKY_FC1_REQUANT_Q31"),
            "requant_shift": cheader.read_define(header, "HUSKY_FC1_REQUANT_SHIFT"),
        }

    # --- probes ---------------------------------------------------------
    def units(self):
        return [Unit(id=(i,), label=f"w[{i}]", hypotheses=self.hypotheses)
                for i in range(INPUTS)]

    def probes(self, unit, count: int, rng):
        """Vary the input at this index; everything else stays at the fixed image.

        `q` is drawn from HOT_SPOT, a small magnitude-graded set, not uniformly
        from -128..127. A template is one Gaussian per value of `w*q`, so the
        number of distinct `q` sets the number of template classes and therefore
        how many traces each one gets. Measured the hard way: uniform `q` gave
        8570 classes with a median of 5 traces each, so every hypothesis except
        w = 0 was scored on singular covariances and w = 0 won every time. The
        CW-Lite campaign used 14 distinct inputs for exactly this reason.
        """
        index, = unit.id
        xs = [int(rng.choice(HOT_SPOT)) for _ in range(count)]
        probes = [Probe(scmd=x & 0xFF, payload=bytes((index & 0xFF, (index >> 8) & 0xFF)))
                  for x in xs]
        return probes, Stimuli(x=xs, payload=[(index,)] * count)

    def probes_for(self, unit, qs):
        """Probes for an explicit stimulus set, instead of drawing from HOT_SPOT.

        The bias sweep needs contiguous `q` (see capture_plan.bias_plan), which
        `probes()` cannot produce: its geometric set exists to keep the template
        classes populated when the key is a PRODUCT, and a contiguous set would
        give 256 classes of two traces each. Keyed on the SUM at unit weight the
        classes are `q + b`, so contiguous is exactly right and the repetition
        count is the campaign's choice.
        """
        index, = unit.id
        payload = bytes((index & 0xFF, (index >> 8) & 0xFF))
        xs = [int(q) for q in qs]
        if any(q < -128 or q > 127 for q in xs):
            raise ValueError(f"stimulus outside int8: {min(xs)}..{max(xs)}")
        probes = [Probe(scmd=q & 0xFF, payload=payload) for q in xs]
        return probes, Stimuli(x=xs, payload=[(index,)] * len(xs))

    # --- leak structure -------------------------------------------------
    def regions(self, unit) -> Region:
        """Iterations from this index onward: before it, q is not yet in acc.

        At a point inside iteration k the accumulator holds index i's product
        only for k >= i, so the search must start at i's own iteration. The
        start is LOOP_START + i*SAMPLES_PER_MAC and not i*(trigger/784): the
        latter omits the loop's 248-sample lead-in and inflates the period by
        the post-loop work, which put the search 219 samples late at index 783.
        """
        index, = unit.id
        start = LOOP_START + index * SAMPLES_PER_MAC
        return Region(span=(start, LOOP_SPAN[1]), period=SAMPLES_PER_MAC,
                      note=f"in-loop accumulator from iteration {index}")

    def value(self, secret: int, x: np.ndarray, rest: int = 0) -> np.ndarray:
        return affine_value(secret, x, rest)


@targets.register("husky_mnist", "MNIST FC1 neuron 0, 784 int8 weights (SAM4S)")
def _husky_mnist(**kwargs) -> HuskyMNIST:
    return HuskyMNIST(**kwargs)
