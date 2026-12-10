# Side-channel extraction of quantized neural-network weights

A bachelor thesis asking whether a template attack can steal a quantized
neural-network model rather than recover a weight or two from it. The tool here
implements all four algorithms from section 4.3 of Hou and Breier's textbook on
power-analysis attacks, ported from block ciphers to quantized networks, and
measures how far each one gets on real hardware.

## Targets

Target A is a 10-6-1 int8 network on an STM32F303, measured with a
ChipWhisperer-Lite. It is archival: the board and its captured traces no longer
exist, so that code path cannot be exercised and is kept for reference.

Target B is one fully-connected MNIST neuron with 784 int8 weights on a
ChipWhisperer-Husky, running on the Husky's onboard SAM4S. This is the current
target.

## Results

On Target A all 60 first-layer and all 6 second-layer weights come out, and the
reconstruction matches the original's decision on 99.98% of 50000 random int8
inputs. That figure needs its caveat: the target network is nearly degenerate,
with 91% of activations saturated, so a network that used its hidden layer
would sit near activation thresholds far more often than this one does.

On Target B, 757 of 784 weights are exact (96.6%), with the victim's bias
recovered blind and ranked first of 33533 candidates. Resampling holds the
weight figure at 93 to 94%.

Four things are still assumed about the victim: two requantisation constants,
the output zero point, and one bit of the bias encoding class. Profiling and
attack also ran on the same physical chip, so cross-device transfer is untested
and every number above is an upper bound.

## Layout

```
thesis/           LaTeX source, bibliography, the five figures, built PDF
siphon/
  src/siphon/     the tool
    core/         traces, points of interest, templates, provenance, methods;
                  independent of any device or target
    devices/      husky, and the archival cwlite
    targets/      husky_mnist, and the C parameter-header patcher
  analysis/       the one-off analyses behind reported numbers
  legacy/         algorithms 1 to 3, kept runnable
  tests/          the test suite
  configs/        one file per attacked column or experiment
  setups/         named device, target, method and window records
  firmware/
    husky/        MNIST neuron for the SAM4S
    source/       the 10-6-1 network for the STM32F303
    COPYING       GPLv3, for the vendored NewAE hardware layer
```

A test enforces the import boundary around `core/`, because the portability
claim rests on it: moving from one target to the other needed new code in
`devices/` and `targets/` and none in `core/`.

`siphon/data` holds about 45 GB of captured power traces and is not published,
so the analysis commands need traces captured first and will tell you when the
data is absent. `siphon/runs` holds the per-run records and is likewise local.

## Installing

```
python3.11 -m venv venv
venv/bin/pip install -e siphon[hardware]
venv/bin/python -m pytest siphon/tests -q
```

The `hardware` extra is only needed for the commands that drive a board. The
suite is 148 passed and 2 skipped, and needs neither hardware nor traces. The
two skip because the trace sets they would check against are absent, which is
the expected state of a fresh clone.

## Firmware

```
cd siphon/firmware/husky  && make PLATFORM=CWHUSKY
cd siphon/firmware/source && make PLATFORM=CWLITEARM CRYPTO_TARGET=NONE
```

Two traps here cost real time, and `siphon doctor` checks for both. Homebrew's
`arm-none-eabi-gcc` compiles but ships no C library headers, so
`#include <stdint.h>` fails; Arm's official toolchain is required. And
programming the SAM4S writes and verifies the image without setting the
boot-from-flash bit, so the target resets into its ROM bootloader. The symptom
is a capture that times out with no serial reply and a trigger count of zero,
and the fix is to cycle the target power after flashing.

## Running

`venv/bin/siphon --help` lists every command. The `capture` commands drive the
board; everything else reads from disk. `siphon doctor` reports whether the
toolchain, the compiled code, the scope and the target are all in a state where
a capture would mean anything.

## Attribution

The Target B firmware is adapted from Xiaolu Hou's published reference
implementation, repository `XIAOLUHOU/SCA_on_QNN`. This copy is modified: it
adds a command that zeroes the whole input vector and a mechanism that
overrides one input index at a time. The multiply-accumulate loop is
instruction-identical to her published listing, which `siphon doctor` verifies
against a committed reference disassembly. The upstream licence is not
established, so none is asserted here.

The vendored hardware abstraction layer under `siphon/firmware` is NewAE
Technology's, under GPLv3; see `siphon/firmware/COPYING`.
