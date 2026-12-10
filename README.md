# Bachelor thesis: side-channel extraction of quantized NN weights

This project asks whether a template attack can steal a neural-network model,
not just recover a weight or two. It implements all four algorithms from
section 4.3 of Xiaolu Hou's textbook on power-analysis attacks, ported from
block ciphers to quantized neural networks, and measures how far a
template-based attack gets against two real targets on real hardware.

## Repository layout

```
thesis/           the thesis document (LaTeX source and build scripts)
notes/            working notes, in Russian; start with notes/00-journey.md
siphon/           the working project
  src/siphon/     the attack: devices, targets, methods, CLI
  analysis/       one-off analysis scripts behind specific numbers in notes/
  firmware/       target firmware source, built binaries, reference listings
  configs/        YAML configs for specific attacked columns/campaigns
  setups/         saved device+target+method configurations
  data/           captured power traces (not in this repository, see below)
  tests/          the test suite
figures/          plots used in the thesis
```

`siphon/data/` holds the captured power traces, about 45 GB at last count, and
is deliberately not published: it is gitignored. Any `siphon` command that
reads captured data (as opposed to `capture-*` commands, which talk to a
device) needs that data to exist locally; without it, those commands have
nothing to read. Re-capturing requires the actual hardware.

## Installing

Needs Python 3.11 and a virtual environment:

```bash
python3.11 -m venv venv
venv/bin/pip install -e siphon/
```

This installs the `siphon` command and its dependencies (numpy, scipy,
matplotlib, pyyaml, typer, rich). Hardware support (chipwhisperer, tqdm) is an
optional extra:

```bash
venv/bin/pip install -e "siphon/[hardware]"
```

## Running the tests

```bash
venv/bin/python -m pytest siphon/tests -q
```

Expect 148 passed, 2 skipped. The two skips touch the real firmware header and
are skipped automatically while a capture appears to be in progress.

## The two targets

**Target 1**, archival: a 10 -> 6 -> 1 int8 network on a ChipWhisperer-Lite
(STM32F303). This is where algorithms 1 through 4 were first worked out. The
board and the captured traces for this target are no longer available (the
project moved machines), so its results stand as recorded in `notes/` and
`siphon/runs/` rather than as something you can reproduce on demand. Firmware
source is under `siphon/firmware/source/`.

**Target 2**: one MNIST FC1 neuron, 784 signed int8 weights, int32
accumulator, on a ChipWhisperer-Husky with its onboard SAM4S (Cortex-M4). This
is an adaptation of Xiaolu Hou's reference firmware; see the attribution
comments in `siphon/firmware/husky/network.c` and `data.h` for what was
changed. Firmware source is under `siphon/firmware/husky/`.

### Building the firmware

Each target has its own `Makefile` under its firmware directory, invoked with
`make PLATFORM=CWLITEARM` (target 1) or `make PLATFORM=CWHUSKY` (target 2).
Two traps, both checked by `siphon doctor`:

- Homebrew's `arm-none-eabi-gcc` compiles but ships no newlib, so a build that
  includes `<stdint.h>` fails. Use Arm's own toolchain (the official release
  from developer.arm.com) and put it on `PATH` ahead of Homebrew's.
- `program_target` writes and verifies the flash correctly but does not
  reliably set the SAM4S's boot-from-flash bit, so the board can reset into
  its ROM bootloader instead of the new firmware. The symptom is a capture
  that times out with a trigger count of 0 and no serial reply. The fix is to
  power-cycle `target_pwr` after flashing, which `siphon`'s Husky device code
  now does automatically.

`siphon doctor` (add `--no-board` to skip anything that needs a connected
device) runs through the toolchain check, the firmware build, and (with a
device attached) the target's known reference answers.

## More documentation

`siphon/README.md` describes the command-line tool itself: the command
families, the stage-by-stage pipeline, and the code layout.
`venv/bin/siphon --help` lists every command; this file does not repeat it.

`notes/README.md` is the index into the working notes, in Russian, which
record what was tried, what worked, and what was measured and found not to
work.
