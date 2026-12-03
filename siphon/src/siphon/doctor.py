# Is everything actually ready? The sequence that had to be done by hand once.
#
# Each check here corresponds to something that silently went wrong on 16.11.2026
# while bringing the Husky up:
#   - the installed toolchain compiled but had no libc (homebrew's formula)
#   - a newer GCC could have changed the MAC codegen, which would invalidate the
#     whole leak model; it did not, and that must be re-checked after any change
#   - programming succeeded but the SAM4S boot-flash bit did not stick, so the
#     target sat in its ROM bootloader: captures timed out with trig_count 0
#   - the sample budget depends on the measured trigger length, not on a guess
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _loop_body(listing: Path, symbol: str = "neuron_forward") -> list[str]:
    """The instruction mnemonics of a function's disassembly, operands dropped."""
    if not listing.exists():
        return []
    text = listing.read_text()
    start = text.find(f"<{symbol}>:")
    if start < 0:
        return []
    body = text[start:start + 6000]
    out = []
    for line in body.splitlines()[1:]:
        match = re.match(r"\s+[0-9a-f]+:\s+(?:[0-9a-f]{2,4} ?)+\s+(\w[\w.]*)", line)
        if match:
            out.append(match.group(1))
        if len(out) > 40:
            break
    return out


def codegen_unchanged(built: Path, reference: Path) -> Check:
    """The built MAC loop must still match the reference disassembly.

    The leak model assumes one fused smlabb per iteration: if a compiler unrolls
    or vectorises the loop, the number and spacing of leak points changes and
    every POI assumption with it.
    """
    mine, theirs = _loop_body(built), _loop_body(reference)
    if not theirs:
        return Check("codegen", False, f"no reference listing at {reference.name}")
    if not mine:
        return Check("codegen", False, "built listing missing; run a build first")
    if "smlabb" not in mine:
        return Check("codegen", False,
                     f"no smlabb in the built loop: {' '.join(mine[:10])}")
    if mine[:10] != theirs[:10]:
        return Check("codegen", False,
                     f"loop differs from reference\n  built: {' '.join(mine[:10])}"
                     f"\n  ref:   {' '.join(theirs[:10])}")
    return Check("codegen", True,
                 f"fused multiply-accumulate matches reference ({' '.join(mine[:6])} ...)")


def toolchain(binary: str = "arm-none-eabi-gcc") -> Check:
    """A compiler is not enough: homebrew's formula has no newlib headers."""
    import subprocess
    try:
        version = subprocess.run([binary, "--version"], capture_output=True,
                                 text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return Check("toolchain", False, f"{binary} not runnable: {exc}")
    if version.returncode != 0:
        return Check("toolchain", False, f"{binary} failed to run")
    probe = subprocess.run(
        [binary, "-mcpu=cortex-m4", "-mthumb", "-x", "c", "-", "-S", "-o", "/dev/null"],
        input="#include <stdint.h>\nint8_t f(void){return 0;}\n",
        capture_output=True, text=True, timeout=30)
    if probe.returncode != 0:
        return Check("toolchain", False,
                     "compiler present but cannot find libc headers "
                     "(homebrew's arm-none-eabi-gcc ships no newlib); "
                     "use Arm's official toolchain")
    return Check("toolchain", True, version.stdout.splitlines()[0])


def scope_present() -> Check:
    """Which capture hardware is actually attached."""
    try:
        import chipwhisperer as cw
    except ImportError:
        return Check("scope", False, "chipwhisperer not installed")
    try:
        scope = cw.scope()
    except Exception as exc:                        # noqa: BLE001 - report anything
        return Check("scope", False, f"no scope found: {type(exc).__name__}: {exc}")
    try:
        husky = bool(getattr(scope, "_is_husky", False))
        bits = getattr(scope.adc, "bits_per_sample", "?")
        serial = scope._getNAEUSB().snum if hasattr(scope, "_getNAEUSB") else "?"
        return Check("scope", True,
                     f"{'Husky' if husky else 'CW-Lite/Pro'}, {bits}-bit, sn {serial}")
    finally:
        try:
            scope.dis()
        except Exception:                           # noqa: BLE001
            pass


def known_answers(target, device, cases) -> Check:
    """Flash and check the firmware's own reference outputs.

    `cases` is a sequence of (scmd, payload, expected_signed_byte).
    """
    from .devices.base import Probe

    try:
        hex_path = target.build()
    except Exception as exc:                        # noqa: BLE001
        return Check("known answers", False, f"build failed: {exc}")

    results = []
    try:
        with device.session(hex_path) as capture:
            for scmd, payload, expected in cases:
                _, reply = capture(Probe(scmd=scmd, payload=payload))
                got = int.from_bytes(reply[:1], "big", signed=True)
                results.append((scmd, expected, got))
    except Exception as exc:                        # noqa: BLE001
        return Check("known answers", False, f"{type(exc).__name__}: {exc}")

    bad = [(s, e, g) for s, e, g in results if e != g]
    if bad:
        return Check("known answers", False,
                     "; ".join(f"scmd {s}: got {g}, expected {e}" for s, e, g in bad))
    return Check("known answers", True, f"{len(results)}/{len(results)} reference outputs match")


def pristine_matches_live(header: Path, pristine: Path) -> Check:
    """The committed pristine copy must equal the header when nothing is patched.

    Attack sets are captured from the live header and scored against the pristine
    copy, so if the two ever diverge every score is quietly wrong.
    """
    from .targets import cheader
    note = cheader.patch_in_progress(header)
    if note:
        return Check("pristine copy", False, f"cannot compare: {note}")
    if not pristine.exists():
        return Check("pristine copy", False, f"missing {pristine.name}")
    if header.read_bytes() != pristine.read_bytes():
        return Check("pristine copy", False,
                     f"{header.name} differs from {pristine.name}: "
                     "a campaign may have been interrupted, or the target changed")
    return Check("pristine copy", True, f"{header.name} matches {pristine.name}")
