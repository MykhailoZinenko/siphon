# ChipWhisperer-Lite with an STM32F303 target (CWLITEARM).
#
# ARCHIVAL as of 16.11.2026: the board is no longer available here, so this path
# is exercised only by the test suite and cannot be re-measured. Every CW-Lite
# number in notes/ and runs/ was produced by the code this was extracted from;
# none of them can be recomputed, because the trace sets did not survive the
# move either. Treat changes here as unverifiable until the board is borrowed
# back - and if it is, re-run a campaign before trusting anything.
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .base import Probe, devices

WARMUP = 50


@dataclass
class CWLite:
    """ChipWhisperer-Lite, STM32F303 target (archival: board unavailable)."""
    samples: int = 24430
    reply_bytes: int = 0
    name: str = "cwlite"

    @contextmanager
    def session(self, hex_path: Path, progress=lambda _m: None):
        import chipwhisperer as cw

        scope = cw.scope()
        scope.default_setup()
        target = cw.target(scope, cw.targets.SimpleSerial2)
        scope.adc.samples = self.samples
        scope.adc.decimate = 1
        progress("scope ready")

        cw.program_target(scope, cw.programmers.STM32FProgrammer, str(hex_path))
        progress("flashed and verified")

        def capture(probe: Probe):
            scope.arm()
            target.flush()
            target.send_cmd("p", probe.scmd, bytearray(probe.payload))
            scope.capture()
            wave = scope.get_last_trace()
            target.read_cmd("r")
            target.read_cmd("e")
            return wave, b""

        try:
            yield capture
        finally:
            scope.dis()
            target.dis()


@devices.register("cwlite", "ChipWhisperer-Lite, STM32F303 (archival: board gone)")
def _cwlite(**kwargs) -> CWLite:
    return CWLite(**kwargs)
