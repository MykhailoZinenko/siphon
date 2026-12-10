# ChipWhisperer-Husky with its onboard SAM4S (Cortex-M4) target.
#
# Measured on this unit, 16.11.2026:
#   12-bit ADC (the CW-Lite is 10-bit), up to 131070 samples per capture.
#   The MNIST 784-MAC loop triggers for 28692 ADC samples at adc_mul=4, i.e.
#   ~7173 target cycles. That figure covers the post-loop bias, requantisation
#   and ReLU as well, so it is NOT 784 MACs: the loop runs from 248 to 28472 at
#   36 samples per multiply-accumulate and the remaining 220 samples are the
#   post-loop work. See targets/husky_mnist.py for the two measurements.
#
# Capture economics, measured: acquisition of 28692 samples takes 0.97 ms but a
# trace costs 24.7 ms, so the cost is USB transfer and the serial round-trip, not
# the ADC. Fewer samples is therefore the cheapest speed-up available. Opening
# the scope is also expensive, so `connected` does it ONCE per campaign and
# `flash` only reprograms - the first version re-ran cw.scope() and
# default_setup() for all 128 flashes.
#
# Programming needs a target power cycle. cw.program_target writes and verifies,
# then fails to set the SAM4S boot-from-flash bit ("Boot flash not set, target
# may require power cycle") and resets into the ROM bootloader instead of our
# code - the symptom is a capture timeout with trig_count 0 and no serial reply.
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .base import Probe, devices

TRIGGER_SAMPLES_AT_4X = 28692        # measured, MNIST neuron loop


@dataclass
class Husky:
    """ChipWhisperer-Husky, onboard SAM4S Cortex-M4 target."""
    samples: int = 29200             # covers the measured trigger at adc_mul=4
    adc_mul: int = 4
    offset: int = 0                  # samples to skip after the trigger
    segments: int = 1                # triggers recorded per arm; see capture_many
    reply_bytes: int = 1
    # Do NOT shorten these. Trimming 2.0 s to 1.0 s left the SAM4S in its ROM
    # bootloader often enough to kill a capture run, and saved 1 s per flash
    # against an 18.7 s cycle. The target comes up reliably at 1.0/2.0.
    power_off: float = 1.0
    power_on: float = 2.0
    name: str = "husky"

    @contextmanager
    def connected(self, progress=lambda _m: None):
        """Open the scope once and yield `flash(hex) -> capture(probe)`."""
        import chipwhisperer as cw   # lazy: analysis must work with no hardware

        scope = cw.scope()
        scope.default_setup()
        scope.adc.decimate = 1
        scope.clock.adc_mul = self.adc_mul
        scope.adc.samples = self.samples
        if self.offset:
            scope.adc.offset = self.offset
        progress(f"scope ready, {self.samples} samples at adc_mul={self.adc_mul}"
                 + (f", offset {self.offset}" if self.offset else ""))
        state: dict = {}

        def _power_cycle():
            scope.io.target_pwr = False          # see the note above: required
            time.sleep(self.power_off)
            scope.io.target_pwr = True
            time.sleep(self.power_on)
            if state.get("target") is not None:
                state["target"].dis()
            state["target"] = cw.target(scope, cw.targets.SimpleSerial2)

        def _alive() -> bool:
            """Prove the firmware runs: one probe must trigger AND answer.

            The power cycle does not always take, and when it does not the SAM4S
            stays in its ROM bootloader: captures then time out with no trigger.
            Logging "running" without checking it cost a whole capture run, so
            this is verified and retried instead of assumed.
            """
            target = state["target"]
            try:
                target.flush()
                scope.arm()
                target.send_cmd("p", 0, bytearray((0, 0)))
                if scope.capture():
                    return False
                return target.simpleserial_read("r", self.reply_bytes,
                                                timeout=600) is not None
            except Exception:                    # noqa: BLE001 - any failure is "not alive"
                return False

        def flash(hex_path: Path):
            cw.program_target(scope, cw.programmers.SAM4SProgrammer, str(hex_path))
            for attempt in range(1, 5):
                _power_cycle()
                if _alive():
                    progress("flashed, power-cycled and verified running"
                             + (f" (after {attempt} cycles)" if attempt > 1 else ""))
                    break
                progress(f"target not responding after power cycle {attempt}, retrying")
            else:
                raise RuntimeError(
                    "target will not start after flashing: it is probably stuck in "
                    "the SAM4S ROM bootloader (boot-flash bit did not take)")
            capture.many = capture_many      # batch path, used when segments > 1
            capture.send = send
            return capture

        def capture_many(probes):
            """Record several triggers in ONE armed acquisition.

            A trace costs far more in fixed overhead (arm, serial round-trip,
            readback) than in acquisition - 28692 samples take 0.97 ms but a
            trace took 24.7 ms. Husky can hold `segments` triggers per arm, so
            that overhead is paid once for the whole batch. Measured 109 -> 47.7
            ms/trace at 1 -> 20 segments even on a loaded machine.
            """
            target = state["target"]
            count = len(probes)
            scope.adc.segments = count
            try:
                scope.arm()
                replies = []
                for probe in probes:
                    target.flush()
                    target.send_cmd(probe.cmd, probe.scmd, bytearray(probe.payload))
                    reply = target.simpleserial_read("r", self.reply_bytes, timeout=600)
                    if reply is None:
                        raise RuntimeError("target did not answer mid-batch")
                    replies.append(bytes(reply))
                if scope.capture():
                    raise RuntimeError("segmented capture timed out")
                flat = scope.get_last_trace()
            finally:
                scope.adc.segments = 1
            per = len(flat) // count
            if per < self.samples:
                raise RuntimeError(
                    f"segmented capture returned {per} samples per trigger, "
                    f"expected {self.samples}: lower --segments")
            waves = flat[:count * per].reshape(count, per)[:, :self.samples]
            return waves, replies

        def send(probe: Probe):
            """A command with no capture, for setup commands like 'z'."""
            target = state["target"]
            target.flush()
            target.send_cmd(probe.cmd, probe.scmd, bytearray(probe.payload))
            time.sleep(0.05)

        def capture(probe: Probe):
            target = state["target"]
            target.flush()
            scope.arm()
            target.send_cmd(probe.cmd, probe.scmd, bytearray(probe.payload))
            if scope.capture():
                raise RuntimeError("capture timed out: no trigger seen")
            wave = scope.get_last_trace()
            reply = target.simpleserial_read("r", self.reply_bytes, timeout=600)
            if reply is None:
                raise RuntimeError("target did not answer; firmware may not be running")
            return wave, bytes(reply)

        try:
            yield flash
        finally:
            if state.get("target") is not None:
                state["target"].dis()
            scope.dis()

    @contextmanager
    def session(self, hex_path: Path, progress=lambda _m: None):
        """Flash once and yield the capture callable (one-shot convenience)."""
        with self.connected(progress) as flash:
            yield flash(hex_path)


@devices.register("husky", "ChipWhisperer-Husky, onboard SAM4S Cortex-M4")
def _husky(**kwargs) -> Husky:
    return Husky(**kwargs)
