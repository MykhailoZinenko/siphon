# The hardware layer: scope setup, programming, and one captured trace.
#
# A Device knows nothing about networks, weights or templates. It flashes a hex
# file and returns waveforms for byte-level probes handed to it by a Target.
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from ..core.registry import Registry


@dataclass
class Probe:
    """One measurement request, already encoded for the firmware's protocol."""
    scmd: int                  # SimpleSerial sub-command byte
    payload: bytes             # SimpleSerial payload
    cmd: str = "p"             # SimpleSerial command letter


class Capture(Protocol):
    def __call__(self, probe: Probe): ...


class Device(Protocol):
    name: str
    samples: int               # samples per trace at the configured oversampling
    reply_bytes: int           # how many bytes the firmware answers with

    @contextmanager
    def session(self, hex_path: Path, progress=lambda _m: None) -> Iterator[Capture]:
        """Flash once, then yield a callable that captures one trace per probe."""
        ...


devices: Registry[Device] = Registry("device")
