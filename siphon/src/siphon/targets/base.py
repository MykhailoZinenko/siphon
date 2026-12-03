# The target layer: what the device computes, and where that leaks.
#
# A Target owns the firmware (build and parameter patching), the probe protocol,
# the list of recoverable units, and - the part that matters - the leak structure:
# the affine relation of core.spec and the regions where it can be observed.
# It must not know which method will be pointed at it.
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol, Sequence

import numpy as np

from ..core.registry import Registry
from ..core.spec import Region, Stimuli
from ..devices.base import Probe


class Target(Protocol):
    name: str
    device: str                      # name of the Device this runs on

    # --- firmware -------------------------------------------------------
    def build(self) -> Path:
        """Compile the current parameter file and return the hex."""
        ...

    @contextmanager
    def flashed(self, assignment: dict) -> Iterator[None]:
        """Patch parameters for a campaign capture, restoring them afterwards."""
        ...

    def truth(self) -> dict:
        """Real parameters, for scoring only - never read by a campaign."""
        ...

    # --- probes ---------------------------------------------------------
    def units(self) -> Sequence:
        """Independently recoverable secrets."""
        ...

    def probes(self, unit, count: int, rng) -> tuple[list[Probe], Stimuli]:
        """`count` measurement requests hot-spotting on `unit`, plus their x."""
        ...

    # --- leak structure -------------------------------------------------
    def regions(self, unit) -> Region:
        """Where this unit's value may leak."""
        ...

    def value(self, secret: int, x: np.ndarray, rest: int = 0) -> np.ndarray:
        """The quantity at a leak point: secret * x + rest (see core.spec)."""
        ...


def affine_value(secret: int, x: np.ndarray, rest: int = 0) -> np.ndarray:
    """The one relation both targets share; see the note in core.spec."""
    return np.asarray(x, dtype=np.int64) * int(secret) + int(rest)


targets: Registry[Target] = Registry("target")
