# The active setup: which device, which target, which method, and their knobs.
#
# Everything selectable is selected by name from a registry, so a setup is data.
# `siphon setup` writes one and makes it active; every other command reads it, so
# swapping target or method is a config change, not a code change. A different
# front-end can write the same file.
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]          # .../siphon
SETUPS = ROOT / "setups"
ACTIVE = SETUPS / ".active"                         # per-machine, not committed


@dataclass
class Setup:
    name: str
    device: str
    target: str
    method: str
    data: str = "data"                   # trace root, relative to the siphon package
    params: dict = field(default_factory=dict)      # knobs per layer

    # --- persistence ----------------------------------------------------
    @property
    def path(self) -> Path:
        return SETUPS / f"{self.name}.yaml"

    def save(self, make_active: bool = True) -> Path:
        SETUPS.mkdir(parents=True, exist_ok=True)
        self.path.write_text(yaml.safe_dump(asdict(self), sort_keys=False))
        if make_active:
            ACTIVE.write_text(self.name + "\n")
        return self.path

    @classmethod
    def load(cls, name: str) -> "Setup":
        path = SETUPS / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(
                f"no setup named {name!r}; available: {', '.join(available()) or 'none'}"
            )
        return cls(**yaml.safe_load(path.read_text()))

    @classmethod
    def active(cls) -> "Setup":
        if not ACTIVE.exists():
            raise FileNotFoundError("no active setup; run `siphon setup` first")
        return cls.load(ACTIVE.read_text().strip())

    # --- resolution -----------------------------------------------------
    def build(self):
        """Instantiate the three layers this setup names."""
        from .core.methods import methods
        from .devices import devices
        from .targets import targets

        target = targets.get(self.target, **self.params.get("target", {}))
        device = devices.get(self.device, **self.params.get("device", {}))
        method = methods.get(self.method, **self.params.get("method", {}))
        return device, target, method

    @property
    def data_root(self) -> Path:
        return (ROOT / self.data).resolve()

    def describe(self) -> list[tuple[str, str]]:
        from .core.methods import methods
        from .devices import devices
        from .targets import targets
        return [
            ("setup", self.name),
            ("device", f"{self.device} - {devices.summaries().get(self.device, '?')}"),
            ("target", f"{self.target} - {targets.summaries().get(self.target, '?')}"),
            ("method", f"{self.method} - {methods.summaries().get(self.method, '?')}"),
            ("data", str(self.data_root)),
        ]


def available() -> list[str]:
    if not SETUPS.exists():
        return []
    return sorted(p.stem for p in SETUPS.glob("*.yaml"))


def active_name() -> str | None:
    return ACTIVE.read_text().strip() if ACTIVE.exists() else None


def use(name: str) -> Setup:
    setup = Setup.load(name)                 # fails loudly if it does not exist
    SETUPS.mkdir(parents=True, exist_ok=True)
    ACTIVE.write_text(name + "\n")
    return setup
