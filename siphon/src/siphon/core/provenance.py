# What produced these traces, written beside them.
#
# Five of this project's worst time sinks were the same class of mistake: traces
# analysed against a state they were not captured under. An analysis run beside
# a live campaign scored against a patched header and reported 1/6 everywhere; a
# `new-target` left earlier captures being scored against the wrong network; a
# path resolved against the wrong root re-captured fifteen minutes of traces.
#
# So every capture directory carries a stamp, and scoring compares it to the
# setup in force. A mismatch is refused rather than warned about, because in
# every one of those cases the run looked plausible and was wrong.
from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

STAMP = "stamp.yaml"


def digest(*paths: Path) -> str:
    """Short content hash of the files that define what the device computes."""
    sha = hashlib.sha256()
    for path in sorted(paths):
        sha.update(Path(path).read_bytes())
    return sha.hexdigest()[:16]


def toolchain_version(binary: str = "arm-none-eabi-gcc") -> str:
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.splitlines()[0] if out.returncode == 0 else "unavailable"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


@dataclass
class Stamp:
    setup: str
    device: str
    target: str
    stage: str                       # "profile" or "attack"
    firmware: str                    # hash of the parameter file(s) as flashed
    samples: int
    traces: int
    captured: str = field(default_factory=lambda:
                          datetime.now(timezone.utc).isoformat(timespec="seconds"))
    toolchain: str = field(default_factory=toolchain_version)
    host: str = field(default_factory=platform.platform)
    extra: dict = field(default_factory=dict)

    def write(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / STAMP
        path.write_text(yaml.safe_dump(asdict(self), sort_keys=False))
        return path

    @classmethod
    def read(cls, folder: Path) -> "Stamp | None":
        path = Path(folder) / STAMP
        if not path.exists():
            return None
        return cls(**yaml.safe_load(path.read_text()))


# Fields that must agree for a score to mean anything. `firmware` is the one
# that matters most: it is the parameter file, so a mismatch means the traces
# were produced by a different network than the one being scored against.
CRITICAL = ("device", "target", "firmware")


def differences(stamp: "Stamp | None", expected: "Stamp") -> list[str]:
    """Human-readable disagreements on the fields that change the meaning."""
    if stamp is None:
        return ["no stamp: these traces predate provenance recording"]
    out = []
    for name in CRITICAL:
        mine, theirs = getattr(stamp, name), getattr(expected, name)
        if mine != theirs:
            out.append(f"{name}: traces say {mine!r}, setup says {theirs!r}")
    return out


class StaleData(RuntimeError):
    """Raised when traces were not captured under the state being scored."""


def require_match(folder: Path, expected: "Stamp", force: bool = False) -> list[str]:
    """Refuse to score traces captured under a different state."""
    issues = differences(Stamp.read(folder), expected)
    if issues and not force:
        listed = "\n  ".join(issues)
        raise StaleData(
            f"{Path(folder).name} was not captured under this setup:\n  {listed}\n"
            "Re-capture, switch setup, or pass --force if the mismatch is deliberate."
        )
    return issues
