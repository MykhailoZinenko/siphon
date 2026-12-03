# Patching C parameter headers, line-based and verified by read-back.
#
# Both targets keep their parameters in a C header that the build reads. A
# regex-based patcher once silently mangled one and burned a whole campaign, so
# the rules here are: parse lines, never guess at formatting, assert the value
# read back equals the value asked for, and always restore in a finally.
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path


def read_array(header: Path, name: str) -> list[int]:
    """Every integer of `name`'s initialiser, in order."""
    text = header.read_text()
    match = re.search(rf"{re.escape(name)}\s*\[[^\]]*\]\s*=\s*\{{(.*?)\}}\s*;", text, re.S)
    if match is None:
        raise KeyError(f"{name} not found in {header}")
    return [int(v) for v in match.group(1).replace("\n", " ").split(",") if v.strip()]


def read_define(header: Path, name: str) -> int:
    for line in header.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "#define" and parts[1] == name:
            return int(parts[2])
    raise KeyError(f"#define {name} not found in {header}")


def _format_array(values: list[int], per_line: int = 16) -> str:
    rows = [", ".join(str(v) for v in values[i:i + per_line])
            for i in range(0, len(values), per_line)]
    return "\n".join("    " + r + "," for r in rows)


def write_array(header: Path, name: str, values: list[int]) -> None:
    """Replace `name`'s initialiser, then read it back and check."""
    text = header.read_text()
    pattern = re.compile(rf"({re.escape(name)}\s*\[[^\]]*\]\s*=\s*\{{)(.*?)(\}}\s*;)", re.S)
    if pattern.search(text) is None:
        raise KeyError(f"{name} not found in {header}")
    new = pattern.sub(lambda m: m.group(1) + "\n" + _format_array(values) + "\n" + m.group(3),
                      text, count=1)
    header.write_text(new)
    back = read_array(header, name)
    if back != list(values):
        raise RuntimeError(f"read-back of {name} does not match what was written")


def write_define(header: Path, name: str, value: int) -> None:
    lines = header.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "#define" and parts[1] == name:
            lines[i] = f"#define {name} {value}\n"
            header.write_text("".join(lines))
            if read_define(header, name) != value:
                raise RuntimeError(f"read-back of {name} does not match")
            return
    raise KeyError(f"#define {name} not found in {header}")


def lock_path(header: Path) -> Path:
    return Path(str(header) + ".patching")


def patch_in_progress(header: Path) -> str | None:
    """Who is patching this header right now, if anyone.

    Ground truth is read from the live header, so reading it while a campaign has
    it patched compares traces against parameters no device ever ran. That has
    happened: an analysis run beside a live campaign reported 1/6 everywhere and
    the mistake was invisible. A stale lock from a killed process is ignored.
    """
    lock = lock_path(header)
    if not lock.exists():
        return None
    try:
        pid_text, _, note = lock.read_text().partition("\n")
        pid = int(pid_text.strip())
    except (OSError, ValueError):
        return "a patch is in progress (unreadable lock)"
    if pid != os.getpid():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink(missing_ok=True)       # the holder is gone
            return None
        except PermissionError:
            pass                               # alive, owned by someone else
    return note.strip() or f"a patch is in progress (pid {pid})"


def refuse_if_patched(header: Path) -> None:
    note = patch_in_progress(header)
    if note:
        raise RuntimeError(
            f"{header.name} is being patched right now: {note}\n"
            "Ground truth read now would not match any device state. "
            "Wait for the capture to finish."
        )


@contextmanager
def preserved(header: Path, note: str = "a capture"):
    """Restore the header verbatim on the way out, and advertise the patch."""
    original = header.read_bytes()
    lock = lock_path(header)
    lock.write_text(f"{os.getpid()}\n{note}\n")
    try:
        yield
    finally:
        header.write_bytes(original)
        lock.unlink(missing_ok=True)
