# Reading captures written by capture_plan: one .npy per directory.
#
# Memory-mapped by default. A 128-capture campaign at 500 x 29200 float32 is
# 7.5 GB, and the lesson from the int8 campaign is that pooling it into one array
# and then masking it costs three copies and takes the machine down (CLAUDE.md:
# "A 128-capture campaign does not fit in RAM three times over"). core.poi
# accumulates per class one capture at a time; keep it that way.
from __future__ import annotations

from pathlib import Path

import numpy as np

from .provenance import Stamp


def load_capture(folder: Path, count: int | None = None,
                 window: tuple[int, int] | None = None, mmap: bool = True):
    """Traces and the varied input per trace, for one capture directory."""
    folder = Path(folder)
    path = folder / "traces.npy"
    if not path.exists():
        raise FileNotFoundError(f"{folder.name} has no traces.npy")
    traces = np.load(path, mmap_mode="r" if mmap else None)
    xs = np.atleast_1d(np.loadtxt(folder / "inputs.txt", dtype=np.int64))
    if count is not None:
        traces, xs = traces[:count], xs[:count]
    if window is not None:
        traces = traces[:, window[0]:window[1]]
    if len(xs) != len(traces):
        raise ValueError(f"{folder.name}: {len(traces)} traces but {len(xs)} inputs")
    return traces, xs


def load_outputs(folder: Path) -> np.ndarray:
    """The firmware's own replies, when they were recorded."""
    path = Path(folder) / "outputs.txt"
    if not path.exists():
        return np.empty(0, dtype=np.int64)
    return np.atleast_1d(np.loadtxt(path, dtype=np.int64))


def profile_captures(root: Path, index: int):
    """A campaign for one unit: flashed value, traces and inputs per capture.

    The flashed value is read from each capture's own stamp, not from its
    directory name, so a renamed or copied directory cannot silently relabel a
    class.
    """
    folder = Path(root) / f"profile_i{index}"
    if not folder.exists():
        raise FileNotFoundError(f"no profiling campaign at {folder}")
    values, traces, inputs, sources = [], [], [], []
    for capture in sorted(folder.iterdir()):
        if not (capture / "traces.npy").exists():
            continue
        stamp = Stamp.read(capture)
        if stamp is None:
            raise ValueError(f"{capture} has no stamp; cannot trust its label")
        flashed = stamp.extra.get("flash", {}).get("weights", {})
        if str(index) not in {str(k) for k in flashed}:
            raise ValueError(f"{capture.name} did not flash index {index}")
        values.append(int(next(v for k, v in flashed.items() if str(k) == str(index))))
        sources.append(capture)
    order = np.argsort(values)
    values = [values[i] for i in order]
    sources = [sources[i] for i in order]
    return values, sources


def spread_captures(root: Path, tag: str):
    """A one-flash campaign: (probed index, the weight flashed there, folder).

    The usual campaign varies the flash and holds the probe; this one holds the
    flash and varies the probe, so the label comes from the probed index's own
    entry in the single flashed weight vector. Read from the stamp, never from
    the directory name, for the same reason as `profile_captures`.
    """
    folder = Path(root) / f"spread_{tag}"
    if not folder.exists():
        raise FileNotFoundError(f"no spread campaign at {folder}")
    out = []
    for capture in sorted(folder.iterdir()):
        if not (capture / "traces.npy").exists():
            continue
        stamp = Stamp.read(capture)
        if stamp is None:
            raise ValueError(f"{capture} has no stamp; cannot trust its label")
        probed = stamp.extra.get("unit")
        if not probed:
            raise ValueError(f"{capture.name} does not record which index it probed")
        index = int(probed[0])
        flashed = stamp.extra.get("flash", {}).get("weights", {})
        match = [v for k, v in flashed.items() if str(k) == str(index)]
        if not match:
            raise ValueError(f"{capture.name} probed index {index} but did not "
                             f"flash a weight there")
        out.append((index, int(match[0]), capture))
    return sorted(out)


def load_profile(root: Path, index: int, count: int | None = None,
                 window: tuple[int, int] | None = None):
    """Everything core.poi and the methods need from a campaign."""
    values, sources = profile_captures(root, index)
    traces, inputs = [], []
    for capture in sources:
        t, x = load_capture(capture, count, window)
        traces.append(t)
        inputs.append(x)
    return values, traces, inputs
