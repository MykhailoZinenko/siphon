"""Keep the test suite away from hardware that is mid-capture.

Several tests patch the real data.h to prove the patcher restores it. If a
capture is running, that write can land in the window between the campaign's own
patch and its build, and be compiled into the firmware - silently corrupting one
capture of a 128-flash campaign. The header lock covers code that takes it; this
covers a capture started by a process that predates the lock.
"""
import subprocess

import pytest

from siphon.targets import cheader
from siphon.targets.husky_mnist import HEADER


def _capture_running() -> str | None:
    note = cheader.patch_in_progress(HEADER)
    if note:
        return note
    try:
        out = subprocess.run(["pgrep", "-fl", "siphon capture"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [l for l in out.stdout.splitlines() if "pgrep" not in l]
    return lines[0] if lines else None


@pytest.fixture(autouse=True)
def _refuse_to_touch_a_live_header(request):
    """Skip any test that writes the real header while a capture is in flight."""
    if "touches_real_header" not in request.keywords:
        return
    running = _capture_running()
    if running:
        pytest.skip(f"a capture is in flight, refusing to patch data.h: {running}")


def pytest_configure(config):
    config.addinivalue_line("markers",
                            "touches_real_header: writes the real firmware header")
