"""Reporter interface so analysis code stays decoupled from the terminal UI."""
from __future__ import annotations

from typing import Iterable, TypeVar

T = TypeVar("T")


class Reporter:
    """No-op base class, so analysis code can call stage/detail/track without
    an import of rich or any other terminal library - ui.Session is the only
    subclass that actually prints anything."""

    def stage(self, message: str) -> None:
        pass

    def detail(self, message: str) -> None:
        pass

    def track(self, items: Iterable[T], description: str, total: int | None = None) -> Iterable[T]:
        return items
