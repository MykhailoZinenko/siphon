# Named, discoverable implementations: how `siphon setup` can list what exists.
#
# Devices, targets and methods are all selected by name from a config, so each
# one registers itself under a name and the CLI never hardcodes a list. A later
# front-end (a UI, say) needs the same listing and gets it from here.
from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, what: str):
        self.what = what
        self._factories: dict[str, Callable[..., T]] = {}
        self._summaries: dict[str, str] = {}

    def register(self, name: str, summary: str = ""):
        """Decorator: register a factory under `name`."""
        def wrap(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories:
                raise ValueError(f"{self.what} {name!r} is already registered")
            self._factories[name] = factory
            self._summaries[name] = summary or (factory.__doc__ or "").strip().split("\n")[0]
            return factory
        return wrap

    def get(self, name: str, **kwargs) -> T:
        try:
            factory = self._factories[name]
        except KeyError:
            raise ValueError(
                f"unknown {self.what} {name!r}; available: {', '.join(self.names())}"
            ) from None
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def summaries(self) -> dict[str, str]:
        return {n: self._summaries[n] for n in self.names()}

    def __contains__(self, name: object) -> bool:
        return name in self._factories
