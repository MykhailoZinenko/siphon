# Importing a target module is what registers it; keep this list complete.
from .base import Target, targets
from . import husky_mnist             # noqa: F401  (import side effect: registration)

__all__ = ["Target", "targets"]
