# Importing a method module is what registers it; keep this list complete.
from .base import Method, Recovered, methods
from . import templates                # noqa: F401  (import side effect: registration)

__all__ = ["Method", "Recovered", "methods"]
