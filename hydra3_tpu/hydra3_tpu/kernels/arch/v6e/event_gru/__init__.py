"""TPU v6e Event-GRU and fused stem kernels (modularized)."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    for mod in ("._event_api", "._stem_api"):
        try:
            return getattr(import_module(mod, __name__), name)
        except AttributeError:
            continue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | set(dir(import_module("._event_api", __name__)))
        | set(dir(import_module("._stem_api", __name__)))
    )
