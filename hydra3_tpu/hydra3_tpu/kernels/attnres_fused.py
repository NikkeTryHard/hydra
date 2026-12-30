"""Compatibility facade for the frozen legacy `attnres_fused` kernel implementation."""

from __future__ import annotations

from .legacy import attnres_fused as _legacy

for _name in dir(_legacy):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_legacy, _name)
__all__ = [name for name in dir(_legacy) if not name.startswith("__")]


def __getattr__(name: str) -> object:
    return getattr(_legacy, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_legacy)))
