"""Clean hardware-gated kernel dispatch (re-export of kernels/common/dispatch.py)."""

from __future__ import annotations

from .common import dispatch as _impl

for _name in dir(_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_impl, _name)


def __getattr__(name: str) -> object:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
