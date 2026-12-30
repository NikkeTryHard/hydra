"""Thin facade forwarding to the `hydra3_v8.runtime` package."""

from __future__ import annotations

import sys

from hydra3_v8 import runtime as _impl

for _name in dir(_impl):
    if not _name.startswith("__") and _name != "_CPP_BEP_TRIED_IMPORT":
        globals()[_name] = getattr(_impl, _name)
__all__ = _impl.__all__


def __getattr__(name: str) -> object:
    return getattr(_impl, name)


sys.modules[__name__] = _impl
