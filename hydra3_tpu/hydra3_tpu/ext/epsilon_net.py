"""Compatibility facade for the modular `hydra3_tpu.ext.epsilon` implementation."""

from __future__ import annotations

import importlib
from typing import Any

_IMPL_MODULE = "hydra3_tpu.ext.epsilon"


def _impl() -> Any:
    return importlib.import_module(_IMPL_MODULE)


def __getattr__(name: str) -> Any:
    return getattr(_impl(), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl())))
