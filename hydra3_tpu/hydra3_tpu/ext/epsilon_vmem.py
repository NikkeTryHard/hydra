"""Lazy compatibility facade for the Epsilon-Prism VMEM Pallas kernels."""

from __future__ import annotations

import importlib
from typing import Any

# Compatibility gateway into the isolated TPU v6e package tree.
_IMPL_MODULE = "hydra3_tpu.ext.arch.v6e.epsilon_vmem"


def _impl() -> Any:
    return importlib.import_module(_IMPL_MODULE)


def __getattr__(name: str) -> Any:
    return getattr(_impl(), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl())))
