"""Hydra3 v7.2 TPU (JAX + Pallas Mosaic) isolated package.

Strictly isolated from CUDA/C++ paths under hydra3_cpp/ and mahcu/.

Exports are resolved lazily so entrypoints can import `hydra3_tpu.runtime_env`
and configure `LIBTPU_INIT_ARGS` before any JAX import occurs.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import (
        PRIV_EXTRA_COLS,
        PRIV_WIRE_WIDTH,
        PUBLIC_WIRE_WIDTH,
        TpuKernelConfig,
        V72ModelConfig,
        V72RlConfig,
        attnres_source_slots,
        build_edge_type_39x39,
        detect_tpu_kernel_config,
        payoff_vector,
    )
    from .safetensors_io import init_privq_from_actor

_MODULE_BY_NAME = {
    "PRIV_EXTRA_COLS": ".config",
    "PRIV_WIRE_WIDTH": ".config",
    "PUBLIC_WIRE_WIDTH": ".config",
    "TpuKernelConfig": ".config",
    "V72ModelConfig": ".config",
    "V72RlConfig": ".config",
    "attnres_source_slots": ".config",
    "build_edge_type_39x39": ".config",
    "detect_tpu_kernel_config": ".config",
    "payoff_vector": ".config",
    "init_privq_from_actor": ".safetensors_io",
}

__all__ = [
    "PRIV_EXTRA_COLS",
    "PRIV_WIRE_WIDTH",
    "PUBLIC_WIRE_WIDTH",
    "TpuKernelConfig",
    "V72ModelConfig",
    "V72RlConfig",
    "attnres_source_slots",
    "build_edge_type_39x39",
    "detect_tpu_kernel_config",
    "init_privq_from_actor",
    "payoff_vector",
]


def __getattr__(name: str) -> Any:
    module_path = _MODULE_BY_NAME.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_path, __name__)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_MODULE_BY_NAME))
