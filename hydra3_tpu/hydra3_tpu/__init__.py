"""Hydra3 v7.2 TPU (JAX + Pallas Mosaic) isolated package.

Strictly isolated from CUDA/C++ paths under hydra3_cpp/ and mahcu/.
"""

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
