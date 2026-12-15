"""Hydra3 v7.2 TPU (JAX + Pallas Mosaic) isolated package.

Strictly isolated from CUDA/C++ paths under hydra3_cpp/ and mahcu/.
"""

from .config import (
    TpuKernelConfig,
    V72ModelConfig,
    V72RlConfig,
    attnres_source_slots,
    build_edge_type_39x39,
    detect_tpu_kernel_config,
    payoff_vector,
)

__all__ = [
    "TpuKernelConfig",
    "V72ModelConfig",
    "V72RlConfig",
    "attnres_source_slots",
    "build_edge_type_39x39",
    "detect_tpu_kernel_config",
    "payoff_vector",
]
