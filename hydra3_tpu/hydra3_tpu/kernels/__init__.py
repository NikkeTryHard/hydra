"""Low-level Pallas Mosaic TPU v6e kernels for Hydra3 v7.2 (Tier 1.5 -> Tier 2 Wave-5/6 SOL).

Compatible with jax 0.11.2 (`jax.experimental.pallas`) and jax 0.12+ (`jax.pallas`).
"""

from __future__ import annotations

import inspect
from typing import Any

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc
except ImportError:
    from jax import pallas as pl
    from jax.pallas import tpu as pltpu
    from jax.pallas import tpu_sc as plsc

_CP_PARAMS = frozenset(inspect.signature(pltpu.CompilerParams).parameters.keys())


def make_tpu_compiler_params(
    dimension_semantics: tuple[str, ...],
    *,
    vmem_limit_mib: int = 64,
    fuse_transposed_lhs: bool = False,
    disable_bounds_checks: bool = True,
    lp_scheduler: bool = True,
    interpret: bool = False,
) -> Any:
    """Build version-safe `pltpu.CompilerParams` unlocking v6e Mosaic SOL flags."""
    kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
    if not interpret:
        if "vmem_limit_bytes" in _CP_PARAMS and vmem_limit_mib > 0:
            kw["vmem_limit_bytes"] = int(vmem_limit_mib) * 1024 * 1024
        if "disable_bounds_checks" in _CP_PARAMS and disable_bounds_checks:
            kw["disable_bounds_checks"] = True
        if "fuse_transposed_lhs_in_matmul" in _CP_PARAMS and fuse_transposed_lhs:
            kw["fuse_transposed_lhs_in_matmul"] = True
        if "flags" in _CP_PARAMS and lp_scheduler:
            kw["flags"] = {
                "XLA_TPU_FORCE_LP_LLO_SCHEDULER": True,
                "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
            }
    return pltpu.CompilerParams(**kw)


__all__ = ["pl", "pltpu", "plsc", "make_tpu_compiler_params"]
