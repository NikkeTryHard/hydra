"""Low-level Pallas Mosaic TPU v6e kernels for Hydra3 v7.2 (Tier 1.5 -> Tier 2 Wave-5/6 SOL).

Compatible with jax 0.11.2 (`jax.experimental.pallas`) and jax 0.12+ (`jax.pallas`).
"""

from __future__ import annotations

import inspect
import os
import re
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
_DEFAULT_LP_SCHEDULER = os.environ.get("HYDRA3_TPU_LP_SCHEDULER", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


_SCOPED_VMEM_RE = re.compile(r"--xla_tpu_scoped_vmem_limit_kib(?:=|\s+)(\d+)")


def _active_scoped_vmem_mib() -> int | None:
    """Return active `--xla_tpu_scoped_vmem_limit_kib` in MiB if explicitly set in LIBTPU_INIT_ARGS."""
    raw = os.environ.get("LIBTPU_INIT_ARGS", "")
    m = _SCOPED_VMEM_RE.search(raw)
    if m is None:
        return None
    kib = int(m.group(1))
    return kib // 1024 if kib > 0 else None


def make_tpu_compiler_params(
    dimension_semantics: tuple[str, ...],
    *,
    vmem_limit_mib: int = 64,
    fuse_transposed_lhs: bool = False,
    disable_bounds_checks: bool = True,
    lp_scheduler: bool | None = None,
    evenly_distribute: bool = True,
    interpret: bool = False,
) -> Any:
    """Build version-safe `pltpu.CompilerParams` unlocking v6e Mosaic SOL flags.

    Live TPU v6e-1 silicon A/B (`v7/v7.2/forensics/tpu_fast_compile_phase0/results.json`)
    proved `(lp=False, ev=True)` strictly Pareto-dominates `(lp=True, ev=True)`:
      - `rollout_mega_6l(B=512)`: compile 39.6s -> 27.4s (-31%), runtime 1.828 -> 1.802 ms
      - `backbone_vert_train(B=2048)`: compile 33.8s -> 24.7s (-27%), runtime 26.68 -> 25.58 ms (-124 ms/gen)
    """
    kw: dict[str, Any] = {"dimension_semantics": dimension_semantics}
    if not interpret:
        if "vmem_limit_bytes" in _CP_PARAMS and vmem_limit_mib > 0:
            eff_mib = int(vmem_limit_mib)
            scoped_mib = _active_scoped_vmem_mib()
            if scoped_mib is not None:
                eff_mib = min(eff_mib, max(32, scoped_mib - 2))
            kw["vmem_limit_bytes"] = eff_mib * 1024 * 1024
        if "disable_bounds_checks" in _CP_PARAMS and disable_bounds_checks:
            kw["disable_bounds_checks"] = True
        if "fuse_transposed_lhs_in_matmul" in _CP_PARAMS and fuse_transposed_lhs:
            kw["fuse_transposed_lhs_in_matmul"] = True
        use_lp = _DEFAULT_LP_SCHEDULER if lp_scheduler is None else bool(lp_scheduler)
        if "flags" in _CP_PARAMS and (use_lp or evenly_distribute):
            flags: dict[str, Any] = {}
            if use_lp:
                flags["XLA_TPU_FORCE_LP_LLO_SCHEDULER"] = True
            if evenly_distribute:
                flags["XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES"] = True
            kw["flags"] = flags
    return pltpu.CompilerParams(**kw)


__all__ = ["make_tpu_compiler_params", "pl", "plsc", "pltpu"]
