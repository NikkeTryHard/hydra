from __future__ import annotations

import os
from dataclasses import dataclass

import jax

from .constants import KernelBackend


@dataclass(frozen=True)
class TpuKernelConfig:
    """Hardware-capability descriptor for portable v6e/v5e/CPU kernel dispatch."""

    platform: str
    chip_name: str
    generation: int
    mxu_dim: int
    vmem_bytes: int
    has_sparsecore: bool
    sc_num_cores: int
    sc_num_subcores: int
    sc_num_lanes: int
    backend: KernelBackend = "xla"


def resolve_tpu_backend(platform: str, generation: int, backend: KernelBackend) -> KernelBackend:
    """Downgrade v6e-only Pallas tiers on TPU v5e (`generation < 6`) to safe XLA.

    `HYDRA3_TPU_FORCE_BACKEND` (`xla` | `tier15` | `tier2`) overrides the downgrade.
    Non-TPU platforms always resolve to XLA, matching previous behavior.
    """
    if platform != "tpu":
        return "xla"
    if generation < 6 and backend != "xla":
        forced = os.environ.get("HYDRA3_TPU_FORCE_BACKEND", "").strip().lower()
        if forced == "tier2":
            return "tier2"
        if forced == "tier15":
            return "tier15"
        return "xla"
    return backend


def detect_tpu_kernel_config(backend: KernelBackend = "xla") -> TpuKernelConfig:
    """Inspect active JAX backend and TPU Mosaic capabilities safely."""
    dev = jax.devices()[0]
    platform = dev.platform
    if platform != "tpu":
        return TpuKernelConfig(
            platform=platform,
            chip_name=getattr(dev, "device_kind", platform),
            generation=0,
            mxu_dim=128,
            vmem_bytes=0,
            has_sparsecore=False,
            sc_num_cores=0,
            sc_num_subcores=0,
            sc_num_lanes=0,
            backend="xla",
        )
    try:
        from jax.experimental.pallas import tpu as pltpu  # jax 0.11.2
    except ImportError:
        from jax.pallas import tpu as pltpu  # jax 0.12+
    info = pltpu.get_tpu_info()
    gen = int(getattr(info, "generation", 5))
    mxu_dim = 256 if gen >= 6 else 128
    vmem_bytes = int(
        getattr(info, "vmem_capacity_bytes", 128 * 1024 * 1024 if gen >= 6 else 32 * 1024 * 1024)
    )
    sc = getattr(info, "sparse_core", None)
    has_sc = sc is not None
    return TpuKernelConfig(
        platform="tpu",
        chip_name=str(getattr(info, "chip_version", dev.device_kind)),
        generation=gen,
        mxu_dim=mxu_dim,
        vmem_bytes=vmem_bytes,
        has_sparsecore=has_sc,
        sc_num_cores=int(getattr(sc, "num_cores", 0)) if has_sc else 0,
        sc_num_subcores=int(getattr(sc, "num_subcores", 0)) if has_sc else 0,
        sc_num_lanes=int(getattr(sc, "num_lanes", 0)) if has_sc else 0,
        backend=resolve_tpu_backend("tpu", gen, backend),
    )
