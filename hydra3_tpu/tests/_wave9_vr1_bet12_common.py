from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    StepOutcome,
    madow_systematic_pps,
    make_initial_train_state,
)
from jax import export
from jax._src import mesh as jax_mesh

_REPO_ROOT = Path(__file__).resolve().parents[2]


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")


def _reference_pps_pi(
    scores: np.ndarray, costs: np.ndarray, target_n: int, unif_frac: float
) -> np.ndarray:
    """Independent reference solver for target marginal inclusion probabilities pi_i."""
    M = scores.shape[0]
    P = float(target_n)
    tau = float(unif_frac)
    u = np.maximum(scores.astype(np.float64), 0.0)
    eps_u = max(1.0e-8 * float(np.mean(u)), 1.0e-12)
    a = (u + eps_u) / np.sqrt(np.maximum(costs.astype(np.float64), 1.0e-6))
    lo = P / float(np.sum(a))
    hi = lo
    while float(np.sum(np.minimum(hi * a, 1.0))) < P:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(mid * a, 1.0))) < P:
            lo = mid
        else:
            hi = mid
    eta = 0.5 * (lo + hi)
    return (1.0 - tau) * np.clip(eta * a, 0.0, 1.0) + tau * (P / float(M))


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "BootRawPacket",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "Path",
    "StepOutcome",
    "V72ModelConfig",
    "V72RlConfig",
    "_reference_pps_pi",
    "export",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jax_mesh",
    "jnp",
    "madow_systematic_pps",
    "make_initial_train_state",
    "make_kernel_ops",
    "mext",
    "np",
    "os",
    "sys",
    "time",
]
