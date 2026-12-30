"""Fast CPU pytest suite for TA-AED-AR-OPD (Lean #153, #154, #155, #157 + IW-OPD/traj clip)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

jax = importlib.import_module("jax")
jnp = importlib.import_module("jax.numpy")
np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.ta_aed_ar_opd")
TaAedArOpdConfig = _mod.TaAedArOpdConfig
build_ar_opd_target = _mod.build_ar_opd_target
compute_aed_certainty = _mod.compute_aed_certainty
compute_iw_opd_prefix_weights = _mod.compute_iw_opd_prefix_weights
compute_pivot_snr_weights = _mod.compute_pivot_snr_weights
ta_aed_ar_opd_trajectory_loss = _mod.ta_aed_ar_opd_trajectory_loss
tail_aware_rkl_step = _mod.tail_aware_rkl_step


def _masked_log_softmax_np(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.where(
        mask, logits - np.max(np.where(mask, logits, -np.inf), axis=-1, keepdims=True), -np.inf
    )
    exp_s = np.where(mask, np.exp(shifted), 0.0)
    z = np.sum(exp_s, axis=-1, keepdims=True)
    probs = np.where(mask, exp_s / z, 0.0)
    log_probs = np.where(mask, shifted - np.log(z), -1.0e30)
    return log_probs, probs


__all__ = [
    "_REPO_ROOT",
    "Path",
    "TaAedArOpdConfig",
    "_masked_log_softmax_np",
    "build_ar_opd_target",
    "compute_aed_certainty",
    "compute_iw_opd_prefix_weights",
    "compute_pivot_snr_weights",
    "jax",
    "jnp",
    "np",
    "pytest",
    "sys",
    "ta_aed_ar_opd_trajectory_loss",
    "tail_aware_rkl_step",
]
