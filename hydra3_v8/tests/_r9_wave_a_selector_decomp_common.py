"""Hostile-grade `-W error` CPU verification suite for Report #9 Wave A & Wave B primitives."""

from __future__ import annotations

import ast
import importlib
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
_mod = importlib.import_module("hydra3_v8.r9_wave_a_selector_decomp")
_exp_tilt = _mod._exp_tilt
build_verified_action_tilt_target_np = _mod.build_verified_action_tilt_target_np
decompose_3seat_saturation_np = _mod.decompose_3seat_saturation_np
decompose_phase_switch_np = _mod.decompose_phase_switch_np
decompose_placement_flow_f4_np = _mod.decompose_placement_flow_f4_np
ep_1d_forward_moment_np = _mod.ep_1d_forward_moment_np
ep_multievent_jacobian_np = _mod.ep_multievent_jacobian_np
evaluate_four_selector_decomp_np = _mod.evaluate_four_selector_decomp_np
post_ep_inverse_logit_target_np = _mod.post_ep_inverse_logit_target_np


def _bernoulli_kl(p: float, q: float) -> float:
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def _solve_multievent_ep(
    p0: np.ndarray, phi: np.ndarray, logit_q: np.ndarray, tau: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve unconstrained multi-event Bernoulli-EP fixed point via damped Newton in lambda."""
    k_ev = phi.shape[1]
    lam, log_p0 = np.zeros(k_ev, dtype=np.float64), np.log(p0)
    for _ in range(120):
        eta = log_p0 + phi @ lam
        eta -= float(np.max(eta))
        p = np.exp(eta)
        p /= float(np.sum(p))
        mu = p @ phi
        centered = phi - mu[None, :]
        cov = (centered * p[:, None]).T @ centered
        res = lam - tau * (logit_q - (np.log(mu) - np.log1p(-mu)))
        if float(np.max(np.abs(res))) < 1.0e-13:
            return p, mu, cov
        inv_d = 1.0 / (mu * (1.0 - mu))
        lam -= np.linalg.solve(np.eye(k_ev, dtype=np.float64) + (tau * inv_d)[:, None] * cov, res)
    raise AssertionError("Multi-event EP Newton solver did not converge")


__all__ = [
    "_REPO_ROOT",
    "Path",
    "_bernoulli_kl",
    "_exp_tilt",
    "_solve_multievent_ep",
    "ast",
    "build_verified_action_tilt_target_np",
    "decompose_3seat_saturation_np",
    "decompose_phase_switch_np",
    "decompose_placement_flow_f4_np",
    "ep_1d_forward_moment_np",
    "ep_multievent_jacobian_np",
    "evaluate_four_selector_decomp_np",
    "math",
    "np",
    "post_ep_inverse_logit_target_np",
    "pytest",
    "sys",
]
