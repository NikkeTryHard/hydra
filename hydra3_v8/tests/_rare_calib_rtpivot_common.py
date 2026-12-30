"""Hostile-grade FP64 unit tests for Wave-134D rare calibration, RT-Pivot, and SingularClip."""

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
_mod = importlib.import_module("scipy.integrate")
quad = _mod.quad
_mod = importlib.import_module("scipy.special")
expit = _mod.expit
_mod = importlib.import_module("hydra3_v8.rare_calib_rtpivot")
RtPivotResult = _mod.RtPivotResult
StratumQlloMcgradCalibrator = _mod.StratumQlloMcgradCalibrator
dyadic_stratum_allocation = _mod.dyadic_stratum_allocation
dyadic_stratum_importance_weights = _mod.dyadic_stratum_importance_weights
shifted_power_bregman_loss = _mod.shifted_power_bregman_loss
singular_clip_2d = _mod.singular_clip_2d
snr_weighted_kuiper_mce = _mod.snr_weighted_kuiper_mce
weighted_rt_pivot_compress = _mod.weighted_rt_pivot_compress

_FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset(
    {"jax", "jaxlib", "torch", "flax", "optax", "equinox"}
)


def _assert_no_jax_or_torch_ast(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text("utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_ROOT_IMPORTS:
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".", 1)[0]
            if root in _FORBIDDEN_ROOT_IMPORTS:
                found.add(node.module)
    assert not found, f"Forbidden JAX/Torch imports in {py_path.name}: {sorted(found)}"


def _simulate_s7_rare_ron_bank(
    seed: int, n_total: int = 60000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate S7-like ~1.77x Ron over-prediction (~0.0071 vs ~0.0040) with sigma_+ != sigma_-."""
    rng = np.random.default_rng(seed)
    # 4 strata: 0=calm (50%), 1=threat (20%), 2=riichi (15%), 3=dama (15%).
    strata = rng.choice(4, size=n_total, p=[0.50, 0.20, 0.15, 0.15]).astype(np.int64)
    # Extra public context features: [dora_visible, turn_bucket, suji_risk].
    x_ctx = np.column_stack(
        (
            rng.integers(0, 5, size=n_total).astype(np.float64),
            rng.uniform(0.0, 1.0, size=n_total),
            rng.binomial(1, 0.25, size=n_total).astype(np.float64),
        )
    )
    base_mu = np.array([-5.80, -4.85, -4.50, -5.15], dtype=np.float64)
    z_raw = base_mu[strata] + rng.normal(0.0, 0.80, size=n_total)
    p_raw = expit(z_raw)

    # True log-odds has unequal variance quadratic curvature b_s * z^2 + negative bias + context.
    a_true = np.array([1.12, 1.08, 1.05, 1.12], dtype=np.float64)
    b_true = np.array([0.040, 0.030, 0.025, 0.035], dtype=np.float64)
    c_true = np.array([-0.55, -0.60, -0.65, -0.52], dtype=np.float64)
    ctx_shift = 0.35 * (x_ctx[:, 0] >= 3.0) + 0.30 * x_ctx[:, 2] - 0.18
    z_true = a_true[strata] * z_raw + b_true[strata] * (z_raw**2) + c_true[strata] + ctx_shift
    # Shift global offset so empirical prevalence is ~0.00400 while raw mean is ~0.00710 (~1.77x).
    z_true -= 0.28
    p_true = expit(z_true)
    y = rng.binomial(1, p_true).astype(np.float64)
    return p_raw, y, strata, x_ctx


__all__ = [
    "_FORBIDDEN_ROOT_IMPORTS",
    "_REPO_ROOT",
    "Path",
    "RtPivotResult",
    "StratumQlloMcgradCalibrator",
    "_assert_no_jax_or_torch_ast",
    "_simulate_s7_rare_ron_bank",
    "ast",
    "dyadic_stratum_allocation",
    "dyadic_stratum_importance_weights",
    "expit",
    "math",
    "np",
    "pytest",
    "quad",
    "shifted_power_bregman_loss",
    "singular_clip_2d",
    "snr_weighted_kuiper_mce",
    "sys",
    "weighted_rt_pivot_compress",
]
