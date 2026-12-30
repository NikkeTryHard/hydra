"""Wave-134D rare-event calibration, RT-Pivot quadrature, and SingularClip (pure FP64).

Zero-JAX/Torch implementation of Wave-133E's top 3 zero-added-actor-parameter upgrades:
1. `StratumQlloMcgradCalibrator` (QLLO arXiv:2511.03685 + MCGrad-Lite arXiv:2509.19884 +
   exact Bregman Newton intercept projection arXiv:2605.24364 Thm. 2),
   `snr_weighted_kuiper_mce` (arXiv:2506.11251v2), `shifted_power_bregman_loss` (2607.18454).
2. `weighted_rt_pivot_compress` (Weighted FW 2605.05705 + RT-Pivot 2610.32699 Lemma 4.1)
   and `dyadic_stratum_allocation` (2506.16582 Alg. 1).
3. `singular_clip_2d` (2608.18319 Thm. 4.2, Prop. 5.1).
"""

from __future__ import annotations

from hydra3_v8.selectors.rare_calib import (
    RtPivotResult,
    StratumQlloMcgradCalibrator,
    StratumQlloParams,
    dyadic_stratum_allocation,
    dyadic_stratum_importance_weights,
    shifted_power_bregman_loss,
    singular_clip_2d,
    snr_weighted_kuiper_mce,
    weighted_rt_pivot_compress,
)
from hydra3_v8.selectors.rare_calib import calib as _calib
from hydra3_v8.selectors.rare_calib import pivot as _pivot

__all__ = [
    "RtPivotResult",
    "StratumQlloMcgradCalibrator",
    "StratumQlloParams",
    "dyadic_stratum_allocation",
    "dyadic_stratum_importance_weights",
    "shifted_power_bregman_loss",
    "singular_clip_2d",
    "snr_weighted_kuiper_mce",
    "weighted_rt_pivot_compress",
]

_ID_QLLO = _calib._ID_QLLO
_LOGIT_MAX = _calib._LOGIT_MAX
_QBINS = _calib._QBINS
_REAL_T = _calib._REAL_T
_as_f64 = _calib._as_f64
_as_strata = _calib._as_strata
_as_weights = _calib._as_weights
_check_prob_pair = _calib._check_prob_pair
_chk_float = _calib._chk_float
_chk_int = _calib._chk_int
_Depth2Tree = _calib._Depth2Tree
_fit_depth2_tree = _calib._fit_depth2_tree
_fit_qllo = _calib._fit_qllo
_has_bool = _calib._has_bool
_Qllo = _calib._Qllo
_solve_intercept = _calib._solve_intercept
_I64_MAX = _pivot._I64_MAX
_weighted_frank_wolfe = _pivot._weighted_frank_wolfe
