"""Rare-event calibration, RT-Pivot quadrature, and SingularClip selectors."""

from __future__ import annotations

from .calib import (
    StratumQlloMcgradCalibrator,
    StratumQlloParams,
)
from .pivot import (
    RtPivotResult,
    dyadic_stratum_allocation,
    dyadic_stratum_importance_weights,
    shifted_power_bregman_loss,
    singular_clip_2d,
    snr_weighted_kuiper_mce,
    weighted_rt_pivot_compress,
)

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
