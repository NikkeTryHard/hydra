"""V_GRP oracle valuation at kyoku-stop fork boundaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ...config import (
    SCORE_UNIT_PTS,
)


def apply_vgrp_valuation(
    *,
    trainer: Any,
    views_fn: Callable[[int], dict[str, Any]],
    cohort: int,
    n_lanes: int,
    term_done_arr: np.ndarray,
    frozen_arr: np.ndarray,
    hero_seat: np.ndarray,
    boot_val: np.ndarray,
    u4_lane: np.ndarray | None,
    use_delta_p: bool,
) -> None:
    assert trainer._vgrp_oracle is not None
    k_mask = frozen_arr[:n_lanes] & (~term_done_arr[:n_lanes])
    if k_mask.any():
        vf = views_fn(cohort)
        if "scores4" in vf:
            k_idx = np.flatnonzero(k_mask)
            sc_pts = np.asarray(vf["scores4"][k_idx], dtype=np.float32) * SCORE_UNIT_PTS
            rk_v = (
                np.asarray(vf["round_key"][k_idx], dtype=np.int32)
                if "round_key" in vf
                else np.zeros((k_idx.size,), dtype=np.int32)
            )
            kyo_v = (
                np.asarray(vf["kyotaku"][k_idx], dtype=np.int32)
                if "kyotaku" in vf
                else np.zeros((k_idx.size,), dtype=np.int32)
            )
            idlr_v = (
                np.asarray(vf["init_dealer"][k_idx], dtype=np.int32)
                if "init_dealer" in vf
                else np.zeros((k_idx.size,), dtype=np.int32)
            )
            rp_m = trainer._vgrp_oracle.predict_marginals_batch(
                sc_pts, rk_v >> 8, rk_v & 0xFF, kyo_v, idlr_v
            )
            p_hero = rp_m[np.arange(k_idx.size), hero_seat[k_idx]]
            if use_delta_p:
                boot_val[k_idx] = p_hero
            elif u4_lane is not None:
                boot_val[k_idx] = np.sum(p_hero * u4_lane[k_idx], axis=-1)
            else:
                boot_val[k_idx] = p_hero @ trainer.u4_np
