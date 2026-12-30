"""Safety-guard decision logic for Stage-2 search post-processing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _stage2_guard_best_idx(
    *,
    safety_guard_on: bool,
    sparta_ev_mode: bool,
    z0_f: float,
    is_nonrule_ov: np.ndarray,
    best_god: np.ndarray,
    prior_best: np.ndarray,
    q_completed: np.ndarray,
    rows_g: np.ndarray,
    pi_canon: np.ndarray,
    lc: np.ndarray,
    has_worlds: np.ndarray,
    n_ess: np.ndarray,
    z_crn: np.ndarray,
    gamma_purif: np.ndarray,
    is_tactical_high: np.ndarray | None,
    desc_np: np.ndarray | None,
    is_sashikomi: np.ndarray | None,
    dealin_probs_bk: np.ndarray | None,
    hero_top2_south: np.ndarray | None,
    use_split_half_guard: bool,
    k_eff: int,
    k_ar_eff: np.ndarray,
    w_eff: np.ndarray,
    pair_mu_se_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    sparta_dq_min: float,
    sparta_dq_min_tactical: float,
    sparta_z_min: float,
    sparta_risky_di_dq_min: float,
    sparta_risky_di_z_min: float,
    guard_z_min: float,
    guard_min_pi: float,
    guard_exempt_min_pi: float,
    di_drop_exempt_delta: float,
    guard_kan_min_pi: float,
    guard_kan_z_min: float,
    guard_blueprint_veto_pi: float,
    guard_blueprint_veto_z: float,
    di_guard_delta: float,
    di_guard_z_min: float,
    DESCs: Any = None,
) -> np.ndarray:
    from hydra3_tpu.search_opd_tpu import (
        DESC_COL_KIND,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_KAKAN,
        KIND_RIICHI_DISCARD,
        KIND_TSUMOGIRI,
    )

    g_sz = int(best_god.shape[0])
    del DESCs
    if safety_guard_on and bool(sparta_ev_mode):
        q_cand_g = q_completed[rows_g, best_god]
        q_pri_g = q_completed[rows_g, prior_best]
        dq_gain_cand = (q_cand_g - q_pri_g).astype(np.float32)
        dq_thr = (
            np.where(
                np.asarray(is_tactical_high, dtype=np.bool_),
                np.float32(sparta_dq_min_tactical),
                np.float32(sparta_dq_min),
            )
            if is_tactical_high is not None
            else np.full((g_sz,), np.float32(sparta_dq_min), dtype=np.float32)
        )
        ok_ev = dq_gain_cand >= dq_thr
        pi_cand = pi_canon[rows_g, best_god]
        if desc_np is not None:
            cand_kind = desc_np[rows_g, best_god, DESC_COL_KIND].astype(np.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = np.zeros((g_sz,), dtype=np.bool_)
            cand_is_disc = np.ones((g_sz,), dtype=np.bool_)
        if is_sashikomi is not None:
            sash_arr = np.asarray(is_sashikomi, dtype=np.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = np.zeros((g_sz,), dtype=np.bool_)
        if float(sparta_z_min) > 0.0 or float(sparta_risky_di_z_min) > 0.0:
            mu_ov, se_ov, _ = pair_mu_se_fn(best_god, prior_best)
            z_ov_raw = np.clip(
                mu_ov / np.maximum(se_ov, np.float32(1.0e-4)),
                np.float32(-50.0),
                np.float32(50.0),
            )
            z_ov = np.where(
                has_worlds & (lc >= 2) & (n_ess > np.float32(1.0)), z_ov_raw, np.float32(0.0)
            ).astype(np.float32)
        else:
            z_ov = z_crn
        if dealin_probs_bk is not None:
            di_bk_f = np.asarray(dealin_probs_bk, dtype=np.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & ((di_pri - di_cand) >= np.float32(di_drop_exempt_delta))
            di_risk_thr = (
                np.where(
                    np.asarray(hero_top2_south, dtype=np.bool_),
                    np.float32(0.01),
                    np.float32(0.02),
                )
                if hero_top2_south is not None
                else np.full((g_sz,), np.float32(0.02), dtype=np.float32)
            )
            risky_disc = cand_is_disc & (di_cand > di_pri + di_risk_thr)
            risky_dq_thr = (
                np.maximum(np.float32(2.0) * dq_thr, np.float32(sparta_risky_di_dq_min))
                if float(sparta_risky_di_dq_min) > 0.0
                else np.float32(2.0) * dq_thr
            )
            ok_di_ev = dq_gain_cand >= risky_dq_thr
            if float(sparta_risky_di_z_min) > 0.0:
                ok_di_ev = ok_di_ev & (z_ov >= np.float32(sparta_risky_di_z_min))
            ok_di = (~risky_disc) | ok_di_ev
        else:
            strong_di_drop = np.zeros((g_sz,), dtype=np.bool_)
            ok_di = np.ones((g_sz,), dtype=np.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = np.where(
            pi_floor_exempt,
            np.minimum(np.float32(guard_min_pi), np.float32(guard_exempt_min_pi)),
            np.float32(guard_min_pi),
        )
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= np.float32(guard_kan_min_pi)) & (dq_gain_cand >= np.float32(2.0) * dq_thr)
        )
        ok_z = (
            (z_ov >= np.float32(sparta_z_min)) | strong_di_drop
            if float(sparta_z_min) > 0.0
            else np.ones((g_sz,), dtype=np.bool_)
        )
        ov_allowed = ok_ev & ok_pi & ok_kan & ok_di & ok_z & (gamma_purif > np.float32(0.0))
        best_idx = np.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(np.int32)
    elif safety_guard_on and z0_f > 0.0:
        mu_ov, se_ov, d_ov = pair_mu_se_fn(best_god, prior_best)
        z_ov = np.clip(
            mu_ov / np.maximum(se_ov, np.float32(1.0e-4)), np.float32(-50.0), np.float32(50.0)
        )
        if use_split_half_guard and k_eff >= 2:
            k_valid_e = w_eff > np.float32(0.0)
            m0_e = (((k_ar_eff & 1) == 0) & k_valid_e).astype(np.float32)
            m1_e = (((k_ar_eff & 1) == 1) & k_valid_e).astype(np.float32)
            w0_s = np.sum(w_eff * m0_e, axis=-1)
            w1_s = np.sum(w_eff * m1_e, axis=-1)
            mu_h0 = np.sum(w_eff * m0_e * d_ov, axis=-1) / np.maximum(w0_s, np.float32(1.0e-30))
            mu_h1 = np.sum(w_eff * m1_e * d_ov, axis=-1) / np.maximum(w1_s, np.float32(1.0e-30))
            split_ok = np.where(
                (w0_s > np.float32(1.0e-12)) & (w1_s > np.float32(1.0e-12)),
                (mu_h0 > np.float32(0.0)) & (mu_h1 > np.float32(0.0)),
                mu_ov > np.float32(0.0),
            )
        elif use_split_half_guard:
            split_ok = mu_ov > np.float32(0.0)
        else:
            split_ok = np.ones((g_sz,), dtype=np.bool_)
        pi_cand = pi_canon[rows_g, best_god]
        pi_pri = pi_canon[rows_g, prior_best]
        if desc_np is not None:
            cand_kind = desc_np[rows_g, best_god, DESC_COL_KIND].astype(np.int32)
            is_kan = (cand_kind == KIND_ANKAN) | (cand_kind == KIND_KAKAN)
            cand_is_disc = (
                (cand_kind == KIND_DISCARD)
                | (cand_kind == KIND_TSUMOGIRI)
                | (cand_kind == KIND_RIICHI_DISCARD)
            )
        else:
            is_kan = np.zeros((g_sz,), dtype=np.bool_)
            cand_is_disc = np.ones((g_sz,), dtype=np.bool_)
        if is_sashikomi is not None:
            sash_arr = np.asarray(is_sashikomi, dtype=np.bool_)
            cand_is_sash = sash_arr[rows_g, best_god] if sash_arr.ndim == 2 else sash_arr
        else:
            cand_is_sash = np.zeros((g_sz,), dtype=np.bool_)
        if dealin_probs_bk is not None:
            di_bk_f = np.asarray(dealin_probs_bk, dtype=np.float32)
            di_cand = di_bk_f[rows_g, best_god]
            di_pri = di_bk_f[rows_g, prior_best]
            strong_di_drop = cand_is_disc & ((di_pri - di_cand) >= np.float32(di_drop_exempt_delta))
        else:
            di_cand = None
            di_pri = None
            strong_di_drop = np.zeros((g_sz,), dtype=np.bool_)
        pi_floor_exempt = cand_is_sash | strong_di_drop
        eff_min_pi = np.where(
            pi_floor_exempt,
            np.minimum(np.float32(guard_min_pi), np.float32(guard_exempt_min_pi)),
            np.float32(guard_min_pi),
        )
        ok_z = z_ov >= np.float32(guard_z_min)
        ok_pi = pi_cand >= eff_min_pi
        ok_kan = (~is_kan) | (
            (pi_cand >= np.float32(guard_kan_min_pi)) & (z_ov >= np.float32(guard_kan_z_min))
        )
        ok_bp = (pi_pri <= np.float32(guard_blueprint_veto_pi)) | (
            z_ov >= np.float32(guard_blueprint_veto_z)
        )
        ov_allowed = ok_z & ok_pi & ok_kan & ok_bp & split_ok
        if (
            di_cand is not None
            and di_pri is not None
            and hero_top2_south is not None
            and float(di_guard_z_min) > 0.0
        ):
            risky_push = np.asarray(hero_top2_south, dtype=np.bool_) & (
                (di_cand - di_pri) > np.float32(di_guard_delta)
            )
            di_guard_ok = (~risky_push) | (z_ov >= np.float32(di_guard_z_min))
            ov_allowed = ov_allowed & di_guard_ok
        best_idx = np.where(is_nonrule_ov & (~ov_allowed), prior_best, best_god).astype(np.int32)
    else:
        best_idx = best_god
    return best_idx
