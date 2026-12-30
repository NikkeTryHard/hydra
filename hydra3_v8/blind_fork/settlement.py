"""Runtime ESS OOF evaluation, truth conditioning, and settlement decomposition helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.blind_fork.calibration import fit_infonce_safebayes_calibration
from hydra3_v8.blind_fork.common import (
    _DISC_KINDS,
    _SEMI_ORACLE_MODES,
    _make_grouped_kfold_indices,
    decode_world_physics_masks,
)


def evaluate_runtime_ess_tempered_oof(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    valid_prop: np.ndarray,
    dup_mask: np.ndarray | None = None,
    *,
    group_ids: np.ndarray | None = None,
    k_folds: int = 5,
    ess_floor: float = 0.05,
    target_k_worlds: int = 64,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score OOF `(alpha*, beta*)` under exact runtime `safebayes_temper_weights_np` ESS tempering.

    On each grouped fold, fits `(alpha_fold, beta_fold)` on the training split and applies live S6
    root-dependent ESS tempering (`rt.safebayes_temper_weights_np` over the deployment pool `C`
    only, zero `w*` leakage into `eta_eff`) to evaluate aligned OOF `L_dep`, `NLL`, rank, `ESS`,
    and `mean_eta_eff`. When `base_offset` (`[N, K]`) is provided, adds fixed `1.0 * base_offset`
    to both `w*` and pool `C`.
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    n_in, k_tot = int(s.shape[0]), int(s.shape[1])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
    dm: np.ndarray | None = None
    if dup_mask is not None:
        dm = np.asarray(dup_mask, dtype=bool)
        if dm.shape != s.shape:
            raise ValueError(f"dup_mask shape {dm.shape} != {s.shape}")
    g_ids: np.ndarray | None = None
    if group_ids is not None:
        g_ids = np.asarray(group_ids).reshape(-1)
        if int(g_ids.shape[0]) != n_in:
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {n_in}")
    vp_raw = np.asarray(valid_prop)
    if vp_raw.shape == (n_in, k_tot):
        vp_c = vp_raw[:, 1:] > 0
    elif vp_raw.shape == (n_in, k_tot - 1):
        vp_c = vp_raw > 0
    else:
        raise ValueError(f"valid_prop shape {vp_raw.shape} incompatible with ({n_in}, {k_tot})")

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0])
    pool_ok_all = vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:])
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, pool_ok = s[row_ok], ll[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if dm is not None:
        dm = dm[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {
            "n_roots": 0,
            "k_pool": k_tot - 1,
            "k_folds": 0,
            "grouped_cv": g_ids is not None,
            "n_groups": 0,
            "ess_floor": float(ess_floor),
            "target_k_worlds": int(target_k_worlds),
            "oof_nll": 0.0,
            "oof_l_dep": 0.0,
            "top1": 0.0,
            "top5": 0.0,
            "top16": 0.0,
            "mean_rank": 0.0,
            "ess": 0.0,
            "ess_frac": 0.0,
            "mean_eta_eff": 0.0,
            "mean_beta_requested": 0.0,
            "tempered_root_frac": 0.0,
        }

    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    oof_l_dep = np.zeros(n_rows, dtype=np.float64)
    oof_nll = np.zeros(n_rows, dtype=np.float64)
    oof_rk = np.zeros(n_rows, dtype=np.float64)
    oof_ess = np.zeros(n_rows, dtype=np.float64)
    oof_ess_frac = np.zeros(n_rows, dtype=np.float64)
    oof_eta_eff = np.zeros(n_rows, dtype=np.float64)
    oof_beta_req = np.zeros(n_rows, dtype=np.float64)
    oof_tempered = np.zeros(n_rows, dtype=np.float64)
    for tr, va in splits:
        cal_tr = fit_infonce_safebayes_calibration(
            s[tr],
            ll[tr],
            dup_mask=(None if dm is None else dm[tr]),
            k_folds=1,
            base_offset=(None if bo is None else bo[tr]),
        )
        a_f = float(cal_tr["alpha_star"])
        b_f = float(cal_tr["beta_star"])
        eta_req = max(0.0, b_f)
        s_va, l_va, ok_va = s[va], ll[va], pool_ok[va]
        s_pool = np.where(ok_va, np.nan_to_num(s_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        l_pool = np.where(ok_va, np.nan_to_num(l_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        if bo is not None:
            o_va = bo[va]
            o_pool = np.where(
                ok_va, np.nan_to_num(o_va[:, 1:], nan=0.0, posinf=0.0, neginf=0.0), 0.0
            )
            base_pool = o_pool + a_f * s_pool
            o0_va: np.ndarray | float = o_va[:, 0]
        else:
            base_pool = a_f * s_pool
            o0_va = 0.0
        log_w_c, w_c, eta_eff_va, _ = rt.safebayes_temper_weights_np(
            base_pool,
            l_pool,
            ok_va.astype(np.uint8),
            np.ones(int(va.size), dtype=np.uint8),
            eta_req,
            float(ess_floor),
            target_k_worlds=int(target_k_worlds),
        )
        z0 = o0_va + a_f * s_va[:, 0] + eta_eff_va * l_va[:, 0]
        zc = np.where(ok_va, log_w_c, -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_va, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        lse_c = mx[:, 0] + np.log(se[:, 0])
        oof_l_dep[va] = lse_c - z0
        oof_nll[va] = np.logaddexp(z0, lse_c) - z0
        oof_rk[va] = (
            1.0
            + np.sum(ok_va & (zc > z0[:, None]), axis=1)
            + 0.5 * np.sum(ok_va & (zc == z0[:, None]), axis=1)
        )
        ess_va = 1.0 / np.maximum(np.sum(w_c * w_c, axis=1), 1.0e-30)
        nv_va = np.maximum(np.sum(ok_va, axis=1), 1).astype(np.float64)
        oof_ess[va] = ess_va
        oof_ess_frac[va] = ess_va / nv_va
        oof_eta_eff[va] = eta_eff_va
        oof_beta_req[va] = eta_req
        oof_tempered[va] = (eta_eff_va < eta_req - 1.0e-6).astype(np.float64)

    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": len(splits),
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "ess_floor": float(ess_floor),
        "target_k_worlds": int(target_k_worlds),
        "oof_nll": float(np.mean(oof_nll)),
        "oof_l_dep": float(np.mean(oof_l_dep)),
        "top1": float(np.mean(oof_rk <= 1.0)),
        "top5": float(np.mean(oof_rk <= 5.0)),
        "top16": float(np.mean(oof_rk <= 16.0)),
        "mean_rank": float(np.mean(oof_rk)),
        "ess": float(np.mean(oof_ess)),
        "ess_frac": float(np.mean(oof_ess_frac)),
        "mean_eta_eff": float(np.mean(oof_eta_eff)),
        "mean_beta_requested": float(np.mean(oof_beta_req)),
        "tempered_root_frac": float(np.mean(oof_tempered)),
    }


def _extract_shortlist_tile_mask_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray]
) -> np.ndarray:
    """Build `[G, 34]` float32 mask of ALL shortlisted discard tile faces per root."""
    g_sz = len(h_cands)
    mask = np.zeros((g_sz, 34), dtype=np.float32)
    if g_sz == 0:
        return mask
    db = np.asarray(desc_bk_h, dtype=np.int32)
    for g, cs in enumerate(h_cands):
        for slot in np.asarray(cs, dtype=np.int32).tolist():
            kind = int(db[g, slot, rt.DESC_COL_KIND])
            face = int(db[g, slot, rt.DESC_COL_PRIMARY_FACE])
            if kind in _DISC_KINDS and 0 <= face < 34:
                mask[g, face] = 1.0
    return mask


def _condition_worlds_on_truth_mask(
    w_prop: np.ndarray,
    wv_prop: np.ndarray,
    phys_prop: np.ndarray,
    base_lw: np.ndarray,
    w_true: np.ndarray,
    phys_true: np.ndarray,
    cand_tile_mask: np.ndarray | None,
    mode: str,
    *,
    w_true_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Semi-oracle truth-mask conditioning for the 4-step telescopic gap attribution ladder.

    Strictly nested modes:
      - `"tenpai_non_rii"`: matches true tenpai status on all non-Riichi opponent seats.
      - `"lr_shortlist"`: `tenpai_non_rii` + exact per-seat legal-Ron mask on `cand_tile_mask`.
      - `"lr_shortlist_value"`: `lr_shortlist` + exact `(0 | 1..2 | >=3)` dora+red tier on seats
        with active shortlist legal-Ron.

    When >= 1 proposal world matches on root `g`, applies exact Bayes conditioning (preserving
    `base_lw` on matching worlds, masking non-matching to `-inf`, zero `w_true` leakage). When
    0 proposal worlds match (proposal support hole), injects `w_true[g]` at slot 0 and reports
    `fallback_true_rate`.
    """
    if mode not in _SEMI_ORACLE_MODES:
        raise ValueError(f"Unsupported semi-oracle mode={mode!r}; expected {_SEMI_ORACLE_MODES}")
    wp = np.asarray(w_prop, dtype=np.uint8)
    wvp = np.asarray(wv_prop, dtype=np.uint8)
    pp = np.asarray(phys_prop, dtype=np.uint32)
    blw = np.asarray(base_lw, dtype=np.float64)
    wt = np.asarray(w_true, dtype=np.uint8)
    pt = np.asarray(phys_true, dtype=np.uint32)
    if wt.ndim == 4 and wt.shape[1] == 1:
        wt = wt[:, 0]
    if pt.ndim == 4 and pt.shape[1] == 1:
        pt = pt[:, 0]
    if wp.ndim != 4 or wp.shape[2:] != (4, 37):
        raise ValueError(f"w_prop must have shape (G, K, 4, 37), got {wp.shape}")
    g_sz, k_sz = int(wp.shape[0]), int(wp.shape[1])
    if wvp.shape != (g_sz, k_sz) or blw.shape != (g_sz, k_sz) or pp.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(
            f"Shape mismatch: w_prop={wp.shape}, wv={wvp.shape}, lw={blw.shape}, phys={pp.shape}"
        )
    if wt.shape != (g_sz, 4, 37) or pt.shape != (g_sz, 3, 4):
        raise ValueError(f"True world/phys shape mismatch: w_true={wt.shape}, phys_true={pt.shape}")
    if g_sz == 0 or k_sz == 0:
        return (
            wp.copy(),
            wvp.copy(),
            blw.copy(),
            {
                "n_roots": float(g_sz),
                "mean_match_frac": 0.0,
                "matched_root_rate": 0.0,
                "fallback_true_rate": 0.0,
                "mean_matched_worlds": 0.0,
            },
        )

    wtv = (
        np.ones(g_sz, dtype=bool)
        if w_true_valid is None
        else (np.asarray(w_true_valid).reshape(-1) > 0)
    )
    if int(wtv.size) != g_sz:
        raise ValueError(f"w_true_valid length {int(wtv.size)} != G={g_sz}")

    _, lr_p, ten_p, _ = decode_world_physics_masks(pp)
    _, lr_t, ten_t, rii_t = decode_world_physics_masks(pt)
    valid = (wvp > 0) & np.isfinite(blw)

    non_rii = ~rii_t[:, None, :]
    match = valid & np.all((~non_rii) | (ten_p == ten_t[:, None, :]), axis=-1)

    if mode in ("lr_shortlist", "lr_shortlist_value"):
        if cand_tile_mask is None:
            cand_bits = np.full((g_sz,), (np.uint64(1) << np.uint64(34)) - np.uint64(1), np.uint64)
        else:
            cm = np.asarray(cand_tile_mask, dtype=np.float32)
            if cm.shape != (g_sz, 34):
                raise ValueError(f"cand_tile_mask shape {cm.shape} != ({g_sz}, 34)")
            bits34 = (np.uint64(1) << np.arange(34, dtype=np.uint64))[None, :]
            cand_bits = np.bitwise_or.reduce((cm > 0.5).astype(np.uint64) * bits34, axis=-1)
        lr_p_c = lr_p & cand_bits[:, None, None]
        lr_t_c = lr_t & cand_bits[:, None]
        match = match & np.all(lr_p_c == lr_t_c[:, None, :], axis=-1)
        if mode == "lr_shortlist_value":
            dora_p = (pp[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
            dora_t = (pt[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
            tier_p = np.where(dora_p >= 3, 2, np.where(dora_p >= 1, 1, 0))
            tier_t = np.where(dora_t >= 3, 2, np.where(dora_t >= 1, 1, 0))
            has_sl_ron = lr_t_c[:, None, :] != np.uint64(0)
            match = match & np.all((~has_sl_ron) | (tier_p == tier_t[:, None, :]), axis=-1)

    w_out = wp.copy()
    wv_out = wvp.copy()
    lw_out = blw.copy()
    n_valid_r = np.sum(valid, axis=-1)
    n_match_r = np.sum(match, axis=-1)
    n_matched_roots = 0
    n_fallback_roots = 0
    match_fracs: list[float] = []
    matched_cnts: list[float] = []
    n_eval_roots = 0

    for g in range(g_sz):
        if not bool(wtv[g]):
            continue
        n_eval_roots += 1
        nm = int(n_match_r[g])
        nv = int(n_valid_r[g])
        match_fracs.append(float(nm) / float(max(nv, 1)))
        matched_cnts.append(float(nm))
        if nm >= 1:
            n_matched_roots += 1
            mg = match[g]
            wv_out[g] = mg.astype(np.uint8)
            lw_out[g] = np.where(mg, blw[g], -np.inf)
        else:
            n_fallback_roots += 1
            w_out[g, 0] = wt[g]
            wv_out[g] = 0
            wv_out[g, 0] = 1
            lw_out[g] = -np.inf
            lw_out[g, 0] = 0.0

    den = float(max(n_eval_roots, 1))
    stats = {
        "n_roots": float(n_eval_roots),
        "mean_match_frac": float(np.mean(match_fracs)) if match_fracs else 0.0,
        "matched_root_rate": float(n_matched_roots) / den if n_eval_roots else 0.0,
        "fallback_true_rate": float(n_fallback_roots) / den if n_eval_roots else 0.0,
        "mean_matched_worlds": float(np.mean(matched_cnts)) if matched_cnts else 0.0,
    }
    return w_out, wv_out, lw_out, stats


def _decompose_settlement_metric(
    y_ron: np.ndarray,
    s_true: np.ndarray,
    d_true: np.ndarray,
    p_w: np.ndarray,
    s_w: np.ndarray,
    d_w: np.ndarray,
) -> dict[str, float]:
    """Exact settlement MSE & bias decomposition into Ron prob, cond severity, and wait-val cov."""
    n = int(y_ron.size)
    ks = (
        "n_pairs",
        "mse_total",
        "rmse_total",
        "mean_pred",
        "mean_true",
        "bias_total",
        "binary_ron_brier",
        "binary_ron_bias",
        "mean_ron_pred",
        "mean_ron_true",
        "mse_binary_ron",
        "mse_severity",
        "mse_wait_value_cross",
        "mse_const_sev",
        "cond_sev_true",
        "cond_sev_worlds",
        "cond_sev_bias",
        "cond_sev_bias_covered",
        "bias_from_ron_prob",
        "bias_from_cond_sev",
        "wait_value_cov_gap",
        "cov_p_s_worlds",
        "n_true_rons",
        "n_covered_true_rons",
    )
    if n == 0:
        return dict.fromkeys(ks, 0.0)
    sum_y = float(np.sum(y_ron))
    sum_p = float(np.sum(p_w))
    mu_s_true = float(np.sum(y_ron * s_true)) / sum_y if sum_y > 1.0e-12 else 0.0
    mu_s_worlds = float(np.sum(p_w * s_w)) / sum_p if sum_p > 1.0e-12 else 0.0
    cov_m = (y_ron > 0.5) & (p_w > 1.0e-12)
    n_cov = int(np.sum(cov_m))
    cond_sev_bias_cov = float(np.mean(s_true[cov_m] - s_w[cov_m])) if n_cov > 0 else 0.0

    mse_total = float(np.mean((d_w - d_true) ** 2))
    ron_brier = float(np.mean((p_w - y_ron) ** 2))
    err_bin = mu_s_true * (p_w - y_ron)
    err_sev = p_w * (s_w - mu_s_true) - y_ron * (s_true - mu_s_true)
    mse_bin = float(np.mean(err_bin * err_bin))
    mse_sev = float(np.mean(err_sev * err_sev))
    mse_cross = float(2.0 * np.mean(err_bin * err_sev))
    mse_const = float(np.mean((p_w * mu_s_true - d_true) ** 2))

    mean_p, mean_y = float(np.mean(p_w)), float(np.mean(y_ron))
    mean_pred, mean_true = float(np.mean(d_w)), float(np.mean(d_true))
    bias_from_ron = (mean_y - mean_p) * mu_s_true
    bias_from_sev = mean_p * (mu_s_true - mu_s_worlds)
    wait_val_cov_gap = float(np.mean(y_ron * (1.0 - p_w) * (s_true - mu_s_true)))
    act_w = p_w > 1.0e-12
    cov_p_s_w = (
        float(np.mean(p_w * s_w) - mean_p * float(np.mean(s_w[act_w])))
        if bool(np.any(act_w))
        else 0.0
    )
    vals = (
        float(n),
        mse_total,
        math.sqrt(max(0.0, mse_total)),
        mean_pred,
        mean_true,
        mean_pred - mean_true,
        ron_brier,
        mean_p - mean_y,
        mean_p,
        mean_y,
        mse_bin,
        mse_sev,
        mse_cross,
        mse_const,
        mu_s_true,
        mu_s_worlds,
        mu_s_true - mu_s_worlds,
        cond_sev_bias_cov,
        bias_from_ron,
        bias_from_sev,
        wait_val_cov_gap,
        cov_p_s_w,
        sum_y,
        float(n_cov),
    )
    return dict(zip(ks, vals))


def _reversal_stats_for_roots(
    ref_list: Sequence[np.ndarray], score_list: Sequence[np.ndarray], tol: float
) -> dict[str, float]:
    n_tot = len(ref_list)
    ks = (
        "n_roots",
        "n_nontrivial",
        "n_reversals",
        "reversal_rate",
        "reversal_rate_nontrivial",
        "mean_regret",
        "mean_regret_nontrivial",
    )
    if n_tot == 0:
        return dict.fromkeys(ks, 0.0)
    revs: list[float] = []
    regs: list[float] = []
    nt_revs: list[float] = []
    nt_regs: list[float] = []
    for l_ref, p_sc in zip(ref_list, score_list):
        min_l = float(np.min(l_ref))
        max_l = float(np.max(l_ref))
        min_p = float(np.min(p_sc))
        min_p_m = p_sc <= (min_p + 1.0e-12)
        rev = float(np.mean(l_ref[min_p_m] > (min_l + tol)))
        reg = float(np.mean(l_ref[min_p_m]) - min_l)
        revs.append(rev)
        regs.append(reg)
        if (max_l - min_l) > tol:
            nt_revs.append(rev)
            nt_regs.append(reg)
    n_nt = len(nt_revs)
    return {
        "n_roots": float(n_tot),
        "n_nontrivial": float(n_nt),
        "n_reversals": float(np.sum(revs)),
        "reversal_rate": float(np.mean(revs)),
        "reversal_rate_nontrivial": float(np.mean(nt_revs)) if n_nt else 0.0,
        "mean_regret": float(np.mean(regs)),
        "mean_regret_nontrivial": float(np.mean(nt_regs)) if n_nt else 0.0,
    }
