"""InfoNCE SafeBayes and shortlist proposal-capacity calibration helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.blind_fork.common import (
    _DISC_KINDS,
    _make_grouped_kfold_indices,
    decode_world_physics_masks,
)


def fit_infonce_safebayes_calibration(
    s_nce: np.ndarray,
    log_l_sb: np.ndarray,
    dup_mask: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
    *,
    k_folds: int = 5,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit exact 2-param convex `(alpha, beta)` via damped Newton (20 iters, 2x2 Hessian)."""
    s, ll = np.asarray(s_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] arrays, got {s.shape} and {ll.shape}")
    k_tot = int(s.shape[1])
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
        if int(g_ids.shape[0]) != int(s.shape[0]):
            raise ValueError(f"group_ids length {int(g_ids.shape[0])} != {int(s.shape[0])}")
    good_rows = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0])
    if bo is not None:
        good_rows = good_rows & np.isfinite(bo[:, 0])
    s, ll = s[good_rows], ll[good_rows]
    if bo is not None:
        bo = bo[good_rows]
    if dm is not None:
        dm = dm[good_rows]
    if g_ids is not None:
        g_ids = g_ids[good_rows]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"alpha_star": 0.0, "beta_star": 0.0, "grad_norm": 0.0, "n_roots": 0, "configs": {}}
    masked = (~np.isfinite(s)) | (~np.isfinite(ll))
    if bo is not None:
        masked = masked | (~np.isfinite(bo))
    if dm is not None:
        masked = masked | dm
    masked[:, 0] = False
    sc = np.where(masked, 0.0, np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0))
    lc = np.where(masked, 0.0, np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0))
    oc = (
        np.zeros_like(sc, dtype=np.float64)
        if bo is None
        else np.where(masked, 0.0, np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0))
    )
    sk = ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac")

    def _eval_subset(
        sc_u: np.ndarray,
        lc_u: np.ndarray,
        oc_u: np.ndarray,
        mask_u: np.ndarray,
        a: float,
        b: float,
    ) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        z = np.where(mask_u, -1.0e30, oc_u + a * sc_u + b * lc_u)
        mx = np.max(z, axis=1, keepdims=True)
        ex = np.where(mask_u, 0.0, np.exp(np.maximum(z - mx, -700.0)))
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        p = ex / se
        nll = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z[:, 0]))
        ms, ml = np.sum(p * sc_u, axis=1), np.sum(p * lc_u, axis=1)
        grad = np.array([float(np.mean(ms - sc_u[:, 0])), float(np.mean(ml - lc_u[:, 0]))])
        ds, dl = sc_u - ms[:, None], lc_u - ml[:, None]
        h00 = float(np.mean(np.sum(p * ds * ds, axis=1)))
        h01 = float(np.mean(np.sum(p * ds * dl, axis=1)))
        h11 = float(np.mean(np.sum(p * dl * dl, axis=1)))
        z0, zn = z[:, :1], z[:, 1:]
        neg_ok_u = ~mask_u[:, 1:]
        n_val_u = np.maximum(np.sum(~mask_u, axis=1), 1).astype(np.float64)
        rk = 1.0 + np.sum(neg_ok_u & (zn > z0), 1) + 0.5 * np.sum(neg_ok_u & (zn == z0), 1)
        ess_r = 1.0 / np.maximum(np.sum(p * p, axis=1), 1.0e-30)
        v1 = (float(a), float(b), nll, float(np.mean(rk <= 1.0)), float(np.mean(rk <= 5.0)))
        v2 = (float(np.mean(rk <= 16.0)), float(np.mean(rk)), float(np.mean(ess_r)))
        st = dict(zip(sk, (*v1, *v2, float(np.mean(ess_r / n_val_u)))))
        return nll, grad, np.array([[h00, h01], [h01, h11]], np.float64), st

    def _fit_newton(
        sc_u: np.ndarray, lc_u: np.ndarray, oc_u: np.ndarray, mask_u: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        theta, damp, eye2 = np.array([1.0, 0.0], np.float64), 1.0e-8, np.eye(2, dtype=np.float64)
        cur_nll, grad, hess, opt_st = _eval_subset(sc_u, lc_u, oc_u, mask_u, 1.0, 0.0)
        for _ in range(20):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye2, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(16):
                cand = theta - lr * step
                cn, cg, ch, cst = _eval_subset(
                    sc_u, lc_u, oc_u, mask_u, float(cand[0]), float(cand[1])
                )
                if math.isfinite(cn) and cn <= cur_nll - 1.0e-4 * lr * max(slope, 0.0):
                    theta, cur_nll, grad, hess, opt_st = cand, cn, cg, ch, cst
                    damp, ok = max(1.0e-9, damp * 0.5), True
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return theta, grad, opt_st

    theta, grad, opt_st = _fit_newton(sc, lc, oc, masked)
    cfgs = {
        "infonce_only": _eval_subset(sc, lc, oc, masked, 1.0, 0.0)[3],
        "safebayes_only": _eval_subset(sc, lc, oc, masked, 0.0, 0.35)[3],
        "naive_sum": _eval_subset(sc, lc, oc, masked, 1.0, 0.35)[3],
        "optimal": opt_st,
    }
    res: dict[str, Any] = {
        "alpha_star": float(theta[0]),
        "beta_star": float(theta[1]),
        "grad_norm": float(np.linalg.norm(grad)),
        "n_roots": n_rows,
        "k_total": k_tot,
        "n_masked_neg": int(np.sum(masked[:, 1:])),
        "configs": cfgs,
    }
    if int(k_folds) >= 2:
        splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
        oof_nll = np.zeros(n_rows, dtype=np.float64)
        oof_rk = np.zeros(n_rows, dtype=np.float64)
        oof_ess = np.zeros(n_rows, dtype=np.float64)
        oof_ess_frac = np.zeros(n_rows, dtype=np.float64)
        fold_recs: list[dict[str, float | int]] = []
        for f_i, (tr, va) in enumerate(splits):
            th_f, _, _ = _fit_newton(sc[tr], lc[tr], oc[tr], masked[tr])
            a_f, b_f = float(th_f[0]), float(th_f[1])
            fold_recs.append({"fold": f_i, "n_val": int(va.size), "alpha": a_f, "beta": b_f})
            z_va = np.where(masked[va], -1.0e30, oc[va] + a_f * sc[va] + b_f * lc[va])
            mx_va = np.max(z_va, axis=1, keepdims=True)
            ex_va = np.where(masked[va], 0.0, np.exp(np.maximum(z_va - mx_va, -700.0)))
            se_va = np.maximum(np.sum(ex_va, axis=1, keepdims=True), 1.0e-300)
            p_va = ex_va / se_va
            oof_nll[va] = mx_va[:, 0] + np.log(se_va[:, 0]) - z_va[:, 0]
            neg_ok_va = ~masked[va, 1:]
            z0_va, zn_va = z_va[:, :1], z_va[:, 1:]
            oof_rk[va] = (
                1.0
                + np.sum(neg_ok_va & (zn_va > z0_va), axis=1)
                + 0.5 * np.sum(neg_ok_va & (zn_va == z0_va), axis=1)
            )
            ess_va = 1.0 / np.maximum(np.sum(p_va * p_va, axis=1), 1.0e-30)
            n_val_va = np.maximum(np.sum(~masked[va], axis=1), 1).astype(np.float64)
            oof_ess[va] = ess_va
            oof_ess_frac[va] = ess_va / n_val_va
        res["oof_cv"] = {
            "k_folds": len(splits),
            "grouped": g_ids is not None,
            "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
            "alpha_mean": float(np.mean([r["alpha"] for r in fold_recs])),
            "beta_mean": float(np.mean([r["beta"] for r in fold_recs])),
            "nll": float(np.mean(oof_nll)),
            "top1": float(np.mean(oof_rk <= 1.0)),
            "top5": float(np.mean(oof_rk <= 5.0)),
            "top16": float(np.mean(oof_rk <= 16.0)),
            "mean_rank": float(np.mean(oof_rk)),
            "ess": float(np.mean(oof_ess)),
            "ess_frac": float(np.mean(oof_ess_frac)),
            "folds": fold_recs,
        }
    return res


def extract_world_summary_physics_4d(phys_u32: np.ndarray) -> np.ndarray:
    """Extract compact 4D summary physics `[..., 4]` (tenpai, legal_ron, wait_live, high_dora_ron)."""
    p = np.asarray(phys_u32, dtype=np.uint32)
    _, lr, ten, _ = decode_world_physics_masks(p)
    w2 = p[..., 2]
    wait_live = np.minimum((w2 >> np.uint32(16)) & np.uint32(0xFF), np.uint32(12)).astype(
        np.float64
    )
    dora_red = (w2 >> np.uint32(24)) & np.uint32(0xFF)
    has_lr = lr != np.uint64(0)
    f0 = np.mean(ten.astype(np.float64), axis=-1)
    f1 = np.mean(has_lr.astype(np.float64), axis=-1)
    f2 = np.mean(wait_live / 12.0, axis=-1)
    f3 = np.mean((has_lr & (dora_red >= np.uint32(3))).astype(np.float64), axis=-1)
    return np.stack([f0, f1, f2, f3], axis=-1)


def _softmax_valid_weights_np(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute row-normalized posterior softmax weights over valid, finite proposal slots.

    Clamps shifted log-weights at `-700.0` so every valid world remains strictly positive
    (never underflowing to `0.0`), while invalid/non-finite slots receive exact `0.0` weight.
    """
    sc = np.asarray(scores, dtype=np.float64)
    vb = (np.asarray(valid) > 0) & np.isfinite(sc)
    if sc.ndim != 2 or vb.shape != sc.shape:
        raise ValueError(f"scores {sc.shape} and valid {vb.shape} must be matching 2D arrays")
    if sc.shape[0] == 0 or sc.shape[1] == 0:
        return np.zeros_like(sc, dtype=np.float64)
    mx = np.max(np.where(vb, sc, -np.inf), axis=1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    ex = np.where(vb, np.exp(np.maximum(np.where(vb, sc - mx, -700.0), -700.0)), 0.0)
    se = np.sum(ex, axis=1, keepdims=True)
    return np.where(vb & (se > 0.0), ex / np.maximum(se, 1.0e-300), 0.0)


def shortlist_proposal_capacity_stages(
    phys_pre_u32: np.ndarray | None,
    phys_post_u32: np.ndarray,
    phys_true_u32: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    *,
    pre_weights: np.ndarray | None = None,
    weights_post: np.ndarray | None = None,
    sh_prefixes: Sequence[int] = (32, 16),
    valid_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pre-resample, post-resample, and SeqHalving prefix OT capacity bounds on shortlists."""
    pp_post = np.asarray(phys_post_u32, dtype=np.uint32)
    if pp_post.ndim != 4 or pp_post.shape[2:] != (3, 4):
        raise ValueError(f"phys_post_u32 must have shape (G, K, 3, 4), got {pp_post.shape}")
    g_cnt, k_post = int(pp_post.shape[0]), int(pp_post.shape[1])
    pp_pre: np.ndarray | None = None
    if phys_pre_u32 is not None:
        pp_pre = np.asarray(phys_pre_u32, dtype=np.uint32)
        if pp_pre.ndim != 4 or pp_pre.shape[0] != g_cnt or pp_pre.shape[2:] != (3, 4):
            raise ValueError(
                f"phys_pre_u32 must have shape ({g_cnt}, K_pre, 3, 4), got {pp_pre.shape}"
            )
    w_pre: np.ndarray | None = None
    if pre_weights is not None:
        if pp_pre is None:
            raise ValueError("pre_weights requires phys_pre_u32")
        w_pre = np.asarray(pre_weights, dtype=np.float64)
        k_pre = int(pp_pre.shape[1])
        if w_pre.shape != (g_cnt, k_pre):
            raise ValueError(f"pre_weights shape {w_pre.shape} != {(g_cnt, k_pre)}")
        if (not bool(np.all(np.isfinite(w_pre)))) or bool(np.any(w_pre < 0.0)):
            raise ValueError("pre_weights must be finite and >= 0.0")
    pt = np.asarray(phys_true_u32, dtype=np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pt.ndim != 3 or pt.shape != (g_cnt, 3, 4):
        raise ValueError(f"phys_true_u32 must have shape ({g_cnt}, 3, 4), got {pt.shape}")
    db = np.asarray(desc_bk, dtype=np.int32)
    if db.ndim != 3 or db.shape[0] != g_cnt:
        raise ValueError(f"desc_bk must be 3D with leading dim {g_cnt}, got {db.shape}")
    if len(cand_slots) != g_cnt:
        raise ValueError(f"cand_slots length {len(cand_slots)} != {g_cnt}")
    vt = None if valid_true is None else (np.asarray(valid_true).reshape(-1) > 0)
    if vt is not None and int(vt.size) != g_cnt:
        raise ValueError(f"valid_true length {int(vt.size)} != {g_cnt}")
    if weights_post is None:
        w_post = np.ones((g_cnt, k_post), dtype=np.float64)
    else:
        w_post = np.asarray(weights_post, dtype=np.float64)
        if w_post.shape != (g_cnt, k_post):
            raise ValueError(f"weights_post shape {w_post.shape} != {(g_cnt, k_post)}")
        if (not bool(np.all(np.isfinite(w_post)))) or bool(np.any(w_post < 0.0)):
            raise ValueError("weights_post must be finite and >= 0.0")
    pairs: list[tuple[int, int]] = []
    for g, slots in enumerate(cand_slots):
        if vt is not None and not bool(vt[g]):
            continue
        for sl in np.asarray(slots, dtype=np.int32).tolist():
            face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
            if int(db[g, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                pairs.append((g, face))
    n_pairs = len(pairs)
    if n_pairs == 0 or g_cnt == 0 or k_post == 0:
        return {"n_pairs": 0, "stages": {}}
    g_idx = np.asarray([p[0] for p in pairs], dtype=np.int32)
    bits = np.uint64(1) << np.asarray([p[1] for p in pairs], dtype=np.uint64)

    def _any_masks(pu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, lr, _, _ = decode_world_physics_masks(pu)
        dora = (pu[..., 2] >> np.uint32(24)) & np.uint32(0xFF)
        lr_hv = np.where(dora >= np.uint32(3), lr, np.uint64(0))
        return (
            lr[..., 0] | lr[..., 1] | lr[..., 2],
            lr_hv[..., 0] | lr_hv[..., 1] | lr_hv[..., 2],
        )

    t_lr, t_hv = _any_masks(pt)
    y_lr = (t_lr[g_idx] & bits) != 0
    y_hv = (t_hv[g_idx] & bits) != 0

    def _stage_stats(
        pu: np.ndarray, ww: np.ndarray | None, *, mask_zero_weight_cov: bool = True
    ) -> dict[str, Any]:
        ks = int(pu.shape[1])
        m_lr, m_hv = _any_masks(pu)
        if ww is None:
            pw = np.full((g_cnt, ks), 1.0 / max(ks, 1), dtype=np.float64)
            pos_w: np.ndarray | None = None
        else:
            ws = np.sum(ww, axis=1, keepdims=True)
            pw = np.where(ws > 0.0, ww / np.maximum(ws, 1.0e-30), 0.0)
            pos_w = (ww[g_idx] > 0.0) if mask_zero_weight_cov else None
        pw_p = pw[g_idx]
        res_s: dict[str, Any] = {"k_stage": ks}
        for tag, mm, yy in (("legal_ron", m_lr, y_lr), ("high_value_ron", m_hv, y_hv)):
            hit_pk = (mm[g_idx] & bits[:, None]) != 0
            if pos_w is not None:
                hit_pk = hit_pk & pos_w
            cov = np.any(hit_pk, axis=1)
            p_event = float(np.mean(yy))
            p_cov = float(np.mean(cov))
            p_sel = float(np.mean(np.sum(pw_p * hit_pk.astype(np.float64), axis=1)))
            p_hit = float(np.mean(cov[yy])) if bool(np.any(yy)) else 0.0
            res_s[tag] = {
                "p_event": p_event,
                "p_cov": p_cov,
                "p_sel": p_sel,
                "p_hit_given_event": p_hit,
                "ot_floor": p_event - p_cov,
                "ot_floor_pos": max(0.0, p_event - p_cov),
                "missed_event_mass": float(np.mean(yy & (~cov))),
            }
        return res_s

    stages: dict[str, Any] = {}
    if pp_pre is not None and int(pp_pre.shape[1]) > 0:
        # Keep pre_resample proposal coverage (`p_cov`, `p_hit_given_event`) intact across the
        # full proposal bank while weighting `p_sel` by normalized posterior `pre_weights`.
        stages["pre_resample"] = _stage_stats(pp_pre, w_pre, mask_zero_weight_cov=False)
    stages["post_resample"] = _stage_stats(pp_post, w_post, mask_zero_weight_cov=True)
    for p_len in sh_prefixes:
        kp = min(max(int(p_len), 1), k_post)
        stages[f"prefix_{int(p_len)}"] = _stage_stats(
            pp_post[:, :kp], w_post[:, :kp], mask_zero_weight_cov=True
        )
    return {"n_pairs": n_pairs, "stages": stages}
