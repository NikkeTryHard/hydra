"""Deployment-pool residual CV and frozen-scale dep_phys 6D fit helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hydra3_v8.blind_fork.calibration import (
    extract_world_summary_physics_4d,
    fit_infonce_safebayes_calibration,
)
from hydra3_v8.blind_fork.common import _make_grouped_kfold_indices


def fit_deployment_pool_residual(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    phys_feats: np.ndarray,
    valid_prop: np.ndarray,
    k_folds: int = 5,
    ridge_l2: float = 0.1,
    *,
    alpha_nce: float = 1.0,
    beta_nce: float = 0.0,
    group_ids: np.ndarray | None = None,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold CV fit of deployment-pool objective `E[lse_{w in C} s(w) - s(w*)]` with full ridge.

    Pool `C` is strictly `col 1..K-1` (NEVER masking `wp == wt`, only `valid_prop == 0` or
    non-finite entries); full-vector L2 anchors `(a - alpha_nce)^2 + (b - beta_nce)^2 + ||gamma||^2`.
    When `base_offset` (`[N, K]`) is provided, adds fixed `1.0 * base_offset` to both col 0 (`w*`)
    and pool cols `1..K-1` (`C`), matching deployed `_runtime.py` (`log_w_mis + alpha * g + ...`).
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    pf = np.asarray(phys_feats, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    if pf.ndim == 4 and pf.shape[2:] == (3, 4):
        pf = extract_world_summary_physics_4d(pf)
    if pf.ndim != 3 or pf.shape[:2] != s.shape:
        raise ValueError(f"phys_feats shape {pf.shape} incompatible with {s.shape}")
    n_in, k_tot, d_pf = int(s.shape[0]), int(s.shape[1]), int(pf.shape[2])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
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
    lam = float(ridge_l2)
    if (not math.isfinite(lam)) or lam <= 0.0:
        raise ValueError(f"ridge_l2 must be finite and > 0, got {ridge_l2!r}")

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0]) & np.all(np.isfinite(pf[:, 0]), axis=1)
    pool_ok_all = (
        vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:]) & np.all(np.isfinite(pf[:, 1:]), 2)
    )
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, pf, pool_ok = s[row_ok], ll[row_ok], pf[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {"n_roots": 0, "k_pool": k_tot - 1, "ridge_l2": lam, "cv_arms": {}, "full_fit": {}}

    x_full = np.concatenate([s[:, :, None], ll[:, :, None], pf], axis=-1)
    x_full = np.nan_to_num(x_full, nan=0.0, posinf=0.0, neginf=0.0)
    o_full = (
        np.zeros((n_rows, k_tot), dtype=np.float64)
        if bo is None
        else np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0)
    )
    a0, b0 = float(alpha_nce), float(beta_nce)

    def _fit_dep(
        x_tr: np.ndarray, o_tr: np.ndarray, ok_tr: np.ndarray, anchor: np.ndarray
    ) -> np.ndarray:
        p_dim = int(x_tr.shape[2])
        x0, xc = x_tr[:, 0, :], x_tr[:, 1:, :]
        o0, oc = o_tr[:, 0], o_tr[:, 1:]
        eye_p = np.eye(p_dim, dtype=np.float64)
        theta = anchor.copy()

        def _obj(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            z0 = o0 + x0 @ th
            zc = np.where(ok_tr, oc + np.einsum("nkp,p->nk", xc, th), -1.0e30)
            mx = np.max(zc, axis=1, keepdims=True)
            ex = np.where(ok_tr, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
            se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
            pc = ex / se
            diff_th = th - anchor
            l_dep = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z0))
            val = l_dep + 0.5 * lam * float(np.dot(diff_th, diff_th))
            mu_x = np.einsum("nk,nkp->np", pc, xc)
            grad = np.mean(mu_x - x0, axis=0) + lam * diff_th
            dx = xc - mu_x[:, None, :]
            hess = np.einsum("nkp,nkq->pq", dx * pc[:, :, None], dx) / float(x0.shape[0])
            return val, grad, hess + lam * eye_p

        cur, grad, hess = _obj(theta)
        damp = 1.0e-9
        for _ in range(30):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye_p, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(20):
                cand = theta - lr * step
                cv, cg, ch = _obj(cand)
                if math.isfinite(cv) and cv <= cur - 1.0e-4 * lr * max(slope, 0.0):
                    theta, cur, grad, hess, damp, ok = (
                        cand,
                        cv,
                        cg,
                        ch,
                        max(1.0e-10, damp * 0.5),
                        True,
                    )
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return theta

    def _eval_rows(
        x_v: np.ndarray, o_v: np.ndarray, ok_v: np.ndarray, th: np.ndarray
    ) -> dict[str, np.ndarray]:
        z0 = o_v[:, 0] + x_v[:, 0, :] @ th
        zc = np.where(ok_v, o_v[:, 1:] + np.einsum("nkp,p->nk", x_v[:, 1:, :], th), -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_v, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        pc = ex / se
        lse_c = mx[:, 0] + np.log(se[:, 0])
        l_dep = lse_c - z0
        nll = np.logaddexp(z0, lse_c) - z0
        rk = (
            1.0 + np.sum(ok_v & (zc > z0[:, None]), 1) + 0.5 * np.sum(ok_v & (zc == z0[:, None]), 1)
        )
        ess = 1.0 / np.maximum(np.sum(pc * pc, axis=1), 1.0e-30)
        nv = np.maximum(np.sum(ok_v, axis=1), 1).astype(np.float64)
        return {"l_dep": l_dep, "nll": nll, "rank": rk, "ess": ess, "ess_frac": ess / nv}

    anc2 = np.array([a0, b0], dtype=np.float64)
    anc_p = np.concatenate([anc2, np.zeros(d_pf, dtype=np.float64)])
    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    eff_folds = len(splits)
    arm_names = ("infonce_only", "infonce_plus_sb", "dep_2d", "dep_phys")
    oof: dict[str, dict[str, np.ndarray]] = {
        nm: {mk: np.zeros(n_rows, np.float64) for mk in ("l_dep", "nll", "rank", "ess", "ess_frac")}
        for nm in arm_names
    }
    inv_mask_all = np.concatenate([np.zeros((n_rows, 1), bool), ~pool_ok], axis=1)
    for tr, va in splits:
        cal_tr = fit_infonce_safebayes_calibration(
            s[tr],
            ll[tr],
            dup_mask=inv_mask_all[tr],
            k_folds=1,
            base_offset=(None if bo is None else o_full[tr]),
        )
        th_map = {
            "infonce_only": np.array([1.0, 0.0], dtype=np.float64),
            "infonce_plus_sb": np.array([cal_tr["alpha_star"], cal_tr["beta_star"]], np.float64),
            "dep_2d": _fit_dep(x_full[tr, :, :2], o_full[tr], pool_ok[tr], anc2),
            "dep_phys": _fit_dep(x_full[tr], o_full[tr], pool_ok[tr], anc_p),
        }
        for nm, th in th_map.items():
            ev = _eval_rows(x_full[va, :, : th.size], o_full[va], pool_ok[va], th)
            for mk, arr in ev.items():
                oof[nm][mk][va] = arr

    cv_arms: dict[str, dict[str, float]] = {}
    for nm in arm_names:
        rk = oof[nm]["rank"]
        cv_arms[nm] = {
            "l_dep": float(np.mean(oof[nm]["l_dep"])),
            "nll": float(np.mean(oof[nm]["nll"])),
            "top1": float(np.mean(rk <= 1.0)),
            "top5": float(np.mean(rk <= 5.0)),
            "top16": float(np.mean(rk <= 16.0)),
            "mean_rank": float(np.mean(rk)),
            "ess": float(np.mean(oof[nm]["ess"])),
            "ess_frac": float(np.mean(oof[nm]["ess_frac"])),
        }
    th2_full = _fit_dep(x_full[:, :, :2], o_full, pool_ok, anc2)
    thp_full = _fit_dep(x_full, o_full, pool_ok, anc_p)
    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": eff_folds,
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "ridge_l2": lam,
        "anchor": [a0, b0],
        "n_invalid_prop": int(np.sum(~pool_ok)),
        "cv_arms": cv_arms,
        "full_fit": {
            "dep_2d": {"alpha": float(th2_full[0]), "beta": float(th2_full[1])},
            "dep_phys": {
                "alpha": float(thp_full[0]),
                "beta": float(thp_full[1]),
                "gamma": [float(v) for v in thp_full[2:].tolist()],
            },
        },
    }


def fit_dep_phys_frozen_scale(
    scores_nce: np.ndarray,
    log_l_sb: np.ndarray,
    phi_6d: np.ndarray,
    valid_prop: np.ndarray,
    *,
    alpha_star: float,
    beta_star: float,
    k_folds: int = 5,
    lam_grid: Sequence[float] = (0.2, 0.5, 1.0, 2.0),
    max_nll_worsen: float = 0.01,
    min_ess_ratio: float = 0.85,
    group_ids: np.ndarray | None = None,
    base_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold CV fit of decoupled 6D `dep_phys` residual `gamma` under FROZEN `(alpha*, beta*)`.

    Never modifies `(alpha_star, beta_star)`. Minimizes exact strictly convex negative-only pool
    objective `mean_i [lse(base_lw[i, 1:] + phi[i, 1:] @ gamma) - (base_lw[i, 0] + phi[i, 0] @ gamma)]
    + 0.5 * lam * ||gamma||^2` over `gamma` alone (col 0 = `w*`, cols `1:` = deployment pool `C`,
    never masking `wp == wt`), where `base_lw = base_offset + alpha* * s + beta* * l` has fixed
    coefficient `1.0` on `base_offset`, selecting `best_lam` by lowest 5-fold OOF `L_dep` subject
    to `oof_nll <= base_nll + max_nll_worsen` and `oof_ess >= min_ess_ratio * base_ess`.
    """
    s, ll = np.asarray(scores_nce, np.float64), np.asarray(log_l_sb, np.float64)
    phi = np.asarray(phi_6d, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] scores/log_l, got {s.shape} vs {ll.shape}")
    if phi.ndim != 3 or phi.shape[:2] != s.shape or phi.shape[2] < 1:
        raise ValueError(f"phi_6d shape {phi.shape} incompatible with {s.shape}")
    a_star, b_star = float(alpha_star), float(beta_star)
    if (not math.isfinite(a_star)) or (not math.isfinite(b_star)):
        raise ValueError(f"alpha_star ({a_star!r}) and beta_star ({b_star!r}) must be finite")
    lams = tuple(float(x) for x in lam_grid)
    if not lams or any((not math.isfinite(x)) or x <= 0.0 for x in lams):
        raise ValueError(f"lam_grid must contain positive finite floats, got {lam_grid!r}")
    n_in, k_tot, d_phi = int(s.shape[0]), int(s.shape[1]), int(phi.shape[2])
    bo: np.ndarray | None = None
    if base_offset is not None:
        bo = np.asarray(base_offset, dtype=np.float64)
        if bo.shape != s.shape:
            raise ValueError(f"base_offset shape {bo.shape} != {s.shape}")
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

    fin_0 = np.isfinite(s[:, 0]) & np.isfinite(ll[:, 0]) & np.all(np.isfinite(phi[:, 0]), axis=1)
    pool_ok_all = (
        vp_c & np.isfinite(s[:, 1:]) & np.isfinite(ll[:, 1:]) & np.all(np.isfinite(phi[:, 1:]), 2)
    )
    if bo is not None:
        fin_0 = fin_0 & np.isfinite(bo[:, 0])
        pool_ok_all = pool_ok_all & np.isfinite(bo[:, 1:])
    row_ok = fin_0 & np.any(pool_ok_all, axis=1)
    s, ll, phi, pool_ok = s[row_ok], ll[row_ok], phi[row_ok], pool_ok_all[row_ok]
    if bo is not None:
        bo = bo[row_ok]
    if g_ids is not None:
        g_ids = g_ids[row_ok]
    n_rows = int(s.shape[0])
    if n_rows == 0:
        return {
            "n_roots": 0,
            "k_pool": k_tot - 1,
            "k_folds": 0,
            "d_phi": d_phi,
            "alpha_star": a_star,
            "beta_star": b_star,
            "lam_grid": list(lams),
            "max_nll_worsen": float(max_nll_worsen),
            "min_ess_ratio": float(min_ess_ratio),
            "n_invalid_prop": 0,
            "base_cv": {},
            "grid": {},
            "selected_lam": None,
            "accepted": False,
            "gamma": [0.0] * d_phi,
            "selected_oof": {},
        }

    s_clean = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    l_clean = np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0)
    o_clean = (
        np.zeros_like(s_clean, dtype=np.float64)
        if bo is None
        else np.nan_to_num(bo, nan=0.0, posinf=0.0, neginf=0.0)
    )
    base_lw = o_clean + a_star * s_clean + b_star * l_clean
    phi_c = np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    eye_d = np.eye(d_phi, dtype=np.float64)

    def _fit_gamma(
        b_tr: np.ndarray, p_tr: np.ndarray, ok_tr: np.ndarray, lam_v: float
    ) -> tuple[np.ndarray, float]:
        b0, bc = b_tr[:, 0], b_tr[:, 1:]
        p0, pc_f = p_tr[:, 0, :], p_tr[:, 1:, :]
        gamma = np.zeros(d_phi, dtype=np.float64)

        def _obj(gm: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            z0 = b0 + p0 @ gm
            zc = np.where(ok_tr, bc + np.einsum("nkd,d->nk", pc_f, gm), -1.0e30)
            mx = np.max(zc, axis=1, keepdims=True)
            ex = np.where(ok_tr, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
            se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
            p_w = ex / se
            val = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z0)) + 0.5 * lam_v * float(
                np.dot(gm, gm)
            )
            mu_p = np.einsum("nk,nkd->nd", p_w, pc_f)
            grad = np.mean(mu_p - p0, axis=0) + lam_v * gm
            dp = pc_f - mu_p[:, None, :]
            hess = np.einsum("nkd,nke->de", dp * p_w[:, :, None], dp) / float(b0.shape[0])
            return val, grad, hess + lam_v * eye_d

        cur, grad, hess = _obj(gamma)
        damp = 1.0e-9
        for _ in range(30):
            if float(np.linalg.norm(grad)) < 1.0e-10:
                break
            try:
                step = np.linalg.solve(hess + damp * eye_d, grad)
            except np.linalg.LinAlgError:
                damp = min(1.0e4, damp * 10.0)
                continue
            slope, lr, ok = float(np.dot(grad, step)), 1.0, False
            for _ in range(20):
                cand = gamma - lr * step
                cv, cg, ch = _obj(cand)
                if math.isfinite(cv) and cv <= cur - 1.0e-4 * lr * max(slope, 0.0):
                    gamma, cur, grad, hess, damp, ok = (
                        cand,
                        cv,
                        cg,
                        ch,
                        max(1.0e-10, damp * 0.5),
                        True,
                    )
                    break
                lr *= 0.5
            if not ok:
                damp = min(1.0e4, damp * 10.0)
        return gamma, float(np.linalg.norm(grad))

    def _eval_rows(
        b_v: np.ndarray, p_v: np.ndarray, ok_v: np.ndarray, gm: np.ndarray
    ) -> dict[str, np.ndarray]:
        z0 = b_v[:, 0] + p_v[:, 0, :] @ gm
        zc = np.where(ok_v, b_v[:, 1:] + np.einsum("nkd,d->nk", p_v[:, 1:, :], gm), -1.0e30)
        mx = np.max(zc, axis=1, keepdims=True)
        ex = np.where(ok_v, np.exp(np.maximum(zc - mx, -700.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        pc = ex / se
        lse_c = mx[:, 0] + np.log(se[:, 0])
        l_dep = lse_c - z0
        nll = np.logaddexp(z0, lse_c) - z0
        rk = (
            1.0 + np.sum(ok_v & (zc > z0[:, None]), 1) + 0.5 * np.sum(ok_v & (zc == z0[:, None]), 1)
        )
        ess = 1.0 / np.maximum(np.sum(pc * pc, axis=1), 1.0e-30)
        nv = np.maximum(np.sum(ok_v, axis=1), 1).astype(np.float64)
        return {"l_dep": l_dep, "nll": nll, "rank": rk, "ess": ess, "ess_frac": ess / nv}

    def _agg(d: Mapping[str, np.ndarray]) -> dict[str, float]:
        rk = d["rank"]
        return {
            "l_dep": float(np.mean(d["l_dep"])),
            "nll": float(np.mean(d["nll"])),
            "top1": float(np.mean(rk <= 1.0)),
            "top5": float(np.mean(rk <= 5.0)),
            "top16": float(np.mean(rk <= 16.0)),
            "mean_rank": float(np.mean(rk)),
            "ess": float(np.mean(d["ess"])),
            "ess_frac": float(np.mean(d["ess_frac"])),
        }

    base_cv = _agg(_eval_rows(base_lw, phi_c, pool_ok, np.zeros(d_phi, dtype=np.float64)))
    base_nll, base_ess, base_ldep = base_cv["nll"], base_cv["ess"], base_cv["l_dep"]
    splits = _make_grouped_kfold_indices(n_rows, n_folds=k_folds, group_ids=g_ids)
    eff_folds = len(splits)

    grid_out: dict[str, Any] = {}
    best_lam: float | None = None
    best_ldep = base_ldep
    for lam_v in lams:
        oof = {
            mk: np.zeros(n_rows, np.float64) for mk in ("l_dep", "nll", "rank", "ess", "ess_frac")
        }
        for tr, va in splits:
            gm_f, _ = _fit_gamma(base_lw[tr], phi_c[tr], pool_ok[tr], lam_v)
            ev = _eval_rows(base_lw[va], phi_c[va], pool_ok[va], gm_f)
            for mk, arr in ev.items():
                oof[mk][va] = arr
        oof_st = _agg(oof)
        oof_st["delta_l_dep"] = oof_st["l_dep"] - base_ldep
        oof_st["delta_nll"] = oof_st["nll"] - base_nll
        oof_st["ess_ratio_vs_base"] = oof_st["ess"] / max(base_ess, 1.0e-12)
        passes_guard = (oof_st["nll"] <= base_nll + float(max_nll_worsen) + 1.0e-12) and (
            oof_st["ess"] >= float(min_ess_ratio) * base_ess - 1.0e-12
        )
        improves = oof_st["l_dep"] < base_ldep - 1.0e-12
        gm_full, gn_full = _fit_gamma(base_lw, phi_c, pool_ok, lam_v)
        grid_out[str(lam_v)] = {
            "lam": lam_v,
            "oof": oof_st,
            "passes_guard": bool(passes_guard),
            "improves_l_dep": bool(improves),
            "gamma": [float(x) for x in gm_full.tolist()],
            "grad_norm": gn_full,
        }
        if passes_guard and improves and oof_st["l_dep"] < best_ldep:
            best_ldep = oof_st["l_dep"]
            best_lam = lam_v

    accepted = best_lam is not None
    sel_gamma = grid_out[str(best_lam)]["gamma"] if accepted else [0.0] * d_phi
    sel_oof = grid_out[str(best_lam)]["oof"] if accepted else base_cv
    return {
        "n_roots": n_rows,
        "k_pool": k_tot - 1,
        "k_folds": eff_folds,
        "grouped_cv": g_ids is not None,
        "n_groups": int(np.unique(g_ids).size) if g_ids is not None else n_rows,
        "d_phi": d_phi,
        "alpha_star": a_star,
        "beta_star": b_star,
        "lam_grid": list(lams),
        "max_nll_worsen": float(max_nll_worsen),
        "min_ess_ratio": float(min_ess_ratio),
        "n_invalid_prop": int(np.sum(~pool_ok)),
        "base_cv": base_cv,
        "grid": grid_out,
        "selected_lam": best_lam,
        "accepted": accepted,
        "gamma": sel_gamma,
        "selected_oof": sel_oof,
    }
