"""Offline Blind-Fork Decision Evaluator and InfoNCE/SafeBayes Calibration Diagnostic.

Pure-CPU statistical primitives, Soft Entropy Balancing, and TPU v6e-1 subcommands
(`collect`, `compare`, `calibrate-sb`) requiring zero C++ edits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8

FORBIDDEN_EVAL_SEEDS: frozenset[int] = frozenset({81000, 91000})
_VALID_OPP_TYPES: tuple[str, ...] = ("mortal0308", "epsilon760", "hydra711", "v71", "v72")
_DISC_KINDS: tuple[int, ...] = (rt.KIND_DISCARD, rt.KIND_TSUMOGIRI, rt.KIND_RIICHI_DISCARD)
_POP8: np.ndarray = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_HERO_BUCKETS: tuple[int, ...] = (128, 256, 512)
_SEARCH_CHUNK: int = 128


def _ensure_tpu_vmem_96mib() -> str:
    """Inject 96 MiB TPU scoped VMEM limit into `LIBTPU_INIT_ARGS` before `import jax`."""
    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        cur = f"{cur} --xla_tpu_scoped_vmem_limit_kib=98304".strip()
        os.environ["LIBTPU_INIT_ARGS"] = cur
    return cur


def validate_blind_fork_seed(seed: int) -> int:
    """Reject canonical dev/cert seeds (`81000`, `91000`) to preserve held-out hygiene."""
    s = int(seed)
    if s in FORBIDDEN_EVAL_SEEDS:
        raise ValueError(f"Seed {s} is forbidden (81000/91000 reserved for canonical evals).")
    return s


def _popcount_u64_34(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint64)
    lo = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hi = ((u >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
    b0, b1 = _POP8[lo & 0xFF].astype(np.int32), _POP8[(lo >> 8) & 0xFF]
    return b0 + b1 + _POP8[(lo >> 16) & 0xFF] + _POP8[(lo >> 24) & 0xFF] + _POP8[hi]


def decode_world_physics_masks(
    phys_u32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode `compute_world_physics_batch` `[..., 3, 4]` u32 -> `(can_win, legal_ron, tenpai, rii)`.

    Verified (`mahcu_tpu_belief_search.hpp:5895-5908`): `w0`=`can_win[0:32]`, `w1`=`legal_ron[0:32]`,
    `w2` bits 0..1=`can_win[32:34]`, bits 2..3=`legal_ron[32:34]`, bit 4=`tenpai`, bit 7=`opp_rii`.
    """
    p = np.asarray(phys_u32, dtype=np.uint32)
    w0, w1, w2 = p[..., 0].astype(np.uint64), p[..., 1].astype(np.uint64), p[..., 2]
    cw = w0 | ((w2 & np.uint32(3)).astype(np.uint64) << np.uint64(32))
    lr = w1 | (((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64) << np.uint64(32))
    return cw, lr, ((w2 >> np.uint32(4)) & 1) != 0, ((w2 >> np.uint32(7)) & 1) != 0


def match_clustered_delta_stats(
    deltas: np.ndarray,
    cluster_ids: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    disagree_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Match-clustered mean and Taylor-linearized clustered SE over `C` match clusters."""
    d_all, c_all = np.asarray(deltas, np.float64).reshape(-1), np.asarray(cluster_ids).reshape(-1)
    if d_all.shape[0] != c_all.shape[0]:
        raise ValueError(f"deltas ({d_all.shape[0]}) and cluster_ids ({c_all.shape[0]}) mismatch")
    sel = np.ones(d_all.shape[0], bool) if mask is None else np.asarray(mask, bool).reshape(-1)
    if sel.shape[0] != d_all.shape[0]:
        raise ValueError("mask length must match deltas")
    d, c = d_all[sel], c_all[sel]
    n = int(d.size)
    ks = ("delta", "se", "pl120_delta", "pl120_se", "z_score")
    ks2 = ("n_total", "n_disagree", "disagree_rate", "n_clusters")
    if n == 0:
        return dict.fromkeys(ks + ks2, 0.0)
    delta = float(np.mean(d))
    _, inv = np.unique(c, return_inverse=True)
    n_cl = int(np.max(inv)) + 1
    resid = np.bincount(inv, weights=d, minlength=n_cl) - np.bincount(inv, minlength=n_cl) * delta
    se = math.sqrt(max(0.0, (n_cl / max(n_cl - 1, 1)) * float(np.sum(resid * resid)))) / n
    dm = (d != 0.0) if disagree_mask is None else np.asarray(disagree_mask, bool).reshape(-1)[sel]
    n_dis = int(np.sum(dm))
    v1 = (delta, se, 120.0 * delta, 120.0 * se, (delta / se) if se > 1e-15 else 0.0)
    return dict(zip(ks + ks2, (*v1, float(n), float(n_dis), n_dis / n, float(n_cl))))


def proposal_coverage_metrics(
    phys_prop_u32: np.ndarray, phys_true_u32: np.ndarray, opp_riichi: np.ndarray
) -> dict[str, float]:
    """Ready-hand, structural-wait, legal-Ron coverage (All/Riichi/Non-Riichi) + |W| histogram."""
    pp, pt = np.asarray(phys_prop_u32, np.uint32), np.asarray(phys_true_u32, np.uint32)
    pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
    if pp.ndim != 4 or pp.shape[2:] != (3, 4) or pt.shape != (pp.shape[0], 3, 4):
        raise ValueError(f"Invalid physics shapes: prop={pp.shape}, true={pt.shape}")
    g_cnt, rii = int(pp.shape[0]), np.asarray(opp_riichi, dtype=bool)
    if rii.ndim == 1 and rii.shape[0] == g_cnt:
        rii = np.broadcast_to(rii[:, None], (g_cnt, 3))
    if rii.shape != (g_cnt, 3):
        raise ValueError(f"opp_riichi shape {rii.shape} incompatible with G={g_cnt}")
    p_cw, p_lr, p_ten, _ = decode_world_physics_masks(pp)
    t_cw, t_lr, t_ten, _ = decode_world_physics_masks(pt)
    u_cw, u_lr, any_ten = (
        np.bitwise_or.reduce(p_cw, 1),
        np.bitwise_or.reduce(p_lr, 1),
        np.any(p_ten, 1),
    )
    p_cw_n, t_cw_n = _popcount_u64_34(p_cw), _popcount_u64_34(t_cw)
    h_cw_n = _popcount_u64_34(u_cw & t_cw)
    t_lr_n, h_lr_n = _popcount_u64_34(t_lr), _popcount_u64_34(u_lr & t_lr)

    out: dict[str, float] = {}
    all_m = np.ones((g_cnt, 3), dtype=bool)
    for name, sm in (("all", all_m), ("riichi", rii), ("non_riichi", ~rii)):
        mt, mc, ml = sm & t_ten, sm & (t_cw_n > 0), sm & (t_lr_n > 0)
        nt, nc, nl = int(np.sum(mt)), int(np.sum(mc)), int(np.sum(ml))
        out[f"{name}_ready_cov"] = float(np.mean(any_ten[mt])) if nt else 0.0
        out[f"{name}_struct_wait_cov"] = float(np.mean(h_cw_n[mc] / t_cw_n[mc])) if nc else 0.0
        out[f"{name}_legal_ron_cov"] = float(np.mean(h_lr_n[ml] / t_lr_n[ml])) if nl else 0.0
        out[f"{name}_n_tenpai"], out[f"{name}_n_legal_ron"] = float(nt), float(nl)
        out[f"{name}_n_seats"] = float(np.sum(sm))
    for pfx, cnt in (("prop", p_cw_n), ("true", t_cw_n)):
        nz = cnt[cnt > 0]
        for lbl, cond in (("1", nz == 1), ("2", nz == 2), ("3", nz == 3), ("4p", nz >= 4)):
            out[f"{pfx}_wait_hist_{lbl}"] = float(np.mean(cond)) if nz.size else 0.0
    return out


def shortlist_danger_calibration(
    pred_danger: np.ndarray, true_danger: np.ndarray, valid_mask: np.ndarray
) -> dict[str, float]:
    """Brier score, log-loss, 10-bin ECE, and mean rates on shortlisted discard actions."""
    m = np.asarray(valid_mask, dtype=bool)
    p = np.clip(np.asarray(pred_danger, np.float64)[m], 0.0, 1.0)
    y = np.asarray(true_danger, np.float64)[m]
    n = int(p.size)
    ks = ("brier", "log_loss", "ece_10bin", "mean_pred", "mean_true", "n_pairs")
    if n == 0:
        return dict.fromkeys(ks, 0.0)
    pc = np.clip(p, 1.0e-7, 1.0 - 1.0e-7)
    bins = np.minimum((p * 10.0).astype(np.int64), 9)
    ece = float(np.sum(np.abs(np.bincount(bins, p, 10) - np.bincount(bins, y, 10))) / n)
    ll = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    vs = (float(np.mean((p - y) ** 2)), ll, ece, float(np.mean(p)), float(np.mean(y)), float(n))
    return dict(zip(ks, vs))


def compare_shortlist_danger_sources(
    phys_prop_u32: np.ndarray,
    weights: np.ndarray,
    phys_true_u32: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    b2_danger_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare per-opp & any-opp shortlisted-discard danger: `p_direct` (`b2_danger`) vs `p_worlds`."""
    g_cnt, m_max = len(cand_slots), max((int(c.size) for c in cand_slots), default=0)
    pw_a, tw_a, pd_a = np.zeros((g_cnt, m_max)), np.zeros((g_cnt, m_max)), np.zeros((g_cnt, m_max))
    pw_o, tw_o = np.zeros((g_cnt, m_max, 3)), np.zeros((g_cnt, m_max, 3))
    pd_o = np.zeros((g_cnt, m_max, 3))
    va_a, va_o = np.zeros((g_cnt, m_max), bool), np.zeros((g_cnt, m_max, 3), bool)
    b2d = None
    if b2_danger_probs is not None:
        b2d = np.clip(np.asarray(b2_danger_probs, np.float64), 0.0, 1.0)
    if g_cnt and m_max:
        pt = np.asarray(phys_true_u32, np.uint32)
        pt = pt[:, 0] if (pt.ndim == 4 and pt.shape[1] == 1) else pt
        _, lr_p, _, _ = decode_world_physics_masks(phys_prop_u32)
        _, lr_t, _, _ = decode_world_physics_masks(pt)
        lr_pa = lr_p[:, :, 0] | lr_p[:, :, 1] | lr_p[:, :, 2]
        lr_ta = lr_t[:, 0] | lr_t[:, 1] | lr_t[:, 2]
        ww, db = np.asarray(weights, np.float64), np.asarray(desc_bk, np.int32)
        for g, slots in enumerate(cand_slots):
            ws = float(np.sum(ww[g]))
            p_w = (ww[g] / ws) if ws > 0.0 else np.full(ww.shape[1], 1.0 / max(ww.shape[1], 1))
            for m_i, sl in enumerate(slots.tolist()):
                face = int(db[g, sl, rt.DESC_COL_PRIMARY_FACE])
                if int(db[g, sl, rt.DESC_COL_KIND]) in _DISC_KINDS and 0 <= face < 34:
                    bit = np.uint64(1) << np.uint64(face)
                    va_a[g, m_i], va_o[g, m_i, :] = True, True
                    pw_a[g, m_i] = float(p_w @ ((lr_pa[g] & bit) != 0).astype(np.float64))
                    tw_a[g, m_i] = float((lr_ta[g] & bit) != 0)
                    pw_o[g, m_i] = p_w @ ((lr_p[g] & bit) != 0).astype(np.float64)
                    tw_o[g, m_i] = ((lr_t[g] & bit) != 0).astype(np.float64)
                    if b2d is not None and b2d.ndim == 3:
                        pd_o[g, m_i] = b2d[g, :, face]
                        pd_a[g, m_i] = 1.0 - float(np.prod(1.0 - b2d[g, :, face]))
                    elif b2d is not None:
                        pd_a[g, m_i] = float(b2d[g, face])
    w_a = shortlist_danger_calibration(pw_a, tw_a, va_a)
    w_o = shortlist_danger_calibration(pw_o, tw_o, va_o)
    res: dict[str, Any] = {"worlds_any": w_a, "worlds_per_opp": w_o}
    if b2d is not None:
        pairs = [("any", pd_a, tw_a, va_a, w_a)]
        if b2d.ndim == 3:
            pairs.append(("per_opp", pd_o, tw_o, va_o, w_o))
        for tag, pd, ty, vm, wm in pairs:
            dm = shortlist_danger_calibration(pd, ty, vm)
            res[f"direct_{tag}"] = dm
            res[f"direct_minus_worlds_{tag}_brier"] = dm["brier"] - wm["brier"]
            res[f"direct_minus_worlds_{tag}_log_loss"] = dm["log_loss"] - wm["log_loss"]
            res[f"direct_beats_worlds_{tag}"] = bool(dm["brier"] < wm["brier"])
    return res


def fit_infonce_safebayes_calibration(
    s_nce: np.ndarray, log_l_sb: np.ndarray, dup_mask: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit exact 2-param convex `(alpha, beta)` via damped Newton (20 iters, 2x2 Hessian)."""
    s, ll = np.asarray(s_nce, np.float64), np.asarray(log_l_sb, np.float64)
    if s.ndim != 2 or s.shape != ll.shape or s.shape[1] < 2:
        raise ValueError(f"Expected matching [N, K>=2] arrays, got {s.shape} and {ll.shape}")
    n_rows, k_tot = int(s.shape[0]), int(s.shape[1])
    if n_rows == 0:
        return {"alpha_star": 0.0, "beta_star": 0.0, "grad_norm": 0.0, "n_roots": 0, "configs": {}}
    masked = (~np.isfinite(s)) | (~np.isfinite(ll))
    if dup_mask is not None:
        dm = np.asarray(dup_mask, dtype=bool)
        if dm.shape != s.shape:
            raise ValueError(f"dup_mask shape {dm.shape} != {s.shape}")
        masked = masked | dm
    masked[:, 0] = False
    sc = np.where(masked, 0.0, np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0))
    lc = np.where(masked, 0.0, np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=0.0))
    neg_ok = ~masked[:, 1:]
    n_val_r = np.maximum(np.sum(~masked, axis=1), 1).astype(np.float64)
    sk = ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac")

    def _eval(a: float, b: float) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        z = np.where(masked, -1.0e30, a * sc + b * lc)
        mx = np.max(z, axis=1, keepdims=True)
        ex = np.where(masked, 0.0, np.exp(np.maximum(z - mx, -700.0)))
        se = np.maximum(np.sum(ex, axis=1, keepdims=True), 1.0e-300)
        p = ex / se
        nll = float(np.mean(mx[:, 0] + np.log(se[:, 0]) - z[:, 0]))
        ms, ml = np.sum(p * sc, axis=1), np.sum(p * lc, axis=1)
        grad = np.array([float(np.mean(ms - sc[:, 0])), float(np.mean(ml - lc[:, 0]))])
        ds, dl = sc - ms[:, None], lc - ml[:, None]
        h00 = float(np.mean(np.sum(p * ds * ds, axis=1)))
        h01 = float(np.mean(np.sum(p * ds * dl, axis=1)))
        h11 = float(np.mean(np.sum(p * dl * dl, axis=1)))
        z0, zn = z[:, :1], z[:, 1:]
        rk = 1.0 + np.sum(neg_ok & (zn > z0), 1) + 0.5 * np.sum(neg_ok & (zn == z0), 1)
        ess_r = 1.0 / np.maximum(np.sum(p * p, axis=1), 1.0e-30)
        v1 = (float(a), float(b), nll, float(np.mean(rk <= 1.0)), float(np.mean(rk <= 5.0)))
        v2 = (float(np.mean(rk <= 16.0)), float(np.mean(rk)), float(np.mean(ess_r)))
        st = dict(zip(sk, (*v1, *v2, float(np.mean(ess_r / n_val_r)))))
        return nll, grad, np.array([[h00, h01], [h01, h11]], np.float64), st

    theta, damp, eye2 = np.array([1.0, 0.0], np.float64), 1.0e-8, np.eye(2, dtype=np.float64)
    cur_nll, grad, hess, opt_st = _eval(1.0, 0.0)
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
            cn, cg, ch, cst = _eval(float(cand[0]), float(cand[1]))
            if math.isfinite(cn) and cn <= cur_nll - 1.0e-4 * lr * max(slope, 0.0):
                theta, cur_nll, grad, hess, opt_st = cand, cn, cg, ch, cst
                damp, ok = max(1.0e-9, damp * 0.5), True
                break
            lr *= 0.5
        if not ok:
            damp = min(1.0e4, damp * 10.0)
    cfgs = {
        "infonce_only": _eval(1.0, 0.0)[3],
        "safebayes_only": _eval(0.0, 0.35)[3],
        "naive_sum": _eval(1.0, 0.35)[3],
        "optimal": opt_st,
    }
    rk_k = ("alpha_star", "beta_star", "grad_norm", "n_roots", "k_total", "n_masked_neg", "configs")
    gn = float(np.linalg.norm(grad))
    rv = (float(theta[0]), float(theta[1]), gn, n_rows, k_tot, int(np.sum(masked[:, 1:])), cfgs)
    return dict(zip(rk_k, rv))


def soft_entropy_balance_weights_np(
    phi: np.ndarray,
    mu_target: np.ndarray,
    w0: np.ndarray | None = None,
    lam: np.ndarray | float = 10.0,
    *,
    ess_floor: float = 0.25,
    max_iter: int = 25,
    tol: float = 1.0e-9,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strongly convex Newton dual solver for Soft Entropy Balancing with 10-step ESS bisection."""
    ph, mu = np.asarray(phi, np.float64), np.asarray(mu_target, np.float64).reshape(-1)
    if ph.ndim != 2 or ph.shape[1] != mu.shape[0]:
        raise ValueError(f"Shape mismatch: phi={ph.shape}, mu_target={mu.shape}")
    k_sz, d_sz = int(ph.shape[0]), int(ph.shape[1])
    wb = np.ones(k_sz, np.float64) if w0 is None else np.asarray(w0, np.float64)
    vi = np.flatnonzero((wb > 0.0) & np.isfinite(wb) & np.all(np.isfinite(ph), axis=1))
    n_v = int(vi.size)
    lam_v = np.broadcast_to(np.asarray(lam, np.float64), (d_sz,)).copy()
    act_j = np.flatnonzero((lam_v > 0.0) & np.isfinite(lam_v) & np.isfinite(mu))
    w_out, nu_full = np.zeros(k_sz, np.float64), np.zeros(d_sz, np.float64)
    ik = ("nu_star", "grad_norm", "ess", "ess_ratio", "t_eff", "iters")
    if n_v == 0:
        return w_out, dict(zip(ik, (nu_full, 0.0, 0.0, 0.0, 0.0, 0)))
    w0_v = wb[vi] / float(np.sum(wb[vi]))
    ess0 = 1.0 / max(float(np.sum(w0_v * w0_v)), 1.0e-30)
    if n_v == 1 or act_j.size == 0:
        w_out[vi] = w0_v
        return w_out, dict(zip(ik, (nu_full, 0.0, ess0, ess0 / n_v, 1.0, 0)))

    ph_a, mu_a, inv_lam = ph[vi][:, act_j], mu[act_j], 1.0 / lam_v[act_j]
    log_w0, nu = np.log(w0_v), np.zeros(act_j.size, np.float64)

    def _dual(nv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        z = log_w0 + ph_a @ nv
        mx = float(np.max(z))
        ex = np.exp(np.maximum(z - mx, -700.0))
        s = float(np.sum(ex))
        w = ex / s
        mp = w @ ph_a
        diff = ph_a - mp[None, :]
        gv = (mx + math.log(s)) - float(np.dot(nv, mu_a)) + 0.5 * float(np.sum(nv * nv * inv_lam))
        return gv, (mp - mu_a) + nv * inv_lam, (diff.T * w) @ diff + np.diag(inv_lam), w

    gv, grad, hess, w_star = _dual(nu)
    iters = 0
    for it in range(1, max(int(max_iter), 1) + 1):
        if float(np.linalg.norm(grad)) <= float(tol):
            break
        iters, step = it, np.linalg.solve(hess, grad)
        slope, lr = float(np.dot(grad, step)), 1.0
        for _ in range(24):
            cand = nu - lr * step
            cg, cgrad, chess, cw = _dual(cand)
            if math.isfinite(cg) and cg <= gv - 1.0e-4 * lr * max(slope, 0.0):
                nu, gv, grad, hess, w_star = cand, cg, cgrad, chess, cw
                break
            lr *= 0.5

    target_ess = max(0.0, min(1.0, float(ess_floor))) * float(n_v)
    w_fin, ess_fin, t_eff = w_star, 1.0 / max(float(np.sum(w_star * w_star)), 1.0e-30), 1.0
    if target_ess > 0.0 and ess_fin < target_ess:
        ok0 = ess0 >= target_ess
        base_lz, step_lz = (log_w0, ph_a @ nu) if ok0 else (np.zeros(n_v), log_w0)
        lo, hi = 0.0, 1.0
        w_fin, ess_fin = (w0_v, ess0) if ok0 else (np.full(n_v, 1.0 / n_v), float(n_v))
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            lz = base_lz + mid * step_lz
            ex = np.exp(np.maximum(lz - float(np.max(lz)), -700.0))
            wm = ex / float(np.sum(ex))
            em = 1.0 / max(float(np.sum(wm * wm)), 1.0e-30)
            if em >= target_ess:
                lo, w_fin, ess_fin = mid, wm, em
            else:
                hi = mid
        t_eff = lo if ok0 else 0.0
    nu_full[act_j], w_out[vi] = nu, w_fin
    gn = float(np.linalg.norm(grad))
    return w_out, dict(zip(ik, (nu_full, gn, float(ess_fin), float(ess_fin) / n_v, t_eff, iters)))


def _apply_seb_shortlist_weights(
    phys_prop: np.ndarray,
    weights: np.ndarray,
    b2_d: np.ndarray | None,
    desc_h: np.ndarray,
    h_cands: Sequence[np.ndarray],
    seb_lam: float,
    seb_ef: float,
) -> np.ndarray:
    if seb_lam <= 0.0 or b2_d is None or not h_cands:
        return weights
    _, lr_p, _, _ = decode_world_physics_masks(phys_prop)
    lr_any = lr_p[:, :, 0] | lr_p[:, :, 1] | lr_p[:, :, 2]
    b2 = np.clip(np.asarray(b2_d, np.float64), 0.0, 1.0)
    b2_any = (1.0 - np.prod(1.0 - b2, axis=1)) if b2.ndim == 3 else b2
    db, out = np.asarray(desc_h, np.int32), weights.copy()
    for g, slots in enumerate(h_cands):
        f_col, k_col = db[g, slots, rt.DESC_COL_PRIMARY_FACE], db[g, slots, rt.DESC_COL_KIND]
        faces = sorted(
            {int(f) for f, k in zip(f_col, k_col) if int(k) in _DISC_KINDS and 0 <= int(f) < 34}
        )
        if faces:
            bits = np.uint64(1) << np.asarray(faces, np.uint64)
            phi_g = ((lr_any[g, :, None] & bits[None, :]) != 0).astype(np.float64)
            out[g], _ = soft_entropy_balance_weights_np(
                phi_g, b2_any[g, faces], out[g], lam=seb_lam, ess_floor=seb_ef
            )
    return out


def _load_config_override(raw: str) -> dict[str, Any]:
    s = str(raw or "").strip()
    if not s:
        return {}
    p = Path(s)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(s)
    if not isinstance(data, dict):
        raise TypeError(f"Config override must decode to a JSON object, got {type(data).__name__}")
    return data


def _tpu_ext() -> Any:
    _ensure_tpu_vmem_96mib()
    rt.ensure_tpu_import_path()
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    return mext


def _load_bank(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def _pad_chunk(arr: np.ndarray, off: int, end: int, b_sz: int, fill: int = 0) -> np.ndarray:
    if end - off == b_sz:
        return np.ascontiguousarray(arr[off:end])
    buf = np.full((b_sz, *arr.shape[1:]), fill, dtype=arr.dtype)
    buf[: end - off] = arr[off:end]
    return buf


def _make_engine(
    cfg: sv8.V8SearchConfig, mext: Any, sp: Any, mod: Any, u4: np.ndarray, b2_bias: float = 0.0
) -> sv8.V8SearchEngine:
    jits = tuple(mod.jits_by_cfg[pc] for pc in mod.portfolio_cfgs)
    return sv8.V8SearchEngine(
        cfg,
        mext,
        None,
        sp,
        rt.make_root_actor_wrapper(mod),
        mod.portfolio_infs,
        jits,
        mod.pub_splits,
        mod.rollout_buckets,
        mod.wave_cap,
        u4,
        mod.sharding,
        b2_bias,
        mod.infonce_jit,
        mod.infonce_params,
        mod.infonce_use_physics,
        mod.is_cpu,
        hero_buckets=_HERO_BUCKETS,
        telemetry=sv8.V8SearchTelemetry(),
    )


def _run_root_actor_batched(
    mod: Any,
    bank: Mapping[str, np.ndarray],
    idx: np.ndarray | None,
    want_encoded: bool,
    *,
    want_b2_danger: bool = False,
) -> dict[str, np.ndarray]:
    """Static-bucketed root Actor forward pass (including calibrated `b2_danger_probs`)."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    b2_is_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b2_danger_bias = rt.resolve_b2_danger_logit_bias(
        hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta
    )
    has_bh = any(k.startswith("belief.") for k in mod.hero_fwd_p)

    @jax.jit
    def _jit_fn(
        hp: Any,
        tok: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        te: jax.Array | None = None,
        cf: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        te_bf = None if te is None else lax.bitcast_convert_type(te, jnp.bfloat16)
        cf_bf = None if cf is None else lax.bitcast_convert_type(cf, jnp.bfloat16)
        out = forward_model(
            hp,
            mod.hero_cfg,
            lax.bitcast_convert_type(tok, jnp.bfloat16),
            tokens_ext_bf16=te_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=not has_bh,
            kernel_ops=mod.hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if out.b1_logits is not None:
            res["b1_probs"] = jax.nn.softmax(out.b1_logits.astype(jnp.float32), axis=-2)
        if out.b2_wait_logits is not None:
            res["b2_wait_probs"] = rt.decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=b2_is_nwm)
        if want_b2_danger and out.b2_danger_logits is not None:
            b2_d_lg = out.b2_danger_logits.astype(jnp.float32) + jnp.float32(b2_danger_bias)
            res["b2_danger_probs"] = jax.nn.sigmoid(b2_d_lg)
        if want_encoded:
            res["encoded"] = rt.unpack_encoded_b39(out.encoded, int(tok.shape[0]))
        return res

    s = slice(None) if idx is None else idx
    tok, ev, el = bank["tok_pub"][s], bank["events_u32"][s], bank["event_lens"][s]
    db, lc = bank["desc_bk"][s], bank["legal_counts"][s]
    t_ext = bank["tok_ext"][s] if "tok_ext" in bank else None
    c_feat = bank["cand_feat"][s] if "cand_feat" in bank else None
    n_tot, max_b = int(tok.shape[0]), _HERO_BUCKETS[-1]
    parts: dict[str, list[np.ndarray]] = {}
    for off in range(0, n_tot, max_b):
        end = min(n_tot, off + max_b)
        m_n, b_sz = end - off, rt.pick_bucket(end - off, _HERO_BUCKETS)
        lc_p = np.maximum(_pad_chunk(lc, off, end, b_sz, 1), np.int32(1))
        raw: tuple[np.ndarray, ...] = (
            _pad_chunk(tok, off, end, b_sz),
            _pad_chunk(ev, off, end, b_sz),
            _pad_chunk(el, off, end, b_sz),
            _pad_chunk(db, off, end, b_sz, -1),
            lc_p,
        )
        if t_ext is not None and c_feat is not None:
            raw = (*raw, _pad_chunk(t_ext, off, end, b_sz), _pad_chunk(c_feat, off, end, b_sz))
        fwd = _jit_fn(mod.hero_fwd_p, *jax.device_put(raw, mod.sharding))
        host = fwd if mod.sharding is None else jax.device_get(fwd)
        for k, v in host.items():
            dt = None if k == "encoded" else np.float32
            parts.setdefault(k, []).append(np.asarray(v, dtype=dt)[:m_n])
    return {k: np.concatenate(vs, axis=0) for k, vs in parts.items()}


def _load_models_and_pool(
    mext: Any,
    ckpt: str,
    pf: tuple[str, ...],
    wv: int,
    k_w: int,
    m_s: int,
    ob: bool,
    ic: str,
    tables_dir: str,
    num_threads: int,
    batch_size: int = 256,
    num_slots: int = 1,
) -> tuple[Any, Any]:
    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=ckpt,
        portfolio_paths=pf,
        wire_v=wv,
        k_worlds=k_w,
        shortlist_m=m_s,
        oracle_belief=ob,
        infonce_ckpt=ic,
    )
    bs = max(batch_size, mod.wave_cap) if num_slots > 1 else batch_size
    sp = rt.create_belief_search_pool(
        mext,
        tables_dir,
        batch_size=bs,
        num_threads=num_threads,
        wire_version=wv,
        num_slots=num_slots,
    )
    return mod, sp


def run_collect(args: argparse.Namespace) -> dict[str, Any]:
    """Collect a stratified held-out offline root bank via `ExtEvalPool` + greedy Actor."""
    seed, mext = validate_blind_fork_seed(args.seed), _tpu_ext()
    import jax
    from hydra3_tpu.ext.eval_ext_tpu import create_ext_eval_pool, evaluate_ext_tpu

    wv = int(args.wire_version)
    opp_t = "v71" if str(args.opp_type).lower() == "hydra711" else str(args.opp_type).lower()
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        16,
        4,
        True,
        "",
        args.tables_dir,
        int(args.num_threads),
    )
    opp_v72 = rt.load_ckpt_cfg(args.opp_ckpt, wv) if opp_t == "v72" else None
    dummy_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        args.opp_ckpt,
        args.tables_dir,
        opp_type="hydra711" if opp_t == "v71" else opp_t,
        wire_version=wv,
        games=int(args.games),
        cohort_batch=int(args.cohort_batch),
        seed=seed,
        num_threads=int(args.num_threads),
    )
    ext_cfg = rt.build_ext_eval_config(dummy_cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    eval_pool, root_fn = (
        create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu),
        rt.make_root_actor_wrapper(models),
    )

    n_in = round(int(args.num_roots) * float(args.inside_frac))
    n_out = int(args.num_roots) - n_in
    n_ot = round(0.75 * n_out)
    quotas = {"in": n_in, "out_t": n_ot, "out_c": n_out - n_ot}
    strata: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    seen_cnt, rng = dict.fromkeys(quotas, 0), np.random.default_rng(seed ^ 0x5A17)
    m_thr = float(args.margin_thr)

    def _selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        n_h = int(prep.get("n_hero", 0))
        if n_h <= 0:
            return np.zeros((0,), dtype=np.int32)
        tok, ev = np.asarray(prep["hero_tok_pad128_u16"]), np.asarray(prep["hero_events_u32"])
        el, db = np.asarray(prep["hero_event_lens"], np.int32), np.asarray(prep["hero_desc_bk"])
        lc_f = np.array(prep["hero_legal_counts"], np.int32, copy=True)
        lc_f[n_h:] = 1
        t_ext = np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
        c_feat = np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
        fwd = root_fn(tok, ev, el, db, lc_f, t_ext, c_feat)
        lg = np.asarray(jax.device_get(fwd["action_logits"]), np.float32)[:n_h]
        eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
            lg, db[:n_h], lc_f[:n_h], tok[:n_h], agari_certified=True
        )
        top2 = np.partition(eff_lg, 30, axis=-1)[:, 30:32]
        margins = (top2[:, 1] - top2[:, 0]).astype(np.float32)
        is_thr, opp_rii, _, _, _ = rt.detect_threat_turns_np(tok[:n_h], db[:n_h], lc_f[:n_h])
        pick: list[tuple[int, str, int]] = []
        for s_i in np.flatnonzero((eff_cnt >= 2) & (~has_ct)).tolist():
            key = "in" if float(margins[s_i]) < m_thr else ("out_t" if is_thr[s_i] else "out_c")
            q_lim = quotas[key]
            if q_lim <= 0:
                continue
            seen_cnt[key] += 1
            if len(strata[key]) < q_lim:
                pick.append((s_i, key, -1))
            elif (j := int(rng.integers(0, seen_cnt[key]))) < q_lim:
                pick.append((s_i, key, j))
        if pick:
            h_arr = np.asarray([p[0] for p in pick], np.int32)
            sb_raw, aids = eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_arr)
            snaps, dbg = (
                eval_pool.get_hero_riichi_snaps(cohort_idx, h_arr),
                eval_pool.debug_cohort_summary(cohort_idx),
            )
            hl, ld = (
                np.asarray(dbg["hero_nn_lanes"], np.int64),
                np.asarray(dbg["lane_dir"], np.int64),
            )
            lq, ls = np.asarray(dbg["lane_quad"], np.int64), np.asarray(dbg["lane_seat"], np.int64)
            for idx, (s_i, key, rep_j) in enumerate(pick):
                ln = int(hl[s_i])
                cid = (int(ld[ln]) << 24) | (int(lq[ln]) << 2) | (int(ls[ln]) & 3)
                rec: dict[str, Any] = {
                    "sb": bytes(sb_raw[idx]),
                    "cand_actions": np.asarray(aids[idx], np.int32).copy(),
                    "snaps_bytes": np.asarray(snaps["snaps_bytes"][idx], np.uint8).copy(),
                    "snap_mask": np.uint8(snaps["snap_mask"][idx]),
                    "tok_pub": tok[s_i].copy(),
                    "events_u32": ev[s_i].copy(),
                    "event_lens": np.int32(el[s_i]),
                    "desc_bk": db[s_i].copy(),
                    "legal_counts": np.int32(lc_f[s_i]),
                    "margin": np.float32(margins[s_i]),
                    "match_cluster_id": np.int64(cid),
                    "is_threat": np.uint8(bool(is_thr[s_i])),
                    "opp_riichi": opp_rii[s_i].astype(np.uint8).copy(),
                }
                if t_ext is not None:
                    rec["tok_ext"] = t_ext[s_i].copy()
                if c_feat is not None:
                    rec["cand_feat"] = c_feat[s_i].copy()
                if rep_j < 0:
                    strata[key].append(rec)
                else:
                    strata[key][rep_j] = rec
        return chosen

    t0 = time.monotonic()
    evaluate_ext_tpu(
        ext_cfg,
        pool=eval_pool,
        device=models.dev,
        hero_params_override=models.hero_raw,
        hero_cfg_override=models.hero_cfg,
        hero_action_selector=_selector,
    )
    recs = strata["in"] + strata["out_t"] + strata["out_c"]
    if not recs:
        raise RuntimeError("Collected 0 roots; increase --games or check --num-roots.")
    sb_list = [r["sb"] for r in recs]
    tw = mext.extract_true_worlds_batch(sb_list)
    w_true = np.ascontiguousarray(np.asarray(tw["worlds_4x37"], np.uint8)[:, 0])
    w_tv = np.ascontiguousarray(np.asarray(tw["world_valid"], np.uint8)[:, 0])
    raw_pt = mext.compute_world_physics_batch(sp, sb_list, w_true[:, None], w_tv[:, None], True)
    phys_t = np.ascontiguousarray(np.asarray(raw_pt, np.uint32)[:, 0])
    mk = ("seed", "opp_type", "cand_ckpt", "wire_version", "margin_thr", "inside_frac", "n_roots")
    meta = dict(
        zip(mk, (seed, opp_t, str(args.cand_ckpt), wv, m_thr, float(args.inside_frac), len(recs)))
    )
    payload: dict[str, Any] = {k: np.asarray([r[k] for r in recs]) for k in recs[0] if k != "sb"}
    payload["state_bytes"] = np.frombuffer(b"".join(sb_list), np.uint8).reshape(len(recs), -1)
    payload["w_true"], payload["w_true_valid"], payload["phys_true"] = w_true, w_tv, phys_t
    payload["meta_json"] = np.asarray(json.dumps(meta))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **payload)
    print(f"[blind-fork collect] saved {len(recs)} roots -> {out_p} ({time.monotonic() - t0:.1f}s)")
    return meta


def _eval_config_on_bank(
    label: str,
    cfg_dict: Mapping[str, Any],
    base_cfg: sv8.V8SearchConfig,
    bank: Mapping[str, np.ndarray],
    sb_all: list[bytes],
    actor_out: Mapping[str, np.ndarray],
    mod: Any,
    mext: Any,
    sp: Any,
    u4: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    seb_lam, seb_ef = (
        float(cfg_dict.get("seb_lam", 0.0)),
        float(cfg_dict.get("seb_ess_floor", 0.25)),
    )
    cfg = replace(
        base_cfg,
        **{k: cfg_dict[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cfg_dict},
    )
    tok, db, lc, aids = bank["tok_pub"], bank["desc_bk"], bank["legal_counts"], bank["cand_actions"]
    opp_rii_all = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"], db, lc, tok, agari_certified=cfg.agari_certified
    )
    if int(cfg.k_worlds) <= 0:
        return aids[np.arange(aids.shape[0]), chosen].astype(np.int32), {
            "label": label,
            "k_worlds": 0,
            "n_hard": 0,
        }
    h_sl, h_cands, h_lps, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=cfg.margin_thr,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=cfg.threat_margin_thr,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
    )
    if float(cfg.prior_kl_floor) < 0.0:
        h_lps = [rt.apply_prior_kl_floor_np(lp, cfg.prior_kl_floor) for lp in h_lps]
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    engine = _make_engine(cfg, mext, sp, mod, u4, b2_bias)
    pp_l, pt_l, rii_l, w_l, db_l, b2d_l, cs_all = [], [], [], [], [], [], []
    k_tot, empty_i32 = int(cfg.k_worlds), np.zeros((0,), np.int32)
    try:
        for ch_i, off in enumerate(range(0, len(h_sl), _SEARCH_CHUNK)):
            sl = np.asarray(h_sl[off : off + _SEARCH_CHUNK], np.int32)
            cands_c, lps_c, g_n = (
                h_cands[off : off + _SEARCH_CHUNK],
                h_lps[off : off + _SEARCH_CHUNK],
                int(sl.size),
            )
            sb_c = [sb_all[int(i)] for i in sl.tolist()]
            b1_c = actor_out["b1_probs"][sl] if "b1_probs" in actor_out else None
            b2_c = actor_out["b2_wait_probs"][sl] if "b2_wait_probs" in actor_out else None
            b2d_c = actor_out["b2_danger_probs"][sl] if "b2_danger_probs" in actor_out else None
            enc_c = None
            if mod.infonce_jit is not None and "encoded" in actor_out:
                import jax

                enc_c = jax.device_put(actor_out["encoded"][sl], mod.sharding)
            seed_c = (int(cfg.seed) ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
            sb_sn = bank["snaps_bytes"][sl] if cfg.safebayes_eta > 0.0 else None
            sb_mk = bank["snap_mask"][sl] if cfg.safebayes_eta > 0.0 else None
            ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
            worlds, wv, weights = engine._sample_hard_worlds(
                sb_c, tok[sl], b1_c, b2_c, enc_c, seed_c, ctm, sb_sn, sb_mk
            )
            phys_p = np.asarray(
                mext.compute_world_physics_batch(sp, sb_c, worlds, wv, True), np.uint32
            )
            if seb_lam > 0.0:
                b2_tgt = b2d_c if b2d_c is not None else b2_c
                weights = _apply_seb_shortlist_weights(
                    phys_p, weights, b2_tgt, db[sl], cands_c, seb_lam, seb_ef
                )
            pp_l.append(phys_p)
            pt_l.append(bank["phys_true"][sl])
            rii_l.append(opp_rii_all[sl])
            w_l.append(weights)
            db_l.append(db[sl])
            cs_all.extend(cands_c)
            if b2d_c is not None:
                b2d_l.append(b2d_c)

            surv = [np.arange(int(c.size), dtype=np.int32) for c in cands_c]
            eval_s, k_used = [s.copy() for s in surv], [0] * g_n
            q_acc = [np.full((int(c.size), k_tot), np.nan, np.float64) for c in cands_c]
            w_seed = (seed_c ^ 0x517CC1B727220A95) & ((1 << 64) - 1)
            max_m = max(int(c.size) for c in cands_c)
            if cfg.adaptive_k:
                stages = rt.plan_adaptive_k_stages(cfg.adaptive_k_min, k_tot)
            else:
                sh = sv8.plan_seq_halving_stages(max_m, k_tot, seq_halving=cfg.seq_halving)
                stages = tuple((ws, we) for ws, we, _ in sh)
            for r_i, (ws, we) in enumerate(stages):
                act_g = [g for g in range(g_n) if (not cfg.adaptive_k) or surv[g].size >= 2]
                if not act_g:
                    break
                aset = set(act_g)
                s_cp = [surv[g] if g in aset else empty_i32 for g in range(g_n)]
                s_ca = [
                    aids[int(sl[g]), cands_c[g][surv[g]]] if g in aset else empty_i32
                    for g in range(g_n)
                ]
                for g in act_g:
                    eval_s[g], k_used[g] = surv[g].copy(), we
                engine._run_stage_rollouts(
                    sb_c, worlds[:, ws:we], wv[:, ws:we], s_cp, s_ca, ws, we, w_seed, q_acc
                )
                if we == k_tot:
                    break
                for g in act_g if cfg.adaptive_k else range(g_n):
                    wc = weights[g, :we]
                    if cfg.adaptive_k and float(np.sum(wc)) > 0.0:
                        kl = rt.asympcs_prune_survivors(
                            lps_c[g][surv[g]],
                            q_acc[g][surv[g], :we],
                            wc,
                            cfg.tau,
                            cfg.adaptive_alpha,
                        )
                        surv[g] = surv[g][kl]
                    elif not cfg.adaptive_k:
                        r0_3, m0 = (len(stages) == 3 and r_i == 0), int(cands_c[g].size)
                        keep = math.ceil(m0 / 2) if r0_3 else 2
                        if ((r0_3 and m0 >= 5) or ((not r0_3) and m0 >= 4)) and surv[g].size > keep:
                            wc_u = wc if float(np.sum(wc)) > 0.0 else np.ones(we, np.float64)
                            ds = sv8.select_v8_search_action(
                                lps_c[g][surv[g]], q_acc[g][surv[g], :we], wc_u, cfg.tau
                            )
                            surv[g] = np.sort(surv[g][np.argsort(-ds.scores, kind="stable")[:keep]])
            for g in range(g_n):
                ku, wg = k_used[g], weights[g, : k_used[g]]
                if ku > 0 and float(np.sum(wg)) > 0.0:
                    sf = eval_s[g] if cfg.adaptive_k else surv[g]
                    dec = sv8.select_v8_search_action(lps_c[g][sf], q_acc[g][sf, :ku], wg, cfg.tau)
                    chosen[int(sl[g])] = int(cands_c[g][int(sf[dec.best_m])])
    finally:
        engine.close()

    cov = (
        proposal_coverage_metrics(np.concatenate(pp_l), np.concatenate(pt_l), np.concatenate(rii_l))
        if pp_l
        else {}
    )
    danger = (
        compare_shortlist_danger_sources(
            np.concatenate(pp_l),
            np.concatenate(w_l),
            np.concatenate(pt_l),
            np.concatenate(db_l),
            cs_all,
            np.concatenate(b2d_l) if b2d_l else None,
        )
        if pp_l
        else {}
    )
    act_ids = aids[np.arange(aids.shape[0]), chosen].astype(np.int32)
    return act_ids, {"label": label, "n_hard": len(h_sl), "coverage": cov, "danger": danger}


def compute_compare_stratum_splits(
    deltas: np.ndarray,
    cluster_ids: np.ndarray,
    margins: np.ndarray,
    opp_riichi: np.ndarray,
    is_threat: np.ndarray,
    w_true_valid: np.ndarray,
    disagree_mask: np.ndarray,
    margin_thr: float,
) -> dict[str, dict[str, float]]:
    """Compute match-clustered delta stats per stratum restricted to `w_true_valid > 0` rows."""
    valid_true = np.asarray(w_true_valid) > 0
    m_arr = np.asarray(margins, dtype=np.float64)
    rii_any = np.any(np.asarray(opp_riichi, dtype=bool), axis=1)
    thr = np.asarray(is_threat, dtype=bool)
    m_thr = float(margin_thr)
    masks = (
        ("all", valid_true),
        ("inside_gate", valid_true & (m_arr < m_thr)),
        ("outside_gate", valid_true & (m_arr >= m_thr)),
        ("opp_riichi", valid_true & rii_any),
        ("threat", valid_true & thr),
    )
    return {
        k: match_clustered_delta_stats(deltas, cluster_ids, m, disagree_mask=disagree_mask)
        for k, m in masks
    }


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    """Blind A/B comparison on a cached root bank with paired-CRN `H_real` rollouts."""
    eval_seed, k_eval = validate_blind_fork_seed(args.eval_seed), int(args.k_eval)
    if k_eval < 1:
        raise ValueError(f"--k-eval must be >= 1, got {k_eval}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    meta = json.loads(str(bank["meta_json"])) if "meta_json" in bank else {}
    sb_all = [row.tobytes() for row in bank["state_bytes"]]
    wv, vgrp_path = int(args.wire_version), rt.resolve_vgrp_ckpt_path(args.vgrp_ckpt)
    cfg_a, cfg_b = _load_config_override(args.config_a), _load_config_override(args.config_b)
    base_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        "__offline__",
        args.tables_dir,
        args.rollout_ckpts,
        str(vgrp_path),
        wire_version=wv,
        seed=eval_seed,
        max_rollout_ply=int(args.max_rollout_ply),
        num_threads=int(args.num_threads),
    )

    def _mkey(cd: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str, bool]:
        ck = str(cd.get("cand_ckpt", base_cfg.cand_ckpt))
        rp = str(cd.get("rollout_ckpts", base_cfg.rollout_ckpts))
        pf = tuple(x.strip() for x in rp.split(",") if x.strip()) or (ck,)
        return ck, pf, str(cd.get("infonce_ckpt", "")).strip(), bool(cd.get("oracle_belief", False))

    key_a, key_b = _mkey(cfg_a), _mkey(cfg_b)
    k_max = max(int(cfg_a.get("k_worlds", 64)), int(cfg_b.get("k_worlds", 64)), k_eval, 16)
    m_max = max(int(cfg_a.get("shortlist_m", 4)), int(cfg_b.get("shortlist_m", 4)), 2)
    m_cache: dict[tuple[str, tuple[str, ...], str, bool], Any] = {}
    for mk in (key_a, key_b):
        if mk not in m_cache:
            m_cache[mk] = rt.load_tpu_search_models(
                mext=mext,
                cand_ckpt=mk[0],
                portfolio_paths=mk[1],
                wire_v=wv,
                k_worlds=k_max,
                shortlist_m=m_max,
                oracle_belief=mk[3],
                infonce_ckpt=mk[2],
            )
    mod_a, mod_b = m_cache[key_a], m_cache[key_b]
    sp = rt.create_belief_search_pool(
        mext,
        args.tables_dir,
        batch_size=max(mod_a.wave_cap, mod_b.wave_cap),
        num_threads=int(args.num_threads),
        wire_version=wv,
        num_slots=4,
    )
    sp.load_vgrp(str(vgrp_path))
    u4 = np.asarray(payoff_vector("arena"), dtype=np.float32)

    if Path(key_a[0]).resolve() == Path(key_b[0]).resolve():
        a_mod = mod_b if (mod_b.infonce_jit is not None or key_a[3]) else mod_a
        out_a = out_b = _run_root_actor_batched(
            a_mod, bank, None, a_mod.infonce_jit is not None, want_b2_danger=True
        )
    else:
        out_a = _run_root_actor_batched(
            mod_a, bank, None, mod_a.infonce_jit is not None, want_b2_danger=True
        )
        out_b = _run_root_actor_batched(
            mod_b, bank, None, mod_b.infonce_jit is not None, want_b2_danger=True
        )

    act_a, diag_a = _eval_config_on_bank(
        "A", cfg_a, base_cfg, bank, sb_all, out_a, mod_a, mext, sp, u4
    )
    act_b, diag_b = _eval_config_on_bank(
        "B", cfg_b, base_cfg, bank, sb_all, out_b, mod_b, mext, sp, u4
    )
    n_tot = int(act_a.shape[0])
    dis_mask = (act_a != act_b) & (bank["w_true_valid"] > 0)
    dis_idx, deltas = np.flatnonzero(dis_mask), np.zeros(n_tot, np.float64)
    if dis_idx.size > 0:
        eval_eng = _make_engine(
            replace(base_cfg, k_worlds=k_eval, shortlist_m=2), mext, sp, mod_a, u4
        )
        try:
            d_cnt = int(dis_idx.size)
            w_d = np.ascontiguousarray(
                np.broadcast_to(bank["w_true"][dis_idx, None], (d_cnt, k_eval, 4, 37)).copy()
            )
            wv_d = np.ascontiguousarray(
                np.broadcast_to(bank["w_true_valid"][dis_idx, None], (d_cnt, k_eval)).copy()
            )
            rcp = [np.array([0, 1], np.int32) for _ in range(d_cnt)]
            rca = [np.array([int(act_a[i]), int(act_b[i])], np.int32) for i in dis_idx.tolist()]
            q_d = [np.full((2, k_eval), np.nan, np.float64) for _ in range(d_cnt)]
            eval_eng._run_stage_rollouts(
                [sb_all[int(i)] for i in dis_idx.tolist()],
                w_d,
                wv_d,
                rcp,
                rca,
                0,
                k_eval,
                eval_seed,
                q_d,
            )
            for j, gi in enumerate(dis_idx.tolist()):
                ok = np.isfinite(q_d[j][0]) & np.isfinite(q_d[j][1])
                if bool(np.any(ok)):
                    deltas[gi] = float(np.mean(q_d[j][1, ok] - q_d[j][0, ok]))
        finally:
            eval_eng.close()

    m_thr = float(meta.get("margin_thr", args.margin_thr))
    cids, margins = bank["match_cluster_id"], bank["margin"]
    opp_rii = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    splits = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, bank["is_threat"], bank["w_true_valid"], dis_mask, m_thr
    )
    summary = {
        "bank": str(args.bank),
        "k_eval": k_eval,
        "elapsed_s": time.monotonic() - t0,
        "splits": splits,
        "config_a": diag_a,
        "config_b": diag_b,
    }
    for name, st in splits.items():
        print(
            f"[compare] {name:12s} PL120={st['pl120_delta']:+.3f} +/- {st['pl120_se']:.3f} "
            f"(z={st['z_score']:+.2f}, dis={int(st['n_disagree'])}/{int(st['n_total'])}, C={int(st['n_clusters'])})",
            flush=True,
        )
    for dg in (diag_a, diag_b):
        dn, cv = dg.get("danger", {}), dg.get("coverage", {})
        if "worlds_any" in dn:
            wa, da = dn["worlds_any"], dn.get("direct_any", {})
            wo, do = dn["worlds_per_opp"], dn.get("direct_per_opp", {})
            print(
                f"  [danger {dg['label']}] any(w_b={wa['brier']:.5f},d_b={da.get('brier', float('nan')):.5f},"
                f"w_ll={wa['log_loss']:.4f},d_ll={da.get('log_loss', float('nan')):.4f}) "
                f"opp(w_b={wo['brier']:.5f},d_b={do.get('brier', float('nan')):.5f})",
                flush=True,
            )
        if "prop_wait_hist_1" in cv:
            print(
                f"  [|W| {dg['label']}] prop=({cv['prop_wait_hist_1']:.2f},{cv['prop_wait_hist_2']:.2f},"
                f"{cv['prop_wait_hist_3']:.2f},{cv['prop_wait_hist_4p']:.2f}) "
                f"true=({cv['true_wait_hist_1']:.2f},{cv['true_wait_hist_2']:.2f},"
                f"{cv['true_wait_hist_3']:.2f},{cv['true_wait_hist_4p']:.2f})",
                flush=True,
            )
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    return summary


def run_calibrate_sb(args: argparse.Namespace) -> dict[str, Any]:
    """60s held-out `(alpha, beta)` InfoNCE + SafeBayes calibration on Riichi-active bank roots."""
    seed, k_prop = validate_blind_fork_seed(args.seed), int(args.k_prop)
    if k_prop < 2:
        raise ValueError(f"--k-prop must be >= 2, got {k_prop}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    import jax
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    rii_idx = np.flatnonzero((bank["snap_mask"] != 0) & (bank["w_true_valid"] > 0))
    if rii_idx.size == 0:
        raise ValueError("No Riichi-active valid roots (`snap_mask != 0`) found in root bank.")
    wv = int(args.wire_version)
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        64,
        4,
        False,
        args.infonce_ckpt,
        args.tables_dir,
        int(args.num_threads),
    )
    if models.infonce_jit is None or models.infonce_params is None:
        raise ValueError("--infonce-ckpt is required for calibrate-sb.")
    b2_is_nwm = rt.is_nwm_b2_meta(models.hero_meta)
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    act = _run_root_actor_batched(models, bank, rii_idx, want_encoded=True)
    root_fn = rt.make_root_actor_wrapper(models)
    sb_rii = [bank["state_bytes"][int(i)].tobytes() for i in rii_idx.tolist()]
    snaps_rii, w_true_r, tok_r = (
        bank["snaps_bytes"][rii_idx],
        bank["w_true"][rii_idx],
        bank["tok_pub"][rii_idx],
    )
    s_parts, l_parts, d_parts = [], [], []
    for ch_i, off in enumerate(range(0, int(rii_idx.size), rt.INFONCE_G_BUCKETS[-1])):
        end = min(int(rii_idx.size), off + rt.INFONCE_G_BUCKETS[-1])
        sb_c, seed_c = sb_rii[off:end], (seed ^ ((ch_i + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        sw_kw: dict[str, Any] = {
            "K": k_prop - 1,
            "seed": seed_c,
            "defensive_temp": 1.35,
            "defensive_count": 0,
            "genbutsu_3x34": rt.extract_genbutsu_np(tok_r[off:end]),
            "b2_logit_bias": b2_bias,
            "constructive_tenpai": bool(args.constructive_tenpai),
        }
        if b2_is_nwm:
            sw_kw["b2_is_nwm"] = True
        sw = mext.sample_conserved_worlds_b1_b2_batch(
            sp,
            sb_c,
            np.ascontiguousarray(act["b1_probs"][off:end], np.float32),
            np.ascontiguousarray(act["b2_wait_probs"][off:end], np.float32),
            **sw_kw,
        )
        wp, wvp = np.asarray(sw["worlds_4x37"], np.uint8), np.asarray(sw["world_valid"], np.uint8)
        wt = w_true_r[off:end, None]
        w_all = np.ascontiguousarray(np.concatenate([wt, wp], 1))
        wv_all = np.ascontiguousarray(np.concatenate([np.ones((end - off, 1), np.uint8), wvp], 1))
        dup = np.zeros((end - off, k_prop), bool)
        dup[:, 1:] = (wvp == 0) | np.all(wp == wt, axis=(-2, -1))
        phys = (
            np.asarray(mext.compute_world_physics_batch(sp, sb_c, w_all, wv_all, True), np.uint32)
            if models.infonce_use_physics
            else None
        )
        enc_d = jax.device_put(act["encoded"][off:end], models.sharding)
        sc = rt.score_worlds_infonce_batched(
            models.infonce_jit,
            models.infonce_params,
            enc_d,
            w_all,
            phys,
            use_physics=models.infonce_use_physics,
            sharding=models.sharding,
        )
        ll_s, hrm, _, _ = rt.score_safebayes_riichi_batched(
            mext=mext,
            sp=sp,
            sb_list=sb_c,
            snaps_bytes=snaps_rii[off:end],
            worlds_4x37=w_all,
            world_valid=wv_all,
            seed=seed_c,
            root_actor_fn=root_fn,
            hero_buckets=_HERO_BUCKETS,
            sharding=models.sharding,
            eps=float(args.safebayes_eps),
        )
        keep = hrm > 0
        if bool(np.any(keep)):
            s_parts.append(sc[keep])
            l_parts.append(ll_s[keep])
            d_parts.append(dup[keep])
    if not s_parts:
        raise ValueError("No active opponent Riichi snapshots produced valid SafeBayes scores.")
    cal = fit_infonce_safebayes_calibration(
        np.concatenate(s_parts), np.concatenate(l_parts), np.concatenate(d_parts)
    )
    cal["elapsed_s"], cal["constructive_tenpai"] = (
        time.monotonic() - t0,
        bool(args.constructive_tenpai),
    )
    print(
        f"[calibrate-sb] N={cal['n_roots']} alpha*={cal['alpha_star']:.4f} beta*={cal['beta_star']:.4f} (t={cal['elapsed_s']:.1f}s)",
        flush=True,
    )
    for k_name, st in cal["configs"].items():
        print(
            f"  {k_name:14s} (a={st['alpha']:.3f}, b={st['beta']:.3f}) NLL={st['nll']:.4f} "
            f"top1={100 * st['top1']:.1f}% top5={100 * st['top5']:.1f}% top16={100 * st['top16']:.1f}% "
            f"rank={st['mean_rank']:.2f} ess={st['ess']:.1f}",
            flush=True,
        )
    if args.json_out:
        atomic_write_json(args.json_out, cal)
    return cal


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `collect`, `compare`, and `calibrate-sb` subcommands."""
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Offline Blind-Fork Evaluator & Calibration."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_col, p_cmp, p_cal = (
        sub.add_parser("collect"),
        sub.add_parser("compare"),
        sub.add_parser("calibrate-sb"),
    )
    for p in (p_col, p_cmp, p_cal):
        p.add_argument("--cand-ckpt", required=True)
        p.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
        p.add_argument("--wire-version", type=int, default=6, choices=(6, 7))
        p.add_argument("--num-threads", type=int, default=16)

    p_col.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    p_col.add_argument("--opp-ckpt", required=True)
    p_col.add_argument("--out", required=True)
    p_col.add_argument("--games", type=int, default=256)
    p_col.add_argument("--cohort-batch", type=int, default=256)
    p_col.add_argument("--num-roots", type=int, default=2048)
    p_col.add_argument("--inside-frac", type=float, default=0.625)
    p_col.add_argument("--margin-thr", type=float, default=2.0)
    p_col.add_argument("--seed", type=int, default=95000)

    p_cmp.add_argument("--bank", required=True)
    p_cmp.add_argument("--config-a", default="{}")
    p_cmp.add_argument("--config-b", default="{}")
    p_cmp.add_argument("--rollout-ckpts", default="")
    p_cmp.add_argument("--vgrp-ckpt", default="")
    p_cmp.add_argument("--k-eval", type=int, default=16)
    p_cmp.add_argument("--eval-seed", type=int, default=99001)
    p_cmp.add_argument("--margin-thr", type=float, default=2.0)
    p_cmp.add_argument("--max-rollout-ply", type=int, default=256)
    p_cmp.add_argument("--json-out", default="")

    p_cal.add_argument("--bank", required=True)
    p_cal.add_argument("--infonce-ckpt", required=True)
    p_cal.add_argument("--k-prop", type=int, default=192)
    p_cal.add_argument(
        "--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False
    )
    p_cal.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    p_cal.add_argument("--seed", type=int, default=95001)
    p_cal.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    {"collect": run_collect, "compare": run_compare, "calibrate-sb": run_calibrate_sb}[args.cmd](
        args
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
