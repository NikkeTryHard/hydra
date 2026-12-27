"""Evaluation & L_PL fitting probe for 3-seat Scarcity Joint DFA proposals.

Benchmarks Report #3 Breakthrough #2 (B1 conditioning distortion under non-furiten
tenpai constraints vs exact L_PL natural parameters) and Report #5 Part 3
(scarcity-tilted 3-seat IMH/seq proposals) on `.npz` banks or synthetic data.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8 import _runtime as rt
from hydra3_v8 import blind_fork_eval as bfe

_RED5: tuple[int, int, int] = (4, 13, 22)
_BITS: np.ndarray = np.uint64(1) << np.arange(34, dtype=np.uint64)
_DISC: tuple[int, ...] = (rt.KIND_DISCARD, rt.KIND_TSUMOGIRI, rt.KIND_RIICHI_DISCARD)
_ORPH: np.ndarray = np.isin(np.arange(34), (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33))
_CORE: tuple[str, ...] = ("c_supply", "seat_cap", "seat_mode", "genb_mask", "true_hands")
_ACTOR: tuple[str, ...] = (
    "tok_pub",
    "events_u32",
    "event_lens",
    "desc_bk",
    "legal_counts",
    "tok_ext",
    "cand_feat",
)


def _c(arr: Any, dt: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=dt)


def _import_mext() -> Any:
    root = Path(__file__).resolve().parents[1]
    for p in (root / "build/hydra3-tpu", root / "hydra3_tpu", root / "hydra3_tpu/cpp/build"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.append(str(p))
    rt.ensure_tpu_import_path()
    return importlib.import_module("_mahcu_tpu_ext")


def _pack_genb(genb_3x34: np.ndarray) -> np.ndarray:
    gb = np.asarray(genb_3x34) > 0
    if gb.ndim != 3 or gb.shape[1:] != (3, 34):
        raise ValueError(f"Expected genbutsu shape (G, 3, 34), got {gb.shape}")
    return _c(np.sum(np.where(gb, _BITS[None, None, :], np.uint64(0)), -1, np.uint64), np.uint64)


def compute_b1_base_theta(
    b1_probs: np.ndarray,
    c_supply: np.ndarray,
    col_sums_37: np.ndarray | None = None,
    *,
    eps: float = 1.0e-6,
    clip: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive gauge-invariant B1 log-odds `log(P_{z,f} / P_{wall,f})` (`[G, 3, 34]`)."""
    bp, sup = np.asarray(b1_probs, np.float64), np.asarray(c_supply, np.int32)
    bad = bp.ndim != 3 or bp.shape[1] != 4 or bp.shape[2] not in (34, 37)
    if bad or sup.shape != (bp.shape[0], 34):
        raise ValueError(f"Incompatible shapes: b1_probs={bp.shape}, c_supply={sup.shape}")
    p34 = bp if bp.shape[2] == 34 else bp[:, :, :34].copy()
    if bp.shape[2] == 37:
        cs = None if col_sums_37 is None else np.asarray(col_sums_37, np.float64)
        for r_i, f in enumerate(_RED5):
            ct = sup[:, None, f].astype(np.float64)
            cr = np.minimum(ct, 1.0) if cs is None else cs[:, None, 34 + r_i]
            cb = np.maximum(ct - cr, 0.0) if cs is None else cs[:, None, f]
            tot = cb + cr
            m = (cb * bp[:, :, f] + cr * bp[:, :, 34 + r_i]) / np.maximum(tot, 1.0)
            p34[:, :, f] = np.where(tot > 0.0, m, 0.25)
    pc = np.clip(p34, float(eps), 1.0)
    raw = np.clip(np.log(pc[:, :3, :]) - np.log(pc[:, 3:4, :]), -float(clip), float(clip))
    th = np.where(sup[:, None, :] > 0, raw, 0.0)
    return _c(th, np.float32), _c(sup[:, None, :] * np.clip(p34[:, :3, :], 0.0, 1.0), np.float64)


def b1_marginals_from_theta(base_theta: np.ndarray, c_supply: np.ndarray) -> np.ndarray:
    """Recover exact B1 expected hand counts `[G, 3, 34]` from gauge-fixed log-odds."""
    th, sup = np.asarray(base_theta, np.float64), np.asarray(c_supply, np.float64)
    z4 = np.concatenate([th, np.zeros((th.shape[0], 1, 34), np.float64)], axis=1)
    ex = np.exp(np.maximum(z4 - np.max(z4, axis=1, keepdims=True), -700.0))
    p3 = ex[:, :3, :] / np.maximum(np.sum(ex, 1, keepdims=True), 1e-300)
    return _c(sup[:, None, :] * p3, np.float64)


def split_train_val_by_group(
    group_ids: np.ndarray, val_frac: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic size-balanced grouped train/val split with zero group leakage."""
    g = np.asarray(group_ids, np.int64).reshape(-1)
    n = int(g.size)
    if n < 2:
        idx = np.arange(n, dtype=np.int32)
        return idx, idx
    ng = int(np.unique(g).size)
    if ng < 2:
        nv = max(1, min(n - 1, round(n * float(val_frac))))
        return np.arange(n - nv, dtype=np.int32), np.arange(n - nv, n, dtype=np.int32)
    kf = max(2, min(ng, round(1.0 / max(float(val_frac), 1e-3))))
    return bfe._make_grouped_kfold_indices(n, n_folds=kf, group_ids=g)[0]


def _lbfgs(
    obj: Callable[[np.ndarray], tuple[float, np.ndarray]], x0: np.ndarray, max_iter: int = 40
) -> tuple[np.ndarray, float, int]:
    x = np.asarray(x0, np.float64).copy()
    fv, g = obj(x)
    hist: list[tuple[np.ndarray, np.ndarray, float]] = []
    it_done = 0
    for it in range(max(1, int(max_iter))):
        gn = float(np.linalg.norm(g))
        if not math.isfinite(fv) or gn <= 1e-7:
            break
        it_done, q, als = it + 1, g.copy(), []
        for sv, yv, rho in reversed(hist):
            ai = rho * float(np.dot(sv, q))
            als.append(ai)
            q = q - ai * yv
        sc = 1.0 / max(1.0, gn)
        if hist:
            sl0, yl0, _ = hist[-1]
            sc = float(np.dot(sl0, yl0)) / max(float(np.dot(yl0, yl0)), 1e-30)
        r = sc * q
        for (sv, yv, rho), ai in zip(hist, reversed(als)):
            r = r + sv * (ai - rho * float(np.dot(yv, r)))
        d, sl = -r, -float(np.dot(g, r))
        if not math.isfinite(sl) or sl >= 0.0:
            hist, d = [], -g / max(1.0, gn)
            sl = float(np.dot(g, d))
        st, ok = 1.0, False
        for _ in range(18):
            cx = x + st * d
            cf, cg = obj(cx)
            if math.isfinite(cf) and bool(np.all(np.isfinite(cg))) and cf <= fv + 1e-4 * st * sl:
                sv, yv = cx - x, cg - g
                sy = float(np.dot(sv, yv))
                if sy > 1e-12:
                    hist = (hist + [(sv, yv, 1.0 / sy)])[-10:]
                x, fv, g, ok = cx, cf, cg, True
                break
            st *= 0.5
        if not ok:
            break
    return x, float(np.linalg.norm(g)), it_done


def _apply_theta(
    bth: np.ndarray, sm: np.ndarray, alpha: np.ndarray, beta: np.ndarray | None = None
) -> np.ndarray:
    idx = np.asarray(sm, np.int64)
    out = alpha[idx][:, :, None] * np.asarray(bth, np.float64)
    if beta is not None:
        bm = np.asarray(beta, np.float64)
        out = out + (bm - np.mean(bm, axis=-1, keepdims=True))[idx]
    return _c(out, np.float64)


def _eval_lpl(
    pl_fn: Callable[..., dict[str, Any]],
    h: np.ndarray,
    w: np.ndarray,
    th: np.ndarray,
    sm: np.ndarray,
    gb: np.ndarray,
    b1: np.ndarray,
) -> dict[str, float]:
    pl = pl_fn(h, w, _c(th, np.float64), sm, gb)
    ok = np.asarray(pl["valid_u8"], np.uint8) > 0
    if not bool(np.any(ok)):
        return {"n_valid": 0.0, "nll_pl": float("inf")}
    snll = np.asarray(pl["seat_nll_f64"], np.float64)[ok]
    grad = np.asarray(pl["grad_theta_f64"], np.float64)[ok]
    ho, bo, smo = h[ok].astype(np.float64), b1[ok], sm[ok] > 0
    dt, db, be = grad, (ho + grad) - bo, bo - ho
    res: dict[str, float] = {
        "n_valid": float(np.sum(ok)),
        "nll_pl": float(np.mean(np.asarray(pl["nll_pl_f64"], np.float64)[ok])),
        "b1_marg_l1_per_seat": float(np.mean(np.sum(np.abs(be), -1))),
        "b1_marg_mse": float(np.mean(be * be)),
    }
    for tag, m in (("all", np.ones_like(smo)), ("bag", ~smo), ("tenpai", smo)):
        c = int(np.sum(m))
        res[f"n_seats_{tag}"] = float(c)
        res[f"seat_nll_{tag}"] = float(np.mean(snll[m])) if c else 0.0
        res[f"marg_l1_true_{tag}"] = float(np.mean(np.abs(dt[m]))) if c else 0.0
        res[f"marg_l1_seat_{tag}"] = float(np.mean(np.sum(np.abs(dt[m]), -1))) if c else 0.0
        res[f"marg_mse_true_{tag}"] = float(np.mean(dt[m] ** 2)) if c else 0.0
        res[f"marg_l1_vs_b1_{tag}"] = float(np.mean(np.abs(db[m]))) if c else 0.0
        res[f"marg_mse_vs_b1_{tag}"] = float(np.mean(db[m] ** 2)) if c else 0.0
    return res


def fit_lpl_affine_and_linear_theta(
    c_supply: np.ndarray,
    seat_cap: np.ndarray,
    seat_mode: np.ndarray,
    genb_mask: np.ndarray,
    true_hands: np.ndarray,
    base_theta: np.ndarray,
    *,
    quad_ids: np.ndarray | None = None,
    b1_exp_hands: np.ndarray | None = None,
    val_frac: float = 0.2,
    reg_l2: float = 1.0e-4,
    linear_reg_l2: float = 1.0e-2,
    max_iter: int = 40,
    num_threads: int = 8,
    mext: Any | None = None,
) -> dict[str, Any]:
    """Fit mode temperatures (`lpl_affine`) & zero-mean per-face biases (`lpl_linear`) via L_PL."""
    ext = _import_mext() if mext is None else mext
    sup, cap = np.asarray(c_supply, np.int32), np.asarray(seat_cap, np.int32)
    sm = (np.asarray(seat_mode, np.uint8) > 0).astype(np.uint8)
    gb, hands = _c(genb_mask, np.uint64), np.asarray(true_hands, np.int32)
    bth, g_tot = np.asarray(base_theta, np.float64), int(sup.shape[0])
    sh_ok = sup.shape == (g_tot, 34) and cap.shape == sm.shape == gb.shape == (g_tot, 3)
    if not (sh_ok and hands.shape == bth.shape == (g_tot, 3, 34)):
        raise ValueError("Input shapes inconsistent with (G, 34) / (G, 3) / (G, 3, 34)")

    wall = sup - np.sum(hands, axis=1)
    g_ok = np.all((sup >= 0) & (sup <= 4), 1) & np.all(hands >= 0, (1, 2))
    g_ok &= np.all(wall >= 0, 1) & np.all(np.sum(hands, 2) == cap, 1)
    h_u8, w_u8 = _c(np.clip(hands, 0, 4), np.uint8), _c(np.clip(wall, 0, 4), np.uint8)

    def _pl(h: np.ndarray, w: np.ndarray, th: np.ndarray, s: np.ndarray, g: np.ndarray) -> Any:
        return ext.eval_3seat_pseudolikelihood_batch(h, w, th, s, g, num_threads=num_threads)

    probe = _pl(h_u8, w_u8, np.zeros((g_tot, 3, 34), np.float64), sm, gb)
    vidx = np.flatnonzero(g_ok & (np.asarray(probe["valid_u8"]) > 0)).astype(np.int32)
    if vidx.size < 2:
        raise RuntimeError(f"Need >= 2 valid non-furiten tables, got {int(vidx.size)}/{g_tot}")
    rg, rs = np.nonzero(sm > 0)
    n_fur = 0
    if rg.size > 0:
        acc = ext.fast_exact_non_furiten_tenpai_batch(
            _c(h_u8[rg, rs], np.uint8), _c(cap[rg, rs], np.int32), _c(gb[rg, rs], np.uint64)
        )
        n_fur = int(np.sum(np.asarray(acc, np.uint8) == 0))

    gids = (
        np.arange(g_tot, dtype=np.int64)
        if quad_ids is None
        else np.asarray(quad_ids, np.int64).reshape(-1)
    )
    tr_l, va_l = split_train_val_by_group(gids[vidx], val_frac=val_frac)
    tr, va = vidx[tr_l], vidx[va_l]
    b1 = (
        b1_marginals_from_theta(bth, sup)
        if b1_exp_hands is None
        else np.asarray(b1_exp_hands, np.float64)
    )
    ht, wt, smt, gbt, btt = h_u8[tr], w_u8[tr], sm[tr], gb[tr], bth[tr]
    nt, m0, m1 = float(tr.size), smt == 0, smt == 1

    def _fit(x0: np.ndarray, fit_beta: bool) -> tuple[np.ndarray, float, int]:
        def _obj(v: np.ndarray) -> tuple[float, np.ndarray]:
            av, bc = v[:2], None
            if fit_beta:
                bv = v[2:].reshape(2, 34)
                bc = bv - np.mean(bv, axis=-1, keepdims=True)
            pl = _pl(ht, wt, _apply_theta(btt, smt, av, bc), smt, gbt)
            if not bool(np.all(np.asarray(pl["valid_u8"]) > 0)):
                return float("inf"), np.zeros_like(v)
            loss = float(np.mean(pl["nll_pl_f64"])) + 0.5 * reg_l2 * float(np.dot(av, av))
            gt = np.asarray(pl["grad_theta_f64"], np.float64) / nt
            g0 = float(np.sum(gt[m0] * btt[m0])) + reg_l2 * float(av[0])
            g1 = float(np.sum(gt[m1] * btt[m1])) + reg_l2 * float(av[1])
            ga = np.array([g0, g1], np.float64)
            if bc is None:
                return loss, ga
            loss += 0.5 * linear_reg_l2 * float(np.sum(bc * bc))
            gb_m = np.zeros((2, 34), np.float64)
            if bool(np.any(m0)):
                gb_m[0] = np.sum(gt[m0], axis=0)
            if bool(np.any(m1)):
                gb_m[1] = np.sum(gt[m1], axis=0)
            gb_m = gb_m + linear_reg_l2 * bc
            gb_m -= np.mean(gb_m, axis=-1, keepdims=True)
            return loss, np.concatenate([ga, gb_m.reshape(-1)])

        return _lbfgs(_obj, x0, max_iter=max_iter)

    a_aff, agn, ait = _fit(np.array([1.0, 1.0], np.float64), False)
    x_lin, lgn, lit = _fit(np.concatenate([a_aff, np.zeros(68)]), True)
    a_lin, b_lin = x_lin[:2].copy(), x_lin[2:].reshape(2, 34).copy()
    b_lin -= np.mean(b_lin, axis=-1, keepdims=True)
    arms = {
        "uniform": np.zeros((g_tot, 3, 34), np.float64),
        "raw_b1": _c(bth, np.float64),
        "lpl_affine": _apply_theta(bth, sm, a_aff),
        "lpl_linear": _apply_theta(bth, sm, a_lin, b_lin),
    }
    tr_m = {k: _eval_lpl(_pl, ht, wt, v[tr], smt, gbt, b1[tr]) for k, v in arms.items()}
    va_m = {
        k: _eval_lpl(_pl, h_u8[va], w_u8[va], v[va], sm[va], gb[va], b1[va])
        for k, v in arms.items()
    }
    best = (
        "lpl_linear"
        if va_m["lpl_linear"]["nll_pl"] <= va_m["lpl_affine"]["nll_pl"]
        else "lpl_affine"
    )
    p_aff = {
        "alpha_bag": float(a_aff[0]),
        "alpha_tenpai": float(a_aff[1]),
        "grad_norm": agn,
        "iters": ait,
    }
    p_lin = {
        "alpha_bag": float(a_lin[0]),
        "alpha_tenpai": float(a_lin[1]),
        "beta_mode": b_lin.tolist(),
        "beta_tenpai_mean_simple": float(np.mean(b_lin[1, ~_ORPH])),
        "beta_tenpai_mean_orphan": float(np.mean(b_lin[1, _ORPH])),
        "grad_norm": lgn,
        "iters": lit,
    }
    return {
        "n_total": g_tot,
        "n_valid_lpl": int(vidx.size),
        "n_excluded_lpl": g_tot - int(vidx.size),
        "n_riichi_seats": int(rg.size),
        "n_furiten_riichi_seats": n_fur,
        "n_train": int(tr.size),
        "n_val": int(va.size),
        "n_groups_train": int(np.unique(gids[tr]).size),
        "n_groups_val": int(np.unique(gids[va]).size),
        "train_idx": tr,
        "val_idx": va,
        "best_calibrated": best,
        "params": {"lpl_affine": p_aff, "lpl_linear": p_lin},
        "train_metrics": tr_m,
        "val_metrics": va_m,
        "theta_arms": arms,
    }


def worlds_34_to_4x37(
    hands_u8: np.ndarray, wall_u8: np.ndarray, red_unseen: np.ndarray, *, seed: int
) -> np.ndarray:
    """Convert conserved 34-face `(hands, wall)` into exact 37-tile `worlds_4x37 [G, K, 4, 37]`."""
    h, w = np.asarray(hands_u8, np.uint8), np.asarray(wall_u8, np.uint8)
    ru = np.asarray(red_unseen, np.uint8)
    out = np.zeros((int(h.shape[0]), int(h.shape[1]), 4, 37), np.uint8)
    out[:, :, :3, :34], out[:, :, 3, :34] = h, w
    rng = np.random.default_rng(int(seed) ^ 0x52454435)
    for r_i, face in enumerate(_RED5):
        for g in np.flatnonzero(ru[:, r_i] > 0).tolist():
            cnt = out[g, :, :, face].astype(np.int32)
            tot = np.sum(cnt, axis=1)
            ok = np.flatnonzero(tot > 0)
            if ok.size > 0:
                u = rng.integers(0, tot[ok])[:, None]
                z = np.argmax(np.cumsum(cnt[ok], axis=1) > u, axis=1)
                out[g, ok, z, face] -= np.uint8(1)
                out[g, ok, z, 34 + r_i] = np.uint8(1)
    return _c(out, np.uint8)


def _witness_phys(
    mext: Any, h_u8: np.ndarray, rc: np.ndarray, gb: np.ndarray, rii: np.ndarray
) -> np.ndarray:
    h = np.asarray(h_u8, np.uint8)
    lead, n = h.shape[:-2], int(np.prod(h.shape[:-2])) * 3
    if n == 0:
        return np.zeros((*lead, 3, 4), np.uint32)
    hf = _c(h.reshape(n, 34), np.uint8)
    rf = _c(np.broadcast_to(rc, (*lead, 3)).reshape(n), np.int32)
    gf = _c(np.broadcast_to(gb, (*lead, 3)).reshape(n), np.uint64)
    riif = np.broadcast_to(np.asarray(rii, bool), (*lead, 3)).reshape(n)
    ten = np.asarray(mext.fast_exact_non_furiten_tenpai_batch(hf, rf, None), np.uint8) > 0
    cw, tid = np.zeros(n, np.uint64), np.flatnonzero(ten)
    if tid.size > 0:
        rh = _c(np.repeat(hf[tid], 34, 0), np.uint8)
        rr = _c(np.repeat(rf[tid], 34), np.int32)
        rg = _c(np.tile(_BITS, int(tid.size)), np.uint64)
        acc = np.asarray(mext.fast_exact_non_furiten_tenpai_batch(rh, rr, rg), np.uint8)
        cw[tid] = np.sum(
            np.where(acc.reshape(int(tid.size), 34) == 0, _BITS[None, :], np.uint64(0)),
            axis=-1,
            dtype=np.uint64,
        )
    lr = np.where((cw & gf) == np.uint64(0), cw, np.uint64(0))
    p = np.zeros((n, 4), np.uint32)
    p[:, 0] = (cw & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    p[:, 1] = (lr & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    p[:, 2] = (
        ((cw >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
        | (((lr >> np.uint64(32)) & np.uint64(3)).astype(np.uint32) << np.uint32(2))
        | (ten.astype(np.uint32) << np.uint32(4))
        | (riif.astype(np.uint32) << np.uint32(7))
    )
    return p.reshape(*lead, 3, 4)


def _ess_stats(log_w: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    lw = np.asarray(log_w, np.float64)
    val = (np.asarray(valid, np.uint8) > 0) & np.isfinite(lw)
    n_ok = np.sum(val, 1) if (lw.ndim == 2 and lw.shape[1] > 0) else np.zeros((lw.shape[0],), int)
    rok = n_ok > 0
    if not bool(np.any(rok)):
        return {"n_roots": 0.0, "ess_mean": 0.0, "ess_frac_mean": 0.0}
    lv, vv, nv = lw[rok], val[rok], n_ok[rok].astype(np.float64)
    mx = np.max(np.where(vv, lv, -np.inf), 1, keepdims=True)
    mn = np.min(np.where(vv, lv, np.inf), 1, keepdims=True)
    w = np.where(vv, np.exp(np.maximum(lv - mx, -700.0)), 0.0)
    p = w / np.maximum(np.sum(w, 1, keepdims=True), 1e-300)
    ea = 1.0 / np.maximum(np.sum(p * p, 1), 1e-300)
    fa = ea / nv
    mu = np.sum(np.where(vv, lv, 0.0), 1, keepdims=True) / nv[:, None]
    stds = np.sqrt(np.sum(np.where(vv, (lv - mu) ** 2, 0.0), 1) / nv)
    e10, e50, e90 = (float(x) for x in np.percentile(ea, (10, 50, 90)))
    f10, f50 = (float(x) for x in np.percentile(fa, (10, 50)))
    return {
        "n_roots": float(ea.size),
        "valid_world_rate": float(np.mean(val)),
        "ess_mean": float(np.mean(ea)),
        "ess_p10": e10,
        "ess_p50": e50,
        "ess_p90": e90,
        "ess_min": float(np.min(ea)),
        "ess_frac_mean": float(np.mean(fa)),
        "ess_frac_p10": f10,
        "ess_frac_p50": f50,
        "log_w_std_mean": float(np.mean(stds)),
        "log_w_span_mean": float(np.mean((mx - mn)[:, 0])),
    }


def eval_scarcity_proposal_coverage(
    c_supply: np.ndarray,
    seat_cap: np.ndarray,
    seat_mode: np.ndarray,
    genb_mask: np.ndarray,
    true_hands: np.ndarray,
    theta_arms: Mapping[str, np.ndarray],
    *,
    base_theta: np.ndarray | None = None,
    k_samples: int = 192,
    k_seq: int | None = None,
    seed: int = 95003,
    burn_in: int = 8,
    n_chains: int = 16,
    num_threads: int = 16,
    delta: float = 0.05,
    bank_meta: Mapping[str, Any] | None = None,
    tables_dir: str = "mahcu/assets",
    wire_version: int = 6,
    sp: Any | None = None,
    mext: Any | None = None,
) -> dict[str, Any]:
    """Benchmark `scarcity_imh` coverage/danger/invariants + `scarcity_seq` ESS per theta arm."""
    ext, bm = (_import_mext() if mext is None else mext), ({} if bank_meta is None else bank_meta)
    sup, cap = _c(c_supply, np.uint8), _c(seat_cap, np.int32)
    sm, gb = _c(np.asarray(seat_mode, np.uint8) > 0, np.uint8), _c(genb_mask, np.uint64)
    th_t = np.asarray(true_hands, np.uint8)
    g_cnt, k_s = int(sup.shape[0]), int(k_samples)
    k_sq = k_s if k_seq is None else int(k_seq)
    sb_raw, pt_raw = bm.get("state_bytes"), bm.get("phys_true")
    use_real = sb_raw is not None and pt_raw is not None and g_cnt > 0
    sb_l = None if sb_raw is None else list(sb_raw)
    pool = sp
    if use_real and pool is None:
        pool = rt.create_belief_search_pool(
            ext,
            tables_dir,
            batch_size=max(64, g_cnt),
            num_threads=max(1, num_threads),
            wire_version=int(wire_version),
            num_slots=1,
        )
    pt = _c(pt_raw, np.uint32) if use_real else _witness_phys(ext, th_t, cap, gb, sm > 0)
    b1 = (
        b1_marginals_from_theta(base_theta, sup)
        if base_theta is not None
        else np.zeros((g_cnt, 3, 34))
    )
    ru = (
        np.zeros((g_cnt, 3), np.uint8)
        if bm.get("red_unseen") is None
        else np.asarray(bm["red_unseen"], np.uint8)
    )
    db, cs, b2d = bm.get("desc_bk"), bm.get("cand_slots"), bm.get("b2_danger_probs")
    s_base = {"num_threads": int(num_threads), "delta": float(delta)}
    results: dict[str, Any] = {}

    for arm, th_raw in theta_arms.items():
        s_args = (sup, cap, _c(th_raw, np.float64), sm, gb)
        t0 = time.perf_counter()
        out = ext.scarcity_sample_3seat_batch(
            *s_args,
            n_worlds=k_s,
            seed=int(seed),
            mode="scarcity_imh",
            burn_in=int(burn_in),
            n_chains=int(n_chains),
            **s_base,
        )
        w_ms, c_ms = (time.perf_counter() - t0) * 1000.0, float(out["elapsed_ms"])
        hands, wall = np.asarray(out["hands_u8"], np.uint8), np.asarray(out["wall_u8"], np.uint8)
        valid = np.asarray(out["valid_u8"], np.uint8)
        acc, vb = np.asarray(out["accept_rate_f64"], np.float64), valid > 0
        ok_c = np.all((hands.sum(2, dtype=np.int32) + wall.astype(np.int32)) == sup[:, None, :], -1)
        ok_c &= np.all(hands.sum(3, dtype=np.int32) == cap[:, None, :], -1)
        n_val, n_cbad = int(np.sum(vb)), int(np.sum(vb & ~ok_c))
        fg, fk, fs = np.nonzero(vb[:, :, None] & (sm[:, None, :] > 0))
        n_rchk, n_fbad = int(fg.size), 0
        if n_rchk > 0:
            fh = _c(hands[fg, fk, fs], np.uint8)
            fc, fgb = _c(cap[fg, fs], np.int32), _c(gb[fg, fs], np.uint64)
            chk = np.asarray(ext.fast_exact_non_furiten_tenpai_batch(fh, fc, fgb), np.uint8)
            n_fbad = int(np.sum(chk == 0))
        if use_real and pool is not None and sb_l is not None and k_s > 0:
            w4 = worlds_34_to_4x37(hands, wall, ru, seed=int(seed))
            pp = np.asarray(ext.compute_world_physics_batch(pool, sb_l, w4, valid, True), np.uint32)
        else:
            pp = _witness_phys(ext, hands, cap[:, None, :], gb[:, None, :], (sm > 0)[:, None, :])
        rok_u = np.any(vb, axis=1).astype(np.uint8) if k_s > 0 else np.zeros((g_cnt,), np.uint8)
        cov = (
            bfe.proposal_coverage_metrics(pp, pt, sm > 0, valid_true=rok_u)
            if (g_cnt > 0 and k_s > 0)
            else {}
        )
        dan = {}
        if db is not None and cs is not None and g_cnt > 0 and k_s > 0:
            dan = bfe.compare_shortlist_danger_sources(
                pp, vb.astype(np.float64), pt, db, cs, b2_danger_probs=b2d, valid_true=rok_u
            )
        wsum = np.maximum(np.sum(vb, 1, dtype=np.float64), 1.0)[:, None, None]
        mc = np.sum(hands.astype(np.float64) * vb[:, :, None, None], 1) / wsum
        rok = rok_u > 0
        mdt, mdb = mc[rok] - th_t[rok].astype(np.float64), mc[rok] - b1[rok]
        sq = ext.scarcity_sample_3seat_batch(
            *s_args, n_worlds=k_sq, seed=int(seed) ^ 0x53455131, mode="scarcity_seq", **s_base
        )
        sess = _ess_stats(sq["log_weight_f64"], sq["valid_u8"])
        sess["elapsed_ms"] = float(sq["elapsed_ms"])
        sess["ms_per_root"] = float(sq["elapsed_ms"]) / max(g_cnt, 1)
        ems = c_ms if c_ms > 0.0 else max(w_ms, 1e-6)
        a10, a50 = (float(x) for x in np.percentile(acc, (10, 50))) if acc.size else (0.0, 0.0)
        results[arm] = {
            "n_roots": g_cnt,
            "k_samples": k_s,
            "cpp_elapsed_ms": c_ms,
            "wall_elapsed_ms": w_ms,
            "ms_per_root": ems / max(g_cnt, 1),
            "worlds_per_sec": float(g_cnt * k_s) / (ems / 1000.0),
            "valid_world_rate": float(np.mean(vb)) if vb.size else 0.0,
            "imh_accept_rate_mean": float(np.mean(acc)) if acc.size else 0.0,
            "imh_accept_rate_p10": a10,
            "imh_accept_rate_p50": a50,
            "conservation_violations": n_cbad,
            "conservation_pass_rate": 1.0 - n_cbad / max(n_val, 1),
            "furiten_violations": n_fbad,
            "furiten_rate": n_fbad / max(n_rchk, 1) if n_rchk else 0.0,
            "mc_marg_l1_seat": float(np.mean(np.sum(np.abs(mdt), -1))) if mdt.size else 0.0,
            "mc_marg_mse": float(np.mean(mdt * mdt)) if mdt.size else 0.0,
            "mc_marg_l1_vs_b1": float(np.mean(np.abs(mdb)))
            if (base_theta is not None and mdb.size)
            else 0.0,
            "coverage": cov,
            "danger": dan,
            "seq_ess": sess,
        }
    return results


def build_synthetic_conserved_bank(
    n_roots: int = 64,
    *,
    seed: int = 20261226,
    true_alpha_bag: float = 0.65,
    true_alpha_tenpai: float = 0.40,
    num_threads: int = 4,
    mext: Any | None = None,
) -> dict[str, Any]:
    """Build a conserved, 0%-furiten synthetic Mahjong bank with B1 conditioning distortion."""
    ext = _import_mext() if mext is None else mext
    rng, g_cnt = np.random.default_rng(seed), int(n_roots)
    sup, cap = np.full((g_cnt, 34), 3, np.int32), np.full((g_cnt, 3), 13, np.int32)
    sm, gb = np.zeros((g_cnt, 3), np.uint8), np.zeros((g_cnt, 3), np.uint64)
    for g in range(g_cnt):
        sup[g, rng.choice(34, 8, replace=False)] = 4
        sup[g, rng.choice(34, 6, replace=False)] = 2
        if g % 4 in (1, 2):
            cap[g, g % 4] = 10 if g % 4 == 1 else 7
        sm[g, g % 3] = np.uint8(1)
        if g % 5 == 0:
            sm[g, (g + 1) % 3] = np.uint8(1)
        for s in np.flatnonzero(sm[g] > 0).tolist():
            gb[g, s] = np.uint64(sum(1 << int(f) for f in rng.choice(34, 5, replace=False)))
    bth = rng.normal(0.0, 1.0, (g_cnt, 3, 34)).astype(np.float32)
    tb = np.zeros((2, 34), np.float64)
    tb[1, _ORPH], tb[1, ~_ORPH] = 0.35, -0.35 * (np.sum(_ORPH) / np.sum(~_ORPH))
    t_th = _apply_theta(bth, sm, np.array([true_alpha_bag, true_alpha_tenpai]), tb)
    samp = ext.scarcity_sample_3seat_batch(
        _c(sup, np.uint8),
        cap,
        t_th,
        sm,
        gb,
        n_worlds=1,
        seed=int(seed) ^ 0x42414E4B,
        mode="scarcity_imh",
        burn_in=12,
        n_chains=1,
        num_threads=num_threads,
    )
    if not bool(np.all(np.asarray(samp["valid_u8"]) > 0)):
        raise RuntimeError("Synthetic bank generation failed to sample valid conserved worlds")
    db = np.zeros((g_cnt, 6, 8), np.int32)
    for g in range(g_cnt):
        db[g, :4, rt.DESC_COL_KIND] = rt.KIND_DISCARD
        db[g, :4, rt.DESC_COL_PRIMARY_FACE] = rng.choice(34, 4, replace=False)
    return {
        "c_supply": sup,
        "seat_cap": cap,
        "seat_mode": sm,
        "genb_mask": gb,
        "true_hands": _c(samp["hands_u8"][:, 0], np.int32),
        "base_theta": bth,
        "quad_ids": np.arange(g_cnt, dtype=np.int64) // 4,
        "desc_bk": db,
        "cand_slots": [np.arange(4, dtype=np.int32) for _ in range(g_cnt)],
    }


def _load_real_bank(
    path: str | Path, *, cand_ckpt: str, wire_version: int, max_roots: int, mext: Any
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        raw = {k: zf[k] for k in zf.files}
    if "w_true" not in raw:
        req = (*_CORE, "base_theta")
        if any(k not in raw for k in req):
            raise ValueError(
                f"Unrecognized bank schema; missing {[k for k in req if k not in raw]}"
            )
        g_n = int(raw["c_supply"].shape[0])
        sl = slice(0, min(g_n, max_roots)) if max_roots > 0 else slice(None)
        q = raw.get("quad_ids", np.arange(g_n, dtype=np.int64))
        return {**{k: raw[k][sl] for k in req}, "quad_ids": q[sl]}
    n_all = int(raw["w_true"].shape[0])
    keep = (
        np.flatnonzero(np.asarray(raw["w_true_valid"]) > 0)
        if "w_true_valid" in raw
        else np.arange(n_all)
    )
    if 0 < max_roots < keep.size:
        keep = keep[:max_roots]
    wt = np.asarray(raw["w_true"][keep], np.int32)
    h34, w34 = wt[:, :3, :34].copy(), wt[:, 3, :34].copy()
    for r_i, face in enumerate(_RED5):
        h34[:, :, face] += wt[:, :3, 34 + r_i]
        w34[:, face] += wt[:, 3, 34 + r_i]
    sup, cap, col37 = h34.sum(1) + w34, h34.sum(2), wt.sum(1)
    sm = (
        (np.asarray(raw["opp_riichi"][keep]) > 0).astype(np.uint8)
        if "opp_riichi" in raw
        else bfe.decode_world_physics_masks(raw["phys_true"][keep])[3].astype(np.uint8)
    )
    gb = (
        _pack_genb(rt.extract_genbutsu_np(raw["tok_pub"][keep]))
        if "tok_pub" in raw
        else np.zeros((int(keep.size), 3), np.uint64)
    )
    qids, _ = bfe._resolve_cv_group_ids(raw, keep)
    out: dict[str, Any] = {
        "c_supply": sup,
        "seat_cap": cap,
        "seat_mode": sm,
        "genb_mask": gb,
        "true_hands": h34,
        "red_unseen": col37[:, 34:37].astype(np.uint8),
        "quad_ids": np.arange(int(keep.size), dtype=np.int64) if qids is None else qids,
        "state_bytes": [r.tobytes() for r in raw["state_bytes"][keep]]
        if "state_bytes" in raw
        else None,
        "phys_true": np.asarray(raw["phys_true"][keep], np.uint32) if "phys_true" in raw else None,
        "desc_bk": np.asarray(raw["desc_bk"][keep], np.int32) if "desc_bk" in raw else None,
        "b2_danger_probs": None,
    }
    act_lg = None
    if "base_theta" in raw:
        out["base_theta"] = np.asarray(raw["base_theta"][keep], np.float32)
    elif "b1_probs" in raw:
        out["base_theta"], out["b1_exp_hands"] = compute_b1_base_theta(
            raw["b1_probs"][keep], sup, col37
        )
    else:
        if not cand_ckpt:
            raise ValueError("Bank lacks base_theta/b1_probs; provide --cand-ckpt.")
        bfe._ensure_tpu_vmem_96mib()
        mod = rt.load_tpu_search_models(
            mext=mext,
            cand_ckpt=cand_ckpt,
            portfolio_paths=(cand_ckpt,),
            wire_v=wire_version,
            k_worlds=16,
            shortlist_m=4,
            oracle_belief=True,
            infonce_ckpt="",
        )
        sub = {k: raw[k][keep] for k in _ACTOR if k in raw}
        ao = bfe._run_root_actor_batched(mod, sub, None, False, want_b2_danger=True)
        if "b1_probs" not in ao:
            raise RuntimeError("Checkpoint forward pass did not emit b1_probs.")
        out["base_theta"], out["b1_exp_hands"] = compute_b1_base_theta(ao["b1_probs"], sup, col37)
        act_lg, out["b2_danger_probs"] = ao.get("action_logits"), ao.get("b2_danger_probs")
    if out["desc_bk"] is not None and "legal_counts" in raw:
        lc, db = np.asarray(raw["legal_counts"][keep], np.int32), out["desc_bk"]
        tok_k = raw["tok_pub"][keep] if "tok_pub" in raw else None
        eff = (
            rt.apply_root_agari_and_twin_gate_np(act_lg, db, lc, tok_k)[0]
            if act_lg is not None
            else None
        )
        out["cand_slots"] = [
            np.argsort(-eff[g, : int(lc[g])], kind="stable")[:4].astype(np.int32)
            if (eff is not None and int(lc[g]) > 0)
            else np.asarray(
                [s for s in range(int(lc[g])) if int(db[g, s, rt.DESC_COL_KIND]) in _DISC][:4],
                np.int32,
            )
            for g in range(int(keep.size))
        ]
    return out


def _format_table(fit_res: Mapping[str, Any], cov_res: Mapping[str, Any]) -> str:
    hdr = (
        f"{'Arm':11s} | {'ValNLL':>7s} | {'BagNLL':>6s} | {'TenNLL':>6s} | {'L1_H':>5s} | "
        f"{'L1_B1':>5s} | {'ms/rt':>6s} | {'w/s':>8s} | {'Acc%':>5s} | {'ESS%':>5s} | "
        f"{'RiiCov':>6s} | {'Brier':>6s} | {'Fur%':>4s}"
    )
    lines = [hdr, "-" * len(hdr)]
    for arm in ("uniform", "raw_b1", "lpl_affine", "lpl_linear"):
        vm, cm = fit_res["val_metrics"][arm], cov_res.get(arm, {})
        cov, dan = cm.get("coverage", {}), cm.get("danger", {}).get("worlds_any", {})
        ess = cm.get("seq_ess", {})
        lines.append(
            f"{arm:11s} | {vm['nll_pl']:7.3f} | {vm['seat_nll_bag']:6.3f} | "
            f"{vm['seat_nll_tenpai']:6.3f} | {vm['marg_l1_seat_all']:5.2f} | "
            f"{vm['marg_l1_vs_b1_all']:5.3f} | {cm.get('ms_per_root', 0.0):6.3f} | "
            f"{cm.get('worlds_per_sec', 0.0):8.0f} | {100.0 * cm.get('imh_accept_rate_mean', 0.0):5.1f} | "
            f"{100.0 * ess.get('ess_frac_mean', 0.0):5.1f} | "
            f"{cov.get('riichi_struct_wait_cov', 0.0):6.3f} | {dan.get('brier', 0.0):6.4f} | "
            f"{100.0 * cm.get('furiten_rate', 0.0):4.1f}"
        )
    pa, pl = fit_res["params"]["lpl_affine"], fit_res["params"]["lpl_linear"]
    lines.append(
        f"L_PL fit: val={fit_res['n_val']}/{fit_res['n_valid_lpl']} "
        f"(excl={fit_res['n_excluded_lpl']}, fur_rii={fit_res['n_furiten_riichi_seats']}/"
        f"{fit_res['n_riichi_seats']}) | affine=({pa['alpha_bag']:.3f},{pa['alpha_tenpai']:.3f}) | "
        f"linear=({pl['alpha_bag']:.3f},{pl['alpha_tenpai']:.3f}), "
        f"beta_ten=({pl['beta_tenpai_mean_simple']:+.3f},{pl['beta_tenpai_mean_orphan']:+.3f}) | "
        f"best={fit_res['best_calibrated']}"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `hydra3_v8.probe_joint_dfa_lpl`."""
    ap = argparse.ArgumentParser(
        description="Benchmark 3-seat Scarcity Joint DFA & L_PL calibration."
    )
    ap.add_argument("--bank", default="", help="Offline bank `.npz` (e.g. bank_mortal_2k.npz).")
    ap.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--cand-ckpt", default="", help="Frozen Hero checkpoint for B1 log-odds.")
    ap.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument("--k-samples", type=int, default=192)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--reg-l2", type=float, default=1.0e-4)
    ap.add_argument("--linear-reg-l2", type=float, default=1.0e-2)
    ap.add_argument("--max-roots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=95003)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--synthetic-roots", type=int, default=64)
    ap.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for L_PL calibration and Scarcity 3-seat proposal evaluation."""
    args, mext, t0 = build_arg_parser().parse_args(argv), _import_mext(), time.monotonic()
    if args.synthetic_smoke:
        data = build_synthetic_conserved_bank(
            int(args.synthetic_roots),
            seed=int(args.seed),
            num_threads=max(1, min(int(args.num_threads), 8)),
            mext=mext,
        )
    else:
        if not args.bank:
            raise ValueError("Pass --bank <path.npz> or --synthetic-smoke.")
        data = _load_real_bank(
            args.bank,
            cand_ckpt=str(args.cand_ckpt),
            wire_version=int(args.wire_version),
            max_roots=int(args.max_roots),
            mext=mext,
        )
    core = tuple(data[k] for k in _CORE)
    fit_res = fit_lpl_affine_and_linear_theta(
        *core,
        data["base_theta"],
        quad_ids=data.get("quad_ids"),
        b1_exp_hands=data.get("b1_exp_hands"),
        val_frac=float(args.val_frac),
        reg_l2=float(args.reg_l2),
        linear_reg_l2=float(args.linear_reg_l2),
        num_threads=int(args.num_threads),
        mext=mext,
    )
    va = fit_res["val_idx"]
    sb, cs = data.get("state_bytes"), data.get("cand_slots")
    val_meta = {
        "state_bytes": None if sb is None else [sb[int(i)] for i in va.tolist()],
        "cand_slots": None if cs is None else [cs[int(i)] for i in va.tolist()],
        **{
            k: None if data.get(k) is None else data[k][va]
            for k in ("phys_true", "red_unseen", "desc_bk", "b2_danger_probs")
        },
    }
    cov_res = eval_scarcity_proposal_coverage(
        *(a[va] for a in core),
        {k: v[va] for k, v in fit_res["theta_arms"].items()},
        base_theta=data["base_theta"][va],
        k_samples=int(args.k_samples),
        seed=int(args.seed),
        num_threads=int(args.num_threads),
        bank_meta=val_meta,
        tables_dir=str(args.tables_dir),
        wire_version=int(args.wire_version),
        mext=mext,
    )
    print(_format_table(fit_res, cov_res))
    if args.json_out:
        summary = {
            "mode": "synthetic_smoke" if args.synthetic_smoke else "bank",
            "bank": str(args.bank),
            "elapsed_s": time.monotonic() - t0,
            "proposal_val": cov_res,
            "fit": {
                k: v for k, v in fit_res.items() if k not in ("theta_arms", "train_idx", "val_idx")
            },
        }
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
