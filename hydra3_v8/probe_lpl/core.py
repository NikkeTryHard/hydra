"""Core L_PL calibration helpers for 3-seat Scarcity Joint DFA proposals."""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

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
    root = Path(__file__).resolve().parents[2]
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
