"""Soft Entropy Balancing weights and config-override loading helpers."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8.blind_fork.common import _DISC_KINDS, decode_world_physics_masks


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
