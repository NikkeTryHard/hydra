"""Core SLERP, Bone Soups, and RegMean++ tensor merge operations (MRG-3)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_MIN_ANCHOR_GEN: int = 64
DEFAULT_REGMEAN_ALPHA: float = 0.90
REGMEAN_ALPHA_MIN: float = 0.50
REGMEAN_ALPHA_MAX: float = 0.98
DEFAULT_S3_TOL: float = 1.0e-5
S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
PARENT_SHA_META_KEYS: tuple[str, ...] = (
    "parent_ckpt_sha256",
    "anchor_sha256",
    "init_actor_sha256",
    "init_ckpt_sha256",
)
SCORER_SHARED_BIAS_WEIGHTS: tuple[str, ...] = (
    "scorer.w_tile_prim",
    "scorer.w_tile_edit",
    "scorer.w_seat",
    "scorer.w_glob",
    "scorer.w_hero_seat",
    "scorer.w_cand_feat",
)


@dataclass(frozen=True)
class RegMeanLayerSpec:
    """Descriptor for one mergeable linear weight tensor in Hydra3 5m / 5m_clean."""

    weight_key: str
    bias_key: str | None = None
    layout: str = "out_in"  # "out_in" ([O, I]), "in_out" ([I, O]), or "vec_1d" ([I])
    s3_red5: bool = False
    shared_bias_group: str | None = None


def _layer_group(key: str) -> str:
    if key.startswith("layers."):
        parts = key.split(".")
        return f"layers.{parts[1]}" if len(parts) >= 2 else "layers"
    return key.split(".", 1)[0]


def _slerp_vectors_f64(
    deltas: Sequence[np.ndarray],
    weights: np.ndarray,
    *,
    karcher_iters: int = 12,
) -> np.ndarray:
    """Layerwise task-vector SLERP (M=2) or order-invariant spherical Karcher mean (M>2)."""
    shape = deltas[0].shape
    vecs = [d.astype(np.float64, copy=False).ravel() for d in deltas]
    norms = np.asarray([float(np.linalg.norm(v)) for v in vecs], dtype=np.float64)
    target_norm = float(np.dot(weights, norms))
    if target_norm <= 1.0e-30:
        return np.zeros(shape, dtype=np.float64)

    if len(vecs) == 2:
        lam = float(weights[1])
        if norms[0] <= 1.0e-30 or norms[1] <= 1.0e-30:
            return ((1.0 - lam) * vecs[0] + lam * vecs[1]).reshape(shape)
        u0 = vecs[0] / norms[0]
        u1 = vecs[1] / norms[1]
        cos_v = max(-1.0, min(1.0, float(np.dot(u0, u1))))
        omega = math.acos(cos_v)
        if omega < 1.0e-4 or omega > math.pi - 1.0e-4:
            blended = (1.0 - lam) * vecs[0] + lam * vecs[1]
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1.0e-30 and omega < 1.0e-4:
                return (blended * (target_norm / b_norm)).reshape(shape)
            return blended.reshape(shape)
        sin_o = math.sin(omega)
        c0 = math.sin((1.0 - lam) * omega) / sin_o
        c1 = math.sin(lam * omega) / sin_o
        u_mid = c0 * u0 + c1 * u1
        u_mid_norm = float(np.linalg.norm(u_mid))
        if u_mid_norm > 1.0e-30:
            u_mid = u_mid / u_mid_norm
        return (target_norm * u_mid).reshape(shape)

    active = [i for i, nr in enumerate(norms) if nr > 1.0e-30 and weights[i] > 0.0]
    if not active:
        return np.zeros(shape, dtype=np.float64)
    w_act = weights[active]
    w_act = w_act / float(np.sum(w_act))
    units = [vecs[i] / norms[i] for i in active]

    mu = sum(float(w_act[k]) * units[k] for k in range(len(active)))
    mu_norm = float(np.linalg.norm(mu))
    if mu_norm <= 1.0e-12:
        return sum(float(weights[i]) * vecs[i] for i in range(len(vecs))).reshape(shape)
    mu = mu / mu_norm

    for _ in range(karcher_iters):
        tangent = np.zeros_like(mu)
        for k, u_k in enumerate(units):
            c = max(-1.0, min(1.0, float(np.dot(mu, u_k))))
            theta = math.acos(c)
            if theta < 1.0e-7:
                continue
            scale = theta / math.sin(theta)
            tangent += float(w_act[k]) * scale * (u_k - c * mu)
        tau = float(np.linalg.norm(tangent))
        if tau < 1.0e-11:
            break
        mu = math.cos(tau) * mu + math.sin(tau) * (tangent / tau)
        mu = mu / max(float(np.linalg.norm(mu)), 1.0e-30)

    return (target_norm * mu).reshape(shape)


def merge_slerp_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    *,
    weights: Sequence[float] | None = None,
    liti_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Perform WARP layerwise task-vector SLERP / Karcher mean + LITI in FP64."""
    n = len(branch_tensors_list)
    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != (n,) or np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError(
                f"SLERP weights must be {n} finite non-negative numbers, got {weights}"
            )
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("SLERP weights sum must be positive")
        w_arr = w_arr / w_sum

    alpha = float(liti_alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"liti_alpha must be finite, got {liti_alpha}")

    merged: dict[str, np.ndarray] = {}
    for key in sorted(anchor_tensors):
        base = anchor_tensors[key].astype(np.float64, copy=False)
        deltas = [bt[key].astype(np.float64, copy=False) - base for bt in branch_tensors_list]
        d_slerp = _slerp_vectors_f64(deltas, w_arr)
        merged[key] = base + alpha * d_slerp
    return merged


def solve_bone_soup_weights(
    n_branches: int,
    *,
    beta: float = 0.70,
    target_pref: Sequence[float] | None = None,
    bone_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve Bone Soups weights lambda = (B^T)^{-1} mu and convex control B mu.

    Returns ``(lam_bone, lam_convex, B)`` in FP64.
    """
    if n_branches < 2:
        raise ValueError(f"Bone Soups requires n >= 2 branches, got {n_branches}")
    if bone_matrix is None:
        b = float(beta)
        if (not math.isfinite(b)) or not (0.0 < b <= 1.0):
            raise ValueError(f"bone_beta must be in (0, 1], got {beta}")
        if abs(b - 1.0 / float(n_branches)) < 1.0e-9:
            raise ValueError(
                f"bone_beta={b} equals 1/n ({1.0 / n_branches:.6f}); circulant matrix is singular"
            )
        off = (1.0 - b) / float(n_branches - 1)
        B = np.full((n_branches, n_branches), off, dtype=np.float64)
        np.fill_diagonal(B, b)
    else:
        B = np.asarray(bone_matrix, dtype=np.float64)
        if B.shape != (n_branches, n_branches):
            raise ValueError(f"bone_matrix shape {B.shape} != ({n_branches}, {n_branches})")
        if not np.all(np.isfinite(B)):
            raise ValueError("bone_matrix contains non-finite values")

    if target_pref is None:
        mu = np.zeros((n_branches,), dtype=np.float64)
        mu[0] = 1.0
    else:
        mu = np.asarray(target_pref, dtype=np.float64)
        if mu.shape != (n_branches,) or np.any(~np.isfinite(mu)) or np.any(mu < 0.0):
            raise ValueError(
                f"target_pref must have {n_branches} non-negative floats, got {target_pref}"
            )
        mu_sum = float(np.sum(mu))
        if mu_sum <= 0.0:
            raise ValueError("target_pref sum must be positive")
        mu = mu / mu_sum

    lam_bone = np.linalg.solve(B.T, mu)
    lam_convex = np.maximum(B @ mu, 0.0)
    lam_convex = lam_convex / max(float(np.sum(lam_convex)), 1.0e-30)
    return lam_bone, lam_convex, B


def merge_bone_tensors(
    anchor_tensors: Mapping[str, np.ndarray],
    branch_tensors_list: Sequence[Mapping[str, np.ndarray]],
    lam: np.ndarray,
    *,
    liti_alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Apply signed Bone Soups task-vector combination theta_0 + alpha * sum_i lam_i (theta_i - theta_0)."""
    alpha = float(liti_alpha)
    merged: dict[str, np.ndarray] = {}
    for key in sorted(anchor_tensors):
        base = anchor_tensors[key].astype(np.float64, copy=False)
        acc = np.zeros_like(base, dtype=np.float64)
        for idx, bt in enumerate(branch_tensors_list):
            wi = float(lam[idx])
            if wi != 0.0:
                acc += wi * (bt[key].astype(np.float64, copy=False) - base)
        merged[key] = base + alpha * acc
    return merged


def build_regmean_layer_plan(keys: Sequence[str]) -> list[RegMeanLayerSpec]:
    """Return exact topological linear-layer merge plan for Hydra3 5m / 5m_clean checkpoints."""
    key_set = set(keys)
    plan: list[RegMeanLayerSpec] = []

    def _add(
        w_key: str,
        b_key: str | None = None,
        *,
        layout: str = "out_in",
        s3_red5: bool = False,
        shared_bias_group: str | None = None,
    ) -> None:
        if w_key in key_set:
            eff_b = b_key if (b_key is not None and b_key in key_set) else None
            plan.append(
                RegMeanLayerSpec(
                    weight_key=w_key,
                    bias_key=eff_b,
                    layout=layout,
                    s3_red5=s3_red5,
                    shared_bias_group=shared_bias_group,
                )
            )

    # 1. Stem (exact 5m/5m_clean keys: stem.w, stem.w_ext, optional BoardMix)
    _add("stem.w")
    _add("stem.w_ext")
    for bm_k in (
        "stem.bm_in",
        "stem.bm_ext",
        "stem.bm_pw0",
        "stem.bm_pw1",
        "stem.bm_pw2",
        "stem.bm_pw3",
        "stem.bm_gpool",
        "stem.bm_out",
    ):
        _add(bm_k)

    # 2. EventGRU (gru_wx and gru_wh have [in, out] layout in Hydra3!)
    _add("event_gru.gru_wx", "event_gru.gru_bx", layout="in_out")
    _add("event_gru.gru_wh", "event_gru.gru_bh", layout="in_out")
    _add("event_gru.w_out_proj")

    # 3. Transformer layers in exact forward topological order (fused w_gate_up, w_down)
    layer_indices: list[int] = []
    for k in key_set:
        if k.startswith("layers.") and k.endswith(".w_qgkv"):
            mid = k[len("layers.") : -len(".w_qgkv")]
            if mid.isdigit():
                layer_indices.append(int(mid))
    for l_idx in sorted(layer_indices):
        _add(f"layers.{l_idx}.w_qgkv")
        _add(f"layers.{l_idx}.w_o")
        _add(f"layers.{l_idx}.w_gate_up")
        _add(f"layers.{l_idx}.w_down")

    # 4. EditScorer (shared additive bias scorer.b across input projections, then w_mid, w_out)
    for sc_w in SCORER_SHARED_BIAS_WEIGHTS:
        _add(sc_w, shared_bias_group="scorer.b" if "scorer.b" in key_set else None)
    _add("scorer.w_mid", "scorer.b_mid")
    _add("scorer.w_out", "scorer.b_out", layout="vec_1d")
    _add("scorer.w_q_rank4", "scorer.b_q_rank4")
    _add("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
    _add("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")

    # 5. BeliefHeads (belief.w_b1_red5 uses exact S3 3-suit Gram symmetrization)
    _add("belief.w_b1_seat")
    _add("belief.w_b1_tile")
    _add("belief.w_b1_red5", s3_red5=True)
    _add("belief.w_b2_wait", "belief.b_b2_wait")
    _add("belief.w_b2_danger", "belief.b_b2_danger")

    # 6. Auxiliary Reading / CandTarget / DrawCV37 heads
    _add("reading.w_opp_seat", "reading.b_opp_seat")
    _add("reading.w_tile_dpts", "reading.b_tile_dpts")
    _add("cand_target.w", "cand_target.b")
    _add("draw_cv37.w_ctx", "draw_cv37.b_ctx")
    _add("draw_cv37.w_tile")
    _add("draw_cv37.w_red5")
    _add("draw_cv37.w_out", "draw_cv37.b_out")

    # 7. ValueHead / ActorVH (SimBaV2 w_sb1/w_sb2 renormed post-merge)
    _add("critic.w_in", "critic.b_in")
    _add("critic.w_sb1")
    _add("critic.w_sb2")
    _add("critic.w_rank4", "critic.b_rank4")
    _add("critic.w_hlgauss", "critic.b_hlgauss")
    return plan


def shrink_gram_f64(gram: np.ndarray, alpha: float, eps_scale: float = 1.0e-6) -> np.ndarray:
    """Apply mandatory RegMean++ diagonal shrinkage + Tikhonov floor in FP64."""
    a = float(alpha)
    if not (REGMEAN_ALPHA_MIN <= a <= REGMEAN_ALPHA_MAX):
        raise ValueError(
            f"RegMean++ alpha must be in [{REGMEAN_ALPHA_MIN}, {REGMEAN_ALPHA_MAX}], got {alpha}"
        )
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Expected square 2D Gram matrix, got shape {g.shape}")
    g = 0.5 * (g + g.T)
    diag = np.diag(g)
    mean_diag = float(np.mean(np.maximum(diag, 0.0)))
    eps = float(eps_scale) * max(mean_diag, 1.0e-12)
    return a * g + (1.0 - a) * np.diag(diag) + eps * np.eye(g.shape[0], dtype=np.float64)


def _cholesky_solve_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve SPD linear system A @ X = B via FP64 Cholesky with progressive jitter fallback."""
    a64 = 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
    b64 = np.asarray(b, dtype=np.float64)
    n = a64.shape[0]
    scale = max(float(np.mean(np.abs(np.diag(a64)))), 1.0e-12)
    for jitter in (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2):
        try:
            mat = a64 if jitter == 0.0 else (a64 + (jitter * scale) * np.eye(n, dtype=np.float64))
            L = np.linalg.cholesky(mat)
            y = np.linalg.solve(L, b64)
            return np.linalg.solve(L.T, y)
        except np.linalg.LinAlgError:
            continue
    sol, *_ = np.linalg.lstsq(a64, b64, rcond=None)
    return sol


def _to_out_in_f64(arr: np.ndarray, layout: str) -> np.ndarray:
    a64 = np.asarray(arr, dtype=np.float64)
    if layout == "out_in":
        return a64
    if layout == "in_out":
        return a64.T
    if layout == "vec_1d":
        return a64.reshape(1, -1)
    raise ValueError(f"Unsupported linear layout {layout!r}")


def _from_out_in_f64(arr_oi: np.ndarray, layout: str) -> np.ndarray:
    if layout == "out_in":
        return arr_oi
    if layout == "in_out":
        return arr_oi.T
    if layout == "vec_1d":
        return arr_oi.reshape(-1)
    raise ValueError(f"Unsupported linear layout {layout!r}")


def regmean_merge_linear_f64(
    weights_list: Sequence[np.ndarray],
    grams_list: Sequence[np.ndarray],
    omega: Sequence[float],
    *,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
    layout: str = "out_in",
    biases_list: Sequence[np.ndarray] | None = None,
    means_list: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Closed-form FP64 RegMean++ merge for one linear layer with exact mean-shift bias alignment."""
    k = len(weights_list)
    if len(grams_list) != k or len(omega) != k:
        raise ValueError("weights_list, grams_list, and omega must have identical length")
    w_norm = np.asarray(omega, dtype=np.float64)
    w_norm = w_norm / float(np.sum(w_norm))

    w_oi_list = [_to_out_in_f64(w, layout) for w in weights_list]
    d_out, d_in = w_oi_list[0].shape
    lhs = np.zeros((d_in, d_in), dtype=np.float64)
    rhs = np.zeros((d_in, d_out), dtype=np.float64)
    for i in range(k):
        g_tilde = shrink_gram_f64(grams_list[i], alpha)
        if g_tilde.shape != (d_in, d_in):
            raise ValueError(f"Gram shape {g_tilde.shape} != expected ({d_in}, {d_in})")
        wi = float(w_norm[i])
        lhs += wi * g_tilde
        rhs += wi * (g_tilde @ w_oi_list[i].T)

    w_m_oi = _cholesky_solve_f64(lhs, rhs).T
    w_m = _from_out_in_f64(w_m_oi, layout)

    b_m: np.ndarray | None = None
    if biases_list is not None:
        b_m = np.zeros_like(biases_list[0], dtype=np.float64)
        for i in range(k):
            wi = float(w_norm[i])
            bi = np.asarray(biases_list[i], dtype=np.float64)
            if means_list is not None:
                mu_i = np.asarray(means_list[i], dtype=np.float64).reshape(d_in)
                shift = (w_oi_list[i] - w_m_oi) @ mu_i
                b_m += wi * (bi + shift.reshape(bi.shape))
            else:
                b_m += wi * bi
    return w_m, b_m


def regmean_merge_s3_red5_f64(
    weights_list: Sequence[np.ndarray],
    suit_grams_list: Sequence[np.ndarray],
    omega: Sequence[float],
    *,
    alpha: float = DEFAULT_REGMEAN_ALPHA,
) -> np.ndarray:
    """S3-symmetrized RegMean++ merge for ``belief.w_b1_red5`` ([3*R, W]).

    Sums the 3 red-5 suit Grams (G_0m + G_0p + G_0s) per branch BEFORE shrinkage and FP64
    Cholesky so the merged weight is automatically 100% S3-equivariant with zero projection loss.
    """
    k = len(weights_list)
    if len(suit_grams_list) != k or len(omega) != k:
        raise ValueError("weights_list, suit_grams_list, and omega must have identical length")
    w_norm = np.asarray(omega, dtype=np.float64)
    w_norm = w_norm / float(np.sum(w_norm))

    first = np.asarray(weights_list[0], dtype=np.float64)
    if first.ndim != 2 or first.shape[0] % 3 != 0:
        raise ValueError(f"Expected belief.w_b1_red5 shape [3*R, W], got {first.shape}")
    r_dim = first.shape[0] // 3
    w_dim = first.shape[1]

    lhs = np.zeros((w_dim, w_dim), dtype=np.float64)
    rhs = np.zeros((w_dim, r_dim), dtype=np.float64)
    for i in range(k):
        g_raw = np.asarray(suit_grams_list[i], dtype=np.float64)
        if g_raw.ndim == 3 and g_raw.shape == (3, w_dim, w_dim):
            g_sym = g_raw[0] + g_raw[1] + g_raw[2]
        elif g_raw.ndim == 2 and g_raw.shape == (w_dim, w_dim):
            g_sym = g_raw
        else:
            raise ValueError(
                f"Expected suit Grams [3, {w_dim}, {w_dim}] or [{w_dim}, {w_dim}], got {g_raw.shape}"
            )
        g_tilde = shrink_gram_f64(g_sym, alpha)
        w_suits = np.asarray(weights_list[i], dtype=np.float64).reshape(3, r_dim, w_dim)
        w_bar = np.mean(w_suits, axis=0)
        wi = float(w_norm[i])
        lhs += wi * g_tilde
        rhs += wi * (g_tilde @ w_bar.T)

    w_shared = _cholesky_solve_f64(lhs, rhs).T  # [R, W]
    return np.broadcast_to(w_shared[None, :, :], (3, r_dim, w_dim)).reshape(3 * r_dim, w_dim).copy()
