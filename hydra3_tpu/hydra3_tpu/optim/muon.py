"""MuonV72 / Pion High-Pass Newton-Schulz orthogonalization and Region-A step."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax

from ..config import PION_PROMO, PION_SUPP, POLAR_EXPRESS_5, V72ModelConfig, V72RlConfig
from ..safetensors_io import ParamsDict
from .grad_utils import (
    OptState,
    _is_tied_core_layer_key,
    _is_zero_grad_wd_gated_key,
    _simbav2_row_l2_proj,
    is_simbav2_row_unit,
    param_allows_wd,
)


def _ns_wide(
    X: jax.Array,
    *,
    ns_mode: str = "polar_express",
    ns_iters: int = 5,
    bf16_ns: bool = False,
    pion_kp: int = 2,
    pion_ks: int = 3,
) -> jax.Array:
    """5-step Newton-Schulz orthogonalization / Pion High-Pass NS for wide/square X [m, n], m <= n."""
    if ns_mode == "pion":
        # Strictly Promotion-then-Suppression (P-then-S, arXiv:2605.19282 Eqs. 7-8)
        coeffs: tuple[tuple[float, float, float], ...] = (PION_PROMO,) * int(pion_kp) + (
            PION_SUPP,
        ) * int(pion_ks)
        total_iters = len(coeffs)
    else:
        coeffs = POLAR_EXPRESS_5 if ns_iters >= 5 else ((3.4445, -4.7750, 2.0315),) * ns_iters
        total_iters = int(ns_iters)
    dot_prec = lax.Precision.DEFAULT if bf16_ns else lax.Precision.HIGHEST
    for k in range(total_iters):
        a, b, c = coeffs[min(k, len(coeffs) - 1)]
        X_in = X.astype(jnp.bfloat16) if bf16_ns else X
        A = lax.dot_general(
            X_in,
            X_in,
            (((1,), (1,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )  # [m, m]
        A_in = A.astype(jnp.bfloat16) if bf16_ns else A
        A2 = lax.dot_general(
            A_in,
            A_in,
            (((1,), (0,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )
        B = b * A + c * A2
        B_in = B.astype(jnp.bfloat16) if bf16_ns else B
        BX = lax.dot_general(
            B_in,
            X_in,
            (((1,), (0,)), ((), ())),
            precision=dot_prec,
            preferred_element_type=jnp.float32,
        )
        X = BX if a == 0.0 else (a * X_in.astype(jnp.float32) + BX)
        if bf16_ns:
            X = X.astype(jnp.bfloat16)
    return X.astype(jnp.float32)


def _polar_express_5_wide(X: jax.Array, *, ns_iters: int = 5, bf16_ns: bool = False) -> jax.Array:
    """5-step Polar Express orthogonalization for wide/square matrix X of shape [m, n], m <= n."""
    return _ns_wide(X, ns_mode="polar_express", ns_iters=ns_iters, bf16_ns=bf16_ns)


def _muon_step_slices_batch(
    W_batch: jax.Array,  # [S, m, n] f32
    G_batch: jax.Array,  # [S, m, n] f32
    M_batch: jax.Array,  # [S, m, n] f32
    *,
    lr_muon: jax.Array,
    muon_wd: float,
    beta1: float,
    ns_iters: int,
    rms_scale: float,
    bf16_ns: bool,
    cautious_wd: bool,
    skip_nf: jax.Array,
    ns_mode: str = "polar_express",
    pion_kp: int = 2,
    pion_ks: int = 3,
    enable_hyperball: bool = False,
    hyperball_lr_scale: float = 1.0,
    is_simbav2_row_unit: bool = False,
    R_batch: jax.Array
    | None = None,  # [S] f32 snapshotted Soft-Hyperball radii (0 => capture once)
    lr_mult_batch: jax.Array | None = None,  # optional [S] f32 per-slice LR multiplier
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Batched vmapped MuonV72 / Pion High-Pass NS (+ optional Soft-Hyperball) over S slices of shape (m, n)."""
    del (
        hyperball_lr_scale
    )  # P0-04: unified CUDA Soft-Hyperball step scale = 1.0 (no 0.2*sqrt(n) skew)
    S, m, n = W_batch.shape
    tall = m > n
    eff_rms_scale = float(rms_scale) * math.sqrt(float(max(m, n)))
    kappa = 1.01 if (ns_mode == "pion" or ns_iters >= 5) else 1.0
    R_in = (
        R_batch.astype(jnp.float32) if R_batch is not None else jnp.zeros((S,), dtype=jnp.float32)
    )
    lr_m_in = (
        lr_mult_batch.astype(jnp.float32)
        if lr_mult_batch is not None
        else jnp.ones((S,), dtype=jnp.float32)
    )

    def _one_slice(
        W: jax.Array,
        G: jax.Array,
        M: jax.Array,
        R_stored: jax.Array,
        lr_mult_s: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        lr_s = lr_muon * lr_mult_s
        # EMA-weighted Nesterov momentum (opt_muon_v72.cu:144-146)
        M_new = beta1 * M + (1.0 - beta1) * G
        x0_raw = beta1 * M_new + (1.0 - beta1) * G
        s_g = jnp.sum(G * G)
        s_x = jnp.sum(x0_raw * x0_raw)
        has_grad = s_g > 0.0
        frob = jnp.where(has_grad, jnp.sqrt(jnp.maximum(s_x, 0.0)), 0.0)
        inv_frob = jnp.where(has_grad & (frob > 1.0e-12), 1.0 / (kappa * frob + 1.0e-7), 0.0)
        X0 = x0_raw * inv_frob
        if bf16_ns:
            X0 = X0.astype(jnp.bfloat16)
        if tall:
            X5 = _ns_wide(
                jnp.swapaxes(X0, 0, 1),
                ns_mode=ns_mode,
                ns_iters=ns_iters,
                bf16_ns=bf16_ns,
                pion_kp=pion_kp,
                pion_ks=pion_ks,
            )
            X5 = jnp.swapaxes(X5, 0, 1)
        else:
            X5 = _ns_wide(
                X0,
                ns_mode=ns_mode,
                ns_iters=ns_iters,
                bf16_ns=bf16_ns,
                pion_kp=pion_kp,
                pion_ks=pion_ks,
            )
        if enable_hyperball and (not is_simbav2_row_unit):
            # v7.2.1 Soft-Hyperball (floor = 1.0, wd = 0.0, snapshotted non-drifting R_l):
            # Capture R_l ONCE on the first active Hyperball step (never Gen 0 when delayed)
            # and reuse R_stored verbatim on every subsequent step so FP32 rounding never drifts.
            cur_r = jnp.sqrt(jnp.maximum(jnp.sum(W * W), 1.0e-12))
            R = jnp.where(R_stored > 0.0, R_stored, cur_r)
            u_frob = jnp.sqrt(jnp.maximum(jnp.sum(X5 * X5), 0.0))
            u_hat = jnp.where(has_grad & (u_frob > 1.0e-12), X5 / jnp.maximum(u_frob, 1.0), 0.0)
            W_tilde = W - (lr_s * R) * u_hat
            wt_norm = jnp.sqrt(jnp.maximum(jnp.sum(W_tilde * W_tilde), 1.0e-12))
            W_upd = jnp.where(has_grad, W_tilde * (R / wt_norm), W)
            R_new = jnp.where(skip_nf, R_stored, R)
        elif enable_hyperball and is_simbav2_row_unit:
            # Row-wise tangent projection on SimBaV2 unit-sphere rows (Muown, exact / ||W[r]||^2)
            # unified with Soft-Hyperball floor = 1.0, snapshotted R_l, and zero WD.
            w_row_sq = jnp.maximum(jnp.sum(W * W, axis=-1, keepdims=True), 1.0e-12)
            x_tan = X5 - (jnp.sum(X5 * W, axis=-1, keepdims=True) / w_row_sq) * W
            cur_r = jnp.sqrt(jnp.maximum(jnp.sum(W * W), 1.0e-12))
            R = jnp.where(R_stored > 0.0, R_stored, cur_r)
            u_frob = jnp.sqrt(jnp.maximum(jnp.sum(x_tan * x_tan), 0.0))
            u_hat = jnp.where(has_grad & (u_frob > 1.0e-12), x_tan / jnp.maximum(u_frob, 1.0), 0.0)
            W_upd = jnp.where(has_grad, W - (lr_s * R) * u_hat, W)
            R_new = jnp.where(skip_nf, R_stored, R)
        else:
            u = jnp.where(has_grad, X5 * eff_rms_scale, 0.0)
            if (not is_simbav2_row_unit) and (muon_wd > 0.0):
                wd_cond = (u * W > 0.0) if cautious_wd else has_grad
                wd_term = jnp.where(wd_cond, lr_s * muon_wd * W, 0.0)
            else:
                wd_term = 0.0
            W_upd = W - lr_s * u - wd_term
            R_new = R_stored
        return (
            jnp.where(skip_nf, W, W_upd),
            jnp.where(skip_nf, M, M_new),
            R_new,
        )

    return jax.vmap(_one_slice)(W_batch, G_batch, M_batch, R_in, lr_m_in)


def _pion_s1_spectral_guard_batch(
    W_batch: jax.Array,  # [K, m, n] f32
    *,
    lr_eff: jax.Array,
    beta: float,
) -> jax.Array:
    """Stateless 2-step power-iteration leading-singular-value shrinkage toward isotropic spectrum.

    Contracts only the excess leading singular value `max(sigma_1 - sigma_rms, 0)` along the rank-1
    top singular subspace `u @ v^T`, strictly shrinking `s_1` on spiky matrices while leaving all
    bulk singular values (`sigma_2..sigma_r`) and `eRank` intact, with zero extra optimizer state.
    """
    _, m, n = W_batch.shape
    inv_sqrt_r = jnp.float32(1.0 / math.sqrt(float(min(m, n))))
    step_scale = jnp.minimum(lr_eff.astype(jnp.float32) * jnp.float32(beta), jnp.float32(0.5))

    def _norm_vec(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        nrm = jnp.sqrt(jnp.maximum(jnp.sum(x * x), 0.0))
        safe = jnp.maximum(nrm, jnp.float32(1.0e-12))
        return jnp.where(nrm > 1.0e-12, x / safe, jnp.float32(0.0)), nrm

    def _one_mat(W: jax.Array) -> jax.Array:
        wf = W.astype(jnp.float32)
        # Initialize deterministically from the maximum-L2-norm column so symmetric/zero-sum
        # leading singular vectors never cancel out on step 0.
        col_sq = jnp.sum(wf * wf, axis=0)
        j_max = jnp.argmax(col_sq)
        u, _ = _norm_vec(wf[:, j_max])

        v, _ = _norm_vec(
            lax.dot_general(wf, u, (((0,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        u, _ = _norm_vec(
            lax.dot_general(wf, v, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        v, _ = _norm_vec(
            lax.dot_general(wf, u, (((0,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )
        u, sigma_1 = _norm_vec(
            lax.dot_general(wf, v, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST)
        )

        frob = jnp.sqrt(jnp.maximum(jnp.sum(wf * wf), 0.0))
        sigma_rms = frob * inv_sqrt_r
        excess = jnp.maximum(sigma_1 - sigma_rms, jnp.float32(0.0))
        return wf - (step_scale * excess) * jnp.outer(u, v)

    return jax.vmap(_one_mat)(W_batch)


def _region_a_phase(
    new_params: ParamsDict,
    new_muon_m: ParamsDict,
    base_params: ParamsDict,
    clipped_grads: ParamsDict,
    opt_state: OptState,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    slices_map: dict[str, int],
    *,
    lr: jax.Array,
    eff_mode: str,
    hb_active: bool,
    eff_reset_muon_m: jax.Array | None,
    eff_ra_ramp: jax.Array,
    muon_wd: float | None,
    use_cautious_wd: bool,
    has_nf: jax.Array,
    use_gpa: bool,
    v73_mult_active: bool,
    eff_v73_mult: float | jax.Array,
    core_mult_active: bool,
    eff_core_mult: float,
    use_l2_init: bool,
    l2_init_params: ParamsDict | None,
    l2_wd_j: jax.Array | None,
) -> ParamsDict | None:
    # 2. Region A — Stacked vmapped Pion High-Pass NS (Per-Head Pion(2,3) + Whole-Matrix Pion(3,2))
    #    or Polar Express-5 MuonV72 (+ optional Soft-Hyperball with snapshotted R_l).
    is_pion = eff_mode == "pion"
    H = cfg.heads
    d_head = cfg.head_dim
    eff_ra_ratio = (
        float(getattr(rl_cfg, "hyperball_muon_lr_ratio", rl_cfg.muon_lr_ratio))
        if hb_active
        else float(rl_cfg.muon_lr_ratio)
    )
    lr_muon = lr * jnp.float32(eff_ra_ratio) * eff_ra_ramp
    eff_muon_wd = (
        0.0 if hb_active else (float(rl_cfg.muon_wd) if muon_wd is None else float(muon_wd))
    )
    # Group key: (m, n, ns_mode, kp, ks, col_sliced, is_simbav2)
    groups: dict[tuple[int, int, str, int, int, bool, bool], list[tuple[str, int]]] = {}
    for k, n_sl in slices_map.items():
        rows, cols = base_params[k].shape
        is_sb = is_simbav2_row_unit(k)
        if is_pion and k.endswith(".w_qgkv"):
            # Per-head row-sliced [4*H, 64, W] -> Pion(2, 3) (arXiv:2605.19282)
            g_key = (d_head, cols, "pion", 2, 3, False, False)
            groups.setdefault(g_key, []).append((k, 4 * H))
        elif is_pion and k.endswith(".w_o"):
            # CRITICAL LAYOUT: w_o is [out=W, in=H*64], so head h occupies COLUMNS h*64..(h+1)*64!
            # Column-slice via (W, H, 64) -> transpose(1,0,2) = (H, W, 64) -> Pion(2, 3) -> transpose back!
            g_key = (rows, d_head, "pion", 2, 3, True, False)
            groups.setdefault(g_key, []).append((k, H))
        elif is_pion:
            # Whole-matrix FFN / EditScorer / Critic -> Pion(3, 2) (zero vanishing-cliff risk!)
            g_key = (rows // n_sl, cols, "pion", 3, 2, False, is_sb)
            groups.setdefault(g_key, []).append((k, n_sl))
        else:
            g_key = (rows // n_sl, cols, "polar_express", 0, 0, False, is_sb)
            groups.setdefault(g_key, []).append((k, n_sl))

    hb_r_out: ParamsDict | None = {} if hb_active else None
    for (m, n, ns_m, kp, ks, col_sl, is_sb), entries in groups.items():
        w_list, g_list, m_list, r_list, lm_list = [], [], [], [], []
        counts: list[tuple[str, int, tuple[int, int]]] = []
        has_lr_mult_in_group = (
            v73_mult_active and any(k == "scorer.w_hero_seat" for k, _ in entries)
        ) or (core_mult_active and any(_is_tied_core_layer_key(k, cfg) for k, _ in entries))
        for k, n_sl in entries:
            orig_shape = base_params[k].shape
            if col_sl:
                w_list.append(jnp.transpose(base_params[k].reshape(m, n_sl, n), (1, 0, 2)))
                g_list.append(jnp.transpose(clipped_grads[k].reshape(m, n_sl, n), (1, 0, 2)))
                m_list.append(jnp.transpose(opt_state.muon_m[k].reshape(m, n_sl, n), (1, 0, 2)))
            else:
                w_list.append(base_params[k].reshape(n_sl, m, n))
                g_list.append(clipped_grads[k].reshape(n_sl, m, n))
                m_list.append(opt_state.muon_m[k].reshape(n_sl, m, n))
            if hb_active:
                if (
                    opt_state.hyperball_r is not None
                    and k in opt_state.hyperball_r
                    and opt_state.hyperball_r[k].shape == (n_sl,)
                ):
                    r_list.append(opt_state.hyperball_r[k].astype(jnp.float32))
                else:
                    r_list.append(jnp.zeros((n_sl,), dtype=jnp.float32))
            if has_lr_mult_in_group:
                if v73_mult_active and k == "scorer.w_hero_seat":
                    lm_list.append(jnp.full((n_sl,), jnp.asarray(eff_v73_mult, dtype=jnp.float32)))
                elif core_mult_active and _is_tied_core_layer_key(k, cfg):
                    lm_list.append(jnp.full((n_sl,), jnp.float32(eff_core_mult)))
                else:
                    lm_list.append(jnp.ones((n_sl,), dtype=jnp.float32))
            counts.append((k, n_sl, orig_shape))
        W_b = jnp.concatenate(w_list, axis=0)
        G_b = jnp.concatenate(g_list, axis=0)
        M_b = jnp.concatenate(m_list, axis=0)
        if eff_reset_muon_m is not None:
            M_b = jnp.where(eff_reset_muon_m, jnp.float32(0.0), M_b)
        R_b = jnp.concatenate(r_list, axis=0) if hb_active else None
        LM_b = jnp.concatenate(lm_list, axis=0) if has_lr_mult_in_group else None
        W_out, M_out, R_out = _muon_step_slices_batch(
            W_b,
            G_b,
            M_b,
            lr_muon=lr_muon,
            muon_wd=eff_muon_wd,
            beta1=rl_cfg.muon_beta1,
            ns_iters=rl_cfg.muon_ns_iters,
            rms_scale=rl_cfg.muon_rms_scale,
            bf16_ns=rl_cfg.muon_bf16_ns,
            cautious_wd=use_cautious_wd,
            skip_nf=has_nf,
            ns_mode=ns_m,
            pion_kp=kp,
            pion_ks=ks,
            enable_hyperball=hb_active,
            is_simbav2_row_unit=is_sb,
            R_batch=R_b,
            lr_mult_batch=LM_b,
        )
        offset = 0
        for k, n_sl, orig_shape in counts:
            w_sl = W_out[offset : offset + n_sl]
            m_sl = M_out[offset : offset + n_sl]
            if col_sl:
                new_params[k] = jnp.transpose(w_sl, (1, 0, 2)).reshape(orig_shape)
                new_muon_m[k] = jnp.transpose(m_sl, (1, 0, 2)).reshape(orig_shape)
            else:
                new_params[k] = w_sl.reshape(orig_shape)
                new_muon_m[k] = m_sl.reshape(orig_shape)
            if hb_r_out is not None:
                hb_r_out[k] = R_out[offset : offset + n_sl]
            offset += n_sl

    # 2a. Decoupled L2-Init regularization on Region A (exempts SimBaV2 w_sb1/2 & non-WD keys)
    if use_l2_init and (l2_init_params is not None) and (l2_wd_j is not None):
        for k in slices_map:
            if param_allows_wd(k) and (not is_simbav2_row_unit(k)) and (k in l2_init_params):
                if v73_mult_active and k == "scorer.w_hero_seat":
                    lr_k_ra = lr_muon * jnp.asarray(eff_v73_mult, dtype=jnp.float32)
                elif core_mult_active and _is_tied_core_layer_key(k, cfg):
                    lr_k_ra = lr_muon * jnp.float32(eff_core_mult)
                else:
                    lr_k_ra = lr_muon
                w_old_f = base_params[k].astype(jnp.float32)
                w_init_f = l2_init_params[k].astype(jnp.float32)
                l2_step_ra = (lr_k_ra * l2_wd_j) * (w_old_f - w_init_f)
                if _is_zero_grad_wd_gated_key(k):
                    l2_step_ra = jnp.where(
                        jnp.any(clipped_grads[k] != 0.0), l2_step_ra, jnp.float32(0.0)
                    )
                w_dec = new_params[k].astype(jnp.float32) - l2_step_ra
                new_params[k] = jnp.where(
                    has_nf, base_params[k], w_dec.astype(base_params[k].dtype)
                )

    # 2b. Mild stateless s_1 spectral guard on Region-A w_o and w_down matrices (0.0 => exact no-op)
    s1_beta = float(getattr(rl_cfg, "pion_s1_guard_beta", 0.0))
    if (s1_beta > 0.0) and (not hb_active):
        s1_groups: dict[tuple[int, int], list[str]] = {}
        for k in slices_map:
            if k.endswith((".w_o", ".w_down")) and (k in new_params):
                s1_groups.setdefault(tuple(int(d) for d in new_params[k].shape), []).append(k)
        for s1_keys in s1_groups.values():
            w_stack = jnp.stack([new_params[k] for k in s1_keys], axis=0)
            w_guarded = _pion_s1_spectral_guard_batch(w_stack, lr_eff=lr_muon, beta=s1_beta)
            for idx_k, k in enumerate(s1_keys):
                new_params[k] = jnp.where(has_nf, base_params[k], w_guarded[idx_k])

    # 3. SimBaV2 per-row unit-sphere L2 projection on critic.w_sb1 and critic.w_sb2
    if not use_gpa:
        for sb_key in ("critic.w_sb1", "critic.w_sb2"):
            if sb_key in new_params:
                new_params[sb_key] = jnp.where(
                    has_nf,
                    base_params[sb_key],
                    _simbav2_row_l2_proj(new_params[sb_key], eps=cfg.rms_eps),
                )

    return hb_r_out
