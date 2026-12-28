"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import erf

from .config import (
    HL_GAUSS_MAX,
    HL_GAUSS_MIN,
    HL_GAUSS_SIGMA,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
    hlgauss_bin_edges,
    supports_vertical_vmem_backbone,
)
from .model import (
    ParamsDict,
    _apply_cand_direct_post_vmem,
    _apply_chi_geom_emb,
    _decode_chi_geom_onehot,
    _decode_edit_desc,
    _fn_accepts_kwarg,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _pack_shared_scorer_table,
    _per_tile_readout_dispatch,
    assignment4x4_perm24_and_marginals,
    b1_cd1_fused_kl_loss,
    backbone_forward,
    cand_target_head_forward,
    draw_cv37_forward,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    extract_chosen_sc_mid_act,
    forward_model,
    privq_tql_attn_entropy_probe,
    reading_target_heads_forward,
    reading_target_heads_forward_sb,
    softmax_rank4_st,
)
from .s3_symmetry import sanitize_tok_pub_s3
from .single_interv import compute_balanced_gate_delta_hat, compute_rb_gate_surrogate
from .tpu_buffers import solve_vr2_ridge_by_profile  # noqa: F401
from .vgrp_h3grp2 import ranks4_to_perm_index


class SingleIntervActorBatch(NamedTuple):
    """Per-microbatch Single-Intervention Pure-V PPO tensors (Report #5 §§3.3, 5.4)."""

    w_traj: jax.Array  # [B] f32 segment importance weight W_T
    w_prefix: jax.Array  # [B] f32 prefix importance weight W_{t-1}
    psi_rb: jax.Array  # [B] f32 Rao-Blackwellized gate responsibility psi_t
    gate_g01_u8: jax.Array  # [B, 32] u8 semantic gate map (0=OUT, 1=G0, 2=G1)
    ret_term: jax.Array  # [B] f32 return target for delta_hat_term = ret_term - v_state
    v_state: jax.Array  # [B] f32 action-independent state baseline V(s_t)
    cat_id_i8: jax.Array  # [B] i8 semantic gate category (-1 or 0..3)


# Static-shape ragged segment primitives (cand_game_id == B is padding bucket)


def segment_log_softmax(
    logits: jax.Array, cand_game_id: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """Static-shape segment log-softmax & probs over [max_TC] candidates."""
    B = batch_size
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    logits_f = logits.astype(jnp.float32)
    masked = jnp.where(valid, logits_f, -1.0e30)
    m = jax.ops.segment_max(masked, g, num_segments=B + 1)
    shifted = jnp.where(valid, logits_f - m[g], -1.0e30)
    e = jnp.where(valid, jnp.exp(shifted), 0.0)
    s = jax.ops.segment_sum(e, g, num_segments=B + 1)
    log_z = m + jnp.log(jnp.maximum(s, 1.0e-30))
    logp = jnp.where(valid, logits_f - log_z[g], -1.0e30)
    p = jnp.where(valid, e / jnp.maximum(s[g], 1.0e-30), 0.0)
    return logp, p


def sample_gumbel_actions(
    rng_key: jax.Array,
    logits: jax.Array,
    cand_game_id: jax.Array,
    cand_offsets: jax.Array,
    legal_counts: jax.Array,
    batch_size: int,
    *,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Independent Threefry Gumbel-Max sampling (zero XOR reuse, open (0, 1) uniform).

    Returns:
      chosen_local: [B] int32 (0..lc_b - 1)
      chosen_flat:  [B] int32 (cand_offsets[b] + chosen_local[b])
      logp_all:     [max_TC] f32 (exact behavior log-probs at sampling temperature)
      chosen_logp:  [B] f32
    """
    B = batch_size
    M = logits.shape[0]
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    scaled = (
        logits.astype(jnp.float32) / float(temperature)
        if temperature != 1.0
        else logits.astype(jnp.float32)
    )
    logp, _ = segment_log_softmax(scaled, g, B)

    # Strictly open (0, 1) uniform to avoid log(0) / infinite Gumbel
    u = jax.random.uniform(
        rng_key, shape=(M,), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid, logp + gumbel, -1.0e30)

    # Segment argmax via max + tie-broken index recovery
    best_val = jax.ops.segment_max(noisy, g, num_segments=B + 1)
    is_best = valid & (noisy >= best_val[g] - 1.0e-7)
    idx_ar = jnp.arange(M, dtype=jnp.int32)
    # Pick minimum index achieving max (deterministic tie-break)
    cand_idx = jnp.where(is_best, idx_ar, M)
    chosen_flat = jax.ops.segment_min(cand_idx, g, num_segments=B + 1)[:B]
    chosen_flat = jnp.where(chosen_flat >= M, cand_offsets.astype(jnp.int32), chosen_flat)
    chosen_local = jnp.clip(
        chosen_flat - cand_offsets.astype(jnp.int32),
        0,
        jnp.maximum(legal_counts.astype(jnp.int32) - 1, 0),
    )
    chosen_flat = cand_offsets.astype(jnp.int32) + chosen_local
    chosen_logp = logp[chosen_flat]
    return chosen_local, chosen_flat, logp, chosen_logp


def sample_gumbel_actions_dense_bk(
    rng_key: jax.Array,
    logits_bk: jax.Array,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array,
    *,
    temperature: float = 1.0,
    compute_chosen_logp: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-SparseCore dense [B, 32] Gumbel-Max sampling (NO segment_max/sum/min!).

    When `compute_chosen_logp=False`, skips the `[B, 32]` gather for `chosen_logp` and
    returns `zeros([B], f32)` (0 gather ops in lowered HLO; identical `chosen_local`).

    Returns:
      chosen_local: [B] int32 (0..lc_b - 1)
      chosen_flat:  [B] int32 (cand_offsets[b] + chosen_local[b], or chosen_local if cand_offsets is None)
      logp_bk:      [B, 32] f32 (exact behavior log-probs at sampling temperature)
      chosen_logp:  [B] f32 (zeros when `compute_chosen_logp=False`)
    """
    B, K_MAX = logits_bk.shape
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, None]

    scaled = (
        logits_bk.astype(jnp.float32) / float(temperature)
        if temperature != 1.0
        else logits_bk.astype(jnp.float32)
    )
    masked = jnp.where(valid_bk, scaled, -1.0e30)
    logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked, axis=-1), -1.0e30)

    u = jax.random.uniform(
        rng_key, shape=(B, K_MAX), dtype=jnp.float32, minval=1.0e-7, maxval=1.0 - 1.0e-7
    )
    gumbel = -jnp.log(-jnp.log(u))
    noisy = jnp.where(valid_bk, logp_bk + gumbel, -1.0e30)
    chosen_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
    chosen_local = jnp.clip(chosen_local, 0, jnp.maximum(lc_i32 - 1, 0))
    chosen_flat = (
        cand_offsets.astype(jnp.int32) + chosen_local if cand_offsets is not None else chosen_local
    )
    chosen_logp = (
        logp_bk[jnp.arange(B, dtype=jnp.int32), chosen_local]
        if compute_chosen_logp
        else jnp.zeros((B,), dtype=jnp.float32)
    )
    return chosen_local, chosen_flat, logp_bk, chosen_logp


# 21-bin HL-Gauss & ValueHead / BeliefHead losses


def hlgauss_target_probs(targets: jax.Array) -> jax.Array:
    """Exact truncated-Gaussian CDF targets on [-24000, +24000], sigma=1800, 21 bins."""
    edges = hlgauss_bin_edges()  # [22]
    y = jnp.clip(targets.astype(jnp.float32), HL_GAUSS_MIN, HL_GAUSS_MAX)[:, None]  # [B, 1]
    inv_s = (1.0 / math.sqrt(2.0)) / max(HL_GAUSS_SIGMA, 1.0e-6)
    phi = 0.5 * (1.0 + erf((edges[None, :] - y) * inv_s))  # [B, 22]
    denom = jnp.maximum(phi[:, -1:] - phi[:, :1], 1.0e-7)
    probs = jnp.maximum(phi[:, 1:] - phi[:, :-1], 0.0) / denom
    return probs  # [B, 21]


def hlgauss_ce_loss(
    logits: jax.Array, targets: jax.Array, mask: jax.Array | None = None
) -> jax.Array:
    """Exact masked HL-Gauss CE (v8_simbav2_hlgauss.cu:264-316)."""
    p_tgt = hlgauss_target_probs(targets)
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_row = -jnp.sum(p_tgt * log_p, axis=-1)  # [B]
    if mask is None:
        return jnp.mean(per_row)
    w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    inv_denom = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot, 1.0e-30), 0.0)
    return jnp.sum(w * per_row) * inv_denom


def _decode_probs_f32_sg(probs: jax.Array, *, uniform_val: float) -> jax.Array:
    """Decode f32/bf16/u16 teacher probability array, stop_gradient, and renormalize safely."""
    raw = lax.stop_gradient(
        lax.bitcast_convert_type(probs, jnp.bfloat16).astype(jnp.float32)
        if probs.dtype == jnp.uint16
        else probs.astype(jnp.float32)
    )
    pos = jnp.maximum(raw, jnp.float32(0.0))
    psum = jnp.sum(pos, axis=-1, keepdims=True)
    return jnp.where(
        psum > 1.0e-6,
        pos / jnp.maximum(psum, jnp.float32(1.0e-30)),
        jnp.float32(uniform_val),
    )


def hlgauss_soft_blend_ce_loss(
    logits: jax.Array,
    targets: jax.Array,
    priv_hlg_probs: jax.Array | None,
    mask: jax.Array | None,
    beta: jax.Array | float,
) -> jax.Array:
    """ABC-2 masked HL-Gauss CE blending MC targets with detached PrivV_ema 21-bin probs.

    Strictly preserves `mask` (e.g. `hlgauss_mask * hero_f`) so truncated kyokus and non-hero rows
    receive exact 0.0 loss and gradient even at beta=0.5..1.0.
    """
    p_mc = hlgauss_target_probs(targets)
    beta_f = jnp.clip(jnp.asarray(beta, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    if priv_hlg_probs is not None:
        p_priv = _decode_probs_f32_sg(priv_hlg_probs, uniform_val=1.0 / float(p_mc.shape[-1]))
        p_tgt = (jnp.float32(1.0) - beta_f) * p_mc + beta_f * p_priv
    else:
        p_tgt = p_mc
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_row = -jnp.sum(p_tgt * log_p, axis=-1)  # [B]
    if mask is None:
        return jnp.mean(per_row)
    w = jnp.maximum(mask.astype(jnp.float32), jnp.float32(0.0))
    w_tot = jnp.sum(w)
    inv_denom = jnp.where(
        w_tot > 0.0, jnp.float32(1.0) / jnp.maximum(w_tot, jnp.float32(1.0e-30)), jnp.float32(0.0)
    )
    return jnp.sum(jnp.where(w > 0.0, w * per_row, jnp.float32(0.0))) * inv_denom


PERM24_LOSS_SCALE: float = math.log(4.0) / math.log(24.0)


def rank4_soft_ce_loss(logits: jax.Array, soft_targets: jax.Array) -> jax.Array:
    """Exact 4-seat simultaneous rank4 soft-CE normalized by active seat count (CUDA parity)."""
    # logits: [B, 4, 4], soft_targets: [B, 4, 4]
    qsum = jnp.sum(soft_targets.astype(jnp.float32), axis=-1, keepdims=True)
    active = qsum > 0.5
    q = jnp.where(active, soft_targets.astype(jnp.float32) / jnp.maximum(qsum, 1.0e-30), 0.0)
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_seat = -jnp.sum(q * log_p, axis=-1)
    active_m = active[..., 0]
    n_active = jnp.maximum(jnp.sum(active_m.astype(jnp.float32)), 1.0)
    return jnp.sum(jnp.where(active_m, per_seat, 0.0)) / n_active


def critic_perm24_ce_loss(
    rank4_logits: jax.Array,
    perm24_logits: jax.Array,
    rank4_targets: jax.Array,
) -> jax.Array:
    """Exact 24-perm joint terminal CE on exact permutation rows with marginal soft-CE fallback.

    Exact permutation rows (`100%` of `tv_ring` uniform terminal rows) have 4 active one-hot seat
    rows forming a valid bijection of `{0, 1, 2, 3}` and use `-log_softmax(perm24_logits)[b, pi]`
    scaled by `PERM24_LOSS_SCALE = ln(4) / ln(24) ~= 0.436208`. This matches BOTH the uniform
    loss (`ln(4) = 1.3863`, `1.000x`) and uniform logit gradient L2 norm (`0.4270` vs `0.4330`,
    `0.986x`) of 4-seat mean `rank4_soft_ce_loss`, keeping `rank4_weight`, `hlgauss_weight`,
    `max_grad_norm`, and mixed exact/soft batches seamlessly calibrated. Non-exact soft rows
    fall back cleanly to marginal soft-CE on `rank4_logits`, and all-zero held-out rows contribute
    exact `0.0` loss and gradient.
    """
    tgt_f = rank4_targets.astype(jnp.float32)  # [B, 4, 4]
    row_sum = jnp.sum(tgt_f, axis=-1)  # [B, 4]
    row_max = jnp.max(tgt_f, axis=-1)  # [B, 4]
    row_min = jnp.min(tgt_f, axis=-1)  # [B, 4]
    ranks4 = jnp.argmax(tgt_f, axis=-1).astype(jnp.int32)  # [B, 4]
    col_counts = jnp.sum(jax.nn.one_hot(ranks4, 4, dtype=jnp.int32), axis=-2)  # [B, 4]

    all_rows_onehot = jnp.all(
        (row_max > 0.999) & (row_min >= -1.0e-5) & (jnp.abs(row_sum - 1.0) < 1.0e-3),
        axis=-1,
    )
    is_bijection = jnp.all(col_counts == 1, axis=-1)
    is_exact_perm = all_rows_onehot & is_bijection  # [B] bool

    perm_idx = ranks4_to_perm_index(ranks4)  # [B] int32 in 0..23
    perm_idx_safe = jnp.clip(jnp.where(is_exact_perm, perm_idx, 0), 0, 23)
    log_q24 = jax.nn.log_softmax(perm24_logits.astype(jnp.float32), axis=-1)  # [B, 24]
    ce_24 = -jnp.take_along_axis(log_q24, perm_idx_safe[:, None], axis=-1)[:, 0]  # [B]
    exact_row_loss = jnp.float32(PERM24_LOSS_SCALE) * ce_24  # [B]

    soft_active = (~is_exact_perm[:, None]) & (row_sum > 0.5)  # [B, 4]
    q_soft = jnp.where(
        soft_active[..., None],
        tgt_f / jnp.maximum(row_sum[..., None], 1.0e-30),
        0.0,
    )
    log_p4 = jax.nn.log_softmax(rank4_logits.astype(jnp.float32), axis=-1)  # [B, 4, 4]
    per_seat_soft = -jnp.sum(q_soft * log_p4, axis=-1)  # [B, 4]

    exact_sum = jnp.sum(jnp.where(is_exact_perm, jnp.float32(4.0) * exact_row_loss, 0.0))
    soft_sum = jnp.sum(jnp.where(soft_active, per_seat_soft, 0.0))
    n_active_seats = jnp.float32(4.0) * jnp.sum(is_exact_perm.astype(jnp.float32)) + jnp.sum(
        soft_active.astype(jnp.float32)
    )
    return (exact_sum + soft_sum) / jnp.maximum(n_active_seats, jnp.float32(1.0))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _assign4x4_ds_nll_per_row(
    a_logits: jax.Array,
    m_tgt: jax.Array,
    scale: float,
) -> jax.Array:
    """Per-row exact 4x4 assignment-family NLL `scale * (logsumexp(s_24) - <A_c, M_tgt>)`."""
    a_c, s_24, _, _ = assignment4x4_perm24_and_marginals(a_logits)
    max_s = lax.stop_gradient(jnp.max(s_24, axis=-1))
    shifted_log_z = jnp.log(jnp.sum(jnp.exp(s_24 - max_s[..., None]), axis=-1))
    row_dots = jnp.sum(a_c * m_tgt.astype(jnp.float32), axis=-1)
    target_score = ((row_dots[..., 0] + row_dots[..., 1]) + row_dots[..., 2]) + row_dots[..., 3]
    return jnp.float32(scale) * jnp.maximum(
        jnp.float32(0.0), shifted_log_z + (max_s - target_score)
    )


def _assign4x4_ds_nll_per_row_fwd(
    a_logits: jax.Array,
    m_tgt: jax.Array,
    scale: float,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    a_c, s_24, _, marginals = assignment4x4_perm24_and_marginals(a_logits)
    max_s = lax.stop_gradient(jnp.max(s_24, axis=-1))
    shifted_log_z = jnp.log(jnp.sum(jnp.exp(s_24 - max_s[..., None]), axis=-1))
    m_f = m_tgt.astype(jnp.float32)
    row_dots = jnp.sum(a_c * m_f, axis=-1)
    target_score = ((row_dots[..., 0] + row_dots[..., 1]) + row_dots[..., 2]) + row_dots[..., 3]
    loss = jnp.float32(scale) * jnp.maximum(
        jnp.float32(0.0), shifted_log_z + (max_s - target_score)
    )
    return loss, (marginals, m_f, jnp.empty((0,), dtype=a_logits.dtype))


def _assign4x4_ds_nll_per_row_bwd(
    scale: float,
    res: tuple[jax.Array, jax.Array, jax.Array],
    g_loss: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    marginals, m_f, a_dt = res
    # Exact analytical gradient `scale * (M_A - M_tgt)`, gauge-projected so exact row/col
    # orthogonality holds even under tiny FP32 drift in `m_f`.
    diff = marginals - m_f
    diff_c = (
        diff
        - jnp.mean(diff, axis=-1, keepdims=True)
        - jnp.mean(diff, axis=-2, keepdims=True)
        + jnp.mean(diff, axis=(-2, -1), keepdims=True)
    )
    g_a = (g_loss.astype(jnp.float32)[..., None, None] * jnp.float32(scale) * diff_c).astype(
        a_dt.dtype
    )
    return g_a, jnp.zeros_like(m_f)


_assign4x4_ds_nll_per_row.defvjp(_assign4x4_ds_nll_per_row_fwd, _assign4x4_ds_nll_per_row_bwd)


def critic_assign4x4_ce_loss(
    A_logits: jax.Array,
    rank4_targets: jax.Array,
    *,
    scale: float = 0.25,
) -> jax.Array:
    """Exact 4x4 assignment-family structured NLL with analytical `custom_vjp` (Lean 4 Thm 90).

    - Masks out all-zero rows (`sum(|rank4_targets|) <= 1e-6`) with exact 0.0 loss and 0.0 grad.
    - For doubly-stochastic rows (`|sum_r M[i,r] - 1| < 1e-4` and `|sum_i M[i,r] - 1| < 1e-4`,
      covering 100% of exact terminal permutations and doubly-stochastic soft targets): computes
      `scale * (logsumexp(s_24) - <A_c, M_tgt>)` with exact analytical `custom_vjp` gradient
      `scale * (M_A - M_tgt)` (zero autograd through `log(clip(M))`, exact gauge orthogonality).
    - For any non-doubly-stochastic soft target rows: falls back cleanly to marginal soft-CE
      `rank4_soft_ce_loss(log(clip(M_A, 1e-7, 1.0)), M_tgt)`.
    - Default `scale=0.25` matches 4-seat-mean `rank4_soft_ce_loss` gradient norm `1.000x` at A=0.
    """
    a_f = A_logits.astype(jnp.float32)
    tgt_f = lax.stop_gradient(rank4_targets.astype(jnp.float32))
    row_sum = jnp.sum(tgt_f, axis=-1)
    col_sum = jnp.sum(tgt_f, axis=-2)
    row_valid = jnp.sum(jnp.abs(tgt_f), axis=(-2, -1)) > 1.0e-6
    is_ds = (
        row_valid
        & jnp.all(tgt_f >= -1.0e-5, axis=(-2, -1))
        & jnp.all(jnp.abs(row_sum - 1.0) < 1.0e-4, axis=-1)
        & jnp.all(jnp.abs(col_sum - 1.0) < 1.0e-4, axis=-1)
    )

    a_ds = jnp.where(is_ds[..., None, None], a_f, jnp.float32(0.0))
    m_ds = jnp.where(is_ds[..., None, None], tgt_f, jnp.float32(0.25))
    ds_row_loss = _assign4x4_ds_nll_per_row(a_ds, m_ds, float(scale))

    soft_active = (~is_ds[..., None]) & row_valid[..., None] & (row_sum > 0.5)
    has_soft_row = jnp.any(soft_active, axis=-1)
    a_soft = jnp.where(has_soft_row[..., None, None], a_f, jnp.float32(0.0))
    _, _, _, marg_soft = assignment4x4_perm24_and_marginals(a_soft)
    log_p4_soft = jax.nn.log_softmax(jnp.log(jnp.clip(marg_soft, 1.0e-7, 1.0)), axis=-1)
    q_soft = jnp.where(
        soft_active[..., None],
        tgt_f / jnp.maximum(row_sum[..., None], 1.0e-30),
        jnp.float32(0.0),
    )
    per_seat_soft = -jnp.sum(q_soft * log_p4_soft, axis=-1)

    ds_sum = jnp.sum(jnp.where(is_ds, jnp.float32(4.0) * ds_row_loss, jnp.float32(0.0)))
    soft_sum = jnp.sum(jnp.where(soft_active, per_seat_soft, jnp.float32(0.0)))
    n_active_seats = jnp.float32(4.0) * jnp.sum(is_ds.astype(jnp.float32)) + jnp.sum(
        soft_active.astype(jnp.float32)
    )
    return (ds_sum + soft_sum) / jnp.maximum(n_active_seats, jnp.float32(1.0))


def rank4_soft_blend_ce_loss(
    logits: jax.Array,
    soft_targets: jax.Array,
    priv_v_rank4_probs: jax.Array | None,
    hero_mask: jax.Array,
    beta: jax.Array | float,
) -> jax.Array:
    """ABC-2 4-seat rank4 soft-CE with mandatory pre-blend `valid_rk4` mask (Wave-3 BUG-ABC2-2).

    Computes `valid_rk4 = hero_b[:, None] & (sum(soft_targets, -1) > 0.5)` strictly BEFORE
    blending with `priv_v_rank4_probs`, guaranteeing held-out 1/8 TV lanes and non-hero rows
    stay strictly 0.0 even at beta=0.5 or 1.0.
    """
    tgt_f = soft_targets.astype(jnp.float32)
    qsum = jnp.sum(tgt_f, axis=-1, keepdims=True)
    hero_b = hero_mask.astype(jnp.bool_)
    valid_rk4 = hero_b[:, None] & (qsum[..., 0] > 0.5)
    q_base = jnp.where(
        valid_rk4[..., None],
        tgt_f / jnp.maximum(qsum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    beta_f = jnp.clip(jnp.asarray(beta, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    if priv_v_rank4_probs is not None:
        p_priv = _decode_probs_f32_sg(priv_v_rank4_probs, uniform_val=0.25)
        q_blend = (jnp.float32(1.0) - beta_f) * q_base + beta_f * p_priv
        q_eff = jnp.where(valid_rk4[..., None], q_blend, jnp.float32(0.0))
    else:
        q_eff = q_base
    log_p = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    per_seat = -jnp.sum(q_eff * log_p, axis=-1)
    n_active = jnp.maximum(jnp.sum(valid_rk4.astype(jnp.float32)), jnp.float32(1.0))
    return jnp.sum(jnp.where(valid_rk4, per_seat, jnp.float32(0.0))) / n_active


def actor_qpub_rank4_distill_loss(
    qpub_logits: jax.Array,
    priv_q_rank4_probs: jax.Array,
    p_old: jax.Array,
    valid_mask: jax.Array,
    active_b: jax.Array,
    *,
    mode: str = "beh_p0",
    p0: float = 0.05,
    ch_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    qpub_active: jax.Array | bool = True,
) -> jax.Array:
    """ABC-1b on-policy Q_pub_rank4 soft-CE distillation from detached `privq_ema`.

    Supports both dense `[B, 32, 4]` and ragged `[TC, 4]` layouts, and both `"beh_p0"`
    (`w_k = pi_old * min(1, pi_old / p0)` normalized over legal actions) and `"taken_only"`
    (`1{k == ch_local}`), strictly weighted by `active_b = hero_b & (lc >= 2)` and `qpub_active`.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm == "behavior_pi_old":
        mode_norm = "beh_p0"
    if mode_norm not in ("beh_p0", "taken_only"):
        raise ValueError(f"Unsupported actor_qpub_mode={mode!r}; expected 'beh_p0' or 'taken_only'")

    gate = jnp.clip(jnp.asarray(qpub_active, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    log_qp = jax.nn.log_softmax(qpub_logits.astype(jnp.float32), axis=-1)
    p_priv = _decode_probs_f32_sg(priv_q_rank4_probs, uniform_val=0.25)
    p_old_sg = lax.stop_gradient(p_old.astype(jnp.float32))
    act_b = active_b.astype(jnp.bool_)
    n_act = jnp.maximum(jnp.sum(act_b.astype(jnp.float32)), jnp.float32(1.0))

    if qpub_logits.ndim == 3:
        if p_priv.ndim == 2:
            assert ch_mask is not None
            p_priv = jnp.where(ch_mask[..., None], p_priv[:, None, :], jnp.float32(0.25))
        ce_bk = -jnp.sum(p_priv * log_qp, axis=-1)
        if mode_norm == "beh_p0":
            p0_f = float(p0)
            if p0_f > 0.0:
                w_raw = jnp.where(
                    valid_mask,
                    p_old_sg * jnp.minimum(jnp.float32(1.0), p_old_sg / jnp.float32(p0_f)),
                    jnp.float32(0.0),
                )
            else:
                w_raw = jnp.where(valid_mask, p_old_sg, jnp.float32(0.0))
            w_sum = jnp.sum(w_raw, axis=-1, keepdims=True)
            w_k = jnp.where(
                valid_mask & (w_sum > 1.0e-12),
                w_raw / jnp.maximum(w_sum, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
        else:
            assert ch_mask is not None
            w_k = jnp.where(valid_mask & ch_mask, jnp.float32(1.0), jnp.float32(0.0))
        row_ce = jnp.sum(w_k * ce_bk, axis=-1)
        return gate * (jnp.sum(jnp.where(act_b, row_ce, jnp.float32(0.0))) / n_act)

    assert cand_game_id is not None and batch_size is not None
    B = int(batch_size)
    g = cand_game_id.astype(jnp.int32)
    g_safe = jnp.minimum(g, max(B - 1, 0))
    ce_c = -jnp.sum(p_priv * log_qp, axis=-1)
    if mode_norm == "beh_p0":
        p0_f = float(p0)
        if p0_f > 0.0:
            w_raw_c = jnp.where(
                valid_mask,
                p_old_sg * jnp.minimum(jnp.float32(1.0), p_old_sg / jnp.float32(p0_f)),
                jnp.float32(0.0),
            )
        else:
            w_raw_c = jnp.where(valid_mask, p_old_sg, jnp.float32(0.0))
        w_sum_b = jax.ops.segment_sum(w_raw_c, g, num_segments=B + 1)[:B]
        w_sum_g = w_sum_b[g_safe]
        w_c = jnp.where(
            valid_mask & (w_sum_g > 1.0e-12),
            w_raw_c / jnp.maximum(w_sum_g, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
    else:
        assert ch_mask is not None
        w_c = jnp.where(valid_mask & ch_mask, jnp.float32(1.0), jnp.float32(0.0))
    row_ce = jax.ops.segment_sum(jnp.where(valid_mask, w_c * ce_c, 0.0), g, num_segments=B + 1)[:B]
    return gate * (jnp.sum(jnp.where(act_b, row_ce, jnp.float32(0.0))) / n_act)


def _gather_seat4_f32(arr_b4: jax.Array, m_s_bool: jax.Array) -> jax.Array:
    """Pure-VPU zero-gather seat select on `[B, 4]` f32 (0-ULP bit-exact and NaN-safe)."""
    return jnp.sum(jnp.where(m_s_bool, arr_b4, jnp.float32(0.0)), axis=1)


def _barrel_left_roll_axis1_4(arr_b4x: jax.Array, s_i32: jax.Array) -> jax.Array:
    """Pure-VPU 2-stage barrel left-roll on `[B, 4, 4]` along axis 1 by `(s_i32 & 3)` (0 gather).

    Computes `out[b, r, :] = arr_b4x[b, (s_i32[b] + r) & 3, :]` using static slice/concatenate
    plus 2 VPU selects so XLA never emits `gather` or SparseCore `gather_offload_custom_fusion`.
    """
    rot1 = jnp.where(
        ((s_i32 & 1) != 0)[:, None, None],
        jnp.concatenate([arr_b4x[:, 1:, :], arr_b4x[:, :1, :]], axis=1),
        arr_b4x,
    )
    return jnp.where(
        ((s_i32 & 2) != 0)[:, None, None],
        jnp.concatenate([rot1[:, 2:, :], rot1[:, :2, :]], axis=1),
        rot1,
    )


def _barrel_right_roll_last4(arr_x4: jax.Array, s_i32: jax.Array) -> jax.Array:
    """Pure-VPU 2-stage barrel right-roll along last axis (len 4) by `(s_i32 & 3)` (0 gather).

    Computes `out[..., a] = arr_x4[..., (a - s_i32[...]) & 3]` using static slice/concatenate
    plus 2 VPU selects with zero dynamic gather ops.
    """
    rot1 = jnp.where(
        ((s_i32 & 1) != 0)[..., None],
        jnp.concatenate([arr_x4[..., 3:4], arr_x4[..., 0:3]], axis=-1),
        arr_x4,
    )
    return jnp.where(
        ((s_i32 & 2) != 0)[..., None],
        jnp.concatenate([rot1[..., 2:4], rot1[..., 0:2]], axis=-1),
        rot1,
    )


def compute_draw_cv37_trace(
    d_hat_b37_4: jax.Array,
    obs_tile37_b: jax.Array,
    u37_b37: jax.Array,
    draw_seat_b: jax.Array,
    draw_valid_b: jax.Array,
    *,
    actor_seat_b: jax.Array | None = None,
) -> jax.Array:
    """Compute exact zero-mean DrawCV-37 shift `Delta_draw [..., 4]`.

    For each valid draw `(draw_valid_b != 0, |U_k| > 0, 0 <= obs_tile37 < 37, 0 <= draw_seat < 4)`:
      `c_hat = d_hat[..., X_k, :] - sum_{t=0}^{36} (U_k[t] / |U_k|) * d_hat[..., t, :]`
    Returns exact `0.0` wherever invalid. When `actor_seat_b` is provided, rotates `c_hat` from
    `actor_seat_b`-relative seats into absolute 4-seat order `(0..3)` cleanly.
    """
    d_f = d_hat_b37_4.astype(jnp.float32)
    obs_i32 = obs_tile37_b.astype(jnp.int32)
    seat_i32 = draw_seat_b.astype(jnp.int32)
    u37_f = jnp.maximum(u37_b37.astype(jnp.float32), jnp.float32(0.0))
    u_sum = jnp.sum(u37_f, axis=-1)
    valid = (
        (draw_valid_b.astype(jnp.float32) > 0.5)
        & (u_sum > 0.5)
        & (obs_i32 >= 0)
        & (obs_i32 < 37)
        & (seat_i32 >= 0)
        & (seat_i32 < 4)
    )
    p37 = jnp.where(
        (u_sum > 0.5)[..., None],
        u37_f / jnp.maximum(u_sum[..., None], jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    d_mean = jnp.sum(p37[..., None] * d_f, axis=-2)
    obs_safe = jnp.clip(obs_i32, 0, 36)
    obs_oh = jax.nn.one_hot(obs_safe, 37, dtype=jnp.float32)
    d_obs = jnp.sum(obs_oh[..., None] * d_f, axis=-2)
    delta = jnp.where(valid[..., None], d_obs - d_mean, jnp.float32(0.0))
    if actor_seat_b is not None:
        s_act = actor_seat_b.astype(jnp.int32) & 3
        delta = _barrel_right_roll_last4(delta, s_act)
    return delta


def split_draw_cv37_own_opp(
    delta_draw_abs_4: jax.Array,
    draw_seat: jax.Array,
) -> jax.Array:
    """Split absolute-seat `Delta_draw [..., 4]` into `[..., 4, 2]` `(own_draw, opp_draw)` channels."""
    d_f = delta_draw_abs_4.astype(jnp.float32)
    s_i32 = draw_seat.astype(jnp.int32)
    seat_ar = jnp.arange(4, dtype=jnp.int32)
    is_own = seat_ar == (s_i32 & 3)[..., None]
    valid_s = (s_i32 >= 0) & (s_i32 < 4)
    own_ch = jnp.where(valid_s[..., None] & is_own, d_f, jnp.float32(0.0))
    opp_ch = jnp.where(valid_s[..., None] & (~is_own), d_f, jnp.float32(0.0))
    return jnp.stack([own_ch, opp_ch], axis=-1)


def draw_cv37_centered_mse_loss(
    d_hat_b37_4: jax.Array,
    obs_tile37_b: jax.Array,
    u37_b37: jax.Array,
    draw_seat_b: jax.Array,
    draw_valid_b: jax.Array,
    target_dv4_b4: jax.Array,
    *,
    gauge_weight: float = 0.0,
) -> jax.Array:
    """Exact centered MSE loss for detached DrawCV-37 head (gauge-invariant when gauge_weight=0).

    Computes `0.5 * mean((c_hat - target_dv4)^2)` over all valid draw ticks where
    `c_hat = d_hat[b, X_k, :] - E_{t ~ U_k}[d_hat[b, t, :]]`. Adding any per-sample constant
    shift `c(b)` to `d_hat[b, :, :]` leaves `c_hat`, the loss, and its gradient identical.
    """
    obs_i32 = obs_tile37_b.astype(jnp.int32)
    seat_i32 = draw_seat_b.astype(jnp.int32)
    u37_f = jnp.maximum(u37_b37.astype(jnp.float32), jnp.float32(0.0))
    u_sum = jnp.sum(u37_f, axis=-1)
    valid = (
        (draw_valid_b.astype(jnp.float32) > 0.5)
        & (u_sum > 0.5)
        & (obs_i32 >= 0)
        & (obs_i32 < 37)
        & (seat_i32 >= 0)
        & (seat_i32 < 4)
    )
    c_hat = compute_draw_cv37_trace(d_hat_b37_4, obs_tile37_b, u37_b37, draw_seat_b, draw_valid_b)
    tgt = lax.stop_gradient(target_dv4_b4.astype(jnp.float32))
    sq_err = jnp.mean((c_hat - tgt) ** 2, axis=-1)
    w = valid.astype(jnp.float32)
    w_sum = jnp.sum(w)
    loss = jnp.where(
        w_sum > 0.0,
        jnp.float32(0.5)
        * jnp.sum(jnp.where(valid, sq_err, jnp.float32(0.0)))
        / jnp.maximum(w_sum, jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    gw = float(gauge_weight)
    if gw > 0.0:
        p37 = jnp.where(
            (u_sum > 0.5)[..., None],
            u37_f / jnp.maximum(u_sum[..., None], jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        d_mean = jnp.sum(p37[..., None] * d_hat_b37_4.astype(jnp.float32), axis=-2)
        g_pen = jnp.where(
            w_sum > 0.0,
            jnp.float32(0.5)
            * jnp.sum(jnp.where(valid, jnp.mean(d_mean * d_mean, axis=-1), jnp.float32(0.0)))
            / jnp.maximum(w_sum, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        loss = loss + jnp.float32(gw) * g_pen
    return loss


def build_otb_phi_state_11(
    *,
    desc_bk_tb: jax.Array,
    legal_counts_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    v_state_tb: jax.Array | None = None,
    wall_rem_tb: jax.Array | None = None,
    is_dealer_tb: jax.Array | None = None,
    any_opp_rii_tb: jax.Array | None = None,
    cstar_cat: jax.Array | None = None,
    alpha_q: jax.Array | float = 0.0,
) -> jax.Array:
    """Build strictly A_t-independent 11-col OTB state/Kuba baseline features `[T, B, 11]`.

    Columns: `[1, 1_{cat=0..3}, V_exp, V_state - V_exp, wall_rem/70, 1_dealer, 1_{opp_rii}, phi_kuba]`.
    Every feature depends solely on `(w_t, pi_old(.|o_t), Q_priv(w_t, .))`, never on `A_t`.
    """
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]
    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), jnp.float32(0.0))
    z_old = jnp.sum(p_raw, axis=-1, keepdims=True)
    p_old = jnp.where(
        valid_bk,
        jnp.where(z_old > 1.0e-7, p_raw / jnp.maximum(z_old, jnp.float32(1.0e-30)), p_raw),
        jnp.float32(0.0),
    )
    q_f = q_priv_tb.astype(jnp.float32)
    v_exp = jnp.sum(p_old * q_f, axis=-1)
    p2 = p_old * p_old
    s2 = jnp.sum(p2, axis=-1)
    e2 = jnp.sum(p2 * q_f, axis=-1)
    one_m_s2 = jnp.float32(1.0) - s2
    b_kuba = jnp.where(
        one_m_s2 > 1.0e-4,
        ((jnp.float32(1.0) + s2) * v_exp - jnp.float32(2.0) * e2)
        / jnp.maximum(one_m_s2, jnp.float32(1.0e-4)),
        v_exp,
    )
    kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
    has_rii = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
    has_mld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
    has_dsc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
    cat = jnp.where(has_rii, 1, jnp.where(has_mld, 2, jnp.where(has_dsc, 0, 3)))
    cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32)
    aq_f = jnp.asarray(alpha_q, dtype=jnp.float32)
    if cstar_cat is not None:
        w_q = jnp.minimum(aq_f, cstar_cat.astype(jnp.float32)[cat])
    else:
        w_q = aq_f
    phi_kuba = (jnp.float32(1.0) - w_q) * (b_kuba - v_exp)
    ones = jnp.ones_like(v_exp)
    v_diff = (
        (v_state_tb.astype(jnp.float32) - v_exp)
        if v_state_tb is not None
        else jnp.zeros_like(v_exp)
    )
    w_rem = (
        wall_rem_tb.astype(jnp.float32) / jnp.float32(70.0)
        if wall_rem_tb is not None
        else jnp.zeros_like(v_exp)
    )
    dlr = is_dealer_tb.astype(jnp.float32) if is_dealer_tb is not None else jnp.zeros_like(v_exp)
    opp_r = (
        any_opp_rii_tb.astype(jnp.float32) if any_opp_rii_tb is not None else jnp.zeros_like(v_exp)
    )
    return lax.stop_gradient(
        jnp.concatenate(
            [
                ones[..., None],
                cat_oh,
                v_exp[..., None],
                v_diff[..., None],
                w_rem[..., None],
                dlr[..., None],
                opp_r[..., None],
                phi_kuba[..., None],
            ],
            axis=-1,
        )
    )


def unpack_b2_bits(mask_u32_pair: jax.Array) -> jax.Array:
    """Unpack little-endian uint32 [B, 3, 2] (lo=bits 0..31, hi=bits 32..33) into [B, 3, 34] f32.

    Avoids JAX's default uint64 -> uint32 truncation (which would otherwise drop bits 32-33!).
    """
    if mask_u32_pair.ndim == 2:
        # Backward compatibility if uint64 [B, 3] is passed with x64 enabled
        bits = jnp.arange(34, dtype=mask_u32_pair.dtype)[None, None, :]
        return (((mask_u32_pair[..., None] >> bits) & 1) != 0).astype(jnp.float32)
    lo = mask_u32_pair[..., 0].astype(jnp.uint32)
    hi = mask_u32_pair[..., 1].astype(jnp.uint32)
    bits32 = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    bits2 = jnp.arange(2, dtype=jnp.uint32)[None, None, :]
    b_lo = (((lo[..., None] >> bits32) & jnp.uint32(1)) != 0).astype(jnp.float32)
    b_hi = (((hi[..., None] >> bits2) & jnp.uint32(1)) != 0).astype(jnp.float32)
    return jnp.concatenate([b_lo, b_hi], axis=-1)


def bce_with_logits_mean(
    logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array | None = None,
    pos_weight: float = 1.0,
) -> jax.Array:
    """Exact elementwise BCE-with-logits mean over [B, 3, 34] (with optional [B] hero mask & pos_weight)."""
    x = logits.astype(jnp.float32)
    y = targets.astype(jnp.float32)
    pw = float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        loss = jnp.maximum(x, 0.0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))
    else:
        log1p_exp = jnp.log1p(jnp.exp(-jnp.abs(x)))
        neg_log_p = jnp.maximum(-x, 0.0) + log1p_exp
        neg_log_1mp = jnp.maximum(x, 0.0) + log1p_exp
        loss = (jnp.float32(pw) * y) * neg_log_p + (jnp.float32(1.0) - y) * neg_log_1mp
    if mask is None:
        return jnp.mean(loss)
    w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    denom_scale = float(loss.shape[1] * loss.shape[2])
    inv_denom = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot * denom_scale, 1.0e-30), 0.0)
    return jnp.sum(loss * w[:, None, None]) * inv_denom


# Exact 4-seat Semi-MDP GAE & Fan-Farina Q-Boosting (v72_rl_ops.cu:540-762)

_GRP_MAGIC: bytes = b"H3GRP1\x00\x00"
_GRP2_MAGIC: bytes = b"H3GRP2\x00\x00"
_GRP_PERMS24: np.ndarray = np.array(
    [
        (0, 1, 2, 3),
        (0, 1, 3, 2),
        (0, 2, 1, 3),
        (0, 2, 3, 1),
        (0, 3, 1, 2),
        (0, 3, 2, 1),
        (1, 0, 2, 3),
        (1, 0, 3, 2),
        (1, 2, 0, 3),
        (1, 2, 3, 0),
        (1, 3, 0, 2),
        (1, 3, 2, 0),
        (2, 0, 1, 3),
        (2, 0, 3, 1),
        (2, 1, 0, 3),
        (2, 1, 3, 0),
        (2, 3, 0, 1),
        (2, 3, 1, 0),
        (3, 0, 1, 2),
        (3, 0, 2, 1),
        (3, 1, 0, 2),
        (3, 1, 2, 0),
        (3, 2, 0, 1),
        (3, 2, 1, 0),
    ],
    dtype=np.int32,
)
_GRP_PERM_MARG: np.ndarray = np.zeros((24, 4, 4), dtype=np.float32)
for _pi in range(24):
    for _rk in range(4):
        _GRP_PERM_MARG[_pi, int(_GRP_PERMS24[_pi, _rk]), _rk] = 1.0


class H3GrpOracle:
    """Stationary kyoku-end V_GRP 24-perm GRU oracle (exact H3GRP1 binary parity with v71_grp_markov.cpp).

    Evaluates strictly on public post-kyoku scoreboard `(scores[4], round, honba, kyotaku, init_dealer)`
    with ZERO private-hand inputs, enabling stationary inter-kyoku GAE truncation and leak-free
    post-kyoku fork valuation.
    """

    def __init__(self, ckpt_path: str | Path | None = None) -> None:
        self.ckpt_path = str(ckpt_path) if ckpt_path else ""
        self.hidden: int = 0
        self.layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        self._h3grp2_params: dict[str, Any] | None = None
        if ckpt_path:
            self._load_vgrp(Path(ckpt_path))

    @property
    def has_neural_model(self) -> bool:
        return self._h3grp2_params is not None or (
            self.head_w is not None and self.head_b is not None and len(self.layers) > 0
        )

    def _load_vgrp(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) >= 8 and raw[:8] == _GRP2_MAGIC:
            from .vgrp_h3grp2 import load_h3grp2_bin

            p = load_h3grp2_bin(path)
            # Store pure-NumPy FP32 copies so variable-N kyoku batches execute on CPU in <0.3ms
            # with zero per-gen TPU XLA recompilation!
            self._h3grp2_params = {
                "w1_t": np.asarray(p.w1, dtype=np.float32).T.copy(),
                "b1": np.asarray(p.b1, dtype=np.float32).copy(),
                "w2_t": np.asarray(p.w2, dtype=np.float32).T.copy(),
                "b2": np.asarray(p.b2, dtype=np.float32).copy(),
                "w3_t": np.asarray(p.w3, dtype=np.float32).T.copy(),
                "b3": np.asarray(p.b3, dtype=np.float32).copy(),
            }
            return
        self._load_h3grp1(path)

    def _load_h3grp1(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) < 24 or raw[:8] != _GRP_MAGIC:
            raise ValueError(f"Invalid H3GRP1 binary header in {path}")
        in_dim, hidden, num_layers, out_dim = struct.unpack_from("<4I", raw, 8)
        if (
            in_dim != 7
            or out_dim != 24
            or num_layers < 1
            or num_layers > 8
            or hidden < 1
            or hidden > 512
        ):
            raise ValueError(
                f"Unsupported H3GRP1 dims in {path}: {(in_dim, hidden, num_layers, out_dim)}"
            )
        off = 24
        layers: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        gates = 3 * hidden
        for l_idx in range(num_layers):
            in_sz = in_dim if l_idx == 0 else hidden

            def _take(n: int) -> np.ndarray:
                nonlocal off
                end = off + n * 4
                if end > len(raw):
                    raise ValueError(f"Truncated H3GRP1 payload in {path}")
                arr = np.frombuffer(raw, dtype="<f4", count=n, offset=off).astype(
                    np.float32, copy=True
                )
                off = end
                return arr

            w_ih = _take(gates * in_sz).reshape(gates, in_sz)
            w_hh = _take(gates * hidden).reshape(gates, hidden)
            b_ih = _take(gates)
            b_hh = _take(gates)
            layers.append((w_ih, w_hh, b_ih, b_hh))

        n_hw = out_dim * hidden
        head_w = (
            np.frombuffer(raw, dtype="<f4", count=n_hw, offset=off)
            .astype(np.float32, copy=True)
            .reshape(out_dim, hidden)
        )
        off += n_hw * 4
        head_b = np.frombuffer(raw, dtype="<f4", count=out_dim, offset=off).astype(
            np.float32, copy=True
        )
        off += out_dim * 4
        if off != len(raw):
            raise ValueError(f"Trailing bytes in H3GRP1 binary {path}: {len(raw) - off}")
        self.hidden = int(hidden)
        self.layers = layers
        self.head_w = head_w
        self.head_b = head_b

    def predict_marginals_batch(
        self,
        scores4_pts: np.ndarray,  # [N, 4] f32/i32 raw points (e.g. 25000)
        round_ids: np.ndarray,  # [N] i32 grand_kyoku (0..15)
        honbas: np.ndarray,  # [N] i32
        kyotakus: np.ndarray,  # [N] i32
        init_dealers: np.ndarray,  # [N] i32 (0..3, seat with initial East-1 wind)
        *,
        round_limit: int = 7,
        west_round_enabled: bool = True,
        tobi_enabled: bool = True,
    ) -> np.ndarray:
        """Return doubly-stochastic `[N, 4, 4]` float32 placement matrix `P[n, phys_seat, rank]`."""
        sc = np.asarray(scores4_pts, dtype=np.float32)
        N = int(sc.shape[0])
        if N == 0:
            return np.zeros((0, 4, 4), dtype=np.float32)
        rnd = np.asarray(round_ids, dtype=np.float32).reshape(N)
        hnb = np.asarray(honbas, dtype=np.float32).reshape(N)
        kyo = np.asarray(kyotakus, dtype=np.float32).reshape(N)
        idlr = np.asarray(init_dealers, dtype=np.int32).reshape(N) & 3
        rl_i = int(round_limit)
        max_gk = rl_i + (4 if west_round_enabled else 0)

        # Map physical seats -> initial East-1 wind slots: iw[phys] = (phys - init_dealer) & 3
        n_ar = np.arange(N, dtype=np.int32)[:, None]
        phys_for_iw = (idlr[:, None] + np.arange(4, dtype=np.int32)[None, :]) & 3  # [N, 4]
        iw_scores = sc[n_ar, phys_for_iw]  # [N, 4]

        if self._h3grp2_params is not None:
            # Pure-NumPy FP32 H3GRP2 MLP forward (<0.3ms for N=1000, zero TPU XLA recompiles!)
            gp = self._h3grp2_params
            gk_i = np.rint(rnd).astype(np.int32)
            x25 = np.zeros((N, 25), dtype=np.float32)
            x25[:, 0] = rnd * (1.0 / 12.0)
            x25[:, 1] = hnb * (1.0 / 8.0)
            x25[:, 2] = kyo * (1.0 / 4.0)
            x25[:, 3:7] = (iw_scores - 25000.0) * (1.0 / 10000.0)
            x25[:, 7:11] = (iw_scores - np.mean(iw_scores, axis=-1, keepdims=True)) * (
                1.0 / 10000.0
            )
            gk_clip = np.clip(gk_i, 0, 11)
            x25[np.arange(N), 11 + gk_clip] = 1.0
            if west_round_enabled:
                x25[:, 23] = (gk_i >= (rl_i + 1)).astype(np.float32)
                x25[:, 24] = ((gk_i == rl_i) | (gk_i >= (rl_i + 4))).astype(np.float32)
            else:
                x25[:, 23] = 0.0
                x25[:, 24] = (gk_i == rl_i).astype(np.float32)

            def _silu_np(z: np.ndarray) -> np.ndarray:
                zc = np.clip(z, -60.0, 60.0)
                return z / (1.0 + np.exp(-zc))

            h1 = _silu_np(x25 @ gp["w1_t"] + gp["b1"])
            h2 = _silu_np(h1 @ gp["w2_t"] + gp["b2"])
            lg = h2 @ gp["w3_t"] + gp["b3"]
            lg -= np.max(lg, axis=-1, keepdims=True)
            probs24 = np.exp(lg)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)
            marg_iw = np.einsum("np,psr->nsr", probs24, _GRP_PERM_MARG)
            iw_for_phys_g2 = (np.arange(4, dtype=np.int32)[None, :] - idlr[:, None]) & 3
            marg_phys = np.take_along_axis(marg_iw, iw_for_phys_g2[:, :, None], axis=1)

            # Layer-0 exact terminal override for tobi (any score < 0) or overflow past max_gk
            tobi_term = (
                np.any(sc < 0.0, axis=-1) if tobi_enabled else np.zeros((N,), dtype=np.bool_)
            )
            is_term = tobi_term | (gk_i > max_gk)
            if bool(np.any(is_term)):
                t_idx = np.flatnonzero(is_term)
                for ti in t_idx:
                    order = sorted(
                        range(4), key=lambda s: (-float(sc[ti, s]), int(iw_for_phys_g2[ti, s]))
                    )
                    marg_phys[ti] = 0.0
                    for rk, s_id in enumerate(order):
                        marg_phys[ti, s_id, rk] = 1.0
            return marg_phys.astype(np.float32, copy=False)

        if not self.has_neural_model:
            # Smooth analytical Plackett-Luce fallback scaled by remaining kyokus (West-aware)
            reg_end = float(rl_i + 1)
            max_end = float(max_gk + 1)
            rem_k = np.where(
                rnd <= float(rl_i),
                np.maximum(1.0, reg_end - rnd),
                np.maximum(1.0, max_end - rnd),
            )[:, None]
            temp = 4500.0 * np.sqrt(rem_k)
            s_scaled = (iw_scores - 25000.0) / temp
            # Pairwise Bradley-Terry / Plackett-Luce permutation probabilities over 24 perms
            p_scores = s_scaled[:, _GRP_PERMS24]  # [N, 24, 4]
            # Exact log P(perm) = sum_{r=0..2} (s_{perm[r]} - logsumexp(s_{perm[r..3]}))
            log_p = np.zeros((N, 24), dtype=np.float32)
            for r in range(3):
                rem_s = p_scores[:, :, r:]
                mx = np.max(rem_s, axis=-1, keepdims=True)
                lse = mx[..., 0] + np.log(np.sum(np.exp(rem_s - mx), axis=-1))
                log_p += p_scores[:, :, r] - lse
            log_p -= np.max(log_p, axis=-1, keepdims=True)
            probs24 = np.exp(log_p)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)
        else:
            assert self.head_w is not None and self.head_b is not None
            x = np.empty((N, 7), dtype=np.float32)
            x[:, 0] = rnd / 12.0
            x[:, 1] = hnb / 8.0
            x[:, 2] = kyo / 4.0
            x[:, 3:7] = (iw_scores - 25000.0) / 10000.0
            h_dim = self.hidden
            layer_in = x
            for w_ih, _w_hh, b_ih, b_hh in self.layers:
                # 1-step from h0 = 0: gh = b_hh (exact parity with v71_grp_markov.cpp:184-196!)
                gi = layer_in @ w_ih.T + b_ih[None, :]
                r_g = 1.0 / (
                    1.0 + np.exp(-np.clip(gi[:, :h_dim] + b_hh[None, :h_dim], -30.0, 30.0))
                )
                z_g = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            gi[:, h_dim : 2 * h_dim] + b_hh[None, h_dim : 2 * h_dim], -30.0, 30.0
                        )
                    )
                )
                n_g = np.tanh(gi[:, 2 * h_dim :] + r_g * b_hh[None, 2 * h_dim :])
                layer_in = (1.0 - z_g) * n_g
            logits = layer_in @ self.head_w.T + self.head_b[None, :]
            logits -= np.max(logits, axis=-1, keepdims=True)
            probs24 = np.exp(logits)
            probs24 /= np.maximum(np.sum(probs24, axis=-1, keepdims=True), 1.0e-12)

        marg_iw = np.tensordot(probs24, _GRP_PERM_MARG, axes=([1], [0])).astype(
            np.float32
        )  # [N, 4_iw, 4_rk]
        iw_for_phys = (np.arange(4, dtype=np.int32)[None, :] - idlr[:, None]) & 3  # [N, 4]
        return marg_iw[n_ar, iw_for_phys]  # [N, 4_phys, 4_rk]


@overload
def apply_crn_group_loo(
    adv_td: jax.Array,
    crn_key: jax.Array,
    active_mask: jax.Array,
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array]: ...


@overload
def apply_crn_group_loo(
    adv_td: jax.Array,
    crn_key: jax.Array,
    active_mask: jax.Array,
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


def apply_crn_group_loo(
    adv_td: jax.Array,  # [T, B] f32
    crn_key: jax.Array,  # [T, B] i32 (packed quad_gen | round_key | actor_seat)
    active_mask: jax.Array,  # [T, B] bool (e.g. hero_mask & (lc >= 2))
    *,
    crn_group: int = 4,
    shrink: bool = True,
    beta_lag: jax.Array | float | None = None,
    beta_min: float = -3.0,
    beta_max: float = 1.0,
    return_cov_stats: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Zero-bias leave-one-out CRN wall-luck control variate across 4-lane duplicate-wall quads.

    For each decision `(t, 4q+k)`, averages the advantages of the 3 peer lanes `j != k` in quad `q`
    that visited the exact same non-negative `(quad_gen, round, honba, actor_seat)` key (`crn_key < 0`
    explicitly disables LOO, e.g. on `1v3` league quads with disjoint hero seats). Uses strictly
    out-of-sample lagged `beta_lag` whenever provided (zero in-sample bias!).
    """
    T, B = adv_td.shape
    if crn_group != 4 or (B % 4) != 0 or B < 4:
        z0 = jnp.float32(0.0)
        if return_cov_stats:
            return adv_td, z0, z0, z0, z0
        return adv_td, z0, z0
    Q = B // 4
    adv_q = jnp.swapaxes(adv_td.astype(jnp.float32), 0, 1).reshape(Q, 4, T)
    key_q = jnp.swapaxes(crn_key.astype(jnp.int32), 0, 1).reshape(Q, 4, T)
    act_q = jnp.swapaxes(active_mask.astype(jnp.bool_), 0, 1).reshape(Q, 4, T)

    z_loo_lanes: list[jax.Array] = []
    has_peer_lanes: list[jax.Array] = []
    for k in range(4):
        peers = tuple(j for j in range(4) if j != k)
        key_k = key_q[:, k, :, None, None]  # [Q, T, 1, 1]
        key_p = jnp.stack([key_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']
        act_p = jnp.stack([act_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']
        adv_p = jnp.stack([adv_q[:, j, :] for j in peers], axis=1)[:, None, :, :]  # [Q, 1, 3, T']

        eq = act_p & (key_k >= 0) & (key_k == key_p)  # [Q, T, 3, T']
        eq_f = eq.astype(jnp.float32)
        cnt_p = jnp.sum(eq_f, axis=-1)  # [Q, T, 3]
        matched_p = cnt_p > 0.0
        mean_p = jnp.sum(adv_p * eq_f, axis=-1) / jnp.maximum(cnt_p, 1.0)  # [Q, T, 3]
        n_peers = jnp.sum(matched_p.astype(jnp.float32), axis=-1)  # [Q, T]
        z_k = jnp.sum(jnp.where(matched_p, mean_p, 0.0), axis=-1) / jnp.maximum(n_peers, 1.0)
        z_loo_lanes.append(z_k)
        has_peer_lanes.append(n_peers > 0.0)

    z_loo_q = jnp.stack(z_loo_lanes, axis=1)  # [Q, 4, T]
    has_p_q = jnp.stack(has_peer_lanes, axis=1)  # [Q, 4, T]
    z_loo = jnp.swapaxes(z_loo_q.reshape(B, T), 0, 1)  # [T, B]
    has_p = jnp.swapaxes(has_p_q.reshape(B, T), 0, 1)  # [T, B]

    use_m = active_mask.astype(jnp.bool_) & has_p
    w = use_m.astype(jnp.float32)
    num = lax.stop_gradient(jnp.sum(w * adv_td * z_loo))
    den = lax.stop_gradient(jnp.sum(w * z_loo * z_loo))
    b_lo = float(beta_min)
    b_hi = float(beta_max)
    if beta_lag is not None:
        # Strictly out-of-sample lagged F_{g-1} beta in [-3.0, 1.0] (never in-sample!)
        beta = lax.stop_gradient(jnp.clip(jnp.asarray(beta_lag, dtype=jnp.float32), b_lo, b_hi))
    elif shrink:
        beta = lax.stop_gradient(
            jnp.where(den > 1.0e-8, jnp.clip(num / jnp.maximum(den, 1.0e-8), b_lo, b_hi), 0.0)
        )
    else:
        beta = jnp.float32(1.0)
    adv_out = jnp.where(use_m, adv_td - beta * lax.stop_gradient(z_loo), adv_td)
    n_act = jnp.maximum(jnp.sum(active_mask.astype(jnp.float32)), 1.0)
    matched_frac = jnp.sum(w) / n_act
    if return_cov_stats:
        return adv_out, beta, matched_frac, num, den
    return adv_out, beta, matched_frac


class GaeOutputs(NamedTuple):
    adv_td: jax.Array  # [T, B] f32
    returns: jax.Array  # [T, B] f32
    rank4_soft_tgt: jax.Array  # [T, B, 4, 4] f32 (actor-relative)
    hlgauss_tgt: jax.Array  # [T, B] f32
    hlgauss_mask: jax.Array  # [T, B] f32


@overload
def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,
    rewards4: jax.Array,
    ds4_pts: jax.Array,
    term_done: jax.Array,
    kyoku_done: jax.Array,
    term_rank4_abs: jax.Array,
    v_exp: jax.Array,
    q_chosen: jax.Array,
    boot_rp_abs: jax.Array,
    u4: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array | None = None,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array | None = None,
    v_exp4_rel: jax.Array | None = None,
    q_chosen4_rel: jax.Array | None = None,
    opp_cv_scale: float | jax.Array = 1.0,
    u4_seat_b44: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_opp_cv_trace: Literal[False] = False,
) -> GaeOutputs: ...


@overload
def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,
    rewards4: jax.Array,
    ds4_pts: jax.Array,
    term_done: jax.Array,
    kyoku_done: jax.Array,
    term_rank4_abs: jax.Array,
    v_exp: jax.Array,
    q_chosen: jax.Array,
    boot_rp_abs: jax.Array,
    u4: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array | None = None,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array | None = None,
    v_exp4_rel: jax.Array | None = None,
    q_chosen4_rel: jax.Array | None = None,
    opp_cv_scale: float | jax.Array = 1.0,
    u4_seat_b44: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_opp_cv_trace: Literal[True],
) -> tuple[GaeOutputs, jax.Array]: ...


def compute_semimdp_gae(
    *,
    actor_seat: jax.Array,  # [T, B] int32 (0..3)
    rewards4: jax.Array,  # [T, B, 4] f32 (absolute seat rewards)
    ds4_pts: jax.Array,  # [T, B, 4] f32 (absolute seat score delta in points)
    term_done: jax.Array,  # [T, B] bool
    kyoku_done: jax.Array,  # [T, B] bool
    term_rank4_abs: jax.Array,  # [T, B, 4] int32 (final rank 0..3 per absolute seat)
    v_exp: jax.Array,  # [T, B] f32 (E_{beh}[Q_priv])
    q_chosen: jax.Array,  # [T, B] f32 (Q_priv(a_ch))
    boot_rp_abs: jax.Array,  # [B, 4, 4] f32 (post-horizon privq_ema rank probs, absolute seats)
    u4: jax.Array,  # [4] f32
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lambda_critic: float = 1.0,
    gae_lam_inter: jax.Array | float | None = None,
    use_q_boost: bool = True,
    boot_v_exp_abs: jax.Array
    | None = None,  # optional [B, 4] f32 (VR-1C unified Q_scorer bootstrap)
    kyoku_vgrp_rp_abs: jax.Array
    | None = None,  # optional [T, B, 4, 4] f32 stationary kyoku-end V_GRP
    vgrp_blend: float = 1.0,
    q_beh_is_ratio: jax.Array
    | None = None,  # optional [T, B] f32 per-step p_old(a_t) / q_beh(a_t) V-trace cut
    v_exp4_rel: jax.Array
    | None = None,  # optional [T, B, 4] f32 (VR-1C 4-seat QBoost E_{beh}[Q^(r)])
    q_chosen4_rel: jax.Array
    | None = None,  # optional [T, B, 4] f32 (VR-1C 4-seat QBoost Q^(r)(a_ch))
    opp_cv_scale: float | jax.Array = 1.0,  # smooth scale (e.g. lagged cstar_opp * alpha_q)
    u4_seat_b44: jax.Array
    | None = None,  # optional [B, 4_abs, 4_rank] f32 per-seat multi-utility payoff vectors
    legal_counts: jax.Array
    | None = None,  # optional [T, B] int32; lc<=1 forced turns skip V_priv bootstrap & lam decay
    return_opp_cv_trace: bool = False,
) -> GaeOutputs | tuple[GaeOutputs, jax.Array]:
    """Exact reverse-time 4-seat Semi-MDP VC-PPO Decoupled-GAE & Q-Boosting (arXiv:2503.01491)."""
    B = actor_seat.shape[1]
    u4_f = u4.astype(jnp.float32)
    u4_eff = u4_seat_b44.astype(jnp.float32) if u4_seat_b44 is not None else u4_f[None, None, :]
    use_vgrp = (kyoku_vgrp_rp_abs is not None) and (float(vgrp_blend) > 0.0)
    use_is_trace = q_beh_is_ratio is not None
    use_qb4 = (v_exp4_rel is not None) and (q_chosen4_rel is not None)
    use_lc_skip = legal_counts is not None
    opp_cv_s: jax.Array | None = jnp.asarray(opp_cv_scale, dtype=jnp.float32) if use_qb4 else None
    vgrp_b = float(min(max(vgrp_blend, 0.0), 1.0))
    use_c_inter = (not use_vgrp) and (gae_lam_inter is not None)
    c_inter: jax.Array | None = (
        jnp.asarray(gae_lam_inter, dtype=jnp.float32) / jnp.float32(max(float(gae_lambda), 1.0e-6))
        if use_c_inter
        else None
    )
    if boot_v_exp_abs is not None:
        init_nv = boot_v_exp_abs.astype(jnp.float32)  # [B, 4]
    else:
        init_nv = jnp.sum(boot_rp_abs * u4_eff, axis=-1)  # [B, 4]
    init_carry_base = (
        jnp.zeros((B, 4), dtype=jnp.float32),  # gae_a[B, 4] (Actor)
        jnp.zeros((B, 4), dtype=jnp.float32),  # gae_c[B, 4] (Critic, lam_critic=1.0 untruncated)
        init_nv,  # nv[B, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # ar[B, 4]
        boot_rp_abs.astype(jnp.float32),  # rp[B, 4, 4]
        jnp.zeros((B, 4), dtype=jnp.float32),  # kp[B, 4]
        jnp.zeros((B, 4), dtype=jnp.bool_),  # kres_mask[B, 4]
        jnp.ones((B, 4), dtype=jnp.float32),  # c_next[B, 4] (V-trace cut for next step of seat)
    )
    init_carry: tuple[jax.Array, ...] = (
        init_carry_base
        + (
            jnp.zeros((B, 4), dtype=jnp.float32),  # opp_cv_ar[B, 4] (actor-only opponent CV ar)
            jnp.zeros((B, 4), dtype=jnp.float32),  # opp_cv_gae[B, 4] (actor-only opponent CV gae)
        )
        if use_qb4
        else init_carry_base
    )

    seat_ar = jnp.arange(4, dtype=jnp.int32)[None, :]  # [1, 4]

    def _rev_step(carry, xs):
        if use_qb4:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae = carry
        else:
            gae_a, gae_c, nv, ar, rp, kp, kres, c_next = carry
            opp_cv_ar = None
            opp_cv_gae = None
        s_t, rew_t, ds_t, tdone_t, kdone_t, trk_t, v_t, q_t = xs[:8]
        xs_idx = 8
        if use_vgrp:
            vgrp_rp_t = xs[xs_idx]
            xs_idx += 1
        else:
            vgrp_rp_t = None
        if use_is_trace:
            is_rat_t = xs[xs_idx]
            xs_idx += 1
        else:
            is_rat_t = None
        if use_qb4:
            ve4_t = xs[xs_idx]
            qc4_t = xs[xs_idx + 1]
            xs_idx += 2
        else:
            ve4_t = None
            qc4_t = None
        if use_lc_skip:
            lc_t = xs[xs_idx]
            is_forced = lc_t.astype(jnp.int32) <= 1
        else:
            is_forced = None

        # 1. Terminal hanchan reset
        td_b = tdone_t[:, None]  # [B, 1]
        gae_a = jnp.where(td_b, 0.0, gae_a)
        gae_c = jnp.where(td_b, 0.0, gae_c)
        nv = jnp.where(td_b, 0.0, nv)
        ar = jnp.where(td_b, 0.0, ar)
        if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
            opp_cv_ar = jnp.where(td_b, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(td_b, 0.0, opp_cv_gae)
        if use_is_trace:
            c_next = jnp.where(td_b, jnp.float32(1.0), c_next)
        term_oh = jax.nn.one_hot(jnp.clip(trk_t, 0, 3), 4, dtype=jnp.float32)  # [B, 4, 4]
        rp = jnp.where(td_b[:, :, None], term_oh, rp)

        # 2. Kyoku boundary reset (+ optional V_GRP or VC-PPO Decoupled-GAE c_inter on gae_a ONLY)
        is_kyoku = (tdone_t | kdone_t)[:, None]  # [B, 1]
        kp = jnp.where(is_kyoku, 0.0, kp)
        kres = jnp.where(is_kyoku, True, kres)
        if use_vgrp and (vgrp_rp_t is not None):
            kd_only = (kdone_t & (~tdone_t))[:, None]  # [B, 1]
            vgrp_rp_f = vgrp_rp_t.astype(jnp.float32)
            kd_vgrp = kd_only & (jnp.sum(vgrp_rp_f, axis=(-1, -2)) > 0.5)[:, None]
            vgrp_u = jnp.sum(vgrp_rp_f * u4_eff, axis=-1)  # [B, 4]
            gae_a = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_a, gae_a)
            gae_c = jnp.where(kd_vgrp, (1.0 - vgrp_b) * gae_c, gae_c)
            nv = jnp.where(kd_vgrp, (1.0 - vgrp_b) * nv + vgrp_b * vgrp_u, nv)
            # P0-08: scale accumulated un-visited future rewards `ar` alongside gae/nv/rp so
            # `< 4`-turn terminal kyokus never double-count `term_u + vgrp_u` (2.16x return bug!).
            ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * ar, ar)
            if use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None):
                opp_cv_ar = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_ar, opp_cv_ar)
                opp_cv_gae = jnp.where(kd_vgrp, (1.0 - vgrp_b) * opp_cv_gae, opp_cv_gae)
            rp = jnp.where(
                kd_vgrp[:, :, None],
                (1.0 - vgrp_b) * rp + vgrp_b * vgrp_rp_f,
                rp,
            )
        elif c_inter is not None:
            kd_only = (kdone_t & (~tdone_t))[:, None]  # [B, 1]
            # Multiply ONLY actor gae_a (and actor-only opp_cv_gae) by exact c_inter = lam_inter / lam_intra;
            # leave critic gae_c, nv, ar, opp_cv_ar, and rp untouched at 1.0 (zero bias + exact VR-2 match).
            gae_a = jnp.where(kd_only, c_inter * gae_a, gae_a)
            if use_qb4 and (opp_cv_gae is not None):
                opp_cv_gae = jnp.where(kd_only, c_inter * opp_cv_gae, opp_cv_gae)

        # 3. Accumulate all 4 seats' rewards & kyoku score deltas
        ar = ar + rew_t
        kp = kp + ds_t

        # 4. Acting seat s_t Decoupled-GAE / Q-Boosting update (+ V-trace cut when q_beh_is_ratio set)
        # Pure-VPU zero-gather masks: `s_gather` preserves exact JAX clip+neg-wrap semantics for any
        # out-of-range s_t while `seat_mask` matches `one_hot(s_t, 4)` (all-False for out-of-range).
        s_i32 = s_t.astype(jnp.int32)
        s_gather = jnp.clip(jnp.where(s_i32 < 0, s_i32 + 4, s_i32), 0, 3)
        m_s_bool = seat_ar == s_gather[:, None]  # [B, 4] bool
        ar_s = _gather_seat4_f32(ar, m_s_bool)
        nv_s = _gather_seat4_f32(nv, m_s_bool)
        gae_a_s = _gather_seat4_f32(gae_a, m_s_bool)
        gae_c_s = _gather_seat4_f32(gae_c, m_s_bool)
        if use_is_trace:
            c_next_s = _gather_seat4_f32(c_next, m_s_bool)
            gae_a_eff = c_next_s * gae_a_s
            gae_c_eff = c_next_s * gae_c_s
        else:
            c_next_s = None
            gae_a_eff = gae_a_s
            gae_c_eff = gae_c_s

        if use_q_boost:
            delta_plus = ar_s + gamma * nv_s - q_t
            trace_a = delta_plus + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta_plus + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = (q_t - v_t) + trace_a
            ret_t = q_t + trace_c
        else:
            delta = ar_s + gamma * nv_s - v_t
            trace_a = delta + (gamma * gae_lambda) * gae_a_eff
            trace_c = delta + (gamma * gae_lambda_critic) * gae_c_eff
            adv_t = trace_a
            ret_t = trace_c + v_t

        # 5. Update ONLY acting seat s_t on real decision turns (lc >= 2); forced lc <= 1
        # post-Riichi tsumogiri ticks pass rewards & VR-2 CVs straight through without
        # bootstrapping OOD V_priv(s_t) or applying spurious gae_lambda decay.
        seat_mask = seat_ar == s_i32[:, None]  # [B, 4] bool
        if is_forced is not None:
            adv_t = jnp.where(is_forced, jnp.float32(0.0), adv_t)
            ret_t = jnp.where(
                is_forced,
                ar_s + gamma * nv_s + (gamma * gae_lambda_critic) * gae_c_eff,
                ret_t,
            )
            seat_mask = seat_mask & (~is_forced[:, None])
        gae_a = jnp.where(seat_mask, trace_a[:, None], gae_a)
        gae_c = jnp.where(seat_mask, trace_c[:, None], gae_c)
        ar = jnp.where(seat_mask, 0.0, ar)
        nv = jnp.where(seat_mask, v_t[:, None], nv)
        if use_is_trace and (is_rat_t is not None):
            c_t = jnp.minimum(
                jnp.float32(1.0), jnp.maximum(is_rat_t.astype(jnp.float32), jnp.float32(0.0))
            )
            c_next = jnp.where(seat_mask, c_t[:, None], c_next)

        opp_trace_unit: jax.Array | None = None
        if (
            use_qb4
            and (opp_cv_ar is not None)
            and (opp_cv_gae is not None)
            and (ve4_t is not None)
            and (qc4_t is not None)
            and (opp_cv_s is not None)
        ):
            # P0-4 Decoupled Actor-Only 4-Seat All-Ply Q-Boosting (mirror of VR-2):
            # Opponent action-sampling CVs flow strictly through actor-only (opp_cv_ar, opp_cv_gae)
            # and are added ONLY to adv_t — NEVER to critic returns ret_t or gae_c!
            opp_cv_ar_s = _gather_seat4_f32(opp_cv_ar, m_s_bool)
            opp_cv_gae_s = _gather_seat4_f32(opp_cv_gae, m_s_bool)
            opp_cv_gae_eff = (c_next_s * opp_cv_gae_s) if (c_next_s is not None) else opp_cv_gae_s
            opp_trace_unit = opp_cv_ar_s + (gamma * gae_lambda) * opp_cv_gae_eff
            if is_forced is not None:
                opp_trace_unit = jnp.where(is_forced, jnp.float32(0.0), opp_trace_unit)
            adv_t = adv_t + opp_cv_s * opp_trace_unit
            opp_cv_ar = jnp.where(seat_mask, 0.0, opp_cv_ar)
            opp_cv_gae = jnp.where(seat_mask, opp_trace_unit[:, None], opp_cv_gae)

            valid_seat = (s_i32 >= 0) & (s_i32 < 4)
            if is_forced is not None:
                valid_seat = valid_seat & (~is_forced)
            s_safe = jnp.where(valid_seat, s_i32 & 3, 0)
            opp_mask4 = jnp.asarray((0.0, 1.0, 1.0, 1.0), dtype=jnp.float32)[None, :]
            d_rel4_unit = (qc4_t.astype(jnp.float32) - ve4_t.astype(jnp.float32)) * opp_mask4
            d_rel4_unit = jnp.where(valid_seat[:, None], d_rel4_unit, jnp.float32(0.0))
            d_abs4_unit = _barrel_right_roll_last4(d_rel4_unit, s_safe)  # [B, 4]
            opp_cv_ar = opp_cv_ar - d_abs4_unit

        # 6. Rotate rp from absolute seats to actor-relative seats [B, 4, 4] (pure VPU barrel roll)
        rk4_rel = _barrel_left_roll_axis1_4(rp, s_i32)  # [B, 4, 4]
        hlg_tgt = _gather_seat4_f32(kp, m_s_bool)
        hlg_mask = jnp.any(m_s_bool & kres, axis=1).astype(jnp.float32)

        next_carry: tuple[jax.Array, ...] = (
            (gae_a, gae_c, nv, ar, rp, kp, kres, c_next, opp_cv_ar, opp_cv_gae)
            if (use_qb4 and (opp_cv_ar is not None) and (opp_cv_gae is not None))
            else (gae_a, gae_c, nv, ar, rp, kp, kres, c_next)
        )
        if return_opp_cv_trace and (opp_trace_unit is not None):
            return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask, opp_trace_unit)
        return next_carry, (adv_t, ret_t, rk4_rel, hlg_tgt, hlg_mask)

    scan_xs_list: list[jax.Array] = [
        actor_seat,
        rewards4,
        ds4_pts,
        term_done,
        kyoku_done,
        term_rank4_abs,
        v_exp,
        q_chosen,
    ]
    if use_vgrp:
        assert kyoku_vgrp_rp_abs is not None
        scan_xs_list.append(kyoku_vgrp_rp_abs)
    if use_is_trace:
        assert q_beh_is_ratio is not None
        scan_xs_list.append(q_beh_is_ratio)
    if use_qb4:
        assert v_exp4_rel is not None and q_chosen4_rel is not None
        scan_xs_list.append(v_exp4_rel)
        scan_xs_list.append(q_chosen4_rel)
    if use_lc_skip:
        assert legal_counts is not None
        scan_xs_list.append(legal_counts)
    scan_xs = tuple(scan_xs_list)
    _, scan_out = lax.scan(
        _rev_step,
        init_carry,
        scan_xs,
        reverse=True,
    )
    if return_opp_cv_trace and use_qb4:
        adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask, opp_cv_unit_tb = scan_out
        return (
            GaeOutputs(
                adv_td=adv_td,
                returns=returns,
                rank4_soft_tgt=rank4_soft_tgt,
                hlgauss_tgt=hlgauss_tgt,
                hlgauss_mask=hlgauss_mask,
            ),
            opp_cv_unit_tb,
        )
    adv_td, returns, rank4_soft_tgt, hlgauss_tgt, hlgauss_mask = scan_out
    gae_out = GaeOutputs(
        adv_td=adv_td,
        returns=returns,
        rank4_soft_tgt=rank4_soft_tgt,
        hlgauss_tgt=hlgauss_tgt,
        hlgauss_mask=hlgauss_mask,
    )
    if return_opp_cv_trace:
        return gae_out, jnp.zeros_like(adv_td)
    return gae_out


def estimate_opp_cv_cstar(
    adv_raw: jax.Array,
    opp_cv_unit: jax.Array,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Compute optimal variance-minimizing 4-seat QBoost shrinkage `clip(-Cov(a, c) / (Var(c) + 1e-8), 0, 1)`."""
    a = lax.stop_gradient(adv_raw.astype(jnp.float32))
    c = lax.stop_gradient(opp_cv_unit.astype(jnp.float32))
    if mask is None:
        w = jnp.ones_like(a, dtype=jnp.float32)
    else:
        w = jnp.maximum(mask.astype(jnp.float32), 0.0)
    w_sum = jnp.sum(w)
    inv_w = 1.0 / jnp.maximum(w_sum, 1.0e-12)
    ma = jnp.sum(w * a) * inv_w
    mc = jnp.sum(w * c) * inv_w
    cov = jnp.sum(w * (a - ma) * (c - mc)) * inv_w
    var_c = jnp.sum(w * (c - mc) ** 2) * inv_w
    raw_c = -cov / (var_c + jnp.float32(1.0e-8))
    return jnp.where(
        (w_sum > 1.0) & (var_c > 1.0e-12),
        jnp.clip(raw_c, jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )


@overload
def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,
    actor_seat_tb: jax.Array,
    term_done_tb: jax.Array,
    kyoku_done_tb: jax.Array,
    delta_ch_tb: jax.Array,
    w_lag: jax.Array,
    hero_tb: jax.Array,
    legal_counts_tb: jax.Array,
    desc_bk_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    ch_local_tb: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array | None = None,
    opp_cv4_cat_tb: jax.Array | None = None,
    draw_cv37_tb: jax.Array | None = None,
    otb_phi_state_tb: jax.Array | None = None,
    aivat_oos_shrink: bool = False,
    lagged_w_state: jax.Array | None = None,
    gamma_chance_lag: jax.Array | float | None = None,
    gamma_state_lag: jax.Array | float | None = None,
    return_vr3_aux: Literal[False] = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]: ...


@overload
def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,
    actor_seat_tb: jax.Array,
    term_done_tb: jax.Array,
    kyoku_done_tb: jax.Array,
    delta_ch_tb: jax.Array,
    w_lag: jax.Array,
    hero_tb: jax.Array,
    legal_counts_tb: jax.Array,
    desc_bk_tb: jax.Array,
    old_lp_tb: jax.Array,
    q_priv_tb: jax.Array,
    ch_local_tb: jax.Array,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array | None = None,
    opp_cv4_cat_tb: jax.Array | None = None,
    draw_cv37_tb: jax.Array | None = None,
    otb_phi_state_tb: jax.Array | None = None,
    aivat_oos_shrink: bool = False,
    lagged_w_state: jax.Array | None = None,
    gamma_chance_lag: jax.Array | float | None = None,
    gamma_state_lag: jax.Array | float | None = None,
    return_vr3_aux: Literal[True],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]: ...


def compute_vr2_trace_and_gram(
    *,
    adv_raw_tb: jax.Array,  # [T, B] f32 (un-VR2'd GAE advantage)
    actor_seat_tb: jax.Array,  # [T, B] i32 (0..3)
    term_done_tb: jax.Array,  # [T, B] bool
    kyoku_done_tb: jax.Array,  # [T, B] bool
    delta_ch_tb: jax.Array,  # [T, B, 4, K] f32 (20/28 AIVAT + imag_deal raw_cv)
    w_lag: jax.Array,  # [K_chance] or [P, K_chance] f32 (strictly lagged previous-gen VR-2/3 weights)
    hero_tb: jax.Array,  # [T, B] bool
    legal_counts_tb: jax.Array,  # [T, B] i32
    desc_bk_tb: jax.Array,  # [T, B, 32, 16] i8
    old_lp_tb: jax.Array,  # [T, B, 32] f32
    q_priv_tb: jax.Array,  # [T, B, 32] f32
    ch_local_tb: jax.Array,  # [T, B] i32
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    gae_lam_inter: jax.Array | float | None = None,
    dr_control_variate: bool = True,
    adaptive_dr_cstar: bool = False,
    adv_clip: float = 5.0,
    alpha_q: jax.Array | float = 0.0,
    cstar_cat: jax.Array | None = None,
    use_vgrp: bool = False,
    vgrp_blend: float = 0.0,
    kyoku_vgrp_rp_abs: jax.Array | None = None,
    dr_phi_ch: jax.Array | None = None,
    dr_p_gate_p0: float = 0.0,
    profile_id_tb: jax.Array
    | None = None,  # optional [T, B] i32 per-step utility profile id (0..K-1)
    opp_cv4_cat_tb: jax.Array | None = None,  # optional [T, B, 4] or [T, B, 4, 4] A6b opp CV
    draw_cv37_tb: jax.Array
    | None = None,  # optional [T, B], [T, B, 4], or [T, B, 4, 2] A6c draw CV
    otb_phi_state_tb: jax.Array
    | None = None,  # optional [T, B, 11] post-scan OTB state/Kuba baseline
    aivat_oos_shrink: bool = False,  # compute split lagged OOS shrinkage (gamma_chance vs gamma_state)
    lagged_w_state: jax.Array | None = None,  # optional [11] or [P, 11] lagged OTB state weights
    gamma_chance_lag: jax.Array | float | None = None,  # lagged F_{g-1} chance shrinkage in [0, 1]
    gamma_state_lag: jax.Array | float | None = None,  # lagged F_{g-1} state shrinkage in [0, 1]
    return_vr3_aux: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]
):
    """Exact 1:1 CUDA VR-2 / VR-3 backward Semi-MDP trace, lagged CV subtraction, and score-weighted Gram.

    Matches `v72_rl_ops.cu:1076-1134` (`chance_cv4` trace inside GAE, NEVER touching `returns`)
    and `v72_rl_ops.cu:2494-2622` (`v72_aivat_rl_accum_gram_kernel` with `omega = 1 - sum(p^2)`
    and DR residual `adv_raw - w_q * clip(q_ch - v_exp, -adv_clip, adv_clip)`).

    VR-3 extensions (100% backwards compatible when default None/False):
    - `opp_cv4_cat_tb` and `draw_cv37_tb` append strictly zero-mean chance/opp-action columns
      entering `_rev_step` (with acting seat zeroed on `opp_cv4_cat_tb`).
    - `otb_phi_state_tb` NEVER enters `_rev_step`: applied & solved strictly post-scan at `[T, B, K_st]`
      under uncentered `w_OTB = 1 - 2 * p_old(A_t) + ||p_old||^2` (arXiv:2602.07078 Eq. 7).
    - Split OOS shrinkage (`aivat_oos_shrink=True`): computes `gamma_chance` strictly under `omega`
      on chance+opp columns ONLY and `gamma_state` separately under uncentered `w_OTB` on
      `otb_phi_state_tb` ONLY (preventing `cov_omega(y, phi_kuba) = 0` from collapsing `gamma_chance`).

    Returns `(adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor)` (or 6-tuple with `vr3_aux`
    when `return_vr3_aux=True`).
    """
    B = actor_seat_tb.shape[1]
    k_base = int(delta_ch_tb.shape[-1])
    # On kd && !td, pre-step ura-dora belongs to kyoku k (ch 0 for AIVAT-28; ch 0..2 for AIVAT-20),
    # whereas post-step AIVAT + imag_deal channels (post_start_col..k_base-1) belong strictly to
    # kyoku k+1 and must scale by vgrp_keep when V_GRP truncates kyoku k's future return.
    post_start_col = 1 if k_base >= 28 else 3

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]

    need_cat = (opp_cv4_cat_tb is not None and opp_cv4_cat_tb.ndim == 3) or (
        dr_control_variate and adaptive_dr_cstar and (cstar_cat is not None)
    )
    cat_tb: jax.Array | None = None
    if need_cat:
        kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
        has_riichi = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
        has_meld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
        has_disc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
        cat_tb = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))

    d_parts: list[jax.Array] = [delta_ch_tb.astype(jnp.float32)]
    if opp_cv4_cat_tb is not None:
        s_act_tb = actor_seat_tb.astype(jnp.int32) & 3
        non_act_mask = jnp.arange(4, dtype=jnp.int32)[None, None, :] != s_act_tb[:, :, None]
        if opp_cv4_cat_tb.ndim == 4:
            d_opp = jnp.where(
                non_act_mask[..., None], opp_cv4_cat_tb.astype(jnp.float32), jnp.float32(0.0)
            )
        elif opp_cv4_cat_tb.ndim == 3:
            assert cat_tb is not None
            opp_abs = jnp.where(non_act_mask, opp_cv4_cat_tb.astype(jnp.float32), jnp.float32(0.0))
            cat_oh = jax.nn.one_hot(cat_tb, 4, dtype=jnp.float32)  # [T, B, 4_cat]
            d_opp = opp_abs[:, :, :, None] * cat_oh[:, :, None, :]  # [T, B, 4_abs, 4_cat]
        else:
            raise ValueError(
                f"opp_cv4_cat_tb expected ndim 3 ([T,B,4]) or 4 ([T,B,4,4]), got {opp_cv4_cat_tb.shape}"
            )
        d_parts.append(d_opp)

    if draw_cv37_tb is not None:
        d_draw_f = draw_cv37_tb.astype(jnp.float32)
        if d_draw_f.ndim == 2:
            seat_oh_tb = jax.nn.one_hot(actor_seat_tb.astype(jnp.int32) & 3, 4, dtype=jnp.float32)
            d_draw = (d_draw_f[:, :, None] * seat_oh_tb)[:, :, :, None]  # [T, B, 4, 1]
        elif d_draw_f.ndim == 3:
            d_draw = d_draw_f[:, :, :, None]  # [T, B, 4, 1]
        elif d_draw_f.ndim == 4:
            d_draw = d_draw_f  # [T, B, 4, K_draw]
        else:
            raise ValueError(
                f"draw_cv37_tb expected ndim 2, 3, or 4, got shape {draw_cv37_tb.shape}"
            )
        d_parts.append(d_draw)

    delta_all_tb = jnp.concatenate(d_parts, axis=-1) if len(d_parts) > 1 else d_parts[0]
    K_dim = int(delta_all_tb.shape[-1])
    decay = jnp.float32(gamma * gae_lambda)
    vgrp_active = bool(use_vgrp and (float(vgrp_blend) > 0.0))
    vgrp_has_rp = vgrp_active and (kyoku_vgrp_rp_abs is not None)
    vgrp_keep = jnp.float32(1.0 - min(max(float(vgrp_blend), 0.0), 1.0))
    c_inter: jax.Array | None = (
        jnp.asarray(gae_lam_inter, dtype=jnp.float32) / jnp.float32(max(float(gae_lambda), 1.0e-6))
        if ((not vgrp_active) and (gae_lam_inter is not None))
        else None
    )

    init_carry = (
        jnp.zeros((B, 4, K_dim), dtype=jnp.float32),
        jnp.zeros((B, 4, K_dim), dtype=jnp.float32),
    )
    post_col_mask = (
        (jnp.arange(K_dim, dtype=jnp.int32) >= post_start_col)
        & (jnp.arange(K_dim, dtype=jnp.int32) < k_base)
    )[None, None, :]

    def _rev_step(carry, xs):
        tr, ar = carry
        if vgrp_has_rp:
            s_t, td_t, kd_t, d_t, lc_t, vgrp_rp_t = xs
        else:
            s_t, td_t, kd_t, d_t, lc_t = xs
            vgrp_rp_t = None
        td_b = td_t[:, None, None]
        tr = jnp.where(td_b, 0.0, tr)
        ar = jnp.where(td_b, 0.0, ar)
        if vgrp_active:
            kd_only = (kd_t & (~td_t))[:, None]
            if vgrp_rp_t is not None:
                kd_vgrp = (
                    kd_only & (jnp.sum(vgrp_rp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[:, None]
                )
            else:
                kd_vgrp = kd_only
            kd_vgrp_3 = kd_vgrp[:, :, None]
            tr = jnp.where(kd_vgrp_3, vgrp_keep * tr, tr)
            ar = jnp.where(kd_vgrp_3, vgrp_keep * ar, ar)
            if k_base > post_start_col:
                d_t = jnp.where(kd_vgrp_3 & post_col_mask, vgrp_keep * d_t, d_t)
        elif c_inter is not None:
            # VC-PPO Decoupled-GAE exact VR-2 cancellation: multiply ONLY tr by c_inter;
            # leave ar and d_t (including imag_deal_m) untouched at 1.0!
            kd_only_3 = (kd_t & (~td_t))[:, None, None]
            tr = jnp.where(kd_only_3, c_inter * tr, tr)
        ar = ar + d_t.astype(jnp.float32)
        seat_oh = jax.nn.one_hot(s_t.astype(jnp.int32) & 3, 4, dtype=jnp.float32)  # [B, 4]
        ar_s = jnp.einsum("bs,bsc->bc", seat_oh, ar)
        tr_s = jnp.einsum("bs,bsc->bc", seat_oh, tr)
        x_t = ar_s + decay * tr_s
        is_real = lc_t > 1
        x_t = jnp.where(is_real[:, None], x_t, jnp.float32(0.0))
        seat_m = (seat_oh[:, :, None] > 0.5) & is_real[:, None, None]
        tr = jnp.where(seat_m, x_t[:, None, :], tr)
        ar = jnp.where(seat_m, 0.0, ar)
        return (tr, ar), x_t

    scan_xs = (
        (actor_seat_tb, term_done_tb, kyoku_done_tb, delta_all_tb, lc_i32, kyoku_vgrp_rp_abs)
        if vgrp_has_rp
        else (actor_seat_tb, term_done_tb, kyoku_done_tb, delta_all_tb, lc_i32)
    )
    _, x_tb = lax.scan(
        _rev_step,
        init_carry,
        scan_xs,
        reverse=True,
    )

    k_state = int(otb_phi_state_tb.shape[-1]) if otb_phi_state_tb is not None else 0
    w_lag_f = w_lag.astype(jnp.float32)
    if (
        otb_phi_state_tb is not None
        and lagged_w_state is None
        and w_lag_f.shape[-1] == K_dim + k_state
    ):
        w_chance_eff = w_lag_f[..., :K_dim]
        w_state_eff: jax.Array | None = w_lag_f[..., K_dim:]
    else:
        w_chance_eff = w_lag_f
        w_state_eff = lagged_w_state.astype(jnp.float32) if lagged_w_state is not None else None

    use_multi_profile = (profile_id_tb is not None) and (w_chance_eff.ndim == 2)
    if use_multi_profile:
        assert profile_id_tb is not None
        k_prof = int(w_chance_eff.shape[0])
        pid_tb = jnp.clip(profile_id_tb.astype(jnp.int32), 0, k_prof - 1)
        w_tb = w_chance_eff[pid_tb]
        cv_chance_tb = jnp.einsum("tbc,tbc->tb", x_tb, w_tb, precision=lax.Precision.HIGHEST)
    else:
        k_prof = 0
        pid_tb = None
        cv_chance_tb = jnp.einsum("tbc,c->tb", x_tb, w_chance_eff, precision=lax.Precision.HIGHEST)

    eff_gamma_ch = (
        jnp.clip(
            jnp.asarray(gamma_chance_lag, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
        )
        if (aivat_oos_shrink and (gamma_chance_lag is not None))
        else jnp.float32(1.0)
    )
    eff_gamma_st = (
        jnp.clip(
            jnp.asarray(gamma_state_lag, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
        )
        if (aivat_oos_shrink and (gamma_state_lag is not None))
        else jnp.float32(1.0)
    )
    eff_cv_chance_tb = eff_gamma_ch * cv_chance_tb

    # Post-scan strictly A_t-independent OTB state baseline (NEVER enters _rev_step!)
    if otb_phi_state_tb is not None:
        phi_st_f = lax.stop_gradient(otb_phi_state_tb.astype(jnp.float32))
        if w_state_eff is not None:
            if use_multi_profile and (pid_tb is not None) and (w_state_eff.ndim == 2):
                b_state_tb = jnp.einsum(
                    "tbc,tbc->tb", phi_st_f, w_state_eff[pid_tb], precision=lax.Precision.HIGHEST
                )
            else:
                b_state_tb = jnp.einsum(
                    "tbc,c->tb", phi_st_f, w_state_eff, precision=lax.Precision.HIGHEST
                )
        else:
            b_state_tb = jnp.zeros_like(cv_chance_tb)
        eff_b_state_tb = eff_gamma_st * b_state_tb
    else:
        phi_st_f = None
        b_state_tb = jnp.zeros_like(cv_chance_tb)
        eff_b_state_tb = jnp.zeros_like(cv_chance_tb)

    adv_raw_f = adv_raw_tb.astype(jnp.float32)
    adv_vr2_tb = adv_raw_f + eff_cv_chance_tb + eff_b_state_tb

    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), 0.0)
    z_old = jnp.sum(p_raw, axis=-1)
    p_old = jnp.where(
        valid_bk,
        jnp.where(
            z_old[:, :, None] > 1.0e-7, p_raw / jnp.maximum(z_old[:, :, None], 1.0e-30), p_raw
        ),
        0.0,
    )
    sum_p2 = jnp.sum(p_old * p_old, axis=-1)
    is_active = (lc_i32 >= 2) & hero_tb.astype(jnp.bool_)
    omega = jnp.where(is_active, jnp.maximum(0.0, 1.0 - sum_p2), 0.0)
    cl_safe = jnp.clip(ch_local_tb.astype(jnp.int32), 0, 31)
    ch_mask = slot_k == cl_safe[:, :, None]
    p_old_ch = jnp.sum(jnp.where(ch_mask, p_old, 0.0), axis=-1)
    # OTB logit-energy weight ||e_{A_t} - pi_old||_2^2 = 1 - 2*pi_old(A_t) + ||pi_old||^2 (2602.07078 Eq. 7)
    w_otb = jnp.where(
        is_active,
        jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - jnp.float32(2.0) * p_old_ch + sum_p2),
        jnp.float32(0.0),
    )

    target_adv = adv_raw_f
    if dr_control_variate:
        q_f = q_priv_tb.astype(jnp.float32)
        v_exp = jnp.sum(p_old * q_f, axis=-1)
        q_ch = jnp.sum(jnp.where(ch_mask, q_f, 0.0), axis=-1)
        a_q_ch = q_ch - v_exp
        if adv_clip > 0.0:
            a_q_ch = jnp.clip(a_q_ch, -float(adv_clip), float(adv_clip))
        if dr_phi_ch is not None:
            a_q_ch = a_q_ch * lax.stop_gradient(dr_phi_ch.astype(jnp.float32))
        elif float(dr_p_gate_p0) > 0.0:
            phi_ch = lax.stop_gradient(
                jnp.minimum(jnp.float32(1.0), p_old_ch / jnp.float32(dr_p_gate_p0))
            )
            a_q_ch = a_q_ch * phi_ch
        aq_f = jnp.asarray(alpha_q, dtype=jnp.float32)
        if adaptive_dr_cstar and (cstar_cat is not None):
            assert cat_tb is not None
            w_q = jnp.minimum(aq_f, cstar_cat.astype(jnp.float32)[cat_tb])
            target_adv = jnp.where(aq_f > 1.0e-6, target_adv - w_q * a_q_ch, target_adv)
        else:
            target_adv = jnp.where(aq_f > 1.0e-6, target_adv - aq_f * a_q_ch, target_adv)

    p_oh: jax.Array | None = None
    if use_multi_profile and (pid_tb is not None):
        p_oh = jax.nn.one_hot(pid_tb, k_prof, dtype=jnp.float32)
        w_pk = p_oh * omega[:, :, None]
        gram_xtx = jnp.einsum("tbp,tbc,tbd->pcd", w_pk, x_tb, x_tb, precision=lax.Precision.HIGHEST)
        gram_xty = jnp.einsum(
            "tbp,tbc,tb->pc", w_pk, x_tb, -target_adv, precision=lax.Precision.HIGHEST
        )
        gram_cnt = jnp.sum(w_pk, axis=(0, 1))
        total_cnt = jnp.sum(gram_cnt)
    else:
        x_w = x_tb * omega[:, :, None]
        xtx_per_t = jnp.einsum("tbc,tbd->tcd", x_w, x_tb, precision=lax.Precision.HIGHEST)
        gram_xtx = jnp.sum(xtx_per_t, axis=0)
        xty_per_t = jnp.einsum("tbc,tb->tc", x_w, -target_adv, precision=lax.Precision.HIGHEST)
        gram_xty = jnp.sum(xty_per_t, axis=0)
        gram_cnt = jnp.sum(jnp.sum(omega, axis=1), axis=0)
        total_cnt = gram_cnt

    y_raw = target_adv
    y_after_chance = target_adv + eff_cv_chance_tb
    inv_cnt = 1.0 / jnp.maximum(total_cnt, 1.0e-12)
    m_raw = jnp.sum(omega * y_raw) * inv_cnt
    m_vr2 = jnp.sum(omega * y_after_chance) * inv_cnt
    v_raw = jnp.sum(omega * (y_raw - m_raw) ** 2) * inv_cnt
    v_vr2 = jnp.sum(omega * (y_after_chance - m_vr2) ** 2) * inv_cnt
    vr_factor = jnp.where(
        (total_cnt > 1.0e-6) & (v_vr2 > 1.0e-12),
        v_raw / jnp.maximum(v_vr2, 1.0e-12),
        jnp.float32(1.0),
    )

    if not return_vr3_aux:
        return adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor

    # Split OOS shrinkage: gamma_chance under omega on chance+opp ONLY; gamma_state under uncentered w_OTB ONLY
    m_cv_ch = jnp.sum(omega * cv_chance_tb) * inv_cnt
    cov_oos_ch = jnp.sum(omega * (y_raw - m_raw) * (cv_chance_tb - m_cv_ch))
    var_oos_ch = jnp.sum(omega * (cv_chance_tb - m_cv_ch) ** 2)
    gamma_chance = jnp.where(
        (total_cnt > 1.0e-6) & (var_oos_ch > 1.0e-12),
        jnp.clip(
            -cov_oos_ch / (var_oos_ch + jnp.float32(1.0e-8)), jnp.float32(0.0), jnp.float32(1.0)
        ),
        jnp.float32(0.0),
    )

    otb_tot_cnt = jnp.sum(w_otb)
    cov_oos_st = jnp.sum(w_otb * y_after_chance * b_state_tb)
    var_oos_st = jnp.sum(w_otb * b_state_tb * b_state_tb)
    gamma_state = jnp.where(
        (otb_tot_cnt > 1.0e-6) & (var_oos_st > 1.0e-12),
        jnp.clip(
            -cov_oos_st / (var_oos_st + jnp.float32(1.0e-8)), jnp.float32(0.0), jnp.float32(1.0)
        ),
        jnp.float32(0.0),
    )
    y_full = y_after_chance + eff_b_state_tb
    v_otb_raw = jnp.sum(w_otb * y_raw * y_raw)
    v_otb_full = jnp.sum(w_otb * y_full * y_full)
    vr_factor_otb = jnp.where(
        (otb_tot_cnt > 1.0e-6) & (v_otb_full > 1.0e-12),
        v_otb_raw / jnp.maximum(v_otb_full, jnp.float32(1.0e-12)),
        jnp.float32(1.0),
    )

    vr3_aux: dict[str, jax.Array] = {
        "gamma_chance": gamma_chance,
        "cov_oos_chance": cov_oos_ch,
        "var_oos_chance": var_oos_ch,
        "gamma_state": gamma_state,
        "cov_oos_state": cov_oos_st,
        "var_oos_state": var_oos_st,
        "vr_factor_otb": vr_factor_otb,
        "state_cnt": otb_tot_cnt,
    }
    if phi_st_f is not None:
        if use_multi_profile and (p_oh is not None):
            w_otb_pk = p_oh * w_otb[:, :, None]
            vr3_aux["state_xtx"] = jnp.einsum(
                "tbp,tbc,tbd->pcd", w_otb_pk, phi_st_f, phi_st_f, precision=lax.Precision.HIGHEST
            )
            vr3_aux["state_xty"] = jnp.einsum(
                "tbp,tbc,tb->pc",
                w_otb_pk,
                phi_st_f,
                -y_after_chance,
                precision=lax.Precision.HIGHEST,
            )
            vr3_aux["state_cnt"] = jnp.sum(w_otb_pk, axis=(0, 1))
        else:
            phi_w = phi_st_f * w_otb[:, :, None]
            vr3_aux["state_xtx"] = jnp.einsum(
                "tbc,tbd->cd", phi_w, phi_st_f, precision=lax.Precision.HIGHEST
            )
            vr3_aux["state_xty"] = jnp.einsum(
                "tbc,tb->c", phi_w, -y_after_chance, precision=lax.Precision.HIGHEST
            )
    return adv_vr2_tb, gram_xtx, gram_xty, gram_cnt, vr_factor, vr3_aux


# Coupled-Clipping DR/VRPO + DAPO Dual-Clip + Win-Masked Entropy/KL Actor Loss


def _classify_decisions(
    desc_i8: jax.Array, cand_game_id: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """Classify per-state win_legal & 4-cat action type (v72_rl_ops.cu:116-135, 179-192)."""
    B = batch_size
    g = cand_game_id.astype(jnp.int32)
    valid = g < B
    kind = desc_i8[:, 1].astype(jnp.int32)

    is_win = (valid & ((kind == 9) | (kind == 10))).astype(jnp.int32)  # Ron=9, Tsumo=10
    is_riichi = (valid & (kind == 3)).astype(jnp.int32)  # RiichiDiscard=3
    is_meld = (valid & (kind >= 4) & (kind <= 8)).astype(jnp.int32)  # Chi..Kakan=4..8
    is_disc = (valid & ((kind == 1) | (kind == 2))).astype(jnp.int32)  # Discard=1, Tsumogiri=2

    has_win = jax.ops.segment_sum(is_win, g, num_segments=B + 1)[:B] > 0
    has_riichi = jax.ops.segment_sum(is_riichi, g, num_segments=B + 1)[:B] > 0
    has_meld = jax.ops.segment_sum(is_meld, g, num_segments=B + 1)[:B] > 0
    has_disc = jax.ops.segment_sum(is_disc, g, num_segments=B + 1)[:B] > 0

    cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))
    return has_win, cat


def _eval_ppo_surr(
    ratio: jax.Array,
    ratio_clip: jax.Array,
    x: jax.Array,
    dual_clip: float,
) -> tuple[jax.Array, jax.Array]:
    """Exact dual_clip-matched PPO/DR surrogate and active-gradient indicator (all_actions_qpriv.cu)."""
    surr_u = ratio * x
    surr_c = ratio_clip * x
    min_uc = jnp.minimum(surr_u, surr_c)
    if dual_clip > 1.0:
        floor_v = dual_clip * x
        eff = jnp.where(x < 0.0, jnp.maximum(min_uc, floor_v), min_uc)
        grad_on = jnp.where(x < 0.0, (min_uc >= floor_v) & (surr_u <= surr_c), surr_u <= surr_c)
    else:
        eff = min_uc
        grad_on = surr_u <= surr_c
    return eff, grad_on


def _eval_hbspo_surr(
    r: jax.Array,
    x: jax.Array,
    eps_lo: jax.Array | float,
    eps_hi: jax.Array | float,
    r_max: jax.Array | float = 2.0,
) -> jax.Array:
    """D2 coupled asymmetric Huber-bounded SPO surrogate (`h_BSPO_v2`, Wave-3 #2 P0 fix).

    Uses a C^1 logarithmic ratio compression above `r_max`:
      `r_tilde(r) = r` for `r <= r_max`, `r_max * (1 + ln(r / r_max))` for `r > r_max`
    so `r * dr_tilde/dr = min(r, r_max)` smoothly for all `r in (0, inf)` with zero `r = r_max` cliff
    and non-vanishing restoring pullback for runaway ratios (`r = 50.0`).
    Asymmetric Huber thresholds (`h_same = 1.5 * eps` on the improvement side `sign(u) == sign(x)`,
    `h_opp = 0.5 * eps` on the opposing side) bound `|d_surr / d_logp| <= 1.5 * r_max * |x| = 3|x|`
    (at `r_max = 2.0`) on BOTH `x > 0` and `x < 0`, while matching REINFORCE/PPO identically at `r = 1`.
    """
    r_f = jnp.maximum(r.astype(jnp.float32), jnp.float32(0.0))
    x_f = x.astype(jnp.float32)
    rm = jnp.maximum(jnp.asarray(r_max, dtype=jnp.float32), jnp.float32(1.0 + 1.0e-6))
    r_hi_safe = jnp.where(r_f > rm, r_f, rm)
    r_tilde = jnp.where(r_f > rm, rm * (jnp.float32(1.0) + jnp.log(r_hi_safe / rm)), r_f)
    u = r_tilde - jnp.float32(1.0)

    eps_lo_f = jnp.asarray(eps_lo, dtype=jnp.float32)
    eps_hi_f = jnp.asarray(eps_hi, dtype=jnp.float32)
    is_pos = x_f >= 0.0
    eps = jnp.maximum(jnp.where(is_pos, eps_hi_f, eps_lo_f), jnp.float32(1.0e-6))
    h_same = jnp.float32(1.5) * eps
    h_opp = jnp.float32(0.5) * eps
    d_pos = jnp.where(is_pos, h_same, h_opp)
    d_neg = jnp.where(is_pos, h_opp, h_same)

    huber_u = jnp.where(
        u > d_pos,
        d_pos * (u - jnp.float32(0.5) * d_pos),
        jnp.where(
            u < -d_neg,
            d_neg * (-u - jnp.float32(0.5) * d_neg),
            jnp.float32(0.5) * u * u,
        ),
    )
    return r_tilde * x_f - (jnp.abs(x_f) / eps) * huber_u


def _huber_loss(diff: jax.Array, delta: float) -> jax.Array:
    abs_d = jnp.abs(diff)
    return jnp.where(abs_d <= delta, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))


def _bce_elem_with_logits(x: jax.Array, y: jax.Array, pos_weight: float = 1.0) -> jax.Array:
    x_f = x.astype(jnp.float32)
    y_f = y.astype(jnp.float32)
    pw = float(pos_weight)
    if abs(pw - 1.0) <= 1.0e-7:
        return jax.nn.softplus(x_f) - x_f * y_f
    return (jnp.float32(pw) * y_f) * jax.nn.softplus(-x_f) + (
        jnp.float32(1.0) - y_f
    ) * jax.nn.softplus(x_f)


def reading_target_aux_loss(
    opp_seat_out: jax.Array,  # [B, 3, 8] f32
    tile_dpts_out: jax.Array,  # [B, 34, 3] f32
    priv_extra_bf16: jax.Array,  # [B, 39, 16] bf16 or u16
    hero_mask: jax.Array,  # [B] bool or f32
    *,
    huber_delta: float = 0.25,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Actor ReadingTarget auxiliary loss decoded directly from `priv_extra_bf16` `[B, 39, 16]`.

    Matches `mahcu_tpu_wire.hpp:2200-2263`:
      - Opp rows `35..37`: tenpai BCE (col 2), 4-class shanten CE (col 0 * 7 -> 0..3),
        dama-tenpai BCE (col 10), opp dora+red Huber (col 11), opp non-furiten live waits Huber (col 12).
      - Tile rows `0..33`: 4x danger-weighted max-dora-wait Huber (col 12, danger=col 11),
        4x pos-weighted any-riichi-wait BCE (col 13), 4x pos-weighted any-dama-wait BCE (col 14).
    """
    priv = lax.stop_gradient(
        lax.bitcast_convert_type(priv_extra_bf16, jnp.bfloat16).astype(jnp.float32)
        if priv_extra_bf16.dtype == jnp.uint16
        else priv_extra_bf16.astype(jnp.float32)
    )
    w = jnp.maximum(hero_mask.astype(jnp.float32), 0.0)
    w_tot = jnp.sum(w)
    inv_w = jnp.where(w_tot > 0.0, 1.0 / jnp.maximum(w_tot, 1.0e-30), 0.0)

    opp_out = opp_seat_out.astype(jnp.float32)
    priv_opp = priv[:, 35:38, :]
    tenpai_tgt = (priv_opp[:, :, 2] > 0.5).astype(jnp.float32)
    l_tenpai = (
        jnp.sum(_bce_elem_with_logits(opp_out[:, :, 0], tenpai_tgt) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    shanten_int = jnp.clip(jnp.rint(priv_opp[:, :, 0] * 7.0).astype(jnp.int32), 0, 3)
    sh_oh = jax.nn.one_hot(shanten_int, 4, dtype=jnp.float32)
    sh_logp = jax.nn.log_softmax(opp_out[:, :, 1:5], axis=-1)
    sh_ce = -jnp.sum(sh_oh * sh_logp, axis=-1)
    l_shanten = jnp.sum(sh_ce * w[:, None]) * inv_w * jnp.float32(1.0 / 3.0)

    dama_tenpai_tgt = (priv_opp[:, :, 10] > 0.5).astype(jnp.float32)
    l_dama_tenpai = (
        jnp.sum(_bce_elem_with_logits(opp_out[:, :, 5], dama_tenpai_tgt) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    opp_dora_tgt = priv_opp[:, :, 11]
    l_opp_dora = (
        jnp.sum(_huber_loss(opp_out[:, :, 6] - opp_dora_tgt, huber_delta) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    opp_live_w_tgt = priv_opp[:, :, 12]
    l_opp_live_w = (
        jnp.sum(_huber_loss(opp_out[:, :, 7] - opp_live_w_tgt, huber_delta) * w[:, None])
        * inv_w
        * jnp.float32(1.0 / 3.0)
    )

    tile_out = tile_dpts_out.astype(jnp.float32)
    priv_tile = priv[:, 0:34, :]
    w_dpts = jnp.where(priv_tile[:, :, 11] > 0.5, jnp.float32(4.0), jnp.float32(1.0))
    max_dora_wait_tgt = priv_tile[:, :, 12]
    l_dpts_huber = (
        jnp.sum(
            _huber_loss(tile_out[:, :, 0] - max_dora_wait_tgt, huber_delta) * w_dpts * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    any_rii_wait_tgt = (priv_tile[:, :, 13] > 0.5).astype(jnp.float32)
    l_rii_wait = (
        jnp.sum(
            _bce_elem_with_logits(tile_out[:, :, 1], any_rii_wait_tgt, pos_weight=4.0) * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    any_dama_wait_tgt = (priv_tile[:, :, 14] > 0.5).astype(jnp.float32)
    l_dama_wait = (
        jnp.sum(
            _bce_elem_with_logits(tile_out[:, :, 2], any_dama_wait_tgt, pos_weight=4.0) * w[:, None]
        )
        * inv_w
        * jnp.float32(1.0 / 34.0)
    )

    total_reading_loss = jnp.float32(1.0 / 8.0) * (
        jnp.float32(1.0) * l_tenpai
        + jnp.float32(0.25) * l_shanten
        + jnp.float32(1.0) * l_dama_tenpai
        + jnp.float32(2.0) * l_opp_dora
        + jnp.float32(2.0) * l_opp_live_w
        + jnp.float32(4.0) * l_dpts_huber
        + jnp.float32(0.5) * l_rii_wait
        + jnp.float32(0.5) * l_dama_wait
    )
    aux = {
        "loss_reading": total_reading_loss,
        "reading_tenpai_bce": l_tenpai,
        "reading_shanten_ce": l_shanten,
        "reading_dama_tenpai_bce": l_dama_tenpai,
        "reading_dpts_huber": l_dpts_huber,
        "reading_rii_wait_bce": l_rii_wait,
    }
    return total_reading_loss, aux


def privq_tql_attn_entropy_loss(
    mean_ent_by_layer: jax.Array,  # [D] f32 normalized attention entropy H^l / ln(39)
    target: float = 0.45,
    start_layer: int = 2,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """TQL per-layer PrivQ attention-entropy floor penalty (arXiv:2602.01439v1).

    Penalizes `mean(relu(target - mean_ent_by_layer[start_layer:]) ** 2)` and logs per-layer
    scalars `privq_attn_ent_l0..l{D-1}` plus `loss_privq_tql_ent`.
    """
    ent_f = mean_ent_by_layer.astype(jnp.float32).reshape(-1)
    n_layers = int(ent_f.shape[0])
    s_idx = min(max(int(start_layer), 0), n_layers)
    if s_idx < n_layers:
        deficit = jax.nn.relu(jnp.float32(target) - ent_f[s_idx:])
        l_tql = jnp.mean(deficit * deficit)
    else:
        l_tql = jnp.float32(0.0)
    aux: dict[str, jax.Array] = {f"privq_attn_ent_l{i}": ent_f[i] for i in range(n_layers)}
    aux["loss_privq_tql_ent"] = l_tql
    return l_tql, aux


def _conditional_riichi_dama_fkl_dense(
    logits_bk: jax.Array,  # [B, 32] f32
    valid_bk: jax.Array,  # [B, 32] bool
    kind_bk: jax.Array,  # [B, 32] i32
    face_bk: jax.Array,  # [B, 32] i32
    decl_rii_bk: jax.Array,  # [B, 32] i32
    has_win: jax.Array,  # [B] bool
    p_dama_target: float,
    *,
    dama_yaku_live_34: jax.Array | None = None,  # [B, 34] f32 from tokens_bf16[:, 0:34, 112]
    one_sided: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds & wins)."""
    s_r = valid_bk & ((kind_bk == 3) | (decl_rii_bk > 0))
    matches_riichi_face = jnp.any(
        s_r[:, None, :] & (face_bk[:, None, :] >= 0) & (face_bk[:, :, None] == face_bk[:, None, :]),
        axis=-1,
    )
    s_d = valid_bk & ((kind_bk == 1) | (kind_bk == 2)) & (decl_rii_bk == 0) & matches_riichi_face
    if one_sided and (dama_yaku_live_34 is not None):
        face_clip = jnp.clip(face_bk, 0, 33)
        b_ar = jnp.arange(logits_bk.shape[0], dtype=jnp.int32)[:, None]
        has_dama_yaku = (face_bk >= 0) & (
            dama_yaku_live_34.astype(jnp.float32)[b_ar, face_clip] >= jnp.float32(0.5)
        )
        s_r = s_r & has_dama_yaku
        s_d = s_d & has_dama_yaku
    rd_active = (~has_win) & jnp.any(s_r, axis=-1) & jnp.any(s_d, axis=-1)
    z = logits_bk.astype(jnp.float32)

    def _masked_lse(mask: jax.Array) -> jax.Array:
        eff_m = mask & rd_active[:, None]
        z_for_max = jnp.where(eff_m, z, jnp.where(rd_active[:, None], -1.0e30, 0.0))
        m_val = lax.stop_gradient(jnp.max(z_for_max, axis=-1, keepdims=True))
        z_in = jnp.where(eff_m, z - m_val, 0.0)
        exp_sum = jnp.sum(jnp.where(eff_m, jnp.exp(z_in), 0.0), axis=-1)
        safe_sum = jnp.where(rd_active, jnp.maximum(exp_sum, 1.0e-30), 1.0)
        return m_val[:, 0] + jnp.log(safe_sum)

    z_d = _masked_lse(s_d)
    z_r = _masked_lse(s_r)
    z_max = lax.stop_gradient(jnp.maximum(z_d, z_r))
    z_dr = z_max + jnp.log(jnp.exp(z_d - z_max) + jnp.exp(z_r - z_max))
    log_p_d = z_d - z_dr
    log_p_r = z_r - z_dr
    p_t = jnp.float32(min(max(float(p_dama_target), 0.0), 1.0))
    if one_sided:
        loss_b = jax.nn.relu(jnp.log(jnp.maximum(p_t, jnp.float32(1.0e-6))) - log_p_d)
    else:
        loss_b = -(p_t * log_p_d + (jnp.float32(1.0) - p_t) * log_p_r)
    return jnp.where(rd_active, loss_b, jnp.float32(0.0)), rd_active


def _conditional_riichi_dama_fkl_ragged(
    logits: jax.Array,  # [TC] f32
    valid_c: jax.Array,  # [TC] bool
    g: jax.Array,  # [TC] i32
    g_safe: jax.Array,  # [TC] i32
    desc_i8: jax.Array,  # [TC, 16] i8
    has_win: jax.Array,  # [B] bool
    batch_size: int,
    p_dama_target: float,
    *,
    dama_yaku_live_34: jax.Array | None = None,  # [B, 34] f32 from tokens_bf16[:, 0:34, 112]
    one_sided: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Ragged-candidate parity implementation of conditional log-space Tenpai-Dama-vs-Riichi FKL."""
    B = batch_size
    kind_c = desc_i8[:, 1].astype(jnp.int32)
    face_c = desc_i8[:, 3].astype(jnp.int32)
    decl_rii_c = desc_i8[:, 6].astype(jnp.int32)
    s_r = valid_c & ((kind_c == 3) | (decl_rii_c > 0))
    face_clip = jnp.clip(face_c, 0, 33)
    rii_face_oh = jnp.where(
        (s_r & (face_c >= 0))[:, None],
        jax.nn.one_hot(face_clip, 34, dtype=jnp.int32),
        jnp.int32(0),
    )
    rii_face_b = jax.ops.segment_sum(rii_face_oh, g, num_segments=B + 1)[:B]  # [B, 34]
    matches_riichi_face = (face_c >= 0) & (rii_face_b[g_safe, face_clip] > 0)
    s_d = valid_c & ((kind_c == 1) | (kind_c == 2)) & (decl_rii_c == 0) & matches_riichi_face
    if one_sided and (dama_yaku_live_34 is not None):
        has_dama_yaku_c = (face_c >= 0) & (
            dama_yaku_live_34.astype(jnp.float32)[g_safe, face_clip] >= jnp.float32(0.5)
        )
        s_r = s_r & has_dama_yaku_c
        s_d = s_d & has_dama_yaku_c
    has_r = jax.ops.segment_sum(s_r.astype(jnp.int32), g, num_segments=B + 1)[:B] > 0
    has_d = jax.ops.segment_sum(s_d.astype(jnp.int32), g, num_segments=B + 1)[:B] > 0
    rd_active = (~has_win) & has_r & has_d
    z = logits.astype(jnp.float32)

    def _seg_masked_lse(mask_c: jax.Array) -> jax.Array:
        eff_c = mask_c & rd_active[g_safe]
        z_for_max = jnp.where(eff_c, z, -1.0e30)
        m_raw = lax.stop_gradient(jax.ops.segment_max(z_for_max, g, num_segments=B + 1)[:B])
        m_val = jnp.where(rd_active, m_raw, 0.0)
        z_in = jnp.where(eff_c, z - m_val[g_safe], 0.0)
        exp_sum = jax.ops.segment_sum(jnp.where(eff_c, jnp.exp(z_in), 0.0), g, num_segments=B + 1)[
            :B
        ]
        safe_sum = jnp.where(rd_active, jnp.maximum(exp_sum, 1.0e-30), 1.0)
        return m_val + jnp.log(safe_sum)

    z_d = _seg_masked_lse(s_d)
    z_r = _seg_masked_lse(s_r)
    z_max = lax.stop_gradient(jnp.maximum(z_d, z_r))
    z_dr = z_max + jnp.log(jnp.exp(z_d - z_max) + jnp.exp(z_r - z_max))
    log_p_d = z_d - z_dr
    log_p_r = z_r - z_dr
    p_t = jnp.float32(min(max(float(p_dama_target), 0.0), 1.0))
    if one_sided:
        loss_b = jax.nn.relu(jnp.log(jnp.maximum(p_t, jnp.float32(1.0e-6))) - log_p_d)
    else:
        loss_b = -(p_t * log_p_d + (jnp.float32(1.0) - p_t) * log_p_r)
    return jnp.where(rd_active, loss_b, jnp.float32(0.0)), rd_active


def kl_cov_selection_weights(
    old_logp: jax.Array,
    adv: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute continuous top-``kl_cov_frac`` positive-covariance selection weights (static XLA).

    Implements the empirical covariance signal from KL-Cov / Clip-Cov (Cui et al., May 2025,
    arXiv:2505.22617):
    ``Cov_i = (old_logp_i - mean_valid(old_logp)) * (adv_i - mean_valid(adv))``, strictly masked
    over ``valid_mask`` so padded/invalid entries never leak into batch means or selection.

    Only tokens with strictly positive covariance (``Cov_i > 0``) receive non-zero weight,
    because negative covariance increases policy entropy. Uses static-shape ``lax.top_k`` bounded
    by ``ceil(kl_cov_frac * N)`` plus a scalar threshold gather ``top_vals[k_valid - 1]`` so
    XLA/TPU shapes remain strictly static regardless of dynamic ``sum(valid_mask)``.

    When ``kl_cov_frac * n_valid < 1.0`` (e.g. small microbatches or 1v3 league batches), the
    selected top-1 positive-covariance token receives fractional weight ``kl_cov_frac * n_valid``
    in ``(0.0, 1.0)`` so ``sum(top_weight) / n_valid == kl_cov_frac`` without small-batch overshoot.
    Ties at the threshold are weighted symmetrically so selection stays permutation-invariant.

    Returns detached ``(top_weight, cov_raw)`` (both float32 matching ``old_logp.shape``).
    """
    frac = float(kl_cov_frac)
    if (not math.isfinite(frac)) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"kl_cov_frac must be finite and in [0.0, 1.0], got {kl_cov_frac!r}")
    if old_logp.shape != adv.shape or old_logp.shape != valid_mask.shape:
        raise ValueError(
            "kl_cov_selection_weights requires matching shapes for old_logp, adv, and valid_mask; "
            f"got old_logp={old_logp.shape}, adv={adv.shape}, valid_mask={valid_mask.shape}"
        )
    orig_shape = old_logp.shape
    flat_size = int(old_logp.size)
    if frac <= 0.0 or flat_size == 0:
        return (
            jnp.zeros(orig_shape, dtype=jnp.float32),
            jnp.zeros(orig_shape, dtype=jnp.float32),
        )

    valid_b = lax.stop_gradient(valid_mask.astype(jnp.bool_).reshape(-1))
    old_lp_f = lax.stop_gradient(old_logp.astype(jnp.float32).reshape(-1))
    adv_f = lax.stop_gradient(adv.astype(jnp.float32).reshape(-1))

    # Sanitize invalid slots before reduction so NaN/Inf/-1e30 padding never leaks.
    old_lp_safe = jnp.where(valid_b, old_lp_f, jnp.float32(0.0))
    adv_safe = jnp.where(valid_b, adv_f, jnp.float32(0.0))
    n_valid_i = jnp.sum(valid_b.astype(jnp.int32))
    n_valid_f = n_valid_i.astype(jnp.float32)
    inv_n_valid = jnp.where(
        n_valid_i > jnp.int32(0),
        jnp.float32(1.0) / jnp.maximum(n_valid_f, jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    mean_old_lp = jnp.sum(old_lp_safe) * inv_n_valid
    mean_adv = jnp.sum(adv_safe) * inv_n_valid
    cov_raw = jnp.where(
        valid_b,
        (old_lp_safe - mean_old_lp) * (adv_safe - mean_adv),
        jnp.float32(0.0),
    )
    cov_masked = jnp.where(valid_b, cov_raw, jnp.float32(-jnp.inf))

    k_cap = min(flat_size, max(1, math.ceil(frac * flat_size)))
    top_vals, _ = lax.top_k(cov_masked, k_cap)
    target_mass = jnp.float32(frac) * n_valid_f
    k_raw = jnp.rint(target_mass).astype(jnp.int32)
    k_max = jnp.minimum(jnp.maximum(n_valid_i, jnp.int32(1)), jnp.int32(k_cap))
    k_valid = jnp.clip(k_raw, jnp.int32(1), k_max)
    thresh = top_vals[k_valid - jnp.int32(1)]

    top_mask = valid_b & (cov_raw >= thresh) & (cov_raw > jnp.float32(0.0))
    elem_weight = jnp.minimum(jnp.float32(1.0), target_mass)
    top_weight = jnp.where(top_mask, elem_weight, jnp.float32(0.0))
    return (
        lax.stop_gradient(top_weight.reshape(orig_shape)),
        lax.stop_gradient(cov_raw.reshape(orig_shape)),
    )


def kl_cov_selection_mask(
    old_logp: jax.Array,
    adv: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
) -> tuple[jax.Array, jax.Array]:
    """Boolean support mask for ``kl_cov_selection_weights`` (``top_weight > 0.0``)."""
    top_weight, cov_raw = kl_cov_selection_weights(
        old_logp=old_logp,
        adv=adv,
        valid_mask=valid_mask,
        kl_cov_frac=kl_cov_frac,
    )
    return top_weight > jnp.float32(0.0), cov_raw


def compute_kl_cov_penalty(
    old_logp: jax.Array,
    adv: jax.Array,
    kl_per_token: jax.Array,
    valid_mask: jax.Array,
    *,
    kl_cov_frac: float,
    kl_cov_coef: float,
    denom: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute the KL-Cov surgical entropy-collapse KL penalty and scalar telemetry.

    Follows Cui et al. (May 2025, arXiv:2505.22617, Eq. 13-14) with per-valid-token normalization
    matching PPO token-mean aggregation:
      ``kl_cov_loss = kl_cov_coef * sum(top_weight * kl_per_token) / max(1, denom)``
    where ``top_weight`` is in ``[0.0, 1.0]`` (fractional ``frac * n_valid`` when
    ``frac * n_valid < 1.0`` to avoid small-microbatch overshoot) and ``denom`` defaults to
    ``sum(valid_mask)`` (and equals ``pg_denom`` inside ``actor_minibatch_loss``, matching
    ``l_pg`` and ``l_reg``).

    Returns ``(kl_cov_loss, metrics)`` with scalar telemetry keys:
      - ``kl_cov_loss``: detached scalar KL-Cov penalty added to the objective.
      - ``kl_cov_active_frac``: effective selected weight ``sum(top_weight) / max(1, n_valid)``.
      - ``kl_cov_pos_cov_mean``: weighted mean positive ``Cov_i`` over selected tokens.
    """
    frac = float(kl_cov_frac)
    coef = float(kl_cov_coef)
    if (not math.isfinite(frac)) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"kl_cov_frac must be finite and in [0.0, 1.0], got {kl_cov_frac!r}")
    if (not math.isfinite(coef)) or coef < 0.0:
        raise ValueError(f"kl_cov_coef must be finite and >= 0.0, got {kl_cov_coef!r}")
    if (
        old_logp.shape != adv.shape
        or old_logp.shape != valid_mask.shape
        or old_logp.shape != kl_per_token.shape
    ):
        raise ValueError(
            "compute_kl_cov_penalty requires matching shapes for old_logp, adv, kl_per_token, "
            f"and valid_mask; got old_logp={old_logp.shape}, adv={adv.shape}, "
            f"kl_per_token={kl_per_token.shape}, valid_mask={valid_mask.shape}"
        )
    zero = jnp.float32(0.0)
    if frac <= 0.0 or coef <= 0.0 or int(old_logp.size) == 0:
        return zero, {
            "kl_cov_loss": zero,
            "kl_cov_active_frac": zero,
            "kl_cov_pos_cov_mean": zero,
        }

    top_weight, cov_raw = kl_cov_selection_weights(
        old_logp=old_logp,
        adv=adv,
        valid_mask=valid_mask,
        kl_cov_frac=frac,
    )
    valid_b = lax.stop_gradient(valid_mask.astype(jnp.bool_))
    n_valid_f = jnp.sum(valid_b.astype(jnp.float32))
    denom_f = (
        jnp.maximum(lax.stop_gradient(denom.astype(jnp.float32)), jnp.float32(1.0))
        if denom is not None
        else jnp.maximum(n_valid_f, jnp.float32(1.0))
    )
    kl_f = kl_per_token.astype(jnp.float32)
    sel_b = top_weight > zero
    l_kl_cov = jnp.float32(coef) * (jnp.sum(jnp.where(sel_b, top_weight * kl_f, zero)) / denom_f)

    w_sum = jnp.sum(top_weight)
    active_frac = jnp.where(
        n_valid_f > zero,
        w_sum / jnp.maximum(n_valid_f, jnp.float32(1.0)),
        zero,
    )
    pos_cov_mean = jnp.where(
        w_sum > zero,
        jnp.sum(top_weight * cov_raw) / jnp.maximum(w_sum, jnp.float32(1.0e-30)),
        zero,
    )
    return l_kl_cov, {
        "kl_cov_loss": lax.stop_gradient(l_kl_cov),
        "kl_cov_active_frac": lax.stop_gradient(active_frac),
        "kl_cov_pos_cov_mean": lax.stop_gradient(pos_cov_mean),
    }


class _TapBackboneVertProxy:
    """Zero-copy trace-time proxy capturing `tap_sb` from `backbone_vert_train.prestacked_sb`."""

    def __init__(self, orig: Any, tap_stage: int, sink: list[jax.Array]) -> None:
        self._orig = orig
        self._tap_stage = int(tap_stage)
        self._sink = sink

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig(*args, **kwargs)

    def prestacked_sb(
        self, sw: Any, cfg: V72ModelConfig, r0_sb: jax.Array, **kwargs: Any
    ) -> jax.Array:
        res = self._orig.prestacked_sb(sw, cfg, r0_sb, tap_stage=self._tap_stage, **kwargs)
        if isinstance(res, tuple) and len(res) == 2:
            enc_sb, tap_sb = res
            self._sink.append(tap_sb)
            return enc_sb
        return res


def _score_tapped_loop_logits(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    tap_raw: jax.Array,
    batch_size: int,
    *,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    desc_bk: jax.Array | None,
    cand_feat_bf16: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array,
    use_dense_bk: bool,
    kernel_ops: dict[str, Any] | None,
) -> jax.Array:
    """Score already final-normed tapped loop representation with sg(`scorer.*` / `readout.*`)."""
    ops = kernel_ops or {}
    tap_norm = tap_raw
    scorer_sg_params: ParamsDict = {
        k: (
            lax.stop_gradient(v)
            if (k.startswith(("scorer.", "readout.")) or k == "final_norm.gamma")
            else v
        )
        for k, v in actor_params.items()
        if k not in ("scorer.w_q_pub_rank4", "scorer.b_q_pub_rank4")
    }
    is_sb = int(tap_norm.shape[1]) != SEQ_LEN
    if cfg.uses_per_tile_readout:
        logits_pt = _per_tile_readout_dispatch(
            scorer_sg_params,
            cfg,
            tap_norm,
            is_sb=is_sb,
            orig_b=batch_size,
            desc_bk=desc_bk,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
        )
        assert logits_pt is not None
        return logits_pt
    cf_bf = (
        lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
        if (cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16)
        else cand_feat_bf16
    )
    has_v73_scorer = (
        ("scorer.w_hero_seat" in scorer_sg_params)
        or ("scorer.chi_geom_emb" in scorer_sg_params)
        or ("scorer.w_cand_feat" in scorer_sg_params)
    )
    all_k_fn = ops.get("edit_scorer_all_k")
    all_k_supports_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "cand_feat_bf16")
    all_k_supports_q_pub = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "skip_q_pub_head")
    use_all_k = (all_k_fn is not None) and (
        (not (has_v73_scorer or cf_bf is not None)) or all_k_supports_v73
    )
    use_cand_direct_vmem = (
        (not cfg.is_priv_qcritic)
        and ("scorer.w_cand_direct" in scorer_sg_params)
        and (cf_bf is not None)
    )
    cfg_ak = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_vmem else cfg
    used_vmem = False
    if is_sb and use_all_k and all_k_fn is not None and _fn_accepts_kwarg(all_k_fn, "enc_sb"):
        used_vmem = True
        kw_s: dict[str, Any] = {}
        if all_k_supports_v73 and cf_bf is not None:
            kw_s["cand_feat_bf16"] = cf_bf
        if all_k_supports_q_pub:
            kw_s["skip_q_pub_head"] = True
        logits_k1, _, _ = all_k_fn(
            scorer_sg_params,
            cfg_ak,
            None,
            desc_i8,
            cand_game_id,
            desc_bk=desc_bk,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
            enc_sb=tap_norm,
            orig_B=batch_size,
            **kw_s,
        )
    else:
        if is_sb:
            unpack_fn = ops.get("unpack_games_3")
            n_sb = int(tap_norm.shape[0])
            if unpack_fn is not None:
                tap_b39 = unpack_fn(tap_norm, n_sb, batch_size)
            else:
                tap_b39 = tap_norm[:, : 3 * SEQ_LEN, :].reshape(
                    n_sb * 3, SEQ_LEN, tap_norm.shape[-1]
                )[:batch_size]
        else:
            tap_b39 = tap_norm
        logits_k1, _, _ = edit_scorer_forward(
            scorer_sg_params,
            cfg,
            tap_b39,
            desc_i8,
            cand_game_id,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_bf,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=use_dense_bk,
            skip_q_pub_head=True,
            custom_gather_fn=ops.get("edit_scorer_gather"),
        )
    if used_vmem and use_cand_direct_vmem:
        assert cf_bf is not None
        logits_k1 = _apply_cand_direct_post_vmem(
            scorer_sg_params,
            cfg,
            logits_k1,
            desc_bk=desc_bk,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            cand_feat_bf16=cf_bf,
            batch_size=batch_size,
        )
    return logits_k1


def _extract_packed_col112_f32(tok_tile_u32: jax.Array) -> jax.Array:
    """Extract dense `col112` (`dama_yaku_live_frac`) `[..., 34]` f32 from `S2[104..120]`."""
    u32 = jnp.uint32
    lead = tok_tile_u32.shape[:-1]
    pairs = tok_tile_u32[..., 360:377].astype(u32)
    lo = lax.bitcast_convert_type(pairs << u32(16), jnp.float32)
    hi = lax.bitcast_convert_type(pairs & u32(0xFFFF0000), jnp.float32)
    return jnp.stack([lo, hi], axis=-1).reshape((*lead, 34))


def actor_minibatch_loss(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_bf16: jax.Array | None = None,  # [B, 39, 112] or [B, 39, 128] bf16/u16
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    desc_i8: jax.Array | None = None,  # [max_TC, 16] i8 (legacy compact path)
    cand_game_id: jax.Array | None = None,  # [max_TC] i32 (legacy compact path)
    desc_bk: jax.Array | None = None,  # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] bf16/u16 (v7.3)
    legal_counts: jax.Array,  # [B] u8/i32
    chosen_flat: jax.Array | None = None,  # [B] i32 (legacy)
    chosen_local: jax.Array | None = None,  # [B] i32 in 0..31 (Wave-8 dense path)
    old_logp: jax.Array,  # [B, 32] or [max_TC] f32
    ema_logp: jax.Array | None = None,  # [B, 32] or [max_TC] f32
    q_priv: jax.Array,  # [B, 32] or [max_TC] f32 (stop_grad)
    adv_td: jax.Array,  # [B] f32
    hero_mask: jax.Array,  # [B] bool
    rank4_soft_tgt: jax.Array,  # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,  # [B] f32
    hlgauss_mask: jax.Array,  # [B] f32
    b1_target_u8: jax.Array,  # [B, 4, 37] u8
    b2_wait_u64: jax.Array,  # [B, 3] u64 or [B, 3, 2] u32
    b2_danger_u64: jax.Array,  # [B, 3] u64 or [B, 3, 2] u32
    alpha_q: jax.Array,  # scalar f32
    ent_scale: jax.Array,  # scalar f32
    kl_unif_beta: jax.Array | None = None,  # optional scheduled scalar f32
    kl_ema_beta: jax.Array | None = None,  # optional scheduled scalar f32 (cosine/powerlaw anneal)
    reading_target_weight: jax.Array
    | float
    | None = None,  # optional scheduled scalar f32 (cosine anneal)
    kl_unif_fwd_scale: jax.Array
    | float
    | None = 1.0,  # optional scheduled scalar f32 (Ataraxos fwd-KL anneal)
    cand_offsets: jax.Array | None = None,  # [B] i32 (enables zero-scatter dense MXU EditScorer)
    cstar_cat: jax.Array | None = None,  # optional [4] f32 lagged-EMA c*_kappa (VR-1D)
    adv_spread_thr: jax.Array
    | float
    | None = None,  # optional scalar f32 Mode-1 S_spread threshold
    clip_lo_override: jax.Array | float | None = None,
    clip_hi_override: jax.Array | float | None = None,
    is_on_policy_ep0: bool | jax.Array = True,
    v_state: jax.Array | None = None,  # optional [B] f32 action-independent PrivQ ValueHead for c*
    skip_actor_value_head: bool = True,  # skip dead unread Actor ValueHead when PrivQCritic is active
    opd_sigma_star: jax.Array | None = None,  # optional [B, 32] f32 Phase-4C purified search target
    opd_hard_mask: jax.Array | None = None,  # optional [B] bool strictly public VoI hard-turn mask
    opd_surp_w: jax.Array | None = None,  # optional [B] f32 KataGo surprise weight w_surp
    opd_delta_jensen: jax.Array | None = None,  # optional [B] f32 Theorem-G4 Jensen gap telemetry
    opd_gamma_purif: jax.Array
    | None = None,  # optional [B] f32 Obscuro purification gamma telemetry
    opd_inv_global_w: jax.Array
    | float
    | None = None,  # P0-02: global n_grp / sum(w_surp[hard]) denominator
    opd_q_completed_bk: jax.Array
    | None = None,  # OPD-P0-6: optional [B, 32] f32 search completed Q for override calibration
    opd_override_mask: jax.Array
    | None = None,  # OPD-P1-9: optional [B] bool/u8 SPARTA-accepted override mask
    opd_dq_gain: jax.Array
    | None = None,  # OPD-P1-9: optional [B] f32 EV gain for override FKL weighting
    q_beh_bk: jax.Array
    | None = None,  # Wave-3: optional [B, 32] (or [max_TC]) f32 behavior sampling probs
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16/u16 for Actor ReadingTarget aux loss
    priv_q_rank4_probs: jax.Array
    | None = None,  # ABC-1b: optional [B, 32, 4] (or [B, 4] / [TC, 4]) from privq_ema
    priv_v_rank4_probs: jax.Array | None = None,  # ABC-2: optional [B, 4, 4] from privq_ema
    priv_v_hlg_probs: jax.Array | None = None,  # ABC-2: optional [B, 21] from privq_ema
    actor_qpub_active: jax.Array | bool = False,  # warmup gate gen > max(critic_warmup, 40)
    loop_kd_weight: float | None = None,  # RLTT intermediate self-distillation KL(sg(pi^K)||pi^k)
    ks_teacher_logp: jax.Array | None = None,  # optional [B, 32] f32 temp-scaled H711 log_softmax
    ks_beta: jax.Array | float | None = None,  # optional scalar f32 online kickstarting weight
    si_batch: SingleIntervActorBatch | None = None,  # optional Report #5 single-interv batch
    sub_group_size: int
    | None = None,  # optional fused-microbatch subgroup size for exact n_act norm
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick Actor Coupled-Clipping DR/VRPO + Forward-KL EMAgnet + Aux loss."""
    if rl_cfg.adv_spread_filter_q > 0.0:
        raise ValueError(
            "adv_spread_filter_q > 0 violates Strategy Fusion (Theorem G6/CF1): "
            "filtering policy gradients on hidden-world privileged Q-spread biases "
            "the public-state actor objective and is disabled."
        )
    if tokens_packed is not None:
        B = tokens_packed[0].shape[0]
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        B = tokens_bf16.shape[0]
    hero_b = hero_mask.astype(jnp.bool_)
    hero_f = hero_b.astype(jnp.float32)
    skip_bh = (float(rl_cfg.b1_weight) <= 0.0) and (float(rl_cfg.b2_weight) <= 0.0)
    b1_tgt: jax.Array | None = None
    b1_row: jax.Array | None = None
    b1_col: jax.Array | None = None
    if not skip_bh:
        b1_tgt = jnp.where(hero_b[:, None, None], b1_target_u8.astype(jnp.float32), 0.0)
        b1_row = jnp.sum(b1_tgt, axis=-1)  # [B, 4]
        b1_col = jnp.sum(b1_tgt, axis=-2)  # [B, 37]

    act_rk4_w = (
        float(rl_cfg.actor_rank4_weight)
        if float(getattr(rl_cfg, "actor_rank4_weight", -1.0)) >= 0.0
        else float(rl_cfg.rank4_weight)
    )
    act_hlg_w = (
        float(rl_cfg.actor_hlgauss_weight)
        if float(getattr(rl_cfg, "actor_hlgauss_weight", -1.0)) >= 0.0
        else float(rl_cfg.hlgauss_weight)
    )
    skip_vh = bool(skip_actor_value_head or (act_rk4_w <= 0.0 and act_hlg_w <= 0.0))
    use_dense_bk = (desc_bk is not None) or (cand_offsets is not None)
    if (ks_teacher_logp is not None) and (ks_beta is not None) and (not use_dense_bk):
        raise ValueError("Online Kickstarting requires dense [B, 32] action_logits (desc_bk)")
    qpub_w_cfg = float(getattr(rl_cfg, "actor_qpub_rank4_weight", 0.0))
    want_qpub = bool((qpub_w_cfg > 0.0) and (priv_q_rank4_probs is not None))
    qpub_fwd_kw: dict[str, Any] = {}
    if _fn_accepts_kwarg(forward_model, "skip_q_pub_head"):
        qpub_fwd_kw["skip_q_pub_head"] = not want_qpub
    elif _fn_accepts_kwarg(forward_model, "emit_q_pub_rank4"):
        qpub_fwd_kw["emit_q_pub_rank4"] = want_qpub
    eff_loop_kd_w = (
        float(loop_kd_weight)
        if loop_kd_weight is not None
        else float(getattr(rl_cfg, "loop_kd_weight", 0.0))
    )
    _lb_fn = getattr(cfg, "loop_boundary_stage", None)
    tap_stage_rltt: int | None = _lb_fn(0) if (eff_loop_kd_w > 0.0 and callable(_lb_fn)) else None
    use_rltt = bool(eff_loop_kd_w > 0.0 and tap_stage_rltt is not None)
    eff_kernel_ops = kernel_ops
    tap_sink: list[jax.Array] = []
    if use_rltt:
        assert tap_stage_rltt is not None
        if _fn_accepts_kwarg(forward_model, "tap_stage"):
            qpub_fwd_kw["tap_stage"] = tap_stage_rltt
        elif kernel_ops is not None:
            bb_v = kernel_ops.get("backbone_vert_train") or kernel_ops.get("backbone_vert_fn")
            if (
                bb_v is not None
                and hasattr(bb_v, "prestacked_sb")
                and _fn_accepts_kwarg(bb_v.prestacked_sb, "tap_stage")
            ):
                eff_kernel_ops = dict(kernel_ops)
                proxy_bb = _TapBackboneVertProxy(bb_v, tap_stage_rltt, tap_sink)
                if "backbone_vert_train" in eff_kernel_ops:
                    eff_kernel_ops["backbone_vert_train"] = proxy_bb
                if "backbone_vert_fn" in eff_kernel_ops:
                    eff_kernel_ops["backbone_vert_fn"] = proxy_bb
    out = forward_model(
        actor_params,
        cfg,
        tokens_bf16,
        tokens_packed=tokens_packed,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_i8=desc_i8,
        cand_game_id=cand_game_id,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_bf16,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        return_dense_bk=use_dense_bk,
        cd1_row_sums=None,
        cd1_col_sums=None,
        skip_value_head=skip_vh,
        skip_belief_heads=skip_bh,
        kernel_ops=eff_kernel_ops,
        **qpub_fwd_kw,
    )
    assert out.action_logits is not None

    active_b = (legal_counts.astype(jnp.int32) >= 2) & hero_b
    c_lo = rl_cfg.clip_lo if clip_lo_override is None else clip_lo_override
    c_hi = rl_cfg.clip_hi if clip_hi_override is None else clip_hi_override
    r_lo = 1.0 - c_lo
    r_hi = 1.0 + c_hi
    use_hbspo = bool(getattr(rl_cfg, "use_hbspo", False))
    hbspo_eps_mult = float(getattr(rl_cfg, "hbspo_eps_mult", 1.4))
    hbspo_r_max = float(getattr(rl_cfg, "hbspo_r_max", 2.0))
    hbspo_eps_lo = jnp.asarray(c_lo, dtype=jnp.float32) * jnp.float32(hbspo_eps_mult)
    hbspo_eps_hi = jnp.asarray(c_hi, dtype=jnp.float32) * jnp.float32(hbspo_eps_mult)
    cispo_w = float(getattr(rl_cfg, "cispo_weight", 0.0))
    cispo_eps_lo_cfg = float(getattr(rl_cfg, "cispo_eps_lo", -1.0))
    cispo_eps_hi_cfg = float(getattr(rl_cfg, "cispo_eps_hi", -1.0))
    if cispo_w > 0.0 and use_hbspo:
        raise ValueError("cispo_weight > 0.0 is mutually exclusive with use_hbspo=True")
    cispo_r_lo = (
        (jnp.float32(1.0 - cispo_eps_lo_cfg) if cispo_eps_lo_cfg >= 0.0 else r_lo)
        if cispo_w > 0.0
        else r_lo
    )
    cispo_r_hi = (
        (jnp.float32(1.0 + cispo_eps_hi_cfg) if cispo_eps_hi_cfg >= 0.0 else r_hi)
        if cispo_w > 0.0
        else r_hi
    )
    ch_logp: jax.Array | None = None
    ch_old_lp: jax.Array | None = None
    inv_adv_scale = (1.0 / float(rl_cfg.adv_fixed_scale)) if rl_cfg.adv_fixed_scale > 0.0 else 1.0
    a_td = lax.stop_gradient(adv_td.astype(jnp.float32))
    cat_w_lut = jnp.asarray(rl_cfg.ent_cat_weights, dtype=jnp.float32)
    fwd_unif_w_lut = jnp.asarray(rl_cfg.kl_unif_fwd_cat_weights, dtype=jnp.float32)
    use_fwd_unif = any(float(w) > 0.0 for w in rl_cfg.kl_unif_fwd_cat_weights)
    use_kl_ema = bool(
        (float(rl_cfg.kl_ema_beta) > 0.0)
        or (
            float(getattr(rl_cfg, "kl_ema_end", -1.0)) > 0.0
            and float(getattr(rl_cfg, "kl_ema_power", 0.0)) <= 0.0
        )
        or (kl_ema_beta is not None)
    )
    ke_b: jax.Array | float = (
        kl_ema_beta.astype(jnp.float32) if kl_ema_beta is not None else float(rl_cfg.kl_ema_beta)
    )
    rd_beta = float(getattr(rl_cfg, "kl_riichi_dama_beta", 0.0))
    use_rd_fkl = rd_beta > 0.0
    kl_cov_frac_cfg = float(getattr(rl_cfg, "kl_cov_frac", 0.0))
    kl_cov_coef_cfg = float(getattr(rl_cfg, "kl_cov_coef", 0.0))
    kl_cov_mode_cfg = str(getattr(rl_cfg, "kl_cov_mode", "clip_cov")).strip().lower()
    use_kl_cov = bool((kl_cov_frac_cfg > 0.0) and (kl_cov_coef_cfg > 0.0))
    if use_kl_cov and kl_cov_mode_cfg not in ("clip_cov", "ema", "old"):
        raise ValueError(f"Unsupported kl_cov_mode={kl_cov_mode_cfg!r}; expected clip_cov|ema|old")
    if use_kl_cov and kl_cov_mode_cfg == "ema" and ema_logp is None:
        raise ValueError("kl_cov_mode='ema' requires ema_logp to be provided (got ema_logp=None)")
    if use_kl_ema and ema_logp is None:
        raise ValueError("kl_ema requires ema_logp to be provided (got ema_logp=None)")
    p_dama_tgt = float(getattr(rl_cfg, "p_dama_target", 0.25))
    rd_one_sided = bool(getattr(rl_cfg, "kl_riichi_dama_one_sided", False))
    dama_yaku_live_34: jax.Array | None = None
    if use_rd_fkl and rd_one_sided:
        if tokens_packed is not None:
            dama_yaku_live_34 = _extract_packed_col112_f32(tokens_packed[0])
        elif tokens_bf16 is not None and (tokens_bf16.shape[-1] >= 113):
            dama_yaku_live_34 = (
                lax.bitcast_convert_type(tokens_bf16[:, 0:34, 112], jnp.bfloat16).astype(
                    jnp.float32
                )
                if tokens_bf16.dtype == jnp.uint16
                else tokens_bf16[:, 0:34, 112].astype(jnp.float32)
            )
    dr_p_gate_p0 = float(getattr(rl_cfg, "dr_p_gate_p0", 0.0))
    # R-02 P0 FIX: disable kuba_baseline unconditionally under DR (gate to ep==0 ONLY when DR is off!)
    kuba_possible = bool(rl_cfg.kuba_baseline and (not rl_cfg.dr_control_variate))
    kuba_is_static = isinstance(is_on_policy_ep0, bool)
    use_kuba = bool(kuba_possible and (is_on_policy_ep0 if kuba_is_static else True))
    pure_vhead_mode = (
        (not rl_cfg.use_q_boost)
        and (float(rl_cfg.alpha_q_start) <= 0.0)
        and (float(rl_cfg.alpha_q_end) <= 0.0)
    )
    use_vr_baseline = bool(
        ((rl_cfg.dr_control_variate and rl_cfg.live_vpi) or use_kuba) and (not pure_vhead_mode)
    )
    use_cstar_w = bool(
        rl_cfg.dr_control_variate and rl_cfg.adaptive_dr_cstar and (cstar_cat is not None)
    )
    want_spread_mask = bool((rl_cfg.adv_spread_filter_q > 0.0) and (adv_spread_thr is not None))
    use_opd = (opd_sigma_star is not None) and (float(rl_cfg.opd_lambda) > 0.0)
    use_ks = (ks_teacher_logp is not None) and (ks_beta is not None)
    static_zero_alpha_q = bool(
        use_dense_bk
        and pure_vhead_mode
        and isinstance(alpha_q, (int, float))
        and float(alpha_q) <= 0.0
        and (not rl_cfg.dr_control_variate)
        and (not use_vr_baseline)
        and (not want_spread_mask)
        and (not use_cstar_w)
        and (not use_kl_cov)
        and (q_beh_bk is None)
        and (not use_opd)
        and (not use_ks)
        and (not want_qpub)
        and (not rl_cfg.adaptive_dr_cstar)
    )
    s_spread: jax.Array | None = None
    _cstar_dense: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    _cstar_ragged: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None
    logits_bk: jax.Array | None = None
    logp_bk: jax.Array | None = None
    pi_bk: jax.Array | None = None
    valid_bk: jax.Array | None = None
    old_lp_bk: jax.Array | None = None
    ema_lp_bk: jax.Array | None = None
    p_old_bk: jax.Array | None = None
    z_old: jax.Array | None = None
    v_exp_old: jax.Array | None = None
    phi_bk: jax.Array | None = None
    q_sg_bk: jax.Array | None = None
    a_q_bk: jax.Array | None = None
    w_q_bk: jax.Array | None = None
    ch_mask: jax.Array | None = None
    ch_local: jax.Array | None = None
    flat_src: jax.Array | None = None
    valid_c: jax.Array | None = None
    p_old_c_rag: jax.Array | None = None
    g_rag: jax.Array | None = None
    g_safe_rag: jax.Array | None = None
    logp_rag: jax.Array | None = None
    pi_rag: jax.Array | None = None
    kl_rd_b: jax.Array = jnp.zeros((B,), dtype=jnp.float32)
    rd_active_b: jax.Array = jnp.zeros((B,), dtype=jnp.bool_)
    ch_old_lp_cov: jax.Array | None = None
    kl_cov_target_b: jax.Array | None = None

    if use_dense_bk:
        # Zero-segment_sum dense [B, 32] actor loss (eliminates 11 VPU scatter reductions!)
        K_MAX = 32
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        lc_i32 = legal_counts.astype(jnp.int32)[:, None]
        valid_bk = slot_k < lc_i32
        flat_src = None
        if (
            desc_bk is None
            or old_logp.ndim != 2
            or (ema_logp is not None and ema_logp.ndim != 2)
            or ((not static_zero_alpha_q) and q_priv.ndim != 2)
            or (q_beh_bk is not None and q_beh_bk.ndim != 2)
        ):
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
            flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, TC - 1), 0)

        logits_bk = out.action_logits  # [B, 32] f32 directly (no [B,32]->[TC] scatter!)
        masked_logits = jnp.where(valid_bk, logits_bk, -1.0e30)
        logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_logits, axis=-1), -1.0e30)
        pi_bk = jnp.where(valid_bk, jnp.exp(logp_bk), 0.0)

        old_lp_bk = (
            lax.stop_gradient(old_logp.astype(jnp.float32))
            if old_logp.ndim == 2
            else lax.stop_gradient(old_logp.astype(jnp.float32))[flat_src]
        )
        ema_lp_bk = (
            None
            if ema_logp is None
            else (
                lax.stop_gradient(ema_logp.astype(jnp.float32))
                if ema_logp.ndim == 2
                else lax.stop_gradient(ema_logp.astype(jnp.float32))[flat_src]
            )
        )
        if desc_bk is not None:
            kind_bk = desc_bk[:, :, 1].astype(jnp.int32)
            face_bk = desc_bk[:, :, 3].astype(jnp.int32)
            decl_rii_bk = desc_bk[:, :, 6].astype(jnp.int32)
        else:
            assert desc_i8 is not None and flat_src is not None
            kind_bk = desc_i8[flat_src, 1].astype(jnp.int32)
            face_bk = desc_i8[flat_src, 3].astype(jnp.int32)
            decl_rii_bk = desc_i8[flat_src, 6].astype(jnp.int32)
        has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
        has_riichi = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
        has_meld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
        has_disc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
        cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))
        if use_rd_fkl:
            kl_rd_b, rd_active_b = _conditional_riichi_dama_fkl_dense(
                logits_bk,
                valid_bk,
                kind_bk,
                face_bk,
                decl_rii_bk,
                has_win,
                p_dama_tgt,
                dama_yaku_live_34=dama_yaku_live_34,
                one_sided=rd_one_sided,
            )

        if chosen_local is not None:
            ch_local = jnp.clip(chosen_local.astype(jnp.int32), 0, K_MAX - 1)
        else:
            assert chosen_flat is not None and cand_offsets is not None
            ch_local = jnp.clip(
                chosen_flat.astype(jnp.int32) - cand_offsets.astype(jnp.int32), 0, K_MAX - 1
            )
        ch_mask = jnp.arange(K_MAX, dtype=jnp.int32)[None, :] == ch_local[:, None]

        if static_zero_alpha_q:
            adv_unscaled = a_td
            adv_eff = lax.stop_gradient(a_td * inv_adv_scale)
            ch_lp_raw = jnp.sum(jnp.where(ch_mask, logp_bk, jnp.float32(0.0)), axis=-1)
            ch_old_raw = jnp.sum(jnp.where(ch_mask, old_lp_bk, jnp.float32(0.0)), axis=-1)
            ch_ratio = jnp.exp(jnp.clip(ch_lp_raw - ch_old_raw, -20.0, 20.0))
            ch_ratio_clip = jnp.clip(ch_ratio, r_lo, r_hi)
            if cispo_w > 0.0:
                ch_fin_s = jnp.isfinite(ch_old_raw) & active_b
                ch_logp = jnp.where(ch_fin_s, ch_lp_raw, jnp.float32(0.0))
                ch_old_lp = jnp.where(ch_fin_s, ch_old_raw, jnp.float32(0.0))
            rho_off_ch = jnp.ones((B,), dtype=jnp.float32)
            sum_pold_hq = jnp.zeros((B,), dtype=jnp.float32)
            sum_pold_w_hq = jnp.zeros((B,), dtype=jnp.float32)
            ch_w_hq = jnp.zeros((B,), dtype=jnp.float32)
        else:
            q_sg_bk = (
                lax.stop_gradient(q_priv.astype(jnp.float32))
                if q_priv.ndim == 2
                else lax.stop_gradient(q_priv.astype(jnp.float32))[flat_src]
            )
            p_old_raw_bk = jnp.where(valid_bk, jnp.exp(old_lp_bk), 0.0)
            z_old = jnp.sum(p_old_raw_bk, axis=-1)
            p_old_bk = jnp.where(
                valid_bk,
                jnp.where(
                    z_old[:, None] > 1.0e-7,
                    p_old_raw_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                    p_old_raw_bk,
                ),
                0.0,
            )
            v_exp_old = jnp.sum(p_old_bk * q_sg_bk, axis=-1)

            if use_vr_baseline:
                pi_b_bk = lax.stop_gradient(pi_bk) if rl_cfg.live_vpi else p_old_bk
                e1 = jnp.sum(jnp.where(valid_bk, pi_b_bk * q_sg_bk, 0.0), axis=-1)
                if use_kuba:
                    pi_b2 = pi_b_bk * pi_b_bk
                    s2 = jnp.sum(jnp.where(valid_bk, pi_b2, 0.0), axis=-1)
                    e2 = jnp.sum(jnp.where(valid_bk, pi_b2 * q_sg_bk, 0.0), axis=-1)
                    one_m_s2 = 1.0 - s2
                    b_kuba = jnp.where(
                        one_m_s2 > 1.0e-4,
                        ((1.0 + s2) * e1 - 2.0 * e2) / jnp.maximum(one_m_s2, 1.0e-4),
                        e1,
                    )
                    b_base = b_kuba if kuba_is_static else jnp.where(is_on_policy_ep0, b_kuba, e1)
                else:
                    b_base = e1
                b_base = lax.stop_gradient(b_base)
                adv_unscaled = lax.stop_gradient(a_td + (v_exp_old - b_base))
                adv_eff = lax.stop_gradient(adv_unscaled * inv_adv_scale)
            else:
                b_base = v_exp_old
                adv_unscaled = a_td
                adv_eff = lax.stop_gradient(a_td * inv_adv_scale)

            if want_spread_mask:
                dq_old_bk = jnp.where(valid_bk, q_sg_bk - v_exp_old[:, None], 0.0)
                s_spread = lax.stop_gradient(
                    jnp.sqrt(jnp.maximum(jnp.sum(p_old_bk * dq_old_bk * dq_old_bk, axis=-1), 0.0))
                )

            w_q_b: jax.Array = (
                jnp.minimum(alpha_q, lax.stop_gradient(cstar_cat.astype(jnp.float32))[cat])
                if use_cstar_w
                else alpha_q
            )
            phi_bk = (
                lax.stop_gradient(
                    jnp.minimum(jnp.float32(1.0), p_old_bk / jnp.float32(dr_p_gate_p0))
                )
                if dr_p_gate_p0 > 0.0
                else jnp.ones_like(p_old_bk)
            )
            w_q_b_arr = lax.stop_gradient(jnp.asarray(w_q_b, dtype=jnp.float32))
            w_q_bk = (w_q_b_arr[:, None] if w_q_b_arr.ndim == 1 else w_q_b_arr) * phi_bk

            ratio_bk = jnp.exp(jnp.clip(logp_bk - old_lp_bk, -20.0, 20.0))
            ratio_clip_bk = jnp.clip(ratio_bk, r_lo, r_hi)
            a_q_raw_bk = jnp.clip(
                (q_sg_bk - b_base[:, None]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
            )
            if use_cstar_w:
                a_q_bk = jnp.where((w_q_b > 0.0)[:, None], a_q_raw_bk, 0.0)
            else:
                a_q_bk = jnp.where(alpha_q > 0.0, a_q_raw_bk, 0.0)
            safe_lp_bk: jax.Array | None = None
            safe_old_lp_bk: jax.Array | None = None
            old_fin_bk: jax.Array | None = None
            if use_hbspo:
                h_q_bk = _eval_hbspo_surr(ratio_bk, a_q_bk, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
            elif cispo_w > 0.0:
                old_fin_bk = valid_bk & jnp.isfinite(old_lp_bk)
                safe_lp_bk = jnp.where(old_fin_bk, logp_bk, jnp.float32(0.0))
                safe_old_lp_bk = jnp.where(old_fin_bk, old_lp_bk, jnp.float32(0.0))
                h_q_cispo_bk = jnp.where(
                    old_fin_bk,
                    lax.stop_gradient(jnp.clip(ratio_bk, cispo_r_lo, cispo_r_hi))
                    * (jnp.float32(1.0) + (safe_lp_bk - lax.stop_gradient(safe_old_lp_bk)))
                    * a_q_bk,
                    jnp.float32(0.0),
                )
                if cispo_w >= 1.0:
                    h_q_bk = h_q_cispo_bk
                else:
                    h_q_ppo_bk, _ = _eval_ppo_surr(
                        ratio_bk, ratio_clip_bk, a_q_bk, rl_cfg.dual_clip
                    )
                    h_q_bk = (
                        jnp.float32(1.0 - cispo_w) * h_q_ppo_bk
                        + jnp.float32(cispo_w) * h_q_cispo_bk
                    )
            else:
                h_q_bk, _ = _eval_ppo_surr(ratio_bk, ratio_clip_bk, a_q_bk, rl_cfg.dual_clip)
            sum_pold_hq = jnp.sum(jnp.where(valid_bk, p_old_bk * h_q_bk, 0.0), axis=-1)
            sum_pold_w_hq = jnp.sum(jnp.where(valid_bk, p_old_bk * w_q_bk * h_q_bk, 0.0), axis=-1)
            ch_ratio = jnp.sum(jnp.where(ch_mask, ratio_bk, 0.0), axis=-1)
            ch_ratio_clip = jnp.sum(jnp.where(ch_mask, ratio_clip_bk, 0.0), axis=-1)
            ch_w_hq = jnp.sum(jnp.where(ch_mask, w_q_bk * h_q_bk, 0.0), axis=-1)
            if cispo_w > 0.0:
                assert (
                    safe_lp_bk is not None and safe_old_lp_bk is not None and old_fin_bk is not None
                )
                ch_act_fin_bk = ch_mask & old_fin_bk & active_b[:, None]
                ch_logp = jnp.sum(jnp.where(ch_act_fin_bk, safe_lp_bk, jnp.float32(0.0)), axis=-1)
                ch_old_lp = jnp.sum(
                    jnp.where(ch_act_fin_bk, safe_old_lp_bk, jnp.float32(0.0)), axis=-1
                )
            if q_beh_bk is not None:
                q_beh_f = (
                    lax.stop_gradient(q_beh_bk.astype(jnp.float32))
                    if q_beh_bk.ndim == 2
                    else lax.stop_gradient(q_beh_bk.astype(jnp.float32))[flat_src]
                )
                ch_p_old = jnp.sum(jnp.where(ch_mask, p_old_bk, 0.0), axis=-1)
                ch_q_beh = jnp.sum(jnp.where(ch_mask, q_beh_f, 0.0), axis=-1)
                rho_off_ch = lax.stop_gradient(
                    jnp.clip(ch_p_old / jnp.maximum(ch_q_beh, jnp.float32(1.0e-6)), 0.0, 2.0)
                )
            else:
                rho_off_ch = jnp.ones((B,), dtype=jnp.float32)

        neg_ent_b = jnp.sum(jnp.where(valid_bk, pi_bk * logp_bk, 0.0), axis=-1)
        if use_fwd_unif:
            n_leg_bk = jnp.maximum(jnp.sum(valid_bk.astype(jnp.float32), axis=-1), 1.0)
            kl_unif_fwd_b = -jnp.sum(
                jnp.where(valid_bk, logp_bk, 0.0), axis=-1
            ) / n_leg_bk - jnp.log(n_leg_bk)
        else:
            kl_unif_fwd_b = jnp.zeros((B,), dtype=jnp.float32)
        if use_kl_ema:
            assert ema_lp_bk is not None
            if rl_cfg.kl_ema_forward:
                p_ema_raw_bk = jnp.where(valid_bk, jnp.exp(ema_lp_bk), 0.0)
                z_ema = jnp.sum(p_ema_raw_bk, axis=-1, keepdims=True)
                p_ema_bk = jnp.where(
                    valid_bk & (z_ema > 1.0e-7),
                    p_ema_raw_bk / jnp.maximum(z_ema, 1.0e-30),
                    0.0,
                )
                kl_ema_b = jnp.sum(
                    jnp.where(valid_bk, p_ema_bk * (ema_lp_bk - logp_bk), 0.0), axis=-1
                )
            else:
                kl_ema_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - ema_lp_bk), 0.0), axis=-1)
        else:
            kl_ema_b = jnp.zeros((B,), dtype=jnp.float32)
        kl_old_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - old_lp_bk), 0.0), axis=-1)
        if use_kl_cov:
            assert p_old_bk is not None and z_old is not None
            log_z_old_bk = jnp.where(
                z_old[:, None] > jnp.float32(1.0e-7),
                jnp.log(jnp.maximum(z_old[:, None], jnp.float32(1.0e-30))),
                jnp.float32(0.0),
            )
            ch_old_lp_cov = jnp.sum(
                jnp.where(valid_bk & ch_mask, old_lp_bk - log_z_old_bk, jnp.float32(0.0)),
                axis=-1,
            )
            if kl_cov_mode_cfg == "old":
                pos_old_bk = valid_bk & (p_old_bk > jnp.float32(0.0))
                old_lp_kl_bk = jnp.where(pos_old_bk, old_lp_bk - log_z_old_bk, jnp.float32(0.0))
                logp_kl_bk = jnp.where(pos_old_bk, logp_bk, jnp.float32(0.0))
                kl_cov_target_b = jnp.sum(
                    jnp.where(
                        pos_old_bk,
                        p_old_bk * (old_lp_kl_bk - logp_kl_bk),
                        jnp.float32(0.0),
                    ),
                    axis=-1,
                )
            elif kl_cov_mode_cfg == "ema":
                assert ema_lp_bk is not None
                p_ema_raw_cov = jnp.where(valid_bk, jnp.exp(ema_lp_bk), jnp.float32(0.0))
                z_ema_cov = jnp.sum(p_ema_raw_cov, axis=-1, keepdims=True)
                p_ema_cov = jnp.where(
                    valid_bk & (z_ema_cov > jnp.float32(1.0e-7)),
                    p_ema_raw_cov / jnp.maximum(z_ema_cov, jnp.float32(1.0e-30)),
                    jnp.float32(0.0),
                )
                log_z_ema_bk = jnp.where(
                    z_ema_cov > jnp.float32(1.0e-7),
                    jnp.log(jnp.maximum(z_ema_cov, jnp.float32(1.0e-30))),
                    jnp.float32(0.0),
                )
                pos_ema_bk = valid_bk & (p_ema_cov > jnp.float32(0.0))
                ema_lp_kl_bk = jnp.where(pos_ema_bk, ema_lp_bk - log_z_ema_bk, jnp.float32(0.0))
                logp_ema_kl_bk = jnp.where(pos_ema_bk, logp_bk, jnp.float32(0.0))
                kl_cov_target_b = jnp.sum(
                    jnp.where(
                        pos_ema_bk,
                        p_ema_cov * (ema_lp_kl_bk - logp_ema_kl_bk),
                        jnp.float32(0.0),
                    ),
                    axis=-1,
                )
        if not static_zero_alpha_q:
            assert (
                q_sg_bk is not None
                and p_old_bk is not None
                and v_exp_old is not None
                and phi_bk is not None
            )
            a_q_onpol_bk = jnp.clip(
                (q_sg_bk - v_exp_old[:, None]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
            )
            if dr_p_gate_p0 > 0.0:
                a_q_onpol_bk = a_q_onpol_bk * phi_bk
            _cstar_dense = (ch_mask, valid_bk, a_q_onpol_bk, p_old_bk)
    else:
        assert desc_i8 is not None and cand_game_id is not None and chosen_flat is not None
        g = cand_game_id.astype(jnp.int32)
        g_safe = jnp.minimum(g, B - 1)
        valid_c = g < B
        active_c = valid_c & active_b[g_safe]

        logp, pi = segment_log_softmax(out.action_logits, g, B)
        old_lp = lax.stop_gradient(old_logp.astype(jnp.float32))
        ema_lp_sg = None if ema_logp is None else lax.stop_gradient(ema_logp.astype(jnp.float32))
        p_old_raw = jnp.where(valid_c, jnp.exp(old_lp), 0.0)
        z_old = jax.ops.segment_sum(p_old_raw, g, num_segments=B + 1)[:B]
        z_old_g = z_old[g_safe]
        p_old = jnp.where(
            valid_c,
            jnp.where(z_old_g > 1.0e-7, p_old_raw / jnp.maximum(z_old_g, 1.0e-30), p_old_raw),
            0.0,
        )
        q_sg = lax.stop_gradient(q_priv.astype(jnp.float32))
        v_exp_old = jax.ops.segment_sum(p_old * q_sg, g, num_segments=B + 1)[:B]

        has_win, cat = _classify_decisions(desc_i8, g, B)
        if use_rd_fkl:
            kl_rd_b, rd_active_b = _conditional_riichi_dama_fkl_ragged(
                out.action_logits,
                valid_c,
                g,
                g_safe,
                desc_i8,
                has_win,
                B,
                p_dama_tgt,
                dama_yaku_live_34=dama_yaku_live_34,
                one_sided=rd_one_sided,
            )

        if use_vr_baseline:
            pi_b = lax.stop_gradient(jnp.where(valid_c, pi, 0.0)) if rl_cfg.live_vpi else p_old
            e1 = jax.ops.segment_sum(jnp.where(valid_c, pi_b * q_sg, 0.0), g, num_segments=B + 1)[
                :B
            ]
            if use_kuba:
                pi_b2 = pi_b * pi_b
                s2 = jax.ops.segment_sum(jnp.where(valid_c, pi_b2, 0.0), g, num_segments=B + 1)[:B]
                e2 = jax.ops.segment_sum(
                    jnp.where(valid_c, pi_b2 * q_sg, 0.0), g, num_segments=B + 1
                )[:B]
                one_m_s2 = 1.0 - s2
                b_kuba = jnp.where(
                    one_m_s2 > 1.0e-4,
                    ((1.0 + s2) * e1 - 2.0 * e2) / jnp.maximum(one_m_s2, 1.0e-4),
                    e1,
                )
                b_base = b_kuba if kuba_is_static else jnp.where(is_on_policy_ep0, b_kuba, e1)
            else:
                b_base = e1
            b_base = lax.stop_gradient(b_base)
            adv_unscaled = lax.stop_gradient(a_td + (v_exp_old - b_base))
            adv_eff = lax.stop_gradient(adv_unscaled * inv_adv_scale)
        else:
            b_base = v_exp_old
            adv_unscaled = a_td
            adv_eff = lax.stop_gradient(a_td * inv_adv_scale)

        if want_spread_mask:
            dq_old = jnp.where(valid_c, q_sg - v_exp_old[g_safe], 0.0)
            var_old = jax.ops.segment_sum(p_old * dq_old * dq_old, g, num_segments=B + 1)[:B]
            s_spread = lax.stop_gradient(jnp.sqrt(jnp.maximum(var_old, 0.0)))

        w_q_b = (
            jnp.minimum(alpha_q, lax.stop_gradient(cstar_cat.astype(jnp.float32))[cat])
            if use_cstar_w
            else alpha_q
        )
        phi_c = (
            lax.stop_gradient(jnp.minimum(jnp.float32(1.0), p_old / jnp.float32(dr_p_gate_p0)))
            if dr_p_gate_p0 > 0.0
            else jnp.ones_like(p_old)
        )
        w_q_b_arr = lax.stop_gradient(jnp.asarray(w_q_b, dtype=jnp.float32))
        w_q_c = (w_q_b_arr[g_safe] if w_q_b_arr.ndim == 1 else w_q_b_arr) * phi_c

        ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
        ratio_clip = jnp.clip(ratio, r_lo, r_hi)

        a_q_raw = jnp.clip(
            (q_sg - b_base[g_safe]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
        )
        if use_cstar_w:
            a_q = jnp.where(w_q_b[g_safe] > 0.0, a_q_raw, 0.0)
        else:
            a_q = jnp.where(alpha_q > 0.0, a_q_raw, 0.0)
        safe_lp_c: jax.Array | None = None
        safe_old_lp_c: jax.Array | None = None
        old_fin_c: jax.Array | None = None
        if use_hbspo:
            h_q = _eval_hbspo_surr(ratio, a_q, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
        elif cispo_w > 0.0:
            old_fin_c = valid_c & jnp.isfinite(old_lp)
            safe_lp_c = jnp.where(old_fin_c, logp, jnp.float32(0.0))
            safe_old_lp_c = jnp.where(old_fin_c, old_lp, jnp.float32(0.0))
            h_q_cispo = jnp.where(
                old_fin_c,
                lax.stop_gradient(jnp.clip(ratio, cispo_r_lo, cispo_r_hi))
                * (jnp.float32(1.0) + (safe_lp_c - lax.stop_gradient(safe_old_lp_c)))
                * a_q,
                jnp.float32(0.0),
            )
            if cispo_w >= 1.0:
                h_q = h_q_cispo
            else:
                h_q_ppo, _ = _eval_ppo_surr(ratio, ratio_clip, a_q, rl_cfg.dual_clip)
                h_q = jnp.float32(1.0 - cispo_w) * h_q_ppo + jnp.float32(cispo_w) * h_q_cispo
        else:
            h_q, _ = _eval_ppo_surr(ratio, ratio_clip, a_q, rl_cfg.dual_clip)
        sum_pold_hq = jax.ops.segment_sum(
            jnp.where(active_c, p_old * h_q, 0.0), g, num_segments=B + 1
        )[:B]
        sum_pold_w_hq = jax.ops.segment_sum(
            jnp.where(active_c, p_old * w_q_c * h_q, 0.0), g, num_segments=B + 1
        )[:B]

        ch_ratio = ratio[chosen_flat]
        ch_ratio_clip = ratio_clip[chosen_flat]
        ch_w_hq = (w_q_c * h_q)[chosen_flat]
        if cispo_w > 0.0:
            assert safe_lp_c is not None and safe_old_lp_c is not None and old_fin_c is not None
            ch_flat_safe_c = jnp.clip(chosen_flat.astype(jnp.int32), 0, max(logp.shape[0] - 1, 0))
            ch_act_fin_c = active_b & old_fin_c[ch_flat_safe_c]
            ch_logp = jnp.where(ch_act_fin_c, safe_lp_c[ch_flat_safe_c], jnp.float32(0.0))
            ch_old_lp = jnp.where(ch_act_fin_c, safe_old_lp_c[ch_flat_safe_c], jnp.float32(0.0))
        if q_beh_bk is not None:
            q_beh_c = lax.stop_gradient(q_beh_bk.astype(jnp.float32))
            ch_p_old = p_old[chosen_flat]
            ch_q_beh = q_beh_c[chosen_flat]
            rho_off_ch = lax.stop_gradient(
                jnp.clip(ch_p_old / jnp.maximum(ch_q_beh, jnp.float32(1.0e-6)), 0.0, 2.0)
            )
        else:
            rho_off_ch = jnp.ones((B,), dtype=jnp.float32)

        neg_ent_b = jax.ops.segment_sum(jnp.where(active_c, pi * logp, 0.0), g, num_segments=B + 1)[
            :B
        ]
        if use_fwd_unif:
            n_leg_r = jnp.maximum(
                jax.ops.segment_sum(valid_c.astype(jnp.float32), g, num_segments=B + 1)[:B],
                1.0,
            )
            kl_unif_fwd_b = -jax.ops.segment_sum(
                jnp.where(active_c, logp, 0.0), g, num_segments=B + 1
            )[:B] / n_leg_r - jnp.log(n_leg_r)
        else:
            kl_unif_fwd_b = jnp.zeros((B,), dtype=jnp.float32)
        if use_kl_ema:
            assert ema_lp_sg is not None
            if rl_cfg.kl_ema_forward:
                p_ema_raw = jnp.where(valid_c, jnp.exp(ema_lp_sg), 0.0)
                z_ema_c = jax.ops.segment_sum(p_ema_raw, g, num_segments=B + 1)[:B][g_safe]
                p_ema_c = jnp.where(
                    valid_c & (z_ema_c > 1.0e-7),
                    p_ema_raw / jnp.maximum(z_ema_c, 1.0e-30),
                    0.0,
                )
                kl_ema_b = jax.ops.segment_sum(
                    jnp.where(active_c, p_ema_c * (ema_lp_sg - logp), 0.0),
                    g,
                    num_segments=B + 1,
                )[:B]
            else:
                kl_ema_b = jax.ops.segment_sum(
                    jnp.where(active_c, pi * (logp - ema_lp_sg), 0.0),
                    g,
                    num_segments=B + 1,
                )[:B]
        else:
            kl_ema_b = jnp.zeros((B,), dtype=jnp.float32)
        kl_old_b = jax.ops.segment_sum(
            jnp.where(active_c, pi * (logp - old_lp), 0.0), g, num_segments=B + 1
        )[:B]
        if use_kl_cov:
            log_z_old_b = jnp.where(
                z_old > jnp.float32(1.0e-7),
                jnp.log(jnp.maximum(z_old, jnp.float32(1.0e-30))),
                jnp.float32(0.0),
            )
            ch_flat_safe = jnp.clip(chosen_flat.astype(jnp.int32), 0, max(old_lp.shape[0] - 1, 0))
            ch_old_lp_cov = jnp.where(
                active_b, old_lp[ch_flat_safe] - log_z_old_b, jnp.float32(0.0)
            )
            if kl_cov_mode_cfg == "old":
                pos_old_c = active_c & (p_old > jnp.float32(0.0))
                log_z_old_g = log_z_old_b[g_safe]
                old_lp_kl_c = jnp.where(pos_old_c, old_lp - log_z_old_g, jnp.float32(0.0))
                logp_kl_c = jnp.where(pos_old_c, logp, jnp.float32(0.0))
                kl_cov_target_b = jax.ops.segment_sum(
                    jnp.where(
                        pos_old_c,
                        p_old * (old_lp_kl_c - logp_kl_c),
                        jnp.float32(0.0),
                    ),
                    g,
                    num_segments=B + 1,
                )[:B]
            elif kl_cov_mode_cfg == "ema":
                assert ema_lp_sg is not None
                p_ema_raw_cov_c = jnp.where(valid_c, jnp.exp(ema_lp_sg), jnp.float32(0.0))
                z_ema_cov_b = jax.ops.segment_sum(p_ema_raw_cov_c, g, num_segments=B + 1)[:B]
                z_ema_cov_g = z_ema_cov_b[g_safe]
                p_ema_cov_c = jnp.where(
                    valid_c & (z_ema_cov_g > jnp.float32(1.0e-7)),
                    p_ema_raw_cov_c / jnp.maximum(z_ema_cov_g, jnp.float32(1.0e-30)),
                    jnp.float32(0.0),
                )
                log_z_ema_b = jnp.where(
                    z_ema_cov_b > jnp.float32(1.0e-7),
                    jnp.log(jnp.maximum(z_ema_cov_b, jnp.float32(1.0e-30))),
                    jnp.float32(0.0),
                )
                pos_ema_c = active_c & (p_ema_cov_c > jnp.float32(0.0))
                ema_lp_kl_c = jnp.where(
                    pos_ema_c, ema_lp_sg - log_z_ema_b[g_safe], jnp.float32(0.0)
                )
                logp_ema_kl_c = jnp.where(pos_ema_c, logp, jnp.float32(0.0))
                kl_cov_target_b = jax.ops.segment_sum(
                    jnp.where(
                        pos_ema_c,
                        p_ema_cov_c * (ema_lp_kl_c - logp_ema_kl_c),
                        jnp.float32(0.0),
                    ),
                    g,
                    num_segments=B + 1,
                )[:B]
        a_q_onpol = jnp.clip(
            (q_sg - v_exp_old[g_safe]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
        )
        if dr_p_gate_p0 > 0.0:
            a_q_onpol = a_q_onpol * phi_c
        _cstar_ragged = (valid_c, g_safe, a_q_onpol, p_old, g)
        p_old_c_rag = p_old
        g_rag = g
        g_safe_rag = g_safe
        logp_rag = logp
        pi_rag = pi

    if float(rl_cfg.adv_clip) > 0.0:
        adv_clip_f = jnp.float32(rl_cfg.adv_clip)
        adv_eff = jnp.clip(adv_eff, -adv_clip_f, adv_clip_f)

    if use_hbspo:
        dual_clipped = jnp.zeros_like(active_b)
        h_pg = _eval_hbspo_surr(ch_ratio, adv_eff, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
    elif cispo_w > 0.0:
        assert ch_logp is not None and ch_old_lp is not None
        ch_ratio_cispo = jnp.clip(ch_ratio, cispo_r_lo, cispo_r_hi)
        h_cispo = (
            lax.stop_gradient(ch_ratio_cispo)
            * (jnp.float32(1.0) + (ch_logp - lax.stop_gradient(ch_old_lp)))
            * adv_eff
        )
        if cispo_w >= 1.0:
            dual_clipped = jnp.zeros_like(active_b)
            h_pg = h_cispo
        else:
            m_uc = jnp.minimum(ch_ratio * adv_eff, ch_ratio_clip * adv_eff)
            if rl_cfg.dual_clip > 1.0:
                dual_clipped = (adv_eff < 0.0) & (m_uc < rl_cfg.dual_clip * adv_eff)
                h_dapo = jnp.where(
                    adv_eff < 0.0, jnp.maximum(m_uc, rl_cfg.dual_clip * adv_eff), m_uc
                )
            else:
                dual_clipped = jnp.zeros_like(active_b)
                h_dapo = m_uc
            h_pg = jnp.float32(1.0 - cispo_w) * h_dapo + jnp.float32(cispo_w) * h_cispo
    else:
        m_uc = jnp.minimum(ch_ratio * adv_eff, ch_ratio_clip * adv_eff)
        if rl_cfg.dual_clip > 1.0:
            dual_clipped = (adv_eff < 0.0) & (m_uc < rl_cfg.dual_clip * adv_eff)
            h_pg = jnp.where(adv_eff < 0.0, jnp.maximum(m_uc, rl_cfg.dual_clip * adv_eff), m_uc)
        else:
            dual_clipped = jnp.zeros_like(active_b)
            h_pg = m_uc

    # Wave-3 Decoupled Off-Policy PPO IS: rho_off_ch stays strictly OUTSIDE h_DAPO & h_Q
    # (never plug pi/q_beh inside h_DAPO!) so epoch-0 rare actions stay 100% unbiased.
    # Report #5 §3.3 (Thm 88): external unclipped w_traj multiplies h_pg strictly OUTSIDE
    # both PPO ratio and advantage clips, and prefix w_prefix multiplies kl_ema_b.
    w_traj_b: jax.Array | None = (
        lax.stop_gradient(si_batch.w_traj.astype(jnp.float32)) if si_batch is not None else None
    )
    w_prefix_b: jax.Array | None = (
        lax.stop_gradient(si_batch.w_prefix.astype(jnp.float32)) if si_batch is not None else None
    )
    if static_zero_alpha_q:
        pg_per_b = (
            (-w_traj_b * h_pg) if (w_traj_b is not None and w_prefix_b is not None) else (-h_pg)
        )
    elif w_traj_b is not None and w_prefix_b is not None:
        if rl_cfg.dr_control_variate:
            pg_per_b = w_traj_b * (-h_pg + ch_w_hq) - w_prefix_b * sum_pold_w_hq
        else:
            pg_per_b = -(1.0 - alpha_q) * w_traj_b * h_pg - alpha_q * w_prefix_b * sum_pold_hq
    elif rl_cfg.dr_control_variate:
        pg_per_b = -rho_off_ch * h_pg + rho_off_ch * ch_w_hq - sum_pold_w_hq
    else:
        pg_per_b = -(1.0 - alpha_q) * rho_off_ch * h_pg - alpha_q * sum_pold_hq

    # Clip-Cov (arXiv:2505.22617 Eq. 11-12): direct PG damping on top-k positive-cov decisions,
    # active even under strict 1-step on-policy ppo_epochs=1, num_minibatches=1 (theta == theta_old).
    kl_cov_pg_scale: jax.Array | None = None
    l_kl_cov = jnp.float32(0.0)
    kl_cov_loss_tel = jnp.float32(0.0)
    kl_cov_active_frac = jnp.float32(0.0)
    kl_cov_pos_cov_mean = jnp.float32(0.0)
    if use_kl_cov and kl_cov_mode_cfg == "clip_cov":
        assert ch_old_lp_cov is not None
        top_w_clip, cov_raw_clip = kl_cov_selection_weights(
            old_logp=ch_old_lp_cov,
            adv=adv_eff,
            valid_mask=active_b,
            kl_cov_frac=kl_cov_frac_cfg,
        )
        damp_coef_f = jnp.float32(min(max(kl_cov_coef_cfg, 0.0), 1.0))
        kl_cov_pg_scale = lax.stop_gradient(jnp.float32(1.0) - damp_coef_f * top_w_clip)
        pg_per_b = pg_per_b * kl_cov_pg_scale
        n_valid_clip = jnp.sum(active_b.astype(jnp.float32))
        w_sum_clip = jnp.sum(top_w_clip)
        kl_cov_active_frac = lax.stop_gradient(
            jnp.where(
                n_valid_clip > jnp.float32(0.0),
                w_sum_clip / jnp.maximum(n_valid_clip, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        kl_cov_pos_cov_mean = lax.stop_gradient(
            jnp.where(
                w_sum_clip > jnp.float32(0.0),
                jnp.sum(top_w_clip * cov_raw_clip) / jnp.maximum(w_sum_clip, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
        )

    n_act = jnp.maximum(jnp.sum(active_b.astype(jnp.float32)), 1.0)
    n_hero = jnp.maximum(jnp.sum(hero_f), jnp.float32(1.0))
    # When belief heads are disabled (skip_bh), normalize both l_pg and l_reg by active decision
    # count n_act (hero_b & lc >= 2) to eliminate lc=1 forced-turn LR jitter while keeping the
    # l_reg / l_pg equilibrium ratio (kl_ema_beta tau_eff) invariant; keep n_hero when belief
    # heads are active so league hero_frac never inflates B1/B2 balance.
    pg_denom = n_act if skip_bh else n_hero
    inv_sub_denom_b: jax.Array | None = None
    if sub_group_size is not None and int(sub_group_size) > 0 and B > int(sub_group_size):
        sg_sz = int(sub_group_size)
        if (B % sg_sz) != 0:
            raise ValueError(f"B={B} must be divisible by sub_group_size={sg_sz}")
        if not skip_bh:
            raise ValueError("sub_group_size fusion requires skip_bh=True (pg_denom == n_act)")
        n_sg = B // sg_sz
        n_act_sub = jnp.maximum(
            jnp.sum(active_b.reshape(n_sg, sg_sz).astype(jnp.float32), axis=1),
            jnp.float32(1.0),
        )
        inv_sub_denom_b = jnp.repeat(jnp.float32(1.0) / (jnp.float32(n_sg) * n_act_sub), sg_sz)
    opd_aux_extra: dict[str, jax.Array] = {}
    l_opd = jnp.float32(0.0)
    kl_ema_opd_scale: jax.Array | float = 1.0

    def _pg_logits_loss(z_bk: jax.Array, pg_scale_b: jax.Array) -> jax.Array:
        assert (
            valid_bk is not None
            and old_lp_bk is not None
            and p_old_bk is not None
            and a_q_bk is not None
            and w_q_bk is not None
            and ch_mask is not None
        )
        m_z = jnp.where(valid_bk, z_bk, -1.0e30)
        lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), -1.0e30)
        rat_z = jnp.exp(jnp.clip(lp_z - old_lp_bk, -20.0, 20.0))
        r_lo_sg_l = lax.stop_gradient(r_lo)
        r_hi_sg_l = lax.stop_gradient(r_hi)
        rat_c_z = jnp.clip(rat_z, r_lo_sg_l, r_hi_sg_l)
        ch_rat_z = jnp.sum(jnp.where(ch_mask, rat_z, 0.0), axis=-1)
        ch_rat_c_z = jnp.sum(jnp.where(ch_mask, rat_c_z, 0.0), axis=-1)
        adv_eff_sg_l = lax.stop_gradient(adv_eff)
        w_q_bk_sg_l = lax.stop_gradient(w_q_bk)
        rho_off_sg_l = lax.stop_gradient(rho_off_ch)
        alpha_q_sg_l = lax.stop_gradient(alpha_q)
        a_q_sg_l = lax.stop_gradient(a_q_bk)
        p_old_sg_l = lax.stop_gradient(p_old_bk)
        pg_scale_sg_l = lax.stop_gradient(pg_scale_b)
        pg_denom_sg_l = lax.stop_gradient(pg_denom)
        if use_hbspo:
            hq_z = _eval_hbspo_surr(rat_z, a_q_sg_l, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
            h_pg_z = _eval_hbspo_surr(
                ch_rat_z, adv_eff_sg_l, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max
            )
        elif cispo_w > 0.0:
            cispo_r_lo_sg_l = lax.stop_gradient(cispo_r_lo)
            cispo_r_hi_sg_l = lax.stop_gradient(cispo_r_hi)
            old_fin_z = valid_bk & jnp.isfinite(old_lp_bk)
            safe_lp_z = jnp.where(old_fin_z, lp_z, jnp.float32(0.0))
            safe_old_lp_z = jnp.where(old_fin_z, old_lp_bk, jnp.float32(0.0))
            hq_cispo_z = jnp.where(
                old_fin_z,
                lax.stop_gradient(jnp.clip(rat_z, cispo_r_lo_sg_l, cispo_r_hi_sg_l))
                * (jnp.float32(1.0) + (safe_lp_z - lax.stop_gradient(safe_old_lp_z)))
                * a_q_sg_l,
                jnp.float32(0.0),
            )
            ch_act_fin_z = ch_mask & old_fin_z & active_b[:, None]
            ch_lp_z = jnp.sum(jnp.where(ch_act_fin_z, safe_lp_z, jnp.float32(0.0)), axis=-1)
            ch_old_lp_z = jnp.sum(jnp.where(ch_act_fin_z, safe_old_lp_z, jnp.float32(0.0)), axis=-1)
            h_cispo_z = (
                lax.stop_gradient(jnp.clip(ch_rat_z, cispo_r_lo_sg_l, cispo_r_hi_sg_l))
                * (jnp.float32(1.0) + (ch_lp_z - lax.stop_gradient(ch_old_lp_z)))
                * adv_eff_sg_l
            )
            if cispo_w >= 1.0:
                hq_z = hq_cispo_z
                h_pg_z = h_cispo_z
            else:
                hq_ppo_z, _ = _eval_ppo_surr(rat_z, rat_c_z, a_q_sg_l, rl_cfg.dual_clip)
                m_uc_z = jnp.minimum(ch_rat_z * adv_eff_sg_l, ch_rat_c_z * adv_eff_sg_l)
                if rl_cfg.dual_clip > 1.0:
                    h_dapo_z = jnp.where(
                        adv_eff_sg_l < 0.0,
                        jnp.maximum(m_uc_z, rl_cfg.dual_clip * adv_eff_sg_l),
                        m_uc_z,
                    )
                else:
                    h_dapo_z = m_uc_z
                hq_z = jnp.float32(1.0 - cispo_w) * hq_ppo_z + jnp.float32(cispo_w) * hq_cispo_z
                h_pg_z = jnp.float32(1.0 - cispo_w) * h_dapo_z + jnp.float32(cispo_w) * h_cispo_z
        else:
            hq_z, _ = _eval_ppo_surr(rat_z, rat_c_z, a_q_sg_l, rl_cfg.dual_clip)
            m_uc_z = jnp.minimum(ch_rat_z * adv_eff_sg_l, ch_rat_c_z * adv_eff_sg_l)
            if rl_cfg.dual_clip > 1.0:
                h_pg_z = jnp.where(
                    adv_eff_sg_l < 0.0,
                    jnp.maximum(m_uc_z, rl_cfg.dual_clip * adv_eff_sg_l),
                    m_uc_z,
                )
            else:
                h_pg_z = m_uc_z
        if w_traj_b is not None and w_prefix_b is not None:
            if rl_cfg.dr_control_variate:
                sum_pold_w_hq_z = jnp.sum(
                    jnp.where(valid_bk, p_old_sg_l * w_q_bk_sg_l * hq_z, 0.0), axis=-1
                )
                ch_w_hq_z = jnp.sum(jnp.where(ch_mask, w_q_bk_sg_l * hq_z, 0.0), axis=-1)
                pg_b_z = w_traj_b * (-h_pg_z + ch_w_hq_z) - w_prefix_b * sum_pold_w_hq_z
            else:
                sum_pold_hq_z = jnp.sum(jnp.where(valid_bk, p_old_sg_l * hq_z, 0.0), axis=-1)
                pg_b_z = (
                    -(1.0 - alpha_q_sg_l) * w_traj_b * h_pg_z
                    - alpha_q_sg_l * w_prefix_b * sum_pold_hq_z
                )
        elif rl_cfg.dr_control_variate:
            sum_pold_w_hq_z = jnp.sum(
                jnp.where(valid_bk, p_old_sg_l * w_q_bk_sg_l * hq_z, 0.0), axis=-1
            )
            ch_w_hq_z = jnp.sum(jnp.where(ch_mask, w_q_bk_sg_l * hq_z, 0.0), axis=-1)
            pg_b_z = -rho_off_sg_l * h_pg_z + rho_off_sg_l * ch_w_hq_z - sum_pold_w_hq_z
        else:
            sum_pold_hq_z = jnp.sum(jnp.where(valid_bk, p_old_sg_l * hq_z, 0.0), axis=-1)
            pg_b_z = -(1.0 - alpha_q_sg_l) * rho_off_sg_l * h_pg_z - alpha_q_sg_l * sum_pold_hq_z
        if kl_cov_pg_scale is not None:
            pg_b_z = pg_b_z * kl_cov_pg_scale
        return jnp.sum(pg_scale_sg_l * pg_b_z) / pg_denom_sg_l

    cached_g_pg_sq: jax.Array | None = None
    pg_row_scale: jax.Array = active_b.astype(jnp.float32)
    if use_opd:
        if not use_dense_bk:
            raise ValueError("Phase-4C online OPD requires dense [B, 32] action_logits (desc_bk)")
        from .search_opd_tpu import opd_override_calibration_slope, opd_skew_kl_per_row

        assert (
            opd_sigma_star is not None
            and logits_bk is not None
            and logp_bk is not None
            and valid_bk is not None
            and old_lp_bk is not None
            and p_old_bk is not None
            and q_sg_bk is not None
            and a_q_bk is not None
            and w_q_bk is not None
            and ch_mask is not None
            and ch_local is not None
        )
        (
            opd_per_row,
            opd_srkl_row,
            opd_skl_row,
            opd_row_ok,
            opd_act_t1,
            opd_tgt_t1,
            opd_is_disc_f32,
        ) = opd_skew_kl_per_row(
            logits_bk,
            opd_sigma_star,
            legal_counts,
            alpha=rl_cfg.opd_skew_alpha,
            srkl_weight=rl_cfg.opd_srkl_weight,
            skl_weight=rl_cfg.opd_skl_weight,
            clip_log_ratio=3.0,
            ts_override_fkl=bool(rl_cfg.opd_ts_override_fkl),
            return_disc=True,
        )
        hard_raw = (
            opd_hard_mask.astype(jnp.bool_)
            if opd_hard_mask is not None
            else jnp.ones((B,), dtype=jnp.bool_)
        )
        opd_hard_b = active_b & hard_raw & opd_row_ok
        opd_hard_f = opd_hard_b.astype(jnp.float32)
        opd_lam = jnp.float32(min(max(float(rl_cfg.opd_lambda), 0.0), 1.0))
        opd_scale = jnp.float32(max(float(rl_cfg.opd_loss_scale), 0.0))
        surp_b = (
            lax.stop_gradient(jnp.maximum(opd_surp_w.astype(jnp.float32), 0.0))
            if opd_surp_w is not None
            else jnp.ones((B,), dtype=jnp.float32)
        )
        # OPD-P1-9: route 100% of SPARTA-accepted overrides to EV-gain-weighted straight-through FKL
        ov_b: jax.Array | None = None
        p_ov_sg: jax.Array | None = None
        p_pos_ov: jax.Array | None = None
        log_p_ov: jax.Array | None = None
        if opd_override_mask is not None:
            ov_b = opd_hard_b & (opd_override_mask.astype(jnp.float32) > 0.5)
            p_raw_ov = lax.stop_gradient(
                jnp.where(valid_bk, jnp.maximum(opd_sigma_star.astype(jnp.float32), 0.0), 0.0)
            )
            p_sum_ov = jnp.sum(p_raw_ov, axis=-1, keepdims=True)
            p_ov_sg = jnp.where(
                valid_bk & opd_row_ok[:, None],
                p_raw_ov / jnp.maximum(p_sum_ov, 1.0e-30),
                0.0,
            )
            p_pos_ov = valid_bk & (p_ov_sg > 0.0)
            log_p_ov = jnp.log(jnp.where(p_pos_ov, p_ov_sg, 1.0))
            lr_ov_raw = jnp.where(p_pos_ov, log_p_ov - logp_bk, 0.0)
            lr_ov_st = lr_ov_raw + lax.stop_gradient(jnp.clip(lr_ov_raw, -3.0, 3.0) - lr_ov_raw)
            fkl_ov_row = jnp.sum(jnp.where(p_pos_ov, p_ov_sg * lr_ov_st, 0.0), axis=-1)
            opd_per_row = jnp.where(ov_b, fkl_ov_row, opd_per_row)
            opd_is_disc_f32 = jnp.where(ov_b, jnp.float32(1.0), opd_is_disc_f32)
            if opd_dq_gain is not None:
                dq_b = lax.stop_gradient(opd_dq_gain.astype(jnp.float32))
                gam_b = (
                    lax.stop_gradient(jnp.maximum(opd_gamma_purif.astype(jnp.float32), 0.0))
                    if opd_gamma_purif is not None
                    else jnp.ones((B,), dtype=jnp.float32)
                )
                w_ov_b = (
                    jnp.clip(dq_b / jnp.float32(0.02), jnp.float32(0.5), jnp.float32(4.0)) * gam_b
                )
                surp_b = jnp.where(ov_b, w_ov_b, surp_b)

        # OPD-P1-6: mask kl_ema_b by (1 - opd_lam * opd_hard_f) so actor_ema does not fight search
        kl_ema_opd_scale = jnp.float32(1.0) - opd_lam * opd_hard_f
        pg_opd_scale = jnp.where(active_b, kl_ema_opd_scale, 0.0)
        l_pg = jnp.sum(pg_opd_scale * pg_per_b) / pg_denom
        adv_spread_keep_frac = jnp.float32(1.0)
        # P0-02 FIX: normalize OPD loss globally across all microbatch groups when opd_inv_global_w
        # is provided (preventing 17.3x sparse-group explosion) and scale by advantage-matched
        # opd_loss_scale. Report active row/weight counts so trainer aggregates strictly over >0 rows.
        opd_row_w = jnp.where(opd_hard_b, surp_b, 0.0)
        n_opd_w = jnp.sum(opd_row_w)
        opd_active_rows = jnp.sum(opd_hard_f)
        inv_opd_w = jnp.where(n_opd_w > 0.0, 1.0 / jnp.maximum(n_opd_w, 1.0e-30), 0.0)
        inv_loss_w = (
            lax.stop_gradient(jnp.asarray(opd_inv_global_w, dtype=jnp.float32))
            if opd_inv_global_w is not None
            else inv_opd_w
        )
        opd_weighted_sum = jnp.sum(opd_row_w * opd_per_row)
        l_opd = (opd_lam * opd_scale) * opd_weighted_sum * inv_loss_w
        loss_opd_tel = (opd_lam * opd_scale) * opd_weighted_sum * inv_opd_w

        # Phase 4C Gap #7 + OPD-P1-7 telemetry: exact [B, 32] logit-space ||g_opd||^2 & ||g_pg||^2
        # (zero extra backbone pass; all inputs detached via stop_gradient).
        logits_sg = lax.stop_gradient(logits_bk)
        p_old_sg = lax.stop_gradient(p_old_bk)
        opd_row_w_sg = lax.stop_gradient(opd_row_w)
        inv_loss_w_sg = lax.stop_gradient(inv_loss_w)

        def _opd_logits_loss(z_bk: jax.Array) -> jax.Array:
            per_r, *_ = opd_skew_kl_per_row(
                z_bk,
                opd_sigma_star,
                legal_counts,
                alpha=rl_cfg.opd_skew_alpha,
                srkl_weight=rl_cfg.opd_srkl_weight,
                skl_weight=rl_cfg.opd_skl_weight,
                clip_log_ratio=3.0,
                ts_override_fkl=bool(rl_cfg.opd_ts_override_fkl),
            )
            if (
                (ov_b is not None)
                and (p_ov_sg is not None)
                and (p_pos_ov is not None)
                and (log_p_ov is not None)
            ):
                m_z = jnp.where(valid_bk, z_bk, -1.0e30)
                lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), -1.0e30)
                lr_z_raw = jnp.where(p_pos_ov, log_p_ov - lp_z, 0.0)
                lr_z_st = lr_z_raw + lax.stop_gradient(jnp.clip(lr_z_raw, -3.0, 3.0) - lr_z_raw)
                fkl_z = jnp.sum(jnp.where(p_pos_ov, p_ov_sg * lr_z_st, 0.0), axis=-1)
                per_r = jnp.where(ov_b, fkl_z, per_r)
            return (opd_lam * opd_scale) * jnp.sum(opd_row_w_sg * per_r) * inv_loss_w_sg

        g_opd_bk = jax.grad(_opd_logits_loss)(logits_sg)
        g_pg_bk = jax.grad(lambda z: _pg_logits_loss(z, pg_opd_scale))(logits_sg)
        opd_g_opd_sq = lax.stop_gradient(jnp.sum(g_opd_bk * g_opd_bk))
        opd_g_pg_sq = lax.stop_gradient(jnp.sum(g_pg_bk * g_pg_bk))
        cached_g_pg_sq = opd_g_pg_sq
        pg_row_scale = pg_opd_scale
        g_opd_norm = jnp.sqrt(jnp.maximum(opd_g_opd_sq, jnp.float32(0.0)))
        g_pg_norm = jnp.sqrt(jnp.maximum(opd_g_pg_sq, jnp.float32(0.0)))
        opd_grad_ratio = lax.stop_gradient(
            jnp.where(
                n_opd_w > 0.0,
                g_opd_norm / jnp.maximum(g_pg_norm, jnp.float32(1.0e-12)),
                jnp.float32(0.0),
            )
        )

        # Override calibration OLS + additive sufficient statistics for exact cross-group pooling.
        # OPD-P0-6: use multi-ply search q_completed when provided instead of 1-ply rollout q_sg_bk.
        pri_t1 = jnp.argmax(jnp.where(valid_bk, old_lp_bk, -1.0e30), axis=-1).astype(jnp.int32)
        slot_k_opd = jnp.arange(32, dtype=jnp.int32)[None, :]
        tgt_mask_opd = slot_k_opd == opd_tgt_t1[:, None]
        pri_mask_opd = slot_k_opd == pri_t1[:, None]
        q_cal_bk = (
            lax.stop_gradient(opd_q_completed_bk.astype(jnp.float32))
            if opd_q_completed_bk is not None
            else q_sg_bk
        )
        q_tgt_b = jnp.sum(jnp.where(tgt_mask_opd, q_cal_bk, 0.0), axis=-1)
        q_pri_b = jnp.sum(jnp.where(pri_mask_opd, q_cal_bk, 0.0), axis=-1)
        p_tgt_b = jnp.sum(jnp.where(tgt_mask_opd, p_old_sg, 0.0), axis=-1)
        p_pri_b = jnp.sum(jnp.where(pri_mask_opd, p_old_sg, 0.0), axis=-1)
        p_pair_b = p_tgt_b + p_pri_b
        w_cal_tgt = jnp.minimum(
            p_pair_b / jnp.maximum(p_tgt_b, jnp.float32(1.0e-4)), jnp.float32(10.0)
        )
        w_cal_pri = jnp.minimum(
            p_pair_b / jnp.maximum(p_pri_b, jnp.float32(1.0e-4)), jnp.float32(10.0)
        )
        assert v_exp_old is not None
        adv_cal_raw = (
            a_td + (v_exp_old - lax.stop_gradient(v_state.astype(jnp.float32)))
            if v_state is not None
            else a_td
        )
        is_ch_tgt = ch_local == opd_tgt_t1
        is_ch_pri = ch_local == pri_t1
        cal_mask = (opd_row_w > 0.0) & (pri_t1 != opd_tgt_t1) & (is_ch_tgt | is_ch_pri)
        cal_x = q_tgt_b - q_pri_b
        cal_y = jnp.where(is_ch_tgt, w_cal_tgt * adv_cal_raw, -w_cal_pri * adv_cal_raw)
        cal_valid = cal_mask & jnp.isfinite(cal_x) & jnp.isfinite(cal_y)
        cal_xm = jnp.where(cal_valid, cal_x, jnp.float32(0.0))
        cal_ym = jnp.where(cal_valid, cal_y, jnp.float32(0.0))
        opd_cal_n = jnp.sum(cal_valid.astype(jnp.float32))
        opd_cal_sx = jnp.sum(cal_xm)
        opd_cal_sy = jnp.sum(cal_ym)
        opd_cal_sxx = jnp.sum(cal_xm * cal_xm)
        opd_cal_sxy = jnp.sum(cal_xm * cal_ym)
        opd_cal_slope = opd_override_calibration_slope(cal_x, cal_y, cal_valid)

        opd_aux_extra = {
            "loss_opd": loss_opd_tel,
            "opd_active_rows": opd_active_rows,
            "opd_active_weight": n_opd_w,
            "opd_kl_rev": jnp.sum(opd_row_w * opd_srkl_row) * inv_opd_w,
            "opd_kl_fwd": jnp.sum(opd_row_w * opd_skl_row) * inv_opd_w,
            "opd_top1_overlap": jnp.sum(opd_row_w * (opd_act_t1 == opd_tgt_t1).astype(jnp.float32))
            * inv_opd_w,
            "opd_override_rate": jnp.sum(opd_row_w * (pri_t1 != opd_tgt_t1).astype(jnp.float32))
            * inv_opd_w,
            "opd_hard_frac": opd_active_rows / n_act,
            "opd_jensen_gap": (
                jnp.sum(opd_row_w * lax.stop_gradient(opd_delta_jensen.astype(jnp.float32)))
                * inv_opd_w
                if opd_delta_jensen is not None
                else jnp.float32(0.0)
            ),
            "opd_purif_gamma": (
                jnp.sum(opd_row_w * lax.stop_gradient(opd_gamma_purif.astype(jnp.float32)))
                * inv_opd_w
                if opd_gamma_purif is not None
                else jnp.float32(1.0)
            ),
            "opd_ts_fkl_rate": lax.stop_gradient(jnp.sum(opd_row_w * opd_is_disc_f32) * inv_opd_w),
            "opd_grad_ratio": opd_grad_ratio,
            "opd_g_opd_sq": opd_g_opd_sq,
            "opd_g_pg_sq": opd_g_pg_sq,
            "opd_override_calibration_slope": lax.stop_gradient(opd_cal_slope),
            "opd_cal_n": lax.stop_gradient(opd_cal_n),
            "opd_cal_sx": lax.stop_gradient(opd_cal_sx),
            "opd_cal_sy": lax.stop_gradient(opd_cal_sy),
            "opd_cal_sxx": lax.stop_gradient(opd_cal_sxx),
            "opd_cal_sxy": lax.stop_gradient(opd_cal_sxy),
        }
        w_pg: jax.Array | None = None
    elif want_spread_mask:
        assert s_spread is not None
        thr_f = jnp.maximum(
            lax.stop_gradient(jnp.asarray(adv_spread_thr, dtype=jnp.float32)),
            jnp.float32(rl_cfg.adv_spread_min),
        )
        keep_pg = s_spread >= thr_f
        w_pg = lax.stop_gradient(
            jnp.where(keep_pg, 1.0, float(rl_cfg.adv_spread_filter_floor)).astype(jnp.float32)
        )
        w_pg_act = jnp.where(active_b, w_pg, 0.0)
        pg_row_scale = w_pg_act
        # Normalize both PG and KL by pg_denom (n_act under skip_bh, else n_hero for B1/B2 balance).
        l_pg = jnp.sum(w_pg_act * pg_per_b) / pg_denom
        adv_spread_keep_frac = (
            jnp.sum(jnp.where(active_b, keep_pg.astype(jnp.float32), 0.0)) / n_act
        )
    else:
        w_pg = None
        l_pg = (
            jnp.sum(jnp.where(active_b, pg_per_b * inv_sub_denom_b, 0.0))
            if inv_sub_denom_b is not None
            else (jnp.sum(jnp.where(active_b, pg_per_b, 0.0)) / pg_denom)
        )
        adv_spread_keep_frac = jnp.float32(1.0)

    ks_aux_extra: dict[str, jax.Array] = {}
    l_ks = jnp.float32(0.0)
    if use_ks:
        if not use_dense_bk:
            raise ValueError("Online Kickstarting requires dense [B, 32] action_logits (desc_bk)")
        assert (
            ks_teacher_logp is not None
            and ks_beta is not None
            and logits_bk is not None
            and logp_bk is not None
            and pi_bk is not None
            and valid_bk is not None
        )
        # Forward-KL Kickstarting over ALL active hero turns (including win turns, not masked by
        # mask_win_reg): exact logit gradient is (ks_beta / pg_denom) * (pi_bk - p_ks_bk), no T^2.
        ks_beta_f = lax.stop_gradient(jnp.asarray(ks_beta, dtype=jnp.float32))
        ks_lp_sg = lax.stop_gradient(ks_teacher_logp.astype(jnp.float32))
        p_ks_raw = jnp.where(valid_bk, jnp.exp(ks_lp_sg), jnp.float32(0.0))
        z_ks = jnp.sum(p_ks_raw, axis=-1, keepdims=True)
        ks_row_ok = active_b & (z_ks[:, 0] > jnp.float32(1.0e-7))
        p_ks_bk = jnp.where(
            valid_bk & ks_row_ok[:, None],
            p_ks_raw / jnp.maximum(z_ks, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        ks_pos = valid_bk & ks_row_ok[:, None] & (p_ks_bk > jnp.float32(0.0))
        ks_lp_safe = jnp.where(ks_pos, ks_lp_sg, jnp.float32(0.0))
        logp_ks_safe = jnp.where(ks_pos, logp_bk, jnp.float32(0.0))
        kl_ks_b = jnp.sum(
            jnp.where(ks_pos, p_ks_bk * (ks_lp_safe - logp_ks_safe), jnp.float32(0.0)),
            axis=-1,
        )
        l_ks = ks_beta_f * (jnp.sum(jnp.where(ks_row_ok, kl_ks_b, jnp.float32(0.0))) / pg_denom)

        n_ks_ok = jnp.sum(ks_row_ok.astype(jnp.float32))
        ks_kl_fwd = lax.stop_gradient(
            jnp.where(
                n_ks_ok > 0.0,
                jnp.sum(jnp.where(ks_row_ok, kl_ks_b, jnp.float32(0.0)))
                / jnp.maximum(n_ks_ok, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        s_top1_ks = jnp.argmax(jnp.where(valid_bk, logits_bk, jnp.float32(-1.0e30)), axis=-1)
        t_top1_ks = jnp.argmax(jnp.where(valid_bk, ks_lp_sg, jnp.float32(-1.0e30)), axis=-1)
        ks_top1_agree = lax.stop_gradient(
            jnp.where(
                n_ks_ok > 0.0,
                jnp.sum(jnp.where(ks_row_ok, (s_top1_ks == t_top1_ks).astype(jnp.float32), 0.0))
                / jnp.maximum(n_ks_ok, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        g_ks_bk = lax.stop_gradient(
            jnp.where(
                valid_bk & ks_row_ok[:, None],
                (ks_beta_f / pg_denom) * (pi_bk - p_ks_bk),
                jnp.float32(0.0),
            )
        )
        ks_g_ks_sq = lax.stop_gradient(jnp.sum(g_ks_bk * g_ks_bk))
        if cached_g_pg_sq is not None:
            ks_g_pg_sq = cached_g_pg_sq
        else:
            g_pg_bk_ks = jax.grad(lambda z: _pg_logits_loss(z, pg_row_scale))(
                lax.stop_gradient(logits_bk)
            )
            ks_g_pg_sq = lax.stop_gradient(jnp.sum(g_pg_bk_ks * g_pg_bk_ks))
        ks_g_ks_norm = jnp.sqrt(jnp.maximum(ks_g_ks_sq, jnp.float32(0.0)))
        ks_g_pg_norm = jnp.sqrt(jnp.maximum(ks_g_pg_sq, jnp.float32(0.0)))
        ks_grad_ratio = lax.stop_gradient(
            jnp.where(
                (n_ks_ok > 0.0) & (ks_beta_f > 0.0),
                ks_g_ks_norm / jnp.maximum(ks_g_pg_norm, jnp.float32(1.0e-12)),
                jnp.float32(0.0),
            )
        )
        ks_aux_extra = {
            "loss_ks": lax.stop_gradient(l_ks),
            "ks_kl_fwd": ks_kl_fwd,
            "ks_top1_agree": ks_top1_agree,
            "ks_g_ks_sq": ks_g_ks_sq,
            "ks_g_pg_sq": ks_g_pg_sq,
            "ks_grad_ratio": ks_grad_ratio,
        }

    # P1-06 FIX: keep live entropy / uniform-KL exploration gradient on guaranteed-4th suicide-win
    # turns (tok[38, 114] CertBottom Tsumo | tok[38, 116] still_4th_ends Ron+Tsumo) while keeping
    # normal non-suicide wins 100% masked so win_take stays ~100% on normal wins.
    if tokens_packed is not None:
        meta_tok = tokens_packed[1]
        if meta_tok.shape[-1] >= 117:
            tok_m38 = (
                lax.bitcast_convert_type(meta_tok[:, 4, 114:117], jnp.bfloat16).astype(jnp.float32)
                if meta_tok.dtype == jnp.uint16
                else meta_tok[:, 4, 114:117].astype(jnp.float32)
            )
            cb_or_still4th = (tok_m38[:, 0] > 0.5) | (tok_m38[:, 2] > 0.5)
        else:
            cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
    elif tokens_bf16 is not None and tokens_bf16.shape[-1] >= 117:
        tok_m38 = (
            lax.bitcast_convert_type(tokens_bf16[:, 38, 114:117], jnp.bfloat16).astype(jnp.float32)
            if tokens_bf16.dtype == jnp.uint16
            else tokens_bf16[:, 38, 114:117].astype(jnp.float32)
        )
        cb_or_still4th = (tok_m38[:, 0] > 0.5) | (tok_m38[:, 2] > 0.5)
    else:
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
    mask_win_reg = has_win & (~cb_or_still4th)

    ku_b = rl_cfg.kl_unif_beta if kl_unif_beta is None else kl_unif_beta
    ent_w = jnp.where(mask_win_reg, 0.0, cat_w_lut[cat] * ent_scale + ku_b)
    if use_fwd_unif:
        fwd_w_eff = jnp.where(mask_win_reg, 0.0, fwd_unif_w_lut[cat])
        if kl_unif_fwd_scale is not None:
            if isinstance(kl_unif_fwd_scale, (int, float)):
                if abs(float(kl_unif_fwd_scale) - 1.0) > 1.0e-12:
                    fwd_w_eff = fwd_w_eff * jnp.float32(kl_unif_fwd_scale)
            else:
                fwd_w_eff = fwd_w_eff * kl_unif_fwd_scale.astype(jnp.float32)
        fwd_u_term = fwd_w_eff * kl_unif_fwd_b
    else:
        fwd_u_term = 0.0
    if w_prefix_b is not None:
        kl_ema_b = w_prefix_b * kl_ema_b
    rd_term = jnp.float32(rd_beta) * kl_rd_b if use_rd_fkl else 0.0
    reg_per_b = (
        ent_w * neg_ent_b
        + fwd_u_term
        + rd_term
        + (ke_b * kl_ema_opd_scale * kl_ema_b if use_kl_ema else 0.0)
        + (rl_cfg.kl_old_beta * kl_old_b if float(rl_cfg.kl_old_beta) > 0.0 else 0.0)
    )
    l_reg = (
        jnp.sum(jnp.where(active_b, reg_per_b * inv_sub_denom_b, 0.0))
        if inv_sub_denom_b is not None
        else (jnp.sum(jnp.where(active_b, reg_per_b, 0.0)) / pg_denom)
    )

    # Opt-in KL-Cov ("ema" / "old") surgical entropy-collapse KL penalty (arXiv:2505.22617).
    if use_kl_cov and kl_cov_mode_cfg in ("ema", "old"):
        assert ch_old_lp_cov is not None and kl_cov_target_b is not None
        l_kl_cov, kl_cov_aux = compute_kl_cov_penalty(
            old_logp=ch_old_lp_cov,
            adv=adv_eff,
            kl_per_token=kl_cov_target_b,
            valid_mask=active_b,
            kl_cov_frac=kl_cov_frac_cfg,
            kl_cov_coef=kl_cov_coef_cfg,
            denom=pg_denom,
        )
        kl_cov_loss_tel = kl_cov_aux["kl_cov_loss"]
        kl_cov_active_frac = kl_cov_aux["kl_cov_active_frac"]
        kl_cov_pos_cov_mean = kl_cov_aux["kl_cov_pos_cov_mean"]

    # Report #5 §5.4 natural-gradient RB gate surrogate & single-intervention diagnostics
    si_cfg = rl_cfg.to_single_interv_config() if si_batch is not None else None
    l_rb = jnp.float32(0.0)
    si_rb_tr_clip_frac = jnp.float32(0.0)
    if si_batch is not None:
        assert w_traj_b is not None
        w_act_si = jnp.where(active_b, w_traj_b, jnp.float32(0.0))
        si_w_traj_mean = lax.stop_gradient(jnp.sum(w_act_si) / n_act)
        si_w_traj_max = lax.stop_gradient(jnp.max(w_act_si))
        si_w2_mean = jnp.sum(jnp.where(active_b, w_traj_b * w_traj_b, jnp.float32(0.0))) / n_act
        si_ess_frac = lax.stop_gradient(
            (si_w_traj_mean * si_w_traj_mean) / jnp.maximum(si_w2_mean, jnp.float32(1.0e-30))
        )
        psi_si_f = lax.stop_gradient(si_batch.psi_rb.astype(jnp.float32))
        si_psi_sum = lax.stop_gradient(jnp.sum(jnp.where(active_b, psi_si_f, jnp.float32(0.0))))
        if si_cfg is not None and float(rl_cfg.rb_gate_kappa) > 0.0:
            if not use_dense_bk:
                raise ValueError(
                    "Report #5 §5.4 RB gate surrogate requires dense [B, 32] action_logits (desc_bk)"
                )
            assert (
                logits_bk is not None
                and old_lp_bk is not None
                and ema_lp_bk is not None
                and ch_mask is not None
            )
            chosen_g01_u8 = jnp.sum(
                jnp.where(ch_mask, si_batch.gate_g01_u8.astype(jnp.int32), 0), axis=-1
            ).astype(jnp.uint8)
            delta_hat_term = compute_balanced_gate_delta_hat(
                chosen_g01_u8,
                lax.stop_gradient(si_batch.ret_term.astype(jnp.float32)),
                lax.stop_gradient(si_batch.v_state.astype(jnp.float32)),
            )
            delta_hat_prod = compute_balanced_gate_delta_hat(
                chosen_g01_u8, lax.stop_gradient(adv_unscaled), jnp.float32(0.0)
            )
            kl_ema_beta_eff: jax.Array | float = (
                (ke_b * kl_ema_opd_scale) if use_kl_ema else jnp.float32(0.0)
            )
            rb_out = compute_rb_gate_surrogate(
                logits_bk,
                old_lp_bk,
                ema_lp_bk,
                si_batch.gate_g01_u8,
                psi_si_f,
                delta_hat_term,
                delta_hat_prod,
                kl_ema_beta_eff,
                si_cfg,
                inv_adv_scale=inv_adv_scale,
                active_mask=active_b,
            )
            l_rb = rb_out.loss_mean if skip_bh else (jnp.sum(rb_out.loss_per_row) / pg_denom)
            rb_elig = active_b & (psi_si_f > jnp.float32(0.0))
            si_rb_tr_clip_frac = lax.stop_gradient(
                jnp.sum(jnp.where(rb_elig, rb_out.tr_clipped.astype(jnp.float32), 0.0))
                / jnp.maximum(jnp.sum(rb_elig.astype(jnp.float32)), jnp.float32(1.0))
            )
        si_rb_loss = lax.stop_gradient(l_rb)
    else:
        si_w_traj_mean = jnp.float32(0.0)
        si_w_traj_max = jnp.float32(0.0)
        si_ess_frac = jnp.float32(0.0)
        si_psi_sum = jnp.float32(0.0)
        si_rb_loss = jnp.float32(0.0)

    # Auxiliary losses (hero-masked B1_CD1 + B2a/b + optional ReadingTarget + ABC-1b/ABC-2)
    qpub_gate = jnp.clip(
        jnp.asarray(actor_qpub_active, dtype=jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
    )
    vh_blend_cfg = float(getattr(rl_cfg, "actor_vh_priv_blend", 0.0))
    vh_beta = jnp.clip(jnp.float32(vh_blend_cfg), jnp.float32(0.0), jnp.float32(1.0)) * qpub_gate
    if skip_vh:
        l_rk4 = jnp.float32(0.0)
        l_hlg = jnp.float32(0.0)
    else:
        assert out.rank4_logits is not None and out.hlgauss_logits is not None
        if vh_blend_cfg > 0.0 and (priv_v_rank4_probs is not None):
            l_rk4 = rank4_soft_blend_ce_loss(
                out.rank4_logits, rank4_soft_tgt, priv_v_rank4_probs, hero_b, vh_beta
            )
        else:
            rk4_hero_tgt = jnp.where(hero_b[:, None, None], rank4_soft_tgt.astype(jnp.float32), 0.0)
            l_rk4 = rank4_soft_ce_loss(out.rank4_logits, rk4_hero_tgt)
        if vh_blend_cfg > 0.0 and (priv_v_hlg_probs is not None):
            l_hlg = hlgauss_soft_blend_ce_loss(
                out.hlgauss_logits,
                hlgauss_tgt,
                priv_v_hlg_probs,
                hlgauss_mask.astype(jnp.float32) * hero_f,
                vh_beta,
            )
        else:
            l_hlg = hlgauss_ce_loss(
                out.hlgauss_logits, hlgauss_tgt, hlgauss_mask.astype(jnp.float32) * hero_f
            )

    qpub_logits = getattr(out, "actor_q_pub_rank4_logits", None)
    use_qpub = bool(want_qpub and (qpub_logits is not None))
    l_qpub = jnp.float32(0.0)
    if use_qpub:
        assert priv_q_rank4_probs is not None and qpub_logits is not None
        qpub_mode = str(getattr(rl_cfg, "actor_qpub_mode", "beh_p0"))
        qpub_p0 = float(getattr(rl_cfg, "actor_qpub_p0", 0.05))
        if use_dense_bk:
            assert p_old_bk is not None and valid_bk is not None and ch_mask is not None
            pq_tgt = priv_q_rank4_probs
            if pq_tgt.ndim == 2 and int(pq_tgt.shape[0]) != B and flat_src is not None:
                pq_tgt = pq_tgt[flat_src]
            l_qpub = actor_qpub_rank4_distill_loss(
                qpub_logits,
                pq_tgt,
                p_old_bk,
                valid_bk,
                active_b,
                mode=qpub_mode,
                p0=qpub_p0,
                ch_mask=ch_mask,
                qpub_active=qpub_gate,
            )
        else:
            assert (
                p_old_c_rag is not None
                and valid_c is not None
                and g_rag is not None
                and g_safe_rag is not None
                and chosen_flat is not None
            )
            ch_mask_c = valid_c & (
                jnp.arange(qpub_logits.shape[0], dtype=jnp.int32) == chosen_flat[g_safe_rag]
            )
            l_qpub = actor_qpub_rank4_distill_loss(
                qpub_logits,
                priv_q_rank4_probs,
                p_old_c_rag,
                valid_c,
                active_b,
                mode=qpub_mode,
                p0=qpub_p0,
                ch_mask=ch_mask_c,
                cand_game_id=g_rag,
                batch_size=B,
                qpub_active=qpub_gate,
            )
    if skip_bh:
        l_b1 = jnp.float32(0.0)
        l_b2a = jnp.float32(0.0)
        l_b2b = jnp.float32(0.0)
    else:
        assert (
            out.b1_logits is not None
            and out.b2_wait_logits is not None
            and out.b2_danger_logits is not None
            and b1_tgt is not None
            and b1_row is not None
            and b1_col is not None
        )
        b2_pw = float(getattr(rl_cfg, "b2_pos_weight", 1.0))
        l_b1 = b1_cd1_fused_kl_loss(out.b1_logits, b1_tgt, b1_row, b1_col)
        l_b2a = bce_with_logits_mean(
            out.b2_wait_logits, unpack_b2_bits(b2_wait_u64), mask=hero_f, pos_weight=b2_pw
        )
        l_b2b = bce_with_logits_mean(
            out.b2_danger_logits, unpack_b2_bits(b2_danger_u64), mask=hero_f, pos_weight=b2_pw
        )
    reading_w_cfg = float(getattr(rl_cfg, "reading_target_weight", 0.0))
    reading_end_cfg = float(getattr(rl_cfg, "reading_target_end", -1.0))
    if reading_target_weight is None:
        reading_w: jax.Array | float = reading_w_cfg
        has_reading_w = (reading_w_cfg > 0.0) or (reading_end_cfg > 0.0)
    elif isinstance(reading_target_weight, (int, float)):
        reading_w = float(reading_target_weight)
        has_reading_w = reading_w > 0.0
    else:
        reading_w = reading_target_weight.astype(jnp.float32)
        has_reading_w = True
    use_reading = bool(
        has_reading_w
        and (tokens_priv_extra_bf16 is not None)
        and ("reading.w_opp_seat" in actor_params)
    )
    reading_aux_extra: dict[str, jax.Array] = {}
    l_reading = jnp.float32(0.0)
    if use_reading:
        assert tokens_priv_extra_bf16 is not None
        if out.encoded.shape[1] != SEQ_LEN:
            opp_seat_out, tile_dpts_out = reading_target_heads_forward_sb(
                actor_params, out.encoded, B
            )
        else:
            opp_seat_out, tile_dpts_out = reading_target_heads_forward(actor_params, out.encoded)
        l_reading, reading_aux_extra = reading_target_aux_loss(
            opp_seat_out, tile_dpts_out, tokens_priv_extra_bf16, hero_f
        )

    cand_tgt_w = float(getattr(rl_cfg, "cand_target_weight", 0.0))
    use_cand_tgt = bool((cand_tgt_w > 0.0) and ("cand_target.w" in actor_params))
    l_cand_tgt = jnp.float32(0.0)
    if use_cand_tgt:
        b_ar_ct = jnp.arange(B, dtype=jnp.int32)
        if use_dense_bk:
            assert ch_local is not None
            if desc_bk is not None:
                chosen_desc_b = desc_bk[b_ar_ct, ch_local]
            else:
                assert desc_i8 is not None and cand_offsets is not None
                ch_f_idx = (
                    chosen_flat.astype(jnp.int32)
                    if chosen_flat is not None
                    else jnp.minimum(
                        cand_offsets.astype(jnp.int32) + ch_local, desc_i8.shape[0] - 1
                    )
                )
                chosen_desc_b = desc_i8[ch_f_idx]
            if cand_feat_bf16 is None:
                chosen_cf_b: jax.Array | None = None
            elif cand_feat_bf16.ndim == 3:
                chosen_cf_b = cand_feat_bf16[b_ar_ct, ch_local]
            else:
                assert chosen_flat is not None or cand_offsets is not None
                ch_cf_idx = (
                    chosen_flat.astype(jnp.int32)
                    if chosen_flat is not None
                    else jnp.minimum(
                        cand_offsets.astype(jnp.int32) + ch_local,
                        cand_feat_bf16.shape[0] - 1,
                    )
                )
                chosen_cf_b = cand_feat_bf16[ch_cf_idx]
        else:
            assert desc_i8 is not None and chosen_flat is not None
            ch_f_idx = chosen_flat.astype(jnp.int32)
            chosen_desc_b = desc_i8[ch_f_idx]
            chosen_cf_b = cand_feat_bf16[ch_f_idx] if cand_feat_bf16 is not None else None

        if out.encoded.shape[1] != SEQ_LEN:
            from .kernels.attn_s39_packed import unpack_games_3_3d

            enc_b39w = unpack_games_3_3d(out.encoded, out.encoded.shape[0], B)
        else:
            enc_b39w = out.encoded

        ct_logits = cand_target_head_forward(
            actor_params,
            cfg,
            enc_b39w,
            chosen_desc_b,
            chosen_cand_feat_bf16=chosen_cf_b,
            stop_grad_scorer=bool(getattr(rl_cfg, "cand_target_stop_grad", False)),
        )
        hlg_f = lax.stop_gradient(hlgauss_tgt.astype(jnp.float32))
        w_ct = jnp.maximum(hlgauss_mask.astype(jnp.float32), 0.0) * hero_f
        t_gain = (hlg_f >= 1000.0).astype(jnp.float32)
        t_bigwin = (hlg_f >= 3900.0).astype(jnp.float32)
        t_loss = (hlg_f <= -2000.0).astype(jnp.float32)
        t_dpts = jnp.clip(hlg_f / jnp.float32(8000.0), jnp.float32(-3.0), jnp.float32(3.0))
        bce0 = _bce_elem_with_logits(ct_logits[:, 0], t_gain)
        bce1 = _bce_elem_with_logits(ct_logits[:, 1], t_bigwin)
        bce2 = _bce_elem_with_logits(ct_logits[:, 2], t_loss)
        huber3 = _huber_loss(ct_logits[:, 3] - t_dpts, 1.0)
        per_row_ct = jnp.float32(0.25) * (bce0 + bce1 + bce2 + huber3)
        w_ct_sum = jnp.sum(w_ct)
        l_cand_tgt = jnp.where(
            w_ct_sum > 0.0,
            jnp.sum(jnp.where(w_ct > 0.0, w_ct * per_row_ct, jnp.float32(0.0)))
            / jnp.maximum(w_ct_sum, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )

    l_rltt = jnp.float32(0.0)
    rltt_kl_k1_k2 = jnp.float32(0.0)
    rltt_early_exit_1e3 = jnp.float32(0.0)
    if use_rltt:
        assert tap_stage_rltt is not None
        tap_raw: jax.Array | None = getattr(out, "loop_tap", None)
        if tap_raw is None:
            tap_raw = getattr(out, "tap_encoded", None)
        if tap_raw is None and tap_sink:
            tap_raw = tap_sink[0]
        if tap_raw is None and _fn_accepts_kwarg(backbone_forward, "tap_stage"):
            bb_tap_out = backbone_forward(
                actor_params,
                cfg,
                tokens_bf16,
                tokens_packed=tokens_packed,
                events_u32=events_u32,
                event_lens=event_lens,
                tokens_ext_bf16=tokens_ext_bf16,
                kernel_ops=kernel_ops,
                tap_stage=tap_stage_rltt,
            )
            if isinstance(bb_tap_out, tuple) and len(bb_tap_out) == 2:
                tap_raw = bb_tap_out[1]
        if tap_raw is not None:
            logits_k1 = _score_tapped_loop_logits(
                actor_params,
                cfg,
                tap_raw,
                B,
                desc_i8=desc_i8,
                cand_game_id=cand_game_id,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_bf16,
                cand_offsets=cand_offsets,
                legal_counts=legal_counts,
                use_dense_bk=use_dense_bk,
                kernel_ops=kernel_ops,
            )
            if use_dense_bk:
                assert valid_bk is not None and logp_bk is not None and pi_bk is not None
                masked_k1 = jnp.where(valid_bk, logits_k1.astype(jnp.float32), -1.0e30)
                logp_k1_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_k1, axis=-1), -1.0e30)
                pi_k_sg = lax.stop_gradient(pi_bk)
                logp_k_sg = lax.stop_gradient(logp_bk)
                kl_k1_k2_b = jnp.maximum(
                    jnp.sum(
                        jnp.where(valid_bk, pi_k_sg * (logp_k_sg - logp_k1_bk), 0.0),
                        axis=-1,
                    ),
                    jnp.float32(0.0),
                )
            else:
                assert (
                    valid_c is not None
                    and g_rag is not None
                    and logp_rag is not None
                    and pi_rag is not None
                )
                logp_k1_c, _ = segment_log_softmax(logits_k1.astype(jnp.float32), g_rag, B)
                pi_k_sg_c = lax.stop_gradient(pi_rag)
                logp_k_sg_c = lax.stop_gradient(logp_rag)
                kl_k1_k2_b = jnp.maximum(
                    jax.ops.segment_sum(
                        jnp.where(valid_c, pi_k_sg_c * (logp_k_sg_c - logp_k1_c), 0.0),
                        g_rag,
                        num_segments=B + 1,
                    )[:B],
                    jnp.float32(0.0),
                )
            rltt_kl_k1_k2 = jnp.sum(jnp.where(active_b, kl_k1_k2_b, 0.0)) / n_act
            rltt_early_exit_1e3 = (
                jnp.sum(
                    jnp.where(
                        active_b,
                        (kl_k1_k2_b < jnp.float32(1.0e-3)).astype(jnp.float32),
                        0.0,
                    )
                )
                / n_act
            )
            l_rltt = rltt_kl_k1_k2

    total_loss = (
        l_pg
        + (l_opd if use_opd else 0.0)
        + (l_ks if use_ks else 0.0)
        + l_reg
        + (l_rb if (si_batch is not None and float(rl_cfg.rb_gate_kappa) > 0.0) else 0.0)
        + (0.0 if skip_vh else act_rk4_w * l_rk4 + act_hlg_w * l_hlg)
        + (jnp.float32(qpub_w_cfg) * l_qpub if use_qpub else 0.0)
        + rl_cfg.b1_weight * l_b1
        + rl_cfg.b2_weight * l_b2a
        + rl_cfg.b2_weight * l_b2b
        + (jnp.asarray(reading_w, dtype=jnp.float32) * l_reading if use_reading else 0.0)
        + (jnp.float32(cand_tgt_w) * l_cand_tgt if use_cand_tgt else 0.0)
        + (jnp.float32(eff_loop_kd_w) * l_rltt if use_rltt else 0.0)
    )
    if use_kl_cov and kl_cov_mode_cfg in ("ema", "old"):
        total_loss = total_loss + l_kl_cov

    approx_kl = jnp.sum(jnp.where(active_b, kl_old_b, 0.0)) / n_act
    ent_b = -neg_ent_b
    mean_ent = jnp.sum(jnp.where(active_b, ent_b, 0.0)) / n_act
    ent_disc = jnp.sum(jnp.where(active_b & (cat == 0), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 0)).astype(jnp.float32)), 1.0
    )
    ent_riichi = jnp.sum(jnp.where(active_b & (cat == 1), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 1)).astype(jnp.float32)), 1.0
    )
    ent_meld = jnp.sum(jnp.where(active_b & (cat == 2), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 2)).astype(jnp.float32)), 1.0
    )
    ent_other = jnp.sum(jnp.where(active_b & (cat == 3), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 3)).astype(jnp.float32)), 1.0
    )
    mean_kl_ema = (
        jnp.sum(jnp.where(active_b, kl_ema_b, 0.0)) / n_act if use_kl_ema else jnp.float32(0.0)
    )
    mean_kl_unif_fwd = (
        jnp.sum(jnp.where(active_b & (~mask_win_reg), kl_unif_fwd_b, 0.0)) / n_act
        if use_fwd_unif
        else jnp.float32(0.0)
    )
    rd_act_m = active_b & rd_active_b
    mean_kl_rd = (
        jnp.sum(jnp.where(rd_act_m, kl_rd_b, 0.0))
        / jnp.maximum(jnp.sum(rd_act_m.astype(jnp.float32)), 1.0)
        if use_rd_fkl
        else jnp.float32(0.0)
    )
    eff_r_lo = (
        (jnp.float32(1.0) - hbspo_eps_lo) if use_hbspo else (cispo_r_lo if cispo_w >= 1.0 else r_lo)
    )
    eff_r_hi = (
        (jnp.float32(1.0) + hbspo_eps_hi) if use_hbspo else (cispo_r_hi if cispo_w >= 1.0 else r_hi)
    )
    clip_frac = (
        jnp.sum(
            jnp.where(
                active_b,
                ((ch_ratio < eff_r_lo) | (ch_ratio > eff_r_hi)).astype(jnp.float32),
                0.0,
            )
        )
        / n_act
    )
    if cispo_w >= 1.0:
        clip_low_b = ch_ratio < cispo_r_lo
        clip_high_b = ch_ratio > cispo_r_hi
    else:
        clip_low_b = (ch_ratio < eff_r_lo) & (adv_eff < jnp.float32(0.0))
        clip_high_b = (ch_ratio > eff_r_hi) & (adv_eff > jnp.float32(0.0))
    clip_frac_low = jnp.sum(jnp.where(active_b, clip_low_b.astype(jnp.float32), 0.0)) / n_act
    clip_frac_high = jnp.sum(jnp.where(active_b, clip_high_b.astype(jnp.float32), 0.0)) / n_act
    dual_clip_frac = jnp.sum(jnp.where(active_b, dual_clipped.astype(jnp.float32), 0.0)) / n_act
    ratio_dev_mean = jnp.sum(jnp.where(active_b, jnp.abs(ch_ratio - 1.0), 0.0)) / n_act

    aux = {
        "loss_total": total_loss,
        "loss_pg": l_pg,
        **opd_aux_extra,
        **ks_aux_extra,
        **reading_aux_extra,
        "loss_rk4": l_rk4,
        "loss_hlg": l_hlg,
        **({"loss_qpub_rk4": l_qpub, "actor/loss_qpub_rk4": l_qpub} if qpub_w_cfg > 0.0 else {}),
        "loss_cand_target": l_cand_tgt,
        "loss_b1": l_b1,
        "loss_b2a": l_b2a,
        "loss_b2b": l_b2b,
        "entropy": mean_ent,
        "ent_disc": ent_disc,
        "ent_riichi": ent_riichi,
        "ent_meld": ent_meld,
        "ent_other": ent_other,
        "kl_ema": mean_kl_ema,
        **({"kl_unif_fwd": mean_kl_unif_fwd} if use_fwd_unif else {}),
        **({"kl_riichi_dama": mean_kl_rd} if use_rd_fkl else {}),
        **(
            {
                "rltt_kl_k1_k2": rltt_kl_k1_k2,
                "rltt_early_exit_1e3": rltt_early_exit_1e3,
            }
            if use_rltt
            else {}
        ),
        "approx_kl": approx_kl,
        **(
            {
                "kl_cov_loss": kl_cov_loss_tel,
                "kl_cov_active_frac": kl_cov_active_frac,
                "kl_cov_pos_cov_mean": kl_cov_pos_cov_mean,
            }
            if use_kl_cov
            else {}
        ),
        "clip_frac": clip_frac,
        "clip_frac_low": clip_frac_low,
        "clip_frac_high": clip_frac_high,
        "dual_clip_frac": dual_clip_frac,
        "ratio_dev_mean": ratio_dev_mean,
        "adv_spread_keep_frac": adv_spread_keep_frac,
        "si_w_traj_mean": si_w_traj_mean,
        "si_w_traj_max": si_w_traj_max,
        "si_ess_frac": si_ess_frac,
        "si_psi_sum": si_psi_sum,
        "si_rb_loss": si_rb_loss,
        "si_rb_tr_clip_frac": si_rb_tr_clip_frac,
    }

    if rl_cfg.adaptive_dr_cstar:
        if rl_cfg.dr_control_variate:
            assert v_exp_old is not None
            # P1-09 FIX: evaluate cstar_num4/den4 strictly ON-POLICY at behavior policy p_old
            # (ratio = 1.0, unclipped, exact CUDA v72_rl_ops.cu:2819-2907 parity) so mb > 1
            # never introduces off-policy drift or clip-asymmetry bias into c*!
            # Decoupled-DR-c*: use action-independent V_state in c* numerator so pure-noise
            # Q_priv has exact c*_noise = 0.000 (eliminating +0.50 V_exp correlation bias!).
            adv_cstar = (
                lax.stop_gradient(
                    (a_td + (v_exp_old - lax.stop_gradient(v_state.astype(jnp.float32))))
                    * inv_adv_scale
                )
                if v_state is not None
                else lax.stop_gradient(a_td * inv_adv_scale)
            )
            g_dapo_ch = -adv_cstar  # [B] exact on-policy score-gradient weight (ratio = 1.0)

            if use_dense_bk:
                assert _cstar_dense is not None
                _ch_mask, _valid_bk, _aq_onpol_bk, _p_old_bk = _cstar_dense
                ch_f = _ch_mask.astype(jnp.float32)
                u_bk = jnp.where(_valid_bk, g_dapo_ch[:, None] * (ch_f - _p_old_bk), 0.0)
                g_cv_lp = jnp.where(_valid_bk, (ch_f - _p_old_bk) * _aq_onpol_bk, 0.0)
                sum_g_cv = jnp.sum(g_cv_lp, axis=-1, keepdims=True)
                v_bk = jnp.where(_valid_bk, g_cv_lp - _p_old_bk * sum_g_cv, 0.0)

                dot_neg_uv = jnp.sum((-u_bk) * v_bk, axis=-1)
                dot_vv = jnp.sum(v_bk * v_bk, axis=-1)
            else:
                assert _cstar_ragged is not None and chosen_flat is not None
                _valid_c, _g_safe, _aq_onpol, _p_old, _g = _cstar_ragged
                is_ch_c = _valid_c & (
                    jnp.arange(out.action_logits.shape[0], dtype=jnp.int32) == chosen_flat[_g_safe]
                )
                ch_f_c = is_ch_c.astype(jnp.float32)
                u_c = jnp.where(_valid_c, g_dapo_ch[_g_safe] * (ch_f_c - _p_old), 0.0)
                g_cv_lp_c = jnp.where(_valid_c, (ch_f_c - _p_old) * _aq_onpol, 0.0)
                sum_g_cv_b = jax.ops.segment_sum(g_cv_lp_c, _g, num_segments=B + 1)[:B]
                v_c = jnp.where(_valid_c, g_cv_lp_c - _p_old * sum_g_cv_b[_g_safe], 0.0)

                dot_neg_uv = jax.ops.segment_sum(
                    jnp.where(_valid_c, (-u_c) * v_c, 0.0), _g, num_segments=B + 1
                )[:B]
                dot_vv = jax.ops.segment_sum(
                    jnp.where(_valid_c, v_c * v_c, 0.0), _g, num_segments=B + 1
                )[:B]

            cstar_w = (
                jnp.where(active_b, w_pg * w_pg, 0.0)
                if w_pg is not None
                else active_b.astype(jnp.float32)
            )
            cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32) * cstar_w[:, None]  # [B, 4]
            aux["cstar_num4"] = lax.stop_gradient(jnp.sum(cat_oh * dot_neg_uv[:, None], axis=0))
            aux["cstar_den4"] = lax.stop_gradient(jnp.sum(cat_oh * dot_vv[:, None], axis=0))
        else:
            aux["cstar_num4"] = jnp.zeros((4,), dtype=jnp.float32)
            aux["cstar_den4"] = jnp.zeros((4,), dtype=jnp.float32)

    return total_loss, aux


def opd_buffer_minibatch_loss(
    actor_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tok_pub_u16: jax.Array,  # [B_opd, 39, 128] u16 (or bf16)
    events_u32: jax.Array,  # [B_opd, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B_opd] i32
    desc_bk: jax.Array,  # [B_opd, 32, 16] i8
    legal_counts: jax.Array,  # [B_opd] i32
    sigma_star: jax.Array,  # [B_opd, 32] f32 (guard-clean!)
    q_completed: jax.Array,  # [B_opd, 32] f32
    old_logits: jax.Array,  # [B_opd, 32] f32
    override_mask: jax.Array,  # [B_opd] bool/u8
    dq_gain: jax.Array,  # [B_opd] f32
    gamma_purif: jax.Array,  # [B_opd] f32
    tok_ext_u16: jax.Array | None = None,  # [B_opd, 39, 16] u16/bf16 (v7.3)
    cand_feat_u16: jax.Array | None = None,  # [B_opd, 32, 16] u16/bf16 (v7.3)
    valid_row_mask: jax.Array | None = None,
    kernel_ops: dict[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Stage-S3 dense Buffer-OPD loss over offloaded tactical search shards.

    - Override rows (`override_mask > 0.5`): EV-gain-weighted straight-through FKL with
      `w_ov = clip(dq_gain / 0.02, 0.5, 4.0) * gamma_purif` and exact bounded gradient `pi - sigma*`.
    - Matched non-override anchor rows (`override_mask <= 0.5`):
      `anchor_weight * (0.85 * SRKL(0.10) + 0.15 * SKL(0.10))` weighted by `gamma_purif`.
    - Emits staleness drift `opd_buf_kl_drift = mean(KL(pi_theta || pi_old))`,
      `opd_buf_ov_retention`, and exact logit gradient norm squared `opd_buf_g_sq`.
    """
    from .search_opd_tpu import opd_skew_kl_per_row

    out = forward_model(
        actor_params,
        cfg,
        tok_pub_u16,
        tokens_ext_bf16=tok_ext_u16,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_u16,
        legal_counts=legal_counts,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=kernel_ops,
    )
    assert out.action_logits is not None
    logits_bk = out.action_logits.astype(jnp.float32)  # [B_opd, 32]
    k_max = int(logits_bk.shape[-1])
    lc = legal_counts.astype(jnp.int32)
    slot_k = jnp.arange(k_max, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lc[:, None]

    masked_logits = jnp.where(valid_bk, logits_bk, jnp.float32(-1.0e30))
    log_pi_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_logits, axis=-1), jnp.float32(0.0))
    pi_bk = jnp.where(valid_bk, jax.nn.softmax(masked_logits, axis=-1), jnp.float32(0.0))

    sig_raw = lax.stop_gradient(
        jnp.where(valid_bk, jnp.maximum(sigma_star.astype(jnp.float32), 0.0), 0.0)
    )
    sig_sum = jnp.sum(sig_raw, axis=-1, keepdims=True)
    row_ok = (lc >= 2) & (sig_sum[:, 0] > 1.0e-30)
    if valid_row_mask is not None:
        row_ok = row_ok & (valid_row_mask.astype(jnp.float32) > 0.5)
    p_tgt = jnp.where(valid_bk & row_ok[:, None], sig_raw / jnp.maximum(sig_sum, 1.0e-30), 0.0)
    p_pos = valid_bk & (p_tgt > 0.0)
    log_p_s = jnp.log(jnp.where(p_pos, p_tgt, jnp.float32(1.0)))

    ov_b = row_ok & (override_mask.astype(jnp.float32) > 0.5)
    anc_b = row_ok & (~ov_b)
    gam_b = lax.stop_gradient(jnp.maximum(gamma_purif.astype(jnp.float32), 0.0))
    dq_b = lax.stop_gradient(dq_gain.astype(jnp.float32))
    anchor_w = float(getattr(rl_cfg, "opd_buffer_anchor_weight", 0.35))
    skew_alpha = float(getattr(rl_cfg, "opd_skew_alpha", 0.10))
    srkl_w = float(getattr(rl_cfg, "opd_srkl_weight", 0.85))
    skl_w = float(getattr(rl_cfg, "opd_skl_weight", 0.15))

    w_ov = jnp.clip(dq_b / jnp.float32(0.02), jnp.float32(0.5), jnp.float32(4.0)) * gam_b
    w_anc = jnp.float32(anchor_w) * gam_b
    row_w = jnp.where(ov_b, w_ov, jnp.where(anc_b, w_anc, jnp.float32(0.0)))

    # Straight-through FKL on overrides: exact gradient `pi_theta - sigma_star` (identical to
    # `-sum(sigma_star * log_pi_theta)`), zero dead-zone clip, and 0.0 loss at `pi_theta == sigma*`.
    lr_fwd_raw = jnp.where(p_pos, log_p_s - log_pi_bk, jnp.float32(0.0))
    lr_fwd_st = lr_fwd_raw + lax.stop_gradient(jnp.clip(lr_fwd_raw, -3.0, 3.0) - lr_fwd_raw)
    fkl_ov_row = jnp.sum(jnp.where(p_pos, p_tgt * lr_fwd_st, jnp.float32(0.0)), axis=-1)

    anc_per_row, srkl_row, skl_row, _, act_t1, tgt_t1 = opd_skew_kl_per_row(
        logits_bk,
        p_tgt,
        lc,
        alpha=skew_alpha,
        srkl_weight=srkl_w,
        skl_weight=skl_w,
        clip_log_ratio=3.0,
        ts_override_fkl=False,
    )

    n_valid = jnp.sum(row_ok.astype(jnp.float32))
    inv_n = jnp.where(n_valid > 0.0, 1.0 / jnp.maximum(n_valid, 1.0e-30), jnp.float32(0.0))
    n_ov = jnp.sum(ov_b.astype(jnp.float32))
    inv_ov = jnp.where(n_ov > 0.0, 1.0 / jnp.maximum(n_ov, 1.0e-30), jnp.float32(0.0))
    n_anc = jnp.sum(anc_b.astype(jnp.float32))
    inv_anc = jnp.where(n_anc > 0.0, 1.0 / jnp.maximum(n_anc, 1.0e-30), jnp.float32(0.0))

    per_row = jnp.where(ov_b, fkl_ov_row, jnp.where(anc_b, anc_per_row, jnp.float32(0.0)))
    loss = jnp.sum(row_w * per_row) * inv_n

    # Exact logit-space gradient norm squared ||dL/dlogits||^2 for global RMS scaling in trainer.py
    logits_sg = lax.stop_gradient(logits_bk)
    row_w_sg = lax.stop_gradient(row_w)
    inv_n_sg = lax.stop_gradient(inv_n)

    def _buf_logits_loss(z_bk: jax.Array) -> jax.Array:
        m_z = jnp.where(valid_bk, z_bk, jnp.float32(-1.0e30))
        lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), jnp.float32(0.0))
        lr_z_raw = jnp.where(p_pos, log_p_s - lp_z, jnp.float32(0.0))
        lr_z_st = lr_z_raw + lax.stop_gradient(jnp.clip(lr_z_raw, -3.0, 3.0) - lr_z_raw)
        fkl_z = jnp.sum(jnp.where(p_pos, p_tgt * lr_z_st, jnp.float32(0.0)), axis=-1)
        anc_z, *_ = opd_skew_kl_per_row(
            z_bk,
            p_tgt,
            lc,
            alpha=skew_alpha,
            srkl_weight=srkl_w,
            skl_weight=skl_w,
            clip_log_ratio=3.0,
            ts_override_fkl=False,
        )
        pr_z = jnp.where(ov_b, fkl_z, jnp.where(anc_b, anc_z, jnp.float32(0.0)))
        return jnp.sum(row_w_sg * pr_z) * inv_n_sg

    g_buf_bk = jax.grad(_buf_logits_loss)(logits_sg)
    opd_buf_g_sq = lax.stop_gradient(jnp.sum(g_buf_bk * g_buf_bk))

    # Staleness telemetry KL(pi_theta || pi_old), override retention, and search Q EV lift
    old_masked = jnp.where(
        valid_bk, lax.stop_gradient(old_logits.astype(jnp.float32)), jnp.float32(-1.0e30)
    )
    log_pi_old = jnp.where(valid_bk, jax.nn.log_softmax(old_masked, axis=-1), jnp.float32(0.0))
    pi_old = jnp.where(valid_bk, jax.nn.softmax(old_masked, axis=-1), jnp.float32(0.0))
    kl_drift_row = jnp.sum(
        jnp.where(valid_bk, pi_bk * (log_pi_bk - log_pi_old), jnp.float32(0.0)), axis=-1
    )
    opd_buf_kl_drift = lax.stop_gradient(
        jnp.sum(jnp.where(row_ok, kl_drift_row, jnp.float32(0.0))) * inv_n
    )
    opd_buf_ov_retention = lax.stop_gradient(
        jnp.sum(jnp.where(ov_b, (act_t1 == tgt_t1).astype(jnp.float32), jnp.float32(0.0))) * inv_ov
    )
    opd_buf_top1_overlap = lax.stop_gradient(
        jnp.sum(jnp.where(row_ok, (act_t1 == tgt_t1).astype(jnp.float32), jnp.float32(0.0))) * inv_n
    )
    q_comp_f = lax.stop_gradient(
        jnp.where(valid_bk, q_completed.astype(jnp.float32), jnp.float32(0.0))
    )
    ev_lift_row = jnp.sum(jnp.where(valid_bk, (pi_bk - pi_old) * q_comp_f, 0.0), axis=-1)
    opd_buf_q_ev_lift = lax.stop_gradient(jnp.sum(jnp.where(row_ok, ev_lift_row, 0.0)) * inv_n)

    aux = {
        "loss_opd_buf": loss,
        "opd_buf_fkl_ov": lax.stop_gradient(jnp.sum(jnp.where(ov_b, fkl_ov_row, 0.0)) * inv_ov),
        "opd_buf_kl_anc": lax.stop_gradient(jnp.sum(jnp.where(anc_b, anc_per_row, 0.0)) * inv_anc),
        "opd_buf_kl_rev": lax.stop_gradient(jnp.sum(jnp.where(anc_b, srkl_row, 0.0)) * inv_anc),
        "opd_buf_kl_fwd": lax.stop_gradient(jnp.sum(jnp.where(anc_b, skl_row, 0.0)) * inv_anc),
        "opd_buf_kl_drift": opd_buf_kl_drift,
        "opd_buf_ov_retention": opd_buf_ov_retention,
        "opd_buf_top1_overlap": opd_buf_top1_overlap,
        "opd_buf_g_sq": opd_buf_g_sq,
        "opd_buf_q_ev_lift": opd_buf_q_ev_lift,
        "opd_buf_active_rows": lax.stop_gradient(n_valid),
        "opd_buf_ov_rows": lax.stop_gradient(n_ov),
        "opd_buf_anc_rows": lax.stop_gradient(n_anc),
        "opd_buf_purif_gamma": lax.stop_gradient(jnp.sum(jnp.where(row_ok, gam_b, 0.0)) * inv_n),
    }
    return loss, aux


def _chosen_q_rank4_opp_ce_loss(
    privq_params: ParamsDict,
    encoded: jax.Array,
    chosen_desc: jax.Array,
    opp_rank4_tgt: jax.Array,  # [B, 3, 4] f32 (relative seats 1..3)
    active_b: jax.Array,  # [B] bool
    n_act: jax.Array,  # scalar f32 >= 1
    chosen_cand_feat_bf16: jax.Array | None = None,
) -> jax.Array:
    """Exact 3-opponent DistQ-Rank4 CE scaled by 1/3 (matches CUDA v72_model_bwd.cu:1351)."""
    B = chosen_desc.shape[0]
    enc_b39 = (
        encoded[:, : 3 * SEQ_LEN, :].reshape(-1, SEQ_LEN, encoded.shape[-1])[:B]
        if encoded.shape[1] != SEQ_LEN
        else encoded
    )
    tiles = enc_b39[:, 0:34, :]
    seats = enc_b39[:, 34:38, :]
    glob = enc_b39[:, 38, :]

    r = chosen_desc.astype(jnp.int32)
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(privq_params)

    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * pri_ok[:, None].astype(jnp.bfloat16)
    t_pri = jnp.einsum("bt,btw->bw", oh_pri, tiles, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    p_pri = _gemm_bf16(t_pri, privq_params["scorer.w_tile_prim"]).astype(jnp.float32) * pri_ok[
        :, None
    ].astype(jnp.float32)

    oh_ed0 = jax.nn.one_hot(rem_f_safe[:, 0], 34, dtype=jnp.bfloat16) * is_first[:, 0:1].astype(
        jnp.bfloat16
    )
    oh_ed1 = jax.nn.one_hot(rem_f_safe[:, 1], 34, dtype=jnp.bfloat16) * is_first[:, 1:2].astype(
        jnp.bfloat16
    )
    t_ed01 = jnp.einsum(
        "bkt,btw->bkw",
        jnp.stack([oh_ed0, oh_ed1], axis=1),
        tiles,
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    p_ed01 = _gemm_bf16(t_ed01, privq_params["scorer.w_tile_edit"]).astype(jnp.float32)
    p_ed = p_ed01[:, 0, :] * is_first[:, 0:1].astype(jnp.float32) + p_ed01[:, 1, :] * is_first[
        :, 1:2
    ].astype(jnp.float32)

    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * src_ok[:, None].astype(jnp.bfloat16)
    s_src = jnp.einsum("bs,bsw->bw", oh_src, seats, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    p_src = _gemm_bf16(s_src, privq_params["scorer.w_seat"]).astype(jnp.float32) * src_ok[
        :, None
    ].astype(jnp.float32)

    p_glob = _gemm_bf16(glob, privq_params["scorer.w_glob"]).astype(jnp.float32)
    p_shared = lax.dot_general(
        w_shared.astype(jnp.bfloat16),
        shared_tbl,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    a_c = p_glob + p_pri + p_ed + p_src + p_shared
    if "scorer.w_hero_seat" in privq_params:
        a_c = a_c + _gemm_bf16(enc_b39[:, 34, :], privq_params["scorer.w_hero_seat"]).astype(
            jnp.float32
        )
    if "scorer.chi_geom_emb" in privq_params:
        chi_oh = _decode_chi_geom_onehot(r)
        a_c = a_c + _apply_chi_geom_emb(chi_oh, privq_params["scorer.chi_geom_emb"])
    if chosen_cand_feat_bf16 is not None and ("scorer.w_cand_feat" in privq_params):
        ch_cf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if chosen_cand_feat_bf16.dtype == jnp.uint16
            else chosen_cand_feat_bf16.astype(jnp.bfloat16)
        )
        a_c = a_c + _gemm_bf16_to_f32(ch_cf, privq_params["scorer.w_cand_feat"])
    sc_hact = jax.nn.silu(a_c).astype(jnp.bfloat16)
    mid_mm = _gemm_bf16(sc_hact, privq_params["scorer.w_mid"])
    v_c = (
        mid_mm.astype(jnp.float32)
        + privq_params["scorer.b_mid"].astype(jnp.bfloat16).astype(jnp.float32)
        + sc_hact.astype(jnp.float32)
    )
    sc_mid_act = jax.nn.silu(v_c).astype(jnp.bfloat16)

    q_rk4_opp = (
        _gemm_bf16_to_f32(sc_mid_act, privq_params["scorer.w_q_rank4_opp"])
        + privq_params["scorer.b_q_rank4_opp"].astype(jnp.float32)[None, :]
    ).reshape(B, 3, 4)

    y_opp = opp_rank4_tgt.astype(jnp.float32)
    ysum = jnp.sum(y_opp, axis=-1, keepdims=True)
    opp_act = active_b[:, None] & (ysum[..., 0] > 0.5)
    y_norm = jnp.where(ysum > 0.5, y_opp / jnp.maximum(ysum, 1.0e-30), 0.0)
    log_p = jax.nn.log_softmax(q_rk4_opp, axis=-1)
    ce_per = jnp.where(opp_act, -jnp.sum(y_norm * log_p, axis=-1), 0.0)  # [B, 3]
    # Scale 3-opponent rank-4 CE by 1/3 so 3 opponent seats balance 1:1 with hero seat
    return (jnp.sum(ce_per) / n_act) * jnp.float32(1.0 / 3.0)


def privq_minibatch_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array
    | None = None,  # [B, 39, 128] bf16 OR [B, 39, 112] when tokens_priv_extra_bf16 is given
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    desc_i8: jax.Array | None = None,  # [max_TC, 16] i8
    cand_game_id: jax.Array | None = None,  # [max_TC] i32
    chosen_flat: jax.Array | None = None,  # [B] i32
    chosen_desc_i8: jax.Array | None = None,  # [B, 16] i8 (direct compact replay input!)
    chosen_cand_feat_bf16: jax.Array | None = None,  # optional [B, 16] bf16/u16 (v7.3)
    returns: jax.Array,  # [B] f32
    rank4_soft_tgt: jax.Array,  # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,  # [B] f32
    hlgauss_mask: jax.Array,  # [B] f32
    u4: jax.Array,  # [4] f32 (or [B, 4] f32)
    u4_act_b4: jax.Array | None = None,  # optional [B, 4] f32 per-sample acting-seat payoff vector
    u4_rel4_b44: jax.Array
    | None = None,  # optional [B, 4_rel, 4_rank] f32 per-sample 4-seat payoff table
    tql_sub_batch: tuple[jax.Array, ...]
    | None = None,  # optional (tok, priv, ev, el[, ext]) for TQL attn-entropy control
    draw_cv37_batch: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | None = None,  # optional (obs_t37, u37, draw_seat, valid, tgt_dv4) for single-pass DrawCV-37
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick PrivQCritic DistQ-Rank4 + MSE + ValueHead loss (v72_rl_trainer.cu:3279-3392)."""
    # Score ONLY the chosen action per game via zero-scatter edit_scorer_chosen_forward (~25x faster!)
    if chosen_desc_i8 is not None:
        chosen_desc = chosen_desc_i8
    else:
        assert desc_i8 is not None and chosen_flat is not None
        chosen_desc = desc_i8[chosen_flat]  # [B, 16] i8
    u4_eff = (
        u4_act_b4.astype(jnp.float32)
        if u4_act_b4 is not None
        else (
            u4_rel4_b44[:, 0, :].astype(jnp.float32)
            if u4_rel4_b44 is not None
            else u4.astype(jnp.float32)
        )
    )
    pure_vhead = (rl_cfg.q_rk4_weight <= 0.0) and (rl_cfg.q_mse_weight <= 0.0)
    skip_chosen_scorer = pure_vhead and (not rl_cfg.regret_head)
    fwd_extra: dict[str, Any] = {}
    if u4_rel4_b44 is not None and _fn_accepts_kwarg(forward_model, "u4_rel4_b44"):
        fwd_extra["u4_rel4_b44"] = u4_rel4_b44
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_packed=tokens_packed,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=None if skip_chosen_scorer else chosen_desc,
        chosen_cand_feat_bf16=None if skip_chosen_scorer else chosen_cand_feat_bf16,
        u4=u4_eff,
        skip_belief_heads=True,
        emit_regret_head=rl_cfg.regret_head,
        fix_qmse_jacobian=rl_cfg.fix_qmse_jacobian,
        kernel_ops=kernel_ops,
        **fwd_extra,
    )
    assert out.rank4_logits is not None

    # Chosen-action DistQ-Rank4 CE + scalar Q_u MSE (masked strictly by active_b so held-out 1/8 TV lanes
    # whose rank4_soft_tgt & hlgauss_mask are zeroed receive EXACT 0.0 loss and 0.0 gradient!)
    y_hero_rk4 = rank4_soft_tgt[:, 0, :]  # [B, 4] acting seat rel=0
    qsum = jnp.sum(y_hero_rk4, axis=-1, keepdims=True)
    active_b = qsum[:, 0] > 0.5  # [B] bool
    w_act = active_b.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(w_act), 1.0)
    y_norm = jnp.where(qsum > 0.5, y_hero_rk4 / jnp.maximum(qsum, 1.0e-30), 0.0)

    u4_f = u4_eff
    u4_min = jnp.min(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.min(u4_f)
    u4_max = jnp.max(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.max(u4_f)
    ret_raw = lax.stop_gradient(returns.astype(jnp.float32))
    # 2C safe_clamped_st: clamp Q-boosted scalar target to achievable simplex hull [u_min, u_max]
    ret_sg = jnp.clip(ret_raw, u4_min, u4_max) if rl_cfg.fix_qmse_jacobian else ret_raw

    if pure_vhead:
        v0_logits = out.rank4_logits[:, 0, :].astype(jnp.float32)
        log_pv0 = jax.nn.log_softmax(v0_logits, axis=-1)
        l_q_ce = jnp.sum(jnp.where(active_b, -jnp.sum(y_norm * log_pv0, axis=-1), 0.0)) / n_act
        q_u_ch = jnp.sum(jax.nn.softmax(v0_logits, axis=-1) * u4_f, axis=-1)
    else:
        assert out.action_logits is not None and out.q_rank4_logits is not None
        q_u_ch = out.action_logits  # [B]
        q_rk4_ch = out.q_rank4_logits  # [B, 4]
        log_pq = jax.nn.log_softmax(q_rk4_ch, axis=-1)
        l_q_ce = jnp.sum(jnp.where(active_b, -jnp.sum(y_norm * log_pq, axis=-1), 0.0)) / n_act

    err = q_u_ch - ret_sg
    q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
    if q_huber_d > 0.0:
        l_q_mse = jnp.sum(jnp.where(active_b, _huber_loss(err, q_huber_d), 0.0)) / n_act
    else:
        mse_val = jnp.sum(jnp.where(active_b, err * err, 0.0)) / n_act
        l_q_mse = 0.5 * mse_val

    # v7.1.1-grade critic diagnostics (explained variance & mean prediction bias over active lanes)
    err_raw = q_u_ch - ret_raw
    mse_raw = jnp.sum(jnp.where(active_b, err_raw * err_raw, 0.0)) / n_act
    ret_mean = jnp.sum(w_act * ret_raw) / n_act
    ret_var = jnp.sum(w_act * (ret_raw - ret_mean) ** 2) / n_act
    critic_ev = jnp.where(ret_var > 1.0e-6, 1.0 - mse_raw / jnp.maximum(ret_var, 1.0e-6), 0.0)
    critic_bias = jnp.sum(jnp.where(active_b, err_raw, 0.0)) / n_act

    # PrivQCritic ValueHead enforces rank4_weight floor of 1.0 (v72_rl_trainer.cu:3379)!
    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    if cfg.uses_critic_perm24 and (out.perm24_logits is not None):
        l_v_rk4 = critic_perm24_ce_loss(out.rank4_logits, out.perm24_logits, rank4_soft_tgt)
    elif cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
        l_v_rk4 = critic_assign4x4_ce_loss(out.assign4x4_logits, rank4_soft_tgt)
    else:
        l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, rank4_soft_tgt)
    if float(rl_cfg.hlgauss_weight) > 0.0:
        assert out.hlgauss_logits is not None
        l_v_hlg = hlgauss_ce_loss(out.hlgauss_logits, hlgauss_tgt, hlgauss_mask)
    else:
        l_v_hlg = jnp.float32(0.0)

    total_loss = (
        (crit_rk4_w * l_v_rk4 + rl_cfg.hlgauss_weight * l_v_hlg)
        if pure_vhead
        else (
            rl_cfg.q_rk4_weight * l_q_ce
            + rl_cfg.q_mse_weight * l_q_mse
            + crit_rk4_w * l_v_rk4
            + rl_cfg.hlgauss_weight * l_v_hlg
        )
    )
    aux = {
        "loss_critic": total_loss,
        "q_act_rk4_ce": l_q_ce,
        "q_mse": l_q_mse,
        "v_rk4_ce": l_v_rk4,
        "v_hlg_ce": l_v_hlg,
        "critic_ev": critic_ev,
        "critic_bias": critic_bias,
    }
    dcv_w = float(getattr(rl_cfg, "draw_cv37_weight", 0.0))
    if (dcv_w > 0.0) and (draw_cv37_batch is not None):
        obs_d, u37_d, seat_d, val_d, tgt_dv4_d = draw_cv37_batch
        sc_mid_d = extract_chosen_sc_mid_act(
            privq_params, cfg, lax.stop_gradient(out.encoded), chosen_desc, chosen_cand_feat_bf16
        )
        d_hat_d = draw_cv37_forward(privq_params, out.encoded, sc_mid_d)
        l_dcv = draw_cv37_centered_mse_loss(d_hat_d, obs_d, u37_d, seat_d, val_d, tgt_dv4_d)
        total_loss = total_loss + jnp.float32(dcv_w) * l_dcv
        aux["loss_draw_cv37"] = l_dcv
        aux["loss_critic"] = total_loss
    if (
        rl_cfg.q_rk4_weight > 0.0
        and cfg.is_priv_qcritic
        and cfg.enable_dist_q_rank4
        and cfg.enable_qboost_4seat
        and ("scorer.w_q_rank4_opp" in privq_params)
    ):
        l_q_opp_ce = _chosen_q_rank4_opp_ce_loss(
            privq_params,
            out.encoded,
            chosen_desc,
            rank4_soft_tgt[:, 1:4, :],
            active_b,
            n_act,
            chosen_cand_feat_bf16=chosen_cand_feat_bf16,
        )
        total_loss = total_loss + rl_cfg.q_rk4_weight * l_q_opp_ce
        aux["loss_critic"] = total_loss
        aux["q_opp_rk4_ce"] = l_q_opp_ce

    if rl_cfg.regret_head and (out.regret_logits is not None):
        assert out.rank4_logits is not None
        u4_b4 = u4_f if u4_f.ndim >= 2 else u4_f[None, :]
        v_state_hero = lax.stop_gradient(
            jnp.sum(
                jax.nn.softmax(out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1) * u4_b4,
                axis=-1,
            )
        )
        reg_tgt = lax.stop_gradient(ret_sg - v_state_hero)
        reg_delta = max(float(rl_cfg.regret_huber_delta), 1.0e-3)
        l_reg_huber = (
            jnp.sum(jnp.where(active_b, _huber_loss(out.regret_logits - reg_tgt, reg_delta), 0.0))
            / n_act
        )
        mean_d = jnp.sum(jnp.where(active_b, out.regret_logits, 0.0)) / n_act
        l_reg_gauge = 0.5 * mean_d * mean_d
        l_reg_total = (
            float(rl_cfg.regret_weight) * l_reg_huber
            + float(rl_cfg.regret_gauge_weight) * l_reg_gauge
        )
        total_loss = total_loss + l_reg_total
        aux["loss_critic"] = total_loss
        aux["regret_loss"] = l_reg_total

    tql_beta = float(getattr(rl_cfg, "privq_tql_attn_ent_beta", 0.0))
    if (tql_beta > 0.0) and (tql_sub_batch is not None):
        tok_sub, priv_sub, ev_sub, el_sub = tql_sub_batch[:4]
        ext_sub = tql_sub_batch[4] if len(tql_sub_batch) > 4 else None
        mean_ent_by_layer, min_head_ent_by_layer = privq_tql_attn_entropy_probe(
            privq_params, cfg, tok_sub, priv_sub, ev_sub, el_sub, tokens_ext_bf16=ext_sub
        )
        tql_target = float(getattr(rl_cfg, "privq_tql_attn_ent_target", 0.45))
        l_tql, tql_aux = privq_tql_attn_entropy_loss(
            mean_ent_by_layer, target=tql_target, start_layer=2
        )
        total_loss = total_loss + jnp.float32(tql_beta) * l_tql
        aux["loss_critic"] = total_loss
        aux.update(tql_aux)
        aux["privq_attn_ent_min"] = jnp.min(min_head_ent_by_layer.astype(jnp.float32))

    return total_loss, aux


def privq_tv_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array
    | None = None,  # [B, 39, 128] bf16 OR [B, 39, 112] when tokens_priv_extra_bf16 is given
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    chosen_desc_i8: jax.Array,  # [B, 16] i8
    chosen_cand_feat_bf16: jax.Array | None = None,  # optional [B, 16] bf16/u16 (v7.3)
    term_returns: jax.Array,  # [B] f32 (exact terminal u4[rank_rel0])
    term_rank4_onehot: jax.Array,  # [B, 4, 4] f32 (exact terminal 1-hot per relative seat)
    u4: jax.Array,  # [4] f32 (or [B, 4] f32)
    u4_act_b4: jax.Array | None = None,  # optional [B, 4] f32 per-sample acting-seat payoff vector
    u4_rel4_b44: jax.Array
    | None = None,  # optional [B, 4_rel, 4_rank] f32 per-sample 4-seat payoff table
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-D.1 + E Delayed Terminal-Verified Critic loss (zero-bootstrap ground truth)."""
    u4_eff = (
        u4_act_b4.astype(jnp.float32)
        if u4_act_b4 is not None
        else (
            u4_rel4_b44[:, 0, :].astype(jnp.float32)
            if u4_rel4_b44 is not None
            else u4.astype(jnp.float32)
        )
    )
    pure_vhead = (rl_cfg.q_rk4_weight <= 0.0) and (rl_cfg.q_mse_weight <= 0.0)
    fwd_extra: dict[str, Any] = {}
    if u4_rel4_b44 is not None and _fn_accepts_kwarg(forward_model, "u4_rel4_b44"):
        fwd_extra["u4_rel4_b44"] = u4_rel4_b44
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_packed=tokens_packed,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=None if pure_vhead else chosen_desc_i8,
        chosen_cand_feat_bf16=None if pure_vhead else chosen_cand_feat_bf16,
        u4=u4_eff,
        skip_belief_heads=True,
        emit_regret_head=False,
        fix_qmse_jacobian=rl_cfg.fix_qmse_jacobian,
        kernel_ops=kernel_ops,
        **fwd_extra,
    )
    assert out.rank4_logits is not None
    y_hero = term_rank4_onehot[:, 0, :]  # [B, 4]
    u4_f = u4_eff
    u4_min = jnp.min(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.min(u4_f)
    u4_max = jnp.max(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.max(u4_f)
    ret_raw_tv = lax.stop_gradient(term_returns.astype(jnp.float32))
    t_ret = jnp.clip(ret_raw_tv, u4_min, u4_max) if rl_cfg.fix_qmse_jacobian else ret_raw_tv
    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    if cfg.uses_critic_perm24 and (out.perm24_logits is not None):
        l_v_rk4 = critic_perm24_ce_loss(out.rank4_logits, out.perm24_logits, term_rank4_onehot)
    elif cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
        l_v_rk4 = critic_assign4x4_ce_loss(out.assign4x4_logits, term_rank4_onehot)
    else:
        l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, term_rank4_onehot)
    if pure_vhead:
        v0_logits = out.rank4_logits[:, 0, :].astype(jnp.float32)
        log_pv0 = jax.nn.log_softmax(v0_logits, axis=-1)
        l_q_ce = -jnp.mean(jnp.sum(y_hero * log_pv0, axis=-1))
        pred_hero = jnp.sum(jax.nn.softmax(v0_logits, axis=-1) * u4_f, axis=-1)
        err = pred_hero - t_ret
        q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
        l_q_mse = (
            jnp.mean(_huber_loss(err, q_huber_d)) if q_huber_d > 0.0 else 0.5 * jnp.mean(err * err)
        )
        total_loss = crit_rk4_w * l_v_rk4
    else:
        assert out.action_logits is not None and out.q_rank4_logits is not None
        log_pq = jax.nn.log_softmax(out.q_rank4_logits, axis=-1)
        l_q_ce = -jnp.mean(jnp.sum(y_hero * log_pq, axis=-1))
        pred_hero = out.action_logits
        err = pred_hero - t_ret
        q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
        if q_huber_d > 0.0:
            l_q_mse = jnp.mean(_huber_loss(err, q_huber_d))
        else:
            l_q_mse = 0.5 * jnp.mean(err * err)
        total_loss = (
            rl_cfg.q_rk4_weight * l_q_ce + rl_cfg.q_mse_weight * l_q_mse + crit_rk4_w * l_v_rk4
        )
        if (
            rl_cfg.q_rk4_weight > 0.0
            and cfg.is_priv_qcritic
            and cfg.enable_dist_q_rank4
            and cfg.enable_qboost_4seat
            and ("scorer.w_q_rank4_opp" in privq_params)
        ):
            B_tv = chosen_desc_i8.shape[0]
            all_act = jnp.ones((B_tv,), dtype=jnp.bool_)
            l_q_opp_ce = _chosen_q_rank4_opp_ce_loss(
                privq_params,
                out.encoded,
                chosen_desc_i8,
                term_rank4_onehot[:, 1:4, :],
                all_act,
                jnp.float32(max(B_tv, 1)),
                chosen_cand_feat_bf16=chosen_cand_feat_bf16,
            )
            total_loss = total_loss + rl_cfg.q_rk4_weight * l_q_opp_ce
    err_raw = pred_hero - ret_raw_tv
    ret_var_tv = jnp.var(ret_raw_tv)
    tv_ev = jnp.where(
        ret_var_tv > 1.0e-6,
        1.0 - jnp.mean(err_raw * err_raw) / jnp.maximum(ret_var_tv, 1.0e-6),
        0.0,
    )
    tv_bias = jnp.mean(err_raw)
    aux = {
        "tv_q_mse": l_q_mse,
        "tv_q_rk4_ce": l_q_ce,
        "tv_v_rk4_ce": l_v_rk4,
        "tv_critic_ev": tv_ev,
        "tv_critic_bias": tv_bias,
    }
    return total_loss, aux


def privq_fork_pair_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array,  # [P, 39, 128] bf16 OR [P, 39, 112/128] when tokens_priv_extra_bf16 is given
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [P, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [P, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [P, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [P] i32
    desc_ch_i8: jax.Array,  # [P, 16] i8 (action 0)
    desc_alt_i8: jax.Array,  # [P, 16] i8 (action 1)
    cand_feat_ch_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    cand_feat_alt_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    dg_target: jax.Array,  # [P] f32 (G_alt - G_ch from paired CRN continuation)
    valid_pair: jax.Array,  # [P] bool (lc >= 2 & alt != ch)
    unif_mask: jax.Array,  # [P] bool (unbiased calibration subset)
    u4: jax.Array,  # [4] f32
    use_tiled_enc_sb: bool = False,
    target_dp: jax.Array | None = None,  # optional [P, 4] f32 (Bet #1 4D p_alt - p_ch)
    pair_weights: jax.Array | None = None,  # optional [P] f32 (Bet #2 IPW weights)
    desc_alt2: jax.Array | None = None,  # optional [P, 16] i8 (Triangle K=3 action 2)
    cand_feat_alt2_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    target_dp_02: jax.Array | None = None,  # optional [P, 4] f32 (p_alt2 - p_ch)
    target_dp_12: jax.Array | None = None,  # optional [P, 4] f32 (p_alt2 - p_alt)
    dg_target_02: jax.Array | None = None,  # optional [P] f32 (G_alt2 - G_ch)
    dg_target_12: jax.Array | None = None,  # optional [P] f32 (G_alt2 - G_alt)
    valid_alt2: jax.Array | None = None,  # optional [P] f32/bool (lc >= 3 & distinct alt2)
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-B + E + Wave-9 Bet #1 4D Δp / Triangle K=3 / Bet #2 IPW CRN fork differential loss."""
    ops = kernel_ops or {}
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    stem_pack_3g = ops.get("stem_pack_3g")
    raw_chosen_fn: Any = ops.get("edit_scorer_chosen") or edit_scorer_chosen_forward
    needs_v73_stem = (tokens_ext_bf16 is not None) and ("stem.w_ext" in privq_params)
    has_v73_scorer = (
        ("scorer.w_hero_seat" in privq_params)
        or ("scorer.chi_geom_emb" in privq_params)
        or ("scorer.w_cand_feat" in privq_params)
        or (cand_feat_ch_bf16 is not None)
        or (cand_feat_alt_bf16 is not None)
    )
    chosen_supports_v73 = _fn_accepts_kwarg(raw_chosen_fn, "chosen_cand_feat_bf16")
    chosen_fn: Any = (
        raw_chosen_fn
        if ((not has_v73_scorer) or chosen_supports_v73)
        else edit_scorer_chosen_forward
    )
    use_boardmix_fk = bool(cfg.enable_boardmix and ("stem.bm_in" in privq_params))
    can_tiled_sb = (
        bool(use_tiled_enc_sb)
        and (not use_boardmix_fk)
        and (stem_pack_3g is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"))
        and (backbone_vert is not None)
        and hasattr(backbone_vert, "prestacked_sb")
        and _fn_accepts_kwarg(chosen_fn, "enc_sb")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    accepts_fix_jac = _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
    accepts_ch_cf = _fn_accepts_kwarg(chosen_fn, "chosen_cand_feat_bf16")

    if can_tiled_sb:
        use_interpret = bool(ops.get("_interpret", False))
        tok_pub = (
            lax.bitcast_convert_type(tokens_priv_bf16, jnp.bfloat16)
            if tokens_priv_bf16.dtype == jnp.uint16
            else tokens_priv_bf16
        )
        if cfg.enable_s3_equiv:
            tok_pub = sanitize_tok_pub_s3(tok_pub)
        tok_priv = (
            lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
            if (tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16)
            else tokens_priv_extra_bf16
        )
        tok_ext = (
            lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
            if (tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16)
            else tokens_ext_bf16
        )
        eg_40 = None
        if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
            want_res = bool(cfg.retro_event_residual)
            want_retro = bool(cfg.retro_event_pool) and (not want_res)
            eg_args: tuple[Any, ...] = (
                events_u32,
                event_lens,
                privq_params["event_gru.emb_table"],
                privq_params["event_gru.dw1_w"],
                privq_params["event_gru.dw1_b"],
                privq_params["event_gru.dw2_w"],
                privq_params["event_gru.dw2_b"],
                privq_params["event_gru.gru_wx"],
                privq_params["event_gru.gru_wh"],
                privq_params["event_gru.gru_bx"],
                privq_params["event_gru.gru_bh"],
                privq_params["event_gru.w_out_proj"],
            )
            if want_res:
                eg_args = (
                    *eg_args,
                    privq_params["event_gru.retro_alpha"],
                    privq_params["event_gru.w_censor"],
                )
            from .model import _select_event_gru_fused_40_op

            eg_op_40 = _select_event_gru_fused_40_op(
                ops, want_retro=want_retro, want_retro_residual=want_res
            )
            if eg_op_40 is not None:
                eg_40 = eg_op_40(*eg_args)
            else:
                from .kernels.event_gru_vmem import event_gru_fused_vmem

                eg_40 = event_gru_fused_vmem(
                    privq_params,
                    events_u32,
                    event_lens,
                    fp32_matmul=False,
                    interpret=use_interpret,
                    return_padded_40=True,
                    retro_event_pool=want_retro,
                    retro_residual=want_res,
                )
        stem_kw: dict[str, Any] = {"tokens_priv_extra_bf16": tok_priv}
        if tok_ext is not None and _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"):
            stem_kw["tokens_ext_bf16"] = tok_ext
        if _fn_accepts_kwarg(stem_pack_3g, "interpret") and (
            "interpret" not in getattr(stem_pack_3g, "keywords", {})
        ):
            stem_kw["interpret"] = use_interpret
        r0_sb, _, orig_B = stem_pack_3g(
            privq_params,
            cfg,
            tok_pub,
            eg_40,
            **stem_kw,
        )
        sw_b = privq_params.get("_stacked_backbone_w") if isinstance(privq_params, dict) else None
        if sw_b is None:
            sw_b = (
                backbone_vert.stack_weights(privq_params, cfg=cfg)
                if _fn_accepts_kwarg(backbone_vert.stack_weights, "cfg")
                else backbone_vert.stack_weights(privq_params)
            )
        enc_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb)

        def _score_one(desc_arr: jax.Array, cf_arr: jax.Array | None = None):
            kw_s: dict[str, Any] = {
                "u4": u4,
                "enc_sb": enc_sb,
                "orig_B": orig_B,
                "emit_regret_head": rl_cfg.regret_head,
            }
            if accepts_fix_jac:
                kw_s["fix_qmse_jacobian"] = rl_cfg.fix_qmse_jacobian
            if accepts_ch_cf and cf_arr is not None:
                kw_s["chosen_cand_feat_bf16"] = cf_arr
            return chosen_fn(privq_params, cfg, None, desc_arr, **kw_s)
    else:
        enc = backbone_forward(
            privq_params,
            cfg,
            tokens_priv_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            kernel_ops=kernel_ops,
        )

        def _score_one(desc_arr: jax.Array, cf_arr: jax.Array | None = None):
            kw_s: dict[str, Any] = {"u4": u4, "emit_regret_head": rl_cfg.regret_head}
            if accepts_fix_jac:
                kw_s["fix_qmse_jacobian"] = rl_cfg.fix_qmse_jacobian
            if accepts_ch_cf and cf_arr is not None:
                kw_s["chosen_cand_feat_bf16"] = cf_arr
            return chosen_fn(privq_params, cfg, enc, desc_arr, **kw_s)

    q_ch, q_rk4_0, reg_ch = _score_one(desc_ch_i8, cand_feat_ch_bf16)
    q_alt, q_rk4_1, reg_alt = _score_one(desc_alt_i8, cand_feat_alt_bf16)

    u4_f = u4.astype(jnp.float32)
    u4_b4 = u4_f if u4_f.ndim >= 2 else u4_f[None, :]
    use_dp = bool(
        rl_cfg.fork_delta_p
        and (target_dp is not None)
        and (q_rk4_0 is not None)
        and (q_rk4_1 is not None)
    )
    eta_st = 0.25 if rl_cfg.fix_qmse_jacobian else 0.0
    targ_d = lax.stop_gradient(dg_target.astype(jnp.float32))

    p_0: jax.Array | None = None
    p_1: jax.Array | None = None
    targ_dp01: jax.Array | None = None
    if use_dp:
        assert q_rk4_0 is not None and q_rk4_1 is not None and target_dp is not None
        p_0 = softmax_rank4_st(q_rk4_0, eta=eta_st)
        p_1 = softmax_rank4_st(q_rk4_1, eta=eta_st)
        pred_dp01 = p_1 - p_0
        pred_d = jnp.sum(pred_dp01 * u4_b4, axis=-1)
        targ_dp01 = lax.stop_gradient(target_dp.astype(jnp.float32))
        loss_p01 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
            _huber_loss(pred_dp01 - targ_dp01, 0.5), axis=-1
        ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_d - targ_d, 2.0)
    else:
        pred_d = q_alt - q_ch
        pred_dp01 = (
            (
                jax.nn.softmax(q_rk4_1.astype(jnp.float32), axis=-1)
                - jax.nn.softmax(q_rk4_0.astype(jnp.float32), axis=-1)
            )
            if (target_dp is not None and q_rk4_0 is not None and q_rk4_1 is not None)
            else None
        )
        loss_p01 = _huber_loss(pred_d - targ_d, 2.0)

    vp = valid_pair.astype(jnp.float32)
    pw = (
        jnp.maximum(lax.stop_gradient(pair_weights.astype(jnp.float32)), 0.0)
        if pair_weights is not None
        else None
    )
    w01 = (vp * pw) if pw is not None else vp

    use_tri = bool(
        (desc_alt2 is not None) and ((target_dp_02 is not None) or (dg_target_02 is not None))
    )
    if use_tri:
        assert desc_alt2 is not None
        q_alt2, q_rk4_2, _ = _score_one(desc_alt2, cand_feat_alt2_bf16)
        v2 = jnp.maximum(valid_alt2.astype(jnp.float32), 0.0) if valid_alt2 is not None else vp
        v02 = vp * v2
        w02 = (v02 * pw) if pw is not None else v02
        w12 = w02

        if use_dp and (q_rk4_2 is not None) and (target_dp_02 is not None):
            assert p_0 is not None and p_1 is not None and targ_dp01 is not None
            p_2 = softmax_rank4_st(q_rk4_2, eta=eta_st)
            pred_dp02 = p_2 - p_0
            pred_dp12 = p_2 - p_1
            pred_du02 = jnp.sum(pred_dp02 * u4_b4, axis=-1)
            pred_du12 = jnp.sum(pred_dp12 * u4_b4, axis=-1)

            targ_dp02 = lax.stop_gradient(target_dp_02.astype(jnp.float32))
            targ_dp12 = (
                lax.stop_gradient(target_dp_12.astype(jnp.float32))
                if target_dp_12 is not None
                else (targ_dp02 - targ_dp01)
            )
            targ_dg02 = (
                lax.stop_gradient(dg_target_02.astype(jnp.float32))
                if dg_target_02 is not None
                else jnp.sum(targ_dp02 * u4_b4, axis=-1)
            )
            targ_dg12 = (
                lax.stop_gradient(dg_target_12.astype(jnp.float32))
                if dg_target_12 is not None
                else jnp.sum(targ_dp12 * u4_b4, axis=-1)
            )
            loss_p02 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
                _huber_loss(pred_dp02 - targ_dp02, 0.5), axis=-1
            ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_du02 - targ_dg02, 2.0)
            loss_p12 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
                _huber_loss(pred_dp12 - targ_dp12, 0.5), axis=-1
            ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_du12 - targ_dg12, 2.0)
        else:
            pred_du02 = q_alt2 - q_ch
            pred_du12 = q_alt2 - q_alt
            targ_dg02 = (
                lax.stop_gradient(dg_target_02.astype(jnp.float32))
                if dg_target_02 is not None
                else jnp.sum(lax.stop_gradient(target_dp_02.astype(jnp.float32)) * u4_b4, axis=-1)
            )
            if dg_target_12 is not None:
                targ_dg12 = lax.stop_gradient(dg_target_12.astype(jnp.float32))
            elif target_dp_12 is not None:
                targ_dg12 = jnp.sum(
                    lax.stop_gradient(target_dp_12.astype(jnp.float32)) * u4_b4, axis=-1
                )
            else:
                targ_dg12 = targ_dg02 - targ_d
            loss_p02 = _huber_loss(pred_du02 - targ_dg02, 2.0)
            loss_p12 = _huber_loss(pred_du12 - targ_dg12, 2.0)

        num_fk = jnp.sum(loss_p01 * w01) + jnp.sum(loss_p02 * w02) + jnp.sum(loss_p12 * w12)
        den_fk = jnp.sum(w01) + jnp.sum(w02) + jnp.sum(w12)
    else:
        num_fk = jnp.sum(loss_p01 * w01)
        den_fk = jnp.sum(w01)

    if pw is not None:
        loss_fork = jnp.where(den_fk > 1.0e-12, num_fk / jnp.maximum(den_fk, 1.0e-12), 0.0)
    else:
        loss_fork = num_fk / jnp.maximum(den_fk, 1.0)
    if rl_cfg.regret_head and (reg_ch is not None) and (reg_alt is not None):
        reg_delta = max(float(rl_cfg.regret_huber_delta), 1.0e-3)
        reg_pair = _huber_loss((reg_alt - reg_ch) - targ_d, reg_delta)
        den_r = jnp.sum(w01)
        l_reg_pair = (
            jnp.where(den_r > 1.0e-12, jnp.sum(reg_pair * w01) / jnp.maximum(den_r, 1.0e-12), 0.0)
            if pw is not None
            else jnp.sum(reg_pair * w01) / jnp.maximum(den_r, 1.0)
        )
        loss_fork = loss_fork + float(rl_cfg.regret_weight) * l_reg_pair

    # Unbiased calibration telemetry: IPW-weighted when pair_weights provided, else uniform subset
    um = (valid_pair & unif_mask).astype(jnp.float32)
    sm = (valid_pair & (~unif_mask)).astype(jnp.float32)
    nz_mask = (jnp.abs(targ_d) > 1.0e-4).astype(jnp.float32)
    sign_ok = ((pred_d * targ_d) > 0.0).astype(jnp.float32)
    if pw is not None:
        cal_w = w01
        nz_targ = (cal_w > 0.0).astype(jnp.float32) * nz_mask
        nz_cal = cal_w * nz_mask
        nz_cal_den = jnp.sum(nz_cal)
        sign_acc = jnp.where(
            nz_cal_den > 1.0e-12, jnp.sum(sign_ok * nz_cal) / jnp.maximum(nz_cal_den, 1.0e-12), 0.0
        )
        nz_strat = sm * pw * nz_mask
        nz_strat_den = jnp.sum(nz_strat)
        strat_sign_acc = jnp.where(
            nz_strat_den > 1.0e-12,
            jnp.sum(sign_ok * nz_strat) / jnp.maximum(nz_strat_den, 1.0e-12),
            0.0,
        )
        num_sl = jnp.sum(pred_d * targ_d * cal_w)
        den_sl = jnp.sum(pred_d * pred_d * cal_w)
        slope = jnp.where(den_sl > 1.0e-12, num_sl / jnp.maximum(den_sl, 1.0e-12), 0.0)
    else:
        cal_w = um
        nz_targ = um * nz_mask
        nz_strat = sm * nz_mask
        sign_acc = jnp.sum(sign_ok * nz_targ) / jnp.maximum(jnp.sum(nz_targ), 1.0)
        strat_sign_acc = jnp.sum(sign_ok * nz_strat) / jnp.maximum(jnp.sum(nz_strat), 1.0)
        num_sl = jnp.sum(pred_d * targ_d * um)
        den_sl = jnp.sum(pred_d * pred_d * um)
        slope = jnp.where(den_sl > 1.0e-6, num_sl / jnp.maximum(den_sl, 1.0e-12), 0.0)

    if (target_dp is not None) and (pred_dp01 is not None):
        dp_l1_per = jnp.sum(
            jnp.abs(pred_dp01 - lax.stop_gradient(target_dp.astype(jnp.float32))), axis=-1
        )
        cal_den = jnp.sum(cal_w)
        fork_dp_l1 = jnp.where(
            cal_den > 1.0e-12, jnp.sum(dp_l1_per * cal_w) / jnp.maximum(cal_den, 1.0e-12), 0.0
        )
    else:
        fork_dp_l1 = jnp.float32(0.0)

    aux = {
        "fork_loss": loss_fork,
        "fork_sign_acc": sign_acc,
        "strat_fork_sign_acc": strat_sign_acc,
        "fork_gap_slope": slope,
        "fork_dp_l1": fork_dp_l1,
        "fork_valid_n": jnp.sum(vp),
        "fork_unif_valid": jnp.sum(um),
        "fork_unif_nz": jnp.sum(nz_targ),
        "fork_strat_valid": jnp.sum(sm),
    }
    return loss_fork, aux
