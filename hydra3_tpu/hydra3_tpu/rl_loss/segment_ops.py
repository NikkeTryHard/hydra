"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import erf

from ..config import (
    HL_GAUSS_MAX,
    HL_GAUSS_MIN,
    HL_GAUSS_SIGMA,
    hlgauss_bin_edges,
)
from ..model import (
    assignment4x4_perm24_and_marginals,
)
from ..vgrp_h3grp2 import ranks4_to_perm_index
from .common import PERM24_LOSS_SCALE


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


def hlgauss_open_tail_10k_probs(targets: jax.Array) -> jax.Array:
    """Exact 21-bin open-tail HL-Gauss targets on centers -10000..+10000 (step 1000, sigma=1000).

    Uses 20 interior midpoint edges (-9500..+9500 by 1000) with open outer tails `(-inf, -9500]`
    and `[+9500, +inf)` (no hard target clamp), clips bin probs to `>= 1e-7`, and renormalizes
    to exact sum 1.0 (Report #12 §Q4.1).
    """
    edges = jnp.linspace(-9500.0, 9500.0, 20, dtype=jnp.float32)
    y = targets.astype(jnp.float32)[..., None]
    inv_s = jnp.float32((1.0 / math.sqrt(2.0)) / 1000.0)
    phi_int = jnp.float32(0.5) * (jnp.float32(1.0) + erf((edges - y) * inv_s))
    zeros = jnp.zeros(y.shape, dtype=jnp.float32)
    ones = jnp.ones(y.shape, dtype=jnp.float32)
    cdf = jnp.concatenate([zeros, phi_int, ones], axis=-1)
    probs = jnp.maximum(jnp.diff(cdf, axis=-1), jnp.float32(1.0e-7))
    return probs / jnp.sum(probs, axis=-1, keepdims=True)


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
