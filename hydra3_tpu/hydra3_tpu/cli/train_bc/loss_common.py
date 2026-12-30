"""Shared masking, target decoding, and denominator helpers for BC losses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.cli.train_bc.types import (
    K_MAX,
    BcBatch,
    BcGlobalDenoms,
    BcPrivqDeviceBatch,
    BcTrainConfig,
)
from hydra3_tpu.rl_loss import unpack_b2_bits


def _as_bf16_u16(arr: jax.Array) -> jax.Array:
    if arr.dtype == jnp.uint16:
        return lax.bitcast_convert_type(arr, jnp.bfloat16)
    return arr.astype(jnp.bfloat16)


def _as_bf16_opt(arr: jax.Array | None) -> jax.Array | None:
    if arr is None:
        return None
    return _as_bf16_u16(arr)


def _huber_loss(diff: jax.Array, delta: float) -> jax.Array:
    abs_d = jnp.abs(diff)
    d = jnp.float32(delta)
    return jnp.where(abs_d <= d, jnp.float32(0.5) * diff * diff, d * (abs_d - jnp.float32(0.5) * d))


def _bce_elem_with_logits(x: jax.Array, y: jax.Array, pos_weight: float = 1.0) -> jax.Array:
    xf = x.astype(jnp.float32)
    yf = y.astype(jnp.float32)
    pw = float(pos_weight)
    log1p_exp = jnp.log1p(jnp.exp(-jnp.abs(xf)))
    if abs(pw - 1.0) <= 1.0e-7:
        return jnp.maximum(xf, jnp.float32(0.0)) - xf * yf + log1p_exp
    neg_log_p = jnp.maximum(-xf, jnp.float32(0.0)) + log1p_exp
    neg_log_1mp = jnp.maximum(xf, jnp.float32(0.0)) + log1p_exp
    return (jnp.float32(pw) * yf) * neg_log_p + (jnp.float32(1.0) - yf) * neg_log_1mp


def _decode_b1_target_4x37(b1_raw: jax.Array) -> jax.Array:
    """Normalize B1 target counts to float32 `[..., 4, 37]` (accepts `[..., 4, 37]` or `[..., 3, 34]`)."""
    shape_tail = tuple(int(d) for d in b1_raw.shape[-2:])
    if shape_tail == (4, 37):
        return b1_raw.astype(jnp.float32)
    if shape_tail == (3, 34):
        pad_cfg = [(0, 0)] * (b1_raw.ndim - 2) + [(0, 1), (0, 3)]
        return jnp.pad(b1_raw.astype(jnp.float32), pad_cfg)
    raise ValueError(f"Expected b1_target_u8 trailing shape (4, 37) or (3, 34), got {b1_raw.shape}")


def _decode_b2_target_3x34(b2_raw: jax.Array) -> jax.Array:
    """Normalize B2 wait/danger targets to float32 `[..., 3, 34]`."""
    if b2_raw.ndim >= 3 and int(b2_raw.shape[-2]) == 3 and int(b2_raw.shape[-1]) == 34:
        return (b2_raw != 0).astype(jnp.float32)
    return unpack_b2_bits(b2_raw)


def _row_masks_from_batch(
    cand_mask_u8: jax.Array,
    chosen_idx_i32: jax.Array,
    actor_weight_f32: jax.Array,
    forced_u8: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute exact legal, policy-active, and actor-aux-active row masks for leading shape `[...]`."""
    valid_bk = cand_mask_u8 != 0  # [..., 32]
    lc = jnp.sum(valid_bk.astype(jnp.int32), axis=-1)  # [...]
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
    any_valid = jnp.any(valid_bk, axis=-1)
    lc_for_fwd = jnp.where(
        any_valid,
        jnp.max(jnp.where(valid_bk, slot_k + jnp.int32(1), jnp.int32(0)), axis=-1),
        jnp.int32(0),
    )
    ch_i32 = chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    ch_is_legal = jnp.any(valid_bk & (slot_k == ch_safe[..., None]), axis=-1)
    not_forced = (
        (forced_u8 == 0) if forced_u8 is not None else jnp.ones(ch_i32.shape, dtype=jnp.bool_)
    )
    raw_w = jnp.maximum(actor_weight_f32.astype(jnp.float32), jnp.float32(0.0))
    aux_valid = (raw_w > 0.0) & ch_in_bounds & ch_is_legal
    active_pol = aux_valid & (lc > 1) & not_forced
    w_pol = jnp.where(active_pol, raw_w, jnp.float32(0.0))
    return valid_bk, lc, lc_for_fwd, ch_safe, aux_valid, active_pol, w_pol


def compute_privq_denoms(mb: BcPrivqDeviceBatch | BcBatch) -> BcGlobalDenoms:
    """Compute exact active critic denominators for a compacted or inline PrivQ batch."""
    zero = jnp.float32(0.0)
    if mb.critic_mask_f32 is None:
        return BcGlobalDenoms(zero, zero, zero, zero, zero, zero, zero, zero, zero)
    crit_w = jnp.maximum(mb.critic_mask_f32.astype(jnp.float32), zero)
    crit_valid = crit_w > 0.0
    if mb.final_rank4_u8 is not None:
        rk4_i32 = mb.final_rank4_u8.astype(jnp.int32)
        rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
        hero_rk_ok = rk4_in_range[..., 0]
    else:
        rk4_in_range = jnp.zeros((*mb.chosen_idx_i32.shape, 4), dtype=jnp.bool_)
        hero_rk_ok = jnp.zeros(mb.chosen_idx_i32.shape, dtype=jnp.bool_)
    ch_i32 = mb.chosen_idx_i32.astype(jnp.int32)
    ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
    ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
    ch_is_legal = jnp.any((mb.cand_mask_u8 != 0) & (slot_k == ch_safe[..., None]), axis=-1)
    q_valid = crit_valid & ch_in_bounds & ch_is_legal & hero_rk_ok
    q_w = jnp.sum(jnp.where(q_valid, crit_w, zero))
    v_seat_valid = crit_valid[..., None] & rk4_in_range
    v_seat_w = jnp.sum(jnp.where(v_seat_valid, crit_w[..., None], zero))
    hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, zero))
    return BcGlobalDenoms(
        pol_w=zero,
        aux_n=zero,
        b1_n=zero,
        ct_n=zero,
        actor_v_seat_n=zero,
        actor_hlg_w=zero,
        q_w=q_w,
        v_seat_w=v_seat_w,
        hlg_w=hlg_w,
    )


def compute_global_denoms(batch: BcBatch, bc_cfg: BcTrainConfig) -> BcGlobalDenoms:
    """Compute exact global active weights/counts across all rows of `batch` (before `lax.scan`)."""
    _, _, _, _, aux_valid, _, w_pol = _row_masks_from_batch(
        batch.cand_mask_u8,
        batch.chosen_idx_i32,
        batch.actor_weight_f32,
        batch.forced_u8,
    )
    pol_w = jnp.sum(w_pol)
    aux_n = jnp.sum(aux_valid.astype(jnp.float32))

    if bc_cfg.need_b1 and batch.b1_target_u8 is not None:
        b1_tgt = _decode_b1_target_4x37(batch.b1_target_u8)
        b1_has_unseen = jnp.sum(b1_tgt, axis=(-2, -1)) > 0.0
        b1_n = jnp.sum((aux_valid & b1_has_unseen).astype(jnp.float32))
    else:
        b1_n = jnp.float32(0.0)

    if batch.critic_mask_f32 is not None:
        crit_w = jnp.maximum(batch.critic_mask_f32.astype(jnp.float32), jnp.float32(0.0))
        crit_valid = crit_w > 0.0
    else:
        crit_w = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.float32)
        crit_valid = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.bool_)

    ct_mask = aux_valid if bc_cfg.cand_target_all_rows else (aux_valid & crit_valid)
    ct_n = jnp.sum(ct_mask.astype(jnp.float32)) if bc_cfg.need_cand_target else jnp.float32(0.0)

    if batch.final_rank4_u8 is not None:
        rk4_i32 = batch.final_rank4_u8.astype(jnp.int32)
        rk4_in_range = (rk4_i32 >= 0) & (rk4_i32 < 4)
        hero_rk_ok = rk4_in_range[..., 0]
    else:
        rk4_in_range = jnp.zeros((*batch.chosen_idx_i32.shape, 4), dtype=jnp.bool_)
        hero_rk_ok = jnp.zeros(batch.chosen_idx_i32.shape, dtype=jnp.bool_)

    avh_mask = aux_valid if bc_cfg.actor_vh_all_rows else (aux_valid & crit_valid)
    if bc_cfg.actor_rank4_weight > 0.0:
        act_v_valid = avh_mask[..., None] & rk4_in_range
        actor_v_seat_n = jnp.sum(act_v_valid.astype(jnp.float32))
    else:
        actor_v_seat_n = jnp.float32(0.0)

    if bc_cfg.actor_hlgauss_weight > 0.0:
        if bc_cfg.actor_vh_all_rows:
            actor_hlg_w = jnp.sum(aux_valid.astype(jnp.float32))
        else:
            actor_hlg_w = jnp.sum(jnp.where(aux_valid & crit_valid, crit_w, jnp.float32(0.0)))
    else:
        actor_hlg_w = jnp.float32(0.0)

    if bc_cfg.train_privq:
        ch_i32 = batch.chosen_idx_i32.astype(jnp.int32)
        ch_in_bounds = (ch_i32 >= 0) & (ch_i32 < K_MAX)
        ch_safe = jnp.clip(ch_i32, 0, K_MAX - 1)
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)
        ch_is_legal = jnp.any((batch.cand_mask_u8 != 0) & (slot_k == ch_safe[..., None]), axis=-1)
        q_valid = crit_valid & ch_in_bounds & ch_is_legal & hero_rk_ok
        q_w = jnp.sum(jnp.where(q_valid, crit_w, jnp.float32(0.0)))
        v_seat_valid = crit_valid[..., None] & rk4_in_range
        v_seat_w = jnp.sum(jnp.where(v_seat_valid, crit_w[..., None], jnp.float32(0.0)))
        hlg_w = jnp.sum(jnp.where(crit_valid, crit_w, jnp.float32(0.0)))
    else:
        q_w = jnp.float32(0.0)
        v_seat_w = jnp.float32(0.0)
        hlg_w = jnp.float32(0.0)

    return BcGlobalDenoms(
        pol_w=pol_w,
        aux_n=aux_n,
        b1_n=b1_n,
        ct_n=ct_n,
        actor_v_seat_n=actor_v_seat_n,
        actor_hlg_w=actor_hlg_w,
        q_w=q_w,
        v_seat_w=v_seat_w,
        hlg_w=hlg_w,
    )
