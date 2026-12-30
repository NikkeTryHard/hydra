"""Post-scorer FP32 candidate-direct bypass, valid-logit centering, and softcap helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ..config import V72ModelConfig

ParamsDict = dict[str, jax.Array]


def _extract_kind_from_desc_u32(desc_u32: jax.Array) -> jax.Array:
    """Extract signed action kind (byte 1) as `int32` from `[..., 4]` little-endian `uint32` descriptors."""
    d_u = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    if d_u.ndim == 3 and d_u.shape[1] == 32 and d_u.shape[2] == 4:
        b_sz = d_u.shape[0]
        d_k4b = jnp.swapaxes(d_u.reshape(b_sz, 128), 0, 1).reshape(32, 4, b_sz)
        d0_u = jnp.swapaxes(d_k4b[:, 0, :], 0, 1)
    else:
        d0_u = d_u[..., 0]
    kind_u = ((d0_u >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.int32)
    return (kind_u ^ jnp.int32(128)) - jnp.int32(128)


def _cand_direct_delta(
    params: ParamsDict,
    kind_i32: jax.Array,
    cand_feat_bf16: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    """FP32 per-kind direct candidate bypass delta `sum(w_cand_direct[kind] * cand_feat)`.

    Uses a dense `[..., 16] @ [16, 13]` projection (`lax.Precision.HIGH`, matching BF16
    `cand_feat_bf16` input with 2x fewer MXU passes than `HIGHEST` and `<= 1e-5` FP32 err)
    plus one-hot selection so TPU XLA avoids slow VPU `gather_fusion` / `scatter_custom_fusion`.
    """
    w_cd = params["scorer.w_cand_direct"].astype(jnp.float32)  # [13, 16]
    cf_f32 = (
        lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
        if cand_feat_bf16.dtype == jnp.uint16
        else cand_feat_bf16
    ).astype(jnp.float32)
    if valid_mask is not None:
        cf_f32 = jnp.where(valid_mask.astype(jnp.bool_)[..., None], cf_f32, jnp.float32(0.0))
    k_idx = jnp.clip(kind_i32.astype(jnp.int32), 0, 12)
    all_deltas = lax.dot_general(
        cf_f32,
        w_cd,
        (((cf_f32.ndim - 1,), (1,)), ((), ())),
        precision=lax.Precision.HIGH,
        preferred_element_type=jnp.float32,
    )
    oh = jax.nn.one_hot(k_idx, 13, dtype=jnp.float32)
    return jnp.sum(all_deltas * oh, axis=-1)


def _center_valid_logits_bk_fp32(raw_bk: jax.Array, valid_bk: jax.Array) -> jax.Array:
    """Zero-mean valid-candidate logit centering on dense `[..., K]` FP32 logits.

    Safe on `lc == 1` forced moves (returns `0.0` with zero grad) and `lc == 0` empty/padded
    games (clamped denominator `>= 1.0`, zero output and zero grad).
    """
    raw_f = raw_bk.astype(jnp.float32)
    valid_b = valid_bk.astype(jnp.bool_)
    vf = valid_b.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(vf, axis=-1, keepdims=True), jnp.float32(1.0))
    mean_v = jnp.sum(jnp.where(valid_b, raw_f, jnp.float32(0.0)), axis=-1, keepdims=True) / denom
    return jnp.where(valid_b, raw_f - mean_v, jnp.float32(0.0))


def _center_valid_logits_tc_fp32(
    raw_tc: jax.Array,
    cand_game_id: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Zero-mean valid-candidate logit centering on ragged `[TC]` matching dense `[B, K]` VJP.

    Routes invalid/padded candidates (`cand_game_id < 0` or `>= batch_size`) into sentinel slot
    `batch_size` with zero weight so forward values and VJP gradients exactly match
    `_center_valid_logits_bk_fp32` including `lc == 1` and `lc == 0` games.
    """
    b_int = int(batch_size)
    raw_f = raw_tc.astype(jnp.float32)
    gid = cand_game_id.astype(jnp.int32)
    valid = (gid >= jnp.int32(0)) & (gid < jnp.int32(b_int))
    seg_id = jnp.where(valid, gid, jnp.int32(b_int))
    raw_valid = jnp.where(valid, raw_f, jnp.float32(0.0))
    counts = jnp.zeros((b_int + 1,), dtype=jnp.float32).at[seg_id].add(valid.astype(jnp.float32))
    sums = jnp.zeros((b_int + 1,), dtype=jnp.float32).at[seg_id].add(raw_valid)
    denom = jnp.maximum(counts, jnp.float32(1.0))
    mean_c = (sums / denom)[seg_id]
    return jnp.where(valid, raw_f - mean_c, jnp.float32(0.0))


def _apply_cand_direct_post_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    action_logits: jax.Array,
    *,
    desc_bk: jax.Array | None,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array | None,
    cand_feat_bf16: jax.Array,
    batch_size: int,
    desc_u32: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
) -> jax.Array:
    """Add FP32 direct candidate bypass, optional valid-logit centering, and Actor softcap."""
    use_center = bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic))
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)

    if action_logits.ndim >= 2:
        B, K_MAX = int(action_logits.shape[-2]), int(action_logits.shape[-1])
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        if legal_mask is not None:
            valid_bk = legal_mask.astype(jnp.bool_)
        elif legal_counts is not None:
            valid_bk = slot_k < legal_counts.astype(jnp.int32)[:, None]
        else:
            valid_bk = jnp.ones((B, K_MAX), dtype=jnp.bool_)
        if desc_u32 is not None:
            kind_bk = _extract_kind_from_desc_u32(desc_u32)
        elif desc_bk is not None:
            kind_bk = desc_bk[:, :, 1].astype(jnp.int32)
        else:
            assert desc_i8 is not None and cand_offsets is not None
            TC = desc_i8.shape[0]
            flat_src = jnp.where(
                valid_bk,
                jnp.minimum(cand_offsets.astype(jnp.int32)[:, None] + slot_k, max(TC - 1, 0)),
                0,
            )
            kind_bk = desc_i8[flat_src, 1].astype(jnp.int32)
        if cand_feat_bf16.ndim == 3:
            cf_bk = cand_feat_bf16
        else:
            assert cand_offsets is not None
            flat_cf = jnp.where(
                valid_bk,
                jnp.minimum(
                    cand_offsets.astype(jnp.int32)[:, None] + slot_k,
                    max(cand_feat_bf16.shape[0] - 1, 0),
                ),
                0,
            )
            cf_bk = cand_feat_bf16[flat_cf]
        delta_bk = _cand_direct_delta(params, kind_bk, cf_bk, valid_bk)
        logits_bk = action_logits.astype(jnp.float32) + delta_bk
        if use_center:
            logits_bk = _center_valid_logits_bk_fp32(logits_bk, valid_bk)
        if cap > 0.0:
            logits_bk = cap * jnp.tanh(logits_bk / cap)
        return jnp.where(valid_bk, logits_bk, jnp.float32(0.0))

    assert desc_i8 is not None
    TC = int(action_logits.shape[0])
    eff_gid = cand_game_id
    if eff_gid is None and cand_offsets is not None and legal_counts is not None:
        k_max = int(cand_feat_bf16.shape[1]) if cand_feat_bf16.ndim == 3 else 32
        slot_k = jnp.arange(k_max, dtype=jnp.int32)[None, :]
        valid_bk_g = slot_k < legal_counts.astype(jnp.int32)[:, None]
        flat_dst_g = jnp.where(
            valid_bk_g,
            jnp.minimum(cand_offsets.astype(jnp.int32)[:, None] + slot_k, jnp.int32(TC)),
            jnp.int32(TC),
        )
        gid_vals = jnp.broadcast_to(
            jnp.arange(int(batch_size), dtype=jnp.int32)[:, None], valid_bk_g.shape
        )
        eff_gid = (
            jnp.full((TC + 1,), jnp.int32(batch_size), dtype=jnp.int32)
            .at[flat_dst_g]
            .set(jnp.where(valid_bk_g, gid_vals, jnp.int32(batch_size)))[:TC]
        )
    if eff_gid is not None:
        gid_i32 = eff_gid.astype(jnp.int32)
        valid_c = (gid_i32 >= jnp.int32(0)) & (gid_i32 < jnp.int32(int(batch_size)))
    else:
        valid_c = jnp.ones((TC,), dtype=jnp.bool_)
    if cand_feat_bf16.ndim == 2:
        cf_c = cand_feat_bf16
    else:
        assert cand_offsets is not None and legal_counts is not None
        K_MAX = int(cand_feat_bf16.shape[1])
        slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < legal_counts.astype(jnp.int32)[:, None]
        flat_dst = jnp.where(
            valid_bk,
            jnp.minimum(cand_offsets.astype(jnp.int32)[:, None] + slot_k, jnp.int32(TC)),
            jnp.int32(TC),
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if cand_feat_bf16.dtype == jnp.uint16
            else cand_feat_bf16
        )
        cf_c = (
            jnp.zeros((TC + 1, cf_bf.shape[-1]), dtype=jnp.float32)
            .at[flat_dst]
            .add(jnp.where(valid_bk[..., None], cf_bf.astype(jnp.float32), jnp.float32(0.0)))[:TC]
        )
    delta_c = _cand_direct_delta(params, desc_i8[:, 1].astype(jnp.int32), cf_c, valid_c)
    logits_c = action_logits.astype(jnp.float32) + delta_c
    if use_center:
        if eff_gid is None:
            raise ValueError(
                "_apply_cand_direct_post_vmem with scorer_fp32_head=True on 1D [TC] logits "
                "requires cand_game_id (or cand_offsets and legal_counts)"
            )
        logits_c = _center_valid_logits_tc_fp32(logits_c, eff_gid, int(batch_size))
    if cap > 0.0:
        logits_c = cap * jnp.tanh(logits_c / cap)
    return jnp.where(valid_c, logits_c, jnp.float32(0.0))
