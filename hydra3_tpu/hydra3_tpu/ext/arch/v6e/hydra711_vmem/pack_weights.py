"""Pinned-weight, descriptor and input packing for Hydra 7.1.1 VMEM Pallas kernels."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

V711_SEQ_LEN: int = 39
V711_TILE_FACES: int = 34
V711_SEAT_TOKENS: int = 4
V711_SELF_SEAT_TOKEN: int = 34
V711_MATCH_TOKEN: int = 38
V711_TOKEN_WIDTH: int = 64
V711_MAX_LEGAL_CANDS: int = 40
V711_ACTION_KIND_COUNT: int = 13
V711_SCALAR_FLAG_COUNT: int = 14
V711_DEPTH: int = 8
V711_WIDTH: int = 512
V711_HEADS: int = 8
V711_HEAD_DIM: int = 64
V711_FF: int = 1408
V711_NUM_SOURCES: int = 2 * V711_DEPTH + 1  # 17
V711_NUM_QUERIES: int = 2 * V711_DEPTH  # 16 (q_1..q_16; s=0 has 1 source)

_LOG2E: float = 1.4426950408889634
_INV_W: float = 1.0 / float(V711_WIDTH)
_INV_SQRT_W: float = 1.0 / math.sqrt(float(V711_WIDTH))
_INV_HD: float = 1.0 / float(V711_HEAD_DIM)
_SCALE_LOG2: float = (1.0 / math.sqrt(float(V711_HEAD_DIM))) * _LOG2E

# Offsets inside compact packed per-layer vec_8 [8, 8, 4480] f32
# Attention half [0..2048): g_pa, g_q, g_k, g_post_a; FFN half [2048..4480): g_pf, g_post_f, ff0_b
_OFF_G_PA: int = 0
_OFF_G_Q: int = 512
_OFF_G_K: int = 1024
_OFF_G_POST_A: int = 1536
_VEC_ATTN_ROWS: int = 2048
_FF_OFF_G_PF: int = 0
_FF_OFF_G_POST_F: int = 512
_FF_OFF_FF0_B: int = 1024
_VEC_FF_ROWS: int = 512 + 512 + V711_FF  # 2432 (19 * 128)
_VEC_ROWS: int = _VEC_ATTN_ROWS + _VEC_FF_ROWS  # 4480 (35 * 128)


def choose_v711_sb_c(B: int, sb_c: int | None = None) -> int:
    """Select superblocks per cohort (`4` -> Dual-512 `24g/tile`, `2` -> Dual-256 `12g/tile`)."""
    if sb_c is not None:
        eff = int(sb_c)
        if eff not in (2, 4):
            raise ValueError(f"sb_c must be 2 or 4, got {eff}")
        return eff
    return 4 if B >= 24 else 2


class Hydra711VmemWeights(NamedTuple):
    """Zero-transpose HBM weights + compact FP32 norms for 2x4L pinned-weight VMEM."""

    w_qgkv: jax.Array  # [8, 2048, 512] bf16 (zero-copy)
    w_o: jax.Array  # [8, 512, 512] bf16 (zero-copy)
    w_ff0: jax.Array  # [8, 1408, 512] bf16 (zero-copy)
    w_ff2: jax.Array  # [8, 512, 1408] bf16 (zero-copy)
    vec_8: jax.Array  # [8, 8, 4480] f32 (compact 16x-smaller FP32 norms + ff0_b; 0.55 MiB/4L)
    g_fin_t: jax.Array  # [512, 128] f32 (pinned constant in Stage 1)
    q_ar_hilo: jax.Array  # [32, 512] bf16 ([q_hi; q_lo] permuted [q_1..q_7, q_16, q_8..q_15])


def pack_hydra711_vmem_weights(params: Any) -> Hydra711VmemWeights:
    """Pack `Hydra711Params` into zero-copy 2D BF16 + compact `[8, 8, 4480]` FP32 norm/bias tensors."""
    D = V711_DEPTH
    W = V711_WIDTH
    F = V711_FF
    if params.blk_qgkv_w.shape != (D, 4 * W, W) or params.blk_ff0_w.shape != (D, F, W):
        raise ValueError(
            "hydra711_rollout_pallas requires 8L W=512 F=1408, got "
            f"qgkv={params.blk_qgkv_w.shape}, ff0={params.blk_ff0_w.shape}"
        )

    def _to_bf16(x: jax.Array) -> jax.Array:
        return x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)

    vec_1d = jnp.concatenate(
        [
            params.blk_norm_attn.astype(jnp.float32).reshape(D, W),
            params.blk_q_norm.astype(jnp.float32).reshape(D, W),
            params.blk_k_norm.astype(jnp.float32).reshape(D, W),
            params.blk_post_attn_norm.astype(jnp.float32).reshape(D, W),
            params.blk_norm_ff.astype(jnp.float32).reshape(D, W),
            params.blk_post_ff_norm.astype(jnp.float32).reshape(D, W),
            params.blk_ff0_b.astype(jnp.float32).reshape(D, F),
        ],
        axis=1,
    )  # [8, 4480] f32
    vec_8 = jnp.broadcast_to(vec_1d[:, None, :], (D, 8, _VEC_ROWS))
    g_fin_t = jnp.broadcast_to(params.final_norm.astype(jnp.float32).reshape(W, 1), (W, 128))

    # Permute [q_1..q_16] -> [q_1..q_7, q_16, q_8..q_15] so S0 reads rows 0..6, S1 reads 8..15 & 7.
    q_perm = jnp.concatenate(
        [params.attnres_q[1:8], params.attnres_q[16:17], params.attnres_q[8:16]], axis=0
    ).astype(jnp.float32)  # [16, 512]
    q_hi = q_perm.astype(jnp.bfloat16)
    q_lo = (q_perm - q_hi.astype(jnp.float32)).astype(jnp.bfloat16)
    q_ar_hilo = jnp.concatenate([q_hi, q_lo], axis=0)  # [32, 512] bf16

    return Hydra711VmemWeights(
        w_qgkv=_to_bf16(params.blk_qgkv_w),
        w_o=_to_bf16(params.blk_attn_out_w),
        w_ff0=_to_bf16(params.blk_ff0_w),
        w_ff2=_to_bf16(params.blk_ff2_w),
        vec_8=vec_8,
        g_fin_t=g_fin_t,
        q_ar_hilo=q_ar_hilo,
    )


def _init_paired_2sb_zeros(q_mat: Any, k_mat: Any, v_mat: Any, n_slots: int) -> None:
    """Pre-zero off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention pairing buffers ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_slots):
        q_mat[pi, 0:128, 128:256] = z128
        q_mat[pi, 128:256, 0:128] = z128
        k_mat[pi, 0:64, 128:256] = z64
        k_mat[pi, 64:128, 0:128] = z64
        k_mat[pi, 128:192, 128:256] = z64
        k_mat[pi, 192:256, 0:128] = z64
        v_mat[pi, 0:64, 128:256] = z64
        v_mat[pi, 64:128, 0:128] = z64
        v_mat[pi, 128:192, 128:256] = z64
        v_mat[pi, 192:256, 0:128] = z64


class _Stage4LCohort(NamedTuple):
    """Base-pointer-disjoint VMEM scratch refs for one cohort in a 4-layer stage kernel."""

    v_lo: Any  # VMEM [9, 512, m_c] bf16 (v_out on S0; v_in on S1)
    v_hi: Any  # VMEM [8, 512, m_c] bf16 (None on S0; v_9..v_16 scratch on S1)
    lg_lo: Any  # VMEM [9, 16, m_c] f32 (lg_out on S0; lg_in on S1)
    lg_hi: Any  # VMEM [8, 16, m_c] f32 (None on S0; lg_9..lg_16 scratch on S1)
    alpha_buf: Any  # VMEM [n_src_max, 8, m_c] f32 (unnormalized e_j pre-broadcast across 8 lanes)
    xin_t: Any  # VMEM [512, m_c] f32
    ln_t: Any  # VMEM [512, m_c] bf16
    big_t: Any  # VMEM [2048, m_c] bf16
    q_mat: Any  # VMEM [n_slots, 256, 256] bf16
    k_mat: Any  # VMEM [n_slots, 256, 256] bf16
    v_mat: Any  # VMEM [n_slots, 256, 256] bf16
    s_buf: Any  # VMEM [n_slots, 256, 256] f32
    pT_buf: Any  # VMEM [n_slots, 256, 256] bf16
    coh_idx: int  # 0 for Cohort A, 1 for Cohort B


def _q_row_for_s(s_idx: int) -> tuple[int, int]:
    """Return 8-aligned `(q_blk, q_off)` inside permuted `[16, m_c]` logits for query `s_idx`."""
    if 1 <= s_idx <= 7:
        return 0, s_idx - 1
    if 8 <= s_idx <= 15:
        return 8, s_idx - 8
    if s_idx == 16:
        return 0, 7
    raise ValueError(f"Invalid AttnRes query index s_idx={s_idx}")


class Hydra711ScorerVmemWeights(NamedTuple):
    """Pinned VMEM weights (`5.6 MiB` total) for the fused 6-game-subblock Edit Scorer."""

    w_tiles_6: jax.Array  # [3072, 512] bf16 ([ew0; ew1; ew2; ew3; ew4; dw1])
    ew5: jax.Array  # [512, 512] bf16
    dw2: jax.Array  # [512, 512] bf16
    dw3: jax.Array  # [512, 512] bf16
    edit2_w: jax.Array  # [512, 512] bf16
    score1_w: jax.Array  # [512, 512] bf16
    edit_sh_const: jax.Array  # [16, 512] bf16 (rows 0..13 = ew5[:, :14]^T, rows 14..15 = 0)
    desc_sh_const: jax.Array  # [16, 512] bf16 (0..12 = kind_dw0, 13 = null_dw1, 14..15 = 0)
    b_vecs: (
        jax.Array
    )  # [32, 512] f32 (0..7=edit0_b, 8..15=desc_b, 16..23=score1_b, 24..31=score3_w)


def pack_hydra711_scorer_vmem_weights(params: Any) -> Hydra711ScorerVmemWeights:
    """Pack Hydra 7.1.1 Cleaned Edit Scorer weights into pinned VMEM tensors (`5.6 MiB`)."""
    W = V711_WIDTH
    e0_bf = (
        params.edit0_w
        if params.edit0_w.dtype == jnp.bfloat16
        else params.edit0_w.astype(jnp.bfloat16)
    )
    dw_bf = (
        params.desc_w if params.desc_w.dtype == jnp.bfloat16 else params.desc_w.astype(jnp.bfloat16)
    )
    ew_0_4 = e0_bf[:, : 5 * W].reshape(W, 5, W).transpose(1, 0, 2).reshape(5 * W, W)
    ew5 = e0_bf[:, 5 * W :]  # [W, W]
    dw0 = dw_bf[:, 0:W]
    dw1 = dw_bf[:, W : 2 * W]
    dw2 = dw_bf[:, 2 * W : 3 * W]
    dw3 = dw_bf[:, 3 * W : 4 * W]

    w_tiles_6 = jnp.concatenate([ew_0_4, dw1], axis=0)  # [6*W, W] bf16

    ew5_flags_t = jnp.swapaxes(ew5[:, :V711_SCALAR_FLAG_COUNT], 0, 1)  # [14, W] bf16
    edit_sh_const = jnp.pad(
        ew5_flags_t,
        ((0, 16 - V711_SCALAR_FLAG_COUNT), (0, 0)),
        constant_values=jnp.bfloat16(0.0),
    )

    kind_dw0 = lax.dot_general(
        params.kind_emb.astype(jnp.bfloat16),
        dw0,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)  # [13, W]
    null_dw1 = lax.dot_general(
        params.null_tile.astype(jnp.bfloat16)[None, :],
        dw1,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)  # [1, W]
    desc_sh_const = jnp.concatenate(
        [kind_dw0, null_dw1, jnp.zeros((2, W), dtype=jnp.bfloat16)], axis=0
    )  # [16, W]

    def _b8(v: jax.Array) -> jax.Array:
        return jnp.broadcast_to(v.astype(jnp.float32)[None, :], (8, W))

    b_vecs = jnp.concatenate(
        [
            _b8(params.edit0_b),
            _b8(params.desc_b),
            _b8(params.score1_b),
            _b8(params.score3_w),
        ],
        axis=0,
    )  # [32, W] f32

    e2_bf = (
        params.edit2_w
        if params.edit2_w.dtype == jnp.bfloat16
        else params.edit2_w.astype(jnp.bfloat16)
    )
    s1_bf = (
        params.score1_w
        if params.score1_w.dtype == jnp.bfloat16
        else params.score1_w.astype(jnp.bfloat16)
    )
    return Hydra711ScorerVmemWeights(
        w_tiles_6=w_tiles_6,
        ew5=ew5,
        dw2=dw2,
        dw3=dw3,
        edit2_w=e2_bf,
        score1_w=s1_bf,
        edit_sh_const=edit_sh_const,
        desc_sh_const=desc_sh_const,
        b_vecs=b_vecs,
    )


def _tile_cand_words_u32(
    w_all: jax.Array,  # [4, B, 40] u32
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pad/reshape pre-packed `[4, B, 40]` u32 candidate words -> `[n_tiles, 4, 8, 128]` u32."""
    if w_all.ndim != 3 or w_all.shape[0] != 4 or w_all.shape[2] != V711_MAX_LEGAL_CANDS:
        raise ValueError(
            f"Expected cand_words_u32 shape [4, B, {V711_MAX_LEGAL_CANDS}], got {w_all.shape}"
        )
    B = int(w_all.shape[1])
    K = V711_MAX_LEGAL_CANDS
    bg = n_sub * 6
    b_pad = n_tiles * bg
    u32 = jnp.uint32
    if w_all.dtype != u32:
        w_all = w_all.astype(u32)
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=u32(0))
    # [4, n_tiles, n_sub, 240] -> pad 240 -> 256 -> [n_tiles, 4, 2*n_sub, 128] -> pad to 8 rows
    w_all = w_all.reshape(4, n_tiles, n_sub, 6 * K)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 0), (0, 256 - 6 * K)), constant_values=u32(0))
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, 2 * n_sub, 128)
    if 2 * n_sub < 8:
        w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 8 - 2 * n_sub), (0, 0)), constant_values=u32(0))
    return w_all


def _pack_v71_cands_4words_u32(
    cands_i32: jax.Array,  # [B, 40, 16] i32
    n_legal_i32: jax.Array,  # [B] i32
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pack `[B, 40, 16]` candidates + valid bit into `[n_tiles, 4, 8, 128]` uint32 (`16 KiB/tile`)."""
    _, K, _ = cands_i32.shape
    assert K == V711_MAX_LEGAL_CANDS
    valid_bk = jnp.arange(K, dtype=jnp.int32)[None, :] < n_legal_i32[:, None]
    # Clip to [-1, 63] before signed int8 bitcast (preserves all v7.1 descriptor predicates exactly).
    c_i8 = jnp.clip(cands_i32, -1, 63).astype(jnp.int8)
    d_u32 = lax.bitcast_convert_type(c_i8, jnp.uint8).astype(jnp.uint32)
    v_u32 = valid_bk.astype(jnp.uint32)
    u32 = jnp.uint32
    w0 = v_u32 | (d_u32[..., 1] << u32(8)) | (d_u32[..., 2] << u32(16)) | (d_u32[..., 3] << u32(24))
    w1 = (
        d_u32[..., 4]
        | (d_u32[..., 5] << u32(8))
        | (d_u32[..., 6] << u32(16))
        | (d_u32[..., 7] << u32(24))
    )
    w2 = (
        d_u32[..., 8]
        | (d_u32[..., 9] << u32(8))
        | (d_u32[..., 10] << u32(16))
        | (d_u32[..., 11] << u32(24))
    )
    w3 = (
        d_u32[..., 12]
        | (d_u32[..., 13] << u32(8))
        | (d_u32[..., 14] << u32(16))
        | (d_u32[..., 15] << u32(24))
    )
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, B, 40] u32
    return _tile_cand_words_u32(w_all, n_tiles=n_tiles, n_sub=n_sub)


def _pack_own_cr_sub(
    tokens_f32: jax.Array,  # [B, 34, 2] f32 (own_cnt, own_red)
    *,
    n_tiles: int,
    n_sub: int,
) -> jax.Array:
    """Pack `[B, 34, 2]` into `[n_tiles, n_sub, 8, 256]` f32 aligned to `enc_2sb` tile rows."""
    B = tokens_f32.shape[0]
    bg = n_sub * 6
    b_pad = n_tiles * bg
    own_cnt = jnp.clip(tokens_f32[:, :V711_TILE_FACES, 0], 0.0, 4.0)
    own_red = jnp.clip(tokens_f32[:, :V711_TILE_FACES, 1], 0.0, 1.0)
    cr = jnp.stack([own_cnt, own_red], axis=1)  # [B, 2, 34]
    if b_pad > B:
        cr = jnp.pad(cr, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    # Pad each game's 34 tiles -> 39 tokens, group 3 games -> 117 -> pad 128 -> 2 SBs = 256!
    cr_39 = jnp.pad(cr, ((0, 0), (0, 0), (0, V711_SEQ_LEN - V711_TILE_FACES)))  # [b_pad, 2, 39]
    cr_sb = cr_39.reshape(n_tiles, n_sub, 2, 3, 2, V711_SEQ_LEN)  # [T, n_sub, sb2, g3, 2, 39]
    cr_sb = jnp.transpose(cr_sb, (0, 1, 4, 2, 3, 5)).reshape(n_tiles, n_sub, 2, 2, 3 * V711_SEQ_LEN)
    cr_sb = jnp.pad(cr_sb, ((0, 0), (0, 0), (0, 0), (0, 0), (0, 128 - 3 * V711_SEQ_LEN)))
    cr_256 = cr_sb.reshape(n_tiles, n_sub, 2, 256)
    return jnp.pad(cr_256, ((0, 0), (0, 0), (0, 6), (0, 0)), constant_values=jnp.float32(0.0))


def _decode_v71_compact_tile(
    desc_ref: Any,  # VMEM [4, 8, 128] u32
    meta_buf: Any,  # VMEM [3, 8, 128] u32
) -> None:
    """Decode all `<= 1024` candidates in a tile ONCE on `(8, 128)` (1 VREG) into 3 `u32` words."""
    u32 = jnp.uint32
    row_i = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    col_i = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    c_in_sub = ((row_i & 1) << 7) + col_i
    g_loc = (
        (c_in_sub >= 40).astype(jnp.int32)
        + (c_in_sub >= 80).astype(jnp.int32)
        + (c_in_sub >= 120).astype(jnp.int32)
        + (c_in_sub >= 160).astype(jnp.int32)
        + (c_in_sub >= 200).astype(jnp.int32)
        + (c_in_sub >= 240).astype(jnp.int32)
    )
    g_in_sb = jnp.where(g_loc >= 3, g_loc - 3, g_loc)
    g_base = jnp.where(g_loc >= 3, 128, 0) + g_in_sb * V711_SEQ_LEN

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    valid = ((w0 & u32(0xFF)) != u32(0)) & (g_loc < 6)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, V711_ACTION_KIND_COUNT - 1))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < V711_SEAT_TOKENS
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < V711_TILE_FACES

    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < V711_TILE_FACES

    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < V711_TILE_FACES
    ro2 = rf2 < V711_TILE_FACES
    ro3 = rf3 < V711_TILE_FACES
    rr0 = ro0 & (b11 > 0) & (b11 < 128)

    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)

    sh = u32(1)
    sh = sh | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(1))
    sh = sh | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(2))
    sh = sh | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(3))
    sh = sh | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(4))
    sh = sh | (src_ok.astype(u32) << u32(5))
    sh = sh | (pri_ok.astype(u32) << u32(6))
    sh = sh | (ro0.astype(u32) << u32(7))
    sh = sh | (ro1.astype(u32) << u32(8))
    sh = sh | (ro2.astype(u32) << u32(9))
    sh = sh | (ro3.astype(u32) << u32(10))
    sh = sh | (rr0.astype(u32) << u32(11))
    sh = sh | (rr1.astype(u32) << u32(12))
    sh = sh | (rr2.astype(u32) << u32(13))
    sh = sh | (rr3.astype(u32) << u32(14))
    sh = sh | ((kind + 1).astype(u32) << u32(15))
    sh = sh | ((~pri_ok).astype(u32) << u32(19))
    src_p1 = jnp.where(src_ok, (g_loc * 4 + raw_src + 1).astype(u32), u32(0))
    sh = sh | (src_p1 << u32(20))
    sh = sh | ((g_loc + 1).astype(u32) << u32(25))
    meta_buf[0, :, :] = jnp.where(valid, sh, u32(0))

    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = valid & ro0
    if1 = valid & ro1 & (~e01)
    if2 = valid & ro2 & (~e02) & (~e12)
    if3 = valid & ro3 & (~e03) & (~e13) & (~e23)

    pri_p1 = jnp.where(valid & pri_ok, (g_base + raw_pri + 1).astype(u32), u32(0))
    r0_p1 = jnp.where(if0, (g_base + rf0 + 1).astype(u32), u32(0))
    r1_p1 = jnp.where(if1, (g_base + rf1 + 1).astype(u32), u32(0))
    r2_p1 = jnp.where(if2, (g_base + rf2 + 1).astype(u32), u32(0))
    meta_buf[1, :, :] = pri_p1 | (r0_p1 << u32(8)) | (r1_p1 << u32(16)) | (r2_p1 << u32(24))

    r3_p1 = jnp.where(if3, (g_base + rf3 + 1).astype(u32), u32(0))
    cnt0 = jnp.where(if0, u32(1) + e01.astype(u32) + e02.astype(u32) + e03.astype(u32), u32(0))
    cnt1 = jnp.where(if1, u32(1) + e12.astype(u32) + e13.astype(u32), u32(0))
    cnt2 = jnp.where(if2, u32(1) + e23.astype(u32), u32(0))
    cnt3 = if3.astype(u32)

    rsum0 = jnp.where(
        if0,
        rr0.astype(u32)
        + (e01 & rr1).astype(u32)
        + (e02 & rr2).astype(u32)
        + (e03 & rr3).astype(u32),
        u32(0),
    )
    rsum1 = jnp.where(
        if1, rr1.astype(u32) + (e12 & rr2).astype(u32) + (e13 & rr3).astype(u32), u32(0)
    )
    rsum2 = jnp.where(if2, rr2.astype(u32) + (e23 & rr3).astype(u32), u32(0))
    rsum3 = (if3 & rr3).astype(u32)

    meta_buf[2, :, :] = (
        r3_p1
        | (cnt0 << u32(8))
        | (cnt1 << u32(11))
        | (cnt2 << u32(14))
        | (cnt3 << u32(16))
        | (rsum0 << u32(17))
        | (rsum1 << u32(20))
        | (rsum2 << u32(23))
        | (rsum3 << u32(25))
    )
