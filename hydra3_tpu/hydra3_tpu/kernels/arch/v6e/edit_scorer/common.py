from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.model import ParamsDict, _bf16, _f32

_K_MAX = 32
_G_SUB = 7  # 7 * 34 = 238 <= 256 tiles; 7 * 32 = 224 <= 256 candidates
_G_SUB_SB = (
    6  # 2 backbone SBs ([2, 128, W] = [256, W]) = 6 games (234 <= 256 tokens; 192 <= 256 cands)
)
_SB_PER_TILE_K = 4  # small-batch default: bg = 4 * 7 = 28 games -> 1024 cands = 8 * 128
_SB_PER_TILE_K_LARGE = 8  # large-batch SOL: bg = 8 * 7 = 56 games -> 2048 cands = 16 * 128
_BG_ALL_K = _SB_PER_TILE_K * _G_SUB  # 28 (legacy alias)
_BG_LARGE_THRESHOLD = 256  # bg=56 for B >= 256 (432/512/1536/2048), bg=28 for B < 256 (180/192)


def _choose_sb_per_tile_all_k(B: int) -> int:
    """Select optimal 7-game sub-block count (`4 -> bg=28` or `8 -> bg=56`) per Hydra batch size."""
    return _SB_PER_TILE_K_LARGE if B >= _BG_LARGE_THRESHOLD else _SB_PER_TILE_K


def _choose_n_sub_6g_all_k(n_sb: int) -> int:
    """Select largest 6-game (2-SB) sub-block count dividing `n_sb` cleanly (ZERO HBM pad on `enc_sb`!)."""
    assert n_sb >= 2 and (n_sb % 2 == 0), f"enc_sb requires even n_sb >= 2, got {n_sb}"
    for c in (9, 8, 6, 4, 3, 2, 1):
        if n_sb % (2 * c) == 0:
            return c
    return 1


def _choose_n_sub_6g_chosen(n_sb: int) -> int:
    """Select largest 6-game (2-SB) sub-block count (`<= 18`, 108 games/tile) dividing `n_sb` cleanly."""
    assert n_sb >= 2 and (n_sb % 2 == 0), f"enc_sb requires even n_sb >= 2, got {n_sb}"
    for c in (18, 16, 12, 8, 6, 4, 2, 1):
        if n_sb % (2 * c) == 0:
            return c
    return 1


def _choose_r_step_64(N: int) -> int:
    """Select largest 8-sublane-aligned VPU row chunk `<= 64` dividing `N` (`<= 8` VREGs)."""
    for step in (64, 48, 32, 16, 8):
        if N % step == 0:
            return step
    raise ValueError(f"Expected N multiple of 8, got {N}")


_SB_PER_TILE_CH = 16  # bg = 16 * 7 = 112 games -> 16 * 8 = 128 chosen rows = 128 native lanes
_BG_CHOSEN = _SB_PER_TILE_CH * _G_SUB  # 112

_SHARED_ROWS = 35
_SHARED_ROWS_V73 = 38  # +3 chi_geom_emb rows at 35..37 inside already-padded shared_40!
_SHARED_PAD = 40  # 40 % 8 == 0; 40 + 32 (seats) + 8 (glob) + 8 (hero) + 40 (pad) = 128
_HEAD_CH_PAD = 8  # row 0 = w_out, rows 1..4 = w_q_rank4, rows 5..7 = zero pad
_HEAD_CH_PAD_QB4 = 24  # row 0 = w_out, 1..4 = w_q_rank4, 5..16 = w_q_rank4_opp, 17..23 = zero pad
_CAND_FEAT_COLS = 16


def _as_cand_feat_mat(cand_feat: jax.Array, mat_dtype: Any) -> jax.Array:
    """Convert BF16/U16/F32 candidate features into `mat_dtype` (zero-copy bitcast for `uint16`)."""
    raw = (
        lax.bitcast_convert_type(cand_feat, jnp.bfloat16)
        if cand_feat.dtype == jnp.uint16
        else cand_feat
    )
    return raw if raw.dtype == mat_dtype else raw.astype(mat_dtype)


def _chi_geom_p1_u32(
    valid: jax.Array,
    kind: jax.Array,
    pri_ok: jax.Array,
    ro0: jax.Array,
    ro1: jax.Array,
    raw_pri: jax.Array,
    rf0: jax.Array,
    rf1: jax.Array,
) -> jax.Array:
    """Decode `chi_geom + 1 in {0=none, 1=L, 2=M, 3=R}` purely from `(valid, kind==4, pri, rf0, rf1)`."""
    u32 = jnp.uint32
    is_chi = valid & (kind == 4) & pri_ok & ro0 & ro1
    lo_r = jnp.minimum(rf0, rf1)
    hi_r = jnp.maximum(rf0, rf1)
    chi_l = is_chi & (lo_r == raw_pri + 1) & (hi_r == raw_pri + 2)
    chi_m = is_chi & (lo_r == raw_pri - 1) & (hi_r == raw_pri + 1)
    chi_r = is_chi & (lo_r == raw_pri - 2) & (hi_r == raw_pri - 1)
    return jnp.where(chi_l, u32(1), jnp.where(chi_m, u32(2), jnp.where(chi_r, u32(3), u32(0))))


# Public Helper: Compact -> Dense [B, 32, 16] Descriptor Fallback


def gather_desc_bk(
    desc_i8: jax.Array,  # [TC, 16] i8
    cand_offsets: jax.Array,  # [B] i32
    legal_counts: jax.Array,  # [B] i32
) -> jax.Array:
    """Gather compact `[TC, 16]` descriptors into dense `[B, 32, 16]` i8 (fallback when host `desc_bk` omitted)."""
    TC = desc_i8.shape[0]
    slot_k = jnp.arange(_K_MAX, dtype=jnp.int32)[None, :]
    lc = jnp.clip(legal_counts.astype(jnp.int32), 0, _K_MAX)[:, None]
    offs = cand_offsets.astype(jnp.int32)[:, None]
    valid_bk = slot_k < lc
    flat_src = jnp.where(
        valid_bk, jnp.minimum(offs + slot_k, jnp.int32(max(TC - 1, 0))), jnp.int32(0)
    )
    return desc_i8[flat_src]


def _pack_shared_table_40(params: ParamsDict, *, fp32_matmul: bool) -> jax.Array:
    """Pack 35 (v7.2) or 38 (v7.3 with `chi_geom_emb` at rows 35..37) shared embeddings into `[40, W]`."""
    cast = _f32 if fp32_matmul else _bf16
    zero = jnp.float32(0.0) if fp32_matmul else jnp.bfloat16(0.0)
    parts = [
        cast(params["scorer.b"])[None, :],
        cast(params["scorer.null_prim"])[None, :],
        cast(params["scorer.null_seat"])[None, :],
        cast(params["scorer.kind_emb"]),
        cast(params["scorer.scal_emb"]),
        cast(params["scorer.edit_cnt_emb"]),
        cast(params["scorer.edit_red_emb"])[None, :],
    ]
    if "scorer.chi_geom_emb" in params:
        parts.append(cast(params["scorer.chi_geom_emb"]))
    tbl = jnp.concatenate(parts, axis=0)
    return jnp.pad(tbl, ((0, _SHARED_PAD - tbl.shape[0]), (0, 0)), constant_values=zero)


def _pack_w_head_8(
    params: ParamsDict,
    *,
    use_q_rank4: bool,
    fp32_matmul: bool,
    use_actor_q_pub: bool = False,
) -> jax.Array:
    """Pack `[w_out; w_q_rank4_or_q_pub; zeros]` into `[8, W]` (row 0 = w_out, rows 1..4 = q4)."""
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    W = params["scorer.w_out"].shape[0]
    w_out = params["scorer.w_out"].astype(mat_dtype)[None, :]  # [1, W]
    if use_q_rank4 and ("scorer.w_q_rank4" in params):
        w_q4 = params["scorer.w_q_rank4"].astype(mat_dtype)  # [4, W]
    elif use_actor_q_pub and ("scorer.w_q_pub_rank4" in params):
        w_q4 = params["scorer.w_q_pub_rank4"].astype(mat_dtype)  # [4, W]
    else:
        w_q4 = jnp.zeros((4, W), dtype=mat_dtype)
    z3 = jnp.zeros((3, W), dtype=mat_dtype)
    return jnp.concatenate([w_out, w_q4, z3], axis=0)  # [8, W]


def _pack_w_head_24(
    params: ParamsDict,
    *,
    use_q_rank4: bool,
    fp32_matmul: bool,
    w_q_rank4_opp: jax.Array | None = None,
) -> jax.Array:
    """Pack `[w_out(1); w_q_rank4(4); w_q_rank4_opp(12); zeros(7)]` into `[24, W]` (8-sublane aligned)."""
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    W = params["scorer.w_out"].shape[0]
    w_out = params["scorer.w_out"].astype(mat_dtype)[None, :]  # [1, W]
    if use_q_rank4 and ("scorer.w_q_rank4" in params):
        w_q4 = params["scorer.w_q_rank4"].astype(mat_dtype)  # [4, W]
    else:
        w_q4 = jnp.zeros((4, W), dtype=mat_dtype)
    w_opp_src = w_q_rank4_opp if w_q_rank4_opp is not None else params.get("scorer.w_q_rank4_opp")
    if w_opp_src is not None:
        assert w_opp_src.shape == (12, W), f"w_q_rank4_opp shape {w_opp_src.shape} != {(12, W)}"
        w_opp = w_opp_src.astype(mat_dtype)  # [12, W]
    else:
        w_opp = jnp.zeros((12, W), dtype=mat_dtype)
    z7 = jnp.zeros((7, W), dtype=mat_dtype)
    return jnp.concatenate([w_out, w_q4, w_opp, z7], axis=0)  # [24, W]


def _pack_desc_4words_u32(
    desc_i8: jax.Array,  # [..., 16] i8
    valid_mask: jax.Array,  # [...] bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Endian-safe bit-pack of 16 signed int8 bytes + valid_bit (in unused byte 0) into 4 uint32 words."""
    d_u32 = lax.bitcast_convert_type(desc_i8.astype(jnp.int8), jnp.uint8).astype(jnp.uint32)
    v_u32 = valid_mask.astype(jnp.uint32)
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
    return w0, w1, w2, w3


def _pack_desc_4words_from_u32(
    desc_u32: jax.Array,  # [..., 4] u32 (little-endian 4-word view of 16 i8 bytes)
    valid_mask: jax.Array,  # [...] bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-i8 direct 32-bit pack of little-endian `[..., 4]` u32 descriptors + valid_bit (byte 0)."""
    d_u = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    u32 = jnp.uint32
    if d_u.ndim == 3 and d_u.shape[1] == _K_MAX and d_u.shape[2] == 4:
        b_sz = d_u.shape[0]
        d_k4b = jnp.swapaxes(d_u.reshape(b_sz, _K_MAX * 4), 0, 1).reshape(_K_MAX, 4, b_sz)
        w0 = (jnp.swapaxes(d_k4b[:, 0, :], 0, 1) & u32(0xFFFFFF00)) | valid_mask.astype(u32)
        return (
            w0,
            jnp.swapaxes(d_k4b[:, 1, :], 0, 1),
            jnp.swapaxes(d_k4b[:, 2, :], 0, 1),
            jnp.swapaxes(d_k4b[:, 3, :], 0, 1),
        )
    w0 = (d_u[..., 0] & u32(0xFFFFFF00)) | valid_mask.astype(u32)
    return w0, d_u[..., 1], d_u[..., 2], d_u[..., 3]


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e sigmoid via hardware `vtanh` (eliminates `math.exp` + `arith.divf`!)."""
    return 0.5 * jnp.tanh(0.5 * x) + 0.5


def _make_sg_block_masks_8() -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
]:
    """Build native `(8, 128)` seat/glob/hero predicates for aligned 8-row blocks `[32:40], [72:80], [112:120]`."""
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    m_seat = (
        (r8 >= 2) & (r8 <= 5),
        (r8 >= 1) & (r8 <= 4),
        r8 <= 3,
    )
    m_glob = (
        r8 == 6,
        r8 == 5,
        r8 == 4,
    )
    m_hero = (
        r8 == 2,
        r8 == 1,
        r8 == 0,
    )
    return m_seat, m_glob, m_hero
