"""Wave-8.5 SOL: 7-Game-Packed VMEM Pallas EditScorer for TPU v6e-1 Trillium.

Upgrades Wave-8 Rank 2 (`edit_scorer_vmem.py`) to close all 4 MLIR/XProf-proven bottlenecks:
1. Eliminates `2.0 MiB` `w2d_buf` & `128x` redundant bitmask decoding: decodes ALL candidates ONCE
   directly on compact `desc_ref [4, 2*n_sb, 128]` into 3 compact `u32` words (`fb`, `cnt_pack`,
   `idx_pack` -> `12-24 KiB` VMEM), expanding each sub-block via proven `(128, 128)` XLU transpose
   overlapped with MXU gathers.
2. Eradicates ALL 32-VREG register spills: sub-tiles every Layer-1 / Layer-2 SiLU Fwd & Bwd
   epilogue strictly to `(64, 128)` (`8` VREGs -> peak `<= 20` VREGs) and accumulates `db_mid` in
   registers (written once per tile instead of `12-24x` VMEM RMW).
3. Enforces pure native BF16 MXU matmuls everywhere (explicit `mat_dtype` cast on `whead_ref` and
   all weight inputs -> zero mixed `F32 x BF16` `tpu.matmul`).
4. Removes ALL `scf.for` (`lax.fori_loop`) fences in All-K Fwd & Bwd (Python-unrolled software-
   pipelined sub-blocks for full VPU/XLU || MXU overlap), fuses `w_tp` + `w_te` into a single
   `[2*W, W]` (`[768, 384]`, 100% MXU-width-aligned) projection for Fwd, `dwtpe`, and ONE-GEMM
   `dtiles`, and adapts tile size `bg = 56` (`n_sb = 8`) for `B >= 256` vs `bg = 28` (`n_sb = 4`)
   for `B < 256` (`37` tiles at `B = 2048` with `1.2%` padding, halving all `dW` VMEM RMWs).
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import V72ModelConfig
from ..model import (
    ParamsDict,
    _bf16,
    _f32,
    _is_tpu_lowering_target,
    edit_scorer_forward,
    extract_all_k_sc_mid_act,
    reprice_q_rank4_st,
)
from . import make_tpu_compiler_params, pl, pltpu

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


# Internal Packing / Unpacking Helpers (100% Native (8, 128) Mosaic Shapes)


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
    w0 = (d_u[..., 0] & u32(0xFFFFFF00)) | valid_mask.astype(u32)
    return w0, d_u[..., 1], d_u[..., 2], d_u[..., 3]


def _pack_encoded_all_k(
    encoded: jax.Array, n_tiles: int, mat_dtype: Any, *, n_sb: int = _SB_PER_TILE_K
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack `[B, 39, W]` into 7-game-aligned `(tiles [T,n_sb*256,W], seats [T,n_sb*32,W], glob [T,n_sb*8,W])`."""
    B, S, W = encoded.shape
    assert S == 39, f"Expected 39 tokens, got {S}"
    assert W % 128 == 0, f"Width W={W} must be divisible by 128 for Mosaic TPU"
    bg = n_sb * _G_SUB
    b_pad = n_tiles * bg
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    enc_m = encoded.astype(mat_dtype)
    if b_pad > B:
        enc_m = jnp.pad(enc_m, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)
    tiles = enc_m[:, 0:34, :].reshape(n_tiles, n_sb, _G_SUB * 34, W)
    tiles = jnp.pad(tiles, ((0, 0), (0, 0), (0, 256 - _G_SUB * 34), (0, 0)), constant_values=zero_m)
    tiles = tiles.reshape(n_tiles, n_sb * 256, W)

    seats = enc_m[:, 34:38, :].reshape(n_tiles, n_sb, _G_SUB * 4, W)
    seats = jnp.pad(seats, ((0, 0), (0, 0), (0, 32 - _G_SUB * 4), (0, 0)), constant_values=zero_m)
    seats = seats.reshape(n_tiles, n_sb * 32, W)

    glob = enc_m[:, 38:39, :].reshape(n_tiles, n_sb, _G_SUB, W)
    glob = jnp.pad(glob, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    glob = glob.reshape(n_tiles, n_sb * 8, W)
    return tiles, seats, glob


def _pack_hero_all_k(
    encoded: jax.Array, n_tiles: int, mat_dtype: Any, *, n_sb: int = _SB_PER_TILE_K
) -> jax.Array:
    """Pack Hero `Seat[34]` `[B, 1, W]` -> `[n_tiles, n_sb*8, W]` matching `glob_pad` layout."""
    B, _, W = encoded.shape
    bg = n_sb * _G_SUB
    b_pad = n_tiles * bg
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    hero = encoded[:, 34:35, :].astype(mat_dtype)
    if b_pad > B:
        hero = jnp.pad(hero, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)
    hero = hero.reshape(n_tiles, n_sb, _G_SUB, W)
    hero = jnp.pad(hero, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    return hero.reshape(n_tiles, n_sb * 8, W)


def _pack_cand_feat_all_k(
    cand_feat: jax.Array,  # [B, 32, 16] mat_dtype
    valid_bk: jax.Array,  # [B, 32] bool
    n_tiles: int,
    mat_dtype: Any,
    *,
    n_sb: int = _SB_PER_TILE_K,
) -> jax.Array:
    """Pack `cand_feat * valid_bk[..., None]` -> `[n_tiles, n_sb*256, 16]` `mat_dtype`."""
    B = cand_feat.shape[0]
    bg = n_sb * _G_SUB
    b_pad = n_tiles * bg
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    cf = _as_cand_feat_mat(cand_feat, mat_dtype) * valid_bk[..., None].astype(mat_dtype)
    if b_pad > B:
        cf = jnp.pad(cf, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)
    cf = cf.reshape(n_tiles, n_sb, _G_SUB * _K_MAX, _CAND_FEAT_COLS)
    cf = jnp.pad(cf, ((0, 0), (0, 0), (0, 256 - _G_SUB * _K_MAX), (0, 0)), constant_values=zero_m)
    return cf.reshape(n_tiles, n_sb * 256, _CAND_FEAT_COLS)


def _unpack_d_encoded_all_k(
    d_tiles: jax.Array,  # [n_tiles, n_sb*256, W]
    d_seats: jax.Array,  # [n_tiles, n_sb*32, W]
    d_glob: jax.Array,  # [n_tiles, n_sb*8, W]
    B: int,
    *,
    n_sb: int = _SB_PER_TILE_K,
    d_hero: jax.Array | None = None,  # [n_tiles, n_sb*8, W]
) -> jax.Array:
    """Inverse of `_pack_encoded_all_k`: reconstruct `[B, 39, W]` gradient (adding optional `d_hero` to Seat 0)."""
    n_tiles, _, W = d_tiles.shape
    b_pad = n_tiles * n_sb * _G_SUB
    dt = d_tiles.reshape(n_tiles, n_sb, 256, W)[:, :, : _G_SUB * 34, :].reshape(b_pad, 34, W)[:B]
    ds = d_seats.reshape(n_tiles, n_sb, 32, W)[:, :, : _G_SUB * 4, :].reshape(b_pad, 4, W)[:B]
    if d_hero is not None:
        dh = d_hero.reshape(n_tiles, n_sb, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[:B]
        ds = jnp.concatenate([ds[:, 0:1, :] + dh, ds[:, 1:4, :]], axis=1)
    dg = d_glob.reshape(n_tiles, n_sb, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[:B]
    return jnp.concatenate([dt, ds, dg], axis=1)


def _pack_desc_all_k(
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    n_tiles: int,
    *,
    n_sb: int = _SB_PER_TILE_K,
    desc_u32: jax.Array | None = None,
) -> jax.Array:
    """Pack `desc_bk [B, 32, 16]` i8 (or direct `desc_u32 [B, 32, 4]` u32) + `valid_bk [B, 32]` bool -> `[n_tiles, 4, 2*n_sb, 128]` uint32."""
    if desc_u32 is not None:
        assert desc_u32.ndim == 3 and desc_u32.shape[1:] == (_K_MAX, 4), (
            f"Expected desc_u32 shape (B, {_K_MAX}, 4), got {desc_u32.shape}"
        )
        B = desc_u32.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_from_u32(desc_u32, valid_bk)
    else:
        assert desc_bk is not None, "_pack_desc_all_k requires desc_bk or desc_u32."
        B = desc_bk.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_u32(desc_bk, valid_bk)  # each [B, 32] u32
    b_pad = n_tiles * n_sb * _G_SUB
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, B, 32] u32
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B), (0, 0)), constant_values=jnp.uint32(0))
    # [4, n_tiles, n_sb, 224] -> pad 224 -> 256 -> [n_tiles, 4, 2*n_sb, 128]
    w_all = w_all.reshape(4, n_tiles, n_sb, _G_SUB * _K_MAX)
    w_all = jnp.pad(
        w_all, ((0, 0), (0, 0), (0, 0), (0, 256 - _G_SUB * _K_MAX)), constant_values=jnp.uint32(0)
    )
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, 2 * n_sb, 128)
    return w_all


def _pack_desc_all_k_auto(
    desc_in: jax.Array, valid_bk: jax.Array, n_tiles: int, *, n_sb: int = _SB_PER_TILE_K
) -> jax.Array:
    """Dispatch `_pack_desc_all_k` on static input shape/dtype (`u32 [B,32,4]` vs `i8 [B,32,16]`)."""
    if desc_in.dtype == jnp.uint32 and desc_in.ndim == 3 and desc_in.shape[-1] == 4:
        return _pack_desc_all_k(None, valid_bk, n_tiles, n_sb=n_sb, desc_u32=desc_in)
    return _pack_desc_all_k(desc_in, valid_bk, n_tiles, n_sb=n_sb)


def _unpack_head_out_all_k(
    out_8xn: jax.Array, B: int, *, n_sb: int = _SB_PER_TILE_K
) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, n_sb*256]` f32 -> `(raw_out [B, 32], q_rk4_raw [B, 32, 4])`."""
    n_tiles = out_8xn.shape[0]
    bg = n_sb * _G_SUB
    b_pad = n_tiles * bg
    # [n_tiles, 8, n_sb, 256] -> slice :224 -> [n_tiles, 8, n_sb, 7, 32]
    trimmed = out_8xn.reshape(n_tiles, _HEAD_CH_PAD, n_sb, 256)[:, :, :, : _G_SUB * _K_MAX]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad, _K_MAX)[:B, :]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, bg, _K_MAX), 1, -1).reshape(
        b_pad, _K_MAX, 4
    )[:B, :, :]
    return raw_out, q_rk4


def _unpack_head_out_all_k_qb4(
    out_24xn: jax.Array, B: int, *, n_sb: int = _SB_PER_TILE_K
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack `[n_tiles, 24, n_sb*256]` f32 -> `(raw_out [B, 32], q_rk4 [B, 32, 4], q_opp [B, 32, 3, 4])`."""
    n_tiles = out_24xn.shape[0]
    bg = n_sb * _G_SUB
    b_pad = n_tiles * bg
    trimmed = out_24xn.reshape(n_tiles, _HEAD_CH_PAD_QB4, n_sb, 256)[:, :, :, : _G_SUB * _K_MAX]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad, _K_MAX)[:B, :]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, bg, _K_MAX), 1, -1).reshape(
        b_pad, _K_MAX, 4
    )[:B, :, :]
    q_opp_rk4 = jnp.moveaxis(
        trimmed[:, 5:17, :, :].reshape(n_tiles, 12, bg, _K_MAX), 1, -1
    ).reshape(b_pad, _K_MAX, 3, 4)[:B, :, :, :]
    return raw_out, q_rk4, q_opp_rk4


def _pack_dy_all_k(
    d_raw_out: jax.Array,  # [B, 32] f32
    d_q_rk4: jax.Array,  # [B, 32, 4] f32
    valid_bk: jax.Array,  # [B, 32] bool
    n_tiles: int,
    *,
    n_sb: int = _SB_PER_TILE_K,
) -> jax.Array:
    """Pack `(d_raw_out [B, 32], d_q_rk4 [B, 32, 4])` masked by `valid_bk` -> `[n_tiles, 8, n_sb*256]` f32."""
    B = d_raw_out.shape[0]
    b_pad = n_tiles * n_sb * _G_SUB
    vf = valid_bk.astype(jnp.float32)
    ch0 = (d_raw_out.astype(jnp.float32) * vf)[:, None, :]  # [B, 1, 32]
    ch14 = jnp.moveaxis(d_q_rk4.astype(jnp.float32) * vf[..., None], -1, 1)  # [B, 4, 32]
    ch57 = jnp.zeros((B, 3, _K_MAX), dtype=jnp.float32)
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)  # [B, 8, 32]
    if b_pad > B:
        dy8 = jnp.pad(dy8, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    # [n_tiles, n_sb, 7, 8, 32] -> [n_tiles, 8, n_sb, 224] -> pad 256 -> [n_tiles, 8, n_sb*256]
    dy8 = dy8.reshape(n_tiles, n_sb, _G_SUB, _HEAD_CH_PAD, _K_MAX)
    dy8 = jnp.transpose(dy8, (0, 3, 1, 2, 4)).reshape(n_tiles, _HEAD_CH_PAD, n_sb, _G_SUB * _K_MAX)
    dy8 = jnp.pad(
        dy8, ((0, 0), (0, 0), (0, 0), (0, 256 - _G_SUB * _K_MAX)), constant_values=jnp.float32(0.0)
    )
    return dy8.reshape(n_tiles, _HEAD_CH_PAD, n_sb * 256)


# Intra-Kernel Zero-Spill Mosaic Decoder Helper (Pure 2D (R, 128) VPU Ops!)


def _decode_chunk_2d(
    w0: jax.Array,  # [R, 128] u32 (replicated across 128 lanes)
    w1: jax.Array,  # [R, 128] u32
    w2: jax.Array,  # [R, 128] u32
    w3: jax.Array,  # [R, 128] u32
    g_local: jax.Array,  # [R, 128] i32 (game index in 0..6 for tile/seat/glob offset)
    *,
    include_seat_glob_in_msh: bool,
    mat_dtype: Any,
    include_chi_geom: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode `R` candidate descriptors strictly on `(R, 128)` tiles (ZERO `i1` reshapes, <= 18 VREGs).

    Returns:
      - `m_sh`: `[R, 128]` `mat_dtype` (shared features cols `0..34`; plus seat `40..67` & glob `72..78`
        when `include_seat_glob_in_msh=True`)
      - `pri_col`: `[R, 128]` `i32` (`g_local*34 + pri` when `valid & pri_ok`, else `-1`)
      - `ed0_col`: `[R, 128]` `i32` (`g_local*34 + rem_f0` when `valid & is_first[0]`, else `-1`)
      - `ed1_col`: `[R, 128]` `i32` (`g_local*34 + rem_f1` when `valid & is_first[1]`, else `-1`)
      - `src_col`: `[R, 128]` `i32` (`g_local*4 + src` when `valid & src_ok`, else `-1`)
      - `m_pri_ok`: `[R, 128]` `i32` (`1` iff `valid & pri_ok`, else `0`)
      - `m_ed0_ok`: `[R, 128]` `i32` (`1` iff `valid & is_first[0]`, else `0`)
      - `m_ed1_ok`: `[R, 128]` `i32` (`1` iff `valid & is_first[1]`, else `0`)
    """
    R = w0.shape[0]
    u32 = jnp.uint32
    cols128 = lax.broadcasted_iota(jnp.int32, (R, 128), 1)
    is_flag_col = (cols128 <= 2) | ((cols128 >= 16) & (cols128 <= 29))
    sh_amt = jnp.where(is_flag_col, cols128, 31).astype(u32)

    # Unpack w0: [valid | kind | src | pri]
    valid = (w0 & u32(0xFF)) != u32(0)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, 12))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < 4
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < 34

    g_tile = g_local * 34
    pri_col = jnp.where(valid & pri_ok, g_tile + raw_pri, -1)
    src_col_rel = jnp.where(valid & src_ok, g_local * 4 + raw_src, -1)
    kind_col = jnp.where(valid, 3 + kind, -1)
    m_pri_ok = (valid & pri_ok).astype(jnp.int32)

    # Start bitmask for cols {0, 1, 2, 16..29}
    fb = u32(1)  # col 0: scorer.b
    fb = fb | ((~pri_ok).astype(u32) << u32(1))  # col 1: null_prim
    fb = fb | ((~src_ok).astype(u32) << u32(2))  # col 2: null_seat
    fb = fb | (src_ok.astype(u32) << u32(20))  # scal[4]: src_ok
    fb = fb | (pri_ok.astype(u32) << u32(21))  # scal[5]: pri_ok

    # Unpack w1: [flag4 | flag5 | flag6 | rem_f0]
    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < 34
    fb = fb | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(16))  # scal[0]
    fb = fb | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(17))  # scal[1]
    fb = fb | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(18))  # scal[2]
    fb = fb | (ro0.astype(u32) << u32(22))  # scal[6]: rem_ok[0]

    # Unpack w2: [rem_f1 | rem_f2 | rem_f3 | rem_r0]
    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < 34
    ro2 = rf2 < 34
    ro3 = rf3 < 34
    rr0 = ro0 & (b11 > 0) & (b11 < 128)
    fb = fb | (ro1.astype(u32) << u32(23))  # scal[7]: rem_ok[1]
    fb = fb | (ro2.astype(u32) << u32(24))  # scal[8]: rem_ok[2]
    fb = fb | (ro3.astype(u32) << u32(25))  # scal[9]: rem_ok[3]
    fb = fb | (rr0.astype(u32) << u32(26))  # scal[10]: rem_r[0]

    # Unpack w3: [rem_r1 | rem_r2 | rem_r3 | flag15]
    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)
    fb = fb | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(19))  # scal[3]: flag15
    fb = fb | (rr1.astype(u32) << u32(27))  # scal[11]: rem_r[1]
    fb = fb | (rr2.astype(u32) << u32(28))  # scal[12]: rem_r[2]
    fb = fb | (rr3.astype(u32) << u32(29))  # scal[13]: rem_r[3]
    fb = jnp.where(valid, fb, u32(0))

    # Exact 4-slot deduplication (matches model.py:648-659 verbatim!)
    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = ro0
    if1 = ro1 & (~e01)
    if2 = ro2 & (~e02) & (~e12)
    if3 = ro3 & (~e03) & (~e13) & (~e23)

    ci0 = e01.astype(jnp.int32) + e02.astype(jnp.int32) + e03.astype(jnp.int32)
    ci1 = e12.astype(jnp.int32) + e13.astype(jnp.int32)
    ci2 = e23.astype(jnp.int32)

    hr0 = rr0 | (e01 & rr1) | (e02 & rr2) | (e03 & rr3)
    hr1 = rr1 | (e12 & rr2) | (e13 & rr3)
    hr2 = rr2 | (e23 & rr3)
    hr3 = rr3

    red_sum = (
        (valid & if0 & hr0).astype(jnp.int32)
        + (valid & if1 & hr1).astype(jnp.int32)
        + (valid & if2 & hr2).astype(jnp.int32)
        + (valid & if3 & hr3).astype(jnp.int32)
    )

    c0_col = jnp.where(valid & if0, 30 + ci0, -1)
    c1_col = jnp.where(valid & if1, 30 + ci1, -1)
    c2_col = jnp.where(valid & if2, 30 + ci2, -1)
    c3_col = jnp.where(valid & if3, 30, -1)

    ed0_col = jnp.where(valid & if0, g_tile + rf0, -1)
    ed1_col = jnp.where(valid & if1, g_tile + rf1, -1)
    m_ed0_ok = (valid & if0).astype(jnp.int32)
    m_ed1_ok = (valid & if1).astype(jnp.int32)

    # Assemble M_sh [R, 128] in exact int32 -> cast ONCE to mat_dtype
    m_sh_i = ((fb >> sh_amt) & u32(1)).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == kind_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c0_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c1_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c2_col).astype(jnp.int32)
    m_sh_i = m_sh_i + (cols128 == c3_col).astype(jnp.int32)
    m_sh_i = m_sh_i + jnp.where(cols128 == 34, red_sum, 0)
    if include_chi_geom:
        chi_p1 = _chi_geom_p1_u32(valid, kind, pri_ok, ro0, ro1, raw_pri, rf0, rf1).astype(
            jnp.int32
        )
        chi_col = jnp.where(chi_p1 > 0, 34 + chi_p1, -1)
        m_sh_i = m_sh_i + (cols128 == chi_col).astype(jnp.int32)
    if include_seat_glob_in_msh:
        seat_col_msh = jnp.where(valid & src_ok, _SHARED_PAD + g_local * 4 + raw_src, -1)
        glob_col_msh = jnp.where(valid, (_SHARED_PAD + 32) + g_local, -1)
        m_sh_i = m_sh_i + (cols128 == seat_col_msh).astype(jnp.int32)
        m_sh_i = m_sh_i + (cols128 == glob_col_msh).astype(jnp.int32)

    return (
        m_sh_i.astype(mat_dtype),
        pri_col,
        ed0_col,
        ed1_col,
        src_col_rel,
        m_pri_ok,
        m_ed0_ok,
        m_ed1_ok,
    )


def _decode_all_k_compact(
    desc_ref,  # VMEM [4, 2*n_sb, 128] u32
    meta_buf,  # VMEM [3, 2*n_sb, 128] u32 (0=fb, 1=cnt_pack, 2=idx_pack)
    *,
    n_sb: int,
    include_chi_geom: bool = False,
) -> None:
    """Decode ALL `n_sb * 256` candidates ONCE directly on `(2*n_sb, 128)` (128x less VPU work, 0 `w2d_buf`).

    Bit layout of the 3 compact `uint32` words stored in `meta_buf`:
      - `word 0` (`fb`):
          bits  0..29 : exact binary `m_sh` flags for cols `0..29`
                        (0=b/valid, 1=null_prim, 2=null_seat, 3..15=kind_emb[0..12], 16..29=scal[0..13])
          bits 30..31 : exact `0` (sentinel for cols `>= 30`; bit 0 == `valid`)
      - `word 1` (`cnt_pack`):
          bits  0..3  : `cnt30` (`0..4`, col 30 = edit_cnt_emb[0])
          bits  4..7  : `cnt31` (`0..2`, col 31 = edit_cnt_emb[1])
          bits  8..11 : `cnt32` (`0..1`, col 32 = edit_cnt_emb[2])
          bits 12..15 : `cnt33` (`0..1`, col 33 = edit_cnt_emb[3])
          bits 16..19 : `red_sum` (`0..4`, col 34 = edit_red_emb)
          bits 20..24 : `src_p1` (`0..28`; 0=invalid/null, 1..28 -> `seat_col = 39 + src_p1` in `40..67`)
          bits 25..31 : exact `0` (so `cnt_pack >> 28 == 0` for non-count columns)
      - `word 2` (`idx_pack`):
          bits  0..7  : `pri_p1` (`0..238`; 0=invalid/null, 1..238 -> tile col `pri_p1 - 1`)
          bits  8..15 : `ed0_p1` (`0..238`; 0=invalid/null, 1..238 -> tile col `ed0_p1 - 1`)
          bits 16..23 : `ed1_p1` (`0..238`; 0=invalid/null, 1..238 -> tile col `ed1_p1 - 1`)
          bits 24..31 : exact `0`
    """
    r_desc = 2 * n_sb
    u32 = jnp.uint32
    row_idx = lax.broadcasted_iota(jnp.int32, (r_desc, 128), 0)
    col_idx = lax.broadcasted_iota(jnp.int32, (r_desc, 128), 1)
    # Row 2*s holds cands 0..127 (games 0..3); row 2*s+1 holds cands 128..255 (games 4..6 + pad 7)
    g_local = ((row_idx & 1) << 2) + (col_idx >> 5)

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    # Unpack w0: [valid | kind | src | pri]
    valid = ((w0 & u32(0xFF)) != u32(0)) & (g_local < _G_SUB)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, 12))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < 4
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < 34

    # Pack all 30 binary cols {0..29} into a single u32 bitmask `fb`
    fb = u32(1)  # col 0: scorer.b (== valid bit!)
    fb = fb | ((~pri_ok).astype(u32) << u32(1))  # col 1: null_prim
    fb = fb | ((~src_ok).astype(u32) << u32(2))  # col 2: null_seat
    fb = fb | (u32(1) << (u32(3) + kind.astype(u32)))  # cols 3..15: kind_emb[0..12]
    fb = fb | (src_ok.astype(u32) << u32(20))  # col 20: scal[4] = src_ok
    fb = fb | (pri_ok.astype(u32) << u32(21))  # col 21: scal[5] = pri_ok

    # Unpack w1: [flag4 | flag5 | flag6 | rem_f0]
    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < 34
    fb = fb | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(16))
    fb = fb | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(17))
    fb = fb | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(18))
    fb = fb | (ro0.astype(u32) << u32(22))

    # Unpack w2: [rem_f1 | rem_f2 | rem_f3 | rem_r0]
    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < 34
    ro2 = rf2 < 34
    ro3 = rf3 < 34
    rr0 = ro0 & (b11 > 0) & (b11 < 128)
    fb = fb | (ro1.astype(u32) << u32(23))
    fb = fb | (ro2.astype(u32) << u32(24))
    fb = fb | (ro3.astype(u32) << u32(25))
    fb = fb | (rr0.astype(u32) << u32(26))

    # Unpack w3: [rem_r1 | rem_r2 | rem_r3 | flag15]
    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)
    fb = fb | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(19))
    fb = fb | (rr1.astype(u32) << u32(27))
    fb = fb | (rr2.astype(u32) << u32(28))
    fb = fb | (rr3.astype(u32) << u32(29))
    fb = jnp.where(valid, fb, u32(0))
    meta_buf[0, :, :] = fb

    # Exact 4-slot deduplication (matches model.py:655-667 verbatim!)
    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = ro0
    if1 = ro1 & (~e01)
    if2 = ro2 & (~e02) & (~e12)
    if3 = ro3 & (~e03) & (~e13) & (~e23)

    ci0 = e01.astype(jnp.int32) + e02.astype(jnp.int32) + e03.astype(jnp.int32)
    ci1 = e12.astype(jnp.int32) + e13.astype(jnp.int32)
    ci2 = e23.astype(jnp.int32)

    hr0 = rr0 | (e01 & rr1) | (e02 & rr2) | (e03 & rr3)
    hr1 = rr1 | (e12 & rr2) | (e13 & rr3)
    hr2 = rr2 | (e23 & rr3)
    hr3 = rr3

    v_if0 = valid & if0
    v_if1 = valid & if1
    v_if2 = valid & if2
    v_if3 = valid & if3

    red_sum = (
        (v_if0 & hr0).astype(u32)
        + (v_if1 & hr1).astype(u32)
        + (v_if2 & hr2).astype(u32)
        + (v_if3 & hr3).astype(u32)
    )
    cnt30 = (
        (v_if0 & (ci0 == 0)).astype(u32)
        + (v_if1 & (ci1 == 0)).astype(u32)
        + (v_if2 & (ci2 == 0)).astype(u32)
        + v_if3.astype(u32)
    )
    cnt31 = (
        (v_if0 & (ci0 == 1)).astype(u32)
        + (v_if1 & (ci1 == 1)).astype(u32)
        + (v_if2 & (ci2 == 1)).astype(u32)
    )
    cnt32 = (v_if0 & (ci0 == 2)).astype(u32) + (v_if1 & (ci1 == 2)).astype(u32)
    cnt33 = (v_if0 & (ci0 == 3)).astype(u32)
    src_p1 = jnp.where(valid & src_ok, (g_local * 4 + raw_src + 1).astype(u32), u32(0))
    meta_buf[1, :, :] = (
        cnt30
        | (cnt31 << u32(4))
        | (cnt32 << u32(8))
        | (cnt33 << u32(12))
        | (red_sum << u32(16))
        | (src_p1 << u32(20))
    )

    g_tile = g_local * 34
    pri_p1 = jnp.where(valid & pri_ok, (g_tile + raw_pri + 1).astype(u32), u32(0))
    ed0_p1 = jnp.where(v_if0, (g_tile + rf0 + 1).astype(u32), u32(0))
    ed1_p1 = jnp.where(v_if1, (g_tile + rf1 + 1).astype(u32), u32(0))
    idx_pack = pri_p1 | (ed0_p1 << u32(8)) | (ed1_p1 << u32(16))
    if include_chi_geom:
        chi_p1 = _chi_geom_p1_u32(valid, kind, pri_ok, ro0, ro1, raw_pri, rf0, rf1)
        idx_pack = idx_pack | (chi_p1 << u32(24))
    meta_buf[2, :, :] = idx_pack


def _expand_all_k_subblock(
    meta_fb_8: jax.Array,  # [8, 128] u32 (1 VREG, covers 4 sub-blocks)
    meta_cnt_8: jax.Array,  # [8, 128] u32
    meta_idx_8: jax.Array,  # [8, 128] u32
    local_sb: int,  # 0..3 (compile-time Python int)
    tr_buf,  # VMEM [2, 3, 128, 128] u32
    tr_slot: int,  # 0 or 1 (ping-pong slot)
    mpri_buf,  # VMEM [slots, 256, 256] mat_dtype
    med_buf,  # VMEM [slots, 256, 256] mat_dtype
    msh_buf,  # VMEM [slots, 256, 128] mat_dtype
    dst_slot: int,  # destination sub-block slot
    *,
    mat_dtype: Any,
    has_v73: bool = False,
) -> None:
    """Expand one 256-candidate sub-block from compact `(8, 128)` metadata via `(128, 128)` XLU transpose.

    Strictly operates on `(64, 128)` VPU tiles (peak <= 16 VREGs, ZERO `w2d_buf`, ZERO `i1` reshapes,
    ZERO `scf.for` fences) so Mosaic overlaps selector generation 100% with sibling sub-block MXU ops.
    """
    u32 = jnp.uint32
    cols128 = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
    cols128_p1 = cols128 + 1
    cols128_p129 = cols128 + 129
    row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
    hi_half = jnp.where(row64 >= 32, 1, 0)
    sh_amt = jnp.where(cols128 <= 29, cols128, 31).astype(u32)
    cnt_shift = jnp.where((cols128 >= 30) & (cols128 <= 34), (cols128 - 30) * 4, 28).astype(u32)

    for h in range(2):
        r_idx = 2 * local_sb + h
        # Proven live-v6e event_gru_vmem.py XLU (128, 128) transpose: zero 1D slices/reshapes!
        tr_buf[tr_slot, 0, :, :] = jnp.swapaxes(
            jnp.broadcast_to(meta_fb_8[r_idx : r_idx + 1, :], (128, 128)), 0, 1
        )
        tr_buf[tr_slot, 1, :, :] = jnp.swapaxes(
            jnp.broadcast_to(meta_cnt_8[r_idx : r_idx + 1, :], (128, 128)), 0, 1
        )
        tr_buf[tr_slot, 2, :, :] = jnp.swapaxes(
            jnp.broadcast_to(meta_idx_8[r_idx : r_idx + 1, :], (128, 128)), 0, 1
        )

        for q in range(2):
            tr_off = q * 64
            row_off = h * 128 + tr_off
            g_col = (_SHARED_PAD + 32 + h * 4 + q * 2) + hi_half

            # 1. Assemble M_sh [64, 128] (cols 0..29 from fb, 30..34 + seat from cnt_pack, glob/hero from bit 0)
            fb_64 = tr_buf[tr_slot, 0, tr_off : tr_off + 64, :]
            val_i = (fb_64 & u32(1)).astype(jnp.int32)
            m_i = ((fb_64 >> sh_amt) & u32(1)).astype(jnp.int32)
            m_i = m_i + jnp.where(cols128 == g_col, val_i, 0)
            if has_v73:
                m_i = m_i + jnp.where(cols128 == (g_col + 8), val_i, 0)

            cnt_64 = tr_buf[tr_slot, 1, tr_off : tr_off + 64, :]
            m_i = m_i + ((cnt_64 >> cnt_shift) & u32(0xF)).astype(jnp.int32)
            src_p1 = ((cnt_64 >> u32(20)) & u32(0x1F)).astype(jnp.int32)
            seat_col = jnp.where(src_p1 > 0, (_SHARED_PAD - 1) + src_p1, -1)
            m_i = m_i + (cols128 == seat_col).astype(jnp.int32)

            idx_64 = tr_buf[tr_slot, 2, tr_off : tr_off + 64, :]
            if has_v73:
                chi_p1 = ((idx_64 >> u32(24)) & u32(3)).astype(jnp.int32)
                chi_col = jnp.where(chi_p1 > 0, 34 + chi_p1, -1)
                m_i = m_i + (cols128 == chi_col).astype(jnp.int32)
            msh_buf[dst_slot, row_off : row_off + 64, :] = m_i.astype(mat_dtype)

            # 2. Assemble M_pri & M_ed [64, 256] in two (64, 128) halves (<= 16 VREGs; ed0/ed1 disjoint!)
            pri_p1 = (idx_64 & u32(0xFF)).astype(jnp.int32)
            mpri_buf[dst_slot, row_off : row_off + 64, 0:128] = (cols128_p1 == pri_p1).astype(
                mat_dtype
            )
            mpri_buf[dst_slot, row_off : row_off + 64, 128:256] = (cols128_p129 == pri_p1).astype(
                mat_dtype
            )

            ed0_p1 = ((idx_64 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
            e0_lo = cols128_p1 == ed0_p1
            e0_hi = cols128_p129 == ed0_p1
            ed1_p1 = ((idx_64 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
            med_buf[dst_slot, row_off : row_off + 64, 0:128] = (
                e0_lo | (cols128_p1 == ed1_p1)
            ).astype(mat_dtype)
            med_buf[dst_slot, row_off : row_off + 64, 128:256] = (
                e0_hi | (cols128_p129 == ed1_p1)
            ).astype(mat_dtype)


def _silu_l1_fwd_sb_64(
    a_ref,
    a_slot: int | None,
    h1_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
    overwrite_a_with_dsilu: bool = False,
) -> None:
    """Zero-spill `(64, 128)` Layer-1 SiLU Fwd across one 256-row sub-block (`<= 24` VREGs).

    When `overwrite_a_with_dsilu=True` (Bwd remat), reuses `sig_a` immediately to overwrite
    `a_ref` in-place with `dsilu(a)` — cutting Bwd Layer-1 SFU `exp`/`div` ops to ZERO!
    """
    for q in range(0, 256, 64):
        r_dst = r0 + q
        for c in range(0, W, 128):
            a_qc = (
                a_ref[a_slot, q : q + 64, c : c + 128]
                if a_slot is not None
                else a_ref[r_dst : r_dst + 64, c : c + 128]
            )
            if overwrite_a_with_dsilu:
                sig_a = jax.nn.sigmoid(a_qc)
                h1_ref[r_dst : r_dst + 64, c : c + 128] = (a_qc * sig_a).astype(mat_dtype)
                a_ref[r_dst : r_dst + 64, c : c + 128] = sig_a * (1.0 + a_qc * (1.0 - sig_a))
            else:
                h1_ref[r_dst : r_dst + 64, c : c + 128] = jax.nn.silu(a_qc).astype(mat_dtype)


def _silu_l2_fwd_all_64(
    mid_ref,
    h1_ref,
    bmid_ref,
    h2_ref,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    h2_col_offset: int = 0,
    dsilu_out_ref: Any = None,
    r_step: int = 64,
) -> None:
    """Zero-spill `(r_step<=64, 128)` Layer-2 Residual + Bias + SiLU Fwd (`c` outer -> `bm_c` = 1 VREG).

    When `dsilu_out_ref` is provided (Bwd remat), caches `dsilu(v)` directly into the already-
    allocated `dh1_mm_buf` — eliminating all `exp`/`div` and `v` recomputation in Layer-2 Bwd!
    """
    assert N % r_step == 0 and r_step % 8 == 0
    n_sub8 = r_step // 8
    for c in range(0, W, 128):
        bm_c = bmid_ref[:, c : c + 128][None, :, :]
        c_dst = h2_col_offset + c
        for r in range(0, N, r_step):
            mm_c = mid_ref[r : r + r_step, c : c + 128].astype(jnp.float32)
            h1_c = h1_ref[r : r + r_step, c : c + 128].astype(jnp.float32)
            v_c = ((mm_c + h1_c).reshape(n_sub8, 8, 128) + bm_c).reshape(r_step, 128)
            if dsilu_out_ref is not None:
                sig_v = jax.nn.sigmoid(v_c)
                h2_ref[r : r + r_step, c_dst : c_dst + 128] = (v_c * sig_v).astype(mat_dtype)
                dsilu_out_ref[r : r + r_step, c : c + 128] = sig_v * (1.0 + v_c * (1.0 - sig_v))
            else:
                h2_ref[r : r + r_step, c_dst : c_dst + 128] = jax.nn.silu(v_c).astype(mat_dtype)


def _silu_l2_bwd_cached_64(
    dv_f_ref,
    dsilu_v_ref,
    dv_m_ref,
    dbmid_acc,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    r_step: int = 64,
) -> None:
    """Zero-spill, zero-SFU `(r_step<=64, 128)` Layer-2 SiLU Bwd using cached `dsilu(v)` (`<= 17` VREGs, 1 RMW/tile!)."""
    assert N % r_step == 0 and r_step % 8 == 0
    n_sub8 = r_step // 8
    for c in range(0, W, 128):
        db_c = jnp.zeros((8, 128), dtype=jnp.float32)
        for r in range(0, N, r_step):
            dv_c = dv_f_ref[r : r + r_step, c : c + 128] * dsilu_v_ref[r : r + r_step, c : c + 128]
            dv_f_ref[r : r + r_step, c : c + 128] = dv_c
            dv_m_ref[r : r + r_step, c : c + 128] = dv_c.astype(mat_dtype)
            db_c = db_c + jnp.sum(dv_c.reshape(n_sub8, 8, 128), axis=0)
        dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + db_c


def _silu_l1_bwd_cached_sb_64(
    dh1_mm_ref,
    dv_f_ref,
    dsilu_a_ref,
    da_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-1 residual-skip + SiLU Bwd using cached `dsilu(a)` (`<= 16` VREGs)."""
    for q in range(0, 256, 64):
        r_abs = r0 + q
        for c in range(0, W, 128):
            dh1_c = (
                dh1_mm_ref[r_abs : r_abs + 64, c : c + 128]
                + dv_f_ref[r_abs : r_abs + 64, c : c + 128]
            )
            da_c = dh1_c * dsilu_a_ref[r_abs : r_abs + 64, c : c + 128]
            da_ref[r_abs : r_abs + 64, c : c + 128] = da_c.astype(mat_dtype)


# Kernel 1: Wave-8.5 SOL 7-Game-Packed All-K EditScorer (Fwd + Custom VJP Bwd)


def _edit_scorer_all_k_fwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, n_sb*256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, n_sb*32, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, n_sb*8, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 2*n_sb, 128] u32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype (stacked [w_tp; w_te])
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_40: jax.Array,  # [40, W] mat_dtype
    w_head_8: jax.Array,  # [head_ch_pad, W] mat_dtype (8 default, 24 for qboost4)
    *,
    n_sb: int = _SB_PER_TILE_K,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, n_sb*8, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_sb*256, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
    head_ch_pad: int = _HEAD_CH_PAD,
) -> jax.Array:
    n_tiles, N, W = tiles_pad.shape
    assert N == n_sb * 256, f"Expected N={n_sb * 256}, got {N}"
    assert head_ch_pad in (_HEAD_CH_PAD, _HEAD_CH_PAD_QB4), (
        f"Expected head_ch_pad in ({_HEAD_CH_PAD}, {_HEAD_CH_PAD_QB4}), got {head_ch_pad}"
    )
    assert w_head_8.shape == (head_ch_pad, W), (
        f"w_head shape {w_head_8.shape} != {(head_ch_pad, W)}"
    )
    has_v73 = hero_pad is not None
    r_desc = 2 * n_sb
    n_seats = n_sb * 32
    n_glob = n_sb * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: guarantees ZERO mixed F32 x BF16 tpu.matmul even on direct calls!
    w_tpe = w_tpe.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_40 = shared_40.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
        idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mpri_sub = refs[idx]
        idx += 1
        med_sub = refs[idx]
        idx += 1
        msh_sub = refs[idx]
        idx += 1
        s128_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sp_buf = refs[idx]
        idx += 1
        gp_buf = refs[idx]
        idx += 1
        hp_buf = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]

        # 1. Fused [N, W] @ [2*W, W]^T tile projection (100% MXU width fill!) || 1-shot compact decode
        tpe_buf[...] = lax.dot_general(
            tiles_ref[...], wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact(desc_ref, meta_buf, n_sb=n_sb, include_chi_geom=has_v73)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            hp_buf[...] = lax.dot_general(
                hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # Pre-populate invariant rows of ping-pong s128_buf ([0:40]=shared, [80/88:128]=0) ONCE per tile
        sh40 = sh_ref[...]
        z_off = _SHARED_PAD + (48 if has_v73 else 40)
        z_tail = jnp.zeros((128 - z_off, W), dtype=mat_dtype)
        for slot_i in range(2):
            s128_buf[slot_i, 0:_SHARED_PAD, :] = sh40
            s128_buf[slot_i, z_off:128, :] = z_tail

        # 2. Software-pipelined Python-unrolled sub-blocks (ZERO scf.for fences, 100% VPU/XLU || MXU!)
        meta_fb_8 = meta_buf[0, 0:8, :]
        meta_cnt_8 = meta_buf[1, 0:8, :]
        meta_idx_8 = meta_buf[2, 0:8, :]
        _expand_all_k_subblock(
            meta_fb_8,
            meta_cnt_8,
            meta_idx_8,
            0,
            tr_buf,
            0,
            mpri_sub,
            med_sub,
            msh_sub,
            0,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sb):
            slot = s & 1
            r0 = s * 256
            s128_buf[slot, _SHARED_PAD : _SHARED_PAD + 32, :] = sp_buf[s * 32 : s * 32 + 32, :]
            s128_buf[slot, _SHARED_PAD + 32 : _SHARED_PAD + 40, :] = gp_buf[s * 8 : s * 8 + 8, :]
            if has_v73:
                s128_buf[slot, _SHARED_PAD + 40 : _SHARED_PAD + 48, :] = hp_buf[
                    s * 8 : s * 8 + 8, :
                ]

            a_s = lax.dot_general(
                mpri_sub[slot, :, :],
                tpe_buf[r0 : r0 + 256, 0:W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                med_sub[slot, :, :],
                tpe_buf[r0 : r0 + 256, W : 2 * W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                msh_sub[slot, :, :], s128_buf[slot, :, :], (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_s = a_s + lax.dot_general(
                    cf_ref[r0 : r0 + 256, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
            a_sub_buf[slot, :, :] = a_s

            # Overlap sub-block s+1 selector expansion (XLU/VPU) with sub-block s MXU matmuls!
            if s + 1 < n_sb:
                ns = s + 1
                if ns == 4:
                    meta_fb_8 = meta_buf[0, 8:16, :]
                    meta_cnt_8 = meta_buf[1, 8:16, :]
                    meta_idx_8 = meta_buf[2, 8:16, :]
                ns_slot = ns & 1
                _expand_all_k_subblock(
                    meta_fb_8,
                    meta_cnt_8,
                    meta_idx_8,
                    ns & 3,
                    tr_buf,
                    ns_slot,
                    mpri_sub,
                    med_sub,
                    msh_sub,
                    ns_slot,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_64(a_sub_buf, slot, h1_buf, r0, W=W, mat_dtype=mat_dtype)

        # 3. Batched Layer-2 MLP (reuses dead tpe_buf[:, 0:W] for mid and tpe_buf[:, W:2*W] for h2!)
        tpe_buf[:, 0:W] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(
            tpe_buf, h1_buf, bmid_ref, tpe_buf, N=N, W=W, mat_dtype=mat_dtype, h2_col_offset=W
        )

        # 4. Head Projection: pure mat_dtype [8, W] @ [N, W]^T -> [8, N] f32
        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(
            whead_v, tpe_buf[:, W : 2 * W], (((1,), (1,)), ((), ())), **dot_kw
        )

    in_specs: list[Any] = [
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, N, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, r_desc, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, w_tpe, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((head_ch_pad, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_40, w_head_8])

    scratch_list: list[Any] = [
        pltpu.VMEM((3, r_desc, 128), jnp.uint32),  # meta_buf (12-24 KiB)
        pltpu.VMEM((2, 3, 128, 128), jnp.uint32),  # tr_buf (0.375 MiB ping-pong)
        pltpu.VMEM((2, 256, 256), mat_dtype),  # mpri_sub (0.25 MiB ping-pong)
        pltpu.VMEM((2, 256, 256), mat_dtype),  # med_sub (0.25 MiB ping-pong)
        pltpu.VMEM((2, 256, 128), mat_dtype),  # msh_sub (0.125 MiB ping-pong)
        pltpu.VMEM((2, 128, W), mat_dtype),  # s128_buf (0.19 MiB ping-pong)
        pltpu.VMEM((N, 2 * W), mat_dtype),  # tpe_buf -> reused for [mid | h2]!
        pltpu.VMEM((n_seats, W), mat_dtype),  # sp_buf
        pltpu.VMEM((n_glob, W), mat_dtype),  # gp_buf
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((n_glob, W), mat_dtype))  # hp_buf
    scratch_list.extend(
        [
            pltpu.VMEM((2, 256, W), jnp.float32),  # a_sub_buf (0.75 MiB ping-pong)
            pltpu.VMEM((N, W), mat_dtype),  # h1_buf
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    k_name = (
        "edit_scorer_all_k_vmem_fwd"
        if head_ch_pad == _HEAD_CH_PAD
        else "edit_scorer_all_k_qb4_vmem_fwd"
    )
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, head_ch_pad, N), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, head_ch_pad, N), lambda bi: (bi, 0, 0)),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name=k_name,
    )(*in_args)


def _edit_scorer_all_k_bwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, n_sb*256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, n_sb*32, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, n_sb*8, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 2*n_sb, 128] u32
    dy_8xn: jax.Array,  # [n_tiles, 8, n_sb*256] f32 (zeroed on invalid/padded slots!)
    w_tpe: jax.Array,  # [2*W, W] mat_dtype (stacked [w_tp; w_te])
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_40: jax.Array,  # [40, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sb: int = _SB_PER_TILE_K,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, n_sb*8, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_sb*256, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_tiles, N, W = tiles_pad.shape
    assert N == n_sb * 256, f"Expected N={n_sb * 256}, got {N}"
    has_v73 = hero_pad is not None
    r_desc = 2 * n_sb
    n_seats = n_sb * 32
    n_glob = n_sb * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: guarantees ZERO mixed F32 x BF16 tpu.matmul even on direct calls!
    w_tpe = w_tpe.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_40 = shared_40.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _bwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
        idx += 1
        dy_ref = refs[idx]
        idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1

        dtiles_out = refs[idx]
        idx += 1
        dseats_out = refs[idx]
        idx += 1
        dglob_out = refs[idx]
        idx += 1
        dhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwtpe_out = refs[idx]
        idx += 1
        dwseat_out = refs[idx]
        idx += 1
        dwglob_out = refs[idx]
        idx += 1
        dwhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        # Global FP32 dW accumulators
        dwtpe_acc = refs[idx]
        idx += 1
        dwseat_acc = refs[idx]
        idx += 1
        dwglob_acc = refs[idx]
        idx += 1
        dwhero_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
        idx += 1

        # Per-tile VMEM working buffers
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mpri_buf = refs[idx]
        idx += 1
        med_buf = refs[idx]
        idx += 1
        msh_buf = refs[idx]
        idx += 1
        s128_buf = refs[idx]
        idx += 1
        s128_f_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sp_buf = refs[idx]
        idx += 1
        gp_buf = refs[idx]
        idx += 1
        a_all_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        mid_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dv_f_buf = refs[idx]
        idx += 1
        dh1_mm_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            if has_v73:
                dwhero_acc[...] = z_ww
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((_SHARED_PAD, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        # 1. Selective VMEM Remat (fused w_tpe + compact decode + software-pipelined selectors || MXU!)
        tpe_buf[...] = lax.dot_general(
            tiles_ref[...], wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact(desc_ref, meta_buf, n_sb=n_sb, include_chi_geom=has_v73)
        sp_buf[...] = lax.dot_general(
            seats_ref[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        gp_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            # Stage hero_proj in dead mid_buf[0:n_glob, :] (0 extra scratch VMEM!)
            mid_buf[0:n_glob, :] = lax.dot_general(
                hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        sh40 = sh_ref[...]
        z_off = _SHARED_PAD + (48 if has_v73 else 40)
        z_tail = jnp.zeros((128 - z_off, W), dtype=mat_dtype)
        for slot_i in range(2):
            s128_buf[slot_i, 0:_SHARED_PAD, :] = sh40
            s128_buf[slot_i, z_off:128, :] = z_tail

        meta_fb_8 = meta_buf[0, 0:8, :]
        meta_cnt_8 = meta_buf[1, 0:8, :]
        meta_idx_8 = meta_buf[2, 0:8, :]
        _expand_all_k_subblock(
            meta_fb_8,
            meta_cnt_8,
            meta_idx_8,
            0,
            tr_buf,
            0,
            mpri_buf,
            med_buf,
            msh_buf,
            0,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sb):
            slot = s & 1
            r0 = s * 256
            s128_buf[slot, _SHARED_PAD : _SHARED_PAD + 32, :] = sp_buf[s * 32 : s * 32 + 32, :]
            s128_buf[slot, _SHARED_PAD + 32 : _SHARED_PAD + 40, :] = gp_buf[s * 8 : s * 8 + 8, :]
            if has_v73:
                s128_buf[slot, _SHARED_PAD + 40 : _SHARED_PAD + 48, :] = mid_buf[
                    s * 8 : s * 8 + 8, :
                ]

            a_s = lax.dot_general(
                mpri_buf[s, :, :], tpe_buf[r0 : r0 + 256, 0:W], (((1,), (0,)), ((), ())), **dot_kw
            )
            a_s = a_s + lax.dot_general(
                med_buf[s, :, :],
                tpe_buf[r0 : r0 + 256, W : 2 * W],
                (((1,), (0,)), ((), ())),
                **dot_kw,
            )
            a_s = a_s + lax.dot_general(
                msh_buf[s, :, :], s128_buf[slot, :, :], (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_s = a_s + lax.dot_general(
                    cf_ref[r0 : r0 + 256, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
            a_all_buf[r0 : r0 + 256, :] = a_s

            if s + 1 < n_sb:
                ns = s + 1
                if ns == 4:
                    meta_fb_8 = meta_buf[0, 8:16, :]
                    meta_cnt_8 = meta_buf[1, 8:16, :]
                    meta_idx_8 = meta_buf[2, 8:16, :]
                _expand_all_k_subblock(
                    meta_fb_8,
                    meta_cnt_8,
                    meta_idx_8,
                    ns & 3,
                    tr_buf,
                    ns & 1,
                    mpri_buf,
                    med_buf,
                    msh_buf,
                    ns,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_64(
                a_all_buf, None, h1_buf, r0, W=W, mat_dtype=mat_dtype, overwrite_a_with_dsilu=True
            )

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        # Cache dsilu(v) into unused dh1_mm_buf -> eliminates 100% of L2 Bwd exp/div & v-recompute!
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=N,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_mm_buf,
        )

        # 2. Backprop Head (pure mat_dtype whead_v!) -> dwhead_acc + ONE [8, N] @ [8, W] dh2 GEMM
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, N]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(
            dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw
        )  # [N, W] f32

        # Zero-spill, zero-SFU (64, 128) L2 SiLU Bwd using cached dsilu(v) in dh1_mm_buf!
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_mm_buf, h2_buf, dbmid_acc, N=N, W=W, mat_dtype=mat_dtype
        )

        # 3. Backprop L2 GEMM (dw_mid + ONE WS-256 [N, W] @ [W, W] dh1_mm GEMM; overwrites dead dsilu(v)!)
        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_mm_buf[...] = lax.dot_general(
            h2_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 4. Software-pipelined zero-SFU L1 SiLU Bwd (VPU) || 7-Game MXU Scatter-Add!
        _silu_l1_bwd_cached_sb_64(
            dh1_mm_buf, dv_f_buf, a_all_buf, mid_buf, 0, W=W, mat_dtype=mat_dtype
        )
        for s in range(n_sb):
            r0 = s * 256
            da_s = mid_buf[r0 : r0 + 256, :]
            tpe_buf[r0 : r0 + 256, 0:W] = lax.dot_general(
                mpri_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            tpe_buf[r0 : r0 + 256, W : 2 * W] = lax.dot_general(
                med_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            s128_f_buf[...] = lax.dot_general(
                msh_buf[s, :, :], da_s, (((0,), (0,)), ((), ())), **dot_kw
            )
            for c in range(0, W, 128):
                dsh_acc[:, c : c + 128] = (
                    dsh_acc[:, c : c + 128] + s128_f_buf[0:_SHARED_PAD, c : c + 128]
                )
            sp_buf[s * 32 : s * 32 + 32, :] = s128_f_buf[_SHARED_PAD : _SHARED_PAD + 32, :].astype(
                mat_dtype
            )
            gp_buf[s * 8 : s * 8 + 8, :] = s128_f_buf[
                _SHARED_PAD + 32 : _SHARED_PAD + 40, :
            ].astype(mat_dtype)
            if has_v73:
                # Stage d_hero_proj in dead h2_buf[0:n_glob, :] (0 extra scratch VMEM!)
                h2_buf[s * 8 : s * 8 + 8, :] = s128_f_buf[
                    _SHARED_PAD + 40 : _SHARED_PAD + 48, :
                ].astype(mat_dtype)

            # Overlap sub-block s+1 L1 SiLU Bwd (VPU) with sub-block s Scatter-Add (MXU)!
            if s + 1 < n_sb:
                _silu_l1_bwd_cached_sb_64(
                    dh1_mm_buf,
                    dv_f_buf,
                    a_all_buf,
                    mid_buf,
                    (s + 1) * 256,
                    W=W,
                    mat_dtype=mat_dtype,
                )

        if has_v73:
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # 5. Backprop Token Projections: FUSED [2*W, N] @ [N, W] dwtpe + ONE-GEMM [N, 2*W] @ [2*W, W] dtiles!
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], tiles_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            sp_buf[...], seats_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            gp_buf[...], glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                h2_buf[0:n_glob, :], hero_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        dtiles_out[...] = lax.dot_general(
            tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dseats_out[...] = lax.dot_general(
            sp_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(
            gp_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            dhero_out[...] = lax.dot_general(
                h2_buf[0:n_glob, :], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            if has_v73:
                dwhero_out[...] = dwhero_acc[...]
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, N, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, r_desc, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((None, _HEAD_CH_PAD, N), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, dy_8xn, w_tpe, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_40, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_tiles, N, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, n_seats, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, n_glob, W), mat_dtype),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((None, N, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_seats, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((n_tiles, n_glob, W), mat_dtype))
        out_specs_list.append(pl.BlockSpec((None, n_glob, W), lambda bi: (bi, 0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    if has_v73:
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((W, W), jnp.float32),
                jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32),
            ]
        )
        out_specs_list.extend(
            [
                pl.BlockSpec((W, W), lambda bi: (0, 0)),
                pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)),
            ]
        )
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((_SHARED_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((2 * W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
    ]
    if has_v73:
        scratch_list.extend(
            [
                pltpu.VMEM((W, W), jnp.float32),  # dwhero_acc
                pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32),  # dwcf_acc
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((_SHARED_PAD, W), jnp.float32),
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
            pltpu.VMEM((3, r_desc, 128), jnp.uint32),  # meta_buf (12-24 KiB)
            pltpu.VMEM((2, 3, 128, 128), jnp.uint32),  # tr_buf (0.375 MiB ping-pong)
            pltpu.VMEM((n_sb, 256, 256), mat_dtype),  # mpri_buf
            pltpu.VMEM((n_sb, 256, 256), mat_dtype),  # med_buf
            pltpu.VMEM((n_sb, 256, 128), mat_dtype),  # msh_buf
            pltpu.VMEM((2, 128, W), mat_dtype),  # s128_buf (0.19 MiB ping-pong)
            pltpu.VMEM((128, W), jnp.float32),  # s128_f_buf (0.19 MiB)
            pltpu.VMEM((N, 2 * W), mat_dtype),  # tpe_buf ([tp|te] -> [dtp|dte])
            pltpu.VMEM((n_seats, W), mat_dtype),  # sp_buf
            pltpu.VMEM((n_glob, W), mat_dtype),  # gp_buf
            pltpu.VMEM((N, W), jnp.float32),  # a_all_buf
            pltpu.VMEM((N, W), mat_dtype),  # h1_buf
            pltpu.VMEM((N, W), mat_dtype),  # mid_buf (-> da)
            pltpu.VMEM((N, W), mat_dtype),  # h2_buf (-> dv_m -> dhp)
            pltpu.VMEM((N, W), jnp.float32),  # dv_f_buf (dh2 -> dv_f)
            pltpu.VMEM((N, W), jnp.float32),  # dh1_mm_buf
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_all_k_vmem_bwd",
    )(*in_args)


def _make_all_k_core_op(
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
    n_sb: int = _SB_PER_TILE_K,
    has_v73: bool = False,
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    bg = n_sb * _G_SUB

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            encoded: jax.Array,  # [B, 39, W]
            desc_bk: jax.Array,  # [B, 32, 16] i8
            valid_bk: jax.Array,  # [B, 32] bool
            w_tp: jax.Array,  # [W, W]
            w_te: jax.Array,  # [W, W]
            w_seat: jax.Array,  # [W, W]
            w_glob: jax.Array,  # [W, W]
            w_mid: jax.Array,  # [W, W]
            b_mid: jax.Array,  # [W]
            shared_40: jax.Array,  # [40, W]
            w_head_8: jax.Array,  # [8, W]
        ) -> tuple[jax.Array, jax.Array]:
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + bg - 1) // bg
            tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
            desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            out_8 = _edit_scorer_all_k_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tpe_m,
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                shared_40.astype(mat_dtype),
                w_head_8.astype(mat_dtype),
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_all_k(out_8, B, n_sb=n_sb)

        def _fwd(
            encoded,
            desc_bk,
            valid_bk,
            w_tp,
            w_te,
            w_seat,
            w_glob,
            w_mid,
            b_mid,
            shared_40,
            w_head_8,
        ):
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + bg - 1) // bg
            tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
            desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_seat_m = w_seat.astype(mat_dtype)
            w_glob_m = w_glob.astype(mat_dtype)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_m = shared_40.astype(mat_dtype)
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_all_k_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (encoded, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_all_k(out_8, B, n_sb=n_sb), res

        def _bwd(res, g_outs):
            (
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            B = valid_bk.shape[0]
            n_tiles, _, W = tiles_p.shape
            dy_8 = _pack_dy_all_k(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sb=n_sb)
            (
                d_tiles_p,
                d_seats_p,
                d_glob_p,
                dw_tpe,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh40,
                dw_head8,
            ) = _edit_scorer_all_k_bwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                dy_8,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            d_enc = _unpack_d_encoded_all_k(d_tiles_p, d_seats_p, d_glob_p, B, n_sb=n_sb)
            dw_tp = dw_tpe[0:W, :]
            dw_te = dw_tpe[W : 2 * W, :]
            db_mid = jnp.sum(db_mid_8, axis=0)
            raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
            return (typed[0], None, None, *typed[1:])

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        encoded: jax.Array,  # [B, 39, W]
        desc_bk: jax.Array,  # [B, 32, 16] i8
        valid_bk: jax.Array,  # [B, 32] bool
        cand_feat_bk: jax.Array,  # [B, 32, 16] bf16/u16/f32
        w_tp: jax.Array,  # [W, W]
        w_te: jax.Array,  # [W, W]
        w_seat: jax.Array,  # [W, W]
        w_glob: jax.Array,  # [W, W]
        w_hero: jax.Array,  # [W, W]
        w_cand_feat: jax.Array,  # [W, 16]
        w_mid: jax.Array,  # [W, W]
        b_mid: jax.Array,  # [W]
        shared_40: jax.Array,  # [40, W]
        w_head_8: jax.Array,  # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + bg - 1) // bg
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tpe_m,
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            shared_40.astype(mat_dtype),
            w_head_8.astype(mat_dtype),
            n_sb=n_sb,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_all_k(out_8, B, n_sb=n_sb)

    def _fwd_v73(
        encoded,
        desc_bk,
        valid_bk,
        cand_feat_bk,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_hero,
        w_cand_feat,
        w_mid,
        b_mid,
        shared_40,
        w_head_8,
    ):
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + bg - 1) // bg
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_hero_m = w_hero.astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_m = shared_40.astype(mat_dtype)
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            n_sb=n_sb,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                encoded,
                w_tp,
                w_te,
                w_seat,
                w_glob,
                w_hero,
                w_cand_feat,
                w_mid,
                b_mid,
                shared_40,
                w_head_8,
            )
        )
        res = (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
            valid_bk,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_all_k(out_8, B, n_sb=n_sb), res

    def _bwd_v73(res, g_outs):
        (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
            valid_bk,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        B = valid_bk.shape[0]
        n_tiles, _, W = tiles_p.shape
        dy_8 = _pack_dy_all_k(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sb=n_sb)
        (
            d_tiles_p,
            d_seats_p,
            d_glob_p,
            d_hero_p,
            dw_tpe,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh40,
            dw_head8,
        ) = _edit_scorer_all_k_bwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            dy_8,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            n_sb=n_sb,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        d_enc = _unpack_d_encoded_all_k(
            d_tiles_p, d_seats_p, d_glob_p, B, n_sb=n_sb, d_hero=d_hero_p
        )
        dw_tp = dw_tpe[0:W, :]
        dw_te = dw_tpe[W : 2 * W, :]
        db_mid = jnp.sum(db_mid_8, axis=0)
        raw_grads = (
            d_enc,
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid,
            d_sh40,
            dw_head8,
        )
        typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
        return (typed[0], None, None, None, *typed[1:])

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


def _pack_desc_all_k_sb(
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    n_tiles: int,
    *,
    n_sub: int,
    desc_u32: jax.Array | None = None,
) -> jax.Array:
    """Contiguously pack `desc_bk [orig_B, 32, 16]` i8 (or direct `desc_u32 [orig_B, 32, 4]` u32) + `valid_bk` -> `[n_tiles, 4, r_desc_pad, 128]` u32."""
    if desc_u32 is not None:
        assert desc_u32.ndim == 3 and desc_u32.shape[1:] == (_K_MAX, 4), (
            f"Expected desc_u32 shape (B, {_K_MAX}, 4), got {desc_u32.shape}"
        )
        orig_B = desc_u32.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_from_u32(desc_u32, valid_bk)
    else:
        assert desc_bk is not None, "_pack_desc_all_k_sb requires desc_bk or desc_u32."
        orig_B = desc_bk.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_u32(desc_bk, valid_bk)
    b_pad = n_tiles * n_sub * _G_SUB_SB
    n_cand = n_sub * _G_SUB_SB * _K_MAX
    r_desc_raw = (n_cand + 127) // 128
    r_desc_pad = ((r_desc_raw + 7) // 8) * 8
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, orig_B, 32] u32
    if b_pad > orig_B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - orig_B), (0, 0)), constant_values=jnp.uint32(0))
    w_all = w_all.reshape(4, n_tiles, n_cand)
    pad_c = r_desc_pad * 128 - n_cand
    if pad_c > 0:
        w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, pad_c)), constant_values=jnp.uint32(0))
    return jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, r_desc_pad, 128)


def _pack_desc_all_k_sb_auto(
    desc_in: jax.Array, valid_bk: jax.Array, n_tiles: int, *, n_sub: int
) -> jax.Array:
    """Dispatch `_pack_desc_all_k_sb` on static input shape/dtype (`u32 [B,32,4]` vs `i8 [B,32,16]`)."""
    if desc_in.dtype == jnp.uint32 and desc_in.ndim == 3 and desc_in.shape[-1] == 4:
        return _pack_desc_all_k_sb(None, valid_bk, n_tiles, n_sub=n_sub, desc_u32=desc_in)
    return _pack_desc_all_k_sb(desc_in, valid_bk, n_tiles, n_sub=n_sub)


def _unpack_head_out_all_k_sb(
    out_8xn: jax.Array, orig_B: int, *, n_sub: int
) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, N_out]` f32 -> `(raw_out [orig_B, 32], q_rk4_raw [orig_B, 32, 4])`."""
    n_tiles = out_8xn.shape[0]
    bg = n_sub * _G_SUB_SB
    n_cand = bg * _K_MAX
    b_pad = n_tiles * bg
    trimmed = out_8xn[:, :, :n_cand].reshape(n_tiles, _HEAD_CH_PAD, bg, _K_MAX)
    raw_out = trimmed[:, 0, :, :].reshape(b_pad, _K_MAX)[:orig_B, :]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :], 1, -1).reshape(b_pad, _K_MAX, 4)[:orig_B, :, :]
    return raw_out, q_rk4


def _unpack_head_out_all_k_sb_qb4(
    out_24xn: jax.Array, orig_B: int, *, n_sub: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Unpack `[n_tiles, 24, N_out]` f32 -> `(raw_out [orig_B, 32], q_rk4 [orig_B, 32, 4], q_opp [orig_B, 32, 3, 4])`."""
    n_tiles = out_24xn.shape[0]
    bg = n_sub * _G_SUB_SB
    n_cand = bg * _K_MAX
    b_pad = n_tiles * bg
    trimmed = out_24xn[:, :, :n_cand].reshape(n_tiles, _HEAD_CH_PAD_QB4, bg, _K_MAX)
    raw_out = trimmed[:, 0, :, :].reshape(b_pad, _K_MAX)[:orig_B, :]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :], 1, -1).reshape(b_pad, _K_MAX, 4)[:orig_B, :, :]
    q_opp_rk4 = jnp.moveaxis(trimmed[:, 5:17, :, :], 1, -1).reshape(b_pad, _K_MAX, 3, 4)[
        :orig_B, :, :, :
    ]
    return raw_out, q_rk4, q_opp_rk4


def _pack_dy_all_k_sb(
    d_raw_out: jax.Array,  # [orig_B, 32] f32
    d_q_rk4: jax.Array,  # [orig_B, 32, 4] f32
    valid_bk: jax.Array,  # [orig_B, 32] bool
    n_tiles: int,
    *,
    n_sub: int,
) -> jax.Array:
    """Pack `(d_raw_out [orig_B, 32], d_q_rk4 [orig_B, 32, 4])` masked by `valid_bk` -> `[n_tiles, 8, N_out]`."""
    orig_B = d_raw_out.shape[0]
    bg = n_sub * _G_SUB_SB
    n_cand = bg * _K_MAX
    n_out = ((n_cand + 127) // 128) * 128
    b_pad = n_tiles * bg
    vf = valid_bk.astype(jnp.float32)
    ch0 = (d_raw_out.astype(jnp.float32) * vf)[:, None, :]
    ch14 = jnp.moveaxis(d_q_rk4.astype(jnp.float32) * vf[..., None], -1, 1)
    ch57 = jnp.zeros((orig_B, 3, _K_MAX), dtype=jnp.float32)
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)  # [orig_B, 8, 32]
    if b_pad > orig_B:
        dy8 = jnp.pad(dy8, ((0, b_pad - orig_B), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    dy8 = dy8.reshape(n_tiles, bg, _HEAD_CH_PAD, _K_MAX)
    dy8 = jnp.transpose(dy8, (0, 2, 1, 3)).reshape(n_tiles, _HEAD_CH_PAD, n_cand)
    if n_out > n_cand:
        dy8 = jnp.pad(dy8, ((0, 0), (0, 0), (0, n_out - n_cand)), constant_values=jnp.float32(0.0))
    return dy8


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e sigmoid via hardware `vtanh` (eliminates `math.exp` + `arith.divf`!)."""
    return 0.5 * jnp.tanh(0.5 * x) + 0.5


def _silu_l1_fwd_sb_192(
    a_ref,
    a_slot: int,
    h1_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
    dsilu_out_ref: Any = None,
) -> None:
    """Zero-spill `(64, 128)` Layer-1 SiLU Fwd across 192 candidates (2 SBs, 1-op `vtanh`, BF16 `dsilu`)."""
    for q in (0, 64, 128):
        r_dst = r0 + q
        for c in range(0, W, 128):
            a_qc = a_ref[a_slot, q : q + 64, c : c + 128]
            sig_a = _fast_sigmoid_tanh(a_qc)
            h1_ref[r_dst : r_dst + 64, c : c + 128] = (a_qc * sig_a).astype(mat_dtype)
            if dsilu_out_ref is not None:
                dsilu_out_ref[r_dst : r_dst + 64, c : c + 128] = (
                    sig_a * (1.0 + a_qc * (1.0 - sig_a))
                ).astype(mat_dtype)


def _silu_l2_fwd_sb_64(
    mid_ref,
    h1_ref,
    bmid_ref,
    h2_ref,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    h2_col_offset: int = 0,
    dsilu_out_ref: Any = None,
) -> None:
    """Zero-spill `(64, 128)` Layer-2 Residual + Bias + SiLU Fwd (1-op `vtanh`, optional BF16 `dsilu` cache)."""
    assert N % 64 == 0
    for c in range(0, W, 128):
        bm_c = bmid_ref[:, c : c + 128][None, :, :]
        c_dst = h2_col_offset + c
        for r in range(0, N, 64):
            mm_c = mid_ref[r : r + 64, c : c + 128].astype(jnp.float32)
            h1_c = h1_ref[r : r + 64, c : c + 128].astype(jnp.float32)
            v_c = ((mm_c + h1_c).reshape(8, 8, 128) + bm_c).reshape(64, 128)
            sig_v = _fast_sigmoid_tanh(v_c)
            h2_ref[r : r + 64, c_dst : c_dst + 128] = (v_c * sig_v).astype(mat_dtype)
            if dsilu_out_ref is not None:
                dsilu_out_ref[r : r + 64, c : c + 128] = (
                    sig_v * (1.0 + v_c * (1.0 - sig_v))
                ).astype(mat_dtype)


def _silu_l2_bwd_sb_64(
    dh2_f_ref,
    dsilu_v_ref,
    dv_m_ref,
    dbmid_acc,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-2 SiLU Bwd: single BF16 `dv_m` store + register-accum `dbmid`."""
    assert N % 64 == 0
    for c in range(0, W, 128):
        db_c = jnp.zeros((8, 128), dtype=jnp.float32)
        for r in range(0, N, 64):
            dv_c = dh2_f_ref[r : r + 64, c : c + 128] * dsilu_v_ref[r : r + 64, c : c + 128].astype(
                jnp.float32
            )
            dv_m_ref[r : r + 64, c : c + 128] = dv_c.astype(mat_dtype)
            db_c = db_c + jnp.sum(dv_c.reshape(8, 8, 128), axis=0)
        dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + db_c


def _silu_l1_bwd_sb_192(
    dh1_mm_ref,
    dv_m_ref,
    dsilu_a_ref,
    da_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-1 residual-skip + SiLU Bwd across 192 candidates (2 SBs)."""
    for q in (0, 64, 128):
        r_abs = r0 + q
        for c in range(0, W, 128):
            dh1_c = dh1_mm_ref[r_abs : r_abs + 64, c : c + 128] + dv_m_ref[
                r_abs : r_abs + 64, c : c + 128
            ].astype(jnp.float32)
            da_c = dh1_c * dsilu_a_ref[r_abs : r_abs + 64, c : c + 128].astype(jnp.float32)
            da_ref[r_abs : r_abs + 64, c : c + 128] = da_c.astype(mat_dtype)


def _pack_cand_feat_all_k_sb(
    cand_feat: jax.Array,  # [orig_B, 32, 16] bf16/u16/f32
    valid_bk: jax.Array,  # [orig_B, 32] bool
    n_tiles: int,
    mat_dtype: Any,
    *,
    n_sub: int,
) -> jax.Array:
    """Contiguously pack `cand_feat * valid_bk[..., None]` -> `[n_tiles, n_cand, 16]` `mat_dtype`."""
    orig_B = cand_feat.shape[0]
    bg = n_sub * _G_SUB_SB
    n_cand = bg * _K_MAX
    b_pad = n_tiles * bg
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    cf = _as_cand_feat_mat(cand_feat, mat_dtype) * valid_bk[..., None].astype(mat_dtype)
    if b_pad > orig_B:
        cf = jnp.pad(cf, ((0, b_pad - orig_B), (0, 0), (0, 0)), constant_values=zero_m)
    return cf.reshape(n_tiles, n_cand, _CAND_FEAT_COLS)


def _decode_all_k_compact_sb(
    desc_ref,  # VMEM [4, r_desc_pad, 128] u32
    meta_buf,  # VMEM [2, r_desc_pad, 128] u32 (0=sh_pack, 1=idx_pack)
    *,
    n_cand: int,
    r_desc_pad: int,
    include_chi_geom: bool = False,
) -> None:
    """Decode ALL `n_cand` candidates ONCE into 2 compact `u32` words (50% fewer XLU transposes than 3-word!).

    Word 0 (`sh_pack`, 31 active bits; bit 31 == 0 sentinel):
      - bit  0      : col 0 (`valid` / `scorer.b`)
      - bit  1      : col 1 (`null_prim`)
      - bit  2      : col 2 (`null_seat`)
      - bits 3..16  : cols 16..29 (`scal[0..13]`)
      - bit  17     : col 32 (`cnt32`, 0..1)
      - bit  18     : col 33 (`cnt33`, 0..1)
      - bits 19..22 : `kind_p1` (`0`=invalid, `1..13` -> col `2 + kind_p1`)
      - bits 23..25 : `cnt30` (`0..4`, col 30)
      - bits 26..27 : `cnt31` (`0..2`, col 31)
      - bits 28..30 : `red_sum` (`0..4`, col 34)
    Word 1 (`idx_pack`, 29 active bits for 1-SB local offsets in `0..116`):
      - bits 0..6   : `pri_p1` (`0..112`, `g_sb*39 + pri + 1`)
      - bits 7..13  : `ed0_p1` (`0..112`, `g_sb*39 + rf0 + 1`)
      - bits 14..20 : `ed1_p1` (`0..112`, `g_sb*39 + rf1 + 1`)
      - bits 21..27 : `src_p1` (`0..116`, `g_sb*39 + 34 + src + 1`)
      - bit  28     : `valid` (`1` iff candidate valid)
    """
    u32 = jnp.uint32
    row_idx = lax.broadcasted_iota(jnp.int32, (r_desc_pad, 128), 0)
    col_idx = lax.broadcasted_iota(jnp.int32, (r_desc_pad, 128), 1)
    c_idx = (row_idx << 7) + col_idx
    # Exact g_tile % 3 for all g_tile in 0..170 via Barrett multiply (171 / 512) -> zero div/mod!
    g_tile = c_idx >> 5
    g_sb = g_tile - ((g_tile * 171) >> 9) * 3
    g_base_sb = g_sb * 39

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    valid = ((w0 & u32(0xFF)) != u32(0)) & (c_idx < n_cand)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, 12))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < 4
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < 34

    sh_w = u32(1)
    sh_w = sh_w | ((~pri_ok).astype(u32) << u32(1))
    sh_w = sh_w | ((~src_ok).astype(u32) << u32(2))
    sh_w = sh_w | (src_ok.astype(u32) << u32(7))
    sh_w = sh_w | (pri_ok.astype(u32) << u32(8))
    sh_w = sh_w | ((kind + 1).astype(u32) << u32(19))

    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < 34
    sh_w = sh_w | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(3))
    sh_w = sh_w | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(4))
    sh_w = sh_w | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(5))
    sh_w = sh_w | (ro0.astype(u32) << u32(9))

    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < 34
    ro2 = rf2 < 34
    ro3 = rf3 < 34
    rr0 = ro0 & (b11 > 0) & (b11 < 128)
    sh_w = sh_w | (ro1.astype(u32) << u32(10))
    sh_w = sh_w | (ro2.astype(u32) << u32(11))
    sh_w = sh_w | (ro3.astype(u32) << u32(12))
    sh_w = sh_w | (rr0.astype(u32) << u32(13))

    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)
    sh_w = sh_w | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(6))
    sh_w = sh_w | (rr1.astype(u32) << u32(14))
    sh_w = sh_w | (rr2.astype(u32) << u32(15))
    sh_w = sh_w | (rr3.astype(u32) << u32(16))

    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = ro0
    if1 = ro1 & (~e01)
    if2 = ro2 & (~e02) & (~e12)
    if3 = ro3 & (~e03) & (~e13) & (~e23)

    ci0 = e01.astype(jnp.int32) + e02.astype(jnp.int32) + e03.astype(jnp.int32)
    ci1 = e12.astype(jnp.int32) + e13.astype(jnp.int32)
    ci2 = e23.astype(jnp.int32)

    hr0 = rr0 | (e01 & rr1) | (e02 & rr2) | (e03 & rr3)
    hr1 = rr1 | (e12 & rr2) | (e13 & rr3)
    hr2 = rr2 | (e23 & rr3)
    hr3 = rr3

    v_if0 = valid & if0
    v_if1 = valid & if1
    v_if2 = valid & if2
    v_if3 = valid & if3

    red_sum = (
        (v_if0 & hr0).astype(u32)
        + (v_if1 & hr1).astype(u32)
        + (v_if2 & hr2).astype(u32)
        + (v_if3 & hr3).astype(u32)
    )
    cnt30 = (
        (v_if0 & (ci0 == 0)).astype(u32)
        + (v_if1 & (ci1 == 0)).astype(u32)
        + (v_if2 & (ci2 == 0)).astype(u32)
        + v_if3.astype(u32)
    )
    cnt31 = (
        (v_if0 & (ci0 == 1)).astype(u32)
        + (v_if1 & (ci1 == 1)).astype(u32)
        + (v_if2 & (ci2 == 1)).astype(u32)
    )
    cnt32 = (v_if0 & (ci0 == 2)).astype(u32) + (v_if1 & (ci1 == 2)).astype(u32)
    cnt33 = (v_if0 & (ci0 == 3)).astype(u32)

    sh_w = (
        sh_w
        | (cnt32 << u32(17))
        | (cnt33 << u32(18))
        | (cnt30 << u32(23))
        | (cnt31 << u32(26))
        | (red_sum << u32(28))
    )
    meta_buf[0, :, :] = jnp.where(valid, sh_w, u32(0))

    pri_p1 = jnp.where(valid & pri_ok, (g_base_sb + raw_pri + 1).astype(u32), u32(0))
    ed0_p1 = jnp.where(v_if0, (g_base_sb + rf0 + 1).astype(u32), u32(0))
    ed1_p1 = jnp.where(v_if1, (g_base_sb + rf1 + 1).astype(u32), u32(0))
    src_p1 = jnp.where(valid & src_ok, (g_base_sb + 34 + raw_src + 1).astype(u32), u32(0))
    idx_pack = (
        pri_p1
        | (ed0_p1 << u32(7))
        | (ed1_p1 << u32(14))
        | (src_p1 << u32(21))
        | (valid.astype(u32) << u32(28))
    )
    if include_chi_geom:
        chi_p1 = _chi_geom_p1_u32(valid, kind, pri_ok, ro0, ro1, raw_pri, rf0, rf1)
        idx_pack = idx_pack | (chi_p1 << u32(29))
    meta_buf[1, :, :] = idx_pack


def _make_sb_expand_consts() -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
]:
    """Build `(64, 128)` integer lookup tables via `broadcasted_iota` (hoisted outside `for s`, zero captured consts)."""
    u32 = jnp.uint32
    cols = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
    row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
    flag_shift = jnp.where(
        cols <= 2,
        cols,
        jnp.where(
            (cols >= 16) & (cols <= 29),
            cols - 13,
            jnp.where(cols == 32, 17, jnp.where(cols == 33, 18, 31)),
        ),
    ).astype(u32)
    cnt_shift = jnp.where(
        cols == 30, 23, jnp.where(cols == 31, 26, jnp.where(cols == 34, 28, 31))
    ).astype(u32)
    cnt_mask = jnp.where((cols == 30) | (cols == 34), 7, jnp.where(cols == 31, 3, 0)).astype(u32)
    cols128_m2 = jnp.where((cols >= 3) & (cols <= 15), cols - 2, -1)
    cols128_m34 = jnp.where((cols >= 35) & (cols <= 37), cols - 34, -1)
    glob_qs = (
        jnp.where(row64 < 32, 39, 78),
        jnp.where(row64 < 32, 117, 39),
        jnp.where(row64 < 32, 78, 117),
    )
    hero_qs = (
        jnp.where(row64 < 32, 35, 74),
        jnp.where(row64 < 32, 113, 35),
        jnp.where(row64 < 32, 74, 113),
    )
    return flag_shift, cnt_shift, cnt_mask, cols128_m2, cols128_m34, glob_qs, hero_qs


def _expand_all_k_sb_192(
    meta_buf,  # VMEM [2, r_desc_pad, 128] u32
    tr_buf,  # VMEM [2, 128, 128] u32
    mboth_dst,  # VMEM [2, 192, 256] (FWD) or [N_cand, 256] (BWD) mat_dtype
    msh_dst,  # VMEM [2, 192, 128] (FWD) or [N_cand, 128] (BWD) mat_dtype
    s: int,  # 0..n_sub-1
    dst_slot: int | None,
    meta_cache: list[Any],  # [blk_loaded, m_sh_8, m_idx_8]
    consts: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        tuple[jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array],
    ],
    *,
    mat_dtype: Any,
    has_v73: bool = False,
) -> None:
    """Expand 192 candidates (2 SBs = 6 games) into fused `M_both [192, 256]` + `M_sh [192, 128]` (`<= 18` VREGs)."""
    u32 = jnp.uint32
    flag_shift, cnt_shift, cnt_mask, cols128_m2, cols128_m34, glob_qs, hero_qs = consts
    cols128_p1 = lax.broadcasted_iota(jnp.int32, (64, 128), 1) + 1
    row_base = 0 if dst_slot is not None else (s * 192)

    for q in (0, 1, 2):
        c64 = 3 * s + q
        r_meta = c64 >> 1
        tr_off = (c64 & 1) * 64
        if (c64 & 1) == 0:
            blk8 = r_meta & ~7
            if meta_cache[0] != blk8:
                meta_cache[0] = blk8
                meta_cache[1] = meta_buf[0, blk8 : blk8 + 8, :]
                meta_cache[2] = meta_buf[1, blk8 : blk8 + 8, :]
            r_loc = r_meta & 7
            tr_buf[0, :, :] = jnp.swapaxes(
                jnp.broadcast_to(meta_cache[1][r_loc : r_loc + 1, :], (128, 128)), 0, 1
            )
            tr_buf[1, :, :] = jnp.swapaxes(
                jnp.broadcast_to(meta_cache[2][r_loc : r_loc + 1, :], (128, 128)), 0, 1
            )

        r_dst = row_base + q * 64
        sh_64 = tr_buf[0, tr_off : tr_off + 64, :]
        m_i = ((sh_64 >> flag_shift) & u32(1)).astype(jnp.int32)
        m_i = m_i + ((sh_64 >> cnt_shift) & cnt_mask).astype(jnp.int32)
        kind_p1 = ((sh_64 >> u32(19)) & u32(0xF)).astype(jnp.int32)
        m_i = m_i + (cols128_m2 == kind_p1).astype(jnp.int32)

        idx_64 = tr_buf[1, tr_off : tr_off + 64, :]
        if has_v73:
            chi_p1 = ((idx_64 >> u32(29)) & u32(3)).astype(jnp.int32)
            m_i = m_i + (cols128_m34 == chi_p1).astype(jnp.int32)
        if dst_slot is not None:
            msh_dst[dst_slot, r_dst : r_dst + 64, :] = m_i.astype(mat_dtype)
        else:
            msh_dst[r_dst : r_dst + 64, :] = m_i.astype(mat_dtype)

        pri_p1 = (idx_64 & u32(0x7F)).astype(jnp.int32)
        src_p1 = ((idx_64 >> u32(21)) & u32(0x7F)).astype(jnp.int32)
        is_val = ((idx_64 >> u32(28)) & u32(1)) != u32(0)
        glob_p1 = jnp.where(is_val, glob_qs[q], -1)
        m_left = ((cols128_p1 == pri_p1) | (cols128_p1 == src_p1) | (cols128_p1 == glob_p1)).astype(
            mat_dtype
        )

        ed0_p1 = ((idx_64 >> u32(7)) & u32(0x7F)).astype(jnp.int32)
        ed1_p1 = ((idx_64 >> u32(14)) & u32(0x7F)).astype(jnp.int32)
        r_mask = (cols128_p1 == ed0_p1) | (cols128_p1 == ed1_p1)
        if has_v73:
            hero_p1 = jnp.where(is_val, hero_qs[q], -1)
            r_mask = r_mask | (cols128_p1 == hero_p1)
        m_right = r_mask.astype(mat_dtype)

        if dst_slot is not None:
            mboth_dst[dst_slot, r_dst : r_dst + 64, 0:128] = m_left
            mboth_dst[dst_slot, r_dst : r_dst + 64, 128:256] = m_right
        else:
            mboth_dst[r_dst : r_dst + 64, 0:128] = m_left
            mboth_dst[r_dst : r_dst + 64, 128:256] = m_right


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


def _edit_scorer_all_k_sb_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer reshape/pad/slice/concat!)
    desc_w4: jax.Array,  # [n_tiles, 4, r_desc_pad, 128] u32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype ([w_tp; w_te])
    w_sg: jax.Array,  # [2*W, W] (v7.2) or [3*W, W] ([w_seat; w_glob; w_hero_seat], v7.3)
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [head_ch_pad, W] mat_dtype (8 default, 24 for qboost4)
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_cand, 16] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
    head_ch_pad: int = _HEAD_CH_PAD,
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    assert head_ch_pad in (_HEAD_CH_PAD, _HEAD_CH_PAD_QB4), (
        f"Expected head_ch_pad in ({_HEAD_CH_PAD}, {_HEAD_CH_PAD_QB4}), got {head_ch_pad}"
    )
    assert w_head_8.shape == (head_ch_pad, W), (
        f"w_head shape {w_head_8.shape} != {(head_ch_pad, W)}"
    )
    has_v73 = cand_feat_pad is not None
    w_sg_rows = 3 * W if has_v73 else 2 * W
    assert w_sg.shape == (w_sg_rows, W), f"w_sg {w_sg.shape} != {(w_sg_rows, W)}"
    n_tiles = n_sb // sb_tile
    n_tok = sb_tile * 128
    n_cand = sb_tile * 96
    n_out = ((n_cand + 127) // 128) * 128
    n_sg = sb_tile * 24
    r_desc_raw = (n_cand + 127) // 128
    r_desc_pad = ((r_desc_raw + 7) // 8) * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tpe = w_tpe.astype(mat_dtype)
    w_sg = w_sg.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wsg_ref = refs[idx]
        idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mboth_sub = refs[idx]
        idx += 1
        msh_sub = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sg_raw_buf = refs[idx]
        idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]

        # 1. Fused [N_tok, W] @ [2*W, W]^T || 2-word compact decode || zero-gsg 8-row-block seat+glob(+hero) projection!
        tpe_buf[...] = lax.dot_general(
            enc_ref[...].reshape(n_tok, W), wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact_sb(
            desc_ref, meta_buf, n_cand=n_cand, r_desc_pad=r_desc_pad, include_chi_geom=has_v73
        )

        for b in range(sb_tile):
            o = b * 24
            sg_raw_buf[o : o + 8, :] = enc_ref[b, 32:40, :]
            sg_raw_buf[o + 8 : o + 16, :] = enc_ref[b, 72:80, :]
            sg_raw_buf[o + 16 : o + 24, :] = enc_ref[b, 112:120, :]

        # Fused [N_sg, W] @ [2*W or 3*W, W]^T -> stage in dead h1_buf (3*N_sg = 72*sb_tile <= 96*sb_tile = N_cand!)
        sg_proj = lax.dot_general(
            sg_raw_buf[...], wsg_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[0:n_sg, :] = sg_proj[:, 0:W]
        h1_buf[n_sg : 2 * n_sg, :] = sg_proj[:, W : 2 * W]
        if has_v73:
            h1_buf[2 * n_sg : 3 * n_sg, :] = sg_proj[:, 2 * W : 3 * W]

        m_seat_8, m_glob_8, m_hero_8 = _make_sg_block_masks_8()
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                mh = m_hero_8[blk]
                for c in range(0, W, 128):
                    cur = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    sp_v = h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    gp_v = h1_buf[n_sg + o + blk * 8 : n_sg + o + blk * 8 + 8, c : c + 128]
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        ms, sp_v, jnp.where(mg, gp_v, cur)
                    )
                    if has_v73:
                        cur_r = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128]
                        hp_v = h1_buf[
                            2 * n_sg + o + blk * 8 : 2 * n_sg + o + blk * 8 + 8, c : c + 128
                        ]
                        tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128] = jnp.where(
                            mh, hp_v, cur_r
                        )

        # 2. Software-pipelined 1-SB fused M_both [96, 256] @ T_both [256, W] + shared [192, 128] @ sh128 (+ cf)!
        exp_consts = _make_sb_expand_consts()
        meta_cache: list[Any] = [-1, None, None]
        sh128 = sh_ref[...]
        _expand_all_k_sb_192(
            meta_buf,
            tr_buf,
            mboth_sub,
            msh_sub,
            0,
            0,
            meta_cache,
            exp_consts,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sub):
            slot = s & 1
            r0_c = s * 192
            b0 = 2 * s
            b1 = b0 + 1
            t0 = jnp.concatenate(
                [
                    tpe_buf[b0 * 128 : b0 * 128 + 128, 0:W],
                    tpe_buf[b0 * 128 : b0 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            t1 = jnp.concatenate(
                [
                    tpe_buf[b1 * 128 : b1 * 128 + 128, 0:W],
                    tpe_buf[b1 * 128 : b1 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            a0 = lax.dot_general(mboth_sub[slot, 0:96, :], t0, (((1,), (0,)), ((), ())), **dot_kw)
            a1 = lax.dot_general(mboth_sub[slot, 96:192, :], t1, (((1,), (0,)), ((), ())), **dot_kw)
            a_sh = lax.dot_general(msh_sub[slot, :, :], sh128, (((1,), (0,)), ((), ())), **dot_kw)
            if has_v73:
                a_cf = lax.dot_general(
                    cf_ref[r0_c : r0_c + 192, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :] + a_cf[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :] + a_cf[96:192, :]
            else:
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :]

            if s + 1 < n_sub:
                ns = s + 1
                _expand_all_k_sb_192(
                    meta_buf,
                    tr_buf,
                    mboth_sub,
                    msh_sub,
                    ns,
                    ns & 1,
                    meta_cache,
                    exp_consts,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_192(a_sub_buf, slot, h1_buf, r0_c, W=W, mat_dtype=mat_dtype)

        # 3. Batched Layer-2 MLP + Head Projection (reuses dead tpe_buf[0:N_out] for [mid | h2]!)
        tpe_buf[0:n_cand, 0:W] = lax.dot_general(
            h1_buf[0:n_cand, :], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_sb_64(
            tpe_buf, h1_buf, bmid_ref, tpe_buf, N=n_cand, W=W, mat_dtype=mat_dtype, h2_col_offset=W
        )
        if n_out > n_cand:
            tpe_buf[n_cand:n_out, W : 2 * W] = jnp.zeros((n_out - n_cand, W), dtype=mat_dtype)
        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(
            whead_v, tpe_buf[0:n_out, W : 2 * W], (((1,), (1,)), ((), ())), **dot_kw
        )

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, r_desc_pad, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_cand, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_tpe, w_sg])
    if has_v73:
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.append(w_cf_t)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((head_ch_pad, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    scratch = (
        pltpu.VMEM((2, r_desc_pad, 128), jnp.uint32),  # meta_buf (2 words!)
        pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf (0.125 MiB!)
        pltpu.VMEM((2, 192, 256), mat_dtype),  # mboth_sub (0.188 MiB ping-pong)
        pltpu.VMEM((2, 192, 128), mat_dtype),  # msh_sub (0.094 MiB ping-pong)
        pltpu.VMEM((n_tok, 2 * W), mat_dtype),  # tpe_buf (-> reused for [mid | h2]!)
        pltpu.VMEM((n_sg, W), mat_dtype),  # sg_raw_buf
        pltpu.VMEM((2, 192, W), jnp.float32),  # a_sub_buf (0.56 MiB ping-pong)
        pltpu.VMEM((n_cand, W), mat_dtype),  # h1_buf (also staging sg_proj!)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    k_name = (
        "edit_scorer_all_k_sb_vmem_fwd"
        if head_ch_pad == _HEAD_CH_PAD
        else "edit_scorer_all_k_sb_qb4_vmem_fwd"
    )
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, head_ch_pad, n_out), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, head_ch_pad, n_out), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name=k_name,
    )(*in_args)


def _edit_scorer_all_k_sb_bwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer HBM copy!)
    desc_w4: jax.Array,  # [n_tiles, 4, r_desc_pad, 128] u32
    dy_8xn: jax.Array,  # [n_tiles, 8, N_out] f32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype ([w_tp; w_te])
    w_sg: jax.Array,  # [2*W, W] (v7.2) or [3*W, W] ([w_seat; w_glob; w_hero_seat], v7.3)
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_cand, 16] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    w_sg_rows = 3 * W if has_v73 else 2 * W
    assert w_sg.shape == (w_sg_rows, W), f"w_sg {w_sg.shape} != {(w_sg_rows, W)}"
    n_tiles = n_sb // sb_tile
    n_tok = sb_tile * 128
    n_cand = sb_tile * 96
    n_out = ((n_cand + 127) // 128) * 128
    n_sg = sb_tile * 24
    r_desc_raw = (n_cand + 127) // 128
    r_desc_pad = ((r_desc_raw + 7) // 8) * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tpe = w_tpe.astype(mat_dtype)
    w_sg = w_sg.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _bwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dy_ref = refs[idx]
        idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wsg_ref = refs[idx]
        idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1

        denc_out = refs[idx]
        idx += 1
        dwtpe_out = refs[idx]
        idx += 1
        dwsg_out = refs[idx]
        idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        # Global FP32 dW accumulators
        dwtpe_acc = refs[idx]
        idx += 1
        dwsg_acc = refs[idx]
        idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
        idx += 1

        # Per-tile VMEM working buffers
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mboth_buf = refs[idx]
        idx += 1
        msh_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sg_raw_buf = refs[idx]
        idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dsilu_a_buf = refs[idx]
        idx += 1
        dsilu_v_buf = refs[idx]
        idx += 1
        f32_tmp_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwsg_acc[...] = jnp.zeros((w_sg_rows, W), dtype=jnp.float32)
            if has_v73:
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((_SHARED_PAD, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        # 1. Selective VMEM Remat: fused wtpe + 2-word decode + zero-gsg wsg (+hero) + 1-SB M_both!
        tpe_buf[...] = lax.dot_general(
            enc_ref[...].reshape(n_tok, W), wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact_sb(
            desc_ref, meta_buf, n_cand=n_cand, r_desc_pad=r_desc_pad, include_chi_geom=has_v73
        )

        for b in range(sb_tile):
            o = b * 24
            sg_raw_buf[o : o + 8, :] = enc_ref[b, 32:40, :]
            sg_raw_buf[o + 8 : o + 16, :] = enc_ref[b, 72:80, :]
            sg_raw_buf[o + 16 : o + 24, :] = enc_ref[b, 112:120, :]

        sg_proj = lax.dot_general(
            sg_raw_buf[...], wsg_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[0:n_sg, :] = sg_proj[:, 0:W]
        h1_buf[n_sg : 2 * n_sg, :] = sg_proj[:, W : 2 * W]
        if has_v73:
            h1_buf[2 * n_sg : 3 * n_sg, :] = sg_proj[:, 2 * W : 3 * W]

        m_seat_8, m_glob_8, m_hero_8 = _make_sg_block_masks_8()
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                mh = m_hero_8[blk]
                for c in range(0, W, 128):
                    cur = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    sp_v = h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    gp_v = h1_buf[n_sg + o + blk * 8 : n_sg + o + blk * 8 + 8, c : c + 128]
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        ms, sp_v, jnp.where(mg, gp_v, cur)
                    )
                    if has_v73:
                        cur_r = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128]
                        hp_v = h1_buf[
                            2 * n_sg + o + blk * 8 : 2 * n_sg + o + blk * 8 + 8, c : c + 128
                        ]
                        tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128] = jnp.where(
                            mh, hp_v, cur_r
                        )

        exp_consts = _make_sb_expand_consts()
        meta_cache: list[Any] = [-1, None, None]
        sh128 = sh_ref[...]
        _expand_all_k_sb_192(
            meta_buf,
            tr_buf,
            mboth_buf,
            msh_buf,
            0,
            None,
            meta_cache,
            exp_consts,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sub):
            slot = s & 1
            r0_c = s * 192
            b0 = 2 * s
            b1 = b0 + 1
            t0 = jnp.concatenate(
                [
                    tpe_buf[b0 * 128 : b0 * 128 + 128, 0:W],
                    tpe_buf[b0 * 128 : b0 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            t1 = jnp.concatenate(
                [
                    tpe_buf[b1 * 128 : b1 * 128 + 128, 0:W],
                    tpe_buf[b1 * 128 : b1 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            a0 = lax.dot_general(
                mboth_buf[r0_c : r0_c + 96, :], t0, (((1,), (0,)), ((), ())), **dot_kw
            )
            a1 = lax.dot_general(
                mboth_buf[r0_c + 96 : r0_c + 192, :], t1, (((1,), (0,)), ((), ())), **dot_kw
            )
            a_sh = lax.dot_general(
                msh_buf[r0_c : r0_c + 192, :], sh128, (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_cf = lax.dot_general(
                    cf_ref[r0_c : r0_c + 192, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :] + a_cf[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :] + a_cf[96:192, :]
            else:
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :]

            if s + 1 < n_sub:
                _expand_all_k_sb_192(
                    meta_buf,
                    tr_buf,
                    mboth_buf,
                    msh_buf,
                    s + 1,
                    None,
                    meta_cache,
                    exp_consts,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_192(
                a_sub_buf, slot, h1_buf, r0_c, W=W, mat_dtype=mat_dtype, dsilu_out_ref=dsilu_a_buf
            )

        # Reuse dead tpe_buf[0:N_cand, 0:W] for mid (eliminates standalone mid_buf!)
        tpe_buf[0:n_cand, 0:W] = lax.dot_general(
            h1_buf[0:n_cand, :], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_sb_64(
            tpe_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=n_cand,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dsilu_v_buf,
        )
        if n_out > n_cand:
            h2_buf[n_cand:n_out, :] = jnp.zeros((n_out - n_cand, W), dtype=mat_dtype)

        # 2. Backprop Head & Layer-2 SiLU (single BF16 dv_m store into h2_buf; zero FP32 dv_f store!)
        dy_m = dy_ref[...].astype(mat_dtype)
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        f32_tmp_buf[...] = lax.dot_general(dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw)
        _silu_l2_bwd_sb_64(
            f32_tmp_buf, dsilu_v_buf, h2_buf, dbmid_acc, N=n_cand, W=W, mat_dtype=mat_dtype
        )

        # 3. Backprop L2 GEMM (reuses f32_tmp_buf for dh1_mm; h1_buf dead after dwmid!)
        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[0:n_cand, :], h1_buf[0:n_cand, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        f32_tmp_buf[0:n_cand, :] = lax.dot_general(
            h2_buf[0:n_cand, :], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 4. Software-pipelined zero-SFU L1 SiLU Bwd (writes da -> dead h1_buf!) || 1-SB M_both^T Scatter-Add!
        _silu_l1_bwd_sb_192(f32_tmp_buf, h2_buf, dsilu_a_buf, h1_buf, 0, W=W, mat_dtype=mat_dtype)
        for s in range(n_sub):
            r0_c = s * 192
            b0 = 2 * s
            b1 = b0 + 1
            dt0 = lax.dot_general(
                mboth_buf[r0_c : r0_c + 96, :],
                h1_buf[r0_c : r0_c + 96, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            ).astype(mat_dtype)
            tpe_buf[b0 * 128 : b0 * 128 + 128, 0:W] = dt0[0:128, :]
            tpe_buf[b0 * 128 : b0 * 128 + 128, W : 2 * W] = dt0[128:256, :]

            dt1 = lax.dot_general(
                mboth_buf[r0_c + 96 : r0_c + 192, :],
                h1_buf[r0_c + 96 : r0_c + 192, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            ).astype(mat_dtype)
            tpe_buf[b1 * 128 : b1 * 128 + 128, 0:W] = dt1[0:128, :]
            tpe_buf[b1 * 128 : b1 * 128 + 128, W : 2 * W] = dt1[128:256, :]

            if s + 1 < n_sub:
                _silu_l1_bwd_sb_192(
                    f32_tmp_buf,
                    h2_buf,
                    dsilu_a_buf,
                    h1_buf,
                    (s + 1) * 192,
                    W=W,
                    mat_dtype=mat_dtype,
                )

        # Single batched shared-table gradient GEMM (+ cand_feat GEMM in v7.3)
        dsh_128 = lax.dot_general(
            msh_buf[...], h1_buf[0:n_cand, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        dsh_acc[...] = dsh_acc[...] + dsh_128[0:_SHARED_PAD, :]
        if has_v73:
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                h1_buf[0:n_cand, :], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # 5. Split seat & glob (and hero from T_right in v7.3) grads into dead h1/h2/dsilu_a
        #    and zero seat/glob/hero rows in tpe_buf so dwtpe_acc and denc_out have exact 0 leakage!
        z8_128 = jnp.zeros((8, 128), dtype=mat_dtype)
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                msg = ms | mg
                mh = m_hero_8[blk]
                for c in range(0, W, 128):
                    v = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(ms, v, z8_128)
                    h2_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(mg, v, z8_128)
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        msg, z8_128, v
                    )
                    if has_v73:
                        v_r = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128]
                        dsilu_a_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(
                            mh, v_r, z8_128
                        )
                        tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128] = jnp.where(
                            mh, z8_128, v_r
                        )

        # Backprop token projections (ONE fused dwtpe + ONE fused dwsg) + direct write to denc_out!
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], enc_ref[...].reshape(n_tok, W), (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dsg_all = jnp.concatenate(
                [h1_buf[0:n_sg, :], h2_buf[0:n_sg, :], dsilu_a_buf[0:n_sg, :]], axis=1
            )
        else:
            dsg_all = jnp.concatenate([h1_buf[0:n_sg, :], h2_buf[0:n_sg, :]], axis=1)
        dwsg_acc[...] = dwsg_acc[...] + lax.dot_general(
            dsg_all, sg_raw_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )

        denc_out[...] = (
            lax.dot_general(tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            .astype(mat_dtype)
            .reshape(sb_tile, 128, W)
        )
        h1_buf[0:n_sg, :] = lax.dot_general(
            dsg_all, wsg_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # Merge disjoint seat+glob(+hero on m_hero subset of m_seat) grads directly into 3 aligned blocks per SB!
        for b in range(sb_tile):
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                msg = m_seat_8[blk] | m_glob_8[blk]
                for c in range(0, W, 128):
                    d_sg_v = h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    d_enc_v = denc_out[b, off_sb : off_sb + 8, c : c + 128]
                    denc_out[b, off_sb : off_sb + 8, c : c + 128] = jnp.where(msg, d_sg_v, d_enc_v)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
            dwsg_out[...] = dwsg_acc[...]
            if has_v73:
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, r_desc_pad, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_cand, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((None, _HEAD_CH_PAD, n_out), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([dy_8xn, w_tpe, w_sg])
    if has_v73:
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.append(w_cf_t)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_sb, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
        jax.ShapeDtypeStruct((w_sg_rows, W), jnp.float32),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32))
        out_specs_list.append(pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((_SHARED_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((2 * W, W), jnp.float32),  # dwtpe_acc
        pltpu.VMEM((w_sg_rows, W), jnp.float32),  # dwsg_acc
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32))  # dwcf_acc
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),  # dwmid_acc
            pltpu.VMEM((8, W), jnp.float32),  # dbmid_acc
            pltpu.VMEM((_SHARED_PAD, W), jnp.float32),  # dsh_acc
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),  # dwhead_acc
            pltpu.VMEM((2, r_desc_pad, 128), jnp.uint32),  # meta_buf
            pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf
            pltpu.VMEM((n_cand, 256), mat_dtype),  # mboth_buf
            pltpu.VMEM((n_cand, 128), mat_dtype),  # msh_buf
            pltpu.VMEM((n_tok, 2 * W), mat_dtype),  # tpe_buf (-> mid -> dtpe)
            pltpu.VMEM((n_sg, W), mat_dtype),  # sg_raw_buf
            pltpu.VMEM((2, 192, W), jnp.float32),  # a_sub_buf
            pltpu.VMEM((n_cand, W), mat_dtype),  # h1_buf (-> da -> dsp -> d_sg_raw)
            pltpu.VMEM((n_out, W), mat_dtype),  # h2_buf (-> dv_m -> dgp)
            pltpu.VMEM((n_cand, W), mat_dtype),  # dsilu_a_buf (-> d_hero in v7.3)
            pltpu.VMEM((n_cand, W), mat_dtype),  # dsilu_v_buf
            pltpu.VMEM((n_out, W), jnp.float32),  # f32_tmp_buf (dh2_f -> dh1_mm)
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_all_k_sb_vmem_bwd",
    )(*in_args)


def _make_all_k_sb_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, n_sub: int = 9, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    sb_tile = 2 * n_sub

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            enc_sb: jax.Array,  # [n_sb, 128, W] (ZERO outer reshape/pad/slice/concat!)
            desc_bk: jax.Array,  # [orig_B, 32, 16] i8
            valid_bk: jax.Array,  # [orig_B, 32] bool
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,
            w_head_8: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            n_sb, _, W = enc_sb.shape
            orig_B = valid_bk.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_sg_m = jnp.concatenate([w_seat.astype(mat_dtype), w_glob.astype(mat_dtype)], axis=0)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype),
                ((0, 128 - _SHARED_PAD), (0, 0)),
                constant_values=jnp.asarray(0.0, dtype=mat_dtype),
            )
            out_8 = _edit_scorer_all_k_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tpe_m,
                w_sg_m,
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub)

        def _fwd(
            enc_sb, desc_bk, valid_bk, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            n_sb, _, W = enc_sb.shape
            orig_B = valid_bk.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_sg_m = jnp.concatenate([w_seat.astype(mat_dtype), w_glob.astype(mat_dtype)], axis=0)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype),
                ((0, 128 - _SHARED_PAD), (0, 0)),
                constant_values=jnp.asarray(0.0, dtype=mat_dtype),
            )
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_all_k_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (enc_sb, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                enc_m,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub), res

        def _bwd(res, g_outs):
            (
                enc_m,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            n_sb, _, W = enc_m.shape
            n_tiles = n_sb // sb_tile
            dy_8 = _pack_dy_all_k_sb(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sub=n_sub)
            (
                d_enc_sb,
                dw_tpe,
                dw_sg,
                dw_mid,
                db_mid_8,
                d_sh40,
                dw_head8,
            ) = _edit_scorer_all_k_sb_bwd_pallas(
                enc_m,
                desc_w4,
                dy_8,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dw_tp = dw_tpe[0:W, :]
            dw_te = dw_tpe[W : 2 * W, :]
            dw_seat = dw_sg[0:W, :]
            dw_glob = dw_sg[W : 2 * W, :]
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_enc_out = (
                d_enc_sb
                if d_enc_sb.dtype == dt_carriers[0].dtype
                else d_enc_sb.astype(dt_carriers[0].dtype)
            )
            raw_w_grads = (dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
            return (d_enc_out, None, None, *typed_w)

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        enc_sb: jax.Array,  # [n_sb, 128, W]
        desc_bk: jax.Array,  # [orig_B, 32, 16] i8
        valid_bk: jax.Array,  # [orig_B, 32] bool
        cand_feat_bk: jax.Array,  # [orig_B, 32, 16] bf16/u16/f32
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,
        w_head_8: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        n_sb, _, W = enc_sb.shape
        orig_B = valid_bk.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_all_k_sb(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_sgh_m = jnp.concatenate(
            [w_seat.astype(mat_dtype), w_glob.astype(mat_dtype), w_hero.astype(mat_dtype)], axis=0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=jnp.asarray(0.0, dtype=mat_dtype),
        )
        out_8 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sgh_m,
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub)

    def _fwd_v73(
        enc_sb,
        desc_bk,
        valid_bk,
        cand_feat_bk,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_hero,
        w_cand_feat,
        w_mid,
        b_mid,
        shared_40,
        w_head_8,
    ):
        n_sb, _, W = enc_sb.shape
        orig_B = valid_bk.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_all_k_sb(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_sgh_m = jnp.concatenate(
            [w_seat.astype(mat_dtype), w_glob.astype(mat_dtype), w_hero.astype(mat_dtype)], axis=0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=jnp.asarray(0.0, dtype=mat_dtype),
        )
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sgh_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                enc_sb,
                w_tp,
                w_te,
                w_seat,
                w_glob,
                w_hero,
                w_cand_feat,
                w_mid,
                b_mid,
                shared_40,
                w_head_8,
            )
        )
        res = (
            enc_m,
            desc_w4,
            cf_p,
            valid_bk,
            w_tpe_m,
            w_sgh_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub), res

    def _bwd_v73(res, g_outs):
        (
            enc_m,
            desc_w4,
            cf_p,
            valid_bk,
            w_tpe_m,
            w_sgh_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        n_sb, _, W = enc_m.shape
        n_tiles = n_sb // sb_tile
        dy_8 = _pack_dy_all_k_sb(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sub=n_sub)
        (
            d_enc_sb,
            dw_tpe,
            dw_sgh,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh40,
            dw_head8,
        ) = _edit_scorer_all_k_sb_bwd_pallas(
            enc_m,
            desc_w4,
            dy_8,
            w_tpe_m,
            w_sgh_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        dw_tp = dw_tpe[0:W, :]
        dw_te = dw_tpe[W : 2 * W, :]
        dw_seat = dw_sgh[0:W, :]
        dw_glob = dw_sgh[W : 2 * W, :]
        dw_hero = dw_sgh[2 * W : 3 * W, :]
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_enc_out = (
            d_enc_sb
            if d_enc_sb.dtype == dt_carriers[0].dtype
            else d_enc_sb.astype(dt_carriers[0].dtype)
        )
        raw_w_grads = (
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid,
            d_sh40,
            dw_head8,
        )
        typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
        return (d_enc_out, None, None, None, *typed_w)

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_ALL_K_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}
_ALL_K_SB_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}


def _get_all_k_core_op(*, fp32_matmul: bool, interpret: bool, n_sb: int, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), int(n_sb), bool(has_v73))
    op = _ALL_K_CORE_CACHE.get(key)
    if op is None:
        op = _make_all_k_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sb=n_sb, has_v73=has_v73
        )
        _ALL_K_CORE_CACHE[key] = op
    return op


def _get_all_k_sb_core_op(*, fp32_matmul: bool, interpret: bool, n_sub: int, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), int(n_sub), bool(has_v73))
    op = _ALL_K_SB_CORE_CACHE.get(key)
    if op is None:
        op = _make_all_k_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        _ALL_K_SB_CORE_CACHE[key] = op
    return op


def _run_all_k_qb4_fwd(
    encoded: jax.Array,
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    params: ParamsDict,
    shared_40: jax.Array,
    w_head_24: jax.Array,
    *,
    n_sb: int,
    fp32_matmul: bool,
    interpret: bool,
    has_v73: bool,
    cand_feat_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward-only 24-ch 7-game VMEM All-K dispatch (1+4+12+7 head channels, +144 KiB VMEM)."""
    B, _, W = encoded.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    bg = n_sb * _G_SUB
    n_tiles = (B + bg - 1) // bg
    tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
    if desc_u32 is not None:
        desc_in = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    else:
        assert desc_bk is not None, "_run_all_k_qb4_fwd requires desc_bk or desc_u32."
        desc_in = desc_bk
    desc_w4 = _pack_desc_all_k_auto(desc_in, valid_bk, n_tiles, n_sb=n_sb)
    bm_src = _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
    b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
    w_tpe_m = jnp.concatenate(
        [
            params["scorer.w_tile_prim"].astype(mat_dtype),
            params["scorer.w_tile_edit"].astype(mat_dtype),
        ],
        axis=0,
    )
    hero_p: jax.Array | None = None
    cf_p: jax.Array | None = None
    w_hero_m: jax.Array | None = None
    w_cf_t_m: jax.Array | None = None
    if has_v73:
        assert cand_feat_bk is not None
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        w_hero_m = params["scorer.w_hero_seat"].astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1)
    out_24 = _edit_scorer_all_k_fwd_pallas(
        tiles_p,
        seats_p,
        glob_p,
        desc_w4,
        w_tpe_m,
        params["scorer.w_seat"].astype(mat_dtype),
        params["scorer.w_glob"].astype(mat_dtype),
        params["scorer.w_mid"].astype(mat_dtype),
        b_mid_8,
        shared_40.astype(mat_dtype),
        w_head_24.astype(mat_dtype),
        n_sb=n_sb,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        hero_pad=hero_p,
        cand_feat_pad=cf_p,
        w_hero=w_hero_m,
        w_cf_t=w_cf_t_m,
        head_ch_pad=_HEAD_CH_PAD_QB4,
    )
    return _unpack_head_out_all_k_qb4(out_24, B, n_sb=n_sb)


def _run_all_k_sb_qb4_fwd(
    enc_sb: jax.Array,
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    params: ParamsDict,
    shared_40: jax.Array,
    w_head_24: jax.Array,
    *,
    n_sub: int,
    fp32_matmul: bool,
    interpret: bool,
    has_v73: bool,
    cand_feat_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward-only 24-ch zero-copy `enc_sb` VMEM All-K dispatch (1+4+12+7 head channels)."""
    n_sb, _, W = enc_sb.shape
    orig_B = valid_bk.shape[0]
    sb_tile = 2 * n_sub
    n_tiles = n_sb // sb_tile
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
    if desc_u32 is not None:
        desc_in = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    else:
        assert desc_bk is not None, "_run_all_k_sb_qb4_fwd requires desc_bk or desc_u32."
        desc_in = desc_bk
    desc_w4 = _pack_desc_all_k_sb_auto(desc_in, valid_bk, n_tiles, n_sub=n_sub)
    bm_src = _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
    b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
    w_tpe_m = jnp.concatenate(
        [
            params["scorer.w_tile_prim"].astype(mat_dtype),
            params["scorer.w_tile_edit"].astype(mat_dtype),
        ],
        axis=0,
    )
    if has_v73:
        assert cand_feat_bk is not None
        cf_p: jax.Array | None = _pack_cand_feat_all_k_sb(
            cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub
        )
        w_sg_m = jnp.concatenate(
            [
                params["scorer.w_seat"].astype(mat_dtype),
                params["scorer.w_glob"].astype(mat_dtype),
                params["scorer.w_hero_seat"].astype(mat_dtype),
            ],
            axis=0,
        )
        w_cf_t_m: jax.Array | None = jnp.swapaxes(
            params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1
        )
    else:
        cf_p = None
        w_sg_m = jnp.concatenate(
            [
                params["scorer.w_seat"].astype(mat_dtype),
                params["scorer.w_glob"].astype(mat_dtype),
            ],
            axis=0,
        )
        w_cf_t_m = None
    sh_128 = jnp.pad(
        shared_40.astype(mat_dtype),
        ((0, 128 - _SHARED_PAD), (0, 0)),
        constant_values=jnp.asarray(0.0, dtype=mat_dtype),
    )
    out_24 = _edit_scorer_all_k_sb_fwd_pallas(
        enc_m,
        desc_w4,
        w_tpe_m,
        w_sg_m,
        params["scorer.w_mid"].astype(mat_dtype),
        b_mid_8,
        sh_128,
        w_head_24.astype(mat_dtype),
        n_sub=n_sub,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        cand_feat_pad=cf_p,
        w_cf_t=w_cf_t_m,
        head_ch_pad=_HEAD_CH_PAD_QB4,
    )
    return _unpack_head_out_all_k_sb_qb4(out_24, orig_B, n_sub=n_sub)


@overload
def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: Literal[False] = False,
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: Literal[True],
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def edit_scorer_all_k_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,  # [B, 39, W] bf16/f32 (optional when enc_sb given)
    desc_i8: jax.Array
    | None = None,  # [TC, 16] i8 (legacy compact buffer; optional if desc_bk/desc_u32 given)
    cand_game_id: jax.Array | None = None,  # [TC] i32 (only used if falling back to ragged)
    *,
    desc_bk: jax.Array | None = None,  # [B, 32, 16] i8 (Wave-8 host-preformatted fast path!)
    desc_u32: jax.Array | None = None,  # [B, 32, 4] u32 (zero-i8 direct 32-bit fast path!)
    cand_feat_bf16: jax.Array | None = None,  # [B, 32, 16] bf16/u16 (Stage S4 v7.3 cand features)
    cand_offsets: jax.Array | None = None,  # [B] i32
    legal_counts: jax.Array | None = None,  # [B] i32
    legal_mask: jax.Array | None = None,  # [B, 32] bool (optional alternative to legal_counts)
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    return_q_opp_rank4: bool = False,
    w_q_rank4_opp: jax.Array | None = None,  # optional [12, W] override for 4-seat qboost
    b_q_rank4_opp: jax.Array | None = None,  # optional [12] override for 4-seat qboost
    skip_q_pub_head: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array
    | None = None,  # [n_sb, 128, W] 3-game packed backbone output (ZERO HBM copy!)
    orig_B: int | None = None,  # Original unpadded batch size B <= n_sb * 3
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Wave-8.5C / Stage S4 v7.3 SOL VMEM Pallas All-K EditScorer (drop-in for `edit_scorer_forward`).

    When `enc_sb [n_sb, 128, W]` is provided, consumes 3-game backbone superblocks directly in
    `6`-game (`2`-SB = `[256, W]`) sub-blocks with ZERO outer HBM reshape/pad/slice/concat on
    `enc_sb` or `d_enc_sb`. When `scorer.w_hero_seat` is absent (`wire_version == 6`), runs the
    unmodified `v7.2` path with zero extra VMEM/FLOPs.

    When `return_q_opp_rank4=True` and 4-seat opponent rank-4 weights are active (either via
    `cfg.enable_qboost_4seat=True` with `scorer.w_q_rank4_opp` in `params`, or explicit
    `w_q_rank4_opp`), dispatches the forward-only 24-ch (`_HEAD_CH_PAD_QB4 = 24`) VMEM kernel
    and returns a 4-tuple appending `q_opp_rank4_logits` (`[B, 32, 3, 4]` dense or `[TC, 3, 4]`
    compact f32, masked to `0.0` on illegal slots). When `return_q_opp_rank4=False` (default),
    the `_HEAD_CH_PAD = 8` kernel and 3-tuple return are completely untouched.
    """
    if (w_q_rank4_opp is not None or b_q_rank4_opp is not None) and (not return_q_opp_rank4):
        raise ValueError(
            "Passing w_q_rank4_opp or b_q_rank4_opp to edit_scorer_all_k_vmem requires "
            "return_q_opp_rank4=True (or call edit_scorer_all_k_qboost4_vmem)."
        )

    if enc_sb is not None:
        if orig_B is not None:
            B = int(orig_B)
        elif desc_u32 is not None:
            B = int(desc_u32.shape[0])
        elif desc_bk is not None:
            B = int(desc_bk.shape[0])
        elif legal_mask is not None:
            B = int(legal_mask.shape[0])
        elif legal_counts is not None:
            B = int(legal_counts.shape[0])
        else:
            B = int(enc_sb.shape[0]) * 3
    else:
        assert encoded is not None, "edit_scorer_all_k_vmem requires either `encoded` or `enc_sb`."
        B = int(encoded.shape[0])

    desc_u32_use: jax.Array | None = None
    if desc_u32 is not None:
        assert desc_u32.ndim == 3 and desc_u32.shape == (B, _K_MAX, 4), (
            f"desc_u32 shape {desc_u32.shape} != {(B, _K_MAX, 4)}"
        )
        desc_u32_use = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
        desc_bk_use = desc_u32_use
    elif desc_bk is None:
        if desc_i8 is None:
            raise ValueError(
                "edit_scorer_all_k_vmem requires one of `desc_u32`, `desc_bk`, or `desc_i8`."
            )
        if cand_offsets is None or legal_counts is None:
            assert cand_game_id is not None, "Ragged fallback requires `cand_game_id`."
            enc_fallback = (
                enc_sb[:, :117, :].reshape(enc_sb.shape[0] * 3, 39, enc_sb.shape[-1])[:B]
                if enc_sb is not None
                else encoded
            )
            assert enc_fallback is not None
            if return_q_opp_rank4:
                p_fb = params
                if w_q_rank4_opp is not None or b_q_rank4_opp is not None:
                    p_fb = dict(params)
                    if w_q_rank4_opp is not None:
                        p_fb["scorer.w_q_rank4_opp"] = w_q_rank4_opp
                    if b_q_rank4_opp is not None:
                        p_fb["scorer.b_q_rank4_opp"] = b_q_rank4_opp
                return edit_scorer_forward(
                    p_fb,
                    cfg,
                    enc_fallback,
                    desc_i8,
                    cand_game_id,
                    cand_feat_bf16=cand_feat_bf16,
                    return_dense_bk=return_dense_bk,
                    u4=u4,
                    emit_regret_head=emit_regret_head,
                    fix_qmse_jacobian=fix_qmse_jacobian,
                    return_q_opp_rank4=True,
                    skip_q_pub_head=skip_q_pub_head,
                )
            return edit_scorer_forward(
                params,
                cfg,
                enc_fallback,
                desc_i8,
                cand_game_id,
                cand_feat_bf16=cand_feat_bf16,
                return_dense_bk=return_dense_bk,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                skip_q_pub_head=skip_q_pub_head,
            )
        desc_bk_use = gather_desc_bk(desc_i8, cand_offsets, legal_counts)
    else:
        desc_bk_use = desc_bk

    slot_k = jnp.arange(_K_MAX, dtype=jnp.int32)[None, :]
    if legal_mask is not None:
        valid_bk = legal_mask.astype(jnp.bool_)
    elif legal_counts is not None:
        valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, _K_MAX)[:, None]
    else:
        valid_bk = jnp.ones((B, _K_MAX), dtype=jnp.bool_)

    has_q_rank4_w = "scorer.w_q_rank4" in params
    if return_q_rank4 is None:
        use_q_rank4 = bool(cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q_rank4_w)
    else:
        use_q_rank4 = bool(return_q_rank4) and has_q_rank4_w
    use_actor_q_pub = bool(
        (not cfg.is_priv_qcritic)
        and (not use_q_rank4)
        and ("scorer.w_q_pub_rank4" in params)
        and (not skip_q_pub_head)
    )

    w_opp_eff: jax.Array | None = None
    b_opp_eff: jax.Array | None = None
    if return_q_opp_rank4:
        if w_q_rank4_opp is not None:
            w_opp_eff = w_q_rank4_opp
            b_opp_eff = (
                b_q_rank4_opp if b_q_rank4_opp is not None else params.get("scorer.b_q_rank4_opp")
            )
        elif use_q_rank4 and cfg.enable_qboost_4seat and ("scorer.w_q_rank4_opp" in params):
            w_opp_eff = params["scorer.w_q_rank4_opp"]
            b_opp_eff = (
                b_q_rank4_opp if b_q_rank4_opp is not None else params.get("scorer.b_q_rank4_opp")
            )
    use_q_opp_rank4 = w_opp_eff is not None

    has_v73 = "scorer.w_hero_seat" in params
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    cf_use: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        if cand_feat_bf16 is None:
            cf_use = jnp.zeros((B, _K_MAX, _CAND_FEAT_COLS), dtype=mat_dtype)
        else:
            assert cand_feat_bf16.shape == (B, _K_MAX, _CAND_FEAT_COLS), (
                f"cand_feat_bf16 shape {cand_feat_bf16.shape} != {(B, _K_MAX, _CAND_FEAT_COLS)}"
            )
            cf_use = cand_feat_bf16

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    q_opp_rk4_raw_bk: jax.Array | None = None

    if use_q_opp_rank4:
        w_head_24 = _pack_w_head_24(
            params,
            use_q_rank4=use_q_rank4,
            fp32_matmul=fp32_matmul,
            w_q_rank4_opp=w_opp_eff,
        )
        if enc_sb is not None:
            assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
                f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
            )
            n_sb_in = int(enc_sb.shape[0])
            assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
            n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
            assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
                f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
            )
            raw_out_bk, q_rk4_raw_bk, q_opp_rk4_raw_bk = _run_all_k_sb_qb4_fwd(
                enc_sb,
                None if desc_u32_use is not None else desc_bk_use,
                valid_bk,
                params,
                shared_40,
                w_head_24,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                has_v73=has_v73,
                cand_feat_bk=cf_use,
                desc_u32=desc_u32_use,
            )
        else:
            assert encoded is not None
            n_sb = _choose_sb_per_tile_all_k(B) if sb_per_tile is None else int(sb_per_tile)
            assert n_sb in (_SB_PER_TILE_K, _SB_PER_TILE_K_LARGE), (
                f"sb_per_tile must be 4 or 8, got {n_sb}"
            )
            raw_out_bk, q_rk4_raw_bk, q_opp_rk4_raw_bk = _run_all_k_qb4_fwd(
                encoded,
                None if desc_u32_use is not None else desc_bk_use,
                valid_bk,
                params,
                shared_40,
                w_head_24,
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                has_v73=has_v73,
                cand_feat_bk=cf_use,
                desc_u32=desc_u32_use,
            )
    else:
        n_sub_sol: int | None = None
        if (
            enc_sb is not None
            and (int(enc_sb.shape[-1]) % 128 == 0)
            and (not use_q_rank4)
            and (not use_actor_q_pub)
            and (not has_v73)
            and (not fp32_matmul)
            and os.environ.get("HYDRA3_EDIT_SCORER_SOL", "1") != "0"
        ):
            from .edit_scorer_actor1ch_sol_vmem import choose_n_sub_actor1ch_sol

            assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
                f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
            )
            n_sb_in = int(enc_sb.shape[0])
            assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
            cand_n_sub = (
                choose_n_sub_actor1ch_sol(n_sb_in)
                if sb_per_tile is None
                else (int(sb_per_tile) if int(sb_per_tile) in (4, 8) else None)
            )
            if cand_n_sub is not None and (n_sb_in % (2 * cand_n_sub) == 0):
                n_sub_sol = cand_n_sub

        if n_sub_sol is not None:
            from .edit_scorer_actor1ch_sol_vmem import get_actor1ch_sol_core_op

            assert enc_sb is not None
            sol_op = get_actor1ch_sol_core_op(n_sub=n_sub_sol, interpret=interpret)
            raw_out_bk = sol_op(
                enc_sb,
                desc_bk_use,
                valid_bk,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                params["scorer.w_out"],
            )
            q_rk4_raw_bk = jnp.zeros((B, _K_MAX, 4), dtype=jnp.float32)
        else:
            w_head_8 = _pack_w_head_8(
                params,
                use_q_rank4=use_q_rank4,
                use_actor_q_pub=use_actor_q_pub,
                fp32_matmul=fp32_matmul,
            )

            if enc_sb is not None:
                assert desc_bk_use.shape[0] == B and valid_bk.shape[0] == B, (
                    f"orig_B={B} mismatch with desc_bk {desc_bk_use.shape} / valid_bk {valid_bk.shape}"
                )
                n_sb_in = int(enc_sb.shape[0])
                assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
                n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
                assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
                    f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
                )
                core_sb_op = _get_all_k_sb_core_op(
                    fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
                )
                if has_v73:
                    assert cf_use is not None
                    raw_out_bk, q_rk4_raw_bk = core_sb_op(
                        enc_sb,
                        desc_bk_use,
                        valid_bk,
                        cf_use,
                        params["scorer.w_tile_prim"],
                        params["scorer.w_tile_edit"],
                        params["scorer.w_seat"],
                        params["scorer.w_glob"],
                        params["scorer.w_hero_seat"],
                        params["scorer.w_cand_feat"],
                        params["scorer.w_mid"],
                        params["scorer.b_mid"],
                        shared_40,
                        w_head_8,
                    )
                else:
                    raw_out_bk, q_rk4_raw_bk = core_sb_op(
                        enc_sb,
                        desc_bk_use,
                        valid_bk,
                        params["scorer.w_tile_prim"],
                        params["scorer.w_tile_edit"],
                        params["scorer.w_seat"],
                        params["scorer.w_glob"],
                        params["scorer.w_mid"],
                        params["scorer.b_mid"],
                        shared_40,
                        w_head_8,
                    )
            else:
                assert encoded is not None
                n_sb = _choose_sb_per_tile_all_k(B) if sb_per_tile is None else int(sb_per_tile)
                assert n_sb in (_SB_PER_TILE_K, _SB_PER_TILE_K_LARGE), (
                    f"sb_per_tile must be 4 or 8, got {n_sb}"
                )
                core_op = _get_all_k_core_op(
                    fp32_matmul=fp32_matmul, interpret=interpret, n_sb=n_sb, has_v73=has_v73
                )
                if has_v73:
                    assert cf_use is not None
                    raw_out_bk, q_rk4_raw_bk = core_op(
                        encoded,
                        desc_bk_use,
                        valid_bk,
                        cf_use,
                        params["scorer.w_tile_prim"],
                        params["scorer.w_tile_edit"],
                        params["scorer.w_seat"],
                        params["scorer.w_glob"],
                        params["scorer.w_hero_seat"],
                        params["scorer.w_cand_feat"],
                        params["scorer.w_mid"],
                        params["scorer.b_mid"],
                        shared_40,
                        w_head_8,
                    )
                else:
                    raw_out_bk, q_rk4_raw_bk = core_op(
                        encoded,
                        desc_bk_use,
                        valid_bk,
                        params["scorer.w_tile_prim"],
                        params["scorer.w_tile_edit"],
                        params["scorer.w_seat"],
                        params["scorer.w_glob"],
                        params["scorer.w_mid"],
                        params["scorer.b_mid"],
                        shared_40,
                        w_head_8,
                    )

    vf = valid_bk.astype(jnp.float32)
    if use_q_rank4:
        q_rk4_bk = (q_rk4_raw_bk + _f32(params["scorer.b_q_rank4"])[None, None, :]) * vf[..., None]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        if fix_qmse_jacobian:
            logits_bk = reprice_q_rank4_st(q_rk4_bk, u4_vec, eta=0.25) * vf
        else:
            q_probs = jax.nn.softmax(q_rk4_bk, axis=-1)
            logits_bk = jnp.sum(q_probs * u4_vec[None, None, :], axis=-1) * vf
        regret_bk = None
        if emit_regret_head:
            regret_bk = (raw_out_bk + _f32(params["scorer.b_out"])[0]) * vf
    elif use_actor_q_pub:
        raw_plus_b = raw_out_bk + _f32(params["scorer.b_out"])[0]
        cap = float(cfg.logit_softcap)
        logits_bk = ((cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b) * vf
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])[None, None, :]
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((1, 1, 4), dtype=jnp.float32)
        )
        q_rk4_bk = (q_rk4_raw_bk + b_q_pub) * vf[..., None]
        regret_bk = None
    else:
        raw_plus_b = raw_out_bk + _f32(params["scorer.b_out"])[0]
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        logits_bk = ((cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b) * vf
        q_rk4_bk = None
        regret_bk = None

    q_opp_rk4_bk: jax.Array | None = None
    if use_q_opp_rank4:
        assert q_opp_rk4_raw_bk is not None
        b_opp_vec = (
            _f32(b_opp_eff).reshape(1, 1, 3, 4)
            if b_opp_eff is not None
            else jnp.zeros((1, 1, 3, 4), dtype=jnp.float32)
        )
        q_opp_rk4_bk = (q_opp_rk4_raw_bk + b_opp_vec) * vf[..., None, None]

    if return_dense_bk or (desc_i8 is None) or (cand_offsets is None):
        if return_q_opp_rank4:
            return logits_bk, q_rk4_bk, regret_bk, q_opp_rk4_bk
        return logits_bk, q_rk4_bk, regret_bk

    TC = desc_i8.shape[0]
    offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
    flat_dst = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, jnp.int32(TC)), jnp.int32(TC))
    action_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(logits_bk)[:TC]
    q_rk4 = None
    if q_rk4_bk is not None:
        q_rk4 = jnp.zeros((TC + 1, 4), dtype=jnp.float32).at[flat_dst].add(q_rk4_bk)[:TC]
    regret_logits = None
    if regret_bk is not None:
        regret_logits = jnp.zeros((TC + 1,), dtype=jnp.float32).at[flat_dst].add(regret_bk)[:TC]
    if return_q_opp_rank4:
        q_opp_rk4: jax.Array | None = None
        if q_opp_rk4_bk is not None:
            q_opp_rk4 = (
                jnp.zeros((TC + 1, 3, 4), dtype=jnp.float32).at[flat_dst].add(q_opp_rk4_bk)[:TC]
            )
        return action_logits, q_rk4, regret_logits, q_opp_rk4
    return action_logits, q_rk4, regret_logits


def edit_scorer_all_k_qboost4_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    *,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    legal_mask: jax.Array | None = None,
    return_dense_bk: bool = False,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    w_q_rank4_opp: jax.Array | None = None,
    b_q_rank4_opp: jax.Array | None = None,
    fp32_matmul: bool = False,
    interpret: bool = False,
    sb_per_tile: int | None = None,
    enc_sb: jax.Array | None = None,
    orig_B: int | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Forward-only 24-ch (`_HEAD_CH_PAD_QB4 = 24`) VMEM Pallas All-K helper for 4-seat QBoost sweeps."""
    return edit_scorer_all_k_vmem(
        params,
        cfg,
        encoded,
        desc_i8,
        cand_game_id,
        desc_bk=desc_bk,
        desc_u32=desc_u32,
        cand_feat_bf16=cand_feat_bf16,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        legal_mask=legal_mask,
        return_dense_bk=return_dense_bk,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        return_q_rank4=return_q_rank4,
        return_q_opp_rank4=True,
        w_q_rank4_opp=w_q_rank4_opp,
        b_q_rank4_opp=b_q_rank4_opp,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        sb_per_tile=sb_per_tile,
        enc_sb=enc_sb,
        orig_B=orig_B,
    )


def edit_scorer_all_k_multihead_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    w_readouts_bf16: jax.Array,
    b_out_f32: jax.Array | None = None,
    *,
    cand_feat_bf16: jax.Array | None = None,
    sb_per_tile: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Forward-only multi-head (1 <= M <= 24) VMEM All-K readout reusing `_HEAD_CH_PAD_QB4 = 24`.

    Zero-pads `w_readouts_bf16 [M, W]` to `[24, W]` and invokes `_edit_scorer_all_k_sb_fwd_pallas`
    on TPU (or when `interpret=True`) so all `M <= 24` readouts share one VMEM MXU matmul with
    zero HBM traffic for `sc_mid_act`. Falls back to pure-JAX `extract_all_k_sc_mid_act`
    (`use_fast_sigmoid_tanh=True`) on CPU for fast bit-equivalent unit testing.

    Applies exact FP32 `+ b_out` and `cap * tanh(raw / cap)` (when `cfg.logit_softcap > 0` for
    non-PrivQ actors), masks illegal slots `k >= legal_counts` with `-1e9`, and returns
    `(logits_bkm [B, K, M] f32, best_bm [B, M] i32)`.
    """
    B, K = int(desc_bk.shape[0]), int(desc_bk.shape[1])
    W = int(enc_sb.shape[-1])
    if w_readouts_bf16.ndim != 2:
        raise ValueError(f"w_readouts_bf16 must be 2D [M, W], got {w_readouts_bf16.shape}")
    M = int(w_readouts_bf16.shape[0])
    if not (1 <= M <= _HEAD_CH_PAD_QB4):
        raise ValueError(
            f"w_readouts_bf16 head count M must be in [1, {_HEAD_CH_PAD_QB4}], got {M}"
        )
    if int(w_readouts_bf16.shape[1]) != W:
        raise ValueError(f"w_readouts_bf16 width {w_readouts_bf16.shape[1]} != enc width {W}")

    b_src = (
        _f32(params["scorer.b_out"])[0]
        if b_out_f32 is None
        else jnp.asarray(b_out_f32, dtype=jnp.float32)
    )
    if b_src.ndim == 0:
        b_vec = b_src[None, None, None]
    elif b_src.ndim == 1 and int(b_src.shape[0]) in (1, M):
        b_vec = b_src[None, None, :]
    else:
        raise ValueError(f"b_out_f32 must be scalar, (1,), or ({M},), got {b_src.shape}")

    slot_k = jnp.arange(K, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, K)[:, None]
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    has_v73 = "scorer.w_hero_seat" in params
    cf_use: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        cf_use = (
            jnp.zeros((B, K, _CAND_FEAT_COLS), dtype=mat_dtype)
            if cand_feat_bf16 is None
            else cand_feat_bf16
        )

    run_pallas = (
        (interpret or _is_tpu_lowering_target()) if use_pallas is None else bool(use_pallas)
    )
    if run_pallas:
        if K != _K_MAX:
            raise ValueError(f"Pallas multihead VMEM path requires K={_K_MAX}, got {K}")
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        zero_m = jnp.asarray(0.0, dtype=mat_dtype)
        if enc_m.shape[1] == 39:
            n_sb_raw = (B + 2) // 3
            n_sb_use = n_sb_raw + (n_sb_raw & 1)
            b_pad_sb = n_sb_use * 3
            if b_pad_sb > enc_m.shape[0]:
                enc_m = jnp.pad(
                    enc_m, ((0, b_pad_sb - enc_m.shape[0]), (0, 0), (0, 0)), constant_values=zero_m
                )
            enc_m = jnp.pad(
                enc_m[:b_pad_sb].reshape(n_sb_use, 117, W),
                ((0, 0), (0, 11), (0, 0)),
                constant_values=zero_m,
            )
        elif enc_m.shape[1] == 128:
            if int(enc_m.shape[0]) % 2 != 0:
                enc_m = jnp.pad(enc_m, ((0, 1), (0, 0), (0, 0)), constant_values=zero_m)
        else:
            raise ValueError(f"Expected enc_sb [n_sb, 128, W] or [B, 39, W], got {enc_sb.shape}")

        n_sb_in = int(enc_m.shape[0])
        if B > n_sb_in * 3:
            raise ValueError(f"Batch size B={B} exceeds enc_sb capacity {n_sb_in * 3}")
        n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
        assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
            f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
        )
        n_tiles = n_sb_in // (2 * n_sub)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        bm_src = (
            _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
        )
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate(
            [
                params["scorer.w_tile_prim"].astype(mat_dtype),
                params["scorer.w_tile_edit"].astype(mat_dtype),
            ],
            axis=0,
        )
        if has_v73:
            assert cf_use is not None
            cf_p: jax.Array | None = _pack_cand_feat_all_k_sb(
                cf_use, valid_bk, n_tiles, mat_dtype, n_sub=n_sub
            )
            w_sg_m = jnp.concatenate(
                [
                    params["scorer.w_seat"].astype(mat_dtype),
                    params["scorer.w_glob"].astype(mat_dtype),
                    params["scorer.w_hero_seat"].astype(mat_dtype),
                ],
                axis=0,
            )
            w_cf_t_m: jax.Array | None = jnp.swapaxes(
                params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1
            )
        else:
            cf_p = None
            w_sg_m = jnp.concatenate(
                [
                    params["scorer.w_seat"].astype(mat_dtype),
                    params["scorer.w_glob"].astype(mat_dtype),
                ],
                axis=0,
            )
            w_cf_t_m = None
        shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=zero_m,
        )
        w_m = w_readouts_bf16.astype(mat_dtype)
        w_head_24 = (
            jnp.pad(w_m, ((0, _HEAD_CH_PAD_QB4 - M), (0, 0)), constant_values=zero_m)
            if M < _HEAD_CH_PAD_QB4
            else w_m
        )
        out_24 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sg_m,
            params["scorer.w_mid"].astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_24,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
            head_ch_pad=_HEAD_CH_PAD_QB4,
        )
        bg = n_sub * _G_SUB_SB
        n_cand = bg * _K_MAX
        b_pad = n_tiles * bg
        trimmed = out_24[:, :, :n_cand].reshape(n_tiles, _HEAD_CH_PAD_QB4, bg, _K_MAX)
        raw_bkm = jnp.moveaxis(trimmed[:, :M, :, :], 1, -1).reshape(b_pad, _K_MAX, M)[:B, :, :]
    else:
        sc_mid_act = extract_all_k_sc_mid_act(
            params,
            cfg,
            enc_sb,
            desc_bk,
            legal_counts,
            cand_feat_bf16=cf_use,
            use_fast_sigmoid_tanh=True,
        )
        w_m = w_readouts_bf16.astype(mat_dtype)
        raw_bkm = lax.dot_general(
            sc_mid_act.astype(mat_dtype),
            w_m,
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST if fp32_matmul else None,
            preferred_element_type=jnp.float32,
        )

    logits_raw = raw_bkm + b_vec
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    if cap > 0.0:
        logits_capped = jnp.float32(cap) * jnp.tanh(logits_raw / jnp.float32(cap))
    else:
        logits_capped = logits_raw
    logits_bkm = jnp.where(valid_bk[..., None], logits_capped, jnp.float32(-1e9))
    best_bm = jnp.argmax(logits_bkm, axis=1).astype(jnp.int32)
    return logits_bkm, best_bm


# Kernel 2: 7-Game-Packed VMEM Chosen-Action EditScorer (PrivQCritic)


def _pack_encoded_chosen(
    encoded: jax.Array, n_tiles: int, mat_dtype: Any
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack `[B, 39, W]` into 16x7-game tiles:
    - `tiles`: `[n_tiles, 16, 256, W]` (16 sub-blocks x 238->256 tiles)
    - `seats`: `[n_tiles, 2, 256, W]` (2 halves x 56 games x 4 seats = 224->256 seats!)
    - `glob`:  `[n_tiles, 128, W]` (16 sub-blocks x 7->8 globals = 128 rows!)
    """
    B, S, W = encoded.shape
    assert S == 39 and W % 128 == 0
    b_pad = n_tiles * _BG_CHOSEN
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    enc_m = encoded.astype(mat_dtype)
    if b_pad > B:
        enc_m = jnp.pad(enc_m, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)

    tiles = enc_m[:, 0:34, :].reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB * 34, W)
    tiles = jnp.pad(tiles, ((0, 0), (0, 0), (0, 256 - _G_SUB * 34), (0, 0)), constant_values=zero_m)

    # 2 halves of 8*7=56 games -> 56*4=224 seats <= 256!
    seats = enc_m[:, 34:38, :].reshape(n_tiles, 2, 8 * _G_SUB * 4, W)
    seats = jnp.pad(
        seats, ((0, 0), (0, 0), (0, 256 - 8 * _G_SUB * 4), (0, 0)), constant_values=zero_m
    )

    glob = enc_m[:, 38:39, :].reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, W)
    glob = jnp.pad(glob, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    glob = glob.reshape(n_tiles, _SB_PER_TILE_CH * 8, W)  # [n_tiles, 128, W]
    return tiles, seats, glob


def _pack_hero_chosen(encoded: jax.Array, n_tiles: int, mat_dtype: Any) -> jax.Array:
    """Pack Hero `Seat[34]` `[B, 1, W]` -> `[n_tiles, 128, W]` matching `glob_pad` layout."""
    B, _, W = encoded.shape
    b_pad = n_tiles * _BG_CHOSEN
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    hero = encoded[:, 34:35, :].astype(mat_dtype)
    if b_pad > B:
        hero = jnp.pad(hero, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=zero_m)
    hero = hero.reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, W)
    hero = jnp.pad(hero, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    return hero.reshape(n_tiles, _SB_PER_TILE_CH * 8, W)


def _pack_cand_feat_chosen(chosen_cf: jax.Array, n_tiles: int, mat_dtype: Any) -> jax.Array:
    """Pack `chosen_cf [B, 16]` -> `[n_tiles, 128, 16]` `mat_dtype` (zeros on row 7 & `b >= B`)."""
    B = chosen_cf.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    cf = _as_cand_feat_mat(chosen_cf, mat_dtype)
    if b_pad > B:
        cf = jnp.pad(cf, ((0, b_pad - B), (0, 0)), constant_values=zero_m)
    cf = cf.reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, _CAND_FEAT_COLS)
    cf = jnp.pad(cf, ((0, 0), (0, 0), (0, 8 - _G_SUB), (0, 0)), constant_values=zero_m)
    return cf.reshape(n_tiles, _SB_PER_TILE_CH * 8, _CAND_FEAT_COLS)


def _unpack_d_encoded_chosen(
    d_tiles: jax.Array,  # [n_tiles, 16, 256, W]
    d_seats: jax.Array,  # [n_tiles, 2, 256, W]
    d_glob: jax.Array,  # [n_tiles, 128, W]
    B: int,
    *,
    d_hero: jax.Array | None = None,  # [n_tiles, 128, W]
) -> jax.Array:
    n_tiles, _, _, W = d_tiles.shape
    b_pad = n_tiles * _BG_CHOSEN
    dt = d_tiles[:, :, : _G_SUB * 34, :].reshape(b_pad, 34, W)[:B]
    ds = d_seats[:, :, : 8 * _G_SUB * 4, :].reshape(b_pad, 4, W)[:B]
    if d_hero is not None:
        dh = d_hero.reshape(n_tiles, _SB_PER_TILE_CH, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[
            :B
        ]
        ds = jnp.concatenate([ds[:, 0:1, :] + dh, ds[:, 1:4, :]], axis=1)
    dg = d_glob.reshape(n_tiles, _SB_PER_TILE_CH, 8, W)[:, :, :_G_SUB, :].reshape(b_pad, 1, W)[:B]
    return jnp.concatenate([dt, ds, dg], axis=1)


def _pack_desc_chosen(chosen_desc_2d: jax.Array, n_tiles: int) -> jax.Array:
    """Pack `chosen_desc_2d [B, 16]` i8 -> `[n_tiles, 4, 128, 128]` u32 (replicated along 128 lanes).

    Replicating along the minor 128-lane dim gives 100% native `(8, 128)` loads inside the
    16-subblock `lax.fori_loop` with zero 1D->2D casts and only ~4.8 MiB total at B=2048.
    """
    B = chosen_desc_2d.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    valid = jnp.ones((B,), dtype=jnp.bool_)
    w0, w1, w2, w3 = _pack_desc_4words_u32(chosen_desc_2d, valid)  # each [B] u32
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, B] u32
    if b_pad > B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - B)), constant_values=jnp.uint32(0))
    # [4, n_tiles, 16, 7] -> pad 7 -> 8 -> [n_tiles, 4, 128] -> broadcast [n_tiles, 4, 128, 128]
    w_all = w_all.reshape(4, n_tiles, _SB_PER_TILE_CH, _G_SUB)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB)), constant_values=jnp.uint32(0))
    w_all = jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, _SB_PER_TILE_CH * 8)
    return jnp.broadcast_to(w_all[..., None], (n_tiles, 4, _SB_PER_TILE_CH * 8, 128))


def _unpack_head_out_chosen(out_8x128: jax.Array, B: int) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, 128]` f32 -> `(raw_out [B], q_rk4_raw [B, 4])`."""
    n_tiles = out_8x128.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    trimmed = out_8x128.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_CH, 8)[:, :, :, :_G_SUB]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad)[:B]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, _BG_CHOSEN), 1, -1).reshape(
        b_pad, 4
    )[:B, :]
    return raw_out, q_rk4


def _pack_dy_chosen(d_raw_out: jax.Array, d_q_rk4: jax.Array, n_tiles: int) -> jax.Array:
    """Pack `(d_raw_out [B], d_q_rk4 [B, 4])` -> `[n_tiles, 8, 128]` f32 (padded slots exact 0)."""
    B = d_raw_out.shape[0]
    b_pad = n_tiles * _BG_CHOSEN
    ch0 = d_raw_out.astype(jnp.float32)[:, None]  # [B, 1]
    ch14 = d_q_rk4.astype(jnp.float32)  # [B, 4]
    ch57 = jnp.zeros((B, 3), dtype=jnp.float32)  # [B, 3]
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)  # [B, 8]
    if b_pad > B:
        dy8 = jnp.pad(dy8, ((0, b_pad - B), (0, 0)), constant_values=jnp.float32(0.0))
    dy8 = dy8.reshape(n_tiles, _SB_PER_TILE_CH, _G_SUB, _HEAD_CH_PAD)
    dy8 = jnp.transpose(dy8, (0, 3, 1, 2))  # [n_tiles, 8, 16, 7]
    dy8 = jnp.pad(dy8, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB)), constant_values=jnp.float32(0.0))
    return dy8.reshape(n_tiles, _HEAD_CH_PAD, _SB_PER_TILE_CH * 8)


def _build_chosen_selectors(
    desc_ref,  # VMEM [4, 128, 128] u32
    m3_buf,  # VMEM [16, 32, 256] mat_dtype (stacked [M_pri_8; M_ed0_8; M_ed1_8; zeros_8])
    msrc_buf,  # VMEM [2, 64, 256] mat_dtype (2 halves x 56 games -> 224<=256 seats)
    wsh_buf,  # VMEM [128, 128] mat_dtype
    mask4_buf,  # VMEM [4, 128, 128] f32 (valid masks: 0=pri, 1=ed0, 2=ed1, 3=src)
    *,
    mat_dtype: Any,
    include_chi_geom: bool = False,
) -> None:
    """Decode 112 chosen actions into `m3_buf`, `msrc_buf`, `wsh_buf`, `mask4_buf` (<= 16 VREGs)."""
    g_loc8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    cols256_8 = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
    z8_256 = jnp.zeros((8, 256), dtype=mat_dtype)

    def _sb_body(s, _):
        r0 = s * 8
        w0 = desc_ref[0, pl.ds(r0, 8), :]
        w1 = desc_ref[1, pl.ds(r0, 8), :]
        w2 = desc_ref[2, pl.ds(r0, 8), :]
        w3 = desc_ref[3, pl.ds(r0, 8), :]
        m_sh8, pri_c, ed0_c, ed1_c, src_rel, m_pri, m_ed0, m_ed1 = _decode_chunk_2d(
            w0,
            w1,
            w2,
            w3,
            g_loc8,
            include_seat_glob_in_msh=False,
            mat_dtype=mat_dtype,
            include_chi_geom=include_chi_geom,
        )
        wsh_buf[pl.ds(r0, 8), :] = m_sh8
        mask4_buf[0, pl.ds(r0, 8), :] = m_pri.astype(jnp.float32)
        mask4_buf[1, pl.ds(r0, 8), :] = m_ed0.astype(jnp.float32)
        mask4_buf[2, pl.ds(r0, 8), :] = m_ed1.astype(jnp.float32)
        mask4_buf[3, pl.ds(r0, 8), :] = (src_rel >= 0).astype(jnp.float32)

        mp8 = (cols256_8 == jnp.concatenate([pri_c, pri_c], axis=1)).astype(mat_dtype)
        me0 = (cols256_8 == jnp.concatenate([ed0_c, ed0_c], axis=1)).astype(mat_dtype)
        me1 = (cols256_8 == jnp.concatenate([ed1_c, ed1_c], axis=1)).astype(mat_dtype)
        m3_buf[s, :, :] = jnp.concatenate([mp8, me0, me1, z8_256], axis=0)

        # Seat selector in half h = s // 8, sub-slot q = s % 8 (each sub-slot owns 7*4 = 28 seats!)
        h = lax.shift_right_logical(s.astype(jnp.uint32), jnp.uint32(3)).astype(jnp.int32)
        q = s - h * 8
        src_abs = jnp.where(src_rel >= 0, q * (_G_SUB * 4) + src_rel, -1)
        ms8 = (cols256_8 == jnp.concatenate([src_abs, src_abs], axis=1)).astype(mat_dtype)
        msrc_buf[h, pl.ds(q * 8, 8), :] = ms8

    lax.fori_loop(0, _SB_PER_TILE_CH, _sb_body, None)


def _edit_scorer_chosen_fwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 128, 128] u32
    w_tp: jax.Array,  # [W, W] mat_dtype
    w_te: jax.Array,  # [W, W] mat_dtype
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, 128, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, 128, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
) -> jax.Array:
    n_tiles, _, _, W = tiles_pad.shape
    has_v73 = hero_pad is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: zero mixed F32 x BF16 tpu.matmul!
    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
        idx += 1
        wtp_ref = refs[idx]
        idx += 1
        wte_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        m3_buf = refs[idx]
        idx += 1
        msrc_buf = refs[idx]
        idx += 1
        wsh_buf = refs[idx]
        idx += 1
        mask4_buf = refs[idx]
        idx += 1
        tpri_buf = refs[idx]
        idx += 1
        ted01_buf = refs[idx]
        idx += 1
        ssrc_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        psh_buf = refs[idx]

        _build_chosen_selectors(
            desc_ref,
            m3_buf,
            msrc_buf,
            wsh_buf,
            mask4_buf,
            mat_dtype=mat_dtype,
            include_chi_geom=has_v73,
        )

        # 1. Gather ONLY chosen tiles via ONE [32, 256] @ [256, W] MXU matmul per 7-game sub-block!
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)  # [32, W]
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        # 2. Gather chosen seats via TWO [64, 256] @ [256, W] MXU matmuls!
        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # 3. Compact [128, W] / [256, W] projections (exact BF16 rounding match to model.py!)
        tpri_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(
            wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32
        if has_v73:
            p_hero = (
                lax.dot_general(hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw)
                .astype(mat_dtype)
                .astype(jnp.float32)
            )
            p_cf = lax.dot_general(cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            p_sh_acc = p_sh_acc + p_hero + p_cf
        psh_buf[...] = p_sh_acc

        # 4. Zero-spill (64, 128) Sum terms + Layer-1 SiLU (<= 20 VREGs!)
        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    + tpri_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + 64, :]
                    + ted01_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + 64, :]
                    + ted01_buf[128 + r : 192 + r, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + 64, :]
                    + ssrc_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + 64, :]
                    + psh_buf[r : r + 64, c : c + 128]
                )
                h1_buf[r : r + 64, c : c + 128] = jax.nn.silu(a_c).astype(mat_dtype)

        # 5. Layer-2 pre-act residual INSIDE SiLU (zero-spill (64, 128)!) + pure mat_dtype Head Projection
        tpri_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(tpri_buf, h1_buf, bmid_ref, ssrc_buf, N=128, W=W, mat_dtype=mat_dtype)

        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(whead_v, ssrc_buf[...], (((1,), (1,)), ((), ())), **dot_kw)

    in_specs: list[Any] = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, 128, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, 128, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, w_tp, w_te, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    scratch = (
        pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf (0.25 MiB)
        pltpu.VMEM((2, 64, 256), mat_dtype),  # msrc_buf (0.06 MiB)
        pltpu.VMEM((128, 128), mat_dtype),  # wsh_buf (0.03 MiB)
        pltpu.VMEM((4, 128, 128), jnp.float32),  # mask4_buf (0.25 MiB)
        pltpu.VMEM((128, W), mat_dtype),  # tpri_buf (0.09 MiB, reused for mid)
        pltpu.VMEM((256, W), mat_dtype),  # ted01_buf (0.19 MiB)
        pltpu.VMEM((128, W), mat_dtype),  # ssrc_buf (0.09 MiB, reused for h2)
        pltpu.VMEM((128, W), mat_dtype),  # h1_buf (0.09 MiB)
        pltpu.VMEM((128, W), jnp.float32),  # psh_buf (0.19 MiB)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_fwd",
    )(*in_args)


def _edit_scorer_chosen_bwd_pallas(
    tiles_pad: jax.Array,  # [n_tiles, 16, 256, W] mat_dtype
    seats_pad: jax.Array,  # [n_tiles, 2, 256, W] mat_dtype
    glob_pad: jax.Array,  # [n_tiles, 128, W] mat_dtype
    desc_w4: jax.Array,  # [n_tiles, 4, 128, 128] u32
    dy_8x128: jax.Array,  # [n_tiles, 8, 128] f32
    w_tp: jax.Array,  # [W, W] mat_dtype
    w_te: jax.Array,  # [W, W] mat_dtype
    w_seat: jax.Array,  # [W, W] mat_dtype
    w_glob: jax.Array,  # [W, W] mat_dtype
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
    hero_pad: jax.Array | None = None,  # [n_tiles, 128, W] mat_dtype (v7.3)
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, 128, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_tiles, _, _, W = tiles_pad.shape
    has_v73 = hero_pad is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    # Defensive mat_dtype enforcement: zero mixed F32 x BF16 tpu.matmul!
    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert cand_feat_pad is not None and w_hero is not None and w_cf_t is not None
        hero_pad = hero_pad.astype(mat_dtype)
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _bwd_kernel(*refs):
        idx = 0
        tiles_ref = refs[idx]
        idx += 1
        seats_ref = refs[idx]
        idx += 1
        glob_ref = refs[idx]
        idx += 1
        hero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        desc_ref = refs[idx]
        idx += 1
        dy_ref = refs[idx]
        idx += 1
        wtp_ref = refs[idx]
        idx += 1
        wte_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1

        dtiles_out = refs[idx]
        idx += 1
        dseats_out = refs[idx]
        idx += 1
        dglob_out = refs[idx]
        idx += 1
        dhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwtp_out = refs[idx]
        idx += 1
        dwte_out = refs[idx]
        idx += 1
        dwseat_out = refs[idx]
        idx += 1
        dwglob_out = refs[idx]
        idx += 1
        dwhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        dwtp_acc = refs[idx]
        idx += 1
        dwte_acc = refs[idx]
        idx += 1
        dwseat_acc = refs[idx]
        idx += 1
        dwglob_acc = refs[idx]
        idx += 1
        dwhero_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
        idx += 1

        m3_buf = refs[idx]
        idx += 1
        msrc_buf = refs[idx]
        idx += 1
        wsh_buf = refs[idx]
        idx += 1
        mask4_buf = refs[idx]
        idx += 1
        tpri_buf = refs[idx]
        idx += 1
        ted01_buf = refs[idx]
        idx += 1
        ssrc_buf = refs[idx]
        idx += 1
        a_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        mid_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dv_f_buf = refs[idx]
        idx += 1
        dh1_f_buf = refs[idx]
        idx += 1
        dtpri_buf = refs[idx]
        idx += 1
        dted01_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtp_acc[...] = z_ww
            dwte_acc[...] = z_ww
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            if has_v73:
                dwhero_acc[...] = z_ww
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        _build_chosen_selectors(
            desc_ref,
            m3_buf,
            msrc_buf,
            wsh_buf,
            mask4_buf,
            mat_dtype=mat_dtype,
            include_chi_geom=has_v73,
        )

        # 1. Selective VMEM Remat
        def _gather_sb(s, _):
            r0 = s * 8
            t32 = lax.dot_general(
                m3_buf[s, :, :], tiles_ref[s, :, :], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            tpri_buf[pl.ds(r0, 8), :] = t32[0:8, :]
            ted01_buf[pl.ds(r0, 8), :] = t32[8:16, :]
            ted01_buf[pl.ds(128 + r0, 8), :] = t32[16:24, :]

        lax.fori_loop(0, _SB_PER_TILE_CH, _gather_sb, None)

        ssrc_buf[0:64, :] = lax.dot_general(
            msrc_buf[0, :, :], seats_ref[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[64:128, :] = lax.dot_general(
            msrc_buf[1, :, :], seats_ref[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # Store projections in temporary dead buffers so Layer-1 (64, 128) SiLU stays <= 20 VREGs!
        mid_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h2_buf[...] = lax.dot_general(
            glob_ref[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            p_hero = (
                lax.dot_general(hero_ref[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw)
                .astype(mat_dtype)
                .astype(jnp.float32)
            )
            p_cf = lax.dot_general(cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            p_sh_acc = p_sh_acc + p_hero + p_cf
        dv_f_buf[...] = p_sh_acc

        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                a_c = (
                    h2_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    + mid_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + 64, :]
                    + dted01_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + 64, :]
                    + dted01_buf[128 + r : 192 + r, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + 64, :]
                    + dtpri_buf[r : r + 64, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + 64, :]
                    + dv_f_buf[r : r + 64, c : c + 128]
                )
                sig_a = jax.nn.sigmoid(a_c)
                h1_buf[r : r + 64, c : c + 128] = (a_c * sig_a).astype(mat_dtype)
                # Cache dsilu(a) directly in a_buf -> zero SFU exp/div in Layer-1 Bwd!
                a_buf[r : r + 64, c : c + 128] = sig_a * (1.0 + a_c * (1.0 - sig_a))

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=128,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_f_buf,
        )

        # 2. Backprop Head (pure mat_dtype whead_v!) & zero-SFU (64, 128) Layer-2 SiLU Bwd
        dy_m = dy_ref[...].astype(mat_dtype)  # [8, 128]
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(
            dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_f_buf, h2_buf, dbmid_acc, N=128, W=W, mat_dtype=mat_dtype
        )

        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_f_buf[...] = lax.dot_general(
            h2_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )  # [128, W] f32

        # 3. Zero-spill, zero-SFU (64, 128) Layer-1 SiLU Bwd -> masked term gradients (<= 20 VREGs!)
        # Buffer mapping: mid_buf=da_m, h2_buf=dp_pri, dted01_buf=dp_ed01, dtpri_buf=dp_src
        for r in range(0, 128, 64):
            for c in range(0, W, 128):
                dh1_c = dh1_f_buf[r : r + 64, c : c + 128] + dv_f_buf[r : r + 64, c : c + 128]
                da_c = dh1_c * a_buf[r : r + 64, c : c + 128]
                mid_buf[r : r + 64, c : c + 128] = da_c.astype(mat_dtype)
                h2_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[0, r : r + 64, :]).astype(
                    mat_dtype
                )
                dted01_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[1, r : r + 64, :]).astype(
                    mat_dtype
                )
                dted01_buf[128 + r : 192 + r, c : c + 128] = (
                    da_c * mask4_buf[2, r : r + 64, :]
                ).astype(mat_dtype)
                dtpri_buf[r : r + 64, c : c + 128] = (da_c * mask4_buf[3, r : r + 64, :]).astype(
                    mat_dtype
                )

        # 4. Backprop Projections + Shared Table (+ Hero & cand_feat in v7.3)
        dsh_acc[...] = dsh_acc[...] + lax.dot_general(
            wsh_buf[...], mid_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            h2_buf[...], tpri_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            dted01_buf[...], ted01_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            dtpri_buf[...], ssrc_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            mid_buf[...], glob_ref[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                mid_buf[...], hero_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # Compute d_ssrc BEFORE overwriting dtpri_buf (which currently holds dp_src!)
        d_ssrc = lax.dot_general(
            dtpri_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            h2_buf[...], wtp_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            dted01_buf[...], wte_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dglob_out[...] = lax.dot_general(
            mid_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            dhero_out[...] = lax.dot_general(
                mid_buf[...], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # 5. Zero-HBM-Scatter MXU Scatter-Add back into d_tiles & d_seats!
        z8_w = jnp.zeros((8, W), dtype=mat_dtype)

        def _scatter_sb(s, _):
            r0 = s * 8
            dt32 = jnp.concatenate(
                [
                    dtpri_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(r0, 8), :],
                    dted01_buf[pl.ds(128 + r0, 8), :],
                    z8_w,
                ],
                axis=0,
            )  # [32, W]
            dtiles_out[s, :, :] = lax.dot_general(
                m3_buf[s, :, :], dt32, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        lax.fori_loop(0, _SB_PER_TILE_CH, _scatter_sb, None)

        dseats_out[0, :, :] = lax.dot_general(
            msrc_buf[0, :, :], d_ssrc[0:64, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dseats_out[1, :, :] = lax.dot_general(
            msrc_buf[1, :, :], d_ssrc[64:128, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtp_out[...] = dwtp_acc[...]
            dwte_out[...] = dwte_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            if has_v73:
                dwhero_out[...] = dwhero_acc[...]
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
    ]
    in_args: list[Any] = [tiles_pad, seats_pad, glob_pad]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)))
        in_specs.append(pl.BlockSpec((None, 128, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.extend([hero_pad, cand_feat_pad])
    in_specs.extend(
        [
            pl.BlockSpec((None, 4, 128, 128), lambda bi: (bi, 0, 0, 0)),
            pl.BlockSpec((None, _HEAD_CH_PAD, 128), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([desc_w4, dy_8x128, w_tp, w_te, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_tiles, _SB_PER_TILE_CH, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 2, 256, W), mat_dtype),
        jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((None, _SB_PER_TILE_CH, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 2, 256, W), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((n_tiles, 128, W), mat_dtype))
        out_specs_list.append(pl.BlockSpec((None, 128, W), lambda bi: (bi, 0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((W, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    if has_v73:
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((W, W), jnp.float32),
                jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32),
            ]
        )
        out_specs_list.extend(
            [
                pl.BlockSpec((W, W), lambda bi: (0, 0)),
                pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)),
            ]
        )
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
    ]
    if has_v73:
        scratch_list.extend(
            [
                pltpu.VMEM((W, W), jnp.float32),  # dwhero_acc
                pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32),  # dwcf_acc
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
            pltpu.VMEM((_SB_PER_TILE_CH, 32, 256), mat_dtype),  # m3_buf
            pltpu.VMEM((2, 64, 256), mat_dtype),  # msrc_buf
            pltpu.VMEM((128, 128), mat_dtype),  # wsh_buf
            pltpu.VMEM((4, 128, 128), jnp.float32),  # mask4_buf
            pltpu.VMEM((128, W), mat_dtype),  # tpri_buf
            pltpu.VMEM((256, W), mat_dtype),  # ted01_buf
            pltpu.VMEM((128, W), mat_dtype),  # ssrc_buf
            pltpu.VMEM((128, W), jnp.float32),  # a_buf
            pltpu.VMEM((128, W), mat_dtype),  # h1_buf
            pltpu.VMEM((128, W), mat_dtype),  # mid_buf (-> da_m)
            pltpu.VMEM((128, W), mat_dtype),  # h2_buf (-> dv_m -> dp_pri)
            pltpu.VMEM((128, W), jnp.float32),  # dv_f_buf (p_sh -> dh2 -> dv_f)
            pltpu.VMEM((128, W), jnp.float32),  # dh1_f_buf
            pltpu.VMEM((128, W), mat_dtype),  # dtpri_buf (p_src -> dp_src -> dtpri)
            pltpu.VMEM((256, W), mat_dtype),  # dted01_buf (p_ed01 -> dp_ed01 -> dted01)
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_vmem_bwd",
    )(*in_args)


def _make_chosen_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            encoded: jax.Array,  # [B, 39, W]
            chosen_desc_2d: jax.Array,  # [B, 16] i8
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,  # [40, W]
            w_head_8: jax.Array,  # [8, W]
        ) -> tuple[jax.Array, jax.Array]:
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
            tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
            desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            out_8 = _edit_scorer_chosen_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp.astype(mat_dtype),
                w_te.astype(mat_dtype),
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_chosen(out_8, B)

        def _fwd(
            encoded, chosen_desc_2d, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
            tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
            desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tp_m = w_tp.astype(mat_dtype)
            w_te_m = w_te.astype(mat_dtype)
            w_seat_m = w_seat.astype(mat_dtype)
            w_glob_m = w_glob.astype(mat_dtype)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_chosen_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (encoded, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_chosen(out_8, B), res

        def _bwd(res, g_outs):
            (
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            B = d_raw_out.shape[0]
            n_tiles = tiles_p.shape[0]
            dy_8 = _pack_dy_chosen(d_raw_out, d_q_rk4, n_tiles)
            (
                d_tiles_p,
                d_seats_p,
                d_glob_p,
                dw_tp,
                dw_te,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh128,
                dw_head8,
            ) = _edit_scorer_chosen_bwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                dy_8,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            d_enc = _unpack_d_encoded_chosen(d_tiles_p, d_seats_p, d_glob_p, B)
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_sh40 = d_sh128[:_SHARED_PAD, :]
            raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
            return (typed[0], None, *typed[1:])

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        encoded: jax.Array,  # [B, 39, W]
        chosen_desc_2d: jax.Array,  # [B, 16] i8
        chosen_cf_2d: jax.Array,  # [B, 16] bf16/u16/f32
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,  # [40, W]
        w_head_8: jax.Array,  # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        hero_p = _pack_hero_chosen(encoded, n_tiles, mat_dtype)
        cf_p = _pack_cand_feat_chosen(chosen_cf_2d, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tp.astype(mat_dtype),
            w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_chosen(out_8, B)

    def _fwd_v73(
        encoded,
        chosen_desc_2d,
        chosen_cf_2d,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_hero,
        w_cand_feat,
        w_mid,
        b_mid,
        shared_40,
        w_head_8,
    ):
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        hero_p = _pack_hero_chosen(encoded, n_tiles, mat_dtype)
        cf_p = _pack_cand_feat_chosen(chosen_cf_2d, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tp_m = w_tp.astype(mat_dtype)
        w_te_m = w_te.astype(mat_dtype)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_hero_m = w_hero.astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                encoded,
                w_tp,
                w_te,
                w_seat,
                w_glob,
                w_hero,
                w_cand_feat,
                w_mid,
                b_mid,
                shared_40,
                w_head_8,
            )
        )
        res = (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_chosen(out_8, B), res

    def _bwd_v73(res, g_outs):
        (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        B = d_raw_out.shape[0]
        n_tiles = tiles_p.shape[0]
        dy_8 = _pack_dy_chosen(d_raw_out, d_q_rk4, n_tiles)
        (
            d_tiles_p,
            d_seats_p,
            d_glob_p,
            d_hero_p,
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh128,
            dw_head8,
        ) = _edit_scorer_chosen_bwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            dy_8,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        d_enc = _unpack_d_encoded_chosen(d_tiles_p, d_seats_p, d_glob_p, B, d_hero=d_hero_p)
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_sh40 = d_sh128[:_SHARED_PAD, :]
        raw_grads = (
            d_enc,
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid,
            d_sh40,
            dw_head8,
        )
        typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
        return (typed[0], None, None, *typed[1:])

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


def _pack_desc_chosen_sb(chosen_desc_2d: jax.Array, n_tiles: int, *, n_sub: int) -> jax.Array:
    """Compact pack `chosen_desc_2d [orig_B, 16]` i8 -> `[n_tiles, 4, 8, 128]` u32 (18x smaller HBM!)."""
    orig_B = chosen_desc_2d.shape[0]
    b_pad = n_tiles * n_sub * _G_SUB_SB
    m_ch = n_sub * 8
    valid = jnp.ones((orig_B,), dtype=jnp.bool_)
    w0, w1, w2, w3 = _pack_desc_4words_u32(chosen_desc_2d, valid)
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, orig_B] u32
    if b_pad > orig_B:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - orig_B)), constant_values=jnp.uint32(0))
    # [4, n_tiles, n_sub, 6] -> pad 6 -> 8 -> [4, n_tiles, m_ch] -> pad m_ch -> 1024 -> [n_tiles, 4, 8, 128]
    w_all = w_all.reshape(4, n_tiles, n_sub, _G_SUB_SB)
    w_all = jnp.pad(
        w_all, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB_SB)), constant_values=jnp.uint32(0)
    )
    w_all = w_all.reshape(4, n_tiles, m_ch)
    w_all = jnp.pad(w_all, ((0, 0), (0, 0), (0, 8 * 128 - m_ch)), constant_values=jnp.uint32(0))
    return jnp.swapaxes(w_all, 0, 1).reshape(n_tiles, 4, 8, 128)


def _unpack_head_out_chosen_sb(
    out_8xm: jax.Array, orig_B: int, *, n_sub: int
) -> tuple[jax.Array, jax.Array]:
    """Unpack `[n_tiles, 8, M_pad128]` f32 -> `(raw_out [orig_B], q_rk4_raw [orig_B, 4])`."""
    n_tiles = out_8xm.shape[0]
    m_ch = n_sub * 8
    bg = n_sub * _G_SUB_SB
    b_pad = n_tiles * bg
    trimmed = out_8xm[:, :, :m_ch].reshape(n_tiles, _HEAD_CH_PAD, n_sub, 8)[:, :, :, :_G_SUB_SB]
    raw_out = trimmed[:, 0, :, :].reshape(b_pad)[:orig_B]
    q_rk4 = jnp.moveaxis(trimmed[:, 1:5, :, :].reshape(n_tiles, 4, bg), 1, -1).reshape(b_pad, 4)[
        :orig_B, :
    ]
    return raw_out, q_rk4


def _pack_dy_chosen_sb(
    d_raw_out: jax.Array, d_q_rk4: jax.Array, n_tiles: int, *, n_sub: int
) -> jax.Array:
    """Pack `(d_raw_out [orig_B], d_q_rk4 [orig_B, 4])` -> `[n_tiles, 8, M_pad128]` f32 (padded slots = 0)."""
    orig_B = d_raw_out.shape[0]
    b_pad = n_tiles * n_sub * _G_SUB_SB
    m_ch = n_sub * 8
    m_pad128 = ((m_ch + 127) // 128) * 128
    ch0 = d_raw_out.astype(jnp.float32)[:, None]
    ch14 = d_q_rk4.astype(jnp.float32)
    ch57 = jnp.zeros((orig_B, 3), dtype=jnp.float32)
    dy8 = jnp.concatenate([ch0, ch14, ch57], axis=1)  # [orig_B, 8]
    if b_pad > orig_B:
        dy8 = jnp.pad(dy8, ((0, b_pad - orig_B), (0, 0)), constant_values=jnp.float32(0.0))
    dy8 = dy8.reshape(n_tiles, n_sub, _G_SUB_SB, _HEAD_CH_PAD)
    dy8 = jnp.transpose(dy8, (0, 3, 1, 2))  # [n_tiles, 8, n_sub, 6]
    dy8 = jnp.pad(
        dy8, ((0, 0), (0, 0), (0, 0), (0, 8 - _G_SUB_SB)), constant_values=jnp.float32(0.0)
    )
    dy8 = dy8.reshape(n_tiles, _HEAD_CH_PAD, m_ch)
    if m_pad128 > m_ch:
        dy8 = jnp.pad(dy8, ((0, 0), (0, 0), (0, m_pad128 - m_ch)), constant_values=jnp.float32(0.0))
    return dy8


def _pack_cand_feat_chosen_sb(
    chosen_cf: jax.Array, n_tiles: int, mat_dtype: Any, *, n_sub: int
) -> jax.Array:
    """Pack `chosen_cf [orig_B, 16]` -> `[n_tiles, m_ch, 16]` `mat_dtype` (zeros on rows 6..7 & `b >= orig_B`)."""
    orig_B = chosen_cf.shape[0]
    bg = n_sub * _G_SUB_SB
    m_ch = n_sub * 8
    b_pad = n_tiles * bg
    zero_m = jnp.float32(0.0) if mat_dtype == jnp.float32 else jnp.bfloat16(0.0)
    cf = _as_cand_feat_mat(chosen_cf, mat_dtype)
    if b_pad > orig_B:
        cf = jnp.pad(cf, ((0, b_pad - orig_B), (0, 0)), constant_values=zero_m)
    cf = cf.reshape(n_tiles, n_sub, _G_SUB_SB, _CAND_FEAT_COLS)
    cf = jnp.pad(cf, ((0, 0), (0, 0), (0, 8 - _G_SUB_SB), (0, 0)), constant_values=zero_m)
    return cf.reshape(n_tiles, m_ch, _CAND_FEAT_COLS)


def _decode_chosen_compact_sb(
    desc_ref,  # VMEM [4, 8, 128] u32
    meta_buf,  # VMEM [4, 8, 128] u32 (0=fb, 1=cnt_mask, 2=idx_tile, 3=idx_sg)
    *,
    has_v73: bool = False,
) -> None:
    """Decode ALL `<= 144` chosen actions ONCE on `(8, 128)` (128x less VPU work, ZERO scf.for!)."""
    u32 = jnp.uint32
    col_idx = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    g_local = col_idx & 7  # 128 % 8 == 0 -> exact game index 0..5 (6..7 pad)

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    valid = ((w0 & u32(0xFF)) != u32(0)) & (g_local < _G_SUB_SB)
    raw_kind = ((w0 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    kind = jnp.where(raw_kind >= 128, 0, jnp.minimum(raw_kind, 12))
    raw_src = ((w0 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    src_ok = raw_src < 4
    raw_pri = ((w0 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    pri_ok = raw_pri < 34

    fb = u32(1)
    fb = fb | ((~pri_ok).astype(u32) << u32(1))
    fb = fb | ((~src_ok).astype(u32) << u32(2))
    fb = fb | (u32(1) << (u32(3) + kind.astype(u32)))
    fb = fb | (src_ok.astype(u32) << u32(20))
    fb = fb | (pri_ok.astype(u32) << u32(21))

    b4 = (w1 & u32(0xFF)).astype(jnp.int32)
    b5 = ((w1 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b6 = ((w1 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    rf0 = ((w1 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro0 = rf0 < 34
    fb = fb | ((pri_ok & (b4 > 0) & (b4 < 128)).astype(u32) << u32(16))
    fb = fb | (((b5 > 0) & (b5 < 128)).astype(u32) << u32(17))
    fb = fb | (((b6 > 0) & (b6 < 128)).astype(u32) << u32(18))
    fb = fb | (ro0.astype(u32) << u32(22))

    rf1 = (w2 & u32(0xFF)).astype(jnp.int32)
    rf2 = ((w2 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    rf3 = ((w2 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b11 = ((w2 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    ro1 = rf1 < 34
    ro2 = rf2 < 34
    ro3 = rf3 < 34
    rr0 = ro0 & (b11 > 0) & (b11 < 128)
    fb = fb | (ro1.astype(u32) << u32(23))
    fb = fb | (ro2.astype(u32) << u32(24))
    fb = fb | (ro3.astype(u32) << u32(25))
    fb = fb | (rr0.astype(u32) << u32(26))

    b12 = (w3 & u32(0xFF)).astype(jnp.int32)
    b13 = ((w3 >> u32(8)) & u32(0xFF)).astype(jnp.int32)
    b14 = ((w3 >> u32(16)) & u32(0xFF)).astype(jnp.int32)
    b15 = ((w3 >> u32(24)) & u32(0xFF)).astype(jnp.int32)
    rr1 = ro1 & (b12 > 0) & (b12 < 128)
    rr2 = ro2 & (b13 > 0) & (b13 < 128)
    rr3 = ro3 & (b14 > 0) & (b14 < 128)
    fb = fb | (((b15 > 0) & (b15 < 128)).astype(u32) << u32(19))
    fb = fb | (rr1.astype(u32) << u32(27))
    fb = fb | (rr2.astype(u32) << u32(28))
    fb = fb | (rr3.astype(u32) << u32(29))
    fb = jnp.where(valid, fb, u32(0))
    meta_buf[0, :, :] = fb

    e01 = ro0 & ro1 & (rf0 == rf1)
    e02 = ro0 & ro2 & (rf0 == rf2)
    e03 = ro0 & ro3 & (rf0 == rf3)
    e12 = ro1 & ro2 & (rf1 == rf2)
    e13 = ro1 & ro3 & (rf1 == rf3)
    e23 = ro2 & ro3 & (rf2 == rf3)

    if0 = ro0
    if1 = ro1 & (~e01)
    if2 = ro2 & (~e02) & (~e12)
    if3 = ro3 & (~e03) & (~e13) & (~e23)

    ci0 = e01.astype(jnp.int32) + e02.astype(jnp.int32) + e03.astype(jnp.int32)
    ci1 = e12.astype(jnp.int32) + e13.astype(jnp.int32)
    ci2 = e23.astype(jnp.int32)

    hr0 = rr0 | (e01 & rr1) | (e02 & rr2) | (e03 & rr3)
    hr1 = rr1 | (e12 & rr2) | (e13 & rr3)
    hr2 = rr2 | (e23 & rr3)
    hr3 = rr3

    v_pri = valid & pri_ok
    v_src = valid & src_ok
    v_if0 = valid & if0
    v_if1 = valid & if1
    v_if2 = valid & if2
    v_if3 = valid & if3

    red_sum = (
        (v_if0 & hr0).astype(u32)
        + (v_if1 & hr1).astype(u32)
        + (v_if2 & hr2).astype(u32)
        + (v_if3 & hr3).astype(u32)
    )
    cnt30 = (
        (v_if0 & (ci0 == 0)).astype(u32)
        + (v_if1 & (ci1 == 0)).astype(u32)
        + (v_if2 & (ci2 == 0)).astype(u32)
        + v_if3.astype(u32)
    )
    cnt31 = (
        (v_if0 & (ci0 == 1)).astype(u32)
        + (v_if1 & (ci1 == 1)).astype(u32)
        + (v_if2 & (ci2 == 1)).astype(u32)
    )
    cnt32 = (v_if0 & (ci0 == 2)).astype(u32) + (v_if1 & (ci1 == 2)).astype(u32)
    cnt33 = (v_if0 & (ci0 == 3)).astype(u32)
    meta_buf[1, :, :] = (
        cnt30
        | (cnt31 << u32(4))
        | (cnt32 << u32(8))
        | (cnt33 << u32(12))
        | (red_sum << u32(16))
        | (v_pri.astype(u32) << u32(20))
        | (v_if0.astype(u32) << u32(21))
        | (v_if1.astype(u32) << u32(22))
        | (v_src.astype(u32) << u32(23))
    )

    hi3 = (g_local >= 3).astype(jnp.int32)
    g_base = (hi3 << 7) + (g_local - hi3 * 3) * 39
    pri_p1 = jnp.where(v_pri, (g_base + raw_pri + 1).astype(u32), u32(0))
    ed0_p1 = jnp.where(v_if0, (g_base + rf0 + 1).astype(u32), u32(0))
    ed1_p1 = jnp.where(v_if1, (g_base + rf1 + 1).astype(u32), u32(0))
    src_p1 = jnp.where(v_src, (g_base + 34 + raw_src + 1).astype(u32), u32(0))
    glob_p1 = jnp.where(valid, (g_base + 38 + 1).astype(u32), u32(0))
    meta_buf[2, :, :] = pri_p1 | (ed0_p1 << u32(8)) | (ed1_p1 << u32(16))
    idx_sg = src_p1 | (glob_p1 << u32(8))
    if has_v73:
        hero_p1 = jnp.where(valid, (g_base + 34 + 1).astype(u32), u32(0))
        chi_p1 = _chi_geom_p1_u32(valid, kind, pri_ok, ro0, ro1, raw_pri, rf0, rf1)
        idx_sg = idx_sg | (hero_p1 << u32(16)) | (chi_p1 << u32(24))
    meta_buf[3, :, :] = idx_sg


def _transpose_chosen_meta_row(meta_buf, tr_buf, row_i: int) -> None:
    """Transpose 128 packed chosen descriptors from row `row_i` via native `(8, 128)` load + `(128, 128)` XLU."""
    for w_i in range(4):
        m8 = meta_buf[w_i, :, :]  # Native (8, 128) VMEM load (1 VREG)
        tr_buf[w_i, :, :] = jnp.swapaxes(
            jnp.broadcast_to(m8[row_i : row_i + 1, :], (128, 128)), 0, 1
        )


def _expand_chosen_subblock_sb(
    tr_buf,  # VMEM [4, 128, 128] u32
    tr_off: int,  # (s & 15) * 8 in 0..120
    wsh_buf,  # VMEM [M_ch, 128] mat_dtype
    mask4_buf,  # VMEM [4, M_ch, 128] f32
    r0: int,  # s * 8
    *,
    mat_dtype: Any,
    has_v73: bool = False,
) -> jax.Array:
    """Expand 6 chosen actions (8 aligned rows) -> writes `wsh_buf`/`mask4_buf`, returns `m5 [40, 256]` or `m6 [48, 256]`."""
    u32 = jnp.uint32
    cols8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    cols8_p1 = cols8 + 1
    cols8_p129 = cols8 + 129
    sh_amt8 = jnp.where(cols8 <= 29, cols8, 31).astype(u32)
    cnt_shift8 = jnp.where((cols8 >= 30) & (cols8 <= 34), (cols8 - 30) * 4, 28).astype(u32)

    fb_8 = tr_buf[0, tr_off : tr_off + 8, :]
    cnt_8 = tr_buf[1, tr_off : tr_off + 8, :]
    idx_t_8 = tr_buf[2, tr_off : tr_off + 8, :]
    idx_sg_8 = tr_buf[3, tr_off : tr_off + 8, :]

    m_i = ((fb_8 >> sh_amt8) & u32(1)).astype(jnp.int32) + (
        (cnt_8 >> cnt_shift8) & u32(0xF)
    ).astype(jnp.int32)
    if has_v73:
        chi_p1 = ((idx_sg_8 >> u32(24)) & u32(3)).astype(jnp.int32)
        chi_col = jnp.where(chi_p1 > 0, 34 + chi_p1, -1)
        m_i = m_i + (cols8 == chi_col).astype(jnp.int32)
    wsh_buf[r0 : r0 + 8, :] = m_i.astype(mat_dtype)

    mask4_buf[0, r0 : r0 + 8, :] = ((cnt_8 >> u32(20)) & u32(1)).astype(jnp.float32)
    mask4_buf[1, r0 : r0 + 8, :] = ((cnt_8 >> u32(21)) & u32(1)).astype(jnp.float32)
    mask4_buf[2, r0 : r0 + 8, :] = ((cnt_8 >> u32(22)) & u32(1)).astype(jnp.float32)
    mask4_buf[3, r0 : r0 + 8, :] = ((cnt_8 >> u32(23)) & u32(1)).astype(jnp.float32)

    def _oh8(p1_u32: jax.Array) -> jax.Array:
        p1 = p1_u32.astype(jnp.int32)
        return jnp.concatenate(
            [(cols8_p1 == p1).astype(mat_dtype), (cols8_p129 == p1).astype(mat_dtype)],
            axis=1,
        )

    m_pri = _oh8(idx_t_8 & u32(0xFF))
    m_ed0 = _oh8((idx_t_8 >> u32(8)) & u32(0xFF))
    m_ed1 = _oh8((idx_t_8 >> u32(16)) & u32(0xFF))
    m_src = _oh8(idx_sg_8 & u32(0xFF))
    m_glb = _oh8((idx_sg_8 >> u32(8)) & u32(0xFF))
    if has_v73:
        m_hero = _oh8((idx_sg_8 >> u32(16)) & u32(0xFF))
        return jnp.concatenate([m_pri, m_ed0, m_ed1, m_src, m_glb, m_hero], axis=0)  # [48, 256]
    return jnp.concatenate([m_pri, m_ed0, m_ed1, m_src, m_glb], axis=0)  # [40, 256] mat_dtype


def _edit_scorer_chosen_sb_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer reshape/pad/slice/concat!)
    desc_w4: jax.Array,  # [n_tiles, 4, 8, 128] u32
    w_tp: jax.Array,
    w_te: jax.Array,
    w_seat: jax.Array,
    w_glob: jax.Array,
    w_mid: jax.Array,
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, m_ch, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    n_tiles = n_sb // sb_tile
    m_ch = n_sub * 8
    m_pad128 = ((m_ch + 127) // 128) * 128
    r_step = _choose_r_step_64(m_ch)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_hero is not None and w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _fwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wtp_ref = refs[idx]
        idx += 1
        wte_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        wsh_buf = refs[idx]
        idx += 1
        mask4_buf = refs[idx]
        idx += 1
        tpri_buf = refs[idx]
        idx += 1
        ted01_buf = refs[idx]
        idx += 1
        ssrc_buf = refs[idx]
        idx += 1
        glob_buf = refs[idx]
        idx += 1
        hero_buf = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        h1_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        psh_buf = refs[idx]

        _decode_chosen_compact_sb(desc_ref, meta_buf, has_v73=has_v73)
        _transpose_chosen_meta_row(meta_buf, tr_buf, 0)

        # 1. Python-unrolled unified [40 or 48, 256] @ [256, W] gather of pri, ed0, ed1, seat, glob (+ hero)!
        for s in range(n_sub):
            if s == 16:
                _transpose_chosen_meta_row(meta_buf, tr_buf, 1)
            r0 = s * 8
            m_gather = _expand_chosen_subblock_sb(
                tr_buf, (s & 15) * 8, wsh_buf, mask4_buf, r0, mat_dtype=mat_dtype, has_v73=has_v73
            )
            enc_s = enc_ref[2 * s : 2 * s + 2, :, :].reshape(256, W)
            t_g = lax.dot_general(m_gather, enc_s, (((1,), (0,)), ((), ())), **dot_kw).astype(
                mat_dtype
            )
            tpri_buf[r0 : r0 + 8, :] = t_g[0:8, :]
            ted01_buf[r0 : r0 + 8, :] = t_g[8:16, :]
            ted01_buf[m_ch + r0 : m_ch + r0 + 8, :] = t_g[16:24, :]
            ssrc_buf[r0 : r0 + 8, :] = t_g[24:32, :]
            glob_buf[r0 : r0 + 8, :] = t_g[32:40, :]
            if has_v73:
                hero_buf[r0 : r0 + 8, :] = t_g[40:48, :]

        # 2. Compact [M_ch, W] / [2*M_ch, W] projections (exact BF16 rounding parity with model.py!)
        tpri_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        ssrc_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[...] = lax.dot_general(
            glob_buf[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            hero_buf[...] = lax.dot_general(
                hero_buf[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            p_sh_acc = p_sh_acc + lax.dot_general(
                cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            )
        psh_buf[...] = p_sh_acc

        # 3. Zero-spill (r_step <= 64, 128) Sum terms + Layer-1 SiLU
        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    + tpri_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + r_step, :]
                    + ted01_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + r_step, :]
                    + ted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + r_step, :]
                    + ssrc_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + r_step, :]
                    + psh_buf[r : r + r_step, c : c + 128]
                )
                if has_v73:
                    a_c = a_c + hero_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                h1_buf[r : r + r_step, c : c + 128] = jax.nn.silu(a_c).astype(mat_dtype)

        # 4. Layer-2 pre-act residual INSIDE SiLU + pure mat_dtype Head Projection
        tpri_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if m_pad128 > m_ch:
            h2_buf[m_ch:m_pad128, :] = jnp.zeros((m_pad128 - m_ch, W), dtype=mat_dtype)
        _silu_l2_fwd_all_64(
            tpri_buf, h1_buf, bmid_ref, h2_buf, N=m_ch, W=W, mat_dtype=mat_dtype, r_step=r_step
        )

        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(whead_v, h2_buf[...], (((1,), (1,)), ((), ())), **dot_kw)

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, m_ch, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_tp, w_te, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    scratch_list: list[Any] = [
        pltpu.VMEM((4, 8, 128), jnp.uint32),
        pltpu.VMEM((4, 128, 128), jnp.uint32),
        pltpu.VMEM((m_ch, 128), mat_dtype),
        pltpu.VMEM((4, m_ch, 128), jnp.float32),
        pltpu.VMEM((m_ch, W), mat_dtype),
        pltpu.VMEM((2 * m_ch, W), mat_dtype),
        pltpu.VMEM((m_ch, W), mat_dtype),
        pltpu.VMEM((m_ch, W), mat_dtype),
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((m_ch, W), mat_dtype))  # hero_buf
    scratch_list.extend(
        [
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), mat_dtype),
            pltpu.VMEM((m_ch, W), jnp.float32),
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, _HEAD_CH_PAD, m_pad128), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, _HEAD_CH_PAD, m_pad128), lambda bi: (bi, 0, 0)),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_sb_vmem_fwd",
    )(*in_args)


def _edit_scorer_chosen_sb_bwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer HBM copy!)
    desc_w4: jax.Array,  # [n_tiles, 4, 8, 128] u32
    dy_8xm: jax.Array,  # [n_tiles, 8, M_pad128] f32
    w_tp: jax.Array,
    w_te: jax.Array,
    w_seat: jax.Array,
    w_glob: jax.Array,
    w_mid: jax.Array,
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, m_ch, 16] mat_dtype (v7.3)
    w_hero: jax.Array | None = None,  # [W, W] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    m_rows = 48 if has_v73 else 40
    n_tiles = n_sb // sb_tile
    m_ch = n_sub * 8
    m_pad128 = ((m_ch + 127) // 128) * 128
    r_step = _choose_r_step_64(m_ch)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tp = w_tp.astype(mat_dtype)
    w_te = w_te.astype(mat_dtype)
    w_seat = w_seat.astype(mat_dtype)
    w_glob = w_glob.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_hero is not None and w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_hero = w_hero.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _bwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dy_ref = refs[idx]
        idx += 1
        wtp_ref = refs[idx]
        idx += 1
        wte_ref = refs[idx]
        idx += 1
        wseat_ref = refs[idx]
        idx += 1
        wglob_ref = refs[idx]
        idx += 1
        whero_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1

        denc_out = refs[idx]
        idx += 1
        dwtp_out = refs[idx]
        idx += 1
        dwte_out = refs[idx]
        idx += 1
        dwseat_out = refs[idx]
        idx += 1
        dwglob_out = refs[idx]
        idx += 1
        dwhero_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        dwtp_acc = refs[idx]
        idx += 1
        dwte_acc = refs[idx]
        idx += 1
        dwseat_acc = refs[idx]
        idx += 1
        dwglob_acc = refs[idx]
        idx += 1
        dwhero_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
        idx += 1

        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        m_gather_buf = refs[idx]
        idx += 1
        wsh_buf = refs[idx]
        idx += 1
        mask4_buf = refs[idx]
        idx += 1
        tpri_buf = refs[idx]
        idx += 1
        ted01_buf = refs[idx]
        idx += 1
        ssrc_buf = refs[idx]
        idx += 1
        glob_buf = refs[idx]
        idx += 1
        hero_buf = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        a_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        mid_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dv_f_buf = refs[idx]
        idx += 1
        dh1_f_buf = refs[idx]
        idx += 1
        dtpri_buf = refs[idx]
        idx += 1
        dted01_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            z_ww = jnp.zeros((W, W), dtype=jnp.float32)
            dwtp_acc[...] = z_ww
            dwte_acc[...] = z_ww
            dwseat_acc[...] = z_ww
            dwglob_acc[...] = z_ww
            if has_v73:
                dwhero_acc[...] = z_ww
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = z_ww
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        _decode_chosen_compact_sb(desc_ref, meta_buf, has_v73=has_v73)
        _transpose_chosen_meta_row(meta_buf, tr_buf, 0)

        # 1. Selective VMEM Remat: unified [40 or 48, 256] @ [256, W] gather (ZERO scf.for!)
        for s in range(n_sub):
            if s == 16:
                _transpose_chosen_meta_row(meta_buf, tr_buf, 1)
            r0 = s * 8
            m_g = _expand_chosen_subblock_sb(
                tr_buf, (s & 15) * 8, wsh_buf, mask4_buf, r0, mat_dtype=mat_dtype, has_v73=has_v73
            )
            m_gather_buf[s, :, :] = m_g
            enc_s = enc_ref[2 * s : 2 * s + 2, :, :].reshape(256, W)
            t_g = lax.dot_general(m_g, enc_s, (((1,), (0,)), ((), ())), **dot_kw).astype(mat_dtype)
            tpri_buf[r0 : r0 + 8, :] = t_g[0:8, :]
            ted01_buf[r0 : r0 + 8, :] = t_g[8:16, :]
            ted01_buf[m_ch + r0 : m_ch + r0 + 8, :] = t_g[16:24, :]
            ssrc_buf[r0 : r0 + 8, :] = t_g[24:32, :]
            glob_buf[r0 : r0 + 8, :] = t_g[32:40, :]
            if has_v73:
                hero_buf[r0 : r0 + 8, :] = t_g[40:48, :]

        # Store projections in temporary scratch (tpri/ted01/ssrc/glob/hero preserved for Step 4 dW!)
        mid_buf[...] = lax.dot_general(
            tpri_buf[...], wtp_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            ted01_buf[...], wte_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            ssrc_buf[...], wseat_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[...] = lax.dot_general(
            glob_buf[...], wglob_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        p_sh_acc = lax.dot_general(wsh_buf[...], sh_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
        if has_v73:
            # Stage p_hero in dead h2_buf[0:m_ch, :] (0 extra scratch VMEM!)
            h2_buf[0:m_ch, :] = lax.dot_general(
                hero_buf[...], whero_ref[...], (((1,), (1,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            p_sh_acc = p_sh_acc + lax.dot_general(
                cf_ref[...], wcf_t_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            )
        dh1_f_buf[...] = p_sh_acc

        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                a_c = (
                    h1_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    + mid_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[0, r : r + r_step, :]
                    + dted01_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[1, r : r + r_step, :]
                    + dted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[2, r : r + r_step, :]
                    + dtpri_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                    * mask4_buf[3, r : r + r_step, :]
                    + dh1_f_buf[r : r + r_step, c : c + 128]
                )
                if has_v73:
                    a_c = a_c + h2_buf[r : r + r_step, c : c + 128].astype(jnp.float32)
                sig_a = jax.nn.sigmoid(a_c)
                h1_buf[r : r + r_step, c : c + 128] = (a_c * sig_a).astype(mat_dtype)
                a_buf[r : r + r_step, c : c + 128] = sig_a * (1.0 + a_c * (1.0 - sig_a))

        mid_buf[...] = lax.dot_general(
            h1_buf[...], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if m_pad128 > m_ch:
            h2_buf[m_ch:m_pad128, :] = jnp.zeros((m_pad128 - m_ch, W), dtype=mat_dtype)
        _silu_l2_fwd_all_64(
            mid_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=m_ch,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dh1_f_buf,
            r_step=r_step,
        )

        # 2. Backprop Head & Layer-2 SiLU
        dy_m = dy_ref[...].astype(mat_dtype)
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        dv_f_buf[...] = lax.dot_general(dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw)
        _silu_l2_bwd_cached_64(
            dv_f_buf, dh1_f_buf, mid_buf, dbmid_acc, N=m_ch, W=W, mat_dtype=mat_dtype, r_step=r_step
        )

        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            mid_buf[...], h1_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dh1_f_buf[...] = lax.dot_general(
            mid_buf[...], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 3. Zero-spill, zero-SFU (r_step <= 64, 128) Layer-1 SiLU Bwd
        # Buffer mapping: mid_buf=da_m, h1_buf=dp_pri, dted01_buf=dp_ed01, dtpri_buf=dp_src
        for r in range(0, m_ch, r_step):
            for c in range(0, W, 128):
                dh1_c = (
                    dh1_f_buf[r : r + r_step, c : c + 128] + dv_f_buf[r : r + r_step, c : c + 128]
                )
                da_c = dh1_c * a_buf[r : r + r_step, c : c + 128]
                mid_buf[r : r + r_step, c : c + 128] = da_c.astype(mat_dtype)
                h1_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[0, r : r + r_step, :]
                ).astype(mat_dtype)
                dted01_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[1, r : r + r_step, :]
                ).astype(mat_dtype)
                dted01_buf[m_ch + r : m_ch + r + r_step, c : c + 128] = (
                    da_c * mask4_buf[2, r : r + r_step, :]
                ).astype(mat_dtype)
                dtpri_buf[r : r + r_step, c : c + 128] = (
                    da_c * mask4_buf[3, r : r + r_step, :]
                ).astype(mat_dtype)

        # 4. Backprop Projections + Shared Table (+ Hero & cand_feat in v7.3)
        dsh_acc[...] = dsh_acc[...] + lax.dot_general(
            wsh_buf[...], mid_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwtp_acc[...] = dwtp_acc[...] + lax.dot_general(
            h1_buf[...], tpri_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwte_acc[...] = dwte_acc[...] + lax.dot_general(
            dted01_buf[...], ted01_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwseat_acc[...] = dwseat_acc[...] + lax.dot_general(
            dtpri_buf[...], ssrc_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        dwglob_acc[...] = dwglob_acc[...] + lax.dot_general(
            mid_buf[...], glob_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dwhero_acc[...] = dwhero_acc[...] + lax.dot_general(
                mid_buf[...], hero_buf[...], (((0,), (0,)), ((), ())), **dot_kw
            )
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                mid_buf[...], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # Compute d_ssrc BEFORE overwriting dtpri_buf (which currently holds dp_src!)
        ssrc_buf[...] = lax.dot_general(
            dtpri_buf[...], wseat_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dtpri_buf[...] = lax.dot_general(
            h1_buf[...], wtp_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dted01_buf[...] = lax.dot_general(
            dted01_buf[...], wte_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        glob_buf[...] = lax.dot_general(
            mid_buf[...], wglob_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        if has_v73:
            hero_buf[...] = lax.dot_general(
                mid_buf[...], whero_ref[...], (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        # 5. Python-unrolled unified [256, 40 or 48] @ [40 or 48, W] MXU Scatter-Add into denc_out!
        for s in range(n_sub):
            r0 = s * 8
            dt_parts = [
                dtpri_buf[r0 : r0 + 8, :],
                dted01_buf[r0 : r0 + 8, :],
                dted01_buf[m_ch + r0 : m_ch + r0 + 8, :],
                ssrc_buf[r0 : r0 + 8, :],
                glob_buf[r0 : r0 + 8, :],
            ]
            if has_v73:
                dt_parts.append(hero_buf[r0 : r0 + 8, :])
            dt_all = jnp.concatenate(dt_parts, axis=0)  # [40 or 48, W] mat_dtype
            denc_256 = lax.dot_general(
                m_gather_buf[s, :, :], dt_all, (((0,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)
            denc_out[2 * s : 2 * s + 2, :, :] = denc_256.reshape(2, 128, W)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtp_out[...] = dwtp_acc[...]
            dwte_out[...] = dwte_acc[...]
            dwseat_out[...] = dwseat_acc[...]
            dwglob_out[...] = dwglob_acc[...]
            if has_v73:
                dwhero_out[...] = dwhero_acc[...]
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, 8, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, m_ch, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((None, _HEAD_CH_PAD, m_pad128), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([dy_8xm, w_tp, w_te, w_seat, w_glob])
    if has_v73:
        in_specs.append(pl.BlockSpec((W, W), lambda bi: (0, 0)))
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.extend([w_hero, w_cf_t])
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_sb, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
    ]
    if has_v73:
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((W, W), jnp.float32),
                jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32),
            ]
        )
        out_specs_list.extend(
            [
                pl.BlockSpec((W, W), lambda bi: (0, 0)),
                pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)),
            ]
        )
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
    ]
    if has_v73:
        scratch_list.extend(
            [
                pltpu.VMEM((W, W), jnp.float32),  # dwhero_acc
                pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32),  # dwcf_acc
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),
            pltpu.VMEM((4, 8, 128), jnp.uint32),
            pltpu.VMEM((4, 128, 128), jnp.uint32),
            pltpu.VMEM((n_sub, m_rows, 256), mat_dtype),  # m5/m6_buf
            pltpu.VMEM((m_ch, 128), mat_dtype),
            pltpu.VMEM((4, m_ch, 128), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((2 * m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
        ]
    )
    if has_v73:
        scratch_list.append(pltpu.VMEM((m_ch, W), mat_dtype))  # hero_buf
    scratch_list.extend(
        [
            pltpu.VMEM((m_ch, W), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), mat_dtype),
            pltpu.VMEM((m_pad128, W), jnp.float32),
            pltpu.VMEM((m_ch, W), jnp.float32),
            pltpu.VMEM((m_ch, W), mat_dtype),
            pltpu.VMEM((2 * m_ch, W), mat_dtype),
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_chosen_sb_vmem_bwd",
    )(*in_args)


def _make_chosen_sb_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, n_sub: int = 18, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    sb_tile = 2 * n_sub

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            enc_sb: jax.Array,  # [n_sb, 128, W] (ZERO outer reshape/pad/slice/concat!)
            chosen_desc_2d: jax.Array,  # [orig_B, 16] i8
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,
            w_head_8: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            n_sb, _, W = enc_sb.shape
            orig_B = chosen_desc_2d.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            out_8 = _edit_scorer_chosen_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tp.astype(mat_dtype),
                w_te.astype(mat_dtype),
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub)

        def _fwd(
            enc_sb, chosen_desc_2d, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            n_sb, _, W = enc_sb.shape
            orig_B = chosen_desc_2d.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tp_m = w_tp.astype(mat_dtype)
            w_te_m = w_te.astype(mat_dtype)
            w_seat_m = w_seat.astype(mat_dtype)
            w_glob_m = w_glob.astype(mat_dtype)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_chosen_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (enc_sb, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                enc_m,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub), res

        def _bwd(res, g_outs):
            (
                enc_m,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            n_sb = enc_m.shape[0]
            n_tiles = n_sb // sb_tile
            dy_8 = _pack_dy_chosen_sb(d_raw_out, d_q_rk4, n_tiles, n_sub=n_sub)
            (
                d_enc_sb,
                dw_tp,
                dw_te,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh128,
                dw_head8,
            ) = _edit_scorer_chosen_sb_bwd_pallas(
                enc_m,
                desc_w4,
                dy_8,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_sh40 = d_sh128[:_SHARED_PAD, :]
            d_enc_out = (
                d_enc_sb
                if d_enc_sb.dtype == dt_carriers[0].dtype
                else d_enc_sb.astype(dt_carriers[0].dtype)
            )
            raw_w_grads = (dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
            return (d_enc_out, None, *typed_w)

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        enc_sb: jax.Array,  # [n_sb, 128, W]
        chosen_desc_2d: jax.Array,  # [orig_B, 16] i8
        chosen_cf_2d: jax.Array,  # [orig_B, 16] bf16/u16/f32
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,
        w_head_8: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        n_sb, _, W = enc_sb.shape
        orig_B = chosen_desc_2d.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_chosen_sb(chosen_cf_2d, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_chosen_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tp.astype(mat_dtype),
            w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub)

    def _fwd_v73(
        enc_sb,
        chosen_desc_2d,
        chosen_cf_2d,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_hero,
        w_cand_feat,
        w_mid,
        b_mid,
        shared_40,
        w_head_8,
    ):
        n_sb, _, W = enc_sb.shape
        orig_B = chosen_desc_2d.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_chosen_sb(chosen_cf_2d, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tp_m = w_tp.astype(mat_dtype)
        w_te_m = w_te.astype(mat_dtype)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_hero_m = w_hero.astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_chosen_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                enc_sb,
                w_tp,
                w_te,
                w_seat,
                w_glob,
                w_hero,
                w_cand_feat,
                w_mid,
                b_mid,
                shared_40,
                w_head_8,
            )
        )
        res = (
            enc_m,
            desc_w4,
            cf_p,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub), res

    def _bwd_v73(res, g_outs):
        (
            enc_m,
            desc_w4,
            cf_p,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        n_sb = enc_m.shape[0]
        n_tiles = n_sb // sb_tile
        dy_8 = _pack_dy_chosen_sb(d_raw_out, d_q_rk4, n_tiles, n_sub=n_sub)
        (
            d_enc_sb,
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh128,
            dw_head8,
        ) = _edit_scorer_chosen_sb_bwd_pallas(
            enc_m,
            desc_w4,
            dy_8,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_sh40 = d_sh128[:_SHARED_PAD, :]
        d_enc_out = (
            d_enc_sb
            if d_enc_sb.dtype == dt_carriers[0].dtype
            else d_enc_sb.astype(dt_carriers[0].dtype)
        )
        raw_w_grads = (
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid,
            d_sh40,
            dw_head8,
        )
        typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
        return (d_enc_out, None, None, *typed_w)

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_CHOSEN_CORE_CACHE: dict[tuple[bool, bool, bool], Any] = {}
_CHOSEN_SB_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}


def _get_chosen_core_op(*, fp32_matmul: bool, interpret: bool, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), bool(has_v73))
    op = _CHOSEN_CORE_CACHE.get(key)
    if op is None:
        op = _make_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret, has_v73=has_v73)
        _CHOSEN_CORE_CACHE[key] = op
    return op


def _get_chosen_sb_core_op(
    *, fp32_matmul: bool, interpret: bool, n_sub: int, has_v73: bool = False
):
    key = (bool(fp32_matmul), bool(interpret), int(n_sub), bool(has_v73))
    op = _CHOSEN_SB_CORE_CACHE.get(key)
    if op is None:
        op = _make_chosen_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        _CHOSEN_SB_CORE_CACHE[key] = op
    return op


def edit_scorer_chosen_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array | None = None,  # [B, 39, W] bf16/f32 (optional when enc_sb given)
    chosen_desc_i8: jax.Array | None = None,  # [B, 16] or [B, 1, 16] i8
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] or [B, 1, 16] bf16/u16 (v7.3)
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_rank4: bool | None = None,
    keepdims: bool = False,
    skip_q_pub_head: bool = False,
    fp32_matmul: bool = False,
    interpret: bool = False,
    enc_sb: jax.Array
    | None = None,  # [n_sb, 128, W] 3-game packed backbone output (ZERO HBM copy!)
    orig_B: int | None = None,  # Original unpadded batch size B <= n_sb * 3
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Wave-8.5C / Stage S4 v7.3 SOL VMEM Chosen-Action EditScorer (drop-in for `edit_scorer_chosen_forward`).

    When `enc_sb [n_sb, 128, W]` is provided, consumes 3-game backbone superblocks directly in
    `6`-game (`2`-SB = `[256, W]`) sub-blocks with ZERO outer HBM reshape/pad/slice/concat on
    `enc_sb` or `d_enc_sb` and ZERO `scf.for` loops. When `scorer.w_hero_seat` is absent
    (`wire_version == 6`), runs the unmodified `v7.2` path with zero extra VMEM/FLOPs.
    """
    assert chosen_desc_i8 is not None, "edit_scorer_chosen_vmem requires `chosen_desc_i8`."
    squeeze_out = (chosen_desc_i8.ndim == 2) and (not keepdims)
    if chosen_desc_i8.ndim == 3:
        assert chosen_desc_i8.shape[1] == 1, f"Expected [B, 1, 16], got {chosen_desc_i8.shape}"
        desc_2d = chosen_desc_i8[:, 0, :]
    else:
        desc_2d = chosen_desc_i8
    B = int(desc_2d.shape[0])

    has_q_rank4_w = "scorer.w_q_rank4" in params
    if return_q_rank4 is None:
        use_q_rank4 = bool(cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q_rank4_w)
    else:
        use_q_rank4 = bool(return_q_rank4) and has_q_rank4_w
    use_actor_q_pub = bool(
        (not cfg.is_priv_qcritic)
        and (not use_q_rank4)
        and ("scorer.w_q_pub_rank4" in params)
        and (not skip_q_pub_head)
    )

    has_v73 = "scorer.w_hero_seat" in params
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    cf_2d: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        if chosen_cand_feat_bf16 is None:
            cf_2d = jnp.zeros((B, _CAND_FEAT_COLS), dtype=mat_dtype)
        elif chosen_cand_feat_bf16.ndim == 3:
            assert chosen_cand_feat_bf16.shape == (B, 1, _CAND_FEAT_COLS), (
                f"chosen_cand_feat_bf16 shape {chosen_cand_feat_bf16.shape} != {(B, 1, _CAND_FEAT_COLS)}"
            )
            cf_2d = chosen_cand_feat_bf16[:, 0, :]
        else:
            assert chosen_cand_feat_bf16.shape == (B, _CAND_FEAT_COLS), (
                f"chosen_cand_feat_bf16 shape {chosen_cand_feat_bf16.shape} != {(B, _CAND_FEAT_COLS)}"
            )
            cf_2d = chosen_cand_feat_bf16

    shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
    w_head_8 = _pack_w_head_8(
        params,
        use_q_rank4=use_q_rank4,
        use_actor_q_pub=use_actor_q_pub,
        fp32_matmul=fp32_matmul,
    )

    if enc_sb is not None:
        if orig_B is not None:
            assert int(orig_B) == B, f"orig_B={orig_B} mismatch with chosen_desc_i8 {desc_2d.shape}"
        n_sb_in = int(enc_sb.shape[0])
        assert n_sb_in % 2 == 0, f"enc_sb requires even n_sb, got {enc_sb.shape}"
        n_sub = _choose_n_sub_6g_chosen(n_sb_in)
        core_sb_op = _get_chosen_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        if has_v73:
            assert cf_2d is not None
            raw_out, q_rk4_raw = core_sb_op(
                enc_sb,
                desc_2d,
                cf_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_hero_seat"],
                params["scorer.w_cand_feat"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
        else:
            raw_out, q_rk4_raw = core_sb_op(
                enc_sb,
                desc_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
    else:
        assert encoded is not None, "edit_scorer_chosen_vmem requires either `encoded` or `enc_sb`."
        core_op = _get_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret, has_v73=has_v73)
        if has_v73:
            assert cf_2d is not None
            raw_out, q_rk4_raw = core_op(
                encoded,
                desc_2d,
                cf_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_hero_seat"],
                params["scorer.w_cand_feat"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )
        else:
            raw_out, q_rk4_raw = core_op(
                encoded,
                desc_2d,
                params["scorer.w_tile_prim"],
                params["scorer.w_tile_edit"],
                params["scorer.w_seat"],
                params["scorer.w_glob"],
                params["scorer.w_mid"],
                params["scorer.b_mid"],
                shared_40,
                w_head_8,
            )

    if use_q_rank4:
        q_rk4 = q_rk4_raw + _f32(params["scorer.b_q_rank4"])[None, :]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        if fix_qmse_jacobian:
            action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
        else:
            q_probs = jax.nn.softmax(q_rk4, axis=-1)
            action_logits = jnp.sum(q_probs * u4_vec[None, :], axis=-1)
        regret_logits = None
        if emit_regret_head:
            regret_logits = raw_out + _f32(params["scorer.b_out"])[0]
    elif use_actor_q_pub:
        raw_plus_b = raw_out + _f32(params["scorer.b_out"])[0]
        cap = float(cfg.logit_softcap)
        action_logits = (cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])[None, :]
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((1, 4), dtype=jnp.float32)
        )
        q_rk4 = q_rk4_raw + b_q_pub
        regret_logits = None
    else:
        raw_plus_b = raw_out + _f32(params["scorer.b_out"])[0]
        cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
        action_logits = (cap * jnp.tanh(raw_plus_b / cap)) if cap > 0.0 else raw_plus_b
        q_rk4 = None
        regret_logits = None

    if not squeeze_out:
        action_logits = action_logits[:, None]
        if q_rk4 is not None:
            q_rk4 = q_rk4[:, None, :]
        if regret_logits is not None:
            regret_logits = regret_logits[:, None]
    return action_logits, q_rk4, regret_logits


def make_edit_scorer_vmem_ops(
    *,
    interpret: bool = False,
    fp32_matmul: bool = False,
) -> dict[str, Any]:
    """Factory returning `dispatch.py`-ready Wave-8 Option-A VMEM EditScorer operators."""
    return {
        "edit_scorer_all_k": partial(
            edit_scorer_all_k_vmem, interpret=interpret, fp32_matmul=fp32_matmul
        ),
        "edit_scorer_chosen": partial(
            edit_scorer_chosen_vmem, interpret=interpret, fp32_matmul=fp32_matmul
        ),
    }


__all__ = [
    "edit_scorer_all_k_multihead_vmem",
    "edit_scorer_all_k_qboost4_vmem",
    "edit_scorer_all_k_vmem",
    "edit_scorer_chosen_vmem",
    "gather_desc_bk",
    "make_edit_scorer_vmem_ops",
]
