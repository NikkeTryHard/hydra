from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _BG_CHOSEN,
    _CAND_FEAT_COLS,
    _G_SUB,
    _G_SUB_SB,
    _HEAD_CH_PAD,
    _HEAD_CH_PAD_QB4,
    _K_MAX,
    _SB_PER_TILE_CH,
    _SB_PER_TILE_K,
    _as_cand_feat_mat,
    _pack_desc_4words_from_u32,
    _pack_desc_4words_u32,
)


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
