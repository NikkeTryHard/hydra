"""Shared constants, packed LUTs, pure-JAX reference unpacker, and low-level helpers for the v6e stem-pack kernel family."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.kernels import pltpu

TOK_TILE_U32_COLS: int = 384
TOK_META_ROWS: int = 5
PACKED_LUT_ROWS: int = 32
PACKED_FEAT_LUT_ROWS: int = 456
_VMEM_TARGET_MIB: float = 6.5

_W1_BINARY_COLS: tuple[int, ...] = (
    2,
    3,
    6,
    10,
    11,
    14,
    15,
    17,
    23,
    26,
    27,
    28,
    32,
    33,
    34,
    38,
    39,
    40,
    44,
    45,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    76,
    77,
)
_W2_BINARY_COLS: tuple[int, ...] = (
    78,
    85,
    86,
    87,
    88,
    89,
    90,
    96,
    97,
    98,
    100,
    101,
    102,
    123,
    124,
)
_TURN_RECENCY_W6: tuple[tuple[int, int], ...] = (
    (30, 0),
    (31, 6),
    (36, 12),
    (37, 18),
    (42, 24),
)
_TURN_RECENCY_W7: tuple[tuple[int, int], ...] = (
    (43, 0),
    (61, 6),
)
_STEP_RECENCY_COL: int = 60
_STEP_RECENCY_SHIFT: int = 12
_RECENCY_COLS_ORDER: tuple[int, ...] = (30, 31, 36, 37, 42, 43, 61, 60)
_RECENCY_COL_TO_SLOT: dict[int, int] = {c: i for i, c in enumerate(_RECENCY_COLS_ORDER)}
_DERIVED_COLS: frozenset[int] = frozenset({5, 12, 13, 63, 94, 95, 104, 108})


def _build_packed_tables_np() -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Build single-source-of-truth decode LUTs for pure-JAX and feature-major Pallas unpackers.

    Returns:
    - `lut_jax [32, 128]` `uint32`: lane-indexed table for `unpack_tok_pub_packed_jax`.
    - `lut_feat [456, 128]` `uint32`: row-indexed `(feature, 128)` table for the Wave-147A
      feature-major Pallas VMEM kernel (`0..127`: `sh | (mk << 8)`, `128..255`: `scale` f32 bits,
      `256..383`: `clamp` f32 bits, `384..447`: 8 steps x 8 recency `exp` f32 bits,
      `448..455`: 8 recency `sh | (mk << 8)`).
    - `feat_word_src`: 128-tuple mapping each column `0..127` to its source word `0..7` for
      the 97 linear/binary/clamped columns, or `-1` for derived/recency/Dama/zero columns.
    """
    lut = np.zeros((PACKED_LUT_ROWS, 128), dtype=np.uint32)
    scale = np.zeros((128,), dtype=np.float32)
    clamp = np.full((128,), np.float32(1.0e9), dtype=np.float32)
    word_src = [-1] * 128
    lin_sh = np.zeros((128,), dtype=np.uint32)
    lin_mk = np.zeros((128,), dtype=np.uint32)

    inv7 = np.float32(1.0) / np.float32(7.0)
    inv3 = np.float32(1.0) / np.float32(3.0)
    inv16 = np.float32(1.0 / 16.0)
    inv18 = np.float32(1.0) / np.float32(18.0)
    inv32 = np.float32(1.0 / 32.0)

    def _set_lin(
        word_slot: int,
        real_word: int,
        col: int,
        shift: int,
        mask: int,
        sc: float | np.float32,
        hi: float | None = None,
    ) -> None:
        lut[word_slot, col] = np.uint32(shift)
        lut[7 + word_slot, col] = np.uint32(mask)
        scale[col] = np.float32(sc)
        if hi is not None:
            clamp[col] = np.float32(hi)
        word_src[col] = real_word
        lin_sh[col] = np.uint32(shift)
        lin_mk[col] = np.uint32(mask)

    # Word 0 direct & clamped linear fields (slot 0, word 0).
    _set_lin(0, 0, 0, 20, 7, 1.0)
    _set_lin(0, 0, 1, 31, 1, 1.0)
    _set_lin(0, 0, 4, 1, 7, 0.25)
    _set_lin(0, 0, 7, 23, 7, 0.25, 1.25)
    _set_lin(0, 0, 8, 26, 7, 0.25)
    _set_lin(0, 0, 9, 29, 3, 0.5)
    _set_lin(0, 0, 16, 15, 1, 1.0)
    _set_lin(0, 0, 18, 12, 7, inv7)
    _set_lin(0, 0, 22, 16, 1, 1.0)
    _set_lin(0, 0, 24, 4, 255, inv32, 1.5)
    _set_lin(0, 0, 91, 17, 1, 1.0)
    _set_lin(0, 0, 92, 18, 1, 1.0)
    _set_lin(0, 0, 93, 19, 1, 1.0)
    _set_lin(0, 0, 105, 16, 1, 1.0)
    _set_lin(0, 0, 106, 4, 255, inv32, 1.0)

    # Word 1: 32 binary flags (slot 1, word 1).
    for bit_i, col in enumerate(_W1_BINARY_COLS):
        _set_lin(1, 1, col, bit_i, 1, 1.0)

    # Word 2: 15 binary flags + 5 scaled fields (slot 2, word 2).
    for bit_i, col in enumerate(_W2_BINARY_COLS):
        _set_lin(2, 2, col, bit_i, 1, 1.0)
    _set_lin(2, 2, 19, 15, 7, inv7)
    _set_lin(2, 2, 20, 18, 7, inv7)
    _set_lin(2, 2, 21, 21, 7, inv7)
    _set_lin(2, 2, 25, 24, 31, inv16, 1.0)
    _set_lin(2, 2, 99, 29, 7, 0.25)

    # Word 3: 12 scaled fields (slot 3, word 3).
    _set_lin(3, 3, 29, 0, 3, 0.5)
    _set_lin(3, 3, 35, 2, 3, 0.5)
    _set_lin(3, 3, 41, 4, 3, 0.5)
    for k, col in enumerate((46, 47, 48, 49)):
        _set_lin(3, 3, col, 6 + 3 * k, 7, 0.25)
    for k, col in enumerate((64, 65, 66)):
        _set_lin(3, 3, col, 18 + 3 * k, 7, 0.25)
    _set_lin(3, 3, 103, 27, 3, inv3)
    _set_lin(3, 3, 107, 29, 3, 0.5)

    # Word 4: 9x3b *0.25 + col62 5b *0.125 (slot 4, word 4).
    for k, col in enumerate((70, 71, 72, 73, 74, 75)):
        _set_lin(4, 4, col, 3 * k, 7, 0.25)
    for k, col in enumerate((79, 81, 83)):
        _set_lin(4, 4, col, 18 + 3 * k, 7, 0.25)
    _set_lin(4, 4, 62, 27, 31, 0.125, 2.0)

    # Word 5: 6x5b *(1/18) + col120 2b *(1/3) (slot 5, word 5).
    for k, col in enumerate((67, 68, 69, 80, 82, 84)):
        _set_lin(5, 5, col, 5 * k, 31, inv18)
    _set_lin(5, 5, 120, 30, 3, inv3)

    # Word 7 linear field: col125 7b *(1/32) clamped to 2.0 (slot 6, word 7).
    _set_lin(6, 7, 125, 24, 127, inv32, 2.0)

    lut[14, :] = scale.view(np.uint32)
    lut[15, :] = clamp.view(np.uint32)

    rec_fac = np.ones((8, 128), dtype=np.float32)
    for col, sh in _TURN_RECENCY_W6:
        lut[16, col] = np.uint32(sh)
        lut[17, col] = np.uint32(63)
        for b in range(5):
            rec_fac[b, col] = np.float32(math.exp(-0.15 * float(1 << b)))
    for col, sh in _TURN_RECENCY_W7:
        lut[18, col] = np.uint32(sh)
        lut[19, col] = np.uint32(63)
        for b in range(5):
            rec_fac[b, col] = np.float32(math.exp(-0.15 * float(1 << b)))
    lut[18, _STEP_RECENCY_COL] = np.uint32(_STEP_RECENCY_SHIFT)
    lut[19, _STEP_RECENCY_COL] = np.uint32(511)
    for b in range(8):
        rec_fac[b, _STEP_RECENCY_COL] = np.float32(math.exp(-0.08 * float(1 << b)))
    lut[20:28, :] = rec_fac.view(np.uint32)

    # Feature-major [456, 128] table (each row broadcast across all 128 lanes for 8-aligned loads).
    lut_feat = np.zeros((PACKED_FEAT_LUT_ROWS, 128), dtype=np.uint32)
    sh_mk_128 = lin_sh | (lin_mk << np.uint32(8))
    lut_feat[0:128, :] = sh_mk_128[:, None]
    lut_feat[128:256, :] = scale.view(np.uint32)[:, None]
    lut_feat[256:384, :] = clamp.view(np.uint32)[:, None]

    rec_shifts = (0, 6, 12, 18, 24, 0, 6, 12)
    rec_masks = (63, 63, 63, 63, 63, 63, 63, 511)
    for b in range(8):
        for r_slot, col in enumerate(_RECENCY_COLS_ORDER):
            lut_feat[384 + 8 * b + r_slot, :] = rec_fac[b, col].view(np.uint32)
    for r_slot in range(8):
        lut_feat[448 + r_slot, :] = np.uint32(rec_shifts[r_slot] | (rec_masks[r_slot] << 8))

    lut.setflags(write=False)
    lut_feat.setflags(write=False)
    return lut, lut_feat, tuple(word_src)


_PACKED_LUT_U32_NP, _PACKED_FEAT_LUT_U32_NP, _FEAT_WORD_SRC = _build_packed_tables_np()


def unpack_tok_pub_packed_jax(
    tok_tile_u32: jax.Array,
    tok_meta_bf16: jax.Array,
    *,
    s3_zero_suited_green: bool = False,
) -> jax.Array:
    """Pure-JAX 0-ULP reference unpacker: `(tok_tile_u32 [..., 384], tok_meta [..., 5, 128]) -> [..., 39, 128]` bf16."""
    if tok_tile_u32.ndim < 1 or tok_tile_u32.shape[-1] != TOK_TILE_U32_COLS:
        raise ValueError(
            f"Expected tok_tile_u32 shape [..., {TOK_TILE_U32_COLS}], got {tok_tile_u32.shape}"
        )
    if tok_meta_bf16.ndim < 2 or tok_meta_bf16.shape[-2:] != (TOK_META_ROWS, 128):
        raise ValueError(
            f"Expected tok_meta_bf16 shape [..., {TOK_META_ROWS}, 128], got {tok_meta_bf16.shape}"
        )
    if tok_tile_u32.shape[:-1] != tok_meta_bf16.shape[:-2]:
        raise ValueError(
            f"Leading batch shape mismatch: tile {tok_tile_u32.shape[:-1]} vs "
            f"meta {tok_meta_bf16.shape[:-2]}"
        )

    tile = tok_tile_u32.astype(jnp.uint32)
    meta = (
        lax.bitcast_convert_type(tok_meta_bf16, jnp.bfloat16)
        if tok_meta_bf16.dtype == jnp.uint16
        else tok_meta_bf16.astype(jnp.bfloat16)
    )
    lead = tile.shape[:-1]
    u32 = jnp.uint32

    s0 = tile[..., 0:128]
    s1 = tile[..., 128:256]
    s2 = tile[..., 256:384]

    ws: list[jax.Array] = []
    for wi in range(4):
        w_lo = s0[..., wi * 32 : (wi + 1) * 32]
        w_hi = s2[..., wi * 2 : wi * 2 + 2]
        ws.append(jnp.concatenate([w_lo, w_hi], axis=-1)[..., None])
    for wi in range(4):
        w_lo = s1[..., wi * 32 : (wi + 1) * 32]
        w_hi = s2[..., (4 + wi) * 2 : (4 + wi) * 2 + 2]
        ws.append(jnp.concatenate([w_lo, w_hi], axis=-1)[..., None])
    w0, w1, w2, w3, w4, w5, w6, w7 = ws

    lut = jnp.asarray(_PACKED_LUT_U32_NP)
    scale_all = lax.bitcast_convert_type(lut[14], jnp.float32)
    clamp_all = lax.bitcast_convert_type(lut[15], jnp.float32)
    rec_fac = lax.bitcast_convert_type(lut[20:28], jnp.float32)

    raw_int = (
        ((w0 >> lut[0]) & lut[7])
        | ((w1 >> lut[1]) & lut[8])
        | ((w2 >> lut[2]) & lut[9])
        | ((w3 >> lut[3]) & lut[10])
        | ((w4 >> lut[4]) & lut[11])
        | ((w5 >> lut[5]) & lut[12])
        | ((w7 >> lut[6]) & lut[13])
    )
    out_f32 = jnp.minimum(raw_int.astype(jnp.int32).astype(jnp.float32) * scale_all, clamp_all)

    c_rec = ((w6 >> lut[16]) & lut[17]) | ((w7 >> lut[18]) & lut[19])
    rec_nz = c_rec != u32(0)
    age = jnp.where(rec_nz, c_rec - u32(1), u32(0))
    v_rec = jnp.where(rec_nz, jnp.float32(1.0), jnp.float32(0.0))
    for b in range(8):
        bit_on = ((age >> u32(b)) & u32(1)) != u32(0)
        v_rec = v_rec * jnp.where(bit_on, rec_fac[b], jnp.float32(1.0))
    out_f32 = out_f32 + v_rec

    valid_b = (w0 & u32(1)) != u32(0)
    seen_u = (w0 >> u32(1)) & u32(7)
    uke_u = (w0 >> u32(4)) & u32(0xFF)
    c18_u = (w0 >> u32(12)) & u32(7)
    c16_b = ((w0 >> u32(15)) & u32(1)) != u32(0)
    c94_b = ((w0 >> u32(17)) & u32(7)) != u32(0)
    inv_du_f32 = lax.bitcast_convert_type(s2[..., 100:101], jnp.float32)[..., None]

    v5 = jnp.where(
        valid_b,
        jnp.float32(1.0) - seen_u.astype(jnp.int32).astype(jnp.float32) * jnp.float32(0.25),
        jnp.float32(0.0),
    )
    v12 = (seen_u == u32(4)).astype(jnp.float32)
    v13 = (seen_u == u32(3)).astype(jnp.float32)
    v63 = jnp.minimum(jnp.float32(1.5), uke_u.astype(jnp.int32).astype(jnp.float32) * inv_du_f32)
    v94 = c94_b.astype(jnp.float32)

    r34 = jnp.arange(34, dtype=jnp.int32)[:, None]
    if s3_zero_suited_green:
        green_r = r34 == 32
    else:
        green_r = (r34 == 19) | (r34 == 20) | (r34 == 21) | (r34 == 23) | (r34 == 25) | (r34 == 32)
    v95 = (valid_b & green_r).astype(jnp.float32)

    uke_nz = uke_u != u32(0)
    v104 = jnp.where(
        (c16_b & (seen_u < u32(4))) | (uke_nz & (c18_u == u32(7))),
        jnp.float32(1.0),
        jnp.where(uke_nz & (c18_u == u32(6)), jnp.float32(0.5), jnp.float32(0.0)),
    )

    c108 = (w7 >> u32(21)) & u32(7)
    v108 = jnp.where(
        c108 >= u32(4),
        jnp.float32(1.0),
        jnp.where(
            c108 == u32(3),
            jnp.float32(0.5),
            jnp.where(
                c108 == u32(2),
                jnp.float32(0.25),
                jnp.where(c108 == u32(1), jnp.float32(0.15), jnp.float32(0.0)),
            ),
        ),
    )

    out_f32 = (
        out_f32.at[..., 5]
        .set(v5[..., 0])
        .at[..., 12]
        .set(v12[..., 0])
        .at[..., 13]
        .set(v13[..., 0])
        .at[..., 63]
        .set(v63[..., 0])
        .at[..., 94]
        .set(v94[..., 0])
        .at[..., 95]
        .set(v95[..., 0])
        .at[..., 104]
        .set(v104[..., 0])
        .at[..., 108]
        .set(v108[..., 0])
    )

    ids_packed = s2[..., 96:100]
    dama_ids = jnp.stack(
        [
            (ids_packed >> u32(0)) & u32(0xFF),
            (ids_packed >> u32(8)) & u32(0xFF),
            (ids_packed >> u32(16)) & u32(0xFF),
            (ids_packed >> u32(24)) & u32(0xFF),
        ],
        axis=-1,
    ).reshape((*lead, 16))
    match_34x16 = (
        dama_ids[..., None, :].astype(jnp.int32) == jnp.arange(34, dtype=jnp.int32)[:, None]
    ).astype(jnp.float32)

    def _lo16_f32(u: jax.Array) -> jax.Array:
        return lax.bitcast_convert_type(u << u32(16), jnp.float32)

    def _hi16_f32(u: jax.Array) -> jax.Array:
        return lax.bitcast_convert_type(u & u32(0xFFFF0000), jnp.float32)

    d_pairs = (
        (112, 113, s2[..., 16:32]),
        (114, 115, s2[..., 32:48]),
        (116, 117, s2[..., 48:64]),
        (118, 119, s2[..., 64:80]),
        (121, 122, s2[..., 80:96]),
    )
    dense_pairs = s2[..., 104:121]
    has_dense = jnp.any(dense_pairs != u32(0), axis=-1, keepdims=True)
    dense_lo = _lo16_f32(dense_pairs)
    dense_hi = _hi16_f32(dense_pairs)
    dense_c112 = jnp.stack([dense_lo, dense_hi], axis=-1).reshape((*lead, 34))

    for col_a, col_b, dp_u32 in d_pairs:
        va = jnp.einsum("...rs,...s->...r", match_34x16, _lo16_f32(dp_u32))
        vb = jnp.einsum("...rs,...s->...r", match_34x16, _hi16_f32(dp_u32))
        if col_a == 112:
            va = jnp.where(has_dense, dense_c112, va)
        out_f32 = out_f32.at[..., col_a].set(va).at[..., col_b].set(vb)

    tiles_bf16 = out_f32.astype(jnp.bfloat16)
    return jnp.concatenate([tiles_bf16, meta], axis=-2)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _roll(x: jax.Array, shift: int, axis: int) -> jax.Array:
    """Native non-negative `pltpu.roll` wrapper (emits 1-cycle `tpu.dynamic_rotate` on v6e)."""
    s = shift % x.shape[axis]
    if s == 0:
        return x
    if hasattr(pltpu, "roll"):
        return pltpu.roll(x, s, axis)
    return jnp.roll(x, s, axis=axis)


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _row_valid_mask_64(
    pid: Any, g0: int, r_off: int, *, bg: int, B: int, need_b_mask: bool
) -> jax.Array:
    """Build `(64, 1)` boolean validity mask for rows `r_off..r_off+63` using pure `tpu.iota`."""
    r_i = jnp.arange(64, dtype=jnp.int32)[:, None] + r_off
    r_ok = r_i < 117
    if need_b_mask:
        r_g = (r_i >= 39).astype(jnp.int32) + (r_i >= 78).astype(jnp.int32)
        r_ok = r_ok & ((pid * bg + g0 + r_g) < B)
    return r_ok


def _load_slice_bg_pad8(
    tile_r: Any,
    col_off: int,
    pid: Any,
    *,
    bg: int,
    bg_pad8: int,
    B: int,
    tiles_per_24: int,
    need_b_mask: bool,
) -> jax.Array:
    """Load `(bg_pad8, 128)` `uint32` slice (`S0`, `S1`, or `S2`) for active `bg` games (8-aligned)."""
    u32 = jnp.uint32
    if bg == 24:
        raw = tile_r[0:24, col_off : col_off + 128]
    elif bg == 12:
        is_hi = (pid & 1) != 0
        lo16 = tile_r[0:16, col_off : col_off + 128]
        hi16 = _roll(tile_r[8:24, col_off : col_off + 128], -4, 0)
        raw = jnp.where(is_hi, hi16, lo16)
    elif bg == 6:
        sub = pid & (tiles_per_24 - 1)
        c0 = tile_r[0:8, col_off : col_off + 128]
        c1 = tile_r[8:16, col_off : col_off + 128]
        c2 = tile_r[16:24, col_off : col_off + 128]
        r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        s0 = c0
        s1 = jnp.where(r8 < 2, _roll(c0, -6, 0), _roll(c1, 2, 0))
        s2 = jnp.where(r8 < 4, _roll(c1, -4, 0), _roll(c2, 4, 0))
        s3 = _roll(c2, -2, 0)
        raw = jnp.where(sub == 3, s3, jnp.where(sub == 2, s2, jnp.where(sub == 1, s1, s0)))
    else:
        assert bg == 3
        sub = pid & (tiles_per_24 - 1)
        c0 = tile_r[0:8, col_off : col_off + 128]
        c1 = tile_r[8:16, col_off : col_off + 128]
        c2 = tile_r[16:24, col_off : col_off + 128]
        r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        s0 = c0
        s1 = _roll(c0, -3, 0)
        s2 = jnp.where(r8 < 2, _roll(c0, -6, 0), _roll(c1, 2, 0))
        s3 = _roll(c1, -1, 0)
        s4 = _roll(c1, -4, 0)
        s5 = jnp.where(r8 < 1, _roll(c1, -7, 0), _roll(c2, 1, 0))
        s6 = _roll(c2, -2, 0)
        s7 = _roll(c2, -5, 0)
        raw = jnp.where(
            sub == 7,
            s7,
            jnp.where(
                sub == 6,
                s6,
                jnp.where(
                    sub == 5,
                    s5,
                    jnp.where(
                        sub == 4,
                        s4,
                        jnp.where(
                            sub == 3, s3, jnp.where(sub == 2, s2, jnp.where(sub == 1, s1, s0))
                        ),
                    ),
                ),
            ),
        )

    r_pad = lax.broadcasted_iota(jnp.int32, (bg_pad8, 128), 0)
    ok = r_pad < bg
    if need_b_mask:
        ok = ok & ((pid * bg + r_pad) < B)
    if (bg_pad8 > bg) or need_b_mask:
        return jnp.where(ok, raw, u32(0))
    return raw


def _collapse_4_sublanes(
    q_for_wk: jax.Array, r8: jax.Array, blk: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Extract `w_k` for games `0..3` (sublanes 0..3) and `4..7` (sublanes 4..7) with 0 XLU rotates."""
    u32 = jnp.uint32
    m = jnp.where((r8 == blk) | (r8 == (blk + 4)), q_for_wk, u32(0))
    wa = (m[0:1, :] | m[1:2, :]) | (m[2:3, :] | m[3:4, :])
    wb = (m[4:5, :] | m[5:6, :]) | (m[6:7, :] | m[7:8, :])
    return wa, wb


def _extract_w07_pair4g(
    v0: jax.Array, v1: jax.Array
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Convert 8 games of `(S0, S1)` `(8, 128)` into two 4-game tuples of `(w0..w7)` `(1, 128)`.

    Uses ONLY 6 native `(8, 128)` `pltpu.roll` lane-rotates and ZERO `(128, 128)` transposes.
    """
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    blk = lax.broadcasted_iota(jnp.int32, (8, 128), 1) >> 5

    v0_r = (v0, _roll(v0, 32, 1), _roll(v0, 64, 1), _roll(v0, 96, 1))
    v1_r = (v1, _roll(v1, 32, 1), _roll(v1, 64, 1), _roll(v1, 96, 1))

    wa_list: list[jax.Array] = []
    wb_list: list[jax.Array] = []
    for vr in (v0_r, v1_r):
        for wk in range(4):
            # Sublane g_mod4 in 0..3 needs word wk moved to blk == g_mod4:
            # blk == 0 -> vr[(-wk) & 3], blk == 1 -> vr[(1 - wk) & 3], etc.
            q_wk = jnp.where(
                blk == 0,
                vr[(-wk) & 3],
                jnp.where(
                    blk == 1,
                    vr[(1 - wk) & 3],
                    jnp.where(blk == 2, vr[(2 - wk) & 3], vr[(3 - wk) & 3]),
                ),
            )
            wa, wb = _collapse_4_sublanes(q_wk, r8, blk)
            wa_list.append(wa)
            wb_list.append(wb)
    return tuple(wa_list), tuple(wb_list)
