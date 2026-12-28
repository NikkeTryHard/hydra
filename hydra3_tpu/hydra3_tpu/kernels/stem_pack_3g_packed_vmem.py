"""Wave-147A: SOL Feature-Major Batched `TokPubPacked` VMEM Unpacker + Stem + RMSNorm + 3-Game Pack.

Replaces `[B, 39, 128]` BF16 (`9,984 B/lane`) H2D/HBM reads with bit-packed `(tok_tile_u32,
tok_meta_bf16)` (`[B, 384]` `uint32` + `[B, 5, 128]` `bfloat16`, `2,816 B/lane` = `3.55x` wire
compression) unpacked on-chip inside TPU `v6e` VMEM before the Stem GEMM.

Wave-147A XLU/MXU SOL architecture (vs Wave-145C per-game unpacker):
- Unpacks 4 games (`4 x 32 = 128` tile rows `0..31`) simultaneously in feature-major `(128, 128)`
  BF16 layout using 3 native `(8, 128)` `pltpu.roll` lane-rotates + 16 8-feature VREG slabs +
  1 single `(128, 128)` BF16 `tpu.transpose` per 4 games (`6` BF16 transposes for all 24 games).
- Unpacks rows `32..33` of ALL `bg <= 24` games simultaneously (`2 * bg <= 48 <= 128` lanes) using
  1 single `(128, 128)` `uint32` `tpu.transpose` of `S2` + 1 single `(128, 128)` BF16 `tpu.transpose`.
- Cuts total `(128, 128)` XLU transposes per 24-game tile (8 SBs) from `72` `u32` (`9.0`/SB) down
  to `1` `u32` + `7` `bf16` (`1.0`/SB = `9.0x` fewer transposes, `~16x` fewer XLU cycles).
- Guards Stage-2B Dama (`cols 112..119, 121..122` + dense `col112`) with runtime scalar `@pl.when`
  (`scf.if`, skipped on `~88%–97%` of real Mahjong games) and batches 4 games into 1 tiny
  `(16, 128) @ (128, 128)` MXU scatter (`0` MXU ops for rows `32..33` Dama), cutting static Dama
  MXU launches `4x`, worst-case Dama FLOPs `10x`, and real-game Dama FLOPs `~85x`.
- Preserves exact 0-ULP bit parity vs `mahcu_tpu_wire.hpp` / `mahcu_tpu_wire_packed.hpp`, ZERO
  dynamic gathers, ZERO `stablehlo.scatter`, ZERO 3D reshapes, ZERO shape-changing `u32<->bf16`
  bitcasts, and physical VMEM `<= 6.5 MiB / 92 MiB` across all production widths and variants.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig
from . import make_tpu_compiler_params, pl, pltpu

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


def _phys_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    """Exact TPU v6e `(8, 128)` physical VMEM byte size for a buffer shape."""
    if len(shape) == 1:
        return 8 * (((shape[0] + 127) // 128) * 128) * elem_bytes
    lead = 1
    for d in shape[:-2]:
        lead *= d
    r = ((shape[-2] + 7) // 8) * 8
    c = ((shape[-1] + 127) // 128) * 128
    return lead * r * c * elem_bytes


def _log_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    n = 1
    for d in shape:
        n *= d
    return n * elem_bytes


def estimate_stem_pack_3g_packed_vmem_mib(
    *,
    W: int,
    bg: int = 24,
    has_eg: bool = True,
    S_eg: int = 40,
    has_priv: bool = False,
    k_priv: int = 16,
    has_ext: bool = False,
    k_ext: int = 16,
    is_bwd: bool = False,
) -> dict[str, float]:
    """Compute exact logical & `(8, 128)`-tiled physical VMEM footprint in MiB (inside 92 MiB)."""
    assert bg % 3 == 0 and bg > 0 and 24 % bg == 0, f"bg must divide 24 and 3, got {bg}"
    sb_per_tile = bg // 3
    m_tile = sb_per_tile * 128
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    tile_block_rows = 24

    io_specs: list[tuple[tuple[int, ...], int]] = [
        ((tile_block_rows, TOK_TILE_U32_COLS), 4),  # tile_r u32
        ((bg, TOK_META_ROWS, 128), 2),  # meta_r bf16
        ((sb_per_tile, 128, W), 2),  # r0_out (FWD) or dr0_r (BWD) bf16
    ]
    if has_priv:
        io_specs.append(((bg, SEQ_LEN, k_priv), 2))
    if has_ext:
        io_specs.append(((bg, SEQ_LEN, k_ext), 2))
    if has_eg:
        io_specs.append(((bg, S_eg, W), 2))
        if is_bwd:
            io_specs.append(((bg, S_eg, W), 2))

    static_specs: list[tuple[tuple[int, ...], int]] = [
        ((128, W), 2),  # w_pub_t bf16
        ((128, W), 2),  # pos_sb bf16
        ((8, W), 2),  # gam_8 bf16
        ((PACKED_FEAT_LUT_ROWS, 128), 4),  # lut_feat_u32
    ]
    if has_priv:
        static_specs.append(((k_priv, W), 2))
    if has_ext:
        static_specs.append(((k_ext, W), 2))

    scratch_specs: list[tuple[tuple[int, ...], int]] = [
        ((m_tile, 128), 2),  # tok_sb bf16
        ((m_tile, W), 2),  # pre_buf bf16 (in-place d_pre in BWD)
        ((128, 128), 4),  # s2_tr_buf u32 (1x S2 transpose for all bg games)
        ((128, 128), 2),  # feat_buf bf16 (feature-major staging)
        ((64, 128), 2),  # tail_bf_buf bf16 (rows 32..33 for all bg games)
        ((n_grp4 * 128, 128), 2),  # rows32_buf bf16 (rows 0..31 for all bg games)
        ((bg_pad8, 128), 4),  # s2_pad_buf u32 (active bg S2 rows)
    ]
    if has_priv:
        scratch_specs.append(((m_tile, k_priv), 2))
    if has_ext:
        scratch_specs.append(((m_tile, k_ext), 2))
    if is_bwd:
        scratch_specs.extend(
            [
                ((W, 128), 4),
                ((128, W), 4),
                ((8, W), 4),
            ]
        )
        if has_priv:
            scratch_specs.append(((W, k_priv), 4))
        if has_ext:
            scratch_specs.append(((W, k_ext), 4))

    mib = float(1024 * 1024)
    io_phys = 2 * sum(_phys_bytes(sh, eb) for sh, eb in io_specs)
    io_log = 2 * sum(_log_bytes(sh, eb) for sh, eb in io_specs)
    st_phys = sum(_phys_bytes(sh, eb) for sh, eb in static_specs)
    st_log = sum(_log_bytes(sh, eb) for sh, eb in static_specs)
    sc_phys = sum(_phys_bytes(sh, eb) for sh, eb in scratch_specs)
    sc_log = sum(_log_bytes(sh, eb) for sh, eb in scratch_specs)
    tot_phys = (io_phys + st_phys + sc_phys) / mib
    tot_log = (io_log + st_log + sc_log) / mib
    return {
        "io_2x_mib": io_phys / mib,
        "static_1x_mib": st_phys / mib,
        "scratch_1x_mib": sc_phys / mib,
        "total_logical_mib": tot_log,
        "total_physical_mib": tot_phys,
        "total_mib": tot_phys,
    }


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


def _unpack_128_rows_to_feat_buf(
    ws: tuple[jax.Array, ...],
    inv_du_1x128: jax.Array,
    green_mask_1x128: jax.Array | None,
    lut_r: Any,
    feat_buf: Any,
    *,
    k_pub: int,
) -> None:
    """Unpack all 113 non-Dama features across 128 tile rows into feature-major `feat_buf [128, 128]`."""
    u32 = jnp.uint32
    w0, _w1, _w2, _w3, _w4, _w5, w6, w7 = ws

    # 1. Pre-compute the 8 derived rows (1, 128) bf16 from w0 and w7.
    valid_b = (w0 & u32(1)) != u32(0)
    seen_u = (w0 >> u32(1)) & u32(7)
    uke_u = (w0 >> u32(4)) & u32(0xFF)
    c18_u = (w0 >> u32(12)) & u32(7)
    c16_b = ((w0 >> u32(15)) & u32(1)) != u32(0)
    c94_b = ((w0 >> u32(17)) & u32(7)) != u32(0)

    v5 = jnp.where(
        valid_b,
        jnp.float32(1.0) - seen_u.astype(jnp.int32).astype(jnp.float32) * jnp.float32(0.25),
        jnp.float32(0.0),
    ).astype(jnp.bfloat16)
    v12 = (seen_u == u32(4)).astype(jnp.bfloat16)
    v13 = (seen_u == u32(3)).astype(jnp.bfloat16)
    v63 = jnp.minimum(
        jnp.float32(1.5), uke_u.astype(jnp.int32).astype(jnp.float32) * inv_du_1x128
    ).astype(jnp.bfloat16)
    v94 = c94_b.astype(jnp.bfloat16)
    v95 = (
        (valid_b & green_mask_1x128).astype(jnp.bfloat16)
        if green_mask_1x128 is not None
        else jnp.zeros((1, 128), dtype=jnp.bfloat16)
    )
    uke_nz = uke_u != u32(0)
    v104 = jnp.where(
        (c16_b & (seen_u < u32(4))) | (uke_nz & (c18_u == u32(7))),
        jnp.float32(1.0),
        jnp.where(uke_nz & (c18_u == u32(6)), jnp.float32(0.5), jnp.float32(0.0)),
    ).astype(jnp.bfloat16)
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
    ).astype(jnp.bfloat16)
    derived_map: dict[int, jax.Array] = {
        5: v5,
        12: v12,
        13: v13,
        63: v63,
        94: v94,
        95: v95,
        104: v104,
        108: v108,
    }

    # 2. Compute ALL 8 recency features in ONE (8, 128) VREG (8-step binary-exp mul-chain).
    w_rec = jnp.concatenate([w6, w6, w6, w6, w6, w7, w7, w7], axis=0)
    rec_sh_mk = lut_r[448:456, :]
    c_rec = (w_rec >> (rec_sh_mk & u32(0xFF))) & (rec_sh_mk >> u32(8))
    rec_nz = c_rec != u32(0)
    age = jnp.where(rec_nz, c_rec - u32(1), u32(0))
    v_rec = jnp.where(rec_nz, jnp.float32(1.0), jnp.float32(0.0))
    for b in range(8):
        bit_on = ((age >> u32(b)) & u32(1)) != u32(0)
        fac_b = lax.bitcast_convert_type(lut_r[384 + 8 * b : 392 + 8 * b, :], jnp.float32)
        v_rec = v_rec * jnp.where(bit_on, fac_b, jnp.float32(1.0))
    rec_bf16 = v_rec.astype(jnp.bfloat16)

    # 3. Unpack 16 aligned 8-feature slabs directly into feat_buf[8*slab : 8*slab + 8, :].
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    z1_u32 = jnp.zeros((1, 128), dtype=jnp.uint32)
    z8_bf16 = jnp.zeros((8, 128), dtype=jnp.bfloat16)
    for slab in range(16):
        c0 = slab * 8
        if c0 >= k_pub or slab == 14:
            feat_buf[c0 : c0 + 8, :] = z8_bf16
            continue
        w_parts = [
            ws[_FEAT_WORD_SRC[c0 + j]] if _FEAT_WORD_SRC[c0 + j] >= 0 else z1_u32 for j in range(8)
        ]
        w_slab = jnp.concatenate(w_parts, axis=0)
        sh_mk = lut_r[c0 : c0 + 8, :]
        sc = lax.bitcast_convert_type(lut_r[128 + c0 : 128 + c0 + 8, :], jnp.float32)
        hi = lax.bitcast_convert_type(lut_r[256 + c0 : 256 + c0 + 8, :], jnp.float32)
        raw_i = ((w_slab >> (sh_mk & u32(0xFF))) & (sh_mk >> u32(8))).astype(jnp.int32)
        slab_bf = jnp.minimum(raw_i.astype(jnp.float32) * sc, hi).astype(jnp.bfloat16)
        for j in range(8):
            col = c0 + j
            if col in derived_map:
                slab_bf = jnp.where(r8 == j, jnp.broadcast_to(derived_map[col], (8, 128)), slab_bf)
            elif col in _RECENCY_COL_TO_SLOT:
                r_slot = _RECENCY_COL_TO_SLOT[col]
                rec_row = rec_bf16[r_slot : r_slot + 1, :]
                slab_bf = jnp.where(r8 == j, jnp.broadcast_to(rec_row, (8, 128)), slab_bf)
        feat_buf[c0 : c0 + 8, :] = slab_bf


def _apply_dama_4g_to_feat_buf(
    s2_4_in: jax.Array,
    s2_tr_buf: Any,
    feat_buf: Any,
    has_dense_bg_1x128: jax.Array,
    g_base: int,
    *,
    bg: int,
) -> None:
    """Scatter Sparse-16 Stage-2B Dama + dense col112 for 4 games (rows 0..31) via 1 (16,128) MXU.

    Invoked strictly inside `@pl.when(grp_has_dama)` (`scf.if`, skipped on ~88% of real groups).
    ZERO `tpu.transpose` ops; uses 7 native `(8, 128)` `pltpu.roll` rotates + 1 tiny MXU matmul.
    """
    u32 = jnp.uint32
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    seg = c8 >> 4  # 0..7 (16-lane blocks)

    # 7 native 16-lane rotates of s2_4_in (sublanes 0..3 hold games g_base..g_base+3).
    rots = tuple(_roll(s2_4_in, 16 * t, 1) for t in range(8))

    def _pack_dama_p(p_src: int) -> jax.Array:
        # Collect block 16*p_src from games 0..3 into lanes 0..63 (16*gk .. 16*gk + 15).
        q = jnp.where(
            seg == 0,
            rots[(0 - p_src) & 7],
            jnp.where(
                seg == 1,
                rots[(1 - p_src) & 7],
                jnp.where(seg == 2, rots[(2 - p_src) & 7], rots[(3 - p_src) & 7]),
            ),
        )
        m = jnp.where((seg < 4) & (r8 == seg), q, u32(0))
        return (m[0:1, :] | m[1:2, :]) | (m[2:3, :] | m[3:4, :])

    d_packed = tuple(_pack_dama_p(1 + p) for p in range(5))  # d0..d4 at lanes 0..63

    # Dense col112 pairs (rows 0..31 at lanes 104..119 -> align to 96..111 via -8 roll, then pack into 64..127).
    s2_d = _roll(s2_4_in, -8, 1)
    d_rots = (
        _roll(s2_d, -32, 1),  # gk=0: 96..111 -> 64..79
        _roll(s2_d, -16, 1),  # gk=1: 96..111 -> 80..95
        s2_d,  # gk=2: 96..111 -> 96..111
        _roll(s2_d, 16, 1),  # gk=3: 96..111 -> 112..127
    )
    q_den = jnp.where(
        seg == 4,
        d_rots[0],
        jnp.where(seg == 5, d_rots[1], jnp.where(seg == 6, d_rots[2], d_rots[3])),
    )
    m_den = jnp.where((seg >= 4) & (r8 == (seg - 4)), q_den, u32(0))
    dense_64 = (m_den[0:1, :] | m_den[1:2, :]) | (m_den[2:3, :] | m_den[3:4, :])

    # Build per-slot `has_dense` mask on lanes 0..63 matching `unpack_tok_pub_packed_jax`.
    c1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    seg1 = c1 >> 4
    hd_0 = (has_dense_bg_1x128[0, g_base] > 0) if g_base < bg else jnp.bool_(False)
    hd_1 = (has_dense_bg_1x128[0, g_base + 1] > 0) if (g_base + 1) < bg else jnp.bool_(False)
    hd_2 = (has_dense_bg_1x128[0, g_base + 2] > 0) if (g_base + 2) < bg else jnp.bool_(False)
    hd_3 = (has_dense_bg_1x128[0, g_base + 3] > 0) if (g_base + 3) < bg else jnp.bool_(False)
    hd_k64 = jnp.where(
        seg1 == 0,
        jnp.broadcast_to(hd_0, (1, 128)),
        jnp.where(
            seg1 == 1,
            jnp.broadcast_to(hd_1, (1, 128)),
            jnp.where(
                seg1 == 2,
                jnp.broadcast_to(hd_2, (1, 128)),
                jnp.broadcast_to(hd_3, (1, 128)),
            ),
        ),
    )

    def _lo_bf(u: jax.Array) -> jax.Array:
        return lax.bitcast_convert_type(u << u32(16), jnp.float32).astype(jnp.bfloat16)

    def _hi_bf(u: jax.Array) -> jax.Array:
        return lax.bitcast_convert_type(u & u32(0xFFFF0000), jnp.float32).astype(jnp.bfloat16)

    z1_bf = jnp.zeros((1, 128), dtype=jnp.bfloat16)
    in_lo64 = c1 < 64
    d0_lo = jnp.where(in_lo64 & (~hd_k64), _lo_bf(d_packed[0]), z1_bf)
    den_lo = jnp.where(~in_lo64, _lo_bf(dense_64), z1_bf)
    den_hi = jnp.where(~in_lo64, _hi_bf(dense_64), z1_bf)

    # Assemble v_dama (16, 128) bf16: row 0 = col112(even/d0), row 15 = col112(odd/d0).
    v_rows = [
        jnp.where(in_lo64, d0_lo, den_lo),  # 0: col 112 (even dense or d0)
        jnp.where(in_lo64, _hi_bf(d_packed[0]), z1_bf),  # 1: col 113
        jnp.where(in_lo64, _lo_bf(d_packed[1]), z1_bf),  # 2: col 114
        jnp.where(in_lo64, _hi_bf(d_packed[1]), z1_bf),  # 3: col 115
        jnp.where(in_lo64, _lo_bf(d_packed[2]), z1_bf),  # 4: col 116
        jnp.where(in_lo64, _hi_bf(d_packed[2]), z1_bf),  # 5: col 117
        jnp.where(in_lo64, _lo_bf(d_packed[3]), z1_bf),  # 6: col 118
        jnp.where(in_lo64, _hi_bf(d_packed[3]), z1_bf),  # 7: col 119
        z1_bf,  # 8: col 120 (from w5)
        jnp.where(in_lo64, _lo_bf(d_packed[4]), z1_bf),  # 9: col 121
        jnp.where(in_lo64, _hi_bf(d_packed[4]), z1_bf),  # 10: col 122
        z1_bf,  # 11: col 123
        z1_bf,  # 12: col 124
        z1_bf,  # 13: col 125
        z1_bf,  # 14: col 126
        jnp.where(in_lo64, d0_lo, den_hi),  # 15: col 112 odd scratch
    ]
    v_dama_16 = jnp.concatenate(v_rows, axis=0)  # (16, 128) bf16

    # Build m_dama (128_K, 128_rows) bf16 via scalar VMEM splats of dama_row_ids (0 transposes!).
    r16 = lax.broadcasted_iota(jnp.int32, (16, 128), 0)
    c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
    r32_16 = c16 & 31
    blk_16 = c16 >> 5
    b_sh16 = ((r16 & 3) * 8).astype(u32)
    w_idx16 = r16 >> 2

    m_lo_parts: list[jax.Array] = []
    for gk in range(4):
        g_abs = g_base + gk
        if g_abs < bg:
            id0 = jnp.broadcast_to(s2_tr_buf[96, g_abs], (16, 128))
            id1 = jnp.broadcast_to(s2_tr_buf[97, g_abs], (16, 128))
            id2 = jnp.broadcast_to(s2_tr_buf[98, g_abs], (16, 128))
            id3 = jnp.broadcast_to(s2_tr_buf[99, g_abs], (16, 128))
            id_w = jnp.where(
                w_idx16 == 0, id0, jnp.where(w_idx16 == 1, id1, jnp.where(w_idx16 == 2, id2, id3))
            )
            ids_g = ((id_w >> b_sh16) & u32(0xFF)).astype(jnp.int32)
            m_gk = ((ids_g == r32_16) & (blk_16 == gk)).astype(jnp.bfloat16)
        else:
            m_gk = jnp.zeros((16, 128), dtype=jnp.bfloat16)
        m_lo_parts.append(m_gk)

    r64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)
    c64 = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
    m_hi = (((c64 >> 5) == (r64 >> 4)) & (((c64 & 31) >> 1) == (r64 & 15))).astype(jnp.bfloat16)
    m_128 = jnp.concatenate([*m_lo_parts, m_hi], axis=0)  # (128, 128) bf16

    d_out_16 = lax.dot_general(
        v_dama_16, m_128, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    c112_merged = jnp.where((c1 & 1) == 0, d_out_16[0:1, :], d_out_16[15:16, :])
    d_lo8 = jnp.where(r8 == 0, jnp.broadcast_to(c112_merged, (8, 128)), d_out_16[0:8, :])
    d_hi8 = jnp.where(r8 == 7, jnp.float32(0.0), d_out_16[8:16, :])
    feat_buf[112:120, :] = d_lo8.astype(jnp.bfloat16)
    feat_buf[120:128, :] = (feat_buf[120:128, :].astype(jnp.float32) + d_hi8).astype(jnp.bfloat16)


def _apply_dama_tail_to_feat_buf(
    s2_tr_buf: Any,
    feat_buf: Any,
    has_dense_bg_1x128: jax.Array,
    *,
    bg: int,
) -> None:
    """Apply Stage-2B Dama + dense col112 for rows `32..33` of ALL `bg` games (0 MXU, 0 transposes)."""
    u32 = jnp.uint32
    ids_blk = s2_tr_buf[96:104, :]
    r4 = lax.broadcasted_iota(jnp.int32, (4, 128), 0)
    b_sh4 = (r4 * 8).astype(u32)
    id_parts = [
        ((jnp.broadcast_to(ids_blk[j : j + 1, :], (4, 128)) >> b_sh4) & u32(0xFF)).astype(jnp.int32)
        for j in range(4)
    ]
    ids_16 = jnp.concatenate(id_parts, axis=0)  # (16, 128): row s = slot s, col g = game g
    c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
    m32 = (ids_16 == 32) & (c16 < bg)
    m33 = (ids_16 == 33) & (c16 < bg)

    p120 = s2_tr_buf[120:128, :][0:1, :]
    d112_32 = lax.bitcast_convert_type(p120 << u32(16), jnp.float32)
    d112_33 = lax.bitcast_convert_type(p120 & u32(0xFFFF0000), jnp.float32)
    c1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)

    d_cols: list[jax.Array] = []
    for p in range(5):
        dp = s2_tr_buf[16 + 16 * p : 32 + 16 * p, :]
        lo_f = lax.bitcast_convert_type(dp << u32(16), jnp.float32)
        hi_f = lax.bitcast_convert_type(dp & u32(0xFFFF0000), jnp.float32)
        a32 = jnp.sum(jnp.where(m32, lo_f, jnp.float32(0.0)), axis=0, keepdims=True)
        a33 = jnp.sum(jnp.where(m33, lo_f, jnp.float32(0.0)), axis=0, keepdims=True)
        b32 = jnp.sum(jnp.where(m32, hi_f, jnp.float32(0.0)), axis=0, keepdims=True)
        b33 = jnp.sum(jnp.where(m33, hi_f, jnp.float32(0.0)), axis=0, keepdims=True)
        if p == 0:
            hd_b = has_dense_bg_1x128 > 0
            a32 = jnp.where(hd_b, d112_32, a32)
            a33 = jnp.where(hd_b, d112_33, a33)
        d_cols.append(jnp.where(c1 < 32, a32, _roll(a33, 32, 1)).astype(jnp.bfloat16))
        d_cols.append(jnp.where(c1 < 32, b32, _roll(b33, 32, 1)).astype(jnp.bfloat16))

    # d_cols[0..7] -> cols 112..119; d_cols[8..9] -> cols 121..122.
    feat_buf[112:120, :] = jnp.concatenate(d_cols[0:8], axis=0)
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    hi_cur = feat_buf[120:128, :]
    hi_cur = jnp.where(r8 == 1, jnp.broadcast_to(d_cols[8], (8, 128)), hi_cur)
    hi_cur = jnp.where(r8 == 2, jnp.broadcast_to(d_cols[9], (8, 128)), hi_cur)
    feat_buf[120:128, :] = hi_cur


def _unpack_and_pack_to_sb(
    tile_r: Any,
    meta_r: Any,
    tok_sb: Any,
    priv_r: Any,
    priv_sb: Any,
    ext_r: Any,
    ext_sb: Any,
    s2_tr_buf: Any,
    feat_buf: Any,
    tail_bf_buf: Any,
    rows32_buf: Any,
    s2_pad_buf: Any,
    lut_r: Any,
    pid: Any,
    *,
    sb_per_tile: int,
    bg: int,
    B: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    has_priv: bool,
    has_ext: bool,
    tiles_per_24: int,
    need_b_mask: bool,
    s3_zero_suited_green: bool,
) -> None:
    """Feature-major batched unpack of `bg` packed games into `[m_tile, 128]` SBs.

    For `bg=24` (8 SBs): `1` u32 `(128,128)` transpose (`S2`) + `7` bf16 `(128,128)` transposes
    (`6` for rows `0..31`, `1` for rows `32..33`) = `8` total (down from `72` u32 transposes!).
    """
    u32 = jnp.uint32
    bg_pad8 = ((bg + 7) // 8) * 8

    # 1. Stage active bg rows of S2 and run ONE (128, 128) u32 XLU transpose for ALL bg games.
    s2_pad = _load_slice_bg_pad8(
        tile_r,
        256,
        pid,
        bg=bg,
        bg_pad8=bg_pad8,
        B=B,
        tiles_per_24=tiles_per_24,
        need_b_mask=need_b_mask,
    )
    s2_pad_buf[...] = s2_pad
    s2_128 = jnp.concatenate([s2_pad, jnp.zeros((128 - bg_pad8, 128), dtype=jnp.uint32)], axis=0)
    s2_tr_buf[...] = jnp.swapaxes(s2_128, 0, 1)

    # Per-game `has_dense` (rows 104..120 in s2_tr_buf, kept int32 for Mosaic scalar indexing).
    r24 = lax.broadcasted_iota(jnp.int32, (24, 128), 0)
    dense_tr = jnp.where(r24 < 17, s2_tr_buf[104:128, :], u32(0))
    has_dense_bg_1x128 = jnp.sum((dense_tr != u32(0)).astype(jnp.int32), axis=0, keepdims=True)
    c_s2 = lax.broadcasted_iota(jnp.int32, (bg_pad8, 128), 1)
    is_dama_s2 = ((c_s2 >= 16) & (c_s2 < 96)) | ((c_s2 >= 104) & (c_s2 < 121))
    tile_has_dama = jnp.any(jnp.where(is_dama_s2, s2_pad != u32(0), False))

    # 2. Unpack rows 32..33 for ALL bg games simultaneously -> 1 BF16 (128, 128) XLU transpose.
    s2_lo8 = s2_tr_buf[0:8, :]
    s2_hi8 = s2_tr_buf[8:16, :]
    s2_lo8_r32 = _roll(s2_lo8, 32, 1)
    s2_hi8_r32 = _roll(s2_hi8, 32, 1)
    c1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    in_32 = c1 < 32
    w_tail_list: list[jax.Array] = []
    for sb_blk, sb_r32 in ((s2_lo8, s2_lo8_r32), (s2_hi8, s2_hi8_r32)):
        for wk in range(4):
            w_r32 = sb_blk[2 * wk : 2 * wk + 1, :]
            w_r33 = sb_r32[2 * wk + 1 : 2 * wk + 2, :]
            w_tail_list.append(jnp.where(in_32, w_r32, w_r33))
    inv_du_24 = lax.bitcast_convert_type(s2_tr_buf[100:101, :], jnp.float32)
    inv_du_tail = jnp.where(in_32, inv_du_24, _roll(inv_du_24, 32, 1))
    _unpack_128_rows_to_feat_buf(
        tuple(w_tail_list), inv_du_tail, in_32, lut_r, feat_buf, k_pub=k_pub
    )
    if k_pub >= 128:

        @pl.when(tile_has_dama)
        def _dama_tail():
            _apply_dama_tail_to_feat_buf(s2_tr_buf, feat_buf, has_dense_bg_1x128, bg=bg)

    tail_bf_buf[...] = jnp.swapaxes(feat_buf[...], 0, 1)[0:64, :]

    # 3. Unpack rows 0..31 in 4-game groups (128 rows/group) -> n_grp4 BF16 XLU transposes.
    s0_pad = _load_slice_bg_pad8(
        tile_r,
        0,
        pid,
        bg=bg,
        bg_pad8=bg_pad8,
        B=B,
        tiles_per_24=tiles_per_24,
        need_b_mask=need_b_mask,
    )
    s1_pad = _load_slice_bg_pad8(
        tile_r,
        128,
        pid,
        bg=bg,
        bg_pad8=bg_pad8,
        B=B,
        tiles_per_24=tiles_per_24,
        need_b_mask=need_b_mask,
    )
    blk1 = c1 >> 5
    r32_1 = c1 & 31
    green_r32 = (
        None
        if s3_zero_suited_green
        else ((r32_1 == 19) | (r32_1 == 20) | (r32_1 == 21) | (r32_1 == 23) | (r32_1 == 25))
    )
    r8_d = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    c8_d = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    is_dama_031 = ((c8_d >= 16) & (c8_d < 96)) | ((c8_d >= 104) & (c8_d < 120))

    grp_idx = 0
    for g8 in range(0, bg_pad8, 8):
        v0 = s0_pad[g8 : g8 + 8, :]
        v1 = s1_pad[g8 : g8 + 8, :]
        ws_a, ws_b = _extract_w07_pair4g(v0, v1)
        s2_8 = s2_pad_buf[g8 : g8 + 8, :]
        for half_i, ws_grp in ((0, ws_a), (1, ws_b)):
            g_base = g8 + 4 * half_i
            if g_base >= bg:
                break
            inv_vals = [
                lax.bitcast_convert_type(s2_tr_buf[100, g_base + gk], jnp.float32)
                if (g_base + gk) < bg
                else jnp.float32(0.0)
                for gk in range(4)
            ]
            inv_du_4g = jnp.where(
                blk1 == 0,
                jnp.broadcast_to(inv_vals[0], (1, 128)),
                jnp.where(
                    blk1 == 1,
                    jnp.broadcast_to(inv_vals[1], (1, 128)),
                    jnp.where(
                        blk1 == 2,
                        jnp.broadcast_to(inv_vals[2], (1, 128)),
                        jnp.broadcast_to(inv_vals[3], (1, 128)),
                    ),
                ),
            )
            _unpack_128_rows_to_feat_buf(ws_grp, inv_du_4g, green_r32, lut_r, feat_buf, k_pub=k_pub)
            if k_pub >= 128:
                in_h = (r8_d < 4) if half_i == 0 else (r8_d >= 4)
                grp_has_dama = jnp.any(jnp.where(in_h & is_dama_031, s2_8 != u32(0), False))
                s2_4_aligned = (
                    s2_8
                    if half_i == 0
                    else jnp.concatenate(
                        [s2_8[4:8, :], jnp.zeros((4, 128), dtype=jnp.uint32)], axis=0
                    )
                )

                @pl.when(grp_has_dama)
                def _dama_4g(
                    _s2_4: jax.Array = s2_4_aligned,
                    _gb: int = g_base,
                ):
                    _apply_dama_4g_to_feat_buf(
                        _s2_4, s2_tr_buf, feat_buf, has_dense_bg_1x128, _gb, bg=bg
                    )

            rows32_buf[grp_idx * 128 : (grp_idx + 1) * 128, :] = jnp.swapaxes(feat_buf[...], 0, 1)
            grp_idx += 1

    # 4. Assemble 3-game SBs [m_tile, 128] (+ optional priv_sb / ext_sb).
    z11_tok = jnp.zeros((11, 128), dtype=jnp.bfloat16)
    z_meta = jnp.zeros((TOK_META_ROWS, 128), dtype=jnp.bfloat16)
    k_mask = (jnp.arange(128, dtype=jnp.int32)[None, :] < k_pub) if k_pub < 128 else None
    z_priv_g = jnp.zeros((SEQ_LEN, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z11_priv = jnp.zeros((11, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z_ext_g = jnp.zeros((SEQ_LEN, k_ext), dtype=jnp.bfloat16) if has_ext else None
    z11_ext = jnp.zeros((11, k_ext), dtype=jnp.bfloat16) if has_ext else None

    for sb in range(sb_per_tile):
        g0 = sb * 3
        s0 = sb * 128
        parts_t: list[jax.Array] = []
        for go in range(3):
            gi = g0 + go
            r0_31 = rows32_buf[gi * 32 : (gi + 1) * 32, :]
            r32 = tail_bf_buf[gi : gi + 1, :]
            r33 = tail_bf_buf[32 + gi : 33 + gi, :]
            meta_g = meta_r[gi, :, :]
            if need_b_mask:
                meta_g = jnp.where((pid * bg + gi) < B, meta_g, z_meta)
            if k_mask is not None:
                meta_g = jnp.where(k_mask, meta_g, jnp.bfloat16(0.0))
            parts_t.append(jnp.concatenate([r0_31, r32, r33, meta_g], axis=0))
        parts_t.append(z11_tok)
        tok_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_t, axis=0)

        if has_priv:
            parts_p = []
            for go in range(3):
                gi = g0 + go
                pg = priv_r[gi, :, :]
                if need_b_mask:
                    pg = jnp.where((pid * bg + gi) < B, pg, z_priv_g)
                parts_p.append(pg)
            parts_p.append(z11_priv)
            priv_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_p, axis=0)

        if has_ext:
            parts_e = []
            for go in range(3):
                gi = g0 + go
                eg = ext_r[gi, :, :]
                if need_b_mask:
                    eg = jnp.where((pid * bg + gi) < B, eg, z_ext_g)
                parts_e.append(eg)
            parts_e.append(z11_ext)
            ext_sb[s0 : s0 + 128, :] = jnp.concatenate(parts_e, axis=0)


def _load_eg_sb_chunk(
    eg_r: Any, g0: int, c0: int, pid: Any, *, bg: int, B: int, S_eg: int, need_b_mask: bool
) -> jax.Array:
    """Pack 3 games of `eg_r [bg, S_eg, W]` for one 128-lane chunk `c0..c0+127` into `[128, 128]` BF16."""
    z_eg_g = jnp.zeros((SEQ_LEN, 128), dtype=jnp.bfloat16)
    z11_128 = jnp.zeros((11, 128), dtype=jnp.bfloat16)
    parts = []
    for go in range(3):
        gi = g0 + go
        eg_full = eg_r[gi, :, c0 : c0 + 128]
        eg_g = eg_full[0:SEQ_LEN, :] if S_eg > SEQ_LEN else eg_full
        if need_b_mask:
            eg_g = jnp.where((pid * bg + gi) < B, eg_g, z_eg_g)
        parts.append(eg_g)
    parts.append(z11_128)
    return jnp.concatenate(parts, axis=0)


def _stem_pack_3g_packed_fwd_pallas(
    tok_tile_in: jax.Array,  # [B_tile_in, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    B: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    s3_zero_suited_green: bool,
    single_tile_pad24: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Forward Pallas kernel: packed `(tok_tile_u32, tok_meta_bf16)` -> `r0_sb [n_tiles, sb_per_tile, 128, W]`."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    assert 24 % bg == 0, f"bg={bg} must divide 24"
    tiles_per_24 = 24 // bg
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    m_tile = sb_per_tile * 128
    n_tiles = n_sb // sb_per_tile
    n_valid_tiles = (B + bg - 1) // bg
    has_tail_tiles = n_tiles > n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (eg_in.shape[0] >= n_valid_tiles * bg)
    tile_divisible = (tok_tile_in.shape[0] % 24 == 0) and (
        tok_tile_in.shape[0] >= ((n_valid_tiles * bg + 23) // 24) * 24
    )
    disable_bc = (not need_b_mask) and eg_divisible and tile_divisible

    def _kernel(*refs):
        idx = 0
        tile_r = refs[idx]
        idx += 1
        meta_r = refs[idx]
        idx += 1
        priv_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        eg_r = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        wp_t_r = refs[idx]
        idx += 1
        wpr_t_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        wext_t_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pos_r = refs[idx]
        idx += 1
        gam_r = refs[idx]
        idx += 1
        lut_r = refs[idx]
        idx += 1
        r0_out = refs[idx]
        idx += 1
        tok_sb = refs[idx]
        idx += 1
        priv_sb = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_sb = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pre_buf = refs[idx]
        idx += 1
        s2_tr_buf = refs[idx]
        idx += 1
        feat_buf = refs[idx]
        idx += 1
        tail_bf_buf = refs[idx]
        idx += 1
        rows32_buf = refs[idx]
        idx += 1
        s2_pad_buf = refs[idx]

        pid = pl.program_id(0)

        def _run_valid_tile() -> None:
            _unpack_and_pack_to_sb(
                tile_r,
                meta_r,
                tok_sb,
                priv_r,
                priv_sb,
                ext_r,
                ext_sb,
                s2_tr_buf,
                feat_buf,
                tail_bf_buf,
                rows32_buf,
                s2_pad_buf,
                lut_r,
                pid,
                sb_per_tile=sb_per_tile,
                bg=bg,
                B=B,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                tiles_per_24=tiles_per_24,
                need_b_mask=need_b_mask,
                s3_zero_suited_green=s3_zero_suited_green,
            )

            sp_f32 = lax.dot_general(
                tok_sb[...],
                wp_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                sp_f32 = sp_f32 + lax.dot_general(
                    priv_sb[...],
                    wpr_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                sp_f32 = sp_f32 + lax.dot_general(
                    ext_sb[...],
                    wext_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pre_buf[...] = sp_f32.astype(jnp.bfloat16)

            for sb in range(sb_per_tile):
                g0 = sb * 3
                s0 = sb * 128
                for c0 in range(0, W, 128):
                    eg_c = (
                        _load_eg_sb_chunk(
                            eg_r, g0, c0, pid, bg=bg, B=B, S_eg=S_eg, need_b_mask=need_b_mask
                        )
                        if has_eg
                        else None
                    )
                    for r_off in (0, 64):
                        s_f = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        ) + pos_r[r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                        if has_eg:
                            assert eg_c is not None
                            s_f = s_f + eg_c[r_off : r_off + 64, :].astype(jnp.float32)
                        pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = s_f.astype(
                            jnp.bfloat16
                        )

                for r_off in (0, 64):
                    v_mask_b = _row_valid_mask_64(
                        pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask
                    )
                    sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 128):
                        sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        )
                        sq_acc = sq_acc + sf * sf
                    rstd = jnp.where(
                        v_mask_b,
                        lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps),
                        jnp.float32(0.0),
                    )
                    for c0 in range(0, W, 128):
                        sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                            jnp.float32
                        )
                        gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                        out_f = jnp.where(v_mask_b, sf * rstd * gh, jnp.float32(0.0))
                        r0_out[sb, r_off : r_off + 64, c0 : c0 + 128] = out_f.astype(jnp.bfloat16)

        if has_tail_tiles:

            @pl.when(pid < n_valid_tiles)
            def _valid_tile():
                _run_valid_tile()

            @pl.when(pid >= n_valid_tiles)
            def _zero_tail_tile():
                z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
                for sb in range(sb_per_tile):
                    for c0 in range(0, W, 128):
                        for r_off in (0, 64):
                            r0_out[sb, r_off : r_off + 64, c0 : c0 + 128] = z64
        else:
            _run_valid_tile()

    b_idx_map = (
        (lambda i: (jnp.minimum(i, n_valid_tiles - 1), 0, 0))
        if has_tail_tiles
        else (lambda i: (i, 0, 0))
    )
    if single_tile_pad24:

        def tile_idx_map(i):
            return (0, 0)
    elif tiles_per_24 > 1:

        def tile_idx_map(i):
            return (
                (jnp.minimum(i, n_valid_tiles - 1) // tiles_per_24, 0)
                if has_tail_tiles
                else (i // tiles_per_24, 0)
            )
    else:

        def tile_idx_map(i):
            return (jnp.minimum(i, n_valid_tiles - 1), 0) if has_tail_tiles else (i, 0)

    in_specs: list[Any] = [
        pl.BlockSpec((24, TOK_TILE_U32_COLS), tile_idx_map),
        pl.BlockSpec((bg, TOK_META_ROWS, 128), b_idx_map),
    ]
    in_args: list[Any] = [tok_tile_in, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), b_idx_map))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), b_idx_map))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), b_idx_map))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(w_pub_t)
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda i: (0, 0)))
        in_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda i: (0, 0)))
        in_args.append(w_ext_t)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(pos_sb)
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))
    in_args.append(gam_8)
    in_specs.append(pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_feat_u32)

    scratch_shapes: list[Any] = [pltpu.VMEM((m_tile, 128), jnp.bfloat16)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((128, 128), jnp.uint32),
            pltpu.VMEM((128, 128), jnp.bfloat16),
            pltpu.VMEM((64, 128), jnp.bfloat16),
            pltpu.VMEM((n_grp4 * 128, 128), jnp.bfloat16),
            pltpu.VMEM((bg_pad8, 128), jnp.uint32),
        ]
    )

    dim_sem = ("arbitrary",) if ((not single_tile_pad24) and (tiles_per_24 > 1)) else ("parallel",)
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_stem_pack_3g_packed_fwd",
        out_shape=jax.ShapeDtypeStruct((n_tiles, sb_per_tile, 128, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            dim_sem,
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)


def _stem_pack_3g_packed_bwd_pallas(
    tok_tile_in: jax.Array,  # [B_tile_in, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    d_r0_tiled: jax.Array,  # [n_tiles, sb_per_tile, 128, W] bf16
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    B: int,
    B_eg_eff: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    s3_zero_suited_green: bool,
    single_tile_pad24: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Backward Pallas kernel: remat feature-major unpack + in-place RMSNorm Bwd + pure BF16 MXU dW."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    assert 24 % bg == 0, f"bg={bg} must divide 24"
    tiles_per_24 = 24 // bg
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    m_tile = sb_per_tile * 128
    n_valid_tiles = (B + bg - 1) // bg
    assert n_sb // sb_per_tile >= n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (B_eg_eff >= n_valid_tiles * bg)
    tile_divisible = (tok_tile_in.shape[0] % 24 == 0) and (
        tok_tile_in.shape[0] >= ((n_valid_tiles * bg + 23) // 24) * 24
    )
    disable_bc = (not need_b_mask) and eg_divisible and tile_divisible
    n_dw_outs = 3 + int(has_priv) + int(has_ext)

    def _bwd_kernel(*refs):
        idx = 0
        tile_r = refs[idx]
        idx += 1
        meta_r = refs[idx]
        idx += 1
        priv_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        eg_r = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        dr0_r = refs[idx]
        idx += 1
        wp_t_r = refs[idx]
        idx += 1
        wpr_t_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        wext_t_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pos_r = refs[idx]
        idx += 1
        gam_r = refs[idx]
        idx += 1
        lut_r = refs[idx]
        idx += 1

        d_eg_out = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        dw_pub_out = refs[idx]
        idx += 1
        dw_priv_out = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_out = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_out = refs[idx]
        idx += 1
        dgam_8_out = refs[idx]
        idx += 1

        dw_pub_acc = refs[idx]
        idx += 1
        dw_priv_acc = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_acc = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_acc = refs[idx]
        idx += 1
        dgam_8_acc = refs[idx]
        idx += 1
        tok_sb = refs[idx]
        idx += 1
        priv_sb = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_sb = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pre_buf = refs[idx]
        idx += 1
        s2_tr_buf = refs[idx]
        idx += 1
        feat_buf = refs[idx]
        idx += 1
        tail_bf_buf = refs[idx]
        idx += 1
        rows32_buf = refs[idx]
        idx += 1
        s2_pad_buf = refs[idx]
        idx += 1
        dma_sems = refs[idx]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dw_pub_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            if has_priv:
                dw_priv_acc[...] = jnp.zeros((W, k_priv), dtype=jnp.float32)
            if has_ext:
                dw_ext_acc[...] = jnp.zeros((W, k_ext), dtype=jnp.float32)
            dpos_sb_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dgam_8_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)

        _unpack_and_pack_to_sb(
            tile_r,
            meta_r,
            tok_sb,
            priv_r,
            priv_sb,
            ext_r,
            ext_sb,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            lut_r,
            pid,
            sb_per_tile=sb_per_tile,
            bg=bg,
            B=B,
            k_pub=k_pub,
            k_priv=k_priv,
            k_ext=k_ext,
            has_priv=has_priv,
            has_ext=has_ext,
            tiles_per_24=tiles_per_24,
            need_b_mask=need_b_mask,
            s3_zero_suited_green=s3_zero_suited_green,
        )

        sp_f32 = lax.dot_general(
            tok_sb[...], wp_t_r[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if has_priv:
            sp_f32 = sp_f32 + lax.dot_general(
                priv_sb[...],
                wpr_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            sp_f32 = sp_f32 + lax.dot_general(
                ext_sb[...],
                wext_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        pre_buf[...] = sp_f32.astype(jnp.bfloat16)

        z1_128 = jnp.zeros((1, 128), dtype=jnp.bfloat16)

        for sb in range(sb_per_tile):
            g0 = sb * 3
            s0 = sb * 128

            for c0 in range(0, W, 128):
                eg_c = (
                    _load_eg_sb_chunk(
                        eg_r, g0, c0, pid, bg=bg, B=B, S_eg=S_eg, need_b_mask=need_b_mask
                    )
                    if has_eg
                    else None
                )
                for r_off in (0, 64):
                    s_f = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                        jnp.float32
                    ) + pos_r[r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    if has_eg:
                        assert eg_c is not None
                        s_f = s_f + eg_c[r_off : r_off + 64, :].astype(jnp.float32)
                    pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

            for r_off in (0, 64):
                v_mask_b = _row_valid_mask_64(pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask)
                sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    sq_acc = sq_acc + sf * sf
                rstd = lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps)

                dot_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    p = dy * xu
                    dgam_8_acc[:, c0 : c0 + 128] = dgam_8_acc[:, c0 : c0 + 128] + _sum8(p)
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    dot_acc = dot_acc + p * gh
                dot = jnp.sum(dot_acc, axis=-1, keepdims=True) * inv_w

                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    d_pre = jnp.where(v_mask_b, (dy * gh - xu * dot) * rstd, jnp.float32(0.0))
                    dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] = (
                        dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] + d_pre
                    )
                    pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = d_pre.astype(
                        jnp.bfloat16
                    )

            if has_eg:
                for c0 in range(0, W, 128):
                    v_128 = pre_buf[s0 : s0 + 128, c0 : c0 + 128]
                    if S_eg == 40:
                        d_eg_out[g0, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[0:39, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[39:78, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[78:117, :], z1_128], axis=0
                        )
                    else:
                        d_eg_out[g0, :, c0 : c0 + 128] = v_128[0:39, :]
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = v_128[39:78, :]
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = v_128[78:117, :]

        dw_pub_acc[...] = dw_pub_acc[...] + lax.dot_general(
            pre_buf[...], tok_sb[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if has_priv:
            dw_priv_acc[...] = dw_priv_acc[...] + lax.dot_general(
                pre_buf[...],
                priv_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            dw_ext_acc[...] = dw_ext_acc[...] + lax.dot_general(
                pre_buf[...],
                ext_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        @pl.when(pid == n_valid_tiles - 1)
        def _flush():
            pairs = [(dw_pub_acc, dw_pub_out)]
            if has_priv:
                pairs.append((dw_priv_acc, dw_priv_out))
            if has_ext:
                pairs.append((dw_ext_acc, dw_ext_out))
            pairs.append((dpos_sb_acc, dpos_sb_out))
            pairs.append((dgam_8_acc, dgam_8_out))
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[i])
                for i, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    if single_tile_pad24:

        def tile_idx_map(i):
            return (0, 0)
    elif tiles_per_24 > 1:

        def tile_idx_map(i):
            return (i // tiles_per_24, 0)
    else:

        def tile_idx_map(i):
            return (i, 0)

    in_specs: list[Any] = [
        pl.BlockSpec((24, TOK_TILE_U32_COLS), tile_idx_map),
        pl.BlockSpec((bg, TOK_META_ROWS, 128), lambda i: (i, 0, 0)),
    ]
    in_args: list[Any] = [tok_tile_in, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), lambda i: (i, 0, 0)))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), lambda i: (i, 0, 0)))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)))
    in_args.append(d_r0_tiled)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(w_pub_t)
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda i: (0, 0)))
        in_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda i: (0, 0)))
        in_args.append(w_ext_t)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(pos_sb)
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))
    in_args.append(gam_8)
    in_specs.append(pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_feat_u32)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if has_eg:
        out_shapes.append(jax.ShapeDtypeStruct((B_eg_eff, S_eg, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
    out_shapes.append(jax.ShapeDtypeStruct((W, 128), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_priv:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_priv), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_ext:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_ext), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((128, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((8, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    scratch_shapes: list[Any] = [pltpu.VMEM((W, 128), jnp.float32)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((W, k_priv), jnp.float32))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((W, k_ext), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        ]
    )
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((128, 128), jnp.uint32),
            pltpu.VMEM((128, 128), jnp.bfloat16),
            pltpu.VMEM((64, 128), jnp.bfloat16),
            pltpu.VMEM((n_grp4 * 128, 128), jnp.bfloat16),
            pltpu.VMEM((bg_pad8, 128), jnp.uint32),
            pltpu.SemaphoreType.DMA((n_dw_outs,)),
        ]
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_stem_pack_3g_packed_bwd",
        out_shape=tuple(out_shapes),
        grid=(n_valid_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)


def _prep_stem_weights_and_tables(
    stem_w: jax.Array,
    w_ext: jax.Array | None,
    pos_emb: jax.Array,
    gamma: jax.Array,
    *,
    k_pub: int,
    has_priv: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array, jax.Array, jax.Array]:
    """Prepare VMEM-ready stem weights/pos/gamma/feature-major-LUT tables once per call."""
    W = stem_w.shape[0]
    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)
    if k_pub < 128:
        w_pub_t = jnp.pad(w_pub_t, ((0, 128 - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_bf = pos_emb.astype(jnp.bfloat16)
    pos_sb = jnp.concatenate(
        [pos_bf, pos_bf, pos_bf, jnp.zeros((11, W), dtype=jnp.bfloat16)], axis=0
    )
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))
    lut_feat_u32 = jnp.asarray(_PACKED_FEAT_LUT_U32_NP)
    return w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32


def _select_sb_per_tile(
    *,
    B: int,
    n_sb: int,
    W: int,
    has_eg: bool,
    S_eg: int,
    has_priv: bool,
    k_priv: int,
    has_ext: bool,
    k_ext: int,
    is_bwd: bool,
    bg_override: int | None,
) -> int:
    """Pick `sb_per_tile=8` (`bg=24`) with `sb_per_tile=4` (`bg=12`) VMEM/alignment fallback."""
    if bg_override is not None:
        if bg_override not in (24, 12, 6, 3):
            raise ValueError(f"bg_override must be one of (24, 12, 6, 3), got {bg_override}")
        sb_req = bg_override // 3
        if n_sb % sb_req == 0 and n_sb >= sb_req:
            return sb_req
    if B >= 24 and n_sb % 8 == 0 and n_sb >= 8:
        vmem_24 = estimate_stem_pack_3g_packed_vmem_mib(
            W=W,
            bg=24,
            has_eg=has_eg,
            S_eg=S_eg,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            is_bwd=is_bwd,
        )["total_physical_mib"]
        if vmem_24 <= _VMEM_TARGET_MIB:
            return 8
    if n_sb % 4 == 0 and n_sb >= 4:
        return 4
    if n_sb % 2 == 0 and n_sb >= 2:
        return 2
    return 1


@partial(jax.custom_vjp, nondiff_argnums=(9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19))
def _stem_pack_3g_packed_op(
    stem_w: jax.Array,
    pos_emb: jax.Array,
    gamma: jax.Array,
    eg_proj_40: jax.Array | None,
    w_ext: jax.Array | None,
    tok_tile_u32: jax.Array,
    tok_meta_u16: jax.Array,
    priv_u16: jax.Array | None,
    ext_u16: jax.Array | None,
    n_sb: int,
    sb_fwd: int,
    sb_bwd: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    interpret: bool,
    lp_scheduler: bool | None,
) -> jax.Array:
    B = tok_tile_u32.shape[0]
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg = sb_fwd * 3
    b_valid_pad = ((B + bg - 1) // bg) * bg
    if has_eg:
        assert eg_proj_40 is not None
        S_eg = eg_proj_40.shape[1]
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in = eg_bf[:b_valid_pad] if eg_bf.shape[0] > b_valid_pad else eg_bf
    else:
        S_eg = 0
        eg_in = None

    single_tile_pad24 = B < 24
    tok_tile_in = (
        jnp.pad(tok_tile_u32, ((0, 24 - B), (0, 0)), constant_values=jnp.uint32(0))
        if single_tile_pad24
        else tok_tile_u32
    )

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_packed_fwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_fwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return r0_tiled.reshape(n_sb, 128, W)


def _stem_pack_3g_packed_fwd(
    stem_w,
    pos_emb,
    gamma,
    eg_proj_40,
    w_ext,
    tok_tile_u32,
    tok_meta_u16,
    priv_u16,
    ext_u16,
    n_sb,
    sb_fwd,
    sb_bwd,
    W,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    interpret,
    lp_scheduler,
):
    B = tok_tile_u32.shape[0]
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    has_eg = eg_proj_40 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    bg_fwd = sb_fwd * 3
    bg_bwd = sb_bwd * 3
    b_valid_pad_fwd = ((B + bg_fwd - 1) // bg_fwd) * bg_fwd
    b_valid_pad_bwd = ((B + bg_bwd - 1) // bg_bwd) * bg_bwd
    if has_eg:
        B_eg_orig, S_eg, _ = eg_proj_40.shape
        eg_bf = eg_proj_40 if eg_proj_40.dtype == jnp.bfloat16 else eg_proj_40.astype(jnp.bfloat16)
        eg_in_fwd = eg_bf[:b_valid_pad_fwd] if B_eg_orig > b_valid_pad_fwd else eg_bf
        eg_in_bwd = eg_bf[:b_valid_pad_bwd] if B_eg_orig > b_valid_pad_bwd else eg_bf
        dt_eg = jnp.empty((0,), dtype=eg_proj_40.dtype)
    else:
        B_eg_orig = 0
        S_eg = 0
        eg_in_fwd = None
        eg_in_bwd = None
        dt_eg = None

    single_tile_pad24 = B < 24
    tok_tile_in = (
        jnp.pad(tok_tile_u32, ((0, 24 - B), (0, 0)), constant_values=jnp.uint32(0))
        if single_tile_pad24
        else tok_tile_u32
    )

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_feat_u32 = _prep_stem_weights_and_tables(
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
    )
    r0_tiled = _stem_pack_3g_packed_fwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in_fwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        n_sb=n_sb,
        sb_per_tile=sb_fwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    dt_w = jnp.empty((0,), dtype=stem_w.dtype)
    dt_pos = jnp.empty((0,), dtype=pos_emb.dtype)
    dt_gam = jnp.empty((0,), dtype=gamma.dtype)
    dt_wext = jnp.empty((0,), dtype=w_ext.dtype) if has_ext else None
    res = (
        tok_tile_in,
        tok_meta_u16,
        priv_u16,
        ext_u16 if has_ext else None,
        eg_in_bwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B,
        B_eg_orig,
        S_eg,
        single_tile_pad24,
    )
    return r0_tiled.reshape(n_sb, 128, W), res


def _stem_pack_3g_packed_bwd(
    n_sb,
    sb_fwd,
    sb_bwd,
    W,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    interpret,
    lp_scheduler,
    res,
    d_r0_sb,
):
    del sb_fwd
    (
        tok_tile_in,
        tok_meta_u16,
        priv_u16,
        ext_u16,
        eg_in_bwd,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        dt_w,
        dt_pos,
        dt_gam,
        dt_eg,
        dt_wext,
        B,
        B_eg_orig,
        S_eg,
        single_tile_pad24,
    ) = res
    has_priv = priv_u16 is not None
    has_ext = ext_u16 is not None
    has_eg = eg_in_bwd is not None
    n_tiles = n_sb // sb_bwd
    B_eg_eff = eg_in_bwd.shape[0] if has_eg else 0

    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    d_r0_bf = d_r0_sb if d_r0_sb.dtype == jnp.bfloat16 else d_r0_sb.astype(jnp.bfloat16)
    d_r0_tiled = d_r0_bf.reshape(n_tiles, sb_bwd, 128, W)

    outs = _stem_pack_3g_packed_bwd_pallas(
        tok_tile_in,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        eg_in_bwd,
        d_r0_tiled,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_sb,
        gam_8,
        lut_feat_u32,
        B=B,
        B_eg_eff=B_eg_eff,
        n_sb=n_sb,
        sb_per_tile=sb_bwd,
        W=W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        S_eg=S_eg,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        single_tile_pad24=single_tile_pad24,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    o_i = 0
    d_eg_raw = outs[o_i] if has_eg else None
    if has_eg:
        o_i += 1
    dw_pub_raw = outs[o_i]
    o_i += 1
    dw_priv_raw = outs[o_i] if has_priv else None
    if has_priv:
        o_i += 1
    dw_ext_raw = outs[o_i] if has_ext else None
    if has_ext:
        o_i += 1
    dpos_sb = outs[o_i]
    o_i += 1
    dgam_8 = outs[o_i]

    dw_pub = dw_pub_raw[:, :k_pub] if k_pub < 128 else dw_pub_raw
    if has_priv:
        assert dw_priv_raw is not None
        d_stem_w = jnp.concatenate([dw_pub, dw_priv_raw], axis=1).astype(dt_w.dtype)
    else:
        d_stem_w = dw_pub.astype(dt_w.dtype)
    d_w_ext = dw_ext_raw.astype(dt_wext.dtype) if (has_ext and dt_wext is not None) else None
    d_pos_emb = (dpos_sb[0:39, :] + dpos_sb[39:78, :] + dpos_sb[78:117, :]).astype(dt_pos.dtype)
    d_gamma = jnp.sum(dgam_8, axis=0).astype(dt_gam.dtype)

    if has_eg:
        assert d_eg_raw is not None and dt_eg is not None
        d_eg_out = d_eg_raw if d_eg_raw.dtype == dt_eg.dtype else d_eg_raw.astype(dt_eg.dtype)
        if B_eg_orig > B_eg_eff:
            d_eg_out = jnp.pad(
                d_eg_out,
                ((0, B_eg_orig - B_eg_eff), (0, 0), (0, 0)),
                constant_values=jnp.zeros((), dtype=dt_eg.dtype),
            )
    else:
        d_eg_out = None

    return (d_stem_w, d_pos_emb, d_gamma, d_eg_out, d_w_ext, None, None, None, None)


_stem_pack_3g_packed_op.defvjp(_stem_pack_3g_packed_fwd, _stem_pack_3g_packed_bwd)


def _as_u16_tokens(x: jax.Array) -> jax.Array:
    """Zero-copy view of BF16/U16 tokens as `uint16` for zero-cost `custom_vjp` boundary."""
    if x.dtype == jnp.uint16:
        return x
    bf = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    return lax.bitcast_convert_type(bf, jnp.uint16)


def stem_pack_3g_packed_vmem(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    tok_tile_u32: jax.Array,  # [B, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16/u16
    eg_proj_40: jax.Array | None = None,  # [B_pad, 40, W] or [B, 39, W] bf16
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None
    tokens_ext_bf16: jax.Array | None = None,  # [B, 39, 16] bf16/u16 or None
    s3_zero_suited_green: bool = False,
    align_sb: int | None = None,
    bg_override: int | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> tuple[jax.Array, int, int]:
    """Fused VMEM `TokPubPacked` Unpack + Split-Stem + Event-GRU Add + RMSNorm + 3-game SB Pack."""
    B, n_tile_cols = tok_tile_u32.shape
    assert n_tile_cols == TOK_TILE_U32_COLS, (
        f"Expected tok_tile_u32 shape [B, {TOK_TILE_U32_COLS}], got {tok_tile_u32.shape}"
    )
    assert tok_meta_bf16.shape == (B, TOK_META_ROWS, 128), (
        f"Expected tok_meta_bf16 shape {(B, TOK_META_ROWS, 128)}, got {tok_meta_bf16.shape}"
    )
    W = cfg.width
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    stem_w = params["stem.w"]
    pos_emb = params["stem.pos_emb"]
    gamma = params["stem.gamma"]
    assert stem_w.shape[0] == W and pos_emb.shape == (SEQ_LEN, W) and gamma.shape == (W,)

    if tokens_priv_extra_bf16 is not None:
        assert tokens_priv_extra_bf16.shape[0] == B and tokens_priv_extra_bf16.shape[1] == SEQ_LEN
        k_priv = tokens_priv_extra_bf16.shape[2]
        k_pub = stem_w.shape[1] - k_priv
        assert k_pub <= 128, f"k_pub={k_pub} > 128"
        priv_u16 = _as_u16_tokens(tokens_priv_extra_bf16)
    else:
        k_priv = 0
        k_pub = stem_w.shape[1]
        assert k_pub <= 128, f"k_pub={k_pub} > 128"
        priv_u16 = None

    if tokens_ext_bf16 is not None and ("stem.w_ext" in params):
        assert tokens_ext_bf16.shape[0] == B and tokens_ext_bf16.shape[1] == SEQ_LEN
        k_ext = tokens_ext_bf16.shape[2]
        w_ext = params["stem.w_ext"]
        assert w_ext.shape == (W, k_ext), f"stem.w_ext shape {w_ext.shape} != {(W, k_ext)}"
        ext_u16 = _as_u16_tokens(tokens_ext_bf16)
    else:
        k_ext = 0
        w_ext = None
        ext_u16 = None

    has_eg = eg_proj_40 is not None
    S_eg = 0
    if has_eg:
        assert eg_proj_40 is not None
        assert (
            eg_proj_40.shape[0] >= B
            and eg_proj_40.shape[1] in (SEQ_LEN, 40)
            and eg_proj_40.shape[2] == W
        )
        S_eg = int(eg_proj_40.shape[1])

    tok_tile_u32_c = tok_tile_u32.astype(jnp.uint32)
    tok_meta_u16 = _as_u16_tokens(tok_meta_bf16)
    align_eff = (8 if B >= 24 else (4 if B >= 12 else 2)) if align_sb is None else int(align_sb)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_eff - 1) // align_eff) * align_eff

    sb_fwd = _select_sb_per_tile(
        B=B,
        n_sb=n_sb,
        W=W,
        has_eg=has_eg,
        S_eg=S_eg,
        has_priv=priv_u16 is not None,
        k_priv=k_priv,
        has_ext=ext_u16 is not None,
        k_ext=k_ext,
        is_bwd=False,
        bg_override=bg_override,
    )
    sb_bwd = _select_sb_per_tile(
        B=B,
        n_sb=n_sb,
        W=W,
        has_eg=has_eg,
        S_eg=S_eg,
        has_priv=priv_u16 is not None,
        k_priv=k_priv,
        has_ext=ext_u16 is not None,
        k_ext=k_ext,
        is_bwd=True,
        bg_override=bg_override,
    )

    r0_sb = _stem_pack_3g_packed_op(
        stem_w,
        pos_emb,
        gamma,
        eg_proj_40,
        w_ext,
        tok_tile_u32_c,
        tok_meta_u16,
        priv_u16,
        ext_u16,
        n_sb,
        sb_fwd,
        sb_bwd,
        W,
        k_pub,
        k_priv,
        k_ext,
        float(cfg.rms_eps),
        bool(s3_zero_suited_green),
        bool(interpret),
        lp_scheduler,
    )
    return r0_sb, n_sb, B


stem_pack_3g_packed_vmem_op = stem_pack_3g_packed_vmem

__all__ = [
    "PACKED_FEAT_LUT_ROWS",
    "PACKED_LUT_ROWS",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "stem_pack_3g_packed_vmem",
    "stem_pack_3g_packed_vmem_op",
    "unpack_tok_pub_packed_jax",
]
