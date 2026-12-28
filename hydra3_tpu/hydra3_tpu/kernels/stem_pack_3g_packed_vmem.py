"""Wave-145C: Shared Bit-Packed `TokPubPacked` VMEM Unpacker + Fused Stem + RMSNorm + 3-Game Pack.

Replaces `[B, 39, 128]` BF16 (`9,984 B/lane`) H2D/HBM reads with bit-packed `(tok_tile_u32,
tok_meta_bf16)` (`[B, 384]` `uint32` + `[B, 5, 128]` `bfloat16`, `2,816 B/lane` = `3.55x` wire
compression) unpacked on-chip inside TPU `v6e` VMEM before the Stem GEMM.

Locked `TokPubPacked` bit contract (0-ULP bit-exact to `mahcu_tpu_wire.hpp`):
- `tok_tile_u32 [B, 384]` `uint32` (`(8, 128)` HBM-aligned):
  - `S0 [0..127]`: `w[0..3][0..31]` word-major (`S0[w * 32 + r]`).
  - `S1 [128..255]`: `w[4..7][0..31]` word-major (`S1[(w - 4) * 32 + r]`).
  - `S2 [256..383]`:
    - `[0..15]`: `w[0..7][32..33]` (`S2[w * 2 + (r - 32)]`).
    - `[16..95]`: Sparse-16 Stage-2B Dama (`d0..d4`, 16 `u32` each: `{112,113}`, `{114,115}`,
      `{116,117}`, `{118,119}`, `{121,122}` with `lo16 = bf16_a`, `hi16 = bf16_b`).
    - `[96..99]`: `dama_row_ids[16]` packed as 4 little-endian `uint32` (`u8[16]`, `0..33` or `0xFF`).
    - `[100]`: `inv_du_f32` (bitcast `u32 -> f32`).
    - `[104..120]`: dense `col112_bf16[34]` (17 `u32` pairs: `lo16 = row 2i`, `hi16 = row 2i+1`).
    - `[101..103, 121..127]`: zero.
- `tok_meta_bf16 [B, 5, 128]` `bfloat16`: raw rows `34..38` (4 seat tokens + match token).

TPU `v6e` Mosaic guarantees:
- `broadcast_to + swapaxes` `(128, 128)` XLU transposes -> ZERO dynamic VMEM gathers, ZERO
  `stablehlo.scatter`, ZERO 3D reshapes, ZERO shape-changing `u32 <-> bf16` bitcasts.
- `bg = 24` (`8` SBs, `m_tile = 1024`) default with automatic `bg = 12` (`4` SBs, `m_tile = 512`,
  sharing `(24, 384)` `(8, 128)`-aligned DMA blocks) fallback so physical VMEM stays
  `<= 6.5 MiB / 92 MiB` across all widths (`W in {128, 256, 384, 512}`) and variants
  (Actor, PrivQ `priv_extra`, v7.3/v8 `tok_ext`, Event-GRU `eg_proj_40`, `s3_zero_suited_green`).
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


def _build_packed_lut_u32_np() -> np.ndarray:
    """Build single-source-of-truth `[32, 128]` `uint32` decode table for JAX & Pallas unpackers.

    Row layout:
    - `0..6`  : bit shifts (`sh0, sh1, sh2, sh3, sh4, sh5, sh7_lin`) for 97 linear/binary cols
    - `7..13` : bit masks (`mk0, mk1, mk2, mk3, mk4, mk5, mk7_lin`)
    - `14`    : FP32 scales (bitcast `f32 -> u32`)
    - `15`    : FP32 upper clamps (bitcast `f32 -> u32`; `1e9` for unclamped cols)
    - `16..19`: recency shifts & masks (`sh6_rec, mk6_rec, sh7_rec, mk7_rec`)
    - `20..27`: FP32 binary-exp factors `exp(-rate * 2^b)` for `b = 0..7` (bitcast `f32 -> u32`)
    - `28..31`: zero padding (8-sublane alignment)
    """
    lut = np.zeros((PACKED_LUT_ROWS, 128), dtype=np.uint32)
    scale = np.zeros((128,), dtype=np.float32)
    clamp = np.full((128,), np.float32(1.0e9), dtype=np.float32)

    inv7 = np.float32(1.0) / np.float32(7.0)
    inv3 = np.float32(1.0) / np.float32(3.0)
    inv16 = np.float32(1.0 / 16.0)
    inv18 = np.float32(1.0) / np.float32(18.0)
    inv32 = np.float32(1.0 / 32.0)

    def _set_lin(
        word_slot: int,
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

    # Word 0 direct & clamped linear fields (slot 0).
    _set_lin(0, 0, 20, 7, 1.0)
    _set_lin(0, 1, 31, 1, 1.0)
    _set_lin(0, 4, 1, 7, 0.25)
    _set_lin(0, 7, 23, 7, 0.25, 1.25)
    _set_lin(0, 8, 26, 7, 0.25)
    _set_lin(0, 9, 29, 3, 0.5)
    _set_lin(0, 16, 15, 1, 1.0)
    _set_lin(0, 18, 12, 7, inv7)
    _set_lin(0, 22, 16, 1, 1.0)
    _set_lin(0, 24, 4, 255, inv32, 1.5)
    _set_lin(0, 91, 17, 1, 1.0)
    _set_lin(0, 92, 18, 1, 1.0)
    _set_lin(0, 93, 19, 1, 1.0)
    _set_lin(0, 105, 16, 1, 1.0)
    _set_lin(0, 106, 4, 255, inv32, 1.0)

    # Word 1: 32 binary flags (slot 1).
    for bit_i, col in enumerate(_W1_BINARY_COLS):
        _set_lin(1, col, bit_i, 1, 1.0)

    # Word 2: 15 binary flags + 5 scaled fields (slot 2).
    for bit_i, col in enumerate(_W2_BINARY_COLS):
        _set_lin(2, col, bit_i, 1, 1.0)
    _set_lin(2, 19, 15, 7, inv7)
    _set_lin(2, 20, 18, 7, inv7)
    _set_lin(2, 21, 21, 7, inv7)
    _set_lin(2, 25, 24, 31, inv16, 1.0)
    _set_lin(2, 99, 29, 7, 0.25)

    # Word 3: 12 scaled fields (slot 3).
    _set_lin(3, 29, 0, 3, 0.5)
    _set_lin(3, 35, 2, 3, 0.5)
    _set_lin(3, 41, 4, 3, 0.5)
    for k, col in enumerate((46, 47, 48, 49)):
        _set_lin(3, col, 6 + 3 * k, 7, 0.25)
    for k, col in enumerate((64, 65, 66)):
        _set_lin(3, col, 18 + 3 * k, 7, 0.25)
    _set_lin(3, 103, 27, 3, inv3)
    _set_lin(3, 107, 29, 3, 0.5)

    # Word 4: 9x3b *0.25 + col62 5b *0.125 (slot 4).
    for k, col in enumerate((70, 71, 72, 73, 74, 75)):
        _set_lin(4, col, 3 * k, 7, 0.25)
    for k, col in enumerate((79, 81, 83)):
        _set_lin(4, col, 18 + 3 * k, 7, 0.25)
    _set_lin(4, 62, 27, 31, 0.125, 2.0)

    # Word 5: 6x5b *(1/18) + col120 2b *(1/3) (slot 5).
    for k, col in enumerate((67, 68, 69, 80, 82, 84)):
        _set_lin(5, col, 5 * k, 31, inv18)
    _set_lin(5, 120, 30, 3, inv3)

    # Word 7 linear field: col125 7b *(1/32) clamped to 2.0 (slot 6).
    _set_lin(6, 125, 24, 127, inv32, 2.0)

    lut[14, :] = scale.view(np.uint32)
    lut[15, :] = clamp.view(np.uint32)

    # Recency shifts/masks (rows 16..19) and binary-exp factors (rows 20..27).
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

    lut.setflags(write=False)
    return lut


_PACKED_LUT_U32_NP: np.ndarray = _build_packed_lut_u32_np()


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

    # Assemble w0..w7 of shape [*lead, 34, 1] uint32.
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

    # 1. All 97 linear/binary/clamped columns across w0..w5 + w7[col125].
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

    # 2. All 8 recency columns (cols 30, 31, 36, 37, 42, 43, 61 turn + col 60 step).
    c_rec = ((w6 >> lut[16]) & lut[17]) | ((w7 >> lut[18]) & lut[19])
    rec_nz = c_rec != u32(0)
    age = jnp.where(rec_nz, c_rec - u32(1), u32(0))
    v_rec = jnp.where(rec_nz, jnp.float32(1.0), jnp.float32(0.0))
    for b in range(8):
        bit_on = ((age >> u32(b)) & u32(1)) != u32(0)
        v_rec = v_rec * jnp.where(bit_on, rec_fac[b], jnp.float32(1.0))
    out_f32 = out_f32 + v_rec

    # 3. Derived w0 fields (5, 12, 13, 63, 94, 95, 104) + col108 (w7).
    valid_b = (w0 & u32(1)) != u32(0)  # [*lead, 34, 1]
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

    # 4. Sparse-16 Stage-2B Dama (cols 112..119, 121..122) + dense col112_bf16[34] (S2[104..120]).
    ids_packed = s2[..., 96:100]  # [*lead, 4] u32
    dama_ids = jnp.stack(
        [
            (ids_packed >> u32(0)) & u32(0xFF),
            (ids_packed >> u32(8)) & u32(0xFF),
            (ids_packed >> u32(16)) & u32(0xFF),
            (ids_packed >> u32(24)) & u32(0xFF),
        ],
        axis=-1,
    ).reshape((*lead, 16))  # [*lead, 16] u32
    match_34x16 = (
        dama_ids[..., None, :].astype(jnp.int32) == jnp.arange(34, dtype=jnp.int32)[:, None]
    ).astype(jnp.float32)  # [*lead, 34, 16]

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
    dense_pairs = s2[..., 104:121]  # [*lead, 17] u32
    has_dense = jnp.any(dense_pairs != u32(0), axis=-1, keepdims=True)  # [*lead, 1]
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
    assert bg % 3 == 0 and bg > 0, f"bg must be a positive multiple of 3, got {bg}"
    sb_per_tile = bg // 3
    m_tile = sb_per_tile * 128
    tile_block_rows = 24

    # 2x double-buffered streaming I/O specs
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
            io_specs.append(((bg, S_eg, W), 2))  # d_eg_out bf16

    # 1x static inputs (weights, pos_emb, gamma, packed LUT)
    static_specs: list[tuple[tuple[int, ...], int]] = [
        ((128, W), 2),  # w_pub_t bf16
        ((128, W), 2),  # pos_sb bf16
        ((8, W), 2),  # gam_8 bf16
        ((PACKED_LUT_ROWS, 128), 4),  # lut_u32
    ]
    if has_priv:
        static_specs.append(((k_priv, W), 2))
    if has_ext:
        static_specs.append(((k_ext, W), 2))

    # 1x VMEM scratch buffers (in-place pre_buf eliminates dpre_buf in BWD!)
    scratch_specs: list[tuple[tuple[int, ...], int]] = [
        ((m_tile, 128), 2),  # tok_sb bf16
        ((m_tile, W), 2),  # pre_buf bf16 (overwritten in-place with d_pre in BWD)
        ((3, 128, 128), 4),  # tr_buf (S0, S1, S2) XLU transpose staging u32
    ]
    if has_priv:
        scratch_specs.append(((m_tile, k_priv), 2))
    if has_ext:
        scratch_specs.append(((m_tile, k_ext), 2))
    if is_bwd:
        scratch_specs.extend(
            [
                ((W, 128), 4),  # dw_pub_acc f32
                ((128, W), 4),  # dpos_sb_acc f32
                ((8, W), 4),  # dgam_8_acc f32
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


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _row_valid_mask_64(
    pid, g0: int, r_off: int, *, bg: int, B: int, need_b_mask: bool
) -> jax.Array:
    """Build `(64, 1)` boolean validity mask for rows `r_off..r_off+63` using pure `tpu.iota`."""
    r_i = jnp.arange(64, dtype=jnp.int32)[:, None] + r_off
    r_ok = r_i < 117
    if need_b_mask:
        r_g = (r_i >= 39).astype(jnp.int32) + (r_i >= 78).astype(jnp.int32)
        r_ok = r_ok & ((pid * bg + g0 + r_g) < B)
    return r_ok


def _unpack_chunk_f32(
    w0: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w3: jax.Array,
    w4: jax.Array,
    w5: jax.Array,
    w6: jax.Array,
    w7: jax.Array,
    inv_du_1x128: jax.Array,
    lut_r: Any,
    *,
    rows: int,
    is_tail_32_33: bool,
    s3_zero_suited_green: bool,
) -> jax.Array:
    """Unpack all 113 bitfield/recency/derived columns on an 8-aligned `(rows, 128)` VREG slab."""
    u32 = jnp.uint32

    def _lu(row_i: int) -> jax.Array:
        return jnp.broadcast_to(lut_r[row_i : row_i + 1, :], (rows, 128))

    def _lf(row_i: int) -> jax.Array:
        return jnp.broadcast_to(
            lax.bitcast_convert_type(lut_r[row_i : row_i + 1, :], jnp.float32), (rows, 128)
        )

    # 1. All 97 linear/binary/clamped columns across w0..w5 + w7[col125].
    raw_int = (
        ((w0 >> _lu(0)) & _lu(7))
        | ((w1 >> _lu(1)) & _lu(8))
        | ((w2 >> _lu(2)) & _lu(9))
        | ((w3 >> _lu(3)) & _lu(10))
        | ((w4 >> _lu(4)) & _lu(11))
        | ((w5 >> _lu(5)) & _lu(12))
        | ((w7 >> _lu(6)) & _lu(13))
    )
    out_f32 = jnp.minimum(raw_int.astype(jnp.int32).astype(jnp.float32) * _lf(14), _lf(15))

    # 2. All 8 recency columns (7 turn-recency + 1 step-recency) via single 8-step mul-chain.
    c_rec = ((w6 >> _lu(16)) & _lu(17)) | ((w7 >> _lu(18)) & _lu(19))
    rec_nz = c_rec != u32(0)
    age = jnp.where(rec_nz, c_rec - u32(1), u32(0))
    v_rec = jnp.where(rec_nz, jnp.float32(1.0), jnp.float32(0.0))
    for b in range(8):
        bit_on = ((age >> u32(b)) & u32(1)) != u32(0)
        v_rec = v_rec * jnp.where(bit_on, _lf(20 + b), jnp.float32(1.0))
    out_f32 = out_f32 + v_rec

    # 3. Derived w0 fields (5, 12, 13, 63, 94, 95, 104) + col108 (w7).
    c128 = lax.broadcasted_iota(jnp.int32, (rows, 128), 1)
    valid_b = (w0 & u32(1)) != u32(0)
    seen_u = (w0 >> u32(1)) & u32(7)
    uke_u = (w0 >> u32(4)) & u32(0xFF)
    c18_u = (w0 >> u32(12)) & u32(7)
    c16_b = ((w0 >> u32(15)) & u32(1)) != u32(0)
    c94_b = ((w0 >> u32(17)) & u32(7)) != u32(0)
    inv_du_b = jnp.broadcast_to(inv_du_1x128, (rows, 128))

    v5 = jnp.where(
        valid_b,
        jnp.float32(1.0) - seen_u.astype(jnp.int32).astype(jnp.float32) * jnp.float32(0.25),
        jnp.float32(0.0),
    )
    v12 = (seen_u == u32(4)).astype(jnp.float32)
    v13 = (seen_u == u32(3)).astype(jnp.float32)
    v63 = jnp.minimum(jnp.float32(1.5), uke_u.astype(jnp.int32).astype(jnp.float32) * inv_du_b)
    v94 = c94_b.astype(jnp.float32)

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

    out_f32 = jnp.where(c128 == 5, v5, out_f32)
    out_f32 = jnp.where(c128 == 12, v12, out_f32)
    out_f32 = jnp.where(c128 == 13, v13, out_f32)
    out_f32 = jnp.where(c128 == 63, v63, out_f32)
    out_f32 = jnp.where(c128 == 94, v94, out_f32)
    if is_tail_32_33:
        r_i = lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
        out_f32 = jnp.where(c128 == 95, (valid_b & (r_i == 0)).astype(jnp.float32), out_f32)
    elif not s3_zero_suited_green:
        r_i = lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
        green_r = (r_i == 19) | (r_i == 20) | (r_i == 21) | (r_i == 23) | (r_i == 25)
        out_f32 = jnp.where(c128 == 95, (valid_b & green_r).astype(jnp.float32), out_f32)
    out_f32 = jnp.where(c128 == 104, v104, out_f32)
    out_f32 = jnp.where(c128 == 108, v108, out_f32)
    return out_f32


def _unpack_one_game_39x128(
    tile_r: Any,
    meta_r: Any,
    tr_buf: Any,
    lut_r: Any,
    gi: int,
    pid: Any,
    *,
    bg: int,
    B: int,
    k_pub: int,
    tiles_per_24: int,
    need_b_mask: bool,
    s3_zero_suited_green: bool,
) -> jax.Array:
    """Unpack one bit-packed game `gi` into `[39, 128]` BF16 strictly via `(128, 128)` XLU transposes."""
    u32 = jnp.uint32
    s0_row = tile_r[gi : gi + 1, 0:128]
    s1_row = tile_r[gi : gi + 1, 128:256]
    s2_row = tile_r[gi : gi + 1, 256:384]
    if tiles_per_24 > 1:
        sub = pid & (tiles_per_24 - 1)
        for sub_i in range(1, tiles_per_24):
            r_idx = sub_i * bg + gi
            is_sub = sub == sub_i
            s0_row = jnp.where(is_sub, tile_r[r_idx : r_idx + 1, 0:128], s0_row)
            s1_row = jnp.where(is_sub, tile_r[r_idx : r_idx + 1, 128:256], s1_row)
            s2_row = jnp.where(is_sub, tile_r[r_idx : r_idx + 1, 256:384], s2_row)

    meta_g = meta_r[gi, :, :]
    if need_b_mask:
        g_ok = (pid * bg + gi) < B
        z1_u32 = jnp.zeros((1, 128), dtype=jnp.uint32)
        s0_row = jnp.where(g_ok, s0_row, z1_u32)
        s1_row = jnp.where(g_ok, s1_row, z1_u32)
        s2_row = jnp.where(g_ok, s2_row, z1_u32)
        meta_g = jnp.where(g_ok, meta_g, jnp.zeros((TOK_META_ROWS, 128), dtype=jnp.bfloat16))

    # 3x (128, 128) XLU transposes: each row k holds S_j[k] broadcast across all 128 lanes.
    tr_buf[0, :, :] = jnp.swapaxes(jnp.broadcast_to(s0_row, (128, 128)), 0, 1)
    tr_buf[1, :, :] = jnp.swapaxes(jnp.broadcast_to(s1_row, (128, 128)), 0, 1)
    tr_buf[2, :, :] = jnp.swapaxes(jnp.broadcast_to(s2_row, (128, 128)), 0, 1)

    # Extract dama_row_ids[0..15] onto lanes 0..15 and inv_du_f32 from S2[96..103].
    ids_blk = tr_buf[2, 96:104, :]  # (8, 128) u32
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    b_shift = ((c8 & 3) * 8).astype(u32)
    slot_match = (c8 < 16) & (r8 == (c8 >> 2))
    ids_bytes = jnp.where(slot_match, (ids_blk >> b_shift) & u32(0xFF), u32(0))
    dama_ids_1x128 = jnp.sum(ids_bytes.astype(jnp.int32), axis=0, keepdims=True)
    inv_du_1x128 = lax.bitcast_convert_type(jnp.roll(ids_blk, -4, axis=0)[0:1, :], jnp.float32)

    # Sparse-16 Stage-2B Dama + dense col112_bf16[34] via ONE (40, 128) @ (128, 128) MXU scatter.
    dense_blk = tr_buf[2, 104:128, :]  # (24, 128) u32
    r24 = lax.broadcasted_iota(jnp.int32, (24, 128), 0)
    c24 = lax.broadcasted_iota(jnp.int32, (24, 128), 1)
    dense_valid_u32 = jnp.where(r24 < 17, dense_blk, u32(0))
    has_dense_1x128 = jnp.sum((dense_valid_u32 != u32(0)).astype(jnp.int32), axis=0, keepdims=True)
    has_dense_b = has_dense_1x128 > 0

    c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
    d0_16 = tr_buf[2, 16:32, :]
    d1_16 = tr_buf[2, 32:48, :]
    d2_16 = tr_buf[2, 48:64, :]
    d3_16 = tr_buf[2, 64:80, :]
    d4_16 = tr_buf[2, 80:96, :]
    use_d0_112 = (c16 == 112) & (~jnp.broadcast_to(has_dense_b, (16, 128)))
    dama_hi = (
        jnp.where(use_d0_112, d0_16 << u32(16), u32(0))
        | jnp.where(c16 == 113, d0_16 & u32(0xFFFF0000), u32(0))
        | jnp.where(c16 == 114, d1_16 << u32(16), u32(0))
        | jnp.where(c16 == 115, d1_16 & u32(0xFFFF0000), u32(0))
        | jnp.where(c16 == 116, d2_16 << u32(16), u32(0))
        | jnp.where(c16 == 117, d2_16 & u32(0xFFFF0000), u32(0))
        | jnp.where(c16 == 118, d3_16 << u32(16), u32(0))
        | jnp.where(c16 == 119, d3_16 & u32(0xFFFF0000), u32(0))
        | jnp.where(c16 == 121, d4_16 << u32(16), u32(0))
        | jnp.where(c16 == 122, d4_16 & u32(0xFFFF0000), u32(0))
    )
    v_dama_16 = lax.bitcast_convert_type(dama_hi, jnp.float32).astype(jnp.bfloat16)

    is_c112_24 = c24 == 112
    even_24 = lax.bitcast_convert_type(
        jnp.where(is_c112_24, dense_valid_u32 << u32(16), u32(0)), jnp.float32
    ).astype(jnp.bfloat16)
    odd_24 = lax.bitcast_convert_type(
        jnp.where(is_c112_24, dense_valid_u32 & u32(0xFFFF0000), u32(0)), jnp.float32
    ).astype(jnp.bfloat16)
    v_128 = jnp.concatenate(
        [v_dama_16, even_24, odd_24, jnp.zeros((64, 128), dtype=jnp.bfloat16)], axis=0
    )

    r40 = lax.broadcasted_iota(jnp.int32, (40, 128), 0)
    c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
    ids_40 = jnp.broadcast_to(dama_ids_1x128, (40, 128))
    m_dama = (c40 < 16) & (r40 < 34) & (ids_40 == r40)
    m_even = (r40 < 34) & ((r40 & 1) == 0) & (c40 == (16 + (r40 >> 1)))
    m_odd = (r40 < 34) & ((r40 & 1) == 1) & (c40 == (40 + (r40 >> 1)))
    m_40 = (m_dama | m_even | m_odd).astype(jnp.bfloat16)
    dama_40_f32 = lax.dot_general(
        m_40, v_128, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    # Unpack rows 0..31 (32, 128).
    tok_0_31_f32 = (
        _unpack_chunk_f32(
            tr_buf[0, 0:32, :],
            tr_buf[0, 32:64, :],
            tr_buf[0, 64:96, :],
            tr_buf[0, 96:128, :],
            tr_buf[1, 0:32, :],
            tr_buf[1, 32:64, :],
            tr_buf[1, 64:96, :],
            tr_buf[1, 96:128, :],
            inv_du_1x128,
            lut_r,
            rows=32,
            is_tail_32_33=False,
            s3_zero_suited_green=s3_zero_suited_green,
        )
        + dama_40_f32[0:32, :]
    )

    # Unpack rows 32..33 via 8-sublane aligned rolls on S2[0..15].
    s2_lo8 = tr_buf[2, 0:8, :]
    s2_hi8 = tr_buf[2, 8:16, :]
    tok_32_39_f32 = (
        _unpack_chunk_f32(
            s2_lo8,
            jnp.roll(s2_lo8, -2, axis=0),
            jnp.roll(s2_lo8, -4, axis=0),
            jnp.roll(s2_lo8, -6, axis=0),
            s2_hi8,
            jnp.roll(s2_hi8, -2, axis=0),
            jnp.roll(s2_hi8, -4, axis=0),
            jnp.roll(s2_hi8, -6, axis=0),
            inv_du_1x128,
            lut_r,
            rows=8,
            is_tail_32_33=True,
            s3_zero_suited_green=s3_zero_suited_green,
        )
        + dama_40_f32[32:40, :]
    )

    tg_bf16 = jnp.concatenate(
        [
            tok_0_31_f32.astype(jnp.bfloat16),
            tok_32_39_f32.astype(jnp.bfloat16)[0:2, :],
            meta_g,
        ],
        axis=0,
    )
    if k_pub < 128:
        k_mask = jnp.arange(128, dtype=jnp.int32)[None, :] < k_pub
        tg_bf16 = jnp.where(k_mask, tg_bf16, jnp.bfloat16(0.0))
    return tg_bf16


def _unpack_and_pack_to_sb(
    tile_r: Any,
    meta_r: Any,
    tok_sb: Any,
    priv_r: Any,
    priv_sb: Any,
    ext_r: Any,
    ext_sb: Any,
    tr_buf: Any,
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
    """Unpack `bg = 3 * sb_per_tile` packed games (+ optional priv/ext) into `[m_tile, 128]` SBs."""
    z11_tok = jnp.zeros((11, 128), dtype=jnp.bfloat16)
    z_priv_g = jnp.zeros((SEQ_LEN, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z11_priv = jnp.zeros((11, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z_ext_g = jnp.zeros((SEQ_LEN, k_ext), dtype=jnp.bfloat16) if has_ext else None
    z11_ext = jnp.zeros((11, k_ext), dtype=jnp.bfloat16) if has_ext else None

    for sb in range(sb_per_tile):
        g0 = sb * 3
        s0 = sb * 128
        parts_t = [
            _unpack_one_game_39x128(
                tile_r,
                meta_r,
                tr_buf,
                lut_r,
                g0 + go,
                pid,
                bg=bg,
                B=B,
                k_pub=k_pub,
                tiles_per_24=tiles_per_24,
                need_b_mask=need_b_mask,
                s3_zero_suited_green=s3_zero_suited_green,
            )
            for go in range(3)
        ]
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
    lut_u32: jax.Array,  # [32, 128] u32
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
        tr_buf = refs[idx]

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
                tr_buf,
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
    in_specs.append(pl.BlockSpec((PACKED_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_u32)

    scratch_shapes: list[Any] = [pltpu.VMEM((m_tile, 128), jnp.bfloat16)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((3, 128, 128), jnp.uint32),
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
    lut_u32: jax.Array,  # [32, 128] u32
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
    """Backward Pallas kernel: remat packed unpack + in-place RMSNorm Bwd + pure BF16 MXU dW."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    assert 24 % bg == 0, f"bg={bg} must divide 24"
    tiles_per_24 = 24 // bg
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
        tr_buf = refs[idx]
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

        # 1. Remat packed unpack into tok_sb [m_tile, 128] (+ optional priv/ext).
        _unpack_and_pack_to_sb(
            tile_r,
            meta_r,
            tok_sb,
            priv_r,
            priv_sb,
            ext_r,
            ext_sb,
            tr_buf,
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

        # 2. Remat stem_spatial in ONE full-m_tile Pure-NT BF16 MXU GEMM.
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

        # 3. Per-SB remat stem_pre + in-place RMSNorm Bwd (pre_buf -> d_pre) + d_eg_out.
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
                    # Overwrite pre_buf in-place with d_pre BF16 (saves 0.5-1.0 MiB VMEM!).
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

        # 4. Pure BF16 x BF16 -> FP32 MXU dW accumulation from in-place pre_buf (holding d_pre).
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
    in_specs.append(pl.BlockSpec((PACKED_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_u32)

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
            pltpu.VMEM((3, 128, 128), jnp.uint32),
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
    """Prepare VMEM-ready stem weights/pos/gamma/packed-LUT tables once per call."""
    W = stem_w.shape[0]
    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)  # [k_pub, W]
    if k_pub < 128:
        w_pub_t = jnp.pad(w_pub_t, ((0, 128 - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_bf = pos_emb.astype(jnp.bfloat16)
    pos_sb = jnp.concatenate(
        [pos_bf, pos_bf, pos_bf, jnp.zeros((11, W), dtype=jnp.bfloat16)], axis=0
    )
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))
    lut_u32 = jnp.asarray(_PACKED_LUT_U32_NP)
    return w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_u32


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

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_u32 = _prep_stem_weights_and_tables(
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
        lut_u32,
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

    w_pub_t, w_priv_t, w_ext_t, pos_sb, gam_8, lut_u32 = _prep_stem_weights_and_tables(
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
        lut_u32,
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
        lut_u32,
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
        lut_u32,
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
        lut_u32,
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
    "PACKED_LUT_ROWS",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "estimate_stem_pack_3g_packed_vmem_mib",
    "stem_pack_3g_packed_vmem",
    "stem_pack_3g_packed_vmem_op",
    "unpack_tok_pub_packed_jax",
]
