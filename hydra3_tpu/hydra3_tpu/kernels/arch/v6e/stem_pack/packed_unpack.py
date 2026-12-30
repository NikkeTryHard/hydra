"""Feature-major unpack, Dama handling, and SB assembly helpers for the v6e packed stem kernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import pl

from .common import (
    _FEAT_WORD_SRC,
    _RECENCY_COL_TO_SLOT,
    TOK_META_ROWS,
    _extract_w07_pair4g,
    _load_slice_bg_pad8,
    _roll,
)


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
    hd_0 = has_dense_bg_1x128[0, g_base] if g_base < bg else jnp.int32(0)
    hd_1 = has_dense_bg_1x128[0, g_base + 1] if (g_base + 1) < bg else jnp.int32(0)
    hd_2 = has_dense_bg_1x128[0, g_base + 2] if (g_base + 2) < bg else jnp.int32(0)
    hd_3 = has_dense_bg_1x128[0, g_base + 3] if (g_base + 3) < bg else jnp.int32(0)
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
    ) > jnp.int32(0)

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
    tile_has_dama = jnp.sum(
        (jnp.where(is_dama_s2, s2_pad, u32(0)) != u32(0)).astype(jnp.int32)
    ) > jnp.int32(0)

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
                grp_has_dama = jnp.sum(
                    (jnp.where(in_h & is_dama_031, s2_8, u32(0)) != u32(0)).astype(jnp.int32)
                ) > jnp.int32(0)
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
