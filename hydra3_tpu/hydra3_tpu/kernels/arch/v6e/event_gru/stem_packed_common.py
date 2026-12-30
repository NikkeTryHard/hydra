from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _tile_max_len_i32,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    _apply_dama_4g_to_feat_buf,
    _apply_dama_tail_to_feat_buf,
    _extract_w07_pair4g,
    _roll,
    _unpack_128_rows_to_feat_buf,
)

_BT_DUAL256: int = 512


_HALF_BT: int = 256


_N_24: int = _BT_DUAL256 // 24  # 21


_B_TAIL: int = _N_24 * 24  # 504


_N_TAIL: int = _BT_DUAL256 - _B_TAIL  # 8


_ROWS_24: int = 24 * _SEQ_PAD  # 960 (= 15 * 64)


_VMEM_SUPPORT_MAX_MIB: float = 78.0


_SUPPORTED_K_PUB: tuple[int, ...] = (112, 128)


def _tile_info_smem(lens_128: jax.Array, *, n_b: int, bt: int, t_total: int) -> jax.Array:
    """Build `[3, n_b]` int32 SMEM table: `(tile_max_len, phase = bi % 3, sb_base = (bi*bt)//3)`."""
    max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)
    bi_arr = lax.iota(jnp.int32, n_b)
    phase = bi_arr % jnp.int32(3)
    sb_base = (bi_arr * jnp.int32(bt)) // jnp.int32(3)
    return jnp.stack([max_len, phase, sb_base], axis=0)


def _unpack_packed_n_to_tok40(
    tile_stage: Any,
    meta_stage: Any,
    priv_stage: Any,
    ext_stage: Any,
    slot: Any,
    tok_24_buf: Any,
    priv_24_buf: Any,
    ext_24_buf: Any,
    s2_tr_buf: Any,
    feat_buf: Any,
    tail_bf_buf: Any,
    rows32_buf: Any,
    s2_pad_buf: Any,
    lut_r: Any,
    *,
    n_g: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    has_priv: bool,
    has_ext: bool,
    s3_zero_suited_green: bool,
) -> None:
    """Unpack `n_g` (`24` or `8`) bit-packed games from `*_stage[slot]` into `[n_g*40, ...]` VMEM.

    Reuses Wave-147A's exact feature-major 4-game unpacker (`_extract_w07_pair4g`,
    `_unpack_128_rows_to_feat_buf`, `_apply_dama_4g_to_feat_buf`, `_apply_dama_tail_to_feat_buf`)
    with zero duplicated bitfield math. Row 39 of every 40-row game slot is zero-padded.
    """
    assert n_g in (24, 8), f"n_g must be 24 or 8, got {n_g}"
    u32 = jnp.uint32

    # 1. S2 transpose once for all n_g games.
    s2_pad = tile_stage[slot, 0:n_g, 256:384]
    s2_pad_buf[0:n_g, :] = s2_pad
    s2_128 = jnp.concatenate([s2_pad, jnp.zeros((128 - n_g, 128), dtype=jnp.uint32)], axis=0)
    s2_tr_buf[...] = jnp.swapaxes(s2_128, 0, 1)

    r24 = lax.broadcasted_iota(jnp.int32, (24, 128), 0)
    dense_tr = jnp.where(r24 < 17, s2_tr_buf[104:128, :], u32(0))
    has_dense_bg_1x128 = jnp.sum((dense_tr != u32(0)).astype(jnp.int32), axis=0, keepdims=True)
    c_s2 = lax.broadcasted_iota(jnp.int32, (n_g, 128), 1)
    is_dama_s2 = ((c_s2 >= 16) & (c_s2 < 96)) | ((c_s2 >= 104) & (c_s2 < 121))
    tile_has_dama = jnp.sum(
        (jnp.where(is_dama_s2, s2_pad, u32(0)) != u32(0)).astype(jnp.int32)
    ) > jnp.int32(0)

    # 2. Unpack rows 32..33 for all n_g games simultaneously -> 1 BF16 transpose.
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
    inv_du_n = lax.bitcast_convert_type(s2_tr_buf[100:101, :], jnp.float32)
    inv_du_tail = jnp.where(in_32, inv_du_n, _roll(inv_du_n, 32, 1))
    _unpack_128_rows_to_feat_buf(
        tuple(w_tail_list), inv_du_tail, in_32, lut_r, feat_buf, k_pub=k_pub
    )
    if k_pub >= 128:

        @pl.when(tile_has_dama)
        def _dama_tail():
            _apply_dama_tail_to_feat_buf(s2_tr_buf, feat_buf, has_dense_bg_1x128, bg=n_g)

    tail_bf_buf[...] = jnp.swapaxes(feat_buf[...], 0, 1)[0:64, :]

    # 3. Unpack rows 0..31 in 4-game groups (n_g // 4 BF16 transposes).
    s0_pad = tile_stage[slot, 0:n_g, 0:128]
    s1_pad = tile_stage[slot, 0:n_g, 128:256]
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
    for g8 in range(0, n_g, 8):
        v0 = s0_pad[g8 : g8 + 8, :]
        v1 = s1_pad[g8 : g8 + 8, :]
        ws_a, ws_b = _extract_w07_pair4g(v0, v1)
        s2_8 = s2_pad_buf[g8 : g8 + 8, :]
        for half_i, ws_grp in ((0, ws_a), (1, ws_b)):
            g_base = g8 + 4 * half_i
            inv_vals = [
                lax.bitcast_convert_type(s2_tr_buf[100, g_base + gk], jnp.float32)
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
                        _s2_4, s2_tr_buf, feat_buf, has_dense_bg_1x128, _gb, bg=n_g
                    )

            rows32_buf[grp_idx * 128 : (grp_idx + 1) * 128, :] = jnp.swapaxes(feat_buf[...], 0, 1)
            grp_idx += 1

    # 4. Assemble 40-row game slots [0 : n_g * 40, ...] (row 39 = 0 pad).
    tail_lo = tail_bf_buf[0:32, :]
    tail_hi = tail_bf_buf[32:64, :]
    z1_128 = jnp.zeros((1, 128), dtype=jnp.bfloat16)
    k_mask = (jnp.arange(128, dtype=jnp.int32)[None, :] < k_pub) if k_pub < 128 else None
    z1_priv = jnp.zeros((1, k_priv), dtype=jnp.bfloat16) if has_priv else None
    z1_ext = jnp.zeros((1, k_ext), dtype=jnp.bfloat16) if has_ext else None

    for gi in range(n_g):
        r0_31 = rows32_buf[gi * 32 : (gi + 1) * 32, :]
        r32 = tail_lo[gi : gi + 1, :]
        r33 = tail_hi[gi : gi + 1, :]
        meta_g = meta_stage[slot, gi, :, :]
        if k_mask is not None:
            meta_g = jnp.where(k_mask, meta_g, jnp.bfloat16(0.0))
        tok_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
            [r0_31, r32, r33, meta_g, z1_128], axis=0
        )
        if has_priv:
            assert z1_priv is not None
            priv_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
                [priv_stage[slot, gi, :, :], z1_priv], axis=0
            )
        if has_ext:
            assert z1_ext is not None
            ext_24_buf[gi * _SEQ_PAD : (gi + 1) * _SEQ_PAD, :] = jnp.concatenate(
                [ext_stage[slot, gi, :, :], z1_ext], axis=0
            )


def _sum40_to_8(v40: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU sum `(40, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v40[0:8] + v40[8:16]) + (v40[16:24] + v40[24:32])) + v40[32:40]


def _rmsnorm_fwd_n_games(
    pre_24_buf: Any,
    aux_24_buf: Any | None,
    pos_40_r: Any,
    gam_r: Any,
    *,
    n_g: int,
    W: int,
    eps: float,
    add_aux: bool,
) -> None:
    """Fuse `(pre [+ eg_proj] + pos_40)` + RMSNorm per 40-row game slot, overwriting `pre_24_buf`."""
    inv_w = 1.0 / float(W)
    v_mask = jnp.arange(_SEQ_PAD, dtype=jnp.int32)[:, None] < SEQ_LEN

    def _one_game(gi, _):
        r0 = gi * _SEQ_PAD
        s_r = pl.ds(r0, _SEQ_PAD)
        sq_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            s_f = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32) + pos_40_r[
                :, c0 : c0 + 128
            ].astype(jnp.float32)
            if add_aux:
                assert aux_24_buf is not None
                s_f = s_f + aux_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            s_bf = s_f.astype(jnp.bfloat16)
            pre_24_buf[s_r, c0 : c0 + 128] = s_bf
            sf_q = s_bf.astype(jnp.float32)
            sq_acc = sq_acc + sf_q * sf_q
        rstd = jnp.where(
            v_mask,
            lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps),
            jnp.float32(0.0),
        )
        for c0 in range(0, W, 128):
            sf_q = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            out_f = jnp.where(v_mask, sf_q * rstd * gh, jnp.float32(0.0))
            pre_24_buf[s_r, c0 : c0 + 128] = out_f.astype(jnp.bfloat16)

    lax.fori_loop(0, n_g, _one_game, None)


def _pack_r0_24_to_sb_stage(
    pre_24_buf: Any,
    carry_r0: Any,
    r0_stage: Any,
    slot: Any,
    phase: Any,
    *,
    W: int,
) -> None:
    """Pack 24 games in `pre_24_buf [960, W]` + `carry_r0 [2, 40, W]` into `r0_stage[slot, 0:8]`."""
    z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            for sb in range(8):
                g0 = sb * 3
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, c_1, g_0, z11], axis=0)
            for sb in range(1, 8):
                g0 = sb * 3 - 2
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[22 * _SEQ_PAD : 23 * _SEQ_PAD, c0 : c0 + 128]
            carry_r0[1, :, c0 : c0 + 128] = pre_24_buf[23 * _SEQ_PAD : 24 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            g_1 = pre_24_buf[_SEQ_PAD : 2 * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, g_0, g_1, z11], axis=0)
            for sb in range(1, 8):
                g0 = sb * 3 - 1
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[23 * _SEQ_PAD : 24 * _SEQ_PAD, c0 : c0 + 128]


def _pack_r0_8_tail_to_sb_stage(
    pre_24_buf: Any,
    carry_r0: Any,
    r0_stage: Any,
    slot: int,
    phase: Any,
    *,
    W: int,
) -> None:
    """Pack tail 8 games (`504..511`) + `carry_r0` into `r0_stage[slot, 0:2]` (`p=0`) or `0:3` (`p>0`)."""
    z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            for sb in range(2):
                g0 = sb * 3
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[6 * _SEQ_PAD : 7 * _SEQ_PAD, c0 : c0 + 128]
            carry_r0[1, :, c0 : c0 + 128] = pre_24_buf[7 * _SEQ_PAD : 8 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, c_1, g_0, z11], axis=0)
            for sb in (1, 2):
                g0 = sb * 3 - 2
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)
            carry_r0[0, :, c0 : c0 + 128] = pre_24_buf[7 * _SEQ_PAD : 8 * _SEQ_PAD, c0 : c0 + 128]

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
            g_0 = pre_24_buf[0:_SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            g_1 = pre_24_buf[_SEQ_PAD : 2 * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
            r0_stage[slot, 0, :, c0 : c0 + 128] = jnp.concatenate([c_0, g_0, g_1, z11], axis=0)
            for sb in (1, 2):
                g0 = sb * 3 - 1
                a = pre_24_buf[g0 * _SEQ_PAD : (g0 + 1) * _SEQ_PAD, c0 : c0 + 128][0:SEQ_LEN, :]
                b = pre_24_buf[(g0 + 1) * _SEQ_PAD : (g0 + 2) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                c = pre_24_buf[(g0 + 2) * _SEQ_PAD : (g0 + 3) * _SEQ_PAD, c0 : c0 + 128][
                    0:SEQ_LEN, :
                ]
                r0_stage[slot, sb, :, c0 : c0 + 128] = jnp.concatenate([a, b, c, z11], axis=0)


def _unpack_dr0_sb_to_24(
    dr0_stage: Any,
    slot: Any,
    dst_24_buf: Any,
    phase: Any,
    *,
    n_g: int,
    W: int,
) -> None:
    """Unpack `dr0_stage[slot]` into `dst_24_buf [0 : n_g*40, W]` with zeroed row 39."""
    assert n_g in (24, 8), f"n_g must be 24 or 8, got {n_g}"
    z1 = jnp.zeros((1, 128), dtype=jnp.bfloat16)

    def _put(g_idx: int, v39: jax.Array, c0: int) -> None:
        dst_24_buf[g_idx * _SEQ_PAD : (g_idx + 1) * _SEQ_PAD, c0 : c0 + 128] = jnp.concatenate(
            [v39, z1], axis=0
        )

    @pl.when(phase == 0)
    def _p0():
        for c0 in range(0, W, 128):
            if n_g == 24:
                for sb in range(8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 2, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            else:
                for sb in range(2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 2, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s2 = dr0_stage[slot, 2, :, c0 : c0 + 128]
                _put(6, s2[0:SEQ_LEN, :], c0)
                _put(7, s2[SEQ_LEN : 2 * SEQ_LEN, :], c0)

    @pl.when(phase == 1)
    def _p1():
        for c0 in range(0, W, 128):
            s0 = dr0_stage[slot, 0, :, c0 : c0 + 128]
            _put(0, s0[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            if n_g == 24:
                for sb in range(1, 8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 2, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb - 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s8 = dr0_stage[slot, 8, :, c0 : c0 + 128]
                _put(22, s8[0:SEQ_LEN, :], c0)
                _put(23, s8[SEQ_LEN : 2 * SEQ_LEN, :], c0)
            else:
                for sb in (1, 2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 2, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb - 1, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s3 = dr0_stage[slot, 3, :, c0 : c0 + 128]
                _put(7, s3[0:SEQ_LEN, :], c0)

    @pl.when(phase == 2)
    def _p2():
        for c0 in range(0, W, 128):
            s0 = dr0_stage[slot, 0, :, c0 : c0 + 128]
            _put(0, s0[SEQ_LEN : 2 * SEQ_LEN, :], c0)
            _put(1, s0[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
            if n_g == 24:
                for sb in range(1, 8):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 1, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)
                s8 = dr0_stage[slot, 8, :, c0 : c0 + 128]
                _put(23, s8[0:SEQ_LEN, :], c0)
            else:
                for sb in (1, 2):
                    s = dr0_stage[slot, sb, :, c0 : c0 + 128]
                    _put(3 * sb - 1, s[0:SEQ_LEN, :], c0)
                    _put(3 * sb, s[SEQ_LEN : 2 * SEQ_LEN, :], c0)
                    _put(3 * sb + 1, s[2 * SEQ_LEN : 3 * SEQ_LEN, :], c0)


def _rmsnorm_bwd_n_games(
    pre_24_buf: Any,
    dr0_24_buf: Any,
    gam_r: Any,
    dgam_8_acc: Any,
    dpos_40_acc: Any,
    *,
    g_start: Any = 0,
    n_g: int,
    W: int,
    eps: float,
) -> None:
    """In-place RMSNorm backward for games `g_start..g_start+n_g-1`, writing `d_pre` into `pre_24_buf`."""
    inv_w = 1.0 / float(W)
    v_mask = jnp.arange(_SEQ_PAD, dtype=jnp.int32)[:, None] < SEQ_LEN

    def _one_game(gi, _):
        r0 = (g_start + gi) * _SEQ_PAD
        s_r = pl.ds(r0, _SEQ_PAD)
        sq_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            sq_acc = sq_acc + sf * sf
        rstd = lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps)

        dot_acc = jnp.zeros((_SEQ_PAD, 128), dtype=jnp.float32)
        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            xu = sf * rstd
            dy = jnp.where(
                v_mask,
                dr0_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32),
                jnp.float32(0.0),
            )
            p = dy * xu
            dgam_8_acc[:, c0 : c0 + 128] = dgam_8_acc[:, c0 : c0 + 128] + _sum40_to_8(p)
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            dot_acc = dot_acc + p * gh
        dot = jnp.sum(dot_acc, axis=-1, keepdims=True) * inv_w

        for c0 in range(0, W, 128):
            sf = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32)
            xu = sf * rstd
            dy = jnp.where(
                v_mask,
                dr0_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32),
                jnp.float32(0.0),
            )
            gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
            d_pre = jnp.where(v_mask, (dy * gh - xu * dot) * rstd, jnp.float32(0.0))
            dpos_40_acc[:, c0 : c0 + 128] = dpos_40_acc[:, c0 : c0 + 128] + d_pre
            pre_24_buf[s_r, c0 : c0 + 128] = d_pre.astype(jnp.bfloat16)

    lax.fori_loop(0, n_g, _one_game, None)
