from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _SHARED_PAD,
    _make_sg_block_masks_8,
    _pack_desc_4words_from_u32,
    _pack_desc_4words_u32,
)

_K_HALF: int = 16
_G_SUB_SB: int = 6  # 2 SBs = 6 games
_R_DESC_HALF: int = 8  # 6*128=768 (n_sub=8) or 3*128=384 (n_sub=4) padded to 8*128


def _sum8(v64: jax.Array) -> jax.Array:
    """Balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` (zero 3D reshapes)."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def choose_n_sub_actor1ch_sol(n_sb: int) -> int | None:
    """Return `8` (`n_cand_half=768`) or `4` (`n_cand_half=384`), else `None` for fallback."""
    if n_sb >= 16 and (n_sb % 16 == 0):
        return 8
    if n_sb >= 8 and (n_sb % 8 == 0):
        return 4
    return None


def _pack_shared_35_to_6x8(shared_40: jax.Array) -> jax.Array:
    """Pack `shared_40[0:35, W]` into `[6, 8, W]` bf16 aligned to dead rows of `t0 [256, W]`.

    Exact mapping into the 37 dead rows of `t0 = [tpe_left (0..127); tpe_right (128..255)]`:
      - blk 0 -> `tpe_left [112:120]` rows `5..7` : `shared[0..2]`
      - blk 1 -> `tpe_left [120:128]` rows `0..7` : `shared[3..10]`
      - blk 2 -> `tpe_right[ 32: 40]` rows `2..6` : `shared[11..15]`
      - blk 3 -> `tpe_right[ 72: 80]` rows `1..5` : `shared[16..20]`
      - blk 4 -> `tpe_right[112:120]` rows `0..7` : `shared[21..28]`
      - blk 5 -> `tpe_right[120:128]` rows `0..5` : `shared[29..34]`
    """
    sh = shared_40.astype(jnp.bfloat16)
    W = sh.shape[1]
    z = jnp.zeros((1, W), dtype=jnp.bfloat16)
    b0 = jnp.concatenate([z, z, z, z, z, sh[0:3]], axis=0)
    b1 = sh[3:11]
    b2 = jnp.concatenate([z, z, sh[11:16], z], axis=0)
    b3 = jnp.concatenate([z, sh[16:21], z, z], axis=0)
    b4 = sh[21:29]
    b5 = jnp.concatenate([sh[29:35], z, z], axis=0)
    return jnp.stack([b0, b1, b2, b3, b4, b5], axis=0)


def _unpack_dsh_6x8_to_40(dsh_6x8: jax.Array) -> jax.Array:
    """Inverse of `_pack_shared_35_to_6x8`: `[6, 8, W]` f32 -> `[40, W]` f32."""
    W = dsh_6x8.shape[2]
    z5 = jnp.zeros((_SHARED_PAD - 35, W), dtype=jnp.float32)
    return jnp.concatenate(
        [
            dsh_6x8[0, 5:8, :],
            dsh_6x8[1, 0:8, :],
            dsh_6x8[2, 2:7, :],
            dsh_6x8[3, 1:6, :],
            dsh_6x8[4, 0:8, :],
            dsh_6x8[5, 0:6, :],
            z5,
        ],
        axis=0,
    )


def _pack_desc_split16_sb(
    desc_in: jax.Array,
    valid_bk: jax.Array,
    n_tiles: int,
    *,
    n_sub: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack descriptors into `(desc_lo, desc_hi)` `[n_tiles, 4, 8, 128]` u32 + SMEM `tile_has_hi`."""
    if desc_in.dtype == jnp.uint32 and desc_in.ndim == 3 and desc_in.shape[-1] == 4:
        orig_b = desc_in.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_from_u32(desc_in, valid_bk)
    else:
        orig_b = desc_in.shape[0]
        w0, w1, w2, w3 = _pack_desc_4words_u32(desc_in, valid_bk)
    bg = n_sub * _G_SUB_SB
    b_pad = n_tiles * bg
    n_cand_half = bg * _K_HALF
    w_all = jnp.stack([w0, w1, w2, w3], axis=0)  # [4, orig_b, 32]
    if b_pad > orig_b:
        w_all = jnp.pad(w_all, ((0, 0), (0, b_pad - orig_b), (0, 0)), constant_values=jnp.uint32(0))
        v_pad = jnp.pad(valid_bk, ((0, b_pad - orig_b), (0, 0)), constant_values=False)
    else:
        v_pad = valid_bk
    w_split = w_all.reshape(4, n_tiles, bg, 2, _K_HALF)
    pad_c = _R_DESC_HALF * 128 - n_cand_half

    def _fmt_half(h_idx: int) -> jax.Array:
        h = w_split[:, :, :, h_idx, :].reshape(4, n_tiles, n_cand_half)
        if pad_c > 0:
            h = jnp.pad(h, ((0, 0), (0, 0), (0, pad_c)), constant_values=jnp.uint32(0))
        return jnp.swapaxes(h, 0, 1).reshape(n_tiles, 4, _R_DESC_HALF, 128)

    v_hi = v_pad.reshape(n_tiles, bg, 2, _K_HALF)[:, :, 1, :]
    tile_has_hi = jnp.any(v_hi, axis=(1, 2)).astype(jnp.int32)
    return _fmt_half(0), _fmt_half(1), tile_has_hi


def _unpack_out_split16_sb(
    out_lo_8: jax.Array,  # [n_tiles, 8, n_cand_half] f32
    out_hi_8: jax.Array,  # [n_tiles, 8, n_cand_half] f32
    orig_b: int,
    *,
    n_sub: int,
) -> jax.Array:
    """Reduce 8-sublane partial sums and interleave `(lo, hi)` -> `[orig_b, 32]` f32."""
    bg = n_sub * _G_SUB_SB
    n_tiles = out_lo_8.shape[0]
    lo = jnp.sum(out_lo_8, axis=1).reshape(n_tiles * bg, _K_HALF)[:orig_b, :]
    hi = jnp.sum(out_hi_8, axis=1).reshape(n_tiles * bg, _K_HALF)[:orig_b, :]
    return jnp.concatenate([lo, hi], axis=1)


def _pack_dy_split16_sb(
    d_raw_out: jax.Array,  # [orig_b, 32] f32
    valid_bk: jax.Array,  # [orig_b, 32] bool
    n_tiles: int,
    *,
    n_sub: int,
) -> tuple[jax.Array, jax.Array]:
    """Mask & split `d_raw_out` into `(dy_lo_8, dy_hi_8)` `[n_tiles, 8, n_cand_half]` f32."""
    orig_b = d_raw_out.shape[0]
    bg = n_sub * _G_SUB_SB
    b_pad = n_tiles * bg
    n_cand_half = bg * _K_HALF
    dy = jnp.where(valid_bk, d_raw_out.astype(jnp.float32), jnp.float32(0.0))
    if b_pad > orig_b:
        dy = jnp.pad(dy, ((0, b_pad - orig_b), (0, 0)), constant_values=jnp.float32(0.0))
    dy_s = dy.reshape(n_tiles, bg, 2, _K_HALF)
    dy_lo = jnp.broadcast_to(
        dy_s[:, :, 0, :].reshape(n_tiles, 1, n_cand_half), (n_tiles, 8, n_cand_half)
    )
    dy_hi = jnp.broadcast_to(
        dy_s[:, :, 1, :].reshape(n_tiles, 1, n_cand_half), (n_tiles, 8, n_cand_half)
    )
    return dy_lo, dy_hi


def _decode_half_compact_sb(desc_ref, meta_buf, *, n_cand_half: int) -> None:
    """Decode `n_cand_half` (`K=16` half) descriptors into 2 compact u32 words (`g_tile = c_idx >> 4`)."""
    u32 = jnp.uint32
    row_idx = lax.broadcasted_iota(jnp.int32, (_R_DESC_HALF, 128), 0)
    col_idx = lax.broadcasted_iota(jnp.int32, (_R_DESC_HALF, 128), 1)
    c_idx = (row_idx << 7) + col_idx
    g_tile = c_idx >> 4
    g_sb = g_tile - ((g_tile * 171) >> 9) * 3
    g_base_sb = g_sb * 39

    w0 = desc_ref[0, :, :]
    w1 = desc_ref[1, :, :]
    w2 = desc_ref[2, :, :]
    w3 = desc_ref[3, :, :]

    valid = ((w0 & u32(0xFF)) != u32(0)) & (c_idx < n_cand_half)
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
    meta_buf[1, :, :] = (
        pri_p1
        | (ed0_p1 << u32(7))
        | (ed1_p1 << u32(14))
        | (src_p1 << u32(21))
        | (valid.astype(u32) << u32(28))
    )


def _expand_half_with_shared35_into_mboth(
    meta_buf,  # VMEM [2, 8, 128] u32
    tr_buf,  # VMEM [2, 128, 128] u32
    mboth_buf,  # VMEM [n_cand_half, 256] bf16
    *,
    n_cand_half: int,
) -> None:
    """Expand `n_cand_half` cands -> `mboth_buf [n_cand_half, 256]` bf16 with `shared_35` folded in."""
    u32 = jnp.uint32
    cols = lax.broadcasted_iota(jnp.int32, (64, 128), 1)
    cols_p1 = cols + 1
    row64 = lax.broadcasted_iota(jnp.int32, (64, 128), 0)

    # Left half (cols 0..127): 0..116 = pri/src/glob, 117..119 = sh[0..2] flags, 120..127 = kind 1..8
    l_fshift = jnp.where((cols >= 117) & (cols <= 119), cols - 117, 31).astype(u32)
    l_kind_t = jnp.where((cols >= 120) & (cols <= 127), cols - 119, -1)

    # Right half (cols 0..127 -> t0[128..255]):
    # 34..38 = kind 9..13, 73..77 = flags 3..7, 112..120 = flags 8..16,
    # 121=cnt30(23,7), 122=cnt31(26,3), 123=cnt32(17,1), 124=cnt33(18,1), 125=red(28,7).
    r_kind_t = jnp.where((cols >= 34) & (cols <= 38), cols - 25, -1)
    r_fshift = jnp.where(
        (cols >= 73) & (cols <= 77),
        cols - 70,
        jnp.where(
            (cols >= 112) & (cols <= 120),
            cols - 104,
            jnp.where(cols == 123, 17, jnp.where(cols == 124, 18, 31)),
        ),
    ).astype(u32)
    r_cshift = jnp.where(
        cols == 121, 23, jnp.where(cols == 122, 26, jnp.where(cols == 125, 28, 31))
    ).astype(u32)
    r_cmask = jnp.where((cols == 121) | (cols == 125), 7, jnp.where(cols == 122, 3, 0)).astype(u32)

    m_sh_8 = meta_buf[0, 0:8, :]
    m_idx_8 = meta_buf[1, 0:8, :]
    n_c64 = n_cand_half // 64
    for c64 in range(n_c64):
        r_meta = c64 >> 1
        tr_off = (c64 & 1) * 64
        if (c64 & 1) == 0:
            tr_buf[0, :, :] = jnp.swapaxes(
                jnp.broadcast_to(m_sh_8[r_meta : r_meta + 1, :], (128, 128)), 0, 1
            )
            tr_buf[1, :, :] = jnp.swapaxes(
                jnp.broadcast_to(m_idx_8[r_meta : r_meta + 1, :], (128, 128)), 0, 1
            )
        sh_64 = tr_buf[0, tr_off : tr_off + 64, :]
        idx_64 = tr_buf[1, tr_off : tr_off + 64, :]
        kind_p1 = ((sh_64 >> u32(19)) & u32(0xF)).astype(jnp.int32)

        pri_p1 = (idx_64 & u32(0x7F)).astype(jnp.int32)
        src_p1 = ((idx_64 >> u32(21)) & u32(0x7F)).astype(jnp.int32)
        is_val = ((idx_64 >> u32(28)) & u32(1)) != u32(0)
        g_tile_64 = (c64 * 64 + row64) >> 4
        g_sb_64 = g_tile_64 - ((g_tile_64 * 171) >> 9) * 3
        glob_p1 = jnp.where(is_val, (g_sb_64 + 1) * 39, -1)

        m_left_tok = ((cols_p1 == pri_p1) | (cols_p1 == src_p1) | (cols_p1 == glob_p1)).astype(
            jnp.int32
        )
        m_left_sh = ((sh_64 >> l_fshift) & u32(1)).astype(jnp.int32) + (kind_p1 == l_kind_t).astype(
            jnp.int32
        )
        m_left = (m_left_tok + m_left_sh).astype(jnp.bfloat16)

        ed0_p1 = ((idx_64 >> u32(7)) & u32(0x7F)).astype(jnp.int32)
        ed1_p1 = ((idx_64 >> u32(14)) & u32(0x7F)).astype(jnp.int32)
        m_right_tok = ((cols_p1 == ed0_p1) | (cols_p1 == ed1_p1)).astype(jnp.int32)
        m_right_sh = (
            ((sh_64 >> r_fshift) & u32(1)).astype(jnp.int32)
            + ((sh_64 >> r_cshift) & r_cmask).astype(jnp.int32)
            + (kind_p1 == r_kind_t).astype(jnp.int32)
        )
        m_right = (m_right_tok + m_right_sh).astype(jnp.bfloat16)

        r_dst = c64 * 64
        mboth_buf[r_dst : r_dst + 64, 0:128] = m_left
        mboth_buf[r_dst : r_dst + 64, 128:256] = m_right


def _build_tpe_with_sg_and_sh35(
    enc_ref,
    wtpe_ref,
    wsg_ref,
    sh_blk_ref,
    tpe_buf,
    sg_raw_buf,
    sg_tmp_buf,
    *,
    sb_tile: int,
    W: int,
) -> None:
    """Compute `[tpe_left | tpe_right]` with seat/glob projections AND `shared_35` folded in."""
    dot_kw = {"preferred_element_type": jnp.float32}
    n_tok = sb_tile * 128
    n_sg = sb_tile * 24
    tpe_buf[...] = lax.dot_general(
        enc_ref[...].reshape(n_tok, W), wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)
    for b in range(sb_tile):
        o = b * 24
        sg_raw_buf[o : o + 8, :] = enc_ref[b, 32:40, :]
        sg_raw_buf[o + 8 : o + 16, :] = enc_ref[b, 72:80, :]
        sg_raw_buf[o + 16 : o + 24, :] = enc_ref[b, 112:120, :]
    sg_proj = lax.dot_general(
        sg_raw_buf[...], wsg_ref[...], (((1,), (1,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)
    sg_tmp_buf[0:n_sg, :] = sg_proj[:, 0:W]
    sg_tmp_buf[n_sg : 2 * n_sg, :] = sg_proj[:, W : 2 * W]

    m_seat_8, m_glob_8, _ = _make_sg_block_masks_8()
    r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    m_sh0 = r8 >= 5
    m_sh2 = (r8 >= 2) & (r8 <= 6)
    m_sh3 = (r8 >= 1) & (r8 <= 5)

    for b in range(sb_tile):
        r_sb = b * 128
        o = b * 24
        for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
            ms = m_seat_8[blk]
            mg = m_glob_8[blk]
            for c in range(0, W, 128):
                cur = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                sp_v = sg_tmp_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                gp_v = sg_tmp_buf[n_sg + o + blk * 8 : n_sg + o + blk * 8 + 8, c : c + 128]
                v_l = jnp.where(ms, sp_v, jnp.where(mg, gp_v, cur))
                if blk == 2:
                    v_l = jnp.where(m_sh0, sh_blk_ref[0, :, c : c + 128], v_l)
                tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = v_l
        for c in range(0, W, 128):
            tpe_buf[r_sb + 120 : r_sb + 128, c : c + 128] = sh_blk_ref[1, :, c : c + 128]
            tpe_buf[r_sb + 32 : r_sb + 40, W + c : W + c + 128] = jnp.where(
                m_sh2,
                sh_blk_ref[2, :, c : c + 128],
                tpe_buf[r_sb + 32 : r_sb + 40, W + c : W + c + 128],
            )
            tpe_buf[r_sb + 72 : r_sb + 80, W + c : W + c + 128] = jnp.where(
                m_sh3,
                sh_blk_ref[3, :, c : c + 128],
                tpe_buf[r_sb + 72 : r_sb + 80, W + c : W + c + 128],
            )
            tpe_buf[r_sb + 112 : r_sb + 120, W + c : W + c + 128] = sh_blk_ref[4, :, c : c + 128]
            tpe_buf[r_sb + 120 : r_sb + 128, W + c : W + c + 128] = sh_blk_ref[5, :, c : c + 128]
