from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _G_SUB_SB, _chi_geom_p1_u32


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
