from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _G_SUB, _SHARED_PAD, _chi_geom_p1_u32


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
