"""Weight/relation packing helpers for Epsilon VMEM kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    _LOG2E,
    _OWN_S3_LUT_NP,
    _TILE_S1_LUT_NP,
    _TILE_S2_LUT_NP,
    EPS_ATTN_DIM,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    _pack_8_rows,
    _phase_jnp,
    _select4,
    _vperm_axis1,
)


def _pack_rel_bias_tables(rel_table: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute pinned VMEM `m40_all [320, 128]`, `t56_tbl [8, 128]`, and SMEM `rt_smem [8, 128]`.

    Subtracts `t1[0] + t2[0]` into `base` so tile index `a0 == 0` has identically zero rows/cols,
    reducing tile+owner bilinear rank to `34 + 5 = 39 <= 40` rows and total `K_aug`/`Q_aug` to
    exact `64` rows (`4 x 64 = 256` single systolic tile for 2 games x 2 heads).
    """
    rt = rel_table.astype(jnp.float32)  # [112, 8]
    t0 = rt[0:16, :]
    t1 = rt[16:32, :]
    t2 = rt[32:48, :]
    t3 = rt[48:64, :]
    t4 = rt[64:80, :]
    t5 = rt[80:96, :]
    t6 = rt[96:112, :]

    s1_idx = jnp.asarray(_TILE_S1_LUT_NP, dtype=jnp.int32)  # [35, 35]
    s2_idx = jnp.asarray(_TILE_S2_LUT_NP, dtype=jnp.int32)  # [35, 35]
    s3_idx = jnp.asarray(_OWN_S3_LUT_NP, dtype=jnp.int32)  # [5, 5]

    base_tile = t1[0:1, :] + t2[0:1, :]  # [1, 8]
    m_tile_34 = jnp.transpose(
        t1[s1_idx[1:, 1:]] + t2[s2_idx[1:, 1:]] - base_tile[None, :, :],
        (2, 1, 0),
    )  # [8, 34, 34]
    m_own = jnp.transpose(t3[s3_idx], (2, 1, 0))  # [8, 5, 5]

    m_40 = jnp.zeros((EPS_HEADS, 40, 128), dtype=jnp.float32)
    m_40 = m_40.at[:, 0:34, 0:34].set(m_tile_34)
    m_40 = m_40.at[:, 34:39, 34:39].set(m_own)
    m40_all = m_40.reshape(EPS_HEADS * 40, 128)

    base = base_tile + t4[0:1, :] + t5[0:1, :] + t6[0:1, :]
    dt4 = t4 - t4[0:1, :]
    dt5 = t5 - t5[0:1, :]
    dt6 = t6 - t6[0:1, :]
    d4_extra = dt4[5:9, :] - dt4[1:5, :]

    # t56_tbl [8, 128]:
    #   16*s6 + s5 (s6 in 0..2, s5 in 0..9 -> cols 0..41): dt5_eff[s5] + dt6_eff[s6]
    #   64: 0.0, 65..68: d4_extra[0..3]
    z18 = jnp.zeros((1, EPS_HEADS), dtype=jnp.float32)
    dt5_eff = jnp.concatenate([z18, dt5[1:10, :]], axis=0)  # [10, 8]
    dt6_eff = jnp.concatenate([z18, dt6[1:3, :]], axis=0)  # [3, 8]
    t56_tbl = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
    for s6_i in range(3):
        t56_tbl = t56_tbl.at[:, 16 * s6_i : 16 * s6_i + 10].set(
            (dt5_eff + dt6_eff[s6_i : s6_i + 1, :]).T
        )
    t56_tbl = t56_tbl.at[:, 65:69].set(d4_extra.T)

    rt_smem = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
    rt_smem = rt_smem.at[:, 0:16].set((t0 + base).T)
    rt_smem = rt_smem.at[:, 16:32].set(dt4.T)
    rt_smem = rt_smem.at[:, 32:48].set(dt5.T)
    rt_smem = rt_smem.at[:, 48:64].set(dt6.T)
    rt_smem = rt_smem.at[:, 64:68].set(d4_extra.T)
    return m40_all, t56_tbl, rt_smem


def _pack_attr_16(
    rel_attr: jax.Array,
    k_valid: jax.Array,
    s128: int,
) -> jax.Array:
    """Pack `rel_attr [B, S, 9]` + `k_valid [B, S]` into `(8k, 128m)` `[B, 16, S128]` int32."""
    bsz, s_len, _ = rel_attr.shape
    a = jnp.asarray(rel_attr, dtype=jnp.int32)
    a0 = jnp.clip(a[:, :, 0], 0, 34)
    a1 = jnp.clip(a[:, :, 1], 0, 4)
    a2 = a[:, :, 2]
    a3 = a[:, :, 3]
    a4 = a[:, :, 4]
    a5 = a[:, :, 5]
    a6 = jnp.clip(a[:, :, 6], 0, 3)
    a7 = jnp.clip(a[:, :, 7], 0, 3)
    a8 = jnp.clip(a[:, :, 8], 0, 3)
    kv = k_valid.astype(jnp.int32)

    e_plus_1 = jnp.broadcast_to(a[:, 0:1, 2], (bsz, s_len))
    if s_len >= 5:
        rk1 = jnp.broadcast_to(a[:, 1:2, 3], (bsz, s_len))
        rk2 = jnp.broadcast_to(a[:, 2:3, 3], (bsz, s_len))
        rk3 = jnp.broadcast_to(a[:, 3:4, 3], (bsz, s_len))
        rk4 = jnp.broadcast_to(a[:, 4:5, 3], (bsz, s_len))
        ok_pk = jnp.broadcast_to(
            a1[:, 1:2]
            | (a1[:, 2:3] << jnp.int32(4))
            | (a1[:, 3:4] << jnp.int32(8))
            | (a1[:, 4:5] << jnp.int32(12)),
            (bsz, s_len),
        )
    else:
        z0 = jnp.zeros((bsz, s_len), dtype=jnp.int32)
        rk1 = z0
        rk2 = z0
        rk3 = z0
        rk4 = z0
        ok_pk = z0

    packed = jnp.stack(
        [a0, a1, a2, a3, a4, a5, kv, e_plus_1, a6, a7, a8, rk1, rk2, rk3, rk4, ok_pk],
        axis=1,
    )  # [B, 16, S]
    if s128 > s_len:
        packed = jnp.pad(packed, ((0, 0), (0, 0), (0, s128 - s_len)), constant_values=jnp.int32(0))
    return packed


def _pack_qkv_heads(x: jax.Array, seq_pad: int, scale: float = 1.0) -> jax.Array:
    """Reshape `[B, L, 128]` -> `(8k, 128m)`-aligned `[B, 8, 16, seq_pad]` f32."""
    bsz, length, _ = x.shape
    xh = x.astype(jnp.float32)
    if scale != 1.0:
        xh = xh * jnp.float32(scale)
    xh = jnp.transpose(xh.reshape(bsz, length, EPS_HEADS, EPS_HEAD_DIM), (0, 2, 3, 1))
    if seq_pad > length:
        xh = jnp.pad(xh, ((0, 0), (0, 0), (0, 0), (0, seq_pad - length)))
    return xh


def _unpack_out_heads(out_h: jax.Array, q_len: int) -> jax.Array:
    """Inverse of `_pack_qkv_heads`: `[B, 8, 16, Q_pad]` -> `[B, Q, 128]` f32."""
    bsz = out_h.shape[0]
    return jnp.transpose(out_h[:, :, :, :q_len], (0, 3, 1, 2)).reshape(bsz, q_len, EPS_ATTN_DIM)


def _broadcast_col_from_row(row_1x128: jax.Array) -> jax.Array:
    """Broadcast `(1, 128)` token vector into `(128, 128)` columns via 4-cycle XLU transpose."""
    return jnp.swapaxes(jnp.broadcast_to(row_1x128, (128, 128)), 0, 1)


def _tok_type_from_pos(pos: jax.Array, lim: int) -> jax.Array:
    """Map local token positions to type `{0, 1, 2, 3}` (or `-1` for `pos >= lim`)."""
    t = jnp.where(
        pos == 0,
        jnp.int32(0),
        jnp.where(pos < 5, jnp.int32(1), jnp.where(pos < EPS_FIXED, jnp.int32(2), jnp.int32(3))),
    )
    return jnp.where(pos < jnp.int32(lim), t, jnp.int32(-1))


def _build_u40_chunk(a0_1x128: jax.Array, a1_1x128: jax.Array) -> jax.Array:
    """Build exact `[40, 128]` 0/1 indicator (`0..33` tile `a0-1`, `34..38` owner `a1+34`, `39`=0)."""
    r40 = lax.broadcasted_iota(jnp.int32, (40, 128), 0)
    target = jnp.where(
        r40 >= jnp.int32(34),
        jnp.broadcast_to(a1_1x128, (40, 128)) + jnp.int32(34),
        jnp.broadcast_to(a0_1x128, (40, 128)) - jnp.int32(1),
    )
    return (target == r40).astype(jnp.float32)


def _build_q_extra8(ab0_q: jax.Array, local_q_pos_1x128: jax.Array, q_len: int) -> jax.Array:
    """Build game-shared `[8, 128]` rows `56..63` of `Q_aug` (`s6b_0..2`, `0`, `tq == 0..3`)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    tq = _tok_type_from_pos(local_q_pos_1x128, q_len)
    oq = ab0_q[1:2, :]
    is_tq1 = tq == 1
    return _pack_8_rows(
        (is_tq1 & (oq == 2)).astype(jnp.float32),
        (is_tq1 & (oq == 3)).astype(jnp.float32),
        (is_tq1 & (oq == 4)).astype(jnp.float32),
        z1,
        (tq == 0).astype(jnp.float32),
        is_tq1.astype(jnp.float32),
        (tq == 2).astype(jnp.float32),
        (tq == 3).astype(jnp.float32),
    )


def _build_k_extra8(
    ab1_k: jax.Array,
    ph_k: jax.Array,
    age_bin: jax.Array,
    c0: int,
    s_len: int,
    has_events: bool,
    rt_ref: Any,
    h: int,
) -> jax.Array:
    """Build head-specific `[8, 128]` rows `56..63` of `K_aug` (`k_s6b_0..2`, `0`, `k_s0_0..3`)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    pos_k = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
    tk = _tok_type_from_pos(pos_k, s_len)
    is_tk2 = tk == 2
    is_tk3 = tk == 3

    dt6_3 = rt_ref[h, 51]
    dt6_4 = rt_ref[h, 52]
    dt6_5 = rt_ref[h, 53]
    dt6_6 = rt_ref[h, 54]
    k_s6b_0 = jnp.where(is_tk2, _select4(ab1_k[0:1, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)
    k_s6b_1 = jnp.where(is_tk2, _select4(ab1_k[1:2, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)
    k_s6b_2 = jnp.where(is_tk2, _select4(ab1_k[2:3, :], dt6_3, dt6_4, dt6_5, dt6_6), z1)

    if has_events:
        d4_no = jnp.where(
            is_tk3,
            _select4(ph_k, rt_ref[h, 17], rt_ref[h, 18], rt_ref[h, 19], rt_ref[h, 20]),
            z1,
        )
        d5_age = jnp.where(
            is_tk3,
            _select4(age_bin, rt_ref[h, 42], rt_ref[h, 43], rt_ref[h, 44], rt_ref[h, 45]),
            z1,
        )
    else:
        d4_no = z1
        d5_age = z1

    tk_safe = jnp.maximum(tk, jnp.int32(0))
    k_s0_0 = (
        _select4(tk_safe, rt_ref[h, 0], rt_ref[h, 1], rt_ref[h, 2], rt_ref[h, 3]) + d4_no + d5_age
    )
    k_s0_1 = (
        _select4(tk_safe, rt_ref[h, 4], rt_ref[h, 5], rt_ref[h, 6], rt_ref[h, 7]) + d4_no + d5_age
    )
    k_s0_2 = (
        _select4(tk_safe, rt_ref[h, 8], rt_ref[h, 9], rt_ref[h, 10], rt_ref[h, 11]) + d4_no + d5_age
    )
    k_s0_3 = _select4(tk_safe, rt_ref[h, 12], rt_ref[h, 13], rt_ref[h, 14], rt_ref[h, 15]) + d4_no
    return _pack_8_rows(k_s6b_0, k_s6b_1, k_s6b_2, z1, k_s0_0, k_s0_1, k_s0_2, k_s0_3)


def _build_seat_bias_8(
    ab0_q: jax.Array,
    ab1_q: jax.Array,
    local_q_pos_1x128: jax.Array,
    q_len: int,
    has_ev_q: bool,
    rt_ref: Any,
    h: int,
) -> jax.Array:
    """Build exact `[8, 128]` `s4b + s6c` bias for key rows `k = 1..4` (rows `0, 5, 6, 7` = 0)."""
    z1 = jnp.zeros((1, 128), dtype=jnp.float32)
    tq = _tok_type_from_pos(local_q_pos_1x128, q_len)
    is_tq2 = tq == 2
    is_tq3 = tq == 3

    dt6_7 = rt_ref[h, 55]
    dt6_8 = rt_ref[h, 56]
    dt6_9 = rt_ref[h, 57]
    dt6_10 = rt_ref[h, 58]
    q_s6c_0 = jnp.where(is_tq2, _select4(ab1_q[0:1, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)
    q_s6c_1 = jnp.where(is_tq2, _select4(ab1_q[1:2, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)
    q_s6c_2 = jnp.where(is_tq2, _select4(ab1_q[2:3, :], dt6_7, dt6_8, dt6_9, dt6_10), z1)

    dt4_9 = rt_ref[h, 25]
    dt4_10 = rt_ref[h, 26]
    dt4_11 = rt_ref[h, 27]
    dt4_12 = rt_ref[h, 28]
    aq2 = ab0_q[2:3, :]
    ok_pk = ab1_q[7:8, :]

    seat_rows: list[jax.Array] = []
    for k_i in range(4):
        ok_k = jnp.bitwise_and(ok_pk >> jnp.int32(4 * k_i), jnp.int32(0xF))
        s6c_k = jnp.where(
            ok_k == 2,
            q_s6c_0,
            jnp.where(ok_k == 3, q_s6c_1, jnp.where(ok_k == 4, q_s6c_2, z1)),
        )
        if has_ev_q:
            s4b_k = jnp.where(
                is_tq3,
                _select4(
                    _phase_jnp(aq2, ab1_q[3 + k_i : 4 + k_i, :]),
                    dt4_9,
                    dt4_10,
                    dt4_11,
                    dt4_12,
                ),
                z1,
            )
            seat_rows.append(s4b_k + s6c_k)
        else:
            seat_rows.append(s6c_k)
    return _pack_8_rows(z1, seat_rows[0], seat_rows[1], seat_rows[2], seat_rows[3], z1, z1, z1)


def _compute_ev_d4x_strip(
    ak2_c: jax.Array,
    ph_k_c: jax.Array,
    ak5_c: jax.Array | None,
    ab0_q: jax.Array,
    q_local_pos_2d: jax.Array,
    k0: int,
    q_len: int,
    s_len: int,
    has_ev_q: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Compute game-shared `d4x_idx` (`64..68`) and `ev_idx` (`0..41`) for strip `[k0:k0+kr]`."""
    kr = int(ak2_c.shape[0])
    k_pos = lax.broadcasted_iota(jnp.int32, (kr, 128), 0) + jnp.int32(k0)
    k_is_ev = (k_pos >= jnp.int32(EPS_FIXED)) & (k_pos < jnp.int32(s_len))
    aq4_b = jnp.broadcast_to(ab0_q[4:5, :], (kr, 128))
    after_last = k_is_ev & (aq4_b > 0) & (ak2_c > aq4_b)
    d4x_idx = jnp.int32(64) + jnp.where(after_last, jnp.int32(1) + ph_k_c, jnp.int32(0))
    if not has_ev_q:
        return d4x_idx, None

    assert ak5_c is not None
    q_is_ev = (q_local_pos_2d >= jnp.int32(EPS_FIXED)) & (q_local_pos_2d < jnp.int32(q_len))
    ee = k_is_ev & q_is_ev
    aq2_b = jnp.broadcast_to(ab0_q[2:3, :], (kr, 128))
    d = ak2_c - aq2_b
    pos_v = jnp.where(
        d >= 4,
        jnp.where(d >= 8, jnp.int32(9), jnp.int32(8)),
        jnp.where(d >= 2, jnp.int32(7), jnp.where(d >= 1, jnp.int32(6), jnp.int32(5))),
    )
    neg_v = jnp.where(
        d <= -4,
        jnp.where(d <= -8, jnp.int32(1), jnp.int32(2)),
        jnp.where(d <= -2, jnp.int32(3), jnp.int32(4)),
    )
    s5_val = jnp.where(d >= 0, pos_v, neg_v)

    aq5_b = jnp.broadcast_to(ab0_q[5:6, :], (kr, 128))
    fwd = ee & (aq5_b > 0) & (aq5_b == ak2_c)
    bwd = ee & (~fwd) & (ak5_c > 0) & (ak5_c == aq2_b)
    s6_val = jnp.where(fwd, jnp.int32(1), jnp.where(bwd, jnp.int32(2), jnp.int32(0)))
    ev_idx = jnp.where(ee, s5_val + jnp.int32(16) * s6_val, jnp.int32(0))
    return d4x_idx, ev_idx


def _softmax_epilogue_strip(
    s_buf: Any,
    p_buf: Any,
    r_off: int,
    c_off: int,
    kv_col_buf: Any,
    kv_slot: int | None,
    t56_h: jax.Array,
    seat_bias_8: jax.Array,
    d4x_idx_buf: Any,
    ev_idx_buf: Any,
    idx_slot: int | None,
    idx_c0: int,
    k_strips: tuple[tuple[int, int], ...],
    *,
    has_events: bool,
    has_ev_q: bool,
    use_exact_softmax: bool,
) -> None:
    """Zero-XLU `axis=0` VREG-safe epilogue + softmax over one `[S8, 128]` quadrant."""
    neg_inf = jnp.float32(-1.0e30)
    log2e = jnp.float32(_LOG2E)
    mx = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)

    for k0, k1 in k_strips:
        kr = k1 - k0
        st = s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128]
        if k0 == 0:
            st = st + seat_bias_8
        if has_events and k1 > EPS_FIXED:
            tbl = jnp.broadcast_to(t56_h, (kr, 128))
            ek0 = k0 - 32
            ek1 = k1 - 32
            d4x_sl = (
                d4x_idx_buf[idx_slot, ek0:ek1, idx_c0 : idx_c0 + 128]
                if idx_slot is not None
                else d4x_idx_buf[ek0:ek1, idx_c0 : idx_c0 + 128]
            )
            st = st + _vperm_axis1(tbl, d4x_sl)
            if has_ev_q:
                ev_sl = (
                    ev_idx_buf[idx_slot, ek0:ek1, idx_c0 : idx_c0 + 128]
                    if idx_slot is not None
                    else ev_idx_buf[ek0:ek1, idx_c0 : idx_c0 + 128]
                )
                st = st + _vperm_axis1(tbl, ev_sl)
        kv_sl = kv_col_buf[kv_slot, k0:k1, :] if kv_slot is not None else kv_col_buf[k0:k1, :]
        st = jnp.where(kv_sl > 0, st, neg_inf)
        s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = st
        mx = jnp.maximum(mx, jnp.max(st, axis=0, keepdims=True))

    sm = jnp.zeros((1, 128), dtype=jnp.float32)
    for k0, k1 in k_strips:
        st = s_buf[r_off + k0 : r_off + k1, c_off : c_off + 128]
        e = jnp.exp(st - mx) if use_exact_softmax else jnp.exp2((st - mx) * log2e)
        p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = e
        sm = sm + jnp.sum(e, axis=0, keepdims=True)

    if use_exact_softmax:
        for k0, k1 in k_strips:
            p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = (
                p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] / sm
            )
    else:
        inv_sm = lax.reciprocal(sm)
        for k0, k1 in k_strips:
            p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] = (
                p_buf[r_off + k0 : r_off + k1, c_off : c_off + 128] * inv_sm
            )
