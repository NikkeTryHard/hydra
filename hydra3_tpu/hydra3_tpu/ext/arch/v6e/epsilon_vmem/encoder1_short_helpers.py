"""Traced 4-game prep/attention helpers for the fused encoder1 short Pallas kernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_FIXED,
    _phase_jnp,
    _vperm_axis1,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _broadcast_col_from_row,
    _build_k_extra8,
    _build_q_extra8,
    _build_seat_bias_8,
    _build_u40_chunk,
    _compute_ev_d4x_strip,
    _softmax_epilogue_strip,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _EOFF_ATTN_NORM,
    _EOFF_KV_B,
    _EOFF_Q_B,
    _add_bias_2d_vmem,
    _gemm_pallas,
    _pack_pair_64_vmem,
    _rmsnorm_256_vmem,
)


def make_enc1_short_helpers(
    *,
    aq_buf,
    attr_ref,
    d4x_idx_buf,
    eq_buf,
    ev_idx_buf,
    gemm_prec,
    h_ref,
    has_events,
    iota_c16,
    iota_c40,
    iota_c8,
    k_mat_a,
    k_mat_b,
    k_strips,
    kv_01_buf,
    kv_23_buf,
    kv_col_buf,
    loc8,
    local_q1,
    m40_ref,
    mid_a,
    o_buf_a,
    o_buf_b,
    p_buf_a,
    p_buf_b,
    q_4g_buf,
    q_mat_a,
    q_mat_b,
    rt_ref,
    s_buf_a,
    s_buf_b,
    s_len,
    sh8,
    t56_all,
    uq_buf,
    use_bf16,
    use_exact,
    v_mat_a,
    v_mat_b,
    vec_ref,
    w_kv_ref,
    w_q_ref,
    x_a,
    x_b,
) -> tuple[Any]:
    """Build the closure helpers traced by `_eps_encoder1_short_pallas`."""

    def _prep_and_attn_4g(sp_slot: int, h_q_dst: Any, o_dst: Any) -> None:
        # 1. Dual-MXU RMSNorm + KV over 4 games (0..1 in x_a -> kv_01, 2..3 in x_b -> kv_23).
        x_a[:, 0:128] = h_ref[0, sp_slot, 0, :, :]
        x_a[:, 128:256] = h_ref[0, sp_slot, 1, :, :]
        x_b[:, 0:128] = h_ref[0, sp_slot, 2, :, :]
        x_b[:, 128:256] = h_ref[0, sp_slot, 3, :, :]

        # Save residual fixed-39 columns into h_q_dst BEFORE RMSNorm overwrites x_a/x_b!
        _pack_pair_64_vmem(x_a, x_a, h_q_dst, 0, src_a_c0=0, src_b_c0=128)
        _pack_pair_64_vmem(x_b, x_b, h_q_dst, 128, src_a_c0=0, src_b_c0=128)

        _rmsnorm_256_vmem(x_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
        kv_01_buf[...] = _gemm_pallas(w_kv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        _rmsnorm_256_vmem(x_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
        kv_23_buf[...] = _gemm_pallas(w_kv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _add_bias_2d_vmem(kv_01_buf, vec_ref, _EOFF_KV_B, 256, 256)
        _add_bias_2d_vmem(kv_23_buf, vec_ref, _EOFF_KV_B, 256, 256)

        # Pack normalized fixed-39 columns of 4 games into mid_a[0:256, 0:256] -> Q_4g.
        _pack_pair_64_vmem(x_a, x_a, mid_a, 0, src_a_c0=0, src_b_c0=128)
        _pack_pair_64_vmem(x_b, x_b, mid_a, 128, src_a_c0=0, src_b_c0=128)
        q_4g_buf[...] = _gemm_pallas(
            w_q_ref[...], mid_a[0:256, :], use_bf16=use_bf16, prec=gemm_prec
        )
        _add_bias_2d_vmem(q_4g_buf, vec_ref, _EOFF_Q_B, 128, 256)

        # Pack attr_q [16, 256] directly in VMEM (zero attr_q_sp HBM tensor!).
        for c0_aq, g_ev, g_od in ((0, 0, 1), (128, 2, 3)):
            for r0 in (0, 8):
                a_ev = attr_ref[0, sp_slot, g_ev, r0 : r0 + 8, :]
                a_od = _vperm_axis1(attr_ref[0, sp_slot, g_od, r0 : r0 + 8, :], sh8)
                aq = jnp.where(iota_c8 < jnp.int32(64), a_ev, a_od)
                aq_buf[r0 : r0 + 8, c0_aq : c0_aq + 128] = jnp.where(
                    loc8 < jnp.int32(EPS_FIXED), aq, jnp.int32(0)
                )

        # 2. SOL-P7 4g Dual-MXU Attention core.
        aq0_l = aq_buf[0:8, 0:128]
        aq1_l = aq_buf[8:16, 0:128]
        aq0_r = aq_buf[0:8, 128:256]
        aq1_r = aq_buf[8:16, 128:256]
        uq_buf[0:40, 0:128] = _build_u40_chunk(aq0_l[0:1, :], aq0_l[1:2, :])
        uq_buf[0:40, 128:256] = _build_u40_chunk(aq0_r[0:1, :], aq0_r[1:2, :])
        eq_buf[...] = lax.dot_general(
            m40_ref[...],
            uq_buf[...],
            (((1,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )

        qe_l = _build_q_extra8(aq0_l, local_q1, EPS_FIXED)
        qe_r = _build_q_extra8(aq0_r, local_q1, EPS_FIXED)
        qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe_l, jnp.float32(0.0))
        qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe_l, jnp.float32(0.0))
        qe_g2 = jnp.where(iota_c8 < jnp.int32(64), qe_r, jnp.float32(0.0))
        qe_g3 = jnp.where(iota_c8 >= jnp.int32(64), qe_r, jnp.float32(0.0))
        for qm in (q_mat_a, q_mat_b):
            qm[56:64, 0:128] = qe_g0
            qm[120:128, 0:128] = qe_g1
            qm[184:192, 0:128] = qe_g0
            qm[248:256, 0:128] = qe_g1
            qm[312:320, 128:256] = qe_g2
            qm[376:384, 128:256] = qe_g3
            qm[440:448, 128:256] = qe_g2
            qm[504:512, 128:256] = qe_g3

        ph_list: list[jax.Array] = []
        age_list: list[jax.Array] = []
        ak1_list: list[jax.Array] = []
        for gi, r_h0, r_h1 in ((0, 0, 128), (1, 64, 192), (2, 256, 384), (3, 320, 448)):
            ab0 = attr_ref[0, sp_slot, gi, 0:8, :]
            ab1 = attr_ref[0, sp_slot, gi, 8:16, :]
            ak1_list.append(ab1)
            uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
            for km in (k_mat_a, k_mat_b):
                km[r_h0 + 16 : r_h0 + 56, 0:128] = uk
                km[r_h1 + 16 : r_h1 + 56, 128:256] = uk
            ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
            age_g = ab0[7:8, :] - ab0[2:3, :]
            age_bin_g = (
                (age_g >= 5).astype(jnp.int32)
                + (age_g >= 9).astype(jnp.int32)
                + (age_g >= 17).astype(jnp.int32)
            )
            ph_list.append(ph_g)
            age_list.append(age_bin_g)

        for slot_i, (g_lo, g_hi, aq0_pair) in enumerate(((0, 1, aq0_l), (2, 3, aq0_r))):
            ab0_lo = attr_ref[0, sp_slot, g_lo, 0:8, :]
            ab0_hi = attr_ref[0, sp_slot, g_hi, 0:8, :]
            for k0, k1 in k_strips:
                kr = k1 - k0
                iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                kv_lo = _broadcast_col_from_row(ab0_lo[6:7, :])[k0:k1, :]
                kv_hi = _broadcast_col_from_row(ab0_hi[6:7, :])[k0:k1, :]
                kv_col_buf[slot_i, k0:k1, :] = jnp.where(iota_k < jnp.int32(64), kv_lo, kv_hi)
                if has_events and k1 > EPS_FIXED:
                    ek0 = k0 - 32
                    ek1 = k1 - 32
                    ak2_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ab0_lo[2:3, :])[k0:k1, :],
                        _broadcast_col_from_row(ab0_hi[2:3, :])[k0:k1, :],
                    )
                    ph_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ph_list[g_lo])[k0:k1, :],
                        _broadcast_col_from_row(ph_list[g_hi])[k0:k1, :],
                    )
                    qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                    d4i, _ = _compute_ev_d4x_strip(
                        ak2_pair,
                        ph_pair,
                        None,
                        aq0_pair,
                        qloc_2d,
                        k0,
                        EPS_FIXED,
                        s_len,
                        False,
                    )
                    d4x_idx_buf[slot_i, ek0:ek1, :] = d4i

        def _k_slice(gi: int, h: int) -> jax.Array:
            r0 = h * 16
            if gi == 0:
                return kv_01_buf[r0 : r0 + 16, 0:128]
            if gi == 1:
                return kv_01_buf[r0 : r0 + 16, 128:256]
            if gi == 2:
                return kv_23_buf[r0 : r0 + 16, 0:128]
            return kv_23_buf[r0 : r0 + 16, 128:256]

        def _v_slice(gi: int, h: int) -> jax.Array:
            r0 = 128 + h * 16
            if gi == 0:
                return kv_01_buf[r0 : r0 + 16, 0:128]
            if gi == 1:
                return kv_01_buf[r0 : r0 + 16, 128:256]
            if gi == 2:
                return kv_23_buf[r0 : r0 + 16, 0:128]
            return kv_23_buf[r0 : r0 + 16, 128:256]

        def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
            for h, r_g0, r_g1, r_g2, r_g3, c_k in (
                (h0, 0, 64, 256, 320, 0),
                (h1, 128, 192, 384, 448, 128),
            ):
                ql = q_4g_buf[h * 16 : (h + 1) * 16, 0:128]
                qr = q_4g_buf[h * 16 : (h + 1) * 16, 128:256]
                eq_l = eq_buf[h * 40 : (h + 1) * 40, 0:128]
                eq_r = eq_buf[h * 40 : (h + 1) * 40, 128:256]
                qm[r_g0 : r_g0 + 16, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                )
                qm[r_g0 + 16 : r_g0 + 56, 0:128] = jnp.where(
                    iota_c40 < jnp.int32(64), eq_l, jnp.float32(0.0)
                )
                qm[r_g1 : r_g1 + 16, 0:128] = jnp.where(
                    iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                )
                qm[r_g1 + 16 : r_g1 + 56, 0:128] = jnp.where(
                    iota_c40 >= jnp.int32(64), eq_l, jnp.float32(0.0)
                )
                qm[r_g2 : r_g2 + 16, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                )
                qm[r_g2 + 16 : r_g2 + 56, 128:256] = jnp.where(
                    iota_c40 < jnp.int32(64), eq_r, jnp.float32(0.0)
                )
                qm[r_g3 : r_g3 + 16, 128:256] = jnp.where(
                    iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                )
                qm[r_g3 + 16 : r_g3 + 56, 128:256] = jnp.where(
                    iota_c40 >= jnp.int32(64), eq_r, jnp.float32(0.0)
                )
                for gi, r_base in ((0, r_g0), (1, r_g1), (2, r_g2), (3, r_g3)):
                    km[r_base : r_base + 16, c_k : c_k + 128] = _k_slice(gi, h)
                    km[r_base + 56 : r_base + 64, c_k : c_k + 128] = _build_k_extra8(
                        ak1_list[gi],
                        ph_list[gi],
                        age_list[gi],
                        0,
                        s_len,
                        has_events,
                        rt_ref,
                        h,
                    )

        def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
            for h_off, h in ((0, h0), (128, h1)):
                t56_h = t56_all[h : h + 1, :]
                sb_l = _build_seat_bias_8(aq0_l, aq1_l, local_q1, EPS_FIXED, False, rt_ref, h)
                sb_r = _build_seat_bias_8(aq0_r, aq1_r, local_q1, EPS_FIXED, False, rt_ref, h)
                _softmax_epilogue_strip(
                    sb,
                    pb,
                    h_off,
                    0,
                    kv_col_buf,
                    0,
                    t56_h,
                    sb_l,
                    d4x_idx_buf,
                    ev_idx_buf,
                    0,
                    0,
                    k_strips,
                    has_events=has_events,
                    has_ev_q=False,
                    use_exact_softmax=use_exact,
                )
                _softmax_epilogue_strip(
                    sb,
                    pb,
                    h_off,
                    128,
                    kv_col_buf,
                    1,
                    t56_h,
                    sb_r,
                    d4x_idx_buf,
                    ev_idx_buf,
                    1,
                    0,
                    k_strips,
                    has_events=has_events,
                    has_ev_q=False,
                    use_exact_softmax=use_exact,
                )
            vm[0:16, 0:128] = _v_slice(0, h0)
            vm[16:32, 0:128] = _v_slice(1, h0)
            vm[32:48, 128:256] = _v_slice(0, h1)
            vm[48:64, 128:256] = _v_slice(1, h1)
            vm[64:80, 0:128] = _v_slice(2, h0)
            vm[80:96, 0:128] = _v_slice(3, h0)
            vm[96:112, 128:256] = _v_slice(2, h1)
            vm[112:128, 128:256] = _v_slice(3, h1)

        def _store_o(ob: Any, h0: int, h1: int) -> None:
            o_dst[h0 * 16 : (h0 + 1) * 16, 0:128] = jnp.where(
                iota_c16 < jnp.int32(64), ob[0:16, 0:128], ob[16:32, 0:128]
            )
            o_dst[h1 * 16 : (h1 + 1) * 16, 0:128] = jnp.where(
                iota_c16 < jnp.int32(64), ob[32:48, 0:128], ob[48:64, 0:128]
            )
            o_dst[h0 * 16 : (h0 + 1) * 16, 128:256] = jnp.where(
                iota_c16 < jnp.int32(64), ob[64:80, 128:256], ob[80:96, 128:256]
            )
            o_dst[h1 * 16 : (h1 + 1) * 16, 128:256] = jnp.where(
                iota_c16 < jnp.int32(64), ob[96:112, 128:256], ob[112:128, 128:256]
            )

        for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
            _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
            _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
            s_buf_a[...] = lax.dot_general(
                k_mat_a[...],
                q_mat_a[...],
                (((0,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            s_buf_b[...] = lax.dot_general(
                k_mat_b[...],
                q_mat_b[...],
                (((0,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
            _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
            o_buf_a[...] = lax.dot_general(
                v_mat_a[...],
                p_buf_a[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            o_buf_b[...] = lax.dot_general(
                v_mat_b[...],
                p_buf_b[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )
            _store_o(o_buf_a, ha0, ha1)
            _store_o(o_buf_b, hb0, hb1)

    return (_prep_and_attn_4g,)
