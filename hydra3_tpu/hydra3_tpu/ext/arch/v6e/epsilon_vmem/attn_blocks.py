"""Dual-MXU relational self-attention kernels and public dispatch."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_rel_2g import _eps_rel_self_attn_2g_pallas
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_rel_long_1g import (
    _eps_rel_self_attn_codes_pallas,
    _eps_rel_self_attn_long_1g_pallas,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.attn_rel_long_2g import (
    _eps_rel_self_attn_long_2g_pallas,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    _align_up,
    _choose_bt,
    _make_k_strips,
    _phase_jnp,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _broadcast_col_from_row,
    _build_k_extra8,
    _build_q_extra8,
    _build_seat_bias_8,
    _build_u40_chunk,
    _compute_ev_d4x_strip,
    _pack_attr_16,
    _pack_qkv_heads,
    _pack_rel_bias_tables,
    _softmax_epilogue_strip,
    _unpack_out_heads,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _eps_rel_self_attn_4g_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Regime 1 (`Q <= 64, S <= 128`): 4-game x 2-head dense `[256, 256]` Dual-MXU kernel."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    b_pad = _align_up(bsz, 4)
    n_sp = b_pad // 4
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_sp = _choose_bt(n_sp, max(1, bt // 4))
    else:
        eff_sp = _choose_bt(n_sp, 2)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    # Pack 4 games of Q [B_pad, Q, 128] -> [n_sp, 8, 16, 256] (64 cols/game).
    q_h = _pack_qkv_heads(_pad_b(q), 64, scale=0.25)  # [b_pad, 8, 16, 64]
    q_sp = jnp.transpose(
        q_h.reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 64), (0, 2, 3, 1, 4)
    ).reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 256)
    k_sp = _pack_qkv_heads(_pad_b(k), 128).reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128)
    v_sp = _pack_qkv_heads(_pad_b(v), 128).reshape(n_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128)
    attr_k_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), 128).reshape(n_sp, 4, 16, 128)
    attr_q_pad = attr_k_sp[:, :, :, :q_len]
    attr_q_64 = jnp.pad(attr_q_pad, ((0, 0), (0, 0), (0, 0), (0, 64 - q_len)))
    attr_q_sp = jnp.transpose(attr_q_64, (0, 2, 1, 3)).reshape(n_sp, 16, 256)

    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        ak_ref,
        aq_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        out_ref,
        uq_buf,
        eq_buf,
        k_mat_a,
        q_mat_a,
        s_buf_a,
        p_buf_a,
        v_mat_a,
        o_buf_a,
        k_mat_b,
        q_mat_b,
        s_buf_b,
        p_buf_b,
        v_mat_b,
        o_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]  # [8, 128]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))

        # Pre-zero static unused blocks ONCE per program.
        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            for r0, c_zero in (
                (0, 128),
                (64, 128),
                (128, 0),
                (192, 0),
                (256, 128),
                (320, 128),
                (384, 0),
                (448, 0),
            ):
                km[r0 : r0 + 64, c_zero : c_zero + 128] = z64_128
            for r0 in (0, 64, 128, 192):
                qm[r0 : r0 + 64, 128:256] = z64_128
            for r0 in (256, 320, 384, 448):
                qm[r0 : r0 + 64, 0:128] = z64_128
            for r0, c_zero in (
                (0, 128),
                (16, 128),
                (32, 0),
                (48, 0),
                (64, 128),
                (80, 128),
                (96, 0),
                (112, 0),
            ):
                vm[r0 : r0 + 16, c_zero : c_zero + 128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _sp_body(sp: Any, _: Any) -> None:
            # 1. Build uq_buf [128, 256] for all 4 games & run 1 all-8-head m40 @ uq GEMM.
            aq0_l = aq_ref[sp, 0:8, 0:128]
            aq1_l = aq_ref[sp, 8:16, 0:128]
            aq0_r = aq_ref[sp, 0:8, 128:256]
            aq1_r = aq_ref[sp, 8:16, 128:256]
            uq_buf[0:40, 0:128] = _build_u40_chunk(aq0_l[0:1, :], aq0_l[1:2, :])
            uq_buf[0:40, 128:256] = _build_u40_chunk(aq0_r[0:1, :], aq0_r[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            # 2. Write game-shared Q_extra8 once into both Q_mat_A and Q_mat_B.
            qe_l = _build_q_extra8(aq0_l, local_q1, q_len)
            qe_r = _build_q_extra8(aq0_r, local_q1, q_len)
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

            # 3. Write game-shared U_k_40 into K_mat_A/B + precompute ph_k, age_bin, kv, ev/d4x idx.
            ph_list: list[jax.Array] = []
            age_list: list[jax.Array] = []
            ak1_list: list[jax.Array] = []
            for gi, r_h0, r_h1 in ((0, 0, 128), (1, 64, 192), (2, 256, 384), (3, 320, 448)):
                ab0 = ak_ref[sp, gi, 0:8, :]
                ab1 = ak_ref[sp, gi, 8:16, :]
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

            # Build paired kv_col, d4x_idx, ev_idx in <= 64-row VREG-safe strips.
            for slot_i, (g_lo, g_hi, aq0_pair) in enumerate(((0, 1, aq0_l), (2, 3, aq0_r))):
                ab0_lo = ak_ref[sp, g_lo, 0:8, :]
                ab0_hi = ak_ref[sp, g_hi, 0:8, :]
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
                        ak5_pair = None
                        if has_ev_q:
                            ak5_pair = jnp.where(
                                iota_k < jnp.int32(64),
                                _broadcast_col_from_row(ab0_lo[5:6, :])[k0:k1, :],
                                _broadcast_col_from_row(ab0_hi[5:6, :])[k0:k1, :],
                            )
                        qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_pair,
                            ph_pair,
                            ak5_pair,
                            aq0_pair,
                            qloc_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[slot_i, ek0:ek1, :] = d4i
                        if evi is not None:
                            ev_idx_buf[slot_i, ek0:ek1, :] = evi

            # 4. Dual-MXU A/B ping-pong across 2 waves of 2 head-pairs each: (h0..3), (h4..7).
            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                for hi, h, r_g0, r_g1, r_g2, r_g3, c_k in (
                    (0, h0, 0, 64, 256, 320, 0),
                    (1, h1, 128, 192, 384, 448, 128),
                ):
                    _ = hi
                    ql = q_ref[sp, h, :, 0:128]
                    qr = q_ref[sp, h, :, 128:256]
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
                        km[r_base : r_base + 16, c_k : c_k + 128] = k_ref[sp, gi, h, :, :]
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
                    sb_l = _build_seat_bias_8(aq0_l, aq1_l, local_q1, q_len, has_ev_q, rt_ref, h)
                    sb_r = _build_seat_bias_8(aq0_r, aq1_r, local_q1, q_len, has_ev_q, rt_ref, h)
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
                        has_ev_q=has_ev_q,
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
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = v_ref[sp, 0, h0, :, :]
                vm[16:32, 0:128] = v_ref[sp, 1, h0, :, :]
                vm[32:48, 128:256] = v_ref[sp, 0, h1, :, :]
                vm[48:64, 128:256] = v_ref[sp, 1, h1, :, :]
                vm[64:80, 0:128] = v_ref[sp, 2, h0, :, :]
                vm[80:96, 0:128] = v_ref[sp, 3, h0, :, :]
                vm[96:112, 128:256] = v_ref[sp, 2, h1, :, :]
                vm[112:128, 128:256] = v_ref[sp, 3, h1, :, :]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                out_ref[sp, h0, :, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[0:16, 0:128], ob[16:32, 0:128]
                )
                out_ref[sp, h1, :, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[32:48, 0:128], ob[48:64, 0:128]
                )
                out_ref[sp, h0, :, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[64:80, 128:256], ob[80:96, 128:256]
                )
                out_ref[sp, h1, :, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), ob[96:112, 128:256], ob[112:128, 128:256]
                )

            for ha0, ha1, hb0, hb1 in ((0, 1, 2, 3), (4, 5, 6, 7)):
                _fill_kq(k_mat_a, q_mat_a, ha0, ha1)
                _fill_kq(k_mat_b, q_mat_b, hb0, hb1)
                s_buf_a[...] = lax.dot_general(
                    k_mat_a[...],
                    q_mat_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_mat_b[...],
                    q_mat_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _run_softmax_and_v(s_buf_a, p_buf_a, v_mat_a, ha0, ha1)
                _run_softmax_and_v(s_buf_b, p_buf_b, v_mat_b, hb0, hb1)
                o_buf_a[...] = lax.dot_general(
                    v_mat_a[...],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_buf_b[...] = lax.dot_general(
                    v_mat_b[...],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _store_o(o_buf_a, ha0, ha1)
                _store_o(o_buf_b, hb0, hb1)

        lax.fori_loop(0, eff_sp, _sp_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((512, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((512, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((128, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((128, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_4g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 4, 16, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 16, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_k_sp, attr_q_sp, m40_all, t56_tbl, rt_smem)

    # Unpack [n_sp, 8, 16, 4, 64] -> [B, Q, 128].
    out_4 = jnp.transpose(
        out_sp.reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 4, 64), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 64)
    return _unpack_out_heads(out_4[:bsz], q_len)


def _eps_rel_self_attn_attr_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_attr: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Dispatch `RelBias(rel_attr) + RelSelfAttn` to the optimal 256x256 Dual-MXU regime."""
    q_len = int(q.shape[1])
    s_len = int(k.shape[1])
    if s_len <= 128:
        if q_len <= 64:
            return _eps_rel_self_attn_4g_pallas(
                q,
                k,
                v,
                rel_attr,
                k_valid,
                rel_table,
                attn_prec=attn_prec,
                bt=bt,
                interpret=interpret,
            )
        return _eps_rel_self_attn_2g_pallas(
            q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
        )
    if q_len <= 64:
        return _eps_rel_self_attn_long_2g_pallas(
            q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
        )
    return _eps_rel_self_attn_long_1g_pallas(
        q, k, v, rel_attr, k_valid, rel_table, attn_prec=attn_prec, bt=bt, interpret=interpret
    )


def eps_rel_self_attn_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    rel_attr: jax.Array | None = None,
    rel_codes: jax.Array | None = None,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Fused VMEM Pallas `RelBias + RelSelfAttn` over `[B, Q, 128]` / `[B, S, 128]`.

    Pass `rel_attr [B, S, 9]` (preferred compact path) or `rel_codes [B, Q, S, 2]` (legacy).
    """
    if rel_attr is not None:
        return _eps_rel_self_attn_attr_pallas(
            q,
            k,
            v,
            rel_attr,
            k_valid,
            rel_table,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    if rel_codes is not None:
        return _eps_rel_self_attn_codes_pallas(
            q,
            k,
            v,
            rel_codes,
            k_valid,
            rel_table,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    raise ValueError("eps_rel_self_attn_pallas requires either `rel_attr` or `rel_codes`")
