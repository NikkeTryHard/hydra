from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_ATTN_DIM,
    EPS_FFN,
    EPS_FIXED,
    EPS_HEADS,
    EPS_HIDDEN,
    _align_up,
    _choose_bt,
    _make_k_strips,
    _phase_jnp,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.encoder0_long import _eps_encoder0_long_pallas
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.encoder1_long import _eps_encoder1_long_pallas
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.encoder1_short import _eps_encoder1_short_pallas
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _broadcast_col_from_row,
    _build_k_extra8,
    _build_q_extra8,
    _build_seat_bias_8,
    _build_u40_chunk,
    _compute_ev_d4x_strip,
    _pack_rel_bias_tables,
    _softmax_epilogue_strip,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _EOFF_ATTN_NORM,
    _EOFF_DOWN_B,
    _EOFF_FFN_NORM,
    _EOFF_OUT_B,
    _EOFF_Q_B,
    _EOFF_UP_B,
    _add_bias_2d_vmem,
    _ffn_out_epilogue_dual,
    _gemm_pallas,
    _pack_enc_vec_t,
    _rmsnorm_256_vmem,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _eps_encoder0_short_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> jax.Array:
    """Full fused `encoder0` (`S <= 128`): 2g Dual-MXU Attention + Dual-Cohort A/B Prologue/FFN."""
    b_pad = int(h_in_t.shape[0])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    # b_pad is a multiple of 8 -> n_sp2 = b_pad // 2 is a multiple of 4 -> n_quad = b_pad // 4 >= 2.
    n_quad = b_pad // 4
    eff_q = _choose_bt(n_quad, 2)  # 4 or 8 games per tile
    n_tiles = n_quad // eff_q

    h_q = h_in_t.reshape(n_quad, 2, 2, EPS_HIDDEN, 128)
    attr_q = attr_16.reshape(n_quad, 2, 2, 16, 128)

    w_qkv_t = jnp.concatenate(
        [
            qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25),
            qkv_w[:, 128:].astype(jnp.float32).T,
        ],
        axis=0,
    )  # [384, 256]
    w_out_t = out_w.astype(jnp.float32).T  # [256, 128]
    w_up_t = up_w.astype(jnp.float32).T  # [512, 256]
    w_down_t = down_w.astype(jnp.float32).T  # [256, 512]
    vec_t = _pack_enc_vec_t(attn_norm, qkv_b, out_b, ffn_norm, up_b, down_b)
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_qkv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        h_out_ref,
        h_a,
        x_a,
        qkv_a,
        o_a,
        mid_a,
        h_b,
        x_b,
        qkv_b_buf,
        o_b,
        mid_b,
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
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z64_128 = jnp.zeros((64, 128), dtype=jnp.float32)
        z16_128 = jnp.zeros((16, 128), dtype=jnp.float32)
        q_pos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)

        uq_buf[40:128, 0:128] = jnp.zeros((88, 128), dtype=jnp.float32)
        uq_buf[40:128, 128:256] = jnp.zeros((88, 128), dtype=jnp.float32)
        for km, qm, vm, pb in (
            (k_mat_a, q_mat_a, v_mat_a, p_buf_a),
            (k_mat_b, q_mat_b, v_mat_b, p_buf_b),
        ):
            km[0:64, 128:256] = z64_128
            km[64:128, 0:128] = z64_128
            km[128:192, 128:256] = z64_128
            km[192:256, 0:128] = z64_128
            qm[0:64, 128:256] = z64_128
            qm[64:128, 128:256] = z64_128
            qm[128:192, 0:128] = z64_128
            qm[192:256, 0:128] = z64_128
            vm[0:16, 128:256] = z16_128
            vm[16:32, 0:128] = z16_128
            vm[32:48, 128:256] = z16_128
            vm[48:64, 0:128] = z16_128
            if s8 < 128:
                zt = jnp.zeros((128 - s8, 128), dtype=jnp.float32)
                pb[s8:128, 0:128] = zt
                pb[s8:128, 128:256] = zt
                pb[128 + s8 : 256, 0:128] = zt
                pb[128 + s8 : 256, 128:256] = zt

        def _run_attn_2g(q_i: Any, pair_slot: int, qkv_buf: Any, o_dst: Any) -> None:
            ab0_a = attr_ref[q_i, pair_slot, 0, 0:8, :]
            ab1_a = attr_ref[q_i, pair_slot, 0, 8:16, :]
            ab0_b = attr_ref[q_i, pair_slot, 1, 0:8, :]
            ab1_b = attr_ref[q_i, pair_slot, 1, 8:16, :]

            uk_a = _build_u40_chunk(ab0_a[0:1, :], ab0_a[1:2, :])
            uk_b = _build_u40_chunk(ab0_b[0:1, :], ab0_b[1:2, :])
            uq_buf[0:40, 0:128] = uk_a
            uq_buf[0:40, 128:256] = uk_b
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            qe_a = _build_q_extra8(ab0_a, q_pos1, s_len)
            qe_b = _build_q_extra8(ab0_b, q_pos1, s_len)
            for km, qm in ((k_mat_a, q_mat_a), (k_mat_b, q_mat_b)):
                km[16:56, 0:128] = uk_a
                km[80:120, 128:256] = uk_a
                km[144:184, 0:128] = uk_b
                km[208:248, 128:256] = uk_b
                qm[56:64, 0:128] = qe_a
                qm[120:128, 0:128] = qe_a
                qm[184:192, 128:256] = qe_b
                qm[248:256, 128:256] = qe_b

            ph_a = _phase_jnp(ab0_a[2:3, :], ab0_a[3:4, :])
            ph_b = _phase_jnp(ab0_b[2:3, :], ab0_b[3:4, :])
            age_a = ab0_a[7:8, :] - ab0_a[2:3, :]
            age_b = ab0_b[7:8, :] - ab0_b[2:3, :]
            age_bin_a = (
                (age_a >= 5).astype(jnp.int32)
                + (age_a >= 9).astype(jnp.int32)
                + (age_a >= 17).astype(jnp.int32)
            )
            age_bin_b = (
                (age_b >= 5).astype(jnp.int32)
                + (age_b >= 9).astype(jnp.int32)
                + (age_b >= 17).astype(jnp.int32)
            )

            for gi, ab0_g, ph_g in ((0, ab0_a, ph_a), (1, ab0_b, ph_b)):
                kv_col_buf[gi, :, :] = _broadcast_col_from_row(ab0_g[6:7, :])[0:s8, :]
                if has_events:
                    ak2_c = _broadcast_col_from_row(ab0_g[2:3, :])[32:s8, :]
                    ph_c = _broadcast_col_from_row(ph_g)[32:s8, :]
                    ak5_c = _broadcast_col_from_row(ab0_g[5:6, :])[32:s8, :]
                    for k0, k1 in k_strips:
                        if k1 <= EPS_FIXED:
                            continue
                        ek0 = k0 - 32
                        ek1 = k1 - 32
                        kr = k1 - k0
                        qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_c[ek0:ek1, :],
                            ph_c[ek0:ek1, :],
                            ak5_c[ek0:ek1, :],
                            ab0_g,
                            qpos_2d,
                            k0,
                            s_len,
                            s_len,
                            True,
                        )
                        d4x_idx_buf[gi, ek0:ek1, :] = d4i
                        assert evi is not None
                        ev_idx_buf[gi, ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                qm[0:16, 0:128] = qkv_buf[h0 * 16 : (h0 + 1) * 16, 0:128]
                qm[16:56, 0:128] = eq_buf[h0 * 40 : (h0 + 1) * 40, 0:128]
                qm[64:80, 0:128] = qkv_buf[h1 * 16 : (h1 + 1) * 16, 0:128]
                qm[80:120, 0:128] = eq_buf[h1 * 40 : (h1 + 1) * 40, 0:128]
                qm[128:144, 128:256] = qkv_buf[h0 * 16 : (h0 + 1) * 16, 128:256]
                qm[144:184, 128:256] = eq_buf[h0 * 40 : (h0 + 1) * 40, 128:256]
                qm[192:208, 128:256] = qkv_buf[h1 * 16 : (h1 + 1) * 16, 128:256]
                qm[208:248, 128:256] = eq_buf[h1 * 40 : (h1 + 1) * 40, 128:256]

                km[0:16, 0:128] = qkv_buf[128 + h0 * 16 : 128 + (h0 + 1) * 16, 0:128]
                km[56:64, 0:128] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h0
                )
                km[64:80, 128:256] = qkv_buf[128 + h1 * 16 : 128 + (h1 + 1) * 16, 0:128]
                km[120:128, 128:256] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h1
                )
                km[128:144, 0:128] = qkv_buf[128 + h0 * 16 : 128 + (h0 + 1) * 16, 128:256]
                km[184:192, 0:128] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h0
                )
                km[192:208, 128:256] = qkv_buf[128 + h1 * 16 : 128 + (h1 + 1) * 16, 128:256]
                km[248:256, 128:256] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h1
                )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_a = _build_seat_bias_8(ab0_a, ab1_a, q_pos1, s_len, has_events, rt_ref, h)
                    sb_b = _build_seat_bias_8(ab0_b, ab1_b, q_pos1, s_len, has_events, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        h_off,
                        0,
                        kv_col_buf,
                        0,
                        t56_h,
                        sb_a,
                        d4x_idx_buf,
                        ev_idx_buf,
                        0,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_events,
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
                        sb_b,
                        d4x_idx_buf,
                        ev_idx_buf,
                        1,
                        0,
                        k_strips,
                        has_events=has_events,
                        has_ev_q=has_events,
                        use_exact_softmax=use_exact,
                    )
                vm[0:16, 0:128] = qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, 0:128]
                vm[16:32, 128:256] = qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, 0:128]
                vm[32:48, 0:128] = qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, 128:256]
                vm[48:64, 128:256] = qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, 128:256]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                o_dst[h0 * 16 : (h0 + 1) * 16, 0:128] = ob[0:16, 0:128]
                o_dst[h1 * 16 : (h1 + 1) * 16, 0:128] = ob[16:32, 0:128]
                o_dst[h0 * 16 : (h0 + 1) * 16, 128:256] = ob[32:48, 128:256]
                o_dst[h1 * 16 : (h1 + 1) * 16, 128:256] = ob[48:64, 128:256]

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

        def _quad_body(q_i: Any, _: Any) -> None:
            # 1. Load 4 games into Cohort A (pair 0) and Cohort B (pair 1) + Dual-MXU RMSNorm+QKV.
            h_a[:, 0:128] = h_ref[q_i, 0, 0, :, :]
            h_a[:, 128:256] = h_ref[q_i, 0, 1, :, :]
            h_b[:, 0:128] = h_ref[q_i, 1, 0, :, :]
            h_b[:, 128:256] = h_ref[q_i, 1, 1, :, :]

            _rmsnorm_256_vmem(h_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_a[...] = _gemm_pallas(w_qkv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _rmsnorm_256_vmem(h_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_b_buf[...] = _gemm_pallas(
                w_qkv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(qkv_a, vec_ref, _EOFF_Q_B, 384, 256)
            _add_bias_2d_vmem(qkv_b_buf, vec_ref, _EOFF_Q_B, 384, 256)

            # 2. RelSelfAttn on pair A and pair B.
            _run_attn_2g(q_i, 0, qkv_a, o_a)
            _run_attn_2g(q_i, 1, qkv_b_buf, o_b)

            # 3. Dual-MXU Out + Res + FFN_Norm + Up + SiLU + Down + Res.
            _ffn_out_epilogue_dual(
                o_a,
                h_a,
                x_a,
                mid_a,
                o_b,
                h_b,
                x_b,
                mid_b,
                w_out_ref,
                w_up_ref,
                w_down_ref,
                vec_ref,
                off_out_b=_EOFF_OUT_B,
                off_ffn_norm=_EOFF_FFN_NORM,
                off_up_b=_EOFF_UP_B,
                off_down_b=_EOFF_DOWN_B,
                n_cols=256,
                use_bf16=use_bf16,
                gemm_prec=gemm_prec,
            )

            h_out_ref[q_i, 0, 0, :, :] = h_a[:, 0:128]
            h_out_ref[q_i, 0, 1, :, :] = h_a[:, 128:256]
            h_out_ref[q_i, 1, 0, :, :] = h_b[:, 0:128]
            h_out_ref[q_i, 1, 1, :, :] = h_b[:, 128:256]

        lax.fori_loop(0, eff_q, _quad_body, None)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((384, 256), jnp.float32),  # qkv_b_buf
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((128, 256), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 256), jnp.float32),  # eq_buf
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_a
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_a
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_a
        pltpu.VMEM((256, 256), jnp.float32),  # k_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # q_mat_b
        pltpu.VMEM((256, 256), jnp.float32),  # s_buf_b
        pltpu.VMEM((256, 256), jnp.float32),  # p_buf_b
        pltpu.VMEM((64, 256), jnp.float32),  # v_mat_b
        pltpu.VMEM((64, 256), jnp.float32),  # o_buf_b
        pltpu.VMEM((2, s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((2, ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_q = pl.pallas_call(
        _kernel,
        name=f"eps_enc0_fused_s{s_len}_eq{eff_q}",
        out_shape=jax.ShapeDtypeStruct((n_quad, 2, 2, EPS_HIDDEN, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_q, 2, 2, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_q, 2, 2, 16, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((384, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_q, 2, 2, EPS_HIDDEN, 128), lambda i: (i, 0, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(h_q, attr_q, w_qkv_t, w_out_t, w_up_t, w_down_t, vec_t, m40_all, t56_tbl, rt_smem)
    return out_q.reshape(b_pad, EPS_HIDDEN, 128)


def eps_encoder0_fused_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
) -> jax.Array:
    """Full fused VMEM `encoder0` (`[b_pad, 256, s128] -> [b_pad, 256, s128]`)."""
    if s_len <= 128:
        return _eps_encoder0_short_pallas(
            h_in_t,
            attr_16,
            s_len,
            attn_norm=attn_norm,
            qkv_w=qkv_w,
            qkv_b=qkv_b,
            rel_table=rel_table,
            out_w=out_w,
            out_b=out_b,
            ffn_norm=ffn_norm,
            up_w=up_w,
            up_b=up_b,
            down_w=down_w,
            down_b=down_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
    return _eps_encoder0_long_pallas(
        h_in_t,
        attr_16,
        s_len,
        attn_norm=attn_norm,
        qkv_w=qkv_w,
        qkv_b=qkv_b,
        rel_table=rel_table,
        out_w=out_w,
        out_b=out_b,
        ffn_norm=ffn_norm,
        up_w=up_w,
        up_b=up_b,
        down_w=down_w,
        down_b=down_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )


def eps_encoder1_fused_pallas(
    h_in_t: jax.Array,
    attr_16: jax.Array,
    s_len: int,
    *,
    attn_norm: jax.Array,
    qkv_w: jax.Array,
    qkv_b: jax.Array,
    rel_table: jax.Array,
    out_w: jax.Array,
    out_b: jax.Array,
    ffn_norm: jax.Array,
    up_w: jax.Array,
    up_b: jax.Array,
    down_w: jax.Array,
    down_b: jax.Array,
    final_gain: jax.Array,
    cand_kv_w: jax.Array,
    cand_kv_b: jax.Array,
    cand_tile_entry_w: jax.Array,
    use_bf16: bool = False,
    gemm_prec: lax.Precision = lax.Precision.HIGH,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39`) + `finalNorm + cand_kv + tile_proj + st0` (0 `states` HBM)."""
    if s_len <= 128:
        return _eps_encoder1_short_pallas(
            h_in_t,
            attr_16,
            s_len,
            attn_norm=attn_norm,
            qkv_w=qkv_w,
            qkv_b=qkv_b,
            rel_table=rel_table,
            out_w=out_w,
            out_b=out_b,
            ffn_norm=ffn_norm,
            up_w=up_w,
            up_b=up_b,
            down_w=down_w,
            down_b=down_b,
            final_gain=final_gain,
            cand_kv_w=cand_kv_w,
            cand_kv_b=cand_kv_b,
            cand_tile_entry_w=cand_tile_entry_w,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
    return _eps_encoder1_long_pallas(
        h_in_t,
        attr_16,
        s_len,
        attn_norm=attn_norm,
        qkv_w=qkv_w,
        qkv_b=qkv_b,
        rel_table=rel_table,
        out_w=out_w,
        out_b=out_b,
        ffn_norm=ffn_norm,
        up_w=up_w,
        up_b=up_b,
        down_w=down_w,
        down_b=down_b,
        final_gain=final_gain,
        cand_kv_w=cand_kv_w,
        cand_kv_b=cand_kv_b,
        cand_tile_entry_w=cand_tile_entry_w,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        interpret=interpret,
    )
