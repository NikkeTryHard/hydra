"""Long-sequence fused encoder1 VMEM Pallas kernel."""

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
    _make_k_strips,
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
    _pack_rel_bias_tables,
    _softmax_epilogue_strip,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _EOFF_ATTN_NORM,
    _EOFF_CAND_KV_B,
    _EOFF_DOWN_B,
    _EOFF_FFN_NORM,
    _EOFF_FINAL_GAIN,
    _EOFF_KV_B,
    _EOFF_OUT_B,
    _EOFF_Q_B,
    _EOFF_UP_B,
    _add_bias_2d_vmem,
    _extract_8g_st0,
    _ffn_out_epilogue_dual,
    _gemm_pallas,
    _pack_enc_vec_t,
    _pack_pair_64_vmem,
    _rmsnorm_256_vmem,
    _store_masked_kv_4g,
    _store_masked_tile_proj_4g,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _eps_encoder1_long_pallas(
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
    use_bf16: bool,
    gemm_prec: lax.Precision,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Full fused `encoder1` (`Q=39, 128<S<=256`, e.g. `S=151`) + `finalNorm+cand_kv+tile_proj`."""
    b_pad = int(h_in_t.shape[0])
    s128 = 256
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    k_strips = _make_k_strips(s8)

    n_sp4 = b_pad // 4
    n_oct = b_pad // 8
    h_oct = h_in_t.reshape(n_oct, 2, 2, 2, EPS_HIDDEN, s128)
    attr_oct = attr_16.reshape(n_oct, 2, 2, 2, 16, s128)

    w_q_t = qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25)
    w_kv_t = qkv_w[:, 128:].astype(jnp.float32).T
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
    w_ckv_t = cand_kv_w.astype(jnp.float32).T
    w_tile_t = cand_tile_entry_w.astype(jnp.float32).T
    vec_t = _pack_enc_vec_t(
        attn_norm,
        qkv_b,
        out_b,
        ffn_norm,
        up_b,
        down_b,
        final_gain=final_gain,
        cand_kv_b=cand_kv_b,
    )
    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        h_ref,
        attr_ref,
        w_q_ref,
        w_kv_ref,
        w_out_ref,
        w_up_ref,
        w_down_ref,
        w_ckv_ref,
        w_tile_ref,
        vec_ref,
        m40_ref,
        t56_ref,
        rt_ref,
        kv_4g_out_ref,
        tile_proj_out_ref,
        st0_out_ref,
        h_q_a,
        x_a,
        o_a,
        mid_a,
        h_q_b,
        x_b,
        o_b,
        mid_b,
        kv_g0_buf,
        kv_g1_buf,
        q_2g_buf,
        xq_2g_buf,
        aq_buf,
        tmp_st0,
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
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))
        sh8 = jnp.maximum(iota_c8 - jnp.int32(64), jnp.int32(0))
        loc8 = jnp.where(iota_c8 < jnp.int32(64), iota_c8, iota_c8 - jnp.int32(64))

        uq_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.float32)
        if s8 < s128:
            zt = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            p_buf_a[s8:s128, :] = zt
            p_buf_b[s8:s128, :] = zt

        def _prep_and_attn_2g(
            sp4_i: int, half_i: int, h_q_dst: Any, o_dst: Any, dst_c0: int
        ) -> None:
            x_a[...] = h_ref[0, sp4_i, half_i, 0, :, :]
            x_b[...] = h_ref[0, sp4_i, half_i, 1, :, :]
            _pack_pair_64_vmem(x_a, x_b, h_q_dst, dst_c0, src_a_c0=0, src_b_c0=0)

            _rmsnorm_256_vmem(x_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_g0_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _rmsnorm_256_vmem(x_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            kv_g1_buf[...] = _gemm_pallas(
                w_kv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(kv_g0_buf, vec_ref, _EOFF_KV_B, 256, 256)
            _add_bias_2d_vmem(kv_g1_buf, vec_ref, _EOFF_KV_B, 256, 256)

            _pack_pair_64_vmem(x_a, x_b, xq_2g_buf, 0, src_a_c0=0, src_b_c0=0)
            q_2g_buf[...] = _gemm_pallas(
                w_q_ref[...], xq_2g_buf[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(q_2g_buf, vec_ref, _EOFF_Q_B, 128, 128)

            for r0 in (0, 8):
                a_ev = attr_ref[0, sp4_i, half_i, 0, r0 : r0 + 8, 0:128]
                a_od = _vperm_axis1(attr_ref[0, sp4_i, half_i, 1, r0 : r0 + 8, 0:128], sh8)
                aq = jnp.where(iota_c8 < jnp.int32(64), a_ev, a_od)
                aq_buf[r0 : r0 + 8, :] = jnp.where(loc8 < jnp.int32(EPS_FIXED), aq, jnp.int32(0))

            aq0 = aq_buf[0:8, :]
            aq1 = aq_buf[8:16, :]
            uq_buf[0:40, :] = _build_u40_chunk(aq0[0:1, :], aq0[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            qe = _build_q_extra8(aq0, local_q1, EPS_FIXED)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, :] = qe_g0
                qm[120:128, :] = qe_g1

            ph_chunks: list[list[jax.Array]] = [[], []]
            age_chunks: list[list[jax.Array]] = [[], []]
            ak1_chunks: list[list[jax.Array]] = [[], []]
            for gi, r_k in ((0, 0), (1, 64)):
                for sc in (0, 1):
                    c0 = sc * 128
                    c1 = c0 + 128
                    ab0 = attr_ref[0, sp4_i, half_i, gi, 0:8, c0:c1]
                    ab1 = attr_ref[0, sp4_i, half_i, gi, 8:16, c0:c1]
                    ak1_chunks[gi].append(ab1)
                    uk = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                    k_mat_a[r_k + 16 : r_k + 56, c0:c1] = uk
                    k_mat_b[r_k + 16 : r_k + 56, c0:c1] = uk
                    ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                    age_g = ab0[7:8, :] - ab0[2:3, :]
                    age_bin_g = (
                        (age_g >= 5).astype(jnp.int32)
                        + (age_g >= 9).astype(jnp.int32)
                        + (age_g >= 17).astype(jnp.int32)
                    )
                    ph_chunks[gi].append(ph_g)
                    age_chunks[gi].append(age_bin_g)

            for k0, k1 in k_strips:
                sc = k0 // 128
                c0 = sc * 128
                c1 = c0 + 128
                r_lo = k0 - c0
                r_hi = k1 - c0
                kr = k1 - k0
                ab0_0 = attr_ref[0, sp4_i, half_i, 0, 0:8, c0:c1]
                ab0_1 = attr_ref[0, sp4_i, half_i, 1, 0:8, c0:c1]
                iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                kv_col_buf[k0:k1, :] = jnp.where(
                    iota_k < jnp.int32(64),
                    _broadcast_col_from_row(ab0_0[6:7, :])[r_lo:r_hi, :],
                    _broadcast_col_from_row(ab0_1[6:7, :])[r_lo:r_hi, :],
                )
                if k1 > EPS_FIXED:
                    ek0 = k0 - 32
                    ek1 = k1 - 32
                    ak2_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ab0_0[2:3, :])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ab0_1[2:3, :])[r_lo:r_hi, :],
                    )
                    ph_pair = jnp.where(
                        iota_k < jnp.int32(64),
                        _broadcast_col_from_row(ph_chunks[0][sc])[r_lo:r_hi, :],
                        _broadcast_col_from_row(ph_chunks[1][sc])[r_lo:r_hi, :],
                    )
                    qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                    d4i, _ = _compute_ev_d4x_strip(
                        ak2_pair, ph_pair, None, aq0, qloc_2d, k0, EPS_FIXED, s_len, False
                    )
                    d4x_idx_buf[ek0:ek1, :] = d4i

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qh = q_2g_buf[h * 16 : (h + 1) * 16, :]
                eqh = eq_buf[h * 40 : (h + 1) * 40, :]
                qm[0:16, :] = jnp.where(iota_c16 < jnp.int32(64), qh, jnp.float32(0.0))
                qm[16:56, :] = jnp.where(iota_c40 < jnp.int32(64), eqh, jnp.float32(0.0))
                qm[64:80, :] = jnp.where(iota_c16 >= jnp.int32(64), qh, jnp.float32(0.0))
                qm[80:120, :] = jnp.where(iota_c40 >= jnp.int32(64), eqh, jnp.float32(0.0))
                km[0:16, :] = kv_g0_buf[h * 16 : (h + 1) * 16, :]
                km[64:80, :] = kv_g1_buf[h * 16 : (h + 1) * 16, :]
                for gi, r_k in ((0, 0), (1, 64)):
                    for sc in (0, 1):
                        c0 = sc * 128
                        c1 = c0 + 128
                        km[r_k + 56 : r_k + 64, c0:c1] = _build_k_extra8(
                            ak1_chunks[gi][sc],
                            ph_chunks[gi][sc],
                            age_chunks[gi][sc],
                            c0,
                            s_len,
                            True,
                            rt_ref,
                            h,
                        )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_mat_a, q_mat_a, h0)
                _fill_kq(k_mat_b, q_mat_b, h1)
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
                for sb, pb, vm, h in (
                    (s_buf_a, p_buf_a, v_mat_a, h0),
                    (s_buf_b, p_buf_b, v_mat_b, h1),
                ):
                    t56_h = t56_all[h : h + 1, :]
                    seat8 = _build_seat_bias_8(aq0, aq1, local_q1, EPS_FIXED, False, rt_ref, h)
                    _softmax_epilogue_strip(
                        sb,
                        pb,
                        0,
                        0,
                        kv_col_buf,
                        None,
                        t56_h,
                        seat8,
                        d4x_idx_buf,
                        ev_idx_buf,
                        None,
                        0,
                        k_strips,
                        has_events=True,
                        has_ev_q=False,
                        use_exact_softmax=use_exact,
                    )
                    vm[0:16, :] = kv_g0_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
                    vm[16:32, :] = kv_g1_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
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
                o_dst[h0 * 16 : (h0 + 1) * 16, dst_c0 : dst_c0 + 128] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_a[0:16, :], o_buf_a[16:32, :]
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, dst_c0 : dst_c0 + 128] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_b[0:16, :], o_buf_b[16:32, :]
                )

        # Build two 4-game blocks (8 games total) -> Dual-MXU Out+FFN+FinalNorm+CandKV+TileProj+st0.
        _prep_and_attn_2g(0, 0, h_q_a, o_a, 0)
        _prep_and_attn_2g(0, 1, h_q_a, o_a, 128)
        _prep_and_attn_2g(1, 0, h_q_b, o_b, 0)
        _prep_and_attn_2g(1, 1, h_q_b, o_b, 128)

        _ffn_out_epilogue_dual(
            o_a,
            h_q_a,
            x_a,
            mid_a,
            o_b,
            h_q_b,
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
        _rmsnorm_256_vmem(h_q_a, x_a, vec_ref, _EOFF_FINAL_GAIN, 256)
        _rmsnorm_256_vmem(h_q_b, x_b, vec_ref, _EOFF_FINAL_GAIN, 256)
        _extract_8g_st0(x_a, x_b, tmp_st0, st0_out_ref)

        h_q_a[...] = _gemm_pallas(w_ckv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        h_q_b[...] = _gemm_pallas(w_ckv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_a, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 0)
        h_q_a[...] = _gemm_pallas(w_tile_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_kv_4g(h_q_b, vec_ref, _EOFF_CAND_KV_B, kv_4g_out_ref, 1)
        h_q_b[...] = _gemm_pallas(w_tile_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec)
        _store_masked_tile_proj_4g(h_q_a, tile_proj_out_ref, 0)
        _store_masked_tile_proj_4g(h_q_b, tile_proj_out_ref, 1)

    scratch_shapes = (
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_a
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_a
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_a
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # h_q_b
        pltpu.VMEM((EPS_HIDDEN, 256), jnp.float32),  # x_b
        pltpu.VMEM((EPS_ATTN_DIM, 256), jnp.float32),  # o_b
        pltpu.VMEM((EPS_FFN, 256), jnp.float32),  # mid_b
        pltpu.VMEM((EPS_HIDDEN, s128), jnp.float32),  # kv_g0_buf
        pltpu.VMEM((EPS_HIDDEN, s128), jnp.float32),  # kv_g1_buf
        pltpu.VMEM((EPS_ATTN_DIM, 128), jnp.float32),  # q_2g_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # xq_2g_buf
        pltpu.VMEM((16, 128), jnp.int32),  # aq_buf
        pltpu.VMEM((EPS_HIDDEN, 128), jnp.float32),  # tmp_st0
        pltpu.VMEM((128, 128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, 128), jnp.float32),  # eq_buf
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_a
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_a
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_a
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_a
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_a
        pltpu.VMEM((128, s128), jnp.float32),  # k_mat_b
        pltpu.VMEM((128, 128), jnp.float32),  # q_mat_b
        pltpu.VMEM((s128, 128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, 128), jnp.float32),  # p_buf_b
        pltpu.VMEM((32, s128), jnp.float32),  # v_mat_b
        pltpu.VMEM((32, 128), jnp.float32),  # o_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, 128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    kv_4g_out, tile_proj_out, st0_out = pl.pallas_call(
        _kernel,
        name=f"eps_enc1_long_s{s_len}",
        out_shape=(
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_sp4, EPS_HIDDEN, 256), jnp.float32),
            jax.ShapeDtypeStruct((b_pad, EPS_HIDDEN), jnp.float32),
        ),
        grid=(n_oct,),
        in_specs=[
            pl.BlockSpec((1, 2, 2, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0, 0, 0)),
            pl.BlockSpec((1, 2, 2, 2, 16, s128), lambda i: (i, 0, 0, 0, 0, 0)),
            pl.BlockSpec((EPS_ATTN_DIM, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=(
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((2, EPS_HIDDEN, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((8, EPS_HIDDEN), lambda i: (i, 0)),
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(
        h_oct,
        attr_oct,
        w_q_t,
        w_kv_t,
        w_out_t,
        w_up_t,
        w_down_t,
        w_ckv_t,
        w_tile_t,
        vec_t,
        m40_all,
        t56_tbl,
        rt_smem,
    )
    return kv_4g_out, tile_proj_out, st0_out
