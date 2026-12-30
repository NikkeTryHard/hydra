"""Long-sequence fused encoder0 VMEM Pallas kernel."""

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


def _eps_encoder0_long_pallas(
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
    """Full fused `encoder0` (`128 < S <= 256`, e.g. `S=151`): Dual-Cohort A/B 1g `[256, 256]`."""
    b_pad = int(h_in_t.shape[0])
    s128 = 256
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    k_strips = _make_k_strips(s8)

    n_pairs = b_pad // 2
    eff_p = _choose_bt(n_pairs, 2)  # 2 or 4 games per tile
    n_tiles = n_pairs // eff_p

    h_p = h_in_t.reshape(n_pairs, 2, EPS_HIDDEN, s128)
    attr_p = attr_16.reshape(n_pairs, 2, 16, s128)

    w_qkv_t = jnp.concatenate(
        [
            qkv_w[:, :128].astype(jnp.float32).T * jnp.float32(0.25),
            qkv_w[:, 128:].astype(jnp.float32).T,
        ],
        axis=0,
    )
    w_out_t = out_w.astype(jnp.float32).T
    w_up_t = up_w.astype(jnp.float32).T
    w_down_t = down_w.astype(jnp.float32).T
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
        q_aug_a,
        k_aug_a,
        s_buf_a,
        p_buf_a,
        q_aug_b,
        k_aug_b,
        s_buf_b,
        p_buf_b,
        kv_col_buf,
        d4x_idx_buf,
        ev_idx_buf,
    ) -> None:
        use_exact = gemm_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z88_128 = jnp.zeros((88, 128), dtype=jnp.float32)
        for qc in (0, 1):
            uq_buf[40:128, qc * 128 : (qc + 1) * 128] = z88_128
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in (0, 1):
                p_buf_a[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail
                p_buf_b[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _run_attn_1g(pi: Any, g_slot: int, qkv_buf: Any, o_dst: Any) -> None:
            ph_chunks: list[jax.Array] = []
            age_chunks: list[jax.Array] = []
            ak1_chunks: list[jax.Array] = []
            for sc in (0, 1):
                c0 = sc * 128
                c1 = c0 + 128
                ab0 = attr_ref[pi, g_slot, 0:8, c0:c1]
                ab1 = attr_ref[pi, g_slot, 8:16, c0:c1]
                ak1_chunks.append(ab1)
                u40_s = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                k_aug_a[16:56, c0:c1] = u40_s
                k_aug_b[16:56, c0:c1] = u40_s
                uq_buf[0:40, c0:c1] = u40_s
                qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
                qe = _build_q_extra8(ab0, qpos1, s_len)
                q_aug_a[56:64, c0:c1] = qe
                q_aug_b[56:64, c0:c1] = qe
                ph_g = _phase_jnp(ab0[2:3, :], ab0[3:4, :])
                age_g = ab0[7:8, :] - ab0[2:3, :]
                age_bin_g = (
                    (age_g >= 5).astype(jnp.int32)
                    + (age_g >= 9).astype(jnp.int32)
                    + (age_g >= 17).astype(jnp.int32)
                )
                ph_chunks.append(ph_g)
                age_chunks.append(age_bin_g)
                if c0 < s8:
                    rows = min(128, s8 - c0)
                    kv_col_buf[c0 : c0 + rows, :] = _broadcast_col_from_row(ab0[6:7, :])[0:rows, :]

            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=gemm_prec,
                preferred_element_type=jnp.float32,
            )

            for k0, k1 in k_strips:
                if k1 <= EPS_FIXED:
                    continue
                sc = k0 // 128
                sc0 = sc * 128
                sc1 = sc0 + 128
                r_lo = k0 - sc0
                r_hi = k1 - sc0
                kr = k1 - k0
                ek0 = k0 - 32
                ek1 = k1 - 32
                ab0_k = attr_ref[pi, g_slot, 0:8, sc0:sc1]
                ak2_c = _broadcast_col_from_row(ab0_k[2:3, :])[r_lo:r_hi, :]
                ph_c = _broadcast_col_from_row(ph_chunks[sc])[r_lo:r_hi, :]
                ak5_c = _broadcast_col_from_row(ab0_k[5:6, :])[r_lo:r_hi, :]
                for qc in (0, 1):
                    qc0 = qc * 128
                    qc1 = qc0 + 128
                    ab0_q = attr_ref[pi, g_slot, 0:8, qc0:qc1]
                    qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1) + jnp.int32(qc0)
                    d4i, evi = _compute_ev_d4x_strip(
                        ak2_c, ph_c, ak5_c, ab0_q, qpos_2d, k0, s_len, s_len, True
                    )
                    d4x_idx_buf[ek0:ek1, qc0:qc1] = d4i
                    assert evi is not None
                    ev_idx_buf[ek0:ek1, qc0:qc1] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qm[0:16, :] = qkv_buf[h * 16 : (h + 1) * 16, :]
                qm[16:56, :] = eq_buf[h * 40 : (h + 1) * 40, :]
                km[0:16, :] = qkv_buf[128 + h * 16 : 128 + (h + 1) * 16, :]
                for sc in (0, 1):
                    c0 = sc * 128
                    c1 = c0 + 128
                    km[56:64, c0:c1] = _build_k_extra8(
                        ak1_chunks[sc], ph_chunks[sc], age_chunks[sc], c0, s_len, True, rt_ref, h
                    )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_aug_a, q_aug_a, h0)
                _fill_kq(k_aug_b, q_aug_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_aug_a[...],
                    q_aug_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_aug_b[...],
                    q_aug_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, h in ((s_buf_a, p_buf_a, h0), (s_buf_b, p_buf_b, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    for qc in (0, 1):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[pi, g_slot, 0:8, qc0:qc1]
                        ab1_q = attr_ref[pi, g_slot, 8:16, qc0:qc1]
                        qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(qc0)
                        seat8 = _build_seat_bias_8(ab0_q, ab1_q, qpos1, s_len, True, rt_ref, h)
                        _softmax_epilogue_strip(
                            sb,
                            pb,
                            0,
                            qc0,
                            kv_col_buf,
                            None,
                            t56_h,
                            seat8,
                            d4x_idx_buf,
                            ev_idx_buf,
                            None,
                            qc0,
                            k_strips,
                            has_events=True,
                            has_ev_q=True,
                            use_exact_softmax=use_exact,
                        )
                o_dst[h0 * 16 : (h0 + 1) * 16, :] = lax.dot_general(
                    qkv_buf[256 + h0 * 16 : 256 + (h0 + 1) * 16, :],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )
                o_dst[h1 * 16 : (h1 + 1) * 16, :] = lax.dot_general(
                    qkv_buf[256 + h1 * 16 : 256 + (h1 + 1) * 16, :],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=gemm_prec,
                    preferred_element_type=jnp.float32,
                )

        def _pair_body(pi: Any, _: Any) -> None:
            h_a[...] = h_ref[pi, 0, :, :]
            h_b[...] = h_ref[pi, 1, :, :]
            _rmsnorm_256_vmem(h_a, x_a, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_a[...] = _gemm_pallas(w_qkv_ref[...], x_a[...], use_bf16=use_bf16, prec=gemm_prec)
            _rmsnorm_256_vmem(h_b, x_b, vec_ref, _EOFF_ATTN_NORM, 256)
            qkv_b_buf[...] = _gemm_pallas(
                w_qkv_ref[...], x_b[...], use_bf16=use_bf16, prec=gemm_prec
            )
            _add_bias_2d_vmem(qkv_a, vec_ref, _EOFF_Q_B, 384, 256)
            _add_bias_2d_vmem(qkv_b_buf, vec_ref, _EOFF_Q_B, 384, 256)

            _run_attn_1g(pi, 0, qkv_a, o_a)
            _run_attn_1g(pi, 1, qkv_b_buf, o_b)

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
            h_out_ref[pi, 0, :, :] = h_a[...]
            h_out_ref[pi, 1, :, :] = h_b[...]

        lax.fori_loop(0, eff_p, _pair_body, None)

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
        pltpu.VMEM((128, s128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, s128), jnp.float32),  # eq_buf
        pltpu.VMEM((64, s128), jnp.float32),  # q_aug_a
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_a
        pltpu.VMEM((s128, s128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, s128), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, s128), jnp.float32),  # q_aug_b
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_b
        pltpu.VMEM((s128, s128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, s128), jnp.float32),  # p_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, s128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, s128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_p = pl.pallas_call(
        _kernel,
        name=f"eps_enc0_long_s{s_len}_ep{eff_p}",
        out_shape=jax.ShapeDtypeStruct((n_pairs, 2, EPS_HIDDEN, s128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_p, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_p, 2, 16, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((384, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_ATTN_DIM), lambda i: (0, 0)),
            pl.BlockSpec((EPS_FFN, EPS_HIDDEN), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HIDDEN, EPS_FFN), lambda i: (0, 0)),
            pl.BlockSpec((int(vec_t.shape[0]), 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_p, 2, EPS_HIDDEN, s128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=40,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(h_p, attr_p, w_qkv_t, w_out_t, w_up_t, w_down_t, vec_t, m40_all, t56_tbl, rt_smem)
    return out_p.reshape(b_pad, EPS_HIDDEN, s128)
