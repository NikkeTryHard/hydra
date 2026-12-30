"""2-game dual-MXU relational self-attention Pallas kernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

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


def _eps_rel_self_attn_2g_pallas(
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
    """Regime 2 (`64 < Q <= 128, S <= 128`): 2-game x 2-head exact `[256, 256, 256]` Dual-MXU."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s8 = _align_up(s_len, 8)
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    b_pad = _align_up(bsz, 2)
    n_sp = b_pad // 2
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_sp = _choose_bt(n_sp, max(1, bt // 2))
    else:
        eff_sp = _choose_bt(n_sp, 4)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    q_sp = _pack_qkv_heads(_pad_b(q), 128, scale=0.25).reshape(
        n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128
    )
    k_sp = _pack_qkv_heads(_pad_b(k), 128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128)
    v_sp = _pack_qkv_heads(_pad_b(v), 128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128)
    attr_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), 128).reshape(n_sp, 2, 16, 128)

    m40_all, t56_tbl, rt_smem = _pack_rel_bias_tables(rel_table)

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        attr_ref,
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

        def _sp_body(sp: Any, _: Any) -> None:
            ab0_a = attr_ref[sp, 0, 0:8, :]
            ab1_a = attr_ref[sp, 0, 8:16, :]
            ab0_b = attr_ref[sp, 1, 0:8, :]
            ab1_b = attr_ref[sp, 1, 8:16, :]

            uk_a = _build_u40_chunk(ab0_a[0:1, :], ab0_a[1:2, :])
            uk_b = _build_u40_chunk(ab0_b[0:1, :], ab0_b[1:2, :])
            uq_buf[0:40, 0:128] = uk_a
            uq_buf[0:40, 128:256] = uk_b
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            qe_a = _build_q_extra8(ab0_a, q_pos1, q_len)
            qe_b = _build_q_extra8(ab0_b, q_pos1, q_len)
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
                    ak5_c = _broadcast_col_from_row(ab0_g[5:6, :])[32:s8, :] if has_ev_q else None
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
                            None if ak5_c is None else ak5_c[ek0:ek1, :],
                            ab0_g,
                            qpos_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[gi, ek0:ek1, :] = d4i
                        if evi is not None:
                            ev_idx_buf[gi, ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h0: int, h1: int) -> None:
                qm[0:16, 0:128] = q_ref[sp, 0, h0, :, :]
                qm[16:56, 0:128] = eq_buf[h0 * 40 : (h0 + 1) * 40, 0:128]
                qm[64:80, 0:128] = q_ref[sp, 0, h1, :, :]
                qm[80:120, 0:128] = eq_buf[h1 * 40 : (h1 + 1) * 40, 0:128]
                qm[128:144, 128:256] = q_ref[sp, 1, h0, :, :]
                qm[144:184, 128:256] = eq_buf[h0 * 40 : (h0 + 1) * 40, 128:256]
                qm[192:208, 128:256] = q_ref[sp, 1, h1, :, :]
                qm[208:248, 128:256] = eq_buf[h1 * 40 : (h1 + 1) * 40, 128:256]

                km[0:16, 0:128] = k_ref[sp, 0, h0, :, :]
                km[56:64, 0:128] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h0
                )
                km[64:80, 128:256] = k_ref[sp, 0, h1, :, :]
                km[120:128, 128:256] = _build_k_extra8(
                    ab1_a, ph_a, age_bin_a, 0, s_len, has_events, rt_ref, h1
                )
                km[128:144, 0:128] = k_ref[sp, 1, h0, :, :]
                km[184:192, 0:128] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h0
                )
                km[192:208, 128:256] = k_ref[sp, 1, h1, :, :]
                km[248:256, 128:256] = _build_k_extra8(
                    ab1_b, ph_b, age_bin_b, 0, s_len, has_events, rt_ref, h1
                )

            def _run_softmax_and_v(sb: Any, pb: Any, vm: Any, h0: int, h1: int) -> None:
                for h_off, h in ((0, h0), (128, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    sb_a = _build_seat_bias_8(ab0_a, ab1_a, q_pos1, q_len, has_ev_q, rt_ref, h)
                    sb_b = _build_seat_bias_8(ab0_b, ab1_b, q_pos1, q_len, has_ev_q, rt_ref, h)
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
                        sb_b,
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
                vm[16:32, 128:256] = v_ref[sp, 0, h1, :, :]
                vm[32:48, 0:128] = v_ref[sp, 1, h0, :, :]
                vm[48:64, 128:256] = v_ref[sp, 1, h1, :, :]

            def _store_o(ob: Any, h0: int, h1: int) -> None:
                out_ref[sp, 0, h0, :, :] = ob[0:16, 0:128]
                out_ref[sp, 0, h1, :, :] = ob[16:32, 0:128]
                out_ref[sp, 1, h0, :, :] = ob[32:48, 128:256]
                out_ref[sp, 1, h1, :, :] = ob[48:64, 128:256]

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
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_2g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, 16, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec(
            (eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0, 0)
        ),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_sp, m40_all, t56_tbl, rt_smem)
    out_h = out_sp.reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 128)
    return _unpack_out_heads(out_h[:bsz], q_len)
