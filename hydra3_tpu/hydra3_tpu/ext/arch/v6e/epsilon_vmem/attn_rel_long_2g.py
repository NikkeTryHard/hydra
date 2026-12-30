"""Long-sequence 2-game dual-MXU relational self-attention Pallas kernel."""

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


def _eps_rel_self_attn_long_2g_pallas(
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
    """Regime 3a (`Q <= 64, S > 128`, e.g. `q39_s151`): 2-game packed + Dual-Head A/B ping-pong."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    s_chunks = s128 // 128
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
        eff_sp = _choose_bt(n_sp, 2)
    n_tiles = n_sp // eff_sp

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    q_h = _pack_qkv_heads(_pad_b(q), 64, scale=0.25)
    q_sp = jnp.transpose(
        q_h.reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, 64), (0, 2, 3, 1, 4)
    ).reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 128)
    k_sp = _pack_qkv_heads(_pad_b(k), s128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128)
    v_sp = _pack_qkv_heads(_pad_b(v), s128).reshape(n_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128)
    attr_k_sp = _pack_attr_16(_pad_b(rel_attr), _pad_b(k_valid), s128).reshape(n_sp, 2, 16, s128)
    attr_q_64 = jnp.pad(attr_k_sp[:, :, :, :q_len], ((0, 0), (0, 0), (0, 0), (0, 64 - q_len)))
    attr_q_sp = jnp.transpose(attr_q_64, (0, 2, 1, 3)).reshape(n_sp, 16, 128)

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
        t56_all = t56_ref[...]
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c8 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        col1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1)
        local_q1 = jnp.where(col1 < jnp.int32(64), col1, col1 - jnp.int32(64))

        uq_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.float32)
        if s8 < s128:
            zt = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            p_buf_a[s8:s128, :] = zt
            p_buf_b[s8:s128, :] = zt

        def _sp_body(sp: Any, _: Any) -> None:
            aq0 = aq_ref[sp, 0:8, :]
            aq1 = aq_ref[sp, 8:16, :]
            uq_buf[0:40, :] = _build_u40_chunk(aq0[0:1, :], aq0[1:2, :])
            eq_buf[...] = lax.dot_general(
                m40_ref[...],
                uq_buf[...],
                (((1,), (0,)), ((), ())),
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            qe = _build_q_extra8(aq0, local_q1, q_len)
            qe_g0 = jnp.where(iota_c8 < jnp.int32(64), qe, jnp.float32(0.0))
            qe_g1 = jnp.where(iota_c8 >= jnp.int32(64), qe, jnp.float32(0.0))
            for qm in (q_mat_a, q_mat_b):
                qm[56:64, :] = qe_g0
                qm[120:128, :] = qe_g1

            ph_chunks: list[list[jax.Array]] = [[], []]
            age_chunks: list[list[jax.Array]] = [[], []]
            ak1_chunks: list[list[jax.Array]] = [[], []]
            for gi, r_k in ((0, 0), (1, 64)):
                for sc in range(s_chunks):
                    c0 = sc * 128
                    c1 = c0 + 128
                    ab0 = ak_ref[sp, gi, 0:8, c0:c1]
                    ab1 = ak_ref[sp, gi, 8:16, c0:c1]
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
                ab0_0 = ak_ref[sp, 0, 0:8, c0:c1]
                ab0_1 = ak_ref[sp, 1, 0:8, c0:c1]
                iota_k = lax.broadcasted_iota(jnp.int32, (kr, 128), 1)
                kv_col_buf[k0:k1, :] = jnp.where(
                    iota_k < jnp.int32(64),
                    _broadcast_col_from_row(ab0_0[6:7, :])[r_lo:r_hi, :],
                    _broadcast_col_from_row(ab0_1[6:7, :])[r_lo:r_hi, :],
                )
                if has_events and k1 > EPS_FIXED:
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
                    ak5_pair = None
                    if has_ev_q:
                        ak5_pair = jnp.where(
                            iota_k < jnp.int32(64),
                            _broadcast_col_from_row(ab0_0[5:6, :])[r_lo:r_hi, :],
                            _broadcast_col_from_row(ab0_1[5:6, :])[r_lo:r_hi, :],
                        )
                    qloc_2d = jnp.where(iota_k < jnp.int32(64), iota_k, iota_k - jnp.int32(64))
                    d4i, evi = _compute_ev_d4x_strip(
                        ak2_pair,
                        ph_pair,
                        ak5_pair,
                        aq0,
                        qloc_2d,
                        k0,
                        q_len,
                        s_len,
                        has_ev_q,
                    )
                    d4x_idx_buf[ek0:ek1, :] = d4i
                    if evi is not None:
                        ev_idx_buf[ek0:ek1, :] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qh = q_ref[sp, h, :, :]
                eqh = eq_buf[h * 40 : (h + 1) * 40, :]
                qm[0:16, :] = jnp.where(iota_c16 < jnp.int32(64), qh, jnp.float32(0.0))
                qm[16:56, :] = jnp.where(iota_c40 < jnp.int32(64), eqh, jnp.float32(0.0))
                qm[64:80, :] = jnp.where(iota_c16 >= jnp.int32(64), qh, jnp.float32(0.0))
                qm[80:120, :] = jnp.where(iota_c40 >= jnp.int32(64), eqh, jnp.float32(0.0))
                for gi, r_k in ((0, 0), (1, 64)):
                    km[r_k : r_k + 16, :] = k_ref[sp, gi, h, :, :]
                    for sc in range(s_chunks):
                        c0 = sc * 128
                        c1 = c0 + 128
                        km[r_k + 56 : r_k + 64, c0:c1] = _build_k_extra8(
                            ak1_chunks[gi][sc],
                            ph_chunks[gi][sc],
                            age_chunks[gi][sc],
                            c0,
                            s_len,
                            has_events,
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
                for sb, pb, vm, h in (
                    (s_buf_a, p_buf_a, v_mat_a, h0),
                    (s_buf_b, p_buf_b, v_mat_b, h1),
                ):
                    t56_h = t56_all[h : h + 1, :]
                    seat8 = _build_seat_bias_8(aq0, aq1, local_q1, q_len, has_ev_q, rt_ref, h)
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
                        has_events=has_events,
                        has_ev_q=has_ev_q,
                        use_exact_softmax=use_exact,
                    )
                    vm[0:16, :] = v_ref[sp, 0, h, :, :]
                    vm[16:32, :] = v_ref[sp, 1, h, :, :]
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
                out_ref[sp, h0, :, :] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_a[0:16, :], o_buf_a[16:32, :]
                )
                out_ref[sp, h1, :, :] = jnp.where(
                    iota_c16 < jnp.int32(64), o_buf_b[0:16, :], o_buf_b[16:32, :]
                )

        lax.fori_loop(0, eff_sp, _sp_body, None)

    scratch_shapes = (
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
    out_sp = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_l2g_q{q_len}_s{s_len}_sp{eff_sp}",
        out_shape=jax.ShapeDtypeStruct((n_sp, EPS_HEADS, EPS_HEAD_DIM, 128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 2, 16, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_sp, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_sp, EPS_HEADS, EPS_HEAD_DIM, 128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_sp, k_sp, v_sp, attr_k_sp, attr_q_sp, m40_all, t56_tbl, rt_smem)
    out_2 = jnp.transpose(
        out_sp.reshape(n_sp, EPS_HEADS, EPS_HEAD_DIM, 2, 64), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, 64)
    return _unpack_out_heads(out_2[:bsz], q_len)
