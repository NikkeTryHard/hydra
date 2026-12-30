"""Long-sequence 1-game and code-based relational self-attention Pallas kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    _LOG2E,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    EPS_REL_VOCAB,
    _align_up,
    _choose_bt,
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
    _pack_attr_16,
    _pack_qkv_heads,
    _pack_rel_bias_tables,
    _softmax_epilogue_strip,
    _unpack_out_heads,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _eps_rel_self_attn_long_1g_pallas(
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
    """Regime 3b (`Q > 64, S > 128`, e.g. `q151_s151`): 64-row K/Q_aug + Dual-Head A/B ping-pong."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    q128 = _align_up(q_len, 128)
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    q_chunks = q128 // 128
    s_chunks = s128 // 128
    ev_rows = max(8, s8 - 32)
    has_events = s_len > EPS_FIXED
    has_ev_q = q_len > EPS_FIXED
    k_strips = _make_k_strips(s8)

    eff_bt = _choose_bt(bsz, 4) if bt is None else int(bt)
    if eff_bt <= 0 or bsz % eff_bt != 0:
        raise ValueError(f"eps_rel_self_attn_pallas: B={bsz} not divisible by bt={eff_bt}")
    n_tiles = bsz // eff_bt

    q_h_all = _pack_qkv_heads(q, q128, scale=0.25)
    k_h_all = _pack_qkv_heads(k, s128)
    v_h_all = _pack_qkv_heads(v, s128)
    attr_all = _pack_attr_16(rel_attr, k_valid, s128)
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
        use_exact = attn_prec == lax.Precision.HIGHEST
        t56_all = t56_ref[...]
        z88_128 = jnp.zeros((88, 128), dtype=jnp.float32)

        for qc in range(q_chunks):
            uq_buf[40:128, qc * 128 : (qc + 1) * 128] = z88_128
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in range(q_chunks):
                p_buf_a[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail
                p_buf_b[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _game_body(g: Any, _: Any) -> None:
            ph_chunks: list[jax.Array] = []
            age_chunks: list[jax.Array] = []
            ak1_chunks: list[jax.Array] = []
            for sc in range(s_chunks):
                c0 = sc * 128
                c1 = c0 + 128
                ab0 = attr_ref[g, 0:8, c0:c1]
                ab1 = attr_ref[g, 8:16, c0:c1]
                ak1_chunks.append(ab1)
                u40_s = _build_u40_chunk(ab0[0:1, :], ab0[1:2, :])
                k_aug_a[16:56, c0:c1] = u40_s
                k_aug_b[16:56, c0:c1] = u40_s
                if sc < q_chunks:
                    uq_buf[0:40, c0:c1] = u40_s
                    qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(c0)
                    qe = _build_q_extra8(ab0, qpos1, q_len)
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
                precision=attn_prec,
                preferred_element_type=jnp.float32,
            )

            if has_events:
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
                    ab0_k = attr_ref[g, 0:8, sc0:sc1]
                    ak2_c = _broadcast_col_from_row(ab0_k[2:3, :])[r_lo:r_hi, :]
                    ph_c = _broadcast_col_from_row(ph_chunks[sc])[r_lo:r_hi, :]
                    ak5_c = (
                        _broadcast_col_from_row(ab0_k[5:6, :])[r_lo:r_hi, :] if has_ev_q else None
                    )
                    for qc in range(q_chunks):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[g, 0:8, qc0:qc1]
                        qpos_2d = lax.broadcasted_iota(jnp.int32, (kr, 128), 1) + jnp.int32(qc0)
                        d4i, evi = _compute_ev_d4x_strip(
                            ak2_c,
                            ph_c,
                            ak5_c,
                            ab0_q,
                            qpos_2d,
                            k0,
                            q_len,
                            s_len,
                            has_ev_q,
                        )
                        d4x_idx_buf[ek0:ek1, qc0:qc1] = d4i
                        if evi is not None:
                            ev_idx_buf[ek0:ek1, qc0:qc1] = evi

            def _fill_kq(km: Any, qm: Any, h: int) -> None:
                qm[0:16, :] = q_ref[g, h, :, :]
                qm[16:56, :] = eq_buf[h * 40 : (h + 1) * 40, :]
                km[0:16, :] = k_ref[g, h, :, :]
                for sc in range(s_chunks):
                    c0 = sc * 128
                    c1 = c0 + 128
                    km[56:64, c0:c1] = _build_k_extra8(
                        ak1_chunks[sc],
                        ph_chunks[sc],
                        age_chunks[sc],
                        c0,
                        s_len,
                        has_events,
                        rt_ref,
                        h,
                    )

            for h0, h1 in ((0, 1), (2, 3), (4, 5), (6, 7)):
                _fill_kq(k_aug_a, q_aug_a, h0)
                _fill_kq(k_aug_b, q_aug_b, h1)
                s_buf_a[...] = lax.dot_general(
                    k_aug_a[...],
                    q_aug_a[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                s_buf_b[...] = lax.dot_general(
                    k_aug_b[...],
                    q_aug_b[...],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                for sb, pb, h in ((s_buf_a, p_buf_a, h0), (s_buf_b, p_buf_b, h1)):
                    t56_h = t56_all[h : h + 1, :]
                    for qc in range(q_chunks):
                        qc0 = qc * 128
                        qc1 = qc0 + 128
                        ab0_q = attr_ref[g, 0:8, qc0:qc1]
                        ab1_q = attr_ref[g, 8:16, qc0:qc1]
                        qpos1 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) + jnp.int32(qc0)
                        seat8 = _build_seat_bias_8(ab0_q, ab1_q, qpos1, q_len, has_ev_q, rt_ref, h)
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
                            has_events=has_events,
                            has_ev_q=has_ev_q,
                            use_exact_softmax=use_exact,
                        )
                out_ref[g, h0, :, :] = lax.dot_general(
                    v_ref[g, h0, :, :],
                    p_buf_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                out_ref[g, h1, :, :] = lax.dot_general(
                    v_ref[g, h1, :, :],
                    p_buf_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )

        lax.fori_loop(0, eff_bt, _game_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, q128), jnp.float32),  # uq_buf
        pltpu.VMEM((EPS_HEADS * 40, q128), jnp.float32),  # eq_buf
        pltpu.VMEM((64, q128), jnp.float32),  # q_aug_a
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_a
        pltpu.VMEM((s128, q128), jnp.float32),  # s_buf_a
        pltpu.VMEM((s128, q128), jnp.float32),  # p_buf_a
        pltpu.VMEM((64, q128), jnp.float32),  # q_aug_b
        pltpu.VMEM((64, s128), jnp.float32),  # k_aug_b
        pltpu.VMEM((s128, q128), jnp.float32),  # s_buf_b
        pltpu.VMEM((s128, q128), jnp.float32),  # p_buf_b
        pltpu.VMEM((s8, 128), jnp.int32),  # kv_col_buf
        pltpu.VMEM((ev_rows, q128), jnp.int32),  # d4x_idx_buf
        pltpu.VMEM((ev_rows, q128), jnp.int32),  # ev_idx_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_h = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_l1g_q{q_len}_s{s_len}_bt{eff_bt}",
        out_shape=jax.ShapeDtypeStruct((bsz, EPS_HEADS, EPS_HEAD_DIM, q128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, 16, s128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS * 40, 128), lambda i: (0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_specs=pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_h_all, k_h_all, v_h_all, attr_all, m40_all, t56_tbl, rt_smem)
    return _unpack_out_heads(out_h, q_len)


def _eps_rel_self_attn_codes_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rel_codes: jax.Array,
    k_valid: jax.Array,
    rel_table: jax.Array,
    *,
    attn_prec: lax.Precision,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-resident fused `RelBias(rel_codes) + RelSelfAttn` legacy fallback (0 HBM rb/rel_oh)."""
    bsz, q_len, _ = q.shape
    s_len = int(k.shape[1])
    q128 = _align_up(q_len, 128)
    s128 = _align_up(s_len, 128)
    s8 = _align_up(s_len, 8)
    q_chunks = q128 // 128
    eff_bt = _choose_bt(bsz, 8) if bt is None else int(bt)
    if eff_bt <= 0 or bsz % eff_bt != 0:
        raise ValueError(f"eps_rel_self_attn_codes_pallas: B={bsz} not divisible by bt={eff_bt}")
    n_tiles = bsz // eff_bt
    k_strips = _make_k_strips(s8)

    q_h_all = _pack_qkv_heads(q, q128, scale=0.25)
    k_h_all = _pack_qkv_heads(k, s128)
    v_h_all = _pack_qkv_heads(v, s128)

    w0 = rel_codes[..., 0].astype(jnp.uint16).astype(jnp.uint32)
    w1 = rel_codes[..., 1].astype(jnp.uint16).astype(jnp.uint32)
    rc_t = jnp.swapaxes(jnp.bitwise_or(w0, w1 << jnp.uint32(16)), 1, 2)
    rc_pad = jnp.pad(
        rc_t,
        ((0, 0), (0, s8 - s_len), (0, q128 - q_len)),
        constant_values=jnp.uint32(0),
    )

    kv_pad = jnp.pad(
        k_valid.astype(jnp.int32),
        ((0, 0), (0, s8 - s_len)),
        constant_values=jnp.int32(0),
    )
    kv_col_all = jnp.broadcast_to(kv_pad[:, :, None], (bsz, s8, 128))

    rt_pad = jnp.pad(
        rel_table.astype(jnp.float32).T,
        ((0, 0), (0, 128 - EPS_REL_VOCAB)),
        constant_values=jnp.float32(0.0),
    )

    def _kernel(
        q_ref,
        k_ref,
        v_ref,
        rc_ref,
        kv_ref,
        rt_ref,
        out_ref,
        s_buf,
        p_buf,
    ) -> None:
        neg_inf = jnp.float32(-1.0e30)
        log2e = jnp.float32(_LOG2E)
        use_exact_softmax = attn_prec == lax.Precision.HIGHEST
        rt_all = rt_ref[...]
        if s8 < s128:
            z_tail = jnp.zeros((s128 - s8, 128), dtype=jnp.float32)
            for qc in range(q_chunks):
                p_buf[s8:s128, qc * 128 : (qc + 1) * 128] = z_tail

        def _game_body(g: Any, _: Any) -> None:
            for h in range(EPS_HEADS):
                rt_h = rt_all[h : h + 1, :]
                s_buf[...] = lax.dot_general(
                    k_ref[g, h, :, :],
                    q_ref[g, h, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                for qc in range(q_chunks):
                    c0 = qc * 128
                    c1 = c0 + 128
                    mx = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)
                    for k0, k1 in k_strips:
                        kr = k1 - k0
                        tbl = jnp.broadcast_to(rt_h, (kr, 128))
                        pk = rc_ref[g, k0:k1, c0:c1]
                        mask15 = jnp.uint32(0xF)
                        rb = _vperm_axis1(tbl, jnp.bitwise_and(pk, mask15).astype(jnp.int32))
                        for slot in range(1, 7):
                            nib = jnp.bitwise_and(pk >> jnp.uint32(4 * slot), mask15).astype(
                                jnp.int32
                            )
                            rb = rb + _vperm_axis1(tbl, nib + jnp.int32(16 * slot))
                        st = s_buf[k0:k1, c0:c1] + rb
                        st = jnp.where(kv_ref[g, k0:k1, :] > 0, st, neg_inf)
                        s_buf[k0:k1, c0:c1] = st
                        mx = jnp.maximum(mx, jnp.max(st, axis=0, keepdims=True))

                    sm = jnp.zeros((1, 128), dtype=jnp.float32)
                    for k0, k1 in k_strips:
                        st = s_buf[k0:k1, c0:c1]
                        e = jnp.exp(st - mx) if use_exact_softmax else jnp.exp2((st - mx) * log2e)
                        p_buf[k0:k1, c0:c1] = e
                        sm = sm + jnp.sum(e, axis=0, keepdims=True)

                    if use_exact_softmax:
                        for k0, k1 in k_strips:
                            p_buf[k0:k1, c0:c1] = p_buf[k0:k1, c0:c1] / sm
                    else:
                        inv_sm = lax.reciprocal(sm)
                        for k0, k1 in k_strips:
                            p_buf[k0:k1, c0:c1] = p_buf[k0:k1, c0:c1] * inv_sm

                out_ref[g, h, :, :] = lax.dot_general(
                    v_ref[g, h, :, :],
                    p_buf[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )

        lax.fori_loop(0, eff_bt, _game_body, None)

    scratch_shapes = (
        pltpu.VMEM((s128, q128), jnp.float32),
        pltpu.VMEM((s128, q128), jnp.float32),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_h = pl.pallas_call(
        _kernel,
        name=f"eps_rel_self_attn_codes_q{q_len}_s{s_len}_bt{eff_bt}",
        out_shape=jax.ShapeDtypeStruct((bsz, EPS_HEADS, EPS_HEAD_DIM, q128), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, s128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_bt, s8, q128), lambda i: (i, 0, 0)),
            pl.BlockSpec((eff_bt, s8, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((EPS_HEADS, 128), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((eff_bt, EPS_HEADS, EPS_HEAD_DIM, q128), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_h_all, k_h_all, v_h_all, rc_pad, kv_col_all, rt_pad)
    return _unpack_out_heads(out_h, q_len)
