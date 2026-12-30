from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_fwd_eg import _run_dual256_fwd_active_eg
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_fwd_res import _run_dual256_fwd_active_res
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _T_CHUNK,
    _T_TOTAL,
    _gru_fused_fwd_vpu_cohort,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256FwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)


def _make_dual256_fwd_run_active_tile(refs: Dual256FwdRefs) -> Any:
    ab_buf = refs.ab_buf
    ab_rows = refs.ab_rows
    bh_ref = refs.bh_ref
    bt = refs.bt
    bx_ref = refs.bx_ref
    c1_hist = refs.c1_hist
    c1_stripe_buf = refs.c1_stripe_buf
    c2_chunk_buf = refs.c2_chunk_buf
    dot_kw = refs.dot_kw
    dw1b_ref = refs.dw1b_ref
    dw1w_ref = refs.dw1w_ref
    dw2b_ref = refs.dw2b_ref
    dw2w_ref = refs.dw2w_ref
    emb_ref = refs.emb_ref
    ev_ref = refs.ev_ref
    ev_tb_buf = refs.ev_tb_buf
    h_carry_a = refs.h_carry_a
    h_carry_b = refs.h_carry_b
    h_cur_m_a = refs.h_cur_m_a
    h_cur_m_b = refs.h_cur_m_b
    h_stage = refs.h_stage
    h_target = refs.h_target
    half_bt = refs.half_bt
    hp_buf = refs.hp_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_act_chunks = refs.n_act_chunks
    n_chunks = refs.n_chunks
    oh128_chunk_buf = refs.oh128_chunk_buf
    retro_residual = refs.retro_residual
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    u_a_buf = refs.u_a_buf
    u_b_buf = refs.u_b_buf
    wh_ref = refs.wh_ref
    wout_ref = refs.wout_ref
    wx_ref = refs.wx_ref
    x0_chunk_buf = refs.x0_chunk_buf
    x0_hist = refs.x0_hist
    xg_a_buf = refs.xg_a_buf
    xg_b_buf = refs.xg_b_buf
    z_m = refs.z_m
    z_step = refs.z_step

    @pl.when(n_act_chunks > 0)
    def _run_active_tile():
        for c0 in range(0, bt, 128):
            ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
        b1 = dw1b_ref[...][0:1, :]
        w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
        b2 = dw2b_ref[...][0:1, :]
        wx = wx_ref[...]
        wh = wh_ref[...]
        bx_r1 = bx_ref[:, 0:128][0:1, :]
        bx_z1 = bx_ref[:, 128:256][0:1, :]
        bx_n1 = bx_ref[:, 256:384][0:1, :]
        bh_r1 = bh_ref[:, 0:128][0:1, :]
        bh_z1 = bh_ref[:, 128:256][0:1, :]
        bh_n1 = bh_ref[:, 256:384][0:1, :]
        b_r1 = bx_r1 + bh_r1
        b_z1 = bx_z1 + bh_z1
        wout = wout_ref[...]
        oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

        for j in range(4):
            _zero_2d_tiled(x0_hist.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(c1_hist.at[j], bt, 128, jnp.float32)
        _zero_2d_tiled(h_carry_a, half_bt, 128, jnp.float32)
        _zero_2d_tiled(h_carry_b, half_bt, 128, jnp.float32)
        _zero_2d_tiled(h_cur_m_a, half_bt, 128, mat_dtype)
        _zero_2d_tiled(h_cur_m_b, half_bt, 128, mat_dtype)
        _zero_2d_tiled(u_a_buf, half_bt, 384, jnp.float32)

        def _chunk_fwd_body(ci, _):
            t_base = ci * _T_CHUNK
            for c_off, xg_dst in ((0, xg_a_buf), (half_bt, xg_b_buf)):
                _unpack_oh128_chunk_into(
                    ev_tb_buf,
                    oh128_chunk_buf,
                    t_base,
                    0,
                    oh_shift,
                    oh_mask,
                    oh_target,
                    bt=half_bt,
                    mat_dtype=mat_dtype,
                    col_base=c_off,
                )
                for h4 in (0, 4):
                    x0_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                        oh128_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :],
                        emb_128_v,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

                def _conv_fwd_stripe(si, _, _c_off=c_off):
                    r0 = si * 32
                    s_b = pl.ds(_c_off + r0, 32)
                    x_m4 = x0_hist[0, s_b, :]
                    x_m3 = x0_hist[1, s_b, :]
                    x_m2 = x0_hist[2, s_b, :]
                    x_m1 = x0_hist[3, s_b, :]
                    for k in range(_T_CHUNK):
                        x_k = x0_chunk_buf[pl.ds(k * half_bt + r0, 32), :]
                        p1_k = b1 + x_m4 * w1[0]
                        p1_k = p1_k + x_m3 * w1[1]
                        p1_k = p1_k + x_m2 * w1[2]
                        p1_k = p1_k + x_m1 * w1[3]
                        p1_k = p1_k + x_k * w1[4]
                        c1_stripe_buf[k, :, :] = jax.nn.silu(p1_k)
                        x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                    x0_hist[0, s_b, :] = x_m4
                    x0_hist[1, s_b, :] = x_m3
                    x0_hist[2, s_b, :] = x_m2
                    x0_hist[3, s_b, :] = x_m1

                    c1_m4 = c1_hist[0, s_b, :]
                    c1_m3 = c1_hist[1, s_b, :]
                    c1_m2 = c1_hist[2, s_b, :]
                    c1_m1 = c1_hist[3, s_b, :]
                    lens_s = lens_ref[s_b, :]
                    for k in range(_T_CHUNK):
                        t_abs = t_base + k
                        c1_k = c1_stripe_buf[k, :, :]
                        p2_k = b2 + c1_m4 * w2[0]
                        p2_k = p2_k + c1_m3 * w2[1]
                        p2_k = p2_k + c1_m2 * w2[2]
                        p2_k = p2_k + c1_m1 * w2[3]
                        p2_k = p2_k + c1_k * w2[4]
                        c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                        c2_chunk_buf[pl.ds(k * half_bt + r0, 32), :] = c2_k.astype(mat_dtype)
                        c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
                    c1_hist[0, s_b, :] = c1_m4
                    c1_hist[1, s_b, :] = c1_m3
                    c1_hist[2, s_b, :] = c1_m2
                    c1_hist[3, s_b, :] = c1_m1

                lax.fori_loop(0, half_bt // 32, _conv_fwd_stripe, None)

                for h4 in (0, 4):
                    xg_dst[pl.ds(h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                        c2_chunk_buf[pl.ds(h4 * half_bt, 4 * half_bt), :],
                        wx,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

            def _dual256_gru_step(k: Any) -> None:
                t_abs = t_base + k
                u_b_buf[...] = lax.dot_general(
                    h_cur_m_b[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                )
                _gru_fused_fwd_vpu_cohort(
                    xg_a_buf,
                    u_a_buf,
                    h_carry_a,
                    h_cur_m_a,
                    h_target,
                    lens_ref,
                    b_r1,
                    b_z1,
                    bh_n1,
                    bx_n1,
                    k=k,
                    t_abs=t_abs,
                    c_off=0,
                    half_bt=half_bt,
                    mat_dtype=mat_dtype,
                )
                u_a_buf[...] = lax.dot_general(
                    h_cur_m_a[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                )
                _gru_fused_fwd_vpu_cohort(
                    xg_b_buf,
                    u_b_buf,
                    h_carry_b,
                    h_cur_m_b,
                    h_target,
                    lens_ref,
                    b_r1,
                    b_z1,
                    bh_n1,
                    bx_n1,
                    k=k,
                    t_abs=t_abs,
                    c_off=half_bt,
                    half_bt=half_bt,
                    mat_dtype=mat_dtype,
                )

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _gru_full8():
                for k in range(_T_CHUNK):
                    _dual256_gru_step(k)

            @pl.when(t_base + _T_CHUNK > max_len)
            def _gru_tail():
                rem_steps = max_len - t_base

                def _tail_step(k, _):
                    _dual256_gru_step(k)

                lax.fori_loop(0, rem_steps, _tail_step, None)

                def _zero_tail_step(k, _):
                    t_abs = t_base + k
                    for r0 in range(0, bt, z_step):
                        h_target[t_abs, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_step, None)

        lax.fori_loop(0, n_act_chunks, _chunk_fwd_body, None)

        def _zero_h_chunk_body(ci, _):
            t_base = ci * _T_CHUNK
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                for r0 in range(0, bt, z_step):
                    h_target[t_abs, r0 : r0 + z_step, :] = z_m

        lax.fori_loop(n_act_chunks, n_chunks, _zero_h_chunk_body, None)

        # Phase 2: 1-XLU Paired 3-Game Dual-MXU Scatter + Batched w_out_proj (`n_24=21, rem=8`)
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        for slot in (0, 1):
            for r0 in range(3 * t_total, ab_rows, 48):
                step = min(48, ab_rows - r0)
                ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
        # Pre-zero inactive h_stage t_chunks once per tile so t0 >= max_len transposes can skip safely
        for t0, t1 in t_chunks:

            @pl.when(t0 >= max_len)
            def _zero_unused_h_stage(_t0=t0, _t1=t1):
                z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                for gi_z in range(24):
                    h_stage[gi_z, _t0:_t1, :] = z_ht

        refs.wout = wout
        refs.sc_shift = sc_shift
        refs.sc_mask = sc_mask
        refs.sc_target = sc_target
        refs.gm0_f = gm0_f
        refs.gm1_f = gm1_f
        refs.gm2_f = gm2_f
        refs.z40_u32 = z40_u32
        refs.z8_u32 = z8_u32
        refs.z_t_h = z_t_h
        if retro_residual:
            _run_dual256_fwd_active_res(refs)
        else:
            _run_dual256_fwd_active_eg(refs)

    return _run_active_tile
