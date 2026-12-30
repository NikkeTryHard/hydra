from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_fwd_eg import _run_fused_3g_fwd_active_eg
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_fwd_res import _run_fused_3g_fwd_active_res
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _T_CHUNK,
    _T_TOTAL,
    _gru_fused_fwd_vpu_step,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gFwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)


def _make_fused_3g_fwd_run_active_tile(refs: Fused3gFwdRefs) -> Any:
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
    h_carry = refs.h_carry
    h_cur_m = refs.h_cur_m
    h_target = refs.h_target
    hp_buf = refs.hp_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_act_chunks = refs.n_act_chunks
    n_chunks = refs.n_chunks
    oh128_chunk_buf = refs.oh128_chunk_buf
    retro_residual = refs.retro_residual
    t_total = refs.t_total
    u_buf = refs.u_buf
    wh_ref = refs.wh_ref
    wout_ref = refs.wout_ref
    wx_ref = refs.wx_ref
    x0_chunk_buf = refs.x0_chunk_buf
    x0_hist = refs.x0_hist
    xg_buf = refs.xg_buf
    z_m = refs.z_m
    z_step = refs.z_step

    @pl.when(n_act_chunks > 0)
    def _run_active_tile():
        # Transpose events [bt, 128] -> [128, ev_tb_w] once in VMEM (zero HBM transpose)
        if bt < 128:
            ev_pad = jnp.concatenate(
                [ev_ref[0:bt, :], jnp.zeros((128 - bt, 128), dtype=jnp.uint32)],
                axis=0,
            )
            ev_tb_buf[:, 0:128] = jnp.swapaxes(ev_pad, 0, 1)
        else:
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
        _zero_2d_tiled(h_carry, bt, 128, jnp.float32)
        _zero_2d_tiled(h_cur_m, bt, 128, mat_dtype)

        def _chunk_fwd_body(ci, _):
            t_base = ci * _T_CHUNK
            _unpack_oh128_chunk_into(
                ev_tb_buf,
                oh128_chunk_buf,
                t_base,
                0,
                oh_shift,
                oh_mask,
                oh_target,
                bt=bt,
                mat_dtype=mat_dtype,
            )
            for h4 in (0, 4):
                x0_chunk_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                    oh128_chunk_buf[pl.ds(h4 * bt, 4 * bt), :],
                    emb_128_v,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )

            # Stripe-outer (32, 128) DWConv1 -> DWConv2 (peak <= 22 VREGs, zero 3D reshapes)
            def _conv_fwd_stripe(si, _):
                r0 = si * 32
                s = pl.ds(r0, 32)
                x_m4 = x0_hist[0, s, :]
                x_m3 = x0_hist[1, s, :]
                x_m2 = x0_hist[2, s, :]
                x_m1 = x0_hist[3, s, :]
                for k in range(_T_CHUNK):
                    x_k = x0_chunk_buf[pl.ds(k * bt + r0, 32), :]
                    p1_k = b1 + x_m4 * w1[0]
                    p1_k = p1_k + x_m3 * w1[1]
                    p1_k = p1_k + x_m2 * w1[2]
                    p1_k = p1_k + x_m1 * w1[3]
                    p1_k = p1_k + x_k * w1[4]
                    c1_stripe_buf[k, :, :] = jax.nn.silu(p1_k)
                    x_m4, x_m3, x_m2, x_m1 = x_m3, x_m2, x_m1, x_k
                x0_hist[0, s, :] = x_m4
                x0_hist[1, s, :] = x_m3
                x0_hist[2, s, :] = x_m2
                x0_hist[3, s, :] = x_m1

                c1_m4 = c1_hist[0, s, :]
                c1_m3 = c1_hist[1, s, :]
                c1_m2 = c1_hist[2, s, :]
                c1_m1 = c1_hist[3, s, :]
                lens_s = lens_ref[s, :]
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    c1_k = c1_stripe_buf[k, :, :]
                    p2_k = b2 + c1_m4 * w2[0]
                    p2_k = p2_k + c1_m3 * w2[1]
                    p2_k = p2_k + c1_m2 * w2[2]
                    p2_k = p2_k + c1_m1 * w2[3]
                    p2_k = p2_k + c1_k * w2[4]
                    c2_k = jnp.where(t_abs < lens_s, jax.nn.silu(p2_k), 0.0)
                    c2_chunk_buf[pl.ds(k * bt + r0, 32), :] = c2_k.astype(mat_dtype)
                    c1_m4, c1_m3, c1_m2, c1_m1 = c1_m3, c1_m2, c1_m1, c1_k
                c1_hist[0, s, :] = c1_m4
                c1_hist[1, s, :] = c1_m3
                c1_hist[2, s, :] = c1_m2
                c1_hist[3, s, :] = c1_m1

            lax.fori_loop(0, bt // 32, _conv_fwd_stripe, None)

            # Chunk-level wx GEMM written straight to 2D VMEM xg_buf (zero VREG spill)
            for h4 in (0, 4):
                xg_buf[pl.ds(h4 * bt, 4 * bt), :] = lax.dot_general(
                    c2_chunk_buf[pl.ds(h4 * bt, 4 * bt), :],
                    wx,
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )

            @pl.when(t_base + _T_CHUNK <= max_len)
            def _gru_full8():
                for k in range(_T_CHUNK):
                    t_abs = t_base + k
                    u_buf[...] = lax.dot_general(
                        h_cur_m[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    _gru_fused_fwd_vpu_step(
                        xg_buf,
                        u_buf,
                        h_carry,
                        h_cur_m,
                        h_target,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        bt=bt,
                        mat_dtype=mat_dtype,
                    )

            @pl.when(t_base + _T_CHUNK > max_len)
            def _gru_tail():
                rem_steps = max_len - t_base

                def _tail_step(k, _):
                    t_abs = t_base + k
                    u_buf[...] = lax.dot_general(
                        h_cur_m[...], wh, (((1,), (0,)), ((), ())), **dot_kw
                    )
                    _gru_fused_fwd_vpu_step(
                        xg_buf,
                        u_buf,
                        h_carry,
                        h_cur_m,
                        h_target,
                        lens_ref,
                        b_r1,
                        b_z1,
                        bh_n1,
                        bx_n1,
                        k=k,
                        t_abs=t_abs,
                        bt=bt,
                        mat_dtype=mat_dtype,
                    )

                lax.fori_loop(0, rem_steps, _tail_step, None)

                def _zero_tail_step(k, _):
                    t_abs = t_base + k
                    for r0 in range(0, bt, z_step):
                        h_target[t_abs, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(rem_steps, _T_CHUNK, _zero_tail_step, None)

        # Phase 1: dynamic n_act_chunks x 8 unrolled full-MXU steps (exact early exit)
        lax.fori_loop(0, n_act_chunks, _chunk_fwd_body, None)

        # Zero inactive h_target tail [n_act_chunks * 8, t_total)
        def _zero_h_chunk_body(ci, _):
            t_base = ci * _T_CHUNK
            for k in range(_T_CHUNK):
                t_abs = t_base + k
                for r0 in range(0, bt, z_step):
                    h_target[t_abs, r0 : r0 + z_step, :] = z_m

        lax.fori_loop(n_act_chunks, n_chunks, _zero_h_chunk_body, None)

        # Phase 2: 1-XLU Paired 3-Game Dual-MXU Scatter + Batched w_out_proj (auto-pipelined BlockSpec DMA)
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        for slot in (0, 1):
            for r0 in range(3 * t_total, ab_rows, 48):
                step = min(48, ab_rows - r0)
                ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)

        n_24 = bt // 24  # 10 for bt=256, 5 for bt=128, 2 for bt=64, 1 for bt=32

        refs.wout = wout
        refs.n_24 = n_24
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
            _run_fused_3g_fwd_active_res(refs)
        else:
            _run_fused_3g_fwd_active_eg(refs)

    return _run_active_tile
