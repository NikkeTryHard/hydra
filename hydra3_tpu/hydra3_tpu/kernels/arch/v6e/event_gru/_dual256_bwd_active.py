from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_bwd_chunk import _make_dual256_bwd_chunk_body
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_bwd_eg import _run_dual256_bwd_active_eg
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_bwd_res import _run_dual256_bwd_active_res
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _T_CHUNK,
    _T_TOTAL,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256BwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)


def _make_dual256_bwd_run_active_tile(refs: Dual256BwdRefs) -> Any:
    ab_buf = refs.ab_buf
    ab_retro_buf = refs.ab_retro_buf
    ab_rows = refs.ab_rows
    bh_ref = refs.bh_ref
    bt = refs.bt
    bx_ref = refs.bx_ref
    dh_u_a = refs.dh_u_a
    dh_u_b = refs.dh_u_b
    dh_z_a = refs.dh_z_a
    dh_z_b = refs.dh_z_b
    dma_sems = refs.dma_sems
    dot_kw = refs.dot_kw
    dout_ref = refs.dout_ref
    dout_stage = refs.dout_stage
    dtok_buf = refs.dtok_buf
    dw1b_ref = refs.dw1b_ref
    dw1w_ref = refs.dw1w_ref
    dw2b_ref = refs.dw2b_ref
    dw2w_ref = refs.dw2w_ref
    emb_ref = refs.emb_ref
    ev_ref = refs.ev_ref
    ev_tb_buf = refs.ev_tb_buf
    h_all_ref = refs.h_all_ref
    h_stage = refs.h_stage
    h_tile_buf = refs.h_tile_buf
    half_bt = refs.half_bt
    hist_a = refs.hist_a
    hist_b = refs.hist_b
    hp_buf = refs.hp_buf
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_act_chunks = refs.n_act_chunks
    oh128_win = refs.oh128_win
    perm_ref = refs.perm_ref
    retro_residual = refs.retro_residual
    t_chunks = refs.t_chunks
    t_eff = refs.t_eff
    tile_b0 = refs.tile_b0
    use_perm_hbm = refs.use_perm_hbm
    wh_ref = refs.wh_ref
    wh_t_buf = refs.wh_t_buf
    wout_ref = refs.wout_ref
    wx_ref = refs.wx_ref
    wx_t_buf = refs.wx_t_buf
    x0_win = refs.x0_win

    @pl.when(n_act_chunks > 0)
    def _run_active_tile():
        def _start_dout_gather(slot: int, b_off: Any, n_g: int) -> None:
            if use_perm_hbm:

                def _one(j, _):
                    orig_g = perm_ref[tile_b0 + b_off + j]
                    pltpu.make_async_copy(
                        dout_ref.at[orig_g], dout_stage.at[slot, j], dma_sems.at[slot]
                    ).start()

                lax.fori_loop(0, n_g, _one, None)
            else:
                dst = dout_stage.at[slot] if n_g == 24 else dout_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(
                    dout_ref.at[pl.ds(tile_b0 + b_off, n_g)], dst, dma_sems.at[slot]
                ).start()

        def _wait_dout_gather(slot: int, b_off: Any, n_g: int) -> None:
            if use_perm_hbm:

                def _one(j, _):
                    orig_g = perm_ref[tile_b0 + b_off + j]
                    pltpu.make_async_copy(
                        dout_ref.at[orig_g], dout_stage.at[slot, j], dma_sems.at[slot]
                    ).wait()

                lax.fori_loop(0, n_g, _one, None)
            else:
                dst = dout_stage.at[slot] if n_g == 24 else dout_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(
                    dout_ref.at[pl.ds(tile_b0 + b_off, n_g)], dst, dma_sems.at[slot]
                ).wait()

        # Overlap 1-slot h_tile_buf DMA & dout_stage[0] prefetch behind ev_tb_buf transpose
        c_h = pltpu.make_async_copy(
            h_all_ref.at[:, pl.ds(tile_b0, bt), :], h_tile_buf, dma_sems.at[2]
        )
        c_h.start()
        _start_dout_gather(0, 0, 24)

        for c0 in range(0, bt, 128):
            ev_tb_buf[:, c0 : c0 + 128] = jnp.swapaxes(ev_ref[c0 : c0 + 128, :], 0, 1)

        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
        b1 = dw1b_ref[...][0:1, :]
        w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
        b2 = dw2b_ref[...][0:1, :]
        wx = wx_ref[...]
        wh = wh_ref[...]
        wh_t = wh_t_buf[...]
        wx_t = wx_t_buf[...]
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

        # Phase 1: 2-Slot HBM-Streamed 24-Game w_out_proj + 3-Game Dual-MXU Scatter Bwd
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_eff if t_eff <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        z8_d = jnp.zeros((128 - 3 * _SEQ_PAD, 128), dtype=mat_dtype)
        z48_d = jnp.zeros((128 - 2 * _SEQ_PAD, 128), dtype=mat_dtype)
        for slot in (0, 1):
            for r0 in range(3 * t_eff, ab_rows, 48):
                step = min(48, ab_rows - r0)
                ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
                if retro_residual:
                    ab_retro_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
            dtok_buf[slot, 3 * _SEQ_PAD : 128, :] = z8_d
            dtok_buf[slot, 128 + 3 * _SEQ_PAD : 256, :] = z8_d
        # Pre-zero inactive h_stage t_chunks once per tile so t0 >= max_len transposes skip safely
        for t0, t1 in t_chunks:

            @pl.when(t0 >= max_len)
            def _zero_unused_h_stage_bwd(_t0=t0, _t1=t1):
                z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                for gi_z in range(24):
                    h_stage[gi_z, _t0:_t1, :] = z_ht

        c_h.wait()

        n_24 = bt // 24  # 21 (odd => last g24=20 is slot 0, tail rem=8 is slot 1)
        b_tail = n_24 * 24  # 504

        refs._start_dout_gather = _start_dout_gather
        refs._wait_dout_gather = _wait_dout_gather
        refs.b_tail = b_tail
        refs.gm0_f = gm0_f
        refs.gm1_f = gm1_f
        refs.gm2_f = gm2_f
        refs.n_24 = n_24
        refs.sc_mask = sc_mask
        refs.sc_shift = sc_shift
        refs.sc_target = sc_target
        refs.wout = wout
        refs.z40_u32 = z40_u32
        refs.z48_d = z48_d
        refs.z8_d = z8_d
        refs.z8_u32 = z8_u32
        refs.z_t_h = z_t_h
        if retro_residual:
            _run_dual256_bwd_active_res(refs)
        else:
            _run_dual256_bwd_active_eg(refs)

        # Phase 3: Reverse Sliding-Window Conv Remat + Dual-256 Ping-Pong GRU/Conv/Emb Bwd
        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_a, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_b, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_a, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_b, half_bt, 128, jnp.float32)

        z64_m = jnp.zeros((64, 128), dtype=mat_dtype)
        z32_m = jnp.zeros((32, 128), dtype=mat_dtype)
        z32_f = jnp.zeros((32, 128), dtype=jnp.float32)
        z8 = jnp.zeros((8, 128), dtype=jnp.float32)

        def _fill_oh_x0_slot(slot: Any, chunk_idx: Any) -> None:
            t_b_c = chunk_idx * _T_CHUNK

            def _fill_cohort(ci_c, _):
                c_off = ci_c * half_bt
                win_off = ci_c * (_T_CHUNK * half_bt)
                _unpack_oh128_chunk_into(
                    ev_tb_buf,
                    oh128_win,
                    t_b_c,
                    win_off,
                    oh_shift,
                    oh_mask,
                    oh_target,
                    bt=half_bt,
                    mat_dtype=mat_dtype,
                    col_base=c_off,
                    dst_slot=slot,
                )
                for h4 in (0, 4):
                    x0_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                        oh128_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :],
                        emb_128_v,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

            lax.fori_loop(0, 2, _fill_cohort, None)

        refs._fill_oh_x0_slot = _fill_oh_x0_slot
        refs.b1 = b1
        refs.b2 = b2
        refs.b_r1 = b_r1
        refs.b_z1 = b_z1
        refs.bh_n1 = bh_n1
        refs.bx_n1 = bx_n1
        refs.w1 = w1
        refs.w2 = w2
        refs.wh = wh
        refs.wh_t = wh_t
        refs.wx = wx
        refs.wx_t = wx_t
        refs.z32_f = z32_f
        refs.z32_m = z32_m
        refs.z64_m = z64_m
        refs.z8 = z8
        _chunk_bwd_body = _make_dual256_bwd_chunk_body(refs)

        lax.fori_loop(0, n_act_chunks, _chunk_bwd_body, None)

    return _run_active_tile
