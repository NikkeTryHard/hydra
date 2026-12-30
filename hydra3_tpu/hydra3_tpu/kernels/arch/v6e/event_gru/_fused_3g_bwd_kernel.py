from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_bwd_chunk import (
    _make_fused_3g_bwd_chunk_body,
    _make_fused_3g_bwd_remat_chunk_body,
)
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_bwd_eg import _run_fused_3g_bwd_std
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_bwd_res import _run_fused_3g_bwd_retro
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _T_CHUNK,
    _T_TOTAL,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import _build_oh128_unpack_tables


def _make_fused_3g_bwd_kernel(refs: Fused3gBwdRefs) -> Any:
    W = refs.W
    ab_rows = refs.ab_rows
    bt = refs.bt
    mat_dtype = refs.mat_dtype
    n_b = refs.n_b
    retro_residual = refs.retro_residual
    t_eff = refs.t_eff

    def _bwd_kernel(*kernel_refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            h_all_ref,
            dout_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = kernel_refs[idx : idx + 15]
        idx += 15
        retro_alpha_ref: Any = None
        if retro_residual:
            retro_alpha_ref = kernel_refs[idx]
            idx += 1
        (
            demb_out,
            ddw1w_out,
            ddw1b_out,
            ddw2w_out,
            ddw2b_out,
            dwx_out,
            dwh_out,
            dbx_out,
            dbh_out,
            dwout_out,
        ) = kernel_refs[idx : idx + 10]
        idx += 10
        dalpha_out: Any = None
        dw_censor_out: Any = None
        if retro_residual:
            dalpha_out, dw_censor_out = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
        (
            demb_acc,
            ddw1w_acc,
            ddw1b_acc,
            ddw2w_acc,
            ddw2b_acc,
            dwx_acc,
            dwh_acc,
            dbx_acc,
            dbh_acc,
            dwout_acc,
            db4_acc,
            ev_tb_buf,
            dh_buf,
            p1_buf,
            p2_buf,
            x0_buf,
            oh128_buf,
            hist_a,
            hist_b,
            dh_z_buf,
            dh_u_buf,
            hprev_buf,
            dpreh_buf,
            c2_buf,
            dprex_buf,
            dx0_buf,
            xg_buf,
            u_buf,
            dc2_buf,
            stripe_a,
            stripe_b,
            wh_t_buf,
            wx_t_buf,
            h_stage,
            dh_stage,
            ab_buf,
            hp_buf,
            dtok_buf,
            eg24_buf,
            deg24_buf,
            dma_sems,
        ) = kernel_refs[idx : idx + 41]
        idx += 41
        dalpha_acc: Any = None
        dw_censor_acc: Any = None
        ab_retro_buf: Any = None
        if retro_residual:
            dalpha_acc, dw_censor_acc, ab_retro_buf = (
                kernel_refs[idx],
                kernel_refs[idx + 1],
                kernel_refs[idx + 2],
            )
            idx += 3
        assert idx == len(kernel_refs)
        refs.ev_ref = ev_ref
        refs.lens_ref = lens_ref
        refs.h_all_ref = h_all_ref
        refs.dout_ref = dout_ref
        refs.retro_alpha_ref = retro_alpha_ref
        refs.demb_acc = demb_acc
        refs.ddw1w_acc = ddw1w_acc
        refs.ddw1b_acc = ddw1b_acc
        refs.ddw2w_acc = ddw2w_acc
        refs.ddw2b_acc = ddw2b_acc
        refs.dwx_acc = dwx_acc
        refs.dwh_acc = dwh_acc
        refs.dwout_acc = dwout_acc
        refs.db4_acc = db4_acc
        refs.ev_tb_buf = ev_tb_buf
        refs.dh_buf = dh_buf
        refs.p1_buf = p1_buf
        refs.p2_buf = p2_buf
        refs.x0_buf = x0_buf
        refs.oh128_buf = oh128_buf
        refs.hist_a = hist_a
        refs.hist_b = hist_b
        refs.dh_z_buf = dh_z_buf
        refs.dh_u_buf = dh_u_buf
        refs.hprev_buf = hprev_buf
        refs.dpreh_buf = dpreh_buf
        refs.c2_buf = c2_buf
        refs.dprex_buf = dprex_buf
        refs.dx0_buf = dx0_buf
        refs.xg_buf = xg_buf
        refs.u_buf = u_buf
        refs.dc2_buf = dc2_buf
        refs.stripe_a = stripe_a
        refs.stripe_b = stripe_b
        refs.h_stage = h_stage
        refs.dh_stage = dh_stage
        refs.ab_buf = ab_buf
        refs.hp_buf = hp_buf
        refs.dtok_buf = dtok_buf
        refs.eg24_buf = eg24_buf
        refs.deg24_buf = deg24_buf
        refs.dalpha_acc = dalpha_acc
        refs.dw_censor_acc = dw_censor_acc
        refs.ab_retro_buf = ab_retro_buf

        bi = pl.program_id(0)
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        refs.max_len = max_len
        refs.n_act_chunks = n_act_chunks

        @pl.when(bi == 0)
        def _init_global():
            demb_acc[...] = jnp.zeros((128, 128), dtype=jnp.float32)
            ddw1w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw1b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            ddw2w_acc[...] = jnp.zeros((5, 8, 128), dtype=jnp.float32)
            ddw2b_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
            dwx_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwh_acc[...] = jnp.zeros((128, 384), dtype=jnp.float32)
            dwout_acc[...] = jnp.zeros((W, 256), dtype=jnp.float32)
            for slot in range(4):
                db4_acc[slot, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            if retro_residual:
                dalpha_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
                dw_censor_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)
            wx_t_buf[...] = jnp.swapaxes(wx_ref[...], 0, 1)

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

        # Phase 1: Batched 24-Game w_out_proj + 1-XLU Paired 3-Game Dual-MXU Scatter Bwd
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        refs.emb_128_v = emb_128_v
        refs.w1 = w1
        refs.b1 = b1
        refs.w2 = w2
        refs.b2 = b2
        refs.wx = wx
        refs.wh = wh
        refs.wh_t = wh_t
        refs.wx_t = wx_t
        refs.bx_n1 = bx_n1
        refs.bh_n1 = bh_n1
        refs.b_r1 = b_r1
        refs.b_z1 = b_z1
        refs.wout = wout
        refs.oh_shift = oh_shift
        refs.oh_mask = oh_mask
        refs.oh_target = oh_target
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

        n_24 = bt // 24
        refs.n_24 = n_24
        refs.sc_shift = sc_shift
        refs.sc_mask = sc_mask
        refs.sc_target = sc_target
        refs.gm0_f = gm0_f
        refs.gm1_f = gm1_f
        refs.gm2_f = gm2_f
        refs.z40_u32 = z40_u32
        refs.z48_d = z48_d
        refs.z8_d = z8_d
        refs.z8_u32 = z8_u32
        refs.z_t_h = z_t_h
        if retro_residual:
            _run_fused_3g_bwd_retro(refs)
        else:
            _run_fused_3g_bwd_std(refs)

        # Phase 2: Zero-Spill in-VMEM Conv Remat -> p1_buf, p2_buf, x0_buf, oh128_buf (pure 2D)
        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)

        _remat_chunk_body = _make_fused_3g_bwd_remat_chunk_body(refs)

        lax.fori_loop(0, n_act_chunks, _remat_chunk_body, None)

        # Phase 3: Reverse n_act_chunks Single-Cohort Full-MXU GRU + wx + 2x DWConv1d + Emb Backward
        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_buf, bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_buf, bt, 128, jnp.float32)
        z_step = min(64, bt)
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)
        refs.z_step = z_step
        refs.z_m = z_m
        _chunk_bwd_body = _make_fused_3g_bwd_chunk_body(refs)

        lax.fori_loop(0, n_act_chunks, _chunk_bwd_body, None)

        @pl.when(bi == n_b - 1)
        def _flush():
            dbx_acc[:, 0:128] = db4_acc[0, :, :]
            dbx_acc[:, 128:256] = db4_acc[1, :, :]
            dbx_acc[:, 256:384] = db4_acc[2, :, :]
            dbh_acc[:, 0:128] = db4_acc[0, :, :]
            dbh_acc[:, 128:256] = db4_acc[1, :, :]
            dbh_acc[:, 256:384] = db4_acc[3, :, :]
            pairs: tuple[tuple[Any, Any], ...] = (
                (demb_acc, demb_out),
                (ddw1w_acc, ddw1w_out),
                (ddw1b_acc, ddw1b_out),
                (ddw2w_acc, ddw2w_out),
                (ddw2b_acc, ddw2b_out),
                (dwx_acc, dwx_out),
                (dwh_acc, dwh_out),
                (dbx_acc, dbx_out),
                (dbh_acc, dbh_out),
                (dwout_acc, dwout_out),
            )
            if retro_residual:
                pairs = (
                    *pairs,
                    (dalpha_acc, dalpha_out),
                    (dw_censor_acc, dw_censor_out),
                )
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx_c])
                for idx_c, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    return _bwd_kernel
