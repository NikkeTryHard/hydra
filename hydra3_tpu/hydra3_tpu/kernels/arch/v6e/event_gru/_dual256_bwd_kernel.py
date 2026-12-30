from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_bwd_active import (
    _make_dual256_bwd_run_active_tile,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _T_CHUNK
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256BwdRefs


def _make_dual256_bwd_kernel(refs: Dual256BwdRefs) -> Any:
    W = refs.W
    bt = refs.bt
    n_b = refs.n_b
    retro_residual = refs.retro_residual
    use_perm_hbm = refs.use_perm_hbm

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
        perm_ref: Any = None
        if use_perm_hbm:
            perm_ref = kernel_refs[idx]
            idx += 1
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
            h_tile_buf,
            dh_buf,
            oh128_win,
            x0_win,
            p1_chunk,
            p2_chunk,
            hist_a,
            hist_b,
            dh_z_a,
            dh_z_b,
            dh_u_a,
            dh_u_b,
            hprev_a,
            hprev_b,
            dpreh_a,
            dpreh_b,
            c2_a,
            c2_b,
            dprex_a,
            dprex_b,
            xg_a_buf,
            xg_b_buf,
            u_a_buf,
            u_b_buf,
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
            dout_stage,
            dma_sems,
        ) = kernel_refs[idx : idx + 50]
        idx += 50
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
        refs.emb_ref = emb_ref
        refs.dw1w_ref = dw1w_ref
        refs.dw1b_ref = dw1b_ref
        refs.dw2w_ref = dw2w_ref
        refs.dw2b_ref = dw2b_ref
        refs.wx_ref = wx_ref
        refs.wh_ref = wh_ref
        refs.bx_ref = bx_ref
        refs.bh_ref = bh_ref
        refs.wout_ref = wout_ref
        refs.perm_ref = perm_ref
        refs.retro_alpha_ref = retro_alpha_ref
        refs.demb_acc = demb_acc
        refs.ddw1w_acc = ddw1w_acc
        refs.ddw1b_acc = ddw1b_acc
        refs.ddw2w_acc = ddw2w_acc
        refs.ddw2b_acc = ddw2b_acc
        refs.dwx_acc = dwx_acc
        refs.dwh_acc = dwh_acc
        refs.db4_acc = db4_acc
        refs.dwout_acc = dwout_acc
        refs.ev_tb_buf = ev_tb_buf
        refs.h_tile_buf = h_tile_buf
        refs.dh_buf = dh_buf
        refs.oh128_win = oh128_win
        refs.x0_win = x0_win
        refs.p1_chunk = p1_chunk
        refs.p2_chunk = p2_chunk
        refs.hist_a = hist_a
        refs.hist_b = hist_b
        refs.dh_z_a = dh_z_a
        refs.dh_z_b = dh_z_b
        refs.dh_u_a = dh_u_a
        refs.dh_u_b = dh_u_b
        refs.hprev_a = hprev_a
        refs.hprev_b = hprev_b
        refs.dpreh_a = dpreh_a
        refs.dpreh_b = dpreh_b
        refs.c2_a = c2_a
        refs.c2_b = c2_b
        refs.dprex_a = dprex_a
        refs.dprex_b = dprex_b
        refs.xg_a_buf = xg_a_buf
        refs.xg_b_buf = xg_b_buf
        refs.u_a_buf = u_a_buf
        refs.u_b_buf = u_b_buf
        refs.dc2_buf = dc2_buf
        refs.stripe_a = stripe_a
        refs.stripe_b = stripe_b
        refs.wh_t_buf = wh_t_buf
        refs.wx_t_buf = wx_t_buf
        refs.h_stage = h_stage
        refs.dh_stage = dh_stage
        refs.ab_buf = ab_buf
        refs.hp_buf = hp_buf
        refs.dtok_buf = dtok_buf
        refs.eg24_buf = eg24_buf
        refs.deg24_buf = deg24_buf
        refs.dout_stage = dout_stage
        refs.dma_sems = dma_sems
        refs.dalpha_acc = dalpha_acc
        refs.dw_censor_acc = dw_censor_acc
        refs.ab_retro_buf = ab_retro_buf

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        refs.tile_b0 = tile_b0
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

        _run_active_tile = _make_dual256_bwd_run_active_tile(refs)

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
