from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_gru import (
    _make_stem_packed_bwd_run_gru_phase3,
)
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_scatter import (
    _make_stem_packed_bwd_scatter,
)
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_step import _make_stem_packed_bwd_step
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _T_CHUNK,
    _T_TOTAL,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _B_TAIL,
    _N_24,
    _N_TAIL,
)


def _make_stem_packed_bwd_kernel(refs: StemPackedBwdRefs) -> Any:
    W = refs.W
    ab_rows = refs.ab_rows
    bt = refs.bt
    has_ext = refs.has_ext
    has_priv = refs.has_priv
    k_ext = refs.k_ext
    k_priv = refs.k_priv
    mat_dtype = refs.mat_dtype
    n_b = refs.n_b
    retro_residual = refs.retro_residual
    t_chunks = refs.t_chunks
    t_total = refs.t_total

    def _bwd_kernel(*kernel_refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            h_all_ref,
            tile_hbm_ref,
            meta_hbm_ref,
        ) = kernel_refs[idx : idx + 5]
        idx += 5
        priv_hbm_ref: Any = None
        if has_priv:
            priv_hbm_ref = kernel_refs[idx]
            idx += 1
        ext_hbm_ref: Any = None
        if has_ext:
            ext_hbm_ref = kernel_refs[idx]
            idx += 1
        (
            dr0_hbm_ref,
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
            wp_t_r,
        ) = kernel_refs[idx : idx + 12]
        idx += 12
        wpr_t_r: Any = None
        if has_priv:
            wpr_t_r = kernel_refs[idx]
            idx += 1
        wext_t_r: Any = None
        if has_ext:
            wext_t_r = kernel_refs[idx]
            idx += 1
        pos_40_r, gam_r, lut_r, tile_info_ref = kernel_refs[idx : idx + 4]
        idx += 4
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2

        # Output HBM gradient refs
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
        dw_pub_out = kernel_refs[idx]
        idx += 1
        dw_priv_out: Any = None
        if has_priv:
            dw_priv_out = kernel_refs[idx]
            idx += 1
        dw_ext_out: Any = None
        if has_ext:
            dw_ext_out = kernel_refs[idx]
            idx += 1
        dpos_40_out, dgam_8_out = kernel_refs[idx], kernel_refs[idx + 1]
        idx += 2

        # VMEM scratch refs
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
            dw_pub_acc,
            dpos_40_acc,
            dgam_8_acc,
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
            tile_stage,
            meta_stage,
            dr0_stage,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            tok_24_buf,
            pre_24_buf,
            aux_24_buf,
            dma_sems,
        ) = kernel_refs[idx : idx + 63]
        idx += 63
        dw_priv_acc: Any = None
        priv_stage: Any = None
        priv_24_buf: Any = None
        if has_priv:
            dw_priv_acc, priv_stage, priv_24_buf = (
                kernel_refs[idx],
                kernel_refs[idx + 1],
                kernel_refs[idx + 2],
            )
            idx += 3
        dw_ext_acc: Any = None
        ext_stage: Any = None
        ext_24_buf: Any = None
        if has_ext:
            dw_ext_acc, ext_stage, ext_24_buf = (
                kernel_refs[idx],
                kernel_refs[idx + 1],
                kernel_refs[idx + 2],
            )
            idx += 3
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
        refs.emb_ref = emb_ref
        refs.dw1w_ref = dw1w_ref
        refs.dw1b_ref = dw1b_ref
        refs.dw2w_ref = dw2w_ref
        refs.dw2b_ref = dw2b_ref
        refs.wx_ref = wx_ref
        refs.wh_ref = wh_ref
        refs.bx_ref = bx_ref
        refs.bh_ref = bh_ref
        refs.wp_t_r = wp_t_r
        refs.wpr_t_r = wpr_t_r
        refs.wext_t_r = wext_t_r
        refs.pos_40_r = pos_40_r
        refs.gam_r = gam_r
        refs.lut_r = lut_r
        refs.retro_alpha_ref = retro_alpha_ref
        refs.w_censor_ref = w_censor_ref
        refs.demb_acc = demb_acc
        refs.ddw1w_acc = ddw1w_acc
        refs.ddw1b_acc = ddw1b_acc
        refs.ddw2w_acc = ddw2w_acc
        refs.ddw2b_acc = ddw2b_acc
        refs.dwx_acc = dwx_acc
        refs.dwh_acc = dwh_acc
        refs.dwout_acc = dwout_acc
        refs.db4_acc = db4_acc
        refs.dw_pub_acc = dw_pub_acc
        refs.dpos_40_acc = dpos_40_acc
        refs.dgam_8_acc = dgam_8_acc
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
        refs.tile_stage = tile_stage
        refs.meta_stage = meta_stage
        refs.dr0_stage = dr0_stage
        refs.s2_tr_buf = s2_tr_buf
        refs.feat_buf = feat_buf
        refs.tail_bf_buf = tail_bf_buf
        refs.rows32_buf = rows32_buf
        refs.s2_pad_buf = s2_pad_buf
        refs.tok_24_buf = tok_24_buf
        refs.pre_24_buf = pre_24_buf
        refs.aux_24_buf = aux_24_buf
        refs.dw_priv_acc = dw_priv_acc
        refs.priv_stage = priv_stage
        refs.priv_24_buf = priv_24_buf
        refs.dw_ext_acc = dw_ext_acc
        refs.ext_stage = ext_stage
        refs.ext_24_buf = ext_24_buf
        refs.dalpha_acc = dalpha_acc
        refs.dw_censor_acc = dw_censor_acc
        refs.ab_retro_buf = ab_retro_buf

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_info_ref[0, bi]
        phase = tile_info_ref[1, bi]
        sb_base = tile_info_ref[2, bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        refs.max_len = max_len
        refs.phase = phase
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
            for slot_b in range(4):
                db4_acc[slot_b, :, :] = jnp.zeros((8, 128), dtype=jnp.float32)
            dw_pub_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dpos_40_acc[...] = jnp.zeros((_SEQ_PAD, W), dtype=jnp.float32)
            dgam_8_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            if has_priv:
                dw_priv_acc[...] = jnp.zeros((W, k_priv), dtype=jnp.float32)
            if has_ext:
                dw_ext_acc[...] = jnp.zeros((W, k_ext), dtype=jnp.float32)
            if retro_residual:
                dalpha_acc[...] = jnp.zeros((8, 128), dtype=jnp.float32)
                dw_censor_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            wh_t_buf[...] = jnp.swapaxes(wh_ref[...], 0, 1)
            wx_t_buf[...] = jnp.swapaxes(wx_ref[...], 0, 1)

        def _start_bwd_in_gather(slot: int, b_off: Any, n_g: int, sb_off: Any) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).start()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).start()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(
                    priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem
                ).start()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).start()
            if n_g == 24:

                @pl.when(phase == 0)
                def _d24_p0():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 8), :, :], dr0_stage.at[slot, 0:8], sem
                    ).start()

                @pl.when(phase != 0)
                def _d24_p12():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 9), :, :], dr0_stage.at[slot], sem
                    ).start()
            else:

                @pl.when(phase == 1)
                def _d8_p1():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 4), :, :], dr0_stage.at[slot, 0:4], sem
                    ).start()

                @pl.when(phase != 1)
                def _d8_p02():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 3), :, :], dr0_stage.at[slot, 0:3], sem
                    ).start()

        def _wait_bwd_in_gather(slot: int, b_off: Any, n_g: int, sb_off: Any) -> None:
            sem = dma_sems.at[slot]
            g_start = tile_b0 + b_off
            t_dst = tile_stage.at[slot] if n_g == 24 else tile_stage.at[slot, 0:n_g]
            m_dst = meta_stage.at[slot] if n_g == 24 else meta_stage.at[slot, 0:n_g]
            pltpu.make_async_copy(tile_hbm_ref.at[pl.ds(g_start, n_g), :], t_dst, sem).wait()
            pltpu.make_async_copy(meta_hbm_ref.at[pl.ds(g_start, n_g), :, :], m_dst, sem).wait()
            if has_priv:
                p_dst = priv_stage.at[slot] if n_g == 24 else priv_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(priv_hbm_ref.at[pl.ds(g_start, n_g), :, :], p_dst, sem).wait()
            if has_ext:
                e_dst = ext_stage.at[slot] if n_g == 24 else ext_stage.at[slot, 0:n_g]
                pltpu.make_async_copy(ext_hbm_ref.at[pl.ds(g_start, n_g), :, :], e_dst, sem).wait()
            if n_g == 24:

                @pl.when(phase == 0)
                def _w24_p0():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 8), :, :], dr0_stage.at[slot, 0:8], sem
                    ).wait()

                @pl.when(phase != 0)
                def _w24_p12():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 9), :, :], dr0_stage.at[slot], sem
                    ).wait()
            else:

                @pl.when(phase == 1)
                def _w8_p1():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 4), :, :], dr0_stage.at[slot, 0:4], sem
                    ).wait()

                @pl.when(phase != 1)
                def _w8_p02():
                    pltpu.make_async_copy(
                        dr0_hbm_ref.at[pl.ds(sb_off, 3), :, :], dr0_stage.at[slot, 0:3], sem
                    ).wait()

        # Prefetch input slot 0 immediately; overlap h_tile_buf DMA + ev_tb_buf transpose when active
        _start_bwd_in_gather(0, 0, 24, sb_base)

        wout = wout_ref[...]
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
        z8_d = jnp.zeros((128 - 3 * _SEQ_PAD, 128), dtype=mat_dtype)
        z48_d = jnp.zeros((128 - 2 * _SEQ_PAD, 128), dtype=mat_dtype)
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
        refs.z8_d = z8_d
        refs.z48_d = z48_d

        @pl.when(n_act_chunks > 0)
        def _prep_active_bwd():
            c_h = pltpu.make_async_copy(
                h_all_ref.at[:, pl.ds(tile_b0, bt), :], h_tile_buf, dma_sems.at[2]
            )
            c_h.start()

            def _tr_ev_bwd(ci_e, _):
                c0 = ci_e * 128
                ev_tb_buf[:, pl.ds(c0, 128)] = jnp.swapaxes(ev_ref[pl.ds(c0, 128), :], 0, 1)

            lax.fori_loop(0, bt // 128, _tr_ev_bwd, None)
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
                    if retro_residual:
                        ab_retro_buf[slot, r0 : r0 + step, :] = jnp.zeros(
                            (step, 128), dtype=mat_dtype
                        )
                dtok_buf[slot, 3 * _SEQ_PAD : 128, :] = z8_d
                dtok_buf[slot, 128 + 3 * _SEQ_PAD : 256, :] = z8_d
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage_bwd(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

            c_h.wait()

        _eg_fused_scatter_rmsnorm_bwd_n_games = _make_stem_packed_bwd_scatter(refs)
        refs._eg_fused_scatter_rmsnorm_bwd_n_games = _eg_fused_scatter_rmsnorm_bwd_n_games

        _fused_bwd_step_n_games = _make_stem_packed_bwd_step(refs)

        # Phase 1: 2-slot pipelined 24-game + 8-game Stem & Event-GRU Scatter Backward
        sb_t = sb_base + _N_24 * 8

        def _bwd_24_pipelined(g24, _):
            b0 = g24 * 24
            cur_slot = g24 & jnp.int32(1)
            b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (_N_24 - 1) * 24)
            sb_cur = sb_base + g24 * 8
            sb_next = sb_base + jnp.minimum(g24 + jnp.int32(1), jnp.int32(_N_24 - 1)) * 8

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 0))
            def _pref_s1():
                _start_bwd_in_gather(1, b_next, 24, sb_next)

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 1))
            def _pref_s0():
                _start_bwd_in_gather(0, b_next, 24, sb_next)

            @pl.when(g24 == _N_24 - 1)
            def _pref_tail():
                _start_bwd_in_gather(1, _B_TAIL, _N_TAIL, sb_t)

            @pl.when(cur_slot == 0)
            def _wait_s0():
                _wait_bwd_in_gather(0, b0, 24, sb_cur)

            @pl.when(cur_slot == 1)
            def _wait_s1():
                _wait_bwd_in_gather(1, b0, 24, sb_cur)

            _fused_bwd_step_n_games(cur_slot, b0, 24)

        lax.fori_loop(0, _N_24, _bwd_24_pipelined, None)

        _wait_bwd_in_gather(1, _B_TAIL, _N_TAIL, sb_t)
        _fused_bwd_step_n_games(1, _B_TAIL, _N_TAIL)

        # Phase 3: Reverse Sliding-Window Conv Remat + Dual-256 Ping-Pong GRU/Conv/Emb Backward
        _run_gru_phase3_bwd = _make_stem_packed_bwd_run_gru_phase3(refs)

        @pl.when(bi == n_b - 1)
        def _flush():
            dbx_acc[:, 0:128] = db4_acc[0, :, :]
            dbx_acc[:, 128:256] = db4_acc[1, :, :]
            dbx_acc[:, 256:384] = db4_acc[2, :, :]
            dbh_acc[:, 0:128] = db4_acc[0, :, :]
            dbh_acc[:, 128:256] = db4_acc[1, :, :]
            dbh_acc[:, 256:384] = db4_acc[3, :, :]
            pairs: list[tuple[Any, Any]] = [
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
            ]
            if retro_residual:
                pairs.extend([(dalpha_acc, dalpha_out), (dw_censor_acc, dw_censor_out)])
            pairs.append((dw_pub_acc, dw_pub_out))
            if has_priv:
                pairs.append((dw_priv_acc, dw_priv_out))
            if has_ext:
                pairs.append((dw_ext_acc, dw_ext_out))
            pairs.extend([(dpos_40_acc, dpos_40_out), (dgam_8_acc, dgam_8_out)])
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx_c])
                for idx_c, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    return _bwd_kernel
