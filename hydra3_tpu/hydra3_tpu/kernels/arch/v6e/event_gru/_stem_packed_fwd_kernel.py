from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_fwd_eg import (
    _make_stem_packed_fwd_compute_eg_proj_n_games,
)
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_fwd_gru import (
    _make_stem_packed_fwd_run_gru_phase1,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _T_CHUNK,
    _T_TOTAL,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedFwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _build_3g_scatter_tables
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _B_TAIL,
    _N_24,
    _N_TAIL,
    _pack_r0_8_tail_to_sb_stage,
    _pack_r0_24_to_sb_stage,
    _rmsnorm_fwd_n_games,
    _unpack_packed_n_to_tok40,
)


def _make_stem_packed_fwd_kernel(refs: StemPackedFwdRefs) -> Any:
    W = refs.W
    ab_rows = refs.ab_rows
    bt = refs.bt
    emit_h_all = refs.emit_h_all
    eps = refs.eps
    final_rem = refs.final_rem
    has_ext = refs.has_ext
    has_priv = refs.has_priv
    k_ext = refs.k_ext
    k_priv = refs.k_priv
    k_pub = refs.k_pub
    mat_dtype = refs.mat_dtype
    n_b = refs.n_b
    n_sb_raw = refs.n_sb_raw
    n_tail_zero_sb = refs.n_tail_zero_sb
    retro_residual = refs.retro_residual
    s3_zero_suited_green = refs.s3_zero_suited_green
    t_chunks = refs.t_chunks
    t_total = refs.t_total

    def _fwd_kernel(*kernel_refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            tile_hbm_ref,
            meta_hbm_ref,
        ) = kernel_refs[idx : idx + 4]
        idx += 4
        priv_hbm_ref: Any = None
        if has_priv:
            priv_hbm_ref = kernel_refs[idx]
            idx += 1
        ext_hbm_ref: Any = None
        if has_ext:
            ext_hbm_ref = kernel_refs[idx]
            idx += 1
        (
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
        ) = kernel_refs[idx : idx + 11]
        idx += 11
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

        if emit_h_all:
            r0_out_ref, h_all_out_ref = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
            h_target = h_all_out_ref
        else:
            r0_out_ref = kernel_refs[idx]
            idx += 1

        (
            ev_tb_buf,
            oh128_chunk_buf,
            x0_chunk_buf,
            c1_stripe_buf,
            x0_hist,
            c1_hist,
            h_carry_a,
            h_carry_b,
            h_cur_m_a,
            h_cur_m_b,
            c2_chunk_buf,
            xg_a_buf,
            xg_b_buf,
            u_a_buf,
            u_b_buf,
            h_stage,
            ab_buf,
            hp_buf,
            eg24_buf,
            tile_stage,
            meta_stage,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            tok_24_buf,
            pre_24_buf,
            aux_24_buf,
            r0_stage,
            carry_r0,
            dma_sems,
        ) = kernel_refs[idx : idx + 32]
        idx += 32
        priv_stage: Any = None
        priv_24_buf: Any = None
        if has_priv:
            priv_stage, priv_24_buf = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
        ext_stage: Any = None
        ext_24_buf: Any = None
        if has_ext:
            ext_stage, ext_24_buf = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
        if not emit_h_all:
            h_target = kernel_refs[idx]
            idx += 1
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
        refs.retro_alpha_ref = retro_alpha_ref
        refs.w_censor_ref = w_censor_ref
        refs.h_target = h_target
        refs.ev_tb_buf = ev_tb_buf
        refs.oh128_chunk_buf = oh128_chunk_buf
        refs.x0_chunk_buf = x0_chunk_buf
        refs.c1_stripe_buf = c1_stripe_buf
        refs.x0_hist = x0_hist
        refs.c1_hist = c1_hist
        refs.h_carry_a = h_carry_a
        refs.h_carry_b = h_carry_b
        refs.h_cur_m_a = h_cur_m_a
        refs.h_cur_m_b = h_cur_m_b
        refs.c2_chunk_buf = c2_chunk_buf
        refs.xg_a_buf = xg_a_buf
        refs.xg_b_buf = xg_b_buf
        refs.u_a_buf = u_a_buf
        refs.u_b_buf = u_b_buf
        refs.h_stage = h_stage
        refs.ab_buf = ab_buf
        refs.hp_buf = hp_buf
        refs.eg24_buf = eg24_buf
        refs.aux_24_buf = aux_24_buf

        bi = pl.program_id(0)
        tile_b0 = bi * bt
        max_len = tile_info_ref[0, bi]
        phase = tile_info_ref[1, bi]
        sb_base = tile_info_ref[2, bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        z_step = 64
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)
        refs.max_len = max_len
        refs.n_act_chunks = n_act_chunks
        refs.z_step = z_step
        refs.z_m = z_m

        def _start_in_gather(slot: int, b_off: Any, n_g: int) -> None:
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

        def _wait_in_gather(slot: int, b_off: Any, n_g: int) -> None:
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

        def _start_out_sb(slot: int, sb_off: Any, n_s: int) -> None:
            sem = dma_sems.at[2 + slot]
            src = r0_stage.at[slot] if n_s == 8 else r0_stage.at[slot, 0:n_s]
            pltpu.make_async_copy(src, r0_out_ref.at[pl.ds(sb_off, n_s), :, :], sem).start()

        def _wait_out_sb(slot: int, sb_off: Any, n_s: int) -> None:
            sem = dma_sems.at[2 + slot]
            src = r0_stage.at[slot] if n_s == 8 else r0_stage.at[slot, 0:n_s]
            pltpu.make_async_copy(src, r0_out_ref.at[pl.ds(sb_off, n_s), :, :], sem).wait()

        # Phase 1: Dual-256 Ping-Pong Event-GRU Recurrence (skipped entirely if n_act_chunks == 0)
        @pl.when(n_act_chunks == 0)
        def _zero_empty_h_all():
            if emit_h_all:

                def _zero_h_all_t(ti, _):
                    for r0 in range(0, bt, z_step):
                        h_target[ti, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(0, t_total, _zero_h_all_t, None)

        _run_gru_phase1 = _make_stem_packed_fwd_run_gru_phase1(refs)

        # Phase 2: 2-Slot Pipelined Packed-Stem + Event-GRU Scatter + RMSNorm -> r0_sb
        _start_in_gather(0, 0, 24)

        wout = wout_ref[...]
        sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f = _build_3g_scatter_tables()
        z40_u32 = jnp.zeros((40, 128), dtype=jnp.uint32)
        z8_u32 = jnp.zeros((8, 128), dtype=jnp.uint32)
        z_t_h = jnp.zeros((t_total if t_total <= _T_TOTAL else 48, 128), dtype=mat_dtype)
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

        @pl.when(n_act_chunks > 0)
        def _prep_scatter_bufs():
            for slot in (0, 1):
                for r0 in range(3 * t_total, ab_rows, 48):
                    step = min(48, ab_rows - r0)
                    ab_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 256), dtype=mat_dtype)
                    hp_buf[slot, r0 : r0 + step, :] = jnp.zeros((step, 128), dtype=mat_dtype)
            for t0, t1 in t_chunks:

                @pl.when(t0 >= max_len)
                def _zero_unused_h_stage(_t0=t0, _t1=t1):
                    z_ht = jnp.zeros((_t1 - _t0, 128), dtype=mat_dtype)
                    for gi_z in range(24):
                        h_stage[gi_z, _t0:_t1, :] = z_ht

        _compute_eg_proj_n_games = _make_stem_packed_fwd_compute_eg_proj_n_games(refs)

        def _compute_stem_and_rmsnorm(slot: Any, b0: Any, n_g: int) -> None:
            n_rows = n_g * _SEQ_PAD
            _unpack_packed_n_to_tok40(
                tile_stage,
                meta_stage,
                priv_stage,
                ext_stage,
                slot,
                tok_24_buf,
                priv_24_buf,
                ext_24_buf,
                s2_tr_buf,
                feat_buf,
                tail_bf_buf,
                rows32_buf,
                s2_pad_buf,
                lut_r,
                n_g=n_g,
                k_pub=k_pub,
                k_priv=k_priv,
                k_ext=k_ext,
                has_priv=has_priv,
                has_ext=has_ext,
                s3_zero_suited_green=s3_zero_suited_green,
            )
            sp_f32 = lax.dot_general(
                tok_24_buf[0:n_rows, :],
                wp_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if has_priv:
                sp_f32 = sp_f32 + lax.dot_general(
                    priv_24_buf[0:n_rows, :],
                    wpr_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            if has_ext:
                sp_f32 = sp_f32 + lax.dot_general(
                    ext_24_buf[0:n_rows, :],
                    wext_t_r[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pre_24_buf[0:n_rows, :] = sp_f32.astype(jnp.bfloat16)

            @pl.when(n_act_chunks > 0)
            def _with_eg():
                _compute_eg_proj_n_games(b0, n_g)
                _rmsnorm_fwd_n_games(
                    pre_24_buf, aux_24_buf, pos_40_r, gam_r, n_g=n_g, W=W, eps=eps, add_aux=True
                )

            @pl.when(n_act_chunks == 0)
            def _no_eg():
                _rmsnorm_fwd_n_games(
                    pre_24_buf, None, pos_40_r, gam_r, n_g=n_g, W=W, eps=eps, add_aux=False
                )

        def _fused_24_fwd_body(g24, _):
            b0 = g24 * 24
            cur_slot = g24 & jnp.int32(1)
            b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (_N_24 - 1) * 24)
            prev_sb = sb_base + jnp.maximum(g24 - jnp.int32(2), jnp.int32(0)) * 8
            cur_sb = sb_base + g24 * 8

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 0))
            def _pref_s1():
                _start_in_gather(1, b_next, 24)

            @pl.when((g24 + 1 < _N_24) & (cur_slot == 1))
            def _pref_s0():
                _start_in_gather(0, b_next, 24)

            @pl.when(g24 == _N_24 - 1)
            def _pref_tail():
                _start_in_gather(1, _B_TAIL, _N_TAIL)

            @pl.when(cur_slot == 0)
            def _wait_in0():
                _wait_in_gather(0, b0, 24)

            @pl.when(cur_slot == 1)
            def _wait_in1():
                _wait_in_gather(1, b0, 24)

            _compute_stem_and_rmsnorm(cur_slot, b0, 24)

            @pl.when((g24 >= 2) & (cur_slot == 0))
            def _wait_out0():
                _wait_out_sb(0, prev_sb, 8)

            @pl.when((g24 >= 2) & (cur_slot == 1))
            def _wait_out1():
                _wait_out_sb(1, prev_sb, 8)

            _pack_r0_24_to_sb_stage(pre_24_buf, carry_r0, r0_stage, cur_slot, phase, W=W)

            @pl.when(cur_slot == 0)
            def _start_out0():
                _start_out_sb(0, cur_sb, 8)

            @pl.when(cur_slot == 1)
            def _start_out1():
                _start_out_sb(1, cur_sb, 8)

        lax.fori_loop(0, _N_24, _fused_24_fwd_body, None)

        # Tail 8 games (504..511)
        _wait_in_gather(1, _B_TAIL, _N_TAIL)
        _compute_stem_and_rmsnorm(1, _B_TAIL, _N_TAIL)
        _wait_out_sb(1, sb_base + (_N_24 - 2) * 8, 8)
        _pack_r0_8_tail_to_sb_stage(pre_24_buf, carry_r0, r0_stage, 1, phase, W=W)
        sb_t = sb_base + _N_24 * 8

        @pl.when(phase == 0)
        def _tail_dma_p0():
            _start_out_sb(1, sb_t, 2)
            _wait_out_sb(1, sb_t, 2)

        @pl.when(phase != 0)
        def _tail_dma_p12():
            _start_out_sb(1, sb_t, 3)
            _wait_out_sb(1, sb_t, 3)

        _wait_out_sb(0, sb_base + (_N_24 - 1) * 8, 8)

        # Final tile: emit partial final SB (if B % 3 != 0) + zero align_sb tail SBs
        if final_rem != 0 or n_tail_zero_sb > 0:

            @pl.when(bi == n_b - 1)
            def _flush_final_sbs():
                z11 = jnp.zeros((11, 128), dtype=jnp.bfloat16)
                z39 = jnp.zeros((SEQ_LEN, 128), dtype=jnp.bfloat16)
                if final_rem == 1:
                    for c0 in range(0, W, 128):
                        c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        c_1 = carry_r0[1, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        r0_stage[0, 0, :, c0 : c0 + 128] = jnp.concatenate(
                            [c_0, c_1, z39, z11], axis=0
                        )
                    _start_out_sb(0, n_sb_raw - 1, 1)
                    _wait_out_sb(0, n_sb_raw - 1, 1)
                elif final_rem == 2:
                    for c0 in range(0, W, 128):
                        c_0 = carry_r0[0, :, c0 : c0 + 128][0:SEQ_LEN, :]
                        r0_stage[0, 0, :, c0 : c0 + 128] = jnp.concatenate(
                            [c_0, z39, z39, z11], axis=0
                        )
                    _start_out_sb(0, n_sb_raw - 1, 1)
                    _wait_out_sb(0, n_sb_raw - 1, 1)

                if n_tail_zero_sb > 0:
                    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
                    n_z_fill = min(8, n_tail_zero_sb)
                    for sb_z in range(n_z_fill):
                        for c0 in range(0, W, 128):
                            r0_stage[0, sb_z, 0:64, c0 : c0 + 128] = z64
                            r0_stage[0, sb_z, 64:128, c0 : c0 + 128] = z64
                    rem_z = n_tail_zero_sb
                    off_z = 0
                    while rem_z > 0:
                        chunk_z = min(8, rem_z)
                        _start_out_sb(0, n_sb_raw + off_z, chunk_z)
                        _wait_out_sb(0, n_sb_raw + off_z, chunk_z)
                        off_z += chunk_z
                        rem_z -= chunk_z

    return _fwd_kernel
