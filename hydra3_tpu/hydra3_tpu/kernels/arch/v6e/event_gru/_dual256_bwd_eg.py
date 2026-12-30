from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256BwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import _build_a_both_3g_T_into
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n


def _run_dual256_bwd_active_eg(refs: Dual256BwdRefs) -> Any:
    W = refs.W
    _start_dout_gather = refs._start_dout_gather
    _wait_dout_gather = refs._wait_dout_gather
    ab_buf = refs.ab_buf
    b_tail = refs.b_tail
    bt = refs.bt
    deg24_buf = refs.deg24_buf
    dh_buf = refs.dh_buf
    dh_stage = refs.dh_stage
    dot_kw = refs.dot_kw
    dout_stage = refs.dout_stage
    dtok_buf = refs.dtok_buf
    dwout_acc = refs.dwout_acc
    eg24_buf = refs.eg24_buf
    ev_ref = refs.ev_ref
    gm0_f = refs.gm0_f
    gm1_f = refs.gm1_f
    gm2_f = refs.gm2_f
    h_stage = refs.h_stage
    h_tile_buf = refs.h_tile_buf
    hp_buf = refs.hp_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    n_24 = refs.n_24
    retro_event_pool = refs.retro_event_pool
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_eff = refs.t_eff
    wout = refs.wout
    z40_u32 = refs.z40_u32
    z48_d = refs.z48_d
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h

    def _run_dual_3g_bwd_pair_eg(
        p_n: jax.Array,
        dst_tok: int,
        a0: int,
        a1: int,
        a2: int,
        b0_i: int,
        b1_i: int,
        b2_i: int,
    ) -> None:
        _build_a_both_3g_T_into(
            p_n,
            a0,
            a1,
            a2,
            sc_shift,
            sc_mask,
            sc_target,
            gm0_f,
            gm1_f,
            gm2_f,
            z40_u32,
            z8_u32,
            h_stage,
            z_t_h,
            ab_buf,
            hp_buf,
            0,
            t_total=t_eff,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        _build_a_both_3g_T_into(
            p_n,
            b0_i,
            b1_i,
            b2_i,
            sc_shift,
            sc_mask,
            sc_target,
            gm0_f,
            gm1_f,
            gm2_f,
            z40_u32,
            z8_u32,
            h_stage,
            z_t_h,
            ab_buf,
            hp_buf,
            1,
            t_total=t_eff,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        tb0 = lax.dot_general(
            ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        tb1 = lax.dot_general(
            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        n_r = 3 * _SEQ_PAD
        eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
        eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
        eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
        eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

        dtok_buf[0, 0:n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 0:128]
        dtok_buf[0, 128 : 128 + n_r, :] = deg24_buf[dst_tok : dst_tok + n_r, 128:256]
        dtok_buf[1, 0:n_r, :] = deg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128]
        dtok_buf[1, 128 : 128 + n_r, :] = deg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256]

        dh0 = lax.dot_general(
            ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dh1 = lax.dot_general(
            ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        dh_stage[a0, :, :] = dh0[0:t_eff, :]
        dh_stage[a1, :, :] = dh0[t_eff : 2 * t_eff, :]
        dh_stage[a2, :, :] = dh0[2 * t_eff : 3 * t_eff, :]
        dh_stage[b0_i, :, :] = dh1[0:t_eff, :]
        dh_stage[b1_i, :, :] = dh1[t_eff : 2 * t_eff, :]
        dh_stage[b2_i, :, :] = dh1[2 * t_eff : 3 * t_eff, :]

    def _scatter_bwd_24_pipelined(g24, _):
        b0 = g24 * 24
        cur_slot = g24 & jnp.int32(1)
        b_next = jnp.minimum((g24 + jnp.int32(1)) * 24, (n_24 - 1) * 24)

        @pl.when((g24 + 1 < n_24) & (cur_slot == 0))
        def _pref_s1():
            _start_dout_gather(1, b_next, 24)

        @pl.when((g24 + 1 < n_24) & (cur_slot == 1))
        def _pref_s0():
            _start_dout_gather(0, b_next, 24)

        @pl.when(g24 == n_24 - 1)
        def _pref_tail():
            _start_dout_gather(1, b_tail, 8)

        @pl.when(cur_slot == 0)
        def _wait_s0():
            _wait_dout_gather(0, b0, 24)

        @pl.when(cur_slot == 1)
        def _wait_s1():
            _wait_dout_gather(1, b0, 24)

        dout24 = dout_stage[cur_slot, :, :, :].reshape(24 * _SEQ_PAD, W)
        deg24_buf[...] = lax.dot_general(dout24, wout, (((1,), (0,)), ((), ())), **dot_kw).astype(
            mat_dtype
        )
        for t0, t1 in t_chunks:

            @pl.when(t0 < max_len)
            def _stage_h_bwd(_t0=t0, _t1=t1):
                for c8 in range(3):
                    h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                        h_tile_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                    )

        p24 = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, 24), :],
            lens_ref[pl.ds(b0, 24), :],
            t_total=t_eff,
            retro_event_pool=retro_event_pool,
        )
        _run_dual_3g_bwd_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
        _run_dual_3g_bwd_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
        _run_dual_3g_bwd_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
        _run_dual_3g_bwd_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
        dwout_acc[...] = dwout_acc[...] + lax.dot_general(
            dout24, eg24_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        for t0, t1 in t_chunks:

            @pl.when(t0 < max_len)
            def _scatter_dh_bwd(_t0=t0, _t1=t1):
                for c8 in range(3):
                    dh_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                        dh_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :], 0, 1
                    )

    lax.fori_loop(0, n_24, _scatter_bwd_24_pipelined, None)

    _wait_dout_gather(1, b_tail, 8)

    dout8 = dout_stage[1, 0:8, :, :].reshape(8 * _SEQ_PAD, W)
    deg24_buf[0 : 8 * _SEQ_PAD, :] = lax.dot_general(
        dout8, wout, (((1,), (0,)), ((), ())), **dot_kw
    ).astype(mat_dtype)
    for t0, t1 in t_chunks:

        @pl.when(t0 < max_len)
        def _stage_h_bwd_tail(_t0=t0, _t1=t1):
            h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(h_tile_buf[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1)

    p_tail = _pack_scatter_meta_n(
        ev_ref[b_tail:bt, :],
        lens_ref[b_tail:bt, :],
        t_total=t_eff,
        retro_event_pool=retro_event_pool,
    )
    n_r2 = 2 * _SEQ_PAD
    _run_dual_3g_bwd_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
    _build_a_both_3g_T_into(
        p_tail,
        6,
        7,
        None,
        sc_shift,
        sc_mask,
        sc_target,
        gm0_f,
        gm1_f,
        gm2_f,
        z40_u32,
        z8_u32,
        h_stage,
        z_t_h,
        ab_buf,
        hp_buf,
        0,
        t_total=t_eff,
        mat_dtype=mat_dtype,
        retro_event_pool=retro_event_pool,
    )
    tb0 = lax.dot_general(
        ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
    ).astype(mat_dtype)
    eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
    eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
    dwout_acc[...] = dwout_acc[...] + lax.dot_general(
        dout8, eg24_buf[0 : 8 * _SEQ_PAD, :], (((0,), (0,)), ((), ())), **dot_kw
    )
    dtok_buf[0, 0:n_r2, :] = deg24_buf[240 : 240 + n_r2, 0:128]
    dtok_buf[0, n_r2:128, :] = z48_d
    dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[240 : 240 + n_r2, 128:256]
    dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
    dh0 = lax.dot_general(
        ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
    ).astype(mat_dtype)
    dh_stage[6, :, :] = dh0[0:t_eff, :]
    dh_stage[7, :, :] = dh0[t_eff : 2 * t_eff, :]
    for t0, t1 in t_chunks:

        @pl.when(t0 < max_len)
        def _scatter_dh_bwd_tail(_t0=t0, _t1=t1):
            dh_buf[_t0:_t1, pl.ds(b_tail, 8), :] = jnp.swapaxes(dh_stage[0:8, _t0:_t1, :], 0, 1)
