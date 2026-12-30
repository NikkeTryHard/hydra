from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gFwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import _build_a_both_3g_T_into
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n


def _run_fused_3g_fwd_active_eg(refs: Fused3gFwdRefs) -> Any:
    W = refs.W
    ab_buf = refs.ab_buf
    bt = refs.bt
    dot_kw = refs.dot_kw
    eg24_buf = refs.eg24_buf
    ev_ref = refs.ev_ref
    gm0_f = refs.gm0_f
    gm1_f = refs.gm1_f
    gm2_f = refs.gm2_f
    h_stage = refs.h_stage
    h_target = refs.h_target
    hp_buf = refs.hp_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    n_24 = refs.n_24
    out_ref = refs.out_ref
    retro_event_pool = refs.retro_event_pool
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    wout = refs.wout
    z40_u32 = refs.z40_u32
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h

    def _run_dual_3g_pair_eg(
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
            t_total=t_total,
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
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        tb0 = lax.dot_general(
            ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        tb1 = lax.dot_general(
            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        n_r = 3 * _SEQ_PAD  # 120
        eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
        eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
        eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
        eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

    def _scatter_24_body(g24, _):
        b0 = g24 * 24
        for c8 in range(3):
            for t0, t1 in t_chunks:
                h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                    h_target[t0:t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                )
        p24 = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, 24), :],
            lens_ref[pl.ds(b0, 24), :],
            t_total=t_total,
            retro_event_pool=retro_event_pool,
        )
        _run_dual_3g_pair_eg(p24, 0, 0, 1, 2, 3, 4, 5)
        _run_dual_3g_pair_eg(p24, 240, 6, 7, 8, 9, 10, 11)
        _run_dual_3g_pair_eg(p24, 480, 12, 13, 14, 15, 16, 17)
        _run_dual_3g_pair_eg(p24, 720, 18, 19, 20, 21, 22, 23)
        proj24 = lax.dot_general(eg24_buf[...], wout, (((1,), (1,)), ((), ())), **dot_kw).astype(
            mat_dtype
        )
        out_ref[pl.ds(b0, 24), :, :] = proj24.reshape(24, _SEQ_PAD, W)

    lax.fori_loop(0, n_24, _scatter_24_body, None)

    # Aligned tail (16 games for bt=256/64, 8 games for bt=128/32)
    b_tail = n_24 * 24
    rem = bt - b_tail
    for c8 in range(rem // 8):
        for t0, t1 in t_chunks:
            h_stage[c8 * 8 : (c8 + 1) * 8, t0:t1, :] = jnp.swapaxes(
                h_target[t0:t1, pl.ds(b_tail + c8 * 8, 8), :], 0, 1
            )
    p_tail = _pack_scatter_meta_n(
        ev_ref[b_tail:bt, :],
        lens_ref[b_tail:bt, :],
        t_total=t_total,
        retro_event_pool=retro_event_pool,
    )
    n_r2 = 2 * _SEQ_PAD  # 80
    if rem == 16:
        _run_dual_3g_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
        _run_dual_3g_pair_eg(p_tail, 240, 6, 7, 8, 9, 10, 11)
        _build_a_both_3g_T_into(
            p_tail,
            12,
            13,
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
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        _build_a_both_3g_T_into(
            p_tail,
            14,
            15,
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
            1,
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        tb0 = lax.dot_general(
            ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        tb1 = lax.dot_general(
            ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        eg24_buf[480 : 480 + n_r2, 0:128] = tb0[0:n_r2, :]
        eg24_buf[480 : 480 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
        eg24_buf[560 : 560 + n_r2, 0:128] = tb1[0:n_r2, :]
        eg24_buf[560 : 560 + n_r2, 128:256] = tb1[128 : 128 + n_r2, :]
        proj16 = lax.dot_general(
            eg24_buf[0 : 16 * _SEQ_PAD, :], wout, (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        out_ref[b_tail:bt, :, :] = proj16.reshape(16, _SEQ_PAD, W)
    elif rem == 8:
        _run_dual_3g_pair_eg(p_tail, 0, 0, 1, 2, 3, 4, 5)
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
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        tb0 = lax.dot_general(
            ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
        eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]
        proj8 = lax.dot_general(
            eg24_buf[0 : 8 * _SEQ_PAD, :], wout, (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        out_ref[b_tail:bt, :, :] = proj8.reshape(8, _SEQ_PAD, W)
    else:
        raise ValueError(f"Unsupported Event-GRU bt={bt} (expected bt in {{32, 64, 128, 256}})")
