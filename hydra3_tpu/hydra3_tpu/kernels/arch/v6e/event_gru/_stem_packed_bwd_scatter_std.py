from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import _build_a_both_3g_T_into


def _run_stem_packed_bwd_scatter_std(refs: StemPackedBwdRefs) -> Any:
    _proj_add_and_rmsnorm_bwd_pair = refs._proj_add_and_rmsnorm_bwd_pair
    ab_buf = refs.ab_buf
    deg24_buf = refs.deg24_buf
    dh_stage = refs.dh_stage
    dot_kw = refs.dot_kw
    dtok_buf = refs.dtok_buf
    eg24_buf = refs.eg24_buf
    gm0_f = refs.gm0_f
    gm1_f = refs.gm1_f
    gm2_f = refs.gm2_f
    h_stage = refs.h_stage
    hp_buf = refs.hp_buf
    mat_dtype = refs.mat_dtype
    n_g = refs.n_g
    p_n = refs.p_n
    retro_event_pool = refs.retro_event_pool
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_total = refs.t_total
    z40_u32 = refs.z40_u32
    z48_d = refs.z48_d
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h

    def _std_fused_pair(
        p_sub: jax.Array,
        h_sub: Any,
        dh_sub: Any,
        local_base: Any,
        a0: int,
        a1: int,
        a2: int,
        b0_i: int,
        b1_i: int,
        b2_i: int,
    ) -> None:
        dst_tok = local_base * _SEQ_PAD
        _build_a_both_3g_T_into(
            p_sub,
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
            h_sub,
            z_t_h,
            ab_buf,
            hp_buf,
            0,
            t_total=t_total,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
        )
        _build_a_both_3g_T_into(
            p_sub,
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
            h_sub,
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
        n_r = 3 * _SEQ_PAD
        eg24_buf[pl.ds(dst_tok, n_r), 0:128] = tb0[0:n_r, :]
        eg24_buf[pl.ds(dst_tok, n_r), 128:256] = tb0[128 : 128 + n_r, :]
        eg24_buf[pl.ds(dst_tok + n_r, n_r), 0:128] = tb1[0:n_r, :]
        eg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256] = tb1[128 : 128 + n_r, :]

        _proj_add_and_rmsnorm_bwd_pair(local_base, 6)

        dtok_buf[0, 0:n_r, :] = deg24_buf[pl.ds(dst_tok, n_r), 0:128]
        dtok_buf[0, 128 : 128 + n_r, :] = deg24_buf[pl.ds(dst_tok, n_r), 128:256]
        dtok_buf[1, 0:n_r, :] = deg24_buf[pl.ds(dst_tok + n_r, n_r), 0:128]
        dtok_buf[1, 128 : 128 + n_r, :] = deg24_buf[pl.ds(dst_tok + n_r, n_r), 128:256]
        dh0 = lax.dot_general(
            ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dh1 = lax.dot_general(
            ab_buf[1, :, :], dtok_buf[1, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dh_sub[a0, :, :] = dh0[0:t_total, :]
        dh_sub[a1, :, :] = dh0[t_total : 2 * t_total, :]
        dh_sub[a2, :, :] = dh0[2 * t_total : 3 * t_total, :]
        dh_sub[b0_i, :, :] = dh1[0:t_total, :]
        dh_sub[b1_i, :, :] = dh1[t_total : 2 * t_total, :]
        dh_sub[b2_i, :, :] = dh1[2 * t_total : 3 * t_total, :]

    if n_g == 24:

        def _std_pair_loop(pi, _):
            g_b = pi * 6
            p6 = jnp.where(
                pi == 0,
                p_n[0:6, :],
                jnp.where(
                    pi == 1,
                    p_n[6:12, :],
                    jnp.where(pi == 2, p_n[12:18, :], p_n[18:24, :]),
                ),
            )
            _std_fused_pair(
                p6,
                h_stage.at[pl.ds(g_b, 6)],
                dh_stage.at[pl.ds(g_b, 6)],
                g_b,
                0,
                1,
                2,
                3,
                4,
                5,
            )

        lax.fori_loop(0, 4, _std_pair_loop, None)
    else:
        _std_fused_pair(p_n, h_stage, dh_stage, 0, 0, 1, 2, 3, 4, 5)
        n_r2 = 2 * _SEQ_PAD
        _build_a_both_3g_T_into(
            p_n,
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

        _proj_add_and_rmsnorm_bwd_pair(6, 2)

        dtok_buf[0, 0:n_r2, :] = deg24_buf[240 : 240 + n_r2, 0:128]
        dtok_buf[0, n_r2:128, :] = z48_d
        dtok_buf[0, 128 : 128 + n_r2, :] = deg24_buf[240 : 240 + n_r2, 128:256]
        dtok_buf[0, 128 + n_r2 : 256, :] = z48_d
        dh0 = lax.dot_general(
            ab_buf[0, :, :], dtok_buf[0, :, :], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        dh_stage[6, :, :] = dh0[0:t_total, :]
        dh_stage[7, :, :] = dh0[t_total : 2 * t_total, :]
