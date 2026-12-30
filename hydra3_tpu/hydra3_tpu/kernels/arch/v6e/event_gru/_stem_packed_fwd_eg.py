from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedFwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import (
    _apply_retro_obs_3g,
    _build_a_both_3g_T_into,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n


def _make_stem_packed_fwd_compute_eg_proj_n_games(refs: StemPackedFwdRefs) -> Any:
    W = refs.W
    ab_buf = refs.ab_buf
    aux_24_buf = refs.aux_24_buf
    c2_chunk_buf = refs.c2_chunk_buf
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
    max_len = refs.max_len
    retro_alpha_ref = refs.retro_alpha_ref
    retro_event_pool = refs.retro_event_pool
    retro_residual = refs.retro_residual
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    w_censor_ref = refs.w_censor_ref
    wout = refs.wout
    x0_chunk_buf = refs.x0_chunk_buf
    xg_a_buf = refs.xg_a_buf
    xg_b_buf = refs.xg_b_buf
    z40_u32 = refs.z40_u32
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h

    def _compute_eg_proj_n_games(b0: Any, n_g: int) -> None:
        """Compute `aux_24_buf[0 : n_g*40, W]` = Event-GRU projected tokens (`bf16`)."""
        n_rows = n_g * _SEQ_PAD
        if t_total % 24 == 0:
            n_tc = t_total // 24

            def _stage_tc_fwd(tc, _):
                t0 = tc * 24

                @pl.when(t0 < max_len)
                def _do_stage():
                    if n_g == 24:

                        def _c8_fwd(c8, _):
                            h_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :] = jnp.swapaxes(
                                h_target[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_fwd, None)
                    else:
                        h_stage[0:8, pl.ds(t0, 24), :] = jnp.swapaxes(
                            h_target[pl.ds(t0, 24), pl.ds(b0, 8), :], 0, 1
                        )

            lax.fori_loop(0, n_tc, _stage_tc_fwd, None)
        else:
            for t0, t1 in t_chunks:

                @pl.when(t0 < max_len)
                def _stage_h(_t0=t0, _t1=t1):
                    if n_g == 24:

                        def _c8_fwd_g(c8, _):
                            h_stage[pl.ds(c8 * 8, 8), _t0:_t1, :] = jnp.swapaxes(
                                h_target[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_fwd_g, None)
                    else:
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_target[_t0:_t1, pl.ds(b0, 8), :], 0, 1
                        )

        p_n = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, n_g), :],
            lens_ref[pl.ds(b0, n_g), :],
            t_total=t_total,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
        )

        if retro_residual:
            retro_alpha_1 = retro_alpha_ref[...][0:1, :]
            ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(mat_dtype)

            def _res_pair(
                dst_tok: int,
                n_r: int,
                a0: int,
                a1: int,
                a2: int | None,
                b0_i: int | None,
                b1_i: int | None,
                b2_i: int | None,
            ) -> None:
                c_rate0 = _build_a_both_3g_T_into(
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
                    retro_residual=True,
                    m_obs_buf=c2_chunk_buf,
                )
                assert c_rate0 is not None
                c_col0 = lax.dot_general(
                    jnp.broadcast_to(c_rate0, (8, 128)).astype(mat_dtype),
                    ones_row0_8x128,
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                xg_a_buf[dst_tok : dst_tok + n_r, 0:128] = c_col0[0:n_r, :]

                has_s1 = (b0_i is not None) and (b1_i is not None)
                if has_s1:
                    assert b0_i is not None and b1_i is not None
                    c_rate1 = _build_a_both_3g_T_into(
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
                        retro_residual=True,
                        m_obs_buf=c2_chunk_buf,
                    )
                    assert c_rate1 is not None
                    c_col1 = lax.dot_general(
                        jnp.broadcast_to(c_rate1, (8, 128)).astype(mat_dtype),
                        ones_row0_8x128,
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    xg_a_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = c_col1[0:n_r, :]

                tb0 = lax.dot_general(
                    ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                x0_chunk_buf[0:n_r, :] = tb0[0:n_r, :]
                eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :].astype(
                    mat_dtype
                )
                if has_s1:
                    tb1 = lax.dot_general(
                        ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
                    )
                    x0_chunk_buf[128 : 128 + n_r, :] = tb1[0:n_r, :]
                    eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[
                        128 : 128 + n_r, :
                    ].astype(mat_dtype)

                _apply_retro_obs_3g(
                    p_n,
                    a0,
                    a1,
                    a2,
                    ab_buf,
                    c2_chunk_buf,
                    z_t_h,
                    0,
                    t_total=t_total,
                    mat_dtype=mat_dtype,
                    m_obs_r0=0,
                )
                r0_mat = lax.dot_general(
                    ab_buf[0, :, 0:128], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw
                )
                xg_b_buf[0:n_r, 0:128] = r0_mat[0:n_r, :]
                for r_off in range(0, n_r, _SEQ_PAD):
                    eg24_buf[dst_tok + r_off : dst_tok + r_off + _SEQ_PAD, 0:128] = (
                        x0_chunk_buf[r_off : r_off + _SEQ_PAD, :]
                        + xg_b_buf[r_off : r_off + _SEQ_PAD, 0:128] * retro_alpha_1
                    ).astype(mat_dtype)

                if has_s1:
                    assert b0_i is not None and b1_i is not None
                    _apply_retro_obs_3g(
                        p_n,
                        b0_i,
                        b1_i,
                        b2_i,
                        ab_buf,
                        c2_chunk_buf,
                        z_t_h,
                        1,
                        t_total=t_total,
                        mat_dtype=mat_dtype,
                        m_obs_r0=128,
                    )
                    r1_mat = lax.dot_general(
                        ab_buf[1, :, 0:128],
                        hp_buf[1, :, :],
                        (((0,), (0,)), ((), ())),
                        **dot_kw,
                    )
                    xg_b_buf[0:n_r, 0:128] = r1_mat[0:n_r, :]
                    for r_off in range(0, n_r, _SEQ_PAD):
                        eg24_buf[
                            dst_tok + n_r + r_off : dst_tok + n_r + r_off + _SEQ_PAD, 0:128
                        ] = (
                            x0_chunk_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :]
                            + xg_b_buf[r_off : r_off + _SEQ_PAD, 0:128] * retro_alpha_1
                        ).astype(mat_dtype)

            n_r3 = 3 * _SEQ_PAD
            if n_g == 24:
                _res_pair(0, n_r3, 0, 1, 2, 3, 4, 5)
                _res_pair(240, n_r3, 6, 7, 8, 9, 10, 11)
                _res_pair(480, n_r3, 12, 13, 14, 15, 16, 17)
                _res_pair(720, n_r3, 18, 19, 20, 21, 22, 23)
            else:
                _res_pair(0, n_r3, 0, 1, 2, 3, 4, 5)
                _res_pair(240, 2 * _SEQ_PAD, 6, 7, None, None, None, None)

            w0 = 0
            while w0 < W:
                w_cur = min(256, W - w0)
                xg_a_buf[0:n_rows, 128 : 128 + w_cur] = lax.dot_general(
                    eg24_buf[0:n_rows, :],
                    wout[w0 : w0 + w_cur, :],
                    (((1,), (1,)), ((), ())),
                    **dot_kw,
                )
                for c_sub in range(0, w_cur, 128):
                    wc_1 = w_censor_ref[:, w0 + c_sub : w0 + c_sub + 128][0:1, :]
                    for r0 in range(0, n_rows, 64):
                        val = (
                            xg_a_buf[r0 : r0 + 64, 128 + c_sub : 256 + c_sub]
                            + xg_a_buf[r0 : r0 + 64, 0:128] * wc_1
                        ).astype(jnp.bfloat16)
                        aux_24_buf[r0 : r0 + 64, w0 + c_sub : w0 + c_sub + 128] = val
                w0 += w_cur
        else:

            def _std_pair(
                dst_tok: int, a0: int, a1: int, a2: int, b0_i: int, b1_i: int, b2_i: int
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
                n_r = 3 * _SEQ_PAD
                eg24_buf[dst_tok : dst_tok + n_r, 0:128] = tb0[0:n_r, :]
                eg24_buf[dst_tok : dst_tok + n_r, 128:256] = tb0[128 : 128 + n_r, :]
                eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 0:128] = tb1[0:n_r, :]
                eg24_buf[dst_tok + n_r : dst_tok + 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :]

            if n_g == 24:
                _std_pair(0, 0, 1, 2, 3, 4, 5)
                _std_pair(240, 6, 7, 8, 9, 10, 11)
                _std_pair(480, 12, 13, 14, 15, 16, 17)
                _std_pair(720, 18, 19, 20, 21, 22, 23)
            else:
                _std_pair(0, 0, 1, 2, 3, 4, 5)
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
                n_r2 = 2 * _SEQ_PAD
                eg24_buf[240 : 240 + n_r2, 0:128] = tb0[0:n_r2, :]
                eg24_buf[240 : 240 + n_r2, 128:256] = tb0[128 : 128 + n_r2, :]

            aux_24_buf[0:n_rows, :] = lax.dot_general(
                eg24_buf[0:n_rows, :], wout, (((1,), (1,)), ((), ())), **dot_kw
            ).astype(jnp.bfloat16)

    return _compute_eg_proj_n_games
