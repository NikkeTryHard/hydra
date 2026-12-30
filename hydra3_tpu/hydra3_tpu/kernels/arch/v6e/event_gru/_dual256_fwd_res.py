from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256FwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import (
    _apply_retro_obs_3g,
    _build_a_both_3g_T_into,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n


def _run_dual256_fwd_active_res(refs: Dual256FwdRefs) -> Any:
    W = refs.W
    _start_out_scatter = refs._start_out_scatter
    _wait_out_scatter = refs._wait_out_scatter
    ab_buf = refs.ab_buf
    b_tail = refs.b_tail
    bt = refs.bt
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
    n_24 = refs.n_24
    out_ref = refs.out_ref
    out_stage = refs.out_stage
    retro_alpha_ref = refs.retro_alpha_ref
    sc_mask = refs.sc_mask
    sc_shift = refs.sc_shift
    sc_target = refs.sc_target
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    use_perm_hbm = refs.use_perm_hbm
    w_censor_ref = refs.w_censor_ref
    wout = refs.wout
    x0_chunk_buf = refs.x0_chunk_buf
    xg_a_buf = refs.xg_a_buf
    z40_u32 = refs.z40_u32
    z8_u32 = refs.z8_u32
    z_t_h = refs.z_t_h
    retro_alpha_1 = retro_alpha_ref[...][0:1, :]
    ones_row0_8x128 = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) == 0).astype(mat_dtype)

    def _project_eg_and_censor_fwd(
        b_start: Any, n_games: int, n_rows: int, *, stage_slot: Any = None
    ) -> None:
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
                for g_i in range(n_games):
                    r0 = g_i * _SEQ_PAD
                    val = (
                        xg_a_buf[r0 : r0 + _SEQ_PAD, 128 + c_sub : 256 + c_sub]
                        + xg_a_buf[r0 : r0 + _SEQ_PAD, 0:128] * wc_1
                    ).astype(mat_dtype)
                    if stage_slot is not None:
                        out_stage[stage_slot, b_start + g_i, :, w0 + c_sub : w0 + c_sub + 128] = val
                    else:
                        out_ref[b_start + g_i, :, w0 + c_sub : w0 + c_sub + 128] = val
            w0 += w_cur

    def _run_dual_pair_res_fwd(
        b_pair: Any,
        p_n: jax.Array,
        n_r: int,
        n_games: int,
        a0: int,
        a1: int,
        a2: int | None,
        b0_i: int | None,
        b1_i: int | None,
        b2_i: int | None,
        *,
        stage_slot: Any = None,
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
        xg_a_buf[0:n_r, 0:128] = c_col0[0:n_r, :]

        has_slot1 = (b0_i is not None) and (b1_i is not None)
        if has_slot1:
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
            xg_a_buf[n_r : 2 * n_r, 0:128] = c_col1[0:n_r, :]

        tb0 = lax.dot_general(ab_buf[0, :, :], hp_buf[0, :, :], (((0,), (0,)), ((), ())), **dot_kw)
        x0_chunk_buf[0:n_r, :] = tb0[0:n_r, :]
        eg24_buf[0:n_r, 128:256] = tb0[128 : 128 + n_r, :].astype(mat_dtype)
        if has_slot1:
            tb1 = lax.dot_general(
                ab_buf[1, :, :], hp_buf[1, :, :], (((0,), (0,)), ((), ())), **dot_kw
            )
            x0_chunk_buf[128 : 128 + n_r, :] = tb1[0:n_r, :]
            eg24_buf[n_r : 2 * n_r, 128:256] = tb1[128 : 128 + n_r, :].astype(mat_dtype)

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
        xg_a_buf[0:n_r, 128:256] = r0_mat[0:n_r, :]
        for r_off in range(0, n_r, _SEQ_PAD):
            eg24_buf[r_off : r_off + _SEQ_PAD, 0:128] = (
                x0_chunk_buf[r_off : r_off + _SEQ_PAD, :]
                + xg_a_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
            ).astype(mat_dtype)

        if has_slot1:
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
            xg_a_buf[0:n_r, 128:256] = r1_mat[0:n_r, :]
            for r_off in range(0, n_r, _SEQ_PAD):
                eg24_buf[n_r + r_off : n_r + r_off + _SEQ_PAD, 0:128] = (
                    x0_chunk_buf[128 + r_off : 128 + r_off + _SEQ_PAD, :]
                    + xg_a_buf[r_off : r_off + _SEQ_PAD, 128:256] * retro_alpha_1
                ).astype(mat_dtype)

        tot_rows = (2 * n_r) if has_slot1 else n_r
        _project_eg_and_censor_fwd(b_pair, n_games, tot_rows, stage_slot=stage_slot)

    def _scatter_24_res_body(g24, _):
        b0 = g24 * 24
        cur_slot = g24 & jnp.int32(1)
        if use_perm_hbm:
            prev_b = jnp.maximum(g24 - jnp.int32(2), jnp.int32(0)) * 24

            @pl.when((g24 >= 2) & (cur_slot == 0))
            def _wait_prev_res_s0():
                _wait_out_scatter(0, prev_b, 24)

            @pl.when((g24 >= 2) & (cur_slot == 1))
            def _wait_prev_res_s1():
                _wait_out_scatter(1, prev_b, 24)

        for t0, t1 in t_chunks:

            @pl.when(t0 < max_len)
            def _stage_h_res(_t0=t0, _t1=t1):
                for c8 in range(3):
                    h_stage[c8 * 8 : (c8 + 1) * 8, _t0:_t1, :] = jnp.swapaxes(
                        h_target[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                    )

        p24 = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, 24), :],
            lens_ref[pl.ds(b0, 24), :],
            t_total=t_total,
            retro_residual=True,
        )
        n_r3 = 3 * _SEQ_PAD
        dst_base = 0 if use_perm_hbm else b0
        s_slot: Any = cur_slot if use_perm_hbm else None
        _run_dual_pair_res_fwd(dst_base, p24, n_r3, 6, 0, 1, 2, 3, 4, 5, stage_slot=s_slot)
        _run_dual_pair_res_fwd(dst_base + 6, p24, n_r3, 6, 6, 7, 8, 9, 10, 11, stage_slot=s_slot)
        _run_dual_pair_res_fwd(
            dst_base + 12, p24, n_r3, 6, 12, 13, 14, 15, 16, 17, stage_slot=s_slot
        )
        _run_dual_pair_res_fwd(
            dst_base + 18, p24, n_r3, 6, 18, 19, 20, 21, 22, 23, stage_slot=s_slot
        )
        if use_perm_hbm:

            @pl.when(cur_slot == 0)
            def _start_res_s0():
                _start_out_scatter(0, b0, 24)

            @pl.when(cur_slot == 1)
            def _start_res_s1():
                _start_out_scatter(1, b0, 24)

    lax.fori_loop(0, n_24, _scatter_24_res_body, None)

    for t0, t1 in t_chunks:

        @pl.when(t0 < max_len)
        def _stage_h_res_tail(_t0=t0, _t1=t1):
            h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(h_target[_t0:_t1, pl.ds(b_tail, 8), :], 0, 1)

    p_tail = _pack_scatter_meta_n(
        ev_ref[b_tail:bt, :],
        lens_ref[b_tail:bt, :],
        t_total=t_total,
        retro_residual=True,
    )
    if use_perm_hbm:
        _wait_out_scatter(1, (n_24 - 2) * 24, 24)
        _run_dual_pair_res_fwd(0, p_tail, 3 * _SEQ_PAD, 6, 0, 1, 2, 3, 4, 5, stage_slot=1)
        _run_dual_pair_res_fwd(
            6, p_tail, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None, stage_slot=1
        )
        _start_out_scatter(1, b_tail, 8)
        _wait_out_scatter(0, (n_24 - 1) * 24, 24)
        _wait_out_scatter(1, b_tail, 8)
    else:
        _run_dual_pair_res_fwd(b_tail, p_tail, 3 * _SEQ_PAD, 6, 0, 1, 2, 3, 4, 5)
        _run_dual_pair_res_fwd(b_tail + 6, p_tail, 2 * _SEQ_PAD, 2, 6, 7, None, None, None, None)
