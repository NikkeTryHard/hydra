from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_scatter_res import (
    _run_stem_packed_bwd_scatter_res,
)
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_scatter_std import (
    _run_stem_packed_bwd_scatter_std,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import _pack_scatter_meta_n
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import _rmsnorm_bwd_n_games


def _make_stem_packed_bwd_scatter(refs: StemPackedBwdRefs) -> Any:
    W = refs.W
    aux_24_buf = refs.aux_24_buf
    deg24_buf = refs.deg24_buf
    dgam_8_acc = refs.dgam_8_acc
    dh_buf = refs.dh_buf
    dh_stage = refs.dh_stage
    dot_kw = refs.dot_kw
    dpos_40_acc = refs.dpos_40_acc
    dwout_acc = refs.dwout_acc
    eg24_buf = refs.eg24_buf
    eps = refs.eps
    ev_ref = refs.ev_ref
    fp32_matmul = refs.fp32_matmul
    gam_r = refs.gam_r
    h_stage = refs.h_stage
    h_tile_buf = refs.h_tile_buf
    lens_ref = refs.lens_ref
    mat_dtype = refs.mat_dtype
    max_len = refs.max_len
    pos_40_r = refs.pos_40_r
    pre_24_buf = refs.pre_24_buf
    retro_event_pool = refs.retro_event_pool
    retro_residual = refs.retro_residual
    t_chunks = refs.t_chunks
    t_total = refs.t_total
    w_censor_ref = refs.w_censor_ref
    wout = refs.wout
    xg_b_buf = refs.xg_b_buf

    def _eg_fused_scatter_rmsnorm_bwd_n_games(b0: Any, n_g: int) -> None:
        """Single-pass 6-game fused Event-GRU scatter FWD -> RMSNorm BWD -> scatter BWD.

        Builds `p_n`, `ab_buf[0:2]`, `hp_buf[0:2]` (and `ab_retro_buf[0:2]`, `r0_m`/`r1_m`)
        ONCE per 6-game pair (eliminating 2x Event-GRU scatter recomputation and halving XLU
        transposes), while preserving exact `(pre + pos) + eg` FP32 addition order and full
        `n_rows x W` MXU `dwout_acc` accumulation.
        """
        n_rows = n_g * _SEQ_PAD
        if t_total % 24 == 0:
            n_tc = t_total // 24

            def _stage_tc_bwd(tc, _):
                t0 = tc * 24

                @pl.when(t0 < max_len)
                def _do_stage():
                    if n_g == 24:

                        def _c8_bwd(c8, _):
                            h_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :] = jnp.swapaxes(
                                h_tile_buf[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_bwd, None)
                    else:
                        h_stage[0:8, pl.ds(t0, 24), :] = jnp.swapaxes(
                            h_tile_buf[pl.ds(t0, 24), pl.ds(b0, 8), :], 0, 1
                        )

            lax.fori_loop(0, n_tc, _stage_tc_bwd, None)
        else:
            for t0, t1 in t_chunks:

                @pl.when(t0 < max_len)
                def _stage_h_bwd(_t0=t0, _t1=t1):
                    if n_g == 24:

                        def _c8_bwd_g(c8, _):
                            h_stage[pl.ds(c8 * 8, 8), _t0:_t1, :] = jnp.swapaxes(
                                h_tile_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_bwd_g, None)
                    else:
                        h_stage[0:8, _t0:_t1, :] = jnp.swapaxes(
                            h_tile_buf[_t0:_t1, pl.ds(b0, 8), :], 0, 1
                        )

        p_n = _pack_scatter_meta_n(
            ev_ref[pl.ds(b0, n_g), :],
            lens_ref[pl.ds(b0, n_g), :],
            t_total=t_total,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
        )

        def _proj_add_and_rmsnorm_bwd_pair(local_base: Any, n_grp: int) -> None:
            dst_tok = local_base * _SEQ_PAD
            n_r_pair = n_grp * _SEQ_PAD
            w0 = 0
            while w0 < W:
                w_cur = min(256, W - w0)
                xg_b_buf[0:n_r_pair, 128 : 128 + w_cur] = lax.dot_general(
                    eg24_buf[pl.ds(dst_tok, n_r_pair), :],
                    wout[w0 : w0 + w_cur, :],
                    (((1,), (1,)), ((), ())),
                    **dot_kw,
                )

                def _add_pair_w(gi, _, _w0=w0, _w_cur=w_cur):
                    s_loc = pl.ds(gi * _SEQ_PAD, _SEQ_PAD)
                    s_dst = pl.ds(dst_tok + gi * _SEQ_PAD, _SEQ_PAD)
                    for c_sub in range(0, _w_cur, 128):
                        c0 = _w0 + c_sub
                        eg_f = xg_b_buf[s_loc, 128 + c_sub : 256 + c_sub]
                        if retro_residual:
                            wc_1 = w_censor_ref[:, c0 : c0 + 128][0:1, :]
                            eg_f = eg_f + xg_b_buf[s_loc, 0:128] * wc_1
                        eg_bf = eg_f.astype(jnp.bfloat16)
                        # Exact FWD addition order: (pre + pos) + eg_bf
                        s_f = (
                            pre_24_buf[s_dst, c0 : c0 + 128].astype(jnp.float32)
                            + pos_40_r[:, c0 : c0 + 128].astype(jnp.float32)
                        ) + eg_bf.astype(jnp.float32)
                        pre_24_buf[s_dst, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

                lax.fori_loop(0, n_grp, _add_pair_w, None)
                w0 += w_cur

            _rmsnorm_bwd_n_games(
                pre_24_buf,
                aux_24_buf,
                gam_r,
                dgam_8_acc,
                dpos_40_acc,
                g_start=local_base,
                n_g=n_grp,
                W=W,
                eps=eps,
            )
            d_pre_pair = pre_24_buf[pl.ds(dst_tok, n_r_pair), :]
            d_pre_m = d_pre_pair.astype(mat_dtype) if fp32_matmul else d_pre_pair
            deg24_buf[pl.ds(dst_tok, n_r_pair), :] = lax.dot_general(
                d_pre_m, wout, (((1,), (0,)), ((), ())), **dot_kw
            ).astype(mat_dtype)

        refs.n_g = n_g
        refs.p_n = p_n
        refs._proj_add_and_rmsnorm_bwd_pair = _proj_add_and_rmsnorm_bwd_pair
        if retro_residual:
            _run_stem_packed_bwd_scatter_res(refs)
        else:
            _run_stem_packed_bwd_scatter_std(refs)

        d_pre_n = pre_24_buf[0:n_rows, :]
        d_pre_m = d_pre_n.astype(mat_dtype) if fp32_matmul else d_pre_n
        dwout_acc[...] = dwout_acc[...] + lax.dot_general(
            d_pre_m, eg24_buf[0:n_rows, :], (((0,), (0,)), ((), ())), **dot_kw
        )

        if t_total % 24 == 0:
            n_tc = t_total // 24

            def _scatter_tc_bwd(tc, _):
                t0 = tc * 24

                @pl.when(t0 < max_len)
                def _do_scatter():
                    if n_g == 24:

                        def _c8_sc(c8, _):
                            dh_buf[pl.ds(t0, 24), pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                dh_stage[pl.ds(c8 * 8, 8), pl.ds(t0, 24), :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_sc, None)
                    else:
                        dh_buf[pl.ds(t0, 24), pl.ds(b0, 8), :] = jnp.swapaxes(
                            dh_stage[0:8, pl.ds(t0, 24), :], 0, 1
                        )

            lax.fori_loop(0, n_tc, _scatter_tc_bwd, None)
        else:
            for t0, t1 in t_chunks:

                @pl.when(t0 < max_len)
                def _scatter_dh(_t0=t0, _t1=t1):
                    if n_g == 24:

                        def _c8_sc_g(c8, _):
                            dh_buf[_t0:_t1, pl.ds(b0 + c8 * 8, 8), :] = jnp.swapaxes(
                                dh_stage[pl.ds(c8 * 8, 8), _t0:_t1, :], 0, 1
                            )

                        lax.fori_loop(0, 3, _c8_sc_g, None)
                    else:
                        dh_buf[_t0:_t1, pl.ds(b0, 8), :] = jnp.swapaxes(
                            dh_stage[0:8, _t0:_t1, :], 0, 1
                        )

    return _eg_fused_scatter_rmsnorm_bwd_n_games
