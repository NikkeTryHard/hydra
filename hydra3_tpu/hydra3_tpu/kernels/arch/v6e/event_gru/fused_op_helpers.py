from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _SEQ_LEN,
    _SEQ_PAD,
    _choose_fused_bt,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_bwd import _fused_event_gru_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_fwd import _fused_event_gru_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.prep import _prep_fused_inputs
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import FusedOpBwdRefs, FusedOpFwdRefs


def _make_fused_op_fwd(refs: FusedOpFwdRefs) -> Any:
    fp32_matmul = refs.fp32_matmul
    interpret = refs.interpret
    lp_scheduler = refs.lp_scheduler
    retro_event_pool = refs.retro_event_pool
    return_padded_40 = refs.return_padded_40
    use_dual = refs.use_dual
    use_sort = refs.use_sort

    def _fwd(
        events_u32,
        event_lens,
        emb_table,
        dw1_w,
        dw1_b,
        dw2_w,
        dw2_b,
        gru_wx,
        gru_wh,
        gru_bx,
        gru_bh,
        w_out_proj,
    ):
        B, T = events_u32.shape
        t_total = int(T)
        (
            bt,
            _,
            ev_bt_128,
            lens_128,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            perm,
        ) = _prep_fused_inputs(
            events_u32,
            event_lens,
            emb_table,
            dw1_w,
            dw1_b,
            dw2_w,
            dw2_b,
            gru_wx,
            gru_wh,
            gru_bx,
            gru_bh,
            w_out_proj,
            fp32_matmul=fp32_matmul,
            retro_event_pool=retro_event_pool,
            dual256=use_dual,
            sort_lens=use_sort,
        )
        out_pad, h_all_tb = _fused_event_gru_fwd_pallas(
            ev_bt_128,
            lens_128,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            bt=bt,
            t_total=t_total,
            emit_h_all=True,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                emb_table,
                dw1_w,
                dw1_b,
                dw2_w,
                dw2_b,
                gru_wx,
                gru_wh,
                gru_bx,
                gru_bh,
                w_out_proj,
            )
        )
        res = (
            ev_bt_128,
            lens_128,
            h_all_tb,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            perm,
            dt_carriers,
        )
        return (out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]), res

    return _fwd


def _make_fused_op_bwd(refs: FusedOpBwdRefs) -> Any:
    fp32_matmul = refs.fp32_matmul
    interpret = refs.interpret
    lp_scheduler = refs.lp_scheduler
    mat_dtype = refs.mat_dtype
    retro_event_pool = refs.retro_event_pool
    return_padded_40 = refs.return_padded_40
    use_dual = refs.use_dual

    def _bwd(res, d_out: jax.Array):
        (
            ev_bt_128,
            lens_128,
            h_all_tb,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            perm,
            dt_carriers,
        ) = res
        if return_padded_40:
            b_pad_in, s_in, W = d_out.shape
            assert s_in == _SEQ_PAD and b_pad_in == ev_bt_128.shape[0], (
                f"Expected padded d_out ({ev_bt_128.shape[0]}, {_SEQ_PAD}, {W}), got {d_out.shape}"
            )
            bt, _ = _choose_fused_bt(
                b_pad_in,
                W,
                fp32_matmul=fp32_matmul,
                t_total=int(h_all_tb.shape[0]),
                dual256=use_dual,
            )
            d_out_pad = d_out.astype(mat_dtype)
        else:
            B, _, W = d_out.shape
            bt, b_pad = _choose_fused_bt(
                B,
                W,
                fp32_matmul=fp32_matmul,
                t_total=int(h_all_tb.shape[0]),
                dual256=use_dual,
            )
            d_out_pad = jnp.pad(
                d_out.astype(mat_dtype),
                ((0, b_pad - B), (0, _SEQ_PAD - _SEQ_LEN), (0, 0)),
                constant_values=jnp.zeros((), dtype=mat_dtype),
            )
        (
            demb_128,
            ddw1w_5x8,
            ddw1b_8,
            ddw2w_5x8,
            ddw2b_8,
            dwx,
            dwh,
            dbx_8,
            dbh_8,
            dwout,
        ) = _fused_event_gru_bwd_pallas(
            ev_bt_128,
            lens_128,
            h_all_tb,
            d_out_pad,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            bt=bt,
            t_total=int(h_all_tb.shape[0]),
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
        )
        grads = (
            demb_128[:_EMB_ROWS, :],
            jnp.sum(ddw1w_5x8, axis=1),
            jnp.sum(ddw1b_8, axis=0),
            jnp.sum(ddw2w_5x8, axis=1),
            jnp.sum(ddw2b_8, axis=0),
            dwx,
            dwh,
            jnp.sum(dbx_8, axis=0),
            jnp.sum(dbh_8, axis=0),
            dwout,
        )
        typed_grads = tuple(g.astype(c.dtype) for g, c in zip(grads, dt_carriers))
        return (None, None, *typed_grads)

    return _bwd
