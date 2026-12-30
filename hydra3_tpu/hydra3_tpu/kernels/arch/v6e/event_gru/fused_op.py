from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _SEQ_LEN,
    _SEQ_PAD,
    _choose_fused_bt,
    _event_gru_dual256_enabled,
    _event_gru_sort_lens_enabled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_bwd import _fused_event_gru_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_fwd import _fused_event_gru_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_op_helpers import (
    _make_fused_op_bwd,
    _make_fused_op_fwd,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.prep import _prep_fused_inputs
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import FusedOpBwdRefs, FusedOpFwdRefs


def make_event_gru_fused_vmem_op(
    *,
    interpret: bool | Any = False,
    fp32_matmul: bool = False,
    lp_scheduler: bool | None = None,
    return_padded_40: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
):
    """Build Pass-3 fully VMEM-fused Event-GRU operator with exact `@jax.custom_vjp`.

    Signatures:
    - `retro_residual=False` (standard or legacy hard-replacement `retro_event_pool=True`):
        op(events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
           gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj)
    - `retro_residual=True` (Report #5 §7.1-7.2 residual `retro_alpha` + right-censoring `w_censor`):
        op(events_u32, event_lens, emb_table, dw1_w, dw1_b, dw2_w, dw2_b,
           gru_wx, gru_wh, gru_bx, gru_bh, w_out_proj, retro_alpha, w_censor)

    Returns `[B, 39, W]` (default) or `[B_pad, 40, W]` (`return_padded_40=True`, zero HBM slice/pad!).
    Inference writes ONLY `eg_proj` to HBM (zero `h_all_tb` write).
    Training (`jax.grad` / `value_and_grad`) saves ONLY `h_all_tb [T, B_pad, 128]` BF16
    and recomputes conv/scatter intermediates strictly inside VMEM.
    """
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    if retro_residual:

        @jax.custom_vjp
        def _fused_res_op(
            events_u32: jax.Array,
            event_lens: jax.Array,
            emb_table: jax.Array,
            dw1_w: jax.Array,
            dw1_b: jax.Array,
            dw2_w: jax.Array,
            dw2_b: jax.Array,
            gru_wx: jax.Array,
            gru_wh: jax.Array,
            gru_bx: jax.Array,
            gru_bh: jax.Array,
            w_out_proj: jax.Array,
            retro_alpha: jax.Array,
            w_censor: jax.Array,
        ) -> jax.Array:
            B, T = events_u32.shape
            t_total = int(T)
            W = w_out_proj.shape[0]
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
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            retro_alpha_8 = jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
            w_censor_8 = jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
            out_pad, _ = _fused_event_gru_fwd_pallas(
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
                emit_h_all=False,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
                w_censor_8=w_censor_8,
                perm=perm,
            )
            return out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]

        def _fwd_res(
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
            retro_alpha,
            w_censor,
        ):
            B, T = events_u32.shape
            t_total = int(T)
            W = w_out_proj.shape[0]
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
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            retro_alpha_8 = jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
            w_censor_8 = jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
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
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
                w_censor_8=w_censor_8,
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
                    retro_alpha,
                    w_censor,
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
                retro_alpha_8,
                perm,
                dt_carriers,
            )
            return (out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]), res

        def _bwd_res(res, d_out: jax.Array):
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
                retro_alpha_8,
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
                dalpha_8,
                dw_censor_8,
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
                retro_residual=True,
                retro_alpha_8=retro_alpha_8,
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
                jnp.sum(dalpha_8, axis=0),
                jnp.sum(dw_censor_8, axis=0),
            )
            typed_grads = tuple(g.astype(c.dtype) for g, c in zip(grads, dt_carriers))
            return (None, None, *typed_grads)

        _fused_res_op.defvjp(_fwd_res, _bwd_res)
        _fused_res_op.retro_event_pool = False  # type: ignore[attr-defined]
        _fused_res_op.retro_residual = True  # type: ignore[attr-defined]
        _fused_res_op.dual256 = use_dual  # type: ignore[attr-defined]
        _fused_res_op.sort_lens = use_sort  # type: ignore[attr-defined]
        if not return_padded_40:
            _fused_res_op.padded_40 = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
                interpret=interpret,
                fp32_matmul=fp32_matmul,
                lp_scheduler=lp_scheduler,
                return_padded_40=True,
                retro_residual=True,
                dual256=use_dual,
                sort_lens=use_sort,
            )
        return _fused_res_op

    @jax.custom_vjp
    def _fused_op(
        events_u32: jax.Array,
        event_lens: jax.Array,
        emb_table: jax.Array,
        dw1_w: jax.Array,
        dw1_b: jax.Array,
        dw2_w: jax.Array,
        dw2_b: jax.Array,
        gru_wx: jax.Array,
        gru_wh: jax.Array,
        gru_bx: jax.Array,
        gru_bh: jax.Array,
        w_out_proj: jax.Array,
    ) -> jax.Array:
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
        out_pad, _ = _fused_event_gru_fwd_pallas(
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
            emit_h_all=False,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            perm=perm,
        )
        return out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]

    _fwd = _make_fused_op_fwd(
        FusedOpFwdRefs(
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            return_padded_40=return_padded_40,
            use_dual=use_dual,
            use_sort=use_sort,
        )
    )

    _bwd = _make_fused_op_bwd(
        FusedOpBwdRefs(
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            mat_dtype=mat_dtype,
            retro_event_pool=retro_event_pool,
            return_padded_40=return_padded_40,
            use_dual=use_dual,
        )
    )

    _fused_op.defvjp(_fwd, _bwd)
    _fused_op.retro_event_pool = bool(retro_event_pool)  # type: ignore[attr-defined]
    _fused_op.retro_residual = False  # type: ignore[attr-defined]
    _fused_op.dual256 = use_dual  # type: ignore[attr-defined]
    _fused_op.sort_lens = use_sort  # type: ignore[attr-defined]
    if not return_padded_40:
        _fused_op.padded_40 = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=True,
            retro_event_pool=retro_event_pool,
            dual256=use_dual,
            sort_lens=use_sort,
        )
    if not retro_event_pool:
        _fused_op.retro = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=return_padded_40,
            retro_event_pool=True,
            dual256=use_dual,
            sort_lens=use_sort,
        )
        _fused_op.retro_res = make_event_gru_fused_vmem_op(  # type: ignore[attr-defined]
            interpret=interpret,
            fp32_matmul=fp32_matmul,
            lp_scheduler=lp_scheduler,
            return_padded_40=return_padded_40,
            retro_residual=True,
            dual256=use_dual,
            sort_lens=use_sort,
        )
    return _fused_op
