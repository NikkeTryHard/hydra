from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_LEN,
    _event_gru_dual256_enabled,
    _event_gru_sort_lens_enabled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_fwd import _fused_event_gru_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_op import make_event_gru_fused_vmem_op
from hydra3_tpu.kernels.arch.v6e.event_gru.prep import _prep_fused_inputs

_CACHED_FUSED_OPS: dict[tuple[Any, bool, bool | None, bool, bool, bool, bool, bool], Any] = {}


def event_gru_fused_vmem(
    params: dict[str, jax.Array],
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    save_cache: bool = False,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    op: Any = None,
    lp_scheduler: bool | None = None,
    return_padded_40: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Drop-in Pass-3 VMEM-fused full Event-GRU entrypoint matching `model.event_gru_forward`.

    Args:
        params: Model parameter dict containing `event_gru.*` weights.
        events_u32: `[B, T]` uint32 packed PublicEventV72 stream (`T in {72, 96, 112}`).
        event_lens: `[B]` int32 active event lengths in `0..T`.
        save_cache: If True, also returns `{"h_all_tb": [T, B, 128]}` for diagnostics.
        fp32_matmul: Optional pure-FP32 mode for exact numerical verification (default False = BF16 MXU).
        interpret: Run Pallas kernel under CPU interpret mode (`detect_races=True`).
        op: Optional pre-built operator from `make_event_gru_fused_vmem_op(interpret=...)`.
        lp_scheduler: Optional override for `make_tpu_compiler_params(lp_scheduler=...)`.
        return_padded_40: If True, returns `[B_pad, 40, W]` directly (zero slice in Fwd & zero
            39->40 pad in Bwd, for direct handoff into `stem_pack_3g_vmem`).
        retro_event_pool: If True (and `retro_residual=False`), enables legacy hard-replacement
            Retrospective Event Pooling on tile tokens `0..33`.
        retro_residual: If True, enables Report #5 §7.1-7.2 residual `retro_alpha` + right-censoring
            `R_f^obs` / `C_f * w_censor` pooling on tile tokens `0..33`.
        dual256: Optional override for `HYDRA3_EVENT_GRU_DUAL256` Dual-256 (`bt=512`) mode.
        sort_lens: Optional override for `HYDRA3_EVENT_GRU_SORT_LENS` local length sort + indexed HBM DMA.

    Returns:
        `eg_proj` of shape `[B, 39, W]` (or `[B_pad, 40, W]` if `return_padded_40=True`),
        or `(eg_proj, cache)`.
    """
    want_res = bool(retro_residual)
    want_retro = bool(retro_event_pool) and (not want_res)
    use_dual = _event_gru_dual256_enabled() if dual256 is None else bool(dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)

    if save_cache:
        B, T = events_u32.shape
        t_total = int(T)
        W = params["event_gru.w_out_proj"].shape[0]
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
            _,
        ) = _prep_fused_inputs(
            events_u32,
            event_lens,
            params["event_gru.emb_table"],
            params["event_gru.dw1_w"],
            params["event_gru.dw1_b"],
            params["event_gru.dw2_w"],
            params["event_gru.dw2_b"],
            params["event_gru.gru_wx"],
            params["event_gru.gru_wh"],
            params["event_gru.gru_bx"],
            params["event_gru.gru_bh"],
            params["event_gru.w_out_proj"],
            fp32_matmul=fp32_matmul,
            retro_event_pool=want_retro,
            retro_residual=want_res,
            dual256=use_dual,
            sort_lens=False,
        )
        ra_8 = (
            jnp.broadcast_to(params["event_gru.retro_alpha"].astype(jnp.float32)[None, :], (8, 128))
            if want_res
            else None
        )
        wc_8 = (
            jnp.broadcast_to(params["event_gru.w_censor"].astype(jnp.float32)[None, :], (8, W))
            if want_res
            else None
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
            retro_event_pool=want_retro,
            retro_residual=want_res,
            retro_alpha_8=ra_8,
            w_censor_8=wc_8,
        )
        assert h_all_tb is not None
        out_ret = out_pad if return_padded_40 else out_pad[:B, :_SEQ_LEN, :]
        return out_ret, {"h_all_tb": h_all_tb[:, :B, :]}

    if op is not None:
        if want_res:
            if not getattr(op, "retro_residual", False):
                op = getattr(op, "retro_res", None)
        elif want_retro:
            if getattr(op, "retro_residual", False) or (not getattr(op, "retro_event_pool", False)):
                op = getattr(op, "retro", None)
        else:
            if getattr(op, "retro_residual", False) or getattr(op, "retro_event_pool", False):
                op = None
    is_interp = bool(interpret)
    if op is None:
        key = (
            is_interp if isinstance(interpret, bool) else interpret,
            bool(fp32_matmul),
            lp_scheduler,
            bool(return_padded_40),
            want_retro,
            want_res,
            use_dual,
            use_sort,
        )
        op = _CACHED_FUSED_OPS.get(key)
        if op is None:
            op = make_event_gru_fused_vmem_op(
                interpret=interpret,
                fp32_matmul=fp32_matmul,
                lp_scheduler=lp_scheduler,
                return_padded_40=return_padded_40,
                retro_event_pool=want_retro,
                retro_residual=want_res,
                dual256=use_dual,
                sort_lens=use_sort,
            )
            _CACHED_FUSED_OPS[key] = op
    elif return_padded_40 and hasattr(op, "padded_40"):
        op = op.padded_40
    base_args = (
        events_u32,
        event_lens,
        params["event_gru.emb_table"],
        params["event_gru.dw1_w"],
        params["event_gru.dw1_b"],
        params["event_gru.dw2_w"],
        params["event_gru.dw2_b"],
        params["event_gru.gru_wx"],
        params["event_gru.gru_wh"],
        params["event_gru.gru_bx"],
        params["event_gru.gru_bh"],
        params["event_gru.w_out_proj"],
    )
    if want_res:
        return op(*base_args, params["event_gru.retro_alpha"], params["event_gru.w_censor"])
    return op(*base_args)
