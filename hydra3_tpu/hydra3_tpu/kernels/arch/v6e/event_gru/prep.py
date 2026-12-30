from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _SUPPORTED_T_TOTALS,
    _choose_fused_bt,
    _event_gru_sort_lens_enabled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import compute_next_info


def _prep_fused_inputs(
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
    *,
    fp32_matmul: bool = False,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    dual256: bool | None = None,
    sort_lens: bool | None = None,
):
    B, T = events_u32.shape
    t_total = int(T)
    assert t_total in _SUPPORTED_T_TOTALS, f"Expected T in {_SUPPORTED_T_TOTALS}, got {t_total}"
    W = w_out_proj.shape[0]
    bt, b_pad = _choose_fused_bt(B, W, fp32_matmul=fp32_matmul, t_total=t_total, dual256=dual256)
    use_sort = _event_gru_sort_lens_enabled() if sort_lens is None else bool(sort_lens)
    want_sort = use_sort and (bt == 512) and (b_pad // bt >= 2)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.float32(0.0) if fp32_matmul else jnp.bfloat16(0.0)

    ev_u32 = events_u32.astype(jnp.uint32)
    l_pad = jnp.clip(event_lens.astype(jnp.int32), 0, t_total)
    if b_pad > B:
        ev_u32 = jnp.pad(ev_u32, ((0, b_pad - B), (0, 0)))
        l_pad = jnp.pad(l_pad, (0, b_pad - B))

    perm: jax.Array | None = None
    if want_sort:
        l_pad, perm = lax.sort_key_val(l_pad, lax.iota(jnp.int32, b_pad))
        ev_u32 = ev_u32[perm]

    if retro_residual:
        next_info, has_next = compute_next_info(ev_u32, l_pad, return_has_next=True)
        # Pack next_info (bits 22..28) and exact 1-bit right-censor indicator c_t (bit 29) for 0 HBM!
        ev_u32 = (
            (ev_u32 & jnp.uint32(0xC03FFFFF))
            | ((next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22))
            | (has_next.astype(jnp.uint32) << jnp.uint32(29))
        )
    elif retro_event_pool:
        next_info = compute_next_info(ev_u32, l_pad)
        # Pack next_info (0..T-1 < 128) into unused reserved bits 22..28 so Bwd gets it for 0 HBM!
        ev_u32 = (ev_u32 & jnp.uint32(0xE03FFFFF)) | (
            (next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22)
        )
    ev_bt_128 = jnp.pad(ev_u32, ((0, 0), (0, 128 - t_total)))
    lens_128 = jnp.broadcast_to(l_pad[:, None], (b_pad, 128))

    emb_128 = jnp.pad(
        emb_table.astype(mat_dtype), ((0, 128 - _EMB_ROWS), (0, 0)), constant_values=zero_m
    )
    dw1_w_5x8 = jnp.broadcast_to(dw1_w.astype(jnp.float32)[:, None, :], (5, 8, 128))
    dw1_b_8 = jnp.broadcast_to(dw1_b.astype(jnp.float32)[None, :], (8, 128))
    dw2_w_5x8 = jnp.broadcast_to(dw2_w.astype(jnp.float32)[:, None, :], (5, 8, 128))
    dw2_b_8 = jnp.broadcast_to(dw2_b.astype(jnp.float32)[None, :], (8, 128))
    wx_m = gru_wx.astype(mat_dtype)
    wh_m = gru_wh.astype(mat_dtype)
    bx_8 = jnp.broadcast_to(gru_bx.astype(jnp.float32)[None, :], (8, 384))
    bh_8 = jnp.broadcast_to(gru_bh.astype(jnp.float32)[None, :], (8, 384))
    wout_m = w_out_proj.astype(mat_dtype)
    return (
        bt,
        b_pad,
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
    )
