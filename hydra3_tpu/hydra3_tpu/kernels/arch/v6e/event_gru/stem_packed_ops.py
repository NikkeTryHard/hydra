from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _SUPPORTED_T_TOTALS,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import compute_next_info
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import _BT_DUAL256
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_fwd import _event_gru_stem_packed_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_vjp_bwd import _event_gru_stem_packed_bwd
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import _PACKED_FEAT_LUT_U32_NP


def _prep_gru_stem_inputs(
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
    stem_w: jax.Array,
    w_ext: jax.Array | None,
    pos_emb: jax.Array,
    gamma: jax.Array,
    *,
    k_pub: int,
    has_priv: bool,
    fp32_matmul: bool,
    retro_event_pool: bool,
    retro_residual: bool,
):
    """Prepare all Event-GRU + Packed-Stem inputs/weights/tables once per call."""
    B, T = events_u32.shape
    t_total = int(T)
    assert t_total in _SUPPORTED_T_TOTALS, f"Expected T in {_SUPPORTED_T_TOTALS}, got {t_total}"
    assert B >= _BT_DUAL256 and B % _BT_DUAL256 == 0, (
        f"Option 2C fused Event-GRU+Stem requires B % 512 == 0, got B={B}"
    )
    W = w_out_proj.shape[0]
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    zero_m = jnp.zeros((), dtype=mat_dtype)

    ev_u32 = events_u32.astype(jnp.uint32)
    l_i32 = jnp.clip(event_lens.astype(jnp.int32), 0, t_total)
    if retro_residual:
        next_info, has_next = compute_next_info(ev_u32, l_i32, return_has_next=True)
        ev_u32 = (
            (ev_u32 & jnp.uint32(0xC03FFFFF))
            | ((next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22))
            | (has_next.astype(jnp.uint32) << jnp.uint32(29))
        )
    elif retro_event_pool:
        next_info = compute_next_info(ev_u32, l_i32)
        ev_u32 = (ev_u32 & jnp.uint32(0xE03FFFFF)) | (
            (next_info.astype(jnp.uint32) & jnp.uint32(0x7F)) << jnp.uint32(22)
        )
    ev_bt_128 = jnp.pad(ev_u32, ((0, 0), (0, 128 - t_total)))
    lens_128 = jnp.broadcast_to(l_i32[:, None], (B, 128))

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

    w_pub_t = jnp.swapaxes(stem_w[:, :k_pub].astype(jnp.bfloat16), 0, 1)
    if k_pub < 128:
        w_pub_t = jnp.pad(w_pub_t, ((0, 128 - k_pub), (0, 0)), constant_values=jnp.bfloat16(0.0))
    w_priv_t = jnp.swapaxes(stem_w[:, k_pub:].astype(jnp.bfloat16), 0, 1) if has_priv else None
    w_ext_t = jnp.swapaxes(w_ext.astype(jnp.bfloat16), 0, 1) if w_ext is not None else None
    pos_40 = jnp.pad(
        pos_emb.astype(jnp.bfloat16), ((0, 1), (0, 0)), constant_values=jnp.bfloat16(0.0)
    )
    gam_8 = jnp.broadcast_to(gamma.astype(jnp.bfloat16)[None, :], (8, W))
    lut_feat_u32 = jnp.asarray(_PACKED_FEAT_LUT_U32_NP)
    return (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    )


@partial(
    jax.custom_vjp,
    nondiff_argnums=(22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33),
)
def _event_gru_stem_packed_op(
    # Differentiable Event-GRU params (0..9, plus optional 10..11)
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
    retro_alpha: jax.Array | None,
    w_censor: jax.Array | None,
    # Differentiable Stem params (12..15)
    stem_w: jax.Array,
    pos_emb: jax.Array,
    gamma: jax.Array,
    w_ext: jax.Array | None,
    # Non-differentiable integer/bitcast inputs (16..21)
    events_u32: jax.Array,
    event_lens: jax.Array,
    tok_tile_u32: jax.Array,
    tok_meta_u16: jax.Array,
    priv_u16: jax.Array | None,
    ext_u16: jax.Array | None,
    # Static nondiff args (22..33)
    n_sb: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    fp32_matmul: bool,
    retro_event_pool: bool,
    retro_residual: bool,
    interpret: bool | Any,
    lp_scheduler: bool | None,
    t_total: int,
) -> jax.Array:
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    W = w_out_proj.shape[0]
    (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    ) = _prep_gru_stem_inputs(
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
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
        fp32_matmul=fp32_matmul,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
    )
    retro_alpha_8 = (
        jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
        if (retro_residual and retro_alpha is not None)
        else None
    )
    w_censor_8 = (
        jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
        if (retro_residual and w_censor is not None)
        else None
    )
    r0_sb, _ = _event_gru_stem_packed_fwd_pallas(
        ev_bt_128,
        lens_128,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        t_total=t_total,
        n_sb=n_sb,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        emit_h_all=False,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )
    return r0_sb


def _event_gru_stem_packed_fwd(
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
    stem_w,
    pos_emb,
    gamma,
    w_ext,
    events_u32,
    event_lens,
    tok_tile_u32,
    tok_meta_u16,
    priv_u16,
    ext_u16,
    n_sb,
    k_pub,
    k_priv,
    k_ext,
    eps,
    s3_zero_suited_green,
    fp32_matmul,
    retro_event_pool,
    retro_residual,
    interpret,
    lp_scheduler,
    t_total,
):
    has_priv = priv_u16 is not None
    has_ext = (ext_u16 is not None) and (w_ext is not None)
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    W = w_out_proj.shape[0]
    (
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
    ) = _prep_gru_stem_inputs(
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
        stem_w,
        w_ext if has_ext else None,
        pos_emb,
        gamma,
        k_pub=k_pub,
        has_priv=has_priv,
        fp32_matmul=fp32_matmul,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
    )
    retro_alpha_8 = (
        jnp.broadcast_to(retro_alpha.astype(jnp.float32)[None, :], (8, 128))
        if (retro_residual and retro_alpha is not None)
        else None
    )
    w_censor_8 = (
        jnp.broadcast_to(w_censor.astype(jnp.float32)[None, :], (8, W))
        if (retro_residual and w_censor is not None)
        else None
    )
    r0_sb, h_all_tb = _event_gru_stem_packed_fwd_pallas(
        ev_bt_128,
        lens_128,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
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
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        t_total=t_total,
        n_sb=n_sb,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        emit_h_all=True,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )
    assert h_all_tb is not None
    # Zero-element dtype carriers preserve exact param dtypes without extra HBM
    dts = (
        jnp.empty((0,), dtype=emb_table.dtype),
        jnp.empty((0,), dtype=dw1_w.dtype),
        jnp.empty((0,), dtype=dw1_b.dtype),
        jnp.empty((0,), dtype=dw2_w.dtype),
        jnp.empty((0,), dtype=dw2_b.dtype),
        jnp.empty((0,), dtype=gru_wx.dtype),
        jnp.empty((0,), dtype=gru_wh.dtype),
        jnp.empty((0,), dtype=gru_bx.dtype),
        jnp.empty((0,), dtype=gru_bh.dtype),
        jnp.empty((0,), dtype=w_out_proj.dtype),
        jnp.empty((0,), dtype=retro_alpha.dtype)
        if (retro_residual and retro_alpha is not None)
        else None,
        jnp.empty((0,), dtype=w_censor.dtype)
        if (retro_residual and w_censor is not None)
        else None,
        jnp.empty((0,), dtype=stem_w.dtype),
        jnp.empty((0,), dtype=pos_emb.dtype),
        jnp.empty((0,), dtype=gamma.dtype),
        jnp.empty((0,), dtype=w_ext.dtype) if (has_ext and w_ext is not None) else None,
    )
    res = (
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_u16,
        priv_u16,
        ext_u16 if has_ext else None,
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
        w_censor_8,
        w_pub_t,
        w_priv_t,
        w_ext_t,
        pos_40,
        gam_8,
        lut_feat_u32,
        dts,
    )
    return r0_sb, res


_event_gru_stem_packed_op.defvjp(_event_gru_stem_packed_fwd, _event_gru_stem_packed_bwd)
