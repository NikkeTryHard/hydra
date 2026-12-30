from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _EMB_ROWS
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_bwd import _event_gru_stem_packed_bwd_pallas


def _event_gru_stem_packed_bwd(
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
    res,
    d_r0_sb,
):
    del n_sb
    (
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_u16,
        priv_u16,
        ext_u16,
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
    ) = res
    has_priv = priv_u16 is not None
    has_ext = ext_u16 is not None
    tok_meta_bf16 = lax.bitcast_convert_type(tok_meta_u16, jnp.bfloat16)
    priv_bf16 = lax.bitcast_convert_type(priv_u16, jnp.bfloat16) if has_priv else None
    ext_bf16 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16) if has_ext else None
    d_r0_bf = d_r0_sb if d_r0_sb.dtype == jnp.bfloat16 else d_r0_sb.astype(jnp.bfloat16)

    outs = _event_gru_stem_packed_bwd_pallas(
        ev_bt_128,
        lens_128,
        h_all_tb,
        tok_tile_u32,
        tok_meta_bf16,
        priv_bf16,
        ext_bf16,
        d_r0_bf,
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
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        eps=eps,
        s3_zero_suited_green=s3_zero_suited_green,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        retro_alpha_8=retro_alpha_8,
        w_censor_8=w_censor_8,
    )

    (
        d_emb128,
        d_dw1w_5x8,
        d_dw1b_8,
        d_dw2w_5x8,
        d_dw2b_8,
        d_wx,
        d_wh,
        d_bx8,
        d_bh8,
        d_wout,
    ) = outs[0:10]
    o_i = 10
    d_alpha8 = outs[o_i] if retro_residual else None
    d_wcensor8 = outs[o_i + 1] if retro_residual else None
    if retro_residual:
        o_i += 2
    dw_pub_raw = outs[o_i]
    o_i += 1
    dw_priv_raw = outs[o_i] if has_priv else None
    if has_priv:
        o_i += 1
    dw_ext_raw = outs[o_i] if has_ext else None
    if has_ext:
        o_i += 1
    dpos_40 = outs[o_i]
    dgam_8 = outs[o_i + 1]

    d_emb = d_emb128[:_EMB_ROWS, :].astype(dts[0].dtype)
    d_dw1_w = jnp.sum(d_dw1w_5x8, axis=1).astype(dts[1].dtype)
    d_dw1_b = jnp.sum(d_dw1b_8, axis=0).astype(dts[2].dtype)
    d_dw2_w = jnp.sum(d_dw2w_5x8, axis=1).astype(dts[3].dtype)
    d_dw2_b = jnp.sum(d_dw2b_8, axis=0).astype(dts[4].dtype)
    d_gru_wx = d_wx.astype(dts[5].dtype)
    d_gru_wh = d_wh.astype(dts[6].dtype)
    d_gru_bx = jnp.sum(d_bx8, axis=0).astype(dts[7].dtype)
    d_gru_bh = jnp.sum(d_bh8, axis=0).astype(dts[8].dtype)
    d_w_out_proj = d_wout.astype(dts[9].dtype)
    d_retro_alpha = (
        jnp.sum(d_alpha8, axis=0).astype(dts[10].dtype)
        if (retro_residual and d_alpha8 is not None and dts[10] is not None)
        else None
    )
    d_w_censor = (
        jnp.sum(d_wcensor8, axis=0).astype(dts[11].dtype)
        if (retro_residual and d_wcensor8 is not None and dts[11] is not None)
        else None
    )

    dw_pub = dw_pub_raw[:, :k_pub] if k_pub < 128 else dw_pub_raw
    if has_priv:
        assert dw_priv_raw is not None
        d_stem_w = jnp.concatenate([dw_pub, dw_priv_raw], axis=1).astype(dts[12].dtype)
    else:
        d_stem_w = dw_pub.astype(dts[12].dtype)
    d_pos_emb = dpos_40[:SEQ_LEN, :].astype(dts[13].dtype)
    d_gamma = jnp.sum(dgam_8, axis=0).astype(dts[14].dtype)
    d_w_ext = (
        dw_ext_raw.astype(dts[15].dtype)
        if (has_ext and dw_ext_raw is not None and dts[15] is not None)
        else None
    )

    return (
        d_emb,
        d_dw1_w,
        d_dw1_b,
        d_dw2_w,
        d_dw2_b,
        d_gru_wx,
        d_gru_wh,
        d_gru_bx,
        d_gru_bh,
        d_w_out_proj,
        d_retro_alpha,
        d_w_censor,
        d_stem_w,
        d_pos_emb,
        d_gamma,
        d_w_ext,
        None,
        None,
        None,
        None,
        None,
        None,
    )
