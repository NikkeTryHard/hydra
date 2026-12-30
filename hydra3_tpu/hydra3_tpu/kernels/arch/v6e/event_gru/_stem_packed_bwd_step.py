from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _SEQ_PAD
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _rmsnorm_bwd_n_games,
    _unpack_dr0_sb_to_24,
    _unpack_packed_n_to_tok40,
)


def _make_stem_packed_bwd_step(refs: StemPackedBwdRefs) -> Any:
    W = refs.W
    _eg_fused_scatter_rmsnorm_bwd_n_games = refs._eg_fused_scatter_rmsnorm_bwd_n_games
    aux_24_buf = refs.aux_24_buf
    dgam_8_acc = refs.dgam_8_acc
    dpos_40_acc = refs.dpos_40_acc
    dr0_stage = refs.dr0_stage
    dw_ext_acc = refs.dw_ext_acc
    dw_priv_acc = refs.dw_priv_acc
    dw_pub_acc = refs.dw_pub_acc
    eps = refs.eps
    ext_24_buf = refs.ext_24_buf
    ext_stage = refs.ext_stage
    feat_buf = refs.feat_buf
    gam_r = refs.gam_r
    has_ext = refs.has_ext
    has_priv = refs.has_priv
    k_ext = refs.k_ext
    k_priv = refs.k_priv
    k_pub = refs.k_pub
    lut_r = refs.lut_r
    meta_stage = refs.meta_stage
    n_act_chunks = refs.n_act_chunks
    phase = refs.phase
    pos_40_r = refs.pos_40_r
    pre_24_buf = refs.pre_24_buf
    priv_24_buf = refs.priv_24_buf
    priv_stage = refs.priv_stage
    rows32_buf = refs.rows32_buf
    s2_pad_buf = refs.s2_pad_buf
    s2_tr_buf = refs.s2_tr_buf
    s3_zero_suited_green = refs.s3_zero_suited_green
    tail_bf_buf = refs.tail_bf_buf
    tile_stage = refs.tile_stage
    tok_24_buf = refs.tok_24_buf
    wext_t_r = refs.wext_t_r
    wp_t_r = refs.wp_t_r
    wpr_t_r = refs.wpr_t_r

    def _fused_bwd_step_n_games(slot: Any, b0: Any, n_g: int) -> None:
        n_rows = n_g * _SEQ_PAD
        _unpack_packed_n_to_tok40(
            tile_stage,
            meta_stage,
            priv_stage,
            ext_stage,
            slot,
            tok_24_buf,
            priv_24_buf,
            ext_24_buf,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            lut_r,
            n_g=n_g,
            k_pub=k_pub,
            k_priv=k_priv,
            k_ext=k_ext,
            has_priv=has_priv,
            has_ext=has_ext,
            s3_zero_suited_green=s3_zero_suited_green,
        )
        sp_f32 = lax.dot_general(
            tok_24_buf[0:n_rows, :],
            wp_t_r[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if has_priv:
            sp_f32 = sp_f32 + lax.dot_general(
                priv_24_buf[0:n_rows, :],
                wpr_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            sp_f32 = sp_f32 + lax.dot_general(
                ext_24_buf[0:n_rows, :],
                wext_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        pre_24_buf[0:n_rows, :] = sp_f32.astype(jnp.bfloat16)

        # Unpack dr0_stage[slot] into aux_24_buf ONCE before RMSNorm BWD
        _unpack_dr0_sb_to_24(dr0_stage, slot, aux_24_buf, phase, n_g=n_g, W=W)

        @pl.when(n_act_chunks > 0)
        def _active_fused_bwd():
            _eg_fused_scatter_rmsnorm_bwd_n_games(b0, n_g)

        @pl.when(n_act_chunks == 0)
        def _empty_stem_only_bwd():
            def _add_g_pos(gi, _):
                s_r = pl.ds(gi * _SEQ_PAD, _SEQ_PAD)
                for c0 in range(0, W, 128):
                    s_f = pre_24_buf[s_r, c0 : c0 + 128].astype(jnp.float32) + pos_40_r[
                        :, c0 : c0 + 128
                    ].astype(jnp.float32)
                    pre_24_buf[s_r, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

            lax.fori_loop(0, n_g, _add_g_pos, None)
            _rmsnorm_bwd_n_games(
                pre_24_buf,
                aux_24_buf,
                gam_r,
                dgam_8_acc,
                dpos_40_acc,
                g_start=0,
                n_g=n_g,
                W=W,
                eps=eps,
            )

        # Full-width Stem weight gradient GEMMs (unconditional for active & empty tiles)
        dw_pub_acc[...] = dw_pub_acc[...] + lax.dot_general(
            pre_24_buf[0:n_rows, :],
            tok_24_buf[0:n_rows, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if has_priv:
            dw_priv_acc[...] = dw_priv_acc[...] + lax.dot_general(
                pre_24_buf[0:n_rows, :],
                priv_24_buf[0:n_rows, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            dw_ext_acc[...] = dw_ext_acc[...] + lax.dot_general(
                pre_24_buf[0:n_rows, :],
                ext_24_buf[0:n_rows, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    return _fused_bwd_step_n_games
