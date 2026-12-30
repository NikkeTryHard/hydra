from __future__ import annotations

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.bwd_all_k_sb import _edit_scorer_all_k_sb_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _SHARED_PAD
from hydra3_tpu.kernels.arch.v6e.edit_scorer.core_all_k import _ALL_K_SB_CORE_CACHE
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k_sb import _edit_scorer_all_k_sb_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.pack_tiles import (
    _pack_cand_feat_all_k_sb,
    _pack_desc_all_k_sb_auto,
    _pack_dy_all_k_sb,
    _unpack_head_out_all_k_sb,
)
from hydra3_tpu.model import _bf16, _f32


def _make_all_k_sb_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, n_sub: int = 9, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    sb_tile = 2 * n_sub

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            enc_sb: jax.Array,  # [n_sb, 128, W] (ZERO outer reshape/pad/slice/concat!)
            desc_bk: jax.Array,  # [orig_B, 32, 16] i8
            valid_bk: jax.Array,  # [orig_B, 32] bool
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,
            w_head_8: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            n_sb, _, W = enc_sb.shape
            orig_B = valid_bk.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_sg_m = jnp.concatenate([w_seat.astype(mat_dtype), w_glob.astype(mat_dtype)], axis=0)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype),
                ((0, 128 - _SHARED_PAD), (0, 0)),
                constant_values=jnp.asarray(0.0, dtype=mat_dtype),
            )
            out_8 = _edit_scorer_all_k_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tpe_m,
                w_sg_m,
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub)

        def _fwd(
            enc_sb, desc_bk, valid_bk, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            n_sb, _, W = enc_sb.shape
            orig_B = valid_bk.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_sg_m = jnp.concatenate([w_seat.astype(mat_dtype), w_glob.astype(mat_dtype)], axis=0)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype),
                ((0, 128 - _SHARED_PAD), (0, 0)),
                constant_values=jnp.asarray(0.0, dtype=mat_dtype),
            )
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_all_k_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (enc_sb, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                enc_m,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub), res

        def _bwd(res, g_outs):
            (
                enc_m,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            n_sb, _, W = enc_m.shape
            n_tiles = n_sb // sb_tile
            dy_8 = _pack_dy_all_k_sb(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sub=n_sub)
            (
                d_enc_sb,
                dw_tpe,
                dw_sg,
                dw_mid,
                db_mid_8,
                d_sh40,
                dw_head8,
            ) = _edit_scorer_all_k_sb_bwd_pallas(
                enc_m,
                desc_w4,
                dy_8,
                w_tpe_m,
                w_sg_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dw_tp = dw_tpe[0:W, :]
            dw_te = dw_tpe[W : 2 * W, :]
            dw_seat = dw_sg[0:W, :]
            dw_glob = dw_sg[W : 2 * W, :]
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_enc_out = (
                d_enc_sb
                if d_enc_sb.dtype == dt_carriers[0].dtype
                else d_enc_sb.astype(dt_carriers[0].dtype)
            )
            raw_w_grads = (dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
            return (d_enc_out, None, None, *typed_w)

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        enc_sb: jax.Array,  # [n_sb, 128, W]
        desc_bk: jax.Array,  # [orig_B, 32, 16] i8
        valid_bk: jax.Array,  # [orig_B, 32] bool
        cand_feat_bk: jax.Array,  # [orig_B, 32, 16] bf16/u16/f32
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,
        w_head_8: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        n_sb, _, W = enc_sb.shape
        orig_B = valid_bk.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_all_k_sb(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_sgh_m = jnp.concatenate(
            [w_seat.astype(mat_dtype), w_glob.astype(mat_dtype), w_hero.astype(mat_dtype)], axis=0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=jnp.asarray(0.0, dtype=mat_dtype),
        )
        out_8 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sgh_m,
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub)

    def _fwd_v73(
        enc_sb,
        desc_bk,
        valid_bk,
        cand_feat_bk,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_hero,
        w_cand_feat,
        w_mid,
        b_mid,
        shared_40,
        w_head_8,
    ):
        n_sb, _, W = enc_sb.shape
        orig_B = valid_bk.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_all_k_sb(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_sgh_m = jnp.concatenate(
            [w_seat.astype(mat_dtype), w_glob.astype(mat_dtype), w_hero.astype(mat_dtype)], axis=0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=jnp.asarray(0.0, dtype=mat_dtype),
        )
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sgh_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                enc_sb,
                w_tp,
                w_te,
                w_seat,
                w_glob,
                w_hero,
                w_cand_feat,
                w_mid,
                b_mid,
                shared_40,
                w_head_8,
            )
        )
        res = (
            enc_m,
            desc_w4,
            cf_p,
            valid_bk,
            w_tpe_m,
            w_sgh_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_all_k_sb(out_8, orig_B, n_sub=n_sub), res

    def _bwd_v73(res, g_outs):
        (
            enc_m,
            desc_w4,
            cf_p,
            valid_bk,
            w_tpe_m,
            w_sgh_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        n_sb, _, W = enc_m.shape
        n_tiles = n_sb // sb_tile
        dy_8 = _pack_dy_all_k_sb(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sub=n_sub)
        (
            d_enc_sb,
            dw_tpe,
            dw_sgh,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh40,
            dw_head8,
        ) = _edit_scorer_all_k_sb_bwd_pallas(
            enc_m,
            desc_w4,
            dy_8,
            w_tpe_m,
            w_sgh_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
        )
        dw_tp = dw_tpe[0:W, :]
        dw_te = dw_tpe[W : 2 * W, :]
        dw_seat = dw_sgh[0:W, :]
        dw_glob = dw_sgh[W : 2 * W, :]
        dw_hero = dw_sgh[2 * W : 3 * W, :]
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_enc_out = (
            d_enc_sb
            if d_enc_sb.dtype == dt_carriers[0].dtype
            else d_enc_sb.astype(dt_carriers[0].dtype)
        )
        raw_w_grads = (
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid,
            d_sh40,
            dw_head8,
        )
        typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
        return (d_enc_out, None, None, None, *typed_w)

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


def _get_all_k_sb_core_op(*, fp32_matmul: bool, interpret: bool, n_sub: int, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), int(n_sub), bool(has_v73))
    op = _ALL_K_SB_CORE_CACHE.get(key)
    if op is None:
        op = _make_all_k_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        _ALL_K_SB_CORE_CACHE[key] = op
    return op
