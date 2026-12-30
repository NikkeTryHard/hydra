from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.bwd_chosen_sb import _edit_scorer_chosen_sb_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _SHARED_PAD
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_chosen_sb import _edit_scorer_chosen_sb_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.pack_tiles import (
    _pack_cand_feat_chosen_sb,
    _pack_desc_chosen_sb,
    _pack_dy_chosen_sb,
    _unpack_head_out_chosen_sb,
)
from hydra3_tpu.model import _bf16, _f32


def _make_chosen_sb_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, n_sub: int = 18, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    sb_tile = 2 * n_sub

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            enc_sb: jax.Array,  # [n_sb, 128, W] (ZERO outer reshape/pad/slice/concat!)
            chosen_desc_2d: jax.Array,  # [orig_B, 16] i8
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
            orig_B = chosen_desc_2d.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            out_8 = _edit_scorer_chosen_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tp.astype(mat_dtype),
                w_te.astype(mat_dtype),
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub)

        def _fwd(
            enc_sb, chosen_desc_2d, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            n_sb, _, W = enc_sb.shape
            orig_B = chosen_desc_2d.shape[0]
            n_tiles = n_sb // sb_tile
            enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
            desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tp_m = w_tp.astype(mat_dtype)
            w_te_m = w_te.astype(mat_dtype)
            w_seat_m = w_seat.astype(mat_dtype)
            w_glob_m = w_glob.astype(mat_dtype)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_chosen_sb_fwd_pallas(
                enc_m,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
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
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub), res

        def _bwd(res, g_outs):
            (
                enc_m,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            n_sb = enc_m.shape[0]
            n_tiles = n_sb // sb_tile
            dy_8 = _pack_dy_chosen_sb(d_raw_out, d_q_rk4, n_tiles, n_sub=n_sub)
            (
                d_enc_sb,
                dw_tp,
                dw_te,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh128,
                dw_head8,
            ) = _edit_scorer_chosen_sb_bwd_pallas(
                enc_m,
                desc_w4,
                dy_8,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                n_sub=n_sub,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_sh40 = d_sh128[:_SHARED_PAD, :]
            d_enc_out = (
                d_enc_sb
                if d_enc_sb.dtype == dt_carriers[0].dtype
                else d_enc_sb.astype(dt_carriers[0].dtype)
            )
            raw_w_grads = (dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w_grads, dt_carriers[1:]))
            return (d_enc_out, None, *typed_w)

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        enc_sb: jax.Array,  # [n_sb, 128, W]
        chosen_desc_2d: jax.Array,  # [orig_B, 16] i8
        chosen_cf_2d: jax.Array,  # [orig_B, 16] bf16/u16/f32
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
        orig_B = chosen_desc_2d.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_chosen_sb(chosen_cf_2d, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_chosen_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tp.astype(mat_dtype),
            w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub)

    def _fwd_v73(
        enc_sb,
        chosen_desc_2d,
        chosen_cf_2d,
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
        orig_B = chosen_desc_2d.shape[0]
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        desc_w4 = _pack_desc_chosen_sb(chosen_desc_2d, n_tiles, n_sub=n_sub)
        cf_p = _pack_cand_feat_chosen_sb(chosen_cf_2d, n_tiles, mat_dtype, n_sub=n_sub)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tp_m = w_tp.astype(mat_dtype)
        w_te_m = w_te.astype(mat_dtype)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_hero_m = w_hero.astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_chosen_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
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
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_chosen_sb(out_8, orig_B, n_sub=n_sub), res

    def _bwd_v73(res, g_outs):
        (
            enc_m,
            desc_w4,
            cf_p,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        n_sb = enc_m.shape[0]
        n_tiles = n_sb // sb_tile
        dy_8 = _pack_dy_chosen_sb(d_raw_out, d_q_rk4, n_tiles, n_sub=n_sub)
        (
            d_enc_sb,
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh128,
            dw_head8,
        ) = _edit_scorer_chosen_sb_bwd_pallas(
            enc_m,
            desc_w4,
            dy_8,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_sh40 = d_sh128[:_SHARED_PAD, :]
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
        return (d_enc_out, None, None, *typed_w)

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_CHOSEN_SB_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}


def _get_chosen_sb_core_op(
    *, fp32_matmul: bool, interpret: bool, n_sub: int, has_v73: bool = False
):
    key = (bool(fp32_matmul), bool(interpret), int(n_sub), bool(has_v73))
    op = _CHOSEN_SB_CORE_CACHE.get(key)
    if op is None:
        op = _make_chosen_sb_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sub=n_sub, has_v73=has_v73
        )
        _CHOSEN_SB_CORE_CACHE[key] = op
    return op
