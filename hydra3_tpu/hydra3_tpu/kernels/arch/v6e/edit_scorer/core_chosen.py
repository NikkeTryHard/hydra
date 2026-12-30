from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.bwd_chosen import _edit_scorer_chosen_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _BG_CHOSEN, _SHARED_PAD
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_chosen import _edit_scorer_chosen_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.pack_tiles import (
    _pack_cand_feat_chosen,
    _pack_desc_chosen,
    _pack_dy_chosen,
    _pack_encoded_chosen,
    _pack_hero_chosen,
    _unpack_d_encoded_chosen,
    _unpack_head_out_chosen,
)
from hydra3_tpu.model import _bf16, _f32


def _make_chosen_core_op(
    *, fp32_matmul: bool = False, interpret: bool = False, has_v73: bool = False
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            encoded: jax.Array,  # [B, 39, W]
            chosen_desc_2d: jax.Array,  # [B, 16] i8
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,  # [40, W]
            w_head_8: jax.Array,  # [8, W]
        ) -> tuple[jax.Array, jax.Array]:
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
            tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
            desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            sh_128 = jnp.pad(
                shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
            )
            out_8 = _edit_scorer_chosen_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp.astype(mat_dtype),
                w_te.astype(mat_dtype),
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                sh_128,
                w_head_8.astype(mat_dtype),
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_chosen(out_8, B)

        def _fwd(
            encoded, chosen_desc_2d, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8
        ):
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
            tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
            desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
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
            out_8 = _edit_scorer_chosen_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tp_m,
                w_te_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_128,
                wh_m,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            dt_carriers = tuple(
                jnp.empty((0,), dtype=a.dtype)
                for a in (encoded, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_head_8)
            )
            res = (
                tiles_p,
                seats_p,
                glob_p,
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
            return _unpack_head_out_chosen(out_8, B), res

        def _bwd(res, g_outs):
            (
                tiles_p,
                seats_p,
                glob_p,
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
            B = d_raw_out.shape[0]
            n_tiles = tiles_p.shape[0]
            dy_8 = _pack_dy_chosen(d_raw_out, d_q_rk4, n_tiles)
            (
                d_tiles_p,
                d_seats_p,
                d_glob_p,
                dw_tp,
                dw_te,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh128,
                dw_head8,
            ) = _edit_scorer_chosen_bwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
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
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            d_enc = _unpack_d_encoded_chosen(d_tiles_p, d_seats_p, d_glob_p, B)
            db_mid = jnp.sum(db_mid_8, axis=0)
            d_sh40 = d_sh128[:_SHARED_PAD, :]
            raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
            return (typed[0], None, *typed[1:])

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        encoded: jax.Array,  # [B, 39, W]
        chosen_desc_2d: jax.Array,  # [B, 16] i8
        chosen_cf_2d: jax.Array,  # [B, 16] bf16/u16/f32
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,  # [40, W]
        w_head_8: jax.Array,  # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        hero_p = _pack_hero_chosen(encoded, n_tiles, mat_dtype)
        cf_p = _pack_cand_feat_chosen(chosen_cf_2d, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype), ((0, 128 - _SHARED_PAD), (0, 0)), constant_values=0.0
        )
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tp.astype(mat_dtype),
            w_te.astype(mat_dtype),
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_8.astype(mat_dtype),
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_chosen(out_8, B)

    def _fwd_v73(
        encoded,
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
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + _BG_CHOSEN - 1) // _BG_CHOSEN
        tiles_p, seats_p, glob_p = _pack_encoded_chosen(encoded, n_tiles, mat_dtype)
        hero_p = _pack_hero_chosen(encoded, n_tiles, mat_dtype)
        cf_p = _pack_cand_feat_chosen(chosen_cf_2d, n_tiles, mat_dtype)
        desc_w4 = _pack_desc_chosen(chosen_desc_2d, n_tiles)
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
        out_8 = _edit_scorer_chosen_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tp_m,
            w_te_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_128,
            wh_m,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        dt_carriers = tuple(
            jnp.empty((0,), dtype=a.dtype)
            for a in (
                encoded,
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
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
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
        return _unpack_head_out_chosen(out_8, B), res

    def _bwd_v73(res, g_outs):
        (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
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
        B = d_raw_out.shape[0]
        n_tiles = tiles_p.shape[0]
        dy_8 = _pack_dy_chosen(d_raw_out, d_q_rk4, n_tiles)
        (
            d_tiles_p,
            d_seats_p,
            d_glob_p,
            d_hero_p,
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
        ) = _edit_scorer_chosen_bwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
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
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        d_enc = _unpack_d_encoded_chosen(d_tiles_p, d_seats_p, d_glob_p, B, d_hero=d_hero_p)
        db_mid = jnp.sum(db_mid_8, axis=0)
        d_sh40 = d_sh128[:_SHARED_PAD, :]
        raw_grads = (
            d_enc,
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
        typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
        return (typed[0], None, None, *typed[1:])

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_CHOSEN_CORE_CACHE: dict[tuple[bool, bool, bool], Any] = {}


def _get_chosen_core_op(*, fp32_matmul: bool, interpret: bool, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), bool(has_v73))
    op = _CHOSEN_CORE_CACHE.get(key)
    if op is None:
        op = _make_chosen_core_op(fp32_matmul=fp32_matmul, interpret=interpret, has_v73=has_v73)
        _CHOSEN_CORE_CACHE[key] = op
    return op
