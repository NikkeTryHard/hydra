from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.bwd_all_k import _edit_scorer_all_k_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import _G_SUB, _SB_PER_TILE_K
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import _edit_scorer_all_k_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.pack_tiles import (
    _pack_cand_feat_all_k,
    _pack_desc_all_k_auto,
    _pack_dy_all_k,
    _pack_encoded_all_k,
    _pack_hero_all_k,
    _unpack_d_encoded_all_k,
    _unpack_head_out_all_k,
)
from hydra3_tpu.model import _bf16, _f32


def _make_all_k_core_op(
    *,
    fp32_matmul: bool = False,
    interpret: bool = False,
    n_sb: int = _SB_PER_TILE_K,
    has_v73: bool = False,
):
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    bg = n_sb * _G_SUB

    if not has_v73:

        @jax.custom_vjp
        def _core_op(
            encoded: jax.Array,  # [B, 39, W]
            desc_bk: jax.Array,  # [B, 32, 16] i8
            valid_bk: jax.Array,  # [B, 32] bool
            w_tp: jax.Array,  # [W, W]
            w_te: jax.Array,  # [W, W]
            w_seat: jax.Array,  # [W, W]
            w_glob: jax.Array,  # [W, W]
            w_mid: jax.Array,  # [W, W]
            b_mid: jax.Array,  # [W]
            shared_40: jax.Array,  # [40, W]
            w_head_8: jax.Array,  # [8, W]
        ) -> tuple[jax.Array, jax.Array]:
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + bg - 1) // bg
            tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
            desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            out_8 = _edit_scorer_all_k_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tpe_m,
                w_seat.astype(mat_dtype),
                w_glob.astype(mat_dtype),
                w_mid.astype(mat_dtype),
                b_mid_8,
                shared_40.astype(mat_dtype),
                w_head_8.astype(mat_dtype),
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            return _unpack_head_out_all_k(out_8, B, n_sb=n_sb)

        def _fwd(
            encoded,
            desc_bk,
            valid_bk,
            w_tp,
            w_te,
            w_seat,
            w_glob,
            w_mid,
            b_mid,
            shared_40,
            w_head_8,
        ):
            B = encoded.shape[0]
            W = encoded.shape[2]
            n_tiles = (B + bg - 1) // bg
            tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
            desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
            bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
            b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
            w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
            w_seat_m = w_seat.astype(mat_dtype)
            w_glob_m = w_glob.astype(mat_dtype)
            w_mid_m = w_mid.astype(mat_dtype)
            sh_m = shared_40.astype(mat_dtype)
            wh_m = w_head_8.astype(mat_dtype)
            out_8 = _edit_scorer_all_k_fwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                n_sb=n_sb,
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
                valid_bk,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                dt_carriers,
            )
            return _unpack_head_out_all_k(out_8, B, n_sb=n_sb), res

        def _bwd(res, g_outs):
            (
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                valid_bk,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                dt_carriers,
            ) = res
            d_raw_out, d_q_rk4 = g_outs
            B = valid_bk.shape[0]
            n_tiles, _, W = tiles_p.shape
            dy_8 = _pack_dy_all_k(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sb=n_sb)
            (
                d_tiles_p,
                d_seats_p,
                d_glob_p,
                dw_tpe,
                dw_seat,
                dw_glob,
                dw_mid,
                db_mid_8,
                d_sh40,
                dw_head8,
            ) = _edit_scorer_all_k_bwd_pallas(
                tiles_p,
                seats_p,
                glob_p,
                desc_w4,
                dy_8,
                w_tpe_m,
                w_seat_m,
                w_glob_m,
                w_mid_m,
                b_mid_8,
                sh_m,
                wh_m,
                n_sb=n_sb,
                fp32_matmul=fp32_matmul,
                interpret=interpret,
            )
            d_enc = _unpack_d_encoded_all_k(d_tiles_p, d_seats_p, d_glob_p, B, n_sb=n_sb)
            dw_tp = dw_tpe[0:W, :]
            dw_te = dw_tpe[W : 2 * W, :]
            db_mid = jnp.sum(db_mid_8, axis=0)
            raw_grads = (d_enc, dw_tp, dw_te, dw_seat, dw_glob, dw_mid, db_mid, d_sh40, dw_head8)
            typed = tuple(g.astype(c.dtype) for g, c in zip(raw_grads, dt_carriers))
            return (typed[0], None, None, *typed[1:])

        _core_op.defvjp(_fwd, _bwd)
        return _core_op

    @jax.custom_vjp
    def _core_op_v73(
        encoded: jax.Array,  # [B, 39, W]
        desc_bk: jax.Array,  # [B, 32, 16] i8
        valid_bk: jax.Array,  # [B, 32] bool
        cand_feat_bk: jax.Array,  # [B, 32, 16] bf16/u16/f32
        w_tp: jax.Array,  # [W, W]
        w_te: jax.Array,  # [W, W]
        w_seat: jax.Array,  # [W, W]
        w_glob: jax.Array,  # [W, W]
        w_hero: jax.Array,  # [W, W]
        w_cand_feat: jax.Array,  # [W, 16]
        w_mid: jax.Array,  # [W, W]
        b_mid: jax.Array,  # [W]
        shared_40: jax.Array,  # [40, W]
        w_head_8: jax.Array,  # [8, W]
    ) -> tuple[jax.Array, jax.Array]:
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + bg - 1) // bg
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tpe_m,
            w_seat.astype(mat_dtype),
            w_glob.astype(mat_dtype),
            w_mid.astype(mat_dtype),
            b_mid_8,
            shared_40.astype(mat_dtype),
            w_head_8.astype(mat_dtype),
            n_sb=n_sb,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero.astype(mat_dtype),
            w_cf_t=w_cf_t_m,
        )
        return _unpack_head_out_all_k(out_8, B, n_sb=n_sb)

    def _fwd_v73(
        encoded,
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
        B = encoded.shape[0]
        W = encoded.shape[2]
        n_tiles = (B + bg - 1) // bg
        tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        desc_w4 = _pack_desc_all_k_auto(desc_bk, valid_bk, n_tiles, n_sb=n_sb)
        bm_src = _f32(b_mid) if fp32_matmul else _f32(_bf16(b_mid))
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate([w_tp.astype(mat_dtype), w_te.astype(mat_dtype)], axis=0)
        w_seat_m = w_seat.astype(mat_dtype)
        w_glob_m = w_glob.astype(mat_dtype)
        w_hero_m = w_hero.astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(w_cand_feat.astype(mat_dtype), 0, 1)
        w_mid_m = w_mid.astype(mat_dtype)
        sh_m = shared_40.astype(mat_dtype)
        wh_m = w_head_8.astype(mat_dtype)
        out_8 = _edit_scorer_all_k_fwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            n_sb=n_sb,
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
            valid_bk,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            dt_carriers,
        )
        return _unpack_head_out_all_k(out_8, B, n_sb=n_sb), res

    def _bwd_v73(res, g_outs):
        (
            tiles_p,
            seats_p,
            glob_p,
            hero_p,
            cf_p,
            desc_w4,
            valid_bk,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_hero_m,
            w_cf_t_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            dt_carriers,
        ) = res
        d_raw_out, d_q_rk4 = g_outs
        B = valid_bk.shape[0]
        n_tiles, _, W = tiles_p.shape
        dy_8 = _pack_dy_all_k(d_raw_out, d_q_rk4, valid_bk, n_tiles, n_sb=n_sb)
        (
            d_tiles_p,
            d_seats_p,
            d_glob_p,
            d_hero_p,
            dw_tpe,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cf,
            dw_mid,
            db_mid_8,
            d_sh40,
            dw_head8,
        ) = _edit_scorer_all_k_bwd_pallas(
            tiles_p,
            seats_p,
            glob_p,
            desc_w4,
            dy_8,
            w_tpe_m,
            w_seat_m,
            w_glob_m,
            w_mid_m,
            b_mid_8,
            sh_m,
            wh_m,
            n_sb=n_sb,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            hero_pad=hero_p,
            cand_feat_pad=cf_p,
            w_hero=w_hero_m,
            w_cf_t=w_cf_t_m,
        )
        d_enc = _unpack_d_encoded_all_k(
            d_tiles_p, d_seats_p, d_glob_p, B, n_sb=n_sb, d_hero=d_hero_p
        )
        dw_tp = dw_tpe[0:W, :]
        dw_te = dw_tpe[W : 2 * W, :]
        db_mid = jnp.sum(db_mid_8, axis=0)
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
        return (typed[0], None, None, None, *typed[1:])

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_ALL_K_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}
_ALL_K_SB_CORE_CACHE: dict[tuple[bool, bool, int, bool], Any] = {}


def _get_all_k_core_op(*, fp32_matmul: bool, interpret: bool, n_sb: int, has_v73: bool = False):
    key = (bool(fp32_matmul), bool(interpret), int(n_sb), bool(has_v73))
    op = _ALL_K_CORE_CACHE.get(key)
    if op is None:
        op = _make_all_k_core_op(
            fp32_matmul=fp32_matmul, interpret=interpret, n_sb=n_sb, has_v73=has_v73
        )
        _ALL_K_CORE_CACHE[key] = op
    return op
