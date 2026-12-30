from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_bwd import _edit_scorer_actor1ch_sol_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _pack_desc_split16_sb,
    _pack_dy_split16_sb,
    _pack_shared_35_to_6x8,
    _unpack_dsh_6x8_to_40,
    _unpack_out_split16_sb,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_fwd import _edit_scorer_actor1ch_sol_fwd_pallas


def _make_actor1ch_sol_core_op(*, n_sub: int, interpret: bool = False):
    sb_tile = 2 * n_sub

    @partial(jax.custom_vjp)
    def _core_op(
        enc_sb: jax.Array,
        desc_in: jax.Array,
        valid_bk: jax.Array,
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,
        w_out: jax.Array,
    ) -> jax.Array:
        orig_b = valid_bk.shape[0]
        n_sb, _, W = enc_sb.shape
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == jnp.bfloat16 else enc_sb.astype(jnp.bfloat16)
        d_lo, d_hi, has_hi = _pack_desc_split16_sb(desc_in, valid_bk, n_tiles, n_sub=n_sub)
        w_tpe = jnp.concatenate([w_tp, w_te], axis=0).astype(jnp.bfloat16)
        w_sg = jnp.concatenate([w_seat, w_glob], axis=0).astype(jnp.bfloat16)
        w_mid_m = w_mid.astype(jnp.bfloat16)
        b_mid_t = jnp.broadcast_to(b_mid.astype(jnp.float32)[:, None], (W, 128))
        sh_blk = _pack_shared_35_to_6x8(shared_40)
        w_out_t = jnp.broadcast_to(
            w_out.astype(jnp.bfloat16).astype(jnp.float32)[:, None], (W, 128)
        )
        out_lo_8, out_hi_8 = _edit_scorer_actor1ch_sol_fwd_pallas(
            enc_m,
            d_lo,
            d_hi,
            has_hi,
            w_tpe,
            w_sg,
            w_mid_m,
            b_mid_t,
            sh_blk,
            w_out_t,
            n_sub=n_sub,
            save_lo_for_bwd=False,
            interpret=interpret,
        )
        return _unpack_out_split16_sb(out_lo_8, out_hi_8, orig_b, n_sub=n_sub)

    def _fwd(
        enc_sb,
        desc_in,
        valid_bk,
        w_tp,
        w_te,
        w_seat,
        w_glob,
        w_mid,
        b_mid,
        shared_40,
        w_out,
    ):
        orig_b = valid_bk.shape[0]
        n_sb, _, W = enc_sb.shape
        n_tiles = n_sb // sb_tile
        enc_m = enc_sb if enc_sb.dtype == jnp.bfloat16 else enc_sb.astype(jnp.bfloat16)
        d_lo, d_hi, has_hi = _pack_desc_split16_sb(desc_in, valid_bk, n_tiles, n_sub=n_sub)
        w_tpe = jnp.concatenate([w_tp, w_te], axis=0).astype(jnp.bfloat16)
        w_sg = jnp.concatenate([w_seat, w_glob], axis=0).astype(jnp.bfloat16)
        w_mid_m = w_mid.astype(jnp.bfloat16)
        b_mid_t = jnp.broadcast_to(b_mid.astype(jnp.float32)[:, None], (W, 128))
        sh_blk = _pack_shared_35_to_6x8(shared_40)
        w_out_t = jnp.broadcast_to(
            w_out.astype(jnp.bfloat16).astype(jnp.float32)[:, None], (W, 128)
        )
        out_lo_8, out_hi_8, h1_lo_t, dsilu_lo = _edit_scorer_actor1ch_sol_fwd_pallas(
            enc_m,
            d_lo,
            d_hi,
            has_hi,
            w_tpe,
            w_sg,
            w_mid_m,
            b_mid_t,
            sh_blk,
            w_out_t,
            n_sub=n_sub,
            save_lo_for_bwd=True,
            interpret=interpret,
        )
        raw_out = _unpack_out_split16_sb(out_lo_8, out_hi_8, orig_b, n_sub=n_sub)
        dt_carriers = tuple(
            jnp.empty((0,), dtype=x.dtype)
            for x in (enc_sb, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_out)
        )
        res = (
            enc_m,
            d_lo,
            d_hi,
            has_hi,
            h1_lo_t,
            dsilu_lo,
            valid_bk,
            w_tpe,
            w_sg,
            w_mid_m,
            b_mid_t,
            sh_blk,
            w_out_t,
            dt_carriers,
        )
        return raw_out, res

    def _bwd(res, d_raw_out):
        (
            enc_m,
            d_lo,
            d_hi,
            has_hi,
            h1_lo_t,
            dsilu_lo,
            valid_bk,
            w_tpe,
            w_sg,
            w_mid_m,
            b_mid_t,
            sh_blk,
            w_out_t,
            dt_carriers,
        ) = res
        n_sb, _, W = enc_m.shape
        n_tiles = n_sb // sb_tile
        dy_lo_8, dy_hi_8 = _pack_dy_split16_sb(d_raw_out, valid_bk, n_tiles, n_sub=n_sub)
        denc_sb, dwtpe, dwsg, dwmid, dbmid_t, dsh_blk, dwout_t = (
            _edit_scorer_actor1ch_sol_bwd_pallas(
                enc_m,
                d_lo,
                d_hi,
                has_hi,
                h1_lo_t,
                dsilu_lo,
                dy_lo_8,
                dy_hi_8,
                w_tpe,
                w_sg,
                w_mid_m,
                b_mid_t,
                sh_blk,
                w_out_t,
                n_sub=n_sub,
                interpret=interpret,
            )
        )
        dw_tp = dwtpe[0:W, :]
        dw_te = dwtpe[W : 2 * W, :]
        dw_seat = dwsg[0:W, :]
        dw_glob = dwsg[W : 2 * W, :]
        db_mid = jnp.sum(dbmid_t, axis=1)
        d_sh40 = _unpack_dsh_6x8_to_40(dsh_blk)
        dw_out = jnp.sum(dwout_t, axis=1)
        denc_out = (
            denc_sb
            if denc_sb.dtype == dt_carriers[0].dtype
            else denc_sb.astype(dt_carriers[0].dtype)
        )
        raw_w = (dw_tp, dw_te, dw_seat, dw_glob, dwmid, db_mid, d_sh40, dw_out)
        typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w, dt_carriers[1:]))
        return (denc_out, None, None, *typed_w)

    _core_op.defvjp(_fwd, _bwd)
    return _core_op


_ACTOR1CH_SOL_CACHE: dict[tuple[int, bool], Any] = {}


def get_actor1ch_sol_core_op(*, n_sub: int, interpret: bool = False):
    """Return cached Wave-149B 1-ch Actor SOL `custom_vjp` EditScorer operator."""
    key = (int(n_sub), bool(interpret))
    op = _ACTOR1CH_SOL_CACHE.get(key)
    if op is None:
        op = _make_actor1ch_sol_core_op(n_sub=n_sub, interpret=interpret)
        _ACTOR1CH_SOL_CACHE[key] = op
    return op
