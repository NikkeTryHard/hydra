from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _pack_desc_split16_sb,
    _pack_dy_split16_sb,
    _unpack_out_split16_sb,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_bwd import (
    _edit_scorer_actor1ch_sol_v73_bwd_pallas,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_common import (
    _pack_cf_split16_sb,
    _pack_shared_37_to_6x8,
    _unpack_dsh_6x8_v73_to_40,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_fwd import (
    _edit_scorer_actor1ch_sol_v73_fwd_pallas,
)


def _prep_common_inputs(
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
    *,
    sb_tile: int,
    n_sub: int,
    fp32_head: bool,
    w_hero: jax.Array | None = None,
    cand_feat_bk: jax.Array | None = None,
    w_cand_feat: jax.Array | None = None,
) -> dict[str, Any]:
    """Prepare shared BF16/FP32 packed VMEM inputs for primal and training `_fwd`."""
    orig_b = valid_bk.shape[0]
    n_sb, _, W = enc_sb.shape
    n_tiles = n_sb // sb_tile
    enc_m = enc_sb if enc_sb.dtype == jnp.bfloat16 else enc_sb.astype(jnp.bfloat16)
    d_lo, d_hi, has_hi = _pack_desc_split16_sb(desc_in, valid_bk, n_tiles, n_sub=n_sub)
    w_tpe = jnp.concatenate([w_tp, w_te], axis=0).astype(jnp.bfloat16)
    if w_hero is not None:
        w_sg = jnp.concatenate([w_seat, w_glob, w_hero], axis=0).astype(jnp.bfloat16)
        assert cand_feat_bk is not None and w_cand_feat is not None
        cf_lo, cf_hi = _pack_cf_split16_sb(cand_feat_bk, valid_bk, n_tiles, n_sub=n_sub)
        w_cf_t = jnp.swapaxes(w_cand_feat.astype(jnp.bfloat16), 0, 1)
    else:
        w_sg = jnp.concatenate([w_seat, w_glob], axis=0).astype(jnp.bfloat16)
        cf_lo = cf_hi = w_cf_t = None
    b_mid_src = (
        b_mid.astype(jnp.float32) if fp32_head else b_mid.astype(jnp.bfloat16).astype(jnp.float32)
    )
    w_out_src = (
        w_out.astype(jnp.float32) if fp32_head else w_out.astype(jnp.bfloat16).astype(jnp.float32)
    )
    return {
        "orig_b": orig_b,
        "enc_m": enc_m,
        "d_lo": d_lo,
        "d_hi": d_hi,
        "has_hi": has_hi,
        "w_tpe": w_tpe,
        "w_sg": w_sg,
        "w_mid_m": w_mid.astype(jnp.bfloat16),
        "b_mid_t": jnp.broadcast_to(b_mid_src[:, None], (W, 128)),
        "b_scorer_8": jnp.broadcast_to(shared_40[0].astype(jnp.float32)[None, :], (8, W)),
        "sh_blk": _pack_shared_37_to_6x8(shared_40),
        "w_out_t": jnp.broadcast_to(w_out_src[:, None], (W, 128)),
        "cf_lo": cf_lo,
        "cf_hi": cf_hi,
        "w_cf_t": w_cf_t,
    }


def _call_fwd_impl(
    p: dict[str, Any],
    *,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float,
    save_lo_for_bwd: bool,
    interpret: bool,
) -> tuple[jax.Array, ...]:
    return _edit_scorer_actor1ch_sol_v73_fwd_pallas(
        p["enc_m"],
        p["d_lo"],
        p["d_hi"],
        p["has_hi"],
        p["w_tpe"],
        p["w_sg"],
        p["w_mid_m"],
        p["b_mid_t"],
        p["b_scorer_8"],
        p["sh_blk"],
        p["w_out_t"],
        n_sub=n_sub,
        has_v73=has_v73,
        pre_rmsnorm=pre_rmsnorm,
        fp32_head=fp32_head,
        rms_eps=rms_eps,
        save_lo_for_bwd=save_lo_for_bwd,
        cf_lo=p["cf_lo"],
        cf_hi=p["cf_hi"],
        w_cf_t=p["w_cf_t"],
        interpret=interpret,
    )


def _call_bwd_impl(
    res: tuple[Any, ...],
    d_raw_out: jax.Array,
    *,
    sb_tile: int,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float,
    interpret: bool,
) -> tuple[Any, ...]:
    (
        enc_m,
        d_lo,
        d_hi,
        has_hi,
        h1_lo_t,
        aux_lo,
        rstd_lo_8,
        cf_lo,
        cf_hi,
        valid_bk,
        w_tpe,
        w_sg,
        w_cf_t,
        w_mid_m,
        b_mid_t,
        b_scorer_8,
        sh_blk,
        w_out_t,
        dt_carriers,
    ) = res
    n_sb, _, W = enc_m.shape
    n_tiles = n_sb // sb_tile
    dy_lo_8, dy_hi_8 = _pack_dy_split16_sb(d_raw_out, valid_bk, n_tiles, n_sub=n_sub)
    bwd_outs = _edit_scorer_actor1ch_sol_v73_bwd_pallas(
        enc_m,
        d_lo,
        d_hi,
        has_hi,
        h1_lo_t,
        aux_lo,
        dy_lo_8,
        dy_hi_8,
        w_tpe,
        w_sg,
        w_mid_m,
        b_mid_t,
        b_scorer_8,
        sh_blk,
        w_out_t,
        n_sub=n_sub,
        has_v73=has_v73,
        pre_rmsnorm=pre_rmsnorm,
        fp32_head=fp32_head,
        rms_eps=rms_eps,
        rstd_lo_8=rstd_lo_8,
        cf_lo=cf_lo,
        cf_hi=cf_hi,
        w_cf_t=w_cf_t,
        interpret=interpret,
    )
    denc_sb, dwtpe, dwsg, dwmid, dbmid_t, dbsc_8, dsh_blk, dwout_t = bwd_outs[0:8]
    dw_tp, dw_te = dwtpe[0:W, :], dwtpe[W : 2 * W, :]
    dw_seat, dw_glob = dwsg[0:W, :], dwsg[W : 2 * W, :]
    db_mid = jnp.sum(dbmid_t, axis=1)
    d_sh40 = _unpack_dsh_6x8_v73_to_40(dsh_blk, dbsc_8)
    dw_out = jnp.sum(dwout_t, axis=1)
    denc_out = (
        denc_sb if denc_sb.dtype == dt_carriers[0].dtype else denc_sb.astype(dt_carriers[0].dtype)
    )
    if has_v73:
        dw_hero = dwsg[2 * W : 3 * W, :]
        dw_cand_feat = jnp.swapaxes(bwd_outs[8], 0, 1)
        raw_w = (
            dw_tp,
            dw_te,
            dw_seat,
            dw_glob,
            dw_hero,
            dw_cand_feat,
            dwmid,
            db_mid,
            d_sh40,
            dw_out,
        )
        typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w, dt_carriers[1:]))
        return (denc_out, None, None, None, *typed_w)
    raw_w = (dw_tp, dw_te, dw_seat, dw_glob, dwmid, db_mid, d_sh40, dw_out)
    typed_w = tuple(g.astype(c.dtype) for g, c in zip(raw_w, dt_carriers[1:]))
    return (denc_out, None, None, *typed_w)


def _pack_res(
    p: dict[str, Any],
    fwd_outs: tuple[jax.Array, ...],
    valid_bk: jax.Array,
    dt_carriers: tuple[jax.Array, ...],
    *,
    pre_rmsnorm: bool,
) -> tuple[Any, ...]:
    h1_lo_t, aux_lo = fwd_outs[2], fwd_outs[3]
    rstd_lo_8 = fwd_outs[4] if pre_rmsnorm else None
    return (
        p["enc_m"],
        p["d_lo"],
        p["d_hi"],
        p["has_hi"],
        h1_lo_t,
        aux_lo,
        rstd_lo_8,
        p["cf_lo"],
        p["cf_hi"],
        valid_bk,
        p["w_tpe"],
        p["w_sg"],
        p["w_cf_t"],
        p["w_mid_m"],
        p["b_mid_t"],
        p["b_scorer_8"],
        p["sh_blk"],
        p["w_out_t"],
        dt_carriers,
    )


def _make_actor1ch_sol_v73_core_op(
    *,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float = 1.0e-6,
    interpret: bool = False,
):
    sb_tile = 2 * n_sub
    kw_fwd = {
        "n_sub": n_sub,
        "has_v73": has_v73,
        "pre_rmsnorm": pre_rmsnorm,
        "fp32_head": fp32_head,
        "rms_eps": rms_eps,
        "interpret": interpret,
    }
    kw_bwd = {"sb_tile": sb_tile, **kw_fwd}

    if not has_v73:

        @partial(jax.custom_vjp)
        def _core_op_v72_ext(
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
            p = _prep_common_inputs(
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
                sb_tile=sb_tile,
                n_sub=n_sub,
                fp32_head=fp32_head,
            )
            out_lo_8, out_hi_8 = _call_fwd_impl(p, save_lo_for_bwd=False, **kw_fwd)
            return _unpack_out_split16_sb(out_lo_8, out_hi_8, p["orig_b"], n_sub=n_sub)

        def _fwd_v72_ext(
            enc_sb, desc_in, valid_bk, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_out
        ):
            p = _prep_common_inputs(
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
                sb_tile=sb_tile,
                n_sub=n_sub,
                fp32_head=fp32_head,
            )
            fwd_outs = _call_fwd_impl(p, save_lo_for_bwd=True, **kw_fwd)
            raw_out = _unpack_out_split16_sb(fwd_outs[0], fwd_outs[1], p["orig_b"], n_sub=n_sub)
            dt_carriers = tuple(
                jnp.empty((0,), dtype=x.dtype)
                for x in (enc_sb, w_tp, w_te, w_seat, w_glob, w_mid, b_mid, shared_40, w_out)
            )
            return raw_out, _pack_res(p, fwd_outs, valid_bk, dt_carriers, pre_rmsnorm=pre_rmsnorm)

        def _bwd_v72_ext(res, d_raw_out):
            return _call_bwd_impl(res, d_raw_out, **kw_bwd)

        _core_op_v72_ext.defvjp(_fwd_v72_ext, _bwd_v72_ext)
        return _core_op_v72_ext

    @partial(jax.custom_vjp)
    def _core_op_v73(
        enc_sb: jax.Array,
        desc_in: jax.Array,
        valid_bk: jax.Array,
        cand_feat_bk: jax.Array,
        w_tp: jax.Array,
        w_te: jax.Array,
        w_seat: jax.Array,
        w_glob: jax.Array,
        w_hero: jax.Array,
        w_cand_feat: jax.Array,
        w_mid: jax.Array,
        b_mid: jax.Array,
        shared_40: jax.Array,
        w_out: jax.Array,
    ) -> jax.Array:
        p = _prep_common_inputs(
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
            sb_tile=sb_tile,
            n_sub=n_sub,
            fp32_head=fp32_head,
            w_hero=w_hero,
            cand_feat_bk=cand_feat_bk,
            w_cand_feat=w_cand_feat,
        )
        out_lo_8, out_hi_8 = _call_fwd_impl(p, save_lo_for_bwd=False, **kw_fwd)
        return _unpack_out_split16_sb(out_lo_8, out_hi_8, p["orig_b"], n_sub=n_sub)

    def _fwd_v73(
        enc_sb,
        desc_in,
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
        w_out,
    ):
        p = _prep_common_inputs(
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
            sb_tile=sb_tile,
            n_sub=n_sub,
            fp32_head=fp32_head,
            w_hero=w_hero,
            cand_feat_bk=cand_feat_bk,
            w_cand_feat=w_cand_feat,
        )
        fwd_outs = _call_fwd_impl(p, save_lo_for_bwd=True, **kw_fwd)
        raw_out = _unpack_out_split16_sb(fwd_outs[0], fwd_outs[1], p["orig_b"], n_sub=n_sub)
        dt_carriers = tuple(
            jnp.empty((0,), dtype=x.dtype)
            for x in (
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
                w_out,
            )
        )
        return raw_out, _pack_res(p, fwd_outs, valid_bk, dt_carriers, pre_rmsnorm=pre_rmsnorm)

    def _bwd_v73(res, d_raw_out):
        return _call_bwd_impl(res, d_raw_out, **kw_bwd)

    _core_op_v73.defvjp(_fwd_v73, _bwd_v73)
    return _core_op_v73


_ACTOR1CH_SOL_V73_CACHE: dict[tuple[int, bool, bool, bool, float, bool], Any] = {}


def get_actor1ch_sol_v73_core_op(
    *,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float = 1.0e-6,
    interpret: bool = False,
):
    """Return cached v7.3 / Pre-RMSNorm / FP32-head 1-ch Actor SOL `custom_vjp` EditScorer op."""
    key = (
        int(n_sub),
        bool(has_v73),
        bool(pre_rmsnorm),
        bool(fp32_head),
        float(rms_eps),
        bool(interpret),
    )
    op = _ACTOR1CH_SOL_V73_CACHE.get(key)
    if op is None:
        op = _make_actor1ch_sol_v73_core_op(
            n_sub=n_sub,
            has_v73=has_v73,
            pre_rmsnorm=pre_rmsnorm,
            fp32_head=fp32_head,
            rms_eps=rms_eps,
            interpret=interpret,
        )
        _ACTOR1CH_SOL_V73_CACHE[key] = op
    return op
