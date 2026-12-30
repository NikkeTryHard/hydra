from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _G_SUB,
    _G_SUB_SB,
    _HEAD_CH_PAD_QB4,
    _K_MAX,
    _SHARED_PAD,
    _choose_n_sub_6g_all_k,
    _pack_shared_table_40,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k import _edit_scorer_all_k_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k_sb import _edit_scorer_all_k_sb_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.edit_scorer.pack_tiles import (
    _pack_cand_feat_all_k,
    _pack_cand_feat_all_k_sb,
    _pack_desc_all_k_auto,
    _pack_desc_all_k_sb_auto,
    _pack_encoded_all_k,
    _pack_hero_all_k,
    _unpack_head_out_all_k_qb4,
    _unpack_head_out_all_k_sb_qb4,
)
from hydra3_tpu.model import (
    ParamsDict,
    _bf16,
    _f32,
    _fn_accepts_kwarg,
    _is_tpu_lowering_target,
    edit_scorer_forward,
    extract_all_k_sc_mid_act,
)


def _call_edit_scorer_forward_fallback(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_fb: jax.Array,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    *,
    desc_bk: jax.Array | None,
    cand_feat_bf16: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array | None,
    legal_mask: jax.Array | None,
    return_dense_bk: bool,
    u4: jax.Array | None,
    emit_regret_head: bool,
    fix_qmse_jacobian: bool,
    return_q_rank4: bool | None,
    return_q_opp_rank4: bool,
    w_q_rank4_opp: jax.Array | None,
    b_q_rank4_opp: jax.Array | None,
    skip_q_pub_head: bool,
    skip_score_center: bool,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Delegate cleanly to pure-JAX `edit_scorer_forward` matching VMEM contract (no cand_direct)."""
    need_copy = ("scorer.w_cand_direct" in params) or (
        return_q_opp_rank4 and (w_q_rank4_opp is not None or b_q_rank4_opp is not None)
    )
    p_fb = {k: v for k, v in params.items() if k != "scorer.w_cand_direct"} if need_copy else params
    if return_q_opp_rank4:
        if w_q_rank4_opp is not None:
            p_fb["scorer.w_q_rank4_opp"] = w_q_rank4_opp
        if b_q_rank4_opp is not None:
            p_fb["scorer.b_q_rank4_opp"] = b_q_rank4_opp
    cfg_fb = (
        dataclasses.replace(cfg, enable_dist_q_rank4=bool(return_q_rank4))
        if (
            return_q_rank4 is not None
            and cfg.is_priv_qcritic
            and bool(return_q_rank4) != bool(cfg.enable_dist_q_rank4)
        )
        else cfg
    )
    opt_kw: dict[str, Any] = {}
    if legal_mask is not None and _fn_accepts_kwarg(edit_scorer_forward, "legal_mask"):
        opt_kw["legal_mask"] = legal_mask
    if _fn_accepts_kwarg(edit_scorer_forward, "skip_score_center"):
        opt_kw["skip_score_center"] = skip_score_center
    if return_q_opp_rank4:
        opt_kw["return_q_opp_rank4"] = True
    fwd_fn: Any = edit_scorer_forward
    return fwd_fn(
        p_fb,
        cfg_fb,
        enc_fb,
        desc_i8,
        cand_game_id,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat_bf16,
        cand_offsets=cand_offsets,
        legal_counts=legal_counts,
        return_dense_bk=return_dense_bk,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        skip_q_pub_head=skip_q_pub_head,
        **opt_kw,
    )


def _run_all_k_qb4_fwd(
    encoded: jax.Array,
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    params: ParamsDict,
    shared_40: jax.Array,
    w_head_24: jax.Array,
    *,
    n_sb: int,
    fp32_matmul: bool,
    interpret: bool,
    has_v73: bool,
    cand_feat_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward-only 24-ch 7-game VMEM All-K dispatch (1+4+12+7 head channels, +144 KiB VMEM)."""
    B, _, W = encoded.shape
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    bg = n_sb * _G_SUB
    n_tiles = (B + bg - 1) // bg
    tiles_p, seats_p, glob_p = _pack_encoded_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
    if desc_u32 is not None:
        desc_in = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    else:
        assert desc_bk is not None, "_run_all_k_qb4_fwd requires desc_bk or desc_u32."
        desc_in = desc_bk
    desc_w4 = _pack_desc_all_k_auto(desc_in, valid_bk, n_tiles, n_sb=n_sb)
    bm_src = _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
    b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
    w_tpe_m = jnp.concatenate(
        [
            params["scorer.w_tile_prim"].astype(mat_dtype),
            params["scorer.w_tile_edit"].astype(mat_dtype),
        ],
        axis=0,
    )
    hero_p: jax.Array | None = None
    cf_p: jax.Array | None = None
    w_hero_m: jax.Array | None = None
    w_cf_t_m: jax.Array | None = None
    if has_v73:
        assert cand_feat_bk is not None
        hero_p = _pack_hero_all_k(encoded, n_tiles, mat_dtype, n_sb=n_sb)
        cf_p = _pack_cand_feat_all_k(cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sb=n_sb)
        w_hero_m = params["scorer.w_hero_seat"].astype(mat_dtype)
        w_cf_t_m = jnp.swapaxes(params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1)
    out_24 = _edit_scorer_all_k_fwd_pallas(
        tiles_p,
        seats_p,
        glob_p,
        desc_w4,
        w_tpe_m,
        params["scorer.w_seat"].astype(mat_dtype),
        params["scorer.w_glob"].astype(mat_dtype),
        params["scorer.w_mid"].astype(mat_dtype),
        b_mid_8,
        shared_40.astype(mat_dtype),
        w_head_24.astype(mat_dtype),
        n_sb=n_sb,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        hero_pad=hero_p,
        cand_feat_pad=cf_p,
        w_hero=w_hero_m,
        w_cf_t=w_cf_t_m,
        head_ch_pad=_HEAD_CH_PAD_QB4,
    )
    return _unpack_head_out_all_k_qb4(out_24, B, n_sb=n_sb)


def _run_all_k_sb_qb4_fwd(
    enc_sb: jax.Array,
    desc_bk: jax.Array | None,
    valid_bk: jax.Array,
    params: ParamsDict,
    shared_40: jax.Array,
    w_head_24: jax.Array,
    *,
    n_sub: int,
    fp32_matmul: bool,
    interpret: bool,
    has_v73: bool,
    cand_feat_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Forward-only 24-ch zero-copy `enc_sb` VMEM All-K dispatch (1+4+12+7 head channels)."""
    n_sb, _, W = enc_sb.shape
    orig_B = valid_bk.shape[0]
    sb_tile = 2 * n_sub
    n_tiles = n_sb // sb_tile
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
    if desc_u32 is not None:
        desc_in = desc_u32 if desc_u32.dtype == jnp.uint32 else desc_u32.astype(jnp.uint32)
    else:
        assert desc_bk is not None, "_run_all_k_sb_qb4_fwd requires desc_bk or desc_u32."
        desc_in = desc_bk
    desc_w4 = _pack_desc_all_k_sb_auto(desc_in, valid_bk, n_tiles, n_sub=n_sub)
    bm_src = _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
    b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
    w_tpe_m = jnp.concatenate(
        [
            params["scorer.w_tile_prim"].astype(mat_dtype),
            params["scorer.w_tile_edit"].astype(mat_dtype),
        ],
        axis=0,
    )
    if has_v73:
        assert cand_feat_bk is not None
        cf_p: jax.Array | None = _pack_cand_feat_all_k_sb(
            cand_feat_bk, valid_bk, n_tiles, mat_dtype, n_sub=n_sub
        )
        w_sg_m = jnp.concatenate(
            [
                params["scorer.w_seat"].astype(mat_dtype),
                params["scorer.w_glob"].astype(mat_dtype),
                params["scorer.w_hero_seat"].astype(mat_dtype),
            ],
            axis=0,
        )
        w_cf_t_m: jax.Array | None = jnp.swapaxes(
            params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1
        )
    else:
        cf_p = None
        w_sg_m = jnp.concatenate(
            [
                params["scorer.w_seat"].astype(mat_dtype),
                params["scorer.w_glob"].astype(mat_dtype),
            ],
            axis=0,
        )
        w_cf_t_m = None
    sh_128 = jnp.pad(
        shared_40.astype(mat_dtype),
        ((0, 128 - _SHARED_PAD), (0, 0)),
        constant_values=jnp.asarray(0.0, dtype=mat_dtype),
    )
    out_24 = _edit_scorer_all_k_sb_fwd_pallas(
        enc_m,
        desc_w4,
        w_tpe_m,
        w_sg_m,
        params["scorer.w_mid"].astype(mat_dtype),
        b_mid_8,
        sh_128,
        w_head_24.astype(mat_dtype),
        n_sub=n_sub,
        fp32_matmul=fp32_matmul,
        interpret=interpret,
        cand_feat_pad=cf_p,
        w_cf_t=w_cf_t_m,
        head_ch_pad=_HEAD_CH_PAD_QB4,
    )
    return _unpack_head_out_all_k_sb_qb4(out_24, orig_B, n_sub=n_sub)


def edit_scorer_all_k_multihead_vmem(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_sb: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    w_readouts_bf16: jax.Array,
    b_out_f32: jax.Array | None = None,
    *,
    cand_feat_bf16: jax.Array | None = None,
    sb_per_tile: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Forward-only multi-head (1 <= M <= 24) VMEM All-K readout reusing `_HEAD_CH_PAD_QB4 = 24`.

    Zero-pads `w_readouts_bf16 [M, W]` to `[24, W]` and invokes `_edit_scorer_all_k_sb_fwd_pallas`
    on TPU (or when `interpret=True`) so all `M <= 24` readouts share one VMEM MXU matmul with
    zero HBM traffic for `sc_mid_act`. Routes through pure-JAX `extract_all_k_sc_mid_act` on CPU
    or whenever `enable_scorer_pre_rmsnorm` / actor `scorer_fp32_head` is active (with FP32 head
    dot-product and pre-softcap valid-slot centering for `scorer_fp32_head`).

    Applies exact FP32 `+ b_out`, optional valid-slot centering, and `cap * tanh(raw / cap)`
    (when `cfg.logit_softcap > 0` for non-PrivQ actors), masks illegal slots `k >= legal_counts`
    with `-1e9`, and returns `(logits_bkm [B, K, M] f32, best_bm [B, M] i32)`.
    """
    B, K = int(desc_bk.shape[0]), int(desc_bk.shape[1])
    W = int(enc_sb.shape[-1])
    if w_readouts_bf16.ndim != 2:
        raise ValueError(f"w_readouts_bf16 must be 2D [M, W], got {w_readouts_bf16.shape}")
    M = int(w_readouts_bf16.shape[0])
    if not (1 <= M <= _HEAD_CH_PAD_QB4):
        raise ValueError(
            f"w_readouts_bf16 head count M must be in [1, {_HEAD_CH_PAD_QB4}], got {M}"
        )
    if int(w_readouts_bf16.shape[1]) != W:
        raise ValueError(f"w_readouts_bf16 width {w_readouts_bf16.shape[1]} != enc width {W}")

    b_src = (
        _f32(params["scorer.b_out"])[0]
        if b_out_f32 is None
        else jnp.asarray(b_out_f32, dtype=jnp.float32)
    )
    if b_src.ndim == 0:
        b_vec = b_src[None, None, None]
    elif b_src.ndim == 1 and int(b_src.shape[0]) in (1, M):
        b_vec = b_src[None, None, :]
    else:
        raise ValueError(f"b_out_f32 must be scalar, (1,), or ({M},), got {b_src.shape}")

    slot_k = jnp.arange(K, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, K)[:, None]
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    has_v73 = "scorer.w_hero_seat" in params
    cf_use: jax.Array | None = None
    if has_v73:
        assert "scorer.chi_geom_emb" in params and "scorer.w_cand_feat" in params, (
            "v7.3 EditScorer requires scorer.w_hero_seat, scorer.chi_geom_emb, and scorer.w_cand_feat"
        )
        cf_use = (
            jnp.zeros((B, K, _CAND_FEAT_COLS), dtype=mat_dtype)
            if cand_feat_bf16 is None
            else cand_feat_bf16
        )

    use_pre_rms = bool(getattr(cfg, "enable_scorer_pre_rmsnorm", False))
    use_fp32_head = bool(getattr(cfg, "scorer_fp32_head", False)) and (not cfg.is_priv_qcritic)
    run_pallas = (
        ((interpret or _is_tpu_lowering_target()) if use_pallas is None else bool(use_pallas))
        and (not use_pre_rms)
        and (not use_fp32_head)
    )
    if run_pallas:
        if K != _K_MAX:
            raise ValueError(f"Pallas multihead VMEM path requires K={_K_MAX}, got {K}")
        enc_m = enc_sb if enc_sb.dtype == mat_dtype else enc_sb.astype(mat_dtype)
        zero_m = jnp.asarray(0.0, dtype=mat_dtype)
        if enc_m.shape[1] == 39:
            n_sb_raw = (B + 2) // 3
            n_sb_use = n_sb_raw + (n_sb_raw & 1)
            b_pad_sb = n_sb_use * 3
            if b_pad_sb > enc_m.shape[0]:
                enc_m = jnp.pad(
                    enc_m, ((0, b_pad_sb - enc_m.shape[0]), (0, 0), (0, 0)), constant_values=zero_m
                )
            enc_m = jnp.pad(
                enc_m[:b_pad_sb].reshape(n_sb_use, 117, W),
                ((0, 0), (0, 11), (0, 0)),
                constant_values=zero_m,
            )
        elif enc_m.shape[1] == 128:
            if int(enc_m.shape[0]) % 2 != 0:
                enc_m = jnp.pad(enc_m, ((0, 1), (0, 0), (0, 0)), constant_values=zero_m)
        else:
            raise ValueError(f"Expected enc_sb [n_sb, 128, W] or [B, 39, W], got {enc_sb.shape}")

        n_sb_in = int(enc_m.shape[0])
        if B > n_sb_in * 3:
            raise ValueError(f"Batch size B={B} exceeds enc_sb capacity {n_sb_in * 3}")
        n_sub = _choose_n_sub_6g_all_k(n_sb_in) if sb_per_tile is None else int(sb_per_tile)
        assert n_sub in (1, 2, 3, 4, 6, 8, 9) and (n_sb_in % (2 * n_sub) == 0), (
            f"sb_per_tile={n_sub} invalid for n_sb={n_sb_in}"
        )
        n_tiles = n_sb_in // (2 * n_sub)
        desc_w4 = _pack_desc_all_k_sb_auto(desc_bk, valid_bk, n_tiles, n_sub=n_sub)
        bm_src = (
            _f32(params["scorer.b_mid"]) if fp32_matmul else _f32(_bf16(params["scorer.b_mid"]))
        )
        b_mid_8 = jnp.broadcast_to(bm_src[None, :], (8, W))
        w_tpe_m = jnp.concatenate(
            [
                params["scorer.w_tile_prim"].astype(mat_dtype),
                params["scorer.w_tile_edit"].astype(mat_dtype),
            ],
            axis=0,
        )
        if has_v73:
            assert cf_use is not None
            cf_p: jax.Array | None = _pack_cand_feat_all_k_sb(
                cf_use, valid_bk, n_tiles, mat_dtype, n_sub=n_sub
            )
            w_sg_m = jnp.concatenate(
                [
                    params["scorer.w_seat"].astype(mat_dtype),
                    params["scorer.w_glob"].astype(mat_dtype),
                    params["scorer.w_hero_seat"].astype(mat_dtype),
                ],
                axis=0,
            )
            w_cf_t_m: jax.Array | None = jnp.swapaxes(
                params["scorer.w_cand_feat"].astype(mat_dtype), 0, 1
            )
        else:
            cf_p = None
            w_sg_m = jnp.concatenate(
                [
                    params["scorer.w_seat"].astype(mat_dtype),
                    params["scorer.w_glob"].astype(mat_dtype),
                ],
                axis=0,
            )
            w_cf_t_m = None
        shared_40 = _pack_shared_table_40(params, fp32_matmul=fp32_matmul)
        sh_128 = jnp.pad(
            shared_40.astype(mat_dtype),
            ((0, 128 - _SHARED_PAD), (0, 0)),
            constant_values=zero_m,
        )
        w_m = w_readouts_bf16.astype(mat_dtype)
        w_head_24 = (
            jnp.pad(w_m, ((0, _HEAD_CH_PAD_QB4 - M), (0, 0)), constant_values=zero_m)
            if M < _HEAD_CH_PAD_QB4
            else w_m
        )
        out_24 = _edit_scorer_all_k_sb_fwd_pallas(
            enc_m,
            desc_w4,
            w_tpe_m,
            w_sg_m,
            params["scorer.w_mid"].astype(mat_dtype),
            b_mid_8,
            sh_128,
            w_head_24,
            n_sub=n_sub,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            cand_feat_pad=cf_p,
            w_cf_t=w_cf_t_m,
            head_ch_pad=_HEAD_CH_PAD_QB4,
        )
        bg = n_sub * _G_SUB_SB
        n_cand = bg * _K_MAX
        b_pad = n_tiles * bg
        trimmed = out_24[:, :, :n_cand].reshape(n_tiles, _HEAD_CH_PAD_QB4, bg, _K_MAX)
        raw_bkm = jnp.moveaxis(trimmed[:, :M, :, :], 1, -1).reshape(b_pad, _K_MAX, M)[:B, :, :]
    else:
        sc_mid_act = extract_all_k_sc_mid_act(
            params,
            cfg,
            enc_sb,
            desc_bk,
            legal_counts,
            cand_feat_bf16=cf_use,
            use_fast_sigmoid_tanh=not (use_pre_rms or use_fp32_head),
        )
        head_dtype = jnp.float32 if (fp32_matmul or use_fp32_head) else mat_dtype
        w_m = w_readouts_bf16.astype(head_dtype)
        raw_bkm = lax.dot_general(
            sc_mid_act.astype(head_dtype),
            w_m,
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST if (fp32_matmul or use_fp32_head) else None,
            preferred_element_type=jnp.float32,
        )

    logits_raw = raw_bkm + b_vec
    if use_fp32_head:
        valid_bkm = valid_bk[:, :, None]
        vf = valid_bkm.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(vf, axis=1, keepdims=True), jnp.float32(1.0))
        mean_v = (
            jnp.sum(jnp.where(valid_bkm, logits_raw, jnp.float32(0.0)), axis=1, keepdims=True)
            / denom
        )
        logits_raw = jnp.where(valid_bkm, logits_raw - mean_v, jnp.float32(0.0))
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    if cap > 0.0:
        logits_capped = jnp.float32(cap) * jnp.tanh(logits_raw / jnp.float32(cap))
    else:
        logits_capped = logits_raw
    logits_bkm = jnp.where(valid_bk[..., None], logits_capped, jnp.float32(-1e9))
    best_bm = jnp.argmax(logits_bkm, axis=1).astype(jnp.int32)
    return logits_bkm, best_bm
