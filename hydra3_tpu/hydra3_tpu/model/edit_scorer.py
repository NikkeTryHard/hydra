from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig
from .scorer_post import _center_valid_logits_bk_fp32, _center_valid_logits_tc_fp32
from .stem import (
    ParamsDict,
    _bf16,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _unpack_desc_u32_to_bk,
)
from .value_critic import (
    _align_u4_to_q_rank4,
    _has_qboost_4seat_head,
    reprice_q_rank4_st,
)


def _decode_edit_desc(
    r: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode compact int8/int32 action descriptors [..., 16] into flags and indices."""
    kind = jnp.clip(r[..., 1], 0, 12)
    src = r[..., 2]
    src_ok = (src >= 0) & (src < 4)
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)

    rem_f = r[..., 7:11]  # [..., 4]
    rem_ok = (rem_f >= 0) & (rem_f < 34)  # [..., 4]
    rem_r = rem_ok & (r[..., 11:15] > 0)  # [..., 4]

    # 14 scalar flags (v72_heads.cu:99-119)
    scal_6 = jnp.stack(
        [pri_ok & (r[..., 4] > 0), r[..., 5] > 0, r[..., 6] > 0, r[..., 15] > 0, src_ok, pri_ok],
        axis=-1,
    )
    scal_bits = jnp.concatenate([scal_6, rem_ok, rem_r], axis=-1).astype(jnp.float32)  # [..., 14]

    # Deduplicated edit tuples across 4 removal slots (v72_heads.cu:103-160)
    eq = rem_ok[..., :, None] & rem_ok[..., None, :] & (rem_f[..., :, None] == rem_f[..., None, :])
    prior_mask = jnp.tril(jnp.ones((4, 4), dtype=bool), k=-1)
    is_first = rem_ok & (~jnp.any(eq & prior_mask, axis=-1))  # [..., 4]
    cnt_idx = jnp.clip(jnp.sum(eq.astype(jnp.int32), axis=-1), 1, 4) - 1  # [..., 4] in 0..3
    has_red = jnp.any(eq & rem_r[..., None, :], axis=-1)  # [..., 4]

    oh_kind = jax.nn.one_hot(kind, 13, dtype=jnp.float32)  # [..., 13]
    oh_cnt = jnp.sum(
        jax.nn.one_hot(cnt_idx, 4, dtype=jnp.float32) * is_first[..., None].astype(jnp.float32),
        axis=-2,
    )  # [..., 4]
    red_sum = jnp.sum((is_first & has_red).astype(jnp.float32), axis=-1, keepdims=True)  # [..., 1]
    ones_c = jnp.ones(r.shape[:-1] + (1,), dtype=jnp.float32)
    w_shared = jnp.concatenate(
        [
            ones_c,  # 0: scorer.b
            (~pri_ok)[..., None].astype(jnp.float32),  # 1: null_prim
            (~src_ok)[..., None].astype(jnp.float32),  # 2: null_seat
            oh_kind,  # 3..15: kind_emb (13)
            scal_bits,  # 16..29: scal_emb (14)
            oh_cnt,  # 30..33: edit_cnt_emb (4)
            red_sum,  # 34: edit_red_emb (1)
        ],
        axis=-1,
    )  # [..., 35]

    pri_safe = jnp.clip(pri, 0, 33)
    src_safe = jnp.clip(src, 0, 3)
    rem_f_safe = jnp.clip(rem_f, 0, 33)
    return w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, rem_ok


def _decode_chi_geom_onehot(r: jax.Array) -> jax.Array:
    """Decode pure-descriptor Chi-L/M/R one-hot [..., 3] from (kind==4, pri, rf0, rf1)."""
    kind = jnp.clip(r[..., 1], 0, 12)
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)
    rf0 = r[..., 7]
    rf1 = r[..., 8]
    ro0 = (rf0 >= 0) & (rf0 < 34)
    ro1 = (rf1 >= 0) & (rf1 < 34)
    is_chi = (kind == 4) & pri_ok & ro0 & ro1
    lo_r = jnp.minimum(rf0, rf1)
    hi_r = jnp.maximum(rf0, rf1)
    chi_l = is_chi & (lo_r == pri + 1) & (hi_r == pri + 2)
    chi_m = is_chi & (lo_r == pri - 1) & (hi_r == pri + 1)
    chi_r = is_chi & (lo_r == pri - 2) & (hi_r == pri - 1)
    return jnp.stack([chi_l, chi_m, chi_r], axis=-1).astype(jnp.float32)


def _pack_shared_scorer_table(params: ParamsDict) -> jax.Array:
    """Pack all 35 shared scorer embeddings into one [35, W] BF16 table for single-GEMM lookup."""
    return jnp.concatenate(
        [
            _bf16(params["scorer.b"])[None, :],
            _bf16(params["scorer.null_prim"])[None, :],
            _bf16(params["scorer.null_seat"])[None, :],
            _bf16(params["scorer.kind_emb"]),
            _bf16(params["scorer.scal_emb"]),
            _bf16(params["scorer.edit_cnt_emb"]),
            _bf16(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )  # [35, W] bf16


def _fast_silu_f32(x: jax.Array) -> jax.Array:
    """FP32 single-op vtanh SiLU matching `edit_scorer_vmem.py`'s `_fast_sigmoid_tanh`."""
    x_f32 = _f32(x)
    sig = jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x_f32) + jnp.float32(0.5)
    return x_f32 * sig


def _fast_silu_bf16(x: jax.Array) -> jax.Array:
    """Single-op vtanh SiLU matching `edit_scorer_vmem.py`'s `_fast_sigmoid_tanh`."""
    return _bf16(_fast_silu_f32(x))


def _edit_scorer_mid_act(
    params: ParamsDict,
    a_c: jax.Array,
    *,
    use_fast_sigmoid_tanh: bool = False,
    enable_pre_rmsnorm: bool = False,
    rms_eps: float = 1.0e-6,
    fp32_head: bool = False,
) -> jax.Array:
    """Shared EditScorer Layer-1 SiLU -> Layer-2 pre-activation residual inside SiLU -> [..., W]."""
    silu_bf16 = _fast_silu_bf16 if use_fast_sigmoid_tanh else (lambda x: _bf16(jax.nn.silu(x)))
    if enable_pre_rmsnorm:
        af = _f32(a_c)
        a_in = af * lax.rsqrt(jnp.mean(af * af, axis=-1, keepdims=True) + jnp.float32(rms_eps))
    else:
        a_in = a_c
    sc_hact = silu_bf16(a_in)  # [..., W] bf16
    # Layer 2: CRITICAL pre-activation residual INSIDE SiLU (v72_model_fwd.cu:840-850)!
    mid_mm = _gemm_bf16(sc_hact, params["scorer.w_mid"])
    b_mid_f = _f32(params["scorer.b_mid"]) if fp32_head else _f32(_bf16(params["scorer.b_mid"]))
    v_c = _f32(mid_mm) + b_mid_f + _f32(sc_hact)
    if fp32_head:
        return _fast_silu_f32(v_c) if use_fast_sigmoid_tanh else jax.nn.silu(v_c)
    return silu_bf16(v_c)  # [..., W] bf16


@overload
def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def _edit_scorer_head_from_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    sc_mid_act: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Shared EditScorer output head from `sc_mid_act [..., W]` (bf16 or fp32)."""
    # Output Branch B: Distributional PrivQCritic + optional Regret / 4-seat Opp-Rank4 heads
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
        q_rk4 = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4"]) + _f32(
            params["scorer.b_q_rank4"]
        )
        if u4 is None:
            u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
        else:
            u4_vec = _align_u4_to_q_rank4(_f32(u4), q_rk4.shape)
        if fix_qmse_jacobian:
            action_logits = reprice_q_rank4_st(q_rk4, u4_vec, eta=0.25)
        else:
            q_probs = jax.nn.softmax(q_rk4, axis=-1)
            action_logits = jnp.sum(q_probs * u4_vec, axis=-1)
        regret_logits = None
        if emit_regret_head:
            w_out = _bf16(params["scorer.w_out"])[None, :]  # [1, W]
            regret_logits = (
                _gemm_bf16_to_f32(sc_mid_act, w_out)[..., 0] + _f32(params["scorer.b_out"])[0]
            )
        if not return_q_opp_rank4:
            return action_logits, q_rk4, regret_logits
        q_opp_rk4: jax.Array | None = None
        if _has_qboost_4seat_head(params, cfg):
            q_opp_flat = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_rank4_opp"]) + _f32(
                params["scorer.b_q_rank4_opp"]
            )
            q_opp_rk4 = q_opp_flat.reshape(sc_mid_act.shape[:-1] + (3, 4))
        return action_logits, q_rk4, regret_logits, q_opp_rk4

    # Output Branch A: Actor policy logits (softcap=18.0) or linear scalar PrivQ
    use_fp32_head = bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic))
    if use_fp32_head:
        logits_raw = (
            jnp.sum(_f32(sc_mid_act) * _f32(params["scorer.w_out"]), axis=-1)
            + _f32(params["scorer.b_out"])[0]
        )
    else:
        w_out = _bf16(params["scorer.w_out"])[None, :]  # [1, W]
        logits_raw = _gemm_bf16_to_f32(sc_mid_act, w_out)[..., 0] + _f32(params["scorer.b_out"])[0]
    if direct_delta is not None:
        logits_raw = logits_raw + _f32(direct_delta)
    if use_fp32_head and (not skip_score_center):
        if logits_raw.ndim >= 2 and valid_mask is not None:
            logits_raw = _center_valid_logits_bk_fp32(logits_raw, valid_mask)
        elif logits_raw.ndim == 1 and cand_game_id is not None and batch_size is not None:
            logits_raw = _center_valid_logits_tc_fp32(logits_raw, cand_game_id, int(batch_size))
    cap = 0.0 if cfg.is_priv_qcritic else float(cfg.logit_softcap)
    action_logits = cap * jnp.tanh(logits_raw / cap) if cap > 0.0 else logits_raw
    q_pub_rk4: jax.Array | None = None
    if (not cfg.is_priv_qcritic) and ("scorer.w_q_pub_rank4" in params) and (not skip_q_pub_head):
        b_q_pub = (
            _f32(params["scorer.b_q_pub_rank4"])
            if "scorer.b_q_pub_rank4" in params
            else jnp.zeros((4,), dtype=jnp.float32)
        )
        q_pub_rk4 = _gemm_bf16_to_f32(sc_mid_act, params["scorer.w_q_pub_rank4"]) + b_q_pub
    if return_q_opp_rank4:
        return action_logits, q_pub_rk4, None, None
    return action_logits, q_pub_rk4, None


@overload
def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[False] = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]: ...


@overload
def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: Literal[True],
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]: ...


def _edit_scorer_mlp_tail(
    params: ParamsDict,
    cfg: V72ModelConfig,
    a_c: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    return_q_opp_rank4: bool = False,
    direct_delta: jax.Array | None = None,
    skip_q_pub_head: bool = False,
    valid_mask: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    batch_size: int | None = None,
    skip_score_center: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, jax.Array | None]
    | tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]
):
    """Shared EditScorer Layer-1 SiLU -> Layer-2 pre-act residual SiLU -> output head."""
    sc_mid_act = _edit_scorer_mid_act(
        params,
        a_c,
        enable_pre_rmsnorm=bool(cfg.enable_scorer_pre_rmsnorm),
        rms_eps=float(cfg.rms_eps),
        fp32_head=bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic)),
    )
    if return_q_opp_rank4:
        return _edit_scorer_head_from_mid_act(
            params,
            cfg,
            sc_mid_act,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            return_q_opp_rank4=True,
            direct_delta=direct_delta,
            skip_q_pub_head=skip_q_pub_head,
            valid_mask=valid_mask,
            cand_game_id=cand_game_id,
            batch_size=batch_size,
            skip_score_center=skip_score_center,
        )
    return _edit_scorer_head_from_mid_act(
        params,
        cfg,
        sc_mid_act,
        u4=u4,
        emit_regret_head=emit_regret_head,
        fix_qmse_jacobian=fix_qmse_jacobian,
        direct_delta=direct_delta,
        skip_q_pub_head=skip_q_pub_head,
        valid_mask=valid_mask,
        cand_game_id=cand_game_id,
        batch_size=batch_size,
        skip_score_center=skip_score_center,
    )


def _apply_chi_geom_emb(chi_oh: jax.Array, chi_geom_emb: jax.Array) -> jax.Array:
    """Apply `[..., 3]` Chi-L/M/R one-hot against `[3, W]` embedding without swapaxes/DotThunk."""
    emb_f32 = _f32(chi_geom_emb)
    oh_f32 = chi_oh.astype(jnp.float32)
    return (
        oh_f32[..., 0:1] * emb_f32[0]
        + oh_f32[..., 1:2] * emb_f32[1]
        + oh_f32[..., 2:3] * emb_f32[2]
    )


def _edit_scorer_chosen_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    encoded: jax.Array,  # [B, 39, W] bf16
    chosen_desc_i8: jax.Array,  # [B, 16] i8
    *,
    chosen_cand_feat_bf16: jax.Array | None = None,  # [B, 16] bf16/u16 (v7.3)
) -> jax.Array:
    """Compute chosen-action EditScorer hidden representation `sc_mid_act [B, W]` (bf16 or fp32)."""
    tiles, seats, glob = encoded[:, 0:34, :], encoded[:, 34:38, :], encoded[:, 38, :]
    r = chosen_desc_i8.astype(jnp.int32)  # [B, 16]
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r)
    shared_tbl = _pack_shared_scorer_table(params)

    # Extract exact single-row tile/seat vectors via dense [B, N] @ [B, N, W] MXU contractions
    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * pri_ok[:, None].astype(jnp.bfloat16)
    t_pri = _bf16(jnp.einsum("bt,btw->bw", oh_pri, tiles, preferred_element_type=jnp.float32))
    p_pri = _f32(_gemm_bf16(t_pri, params["scorer.w_tile_prim"])) * pri_ok[:, None].astype(
        jnp.float32
    )

    # Handle up to 2 distinct removed tile faces bit-faithfully (Chi=2; Pon/Kan/Disc=1; else=0).
    oh_ed01 = jax.nn.one_hot(rem_f_safe[:, :2], 34, dtype=jnp.bfloat16) * is_first[
        :, :2, None
    ].astype(jnp.bfloat16)
    t_ed01 = _bf16(jnp.einsum("bkt,btw->bkw", oh_ed01, tiles, preferred_element_type=jnp.float32))
    p_ed = jnp.sum(
        _f32(_gemm_bf16(t_ed01, params["scorer.w_tile_edit"]))
        * is_first[:, :2, None].astype(jnp.float32),
        axis=1,
    )

    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * src_ok[:, None].astype(jnp.bfloat16)
    s_src = _bf16(jnp.einsum("bs,bsw->bw", oh_src, seats, preferred_element_type=jnp.float32))
    p_src = _f32(_gemm_bf16(s_src, params["scorer.w_seat"])) * src_ok[:, None].astype(jnp.float32)

    p_glob = _f32(_gemm_bf16(glob, params["scorer.w_glob"]))
    p_shared = lax.dot_general(
        _bf16(w_shared), shared_tbl, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    a_c = p_glob + p_pri + p_ed + p_src + p_shared  # [B, W] f32
    if "scorer.w_hero_seat" in params:
        a_c = a_c + _f32(_gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"]))
    if "scorer.chi_geom_emb" in params:
        a_c = a_c + _apply_chi_geom_emb(_decode_chi_geom_onehot(r), params["scorer.chi_geom_emb"])
    if chosen_cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        ch_cf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if chosen_cand_feat_bf16.dtype == jnp.uint16
            else _bf16(chosen_cand_feat_bf16)
        )
        a_c = a_c + _gemm_bf16_to_f32(ch_cf, params["scorer.w_cand_feat"])
    return _edit_scorer_mid_act(
        params,
        a_c,
        enable_pre_rmsnorm=bool(cfg.enable_scorer_pre_rmsnorm),
        rms_eps=float(cfg.rms_eps),
        fp32_head=bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic)),
    )


def _ensure_enc_b39(enc_bf16: jax.Array, orig_b: int) -> jax.Array:
    """Accept either unpacked `[B, 39, W]` or 3-game packed `[n_sb, 128, W]` backbone output."""
    if enc_bf16.ndim != 3:
        raise ValueError(f"Expected 3D encoded tensor, got shape {enc_bf16.shape}")
    if enc_bf16.shape[1] == SEQ_LEN:
        return _bf16(enc_bf16)
    if enc_bf16.shape[1] == 128:
        n_sb = int(enc_bf16.shape[0])
        w_dim = int(enc_bf16.shape[2])
        return _bf16(enc_bf16[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, w_dim)[:orig_b])
    raise ValueError(
        f"Expected encoded shape [B, {SEQ_LEN}, W] or [n_sb, 128, W], got {enc_bf16.shape}"
    )


def extract_chosen_sc_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_bf16: jax.Array,
    chosen_desc_i8: jax.Array,
    chosen_cand_feat_bf16: jax.Array | None = None,
) -> jax.Array:
    """Extract chosen-action EditScorer hidden representation `[B, W]` BF16 via lightweight K=1 XLA.

    Accepts either unpacked `[B, 39, W]` or 3-game packed `[n_sb, 128, W]` encoded tensors, and
    either `[B, 16]` or `[B, 1, 16]` chosen action descriptors/features, requiring zero Pallas
    VMEM kernel changes.
    """
    if chosen_desc_i8.ndim == 3:
        if chosen_desc_i8.shape[1] != 1:
            raise ValueError(
                f"Expected chosen_desc_i8 [B, 16] or [B, 1, 16], got {chosen_desc_i8.shape}"
            )
        desc_2d = chosen_desc_i8[:, 0, :]
    else:
        desc_2d = chosen_desc_i8
    B = int(desc_2d.shape[0])
    enc_39 = _ensure_enc_b39(enc_bf16, B)
    cf_2d = chosen_cand_feat_bf16
    if cf_2d is not None and cf_2d.ndim == 3:
        if cf_2d.shape[1] != 1:
            raise ValueError(
                f"Expected chosen_cand_feat_bf16 [B, 16] or [B, 1, 16], got {cf_2d.shape}"
            )
        cf_2d = cf_2d[:, 0, :]
    return _edit_scorer_chosen_mid_act(
        params,
        cfg,
        enc_39,
        desc_2d,
        chosen_cand_feat_bf16=cf_2d,
    )


def extract_all_k_sc_mid_act(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_bf16: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array | None = None,
    *,
    cand_feat_bf16: jax.Array | None = None,
    use_fast_sigmoid_tanh: bool = True,
) -> jax.Array:
    """Extract all-candidate EditScorer hidden representation `[B, K, W]` (bf16 or fp32).

    Accepts unpacked `[B, 39, W]` or 3-game packed `enc_sb [n_sb, 128, W]` and `[B, K, 16]` i8
    or `[B, K, 4]` u32 descriptors. Padded slots `k >= legal_counts` are zeroed preserving dtype.
    """
    if desc_bk.dtype == jnp.uint32 and desc_bk.ndim == 3 and desc_bk.shape[-1] == 4:
        r_bk = _unpack_desc_u32_to_bk(desc_bk).astype(jnp.int32)
    else:
        r_bk = desc_bk.astype(jnp.int32)
    B, K = int(r_bk.shape[0]), int(r_bk.shape[1])
    encoded = _ensure_enc_b39(enc_bf16, B)
    W_dim = int(encoded.shape[-1])
    tiles, seats, glob = encoded[:, 0:34, :], encoded[:, 34:38, :], encoded[:, 38, :]

    tile_pe = _gemm_bf16(
        tiles, jnp.concatenate([params["scorer.w_tile_prim"], params["scorer.w_tile_edit"]], axis=0)
    )
    tile_prim, tile_edit = tile_pe[:, :, :W_dim], tile_pe[:, :, W_dim:]
    seat_proj = _gemm_bf16(seats, params["scorer.w_seat"])
    glob_proj = _gemm_bf16(glob, params["scorer.w_glob"])
    hero_proj = (
        _gemm_bf16(encoded[:, 34, :], params["scorer.w_hero_seat"])
        if "scorer.w_hero_seat" in params
        else None
    )

    slot_k = jnp.arange(K, dtype=jnp.int32)[None, :]
    valid_bk = (
        slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, K)[:, None]
        if legal_counts is not None
        else jnp.ones((B, K), dtype=jnp.bool_)
    )

    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(r_bk)
    shared_tbl = _pack_shared_scorer_table(params)

    vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
    vf_f32 = valid_bk.astype(jnp.float32)
    m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
        ..., None
    ].astype(jnp.bfloat16)
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[..., None].astype(
        jnp.bfloat16
    )

    state_73 = jnp.concatenate([tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1)
    M_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)
    s_state = lax.dot_general(
        M_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    )
    s_shared = lax.dot_general(
        _bf16(w_shared) * vf_bf,
        shared_tbl,
        (((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    a_bk = s_state + s_shared
    if hero_proj is not None:
        a_bk = a_bk + _f32(hero_proj)[:, None, :] * vf_f32[..., None]
    if "scorer.chi_geom_emb" in params:
        a_bk = a_bk + _apply_chi_geom_emb(
            _decode_chi_geom_onehot(r_bk) * vf_f32[..., None], params["scorer.chi_geom_emb"]
        )
    if cand_feat_bf16 is not None and ("scorer.w_cand_feat" in params):
        cf_bk = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if cand_feat_bf16.dtype == jnp.uint16
            else _bf16(cand_feat_bf16)
        )
        a_bk = a_bk + _gemm_bf16_to_f32(cf_bk * vf_bf, params["scorer.w_cand_feat"])

    sc_mid_act = _edit_scorer_mid_act(
        params,
        a_bk,
        use_fast_sigmoid_tanh=use_fast_sigmoid_tanh,
        enable_pre_rmsnorm=bool(cfg.enable_scorer_pre_rmsnorm),
        rms_eps=float(cfg.rms_eps),
        fp32_head=bool(cfg.scorer_fp32_head and (not cfg.is_priv_qcritic)),
    )
    return jnp.where(valid_bk[..., None], sc_mid_act, jnp.zeros((), dtype=sc_mid_act.dtype))
