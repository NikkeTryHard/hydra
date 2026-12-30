from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import HEAD_DIM, SEQ_LEN, V72ModelConfig, attnres_source_slots
from ..kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from ..s3_symmetry import sanitize_tok_pub_s3, sanitize_tok_pub_s3_packed
from .event_gru import event_gru_forward
from .forward_privq import edit_scorer_forward
from .per_tile_readout import _per_tile_readout_dispatch, edit_scorer_chosen_forward
from .stem import (
    _EDGE_TYPE_39X39,
    _EDGE_TYPE_39X39_DIRECTED,
    ParamsDict,
    _apply_cand_direct_post_vmem,
    _bf16,
    _block_attnres,
    _cand_direct_delta,
    _compute_stem_r0,
    _f32,
    _fn_accepts_kwarg,
    _gemm_bf16,
    _rmsnorm_bf16,
    _unpack_desc_u32_to_bk,
)
from .value_critic import _has_qboost_4seat_head, _reprice_q_rank4_from_logits


def _invoke_all_k(
    all_k_fn: Any,
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_arg: jax.Array | None,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    *,
    common: dict[str, Any],
    want_q_opp: bool,
    kw_f: dict[str, Any],
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    if want_q_opp:
        action_logits, q4_out, regret_logits, q_opp_logits = all_k_fn(
            params, cfg, enc_arg, desc_i8, cand_game_id, return_q_opp_rank4=True, **common, **kw_f
        )
        return action_logits, q4_out, regret_logits, q_opp_logits
    action_logits, q4_out, regret_logits = all_k_fn(
        params, cfg, enc_arg, desc_i8, cand_game_id, **common, **kw_f
    )
    return action_logits, q4_out, regret_logits, None


def _fallback_edit_scorer(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc_arg: jax.Array,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    *,
    common: dict[str, Any],
    want_q_opp: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    desc_bk_fb = (
        _unpack_desc_u32_to_bk(common["desc_u32"])
        if common["desc_u32"] is not None
        else common["desc_bk"]
    )
    kw = {**common, "desc_bk": desc_bk_fb}
    kw.pop("desc_u32", None)
    if want_q_opp:
        action_logits, q4_out, regret_logits, q_opp_logits = edit_scorer_forward(
            params, cfg, enc_arg, desc_i8, cand_game_id, return_q_opp_rank4=True, **kw
        )
        return action_logits, q4_out, regret_logits, q_opp_logits
    action_logits, q4_out, regret_logits = edit_scorer_forward(
        params, cfg, enc_arg, desc_i8, cand_game_id, **kw
    )
    return action_logits, q4_out, regret_logits, None


def _dispatch_edit_scorer(
    params: ParamsDict,
    cfg: V72ModelConfig,
    enc: jax.Array,
    *,
    is_sb: bool,
    orig_b: int,
    get_enc_b39: Any,
    ops: dict[str, Any],
    has_v73_scorer: bool,
    cf_bf: jax.Array | None,
    ch_cf_bf: jax.Array | None,
    cand_feat_bf16: jax.Array | None,
    chosen_desc_i8: jax.Array | None,
    chosen_cand_feat_bf16: jax.Array | None,
    desc_i8: jax.Array | None,
    cand_game_id: jax.Array | None,
    desc_bk: jax.Array | None,
    desc_u32: jax.Array | None,
    cand_offsets: jax.Array | None,
    legal_counts: jax.Array | None,
    return_dense_bk: bool,
    cand_readout_idx: jax.Array | None,
    u4: jax.Array | None,
    emit_regret_head: bool,
    fix_qmse_jacobian: bool,
    skip_q_pub_head: bool,
    emit_chosen_idx: jax.Array | None = None,
) -> tuple[
    jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None
]:
    want_q_opp = _has_qboost_4seat_head(params, cfg)
    want_actor_q_pub = bool(
        (not cfg.is_priv_qcritic) and ("scorer.w_q_pub_rank4" in params) and (not skip_q_pub_head)
    )
    u4_per_sample = (u4 is not None) and (u4.ndim > 1)
    u4_kern = None if u4_per_sample else u4
    action_logits: jax.Array | None = None
    q4_out: jax.Array | None = None
    regret_logits: jax.Array | None = None
    q_opp_rank4_logits: jax.Array | None = None
    chosen_mid_act: jax.Array | None = None
    if cfg.uses_per_tile_readout:
        action_logits = _per_tile_readout_dispatch(
            params,
            cfg,
            enc,
            is_sb=is_sb,
            orig_b=orig_b,
            chosen_desc_i8=chosen_desc_i8,
            desc_bk=desc_bk,
            desc_u32=desc_u32,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=return_dense_bk,
            cand_readout_idx=cand_readout_idx,
        )
    elif chosen_desc_i8 is not None:
        chosen_fn = ops.get("edit_scorer_chosen")
        chosen_supports_v73 = (chosen_fn is not None) and _fn_accepts_kwarg(
            chosen_fn, "chosen_cand_feat_bf16"
        )
        chosen_supports_q_pub = (chosen_fn is not None) and _fn_accepts_kwarg(
            chosen_fn, "skip_q_pub_head"
        )
        chosen_feat = ch_cf_bf if is_sb else chosen_cand_feat_bf16
        use_chosen_kernel = (
            (chosen_fn is not None)
            and ((not (has_v73_scorer or chosen_feat is not None)) or chosen_supports_v73)
            and ((not want_actor_q_pub) or chosen_supports_q_pub)
        )
        use_cand_direct_ch = (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (chosen_feat is not None)
        )
        cfg_ch = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_ch else cfg
        ran_chosen_kernel = False
        if (
            use_chosen_kernel
            and chosen_fn is not None
            and is_sb
            and _fn_accepts_kwarg(chosen_fn, "enc_sb")
        ):
            ran_chosen_kernel = True
            kw_f: dict[str, Any] = (
                {"fix_qmse_jacobian": fix_qmse_jacobian}
                if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
                else {}
            )
            if chosen_supports_v73 and chosen_feat is not None:
                kw_f["chosen_cand_feat_bf16"] = chosen_feat
            if chosen_supports_q_pub:
                kw_f["skip_q_pub_head"] = skip_q_pub_head
            action_logits, q4_out, regret_logits = chosen_fn(
                params,
                cfg_ch,
                None,
                chosen_desc_i8,
                u4=u4_kern,
                emit_regret_head=emit_regret_head,
                enc_sb=enc,
                orig_B=orig_b,
                **kw_f,
            )
        elif use_chosen_kernel and chosen_fn is not None:
            ran_chosen_kernel = True
            kw_f = (
                {"fix_qmse_jacobian": fix_qmse_jacobian}
                if _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
                else {}
            )
            if chosen_supports_v73 and chosen_feat is not None:
                kw_f["chosen_cand_feat_bf16"] = chosen_feat
            if chosen_supports_q_pub:
                kw_f["skip_q_pub_head"] = skip_q_pub_head
            action_logits, q4_out, regret_logits = chosen_fn(
                params,
                cfg_ch,
                get_enc_b39(),
                chosen_desc_i8,
                u4=u4_kern,
                emit_regret_head=emit_regret_head,
                **kw_f,
            )
        else:
            use_cand_direct_ch = False
            action_logits, q4_out, regret_logits = edit_scorer_chosen_forward(
                params,
                cfg,
                get_enc_b39(),
                chosen_desc_i8,
                chosen_cand_feat_bf16=chosen_feat,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                skip_q_pub_head=skip_q_pub_head,
            )
        if (
            cfg.is_priv_qcritic
            and (is_sb or ran_chosen_kernel)
            and u4_per_sample
            and (u4 is not None)
            and (q4_out is not None)
        ):
            action_logits = _reprice_q_rank4_from_logits(
                q4_out, u4, fix_qmse_jacobian=fix_qmse_jacobian
            )
        if use_cand_direct_ch and action_logits is not None and chosen_feat is not None:
            raw_ch = action_logits + _cand_direct_delta(
                params, chosen_desc_i8[:, 1].astype(jnp.int32), chosen_feat
            )
            cap_ch = float(cfg.logit_softcap)
            action_logits = cap_ch * jnp.tanh(raw_ch / cap_ch) if cap_ch > 0.0 else raw_ch
    elif (
        desc_u32 is not None
        or desc_bk is not None
        or (desc_i8 is not None and cand_game_id is not None)
    ):
        all_k_fn = ops.get("edit_scorer_all_k")
        all_k_supports_v73 = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "cand_feat_bf16"
        )
        all_k_supports_qb4 = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "return_q_opp_rank4"
        )
        all_k_supports_q_pub = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "skip_q_pub_head"
        )
        all_k_supports_u32 = (all_k_fn is not None) and _fn_accepts_kwarg(all_k_fn, "desc_u32")
        all_k_supports_skip_center = (all_k_fn is not None) and _fn_accepts_kwarg(
            all_k_fn, "skip_score_center"
        )
        feat_k = cf_bf if is_sb else cand_feat_bf16
        use_all_k_kernel = (
            (all_k_fn is not None)
            and ((not (has_v73_scorer or feat_k is not None)) or all_k_supports_v73)
            and ((not want_q_opp) or all_k_supports_qb4)
            and ((not want_actor_q_pub) or all_k_supports_q_pub)
        )
        use_cand_direct_vmem = (
            (not cfg.is_priv_qcritic)
            and ("scorer.w_cand_direct" in params)
            and (feat_k is not None)
        )
        cfg_all_k = dataclasses.replace(cfg, logit_softcap=0.0) if use_cand_direct_vmem else cfg
        used_all_k_vmem = False
        batch_size = orig_b if is_sb else int(enc.shape[0])
        ak_common = {
            "cand_offsets": cand_offsets,
            "legal_counts": legal_counts,
            "return_dense_bk": return_dense_bk,
            "u4": u4_kern,
            "emit_regret_head": emit_regret_head,
        }
        fb_common = {
            "desc_bk": desc_bk,
            "desc_u32": desc_u32,
            "cand_feat_bf16": feat_k,
            "cand_offsets": cand_offsets,
            "legal_counts": legal_counts,
            "return_dense_bk": return_dense_bk,
            "u4": u4,
            "emit_regret_head": emit_regret_head,
            "fix_qmse_jacobian": fix_qmse_jacobian,
            "skip_q_pub_head": skip_q_pub_head,
            "custom_gather_fn": ops.get("edit_scorer_gather"),
        }
        if use_all_k_kernel and all_k_fn is not None:
            accepts_desc_bk = _fn_accepts_kwarg(all_k_fn, "desc_bk")
            accepts_enc_sb = is_sb and _fn_accepts_kwarg(all_k_fn, "enc_sb")
            kw_f = (
                {"fix_qmse_jacobian": fix_qmse_jacobian}
                if _fn_accepts_kwarg(all_k_fn, "fix_qmse_jacobian")
                else {}
            )
            if all_k_supports_v73 and feat_k is not None:
                kw_f["cand_feat_bf16"] = feat_k
            if all_k_supports_q_pub:
                kw_f["skip_q_pub_head"] = skip_q_pub_head
            if use_cand_direct_vmem and all_k_supports_skip_center:
                kw_f["skip_score_center"] = True
            chosen_mid_sink: list[jax.Array | None] = []
            if emit_chosen_idx is not None and _fn_accepts_kwarg(all_k_fn, "emit_chosen_idx"):
                kw_f["emit_chosen_idx"] = emit_chosen_idx
                kw_f["chosen_mid_out"] = chosen_mid_sink
            if accepts_enc_sb or accepts_desc_bk or (all_k_supports_u32 and desc_u32 is not None):
                used_all_k_vmem = True
                if desc_u32 is not None and all_k_supports_u32:
                    kw_f["desc_u32"] = desc_u32
                    desc_bk_arg = desc_bk
                else:
                    desc_bk_arg = (
                        _unpack_desc_u32_to_bk(desc_u32) if desc_u32 is not None else desc_bk
                    )
                if accepts_enc_sb:
                    kw_f["desc_bk"] = desc_bk_arg
                    action_logits, q4_out, regret_logits, q_opp_rank4_logits = _invoke_all_k(
                        all_k_fn,
                        params,
                        cfg_all_k,
                        None,
                        desc_i8,
                        cand_game_id,
                        common=ak_common,
                        want_q_opp=want_q_opp,
                        kw_f={**kw_f, "enc_sb": enc, "orig_B": orig_b},
                    )
                else:
                    if accepts_desc_bk:
                        kw_f["desc_bk"] = desc_bk_arg
                    action_logits, q4_out, regret_logits, q_opp_rank4_logits = _invoke_all_k(
                        all_k_fn,
                        params,
                        cfg_all_k,
                        get_enc_b39(),
                        desc_i8,
                        cand_game_id,
                        common=ak_common,
                        want_q_opp=want_q_opp,
                        kw_f=kw_f,
                    )
            elif (not is_sb) and desc_i8 is not None and cand_game_id is not None:
                used_all_k_vmem = True
                action_logits, q4_out, regret_logits, q_opp_rank4_logits = _invoke_all_k(
                    all_k_fn,
                    params,
                    cfg_all_k,
                    get_enc_b39(),
                    desc_i8,
                    cand_game_id,
                    common=ak_common,
                    want_q_opp=want_q_opp,
                    kw_f=kw_f,
                )
            else:
                action_logits, q4_out, regret_logits, q_opp_rank4_logits = _fallback_edit_scorer(
                    params,
                    cfg,
                    get_enc_b39(),
                    desc_i8,
                    cand_game_id,
                    common=fb_common,
                    want_q_opp=want_q_opp,
                )
            if chosen_mid_sink:
                chosen_mid_act = chosen_mid_sink[0]
        else:
            action_logits, q4_out, regret_logits, q_opp_rank4_logits = _fallback_edit_scorer(
                params,
                cfg,
                get_enc_b39(),
                desc_i8,
                cand_game_id,
                common=fb_common,
                want_q_opp=want_q_opp,
            )
        if (
            cfg.is_priv_qcritic
            and used_all_k_vmem
            and u4_per_sample
            and (u4 is not None)
            and (q4_out is not None)
        ):
            action_logits = _reprice_q_rank4_from_logits(
                q4_out,
                u4,
                fix_qmse_jacobian=fix_qmse_jacobian,
                cand_game_id=cand_game_id,
                legal_counts=legal_counts,
                batch_size=batch_size,
            )
        if used_all_k_vmem and use_cand_direct_vmem and (action_logits is not None):
            assert feat_k is not None
            action_logits = _apply_cand_direct_post_vmem(
                params,
                cfg,
                action_logits,
                desc_bk=desc_bk,
                desc_u32=desc_u32,
                desc_i8=desc_i8,
                cand_game_id=cand_game_id,
                cand_offsets=cand_offsets,
                legal_counts=legal_counts,
                cand_feat_bf16=feat_k,
                batch_size=batch_size,
            )
    return action_logits, q4_out, regret_logits, q_opp_rank4_logits, chosen_mid_act


def privq_tql_attn_entropy_probe(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,  # [B_sub, 39, 128] bf16 or u16
    tokens_priv_extra_bf16: jax.Array | None = None,  # [B_sub, 39, 16] bf16 or u16
    events_u32: jax.Array | None = None,  # [B_sub, T] u32 (T=72 or 96)
    event_lens: jax.Array | None = None,  # [B_sub] i32
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_ext_bf16: jax.Array | None = None,  # [B_sub, 39, 16] bf16 or u16
) -> tuple[jax.Array, jax.Array]:
    """Differentiable normalized attention entropy H_l / ln(39) per layer [D] and min-head [D].

    Pure-JAX TQL probe (arXiv:2602.01439v1) evaluated on a small subsample batch (`B_sub = 64`)
    without touching Pallas VMEM kernels, preserving full differentiability to `L0..L{D-1}`
    attention parameters (`w_qgkv`, `gamma_q`, `gamma_k`, `b_graph`).
    """
    if tokens_packed is not None:
        tok_tile_u32, tok_meta_bf16 = tokens_packed
        tok_meta_in = (
            sanitize_tok_pub_s3_packed(tok_meta_bf16) if cfg.enable_s3_equiv else tok_meta_bf16
        )
        tokens_bf16 = unpack_tok_pub_packed_jax(
            tok_tile_u32,
            tok_meta_in,
            s3_zero_suited_green=bool(cfg.enable_s3_equiv),
        )
    else:
        assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
        if tokens_bf16.dtype == jnp.uint16:
            tokens_bf16 = lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
        if cfg.enable_s3_equiv:
            tokens_bf16 = sanitize_tok_pub_s3(tokens_bf16)
    if tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16:
        tokens_priv_extra_bf16 = lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
    if tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16:
        tokens_ext_bf16 = lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
    B, S, _ = tokens_bf16.shape
    assert S == SEQ_LEN
    W = cfg.width
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    edge_idx = jnp.asarray(
        _EDGE_TYPE_39X39_DIRECTED if cfg.directed_graph_bias else _EDGE_TYPE_39X39,
        dtype=jnp.int32,
    )
    inv_sqrt_dh = 1.0 / math.sqrt(float(cfg.head_dim))
    inv_ln_seq = jnp.float32(1.0 / math.log(float(SEQ_LEN)))

    eg_proj = None
    if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
        eg_proj = event_gru_forward(
            params,
            events_u32,
            event_lens,
            retro_event_pool=cfg.retro_event_pool,
            retro_event_residual=cfg.retro_event_residual,
        )

    res_0 = _compute_stem_r0(
        params,
        cfg,
        tokens_bf16,
        eg_proj,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
    )

    eff_d = cfg.eff_depth
    res_hist: list[jax.Array] = [res_0]
    mean_ents: list[jax.Array] = []
    min_head_ents: list[jax.Array] = []
    max_ar_src = cfg.attnres_max_sources
    pin_ar_pre = cfg.pin_prelude_attnres

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        if cfg.enable_attn_res:
            src_slots = attnres_source_slots(
                sub_a, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_a = cfg.attnres_q_key_for_exec(sub_a, params)
            attn_in = _block_attnres([res_hist[s] for s in src_slots], params[q_key_a], eps)
        else:
            attn_in = res_hist[sub_a]

        loop_key = cfg.loop_emb_key_for_exec(exec_l, params)
        if loop_key is not None:
            attn_in = _bf16(_f32(attn_in) + _f32(_bf16(params[loop_key])[None, None, :]))

        k_gpa = cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")
        k_gq = cfg.norm_key_for_exec(exec_l, "gamma_q")
        k_gk = cfg.norm_key_for_exec(exec_l, "gamma_k")
        k_gpf = cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")

        ln_attn = _rmsnorm_bf16(attn_in, params[k_gpa], eps)
        qgkv = _gemm_bf16(ln_attn, params[f"layers.{pl}.w_qgkv"])  # [B, 39, 4W] bf16
        q_raw = qgkv[:, :, 0:W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        k_raw = qgkv[:, :, 2 * W : 3 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)

        gq = params[k_gq].reshape(H, HEAD_DIM)
        gk = params[k_gk].reshape(H, HEAD_DIM)
        q_n = _rmsnorm_bf16(q_raw, gq, eps)
        k_n = _rmsnorm_bf16(k_raw, gk, eps)

        scores = inv_sqrt_dh * jnp.einsum(
            "brhd,bchd->bhrc", q_n, k_n, preferred_element_type=jnp.float32
        )
        if cfg.enable_graph_bias:
            b_full = _f32(_bf16(params[f"layers.{pl}.b_graph"]))[:, edge_idx]
            scores = scores + b_full[None, :, :, :]

        log_p = jax.nn.log_softmax(scores, axis=-1)  # [B, H, 39, 39] f32
        probs_f32 = jnp.exp(log_p)  # [B, H, 39, 39] f32
        ent_bhq = -jnp.sum(probs_f32 * log_p, axis=-1)  # [B, H, 39] f32
        h_bh = jnp.mean(ent_bhq, axis=-1) * inv_ln_seq  # [B, H] f32
        mean_ents.append(jnp.mean(h_bh))
        min_head_ents.append(jnp.min(jnp.mean(h_bh, axis=0)))

        if exec_l == eff_d - 1:
            break

        g_gate = qgkv[:, :, W : 2 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        v_val = qgkv[:, :, 3 * W : 4 * W].reshape(B, SEQ_LEN, H, HEAD_DIM)
        o_raw = jnp.einsum(
            "bhrc,bchd->brhd", _bf16(probs_f32), v_val, preferred_element_type=jnp.float32
        )
        attn_gated = _bf16(o_raw * jax.nn.sigmoid(_f32(g_gate))).reshape(B, SEQ_LEN, W)
        delta_attn = _gemm_bf16(attn_gated, params[f"layers.{pl}.w_o"])

        if cfg.enable_attn_res and (sub_a % 4 == 0):
            res_next_a = delta_attn
        else:
            res_next_a = _bf16(_f32(res_hist[sub_a]) + _f32(delta_attn))
        res_hist.append(res_next_a)

        if cfg.enable_attn_res:
            src_slots_f = attnres_source_slots(
                sub_f, eff_d, max_sources=max_ar_src, pin_prelude=pin_ar_pre
            )
            q_key_f = cfg.attnres_q_key_for_exec(sub_f, params)
            ffn_in = _block_attnres([res_hist[s] for s in src_slots_f], params[q_key_f], eps)
        else:
            ffn_in = res_hist[sub_f]

        ln_ffn = _rmsnorm_bf16(ffn_in, params[k_gpf], eps)
        ffn_gu = _gemm_bf16(ln_ffn, params[f"layers.{pl}.w_gate_up"])
        ffn_act = _bf16(jax.nn.silu(_f32(ffn_gu[:, :, 0:F])) * _f32(ffn_gu[:, :, F : 2 * F]))
        delta_ffn = _gemm_bf16(ffn_act, params[f"layers.{pl}.w_down"])

        res_next_f = _bf16(_f32(res_hist[sub_f]) + _f32(delta_ffn))
        res_hist.append(res_next_f)

    return jnp.stack(mean_ents, axis=0), jnp.stack(min_head_ents, axis=0)
