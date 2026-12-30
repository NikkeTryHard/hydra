from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import SEQ_LEN, V72ModelConfig, supports_vertical_vmem_backbone
from ..kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
from ..s3_symmetry import sanitize_tok_pub_s3, sanitize_tok_pub_s3_packed
from .backbone import backbone_forward
from .belief_cd1 import belief_heads_forward
from .event_gru import _select_event_gru_fused_40_op
from .forward_privq import _tiled_outputs
from .scorer_dispatch import _dispatch_edit_scorer
from .stem import (
    ModelOutputs,
    ParamsDict,
    _compute_stem_r0,
    _fn_accepts_kwarg,
)
from .value_critic import value_head_forward


def forward_model(
    params: ParamsDict,
    cfg: V72ModelConfig,
    tokens_bf16: jax.Array | None = None,
    *,
    tokens_packed: tuple[jax.Array, jax.Array] | None = None,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    events_u32: jax.Array | None = None,
    event_lens: jax.Array | None = None,
    desc_i8: jax.Array | None = None,
    cand_game_id: jax.Array | None = None,
    desc_bk: jax.Array | None = None,
    desc_u32: jax.Array | None = None,
    cand_feat_bf16: jax.Array | None = None,
    cand_offsets: jax.Array | None = None,
    legal_counts: jax.Array | None = None,
    return_dense_bk: bool = False,
    chosen_desc_i8: jax.Array | None = None,
    chosen_cand_feat_bf16: jax.Array | None = None,
    cd1_row_sums: jax.Array | None = None,
    cd1_col_sums: jax.Array | None = None,
    u4: jax.Array | None = None,
    skip_value_head: bool = False,
    skip_belief_heads: bool = False,
    skip_q_pub_head: bool = False,
    emit_regret_head: bool = False,
    fix_qmse_jacobian: bool = False,
    gru_fp32_matmul: bool = False,
    kernel_ops: dict[str, Any] | None = None,
    tap_stage: int | None = None,
    return_loop_tap: bool = False,
    stop_grad_tap_tail: bool = True,
    cand_readout_idx: jax.Array | None = None,
    skip_encoded_output: bool = False,
    emit_chosen_idx: jax.Array | None = None,
) -> ModelOutputs:
    """Full Hydra3 v7.2/v7.3 forward pass (Actor or PrivQCritic)."""
    ops = kernel_ops or {}
    rollout_mega = ops.get("rollout_mega_6l")
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    stem_pack_3g = ops.get("stem_pack_3g")
    stem_pack_3g_packed = ops.get("stem_pack_3g_packed")
    event_gru_stem_packed = ops.get("event_gru_stem_packed")
    eff_tap_stage: int | None = (
        int(tap_stage)
        if tap_stage is not None
        else (cfg.loop_boundary_stage(0) if return_loop_tap else None)
    )
    needs_v73_stem = (tokens_ext_bf16 is not None) and ("stem.w_ext" in params)
    has_v73_scorer = (
        ("scorer.w_hero_seat" in params)
        or ("scorer.chi_geom_emb" in params)
        or ("scorer.w_cand_feat" in params)
    )
    use_boardmix = bool(cfg.enable_boardmix and ("stem.bm_in" in params))
    use_stem_pack_3g_packed = (
        (tokens_packed is not None)
        and (not use_boardmix)
        and (stem_pack_3g_packed is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g_packed, "tokens_ext_bf16"))
    )
    use_stem_pack_3g = (
        (not use_boardmix)
        and (stem_pack_3g is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"))
    )
    use_rollout_sb = rollout_mega is not None and hasattr(rollout_mega, "run_prestacked_sb")
    use_vert_sb = (
        (not use_rollout_sb)
        and backbone_vert is not None
        and hasattr(backbone_vert, "prestacked_sb")
    )
    tiled_tap_ok = (eff_tap_stage is None) or (
        (use_rollout_sb and _fn_accepts_kwarg(rollout_mega.run_prestacked_sb, "tap_stages"))
        or (use_vert_sb and _fn_accepts_kwarg(backbone_vert.prestacked_sb, "tap_stage"))
    )
    can_tiled_sb = (
        bool(ops.get("use_tiled_enc_sb"))
        and (use_stem_pack_3g_packed or use_stem_pack_3g or use_boardmix)
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
        and (use_rollout_sb or use_vert_sb)
        and tiled_tap_ok
    )

    if can_tiled_sb:
        tok_pub: jax.Array | None = None
        tok_tile_packed: jax.Array | None = None
        tok_meta_packed: jax.Array | None = None
        if use_stem_pack_3g_packed:
            assert tokens_packed is not None
            tok_tile_packed, tok_meta_raw = tokens_packed
            tok_meta_packed = (
                sanitize_tok_pub_s3_packed(tok_meta_raw) if cfg.enable_s3_equiv else tok_meta_raw
            )
        elif tokens_packed is not None:
            tok_tile_u32, tok_meta_raw = tokens_packed
            tok_meta_in = (
                sanitize_tok_pub_s3_packed(tok_meta_raw) if cfg.enable_s3_equiv else tok_meta_raw
            )
            tok_pub = unpack_tok_pub_packed_jax(
                tok_tile_u32,
                tok_meta_in,
                s3_zero_suited_green=bool(cfg.enable_s3_equiv),
            )
        else:
            assert tokens_bf16 is not None, "Either tokens_bf16 or tokens_packed must be provided"
            tok_pub = (
                lax.bitcast_convert_type(tokens_bf16, jnp.bfloat16)
                if tokens_bf16.dtype == jnp.uint16
                else tokens_bf16
            )
            if cfg.enable_s3_equiv:
                tok_pub = sanitize_tok_pub_s3(tok_pub)
        tok_priv = (
            lax.bitcast_convert_type(tokens_priv_extra_bf16, jnp.bfloat16)
            if (tokens_priv_extra_bf16 is not None and tokens_priv_extra_bf16.dtype == jnp.uint16)
            else tokens_priv_extra_bf16
        )
        tok_ext = (
            lax.bitcast_convert_type(tokens_ext_bf16, jnp.bfloat16)
            if (tokens_ext_bf16 is not None and tokens_ext_bf16.dtype == jnp.uint16)
            else tokens_ext_bf16
        )
        cf_bf = (
            lax.bitcast_convert_type(cand_feat_bf16, jnp.bfloat16)
            if (cand_feat_bf16 is not None and cand_feat_bf16.dtype == jnp.uint16)
            else cand_feat_bf16
        )
        ch_cf_bf = (
            lax.bitcast_convert_type(chosen_cand_feat_bf16, jnp.bfloat16)
            if (chosen_cand_feat_bf16 is not None and chosen_cand_feat_bf16.dtype == jnp.uint16)
            else chosen_cand_feat_bf16
        )

        # 1+2. Optional Wave-148D Option 2C single-kernel Event-GRU + Bit-Packed Stem fusion
        #      (0 GB eg_40 HBM round-trip; auto-enabled at B==512 where sort_lens is a no-op,
        #       or at all B%512==0 when HYDRA3_FUSE_GRU_STEM=1).
        use_interpret = bool(ops.get("_interpret", False))
        fuse_eg_env = os.environ.get("HYDRA3_FUSE_GRU_STEM", "auto").strip().lower()
        use_fused_eg_stem = False
        if (
            use_stem_pack_3g_packed
            and (event_gru_stem_packed is not None)
            and cfg.enable_event_gru
            and (events_u32 is not None)
            and (event_lens is not None)
            and (tok_tile_packed is not None)
            and (tok_meta_packed is not None)
            and (fuse_eg_env not in ("0", "false", "no", "off"))
        ):
            b_pk = int(tok_tile_packed.shape[0])
            want_fuse_b = (fuse_eg_env in ("1", "true", "yes", "on")) or (
                fuse_eg_env == "auto" and b_pk == 512
            )
            if want_fuse_b:
                from ..kernels.event_gru_stem_packed_vmem import supports_event_gru_stem_packed

                k_priv_in = int(tok_priv.shape[-1]) if tok_priv is not None else 0
                has_ext_in = (tok_ext is not None) and ("stem.w_ext" in params)
                use_fused_eg_stem = supports_event_gru_stem_packed(
                    B=b_pk,
                    W=int(cfg.width),
                    t_total=int(events_u32.shape[1]),
                    k_pub=int(params["stem.w"].shape[1]) - k_priv_in,
                    has_priv=(tok_priv is not None),
                    k_priv=k_priv_in,
                    has_ext=has_ext_in,
                    k_ext=int(tok_ext.shape[-1]) if has_ext_in and tok_ext is not None else 0,
                    retro_residual=bool(cfg.retro_event_residual),
                    fp32_matmul=bool(gru_fp32_matmul),
                )

        if use_fused_eg_stem:
            assert (
                event_gru_stem_packed is not None
                and events_u32 is not None
                and event_lens is not None
                and tok_tile_packed is not None
                and tok_meta_packed is not None
            )
            want_res = bool(cfg.retro_event_residual)
            want_retro = bool(cfg.retro_event_pool) and (not want_res)
            eg_stem_kw: dict[str, Any] = {
                "tokens_priv_extra_bf16": tok_priv,
                "tokens_ext_bf16": tok_ext,
                "s3_zero_suited_green": bool(cfg.enable_s3_equiv),
                "fp32_matmul": bool(gru_fp32_matmul),
                "retro_event_pool": want_retro,
                "retro_residual": want_res,
            }
            if _fn_accepts_kwarg(event_gru_stem_packed, "interpret") and (
                "interpret" not in getattr(event_gru_stem_packed, "keywords", {})
            ):
                eg_stem_kw["interpret"] = use_interpret
            r0_sb, n_sb, orig_B = event_gru_stem_packed(
                params,
                cfg,
                events_u32,
                event_lens,
                tok_tile_packed,
                tok_meta_packed,
                **eg_stem_kw,
            )
        else:
            # 1. Event-GRU directly in [B_pad, 40, W] (ZERO 40->39 slice in Fwd, ZERO 39->40 pad in Bwd!)
            eg_40 = None
            if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
                want_res = bool(cfg.retro_event_residual)
                want_retro = bool(cfg.retro_event_pool) and (not want_res)
                eg_args: tuple[Any, ...] = (
                    events_u32,
                    event_lens,
                    params["event_gru.emb_table"],
                    params["event_gru.dw1_w"],
                    params["event_gru.dw1_b"],
                    params["event_gru.dw2_w"],
                    params["event_gru.dw2_b"],
                    params["event_gru.gru_wx"],
                    params["event_gru.gru_wh"],
                    params["event_gru.gru_bx"],
                    params["event_gru.gru_bh"],
                    params["event_gru.w_out_proj"],
                )
                if want_res:
                    eg_args = (
                        *eg_args,
                        params["event_gru.retro_alpha"],
                        params["event_gru.w_censor"],
                    )
                eg_op_40 = (
                    None
                    if gru_fp32_matmul
                    else _select_event_gru_fused_40_op(
                        ops, want_retro=want_retro, want_retro_residual=want_res
                    )
                )
                if eg_op_40 is not None:
                    eg_40 = eg_op_40(*eg_args)
                else:
                    from ..kernels.event_gru_vmem import event_gru_fused_vmem

                    eg_40 = event_gru_fused_vmem(
                        params,
                        events_u32,
                        event_lens,
                        fp32_matmul=gru_fp32_matmul,
                        interpret=bool(ops.get("_interpret", False)),
                        return_padded_40=True,
                        retro_event_pool=want_retro,
                        retro_residual=want_res,
                    )

            # 2. Fused Stem + 3-Game Pack -> r0_sb [n_sb, 128, W]
            #    When BoardMix is enabled, bypass stem_pack_3g and use XLA stem + pack_games_3.
            if use_stem_pack_3g_packed:
                assert (
                    stem_pack_3g_packed is not None
                    and tok_tile_packed is not None
                    and tok_meta_packed is not None
                )
                stem_kw: dict[str, Any] = {
                    "tokens_priv_extra_bf16": tok_priv,
                    "s3_zero_suited_green": bool(cfg.enable_s3_equiv),
                }
                if tok_ext is not None and _fn_accepts_kwarg(
                    stem_pack_3g_packed, "tokens_ext_bf16"
                ):
                    stem_kw["tokens_ext_bf16"] = tok_ext
                if _fn_accepts_kwarg(stem_pack_3g_packed, "interpret") and (
                    "interpret" not in getattr(stem_pack_3g_packed, "keywords", {})
                ):
                    stem_kw["interpret"] = use_interpret
                r0_sb, n_sb, orig_B = stem_pack_3g_packed(
                    params,
                    cfg,
                    tok_tile_packed,
                    tok_meta_packed,
                    eg_40,
                    **stem_kw,
                )
            elif use_stem_pack_3g:
                assert stem_pack_3g is not None and tok_pub is not None
                stem_kw = {"tokens_priv_extra_bf16": tok_priv}
                if tok_ext is not None and _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"):
                    stem_kw["tokens_ext_bf16"] = tok_ext
                if _fn_accepts_kwarg(stem_pack_3g, "interpret") and (
                    "interpret" not in getattr(stem_pack_3g, "keywords", {})
                ):
                    stem_kw["interpret"] = use_interpret
                r0_sb, n_sb, orig_B = stem_pack_3g(
                    params,
                    cfg,
                    tok_pub,
                    eg_40,
                    **stem_kw,
                )
            else:
                assert tok_pub is not None
                orig_B = tok_pub.shape[0]
                eg_39 = eg_40[:orig_B, :SEQ_LEN, :] if eg_40 is not None else None
                res_0 = _compute_stem_r0(
                    params,
                    cfg,
                    tok_pub,
                    eg_39,
                    tokens_priv_extra_bf16=tok_priv,
                    tokens_ext_bf16=tok_ext,
                )
                align_sb = 8 if orig_B >= 24 else (4 if orig_B >= 12 else 2)
                pack_fn = ops.get("pack_games_3")
                if pack_fn is None:
                    from ..kernels.attn_s39_packed import pack_games_3_3d

                    pack_fn = pack_games_3_3d
                r0_sb, n_sb, orig_B = pack_fn(res_0, align_sb)

        # 3. Backbone staying natively in [n_sb, 128, W] (ZERO pack/unpack!)
        use_fused_rollout_vh = (
            os.environ.get("HYDRA3_FUSE_ROLLOUT_VH", "0") == "1"
            and bool(skip_encoded_output)
            and (not cfg.enable_attn_res)
            and cfg.depth in (4, 6)
            and cfg.rec_loops == 1
            and rollout_mega is not None
            and hasattr(rollout_mega, "run_prestacked_sb_with_value_head")
            and (not skip_value_head)
            and skip_belief_heads
            and (not cfg.uses_critic_perm24)
            and (not cfg.uses_critic_assign4x4)
            and (desc_bk is None)
            and (desc_u32 is None)
            and (desc_i8 is None)
            and (chosen_desc_i8 is None)
            and (eff_tap_stage is None)
            and ("critic.pma_seeds" in params)
            and ("critic.w_rank4" in params)
            and ("critic.w_hlgauss" in params)
        )
        if use_fused_rollout_vh:
            assert rollout_mega is not None
            sw_r = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
            if sw_r is None:
                sw_r = rollout_mega.pack_weights(params, cfg)
            vh_w = params.get("_stacked_vh_w") if isinstance(params, dict) else None
            if vh_w is None:
                vh_w = rollout_mega.pack_value_head_weights(params, cfg)
            rank4_vh, hlgauss_vh = rollout_mega.run_prestacked_sb_with_value_head(
                sw_r, vh_w, cfg, r0_sb, orig_B
            )
            return ModelOutputs(
                encoded=jnp.empty((0,), dtype=jnp.bfloat16),
                action_logits=None,
                q_rank4_logits=None,
                regret_logits=None,
                rank4_logits=rank4_vh,
                hlgauss_logits=hlgauss_vh,
                b1_logits=None,
                b1_probs=None,
                b2_wait_logits=None,
                b2_danger_logits=None,
                q_opp_rank4_logits=None,
                actor_q_pub_rank4_logits=None,
                loop_tap=None,
                perm24_logits=None,
                assign4x4_logits=None,
            )

        tap_sb: jax.Array | None = None
        if rollout_mega is not None and hasattr(rollout_mega, "run_prestacked_sb"):
            sw_r = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
            if sw_r is None:
                sw_r = rollout_mega.pack_weights(params, cfg)
            if eff_tap_stage is not None:
                enc_sb, tap_tuple = rollout_mega.run_prestacked_sb(
                    sw_r, cfg, r0_sb, tap_stages=(eff_tap_stage,)
                )
                tap_sb = tap_tuple[0]
            else:
                enc_sb = rollout_mega.run_prestacked_sb(sw_r, cfg, r0_sb)
        else:
            assert backbone_vert is not None and hasattr(backbone_vert, "prestacked_sb")
            sw_b = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
            if sw_b is None:
                if _fn_accepts_kwarg(backbone_vert.stack_weights, "cfg"):
                    sw_b = backbone_vert.stack_weights(params, cfg=cfg)
                else:
                    sw_b = backbone_vert.stack_weights(params)
            if eff_tap_stage is not None:
                bvt_sb_kw: dict[str, Any] = {"tap_stage": eff_tap_stage}
                if _fn_accepts_kwarg(backbone_vert.prestacked_sb, "stop_grad_tap_tail"):
                    bvt_sb_kw["stop_grad_tap_tail"] = bool(stop_grad_tap_tail)
                enc_sb, tap_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb, **bvt_sb_kw)
            else:
                enc_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb)

        enc_b39_cache: jax.Array | None = None

        def _get_enc_b39() -> jax.Array:
            nonlocal enc_b39_cache
            if enc_b39_cache is None:
                unpack_fn = ops.get("unpack_games_3")
                if unpack_fn is not None:
                    enc_b39_cache = unpack_fn(enc_sb, n_sb, orig_B)
                else:
                    enc_b39_cache = enc_sb[:, : 3 * SEQ_LEN, :].reshape(
                        n_sb * 3, SEQ_LEN, enc_sb.shape[-1]
                    )[:orig_B]
            return enc_b39_cache

        # 4. Zero-copy enc_sb EditScorer (ZERO [B, 39, W] materialization!)
        action_logits, q4_disp, regret_logits, q_opp_rank4_logits, chosen_mid_act = (
            _dispatch_edit_scorer(
                params,
                cfg,
                enc_sb,
                is_sb=True,
                orig_b=orig_B,
                get_enc_b39=_get_enc_b39,
                ops=ops,
                has_v73_scorer=has_v73_scorer,
                cf_bf=cf_bf,
                ch_cf_bf=ch_cf_bf,
                cand_feat_bf16=cand_feat_bf16,
                chosen_desc_i8=chosen_desc_i8,
                chosen_cand_feat_bf16=chosen_cand_feat_bf16,
                desc_i8=desc_i8,
                cand_game_id=cand_game_id,
                desc_bk=desc_bk,
                desc_u32=desc_u32,
                cand_offsets=cand_offsets,
                legal_counts=legal_counts,
                return_dense_bk=return_dense_bk,
                cand_readout_idx=cand_readout_idx,
                u4=u4,
                emit_regret_head=emit_regret_head,
                fix_qmse_jacobian=fix_qmse_jacobian,
                skip_q_pub_head=skip_q_pub_head,
                emit_chosen_idx=emit_chosen_idx,
            )
        )
        q_rank4_logits = q4_disp if cfg.is_priv_qcritic else None
        actor_q_pub_rank4_logits = None if cfg.is_priv_qcritic else q4_disp

        return _tiled_outputs(
            params,
            cfg,
            enc_sb=enc_sb,
            orig_B=orig_B,
            ops=ops,
            use_interpret=use_interpret,
            skip_value_head=skip_value_head,
            skip_belief_heads=skip_belief_heads,
            cd1_row_sums=cd1_row_sums,
            cd1_col_sums=cd1_col_sums,
            action_logits=action_logits,
            q_rank4_logits=q_rank4_logits,
            actor_q_pub_rank4_logits=actor_q_pub_rank4_logits,
            regret_logits=regret_logits,
            q_opp_rank4_logits=q_opp_rank4_logits,
            tap_sb=tap_sb,
            n_sb=n_sb,
            enc_b39_cache=enc_b39_cache,
            chosen_mid_act=chosen_mid_act,
        )

    loop_tap_ref: jax.Array | None = None
    if eff_tap_stage is not None:
        encoded, loop_tap_ref = backbone_forward(
            params,
            cfg,
            tokens_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_packed=tokens_packed,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            gru_fp32_matmul=gru_fp32_matmul,
            kernel_ops=kernel_ops,
            tap_stage=eff_tap_stage,
            stop_grad_tap_tail=stop_grad_tap_tail,
        )
    else:
        encoded = backbone_forward(
            params,
            cfg,
            tokens_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_packed=tokens_packed,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            gru_fp32_matmul=gru_fp32_matmul,
            kernel_ops=kernel_ops,
        )

    action_logits, q4_disp, regret_logits, q_opp_rank4_logits, chosen_mid_act = (
        _dispatch_edit_scorer(
            params,
            cfg,
            encoded,
            is_sb=False,
            orig_b=int(encoded.shape[0]),
            get_enc_b39=lambda: encoded,
            ops=ops,
            has_v73_scorer=has_v73_scorer,
            cf_bf=None,
            ch_cf_bf=None,
            cand_feat_bf16=cand_feat_bf16,
            chosen_desc_i8=chosen_desc_i8,
            chosen_cand_feat_bf16=chosen_cand_feat_bf16,
            desc_i8=desc_i8,
            cand_game_id=cand_game_id,
            desc_bk=desc_bk,
            desc_u32=desc_u32,
            cand_offsets=cand_offsets,
            legal_counts=legal_counts,
            return_dense_bk=return_dense_bk,
            cand_readout_idx=cand_readout_idx,
            u4=u4,
            emit_regret_head=emit_regret_head,
            fix_qmse_jacobian=fix_qmse_jacobian,
            skip_q_pub_head=skip_q_pub_head,
            emit_chosen_idx=emit_chosen_idx,
        )
    )
    q_rank4_logits = q4_disp if cfg.is_priv_qcritic else None
    actor_q_pub_rank4_logits = None if cfg.is_priv_qcritic else q4_disp

    rank4_logits = None
    hlgauss_logits = None
    perm24_logits = None
    assign4x4_logits = None
    if not skip_value_head:
        rank4_logits, hlgauss_logits, perm24_logits, assign4x4_logits = value_head_forward(
            params, cfg, encoded, return_perm24=True, return_assign4x4=True
        )

    b1_logits = None
    b1_probs = None
    b2_wait_logits = None
    b2_danger_logits = None
    if (not cfg.is_priv_qcritic) and (not skip_belief_heads):
        b1_logits, b1_probs, b2_wait_logits, b2_danger_logits = belief_heads_forward(
            params,
            encoded,
            cd1_row_sums=cd1_row_sums,
            cd1_col_sums=cd1_col_sums,
        )

    return ModelOutputs(
        encoded=encoded,
        action_logits=action_logits,
        q_rank4_logits=q_rank4_logits,
        regret_logits=regret_logits,
        rank4_logits=rank4_logits,
        hlgauss_logits=hlgauss_logits,
        b1_logits=b1_logits,
        b1_probs=b1_probs,
        b2_wait_logits=b2_wait_logits,
        b2_danger_logits=b2_danger_logits,
        q_opp_rank4_logits=q_opp_rank4_logits,
        actor_q_pub_rank4_logits=actor_q_pub_rank4_logits,
        loop_tap=loop_tap_ref,
        perm24_logits=perm24_logits,
        assign4x4_logits=assign4x4_logits,
        chosen_mid_act=chosen_mid_act,
    )
