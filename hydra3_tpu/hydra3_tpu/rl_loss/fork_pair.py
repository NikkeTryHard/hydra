"""Bit-exact Hydra3 v7.2 RL losses, Semi-MDP GAE/Q-Boosting, and static-shape segment ops.

Matches all_actions_qpriv.cu, v72_rl_ops.cu, v72_model_bwd.cu, v72_heads.cu,
and v8_simbav2_hlgauss.cu.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    V72ModelConfig,
    V72RlConfig,
    supports_vertical_vmem_backbone,
)
from ..model import (
    ParamsDict,
    _fn_accepts_kwarg,
    backbone_forward,
    edit_scorer_chosen_forward,
    softmax_rank4_st,
)
from ..s3_symmetry import sanitize_tok_pub_s3
from .ppo_aux import _huber_loss


def privq_fork_pair_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array,  # [P, 39, 128] bf16 OR [P, 39, 112/128] when tokens_priv_extra_bf16 is given
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [P, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [P, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [P, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [P] i32
    desc_ch_i8: jax.Array,  # [P, 16] i8 (action 0)
    desc_alt_i8: jax.Array,  # [P, 16] i8 (action 1)
    cand_feat_ch_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    cand_feat_alt_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    dg_target: jax.Array,  # [P] f32 (G_alt - G_ch from paired CRN continuation)
    valid_pair: jax.Array,  # [P] bool (lc >= 2 & alt != ch)
    unif_mask: jax.Array,  # [P] bool (unbiased calibration subset)
    u4: jax.Array,  # [4] f32
    use_tiled_enc_sb: bool = False,
    target_dp: jax.Array | None = None,  # optional [P, 4] f32 (Bet #1 4D p_alt - p_ch)
    pair_weights: jax.Array | None = None,  # optional [P] f32 (Bet #2 IPW weights)
    desc_alt2: jax.Array | None = None,  # optional [P, 16] i8 (Triangle K=3 action 2)
    cand_feat_alt2_bf16: jax.Array | None = None,  # optional [P, 16] bf16/u16 (v7.3)
    target_dp_02: jax.Array | None = None,  # optional [P, 4] f32 (p_alt2 - p_ch)
    target_dp_12: jax.Array | None = None,  # optional [P, 4] f32 (p_alt2 - p_alt)
    dg_target_02: jax.Array | None = None,  # optional [P] f32 (G_alt2 - G_ch)
    dg_target_12: jax.Array | None = None,  # optional [P] f32 (G_alt2 - G_alt)
    valid_alt2: jax.Array | None = None,  # optional [P] f32/bool (lc >= 3 & distinct alt2)
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-B + E + Wave-9 Bet #1 4D Δp / Triangle K=3 / Bet #2 IPW CRN fork differential loss."""
    ops = kernel_ops or {}
    backbone_vert = ops.get("backbone_vert_train") or ops.get("backbone_vert_fn")
    stem_pack_3g = ops.get("stem_pack_3g")
    raw_chosen_fn: Any = ops.get("edit_scorer_chosen") or edit_scorer_chosen_forward
    needs_v73_stem = (tokens_ext_bf16 is not None) and ("stem.w_ext" in privq_params)
    has_v73_scorer = (
        ("scorer.w_hero_seat" in privq_params)
        or ("scorer.chi_geom_emb" in privq_params)
        or ("scorer.w_cand_feat" in privq_params)
        or (cand_feat_ch_bf16 is not None)
        or (cand_feat_alt_bf16 is not None)
    )
    chosen_supports_v73 = _fn_accepts_kwarg(raw_chosen_fn, "chosen_cand_feat_bf16")
    chosen_fn: Any = (
        raw_chosen_fn
        if ((not has_v73_scorer) or chosen_supports_v73)
        else edit_scorer_chosen_forward
    )
    use_boardmix_fk = bool(cfg.enable_boardmix and ("stem.bm_in" in privq_params))
    can_tiled_sb = (
        bool(use_tiled_enc_sb)
        and (not use_boardmix_fk)
        and (stem_pack_3g is not None)
        and ((not needs_v73_stem) or _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"))
        and (backbone_vert is not None)
        and hasattr(backbone_vert, "prestacked_sb")
        and _fn_accepts_kwarg(chosen_fn, "enc_sb")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    accepts_fix_jac = _fn_accepts_kwarg(chosen_fn, "fix_qmse_jacobian")
    accepts_ch_cf = _fn_accepts_kwarg(chosen_fn, "chosen_cand_feat_bf16")

    if can_tiled_sb:
        use_interpret = bool(ops.get("_interpret", False))
        tok_pub = (
            lax.bitcast_convert_type(tokens_priv_bf16, jnp.bfloat16)
            if tokens_priv_bf16.dtype == jnp.uint16
            else tokens_priv_bf16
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
        eg_40 = None
        if cfg.enable_event_gru and events_u32 is not None and event_lens is not None:
            want_res = bool(cfg.retro_event_residual)
            want_retro = bool(cfg.retro_event_pool) and (not want_res)
            eg_args: tuple[Any, ...] = (
                events_u32,
                event_lens,
                privq_params["event_gru.emb_table"],
                privq_params["event_gru.dw1_w"],
                privq_params["event_gru.dw1_b"],
                privq_params["event_gru.dw2_w"],
                privq_params["event_gru.dw2_b"],
                privq_params["event_gru.gru_wx"],
                privq_params["event_gru.gru_wh"],
                privq_params["event_gru.gru_bx"],
                privq_params["event_gru.gru_bh"],
                privq_params["event_gru.w_out_proj"],
            )
            if want_res:
                eg_args = (
                    *eg_args,
                    privq_params["event_gru.retro_alpha"],
                    privq_params["event_gru.w_censor"],
                )
            from ..model import _select_event_gru_fused_40_op

            eg_op_40 = _select_event_gru_fused_40_op(
                ops, want_retro=want_retro, want_retro_residual=want_res
            )
            if eg_op_40 is not None:
                eg_40 = eg_op_40(*eg_args)
            else:
                from ..kernels.event_gru_vmem import event_gru_fused_vmem

                eg_40 = event_gru_fused_vmem(
                    privq_params,
                    events_u32,
                    event_lens,
                    fp32_matmul=False,
                    interpret=use_interpret,
                    return_padded_40=True,
                    retro_event_pool=want_retro,
                    retro_residual=want_res,
                )
        stem_kw: dict[str, Any] = {"tokens_priv_extra_bf16": tok_priv}
        if tok_ext is not None and _fn_accepts_kwarg(stem_pack_3g, "tokens_ext_bf16"):
            stem_kw["tokens_ext_bf16"] = tok_ext
        if _fn_accepts_kwarg(stem_pack_3g, "interpret") and (
            "interpret" not in getattr(stem_pack_3g, "keywords", {})
        ):
            stem_kw["interpret"] = use_interpret
        r0_sb, _, orig_B = stem_pack_3g(
            privq_params,
            cfg,
            tok_pub,
            eg_40,
            **stem_kw,
        )
        sw_b = privq_params.get("_stacked_backbone_w") if isinstance(privq_params, dict) else None
        if sw_b is None:
            sw_b = (
                backbone_vert.stack_weights(privq_params, cfg=cfg)
                if _fn_accepts_kwarg(backbone_vert.stack_weights, "cfg")
                else backbone_vert.stack_weights(privq_params)
            )
        enc_sb = backbone_vert.prestacked_sb(sw_b, cfg, r0_sb)

        def _score_one(desc_arr: jax.Array, cf_arr: jax.Array | None = None):
            kw_s: dict[str, Any] = {
                "u4": u4,
                "enc_sb": enc_sb,
                "orig_B": orig_B,
                "emit_regret_head": rl_cfg.regret_head,
            }
            if accepts_fix_jac:
                kw_s["fix_qmse_jacobian"] = rl_cfg.fix_qmse_jacobian
            if accepts_ch_cf and cf_arr is not None:
                kw_s["chosen_cand_feat_bf16"] = cf_arr
            return chosen_fn(privq_params, cfg, None, desc_arr, **kw_s)
    else:
        enc = backbone_forward(
            privq_params,
            cfg,
            tokens_priv_bf16,
            events_u32=events_u32,
            event_lens=event_lens,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            kernel_ops=kernel_ops,
        )

        def _score_one(desc_arr: jax.Array, cf_arr: jax.Array | None = None):
            kw_s: dict[str, Any] = {"u4": u4, "emit_regret_head": rl_cfg.regret_head}
            if accepts_fix_jac:
                kw_s["fix_qmse_jacobian"] = rl_cfg.fix_qmse_jacobian
            if accepts_ch_cf and cf_arr is not None:
                kw_s["chosen_cand_feat_bf16"] = cf_arr
            return chosen_fn(privq_params, cfg, enc, desc_arr, **kw_s)

    q_ch, q_rk4_0, reg_ch = _score_one(desc_ch_i8, cand_feat_ch_bf16)
    q_alt, q_rk4_1, reg_alt = _score_one(desc_alt_i8, cand_feat_alt_bf16)

    u4_f = u4.astype(jnp.float32)
    u4_b4 = u4_f if u4_f.ndim >= 2 else u4_f[None, :]
    use_dp = bool(
        rl_cfg.fork_delta_p
        and (target_dp is not None)
        and (q_rk4_0 is not None)
        and (q_rk4_1 is not None)
    )
    eta_st = 0.25 if rl_cfg.fix_qmse_jacobian else 0.0
    targ_d = lax.stop_gradient(dg_target.astype(jnp.float32))

    p_0: jax.Array | None = None
    p_1: jax.Array | None = None
    targ_dp01: jax.Array | None = None
    if use_dp:
        assert q_rk4_0 is not None and q_rk4_1 is not None and target_dp is not None
        p_0 = softmax_rank4_st(q_rk4_0, eta=eta_st)
        p_1 = softmax_rank4_st(q_rk4_1, eta=eta_st)
        pred_dp01 = p_1 - p_0
        pred_d = jnp.sum(pred_dp01 * u4_b4, axis=-1)
        targ_dp01 = lax.stop_gradient(target_dp.astype(jnp.float32))
        loss_p01 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
            _huber_loss(pred_dp01 - targ_dp01, 0.5), axis=-1
        ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_d - targ_d, 2.0)
    else:
        pred_d = q_alt - q_ch
        pred_dp01 = (
            (
                jax.nn.softmax(q_rk4_1.astype(jnp.float32), axis=-1)
                - jax.nn.softmax(q_rk4_0.astype(jnp.float32), axis=-1)
            )
            if (target_dp is not None and q_rk4_0 is not None and q_rk4_1 is not None)
            else None
        )
        loss_p01 = _huber_loss(pred_d - targ_d, 2.0)

    vp = valid_pair.astype(jnp.float32)
    pw = (
        jnp.maximum(lax.stop_gradient(pair_weights.astype(jnp.float32)), 0.0)
        if pair_weights is not None
        else None
    )
    w01 = (vp * pw) if pw is not None else vp

    use_tri = bool(
        (desc_alt2 is not None) and ((target_dp_02 is not None) or (dg_target_02 is not None))
    )
    if use_tri:
        assert desc_alt2 is not None
        q_alt2, q_rk4_2, _ = _score_one(desc_alt2, cand_feat_alt2_bf16)
        v2 = jnp.maximum(valid_alt2.astype(jnp.float32), 0.0) if valid_alt2 is not None else vp
        v02 = vp * v2
        w02 = (v02 * pw) if pw is not None else v02
        w12 = w02

        if use_dp and (q_rk4_2 is not None) and (target_dp_02 is not None):
            assert p_0 is not None and p_1 is not None and targ_dp01 is not None
            p_2 = softmax_rank4_st(q_rk4_2, eta=eta_st)
            pred_dp02 = p_2 - p_0
            pred_dp12 = p_2 - p_1
            pred_du02 = jnp.sum(pred_dp02 * u4_b4, axis=-1)
            pred_du12 = jnp.sum(pred_dp12 * u4_b4, axis=-1)

            targ_dp02 = lax.stop_gradient(target_dp_02.astype(jnp.float32))
            targ_dp12 = (
                lax.stop_gradient(target_dp_12.astype(jnp.float32))
                if target_dp_12 is not None
                else (targ_dp02 - targ_dp01)
            )
            targ_dg02 = (
                lax.stop_gradient(dg_target_02.astype(jnp.float32))
                if dg_target_02 is not None
                else jnp.sum(targ_dp02 * u4_b4, axis=-1)
            )
            targ_dg12 = (
                lax.stop_gradient(dg_target_12.astype(jnp.float32))
                if dg_target_12 is not None
                else jnp.sum(targ_dp12 * u4_b4, axis=-1)
            )
            loss_p02 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
                _huber_loss(pred_dp02 - targ_dp02, 0.5), axis=-1
            ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_du02 - targ_dg02, 2.0)
            loss_p12 = float(rl_cfg.fork_delta_p_weight) * jnp.sum(
                _huber_loss(pred_dp12 - targ_dp12, 0.5), axis=-1
            ) + float(rl_cfg.fork_delta_u_weight) * _huber_loss(pred_du12 - targ_dg12, 2.0)
        else:
            pred_du02 = q_alt2 - q_ch
            pred_du12 = q_alt2 - q_alt
            targ_dg02 = (
                lax.stop_gradient(dg_target_02.astype(jnp.float32))
                if dg_target_02 is not None
                else jnp.sum(lax.stop_gradient(target_dp_02.astype(jnp.float32)) * u4_b4, axis=-1)
            )
            if dg_target_12 is not None:
                targ_dg12 = lax.stop_gradient(dg_target_12.astype(jnp.float32))
            elif target_dp_12 is not None:
                targ_dg12 = jnp.sum(
                    lax.stop_gradient(target_dp_12.astype(jnp.float32)) * u4_b4, axis=-1
                )
            else:
                targ_dg12 = targ_dg02 - targ_d
            loss_p02 = _huber_loss(pred_du02 - targ_dg02, 2.0)
            loss_p12 = _huber_loss(pred_du12 - targ_dg12, 2.0)

        num_fk = jnp.sum(loss_p01 * w01) + jnp.sum(loss_p02 * w02) + jnp.sum(loss_p12 * w12)
        den_fk = jnp.sum(w01) + jnp.sum(w02) + jnp.sum(w12)
    else:
        num_fk = jnp.sum(loss_p01 * w01)
        den_fk = jnp.sum(w01)

    if pw is not None:
        loss_fork = jnp.where(den_fk > 1.0e-12, num_fk / jnp.maximum(den_fk, 1.0e-12), 0.0)
    else:
        loss_fork = num_fk / jnp.maximum(den_fk, 1.0)
    if rl_cfg.regret_head and (reg_ch is not None) and (reg_alt is not None):
        reg_delta = max(float(rl_cfg.regret_huber_delta), 1.0e-3)
        reg_pair = _huber_loss((reg_alt - reg_ch) - targ_d, reg_delta)
        den_r = jnp.sum(w01)
        l_reg_pair = (
            jnp.where(den_r > 1.0e-12, jnp.sum(reg_pair * w01) / jnp.maximum(den_r, 1.0e-12), 0.0)
            if pw is not None
            else jnp.sum(reg_pair * w01) / jnp.maximum(den_r, 1.0)
        )
        loss_fork = loss_fork + float(rl_cfg.regret_weight) * l_reg_pair

    # Unbiased calibration telemetry: IPW-weighted when pair_weights provided, else uniform subset
    um = (valid_pair & unif_mask).astype(jnp.float32)
    sm = (valid_pair & (~unif_mask)).astype(jnp.float32)
    nz_mask = (jnp.abs(targ_d) > 1.0e-4).astype(jnp.float32)
    sign_ok = ((pred_d * targ_d) > 0.0).astype(jnp.float32)
    if pw is not None:
        cal_w = w01
        nz_targ = (cal_w > 0.0).astype(jnp.float32) * nz_mask
        nz_cal = cal_w * nz_mask
        nz_cal_den = jnp.sum(nz_cal)
        sign_acc = jnp.where(
            nz_cal_den > 1.0e-12, jnp.sum(sign_ok * nz_cal) / jnp.maximum(nz_cal_den, 1.0e-12), 0.0
        )
        nz_strat = sm * pw * nz_mask
        nz_strat_den = jnp.sum(nz_strat)
        strat_sign_acc = jnp.where(
            nz_strat_den > 1.0e-12,
            jnp.sum(sign_ok * nz_strat) / jnp.maximum(nz_strat_den, 1.0e-12),
            0.0,
        )
        num_sl = jnp.sum(pred_d * targ_d * cal_w)
        den_sl = jnp.sum(pred_d * pred_d * cal_w)
        slope = jnp.where(den_sl > 1.0e-12, num_sl / jnp.maximum(den_sl, 1.0e-12), 0.0)
    else:
        cal_w = um
        nz_targ = um * nz_mask
        nz_strat = sm * nz_mask
        sign_acc = jnp.sum(sign_ok * nz_targ) / jnp.maximum(jnp.sum(nz_targ), 1.0)
        strat_sign_acc = jnp.sum(sign_ok * nz_strat) / jnp.maximum(jnp.sum(nz_strat), 1.0)
        num_sl = jnp.sum(pred_d * targ_d * um)
        den_sl = jnp.sum(pred_d * pred_d * um)
        slope = jnp.where(den_sl > 1.0e-6, num_sl / jnp.maximum(den_sl, 1.0e-12), 0.0)

    if (target_dp is not None) and (pred_dp01 is not None):
        dp_l1_per = jnp.sum(
            jnp.abs(pred_dp01 - lax.stop_gradient(target_dp.astype(jnp.float32))), axis=-1
        )
        cal_den = jnp.sum(cal_w)
        fork_dp_l1 = jnp.where(
            cal_den > 1.0e-12, jnp.sum(dp_l1_per * cal_w) / jnp.maximum(cal_den, 1.0e-12), 0.0
        )
    else:
        fork_dp_l1 = jnp.float32(0.0)

    aux = {
        "fork_loss": loss_fork,
        "fork_sign_acc": sign_acc,
        "strat_fork_sign_acc": strat_sign_acc,
        "fork_gap_slope": slope,
        "fork_dp_l1": fork_dp_l1,
        "fork_valid_n": jnp.sum(vp),
        "fork_unif_valid": jnp.sum(um),
        "fork_unif_nz": jnp.sum(nz_targ),
        "fork_strat_valid": jnp.sum(sm),
    }
    return loss_fork, aux
