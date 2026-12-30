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
)
from ..model import (
    ParamsDict,
    _fn_accepts_kwarg,
    draw_cv37_forward,
    extract_chosen_sc_mid_act,
    forward_model,
    privq_tql_attn_entropy_probe,
)
from .opd_chosen import _chosen_q_rank4_opp_ce_loss
from .ppo_aux import _huber_loss, privq_tql_attn_entropy_loss
from .rank4_distill_losses import critic_assign4x4_ce_loss, draw_cv37_centered_mse_loss
from .segment_ops import critic_perm24_ce_loss, hlgauss_ce_loss, rank4_soft_ce_loss


def privq_minibatch_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array
    | None = None,  # [B, 39, 128] bf16 OR [B, 39, 112] when tokens_priv_extra_bf16 is given
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    desc_i8: jax.Array | None = None,  # [max_TC, 16] i8
    cand_game_id: jax.Array | None = None,  # [max_TC] i32
    chosen_flat: jax.Array | None = None,  # [B] i32
    chosen_desc_i8: jax.Array | None = None,  # [B, 16] i8 (direct compact replay input!)
    chosen_cand_feat_bf16: jax.Array | None = None,  # optional [B, 16] bf16/u16 (v7.3)
    returns: jax.Array,  # [B] f32
    rank4_soft_tgt: jax.Array,  # [B, 4, 4] f32
    hlgauss_tgt: jax.Array,  # [B] f32
    hlgauss_mask: jax.Array,  # [B] f32
    u4: jax.Array,  # [4] f32 (or [B, 4] f32)
    u4_act_b4: jax.Array | None = None,  # optional [B, 4] f32 per-sample acting-seat payoff vector
    u4_rel4_b44: jax.Array
    | None = None,  # optional [B, 4_rel, 4_rank] f32 per-sample 4-seat payoff table
    tql_sub_batch: tuple[jax.Array, ...]
    | None = None,  # optional (tok, priv, ev, el[, ext]) for TQL attn-entropy control
    draw_cv37_batch: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    | None = None,  # optional (obs_t37, u37, draw_seat, valid, tgt_dv4) for single-pass DrawCV-37
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Exact single-tick PrivQCritic DistQ-Rank4 + MSE + ValueHead loss (v72_rl_trainer.cu:3279-3392)."""
    # Score ONLY the chosen action per game via zero-scatter edit_scorer_chosen_forward (~25x faster!)
    if chosen_desc_i8 is not None:
        chosen_desc = chosen_desc_i8
    else:
        assert desc_i8 is not None and chosen_flat is not None
        chosen_desc = desc_i8[chosen_flat]  # [B, 16] i8
    u4_eff = (
        u4_act_b4.astype(jnp.float32)
        if u4_act_b4 is not None
        else (
            u4_rel4_b44[:, 0, :].astype(jnp.float32)
            if u4_rel4_b44 is not None
            else u4.astype(jnp.float32)
        )
    )
    pure_vhead = (rl_cfg.q_rk4_weight <= 0.0) and (rl_cfg.q_mse_weight <= 0.0)
    skip_chosen_scorer = pure_vhead and (not rl_cfg.regret_head)
    fwd_extra: dict[str, Any] = {}
    if u4_rel4_b44 is not None and _fn_accepts_kwarg(forward_model, "u4_rel4_b44"):
        fwd_extra["u4_rel4_b44"] = u4_rel4_b44
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_packed=tokens_packed,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=None if skip_chosen_scorer else chosen_desc,
        chosen_cand_feat_bf16=None if skip_chosen_scorer else chosen_cand_feat_bf16,
        u4=u4_eff,
        skip_belief_heads=True,
        emit_regret_head=rl_cfg.regret_head,
        fix_qmse_jacobian=rl_cfg.fix_qmse_jacobian,
        kernel_ops=kernel_ops,
        **fwd_extra,
    )
    assert out.rank4_logits is not None

    # Chosen-action DistQ-Rank4 CE + scalar Q_u MSE (masked strictly by active_b so held-out 1/8 TV lanes
    # whose rank4_soft_tgt & hlgauss_mask are zeroed receive EXACT 0.0 loss and 0.0 gradient!)
    y_hero_rk4 = rank4_soft_tgt[:, 0, :]  # [B, 4] acting seat rel=0
    qsum = jnp.sum(y_hero_rk4, axis=-1, keepdims=True)
    active_b = qsum[:, 0] > 0.5  # [B] bool
    w_act = active_b.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(w_act), 1.0)
    y_norm = jnp.where(qsum > 0.5, y_hero_rk4 / jnp.maximum(qsum, 1.0e-30), 0.0)

    u4_f = u4_eff
    u4_min = jnp.min(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.min(u4_f)
    u4_max = jnp.max(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.max(u4_f)
    ret_raw = lax.stop_gradient(returns.astype(jnp.float32))
    # 2C safe_clamped_st: clamp Q-boosted scalar target to achievable simplex hull [u_min, u_max]
    ret_sg = jnp.clip(ret_raw, u4_min, u4_max) if rl_cfg.fix_qmse_jacobian else ret_raw

    if pure_vhead:
        v0_logits = out.rank4_logits[:, 0, :].astype(jnp.float32)
        log_pv0 = jax.nn.log_softmax(v0_logits, axis=-1)
        l_q_ce = jnp.sum(jnp.where(active_b, -jnp.sum(y_norm * log_pv0, axis=-1), 0.0)) / n_act
        q_u_ch = jnp.sum(jax.nn.softmax(v0_logits, axis=-1) * u4_f, axis=-1)
    else:
        assert out.action_logits is not None and out.q_rank4_logits is not None
        q_u_ch = out.action_logits  # [B]
        q_rk4_ch = out.q_rank4_logits  # [B, 4]
        log_pq = jax.nn.log_softmax(q_rk4_ch, axis=-1)
        l_q_ce = jnp.sum(jnp.where(active_b, -jnp.sum(y_norm * log_pq, axis=-1), 0.0)) / n_act

    err = q_u_ch - ret_sg
    q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
    if q_huber_d > 0.0:
        l_q_mse = jnp.sum(jnp.where(active_b, _huber_loss(err, q_huber_d), 0.0)) / n_act
    else:
        mse_val = jnp.sum(jnp.where(active_b, err * err, 0.0)) / n_act
        l_q_mse = 0.5 * mse_val

    # v7.1.1-grade critic diagnostics (explained variance & mean prediction bias over active lanes)
    err_raw = q_u_ch - ret_raw
    mse_raw = jnp.sum(jnp.where(active_b, err_raw * err_raw, 0.0)) / n_act
    ret_mean = jnp.sum(w_act * ret_raw) / n_act
    ret_var = jnp.sum(w_act * (ret_raw - ret_mean) ** 2) / n_act
    critic_ev = jnp.where(ret_var > 1.0e-6, 1.0 - mse_raw / jnp.maximum(ret_var, 1.0e-6), 0.0)
    critic_bias = jnp.sum(jnp.where(active_b, err_raw, 0.0)) / n_act

    # PrivQCritic ValueHead enforces rank4_weight floor of 1.0 (v72_rl_trainer.cu:3379)!
    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    if cfg.uses_critic_perm24 and (out.perm24_logits is not None):
        l_v_rk4 = critic_perm24_ce_loss(out.rank4_logits, out.perm24_logits, rank4_soft_tgt)
    elif cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
        l_v_rk4 = critic_assign4x4_ce_loss(out.assign4x4_logits, rank4_soft_tgt)
    else:
        l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, rank4_soft_tgt)
    if float(rl_cfg.hlgauss_weight) > 0.0:
        assert out.hlgauss_logits is not None
        l_v_hlg = hlgauss_ce_loss(out.hlgauss_logits, hlgauss_tgt, hlgauss_mask)
    else:
        l_v_hlg = jnp.float32(0.0)

    total_loss = (
        (crit_rk4_w * l_v_rk4 + rl_cfg.hlgauss_weight * l_v_hlg)
        if pure_vhead
        else (
            rl_cfg.q_rk4_weight * l_q_ce
            + rl_cfg.q_mse_weight * l_q_mse
            + crit_rk4_w * l_v_rk4
            + rl_cfg.hlgauss_weight * l_v_hlg
        )
    )
    aux = {
        "loss_critic": total_loss,
        "q_act_rk4_ce": l_q_ce,
        "q_mse": l_q_mse,
        "v_rk4_ce": l_v_rk4,
        "v_hlg_ce": l_v_hlg,
        "critic_ev": critic_ev,
        "critic_bias": critic_bias,
    }
    dcv_w = float(getattr(rl_cfg, "draw_cv37_weight", 0.0))
    if (dcv_w > 0.0) and (draw_cv37_batch is not None):
        obs_d, u37_d, seat_d, val_d, tgt_dv4_d = draw_cv37_batch
        sc_mid_d = extract_chosen_sc_mid_act(
            privq_params, cfg, lax.stop_gradient(out.encoded), chosen_desc, chosen_cand_feat_bf16
        )
        d_hat_d = draw_cv37_forward(privq_params, out.encoded, sc_mid_d)
        l_dcv = draw_cv37_centered_mse_loss(d_hat_d, obs_d, u37_d, seat_d, val_d, tgt_dv4_d)
        total_loss = total_loss + jnp.float32(dcv_w) * l_dcv
        aux["loss_draw_cv37"] = l_dcv
        aux["loss_critic"] = total_loss
    if (
        rl_cfg.q_rk4_weight > 0.0
        and cfg.is_priv_qcritic
        and cfg.enable_dist_q_rank4
        and cfg.enable_qboost_4seat
        and ("scorer.w_q_rank4_opp" in privq_params)
    ):
        l_q_opp_ce = _chosen_q_rank4_opp_ce_loss(
            privq_params,
            out.encoded,
            chosen_desc,
            rank4_soft_tgt[:, 1:4, :],
            active_b,
            n_act,
            chosen_cand_feat_bf16=chosen_cand_feat_bf16,
            cfg=cfg,
        )
        total_loss = total_loss + rl_cfg.q_rk4_weight * l_q_opp_ce
        aux["loss_critic"] = total_loss
        aux["q_opp_rk4_ce"] = l_q_opp_ce

    if rl_cfg.regret_head and (out.regret_logits is not None):
        assert out.rank4_logits is not None
        u4_b4 = u4_f if u4_f.ndim >= 2 else u4_f[None, :]
        v_state_hero = lax.stop_gradient(
            jnp.sum(
                jax.nn.softmax(out.rank4_logits[:, 0, :].astype(jnp.float32), axis=-1) * u4_b4,
                axis=-1,
            )
        )
        reg_tgt = lax.stop_gradient(ret_sg - v_state_hero)
        reg_delta = max(float(rl_cfg.regret_huber_delta), 1.0e-3)
        l_reg_huber = (
            jnp.sum(jnp.where(active_b, _huber_loss(out.regret_logits - reg_tgt, reg_delta), 0.0))
            / n_act
        )
        mean_d = jnp.sum(jnp.where(active_b, out.regret_logits, 0.0)) / n_act
        l_reg_gauge = 0.5 * mean_d * mean_d
        l_reg_total = (
            float(rl_cfg.regret_weight) * l_reg_huber
            + float(rl_cfg.regret_gauge_weight) * l_reg_gauge
        )
        total_loss = total_loss + l_reg_total
        aux["loss_critic"] = total_loss
        aux["regret_loss"] = l_reg_total

    tql_beta = float(getattr(rl_cfg, "privq_tql_attn_ent_beta", 0.0))
    if (tql_beta > 0.0) and (tql_sub_batch is not None):
        tok_sub, priv_sub, ev_sub, el_sub = tql_sub_batch[:4]
        ext_sub = tql_sub_batch[4] if len(tql_sub_batch) > 4 else None
        mean_ent_by_layer, min_head_ent_by_layer = privq_tql_attn_entropy_probe(
            privq_params, cfg, tok_sub, priv_sub, ev_sub, el_sub, tokens_ext_bf16=ext_sub
        )
        tql_target = float(getattr(rl_cfg, "privq_tql_attn_ent_target", 0.45))
        l_tql, tql_aux = privq_tql_attn_entropy_loss(
            mean_ent_by_layer, target=tql_target, start_layer=2
        )
        total_loss = total_loss + jnp.float32(tql_beta) * l_tql
        aux["loss_critic"] = total_loss
        aux.update(tql_aux)
        aux["privq_attn_ent_min"] = jnp.min(min_head_ent_by_layer.astype(jnp.float32))

    return total_loss, aux


def privq_tv_loss(
    privq_params: ParamsDict,
    cfg: V72ModelConfig,
    rl_cfg: V72RlConfig,
    *,
    tokens_priv_bf16: jax.Array
    | None = None,  # [B, 39, 128] bf16 OR [B, 39, 112] when tokens_priv_extra_bf16 is given
    tokens_packed: tuple[jax.Array, jax.Array]
    | None = None,  # ([B, 384] u32, [B, 5, 128] bf16/u16)
    tokens_priv_extra_bf16: jax.Array
    | None = None,  # optional [B, 39, 16] bf16 split-stem fast path
    tokens_ext_bf16: jax.Array | None = None,  # optional [B, 39, 16] bf16/u16 (v7.3)
    events_u32: jax.Array,  # [B, max_events] u32 (72 or 96)
    event_lens: jax.Array,  # [B] i32
    chosen_desc_i8: jax.Array,  # [B, 16] i8
    chosen_cand_feat_bf16: jax.Array | None = None,  # optional [B, 16] bf16/u16 (v7.3)
    term_returns: jax.Array,  # [B] f32 (exact terminal u4[rank_rel0])
    term_rank4_onehot: jax.Array,  # [B, 4, 4] f32 (exact terminal 1-hot per relative seat)
    u4: jax.Array,  # [4] f32 (or [B, 4] f32)
    u4_act_b4: jax.Array | None = None,  # optional [B, 4] f32 per-sample acting-seat payoff vector
    u4_rel4_b44: jax.Array
    | None = None,  # optional [B, 4_rel, 4_rank] f32 per-sample 4-seat payoff table
    kernel_ops: dict | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Commit-D.1 + E Delayed Terminal-Verified Critic loss (zero-bootstrap ground truth)."""
    u4_eff = (
        u4_act_b4.astype(jnp.float32)
        if u4_act_b4 is not None
        else (
            u4_rel4_b44[:, 0, :].astype(jnp.float32)
            if u4_rel4_b44 is not None
            else u4.astype(jnp.float32)
        )
    )
    pure_vhead = (rl_cfg.q_rk4_weight <= 0.0) and (rl_cfg.q_mse_weight <= 0.0)
    fwd_extra: dict[str, Any] = {}
    if u4_rel4_b44 is not None and _fn_accepts_kwarg(forward_model, "u4_rel4_b44"):
        fwd_extra["u4_rel4_b44"] = u4_rel4_b44
    out = forward_model(
        privq_params,
        cfg,
        tokens_priv_bf16,
        tokens_packed=tokens_packed,
        tokens_priv_extra_bf16=tokens_priv_extra_bf16,
        tokens_ext_bf16=tokens_ext_bf16,
        events_u32=events_u32,
        event_lens=event_lens,
        chosen_desc_i8=None if pure_vhead else chosen_desc_i8,
        chosen_cand_feat_bf16=None if pure_vhead else chosen_cand_feat_bf16,
        u4=u4_eff,
        skip_belief_heads=True,
        emit_regret_head=False,
        fix_qmse_jacobian=rl_cfg.fix_qmse_jacobian,
        kernel_ops=kernel_ops,
        **fwd_extra,
    )
    assert out.rank4_logits is not None
    y_hero = term_rank4_onehot[:, 0, :]  # [B, 4]
    u4_f = u4_eff
    u4_min = jnp.min(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.min(u4_f)
    u4_max = jnp.max(u4_f, axis=-1) if u4_f.ndim >= 2 else jnp.max(u4_f)
    ret_raw_tv = lax.stop_gradient(term_returns.astype(jnp.float32))
    t_ret = jnp.clip(ret_raw_tv, u4_min, u4_max) if rl_cfg.fix_qmse_jacobian else ret_raw_tv
    crit_rk4_w = max(rl_cfg.rank4_weight, 1.0)
    if cfg.uses_critic_perm24 and (out.perm24_logits is not None):
        l_v_rk4 = critic_perm24_ce_loss(out.rank4_logits, out.perm24_logits, term_rank4_onehot)
    elif cfg.uses_critic_assign4x4 and (out.assign4x4_logits is not None):
        l_v_rk4 = critic_assign4x4_ce_loss(out.assign4x4_logits, term_rank4_onehot)
    else:
        l_v_rk4 = rank4_soft_ce_loss(out.rank4_logits, term_rank4_onehot)
    if pure_vhead:
        v0_logits = out.rank4_logits[:, 0, :].astype(jnp.float32)
        log_pv0 = jax.nn.log_softmax(v0_logits, axis=-1)
        l_q_ce = -jnp.mean(jnp.sum(y_hero * log_pv0, axis=-1))
        pred_hero = jnp.sum(jax.nn.softmax(v0_logits, axis=-1) * u4_f, axis=-1)
        err = pred_hero - t_ret
        q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
        l_q_mse = (
            jnp.mean(_huber_loss(err, q_huber_d)) if q_huber_d > 0.0 else 0.5 * jnp.mean(err * err)
        )
        total_loss = crit_rk4_w * l_v_rk4
    else:
        assert out.action_logits is not None and out.q_rank4_logits is not None
        log_pq = jax.nn.log_softmax(out.q_rank4_logits, axis=-1)
        l_q_ce = -jnp.mean(jnp.sum(y_hero * log_pq, axis=-1))
        pred_hero = out.action_logits
        err = pred_hero - t_ret
        q_huber_d = float(getattr(rl_cfg, "q_huber_delta", 0.0))
        if q_huber_d > 0.0:
            l_q_mse = jnp.mean(_huber_loss(err, q_huber_d))
        else:
            l_q_mse = 0.5 * jnp.mean(err * err)
        total_loss = (
            rl_cfg.q_rk4_weight * l_q_ce + rl_cfg.q_mse_weight * l_q_mse + crit_rk4_w * l_v_rk4
        )
        if (
            rl_cfg.q_rk4_weight > 0.0
            and cfg.is_priv_qcritic
            and cfg.enable_dist_q_rank4
            and cfg.enable_qboost_4seat
            and ("scorer.w_q_rank4_opp" in privq_params)
        ):
            B_tv = chosen_desc_i8.shape[0]
            all_act = jnp.ones((B_tv,), dtype=jnp.bool_)
            l_q_opp_ce = _chosen_q_rank4_opp_ce_loss(
                privq_params,
                out.encoded,
                chosen_desc_i8,
                term_rank4_onehot[:, 1:4, :],
                all_act,
                jnp.float32(max(B_tv, 1)),
                chosen_cand_feat_bf16=chosen_cand_feat_bf16,
                cfg=cfg,
            )
            total_loss = total_loss + rl_cfg.q_rk4_weight * l_q_opp_ce
    err_raw = pred_hero - ret_raw_tv
    ret_var_tv = jnp.var(ret_raw_tv)
    tv_ev = jnp.where(
        ret_var_tv > 1.0e-6,
        1.0 - jnp.mean(err_raw * err_raw) / jnp.maximum(ret_var_tv, 1.0e-6),
        0.0,
    )
    tv_bias = jnp.mean(err_raw)
    aux = {
        "tv_q_mse": l_q_mse,
        "tv_q_rk4_ce": l_q_ce,
        "tv_v_rk4_ce": l_v_rk4,
        "tv_critic_ev": tv_ev,
        "tv_critic_bias": tv_bias,
    }
    return total_loss, aux
