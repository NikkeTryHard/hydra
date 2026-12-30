"""Regularization, KL-cov, and RB-gate terms for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ..single_interv import compute_balanced_gate_delta_hat, compute_rb_gate_surrogate
from .actor_mb_common import ActorMbState
from .kl_cov import compute_kl_cov_penalty


def actor_mb_reg(state: ActorMbState) -> ActorMbState:
    B = state.B
    active_b = state.active_b
    adv_eff = state.adv_eff
    adv_unscaled = state.adv_unscaled
    cat = state.cat
    cat_w_lut = state.cat_w_lut
    ch_mask = state.ch_mask
    ch_old_lp_cov = state.ch_old_lp_cov
    ema_lp_bk = state.ema_lp_bk
    ent_scale = state.ent_scale
    fwd_unif_w_lut = state.fwd_unif_w_lut
    has_win = state.has_win
    inv_adv_scale = state.inv_adv_scale
    inv_sub_denom_b = state.inv_sub_denom_b
    ke_b = state.ke_b
    kl_cov_coef_cfg = state.kl_cov_coef_cfg
    kl_cov_frac_cfg = state.kl_cov_frac_cfg
    kl_cov_mode_cfg = state.kl_cov_mode_cfg
    kl_cov_target_b = state.kl_cov_target_b
    kl_ema_b = state.kl_ema_b
    kl_ema_opd_scale = state.kl_ema_opd_scale
    kl_old_b = state.kl_old_b
    kl_rd_b = state.kl_rd_b
    kl_unif_beta = state.kl_unif_beta
    kl_unif_fwd_b = state.kl_unif_fwd_b
    kl_unif_fwd_scale = state.kl_unif_fwd_scale
    logits_bk = state.logits_bk
    n_act = state.n_act
    neg_ent_b = state.neg_ent_b
    old_lp_bk = state.old_lp_bk
    pg_denom = state.pg_denom
    rd_beta = state.rd_beta
    rl_cfg = state.rl_cfg
    si_batch = state.si_batch
    skip_bh = state.skip_bh
    tokens_bf16 = state.tokens_bf16
    tokens_packed = state.tokens_packed
    use_dense_bk = state.use_dense_bk
    use_fwd_unif = state.use_fwd_unif
    use_kl_cov = state.use_kl_cov
    use_kl_ema = state.use_kl_ema
    use_rd_fkl = state.use_rd_fkl
    w_prefix_b = state.w_prefix_b
    w_traj_b = state.w_traj_b
    l_kl_cov = state.l_kl_cov
    kl_cov_loss_tel = state.kl_cov_loss_tel
    kl_cov_active_frac = state.kl_cov_active_frac
    kl_cov_pos_cov_mean = state.kl_cov_pos_cov_mean
    # P1-06 FIX: keep live entropy / uniform-KL exploration gradient on guaranteed-4th suicide-win
    # turns (tok[38, 114] CertBottom Tsumo | tok[38, 116] still_4th_ends Ron+Tsumo) while keeping
    # normal non-suicide wins 100% masked so win_take stays ~100% on normal wins.
    if tokens_packed is not None:
        meta_tok = tokens_packed[1]
        if meta_tok.shape[-1] >= 117:
            tok_m38 = (
                lax.bitcast_convert_type(meta_tok[:, 4, 114:117], jnp.bfloat16).astype(jnp.float32)
                if meta_tok.dtype == jnp.uint16
                else meta_tok[:, 4, 114:117].astype(jnp.float32)
            )
            cb_or_still4th = (tok_m38[:, 0] > 0.5) | (tok_m38[:, 2] > 0.5)
        else:
            cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
    elif tokens_bf16 is not None and tokens_bf16.shape[-1] >= 117:
        tok_m38 = (
            lax.bitcast_convert_type(tokens_bf16[:, 38, 114:117], jnp.bfloat16).astype(jnp.float32)
            if tokens_bf16.dtype == jnp.uint16
            else tokens_bf16[:, 38, 114:117].astype(jnp.float32)
        )
        cb_or_still4th = (tok_m38[:, 0] > 0.5) | (tok_m38[:, 2] > 0.5)
    else:
        cb_or_still4th = jnp.zeros((B,), dtype=jnp.bool_)
    mask_win_reg = has_win & (~cb_or_still4th)

    ku_b = rl_cfg.kl_unif_beta if kl_unif_beta is None else kl_unif_beta
    ent_w = jnp.where(mask_win_reg, 0.0, cat_w_lut[cat] * ent_scale + ku_b)
    if use_fwd_unif:
        fwd_w_eff = jnp.where(mask_win_reg, 0.0, fwd_unif_w_lut[cat])
        if kl_unif_fwd_scale is not None:
            if isinstance(kl_unif_fwd_scale, (int, float)):
                if abs(float(kl_unif_fwd_scale) - 1.0) > 1.0e-12:
                    fwd_w_eff = fwd_w_eff * jnp.float32(kl_unif_fwd_scale)
            else:
                fwd_w_eff = fwd_w_eff * kl_unif_fwd_scale.astype(jnp.float32)
        fwd_u_term = fwd_w_eff * kl_unif_fwd_b
    else:
        fwd_u_term = 0.0
    if w_prefix_b is not None:
        kl_ema_b = w_prefix_b * kl_ema_b
    rd_term = jnp.float32(rd_beta) * kl_rd_b if use_rd_fkl else 0.0
    reg_per_b = (
        ent_w * neg_ent_b
        + fwd_u_term
        + rd_term
        + (ke_b * kl_ema_opd_scale * kl_ema_b if use_kl_ema else 0.0)
        + (rl_cfg.kl_old_beta * kl_old_b if float(rl_cfg.kl_old_beta) > 0.0 else 0.0)
    )
    l_reg = (
        jnp.sum(jnp.where(active_b, reg_per_b * inv_sub_denom_b, 0.0))
        if inv_sub_denom_b is not None
        else (jnp.sum(jnp.where(active_b, reg_per_b, 0.0)) / pg_denom)
    )

    # Opt-in KL-Cov ("ema" / "old") surgical entropy-collapse KL penalty (arXiv:2505.22617).
    if use_kl_cov and kl_cov_mode_cfg in ("ema", "old"):
        assert ch_old_lp_cov is not None and kl_cov_target_b is not None
        l_kl_cov, kl_cov_aux = compute_kl_cov_penalty(
            old_logp=ch_old_lp_cov,
            adv=adv_eff,
            kl_per_token=kl_cov_target_b,
            valid_mask=active_b,
            kl_cov_frac=kl_cov_frac_cfg,
            kl_cov_coef=kl_cov_coef_cfg,
            denom=pg_denom,
        )
        kl_cov_loss_tel = kl_cov_aux["kl_cov_loss"]
        kl_cov_active_frac = kl_cov_aux["kl_cov_active_frac"]
        kl_cov_pos_cov_mean = kl_cov_aux["kl_cov_pos_cov_mean"]

    # Report #5 §5.4 natural-gradient RB gate surrogate & single-intervention diagnostics
    si_cfg = rl_cfg.to_single_interv_config() if si_batch is not None else None
    l_rb = jnp.float32(0.0)
    si_rb_tr_clip_frac = jnp.float32(0.0)
    if si_batch is not None:
        assert w_traj_b is not None
        w_act_si = jnp.where(active_b, w_traj_b, jnp.float32(0.0))
        si_w_traj_mean = lax.stop_gradient(jnp.sum(w_act_si) / n_act)
        si_w_traj_max = lax.stop_gradient(jnp.max(w_act_si))
        si_w2_mean = jnp.sum(jnp.where(active_b, w_traj_b * w_traj_b, jnp.float32(0.0))) / n_act
        si_ess_frac = lax.stop_gradient(
            (si_w_traj_mean * si_w_traj_mean) / jnp.maximum(si_w2_mean, jnp.float32(1.0e-30))
        )
        psi_si_f = lax.stop_gradient(si_batch.psi_rb.astype(jnp.float32))
        si_psi_sum = lax.stop_gradient(jnp.sum(jnp.where(active_b, psi_si_f, jnp.float32(0.0))))
        if si_cfg is not None and float(rl_cfg.rb_gate_kappa) > 0.0:
            if not use_dense_bk:
                raise ValueError(
                    "Report #5 §5.4 RB gate surrogate requires dense [B, 32] action_logits (desc_bk)"
                )
            assert (
                logits_bk is not None
                and old_lp_bk is not None
                and ema_lp_bk is not None
                and ch_mask is not None
            )
            chosen_g01_u8 = jnp.sum(
                jnp.where(ch_mask, si_batch.gate_g01_u8.astype(jnp.int32), 0), axis=-1
            ).astype(jnp.uint8)
            delta_hat_term = compute_balanced_gate_delta_hat(
                chosen_g01_u8,
                lax.stop_gradient(si_batch.ret_term.astype(jnp.float32)),
                lax.stop_gradient(si_batch.v_state.astype(jnp.float32)),
            )
            delta_hat_prod = compute_balanced_gate_delta_hat(
                chosen_g01_u8, lax.stop_gradient(adv_unscaled), jnp.float32(0.0)
            )
            kl_ema_beta_eff: jax.Array | float = (
                (ke_b * kl_ema_opd_scale) if use_kl_ema else jnp.float32(0.0)
            )
            rb_out = compute_rb_gate_surrogate(
                logits_bk,
                old_lp_bk,
                ema_lp_bk,
                si_batch.gate_g01_u8,
                psi_si_f,
                delta_hat_term,
                delta_hat_prod,
                kl_ema_beta_eff,
                si_cfg,
                inv_adv_scale=inv_adv_scale,
                active_mask=active_b,
            )
            l_rb = rb_out.loss_mean if skip_bh else (jnp.sum(rb_out.loss_per_row) / pg_denom)
            rb_elig = active_b & (psi_si_f > jnp.float32(0.0))
            si_rb_tr_clip_frac = lax.stop_gradient(
                jnp.sum(jnp.where(rb_elig, rb_out.tr_clipped.astype(jnp.float32), 0.0))
                / jnp.maximum(jnp.sum(rb_elig.astype(jnp.float32)), jnp.float32(1.0))
            )
        si_rb_loss = lax.stop_gradient(l_rb)
    else:
        si_w_traj_mean = jnp.float32(0.0)
        si_w_traj_max = jnp.float32(0.0)
        si_ess_frac = jnp.float32(0.0)
        si_psi_sum = jnp.float32(0.0)
        si_rb_loss = jnp.float32(0.0)

    state.mask_win_reg = mask_win_reg
    state.l_reg = l_reg
    state.l_kl_cov = l_kl_cov
    state.kl_cov_loss_tel = kl_cov_loss_tel
    state.kl_cov_active_frac = kl_cov_active_frac
    state.kl_cov_pos_cov_mean = kl_cov_pos_cov_mean
    state.kl_ema_b = kl_ema_b
    state.l_rb = l_rb
    state.si_rb_tr_clip_frac = si_rb_tr_clip_frac
    state.si_w_traj_mean = si_w_traj_mean
    state.si_w_traj_max = si_w_traj_max
    state.si_ess_frac = si_ess_frac
    state.si_psi_sum = si_psi_sum
    state.si_rb_loss = si_rb_loss
    return state
