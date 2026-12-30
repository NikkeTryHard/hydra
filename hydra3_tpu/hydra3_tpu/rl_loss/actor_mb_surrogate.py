"""Surrogate, clip-cov, and norm setup for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .actor_mb_common import ActorMbState
from .ppo_aux import _eval_hbspo_surr, _eval_ppo_surr, kl_cov_selection_weights


def actor_mb_surrogate(state: ActorMbState) -> ActorMbState:
    B = state.B
    a_q_bk = state.a_q_bk
    active_b = state.active_b
    adv_eff = state.adv_eff
    alpha_q = state.alpha_q
    ch_logp = state.ch_logp
    ch_mask = state.ch_mask
    ch_old_lp = state.ch_old_lp
    ch_old_lp_cov = state.ch_old_lp_cov
    ch_ratio = state.ch_ratio
    ch_ratio_clip = state.ch_ratio_clip
    ch_w_hq = state.ch_w_hq
    cispo_r_hi = state.cispo_r_hi
    cispo_r_lo = state.cispo_r_lo
    cispo_w = state.cispo_w
    hbspo_eps_hi = state.hbspo_eps_hi
    hbspo_eps_lo = state.hbspo_eps_lo
    hbspo_r_max = state.hbspo_r_max
    hero_f = state.hero_f
    kl_cov_coef_cfg = state.kl_cov_coef_cfg
    kl_cov_frac_cfg = state.kl_cov_frac_cfg
    kl_cov_mode_cfg = state.kl_cov_mode_cfg
    old_lp_bk = state.old_lp_bk
    p_old_bk = state.p_old_bk
    r_hi = state.r_hi
    r_lo = state.r_lo
    rho_off_ch = state.rho_off_ch
    rl_cfg = state.rl_cfg
    si_batch = state.si_batch
    skip_bh = state.skip_bh
    static_zero_alpha_q = state.static_zero_alpha_q
    sub_group_size = state.sub_group_size
    sum_pold_hq = state.sum_pold_hq
    sum_pold_w_hq = state.sum_pold_w_hq
    use_hbspo = state.use_hbspo
    use_kl_cov = state.use_kl_cov
    valid_bk = state.valid_bk
    w_q_bk = state.w_q_bk
    if float(rl_cfg.adv_clip) > 0.0:
        adv_clip_f = jnp.float32(rl_cfg.adv_clip)
        adv_eff = jnp.clip(adv_eff, -adv_clip_f, adv_clip_f)

    if use_hbspo:
        dual_clipped = jnp.zeros_like(active_b)
        h_pg = _eval_hbspo_surr(ch_ratio, adv_eff, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
    elif cispo_w > 0.0:
        assert ch_logp is not None and ch_old_lp is not None
        ch_ratio_cispo = jnp.clip(ch_ratio, cispo_r_lo, cispo_r_hi)
        h_cispo = (
            lax.stop_gradient(ch_ratio_cispo)
            * (jnp.float32(1.0) + (ch_logp - lax.stop_gradient(ch_old_lp)))
            * adv_eff
        )
        if cispo_w >= 1.0:
            dual_clipped = jnp.zeros_like(active_b)
            h_pg = h_cispo
        else:
            m_uc = jnp.minimum(ch_ratio * adv_eff, ch_ratio_clip * adv_eff)
            if rl_cfg.dual_clip > 1.0:
                dual_clipped = (adv_eff < 0.0) & (m_uc < rl_cfg.dual_clip * adv_eff)
                h_dapo = jnp.where(
                    adv_eff < 0.0, jnp.maximum(m_uc, rl_cfg.dual_clip * adv_eff), m_uc
                )
            else:
                dual_clipped = jnp.zeros_like(active_b)
                h_dapo = m_uc
            h_pg = jnp.float32(1.0 - cispo_w) * h_dapo + jnp.float32(cispo_w) * h_cispo
    else:
        m_uc = jnp.minimum(ch_ratio * adv_eff, ch_ratio_clip * adv_eff)
        if rl_cfg.dual_clip > 1.0:
            dual_clipped = (adv_eff < 0.0) & (m_uc < rl_cfg.dual_clip * adv_eff)
            h_pg = jnp.where(adv_eff < 0.0, jnp.maximum(m_uc, rl_cfg.dual_clip * adv_eff), m_uc)
        else:
            dual_clipped = jnp.zeros_like(active_b)
            h_pg = m_uc

    # Wave-3 Decoupled Off-Policy PPO IS: rho_off_ch stays strictly OUTSIDE h_DAPO & h_Q
    # (never plug pi/q_beh inside h_DAPO!) so epoch-0 rare actions stay 100% unbiased.
    # Report #5 §3.3 (Thm 88): external unclipped w_traj multiplies h_pg strictly OUTSIDE
    # both PPO ratio and advantage clips, and prefix w_prefix multiplies kl_ema_b.
    w_traj_b: jax.Array | None = (
        lax.stop_gradient(si_batch.w_traj.astype(jnp.float32)) if si_batch is not None else None
    )
    w_prefix_b: jax.Array | None = (
        lax.stop_gradient(si_batch.w_prefix.astype(jnp.float32)) if si_batch is not None else None
    )
    if static_zero_alpha_q:
        pg_per_b = (
            (-w_traj_b * h_pg) if (w_traj_b is not None and w_prefix_b is not None) else (-h_pg)
        )
    elif w_traj_b is not None and w_prefix_b is not None:
        if rl_cfg.dr_control_variate:
            pg_per_b = w_traj_b * (-h_pg + ch_w_hq) - w_prefix_b * sum_pold_w_hq
        else:
            pg_per_b = -(1.0 - alpha_q) * w_traj_b * h_pg - alpha_q * w_prefix_b * sum_pold_hq
    elif rl_cfg.dr_control_variate:
        pg_per_b = -rho_off_ch * h_pg + rho_off_ch * ch_w_hq - sum_pold_w_hq
    else:
        pg_per_b = -(1.0 - alpha_q) * rho_off_ch * h_pg - alpha_q * sum_pold_hq

    # Clip-Cov (arXiv:2505.22617 Eq. 11-12): direct PG damping on top-k positive-cov decisions,
    # active even under strict 1-step on-policy ppo_epochs=1, num_minibatches=1 (theta == theta_old).
    kl_cov_pg_scale: jax.Array | None = None
    l_kl_cov = jnp.float32(0.0)
    kl_cov_loss_tel = jnp.float32(0.0)
    kl_cov_active_frac = jnp.float32(0.0)
    kl_cov_pos_cov_mean = jnp.float32(0.0)
    if use_kl_cov and kl_cov_mode_cfg == "clip_cov":
        assert ch_old_lp_cov is not None
        top_w_clip, cov_raw_clip = kl_cov_selection_weights(
            old_logp=ch_old_lp_cov,
            adv=adv_eff,
            valid_mask=active_b,
            kl_cov_frac=kl_cov_frac_cfg,
        )
        damp_coef_f = jnp.float32(min(max(kl_cov_coef_cfg, 0.0), 1.0))
        kl_cov_pg_scale = lax.stop_gradient(jnp.float32(1.0) - damp_coef_f * top_w_clip)
        pg_per_b = pg_per_b * kl_cov_pg_scale
        n_valid_clip = jnp.sum(active_b.astype(jnp.float32))
        w_sum_clip = jnp.sum(top_w_clip)
        kl_cov_active_frac = lax.stop_gradient(
            jnp.where(
                n_valid_clip > jnp.float32(0.0),
                w_sum_clip / jnp.maximum(n_valid_clip, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        kl_cov_pos_cov_mean = lax.stop_gradient(
            jnp.where(
                w_sum_clip > jnp.float32(0.0),
                jnp.sum(top_w_clip * cov_raw_clip) / jnp.maximum(w_sum_clip, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
        )

    n_act = jnp.maximum(jnp.sum(active_b.astype(jnp.float32)), 1.0)
    n_hero = jnp.maximum(jnp.sum(hero_f), jnp.float32(1.0))
    # When belief heads are disabled (skip_bh), normalize both l_pg and l_reg by active decision
    # count n_act (hero_b & lc >= 2) to eliminate lc=1 forced-turn LR jitter while keeping the
    # l_reg / l_pg equilibrium ratio (kl_ema_beta tau_eff) invariant; keep n_hero when belief
    # heads are active so league hero_frac never inflates B1/B2 balance.
    pg_denom = n_act if skip_bh else n_hero
    inv_sub_denom_b: jax.Array | None = None
    if sub_group_size is not None and int(sub_group_size) > 0 and B > int(sub_group_size):
        sg_sz = int(sub_group_size)
        if (B % sg_sz) != 0:
            raise ValueError(f"B={B} must be divisible by sub_group_size={sg_sz}")
        if not skip_bh:
            raise ValueError("sub_group_size fusion requires skip_bh=True (pg_denom == n_act)")
        n_sg = B // sg_sz
        n_act_sub = jnp.maximum(
            jnp.sum(active_b.reshape(n_sg, sg_sz).astype(jnp.float32), axis=1),
            jnp.float32(1.0),
        )
        inv_sub_denom_b = jnp.repeat(jnp.float32(1.0) / (jnp.float32(n_sg) * n_act_sub), sg_sz)
    opd_aux_extra: dict[str, jax.Array] = {}
    l_opd = jnp.float32(0.0)
    kl_ema_opd_scale: jax.Array | float = 1.0

    def _pg_logits_loss(z_bk: jax.Array, pg_scale_b: jax.Array) -> jax.Array:
        assert (
            valid_bk is not None
            and old_lp_bk is not None
            and p_old_bk is not None
            and a_q_bk is not None
            and w_q_bk is not None
            and ch_mask is not None
        )
        m_z = jnp.where(valid_bk, z_bk, -1.0e30)
        lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), -1.0e30)
        rat_z = jnp.exp(jnp.clip(lp_z - old_lp_bk, -20.0, 20.0))
        r_lo_sg_l = lax.stop_gradient(r_lo)
        r_hi_sg_l = lax.stop_gradient(r_hi)
        rat_c_z = jnp.clip(rat_z, r_lo_sg_l, r_hi_sg_l)
        ch_rat_z = jnp.sum(jnp.where(ch_mask, rat_z, 0.0), axis=-1)
        ch_rat_c_z = jnp.sum(jnp.where(ch_mask, rat_c_z, 0.0), axis=-1)
        adv_eff_sg_l = lax.stop_gradient(adv_eff)
        w_q_bk_sg_l = lax.stop_gradient(w_q_bk)
        rho_off_sg_l = lax.stop_gradient(rho_off_ch)
        alpha_q_sg_l = lax.stop_gradient(alpha_q)
        a_q_sg_l = lax.stop_gradient(a_q_bk)
        p_old_sg_l = lax.stop_gradient(p_old_bk)
        pg_scale_sg_l = lax.stop_gradient(pg_scale_b)
        pg_denom_sg_l = lax.stop_gradient(pg_denom)
        if use_hbspo:
            hq_z = _eval_hbspo_surr(rat_z, a_q_sg_l, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
            h_pg_z = _eval_hbspo_surr(
                ch_rat_z, adv_eff_sg_l, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max
            )
        elif cispo_w > 0.0:
            cispo_r_lo_sg_l = lax.stop_gradient(cispo_r_lo)
            cispo_r_hi_sg_l = lax.stop_gradient(cispo_r_hi)
            old_fin_z = valid_bk & jnp.isfinite(old_lp_bk)
            safe_lp_z = jnp.where(old_fin_z, lp_z, jnp.float32(0.0))
            safe_old_lp_z = jnp.where(old_fin_z, old_lp_bk, jnp.float32(0.0))
            hq_cispo_z = jnp.where(
                old_fin_z,
                lax.stop_gradient(jnp.clip(rat_z, cispo_r_lo_sg_l, cispo_r_hi_sg_l))
                * (jnp.float32(1.0) + (safe_lp_z - lax.stop_gradient(safe_old_lp_z)))
                * a_q_sg_l,
                jnp.float32(0.0),
            )
            ch_act_fin_z = ch_mask & old_fin_z & active_b[:, None]
            ch_lp_z = jnp.sum(jnp.where(ch_act_fin_z, safe_lp_z, jnp.float32(0.0)), axis=-1)
            ch_old_lp_z = jnp.sum(jnp.where(ch_act_fin_z, safe_old_lp_z, jnp.float32(0.0)), axis=-1)
            h_cispo_z = (
                lax.stop_gradient(jnp.clip(ch_rat_z, cispo_r_lo_sg_l, cispo_r_hi_sg_l))
                * (jnp.float32(1.0) + (ch_lp_z - lax.stop_gradient(ch_old_lp_z)))
                * adv_eff_sg_l
            )
            if cispo_w >= 1.0:
                hq_z = hq_cispo_z
                h_pg_z = h_cispo_z
            else:
                hq_ppo_z, _ = _eval_ppo_surr(rat_z, rat_c_z, a_q_sg_l, rl_cfg.dual_clip)
                m_uc_z = jnp.minimum(ch_rat_z * adv_eff_sg_l, ch_rat_c_z * adv_eff_sg_l)
                if rl_cfg.dual_clip > 1.0:
                    h_dapo_z = jnp.where(
                        adv_eff_sg_l < 0.0,
                        jnp.maximum(m_uc_z, rl_cfg.dual_clip * adv_eff_sg_l),
                        m_uc_z,
                    )
                else:
                    h_dapo_z = m_uc_z
                hq_z = jnp.float32(1.0 - cispo_w) * hq_ppo_z + jnp.float32(cispo_w) * hq_cispo_z
                h_pg_z = jnp.float32(1.0 - cispo_w) * h_dapo_z + jnp.float32(cispo_w) * h_cispo_z
        else:
            hq_z, _ = _eval_ppo_surr(rat_z, rat_c_z, a_q_sg_l, rl_cfg.dual_clip)
            m_uc_z = jnp.minimum(ch_rat_z * adv_eff_sg_l, ch_rat_c_z * adv_eff_sg_l)
            if rl_cfg.dual_clip > 1.0:
                h_pg_z = jnp.where(
                    adv_eff_sg_l < 0.0,
                    jnp.maximum(m_uc_z, rl_cfg.dual_clip * adv_eff_sg_l),
                    m_uc_z,
                )
            else:
                h_pg_z = m_uc_z
        if w_traj_b is not None and w_prefix_b is not None:
            if rl_cfg.dr_control_variate:
                sum_pold_w_hq_z = jnp.sum(
                    jnp.where(valid_bk, p_old_sg_l * w_q_bk_sg_l * hq_z, 0.0), axis=-1
                )
                ch_w_hq_z = jnp.sum(jnp.where(ch_mask, w_q_bk_sg_l * hq_z, 0.0), axis=-1)
                pg_b_z = w_traj_b * (-h_pg_z + ch_w_hq_z) - w_prefix_b * sum_pold_w_hq_z
            else:
                sum_pold_hq_z = jnp.sum(jnp.where(valid_bk, p_old_sg_l * hq_z, 0.0), axis=-1)
                pg_b_z = (
                    -(1.0 - alpha_q_sg_l) * w_traj_b * h_pg_z
                    - alpha_q_sg_l * w_prefix_b * sum_pold_hq_z
                )
        elif rl_cfg.dr_control_variate:
            sum_pold_w_hq_z = jnp.sum(
                jnp.where(valid_bk, p_old_sg_l * w_q_bk_sg_l * hq_z, 0.0), axis=-1
            )
            ch_w_hq_z = jnp.sum(jnp.where(ch_mask, w_q_bk_sg_l * hq_z, 0.0), axis=-1)
            pg_b_z = -rho_off_sg_l * h_pg_z + rho_off_sg_l * ch_w_hq_z - sum_pold_w_hq_z
        else:
            sum_pold_hq_z = jnp.sum(jnp.where(valid_bk, p_old_sg_l * hq_z, 0.0), axis=-1)
            pg_b_z = -(1.0 - alpha_q_sg_l) * rho_off_sg_l * h_pg_z - alpha_q_sg_l * sum_pold_hq_z
        if kl_cov_pg_scale is not None:
            pg_b_z = pg_b_z * kl_cov_pg_scale
        return jnp.sum(pg_scale_sg_l * pg_b_z) / pg_denom_sg_l

    cached_g_pg_sq: jax.Array | None = None
    pg_row_scale: jax.Array = active_b.astype(jnp.float32)

    state.adv_eff = adv_eff
    state.dual_clipped = dual_clipped
    state.h_pg = h_pg
    state.w_traj_b = w_traj_b
    state.w_prefix_b = w_prefix_b
    state.pg_per_b = pg_per_b
    state.kl_cov_pg_scale = kl_cov_pg_scale
    state.l_kl_cov = l_kl_cov
    state.kl_cov_loss_tel = kl_cov_loss_tel
    state.kl_cov_active_frac = kl_cov_active_frac
    state.kl_cov_pos_cov_mean = kl_cov_pos_cov_mean
    state.n_act = n_act
    state.n_hero = n_hero
    state.pg_denom = pg_denom
    state.inv_sub_denom_b = inv_sub_denom_b
    state.opd_aux_extra = opd_aux_extra
    state.l_opd = l_opd
    state.kl_ema_opd_scale = kl_ema_opd_scale
    state._pg_logits_loss = _pg_logits_loss
    state.cached_g_pg_sq = cached_g_pg_sq
    state.pg_row_scale = pg_row_scale
    return state
