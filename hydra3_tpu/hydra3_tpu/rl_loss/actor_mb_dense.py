"""Dense actor-loss branch for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .actor_mb_common import ActorMbState
from .ppo_aux import (
    _conditional_riichi_dama_fkl_dense,
    _eval_hbspo_surr,
    _eval_ppo_surr,
)


def actor_mb_dense(state: ActorMbState) -> ActorMbState:
    B = state.B
    a_q_bk = state.a_q_bk
    a_td = state.a_td
    active_b = state.active_b
    alpha_q = state.alpha_q
    cand_offsets = state.cand_offsets
    ch_local = state.ch_local
    ch_mask = state.ch_mask
    chosen_flat = state.chosen_flat
    chosen_local = state.chosen_local
    cispo_r_hi = state.cispo_r_hi
    cispo_r_lo = state.cispo_r_lo
    cispo_w = state.cispo_w
    cstar_cat = state.cstar_cat
    dama_yaku_live_34 = state.dama_yaku_live_34
    desc_bk = state.desc_bk
    desc_i8 = state.desc_i8
    dr_p_gate_p0 = state.dr_p_gate_p0
    ema_logp = state.ema_logp
    ema_lp_bk = state.ema_lp_bk
    flat_src = state.flat_src
    hbspo_eps_hi = state.hbspo_eps_hi
    hbspo_eps_lo = state.hbspo_eps_lo
    hbspo_r_max = state.hbspo_r_max
    inv_adv_scale = state.inv_adv_scale
    is_on_policy_ep0 = state.is_on_policy_ep0
    kl_cov_mode_cfg = state.kl_cov_mode_cfg
    kuba_is_static = state.kuba_is_static
    legal_counts = state.legal_counts
    logits_bk = state.logits_bk
    logp_bk = state.logp_bk
    old_logp = state.old_logp
    old_lp_bk = state.old_lp_bk
    out = state.out
    p_dama_tgt = state.p_dama_tgt
    p_old_bk = state.p_old_bk
    phi_bk = state.phi_bk
    pi_bk = state.pi_bk
    q_beh_bk = state.q_beh_bk
    q_priv = state.q_priv
    q_sg_bk = state.q_sg_bk
    r_hi = state.r_hi
    r_lo = state.r_lo
    rd_one_sided = state.rd_one_sided
    rl_cfg = state.rl_cfg
    static_zero_alpha_q = state.static_zero_alpha_q
    use_cstar_w = state.use_cstar_w
    use_fwd_unif = state.use_fwd_unif
    use_hbspo = state.use_hbspo
    use_kl_cov = state.use_kl_cov
    use_kl_ema = state.use_kl_ema
    use_kuba = state.use_kuba
    use_rd_fkl = state.use_rd_fkl
    use_vr_baseline = state.use_vr_baseline
    v_exp_old = state.v_exp_old
    valid_bk = state.valid_bk
    w_q_bk = state.w_q_bk
    want_spread_mask = state.want_spread_mask
    z_old = state.z_old
    ch_logp = state.ch_logp
    ch_old_lp = state.ch_old_lp
    ch_old_lp_cov = state.ch_old_lp_cov
    kl_cov_target_b = state.kl_cov_target_b
    kl_rd_b = state.kl_rd_b
    rd_active_b = state.rd_active_b
    s_spread = state.s_spread
    _cstar_dense = state._cstar_dense
    # Zero-segment_sum dense [B, 32] actor loss (eliminates 11 VPU scatter reductions!)
    K_MAX = 32
    slot_k = jnp.arange(K_MAX, dtype=jnp.int32)[None, :]
    lc_i32 = legal_counts.astype(jnp.int32)[:, None]
    valid_bk = slot_k < lc_i32
    flat_src = None
    if (
        desc_bk is None
        or old_logp.ndim != 2
        or (ema_logp is not None and ema_logp.ndim != 2)
        or ((not static_zero_alpha_q) and q_priv.ndim != 2)
        or (q_beh_bk is not None and q_beh_bk.ndim != 2)
    ):
        assert desc_i8 is not None and cand_offsets is not None
        TC = desc_i8.shape[0]
        offs_i32 = cand_offsets.astype(jnp.int32)[:, None]
        flat_src = jnp.where(valid_bk, jnp.minimum(offs_i32 + slot_k, TC - 1), 0)

    logits_bk = out.action_logits  # [B, 32] f32 directly (no [B,32]->[TC] scatter!)
    masked_logits = jnp.where(valid_bk, logits_bk, -1.0e30)
    logp_bk = jnp.where(valid_bk, jax.nn.log_softmax(masked_logits, axis=-1), -1.0e30)
    pi_bk = jnp.where(valid_bk, jnp.exp(logp_bk), 0.0)

    old_lp_bk = (
        lax.stop_gradient(old_logp.astype(jnp.float32))
        if old_logp.ndim == 2
        else lax.stop_gradient(old_logp.astype(jnp.float32))[flat_src]
    )
    ema_lp_bk = (
        None
        if ema_logp is None
        else (
            lax.stop_gradient(ema_logp.astype(jnp.float32))
            if ema_logp.ndim == 2
            else lax.stop_gradient(ema_logp.astype(jnp.float32))[flat_src]
        )
    )
    if desc_bk is not None:
        kind_bk = desc_bk[:, :, 1].astype(jnp.int32)
        face_bk = desc_bk[:, :, 3].astype(jnp.int32)
        decl_rii_bk = desc_bk[:, :, 6].astype(jnp.int32)
    else:
        assert desc_i8 is not None and flat_src is not None
        kind_bk = desc_i8[flat_src, 1].astype(jnp.int32)
        face_bk = desc_i8[flat_src, 3].astype(jnp.int32)
        decl_rii_bk = desc_i8[flat_src, 6].astype(jnp.int32)
    has_win = jnp.any(valid_bk & ((kind_bk == 9) | (kind_bk == 10)), axis=-1)
    has_riichi = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
    has_meld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
    has_disc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
    cat = jnp.where(has_riichi, 1, jnp.where(has_meld, 2, jnp.where(has_disc, 0, 3)))
    if use_rd_fkl:
        kl_rd_b, rd_active_b = _conditional_riichi_dama_fkl_dense(
            logits_bk,
            valid_bk,
            kind_bk,
            face_bk,
            decl_rii_bk,
            has_win,
            p_dama_tgt,
            dama_yaku_live_34=dama_yaku_live_34,
            one_sided=rd_one_sided,
        )

    if chosen_local is not None:
        ch_local = jnp.clip(chosen_local.astype(jnp.int32), 0, K_MAX - 1)
    else:
        assert chosen_flat is not None and cand_offsets is not None
        ch_local = jnp.clip(
            chosen_flat.astype(jnp.int32) - cand_offsets.astype(jnp.int32), 0, K_MAX - 1
        )
    ch_mask = jnp.arange(K_MAX, dtype=jnp.int32)[None, :] == ch_local[:, None]

    if static_zero_alpha_q:
        adv_unscaled = a_td
        adv_eff = lax.stop_gradient(a_td * inv_adv_scale)
        ch_lp_raw = jnp.sum(jnp.where(ch_mask, logp_bk, jnp.float32(0.0)), axis=-1)
        ch_old_raw = jnp.sum(jnp.where(ch_mask, old_lp_bk, jnp.float32(0.0)), axis=-1)
        ch_ratio = jnp.exp(jnp.clip(ch_lp_raw - ch_old_raw, -20.0, 20.0))
        ch_ratio_clip = jnp.clip(ch_ratio, r_lo, r_hi)
        if cispo_w > 0.0:
            ch_fin_s = jnp.isfinite(ch_old_raw) & active_b
            ch_logp = jnp.where(ch_fin_s, ch_lp_raw, jnp.float32(0.0))
            ch_old_lp = jnp.where(ch_fin_s, ch_old_raw, jnp.float32(0.0))
        rho_off_ch = jnp.ones((B,), dtype=jnp.float32)
        sum_pold_hq = jnp.zeros((B,), dtype=jnp.float32)
        sum_pold_w_hq = jnp.zeros((B,), dtype=jnp.float32)
        ch_w_hq = jnp.zeros((B,), dtype=jnp.float32)
    else:
        q_sg_bk = (
            lax.stop_gradient(q_priv.astype(jnp.float32))
            if q_priv.ndim == 2
            else lax.stop_gradient(q_priv.astype(jnp.float32))[flat_src]
        )
        p_old_raw_bk = jnp.where(valid_bk, jnp.exp(old_lp_bk), 0.0)
        z_old = jnp.sum(p_old_raw_bk, axis=-1)
        p_old_bk = jnp.where(
            valid_bk,
            jnp.where(
                z_old[:, None] > 1.0e-7,
                p_old_raw_bk / jnp.maximum(z_old[:, None], 1.0e-30),
                p_old_raw_bk,
            ),
            0.0,
        )
        v_exp_old = jnp.sum(p_old_bk * q_sg_bk, axis=-1)

        if use_vr_baseline:
            pi_b_bk = lax.stop_gradient(pi_bk) if rl_cfg.live_vpi else p_old_bk
            e1 = jnp.sum(jnp.where(valid_bk, pi_b_bk * q_sg_bk, 0.0), axis=-1)
            if use_kuba:
                pi_b2 = pi_b_bk * pi_b_bk
                s2 = jnp.sum(jnp.where(valid_bk, pi_b2, 0.0), axis=-1)
                e2 = jnp.sum(jnp.where(valid_bk, pi_b2 * q_sg_bk, 0.0), axis=-1)
                one_m_s2 = 1.0 - s2
                b_kuba = jnp.where(
                    one_m_s2 > 1.0e-4,
                    ((1.0 + s2) * e1 - 2.0 * e2) / jnp.maximum(one_m_s2, 1.0e-4),
                    e1,
                )
                b_base = b_kuba if kuba_is_static else jnp.where(is_on_policy_ep0, b_kuba, e1)
            else:
                b_base = e1
            b_base = lax.stop_gradient(b_base)
            adv_unscaled = lax.stop_gradient(a_td + (v_exp_old - b_base))
            adv_eff = lax.stop_gradient(adv_unscaled * inv_adv_scale)
        else:
            b_base = v_exp_old
            adv_unscaled = a_td
            adv_eff = lax.stop_gradient(a_td * inv_adv_scale)

        if want_spread_mask:
            dq_old_bk = jnp.where(valid_bk, q_sg_bk - v_exp_old[:, None], 0.0)
            s_spread = lax.stop_gradient(
                jnp.sqrt(jnp.maximum(jnp.sum(p_old_bk * dq_old_bk * dq_old_bk, axis=-1), 0.0))
            )

        w_q_b: jax.Array = (
            jnp.minimum(alpha_q, lax.stop_gradient(cstar_cat.astype(jnp.float32))[cat])
            if use_cstar_w
            else alpha_q
        )
        phi_bk = (
            lax.stop_gradient(jnp.minimum(jnp.float32(1.0), p_old_bk / jnp.float32(dr_p_gate_p0)))
            if dr_p_gate_p0 > 0.0
            else jnp.ones_like(p_old_bk)
        )
        w_q_b_arr = lax.stop_gradient(jnp.asarray(w_q_b, dtype=jnp.float32))
        w_q_bk = (w_q_b_arr[:, None] if w_q_b_arr.ndim == 1 else w_q_b_arr) * phi_bk

        ratio_bk = jnp.exp(jnp.clip(logp_bk - old_lp_bk, -20.0, 20.0))
        ratio_clip_bk = jnp.clip(ratio_bk, r_lo, r_hi)
        a_q_raw_bk = jnp.clip(
            (q_sg_bk - b_base[:, None]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
        )
        if use_cstar_w:
            a_q_bk = jnp.where((w_q_b > 0.0)[:, None], a_q_raw_bk, 0.0)
        else:
            a_q_bk = jnp.where(alpha_q > 0.0, a_q_raw_bk, 0.0)
        safe_lp_bk: jax.Array | None = None
        safe_old_lp_bk: jax.Array | None = None
        old_fin_bk: jax.Array | None = None
        if use_hbspo:
            h_q_bk = _eval_hbspo_surr(ratio_bk, a_q_bk, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
        elif cispo_w > 0.0:
            old_fin_bk = valid_bk & jnp.isfinite(old_lp_bk)
            safe_lp_bk = jnp.where(old_fin_bk, logp_bk, jnp.float32(0.0))
            safe_old_lp_bk = jnp.where(old_fin_bk, old_lp_bk, jnp.float32(0.0))
            h_q_cispo_bk = jnp.where(
                old_fin_bk,
                lax.stop_gradient(jnp.clip(ratio_bk, cispo_r_lo, cispo_r_hi))
                * (jnp.float32(1.0) + (safe_lp_bk - lax.stop_gradient(safe_old_lp_bk)))
                * a_q_bk,
                jnp.float32(0.0),
            )
            if cispo_w >= 1.0:
                h_q_bk = h_q_cispo_bk
            else:
                h_q_ppo_bk, _ = _eval_ppo_surr(ratio_bk, ratio_clip_bk, a_q_bk, rl_cfg.dual_clip)
                h_q_bk = (
                    jnp.float32(1.0 - cispo_w) * h_q_ppo_bk + jnp.float32(cispo_w) * h_q_cispo_bk
                )
        else:
            h_q_bk, _ = _eval_ppo_surr(ratio_bk, ratio_clip_bk, a_q_bk, rl_cfg.dual_clip)
        sum_pold_hq = jnp.sum(jnp.where(valid_bk, p_old_bk * h_q_bk, 0.0), axis=-1)
        sum_pold_w_hq = jnp.sum(jnp.where(valid_bk, p_old_bk * w_q_bk * h_q_bk, 0.0), axis=-1)
        ch_ratio = jnp.sum(jnp.where(ch_mask, ratio_bk, 0.0), axis=-1)
        ch_ratio_clip = jnp.sum(jnp.where(ch_mask, ratio_clip_bk, 0.0), axis=-1)
        ch_w_hq = jnp.sum(jnp.where(ch_mask, w_q_bk * h_q_bk, 0.0), axis=-1)
        if cispo_w > 0.0:
            assert safe_lp_bk is not None and safe_old_lp_bk is not None and old_fin_bk is not None
            ch_act_fin_bk = ch_mask & old_fin_bk & active_b[:, None]
            ch_logp = jnp.sum(jnp.where(ch_act_fin_bk, safe_lp_bk, jnp.float32(0.0)), axis=-1)
            ch_old_lp = jnp.sum(jnp.where(ch_act_fin_bk, safe_old_lp_bk, jnp.float32(0.0)), axis=-1)
        if q_beh_bk is not None:
            q_beh_f = (
                lax.stop_gradient(q_beh_bk.astype(jnp.float32))
                if q_beh_bk.ndim == 2
                else lax.stop_gradient(q_beh_bk.astype(jnp.float32))[flat_src]
            )
            ch_p_old = jnp.sum(jnp.where(ch_mask, p_old_bk, 0.0), axis=-1)
            ch_q_beh = jnp.sum(jnp.where(ch_mask, q_beh_f, 0.0), axis=-1)
            rho_off_ch = lax.stop_gradient(
                jnp.clip(ch_p_old / jnp.maximum(ch_q_beh, jnp.float32(1.0e-6)), 0.0, 2.0)
            )
        else:
            rho_off_ch = jnp.ones((B,), dtype=jnp.float32)

    neg_ent_b = jnp.sum(jnp.where(valid_bk, pi_bk * logp_bk, 0.0), axis=-1)
    if use_fwd_unif:
        n_leg_bk = jnp.maximum(jnp.sum(valid_bk.astype(jnp.float32), axis=-1), 1.0)
        kl_unif_fwd_b = -jnp.sum(jnp.where(valid_bk, logp_bk, 0.0), axis=-1) / n_leg_bk - jnp.log(
            n_leg_bk
        )
    else:
        kl_unif_fwd_b = jnp.zeros((B,), dtype=jnp.float32)
    if use_kl_ema:
        assert ema_lp_bk is not None
        if rl_cfg.kl_ema_forward:
            p_ema_raw_bk = jnp.where(valid_bk, jnp.exp(ema_lp_bk), 0.0)
            z_ema = jnp.sum(p_ema_raw_bk, axis=-1, keepdims=True)
            p_ema_bk = jnp.where(
                valid_bk & (z_ema > 1.0e-7),
                p_ema_raw_bk / jnp.maximum(z_ema, 1.0e-30),
                0.0,
            )
            kl_ema_b = jnp.sum(jnp.where(valid_bk, p_ema_bk * (ema_lp_bk - logp_bk), 0.0), axis=-1)
        else:
            kl_ema_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - ema_lp_bk), 0.0), axis=-1)
    else:
        kl_ema_b = jnp.zeros((B,), dtype=jnp.float32)
    kl_old_b = jnp.sum(jnp.where(valid_bk, pi_bk * (logp_bk - old_lp_bk), 0.0), axis=-1)
    if use_kl_cov:
        assert p_old_bk is not None and z_old is not None
        log_z_old_bk = jnp.where(
            z_old[:, None] > jnp.float32(1.0e-7),
            jnp.log(jnp.maximum(z_old[:, None], jnp.float32(1.0e-30))),
            jnp.float32(0.0),
        )
        ch_old_lp_cov = jnp.sum(
            jnp.where(valid_bk & ch_mask, old_lp_bk - log_z_old_bk, jnp.float32(0.0)),
            axis=-1,
        )
        if kl_cov_mode_cfg == "old":
            pos_old_bk = valid_bk & (p_old_bk > jnp.float32(0.0))
            old_lp_kl_bk = jnp.where(pos_old_bk, old_lp_bk - log_z_old_bk, jnp.float32(0.0))
            logp_kl_bk = jnp.where(pos_old_bk, logp_bk, jnp.float32(0.0))
            kl_cov_target_b = jnp.sum(
                jnp.where(
                    pos_old_bk,
                    p_old_bk * (old_lp_kl_bk - logp_kl_bk),
                    jnp.float32(0.0),
                ),
                axis=-1,
            )
        elif kl_cov_mode_cfg == "ema":
            assert ema_lp_bk is not None
            p_ema_raw_cov = jnp.where(valid_bk, jnp.exp(ema_lp_bk), jnp.float32(0.0))
            z_ema_cov = jnp.sum(p_ema_raw_cov, axis=-1, keepdims=True)
            p_ema_cov = jnp.where(
                valid_bk & (z_ema_cov > jnp.float32(1.0e-7)),
                p_ema_raw_cov / jnp.maximum(z_ema_cov, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
            log_z_ema_bk = jnp.where(
                z_ema_cov > jnp.float32(1.0e-7),
                jnp.log(jnp.maximum(z_ema_cov, jnp.float32(1.0e-30))),
                jnp.float32(0.0),
            )
            pos_ema_bk = valid_bk & (p_ema_cov > jnp.float32(0.0))
            ema_lp_kl_bk = jnp.where(pos_ema_bk, ema_lp_bk - log_z_ema_bk, jnp.float32(0.0))
            logp_ema_kl_bk = jnp.where(pos_ema_bk, logp_bk, jnp.float32(0.0))
            kl_cov_target_b = jnp.sum(
                jnp.where(
                    pos_ema_bk,
                    p_ema_cov * (ema_lp_kl_bk - logp_ema_kl_bk),
                    jnp.float32(0.0),
                ),
                axis=-1,
            )
    if not static_zero_alpha_q:
        assert (
            q_sg_bk is not None
            and p_old_bk is not None
            and v_exp_old is not None
            and phi_bk is not None
        )
        a_q_onpol_bk = jnp.clip(
            (q_sg_bk - v_exp_old[:, None]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
        )
        if dr_p_gate_p0 > 0.0:
            a_q_onpol_bk = a_q_onpol_bk * phi_bk
        _cstar_dense = (ch_mask, valid_bk, a_q_onpol_bk, p_old_bk)

    state.valid_bk = valid_bk
    state.flat_src = flat_src
    state.logits_bk = logits_bk
    state.logp_bk = logp_bk
    state.pi_bk = pi_bk
    state.old_lp_bk = old_lp_bk
    state.ema_lp_bk = ema_lp_bk
    state.has_win = has_win
    state.cat = cat
    state.kl_rd_b = kl_rd_b
    state.rd_active_b = rd_active_b
    state.ch_local = ch_local
    state.ch_mask = ch_mask
    state.adv_unscaled = adv_unscaled
    state.adv_eff = adv_eff
    state.ch_ratio = ch_ratio
    state.ch_ratio_clip = ch_ratio_clip
    state.ch_w_hq = ch_w_hq
    state.ch_logp = ch_logp
    state.ch_old_lp = ch_old_lp
    state.rho_off_ch = rho_off_ch
    state.q_sg_bk = q_sg_bk
    state.z_old = z_old
    state.p_old_bk = p_old_bk
    state.v_exp_old = v_exp_old
    state.s_spread = s_spread
    state.phi_bk = phi_bk
    state.w_q_bk = w_q_bk
    state.a_q_bk = a_q_bk
    state.sum_pold_hq = sum_pold_hq
    state.sum_pold_w_hq = sum_pold_w_hq
    state.neg_ent_b = neg_ent_b
    state.kl_unif_fwd_b = kl_unif_fwd_b
    state.kl_ema_b = kl_ema_b
    state.kl_old_b = kl_old_b
    state.ch_old_lp_cov = ch_old_lp_cov
    state.kl_cov_target_b = kl_cov_target_b
    state._cstar_dense = _cstar_dense
    return state
