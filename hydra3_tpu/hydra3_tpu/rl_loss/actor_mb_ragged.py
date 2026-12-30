"""Ragged actor-loss branch for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .actor_mb_common import ActorMbState
from .ppo_aux import (
    _classify_decisions,
    _conditional_riichi_dama_fkl_ragged,
    _eval_hbspo_surr,
    _eval_ppo_surr,
)
from .segment_ops import segment_log_softmax


def actor_mb_ragged(state: ActorMbState) -> ActorMbState:
    B = state.B
    a_td = state.a_td
    active_b = state.active_b
    alpha_q = state.alpha_q
    cand_game_id = state.cand_game_id
    chosen_flat = state.chosen_flat
    cispo_r_hi = state.cispo_r_hi
    cispo_r_lo = state.cispo_r_lo
    cispo_w = state.cispo_w
    cstar_cat = state.cstar_cat
    dama_yaku_live_34 = state.dama_yaku_live_34
    desc_i8 = state.desc_i8
    dr_p_gate_p0 = state.dr_p_gate_p0
    ema_logp = state.ema_logp
    hbspo_eps_hi = state.hbspo_eps_hi
    hbspo_eps_lo = state.hbspo_eps_lo
    hbspo_r_max = state.hbspo_r_max
    inv_adv_scale = state.inv_adv_scale
    is_on_policy_ep0 = state.is_on_policy_ep0
    kl_cov_mode_cfg = state.kl_cov_mode_cfg
    kuba_is_static = state.kuba_is_static
    old_logp = state.old_logp
    out = state.out
    p_dama_tgt = state.p_dama_tgt
    q_beh_bk = state.q_beh_bk
    q_priv = state.q_priv
    r_hi = state.r_hi
    r_lo = state.r_lo
    rd_one_sided = state.rd_one_sided
    rl_cfg = state.rl_cfg
    use_cstar_w = state.use_cstar_w
    use_fwd_unif = state.use_fwd_unif
    use_hbspo = state.use_hbspo
    use_kl_cov = state.use_kl_cov
    use_kl_ema = state.use_kl_ema
    use_kuba = state.use_kuba
    use_rd_fkl = state.use_rd_fkl
    use_vr_baseline = state.use_vr_baseline
    v_exp_old = state.v_exp_old
    valid_c = state.valid_c
    want_spread_mask = state.want_spread_mask
    z_old = state.z_old
    ch_logp = state.ch_logp
    ch_old_lp = state.ch_old_lp
    ch_old_lp_cov = state.ch_old_lp_cov
    kl_cov_target_b = state.kl_cov_target_b
    kl_rd_b = state.kl_rd_b
    rd_active_b = state.rd_active_b
    s_spread = state.s_spread
    assert desc_i8 is not None and cand_game_id is not None and chosen_flat is not None
    g = cand_game_id.astype(jnp.int32)
    g_safe = jnp.minimum(g, B - 1)
    valid_c = g < B
    active_c = valid_c & active_b[g_safe]

    logp, pi = segment_log_softmax(out.action_logits, g, B)
    old_lp = lax.stop_gradient(old_logp.astype(jnp.float32))
    ema_lp_sg = None if ema_logp is None else lax.stop_gradient(ema_logp.astype(jnp.float32))
    p_old_raw = jnp.where(valid_c, jnp.exp(old_lp), 0.0)
    z_old = jax.ops.segment_sum(p_old_raw, g, num_segments=B + 1)[:B]
    z_old_g = z_old[g_safe]
    p_old = jnp.where(
        valid_c,
        jnp.where(z_old_g > 1.0e-7, p_old_raw / jnp.maximum(z_old_g, 1.0e-30), p_old_raw),
        0.0,
    )
    q_sg = lax.stop_gradient(q_priv.astype(jnp.float32))
    v_exp_old = jax.ops.segment_sum(p_old * q_sg, g, num_segments=B + 1)[:B]

    has_win, cat = _classify_decisions(desc_i8, g, B)
    if use_rd_fkl:
        kl_rd_b, rd_active_b = _conditional_riichi_dama_fkl_ragged(
            out.action_logits,
            valid_c,
            g,
            g_safe,
            desc_i8,
            has_win,
            B,
            p_dama_tgt,
            dama_yaku_live_34=dama_yaku_live_34,
            one_sided=rd_one_sided,
        )

    if use_vr_baseline:
        pi_b = lax.stop_gradient(jnp.where(valid_c, pi, 0.0)) if rl_cfg.live_vpi else p_old
        e1 = jax.ops.segment_sum(jnp.where(valid_c, pi_b * q_sg, 0.0), g, num_segments=B + 1)[:B]
        if use_kuba:
            pi_b2 = pi_b * pi_b
            s2 = jax.ops.segment_sum(jnp.where(valid_c, pi_b2, 0.0), g, num_segments=B + 1)[:B]
            e2 = jax.ops.segment_sum(jnp.where(valid_c, pi_b2 * q_sg, 0.0), g, num_segments=B + 1)[
                :B
            ]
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
        dq_old = jnp.where(valid_c, q_sg - v_exp_old[g_safe], 0.0)
        var_old = jax.ops.segment_sum(p_old * dq_old * dq_old, g, num_segments=B + 1)[:B]
        s_spread = lax.stop_gradient(jnp.sqrt(jnp.maximum(var_old, 0.0)))

    w_q_b = (
        jnp.minimum(alpha_q, lax.stop_gradient(cstar_cat.astype(jnp.float32))[cat])
        if use_cstar_w
        else alpha_q
    )
    phi_c = (
        lax.stop_gradient(jnp.minimum(jnp.float32(1.0), p_old / jnp.float32(dr_p_gate_p0)))
        if dr_p_gate_p0 > 0.0
        else jnp.ones_like(p_old)
    )
    w_q_b_arr = lax.stop_gradient(jnp.asarray(w_q_b, dtype=jnp.float32))
    w_q_c = (w_q_b_arr[g_safe] if w_q_b_arr.ndim == 1 else w_q_b_arr) * phi_c

    ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
    ratio_clip = jnp.clip(ratio, r_lo, r_hi)

    a_q_raw = jnp.clip((q_sg - b_base[g_safe]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip)
    if use_cstar_w:
        a_q = jnp.where(w_q_b[g_safe] > 0.0, a_q_raw, 0.0)
    else:
        a_q = jnp.where(alpha_q > 0.0, a_q_raw, 0.0)
    safe_lp_c: jax.Array | None = None
    safe_old_lp_c: jax.Array | None = None
    old_fin_c: jax.Array | None = None
    if use_hbspo:
        h_q = _eval_hbspo_surr(ratio, a_q, hbspo_eps_lo, hbspo_eps_hi, hbspo_r_max)
    elif cispo_w > 0.0:
        old_fin_c = valid_c & jnp.isfinite(old_lp)
        safe_lp_c = jnp.where(old_fin_c, logp, jnp.float32(0.0))
        safe_old_lp_c = jnp.where(old_fin_c, old_lp, jnp.float32(0.0))
        h_q_cispo = jnp.where(
            old_fin_c,
            lax.stop_gradient(jnp.clip(ratio, cispo_r_lo, cispo_r_hi))
            * (jnp.float32(1.0) + (safe_lp_c - lax.stop_gradient(safe_old_lp_c)))
            * a_q,
            jnp.float32(0.0),
        )
        if cispo_w >= 1.0:
            h_q = h_q_cispo
        else:
            h_q_ppo, _ = _eval_ppo_surr(ratio, ratio_clip, a_q, rl_cfg.dual_clip)
            h_q = jnp.float32(1.0 - cispo_w) * h_q_ppo + jnp.float32(cispo_w) * h_q_cispo
    else:
        h_q, _ = _eval_ppo_surr(ratio, ratio_clip, a_q, rl_cfg.dual_clip)
    sum_pold_hq = jax.ops.segment_sum(jnp.where(active_c, p_old * h_q, 0.0), g, num_segments=B + 1)[
        :B
    ]
    sum_pold_w_hq = jax.ops.segment_sum(
        jnp.where(active_c, p_old * w_q_c * h_q, 0.0), g, num_segments=B + 1
    )[:B]

    ch_ratio = ratio[chosen_flat]
    ch_ratio_clip = ratio_clip[chosen_flat]
    ch_w_hq = (w_q_c * h_q)[chosen_flat]
    if cispo_w > 0.0:
        assert safe_lp_c is not None and safe_old_lp_c is not None and old_fin_c is not None
        ch_flat_safe_c = jnp.clip(chosen_flat.astype(jnp.int32), 0, max(logp.shape[0] - 1, 0))
        ch_act_fin_c = active_b & old_fin_c[ch_flat_safe_c]
        ch_logp = jnp.where(ch_act_fin_c, safe_lp_c[ch_flat_safe_c], jnp.float32(0.0))
        ch_old_lp = jnp.where(ch_act_fin_c, safe_old_lp_c[ch_flat_safe_c], jnp.float32(0.0))
    if q_beh_bk is not None:
        q_beh_c = lax.stop_gradient(q_beh_bk.astype(jnp.float32))
        ch_p_old = p_old[chosen_flat]
        ch_q_beh = q_beh_c[chosen_flat]
        rho_off_ch = lax.stop_gradient(
            jnp.clip(ch_p_old / jnp.maximum(ch_q_beh, jnp.float32(1.0e-6)), 0.0, 2.0)
        )
    else:
        rho_off_ch = jnp.ones((B,), dtype=jnp.float32)

    neg_ent_b = jax.ops.segment_sum(jnp.where(active_c, pi * logp, 0.0), g, num_segments=B + 1)[:B]
    if use_fwd_unif:
        n_leg_r = jnp.maximum(
            jax.ops.segment_sum(valid_c.astype(jnp.float32), g, num_segments=B + 1)[:B],
            1.0,
        )
        kl_unif_fwd_b = -jax.ops.segment_sum(jnp.where(active_c, logp, 0.0), g, num_segments=B + 1)[
            :B
        ] / n_leg_r - jnp.log(n_leg_r)
    else:
        kl_unif_fwd_b = jnp.zeros((B,), dtype=jnp.float32)
    if use_kl_ema:
        assert ema_lp_sg is not None
        if rl_cfg.kl_ema_forward:
            p_ema_raw = jnp.where(valid_c, jnp.exp(ema_lp_sg), 0.0)
            z_ema_c = jax.ops.segment_sum(p_ema_raw, g, num_segments=B + 1)[:B][g_safe]
            p_ema_c = jnp.where(
                valid_c & (z_ema_c > 1.0e-7),
                p_ema_raw / jnp.maximum(z_ema_c, 1.0e-30),
                0.0,
            )
            kl_ema_b = jax.ops.segment_sum(
                jnp.where(active_c, p_ema_c * (ema_lp_sg - logp), 0.0),
                g,
                num_segments=B + 1,
            )[:B]
        else:
            kl_ema_b = jax.ops.segment_sum(
                jnp.where(active_c, pi * (logp - ema_lp_sg), 0.0),
                g,
                num_segments=B + 1,
            )[:B]
    else:
        kl_ema_b = jnp.zeros((B,), dtype=jnp.float32)
    kl_old_b = jax.ops.segment_sum(
        jnp.where(active_c, pi * (logp - old_lp), 0.0), g, num_segments=B + 1
    )[:B]
    if use_kl_cov:
        log_z_old_b = jnp.where(
            z_old > jnp.float32(1.0e-7),
            jnp.log(jnp.maximum(z_old, jnp.float32(1.0e-30))),
            jnp.float32(0.0),
        )
        ch_flat_safe = jnp.clip(chosen_flat.astype(jnp.int32), 0, max(old_lp.shape[0] - 1, 0))
        ch_old_lp_cov = jnp.where(active_b, old_lp[ch_flat_safe] - log_z_old_b, jnp.float32(0.0))
        if kl_cov_mode_cfg == "old":
            pos_old_c = active_c & (p_old > jnp.float32(0.0))
            log_z_old_g = log_z_old_b[g_safe]
            old_lp_kl_c = jnp.where(pos_old_c, old_lp - log_z_old_g, jnp.float32(0.0))
            logp_kl_c = jnp.where(pos_old_c, logp, jnp.float32(0.0))
            kl_cov_target_b = jax.ops.segment_sum(
                jnp.where(
                    pos_old_c,
                    p_old * (old_lp_kl_c - logp_kl_c),
                    jnp.float32(0.0),
                ),
                g,
                num_segments=B + 1,
            )[:B]
        elif kl_cov_mode_cfg == "ema":
            assert ema_lp_sg is not None
            p_ema_raw_cov_c = jnp.where(valid_c, jnp.exp(ema_lp_sg), jnp.float32(0.0))
            z_ema_cov_b = jax.ops.segment_sum(p_ema_raw_cov_c, g, num_segments=B + 1)[:B]
            z_ema_cov_g = z_ema_cov_b[g_safe]
            p_ema_cov_c = jnp.where(
                valid_c & (z_ema_cov_g > jnp.float32(1.0e-7)),
                p_ema_raw_cov_c / jnp.maximum(z_ema_cov_g, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
            log_z_ema_b = jnp.where(
                z_ema_cov_b > jnp.float32(1.0e-7),
                jnp.log(jnp.maximum(z_ema_cov_b, jnp.float32(1.0e-30))),
                jnp.float32(0.0),
            )
            pos_ema_c = active_c & (p_ema_cov_c > jnp.float32(0.0))
            ema_lp_kl_c = jnp.where(pos_ema_c, ema_lp_sg - log_z_ema_b[g_safe], jnp.float32(0.0))
            logp_ema_kl_c = jnp.where(pos_ema_c, logp, jnp.float32(0.0))
            kl_cov_target_b = jax.ops.segment_sum(
                jnp.where(
                    pos_ema_c,
                    p_ema_cov_c * (ema_lp_kl_c - logp_ema_kl_c),
                    jnp.float32(0.0),
                ),
                g,
                num_segments=B + 1,
            )[:B]
    a_q_onpol = jnp.clip(
        (q_sg - v_exp_old[g_safe]) * inv_adv_scale, -rl_cfg.adv_clip, rl_cfg.adv_clip
    )
    if dr_p_gate_p0 > 0.0:
        a_q_onpol = a_q_onpol * phi_c
    _cstar_ragged = (valid_c, g_safe, a_q_onpol, p_old, g)
    p_old_c_rag = p_old
    g_rag = g
    g_safe_rag = g_safe
    logp_rag = logp
    pi_rag = pi

    state.valid_c = valid_c
    state.has_win = has_win
    state.cat = cat
    state.v_exp_old = v_exp_old
    state.kl_rd_b = kl_rd_b
    state.rd_active_b = rd_active_b
    state.adv_unscaled = adv_unscaled
    state.adv_eff = adv_eff
    state.s_spread = s_spread
    state.sum_pold_hq = sum_pold_hq
    state.sum_pold_w_hq = sum_pold_w_hq
    state.ch_ratio = ch_ratio
    state.ch_ratio_clip = ch_ratio_clip
    state.ch_w_hq = ch_w_hq
    state.ch_logp = ch_logp
    state.ch_old_lp = ch_old_lp
    state.rho_off_ch = rho_off_ch
    state.neg_ent_b = neg_ent_b
    state.kl_unif_fwd_b = kl_unif_fwd_b
    state.kl_ema_b = kl_ema_b
    state.kl_old_b = kl_old_b
    state.ch_old_lp_cov = ch_old_lp_cov
    state.kl_cov_target_b = kl_cov_target_b
    state._cstar_ragged = _cstar_ragged
    state.p_old_c_rag = p_old_c_rag
    state.g_rag = g_rag
    state.g_safe_rag = g_safe_rag
    state.logp_rag = logp_rag
    state.pi_rag = pi_rag
    return state
