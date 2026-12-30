"""Total-loss assembly, metrics, and final pub for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .actor_mb_common import ActorMbState


def actor_mb_tail(state: ActorMbState) -> tuple[jax.Array, dict[str, jax.Array]]:
    B = state.B
    _cstar_dense = state._cstar_dense
    _cstar_ragged = state._cstar_ragged
    a_td = state.a_td
    act_hlg_w = state.act_hlg_w
    act_rk4_w = state.act_rk4_w
    active_b = state.active_b
    adv_eff = state.adv_eff
    adv_spread_keep_frac = state.adv_spread_keep_frac
    cand_tgt_w = state.cand_tgt_w
    cat = state.cat
    ch_ratio = state.ch_ratio
    chosen_flat = state.chosen_flat
    cispo_r_hi = state.cispo_r_hi
    cispo_r_lo = state.cispo_r_lo
    cispo_w = state.cispo_w
    dual_clipped = state.dual_clipped
    eff_loop_kd_w = state.eff_loop_kd_w
    hbspo_eps_hi = state.hbspo_eps_hi
    hbspo_eps_lo = state.hbspo_eps_lo
    inv_adv_scale = state.inv_adv_scale
    kl_cov_active_frac = state.kl_cov_active_frac
    kl_cov_loss_tel = state.kl_cov_loss_tel
    kl_cov_mode_cfg = state.kl_cov_mode_cfg
    kl_cov_pos_cov_mean = state.kl_cov_pos_cov_mean
    kl_ema_b = state.kl_ema_b
    kl_old_b = state.kl_old_b
    kl_rd_b = state.kl_rd_b
    kl_unif_fwd_b = state.kl_unif_fwd_b
    ks_aux_extra = state.ks_aux_extra
    l_b1 = state.l_b1
    l_b2a = state.l_b2a
    l_b2b = state.l_b2b
    l_cand_tgt = state.l_cand_tgt
    l_hlg = state.l_hlg
    l_kl_cov = state.l_kl_cov
    l_ks = state.l_ks
    l_opd = state.l_opd
    l_pg = state.l_pg
    l_qpub = state.l_qpub
    l_rb = state.l_rb
    l_reading = state.l_reading
    l_reg = state.l_reg
    l_rk4 = state.l_rk4
    l_rltt = state.l_rltt
    mask_win_reg = state.mask_win_reg
    n_act = state.n_act
    neg_ent_b = state.neg_ent_b
    opd_aux_extra = state.opd_aux_extra
    out = state.out
    qpub_w_cfg = state.qpub_w_cfg
    r_hi = state.r_hi
    r_lo = state.r_lo
    rd_active_b = state.rd_active_b
    reading_aux_extra = state.reading_aux_extra
    reading_w = state.reading_w
    rl_cfg = state.rl_cfg
    rltt_early_exit_1e3 = state.rltt_early_exit_1e3
    rltt_kl_k1_k2 = state.rltt_kl_k1_k2
    si_batch = state.si_batch
    si_ess_frac = state.si_ess_frac
    si_psi_sum = state.si_psi_sum
    si_rb_loss = state.si_rb_loss
    si_rb_tr_clip_frac = state.si_rb_tr_clip_frac
    si_w_traj_max = state.si_w_traj_max
    si_w_traj_mean = state.si_w_traj_mean
    skip_vh = state.skip_vh
    use_cand_tgt = state.use_cand_tgt
    use_dense_bk = state.use_dense_bk
    use_fwd_unif = state.use_fwd_unif
    use_hbspo = state.use_hbspo
    use_kl_cov = state.use_kl_cov
    use_kl_ema = state.use_kl_ema
    use_ks = state.use_ks
    use_opd = state.use_opd
    use_qpub = state.use_qpub
    use_rd_fkl = state.use_rd_fkl
    use_reading = state.use_reading
    use_rltt = state.use_rltt
    v_exp_old = state.v_exp_old
    v_state = state.v_state
    w_pg = state.w_pg
    total_loss = (
        l_pg
        + (l_opd if use_opd else 0.0)
        + (l_ks if use_ks else 0.0)
        + l_reg
        + (l_rb if (si_batch is not None and float(rl_cfg.rb_gate_kappa) > 0.0) else 0.0)
        + (0.0 if skip_vh else act_rk4_w * l_rk4 + act_hlg_w * l_hlg)
        + (jnp.float32(qpub_w_cfg) * l_qpub if use_qpub else 0.0)
        + rl_cfg.b1_weight * l_b1
        + rl_cfg.b2_weight * l_b2a
        + rl_cfg.b2_weight * l_b2b
        + (jnp.asarray(reading_w, dtype=jnp.float32) * l_reading if use_reading else 0.0)
        + (jnp.float32(cand_tgt_w) * l_cand_tgt if use_cand_tgt else 0.0)
        + (jnp.float32(eff_loop_kd_w) * l_rltt if use_rltt else 0.0)
    )
    if use_kl_cov and kl_cov_mode_cfg in ("ema", "old"):
        total_loss = total_loss + l_kl_cov

    approx_kl = jnp.sum(jnp.where(active_b, kl_old_b, 0.0)) / n_act
    ent_b = -neg_ent_b
    mean_ent = jnp.sum(jnp.where(active_b, ent_b, 0.0)) / n_act
    ent_disc = jnp.sum(jnp.where(active_b & (cat == 0), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 0)).astype(jnp.float32)), 1.0
    )
    ent_riichi = jnp.sum(jnp.where(active_b & (cat == 1), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 1)).astype(jnp.float32)), 1.0
    )
    ent_meld = jnp.sum(jnp.where(active_b & (cat == 2), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 2)).astype(jnp.float32)), 1.0
    )
    ent_other = jnp.sum(jnp.where(active_b & (cat == 3), ent_b, 0.0)) / jnp.maximum(
        jnp.sum((active_b & (cat == 3)).astype(jnp.float32)), 1.0
    )
    mean_kl_ema = (
        jnp.sum(jnp.where(active_b, kl_ema_b, 0.0)) / n_act if use_kl_ema else jnp.float32(0.0)
    )
    mean_kl_unif_fwd = (
        jnp.sum(jnp.where(active_b & (~mask_win_reg), kl_unif_fwd_b, 0.0)) / n_act
        if use_fwd_unif
        else jnp.float32(0.0)
    )
    rd_act_m = active_b & rd_active_b
    mean_kl_rd = (
        jnp.sum(jnp.where(rd_act_m, kl_rd_b, 0.0))
        / jnp.maximum(jnp.sum(rd_act_m.astype(jnp.float32)), 1.0)
        if use_rd_fkl
        else jnp.float32(0.0)
    )
    eff_r_lo = (
        (jnp.float32(1.0) - hbspo_eps_lo) if use_hbspo else (cispo_r_lo if cispo_w >= 1.0 else r_lo)
    )
    eff_r_hi = (
        (jnp.float32(1.0) + hbspo_eps_hi) if use_hbspo else (cispo_r_hi if cispo_w >= 1.0 else r_hi)
    )
    clip_frac = (
        jnp.sum(
            jnp.where(
                active_b,
                ((ch_ratio < eff_r_lo) | (ch_ratio > eff_r_hi)).astype(jnp.float32),
                0.0,
            )
        )
        / n_act
    )
    if cispo_w >= 1.0:
        clip_low_b = ch_ratio < cispo_r_lo
        clip_high_b = ch_ratio > cispo_r_hi
    else:
        clip_low_b = (ch_ratio < eff_r_lo) & (adv_eff < jnp.float32(0.0))
        clip_high_b = (ch_ratio > eff_r_hi) & (adv_eff > jnp.float32(0.0))
    clip_frac_low = jnp.sum(jnp.where(active_b, clip_low_b.astype(jnp.float32), 0.0)) / n_act
    clip_frac_high = jnp.sum(jnp.where(active_b, clip_high_b.astype(jnp.float32), 0.0)) / n_act
    dual_clip_frac = jnp.sum(jnp.where(active_b, dual_clipped.astype(jnp.float32), 0.0)) / n_act
    ratio_dev_mean = jnp.sum(jnp.where(active_b, jnp.abs(ch_ratio - 1.0), 0.0)) / n_act

    aux = {
        "loss_total": total_loss,
        "loss_pg": l_pg,
        **opd_aux_extra,
        **ks_aux_extra,
        **reading_aux_extra,
        "loss_rk4": l_rk4,
        "loss_hlg": l_hlg,
        **({"loss_qpub_rk4": l_qpub, "actor/loss_qpub_rk4": l_qpub} if qpub_w_cfg > 0.0 else {}),
        "loss_cand_target": l_cand_tgt,
        "loss_b1": l_b1,
        "loss_b2a": l_b2a,
        "loss_b2b": l_b2b,
        "entropy": mean_ent,
        "ent_disc": ent_disc,
        "ent_riichi": ent_riichi,
        "ent_meld": ent_meld,
        "ent_other": ent_other,
        "kl_ema": mean_kl_ema,
        **({"kl_unif_fwd": mean_kl_unif_fwd} if use_fwd_unif else {}),
        **({"kl_riichi_dama": mean_kl_rd} if use_rd_fkl else {}),
        **(
            {
                "rltt_kl_k1_k2": rltt_kl_k1_k2,
                "rltt_early_exit_1e3": rltt_early_exit_1e3,
            }
            if use_rltt
            else {}
        ),
        "approx_kl": approx_kl,
        **(
            {
                "kl_cov_loss": kl_cov_loss_tel,
                "kl_cov_active_frac": kl_cov_active_frac,
                "kl_cov_pos_cov_mean": kl_cov_pos_cov_mean,
            }
            if use_kl_cov
            else {}
        ),
        "clip_frac": clip_frac,
        "clip_frac_low": clip_frac_low,
        "clip_frac_high": clip_frac_high,
        "dual_clip_frac": dual_clip_frac,
        "ratio_dev_mean": ratio_dev_mean,
        "adv_spread_keep_frac": adv_spread_keep_frac,
        "si_w_traj_mean": si_w_traj_mean,
        "si_w_traj_max": si_w_traj_max,
        "si_ess_frac": si_ess_frac,
        "si_psi_sum": si_psi_sum,
        "si_rb_loss": si_rb_loss,
        "si_rb_tr_clip_frac": si_rb_tr_clip_frac,
    }

    if rl_cfg.adaptive_dr_cstar:
        if rl_cfg.dr_control_variate:
            assert v_exp_old is not None
            # P1-09 FIX: evaluate cstar_num4/den4 strictly ON-POLICY at behavior policy p_old
            # (ratio = 1.0, unclipped, exact CUDA v72_rl_ops.cu:2819-2907 parity) so mb > 1
            # never introduces off-policy drift or clip-asymmetry bias into c*!
            # Decoupled-DR-c*: use action-independent V_state in c* numerator so pure-noise
            # Q_priv has exact c*_noise = 0.000 (eliminating +0.50 V_exp correlation bias!).
            adv_cstar = (
                lax.stop_gradient(
                    (a_td + (v_exp_old - lax.stop_gradient(v_state.astype(jnp.float32))))
                    * inv_adv_scale
                )
                if v_state is not None
                else lax.stop_gradient(a_td * inv_adv_scale)
            )
            g_dapo_ch = -adv_cstar  # [B] exact on-policy score-gradient weight (ratio = 1.0)

            if use_dense_bk:
                assert _cstar_dense is not None
                _ch_mask, _valid_bk, _aq_onpol_bk, _p_old_bk = _cstar_dense
                ch_f = _ch_mask.astype(jnp.float32)
                u_bk = jnp.where(_valid_bk, g_dapo_ch[:, None] * (ch_f - _p_old_bk), 0.0)
                g_cv_lp = jnp.where(_valid_bk, (ch_f - _p_old_bk) * _aq_onpol_bk, 0.0)
                sum_g_cv = jnp.sum(g_cv_lp, axis=-1, keepdims=True)
                v_bk = jnp.where(_valid_bk, g_cv_lp - _p_old_bk * sum_g_cv, 0.0)

                dot_neg_uv = jnp.sum((-u_bk) * v_bk, axis=-1)
                dot_vv = jnp.sum(v_bk * v_bk, axis=-1)
            else:
                assert _cstar_ragged is not None and chosen_flat is not None
                _valid_c, _g_safe, _aq_onpol, _p_old, _g = _cstar_ragged
                is_ch_c = _valid_c & (
                    jnp.arange(out.action_logits.shape[0], dtype=jnp.int32) == chosen_flat[_g_safe]
                )
                ch_f_c = is_ch_c.astype(jnp.float32)
                u_c = jnp.where(_valid_c, g_dapo_ch[_g_safe] * (ch_f_c - _p_old), 0.0)
                g_cv_lp_c = jnp.where(_valid_c, (ch_f_c - _p_old) * _aq_onpol, 0.0)
                sum_g_cv_b = jax.ops.segment_sum(g_cv_lp_c, _g, num_segments=B + 1)[:B]
                v_c = jnp.where(_valid_c, g_cv_lp_c - _p_old * sum_g_cv_b[_g_safe], 0.0)

                dot_neg_uv = jax.ops.segment_sum(
                    jnp.where(_valid_c, (-u_c) * v_c, 0.0), _g, num_segments=B + 1
                )[:B]
                dot_vv = jax.ops.segment_sum(
                    jnp.where(_valid_c, v_c * v_c, 0.0), _g, num_segments=B + 1
                )[:B]

            cstar_w = (
                jnp.where(active_b, w_pg * w_pg, 0.0)
                if w_pg is not None
                else active_b.astype(jnp.float32)
            )
            cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32) * cstar_w[:, None]  # [B, 4]
            aux["cstar_num4"] = lax.stop_gradient(jnp.sum(cat_oh * dot_neg_uv[:, None], axis=0))
            aux["cstar_den4"] = lax.stop_gradient(jnp.sum(cat_oh * dot_vv[:, None], axis=0))
        else:
            aux["cstar_num4"] = jnp.zeros((4,), dtype=jnp.float32)
            aux["cstar_den4"] = jnp.zeros((4,), dtype=jnp.float32)

    return total_loss, aux
