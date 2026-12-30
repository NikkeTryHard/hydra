"""Policy-gradient, OPD, and KS terms for ``actor_minibatch_loss``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .actor_mb_common import ActorMbState


def actor_mb_pg(state: ActorMbState) -> ActorMbState:
    B = state.B
    _pg_logits_loss = state._pg_logits_loss
    a_q_bk = state.a_q_bk
    a_td = state.a_td
    active_b = state.active_b
    adv_spread_thr = state.adv_spread_thr
    cached_g_pg_sq = state.cached_g_pg_sq
    ch_local = state.ch_local
    ch_mask = state.ch_mask
    inv_sub_denom_b = state.inv_sub_denom_b
    kl_ema_opd_scale = state.kl_ema_opd_scale
    ks_beta = state.ks_beta
    ks_teacher_logp = state.ks_teacher_logp
    legal_counts = state.legal_counts
    logits_bk = state.logits_bk
    logp_bk = state.logp_bk
    n_act = state.n_act
    old_lp_bk = state.old_lp_bk
    opd_delta_jensen = state.opd_delta_jensen
    opd_dq_gain = state.opd_dq_gain
    opd_gamma_purif = state.opd_gamma_purif
    opd_hard_mask = state.opd_hard_mask
    opd_inv_global_w = state.opd_inv_global_w
    opd_override_mask = state.opd_override_mask
    opd_q_completed_bk = state.opd_q_completed_bk
    opd_sigma_star = state.opd_sigma_star
    opd_surp_w = state.opd_surp_w
    p_old_bk = state.p_old_bk
    pg_denom = state.pg_denom
    pg_per_b = state.pg_per_b
    pg_row_scale = state.pg_row_scale
    pi_bk = state.pi_bk
    q_sg_bk = state.q_sg_bk
    rl_cfg = state.rl_cfg
    s_spread = state.s_spread
    use_dense_bk = state.use_dense_bk
    use_ks = state.use_ks
    use_opd = state.use_opd
    v_exp_old = state.v_exp_old
    v_state = state.v_state
    valid_bk = state.valid_bk
    w_q_bk = state.w_q_bk
    want_spread_mask = state.want_spread_mask
    opd_aux_extra = state.opd_aux_extra
    l_opd = state.l_opd
    if use_opd:
        if not use_dense_bk:
            raise ValueError("Phase-4C online OPD requires dense [B, 32] action_logits (desc_bk)")
        from ..search_opd_tpu import opd_override_calibration_slope, opd_skew_kl_per_row

        assert (
            opd_sigma_star is not None
            and logits_bk is not None
            and logp_bk is not None
            and valid_bk is not None
            and old_lp_bk is not None
            and p_old_bk is not None
            and q_sg_bk is not None
            and a_q_bk is not None
            and w_q_bk is not None
            and ch_mask is not None
            and ch_local is not None
        )
        (
            opd_per_row,
            opd_srkl_row,
            opd_skl_row,
            opd_row_ok,
            opd_act_t1,
            opd_tgt_t1,
            opd_is_disc_f32,
        ) = opd_skew_kl_per_row(
            logits_bk,
            opd_sigma_star,
            legal_counts,
            alpha=rl_cfg.opd_skew_alpha,
            srkl_weight=rl_cfg.opd_srkl_weight,
            skl_weight=rl_cfg.opd_skl_weight,
            clip_log_ratio=3.0,
            ts_override_fkl=bool(rl_cfg.opd_ts_override_fkl),
            return_disc=True,
        )
        hard_raw = (
            opd_hard_mask.astype(jnp.bool_)
            if opd_hard_mask is not None
            else jnp.ones((B,), dtype=jnp.bool_)
        )
        opd_hard_b = active_b & hard_raw & opd_row_ok
        opd_hard_f = opd_hard_b.astype(jnp.float32)
        opd_lam = jnp.float32(min(max(float(rl_cfg.opd_lambda), 0.0), 1.0))
        opd_scale = jnp.float32(max(float(rl_cfg.opd_loss_scale), 0.0))
        surp_b = (
            lax.stop_gradient(jnp.maximum(opd_surp_w.astype(jnp.float32), 0.0))
            if opd_surp_w is not None
            else jnp.ones((B,), dtype=jnp.float32)
        )
        # OPD-P1-9: route 100% of SPARTA-accepted overrides to EV-gain-weighted straight-through FKL
        ov_b: jax.Array | None = None
        p_ov_sg: jax.Array | None = None
        p_pos_ov: jax.Array | None = None
        log_p_ov: jax.Array | None = None
        if opd_override_mask is not None:
            ov_b = opd_hard_b & (opd_override_mask.astype(jnp.float32) > 0.5)
            p_raw_ov = lax.stop_gradient(
                jnp.where(valid_bk, jnp.maximum(opd_sigma_star.astype(jnp.float32), 0.0), 0.0)
            )
            p_sum_ov = jnp.sum(p_raw_ov, axis=-1, keepdims=True)
            p_ov_sg = jnp.where(
                valid_bk & opd_row_ok[:, None],
                p_raw_ov / jnp.maximum(p_sum_ov, 1.0e-30),
                0.0,
            )
            p_pos_ov = valid_bk & (p_ov_sg > 0.0)
            log_p_ov = jnp.log(jnp.where(p_pos_ov, p_ov_sg, 1.0))
            lr_ov_raw = jnp.where(p_pos_ov, log_p_ov - logp_bk, 0.0)
            lr_ov_st = lr_ov_raw + lax.stop_gradient(jnp.clip(lr_ov_raw, -3.0, 3.0) - lr_ov_raw)
            fkl_ov_row = jnp.sum(jnp.where(p_pos_ov, p_ov_sg * lr_ov_st, 0.0), axis=-1)
            opd_per_row = jnp.where(ov_b, fkl_ov_row, opd_per_row)
            opd_is_disc_f32 = jnp.where(ov_b, jnp.float32(1.0), opd_is_disc_f32)
            if opd_dq_gain is not None:
                dq_b = lax.stop_gradient(opd_dq_gain.astype(jnp.float32))
                gam_b = (
                    lax.stop_gradient(jnp.maximum(opd_gamma_purif.astype(jnp.float32), 0.0))
                    if opd_gamma_purif is not None
                    else jnp.ones((B,), dtype=jnp.float32)
                )
                w_ov_b = (
                    jnp.clip(dq_b / jnp.float32(0.02), jnp.float32(0.5), jnp.float32(4.0)) * gam_b
                )
                surp_b = jnp.where(ov_b, w_ov_b, surp_b)

        # OPD-P1-6: mask kl_ema_b by (1 - opd_lam * opd_hard_f) so actor_ema does not fight search
        kl_ema_opd_scale = jnp.float32(1.0) - opd_lam * opd_hard_f
        pg_opd_scale = jnp.where(active_b, kl_ema_opd_scale, 0.0)
        l_pg = jnp.sum(pg_opd_scale * pg_per_b) / pg_denom
        adv_spread_keep_frac = jnp.float32(1.0)
        # P0-02 FIX: normalize OPD loss globally across all microbatch groups when opd_inv_global_w
        # is provided (preventing 17.3x sparse-group explosion) and scale by advantage-matched
        # opd_loss_scale. Report active row/weight counts so trainer aggregates strictly over >0 rows.
        opd_row_w = jnp.where(opd_hard_b, surp_b, 0.0)
        n_opd_w = jnp.sum(opd_row_w)
        opd_active_rows = jnp.sum(opd_hard_f)
        inv_opd_w = jnp.where(n_opd_w > 0.0, 1.0 / jnp.maximum(n_opd_w, 1.0e-30), 0.0)
        inv_loss_w = (
            lax.stop_gradient(jnp.asarray(opd_inv_global_w, dtype=jnp.float32))
            if opd_inv_global_w is not None
            else inv_opd_w
        )
        opd_weighted_sum = jnp.sum(opd_row_w * opd_per_row)
        l_opd = (opd_lam * opd_scale) * opd_weighted_sum * inv_loss_w
        loss_opd_tel = (opd_lam * opd_scale) * opd_weighted_sum * inv_opd_w

        # Phase 4C Gap #7 + OPD-P1-7 telemetry: exact [B, 32] logit-space ||g_opd||^2 & ||g_pg||^2
        # (zero extra backbone pass; all inputs detached via stop_gradient).
        logits_sg = lax.stop_gradient(logits_bk)
        p_old_sg = lax.stop_gradient(p_old_bk)
        opd_row_w_sg = lax.stop_gradient(opd_row_w)
        inv_loss_w_sg = lax.stop_gradient(inv_loss_w)

        def _opd_logits_loss(z_bk: jax.Array) -> jax.Array:
            per_r, *_ = opd_skew_kl_per_row(
                z_bk,
                opd_sigma_star,
                legal_counts,
                alpha=rl_cfg.opd_skew_alpha,
                srkl_weight=rl_cfg.opd_srkl_weight,
                skl_weight=rl_cfg.opd_skl_weight,
                clip_log_ratio=3.0,
                ts_override_fkl=bool(rl_cfg.opd_ts_override_fkl),
            )
            if (
                (ov_b is not None)
                and (p_ov_sg is not None)
                and (p_pos_ov is not None)
                and (log_p_ov is not None)
            ):
                m_z = jnp.where(valid_bk, z_bk, -1.0e30)
                lp_z = jnp.where(valid_bk, jax.nn.log_softmax(m_z, axis=-1), -1.0e30)
                lr_z_raw = jnp.where(p_pos_ov, log_p_ov - lp_z, 0.0)
                lr_z_st = lr_z_raw + lax.stop_gradient(jnp.clip(lr_z_raw, -3.0, 3.0) - lr_z_raw)
                fkl_z = jnp.sum(jnp.where(p_pos_ov, p_ov_sg * lr_z_st, 0.0), axis=-1)
                per_r = jnp.where(ov_b, fkl_z, per_r)
            return (opd_lam * opd_scale) * jnp.sum(opd_row_w_sg * per_r) * inv_loss_w_sg

        g_opd_bk = jax.grad(_opd_logits_loss)(logits_sg)
        g_pg_bk = jax.grad(lambda z: _pg_logits_loss(z, pg_opd_scale))(logits_sg)
        opd_g_opd_sq = lax.stop_gradient(jnp.sum(g_opd_bk * g_opd_bk))
        opd_g_pg_sq = lax.stop_gradient(jnp.sum(g_pg_bk * g_pg_bk))
        cached_g_pg_sq = opd_g_pg_sq
        pg_row_scale = pg_opd_scale
        g_opd_norm = jnp.sqrt(jnp.maximum(opd_g_opd_sq, jnp.float32(0.0)))
        g_pg_norm = jnp.sqrt(jnp.maximum(opd_g_pg_sq, jnp.float32(0.0)))
        opd_grad_ratio = lax.stop_gradient(
            jnp.where(
                n_opd_w > 0.0,
                g_opd_norm / jnp.maximum(g_pg_norm, jnp.float32(1.0e-12)),
                jnp.float32(0.0),
            )
        )

        # Override calibration OLS + additive sufficient statistics for exact cross-group pooling.
        # OPD-P0-6: use multi-ply search q_completed when provided instead of 1-ply rollout q_sg_bk.
        pri_t1 = jnp.argmax(jnp.where(valid_bk, old_lp_bk, -1.0e30), axis=-1).astype(jnp.int32)
        slot_k_opd = jnp.arange(32, dtype=jnp.int32)[None, :]
        tgt_mask_opd = slot_k_opd == opd_tgt_t1[:, None]
        pri_mask_opd = slot_k_opd == pri_t1[:, None]
        q_cal_bk = (
            lax.stop_gradient(opd_q_completed_bk.astype(jnp.float32))
            if opd_q_completed_bk is not None
            else q_sg_bk
        )
        q_tgt_b = jnp.sum(jnp.where(tgt_mask_opd, q_cal_bk, 0.0), axis=-1)
        q_pri_b = jnp.sum(jnp.where(pri_mask_opd, q_cal_bk, 0.0), axis=-1)
        p_tgt_b = jnp.sum(jnp.where(tgt_mask_opd, p_old_sg, 0.0), axis=-1)
        p_pri_b = jnp.sum(jnp.where(pri_mask_opd, p_old_sg, 0.0), axis=-1)
        p_pair_b = p_tgt_b + p_pri_b
        w_cal_tgt = jnp.minimum(
            p_pair_b / jnp.maximum(p_tgt_b, jnp.float32(1.0e-4)), jnp.float32(10.0)
        )
        w_cal_pri = jnp.minimum(
            p_pair_b / jnp.maximum(p_pri_b, jnp.float32(1.0e-4)), jnp.float32(10.0)
        )
        assert v_exp_old is not None
        adv_cal_raw = (
            a_td + (v_exp_old - lax.stop_gradient(v_state.astype(jnp.float32)))
            if v_state is not None
            else a_td
        )
        is_ch_tgt = ch_local == opd_tgt_t1
        is_ch_pri = ch_local == pri_t1
        cal_mask = (opd_row_w > 0.0) & (pri_t1 != opd_tgt_t1) & (is_ch_tgt | is_ch_pri)
        cal_x = q_tgt_b - q_pri_b
        cal_y = jnp.where(is_ch_tgt, w_cal_tgt * adv_cal_raw, -w_cal_pri * adv_cal_raw)
        cal_valid = cal_mask & jnp.isfinite(cal_x) & jnp.isfinite(cal_y)
        cal_xm = jnp.where(cal_valid, cal_x, jnp.float32(0.0))
        cal_ym = jnp.where(cal_valid, cal_y, jnp.float32(0.0))
        opd_cal_n = jnp.sum(cal_valid.astype(jnp.float32))
        opd_cal_sx = jnp.sum(cal_xm)
        opd_cal_sy = jnp.sum(cal_ym)
        opd_cal_sxx = jnp.sum(cal_xm * cal_xm)
        opd_cal_sxy = jnp.sum(cal_xm * cal_ym)
        opd_cal_slope = opd_override_calibration_slope(cal_x, cal_y, cal_valid)

        opd_aux_extra = {
            "loss_opd": loss_opd_tel,
            "opd_active_rows": opd_active_rows,
            "opd_active_weight": n_opd_w,
            "opd_kl_rev": jnp.sum(opd_row_w * opd_srkl_row) * inv_opd_w,
            "opd_kl_fwd": jnp.sum(opd_row_w * opd_skl_row) * inv_opd_w,
            "opd_top1_overlap": jnp.sum(opd_row_w * (opd_act_t1 == opd_tgt_t1).astype(jnp.float32))
            * inv_opd_w,
            "opd_override_rate": jnp.sum(opd_row_w * (pri_t1 != opd_tgt_t1).astype(jnp.float32))
            * inv_opd_w,
            "opd_hard_frac": opd_active_rows / n_act,
            "opd_jensen_gap": (
                jnp.sum(opd_row_w * lax.stop_gradient(opd_delta_jensen.astype(jnp.float32)))
                * inv_opd_w
                if opd_delta_jensen is not None
                else jnp.float32(0.0)
            ),
            "opd_purif_gamma": (
                jnp.sum(opd_row_w * lax.stop_gradient(opd_gamma_purif.astype(jnp.float32)))
                * inv_opd_w
                if opd_gamma_purif is not None
                else jnp.float32(1.0)
            ),
            "opd_ts_fkl_rate": lax.stop_gradient(jnp.sum(opd_row_w * opd_is_disc_f32) * inv_opd_w),
            "opd_grad_ratio": opd_grad_ratio,
            "opd_g_opd_sq": opd_g_opd_sq,
            "opd_g_pg_sq": opd_g_pg_sq,
            "opd_override_calibration_slope": lax.stop_gradient(opd_cal_slope),
            "opd_cal_n": lax.stop_gradient(opd_cal_n),
            "opd_cal_sx": lax.stop_gradient(opd_cal_sx),
            "opd_cal_sy": lax.stop_gradient(opd_cal_sy),
            "opd_cal_sxx": lax.stop_gradient(opd_cal_sxx),
            "opd_cal_sxy": lax.stop_gradient(opd_cal_sxy),
        }
        w_pg: jax.Array | None = None
    elif want_spread_mask:
        assert s_spread is not None
        thr_f = jnp.maximum(
            lax.stop_gradient(jnp.asarray(adv_spread_thr, dtype=jnp.float32)),
            jnp.float32(rl_cfg.adv_spread_min),
        )
        keep_pg = s_spread >= thr_f
        w_pg = lax.stop_gradient(
            jnp.where(keep_pg, 1.0, float(rl_cfg.adv_spread_filter_floor)).astype(jnp.float32)
        )
        w_pg_act = jnp.where(active_b, w_pg, 0.0)
        pg_row_scale = w_pg_act
        # Normalize both PG and KL by pg_denom (n_act under skip_bh, else n_hero for B1/B2 balance).
        l_pg = jnp.sum(w_pg_act * pg_per_b) / pg_denom
        adv_spread_keep_frac = (
            jnp.sum(jnp.where(active_b, keep_pg.astype(jnp.float32), 0.0)) / n_act
        )
    else:
        w_pg = None
        l_pg = (
            jnp.sum(jnp.where(active_b, pg_per_b * inv_sub_denom_b, 0.0))
            if inv_sub_denom_b is not None
            else (jnp.sum(jnp.where(active_b, pg_per_b, 0.0)) / pg_denom)
        )
        adv_spread_keep_frac = jnp.float32(1.0)

    ks_aux_extra: dict[str, jax.Array] = {}
    l_ks = jnp.float32(0.0)
    if use_ks:
        if not use_dense_bk:
            raise ValueError("Online Kickstarting requires dense [B, 32] action_logits (desc_bk)")
        assert (
            ks_teacher_logp is not None
            and ks_beta is not None
            and logits_bk is not None
            and logp_bk is not None
            and pi_bk is not None
            and valid_bk is not None
        )
        # Forward-KL Kickstarting over ALL active hero turns (including win turns, not masked by
        # mask_win_reg): exact logit gradient is (ks_beta / pg_denom) * (pi_bk - p_ks_bk), no T^2.
        ks_beta_f = lax.stop_gradient(jnp.asarray(ks_beta, dtype=jnp.float32))
        ks_lp_sg = lax.stop_gradient(ks_teacher_logp.astype(jnp.float32))
        p_ks_raw = jnp.where(valid_bk, jnp.exp(ks_lp_sg), jnp.float32(0.0))
        z_ks = jnp.sum(p_ks_raw, axis=-1, keepdims=True)
        ks_row_ok = active_b & (z_ks[:, 0] > jnp.float32(1.0e-7))
        p_ks_bk = jnp.where(
            valid_bk & ks_row_ok[:, None],
            p_ks_raw / jnp.maximum(z_ks, jnp.float32(1.0e-30)),
            jnp.float32(0.0),
        )
        ks_pos = valid_bk & ks_row_ok[:, None] & (p_ks_bk > jnp.float32(0.0))
        ks_lp_safe = jnp.where(ks_pos, ks_lp_sg, jnp.float32(0.0))
        logp_ks_safe = jnp.where(ks_pos, logp_bk, jnp.float32(0.0))
        kl_ks_b = jnp.sum(
            jnp.where(ks_pos, p_ks_bk * (ks_lp_safe - logp_ks_safe), jnp.float32(0.0)),
            axis=-1,
        )
        l_ks = ks_beta_f * (jnp.sum(jnp.where(ks_row_ok, kl_ks_b, jnp.float32(0.0))) / pg_denom)

        n_ks_ok = jnp.sum(ks_row_ok.astype(jnp.float32))
        ks_kl_fwd = lax.stop_gradient(
            jnp.where(
                n_ks_ok > 0.0,
                jnp.sum(jnp.where(ks_row_ok, kl_ks_b, jnp.float32(0.0)))
                / jnp.maximum(n_ks_ok, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        s_top1_ks = jnp.argmax(jnp.where(valid_bk, logits_bk, jnp.float32(-1.0e30)), axis=-1)
        t_top1_ks = jnp.argmax(jnp.where(valid_bk, ks_lp_sg, jnp.float32(-1.0e30)), axis=-1)
        ks_top1_agree = lax.stop_gradient(
            jnp.where(
                n_ks_ok > 0.0,
                jnp.sum(jnp.where(ks_row_ok, (s_top1_ks == t_top1_ks).astype(jnp.float32), 0.0))
                / jnp.maximum(n_ks_ok, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
        )
        g_ks_bk = lax.stop_gradient(
            jnp.where(
                valid_bk & ks_row_ok[:, None],
                (ks_beta_f / pg_denom) * (pi_bk - p_ks_bk),
                jnp.float32(0.0),
            )
        )
        ks_g_ks_sq = lax.stop_gradient(jnp.sum(g_ks_bk * g_ks_bk))
        if cached_g_pg_sq is not None:
            ks_g_pg_sq = cached_g_pg_sq
        else:
            g_pg_bk_ks = jax.grad(lambda z: _pg_logits_loss(z, pg_row_scale))(
                lax.stop_gradient(logits_bk)
            )
            ks_g_pg_sq = lax.stop_gradient(jnp.sum(g_pg_bk_ks * g_pg_bk_ks))
        ks_g_ks_norm = jnp.sqrt(jnp.maximum(ks_g_ks_sq, jnp.float32(0.0)))
        ks_g_pg_norm = jnp.sqrt(jnp.maximum(ks_g_pg_sq, jnp.float32(0.0)))
        ks_grad_ratio = lax.stop_gradient(
            jnp.where(
                (n_ks_ok > 0.0) & (ks_beta_f > 0.0),
                ks_g_ks_norm / jnp.maximum(ks_g_pg_norm, jnp.float32(1.0e-12)),
                jnp.float32(0.0),
            )
        )
        ks_aux_extra = {
            "loss_ks": lax.stop_gradient(l_ks),
            "ks_kl_fwd": ks_kl_fwd,
            "ks_top1_agree": ks_top1_agree,
            "ks_g_ks_sq": ks_g_ks_sq,
            "ks_g_pg_sq": ks_g_pg_sq,
            "ks_grad_ratio": ks_grad_ratio,
        }

    state.l_pg = l_pg
    state.opd_aux_extra = opd_aux_extra
    state.l_opd = l_opd
    state.w_pg = w_pg
    state.kl_ema_opd_scale = kl_ema_opd_scale
    state.pg_row_scale = pg_row_scale
    state.cached_g_pg_sq = cached_g_pg_sq
    state.l_ks = l_ks
    state.ks_aux_extra = ks_aux_extra
    state.adv_spread_keep_frac = adv_spread_keep_frac
    return state
