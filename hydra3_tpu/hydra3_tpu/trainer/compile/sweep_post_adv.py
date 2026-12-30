from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...rl_loss import apply_crn_group_loo, compute_semimdp_gae
from ..misc_helpers import _project_v4_constant_sum


@dataclass
class SweepPostAdv:
    _merge_c: Any
    actor_seat_tb: Any
    adv_tb_final: Any
    crn_beta_d: Any
    crn_den_d: Any
    crn_match_d: Any
    crn_num_d: Any
    gae_out: Any
    opp_cv_cov_d: Any
    opp_cv_var_d: Any
    q_ch4_rel_tb: Any
    term_done_tb: Any
    v_exp4_rel_tb: Any


def build_sweep_post_adv(
    *,
    Bc: Any,
    mu_u4_tbl: Any,
    n_steps: Any,
    rl_cfg: Any,
    run_crn_in_sweep: Any,
    u4: Any,
    use_mu: Any,
    use_qb4: Any,
) -> Any:
    def _sweep_post_adv(
        *,
        B_tot: Any,
        T: Any,
        boot_rp_tot: Any,
        boot_u4_seat_tot: Any,
        boot_v_exp_abs: Any,
        hero_all: Any,
        num_cohorts: Any,
        outcomes_tb: Any,
        pkts_all: Any,
        q_beh_is_g: Any,
        q_ch4_rel_g: Any,
        q_ch_g: Any,
        v_exp4_rel_g: Any,
        v_exp_g: Any,
        v_state_g: Any,
    ) -> Any:
        def _merge_c(x):
            x = jnp.swapaxes(x, 0, 1)
            return x.reshape((T, B_tot) + x.shape[3:])

        actor_seat_ns = pkts_all.actor_seat.reshape(n_steps, Bc)
        if (not rl_cfg.use_q_boost) and (v_state_g is not None):
            v_exp_all = v_state_g.reshape(n_steps, Bc)
            boot_v_exp_abs = _project_v4_constant_sum(boot_rp_tot, u4, boot_u4_seat_tot)
        else:
            v_exp_all = v_exp_g.reshape(n_steps, Bc)
        q_ch_all = q_ch_g.reshape(n_steps, Bc)

        actor_seat_tb = _merge_c(actor_seat_ns.reshape(num_cohorts, T, Bc))
        term_done_tb = _merge_c(outcomes_tb.term_done.reshape(num_cohorts, T, Bc))
        kyoku_done_tb = _merge_c(outcomes_tb.kyoku_done.reshape(num_cohorts, T, Bc))
        term_rk4_tb = _merge_c(outcomes_tb.term_rank4.reshape(num_cohorts, T, Bc, 4))
        ds4_tb = _merge_c(outcomes_tb.ds4_pts.reshape(num_cohorts, T, Bc, 4))
        v_exp_tb = _merge_c(v_exp_all.reshape(num_cohorts, T, Bc))
        q_ch_tb = _merge_c(q_ch_all.reshape(num_cohorts, T, Bc))

        if use_mu and (outcomes_tb.u4_seat_prof_id is not None) and (mu_u4_tbl is not None):
            prof_tb_mu = _merge_c(outcomes_tb.u4_seat_prof_id.reshape(num_cohorts, T, Bc, 4))
            u4_seat_tb_mu = mu_u4_tbl[prof_tb_mu]  # [T, B_tot, 4_abs, 4_rank]
            rk_clip_mu = jnp.clip(term_rk4_tb, 0, 3)
            term_u = jnp.take_along_axis(u4_seat_tb_mu, rk_clip_mu[..., None], axis=-1)[..., 0]
        else:
            term_u = u4[jnp.clip(term_rk4_tb, 0, 3)]
        nonterm_r = (
            rl_cfg.score_shaping_weight * (ds4_tb / 25000.0)
            if rl_cfg.score_shaping_weight != 0.0
            else jnp.zeros_like(ds4_tb)
        )
        rewards4_tb = jnp.where(term_done_tb[..., None], term_u, nonterm_r)

        vgrp_rp_tb = (
            _merge_c(outcomes_tb.kyoku_vgrp_rp_abs.reshape(num_cohorts, T, Bc, 4, 4))
            if outcomes_tb.kyoku_vgrp_rp_abs is not None
            else None
        )
        q_beh_is_tb = (
            _merge_c(q_beh_is_g.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc))
            if q_beh_is_g is not None
            else None
        )
        v_exp4_rel_tb = (
            _merge_c(v_exp4_rel_g.reshape(n_steps, Bc, 4).reshape(num_cohorts, T, Bc, 4))
            if v_exp4_rel_g is not None
            else None
        )
        q_ch4_rel_tb = (
            _merge_c(q_ch4_rel_g.reshape(n_steps, Bc, 4).reshape(num_cohorts, T, Bc, 4))
            if q_ch4_rel_g is not None
            else None
        )
        opp_cv_scale_in: jax.Array | float = (
            outcomes_tb.opp_cv_scale if outcomes_tb.opp_cv_scale is not None else jnp.float32(1.0)
        )
        opp_cv_unit_tb: jax.Array | None = None
        lc_gae_tb = _merge_c(pkts_all.legal_counts.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc))
        if use_qb4:
            gae_out, opp_cv_unit_tb = compute_semimdp_gae(
                actor_seat=actor_seat_tb,
                rewards4=rewards4_tb,
                ds4_pts=ds4_tb,
                term_done=term_done_tb,
                kyoku_done=kyoku_done_tb,
                term_rank4_abs=term_rk4_tb,
                v_exp=v_exp_tb,
                q_chosen=q_ch_tb,
                boot_rp_abs=boot_rp_tot,
                u4=u4,
                gamma=rl_cfg.gamma,
                gae_lambda=rl_cfg.gae_lambda,
                gae_lambda_critic=rl_cfg.gae_lambda_critic,
                gae_lam_inter=outcomes_tb.gae_lam_inter,
                use_q_boost=rl_cfg.use_q_boost,
                boot_v_exp_abs=boot_v_exp_abs,
                kyoku_vgrp_rp_abs=vgrp_rp_tb,
                vgrp_blend=rl_cfg.vgrp_blend,
                q_beh_is_ratio=q_beh_is_tb,
                v_exp4_rel=v_exp4_rel_tb,
                q_chosen4_rel=q_ch4_rel_tb,
                opp_cv_scale=opp_cv_scale_in,
                u4_seat_b44=boot_u4_seat_tot,
                legal_counts=lc_gae_tb,
                return_opp_cv_trace=True,
            )
        else:
            gae_out = compute_semimdp_gae(
                actor_seat=actor_seat_tb,
                rewards4=rewards4_tb,
                ds4_pts=ds4_tb,
                term_done=term_done_tb,
                kyoku_done=kyoku_done_tb,
                term_rank4_abs=term_rk4_tb,
                v_exp=v_exp_tb,
                q_chosen=q_ch_tb,
                boot_rp_abs=boot_rp_tot,
                u4=u4,
                gamma=rl_cfg.gamma,
                gae_lambda=rl_cfg.gae_lambda,
                gae_lambda_critic=rl_cfg.gae_lambda_critic,
                gae_lam_inter=outcomes_tb.gae_lam_inter,
                use_q_boost=rl_cfg.use_q_boost,
                boot_v_exp_abs=boot_v_exp_abs,
                kyoku_vgrp_rp_abs=vgrp_rp_tb,
                vgrp_blend=rl_cfg.vgrp_blend,
                q_beh_is_ratio=q_beh_is_tb,
                v_exp4_rel=v_exp4_rel_tb,
                q_chosen4_rel=q_ch4_rel_tb,
                opp_cv_scale=opp_cv_scale_in,
                u4_seat_b44=boot_u4_seat_tot,
                legal_counts=lc_gae_tb,
                return_opp_cv_trace=False,
            )

        opp_cv_cov_d: jax.Array | None = None
        opp_cv_var_d: jax.Array | None = None
        if use_qb4:
            assert opp_cv_unit_tb is not None
            hero_oc_f = _merge_c(hero_all.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)).astype(
                jnp.float32
            )
            n_oc = jnp.maximum(jnp.sum(hero_oc_f), jnp.float32(1.0))
            adv_no_oppcv = gae_out.adv_td - opp_cv_scale_in * opp_cv_unit_tb
            mu_a_oc = jnp.sum(hero_oc_f * adv_no_oppcv) / n_oc
            mu_u_oc = jnp.sum(hero_oc_f * opp_cv_unit_tb) / n_oc
            da_oc = adv_no_oppcv - mu_a_oc
            du_oc = opp_cv_unit_tb - mu_u_oc
            opp_cv_cov_d = jnp.sum(hero_oc_f * da_oc * du_oc) / n_oc
            opp_cv_var_d = jnp.sum(hero_oc_f * du_oc * du_oc) / n_oc

        adv_tb_raw = gae_out.adv_td
        use_ow_shape = (rl_cfg.open_win_bonus != 0.0) and (outcomes_tb.open_win4 is not None)
        use_rii_shape = (rl_cfg.riichi_penalty != 0.0) and (outcomes_tb.riichi_decl4 is not None)
        dama_win_bonus_f = float(getattr(rl_cfg, "dama_win_bonus", 0.0))
        use_dw_shape = (dama_win_bonus_f != 0.0) and (outcomes_tb.dama_win4 is not None)
        if use_ow_shape or use_rii_shape or use_dw_shape:
            # P1-03 / R2: Zero-sum actor-only shaping (+b winner / -b/3 others for
            # open_win_bonus and dama_win_bonus; -p declarer / +p/3 others for
            # riichi_penalty) applied strictly to the actor GAE advantage trace, keeping
            # rewards4_tb and PrivQ/TV/placement returns 100% untainted.
            bonus4_tb = jnp.zeros((T, B_tot, 4), dtype=jnp.float32)
            if use_ow_shape:
                assert outcomes_tb.open_win4 is not None
                open_win_tb = _merge_c(outcomes_tb.open_win4.reshape(num_cohorts, T, Bc, 4)).astype(
                    jnp.float32
                )
                b_ow = jnp.float32(rl_cfg.open_win_bonus)
                n_ow = jnp.sum(open_win_tb, axis=-1, keepdims=True)
                bonus4_tb = bonus4_tb + b_ow * (
                    jnp.float32(4.0 / 3.0) * open_win_tb - jnp.float32(1.0 / 3.0) * n_ow
                )
            if use_dw_shape:
                assert outcomes_tb.dama_win4 is not None
                dama_win_tb = _merge_c(outcomes_tb.dama_win4.reshape(num_cohorts, T, Bc, 4)).astype(
                    jnp.float32
                )
                b_dw = jnp.float32(dama_win_bonus_f)
                n_dw = jnp.sum(dama_win_tb, axis=-1, keepdims=True)
                bonus4_tb = bonus4_tb + b_dw * (
                    jnp.float32(4.0 / 3.0) * dama_win_tb - jnp.float32(1.0 / 3.0) * n_dw
                )
            if use_rii_shape:
                assert outcomes_tb.riichi_decl4 is not None
                rii_tb = _merge_c(outcomes_tb.riichi_decl4.reshape(num_cohorts, T, Bc, 4)).astype(
                    jnp.float32
                )
                p_rii = jnp.float32(rl_cfg.riichi_penalty)
                n_rii = jnp.sum(rii_tb, axis=-1, keepdims=True)
                bonus4_tb = bonus4_tb - p_rii * (
                    jnp.float32(4.0 / 3.0) * rii_tb - jnp.float32(1.0 / 3.0) * n_rii
                )
            use_vgrp_ow = (vgrp_rp_tb is not None) and (float(rl_cfg.vgrp_blend) > 0.0)
            vgrp_b_ow = float(min(max(rl_cfg.vgrp_blend, 0.0), 1.0))
            c_inter_ow: jax.Array | None = (
                jnp.asarray(outcomes_tb.gae_lam_inter, dtype=jnp.float32)
                / jnp.float32(max(float(rl_cfg.gae_lambda), 1.0e-6))
                if ((not use_vgrp_ow) and (outcomes_tb.gae_lam_inter is not None))
                else None
            )
            b_idx_ow = jnp.arange(B_tot, dtype=jnp.int32)
            gl_ow = jnp.float32(rl_cfg.gamma * rl_cfg.gae_lambda)

            def _ow_rev_step(carry_ow, xs_ow):
                gae_ow, ar_ow = carry_ow
                if use_vgrp_ow:
                    s_t, bon_t, tdone_t, kdone_t, lc_t, vgrp_t = xs_ow
                else:
                    s_t, bon_t, tdone_t, kdone_t, lc_t = xs_ow
                    vgrp_t = None
                td_b = tdone_t[:, None]
                gae_ow = jnp.where(td_b, 0.0, gae_ow)
                ar_ow = jnp.where(td_b, 0.0, ar_ow)
                if use_vgrp_ow and (vgrp_t is not None):
                    kd_only = (kdone_t & (~tdone_t))[:, None]
                    kd_vgrp = (
                        kd_only
                        & (jnp.sum(vgrp_t.astype(jnp.float32), axis=(-1, -2)) > 0.5)[:, None]
                    )
                    gae_ow = jnp.where(kd_vgrp, (1.0 - vgrp_b_ow) * gae_ow, gae_ow)
                    ar_ow = jnp.where(kd_vgrp, (1.0 - vgrp_b_ow) * ar_ow, ar_ow)
                elif c_inter_ow is not None:
                    kd_only = (kdone_t & (~tdone_t))[:, None]
                    gae_ow = jnp.where(kd_only, c_inter_ow * gae_ow, gae_ow)
                ar_ow = ar_ow + bon_t
                trace_ow = ar_ow[b_idx_ow, s_t] + gl_ow * gae_ow[b_idx_ow, s_t]
                is_real_ow = lc_t.astype(jnp.int32) > 1
                trace_ow = jnp.where(is_real_ow, trace_ow, jnp.float32(0.0))
                seat_mask = jax.nn.one_hot(s_t, 4, dtype=jnp.bool_) & is_real_ow[:, None]
                gae_ow = jnp.where(seat_mask, trace_ow[:, None], gae_ow)
                ar_ow = jnp.where(seat_mask, 0.0, ar_ow)
                return (gae_ow, ar_ow), trace_ow

            ow_xs = (
                (
                    actor_seat_tb,
                    bonus4_tb,
                    term_done_tb,
                    kyoku_done_tb,
                    lc_gae_tb,
                    vgrp_rp_tb,
                )
                if use_vgrp_ow
                else (actor_seat_tb, bonus4_tb, term_done_tb, kyoku_done_tb, lc_gae_tb)
            )
            _, adv_bonus_tb = lax.scan(
                _ow_rev_step,
                (
                    jnp.zeros((B_tot, 4), dtype=jnp.float32),
                    jnp.zeros((B_tot, 4), dtype=jnp.float32),
                ),
                ow_xs,
                reverse=True,
            )
            adv_tb_raw = adv_tb_raw + adv_bonus_tb

        adv_tb_final = adv_tb_raw
        crn_beta_d: jax.Array | None = None
        crn_match_d: jax.Array | None = None
        crn_num_d: jax.Array | None = None
        crn_den_d: jax.Array | None = None
        if run_crn_in_sweep:
            if outcomes_tb.crn_key is not None:
                crn_key_tb = _merge_c(outcomes_tb.crn_key.reshape(num_cohorts, T, Bc))
                hero_tb = _merge_c(hero_all.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc))
                lc_tb = _merge_c(
                    pkts_all.legal_counts.reshape(n_steps, Bc).reshape(num_cohorts, T, Bc)
                )
                adv_tb_final, crn_beta_d, crn_match_d, crn_num_d, crn_den_d = apply_crn_group_loo(
                    adv_tb_raw,
                    crn_key_tb,
                    hero_tb.astype(jnp.bool_) & (lc_tb >= 2),
                    crn_group=4,
                    shrink=rl_cfg.crn_loo_shrink,
                    beta_lag=(outcomes_tb.crn_beta_lag if rl_cfg.crn_loo_shrink else None),
                    return_cov_stats=True,
                )
            else:
                z0_crn = jnp.float32(0.0)
                crn_beta_d = z0_crn
                crn_match_d = z0_crn
                crn_num_d = z0_crn
                crn_den_d = z0_crn
        return SweepPostAdv(
            _merge_c=_merge_c,
            actor_seat_tb=actor_seat_tb,
            adv_tb_final=adv_tb_final,
            crn_beta_d=crn_beta_d,
            crn_den_d=crn_den_d,
            crn_match_d=crn_match_d,
            crn_num_d=crn_num_d,
            gae_out=gae_out,
            opp_cv_cov_d=opp_cv_cov_d,
            opp_cv_var_d=opp_cv_var_d,
            q_ch4_rel_tb=q_ch4_rel_tb,
            term_done_tb=term_done_tb,
            v_exp4_rel_tb=v_exp4_rel_tb,
        )

    return _sweep_post_adv
