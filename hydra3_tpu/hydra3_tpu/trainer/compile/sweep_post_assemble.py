from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ...rl_loss import SingleIntervActorBatch
from ...single_interv import compute_segment_weights_and_rb_psi
from ...tpu_buffers import CriticReplayGroup


def build_sweep_post_assemble(
    *,
    B_micro: Any,
    Bc: Any,
    can_compact_crit_78: Any,
    can_run_draw_cv37: Any,
    mu_u4_tbl: Any,
    n_crit_grp_total: Any,
    n_grp_total: Any,
    n_steps: Any,
    need_v_state_out: Any,
    rl_cfg: Any,
    skip_crit_slab: Any,
    u4: Any,
    use_actor_qpub: Any,
    use_actor_vh_priv: Any,
    use_mu: Any,
    use_qb4: Any,
    use_single_interv: Any,
    use_vr3_opp_cv4: Any,
) -> Any:
    def _sweep_post_assemble(
        *,
        B_tot: Any,
        T: Any,
        _merge_c: Any,
        actor_seat_tb: Any,
        adv_tb_final: Any,
        boot_rp_tot: Any,
        boot_u4_seat_tot: Any,
        chosen_cf_all: Any,
        chosen_desc_all: Any,
        crn_beta_d: Any,
        crn_den_d: Any,
        crn_match_d: Any,
        crn_num_d: Any,
        delta_draw_abs_g: Any,
        ema_all: Any,
        gae_out: Any,
        hero_all: Any,
        num_cohorts: Any,
        opp_cv_cov_d: Any,
        opp_cv_var_d: Any,
        outcomes_tb: Any,
        pkts_all: Any,
        priv_q_rk4_probs_g: Any,
        priv_v_hlg_probs_g: Any,
        priv_v_rk4_probs_g: Any,
        q_all: Any,
        q_ch4_rel_tb: Any,
        s_spread_g: Any,
        si_raw: Any,
        term_done_tb: Any,
        v_exp4_rel_tb: Any,
        v_exp_g: Any,
        v_priv4_abs_g: Any,
        v_state_g: Any,
    ) -> Any:
        def _unmerge_c(x):
            x = x.reshape((T, num_cohorts, Bc) + x.shape[2:])
            x = jnp.swapaxes(x, 0, 1)
            return x.reshape((n_steps, Bc) + x.shape[3:])

        adv_td_tb = _unmerge_c(adv_tb_final)
        returns_tb = _unmerge_c(gae_out.returns)
        rk4_tgt_tb = _unmerge_c(gae_out.rank4_soft_tgt)
        hlg_tgt_tb = _unmerge_c(gae_out.hlgauss_tgt)
        hlg_mask_tb = _unmerge_c(gae_out.hlgauss_mask)

        adv_all = adv_td_tb.reshape(n_grp_total, B_micro)
        ret_all = returns_tb.reshape(n_grp_total, B_micro)
        rk4_all = rk4_tgt_tb.reshape(n_grp_total, B_micro, 4, 4)
        hlg_all = hlg_tgt_tb.reshape(n_grp_total, B_micro)
        hlgm_all = hlg_mask_tb.reshape(n_grp_total, B_micro)

        # Mask hero_mask == 0 opponent turns out of PrivQCritic targets (exact 0.0 loss & grad!)
        hero_crit = hero_all.astype(jnp.bool_)
        crit_ret_all = jnp.where(hero_crit, ret_all, jnp.float32(0.0))
        crit_rk4_all = jnp.where(hero_crit[..., None, None], rk4_all, jnp.float32(0.0))
        crit_hlg_all = jnp.where(hero_crit, hlg_all, jnp.float32(0.0))
        crit_hlgm_all = jnp.where(hero_crit, hlgm_all, jnp.float32(0.0))

        u4_act_all_mu: jax.Array | None = None
        if use_mu and (outcomes_tb.u4_seat_prof_id is not None) and (mu_u4_tbl is not None):
            prof_all_g = outcomes_tb.u4_seat_prof_id.reshape(n_grp_total, B_micro, 4)
            act_s_g = pkts_all.actor_seat.astype(jnp.int32) & 3
            g_ar_mu = jnp.arange(n_grp_total, dtype=jnp.int32)[:, None]
            b_ar_mu = jnp.arange(B_micro, dtype=jnp.int32)[None, :]
            act_prof_g = prof_all_g[g_ar_mu, b_ar_mu, act_s_g]
            u4_act_all_mu = mu_u4_tbl[act_prof_g]  # [n_grp_total, B_micro, 4] f32

        # Hit #2 + P0-07: Static 7/8 compaction removes held-out lanes directly from
        # crit_slab (whole quads ((lane >> 2) & 7) == 0 when crn_group == 4, else (lane & 7) == 0).
        # When Pure-TV is active (`skip_crit_slab`), bypass the dead 2.481 GiB HBM copy!
        compact_78_fn: Any | None = None
        keep_crit_mask: jax.Array | None = None
        crit_slab: CriticReplayGroup | None = None
        if not skip_crit_slab:
            if can_compact_crit_78:
                if rl_cfg.crn_group == 4:
                    bc32 = Bc // 32

                    def _compact_78(x: jax.Array) -> jax.Array:
                        tail = x.shape[2:]
                        return x.reshape((num_cohorts, T, bc32, 8, 4) + tail)[
                            :, :, :, 1:, :, ...
                        ].reshape((n_crit_grp_total, B_micro) + tail)
                else:
                    bc8 = Bc // 8

                    def _compact_78(x: jax.Array) -> jax.Array:
                        tail = x.shape[2:]
                        return x.reshape((num_cohorts, T, bc8, 8) + tail)[:, :, :, 1:, ...].reshape(
                            (n_crit_grp_total, B_micro) + tail
                        )

                compact_78_fn = _compact_78

                assert pkts_all.priv_extra_bf16 is not None
                is_pkts_packed = (pkts_all.tok_tile_u32 is not None) and (
                    pkts_all.tok_meta_bf16 is not None
                )
                crit_slab = CriticReplayGroup(
                    tok_pub_bf16=(
                        None if is_pkts_packed else _compact_78(pkts_all.tok_pub_bf16)  # type: ignore[arg-type]
                    ),
                    priv_extra_bf16=_compact_78(pkts_all.priv_extra_bf16),
                    events_u32=_compact_78(pkts_all.events_u32),
                    event_lens=_compact_78(pkts_all.event_lens),
                    chosen_desc_i8=_compact_78(chosen_desc_all),
                    returns=_compact_78(crit_ret_all),
                    rank4_soft_tgt=_compact_78(crit_rk4_all),
                    hlgauss_tgt=_compact_78(crit_hlg_all),
                    hlgauss_mask=_compact_78(crit_hlgm_all),
                    tok_ext_bf16=(
                        _compact_78(pkts_all.tok_ext_bf16)
                        if pkts_all.tok_ext_bf16 is not None
                        else None
                    ),
                    chosen_cand_feat_bf16=(
                        _compact_78(chosen_cf_all) if chosen_cf_all is not None else None
                    ),
                    u4_act=(_compact_78(u4_act_all_mu) if u4_act_all_mu is not None else None),
                    tok_tile_u32=(
                        _compact_78(pkts_all.tok_tile_u32)
                        if (is_pkts_packed and pkts_all.tok_tile_u32 is not None)
                        else None
                    ),
                    tok_meta_bf16=(
                        _compact_78(pkts_all.tok_meta_bf16)
                        if (is_pkts_packed and pkts_all.tok_meta_bf16 is not None)
                        else None
                    ),
                )
            else:
                if rl_cfg.tv_critic_slots > 0:
                    L_tot = num_cohorts * Bc
                    lanes_cb = jnp.arange(L_tot, dtype=jnp.int32).reshape(num_cohorts, Bc)
                    if rl_cfg.crn_group == 4:
                        if L_tot >= 32:
                            heldout_cb = ((lanes_cb >> 2) & 7) == 0
                        elif L_tot >= 8:
                            heldout_cb = (lanes_cb >> 2) == 0
                        else:
                            heldout_cb = jnp.zeros((num_cohorts, Bc), dtype=jnp.bool_)
                    elif L_tot >= 8:
                        heldout_cb = (lanes_cb & 7) == 0
                    elif L_tot >= 2:
                        heldout_cb = lanes_cb == 0
                    else:
                        heldout_cb = jnp.zeros((num_cohorts, Bc), dtype=jnp.bool_)
                    keep_crit = jnp.broadcast_to(
                        (~heldout_cb)[:, None, :], (num_cohorts, T, Bc)
                    ).reshape(n_grp_total, B_micro)
                    keep_crit_mask = keep_crit
                    crit_ret = jnp.where(keep_crit, crit_ret_all, jnp.float32(0.0))
                    crit_rk4 = jnp.where(keep_crit[..., None, None], crit_rk4_all, jnp.float32(0.0))
                    crit_hlg = jnp.where(keep_crit, crit_hlg_all, jnp.float32(0.0))
                    crit_hlgm = jnp.where(keep_crit, crit_hlgm_all, jnp.float32(0.0))
                else:
                    crit_ret = crit_ret_all
                    crit_rk4 = crit_rk4_all
                    crit_hlg = crit_hlg_all
                    crit_hlgm = crit_hlgm_all

                assert pkts_all.priv_extra_bf16 is not None
                crit_slab = CriticReplayGroup(
                    tok_pub_bf16=pkts_all.tok_pub_bf16,
                    priv_extra_bf16=pkts_all.priv_extra_bf16,
                    events_u32=pkts_all.events_u32,
                    event_lens=pkts_all.event_lens,
                    chosen_desc_i8=chosen_desc_all,
                    returns=crit_ret,
                    rank4_soft_tgt=crit_rk4,
                    hlgauss_tgt=crit_hlg,
                    hlgauss_mask=crit_hlgm,
                    tok_ext_bf16=pkts_all.tok_ext_bf16,
                    chosen_cand_feat_bf16=chosen_cf_all,
                    u4_act=u4_act_all_mu,
                    tok_tile_u32=pkts_all.tok_tile_u32,
                    tok_meta_bf16=pkts_all.tok_meta_bf16,
                )

        # P1-4 + P2: Mask adv_mean & adv_std to active hero decision ticks (lc >= 2)
        # so losing league opponents and forced ticks (lc <= 1) never skew telemetry.
        hero_stat_m = hero_all.astype(jnp.bool_) & (pkts_all.legal_counts.astype(jnp.int32) >= 2)
        hero_stat_f = hero_stat_m.reshape(n_steps, Bc).astype(jnp.float32)
        hero_stat_n = jnp.maximum(jnp.sum(hero_stat_f), jnp.float32(1.0))
        adv_mean_hero = jnp.sum(adv_td_tb * hero_stat_f) / hero_stat_n
        adv_std_hero = jnp.sqrt(
            jnp.maximum(
                jnp.sum(((adv_td_tb - adv_mean_hero) ** 2) * hero_stat_f) / hero_stat_n,
                jnp.float32(0.0),
            )
        )
        base_out: tuple[Any, ...] = (
            ema_all,
            q_all,
            adv_all,
            rk4_all,
            hlg_all,
            hlgm_all,
            crit_slab,
            adv_mean_hero,
            adv_std_hero,
        )
        if rl_cfg.adv_spread_filter_q > 0.0:
            assert s_spread_g is not None
            active_all = (pkts_all.legal_counts.astype(jnp.int32) >= 2) & hero_all.astype(jnp.bool_)
            s_flat = s_spread_g.reshape(-1)
            a_flat = active_all.reshape(-1)
            s_sorted = jnp.sort(jnp.where(a_flat, s_flat, jnp.float32(jnp.inf)))
            n_act_i = jnp.sum(a_flat.astype(jnp.int32))
            pos = jnp.float32(rl_cfg.adv_spread_filter_q) * jnp.maximum(n_act_i - 1, 0).astype(
                jnp.float32
            )
            lo_i = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, s_sorted.shape[0] - 1)
            hi_i = jnp.clip(jnp.ceil(pos).astype(jnp.int32), 0, s_sorted.shape[0] - 1)
            frac = pos - jnp.floor(pos)
            v_lo = lax.dynamic_index_in_dim(s_sorted, lo_i, axis=0, keepdims=False)
            v_hi = lax.dynamic_index_in_dim(s_sorted, hi_i, axis=0, keepdims=False)
            q_val = jnp.where(n_act_i > 0, v_lo * (1.0 - frac) + v_hi * frac, jnp.float32(0.0))
            adv_spread_thr = jnp.maximum(q_val, jnp.float32(rl_cfg.adv_spread_min))
            base_out = base_out + (adv_spread_thr,)
        if need_v_state_out:
            assert v_state_g is not None
            base_out = base_out + (v_state_g,)
        if (
            crn_beta_d is not None
            and crn_match_d is not None
            and crn_num_d is not None
            and crn_den_d is not None
        ):
            base_out = base_out + (crn_beta_d, crn_match_d, crn_num_d, crn_den_d)
        if use_qb4:
            assert opp_cv_cov_d is not None and opp_cv_var_d is not None
            base_out = base_out + (opp_cv_cov_d, opp_cv_var_d)
        if use_actor_qpub:
            assert priv_q_rk4_probs_g is not None
            base_out = base_out + (priv_q_rk4_probs_g,)
        if use_actor_vh_priv:
            assert priv_v_rk4_probs_g is not None and priv_v_hlg_probs_g is not None
            base_out = base_out + (priv_v_rk4_probs_g, priv_v_hlg_probs_g)
        if use_vr3_opp_cv4:
            assert v_exp4_rel_tb is not None and q_ch4_rel_tb is not None
            # Pass unscanned per-tick opponent diffs [T, B, 4_abs]; compute_vr2_trace_and_gram
            # zeroes acting seat, expands 4 decision categories, and runs _rev_step cleanly!
            opp_diff_rel = (v_exp4_rel_tb - q_ch4_rel_tb).astype(jnp.float32)
            abs_s_o = jnp.arange(4, dtype=jnp.int32)[None, None, :]
            rel_for_abs_o = (abs_s_o - actor_seat_tb[:, :, None]) & 3
            opp_cv4_cat_tb = jnp.take_along_axis(opp_diff_rel, rel_for_abs_o, axis=-1)
            base_out = base_out + (opp_cv4_cat_tb,)
        if can_run_draw_cv37:
            assert delta_draw_abs_g is not None and v_priv4_abs_g is not None
            # Pass unscanned same-tick t->t draw luck [T, B, 4_abs, 2] (own_draw, opp_draw)
            draw_cv37_tb = _merge_c(delta_draw_abs_g.reshape(num_cohorts, T, Bc, 4, 2))
            v_priv4_abs_tb = _merge_c(v_priv4_abs_g.reshape(num_cohorts, T, Bc, 4))
            if boot_u4_seat_tot is not None:
                v_boot4_abs = jnp.einsum("bjr,bjr->bj", boot_rp_tot, boot_u4_seat_tot)
            else:
                v_boot4_abs = jnp.einsum("bjr,r->bj", boot_rp_tot, u4.astype(jnp.float32))
            v_next4_abs_tb = jnp.concatenate([v_priv4_abs_tb[1:], v_boot4_abs[None, :, :]], axis=0)
            dv4_abs_tb = v_next4_abs_tb - v_priv4_abs_tb
            rel_offs_d = jnp.arange(4, dtype=jnp.int32)[None, None, :]
            abs_for_rel_d = (actor_seat_tb[:, :, None] + rel_offs_d) & 3
            dv4_rel_tb = jnp.take_along_axis(dv4_abs_tb, abs_for_rel_d, axis=-1)
            dv4_rel_all = _unmerge_c(dv4_rel_tb).reshape(n_grp_total, B_micro, 4)
            if outcomes_tb.draw_obs_tile37 is not None:
                assert (
                    outcomes_tb.draw_u37_u8 is not None
                    and outcomes_tb.draw_is_new is not None
                    and outcomes_tb.draw_seat is not None
                )
                d_obs_all = outcomes_tb.draw_obs_tile37.reshape(n_grp_total, B_micro)
                d_u37_all = outcomes_tb.draw_u37_u8.reshape(n_grp_total, B_micro, 37)
                d_new_all = outcomes_tb.draw_is_new.reshape(n_grp_total, B_micro)
                d_seat_all = outcomes_tb.draw_seat.reshape(n_grp_total, B_micro)
                td_all_d = outcomes_tb.term_done.reshape(n_grp_total, B_micro)
                kd_all_d = outcomes_tb.kyoku_done.reshape(n_grp_total, B_micro)
                d_valid_all = (
                    (~td_all_d.astype(jnp.bool_))
                    & (~kd_all_d.astype(jnp.bool_))
                    & (d_new_all.astype(jnp.int32) > 0)
                    & (d_obs_all.astype(jnp.int32) >= 0)
                    & (d_obs_all.astype(jnp.int32) < 37)
                    & (jnp.sum(d_u37_all.astype(jnp.int32), axis=-1) > 0)
                    & hero_crit
                )
            else:
                d_obs_all = jnp.full((n_grp_total, B_micro), -1, dtype=jnp.int8)
                d_u37_all = jnp.zeros((n_grp_total, B_micro, 37), dtype=jnp.uint8)
                d_seat_all = jnp.zeros((n_grp_total, B_micro), dtype=jnp.uint8)
                d_valid_all = jnp.zeros((n_grp_total, B_micro), dtype=jnp.bool_)
            if can_compact_crit_78 and compact_78_fn is not None:
                draw_train_bundle = (
                    compact_78_fn(d_obs_all),
                    compact_78_fn(d_u37_all),
                    compact_78_fn(d_seat_all),
                    compact_78_fn(d_valid_all),
                    compact_78_fn(dv4_rel_all),
                )
            else:
                if keep_crit_mask is not None:
                    d_valid_all = d_valid_all & keep_crit_mask
                draw_train_bundle = (
                    d_obs_all,
                    d_u37_all,
                    d_seat_all,
                    d_valid_all,
                    dv4_rel_all,
                )
            base_out = base_out + (draw_cv37_tb, draw_train_bundle)
        if use_single_interv:
            assert si_raw is not None
            log_d_tb = _merge_c(si_raw.log_d_after.reshape(num_cohorts, T, Bc))
            log_al_tb = _merge_c(si_raw.log_alpha_seg_l.reshape(num_cohorts, T, Bc))
            seg_spent_b = si_raw.seg_spent_init.reshape(B_tot)
            w_traj_tb, psi_rb_tb = compute_segment_weights_and_rb_psi(
                log_d_tb, log_al_tb, term_done_tb, seg_spent_b
            )
            w_traj_all = _unmerge_c(w_traj_tb).reshape(n_grp_total, B_micro)
            psi_rb_all = _unmerge_c(psi_rb_tb).reshape(n_grp_total, B_micro)
            w_pref_all = si_raw.w_prefix_before.reshape(n_grp_total, B_micro)
            gate_all = si_raw.gate_g01_u8.reshape(n_grp_total, B_micro, 32)
            cat_all = si_raw.cat_id_i8.reshape(n_grp_total, B_micro)
            v_st_si = v_state_g if v_state_g is not None else v_exp_g
            si_batch_all = SingleIntervActorBatch(
                w_traj=w_traj_all,
                w_prefix=w_pref_all,
                psi_rb=psi_rb_all,
                gate_g01_u8=gate_all,
                ret_term=ret_all,
                v_state=v_st_si,
                cat_id_i8=cat_all,
            )
            si_act_m = (pkts_all.legal_counts.astype(jnp.int32) >= 2) & hero_all.astype(jnp.bool_)
            si_n_act = jnp.maximum(jnp.sum(si_act_m.astype(jnp.float32)), jnp.float32(1.0))
            w_mean_g = jnp.sum(jnp.where(si_act_m, w_traj_all, jnp.float32(0.0))) / si_n_act
            w2_mean_g = (
                jnp.sum(jnp.where(si_act_m, w_traj_all * w_traj_all, jnp.float32(0.0))) / si_n_act
            )
            si_ess_frac_d = (w_mean_g * w_mean_g) / jnp.maximum(w2_mean_g, jnp.float32(1.0e-30))
            si_w_traj_max_d = jnp.max(jnp.where(si_act_m, w_traj_all, jnp.float32(0.0)))
            si_elig_all = si_raw.elig_mask.reshape(n_grp_total, B_micro)
            si_trig_all = si_raw.trigger_now.reshape(n_grp_total, B_micro)
            si_elig_rate_d = (
                jnp.sum(jnp.where(si_act_m, si_elig_all.astype(jnp.float32), 0.0)) / si_n_act
            )
            si_trig_rate_d = (
                jnp.sum(jnp.where(si_act_m, si_trig_all.astype(jnp.float32), 0.0)) / si_n_act
            )
            base_out = base_out + (
                si_batch_all,
                (si_ess_frac_d, si_w_traj_max_d, si_trig_rate_d, si_elig_rate_d),
            )
        return base_out

    return _sweep_post_assemble
