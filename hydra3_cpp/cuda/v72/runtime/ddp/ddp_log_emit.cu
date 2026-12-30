#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::emit_gen_metrics(int gen) {
    const double gen_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
            .count();
    const float gen_ms_p95 = rolling_p95_ddp(win_gen_ms, static_cast<float>(gen_ms));
    const double n_act = std::max(1.0, g_reg6[4]);
    const float kl_ema = critic_only ? 0.0F : static_cast<float>(g_reg6[0] / n_act);
    const float kl_bc =
        (critic_only || !want_bc_fwd) ? 0.0F : static_cast<float>(g_reg6[1] / n_act);
    const float ent = critic_only ? 0.0F : static_cast<float>(g_reg6[2] / n_act);
    const float approx_kl = critic_only ? 0.0F : static_cast<float>(g_reg6[3] / n_act);
    const float all_act_l =
        critic_only ? 0.0F : static_cast<float>(g_rll2[0] / static_cast<double>(act_div));
    const float dapo_l =
        critic_only ? 0.0F : static_cast<float>(g_rll2[1] / static_cast<double>(act_div));
    const double pd_n = std::max(1.0, g_ppod6[2]);
    const float clip_f = critic_only ? 0.0F : static_cast<float>(g_ppod6[0] / pd_n);
    const float dclip_f = critic_only ? 0.0F : static_cast<float>(g_ppod6[1] / pd_n);
    const float adv_m = critic_only ? 0.0F : static_cast<float>(g_ppod6[3] / pd_n);
    const float adv_std = critic_only
        ? 0.0F
        : static_cast<float>(
              std::sqrt(std::max(0.0, (g_ppod6[4] / pd_n) - static_cast<double>(adv_m) * adv_m))
          );
    const float rdev_m = critic_only ? 0.0F : static_cast<float>(g_ppod6[5] / pd_n);
    const bool actor_stepped = (!critic_only && do_opt_step);
    const float agn = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_sq)) : 0.0F;
    const float agn_a = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_a_sq)) : 0.0F;
    const float agn_b = actor_stepped ? std::sqrt(std::max(0.0F, g_max_agn_b_sq)) : 0.0F;
    const float cgn = std::sqrt(std::max(0.0F, g_max_cgn_sq));
    const float cgn_a = std::sqrt(std::max(0.0F, g_max_cgn_a_sq));
    const float cgn_b = std::sqrt(std::max(0.0F, g_max_cgn_b_sq));
    const float agn_p95 = rolling_p95_ddp(win_agn, agn);
    const float cgn_p95 = rolling_p95_ddp(win_cgn, cgn);
    const float clip_p95 = rolling_p95_ddp(win_clip, clip_f);
    const U64 actor_nf = g_actor_nf;
    const U64 critic_nf = g_critic_nf;
    const U64 nf_gen = actor_nf + critic_nf;
    summary.nonfinite_steps += nf_gen;

    const float actor_loss_rk4 = (!critic_only && !eff_skip_actor_vh && eff_actor_rk4_w > 0.0F)
        ? static_cast<float>(g_al7[2] / (static_cast<double>(act_div) * eff_actor_rk4_w))
        : 0.0F;
    const float actor_loss_hlg = (!critic_only && !eff_skip_actor_vh && eff_actor_hlg_w > 0.0F)
        ? static_cast<float>(g_al7[3] / (static_cast<double>(act_div) * eff_actor_hlg_w))
        : 0.0F;
    const float actor_loss_b1 = (!critic_only && cfg.b1_weight > 0.0F)
        ? static_cast<float>(g_al7[4] / (static_cast<double>(act_div) * cfg.b1_weight))
        : 0.0F;
    const float actor_loss_b2a = (!critic_only && cfg.b2_weight > 0.0F)
        ? static_cast<float>(g_al7[5] / (static_cast<double>(act_div) * cfg.b2_weight))
        : 0.0F;
    const float actor_loss_b2b = (!critic_only && cfg.b2_weight > 0.0F)
        ? static_cast<float>(g_al7[6] / (static_cast<double>(act_div) * cfg.b2_weight))
        : 0.0F;

    float critic_ev = 0.0F;
    float critic_bias = 0.0F;
    if (g_cev6[5] > 1.0) {
        const double mean_y = g_cev6[0] / g_cev6[5];
        const double var_y = std::max(0.0, g_cev6[1] / g_cev6[5] - mean_y * mean_y);
        const double bias_d = g_cev6[3] / g_cev6[5];
        const double var_e = std::max(0.0, g_cev6[4] / g_cev6[5] - bias_d * bias_d);
        critic_bias = static_cast<float>(bias_d);
        critic_ev = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
    }
    const double ema_d2 = std::max(0.0, ranks[0]->h_diag_f64[6]);
    const double ema_w2 = ranks[0]->h_diag_f64[7];
    const float actor_ema_rel_diff =
        (ema_w2 > 1.0e-20) ? static_cast<float>(std::sqrt(ema_d2 / ema_w2)) : 0.0F;
    auto calc_ddp_stage_ev = [](const double* st5, float& ev_out, float& bias_out) noexcept {
        const double cnt = st5[4];
        if (cnt > 1.0) {
            const double mean_y = st5[0] / cnt;
            const double var_y = std::max(0.0, st5[1] / cnt - mean_y * mean_y);
            const double bias_d = st5[2] / cnt;
            const double var_e = std::max(0.0, st5[3] / cnt - bias_d * bias_d);
            bias_out = static_cast<float>(bias_d);
            ev_out = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
        } else if (cnt > 0.0) {
            bias_out = static_cast<float>(st5[2] / cnt);
            ev_out = 0.0F;
        }
    };
    float critic_ev_east = 0.0F;
    float critic_ev_south = 0.0F;
    float critic_ev_s4 = 0.0F;
    float critic_bias_east = 0.0F;
    float critic_bias_south = 0.0F;
    float critic_bias_s4 = 0.0F;
    calc_ddp_stage_ev(g_stage_ev15, critic_ev_east, critic_bias_east);
    calc_ddp_stage_ev(g_stage_ev15 + 5, critic_ev_south, critic_bias_south);
    calc_ddp_stage_ev(g_stage_ev15 + 10, critic_ev_s4, critic_bias_s4);
    float ent_cat[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int k = 0; k < 4; ++k) {
        const double ce_cnt = g_cat_ent8[4 + k];
        ent_cat[k] = (ce_cnt > 0.0) ? static_cast<float>(g_cat_ent8[k] / ce_cnt) : 0.0F;
    }
    const double eg_dw2 = std::max(0.0, ranks[0]->h_diag_f64[31]);
    const double eg_wx2 = std::max(0.0, ranks[0]->h_diag_f64[32]);
    const double eg_wh2 = std::max(0.0, ranks[0]->h_diag_f64[33]);
    const float event_gru_wx_norm = static_cast<float>(std::sqrt(eg_wx2));
    const float event_gru_wh_norm = static_cast<float>(std::sqrt(eg_wh2));
    const float event_gru_norm = static_cast<float>(std::sqrt(eg_dw2 + eg_wx2 + eg_wh2));

    const float cr_div = static_cast<float>(std::max(1, cfg.critic_epochs * num_mb_critic));
    const float ro_div = cr_div * std::max(eff_ro_w, 1.0e-4F);
    const float q_loss_total =
        skip_ro_critic ? gen_tv_q_loss_total : (static_cast<float>(g_cl7[1]) / ro_div);
    const float q_mse_pure = skip_ro_critic
        ? gen_tv_q_mse
        : (cfg.dist_q_rank4
               ? (static_cast<float>(g_cl7[5]) / (ro_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
               : q_loss_total);
    const float q_act_rk4_ce = skip_ro_critic
        ? gen_tv_q_act_rk4_ce
        : (cfg.dist_q_rank4
               ? (static_cast<float>(g_cl7[4]) / (ro_div * std::max(cfg.q_rk4_weight, 1.0e-4F)))
               : 0.0F);
    const float q_mse = q_mse_pure;
    const float q_rk4 = skip_ro_critic
        ? gen_tv_rk4_ce
        : (static_cast<float>(g_cl7[2]) / (ro_div * std::max(cfg.rank4_weight, 1.0F)));
    const float q_hlg = skip_ro_critic
        ? 0.0F
        : (static_cast<float>(g_cl7[3]) / (ro_div * std::max(cfg.hlgauss_weight, 1.0e-4F)));
    const float rpl_div = static_cast<float>(std::max(1, cfg.critic_replay_passes));
    const float replay_q_mse = replay_ran_this_gen
        ? (cfg.dist_q_rank4
               ? (static_cast<float>(g_rcl7[5]) / (rpl_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
               : (static_cast<float>(g_rcl7[1]) / rpl_div))
        : 0.0F;
    const float replay_rk4 = replay_ran_this_gen
        ? (static_cast<float>(g_rcl7[2]) / (rpl_div * std::max(cfg.rank4_weight, 1.0F)))
        : 0.0F;
    const float replay_hlg = replay_ran_this_gen
        ? (static_cast<float>(g_rcl7[3]) / (rpl_div * std::max(cfg.hlgauss_weight, 1.0e-4F)))
        : 0.0F;
    summary.actor_opt_steps = static_cast<U64>(a_step);
    summary.critic_opt_steps = static_cast<U64>(q_step);
    const double st_dec = std::max(1.0, static_cast<double>(g_style7[0]));
    const float win_ch_r = static_cast<float>(static_cast<double>(g_style7[1]) / st_dec);
    const float win_legal_r = static_cast<float>(static_cast<double>(g_style7[6]) / st_dec);
    const float win_take_r = (g_style7[6] > 0ULL)
        ? std::min(
              1.0F,
              static_cast<float>(
                  static_cast<double>(g_style7[1]) / static_cast<double>(g_style7[6])
              )
          )
        : 1.0F;
    const float riichi_r = static_cast<float>(
        static_cast<double>(g_style7[2]) / std::max(1.0, static_cast<double>(g_style7[5]))
    );
    const float call_r = static_cast<float>(
        static_cast<double>(g_style7[3]) / std::max(1.0, static_cast<double>(g_style7[4]))
    );
    const U64 hc_gen = g_game4[0];
    const U64 ky_gen = g_game4[1];
    hc_total += hc_gen;
    ky_total += ky_gen;
    const float dealin_k = static_cast<float>(
        static_cast<double>(g_game4[2]) / std::max(1.0, static_cast<double>(g_game4[1]))
    );
    const float tsumo_k = static_cast<float>(
        static_cast<double>(g_game4[3]) / std::max(1.0, static_cast<double>(g_game4[1]))
    );

    summary.last_kl_ema = kl_ema;
    summary.last_kl_bc = kl_bc;
    summary.last_entropy = ent;
    summary.last_q_mse = q_mse;
    summary.last_q_mse_pure = q_mse_pure;
    summary.last_q_act_rk4_ce = q_act_rk4_ce;
    summary.last_clip_frac = clip_f;
    summary.last_actor_grad_norm = agn;
    summary.last_critic_grad_norm = cgn;
    summary.last_actor_loss_b1 = actor_loss_b1;
    summary.last_actor_loss_b2a = actor_loss_b2a;
    summary.last_actor_loss_b2b = actor_loss_b2b;
    summary.last_actor_loss_rk4 = actor_loss_rk4;
    summary.last_actor_loss_hlg = actor_loss_hlg;
    summary.last_actor_grad_norm_a = agn_a;
    summary.last_actor_grad_norm_b = agn_b;
    summary.last_critic_grad_norm_a = cgn_a;
    summary.last_critic_grad_norm_b = cgn_b;
    summary.last_critic_ev = critic_ev;
    summary.last_critic_bias = critic_bias;
    summary.last_actor_ema_rel_diff = actor_ema_rel_diff;
    summary.last_win_take_ratio = win_take_r;
    summary.last_critic_ev_east = critic_ev_east;
    summary.last_critic_ev_south = critic_ev_south;
    summary.last_critic_ev_s4 = critic_ev_s4;
    summary.last_critic_bias_east = critic_bias_east;
    summary.last_critic_bias_south = critic_bias_south;
    summary.last_critic_bias_s4 = critic_bias_s4;
    summary.last_ent_disc = ent_cat[0];
    summary.last_ent_riichi = ent_cat[1];
    summary.last_ent_meld = ent_cat[2];
    summary.last_ent_other = ent_cat[3];
    summary.last_event_gru_norm = event_gru_norm;
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    summary.decisions_per_sec =
        (sec > 1.0e-6) ? (static_cast<double>(session_decisions) / sec) : 0.0;
    std::printf(
        "[ddp gen %4d/%d] aq=%.2f ep0_kl=%.2e kl_ema=%.4f ent=%.3f adv=%+.4f clip=%.3f "
        "gn=%.2f/%.2f q_mse=%.4f rk4=%.4f fork_s=%.2f/%.0f%% call=%.1f%% dl=%.2f %.0f "
        "dec/s (%dxGPU)\n",
        gen,
        cfg.gens,
        alpha_q,
        gen_ep0_kl,
        kl_ema,
        ent,
        adv_m,
        clip_f,
        agn,
        cgn,
        q_mse,
        q_rk4,
        ema_fork_slope,
        100.0F * ema_fork_sign,
        100.0F * call_r,
        dealin_k,
        summary.decisions_per_sec,
        W
    );
    std::fflush(stdout);
    if (logf) {
        logf << "{\"gen\":" << gen << ",\"gpus\":" << W
             << ",\"decisions\":" << summary.total_decisions << ",\"alpha_q\":" << alpha_q
             << ",\"gamma\":" << eff_gamma << ",\"gae_lambda\":" << cfg.gae_lambda
             << ",\"kl_old_beta\":" << cfg.kl_old_beta << ",\"kl_unif\":" << cur_kl_unif
             << ",\"rollout_accum\":" << r_accum
             << ",\"critic_replay_gens\":" << cfg.critic_replay_gens
             << ",\"critic_replay_passes\":" << cfg.critic_replay_passes
             << ",\"dr_cv\":" << (cfg.dr_control_variate ? "true" : "false")
             << ",\"cstar_discard\":" << cstar_cat[0] << ",\"cstar_riichi\":" << cstar_cat[1]
             << ",\"cstar_call\":" << cstar_cat[2] << ",\"cstar_other\":" << cstar_cat[3]
             << ",\"cstar_opp\":" << cstar_opp << ",\"opp_cv_scale\":" << cur_opp_cv_scale
             << ",\"edm2_step\":" << edm2_step << ",\"reading_w\":" << cur_reading_target_w
             << ",\"aivat_in_rl\":" << (cfg.aivat_in_rl ? "true" : "false")
             << ",\"aivat_w_l2\":" << last_aivat_w_l2 << ",\"imag_deal_m\":" << cfg.imag_deal_m
             << ",\"imag_deal_n\":" << gen_imag_deal_n
             << ",\"use_muon\":" << (cfg.use_muon ? "true" : "false") << ",\"utility_mode\":\""
             << v72_utility_mode_name(cfg.utility_mode)
             << "\",\"from_scratch\":" << (is_scratch ? "true" : "false")
             << ",\"ep0_init_kl\":" << gen_ep0_kl << ",\"approx_kl\":" << approx_kl
             << ",\"kl_ema\":" << kl_ema << ",\"kl_bc\":" << kl_bc << ",\"eff_kl_bc\":" << eff_kl_bc
             << ",\"entropy\":" << ent << ",\"ent_disc\":" << ent_cat[0]
             << ",\"ent_riichi\":" << ent_cat[1] << ",\"ent_meld\":" << ent_cat[2]
             << ",\"ent_other\":" << ent_cat[3] << ",\"ent_scale\":" << cur_ent_scale
             << ",\"clip_frac\":" << clip_f << ",\"clip_frac_p95\":" << clip_p95
             << ",\"dual_clip_frac\":" << dclip_f << ",\"ratio_dev_mean\":" << rdev_m
             << ",\"adv_mean\":" << adv_m << ",\"adv_std\":" << adv_std
             << ",\"all_act_loss\":" << all_act_l << ",\"dapo_loss\":" << dapo_l
             << ",\"actor_grad_norm\":" << agn << ",\"actor_grad_norm_a\":" << agn_a
             << ",\"actor_grad_norm_b\":" << agn_b << ",\"actor_grad_norm_p95\":" << agn_p95
             << ",\"critic_grad_norm\":" << cgn << ",\"critic_grad_norm_a\":" << cgn_a
             << ",\"critic_grad_norm_b\":" << cgn_b << ",\"critic_grad_norm_p95\":" << cgn_p95
             << ",\"actor/loss_b1\":" << actor_loss_b1 << ",\"actor/loss_b2a\":" << actor_loss_b2a
             << ",\"actor/loss_b2b\":" << actor_loss_b2b << ",\"actor/loss_rk4\":" << actor_loss_rk4
             << ",\"actor/loss_hlg\":" << actor_loss_hlg << ",\"critic_ev\":" << critic_ev
             << ",\"critic_ev_east\":" << critic_ev_east
             << ",\"critic_ev_south\":" << critic_ev_south << ",\"critic_ev_s4\":" << critic_ev_s4
             << ",\"critic_bias\":" << critic_bias << ",\"critic_bias_east\":" << critic_bias_east
             << ",\"critic_bias_south\":" << critic_bias_south
             << ",\"critic_bias_s4\":" << critic_bias_s4
             << ",\"actor_ema_rel_diff\":" << actor_ema_rel_diff
             << ",\"event_gru_norm\":" << event_gru_norm
             << ",\"event_gru_wx_norm\":" << event_gru_wx_norm
             << ",\"event_gru_wh_norm\":" << event_gru_wh_norm
             << ",\"replay_q_mse\":" << replay_q_mse << ",\"replay_rank4_ce\":" << replay_rk4
             << ",\"replay_hlgauss\":" << replay_hlg << ",\"actor_lr\":" << cur_actor_lr
             << ",\"critic_lr\":" << cur_critic_lr << ",\"actor_nonfinite\":" << actor_nf
             << ",\"critic_nonfinite\":" << critic_nf << ",\"nonfinite_steps\":" << nf_gen
             << ",\"nonfinite_total\":" << summary.nonfinite_steps << ",\"q_mse\":" << q_mse
             << ",\"q_loss_total\":" << q_loss_total << ",\"q_act_rk4_ce\":" << q_act_rk4_ce
             << ",\"rank4_ce\":" << q_rk4 << ",\"hlgauss\":" << q_hlg
             << ",\"fork_pairs\":" << summary.fork_pairs_run
             << ",\"fork_gap_slope\":" << ema_fork_slope << ",\"fork_sign_acc\":" << ema_fork_sign
             << ",\"strat_fork_sign_acc\":" << ema_strat_fork_sign
             << ",\"fork_unif_valid\":" << gen_fork_unif_valid
             << ",\"fork_strat_valid\":" << gen_fork_strat_valid
             << ",\"valid_forks_per_mdec\":" << gen_valid_forks_per_mdec
             << ",\"regret_sign_acc\":" << ema_regret_sign
             << ",\"regret_gap_slope\":" << ema_regret_slope
             << ",\"regret_strat_sign_acc\":" << ema_regret_strat_sign
             << ",\"regret_pair_mse\":" << gen_regret_pair_mse
             << ",\"regret_pool_n\":" << gen_regret_pool.n
             << ",\"regret_pred_rms\":" << gen_regret_pool.pred_rms
             << ",\"regret_pool_slope\":" << gen_regret_pool.slope
             << ",\"regret_pool_slope_se\":" << gen_regret_pool.slope_se
             << ",\"regret_pool_corr\":" << gen_regret_pool.corr
             << ",\"regret_pool_sign_acc\":" << gen_regret_pool.sign_acc
             << ",\"tv_verified_gen\":" << gen_tv_verified
             << ",\"tv_verified_total\":" << summary.tv_verified_total
             << ",\"tv_ring_fill\":" << gen_tv_ring_fill
             << ",\"tv_calib_fill\":" << gen_tv_calib_fill
             << ",\"tv_pend_overflow\":" << gen_tv_overflow << ",\"tv_q_mse\":" << gen_tv_q_mse
             << ",\"tv_rk4_ce\":" << gen_tv_rk4_ce << ",\"tv_unif_q_mse\":" << gen_tv_unif.q_mse
             << ",\"tv_unif_rk4_ce\":" << gen_tv_unif.rk4_ce
             << ",\"tv_unif_n\":" << gen_tv_unif.count
             << ",\"tv_active\":" << (tv_active_this_gen ? 1 : 0)
             << ",\"tv_opt_steps\":" << tv_opt_steps_total << ",\"actor_opt_steps\":" << a_step
             << ",\"critic_opt_steps\":" << q_step << ",\"hanchans_done\":" << hc_gen
             << ",\"kyokus_done\":" << ky_gen << ",\"hanchans_total\":" << hc_total
             << ",\"kyokus_total\":" << ky_total << ",\"call_rate\":" << call_r
             << ",\"riichi_rate\":" << riichi_r << ",\"win_chosen_rate\":" << win_ch_r
             << ",\"win_legal_rate\":" << win_legal_r << ",\"win_take_ratio\":" << win_take_r
             << ",\"dealin_per_kyoku\":" << dealin_k << ",\"tsumo_per_kyoku\":" << tsumo_k
             << ",\"gen_ms\":" << gen_ms << ",\"gen_ms_p95\":" << gen_ms_p95
             << ",\"rollout_ms\":" << rollout_ms << ",\"fork_ms\":" << fork_ms
             << ",\"ppo_ms\":" << ppo_ms << ",\"critic_ms\":" << critic_ms
             << ",\"decisions_per_sec\":" << summary.decisions_per_sec << "}\n";
        logf.flush();
    }
}

}  // namespace hydra3::v72::ddp
