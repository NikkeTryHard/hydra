#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::emit_generation_log() {
    if (want_log) {
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 8,
               rb.critic_loss7,
               7U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h crloss");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 26,
               privq_gn_base + 4,
               4U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h cgn4");
        ck(cudaMemcpyAsync(
               rb.h_metrics_pinned + 39,
               rb.replay_loss7,
               7U * sizeof(float),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h rplloss");
        ck(cudaMemcpyAsync(
               rb.h_diag_f64_pinned,
               rb.critic_ev_stats6,
               6U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h cev6");
        ck(cudaMemcpyAsync(
               rb.h_diag_f64_pinned + 6,
               rb.ema_rel_diff2,
               2U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h emard2");
        ck(cudaMemcpyAsync(
               rb.h_diag_f64_pinned + 8,
               rb.stage_critic_ev15,
               15U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h scev15");
        ck(cudaMemcpyAsync(
               rb.h_diag_f64_pinned + 23,
               rb.cat_ent_stats8,
               8U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h cent8");
        ck(cudaMemcpyAsync(
               rb.h_diag_f64_pinned + 31,
               rb.eg_norm_stats3,
               3U * sizeof(double),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h egnorm3");
        ck(cudaMemcpyAsync(
               rb.h_sd_pinned + 1,
               rb.style_stats7,
               7U * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h style7");
        ck(cudaMemcpyAsync(
               rb.h_sd_pinned + 8,
               rb.game_stats4,
               4U * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h game4");
        ck(cudaMemsetAsync(rb.game_stats4, 0, 4U * sizeof(U32), stream), "zero game4");
        ck(cudaMemcpyAsync(
               rb.h_sd_pinned + 13,
               privq_nf_ptr,
               sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "d2h cnf");
        reset_nonfinite_accum(opt_actor_muon, opt_actor);
        reset_nonfinite_accum(opt_privq_muon, opt_privq);
        ck(cudaStreamSynchronize(stream), "sync rl log");
        if (use_gh200 && gh200_tv_loss_queued) {
            const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                static_cast<float>(std::max(1, tv_mb_runs_this_gen));
            const float tv_mse_raw =
                cfg.dist_q_rank4 ? gh_sync.h_tv_loss_pin[5] : gh_sync.h_tv_loss_pin[1];
            const float tv_mse_div =
                tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
            gen_tv_q_loss_total = gh_sync.h_tv_loss_pin[1] / tv_norm;
            gen_tv_q_mse = tv_mse_raw / tv_mse_div;
            gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                ? (gh_sync.h_tv_loss_pin[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                : 0.0F;
            gen_tv_rk4_ce = gh_sync.h_tv_loss_pin[2] / (tv_norm * tv_rk4_base);
            summary.last_tv_q_mse = gen_tv_q_mse;
            summary.last_tv_rk4_ce = gen_tv_rk4_ce;
        }
        const double gen_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
                .count();
        const float gen_ms_p95 = detail::rolling_p95(win_gen_ms, static_cast<float>(gen_ms));
        const float n_act = std::max(1.0F, rb.h_metrics_pinned[4]);
        gen_kl_ema = critic_only ? 0.0F : (rb.h_metrics_pinned[0] / n_act);
        gen_kl_bc = (critic_only || !want_bc_fwd) ? 0.0F : (rb.h_metrics_pinned[1] / n_act);
        gen_ent = critic_only ? 0.0F : (rb.h_metrics_pinned[2] / n_act);
        gen_approx_kl = critic_only ? 0.0F : (rb.h_metrics_pinned[3] / n_act);
        const float all_act_loss = critic_only ? 0.0F : (rb.h_metrics_pinned[6] / act_div);
        const float dapo_loss = critic_only ? 0.0F : (rb.h_metrics_pinned[7] / act_div);
        const float pd_n = std::max(1.0F, rb.h_metrics_pinned[17]);
        const float clip_frac = critic_only ? 0.0F : (rb.h_metrics_pinned[15] / pd_n);
        const float dual_clip_frac = critic_only ? 0.0F : (rb.h_metrics_pinned[16] / pd_n);
        const float adv_mean = critic_only ? 0.0F : (rb.h_metrics_pinned[18] / pd_n);
        const float adv_var = critic_only
            ? 0.0F
            : std::max(0.0F, (rb.h_metrics_pinned[19] / pd_n) - adv_mean * adv_mean);
        const float adv_std = std::sqrt(adv_var);
        const float ratio_dev_mean = critic_only ? 0.0F : (rb.h_metrics_pinned[20] / pd_n);
        const bool actor_stepped = (!critic_only && do_opt_step);
        const float actor_gn =
            actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 0])) : 0.0F;
        const float actor_gn_a =
            actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 1])) : 0.0F;
        const float actor_gn_b =
            actor_stepped ? std::sqrt(std::max(0.0F, rb.h_metrics_pinned[21 + 2])) : 0.0F;
        const float critic_gn = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 0]));
        const float critic_gn_a = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 1]));
        const float critic_gn_b = std::sqrt(std::max(0.0F, rb.h_metrics_pinned[26 + 2]));
        const float actor_gn_p95 = detail::rolling_p95(win_agn, actor_gn);
        const float critic_gn_p95 = detail::rolling_p95(win_cgn, critic_gn);
        const float clip_frac_p95 = detail::rolling_p95(win_clip, clip_frac);
        const U32 actor_nf = rb.h_sd_pinned[12];
        const U32 critic_nf = rb.h_sd_pinned[13];
        const U32 nf_gen = actor_nf + critic_nf;
        summary.nonfinite_steps += static_cast<U64>(nf_gen);

        // Live actor auxiliary loss7 telemetry (unit-unweighted per-head averages)
        const float actor_loss_rk4 = (!critic_only && !eff_skip_actor_vh && eff_actor_rk4_w > 0.0F)
            ? (rb.h_metrics_pinned[31 + 2] / (act_div * eff_actor_rk4_w))
            : 0.0F;
        const float actor_loss_hlg = (!critic_only && !eff_skip_actor_vh && eff_actor_hlg_w > 0.0F)
            ? (rb.h_metrics_pinned[31 + 3] / (act_div * eff_actor_hlg_w))
            : 0.0F;
        const float actor_loss_b1 = (!critic_only && cfg.b1_weight > 0.0F)
            ? (rb.h_metrics_pinned[31 + 4] / (act_div * cfg.b1_weight))
            : 0.0F;
        const float actor_loss_b2a = (!critic_only && cfg.b2_weight > 0.0F)
            ? (rb.h_metrics_pinned[31 + 5] / (act_div * cfg.b2_weight))
            : 0.0F;
        const float actor_loss_b2b = (!critic_only && cfg.b2_weight > 0.0F)
            ? (rb.h_metrics_pinned[31 + 6] / (act_div * cfg.b2_weight))
            : 0.0F;

        // Critic explained variance, bias, and actor-vs-EMA relative L2 distance
        const double cev_cnt = rb.h_diag_f64_pinned[5];
        float critic_ev = 0.0F;
        float critic_bias = 0.0F;
        if (cev_cnt > 1.0) {
            const double mean_y = rb.h_diag_f64_pinned[0] / cev_cnt;
            const double var_y = std::max(0.0, rb.h_diag_f64_pinned[1] / cev_cnt - mean_y * mean_y);
            const double bias_d = rb.h_diag_f64_pinned[3] / cev_cnt;
            const double var_e = std::max(0.0, rb.h_diag_f64_pinned[4] / cev_cnt - bias_d * bias_d);
            critic_bias = static_cast<float>(bias_d);
            critic_ev = (var_y > 1.0e-12) ? static_cast<float>(1.0 - var_e / var_y) : 0.0F;
        }
        const double ema_d2 = std::max(0.0, rb.h_diag_f64_pinned[6]);
        const double ema_w2 = rb.h_diag_f64_pinned[7];
        const float actor_ema_rel_diff =
            (ema_w2 > 1.0e-20) ? static_cast<float>(std::sqrt(ema_d2 / ema_w2)) : 0.0F;
        auto calc_stage_ev_bias = [](const double* st5, float& ev_out, float& bias_out) noexcept {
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
        calc_stage_ev_bias(rb.h_diag_f64_pinned + 8, critic_ev_east, critic_bias_east);
        calc_stage_ev_bias(rb.h_diag_f64_pinned + 13, critic_ev_south, critic_bias_south);
        calc_stage_ev_bias(rb.h_diag_f64_pinned + 18, critic_ev_s4, critic_bias_s4);
        float ent_cat[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (int k = 0; k < 4; ++k) {
            const double ce_cnt = rb.h_diag_f64_pinned[27 + k];
            ent_cat[k] =
                (ce_cnt > 0.0) ? static_cast<float>(rb.h_diag_f64_pinned[23 + k] / ce_cnt) : 0.0F;
        }
        const double eg_dw2 = std::max(0.0, rb.h_diag_f64_pinned[31]);
        const double eg_wx2 = std::max(0.0, rb.h_diag_f64_pinned[32]);
        const double eg_wh2 = std::max(0.0, rb.h_diag_f64_pinned[33]);
        const float event_gru_wx_norm = static_cast<float>(std::sqrt(eg_wx2));
        const float event_gru_wh_norm = static_cast<float>(std::sqrt(eg_wh2));
        const float event_gru_norm = static_cast<float>(std::sqrt(eg_dw2 + eg_wx2 + eg_wh2));

        // Exact hero-only playstyle rates (win_chosen & win_legal share identical denominator!)
        const float st_dec = std::max(1.0F, static_cast<float>(rb.h_sd_pinned[1]));
        const float win_ch_rate = static_cast<float>(rb.h_sd_pinned[2]) / st_dec;
        gen_win_legal_rate = static_cast<float>(rb.h_sd_pinned[7]) / st_dec;
        const float win_take_ratio = (rb.h_sd_pinned[7] > 0U)
            ? std::min(
                  1.0F,
                  static_cast<float>(rb.h_sd_pinned[2]) / static_cast<float>(rb.h_sd_pinned[7])
              )
            : 1.0F;
        const float riichi_ch_rate = static_cast<float>(rb.h_sd_pinned[3]) /
            std::max(1.0F, static_cast<float>(rb.h_sd_pinned[6]));
        const float call_rate = static_cast<float>(rb.h_sd_pinned[4]) /
            std::max(1.0F, static_cast<float>(rb.h_sd_pinned[5]));
        const U32 hanchans_gen = rb.h_sd_pinned[8];
        const U32 kyokus_gen = rb.h_sd_pinned[9];
        hanchans_total += static_cast<U64>(hanchans_gen);
        kyokus_total += static_cast<U64>(kyokus_gen);
        const float dealin_per_kyoku =
            static_cast<float>(rb.h_sd_pinned[10]) / std::max(1.0F, static_cast<float>(kyokus_gen));
        const float tsumo_per_kyoku =
            static_cast<float>(rb.h_sd_pinned[11]) / std::max(1.0F, static_cast<float>(kyokus_gen));

        const float cr_div = static_cast<float>(std::max(1, cfg.critic_epochs * num_mb_critic));
        const float ro_div = cr_div * std::max(eff_ro_w, 1.0e-4F);
        const float q_loss_total =
            skip_ro_critic ? gen_tv_q_loss_total : (rb.h_metrics_pinned[8 + 1] / ro_div);
        const float q_mse_pure = skip_ro_critic
            ? gen_tv_q_mse
            : (cfg.dist_q_rank4
                   ? (rb.h_metrics_pinned[8 + 5] / (ro_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                   : q_loss_total);
        const float q_act_rk4_ce = skip_ro_critic
            ? gen_tv_q_act_rk4_ce
            : (cfg.dist_q_rank4
                   ? (rb.h_metrics_pinned[8 + 4] / (ro_div * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                   : 0.0F);
        const float q_mse = q_mse_pure;
        const float q_rk4_ce = skip_ro_critic
            ? gen_tv_rk4_ce
            : (rb.h_metrics_pinned[8 + 2] / (ro_div * std::max(cfg.rank4_weight, 1.0F)));
        const float q_hlg = skip_ro_critic
            ? 0.0F
            : (rb.h_metrics_pinned[8 + 3] / (ro_div * std::max(cfg.hlgauss_weight, 1.0e-4F)));
        const float rpl_div = static_cast<float>(std::max(1, cfg.critic_replay_passes));
        const float replay_q_mse = replay_ran_this_gen
            ? (cfg.dist_q_rank4
                   ? (rb.h_metrics_pinned[39 + 5] / (rpl_div * std::max(cfg.q_mse_weight, 1.0e-4F)))
                   : (rb.h_metrics_pinned[39 + 1] / rpl_div))
            : 0.0F;
        const float replay_rk4_ce = replay_ran_this_gen
            ? (rb.h_metrics_pinned[39 + 2] / (rpl_div * std::max(cfg.rank4_weight, 1.0F)))
            : 0.0F;
        const float replay_hlg = replay_ran_this_gen
            ? (rb.h_metrics_pinned[39 + 3] / (rpl_div * std::max(cfg.hlgauss_weight, 1.0e-4F)))
            : 0.0F;
        summary.actor_opt_steps = static_cast<U64>(actor_opt_step);
        summary.critic_opt_steps = static_cast<U64>(privq_opt_step);
        summary.last_kl_ema = gen_kl_ema;
        summary.last_kl_bc = gen_kl_bc;
        summary.last_entropy = gen_ent;
        summary.last_q_mse = q_mse;
        summary.last_q_mse_pure = q_mse_pure;
        summary.last_q_act_rk4_ce = q_act_rk4_ce;
        summary.last_clip_frac = clip_frac;
        summary.last_actor_grad_norm = actor_gn;
        summary.last_critic_grad_norm = critic_gn;
        summary.last_actor_loss_b1 = actor_loss_b1;
        summary.last_actor_loss_b2a = actor_loss_b2a;
        summary.last_actor_loss_b2b = actor_loss_b2b;
        summary.last_actor_loss_rk4 = actor_loss_rk4;
        summary.last_actor_loss_hlg = actor_loss_hlg;
        summary.last_actor_grad_norm_a = actor_gn_a;
        summary.last_actor_grad_norm_b = actor_gn_b;
        summary.last_critic_grad_norm_a = critic_gn_a;
        summary.last_critic_grad_norm_b = critic_gn_b;
        summary.last_critic_ev = critic_ev;
        summary.last_critic_bias = critic_bias;
        summary.last_actor_ema_rel_diff = actor_ema_rel_diff;
        summary.last_win_take_ratio = win_take_ratio;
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
            "[gen %4d/%d] aq=%.2f ep0_kl=%.2e kl_ema=%.4f ent=%.3f adv=%+.4f clip=%.3f "
            "gn=%.2f/%.2f q_mse=%.4f rk4=%.4f fork_s=%.2f/%.0f%% call=%.1f%% dl=%.2f "
            "sd=%u %.0f dec/s\n",
            gen,
            cfg.gens,
            alpha_q,
            gen_ep0_kl,
            gen_kl_ema,
            gen_ent,
            adv_mean,
            clip_frac,
            actor_gn,
            critic_gn,
            q_mse,
            q_rk4_ce,
            ema_fork_slope,
            100.0F * ema_fork_sign,
            100.0F * call_rate,
            dealin_per_kyoku,
            sd_gen_states,
            summary.decisions_per_sec
        );
        std::fflush(stdout);
        if (logf) {
            logf << "{\"gen\":" << gen << ",\"decisions\":" << summary.total_decisions
                 << ",\"alpha_q\":" << alpha_q << ",\"gamma\":" << eff_gamma
                 << ",\"gae_lambda\":" << cfg.gae_lambda << ",\"kl_old_beta\":" << cfg.kl_old_beta
                 << ",\"kl_unif\":" << cur_kl_unif
                 << ",\"use_muon\":" << (cfg.use_muon ? "true" : "false")
                 << ",\"dr_cv\":" << (cfg.dr_control_variate ? "true" : "false")
                 << ",\"cstar_discard\":" << cstar_cat[0] << ",\"cstar_riichi\":" << cstar_cat[1]
                 << ",\"cstar_call\":" << cstar_cat[2] << ",\"cstar_other\":" << cstar_cat[3]
                 << ",\"cstar_opp\":" << cstar_opp << ",\"opp_cv_scale\":" << cur_opp_cv_scale
                 << ",\"edm2_step\":" << edm2_step << ",\"reading_w\":" << cur_reading_target_w
                 << ",\"aivat_in_rl\":" << (cfg.aivat_in_rl ? "true" : "false")
                 << ",\"aivat_w_l2\":" << last_aivat_w_l2 << ",\"imag_deal_m\":" << cfg.imag_deal_m
                 << ",\"imag_deal_n\":" << gen_imag_deal_n << ",\"utility_mode\":\""
                 << v72_utility_mode_name(cfg.utility_mode)
                 << "\",\"from_scratch\":" << (is_scratch ? "true" : "false")
                 << ",\"ep0_init_kl\":" << gen_ep0_kl << ",\"approx_kl\":" << gen_approx_kl
                 << ",\"kl_ema\":" << gen_kl_ema << ",\"kl_bc\":" << gen_kl_bc
                 << ",\"eff_kl_bc\":" << eff_kl_bc << ",\"entropy\":" << gen_ent
                 << ",\"ent_disc\":" << ent_cat[0] << ",\"ent_riichi\":" << ent_cat[1]
                 << ",\"ent_meld\":" << ent_cat[2] << ",\"ent_other\":" << ent_cat[3]
                 << ",\"ent_scale\":" << cur_ent_scale << ",\"clip_frac\":" << clip_frac
                 << ",\"clip_frac_p95\":" << clip_frac_p95
                 << ",\"dual_clip_frac\":" << dual_clip_frac
                 << ",\"ratio_dev_mean\":" << ratio_dev_mean << ",\"adv_mean\":" << adv_mean
                 << ",\"adv_std\":" << adv_std << ",\"all_act_loss\":" << all_act_loss
                 << ",\"dapo_loss\":" << dapo_loss << ",\"actor_grad_norm\":" << actor_gn
                 << ",\"actor_grad_norm_a\":" << actor_gn_a
                 << ",\"actor_grad_norm_b\":" << actor_gn_b
                 << ",\"actor_grad_norm_p95\":" << actor_gn_p95
                 << ",\"critic_grad_norm\":" << critic_gn
                 << ",\"critic_grad_norm_a\":" << critic_gn_a
                 << ",\"critic_grad_norm_b\":" << critic_gn_b
                 << ",\"critic_grad_norm_p95\":" << critic_gn_p95
                 << ",\"actor/loss_b1\":" << actor_loss_b1
                 << ",\"actor/loss_b2a\":" << actor_loss_b2a
                 << ",\"actor/loss_b2b\":" << actor_loss_b2b
                 << ",\"actor/loss_rk4\":" << actor_loss_rk4
                 << ",\"actor/loss_hlg\":" << actor_loss_hlg << ",\"critic_ev\":" << critic_ev
                 << ",\"critic_ev_east\":" << critic_ev_east
                 << ",\"critic_ev_south\":" << critic_ev_south
                 << ",\"critic_ev_s4\":" << critic_ev_s4 << ",\"critic_bias\":" << critic_bias
                 << ",\"critic_bias_east\":" << critic_bias_east
                 << ",\"critic_bias_south\":" << critic_bias_south
                 << ",\"critic_bias_s4\":" << critic_bias_s4
                 << ",\"actor_ema_rel_diff\":" << actor_ema_rel_diff
                 << ",\"event_gru_norm\":" << event_gru_norm
                 << ",\"event_gru_wx_norm\":" << event_gru_wx_norm
                 << ",\"event_gru_wh_norm\":" << event_gru_wh_norm
                 << ",\"replay_q_mse\":" << replay_q_mse << ",\"replay_rank4_ce\":" << replay_rk4_ce
                 << ",\"replay_hlgauss\":" << replay_hlg << ",\"actor_lr\":" << cur_actor_lr
                 << ",\"critic_lr\":" << cur_critic_lr << ",\"actor_nonfinite\":" << actor_nf
                 << ",\"critic_nonfinite\":" << critic_nf << ",\"nonfinite_steps\":" << nf_gen
                 << ",\"nonfinite_total\":" << summary.nonfinite_steps << ",\"q_mse\":" << q_mse
                 << ",\"q_loss_total\":" << q_loss_total << ",\"q_act_rk4_ce\":" << q_act_rk4_ce
                 << ",\"rank4_ce\":" << q_rk4_ce << ",\"hlgauss\":" << q_hlg
                 << ",\"fork_pairs\":" << summary.fork_pairs_run
                 << ",\"fork_gap_slope\":" << ema_fork_slope
                 << ",\"fork_sign_acc\":" << ema_fork_sign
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
                 << ",\"tv_opt_steps\":" << tv_opt_steps_total
                 << ",\"actor_opt_steps\":" << actor_opt_step
                 << ",\"critic_opt_steps\":" << privq_opt_step
                 << ",\"search_distill_gen_states\":" << sd_gen_states
                 << ",\"search_distill_total_states\":" << summary.search_distill_states
                 << ",\"hanchans_done\":" << hanchans_gen << ",\"kyokus_done\":" << kyokus_gen
                 << ",\"hanchans_total\":" << hanchans_total << ",\"kyokus_total\":" << kyokus_total
                 << ",\"call_rate\":" << call_rate << ",\"riichi_rate\":" << riichi_ch_rate
                 << ",\"win_chosen_rate\":" << win_ch_rate
                 << ",\"win_legal_rate\":" << gen_win_legal_rate
                 << ",\"win_take_ratio\":" << win_take_ratio
                 << ",\"dealin_per_kyoku\":" << dealin_per_kyoku
                 << ",\"tsumo_per_kyoku\":" << tsumo_per_kyoku << ",\"gen_ms\":" << gen_ms
                 << ",\"gen_ms_p95\":" << gen_ms_p95 << ",\"rollout_ms\":" << rollout_ms
                 << ",\"fork_ms\":" << fork_ms << ",\"ppo_ms\":" << ppo_ms
                 << ",\"critic_ms\":" << critic_ms
                 << ",\"decisions_per_sec\":" << summary.decisions_per_sec << "}\n";
            logf.flush();
        }
    }
}

}  // namespace hydra3::v72::rl
