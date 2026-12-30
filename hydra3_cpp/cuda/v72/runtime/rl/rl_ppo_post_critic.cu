#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::post_critic_update() {
    replay_ran_this_gen = (replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0);

    // Read co-accumulated G1-TV zero-bootstrap critic losses (unit-matched to q_mse/rank4_ce)
    gh200_tv_loss_queued = false;
    if (tv_active_this_gen) {
        if (use_gh200) {
            if (want_log) {
                ck(cudaMemcpyAsync(
                       gh_sync.h_tv_loss_pin,
                       tv_ring.mb_loss7,
                       7U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "gh200 tv d2h loss7");
                gh200_tv_loss_queued = true;
            }
        } else {
            float h_tv_loss[7]{};
            ck(cudaMemcpyAsync(
                   h_tv_loss,
                   tv_ring.mb_loss7,
                   7U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "tv d2h loss7");
            ck(cudaStreamSynchronize(stream), "tv loss sync");
            const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                static_cast<float>(std::max(1, tv_mb_runs_this_gen));
            const float tv_mse_raw = cfg.dist_q_rank4 ? h_tv_loss[5] : h_tv_loss[1];
            const float tv_mse_div =
                tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
            gen_tv_q_loss_total = h_tv_loss[1] / tv_norm;
            gen_tv_q_mse = tv_mse_raw / tv_mse_div;
            gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                ? (h_tv_loss[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                : 0.0F;
            gen_tv_rk4_ce = h_tv_loss[2] / (tv_norm * tv_rk4_base);
            summary.last_tv_q_mse = gen_tv_q_mse;
            summary.last_tv_rk4_ce = gen_tv_rk4_ce;
        }
    }
    critic_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cr0).count();

    // Update EMA weights & sync KL reference (continuous EMA or NashPG periodic hard snapshot)
    if (!critic_only && do_opt_step) {
        actor.update_ema(cur_ema_beta, stream);
        if (actor_eval_ema.ptr != nullptr) {
            launch_v72_ema_update_f32(
                actor.total_numel,
                actor.master_f32,
                actor_eval_ema.ptr,
                cfg.eval_ema_beta,
                stream
            );
        }
        if (cfg.enable_edm2_ema && actor_edm2_0.ptr != nullptr && actor_edm2_1.ptr != nullptr) {
            ++edm2_step;
            const float edm2_b0 = edm2_power_ema_beta_rl(edm2_step, edm2_gamma0);
            const float edm2_b1 = edm2_power_ema_beta_rl(edm2_step, edm2_gamma1);
            launch_v72_ema_update_f32(
                actor.total_numel,
                actor.master_f32,
                actor_edm2_0.ptr,
                edm2_b0,
                stream
            );
            launch_v72_ema_update_f32(
                actor.total_numel,
                actor.master_f32,
                actor_edm2_1.ptr,
                edm2_b1,
                stream
            );
        }
        // Sync on the first RL actor step (rl_gen == 1 / win_start_rl == 1) so
        // ref_reset_every > 1 never freezes the KL reference at gen-0 random noise.
        if (cfg.ref_reset_every <= 0 || rl_gen == 1 || win_start_rl == 1 ||
            (rl_gen % cfg.ref_reset_every) == 0) {
            sync_eval_clone_from_ema(actor, actor_ema, stream);
        }
    }
    const float eff_privq_ema =
        critic_only ? std::min(cfg.privq_ema_beta, 0.90F) : cfg.privq_ema_beta;
    privq.update_ema(eff_privq_ema, stream);
    sync_eval_clone_from_ema(privq, privq_ema, stream);
    if (want_log) {
        ck(cudaMemsetAsync(rb.ema_rel_diff2, 0, 2U * sizeof(double), stream), "zero ema_rd2");
        launch_v72_param_rel_diff2(
            actor.total_numel,
            actor.master_f32,
            actor.ema_f32,
            rb.ema_rel_diff2,
            stream
        );
        ck(cudaMemsetAsync(rb.eg_norm_stats3, 0, 3U * sizeof(double), stream), "zero egnorm3");
        if (acfg.enable_event_gru && actor.f32.eg_dw1_w != nullptr &&
            actor.f32.eg_dw2_w != nullptr && actor.f32.eg_gru_wx != nullptr &&
            actor.f32.eg_gru_wh != nullptr) {
            const Sz dw_n = static_cast<Sz>(acfg.event_conv_k) * static_cast<Sz>(acfg.event_dim);
            const Sz gru_n = static_cast<Sz>(acfg.event_dim) * 3U * static_cast<Sz>(acfg.event_dim);
            const Sz max_n = std::max(dw_n, gru_n);
            const unsigned int eg_blks =
                static_cast<unsigned int>(std::min<Sz>(128U, (max_n + 255U) / 256U));
            if (eg_blks > 0U) {
                launch_v72_rl_event_gru_norm(
                    eg_blks,
                    {actor.f32.eg_dw1_w,
                     actor.f32.eg_dw2_w,
                     actor.f32.eg_gru_wx,
                     actor.f32.eg_gru_wh,
                     rb.eg_norm_stats3,
                     dw_n,
                     gru_n},
                    stream
                );
                ck(cudaGetLastError(), "rl event_gru_norm");
            }
        }
    }
    summary.gens_done = gen;

    if (vr2_active) {
        ck(cudaEventSynchronize(rb.aivat_gram_ev), "rl sync vr2 gram");
        if (!has_aivat_gram) {
            for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                ema_aivat_gram[i] = rb.h_aivat_gram_pinned[i];
            }
            has_aivat_gram = true;
        } else {
            for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                ema_aivat_gram[i] = 0.85 * ema_aivat_gram[i] + 0.15 * rb.h_aivat_gram_pinned[i];
            }
        }
        last_aivat_w_l2 = v72_solve_vr2_ridge_corr(
            ema_aivat_gram,
            kV72Vr2RidgeDim,
            rb.h_aivat_w_pinned,
            4.0F,
            0.002
        );
        if (cfg.imag_deal_m > 0 &&
            ema_aivat_gram[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <= 1.0e-12) {
            rb.h_aivat_w_pinned[kV72AivatChannels] = init_w_ch20;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl h2d vr2 w");
        summary.last_aivat_w_l2 = last_aivat_w_l2;
    }
    if (use_gh200 && gh200_ep0_pending) {
        ck(cudaEventSynchronize(gh_sync.ep0_ev), "gh200 sync ep0 kl");
        const float n_act = std::max(1.0F, gh_sync.h_ep0_pin[4]);
        gen_ep0_kl = gh_sync.h_ep0_pin[3] / n_act;
        summary.max_ep0_init_kl = std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
        gh200_ep0_pending = false;
    }
    if (want_log && tv_ring.enabled() && gen_tv_calib_fill > 0) {
        ++rng_tick;
        const bool pure_vhead_tv = (cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F);
        gen_tv_unif = detail::v72_eval_tv_uniform_ema(
            tv_ring,
            privq_ema,
            ws_privq,
            payoff_vec,
            gen_tv_calib_fill,
            cfg.seed,
            rng_tick,
            make_v72_rng_stream(V72RngDomain::TvGather, 0, 1),
            stream,
            cfg.multi_lambda,
            cfg.utility_mode,
            cfg.uma_lambda,
            pure_vhead_tv
        );
        summary.last_tv_unif_q_mse = gen_tv_unif.q_mse;
        summary.last_tv_unif_rk4_ce = gen_tv_unif.rk4_ce;
        summary.last_tv_unif_n = gen_tv_unif.count;
    }
}

}  // namespace hydra3::v72::rl
