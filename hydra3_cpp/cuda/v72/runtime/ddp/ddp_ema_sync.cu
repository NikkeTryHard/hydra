#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::sync_ema_and_finalize_gen(int gen) {
    // Read co-accumulated G1-TV zero-bootstrap critic losses across all ranks
    gh200_tv_loss_queued = false;
    if (tv_active_this_gen) {
        if (all_gh200) {
            if (want_log) {
                for (int r = 0; r < W; ++r) {
                    auto& rkt = *ranks[static_cast<Sz>(r)];
                    ck(cudaSetDevice(rkt.dev), "ddp gh tv ldev");
                    ck(cudaMemcpyAsync(
                           rkt.gh_tv_loss_pin,
                           rkt.tv_ring.mb_loss7,
                           7U * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           rkt.stream
                       ),
                       "ddp gh tv l7");
                }
                gh200_tv_loss_queued = true;
            }
        } else {
            float sum_tv_l[7]{};
            for (int r = 0; r < W; ++r) {
                auto& rkt = *ranks[static_cast<Sz>(r)];
                ck(cudaSetDevice(rkt.dev), "ddp tv ldev");
                float h_tv_l[7]{};
                ck(cudaMemcpyAsync(
                       h_tv_l,
                       rkt.tv_ring.mb_loss7,
                       7U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       rkt.stream
                   ),
                   "ddp tv l7");
                ck(cudaStreamSynchronize(rkt.stream), "ddp tv lsync");
                for (int k = 0; k < 7; ++k) {
                    sum_tv_l[k] += h_tv_l[k];
                }
            }
            const float tv_norm = std::max(cfg.tv_critic_weight, 1.0e-4F) *
                static_cast<float>(std::max(1, tv_mb_runs_this_gen));
            const float tv_mse_raw = cfg.dist_q_rank4 ? sum_tv_l[5] : sum_tv_l[1];
            const float tv_mse_div =
                tv_norm * (cfg.dist_q_rank4 ? std::max(cfg.q_mse_weight, 1.0e-4F) : 1.0F);
            gen_tv_q_loss_total = sum_tv_l[1] / tv_norm;
            gen_tv_q_mse = tv_mse_raw / tv_mse_div;
            gen_tv_q_act_rk4_ce = cfg.dist_q_rank4
                ? (sum_tv_l[4] / (tv_norm * std::max(cfg.q_rk4_weight, 1.0e-4F)))
                : 0.0F;
            gen_tv_rk4_ce = sum_tv_l[2] / (tv_norm * tv_rk4_base);
            summary.last_tv_q_mse = gen_tv_q_mse;
            summary.last_tv_rk4_ce = gen_tv_rk4_ce;
        }
    }
    critic_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cr0).count();

    // 4. EMA sync on all ranks (continuous EMA or NashPG periodic hard reference snapshot)
    eff_privq_ema = critic_only ? std::min(cfg.privq_ema_beta, 0.90F) : cfg.privq_ema_beta;
    // Sync on the first RL actor step (rl_gen == 1 / win_start_rl == 1) so
    // ref_reset_every > 1 never freezes the KL reference at gen-0 random noise.
    sync_actor_ref =
        (cfg.ref_reset_every <= 0 || rl_gen == 1 || win_start_rl == 1 ||
         (rl_gen % cfg.ref_reset_every) == 0);
    do_edm2_update = (!critic_only && do_opt_step && cfg.enable_edm2_ema);
    edm2_b0 = 0.0F;
    edm2_b1 = 0.0F;
    if (do_edm2_update) {
        ++edm2_step;
        edm2_b0 = edm2_power_ema_beta_ddp(edm2_step, edm2_gamma0);
        edm2_b1 = edm2_power_ema_beta_ddp(edm2_step, edm2_gamma1);
    }
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        if (!critic_only && do_opt_step) {
            rk.actor.update_ema(cur_ema_beta, rk.stream);
            if (r == 0 && rk.eval_ema_f32 != nullptr) {
                launch_v72_ema_update_f32(
                    rk.actor.total_numel,
                    rk.actor.master_f32,
                    rk.eval_ema_f32,
                    cfg.eval_ema_beta,
                    rk.stream
                );
            }
            if (r == 0 && do_edm2_update && rk.actor_edm2_0_f32 != nullptr &&
                rk.actor_edm2_1_f32 != nullptr) {
                launch_v72_ema_update_f32(
                    rk.actor.total_numel,
                    rk.actor.master_f32,
                    rk.actor_edm2_0_f32,
                    edm2_b0,
                    rk.stream
                );
                launch_v72_ema_update_f32(
                    rk.actor.total_numel,
                    rk.actor.master_f32,
                    rk.actor_edm2_1_f32,
                    edm2_b1,
                    rk.stream
                );
            }
            if (sync_actor_ref) {
                ck(cudaMemcpyAsync(
                       rk.actor_ema.master_f32,
                       rk.actor.ema_f32,
                       a_numel * 4U,
                       cudaMemcpyDeviceToDevice,
                       rk.stream
                   ),
                   "ae");
                rk.actor_ema.sync_bf16_from_f32(rk.stream);
            }
        }
        rk.privq.update_ema(eff_privq_ema, rk.stream);
        ck(cudaMemcpyAsync(
               rk.privq_ema.master_f32,
               rk.privq.ema_f32,
               q_numel * 4U,
               cudaMemcpyDeviceToDevice,
               rk.stream
           ),
           "qe");
        rk.privq_ema.sync_bf16_from_f32(rk.stream);
        if (want_log && r == 0) {
            ck(cudaMemsetAsync(rk.ema_rd2, 0, 2U * sizeof(double), rk.stream), "ddp zemard2");
            launch_v72_param_rel_diff2(
                rk.actor.total_numel,
                rk.actor.master_f32,
                rk.actor.ema_f32,
                rk.ema_rd2,
                rk.stream
            );
            ck(cudaMemsetAsync(rk.eg_norm_stats3, 0, 3U * sizeof(double), rk.stream), "ddp zegn3");
            if (acfg.enable_event_gru && rk.actor.f32.eg_dw1_w != nullptr &&
                rk.actor.f32.eg_dw2_w != nullptr && rk.actor.f32.eg_gru_wx != nullptr &&
                rk.actor.f32.eg_gru_wh != nullptr) {
                const Sz dw_n =
                    static_cast<Sz>(acfg.event_conv_k) * static_cast<Sz>(acfg.event_dim);
                const Sz gru_n =
                    static_cast<Sz>(acfg.event_dim) * 3U * static_cast<Sz>(acfg.event_dim);
                const Sz max_n = std::max(dw_n, gru_n);
                const unsigned int eg_blks =
                    static_cast<unsigned int>(std::min<Sz>(128U, (max_n + 255U) / 256U));
                if (eg_blks > 0U) {
                    ck(launch_v72_ddp_event_gru_norm(
                           {rk.actor.f32.eg_dw1_w,
                            rk.actor.f32.eg_dw2_w,
                            rk.actor.f32.eg_gru_wx,
                            rk.actor.f32.eg_gru_wh,
                            rk.eg_norm_stats3,
                            dw_n,
                            gru_n},
                           eg_blks,
                           rk.stream
                       ),
                       "ddp event_gru_norm");
                }
            }
        }
    });
    summary.gens_done = gen;
    gen_imag_deal_n = 0;
    if (cfg.imag_deal_m > 0) {
        for (int r = 0; r < W; ++r) {
            gen_imag_deal_n += ranks[static_cast<Sz>(r)]->gen_imag_deal_n;
        }
        summary.last_imag_deal_n = gen_imag_deal_n;
    }
    if (vr2_active) {
        double sum_gram[kV72Vr2GramDoubles]{};
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "ddp vr2 dev");
            ck(cudaEventSynchronize(rk.aivat_gram_ev), "ddp sync vr2 gram");
            for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                sum_gram[i] += rk.h_aivat_gram_pin[i];
            }
        }
        if (!has_aivat_gram) {
            for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                ema_aivat_gram[i] = sum_gram[i];
            }
            has_aivat_gram = true;
        } else {
            for (int i = 0; i < kV72Vr2GramDoubles; ++i) {
                ema_aivat_gram[i] = 0.85 * ema_aivat_gram[i] + 0.15 * sum_gram[i];
            }
        }
        float shared_w[kV72Vr2RidgeDim]{};
        last_aivat_w_l2 =
            v72_solve_vr2_ridge_corr(ema_aivat_gram, kV72Vr2RidgeDim, shared_w, 4.0F, 0.002);
        if (cfg.imag_deal_m > 0 &&
            ema_aivat_gram[kV72AivatChannels * kV72Vr2RidgeDim + kV72AivatChannels] <= 1.0e-12) {
            shared_w[kV72AivatChannels] = init_w_ch20;
        }
        summary.last_aivat_w_l2 = last_aivat_w_l2;
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            for (int i = 0; i < kV72Vr2RidgeDim; ++i) {
                rk.h_aivat_w_pin[i] = shared_w[i];
            }
            ck(cudaMemcpyAsync(
                   rk.aivat_w_lag,
                   rk.h_aivat_w_pin,
                   static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   rk.stream
               ),
               "ddp h2d vr2 w");
        });
    }

    if (all_gh200 && gh200_ep0_pending) {
        auto& r0 = *ranks[0];
        ck(cudaSetDevice(r0.dev), "ddp gh ep0 dev");
        ck(cudaEventSynchronize(r0.gh_ep0_ev), "ddp gh ep0 sync");
        gen_ep0_kl = r0.gh_ep0_pin[3] / std::max(1.0F, r0.gh_ep0_pin[4]);
        summary.max_ep0_init_kl = std::max(summary.max_ep0_init_kl, std::fabs(gen_ep0_kl));
        gh200_ep0_pending = false;
    }
}

}  // namespace hydra3::v72::ddp
