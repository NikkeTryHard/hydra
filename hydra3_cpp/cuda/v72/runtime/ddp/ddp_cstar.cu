#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::update_cstar_and_vr2() {
    ppo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ppo0)
                 .count();
    // [P1-2b] Snapshot lagged prev_cstar_cat BEFORE update_tether_eb_cstar_ddp so VR-2 Gram
    // matches the exact cstar_cat that all_actions_qpriv used during this gen's actor epochs!
    const float prev_cstar_cat[4] = {cstar_cat[0], cstar_cat[1], cstar_cat[2], cstar_cat[3]};
    // VR-1D Strictly Lagged TETHER Empirical-Bayes Precision Shrinkage across all W ranks
    if (!critic_only && cfg.adaptive_dr_cstar) {
        double sum_num[4] = {0.0, 0.0, 0.0, 0.0};
        double sum_den[4] = {0.0, 0.0, 0.0, 0.0};
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "ddp cstar dev");
            ck(cudaMemcpyAsync(
                   rk.h_cstar8,
                   rk.cstar_stats8,
                   8U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp d2h cstar8");
            ck(cudaStreamSynchronize(rk.stream), "ddp sync cstar8");
            for (int k = 0; k < 4; ++k) {
                sum_num[k] += static_cast<double>(rk.h_cstar8[k]);
                sum_den[k] += static_cast<double>(rk.h_cstar8[4 + k]);
            }
        }
        update_tether_eb_cstar_ddp(
            sum_num,
            sum_den,
            ema_cstar_num,
            ema_cstar_den,
            has_cstar_ema,
            cstar_cat
        );
        for (int k = 0; k < 4; ++k) {
            summary.last_cstar[k] = cstar_cat[k];
        }
    }
    // [P0-4] Update lagged cstar_opp = clamp(-Cov(adv_raw, opp_cv_unit)/Var, 0, 1) across ranks
    if (qboost4_active) {
        double s5[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "ddp csopp dev");
            ck(cudaEventSynchronize(rk.cstar_opp_ev), "ddp sync csopp");
            for (int k = 0; k < 5; ++k) {
                s5[k] += rk.h_cstar_opp5[k];
            }
        }
        if (s5[4] > 1.0) {
            const double cov = s5[2] - (s5[0] * s5[1]) / s5[4];
            const double var_z = std::max(0.0, s5[3] - (s5[1] * s5[1]) / s5[4]);
            if (var_z > 1.0e-12) {
                if (!has_cstar_opp_ema) {
                    ema_cstar_opp_num = -cov;
                    ema_cstar_opp_den = var_z;
                    has_cstar_opp_ema = true;
                } else {
                    ema_cstar_opp_num = 0.85 * ema_cstar_opp_num + 0.15 * (-cov);
                    ema_cstar_opp_den = 0.85 * ema_cstar_opp_den + 0.15 * var_z;
                }
                if (ema_cstar_opp_den > 1.0e-12) {
                    cstar_opp = std::clamp(
                        static_cast<float>(ema_cstar_opp_num / ema_cstar_opp_den),
                        0.0F,
                        1.0F
                    );
                }
            }
        }
    }
    // VR-2 Unified 21x21 Score-Weighted Lagged Gram accumulation launched AFTER actor updates
    // (D2H overlaps critic epochs; exact host AllReduce across all W GPUs happens post-critic!).
    if (vr2_active) {
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaMemsetAsync(
                   rk.aivat_gram463,
                   0,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                   rk.stream
               ),
               "ddp zero vr2 gram");
            RlAivatGramArgs ga{};
            ga.actor_seat_tb = rk.actor_seat;
            ga.valid_tb = rk.valid_step;
            ga.term_done_tb = rk.term_done;
            ga.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
            ga.delta_ch_tb4x20 = rk.aivat_delta_ch;
            ga.adv_out_tb = rk.adv;
            ga.w_lag20_cur = rk.aivat_w_lag;
            ga.out_gram421 = rk.aivat_gram463;
            ga.horizon = T;
            ga.games = B;
            ga.gamma = eff_gamma;
            ga.gae_lambda = cfg.gae_lambda;
            ga.num_channels = kV72Vr2RidgeDim;
            ga.score_wt_tb = rk.score_wt;
            const float dr_q_eff = alpha_q * (1.0F - eff_regret_dr_blend);
            if (cfg.dr_control_variate && !critic_only && dr_q_eff > 1.0e-6F) {
                ga.q_chosen_tb = rk.q_ch;
                ga.v_exp_tb = rk.ve;
                ga.cat_win_tb = rk.cw;
                ga.dr_alpha_q = dr_q_eff;
                ga.dr_adv_clip = cfg.adv_clip;
                ga.dr_use_cstar = cfg.adaptive_dr_cstar;
                for (int k = 0; k < 4; ++k) {
                    ga.dr_cstar_cat[k] =
                        std::min(alpha_q, prev_cstar_cat[k]) * (1.0F - eff_regret_dr_blend);
                }
            }
            launch_v72_aivat_rl_accum_gram(ga, rk.stream);
            ck(cudaMemcpyAsync(
                   rk.h_aivat_gram_pin,
                   rk.aivat_gram463,
                   static_cast<Sz>(kV72Vr2GramDoubles) * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp d2h vr2 gram");
            ck(cudaEventRecord(rk.aivat_gram_ev, rk.stream), "ddp rec vr2 ev");
        });
    }

    // 3. PrivQCritic DDP epochs
}

}  // namespace hydra3::v72::ddp
