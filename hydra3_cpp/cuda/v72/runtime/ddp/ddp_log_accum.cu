#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::accumulate_log_stats() {
    if (ranks[0]->tv_ring.enabled() && gen_tv_calib_fill > 0) {
        double u_mse_tot = 0.0;
        double u_ce_tot = 0.0;
        int u_cnt_tot = 0;
        for (int r = 0; r < W; ++r) {
            if (tv_rank_calib_fills[static_cast<Sz>(r)] <= 0) {
                continue;
            }
            auto& rku = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rku.dev), "ddp tv unif dev");
            ++rku.rng;
            const bool pure_vhead_tv = (cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F);
            const auto uev = detail::v72_eval_tv_uniform_ema(
                rku.tv_ring,
                rku.privq_ema,
                rku.ws_q,
                payoff_vec,
                tv_rank_calib_fills[static_cast<Sz>(r)],
                cfg.seed,
                rku.rng,
                make_v72_rng_stream(V72RngDomain::TvGather, r, 1),
                rku.stream,
                cfg.multi_lambda,
                cfg.utility_mode,
                cfg.uma_lambda,
                pure_vhead_tv
            );
            if (uev.count > 0) {
                u_mse_tot += static_cast<double>(uev.q_mse) * static_cast<double>(uev.count);
                u_ce_tot += static_cast<double>(uev.rk4_ce) * static_cast<double>(uev.count);
                u_cnt_tot += uev.count;
            }
        }
        gen_tv_unif = detail::V72TvUniformEval{};
        if (u_cnt_tot > 0) {
            gen_tv_unif.count = u_cnt_tot;
            gen_tv_unif.q_mse = static_cast<float>(u_mse_tot / static_cast<double>(u_cnt_tot));
            gen_tv_unif.rk4_ce = static_cast<float>(u_ce_tot / static_cast<double>(u_cnt_tot));
            summary.last_tv_unif_q_mse = gen_tv_unif.q_mse;
            summary.last_tv_unif_rk4_ce = gen_tv_unif.rk4_ce;
            summary.last_tv_unif_n = gen_tv_unif.count;
        }
    }
    // Global exact reduction across ALL W ranks (never report rank-0 alone as global!).
    std::memset(g_reg6, 0, sizeof(g_reg6));
    std::memset(g_rll2, 0, sizeof(g_rll2));
    std::memset(g_ppod6, 0, sizeof(g_ppod6));
    std::memset(g_cl7, 0, sizeof(g_cl7));
    std::memset(g_al7, 0, sizeof(g_al7));
    std::memset(g_rcl7, 0, sizeof(g_rcl7));
    std::memset(g_cev6, 0, sizeof(g_cev6));
    std::memset(g_stage_ev15, 0, sizeof(g_stage_ev15));
    std::memset(g_cat_ent8, 0, sizeof(g_cat_ent8));
    std::memset(g_style7, 0, sizeof(g_style7));
    std::memset(g_game4, 0, sizeof(g_game4));
    g_max_agn_sq = 0.0F;
    g_max_agn_a_sq = 0.0F;
    g_max_agn_b_sq = 0.0F;
    g_max_cgn_sq = 0.0F;
    g_max_cgn_a_sq = 0.0F;
    g_max_cgn_b_sq = 0.0F;
    g_actor_nf = 0ULL;
    g_critic_nf = 0ULL;
    auto enqueue_rank_log_d2h = [&](RlRank& rkl, int r_idx) {
        ck(cudaSetDevice(rkl.dev), "ddp rl log dev");
        if (!critic_only) {
            ck(cudaMemcpyAsync(rkl.h_m16, rkl.reg6, 6U * 4U, cudaMemcpyDeviceToHost, rkl.stream),
               "ddp reg6");
            ck(cudaMemcpyAsync(
                   rkl.h_m16 + 6,
                   rkl.rll2,
                   2U * 4U,
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp rll2");
            ck(cudaMemcpyAsync(
                   rkl.h_m16 + 15,
                   rkl.ppod6,
                   6U * 4U,
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp ppod6");
            const float* agn_base = cfg.use_muon ? rkl.opt_a_muon.grad_norm_sq_dev : rkl.agn;
            const U32* anf_p = (cfg.use_muon ? rkl.opt_a_muon.nonfinite_dev : rkl.anf) + 1;
            ck(cudaMemcpyAsync(
                   rkl.h_m16 + 21,
                   agn_base + 4,
                   4U * 4U,
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp agn4");
            ck(cudaMemcpyAsync(
                   rkl.h_m16 + 31,
                   rkl.al7,
                   7U * 4U,
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp al7");
            ck(cudaMemcpyAsync(rkl.h_u16 + 12, anf_p, 4U, cudaMemcpyDeviceToHost, rkl.stream),
               "ddp anf");
        } else {
            for (int k = 0; k < 56; ++k) {
                rkl.h_m16[k] = 0.0F;
            }
            rkl.h_u16[12] = 0U;
        }
        const float* qgn_base = cfg.use_muon ? rkl.opt_q_muon.grad_norm_sq_dev : rkl.qgn;
        const U32* qnf_p = (cfg.use_muon ? rkl.opt_q_muon.nonfinite_dev : rkl.qnf) + 1;
        ck(cudaMemcpyAsync(rkl.h_m16 + 8, rkl.cl7, 7U * 4U, cudaMemcpyDeviceToHost, rkl.stream),
           "ddp cl7");
        ck(cudaMemcpyAsync(
               rkl.h_m16 + 26,
               qgn_base + 4,
               4U * 4U,
               cudaMemcpyDeviceToHost,
               rkl.stream
           ),
           "ddp qgn4");
        ck(cudaMemcpyAsync(
               rkl.h_m16 + 39,
               rkl.replay_cl7,
               7U * 4U,
               cudaMemcpyDeviceToHost,
               rkl.stream
           ),
           "ddp rcl7");
        ck(cudaMemcpyAsync(
               rkl.h_diag_f64,
               rkl.critic_ev6,
               6U * sizeof(double),
               cudaMemcpyDeviceToHost,
               rkl.stream
           ),
           "ddp cev6");
        if (r_idx == 0) {
            ck(cudaMemcpyAsync(
                   rkl.h_diag_f64 + 6,
                   rkl.ema_rd2,
                   2U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp emard2");
            ck(cudaMemcpyAsync(
                   rkl.h_diag_f64 + 31,
                   rkl.eg_norm_stats3,
                   3U * sizeof(double),
                   cudaMemcpyDeviceToHost,
                   rkl.stream
               ),
               "ddp egn3");
        }
        ck(cudaMemcpyAsync(
               rkl.h_diag_f64 + 8,
               rkl.stage_critic_ev15,
               15U * sizeof(double),
               cudaMemcpyDeviceToHost,
               rkl.stream
           ),
           "ddp scev15");
        ck(cudaMemcpyAsync(
               rkl.h_diag_f64 + 23,
               rkl.cat_ent_stats8,
               8U * sizeof(double),
               cudaMemcpyDeviceToHost,
               rkl.stream
           ),
           "ddp cent8");
        ck(cudaMemcpyAsync(rkl.h_u16 + 1, rkl.style7, 7U * 4U, cudaMemcpyDeviceToHost, rkl.stream),
           "ddp st7");
        ck(cudaMemcpyAsync(rkl.h_u16 + 8, rkl.game4, 4U * 4U, cudaMemcpyDeviceToHost, rkl.stream),
           "ddp gm4");
        ck(cudaMemsetAsync(rkl.game4, 0, 4U * sizeof(U32), rkl.stream), "ddp zero gm4");
        ck(cudaMemcpyAsync(rkl.h_u16 + 13, qnf_p, 4U, cudaMemcpyDeviceToHost, rkl.stream),
           "ddp qnf");
        U32* anf_rst = cfg.use_muon ? rkl.opt_a_muon.nonfinite_dev : rkl.anf;
        U32* qnf_rst = cfg.use_muon ? rkl.opt_q_muon.nonfinite_dev : rkl.qnf;
        if (anf_rst != nullptr) {
            ck(cudaMemsetAsync(anf_rst + 1, 0, sizeof(U32), rkl.stream), "ddp zero anf");
        }
        if (qnf_rst != nullptr) {
            ck(cudaMemsetAsync(qnf_rst + 1, 0, sizeof(U32), rkl.stream), "ddp zero qnf");
        }
    };
    auto accum_rank_log = [&](const RlRank& rkl) {
        for (int k = 0; k < 6; ++k) {
            g_reg6[k] += static_cast<double>(rkl.h_m16[k]);
            g_ppod6[k] += static_cast<double>(rkl.h_m16[15 + k]);
            g_cev6[k] += rkl.h_diag_f64[k];
        }
        for (int k = 0; k < 15; ++k) {
            g_stage_ev15[k] += rkl.h_diag_f64[8 + k];
        }
        for (int k = 0; k < 8; ++k) {
            g_cat_ent8[k] += rkl.h_diag_f64[23 + k];
        }
        for (int k = 0; k < 7; ++k) {
            g_style7[k] += static_cast<U64>(rkl.h_u16[1 + k]);
            g_cl7[k] += static_cast<double>(rkl.h_m16[8 + k]);
            g_al7[k] += static_cast<double>(rkl.h_m16[31 + k]);
            g_rcl7[k] += static_cast<double>(rkl.h_m16[39 + k]);
        }
        for (int k = 0; k < 2; ++k) {
            g_rll2[k] += static_cast<double>(rkl.h_m16[6 + k]);
        }
        for (int k = 0; k < 4; ++k) {
            g_game4[k] += static_cast<U64>(rkl.h_u16[8 + k]);
        }
        g_max_agn_sq = std::max(g_max_agn_sq, rkl.h_m16[21 + 0]);
        g_max_agn_a_sq = std::max(g_max_agn_a_sq, rkl.h_m16[21 + 1]);
        g_max_agn_b_sq = std::max(g_max_agn_b_sq, rkl.h_m16[21 + 2]);
        g_max_cgn_sq = std::max(g_max_cgn_sq, rkl.h_m16[26 + 0]);
        g_max_cgn_a_sq = std::max(g_max_cgn_a_sq, rkl.h_m16[26 + 1]);
        g_max_cgn_b_sq = std::max(g_max_cgn_b_sq, rkl.h_m16[26 + 2]);
        // After allreduce_sum_f32, every rank observes identical nonfinite steps;
        // take max across ranks instead of W-summing (avoids 4x overcount on 4x GH200).
        g_actor_nf = std::max(g_actor_nf, static_cast<U64>(rkl.h_u16[12]));
        g_critic_nf = std::max(g_critic_nf, static_cast<U64>(rkl.h_u16[13]));
    };
    if (all_gh200) {
        for (int r = 0; r < W; ++r) {
            enqueue_rank_log_d2h(*ranks[static_cast<Sz>(r)], r);
        }
        float sum_tv_l[7]{};
        for (int r = 0; r < W; ++r) {
            auto& rkl = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rkl.dev), "ddp gh log sync dev");
            ck(cudaStreamSynchronize(rkl.stream), "ddp rl log sync");
            accum_rank_log(rkl);
            if (gh200_tv_loss_queued) {
                for (int k = 0; k < 7; ++k) {
                    sum_tv_l[k] += rkl.gh_tv_loss_pin[k];
                }
            }
        }
        if (gh200_tv_loss_queued) {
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
    } else {
        for (int r = 0; r < W; ++r) {
            auto& rkl = *ranks[static_cast<Sz>(r)];
            enqueue_rank_log_d2h(rkl, r);
            ck(cudaStreamSynchronize(rkl.stream), "ddp rl log sync");
            accum_rank_log(rkl);
        }
    }
}

}  // namespace hydra3::v72::ddp
