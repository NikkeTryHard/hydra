#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::prepare_critic_epochs() {
    t_cr0 = std::chrono::steady_clock::now();
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        ck(cudaMemsetAsync(rk.cl7, 0, 7U * sizeof(float), rk.stream), "ddp zero cl7");
        ck(cudaMemsetAsync(rk.replay_cl7, 0, 7U * sizeof(float), rk.stream), "ddp zero rcl7");
        if (want_log) {
            ck(cudaMemsetAsync(rk.critic_ev6, 0, 6U * sizeof(double), rk.stream), "ddp zcev6");
            launch_v72_critic_ev_stats(
                T * B,
                rk.ve,
                rk.ret,
                rk.valid_step,
                rk.critic_ev6,
                rk.stream,
                has_league ? rk.hero_mask : nullptr
            );
            ck(cudaMemsetAsync(rk.stage_critic_ev15, 0, 15U * sizeof(double), rk.stream),
               "ddp zscev15");
            {
                const int n_tb = T * B;
                const unsigned int sx_blks =
                    static_cast<unsigned int>(std::min(64, (n_tb + 255) / 256));
                if (sx_blks > 0U) {
                    ck(launch_v72_ddp_stage_critic_ev(
                           {rk.ve,
                            rk.ret,
                            rk.valid_step,
                            rk.round_id,
                            rk.stage_critic_ev15,
                            n_tb,
                            has_league ? rk.hero_mask : nullptr},
                           sx_blks,
                           rk.stream
                       ),
                       "ddp stage_critic_ev");
                }
            }
            ck(cudaMemsetAsync(rk.cat_ent_stats8, 0, 8U * sizeof(double), rk.stream), "ddp zcent8");
            {
                const int n_tb = T * B;
                const unsigned int ce_blks = static_cast<unsigned int>((n_tb + 3) / 4);
                if (ce_blks > 0U) {
                    ck(launch_v72_ddp_cat_entropy(
                           {rk.old_lp,
                            rk.offs,
                            rk.lc,
                            rk.cw,
                            rk.valid_step,
                            has_league ? rk.hero_mask : nullptr,
                            rk.cat_ent_stats8,
                            T,
                            B,
                            cap_cands},
                           ce_blks,
                           rk.stream
                       ),
                       "ddp cat_entropy");
                }
            }
        }
        if (rk.tv_ring.enabled() || has_league) {
            launch_v72_mask_tv_heldout_critic_targets(
                T,
                B,
                rk.rk4_soft,
                rk.hlg_mask,
                rk.stream,
                rk.tv_ring.enabled(),
                has_league ? rk.hero_mask : nullptr,
                has_league ? rk.ch : nullptr
            );
        }
        if (rk.replay_ring.cap_waves > 0) {
            rk.replay_ring.push_wave(
                {rk.tok_priv,
                 rk.ev_u32,
                 rk.evl,
                 rk.desc_c,
                 rk.offs,
                 rk.lc,
                 rk.ch,
                 rk.ret,
                 rk.rk4_soft,
                 rk.hlg,
                 rk.hlg_mask,
                 is_v73 ? rk.tok_ext : nullptr,
                 is_v73 ? rk.cand_feat_c : nullptr},
                rk.tc_t,
                rk.ev_t,
                rk.stream
            );
        }
    });
    // G1-TV: Synchronized cross-rank split train/calib fill + overflow check once per gen.
    tv_rank_fills.assign(static_cast<Sz>(W), 0);
    tv_rank_calib_fills.assign(static_cast<Sz>(W), 0);
    tv_active_this_gen = false;
    if (ranks[0]->tv_ring.enabled() && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
        U64 sum_cur = 0ULL;
        U64 sum_cal = 0ULL;
        U64 sum_ovf = 0ULL;
        U32 sum_gen = 0U;
        int min_fill = ranks[0]->tv_ring.cap;
        int sum_cal_fill = 0;
        for (int r = 0; r < W; ++r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            ck(cudaSetDevice(rk.dev), "ddp tv cur dev");
            U32 hc = 0U, hg = 0U, hcal = 0U, hovf = 0U;
            if (all_gh200) {
                ck(cudaEventSynchronize(rk.gh_tv_ev), "ddp gh tv sync");
                hc = rk.gh_tv_pin[0];
                hg = rk.gh_tv_pin[1];
                hcal = rk.gh_tv_pin[2];
                hovf = rk.gh_tv_pin[3];
            } else {
                ck(cudaMemcpyAsync(
                       &hc,
                       rk.tv_ring.d_write_cursor,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp tv hc");
                ck(cudaMemcpyAsync(
                       &hg,
                       rk.tv_ring.d_gen_verified,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp tv hg");
                ck(cudaMemcpyAsync(
                       &hcal,
                       rk.tv_ring.d_calib_cursor,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp tv hcal");
                ck(cudaMemcpyAsync(
                       &hovf,
                       rk.tv_ring.d_pend_overflow,
                       sizeof(U32),
                       cudaMemcpyDeviceToHost,
                       rk.stream
                   ),
                   "ddp tv hovf");
                ck(cudaStreamSynchronize(rk.stream), "ddp tv sync");
            }
            const int rf = std::min<int>(rk.tv_ring.cap, static_cast<int>(hc));
            const int cf = std::min<int>(rk.tv_ring.calib_cap, static_cast<int>(hcal));
            tv_rank_fills[static_cast<Sz>(r)] = rf;
            tv_rank_calib_fills[static_cast<Sz>(r)] = cf;
            min_fill = std::min(min_fill, rf);
            sum_cal_fill += cf;
            sum_cur += static_cast<U64>(hc);
            sum_cal += static_cast<U64>(hcal);
            sum_ovf += static_cast<U64>(hovf);
            sum_gen += hg;
        }
        gen_tv_verified = sum_gen;
        gen_tv_overflow = static_cast<U32>(std::min<U64>(sum_ovf, 0xFFFFFFFFULL));
        summary.tv_verified_total = sum_cur + sum_cal;
        summary.tv_pend_overflow = sum_ovf;
        gen_tv_ring_fill = min_fill;
        gen_tv_calib_fill = sum_cal_fill;
        const int tv_min_fill = (cfg.tv_min_fill > 0)
            ? std::min(ranks[0]->tv_ring.cap, std::max(ranks[0]->tv_ring.batch_tv, cfg.tv_min_fill))
            : std::min(
                  ranks[0]->tv_ring.cap,
                  std::max(ranks[0]->tv_ring.batch_tv, std::min(2048, ranks[0]->tv_ring.cap / 4))
              );
        tv_active_this_gen = (min_fill >= tv_min_fill);
        if (tv_active_this_gen) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaMemsetAsync(rk.tv_ring.mb_loss7, 0, 7U * sizeof(float), rk.stream),
                   "ddp tv zloss");
            });
        }
    }
    skip_ro_critic = (cfg.critic_rollout_weight <= 0.0F && tv_active_this_gen);
    eff_ro_w = tv_active_this_gen ? std::max(0.0F, cfg.critic_rollout_weight) : 1.0F;
    any_rank_fork_ran = false;
    for (int r = 0; r < W; ++r) {
        if (ranks[static_cast<Sz>(r)]->fork_ran) {
            any_rank_fork_ran = true;
            break;
        }
    }
    tv_mb_runs_this_gen = 0;
    tv_rk4_base = std::max(cfg.rank4_weight, 1.0F);
    tv_scale_w =
        (cfg.tv_critic_weight / static_cast<float>(std::max(1, cfg.tv_critic_passes))) * inv_w;
}

}  // namespace hydra3::v72::ddp
