#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::prepare_actor_update(int gen) {
    // 2. Actor DDP PPO epochs
    t_ppo0 = std::chrono::steady_clock::now();
    r_accum_eff = critic_only ? 1 : r_accum;
    start_accum = (r_accum_eff == 1) || (((rl_gen - 1) % r_accum_eff) == 0);
    do_opt_step = (r_accum_eff == 1) || ((rl_gen % r_accum_eff) == 0) || (gen == cfg.gens);
    win_start_rl = ((rl_gen - 1) / r_accum_eff) * r_accum_eff + 1;
    win_end_rl = std::min(total_rl_gens, win_start_rl + r_accum_eff - 1);
    cur_accum_denom = (r_accum_eff == 1) ? 1 : std::max(1, win_end_rl - win_start_rl + 1);
    actor_mb_t = (r_accum_eff > 1) ? T : base_mb_t;
    critic_mb_t = base_mb_t;
    num_mb_actor = (T + actor_mb_t - 1) / actor_mb_t;
    num_mb_critic = (T + critic_mb_t - 1) / critic_mb_t;
    act_div = static_cast<float>(std::max(1, cfg.ppo_epochs * num_mb_actor)) /
        static_cast<float>(cur_accum_denom);
    want_log =
        (gen == start_gen || gen == cfg.gens || (cfg.log_every > 0 && (gen % cfg.log_every) == 0));
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        ck(cudaMemsetAsync(rk.ppod6, 0, 6U * sizeof(float), rk.stream), "ddp zero ppod6");
        ck(cudaMemsetAsync(rk.rll2, 0, 8U, rk.stream), "ddp zero rll2");
        ck(cudaMemsetAsync(rk.reg6, 0, 24U, rk.stream), "ddp zero reg6");
        ck(cudaMemsetAsync(rk.al7, 0, 7U * sizeof(float), rk.stream), "ddp zero al7");
        if (!critic_only && has_league) {
            RlMaskNonHeroActorAuxArgs mna{};
            mna.hero_mask_tb = rk.hero_mask;
            mna.b1_counts_tb148 = rk.b1c;
            mna.b1_rows_tb4 = rk.b1r;
            mna.b1_cols_tb37 = rk.b1k;
            mna.b2_wait_tb102 = rk.b2w;
            mna.b2_danger_tb102 = rk.b2d;
            mna.rank4_soft_tb16 = eff_skip_actor_vh ? nullptr : rk.rk4_soft;
            mna.hlgauss_mask_tb = eff_skip_actor_vh ? nullptr : rk.hlg_mask;
            mna.horizon = T;
            mna.games = B;
            launch_v72_mask_nonhero_actor_aux(mna, rk.stream);
        }
        if (!critic_only && cfg.adaptive_dr_cstar && rk.cstar_stats8 != nullptr) {
            ck(cudaMemsetAsync(rk.cstar_stats8, 0, 8U * sizeof(float), rk.stream),
               "ddp zero cstar8");
            if (cfg.dr_control_variate) {
                const float* dr_src_cs = (eff_regret_dr_blend >= 0.999F)
                    ? rk.regret_priv
                    : ((eff_regret_dr_blend > 0.0F && rk.dr_blend_buf != nullptr) ? rk.dr_blend_buf
                                                                                  : rk.qp);
                RlDecoupledCstarArgs dca{};
                dca.offsets_tb = rk.offs;
                dca.lc_tb = rk.lc;
                dca.chosen_idx_tb = rk.ch;
                dca.cat_win_tb = rk.cw;
                dca.valid_tb = rk.valid_step;
                dca.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
                dca.old_logp_tc = rk.old_lp;
                dca.q_priv_tc = dr_src_cs;
                dca.adv_tb = rk.adv;
                dca.v_exp_tb = rk.ve;
                dca.v_rk4_act_tb4 = rk.v_rk4_act;
                dca.lane_lambda_b = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                dca.cstar_stats8_out = rk.cstar_stats8;
                dca.horizon = T;
                dca.games = B;
                dca.cap_cands = cap_cands;
                dca.uma_lambda = cfg.uma_lambda;
                dca.utility_mode = cfg.utility_mode;
                dca.adv_clip = cfg.adv_clip;
                dca.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
                launch_v72_accum_decoupled_cstar(dca, rk.stream);
            }
        }
        if (!critic_only && has_league) {
            ck(cudaEventSynchronize(rk.hero_cnt_ev), "ddp sync hero_cnt_ev");
        }
    });
}

std::vector<int> DdpStage2aRunner::build_tick_perm(
    int gen,
    int mb_t,
    int num_mb,
    int salt,
    bool allow_pack2_units
) {
    std::vector<int> perm(static_cast<Sz>(T));
    if (!cfg.shuffle_mb_ticks || num_mb < 2 || T < 2) {
        std::iota(perm.begin(), perm.end(), 0);
        return perm;
    }
    U64 s_rng = mahcu::mix_u64(
        cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
        (static_cast<U64>(salt) * static_cast<U64>(0x517CC1B727220A95ULL))
    );
    if (allow_pack2_units && ((T & 1) == 0) && ((mb_t & 1) == 0)) {
        const int n_u = T >> 1;
        std::vector<int> u_perm(static_cast<Sz>(n_u));
        std::iota(u_perm.begin(), u_perm.end(), 0);
        detail::V72CriticReplayRing::shuffle_ticks(u_perm, s_rng);
        for (int u = 0; u < n_u; ++u) {
            perm[static_cast<Sz>(2 * u)] = 2 * u_perm[static_cast<Sz>(u)];
            perm[static_cast<Sz>(2 * u + 1)] = 2 * u_perm[static_cast<Sz>(u)] + 1;
        }
    } else {
        std::iota(perm.begin(), perm.end(), 0);
        detail::V72CriticReplayRing::shuffle_ticks(perm, s_rng);
    }
    return perm;
}

}  // namespace hydra3::v72::ddp
