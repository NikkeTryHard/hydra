#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::prepare_actor_phase() {
    // Calibration gate from counterfactual forks: prevents uncalibrated PrivQCritic
    // from prematurely loosening kl_bc or poisoning All-Actions PG with random Q.
    const bool critic_calibrated = (num_forks > 0)
        ? (summary.fork_pairs_run >= 128ULL && has_fork_stats && has_fork_slope &&
           ema_fork_slope >= 0.25F && ema_fork_sign >= cfg.calib_min_sign)
        : true;

    if (critic_only) {
        live_alpha_q = 0.0F;
    } else if (cfg.gate_alpha_q_on_calib && num_forks > 0) {
        if (critic_calibrated) {
            live_alpha_q = std::min(target_alpha_q, live_alpha_q + 0.02F);
        } else {
            live_alpha_q = std::max(0.0F, live_alpha_q - 0.02F);
        }
    } else {
        live_alpha_q = target_alpha_q;
    }
    alpha_q = live_alpha_q;

    // BC->EMA KL weight transfer (holds beta_ema + beta_bc const, up to bc_transfer_max=1.0!)
    const float max_bc_transfer = std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F);
    if (!critic_only) {
        if (cfg.kl_bc_decay_gens > 0) {
            const float step_tr = max_bc_transfer / static_cast<float>(cfg.kl_bc_decay_gens);
            if (!cfg.bc_transfer_to_ema || critic_calibrated) {
                bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + step_tr);
            }
        } else if (cfg.bc_transfer_to_ema && rl_gen > cfg.alpha_q_warmup_gens) {
            if (critic_calibrated) {
                bc_transfer_frac = std::min(max_bc_transfer, bc_transfer_frac + 0.02F);
            } else {
                bc_transfer_frac = std::max(0.0F, bc_transfer_frac - 0.02F);
            }
        }
    }
    eff_kl_bc = want_bc_fwd ? (cfg.kl_bc_beta * (1.0F - bc_transfer_frac)) : 0.0F;
    eff_kl_ema = cur_kl_ema_base + cfg.kl_bc_beta * bc_transfer_frac;
    summary.last_eff_kl_bc = eff_kl_bc;
    rollout_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
            .count();

    // 2. Actor PPO Update (All-Actions QPriv + DAPO + Dual-Anchor RevKL + CautiousAdamW)
    t_ppo0 = std::chrono::steady_clock::now();
    r_accum_eff = critic_only ? 1 : r_accum;
    start_accum = (r_accum_eff == 1) || (((rl_gen - 1) % r_accum_eff) == 0);
    do_opt_step = (r_accum_eff == 1) || ((rl_gen % r_accum_eff) == 0) || (gen == cfg.gens);
    win_start_rl = ((rl_gen - 1) / r_accum_eff) * r_accum_eff + 1;
    win_end_rl = std::min(total_rl_gens, win_start_rl + r_accum_eff - 1);
    cur_accum_denom = (r_accum_eff == 1) ? 1 : std::max(1, win_end_rl - win_start_rl + 1);
    base_mb_t = std::max(1, std::min(T, cfg.minibatch_steps));
    actor_mb_t = (r_accum_eff > 1) ? T : base_mb_t;
    critic_mb_t = base_mb_t;
    num_mb_actor = (T + actor_mb_t - 1) / actor_mb_t;
    num_mb_critic = (T + critic_mb_t - 1) / critic_mb_t;
    act_div = static_cast<float>(std::max(1, cfg.ppo_epochs * num_mb_actor)) /
        static_cast<float>(cur_accum_denom);
    gen_ep0_kl = 0.0F;
    gh200_ep0_pending = false;
    gen_kl_ema = 0.0F;
    gen_kl_bc = 0.0F;
    gen_ent = 0.0F;
    gen_approx_kl = 0.0F;
    gen_win_legal_rate = 0.0F;

    run_sd_gen =
        (!critic_only && cfg.search_distill_every > 0 && (rl_gen % cfg.search_distill_every) == 0 &&
         cfg.search_distill_weight > 0.0F);
    if (run_sd_gen) {
        ck(cudaMemsetAsync(rb.sd_count, 0, sizeof(U32), stream), "zero sd_count");
    }
    sd_frac = std::clamp(cfg.search_distill_frac, 0.005F, 0.50F);
    sd_z_cut = (sd_frac <= 0.02F) ? 2.05F
        : (sd_frac <= 0.05F)      ? 1.645F
        : (sd_frac <= 0.10F)      ? 1.28F
                                  : 0.84F;
    sd_stride = std::max(1, static_cast<int>(1.0F / sd_frac + 0.5F));

    ck(cudaMemsetAsync(rb.ppo_diag6, 0, 6U * sizeof(float), stream), "zero ppod6");
    ck(cudaMemsetAsync(rb.rl_loss2, 0, 2U * sizeof(float), stream), "zero rll2");
    ck(cudaMemsetAsync(rb.reg_metrics6, 0, 6U * sizeof(float), stream), "zero regm6");
    ck(cudaMemsetAsync(rb.actor_loss7, 0, 7U * sizeof(float), stream), "zero actloss7");
    if (!critic_only && has_league) {
        RlMaskNonHeroActorAuxArgs mna{};
        mna.hero_mask_tb = rb.hero_mask;
        mna.b1_counts_tb148 = rb.b1_counts;
        mna.b1_rows_tb4 = rb.b1_rows;
        mna.b1_cols_tb37 = rb.b1_cols;
        mna.b2_wait_tb102 = rb.b2_wait;
        mna.b2_danger_tb102 = rb.b2_danger;
        mna.rank4_soft_tb16 = eff_skip_actor_vh ? nullptr : rb.rank4_soft_tgt;
        mna.hlgauss_mask_tb = eff_skip_actor_vh ? nullptr : rb.hlgauss_mask;
        mna.horizon = T;
        mna.games = B;
        launch_v72_mask_nonhero_actor_aux(mna, stream);
    }
    if (!critic_only && cfg.adaptive_dr_cstar && rb.cstar_stats8 != nullptr) {
        ck(cudaMemsetAsync(rb.cstar_stats8, 0, 8U * sizeof(float), stream), "zero cstar8");
        if (cfg.dr_control_variate) {
            const float* dr_src_cs = (eff_regret_dr_blend >= 0.999F)
                ? rb.regret_priv
                : ((eff_regret_dr_blend > 0.0F && rb.dr_blend_buf != nullptr) ? rb.dr_blend_buf
                                                                              : rb.q_priv);
            RlDecoupledCstarArgs dca{};
            dca.offsets_tb = rb.offsets;
            dca.lc_tb = rb.lc;
            dca.chosen_idx_tb = rb.chosen_idx;
            dca.cat_win_tb = rb.cat_win;
            dca.valid_tb = rb.valid_step;
            dca.hero_mask_tb = has_league ? rb.hero_mask : nullptr;
            dca.old_logp_tc = rb.old_logp;
            dca.q_priv_tc = dr_src_cs;
            dca.adv_tb = rb.adv;
            dca.v_exp_tb = rb.v_exp;
            dca.v_rk4_act_tb4 = rb.v_rk4_act;
            dca.lane_lambda_b = cfg.multi_lambda ? rb.lane_lambda : nullptr;
            dca.cstar_stats8_out = rb.cstar_stats8;
            dca.horizon = T;
            dca.games = B;
            dca.cap_cands = static_cast<U32>(rb.cap_cands);
            dca.uma_lambda = cfg.uma_lambda;
            dca.utility_mode = cfg.utility_mode;
            dca.adv_clip = cfg.adv_clip;
            dca.adv_scale = (cfg.adv_fixed_scale > 0.0F) ? (1.0F / cfg.adv_fixed_scale) : 1.0F;
            launch_v72_accum_decoupled_cstar(dca, stream);
        }
        if (use_gh200) {
            ck(cudaMemcpyAsync(
                   rb.h_cstar_pinned,
                   rb.cstar_stats8,
                   8U * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "gh200 d2h cstar8");
            ck(cudaEventRecord(gh_sync.cstar_ev, stream), "gh200 rec cstar8");
        }
    }
    if (critic_only) {
        for (int k = 0; k < 56; ++k) {
            rb.h_metrics_pinned[k] = 0.0F;
        }
    } else if (has_league) {
        ck(cudaEventSynchronize(rb.hero_cnt_ev), "rl sync hero_cnt_ev");
    }
}

}  // namespace hydra3::v72::rl
