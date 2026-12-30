#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::begin_generation(int gen) {
    t_gen0 = std::chrono::steady_clock::now();
    // Reset per-gen max grad norm every gen; keep nonfinite accumulators running until
    // want_log reads and resets them (fixes V72-10 undercounting when log_every > 1).
    run_ranks(devs, test_same_gpu, [&](int r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        float* agn_p = cfg.use_muon ? rk.opt_a_muon.grad_norm_sq_dev : rk.agn;
        float* qgn_p = cfg.use_muon ? rk.opt_q_muon.grad_norm_sq_dev : rk.qgn;
        if (agn_p != nullptr) {
            ck(cudaMemsetAsync(agn_p + 4, 0, 4U * sizeof(float), rk.stream), "ddp rst agn");
        }
        if (qgn_p != nullptr) {
            ck(cudaMemsetAsync(qgn_p + 4, 0, 4U * sizeof(float), rk.stream), "ddp rst qgn");
        }
        if (gen == start_gen) {
            U32* anf_p = cfg.use_muon ? rk.opt_a_muon.nonfinite_dev : rk.anf;
            U32* qnf_p = cfg.use_muon ? rk.opt_q_muon.nonfinite_dev : rk.qnf;
            if (anf_p != nullptr) {
                ck(cudaMemsetAsync(anf_p + 1, 0, sizeof(U32), rk.stream), "ddp rst anf");
            }
            if (qnf_p != nullptr) {
                ck(cudaMemsetAsync(qnf_p + 1, 0, sizeof(U32), rk.stream), "ddp rst qnf");
            }
        }
    });
    critic_only = (gen <= cfg.critic_warmup_gens);
    rl_gen = std::max(1, gen - cfg.critic_warmup_gens);
    cur_actor_lr = cosine_lr_ddp(
        cfg.actor_lr,
        cfg.lr_min_ratio,
        rl_gen,
        cfg.lr_warmup_gens,
        total_rl_gens,
        cfg.wsd_stable_frac
    );
    actor_lr_ratio = (cfg.actor_lr > 0.0F) ? (cur_actor_lr / cfg.actor_lr) : 1.0F;
    cur_critic_lr = [&]() {
        if (critic_only && cfg.critic_warmup_lr > 0.0F) {
            return cfg.critic_warmup_lr;
        }
        const float base_sched = cosine_lr_ddp(
            cfg.critic_lr,
            cfg.lr_min_ratio,
            gen,
            critic_lr_warmup,
            cfg.gens,
            cfg.wsd_stable_frac
        );
        if (cfg.critic_lr_exp > 0.0F && std::fabs(cfg.critic_lr_exp - 1.0F) > 1.0e-4F &&
            gen > critic_lr_warmup && cfg.critic_lr > 0.0F) {
            const float ratio = std::clamp(base_sched / cfg.critic_lr, 1.0e-6F, 1.0F);
            return cfg.critic_lr * std::pow(ratio, cfg.critic_lr_exp);
        }
        return base_sched;
    }();
    w_ref = std::max(1, cfg.lr_warmup_gens);
    clip_min = cfg.clip_min;
    cur_clip_lo = cfg.clip_lo;
    cur_clip_hi = cfg.clip_hi;
    if (cfg.clip_power > 0.0F) {
        const float clip_ratio = (!critic_only && rl_gen > w_ref)
            ? std::clamp(
                  std::pow(static_cast<float>(w_ref) / static_cast<float>(rl_gen), cfg.clip_power),
                  0.0F,
                  1.0F
              )
            : 1.0F;
        cur_clip_lo = std::max(clip_min, cfg.clip_lo * clip_ratio);
        cur_clip_hi = std::max(clip_min, cfg.clip_hi * clip_ratio);
    } else if (cfg.decay_clip && !critic_only && (rl_gen > cfg.lr_warmup_gens)) {
        cur_clip_lo = std::max(clip_min, cfg.clip_lo * actor_lr_ratio);
        cur_clip_hi = std::max(clip_min, cfg.clip_hi * actor_lr_ratio);
    }
    tau_e = std::min(
        1.0F,
        static_cast<float>(std::max(0, rl_gen - 1)) /
            static_cast<float>(std::max(1, total_rl_gens - 1))
    );
    cos_e = 0.5F * (1.0F + std::cos(3.1415926535F * tau_e));
    cur_ent_scale = ent_scale_ddp(cfg.ent_scale, cfg.ent_scale_end, rl_gen, total_rl_gens);
    cur_kl_unif = ent_scale_ddp(cfg.kl_unif_beta, cfg.kl_unif_end, rl_gen, total_rl_gens);
    cur_kl_unif_fwd_scale = 1.0F;
    if (std::fabs(cfg.kl_unif_fwd_scale_end - 1.0F) > 1.0e-7F) {
        if (cfg.kl_unif_power > 0.0F && cfg.kl_unif_fwd_scale_end < 1.0F) {
            const float r_fwd = (!critic_only && rl_gen > w_ref)
                ? std::pow(
                      static_cast<float>(w_ref) / static_cast<float>(rl_gen),
                      cfg.kl_unif_power
                  )
                : 1.0F;
            cur_kl_unif_fwd_scale = std::max(cfg.kl_unif_fwd_scale_end, r_fwd);
        } else {
            cur_kl_unif_fwd_scale = std::max(
                0.0F,
                cfg.kl_unif_fwd_scale_end + (1.0F - cfg.kl_unif_fwd_scale_end) * cos_e
            );
        }
    }
    cur_kl_ema_base = std::max(0.0F, cfg.kl_ema_beta);
    if (cfg.kl_ema_power > 0.0F) {
        if (cur_kl_ema_base > 0.0F) {
            const float r_ema = (!critic_only && rl_gen > w_ref)
                ? std::pow(static_cast<float>(w_ref) / static_cast<float>(rl_gen), cfg.kl_ema_power)
                : 1.0F;
            cur_kl_ema_base = std::max(std::max(0.0F, cfg.kl_ema_end), cur_kl_ema_base * r_ema);
        }
    } else if (cfg.kl_ema_end >= 0.0F) {
        cur_kl_ema_base =
            std::max(0.0F, cfg.kl_ema_end + (cur_kl_ema_base - cfg.kl_ema_end) * cos_e);
    }
    reading_w_start = std::max(0.0F, cfg.reading_target_weight);
    cur_reading_target_w = (cfg.reading_target_end >= 0.0F)
        ? std::max(
              0.0F,
              cfg.reading_target_end + (reading_w_start - cfg.reading_target_end) * cos_e
          )
        : reading_w_start;
    cur_v73_lr_mult = v73_new_layer_lr_mult_for_gen_ddp(gen, cfg.v73_new_layer_lr_mult);
    qpub_start_gen = std::max(cfg.critic_warmup_gens, 40);
    eff_qpub_w = (use_actor_qpub && !critic_only && gen > qpub_start_gen)
        ? (cfg.actor_qpub_rank4_weight *
           std::min(1.0F, static_cast<float>(gen - qpub_start_gen) / 50.0F))
        : 0.0F;
    eff_vh_priv_beta = (use_actor_vh_priv && !critic_only)
        ? (std::clamp(cfg.actor_vh_priv_blend, 0.0F, 1.0F) *
           std::min(1.0F, static_cast<float>(rl_gen) / 50.0F))
        : 0.0F;
    eff_vh_hlg_beta = (cfg.hlgauss_weight > 0.0F) ? eff_vh_priv_beta : 0.0F;
    cur_ema_beta = cfg.ema_beta;
    if (cfg.ema_beta_start >= 0.0F && cfg.ema_beta_ramp_gens > 0) {
        const float e_frac = std::clamp(
            static_cast<float>(std::max(0, rl_gen - 1)) /
                static_cast<float>(cfg.ema_beta_ramp_gens),
            0.0F,
            1.0F
        );
        cur_ema_beta = cfg.ema_beta_start + e_frac * (cfg.ema_beta - cfg.ema_beta_start);
    }
    if (use_actor_gpa && !critic_only && !gpa_warmup_synced) {
        if (a_step == 0) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                ck(cudaMemcpyAsync(
                       rk.actor_gpa_z_f32,
                       rk.actor.master_f32,
                       a_numel * sizeof(float),
                       cudaMemcpyDeviceToDevice,
                       rk.stream
                   ),
                   "ddp gpa warmup sync");
            });
        }
        gpa_warmup_synced = true;
    }
    frac = (cfg.alpha_q_warmup_gens > 0)
        ? std::min(
              1.0F,
              static_cast<float>(rl_gen - 1) / static_cast<float>(cfg.alpha_q_warmup_gens)
          )
        : 1.0F;
    target_alpha_q =
        critic_only ? 0.0F : (cfg.alpha_q_start + frac * (cfg.alpha_q_end - cfg.alpha_q_start));
    gae_alpha_q = critic_only
        ? 0.0F
        : ((cfg.gate_alpha_q_on_calib && num_forks > 0) ? live_alpha_q : target_alpha_q);
    cur_opp_cv_scale = (qboost4_active && !critic_only) ? std::min(gae_alpha_q, cstar_opp) : 0.0F;
    // Rollout-wide randomized multi-wave counterfactual fork schedule shared across ranks
    // (matching wave timesteps keep NCCL ranks balanced; per-rank Philox picks distinct lanes).
    fork_wave_at_t.assign(static_cast<Sz>(T), -1);
    wave_base.clear();
    wave_unif.clear();
    wave_strat.clear();
    step_has_fork.assign(static_cast<Sz>(T), false);
    if (num_forks > 0) {
        const int k_waves = std::min(T, std::min(num_forks, 8));
        const int total_unif = (num_forks >= 4) ? std::max(1, num_forks / 4) : num_forks;
        std::vector<int> t_perm(static_cast<Sz>(T));
        std::iota(t_perm.begin(), t_perm.end(), 0);
        const U32 w_stream = make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 2);
        for (int w = 0; w < k_waves; ++w) {
            const U32 r_val = philox4x32_10(
                                  static_cast<U32>(w),
                                  static_cast<U32>(gen),
                                  w_stream,
                                  0U,
                                  static_cast<U32>(cfg.seed),
                                  static_cast<U32>(cfg.seed >> 32U)
            )
                                  .v0;
            const int j = w + static_cast<int>(r_val % static_cast<U32>(T - w));
            std::swap(t_perm[static_cast<Sz>(w)], t_perm[static_cast<Sz>(j)]);
        }
        std::sort(t_perm.begin(), t_perm.begin() + k_waves);
        wave_base.resize(static_cast<Sz>(k_waves), 0);
        wave_unif.resize(static_cast<Sz>(k_waves), 0);
        wave_strat.resize(static_cast<Sz>(k_waves), 0);
        int cur_slot = 0;
        int rem_unif = total_unif;
        for (int w = 0; w < k_waves; ++w) {
            const int wc = (num_forks / k_waves) + ((w < (num_forks % k_waves)) ? 1 : 0);
            const int uw_want = (total_unif / k_waves) + ((w < (total_unif % k_waves)) ? 1 : 0);
            const int uw = std::min(rem_unif, std::min(wc, uw_want));
            rem_unif -= uw;
            const int sw = wc - uw;
            wave_base[static_cast<Sz>(w)] = cur_slot;
            wave_unif[static_cast<Sz>(w)] = uw;
            wave_strat[static_cast<Sz>(w)] = sw;
            cur_slot += wc;
            const int wt = t_perm[static_cast<Sz>(w)];
            fork_wave_at_t[static_cast<Sz>(wt)] = w;
            step_has_fork[static_cast<Sz>(wt)] = true;
        }
    }
    fork_ms = 0.0;
    gen_fork_unif_valid = 0;
    gen_fork_strat_valid = 0;
    gen_valid_forks_per_mdec = 0.0F;
    want_bc_fwd =
        need_bc_kl && !critic_only && (cfg.kl_bc_beta * (1.0F - bc_transfer_frac) > 1.0e-7F);
    gen_ep0_kl = 0.0F;
    gh200_ep0_pending = false;

    // 1. Parallel rollout + GAE on all W GPUs
}

}  // namespace hydra3::v72::ddp
