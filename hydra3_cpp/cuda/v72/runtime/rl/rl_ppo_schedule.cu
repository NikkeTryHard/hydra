#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

std::vector<int> RlPpoRun::build_tick_perm(int mb_t, int num_mb, int salt, bool allow_pack2_units) {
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

void RlPpoRun::begin_generation() {
    t_gen0 = std::chrono::steady_clock::now();
    // Reset per-gen max grad norm every gen; keep nonfinite accumulators running until
    // want_log reads and resets them (fixes V72-10 undercounting when log_every > 1).
    reset_gen_gn_max(opt_actor_muon, opt_actor);
    reset_gen_gn_max(opt_privq_muon, opt_privq);
    if (gen == start_gen) {
        reset_nonfinite_accum(opt_actor_muon, opt_actor);
        reset_nonfinite_accum(opt_privq_muon, opt_privq);
    }
    critic_only = (gen <= cfg.critic_warmup_gens);
    rl_gen = std::max(1, gen - cfg.critic_warmup_gens);
    cur_actor_lr = rl_scheduled_lr_wsd(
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
        const float base_sched = rl_scheduled_lr_wsd(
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
    const int w_ref = std::max(1, cfg.lr_warmup_gens);
    const float clip_min = cfg.clip_min;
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
    const float tau_e = std::min(
        1.0F,
        static_cast<float>(std::max(0, rl_gen - 1)) /
            static_cast<float>(std::max(1, total_rl_gens - 1))
    );
    const float cos_e = 0.5F * (1.0F + std::cos(3.1415926535F * tau_e));
    cur_ent_scale =
        detail::rl_scheduled_ent_scale(cfg.ent_scale, cfg.ent_scale_end, rl_gen, total_rl_gens);
    cur_kl_unif =
        detail::rl_scheduled_ent_scale(cfg.kl_unif_beta, cfg.kl_unif_end, rl_gen, total_rl_gens);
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
    const float reading_w_start = std::max(0.0F, cfg.reading_target_weight);
    cur_reading_target_w = (cfg.reading_target_end >= 0.0F)
        ? std::max(
              0.0F,
              cfg.reading_target_end + (reading_w_start - cfg.reading_target_end) * cos_e
          )
        : reading_w_start;
    cur_v73_lr_mult = v73_new_layer_lr_mult_for_gen_rl(gen, cfg.v73_new_layer_lr_mult);
    const int qpub_start_gen = std::max(cfg.critic_warmup_gens, 40);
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
        if (actor_opt_step == 0 && actor_gpa_z.ptr != nullptr) {
            ck(cudaMemcpyAsync(
                   actor_gpa_z.ptr,
                   actor.master_f32,
                   actor.total_numel * sizeof(float),
                   cudaMemcpyDeviceToDevice,
                   stream
               ),
               "rl gpa warmup sync");
        }
        gpa_warmup_synced = true;
    }
    const float frac = (cfg.alpha_q_warmup_gens > 0)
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
    // Rollout-wide randomized multi-wave counterfactual fork schedule:
    // Pick K_waves distinct Philox-shuffled timesteps across [0..T-1], reserving ~25% of
    // forks for unbiased uniform calibration and ~75% for strategic prioritized spots.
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
            const U32 r = philox4x32_10(
                              static_cast<U32>(w),
                              static_cast<U32>(gen),
                              w_stream,
                              0U,
                              static_cast<U32>(cfg.seed),
                              static_cast<U32>(cfg.seed >> 32U)
            )
                              .v0;
            const int j = w + static_cast<int>(r % static_cast<U32>(T - w));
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
    fork_ran_this_gen = false;
    gh200_fork_pending = false;
    gh200_fork_has_regret = false;
    gen_fork_unif_valid = 0;
    gen_fork_strat_valid = 0;
    gen_valid_forks_per_mdec = 0.0F;
    want_bc_fwd =
        need_bc_kl && !critic_only && (cfg.kl_bc_beta * (1.0F - bc_transfer_frac) > 1.0e-7F);
    ck(cudaMemsetAsync(rb.style_stats7, 0, 7U * sizeof(U32), stream), "zero style7");
    if (gen == start_gen) {
        ck(cudaMemsetAsync(rb.game_stats4, 0, 4U * sizeof(U32), stream), "zero game4");
    }
    fork_ms = 0.0;
}

}  // namespace hydra3::v72::rl
