#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::reset_gen_gn_max(V72OptState& opt_m, RlAdamState& opt_a) {
    float* gn = cfg.use_muon ? opt_m.grad_norm_sq_dev : opt_a.grad_norm_sq4;
    if (gn != nullptr) {
        ck(cudaMemsetAsync(gn + 4, 0, 4U * sizeof(float), stream), "rl reset gn max");
    }
}

void RlPpoRun::reset_nonfinite_accum(V72OptState& opt_m, RlAdamState& opt_a) {
    U32* nf = cfg.use_muon ? opt_m.nonfinite_dev : opt_a.nonfinite;
    if (nf != nullptr) {
        ck(cudaMemsetAsync(nf + 1, 0, sizeof(U32), stream), "rl reset nf accum");
    }
}

void RlPpoRun::setup_boot() {
    eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    tc_per_t.assign(static_cast<Sz>(T), 0);
    ev_per_t.assign(static_cast<Sz>(T), 0);
    logf.open(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[ppo-v72] arch=%s actor_params=%zu privq_params=%zu games=%d horizon=%d gens=%d "
        "scratch=%d bc_alloc=%d util=%s distq=%d gamma=%.4f gae=%.2f qboost=%d drcv=%d "
        "kl_old=%.3f kl_unif=%.4f clip=[%.2f,%.2f] muon=%d accum=%d replay=%d/%d shape=%.2f "
        "forks=%d sd_every=%d multi_lam=%d league=%zu aivat_rl=%d imag_m=%d\n",
        cfg.arch.c_str(),
        actor.total_numel,
        privq.total_numel,
        B,
        T,
        cfg.gens,
        is_scratch ? 1 : 0,
        need_actor_bc ? 1 : 0,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.dist_q_rank4 ? 1 : 0,
        eff_gamma,
        cfg.gae_lambda,
        cfg.use_q_boost ? 1 : 0,
        cfg.dr_control_variate ? 1 : 0,
        cfg.kl_old_beta,
        cfg.kl_unif_beta,
        cfg.clip_lo,
        cfg.clip_hi,
        cfg.use_muon ? 1 : 0,
        r_accum,
        cfg.critic_replay_gens,
        cfg.critic_replay_passes,
        cfg.score_shaping_weight,
        num_forks,
        cfg.search_distill_every,
        cfg.multi_lambda ? 1 : 0,
        league_models.size(),
        cfg.aivat_in_rl ? 1 : 0,
        cfg.imag_deal_m
    );

    summary = V72RlSummary{};
    summary.league_models_loaded = static_cast<int>(league_models.size());
    summary.multi_lambda_active = cfg.multi_lambda;
    summary.bc_anchor_allocated = need_actor_bc;
    summary.last_eff_kl_bc = cfg.kl_bc_beta;
    t_start = std::chrono::steady_clock::now();
    total_rl_gens = std::max(1, cfg.gens - cfg.critic_warmup_gens);
    actor_opt_step = 0;
    privq_opt_step = 0;
    base_decisions = 0ULL;
    session_decisions = 0ULL;
    if (!cfg.resume_opt_state_path.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before load opt_state");
        const V72OptStateHeader loaded_opt = load_v72_opt_state(
            cfg.resume_opt_state_path,
            cfg.use_muon,
            start_gen,
            actor,
            privq,
            opt_actor,
            opt_privq,
            opt_actor_muon,
            opt_privq_muon,
            use_actor_gpa ? actor_gpa_z.ptr : nullptr
        );
        actor_opt_step = static_cast<int>(loaded_opt.actor_opt_step);
        privq_opt_step = static_cast<int>(loaded_opt.privq_opt_step);
        base_decisions = loaded_opt.total_decisions;
        summary.total_decisions = base_decisions;
        std::printf(
            "[ppo-v72 resume] loaded opt_state=%s gen=%lld total_decisions=%llu "
            "actor_step=%d privq_step=%d muon=%u\n",
            cfg.resume_opt_state_path.c_str(),
            static_cast<long long>(loaded_opt.gen),
            static_cast<unsigned long long>(loaded_opt.total_decisions),
            actor_opt_step,
            privq_opt_step,
            loaded_opt.use_muon
        );
        std::fflush(stdout);
    }
    resolved_critic_arch = resolve_critic_arch_name(cfg);
    edm2_step = std::max(0, cfg.edm2_start_step);
    const U64 start_off = static_cast<U64>(std::max(0, start_gen - 1));
    rng_tick = start_off * U64{1000};
    bc_transfer_frac = (start_gen > 1 && cfg.kl_bc_decay_gens > 0 && !cfg.bc_transfer_to_ema)
        ? (std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F) *
           std::min(
               1.0F,
               static_cast<float>(std::max(0, start_gen - 1 - cfg.critic_warmup_gens)) /
                   static_cast<float>(cfg.kl_bc_decay_gens)
           ))
        : 0.0F;
    live_alpha_q = 0.0F;
    vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active && rb.h_aivat_w_pinned != nullptr) {
        for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
            rb.h_aivat_w_pinned[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
        }
        ck(cudaMemcpyAsync(
               rb.aivat_w_lag,
               rb.h_aivat_w_pinned,
               static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
               cudaMemcpyHostToDevice,
               stream
           ),
           "rl init vr2 w");
    }

    critic_lr_warmup = (cfg.critic_warmup_gens > 0)
        ? std::min(cfg.critic_warmup_gens, std::max(1, cfg.lr_warmup_gens))
        : cfg.lr_warmup_gens;

    gpa_warmup_synced = false;
}

}  // namespace hydra3::v72::rl
