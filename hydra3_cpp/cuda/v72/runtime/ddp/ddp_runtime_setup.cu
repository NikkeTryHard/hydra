#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::setup_runtime() {
    eff_gamma = (cfg.gamma > 0.0F) ? cfg.gamma : (cfg.dist_q_rank4 ? 1.0F : 0.995F);
    logf.open(cfg.out_dir + "/metrics.jsonl", std::ios::app);
    std::printf(
        "[ppo-v72-ddp] backend=%s gpus=%d arch=%s actor_params=%zu privq_params=%zu games/gpu=%d "
        "horizon=%d gens=%d scratch=%d bc_alloc=%d util=%s distq=%d gamma=%.4f lam=%.3f "
        "drcv=%d kl_old=%.3f kl_unif=%.4f clip=[%.2f,%.2f] muon=%d accum=%d replay=%d/%d "
        "shape=%.2f forks=%d league=%zu aivat_rl=%d imag_m=%d\n",
        ddp.backend_name(),
        W,
        cfg.arch.c_str(),
        a_numel,
        q_numel,
        B,
        T,
        cfg.gens,
        is_scratch ? 1 : 0,
        need_actor_bc ? 1 : 0,
        v72_utility_mode_name(cfg.utility_mode),
        cfg.dist_q_rank4 ? 1 : 0,
        eff_gamma,
        cfg.gae_lambda,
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
        ranks[0]->league_models.size(),
        cfg.aivat_in_rl ? 1 : 0,
        cfg.imag_deal_m
    );

    has_league = !ranks[0]->league_models.empty();
    summary = V72RlSummary{};
    summary.league_models_loaded = static_cast<int>(ranks[0]->league_models.size());
    summary.multi_lambda_active = cfg.multi_lambda;
    summary.bc_anchor_allocated = need_actor_bc;
    summary.last_eff_kl_bc = cfg.kl_bc_beta;
    t_start = std::chrono::steady_clock::now();
    base_mb_t = std::max(1, std::min(T, cfg.minibatch_steps));
    total_rl_gens = std::max(1, cfg.gens - cfg.critic_warmup_gens);
    inv_w = 1.0F / static_cast<float>(W);
    a_step = 0;
    q_step = 0;
    base_decisions = 0ULL;
    session_decisions = 0ULL;
    if (!cfg.resume_opt_state_path.empty()) {
        ck(cudaSetDevice(ranks[0]->dev), "ddp opt load dev");
        const DdpOptStateHeader loaded_opt = load_v72_ddp_opt_state(
            cfg.resume_opt_state_path,
            cfg.use_muon,
            start_gen,
            ranks[0]->actor,
            ranks[0]->privq,
            make_rank0_opt_ptrs()
        );
        auto bcast_opt_field = [&](auto getter, Sz numel) {
            if (numel == 0U) {
                return;
            }
            std::vector<void*> bufs(static_cast<Sz>(W), nullptr);
            for (int r = 0; r < W; ++r) {
                bufs[static_cast<Sz>(r)] = getter(*ranks[static_cast<Sz>(r)]);
            }
            ddp.broadcast_bytes(bufs, numel * sizeof(float), 0, streams);
        };
        if (cfg.use_muon) {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.muon_m_f32;
                },
                ranks[0]->actor.muon_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.adam_m_f32;
                },
                ranks[0]->actor.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_a_muon.adam_v_f32;
                },
                ranks[0]->actor.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.muon_m_f32;
                },
                ranks[0]->privq.muon_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.adam_m_f32;
                },
                ranks[0]->privq.adamw_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.opt_q_muon.adam_v_f32;
                },
                ranks[0]->privq.adamw_numel
            );
        } else {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.am;
                },
                a_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.av;
                },
                a_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.qm;
                },
                q_numel
            );
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.qv;
                },
                q_numel
            );
        }
        if (use_actor_gpa) {
            bcast_opt_field(
                [](RlRank& rk) {
                    return rk.actor_gpa_z_f32;
                },
                a_numel
            );
        }
        run_ranks(devs, test_same_gpu, [&](int r) {
            ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp opt bcast sync");
        });
        a_step = static_cast<int>(loaded_opt.actor_opt_step);
        q_step = static_cast<int>(loaded_opt.privq_opt_step);
        base_decisions = loaded_opt.total_decisions;
        summary.total_decisions = base_decisions;
        std::printf(
            "[ppo-v72-ddp resume] loaded opt_state=%s gen=%lld total_decisions=%llu "
            "actor_step=%d privq_step=%d muon=%u\n",
            cfg.resume_opt_state_path.c_str(),
            static_cast<long long>(loaded_opt.gen),
            static_cast<unsigned long long>(loaded_opt.total_decisions),
            a_step,
            q_step,
            loaded_opt.use_muon
        );
        std::fflush(stdout);
    }
    resolved_critic_arch = resolve_ddp_critic_arch_name(cfg);
    edm2_step = std::max(0, cfg.edm2_start_step);
    hc_total = 0ULL;
    ky_total = 0ULL;
    bc_transfer_frac = (start_gen > 1 && cfg.kl_bc_decay_gens > 0 && !cfg.bc_transfer_to_ema)
        ? (std::clamp(cfg.bc_transfer_max, 0.0F, 1.0F) *
           std::min(
               1.0F,
               static_cast<float>(std::max(0, start_gen - 1 - cfg.critic_warmup_gens)) /
                   static_cast<float>(cfg.kl_bc_decay_gens)
           ))
        : 0.0F;
    live_alpha_q = 0.0F;
    regret_active = cfg.regret_head && cfg.dist_q_rank4;
    eff_regret_dr_blend = (regret_active && cfg.regret_use_for_dr)
        ? std::clamp(cfg.regret_dr_blend, 0.0F, 1.0F)
        : 0.0F;
    vr2_active = cfg.aivat_in_rl || (cfg.imag_deal_m > 0);
    init_w_ch20 = (cfg.imag_deal_m > 0)
        ? (static_cast<float>(cfg.imag_deal_m) / static_cast<float>(cfg.imag_deal_m + 1))
        : 0.0F;
    if (vr2_active) {
        run_ranks(devs, test_same_gpu, [&](int r) {
            auto& rk = *ranks[static_cast<Sz>(r)];
            for (int c = 0; c < kV72Vr2RidgeDim; ++c) {
                rk.h_aivat_w_pin[c] = (c == kV72AivatChannels) ? init_w_ch20 : 0.0F;
            }
            ck(cudaMemcpyAsync(
                   rk.aivat_w_lag,
                   rk.h_aivat_w_pin,
                   static_cast<Sz>(kV72Vr2RidgeDim) * sizeof(float),
                   cudaMemcpyHostToDevice,
                   rk.stream
               ),
               "ddp init vr2 w");
        });
    }
    critic_lr_warmup = (cfg.critic_warmup_gens > 0)
        ? std::min(cfg.critic_warmup_gens, std::max(1, cfg.lr_warmup_gens))
        : cfg.lr_warmup_gens;
    gpa_warmup_synced = false;
}

}  // namespace hydra3::v72::ddp
