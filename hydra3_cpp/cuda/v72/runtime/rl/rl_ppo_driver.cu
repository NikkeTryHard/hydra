#include "rl_ppo_state.cuh"

namespace hydra3::v72 {

V72RlSummary run_v72_stage2a_ppo(const V72RlConfig& cfg) {
    if (cfg.multi_lambda && cfg.utility_mode != V72UtilityMode::TenhouUma) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: multi_lambda requires utility_mode == TenhouUma "
            "(per-lane lambda payoffs are only defined on Tenhou Uma)"
        );
    }
    if (cfg.multi_lambda && cfg.bench_grad_snr > 0) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: multi_lambda is not supported with bench_grad_snr > 0"
        );
    }
    if (cfg.bench_grad_snr > 0) {
        return run_v72_grad_snr_bench(cfg);
    }
    if (cfg.gens <= 0 || cfg.games <= 0 || cfg.horizon <= 0) {
        throw std::invalid_argument("run_v72_stage2a_ppo: gens/games/horizon must be > 0");
    }
    const int start_gen = std::max(1, cfg.start_gen);
    if (cfg.start_gen < 1 || start_gen > cfg.gens) {
        throw std::invalid_argument("run_v72_stage2a_ppo: start_gen must be in [1, gens]");
    }
    const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(
        cfg.privq_factorization_a
    );
    std::filesystem::create_directories(cfg.out_dir);
    rl::ScopedSigusr1Guard sigusr1_guard;
    rl::RlPpoRun run(cfg, start_gen);
    return run.execute();
}

}  // namespace hydra3::v72

namespace hydra3::v72::rl {

V72RlSummary RlPpoRun::execute() {
    setup_models();
    setup_resources();
    setup_boot();
    for (gen = start_gen; gen <= cfg.gens; ++gen) {
        begin_generation();
        rollout_generation();
        post_rollout_stats();
        run_post_rollout_sweeps();
        run_bootstrap_and_gae();
        prepare_actor_phase();
        run_actor_update();
        finish_actor_and_cstar();
        run_critic_update();
        post_critic_update();
        emit_generation_log();
        bool preempted = (g_v72_preempt_requested != 0);
        const bool periodic_save = (cfg.save_every > 0 && (gen % cfg.save_every) == 0);
        if (periodic_save || preempted) {
            save_rl_checkpoints(gen);
        } else if (
            cfg.enable_edm2_ema && cfg.edm2_snap_every > 0 &&
            ((gen % cfg.edm2_snap_every) == 0 || gen == cfg.gens)
        ) {
            save_rl_edm2_step_snaps(gen);
        }
        if (!preempted && g_v72_preempt_requested != 0) {
            preempted = true;
        }
        if (preempted) {
            emit_preempt_flush(gen);
            break;
        }
        if (cfg.eval_every > 0 && (gen % cfg.eval_every) == 0 && gen < cfg.gens) {
            const auto meta_act_eval = make_ckpt_meta(false, true, "ema", 0.0F, gen);
            const auto meta_act_eval_slow = make_ckpt_meta(false, true, "eval_ema", 0.0F, gen);
            const auto meta_prq_eval = make_ckpt_meta(true, true, "privq_ema", 0.0F, gen);
            const bool eval_ok = wait_for_mid_eval_handshake(
                cfg.out_dir,
                gen,
                actor,
                privq,
                actor_eval_ema.ptr,
                meta_act_eval,
                meta_act_eval_slow,
                meta_prq_eval,
                stream,
                t_start
            );
            if (!eval_ok) {
                emit_preempt_flush(gen);
                break;
            }
        }
    }
    summary.actor_opt_steps = static_cast<U64>(actor_opt_step);
    summary.critic_opt_steps = static_cast<U64>(privq_opt_step);
    if (!summary.preempted && last_saved_gen != summary.gens_done) {
        save_rl_checkpoints(summary.gens_done);
    }
    return summary;
}

}  // namespace hydra3::v72::rl
