#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

bool DdpStage2aRunner::run_generation(int gen) {
    begin_generation(gen);
    run_ranks(devs, test_same_gpu, [&](int r) {
        rollout_rank(gen, r);
    });
    post_rollout_reduce_and_calibrate();
    prepare_actor_update(gen);
    run_actor_epochs(gen);
    update_cstar_and_vr2();
    prepare_critic_epochs();
    run_critic_epochs(gen);
    run_critic_replay(gen);
    sync_ema_and_finalize_gen(gen);
    if (want_log) {
        accumulate_log_stats();
        emit_gen_metrics(gen);
    }
    return end_generation(gen);
}

V72RlSummary DdpStage2aRunner::run() {
    if (std::max(1, cfg.gpus) == 1 && !test_same_gpu) {
        return run_v72_stage2a_ppo(cfg);
    }
    setup_prologue();
    init_ranks();
    init_rank_weights();
    setup_runtime();
    for (int gen = start_gen; gen <= cfg.gens; ++gen) {
        if (!run_generation(gen)) {
            break;
        }
    }
    summary.actor_opt_steps = static_cast<U64>(a_step);
    summary.critic_opt_steps = static_cast<U64>(q_step);
    run_ranks(devs, test_same_gpu, [&](int r) {
        ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp rl end");
    });
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    summary.decisions_per_sec =
        (sec > 1.0e-6) ? (static_cast<double>(session_decisions) / sec) : 0.0;
    if (!summary.preempted && last_saved_gen != summary.gens_done) {
        save_ddp_rl_checkpoints(summary.gens_done);
    }
    return summary;
}

V72RlSummary run_stage2a_ppo_ddp(const V72RlConfig& cfg, bool test_same_gpu) {
    DdpStage2aRunner runner(cfg, test_same_gpu);
    return runner.run();
}

}  // namespace hydra3::v72::ddp
