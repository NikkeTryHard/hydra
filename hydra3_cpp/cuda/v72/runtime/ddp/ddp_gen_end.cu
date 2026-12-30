#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

bool DdpStage2aRunner::end_generation(int gen) {
    // All DDP ranks run inside one OS process sharing g_v72_ddp_preempt_requested; exit in
    // lockstep after rank 0 flushes latest + EMA + eval_ema + opt_state + checkpoint_meta.
    auto emit_ddp_preempt_flush = [&](int flush_gen) {
        if (last_saved_gen != flush_gen) {
            save_ddp_rl_checkpoints(flush_gen);
        }
        summary.preempted = true;
        std::printf(
            "[ppo-v72-ddp preempt] SIGUSR1 broadcast across %d ranks; flushed "
            "latest+ema+eval_ema+opt_state at gen=%d decisions=%llu, exiting cleanly.\n",
            W,
            flush_gen,
            static_cast<unsigned long long>(summary.total_decisions)
        );
        std::fflush(stdout);
        if (logf) {
            logf << "{\"event\":\"preempt_flush\",\"signal\":\"SIGUSR1\",\"gpus\":" << W
                 << ",\"gen\":" << flush_gen << ",\"decisions\":" << summary.total_decisions
                 << ",\"actor_opt_steps\":" << a_step << ",\"critic_opt_steps\":" << q_step
                 << "}\n";
            logf.flush();
        }
    };
    bool preempted = (g_v72_ddp_preempt_requested != 0);
    const bool periodic_save = (cfg.save_every > 0 && (gen % cfg.save_every) == 0);
    if (preempted) {
        run_ranks(devs, test_same_gpu, [&](int r) {
            ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp preempt sync");
        });
    }
    if (periodic_save || preempted) {
        save_ddp_rl_checkpoints(gen);
    } else if (
        cfg.enable_edm2_ema && cfg.edm2_snap_every > 0 &&
        ((gen % cfg.edm2_snap_every) == 0 || gen == cfg.gens)
    ) {
        save_ddp_edm2_step_snaps(gen);
    }
    if (!preempted && g_v72_ddp_preempt_requested != 0) {
        preempted = true;
        run_ranks(devs, test_same_gpu, [&](int r) {
            ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp preempt sync");
        });
    }
    if (preempted) {
        emit_ddp_preempt_flush(gen);
        return false;
    }
    if (cfg.eval_every > 0 && (gen % cfg.eval_every) == 0 && gen < cfg.gens) {
        run_ranks(devs, test_same_gpu, [&](int r) {
            ck(cudaStreamSynchronize(ranks[static_cast<Sz>(r)]->stream), "ddp mid-eval sync");
        });
        ck(cudaSetDevice(ranks[0]->dev), "ddp mid-eval dev");
        const auto meta_act_eval = make_ddp_ckpt_meta(false, true, "ema", 0.0F, gen);
        const auto meta_act_eval_slow = make_ddp_ckpt_meta(false, true, "eval_ema", 0.0F, gen);
        const auto meta_prq_eval = make_ddp_ckpt_meta(true, true, "privq_ema", 0.0F, gen);
        const bool eval_ok = wait_for_ddp_mid_eval_handshake(
            cfg.out_dir,
            gen,
            ranks[0]->actor,
            ranks[0]->privq,
            ranks[0]->eval_ema_f32,
            meta_act_eval,
            meta_act_eval_slow,
            meta_prq_eval,
            ranks[0]->stream,
            t_start
        );
        if (!eval_ok) {
            emit_ddp_preempt_flush(gen);
            return false;
        }
    }
    return true;
}

}  // namespace hydra3::v72::ddp
