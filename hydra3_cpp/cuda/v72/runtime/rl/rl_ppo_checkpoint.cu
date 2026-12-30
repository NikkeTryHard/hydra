#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

std::map<std::string, std::string> RlPpoRun::make_ckpt_meta(
    bool is_privq,
    bool is_ema_ckpt,
    const std::string& ema_kind,
    float edm2_sigma_rel,
    int save_gen
) {
    const V72ModelConfig& mcfg = is_privq ? privq.cfg : actor.cfg;
    V72CkptMetaInfo minfo{};
    minfo.arch = is_privq ? resolved_critic_arch : cfg.arch;
    minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
    minfo.gen = save_gen;
    minfo.total_decisions = summary.total_decisions;
    minfo.wire_cols = mcfg.wire_width;
    minfo.wire_version = mcfg.wire_version;
    minfo.max_events = mcfg.effective_max_events();
    minfo.is_ema = is_ema_ckpt;
    minfo.privq_factorization_a = cfg.privq_factorization_a;
    minfo.enable_event_gru = mcfg.enable_event_gru;
    minfo.enable_s3_equiv = mcfg.enable_s3_equiv;
    minfo.directed_graph_bias = mcfg.directed_graph_bias;
    minfo.enable_cand_direct = mcfg.enable_cand_direct;
    minfo.ema_kind = ema_kind;
    minfo.edm2_sigma_rel = edm2_sigma_rel;
    minfo.edm2_step = (edm2_sigma_rel > 0.0F) ? edm2_step : 0;
    return build_v72_ckpt_metadata(minfo);
}

void RlPpoRun::save_rl_edm2_step_snaps(int save_gen) {
    if (!cfg.enable_edm2_ema || cfg.edm2_snap_every <= 0 || save_gen <= 0 ||
        save_gen == last_edm2_snap_gen || actor_edm2_0.ptr == nullptr ||
        actor_edm2_1.ptr == nullptr) {
        return;
    }
    ck(cudaStreamSynchronize(stream), "sync rl edm2 snap");
    char gen_tag[32];
    std::snprintf(gen_tag, sizeof(gen_tag), "gen%05d", save_gen);
    const auto meta_edm0 = make_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
    const auto meta_edm1 = make_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
    {
        EvalEmaSaveGuard ema_guard(actor, actor_edm2_0.ptr);
        actor.save_safetensors(
            cfg.out_dir + "/actor." + edm2_key0 + "." + gen_tag + ".safetensors",
            true,
            &meta_edm0
        );
    }
    {
        EvalEmaSaveGuard ema_guard(actor, actor_edm2_1.ptr);
        actor.save_safetensors(
            cfg.out_dir + "/actor." + edm2_key1 + "." + gen_tag + ".safetensors",
            true,
            &meta_edm1
        );
    }
    prune_rl_edm2_step_snaps(cfg.out_dir, edm2_key0, cfg.edm2_max_snaps);
    prune_rl_edm2_step_snaps(cfg.out_dir, edm2_key1, cfg.edm2_max_snaps);
    last_edm2_snap_gen = save_gen;
}

void RlPpoRun::save_rl_checkpoints(int save_gen) {
    ck(cudaStreamSynchronize(stream), "sync rl save");
    const auto meta_act_lat = make_ckpt_meta(false, false, "latest", 0.0F, save_gen);
    const auto meta_act_ema = make_ckpt_meta(false, true, "ema", 0.0F, save_gen);
    const auto meta_act_eval_ema = make_ckpt_meta(false, true, "eval_ema", 0.0F, save_gen);
    const auto meta_prq_lat = make_ckpt_meta(true, false, "privq_latest", 0.0F, save_gen);
    const auto meta_prq_ema = make_ckpt_meta(true, true, "privq_ema", 0.0F, save_gen);
    actor.save_safetensors(cfg.out_dir + "/actor.latest.safetensors", false, &meta_act_lat);
    actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &meta_act_ema);
    if (actor_eval_ema.ptr != nullptr) {
        EvalEmaSaveGuard ema_guard(actor, actor_eval_ema.ptr);
        actor.save_safetensors(
            cfg.out_dir + "/actor.eval_ema.safetensors",
            true,
            &meta_act_eval_ema
        );
    }
    if (cfg.enable_edm2_ema && actor_edm2_0.ptr != nullptr && actor_edm2_1.ptr != nullptr) {
        const auto meta_edm0 = make_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
        const auto meta_edm1 = make_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
        {
            EvalEmaSaveGuard ema_guard(actor, actor_edm2_0.ptr);
            actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key0 + ".safetensors",
                true,
                &meta_edm0
            );
        }
        {
            EvalEmaSaveGuard ema_guard(actor, actor_edm2_1.ptr);
            actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key1 + ".safetensors",
                true,
                &meta_edm1
            );
        }
        if (cfg.edm2_snap_every > 0 &&
            ((save_gen % cfg.edm2_snap_every) == 0 || save_gen == cfg.gens)) {
            save_rl_edm2_step_snaps(save_gen);
        }
    }
    if (use_actor_gpa && actor_gpa_z.ptr != nullptr && actor_gpa_tmp.ptr != nullptr) {
        v72_recover_gpa_primal_x(
            actor,
            actor.master_f32,
            actor_gpa_z.ptr,
            actor_gpa_tmp.ptr,
            cfg.actor_gpa_mu_y,
            0.0F,
            stream
        );
        ck(cudaStreamSynchronize(stream), "sync rl gpa_x save");
        const auto meta_gpa_x = make_ckpt_meta(false, true, "gpa_x", 0.0F, save_gen);
        EvalEmaSaveGuard gpa_guard(actor, actor_gpa_tmp.ptr);
        actor.save_safetensors(cfg.out_dir + "/actor.gpa_x.safetensors", true, &meta_gpa_x);
    }
    privq.save_safetensors(cfg.out_dir + "/privq.latest.safetensors", false, &meta_prq_lat);
    privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &meta_prq_ema);
    save_v72_opt_state(
        cfg.out_dir + "/opt_state.bin",
        cfg.use_muon,
        save_gen,
        summary.total_decisions,
        actor_opt_step,
        privq_opt_step,
        actor,
        privq,
        opt_actor,
        opt_privq,
        opt_actor_muon,
        opt_privq_muon,
        use_actor_gpa ? actor_gpa_z.ptr : nullptr
    );
    write_v72_checkpoint_meta_atomic(
        cfg.out_dir + "/checkpoint_meta.json",
        save_gen,
        summary.total_decisions,
        actor_opt_step,
        privq_opt_step,
        cfg.use_muon,
        is_scratch,
        edm2_step
    );
    last_saved_gen = save_gen;
}

void RlPpoRun::emit_preempt_flush(int flush_gen) {
    if (last_saved_gen != flush_gen) {
        save_rl_checkpoints(flush_gen);
    }
    summary.preempted = true;
    std::printf(
        "[ppo-v72 preempt] SIGUSR1 received; flushed latest+ema+eval_ema+opt_state at "
        "gen=%d decisions=%llu, exiting cleanly.\n",
        flush_gen,
        static_cast<unsigned long long>(summary.total_decisions)
    );
    std::fflush(stdout);
    if (logf) {
        logf << "{\"event\":\"preempt_flush\",\"signal\":\"SIGUSR1\",\"gen\":" << flush_gen
             << ",\"decisions\":" << summary.total_decisions
             << ",\"actor_opt_steps\":" << actor_opt_step
             << ",\"critic_opt_steps\":" << privq_opt_step << "}\n";
        logf.flush();
    }
}

}  // namespace hydra3::v72::rl
