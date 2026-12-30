#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

std::map<std::string, std::string> DdpStage2aRunner::make_ddp_ckpt_meta(
    bool is_privq,
    bool is_ema_ckpt,
    const std::string& ema_kind,
    float edm2_sigma_rel,
    int save_gen
) {
    const V72ModelConfig& mcfg = is_privq ? ranks[0]->privq.cfg : ranks[0]->actor.cfg;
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

void DdpStage2aRunner::save_ddp_edm2_step_snaps(int save_gen) {
    if (!cfg.enable_edm2_ema || cfg.edm2_snap_every <= 0 || save_gen <= 0 ||
        save_gen == last_edm2_snap_gen || ranks[0]->actor_edm2_0_f32 == nullptr ||
        ranks[0]->actor_edm2_1_f32 == nullptr) {
        return;
    }
    ck(cudaSetDevice(ranks[0]->dev), "ddp edm2 snap dev");
    ck(cudaStreamSynchronize(ranks[0]->stream), "ddp edm2 snap sync");
    char gen_tag[32];
    std::snprintf(gen_tag, sizeof(gen_tag), "gen%05d", save_gen);
    const auto meta_edm0 = make_ddp_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
    const auto meta_edm1 = make_ddp_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
    {
        EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_0_f32);
        ranks[0]->actor.save_safetensors(
            cfg.out_dir + "/actor." + edm2_key0 + "." + gen_tag + ".safetensors",
            true,
            &meta_edm0
        );
    }
    {
        EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_1_f32);
        ranks[0]->actor.save_safetensors(
            cfg.out_dir + "/actor." + edm2_key1 + "." + gen_tag + ".safetensors",
            true,
            &meta_edm1
        );
    }
    prune_ddp_edm2_step_snaps(cfg.out_dir, edm2_key0, cfg.edm2_max_snaps);
    prune_ddp_edm2_step_snaps(cfg.out_dir, edm2_key1, cfg.edm2_max_snaps);
    last_edm2_snap_gen = save_gen;
}

void DdpStage2aRunner::save_ddp_rl_checkpoints(int save_gen) {
    ck(cudaSetDevice(ranks[0]->dev), "ddp rl save dev");
    ck(cudaStreamSynchronize(ranks[0]->stream), "ddp rl save sync");
    const auto meta_act_lat = make_ddp_ckpt_meta(false, false, "latest", 0.0F, save_gen);
    const auto meta_act_ema = make_ddp_ckpt_meta(false, true, "ema", 0.0F, save_gen);
    const auto meta_act_eval_ema = make_ddp_ckpt_meta(false, true, "eval_ema", 0.0F, save_gen);
    const auto meta_prq_lat = make_ddp_ckpt_meta(true, false, "privq_latest", 0.0F, save_gen);
    const auto meta_prq_ema = make_ddp_ckpt_meta(true, true, "privq_ema", 0.0F, save_gen);
    ranks[0]
        ->actor.save_safetensors(cfg.out_dir + "/actor.latest.safetensors", false, &meta_act_lat);
    ranks[0]->actor.save_safetensors(cfg.out_dir + "/actor.ema.safetensors", true, &meta_act_ema);
    if (ranks[0]->eval_ema_f32 != nullptr) {
        EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->eval_ema_f32);
        ranks[0]->actor.save_safetensors(
            cfg.out_dir + "/actor.eval_ema.safetensors",
            true,
            &meta_act_eval_ema
        );
    }
    if (cfg.enable_edm2_ema && ranks[0]->actor_edm2_0_f32 != nullptr &&
        ranks[0]->actor_edm2_1_f32 != nullptr) {
        const auto meta_edm0 =
            make_ddp_ckpt_meta(false, true, edm2_key0, cfg.edm2_sigma0, save_gen);
        const auto meta_edm1 =
            make_ddp_ckpt_meta(false, true, edm2_key1, cfg.edm2_sigma1, save_gen);
        {
            EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_0_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key0 + ".safetensors",
                true,
                &meta_edm0
            );
        }
        {
            EvalEmaSaveGuardDdp ema_guard(ranks[0]->actor, ranks[0]->actor_edm2_1_f32);
            ranks[0]->actor.save_safetensors(
                cfg.out_dir + "/actor." + edm2_key1 + ".safetensors",
                true,
                &meta_edm1
            );
        }
        if (cfg.edm2_snap_every > 0 &&
            ((save_gen % cfg.edm2_snap_every) == 0 || save_gen == cfg.gens)) {
            save_ddp_edm2_step_snaps(save_gen);
        }
    }
    if (use_actor_gpa && ranks[0]->actor_gpa_z_f32 != nullptr &&
        ranks[0]->actor_gpa_tmp_f32 != nullptr) {
        v72_recover_gpa_primal_x(
            ranks[0]->actor,
            ranks[0]->actor.master_f32,
            ranks[0]->actor_gpa_z_f32,
            ranks[0]->actor_gpa_tmp_f32,
            cfg.actor_gpa_mu_y,
            0.0F,
            ranks[0]->stream
        );
        ck(cudaStreamSynchronize(ranks[0]->stream), "ddp gpa_x save sync");
        const auto meta_gpa_x = make_ddp_ckpt_meta(false, true, "gpa_x", 0.0F, save_gen);
        EvalEmaSaveGuardDdp gpa_guard(ranks[0]->actor, ranks[0]->actor_gpa_tmp_f32);
        ranks[0]
            ->actor.save_safetensors(cfg.out_dir + "/actor.gpa_x.safetensors", true, &meta_gpa_x);
    }
    ranks[0]
        ->privq.save_safetensors(cfg.out_dir + "/privq.latest.safetensors", false, &meta_prq_lat);
    ranks[0]->privq.save_safetensors(cfg.out_dir + "/privq.ema.safetensors", true, &meta_prq_ema);
    save_v72_ddp_opt_state(
        cfg.out_dir + "/opt_state.bin",
        cfg.use_muon,
        save_gen,
        summary.total_decisions,
        a_step,
        q_step,
        ranks[0]->actor,
        ranks[0]->privq,
        make_rank0_opt_ptrs()
    );
    write_v72_ddp_checkpoint_meta_atomic(
        cfg.out_dir + "/checkpoint_meta.json",
        save_gen,
        summary.total_decisions,
        a_step,
        q_step,
        cfg.use_muon,
        is_scratch,
        edm2_step
    );
    last_saved_gen = save_gen;
}

DdpOptPtrs DdpStage2aRunner::make_rank0_opt_ptrs() {
    auto& r0 = *ranks[0];
    return {
        r0.am,
        r0.av,
        r0.qm,
        r0.qv,
        &r0.opt_a_muon,
        &r0.opt_q_muon,
        use_actor_gpa ? r0.actor_gpa_z_f32 : nullptr
    };
}

}  // namespace hydra3::v72::ddp
