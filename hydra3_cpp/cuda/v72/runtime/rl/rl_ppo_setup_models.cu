#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

U64 RlPpoRun::next_epoch_seed() {
    const U64 e = reset_epoch++;
    return mahcu::mix_u64(
        mahcu::mix_u64(cfg.seed) ^
        mahcu::mix_u64(e * static_cast<U64>(0x9E3779B97F4A7C15ULL) + 0x2A72C001ULL)
    );
}

void RlPpoRun::setup_models() {
    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage2a_ppo: load_tables failed: " + tbl_err);
    }
    ecfg.fused_riichi = true;
    batch = std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, cfg.games, cfg.seed, false);

    acfg = make_rl_actor_cfg(cfg);
    qcfg = make_rl_privq_cfg(cfg, acfg);
    if (cfg.enable_hyperball && acfg.is_v73_wire()) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo: enable_hyperball is incompatible with wire_version >= 7 "
            "(zero-init scorer.w_hero_seat would freeze at R=1e-6)"
        );
    }
    use_actor_gpa = (cfg.actor_gpa_mu_x > 0.0F || cfg.actor_gpa_mu_y > 0.0F);
    if (use_actor_gpa) {
        if (cfg.enable_hyperball) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: Smooth GPA is incompatible with Soft-Hyperball "
                "(--enable-hyperball)"
            );
        }
        if (!(cfg.actor_gpa_mu_x > 0.0F && cfg.actor_gpa_mu_x < 1.0F) ||
            !(cfg.actor_gpa_mu_y > 0.0F && cfg.actor_gpa_mu_y <= 1.0F)) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: Smooth GPA requires actor_gpa_mu_x in (0,1) and "
                "actor_gpa_mu_y in (0,1]"
            );
        }
    }
    is_v73 = acfg.is_v73_wire() || qcfg.is_v73_wire();
    ev_stride = acfg.effective_max_events();
    ev_s = static_cast<Sz>(ev_stride);
    use_cand_target = acfg.enable_cand_target;
    use_actor_qpub = acfg.enable_actor_q_pub_rank4 && (cfg.actor_qpub_rank4_weight > 0.0F);
    use_reading_target = acfg.enable_reading_heads;
    eff_actor_rk4_w = (cfg.actor_rank4_weight >= 0.0F) ? cfg.actor_rank4_weight : cfg.rank4_weight;
    eff_actor_hlg_w =
        (cfg.actor_hlgauss_weight >= 0.0F) ? cfg.actor_hlgauss_weight : cfg.hlgauss_weight;
    has_explicit_actor_vh = (cfg.actor_rank4_weight >= 0.0F) || (cfg.actor_hlgauss_weight >= 0.0F);
    eff_skip_actor_vh = has_explicit_actor_vh
        ? (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F)
        : (cfg.skip_actor_value_head || (eff_actor_rk4_w <= 0.0F && eff_actor_hlg_w <= 0.0F));
    use_actor_vh_priv = (!eff_skip_actor_vh && cfg.actor_vh_priv_blend > 0.0F);
    if (cfg.enable_edm2_ema) {
        edm2_key0 = edm2_key_for_sigma_rl(cfg.edm2_sigma0);
        edm2_key1 = edm2_key_for_sigma_rl(cfg.edm2_sigma1);
        if (edm2_key0 == edm2_key1) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo: edm2_sigma0 and edm2_sigma1 must produce distinct keys"
            );
        }
        edm2_gamma0 = edm2_sigma_rel_to_gamma_rl(static_cast<double>(cfg.edm2_sigma0));
        edm2_gamma1 = edm2_sigma_rel_to_gamma_rl(static_cast<double>(cfg.edm2_sigma1));
    }
    qboost4_active = cfg.qboost_4seat && cfg.dist_q_rank4;
    payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);

    has_actor_ckpt = !cfg.init_actor_ckpt.empty() && cfg.init_actor_ckpt != "__scratch__" &&
        cfg.init_actor_ckpt != "__synthetic__";
    is_scratch =
        cfg.from_scratch || cfg.init_actor_ckpt.empty() || cfg.init_actor_ckpt == "__scratch__";
    need_bc_kl = (cfg.kl_bc_beta > 0.0F);
    need_bc_anchor_wd = !is_scratch && (cfg.actor_anchor_wd > 0.0F);
    need_actor_bc = need_bc_kl || need_bc_anchor_wd;

    if (start_gen > 1 && !cfg.resume_opt_state_path.empty()) {
        const auto expected_ckpt_gen = static_cast<std::int64_t>(start_gen - 1);
        auto verify_resume_ckpt_gen = [&](const char* role, const std::string& path) {
            std::int64_t ckpt_gen = -1;
            if (read_v72_safetensors_metadata_gen(path, ckpt_gen) &&
                ckpt_gen != expected_ckpt_gen) {
                throw std::runtime_error(
                    std::string("run_v72_stage2a_ppo: ") + role +
                    " checkpoint __metadata__[\"gen\"] mismatch in " + path + " (file gen=" +
                    std::to_string(ckpt_gen) + ", expected " + std::to_string(expected_ckpt_gen) +
                    " for start_gen=" + std::to_string(start_gen) +
                    "; possible mid-save SIGKILL tear)"
                );
            }
        };
        if (has_actor_ckpt) {
            verify_resume_ckpt_gen("actor", cfg.init_actor_ckpt);
        }
        if (!cfg.init_privq_ckpt.empty() && cfg.init_privq_ckpt != "__synthetic__") {
            verify_resume_ckpt_gen("privq", cfg.init_privq_ckpt);
        }
    }

    actor.allocate_and_init(acfg, cfg.seed + 11ULL, true);
    if (has_actor_ckpt) {
        actor.load_safetensors(cfg.init_actor_ckpt, false);
    }
    if (need_actor_bc) {
        actor_bc.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    }
    actor_ema.allocate_and_init(acfg, cfg.seed + 11ULL, false);
    privq.allocate_and_init(qcfg, cfg.seed + 29ULL, true, qboost4_active);
    if (!cfg.init_privq_ckpt.empty()) {
        privq.load_safetensors(cfg.init_privq_ckpt, false);
    }
    privq_ema.allocate_and_init(qcfg, cfg.seed + 29ULL, false, qboost4_active);

    stream_guard = std::make_unique<ScopedCudaStream>();
    stream = stream_guard->get();
    if (cfg.init_privq_ckpt.empty() && has_actor_ckpt) {
        privq.init_privq_from_actor(actor, stream);
    }
    if (acfg.enable_s3_equiv) {
        v72_project_s3_equiv(actor, stream);
    }
    if (qcfg.enable_s3_equiv) {
        v72_project_s3_equiv(privq, stream);
    }
    if (cfg.actor_l2_init_wd > 0.0F) {
        actor.snapshot_init_f32(stream);
        if (!cfg.init_actor_init_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before load actor init");
            actor.load_init_safetensors(cfg.init_actor_init_ckpt);
        } else if (start_gen == 1) {
            ck(cudaStreamSynchronize(stream), "sync before save actor init");
            V72CkptMetaInfo minfo{};
            minfo.arch = cfg.arch;
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = acfg.wire_width;
            minfo.wire_version = acfg.wire_version;
            minfo.max_events = acfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = acfg.enable_event_gru;
            minfo.enable_s3_equiv = acfg.enable_s3_equiv;
            minfo.directed_graph_bias = acfg.directed_graph_bias;
            minfo.enable_cand_direct = acfg.enable_cand_direct;
            minfo.ema_kind = "actor_init";
            const auto meta_ai = build_v72_ckpt_metadata(minfo);
            actor.save_init_safetensors(cfg.out_dir + "/actor.init.safetensors", &meta_ai);
        }
    }
    if (cfg.critic_l2_init_wd > 0.0F) {
        privq.snapshot_init_f32(stream);
        if (!cfg.init_privq_init_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before load privq init");
            privq.load_init_safetensors(cfg.init_privq_init_ckpt);
        } else if (start_gen == 1) {
            ck(cudaStreamSynchronize(stream), "sync before save privq init");
            V72CkptMetaInfo minfo{};
            minfo.arch = resolve_critic_arch_name(cfg);
            minfo.utility_mode = v72_utility_mode_name(cfg.utility_mode);
            minfo.gen = 0;
            minfo.total_decisions = 0ULL;
            minfo.wire_cols = qcfg.wire_width;
            minfo.wire_version = qcfg.wire_version;
            minfo.max_events = qcfg.effective_max_events();
            minfo.is_ema = false;
            minfo.privq_factorization_a = cfg.privq_factorization_a;
            minfo.enable_event_gru = qcfg.enable_event_gru;
            minfo.enable_s3_equiv = qcfg.enable_s3_equiv;
            minfo.directed_graph_bias = qcfg.directed_graph_bias;
            minfo.enable_cand_direct = qcfg.enable_cand_direct;
            minfo.ema_kind = "privq_init";
            const auto meta_qi = build_v72_ckpt_metadata(minfo);
            privq.save_init_safetensors(cfg.out_dir + "/privq.init.safetensors", &meta_qi);
        }
    }

    reset_epoch = 1ULL + static_cast<U64>(start_gen - 1) * static_cast<U64>(cfg.horizon + 1);
    batch->reset_with_epoch_async(next_epoch_seed(), stream);

    // Initialize actor/privq EMA from explicit resume checkpoints when provided; otherwise clone
    // master -> EMA before creating frozen clones (preserves EMA across preemption resumes).
    if (!cfg.init_actor_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before init actor ema");
        actor.load_safetensors(cfg.init_actor_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               actor.ema_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init actor ema");
    }
    if (!cfg.init_privq_ema_ckpt.empty()) {
        ck(cudaStreamSynchronize(stream), "sync before init privq ema");
        privq.load_safetensors(cfg.init_privq_ema_ckpt, true);
    } else {
        ck(cudaMemcpyAsync(
               privq.ema_f32,
               privq.master_f32,
               privq.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init privq ema");
    }
    // Initialize frozen BC anchor only when kl_bc > 0 or non-scratch anchor_wd > 0
    if (need_actor_bc) {
        ck(cudaMemcpyAsync(
               actor_bc.master_f32,
               actor.master_f32,
               actor.total_numel * sizeof(float),
               cudaMemcpyDeviceToDevice,
               stream
           ),
           "init bc anchor");
        actor_bc.sync_bf16_from_f32(stream);
    }
    if (cfg.eval_ema_beta > 0.0F) {
        actor_eval_ema.allocate_copy(
            !cfg.init_actor_ema_ckpt.empty() ? actor.ema_f32 : actor.master_f32,
            actor.total_numel,
            stream
        );
        if (!cfg.init_actor_eval_ema_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor eval ema");
            EvalEmaSaveGuard eval_ema_load_guard(actor, actor_eval_ema.ptr);
            actor.load_safetensors(cfg.init_actor_eval_ema_ckpt, true);
        }
    }
    if (cfg.enable_edm2_ema) {
        const float* edm2_src = !cfg.init_actor_ema_ckpt.empty() ? actor.ema_f32 : actor.master_f32;
        actor_edm2_0.allocate_copy(edm2_src, actor.total_numel, stream);
        actor_edm2_1.allocate_copy(edm2_src, actor.total_numel, stream);
        if (!cfg.init_actor_edm2_0_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor edm2_0");
            EvalEmaSaveGuard guard0(actor, actor_edm2_0.ptr);
            actor.load_safetensors(cfg.init_actor_edm2_0_ckpt, true);
        }
        if (!cfg.init_actor_edm2_1_ckpt.empty()) {
            ck(cudaStreamSynchronize(stream), "sync before init actor edm2_1");
            EvalEmaSaveGuard guard1(actor, actor_edm2_1.ptr);
            actor.load_safetensors(cfg.init_actor_edm2_1_ckpt, true);
        }
    }
    if (use_actor_gpa) {
        actor_gpa_z.allocate_copy(actor.master_f32, actor.total_numel, stream);
        actor_gpa_tmp.allocate_copy(actor.master_f32, actor.total_numel, stream);
    }
    sync_eval_clone_from_ema(actor, actor_ema, stream);
    sync_eval_clone_from_ema(privq, privq_ema, stream);
}

}  // namespace hydra3::v72::rl
