#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::setup_prologue() {
    W = std::max(1, cfg.gpus);
    if (cfg.search_distill_every > 0) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: Stage-2B search-distill is not yet supported in "
            "multi-GPU DDP; use gpus=1"
        );
    }
    if (cfg.multi_lambda && cfg.utility_mode != V72UtilityMode::TenhouUma) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: multi_lambda requires utility_mode == TenhouUma "
            "(per-lane lambda payoffs are only defined on Tenhou Uma)"
        );
    }
    r_accum = std::max(1, cfg.rollout_accum);
    if (r_accum > 1 && cfg.ppo_epochs > 1) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: rollout_accum > 1 requires ppo_epochs == 1"
        );
    }
    start_gen = std::max(1, cfg.start_gen);
    if (cfg.start_gen < 1 || start_gen > cfg.gens) {
        throw std::invalid_argument("run_v72_stage2a_ppo_ddp: start_gen must be in [1, gens]");
    }
    std::filesystem::create_directories(cfg.out_dir);
    sigusr1_guard = std::make_unique<ScopedDdpSigusr1Guard>();

    tables_owner = mahcu::TableSet{};
    tbl_err.clear();
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_stage2a_ppo_ddp: load_tables failed: " + tbl_err);
    }
    acfg = make_ddp_rl_actor_cfg(cfg);
    qcfg = make_ddp_rl_privq_cfg(cfg, acfg);
    if (cfg.enable_hyperball && acfg.is_v73_wire()) {
        throw std::invalid_argument(
            "run_v72_stage2a_ppo_ddp: enable_hyperball is incompatible with wire_version >= 7 "
            "(zero-init scorer.w_hero_seat would freeze at R=1e-6)"
        );
    }
    use_actor_gpa = (cfg.actor_gpa_mu_x > 0.0F || cfg.actor_gpa_mu_y > 0.0F);
    if (use_actor_gpa) {
        if (cfg.enable_hyperball) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: Smooth GPA is incompatible with Soft-Hyperball "
                "(--enable-hyperball)"
            );
        }
        if (!(cfg.actor_gpa_mu_x > 0.0F && cfg.actor_gpa_mu_x < 1.0F) ||
            !(cfg.actor_gpa_mu_y > 0.0F && cfg.actor_gpa_mu_y <= 1.0F)) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: Smooth GPA requires actor_gpa_mu_x in (0,1) and "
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
    edm2_gamma0 = 0.0;
    edm2_gamma1 = 0.0;
    edm2_key0.clear();
    edm2_key1.clear();
    if (cfg.enable_edm2_ema) {
        edm2_key0 = edm2_key_for_sigma_ddp(cfg.edm2_sigma0);
        edm2_key1 = edm2_key_for_sigma_ddp(cfg.edm2_sigma1);
        if (edm2_key0 == edm2_key1) {
            throw std::invalid_argument(
                "run_v72_stage2a_ppo_ddp: edm2_sigma0 and edm2_sigma1 must produce distinct keys"
            );
        }
        edm2_gamma0 = edm2_sigma_rel_to_gamma_ddp(static_cast<double>(cfg.edm2_sigma0));
        edm2_gamma1 = edm2_sigma_rel_to_gamma_ddp(static_cast<double>(cfg.edm2_sigma1));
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
                    std::string("run_v72_stage2a_ppo_ddp: ") + role +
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

    devs.assign(static_cast<Sz>(W), 0);
    if (!test_same_gpu) {
        for (int r = 0; r < W; ++r) {
            devs[static_cast<Sz>(r)] = r;
        }
    }
    if (test_same_gpu) {
        ddp.init_test_host_only(devs);
    } else {
        ddp.init(devs, {}, 0);  // auto-max NV6 bandwidth (override via HYDRA3_NCCL_CTAS)
    }
}

}  // namespace hydra3::v72::ddp
