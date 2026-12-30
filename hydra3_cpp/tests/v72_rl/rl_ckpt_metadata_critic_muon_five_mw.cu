
#include "rl_test_support.hpp"

TEST(V72Rl, CkptMetadataInitEmaOptStateResumeAndTelemetryKeys) {
    using namespace hydra3::v72;
    // 1. Direct helper check for build_v72_ckpt_metadata required keys
    V72CkptMetaInfo mi{};
    mi.arch = "fast12m";
    mi.utility_mode = "arena";
    mi.gen = 7;
    mi.total_decisions = 12345ULL;
    mi.wire_cols = kV72PrivWireWidth;
    mi.is_ema = true;
    mi.privq_factorization_a = true;
    const auto meta_map = build_v72_ckpt_metadata(mi);
    EXPECT_EQ(meta_map.at("backend"), "cuda");
    EXPECT_EQ(meta_map.at("arch"), "fast12m");
    EXPECT_FALSE(meta_map.at("git_sha").empty());
    EXPECT_EQ(meta_map.at("is_ema"), "true");
    EXPECT_EQ(meta_map.at("gen"), "7");
    EXPECT_EQ(meta_map.at("total_decisions"), "12345");
    EXPECT_EQ(meta_map.at("utility_mode"), "arena");
    EXPECT_EQ(meta_map.at("privq_factorization_a"), "true");
    EXPECT_EQ(meta_map.at("wire_cols"), "144");
    EXPECT_EQ(meta_map.at("wire_version"), "6");
    EXPECT_EQ(meta_map.at("wire_features_v2"), "true");

    V72CkptMetaInfo mi_edm2 = mi;
    mi_edm2.ema_kind = "edm2_0075";
    mi_edm2.edm2_sigma_rel = 0.075F;
    const auto edm2_meta_map = build_v72_ckpt_metadata(mi_edm2);
    EXPECT_EQ(edm2_meta_map.at("ema_kind"), "edm2_0075");
    EXPECT_NEAR(std::stof(edm2_meta_map.at("edm2_sigma_rel")), 0.075F, 1.0e-5F);

    // 2. 2-gen run verifying __metadata__, opt_state.bin, eval_ema, and new telemetry keys
    const std::string out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_wp34_resume");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);

    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.out_dir = out_dir;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.gens = 2;
    cfg.start_gen = 1;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.ema_beta = 0.90F;
    cfg.eval_ema_beta = 0.98F;
    cfg.dist_q_rank4 = true;
    cfg.privq_factorization_a = true;
    cfg.save_every = 2;
    cfg.log_every = 1;
    cfg.seed = 72911ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_FALSE(s1.preempted);
    EXPECT_GT(s1.last_event_gru_norm, 0.0F);
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_east));
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_south));
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_s4));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_east));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_south));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_s4));
    EXPECT_TRUE(std::isfinite(s1.last_ent_disc));
    EXPECT_TRUE(std::isfinite(s1.last_ent_riichi));
    EXPECT_TRUE(std::isfinite(s1.last_ent_meld));
    EXPECT_TRUE(std::isfinite(s1.last_ent_other));

    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.eval_ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/opt_state.bin"));

    auto read_st_hdr = [](const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        EXPECT_TRUE(ifs.is_open()) << path;
        std::uint64_t hlen = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hlen), 8);
        std::string hdr(static_cast<std::size_t>(hlen), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
        ifs.close();
        return hdr;
    };
    const std::string act_lat_hdr = read_st_hdr(out_dir + "/actor.latest.safetensors");
    const std::string act_ema_hdr = read_st_hdr(out_dir + "/actor.ema.safetensors");
    const std::string prq_ema_hdr = read_st_hdr(out_dir + "/privq.ema.safetensors");
    EXPECT_NE(act_lat_hdr.find("\"__metadata__\":"), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"backend\":\"cuda\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"arch\":\"fast12m\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"is_ema\":\"false\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"gen\":\"2\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"utility_mode\":\"tenhou\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"privq_factorization_a\":\"true\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_cols\":\"128\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_version\":\"6\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_features_v2\":\"true\""), std::string::npos);
    EXPECT_NE(act_ema_hdr.find("\"is_ema\":\"true\""), std::string::npos);
    EXPECT_NE(act_ema_hdr.find("\"wire_cols\":\"128\""), std::string::npos);
    EXPECT_NE(prq_ema_hdr.find("\"is_ema\":\"true\""), std::string::npos);
    EXPECT_NE(prq_ema_hdr.find("\"wire_cols\":\"144\""), std::string::npos);

    {
        std::ifstream mf(out_dir + "/metrics.jsonl");
        ASSERT_TRUE(mf.is_open());
        std::string line, last_line;
        while (std::getline(mf, line)) {
            if (!line.empty()) {
                last_line = line;
            }
        }
        mf.close();
        EXPECT_NE(last_line.find("\"critic_ev_east\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_ev_south\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_ev_s4\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_east\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_south\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_s4\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_disc\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_riichi\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_meld\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_other\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"event_gru_norm\":"), std::string::npos);
    }

    // 3. Separate --init-actor-ema + --init-privq-ema + --resume-opt-state round-trip
    const std::string alt_ema_path = out_dir + "/alt_actor_ema.safetensors";
    {
        V72ModelParams alt_actor;
        alt_actor.allocate_and_init(v72_actor_config_from_name("fast12m"), 99999ULL, false);
        alt_actor.save_safetensors(alt_ema_path, false, &meta_map);
    }
    V72RlConfig cfg2 = cfg;
    cfg2.from_scratch = false;
    cfg2.init_actor_ckpt = out_dir + "/actor.latest.safetensors";
    cfg2.init_actor_ema_ckpt = alt_ema_path;
    cfg2.init_privq_ckpt = out_dir + "/privq.latest.safetensors";
    cfg2.init_privq_ema_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.resume_opt_state_path = out_dir + "/opt_state.bin";
    cfg2.kl_ema_beta = 0.04F;
    cfg2.kl_bc_beta = 0.0F;
    cfg2.actor_anchor_wd = 0.0F;
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.total_decisions, s1.total_decisions + 16ULL * 6ULL);
    EXPECT_GT(s2.actor_opt_steps, s1.actor_opt_steps);
    EXPECT_GT(s2.critic_opt_steps, s1.critic_opt_steps);
    // Distinct alt_actor_ema produces non-trivial KL against actor.latest (not zero clone!)
    EXPECT_GT(s2.last_kl_ema, 1.0e-4F);

    // 4. Fail fast when opt_state.bin optimizer mode mismatches runtime config
    V72RlConfig bad_opt = cfg2;
    bad_opt.use_muon = true;
    EXPECT_THROW(static_cast<void>(run_v72_stage2a_ppo(bad_opt)), std::runtime_error);

    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, CountHeroPerTickAndCriticMuonWdDefaults) {
    using namespace hydra3::v72;
    const V72RlConfig def_cfg{};
    EXPECT_FLOAT_EQ(def_cfg.critic_muon_wd, 0.03F);

    constexpr int kT = 4;
    constexpr int kB = 300;
    std::vector<std::uint8_t> h_mask(static_cast<std::size_t>(kT * kB), 0U);
    std::uint32_t exp_cnt[kT] = {0U, 0U, 0U, 0U};
    for (int t = 0; t < kT; ++t) {
        for (int g = 0; g < kB; ++g) {
            const bool is_h = (t == 0) ? false
                : (t == 1)             ? true
                : (t == 2)             ? ((g % 3) == 0)
                                       : ((g & 3) == 1);
            if (is_h) {
                h_mask[static_cast<std::size_t>(t * kB + g)] = 1U;
                ++exp_cnt[t];
            }
        }
    }
    std::uint8_t* d_mask = nullptr;
    std::uint32_t* d_cnt = nullptr;
    ASSERT_EQ(cudaMalloc(&d_mask, h_mask.size()), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_cnt, static_cast<std::size_t>(kT) * sizeof(std::uint32_t)),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    launch_v72_count_hero_per_tick(d_mask, kT, kB, d_cnt, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::uint32_t got_cnt[kT] = {99U, 99U, 99U, 99U};
    ASSERT_EQ(
        cudaMemcpy(
            got_cnt,
            d_cnt,
            static_cast<std::size_t>(kT) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int t = 0; t < kT; ++t) {
        EXPECT_EQ(got_cnt[t], exp_cnt[t]) << "t=" << t;
    }
    static_cast<void>(cudaFree(d_mask));
    static_cast<void>(cudaFree(d_cnt));
}

TEST(V72Rl, FiveMWireV7M4cL2InitEdm2S3cDirected24SingleGpuParitySmoke) {
    using namespace hydra3::v72;
    const std::string out_dir = test_util::tmp_path("test_v72_rl_5m_v7_parity");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);

    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.arch = "5m";
    cfg.critic_arch = "auto";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.shuffle_mb_ticks = true;
    cfg.wire_version = 7;
    cfg.max_events = 96;
    cfg.directed_graph_bias = true;
    cfg.enable_s3_equiv = true;
    cfg.enable_cand_direct = true;
    cfg.cand_target_weight = 0.04F;
    cfg.actor_rank4_weight = 0.05F;
    cfg.actor_hlgauss_weight = 0.03F;
    cfg.reading_target_weight = 0.10F;
    cfg.reading_target_end = 0.02F;
    cfg.b2_pos_weight = 4.0F;
    cfg.use_muon = true;
    cfg.ns_mode = "pion";
    cfg.muon_lr_ratio = 4.5F;
    cfg.v73_new_layer_lr_mult = 4.5F;
    cfg.event_gru_dw_lr_mult = 5.0F;
    cfg.critic_muon_wd = 0.0F;
    cfg.critic_l2_init_wd = 0.015F;
    cfg.actor_l2_init_wd = 0.005F;
    cfg.q_huber_delta = 1.0F;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.gamma = 1.0F;
    cfg.dr_control_variate = true;
    cfg.live_vpi = true;
    cfg.unify_trunc_head = true;
    cfg.adaptive_dr_cstar = true;
    cfg.fix_qmse_jacobian = true;
    cfg.qboost_4seat = true;
    cfg.adv_fixed_scale = 0.33F;
    cfg.adv_clip = 8.0F;
    cfg.clip_lo = 0.035F;
    cfg.clip_hi = 0.060F;
    cfg.clip_power = 0.30F;
    cfg.kl_ema_beta = 0.015F;
    cfg.kl_ema_end = 0.005F;
    cfg.kl_ema_power = 0.25F;
    cfg.kl_bc_beta = 0.0F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_unif_fwd_w[0] = 5.0e-4F;
    cfg.kl_unif_fwd_w[1] = 2.0e-3F;
    cfg.kl_unif_fwd_w[2] = 6.0e-3F;
    cfg.kl_unif_fwd_w[3] = 5.0e-4F;
    cfg.kl_unif_power = 0.35F;
    cfg.kl_unif_fwd_scale_end = 0.10F;
    cfg.kl_riichi_dama_beta = 0.009F;
    cfg.kl_riichi_dama_one_sided = true;
    cfg.wsd_stable_frac = 0.90F;
    cfg.lr_warmup_gens = 1;
    cfg.lr_min_ratio = 0.10F;
    cfg.enable_edm2_ema = true;
    cfg.edm2_sigma0 = 0.03F;
    cfg.edm2_sigma1 = 0.075F;
    cfg.fork_audit_prob = 0.08F;
    cfg.fork_max_count = 4;
    cfg.fork_horizon = 4;
    cfg.fork_pair_weight = 0.25F;
    cfg.log_every = 1;
    cfg.save_every = 2;
    cfg.seed = 73811ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_EQ(s1.total_decisions, 16ULL * 8ULL * 2ULL);
    EXPECT_EQ(s1.nonfinite_steps, 0ULL);
    EXPECT_LT(s1.max_ep0_init_kl, 1.0e-5F);
    EXPECT_GT(s1.fork_pairs_run, 0ULL);
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.edm2_003.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.edm2_0075.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.init.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.init.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/checkpoint_meta.json"));

    V72RlConfig cfg2 = cfg;
    cfg2.init_actor_ckpt = out_dir + "/actor.latest.safetensors";
    cfg2.init_actor_ema_ckpt = out_dir + "/actor.ema.safetensors";
    cfg2.init_actor_edm2_0_ckpt = out_dir + "/actor.edm2_003.safetensors";
    cfg2.init_actor_edm2_1_ckpt = out_dir + "/actor.edm2_0075.safetensors";
    cfg2.init_actor_init_ckpt = out_dir + "/actor.init.safetensors";
    cfg2.init_privq_ckpt = out_dir + "/privq.latest.safetensors";
    cfg2.init_privq_ema_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.init_privq_init_ckpt = out_dir + "/privq.init.safetensors";
    cfg2.resume_opt_state_path = out_dir + "/opt_state.bin";
    cfg2.edm2_start_step = 2;
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    cfg2.save_every = 1;

    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.total_decisions, s1.total_decisions + 16ULL * 8ULL);
    EXPECT_EQ(s2.nonfinite_steps, 0ULL);
    EXPECT_LT(s2.max_ep0_init_kl, 1.0e-5F);
    EXPECT_GT(s2.actor_opt_steps, s1.actor_opt_steps);
    EXPECT_GT(s2.critic_opt_steps, s1.critic_opt_steps);

    std::filesystem::remove_all(out_dir, rm_ec);
}
