
#include "rl_test_support.hpp"

TEST(V72Rl, ForkPairsShareWallAcrossKyokuTransition) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig src_cfg{};
    src_cfg.fused_riichi = true;
    src_cfg.crn_round_wall_key = false;
    mahcu::CudaBatch src(tbl.view, src_cfg, 4, 72880ULL, false);
    src.reset();

    // Clone 2 source lanes into 2 paired branches (0 <-> 2 and 1 <-> 3) inside fork_batch with
    // crn_round_wall_key = true and a fresh pair_seed_base. Advance ALL 4 lanes with identical
    // first-legal actions until BOTH pairs cross at least one kyoku boundary (round or honba changes).
    // Assert branches A and B remain BIT-IDENTICAL across the kyoku boundary (deck + hands!),
    // while pair 0 and pair 1 receive distinct next-kyoku walls!
    mahcu::EngineConfig fcfg{};
    fcfg.fused_riichi = true;
    fcfg.crn_round_wall_key = true;
    mahcu::CudaBatch forks(tbl.view, fcfg, 4, 72881ULL, false);
    forks.reset();

    const int h_src[2] = {0, 1};
    int* d_src = nullptr;
    ASSERT_EQ(cudaMalloc(&d_src, sizeof(h_src)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_src, h_src, sizeof(h_src), cudaMemcpyHostToDevice), cudaSuccess);
    forks.copy_indexed_pairs_from_async(src, d_src, 2, 0, 2, nullptr, 0x72F04C5EED1234ULL);
    (void)cudaFree(d_src);

    std::vector<mahcu::State> init_st(4);
    forks.download_states(init_st.data());
    const int init_r0 = init_st[0].round.round;
    const int init_h0 = init_st[0].round.honba;
    const int init_r1 = init_st[1].round.round;
    const int init_h1 = init_st[1].round.honba;

    bool crossed0 = false;
    bool crossed1 = false;
    std::vector<mahcu::State> cur(4);
    mahcu::i32 acts[4] = {};
    for (int step = 0; step < 600 && !(crossed0 && crossed1); ++step) {
        forks.download_states(cur.data());
        for (int lane = 0; lane < 4; ++lane) {
            const int cp = cur[static_cast<std::size_t>(lane)].current_player;
            int chosen = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (cur[static_cast<std::size_t>(lane)].players.legal_action_mask[cp][a] != 0U) {
                    chosen = a;
                    break;
                }
            }
            acts[lane] = chosen;
        }
        // Guarantee identical actions for branches A and B in each pair!
        acts[2] = acts[0];
        acts[3] = acts[1];
        forks.step(acts);
        forks.download_states(cur.data());
        if (!crossed0 && (cur[0].round.round != init_r0 || cur[0].round.honba != init_h0)) {
            crossed0 = true;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                EXPECT_EQ(cur[0].round.deck[i], cur[2].round.deck[i]) << "pair 0 deck idx " << i;
            }
            for (int p = 0; p < 4; ++p) {
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    EXPECT_EQ(cur[0].players.hand[p][f], cur[2].players.hand[p][f]);
                }
            }
        }
        if (!crossed1 && (cur[1].round.round != init_r1 || cur[1].round.honba != init_h1)) {
            crossed1 = true;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                EXPECT_EQ(cur[1].round.deck[i], cur[3].round.deck[i]) << "pair 1 deck idx " << i;
            }
            for (int p = 0; p < 4; ++p) {
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    EXPECT_EQ(cur[1].players.hand[p][f], cur[3].players.hand[p][f]);
                }
            }
        }
    }
    EXPECT_TRUE(crossed0);
    EXPECT_TRUE(crossed1);
    int diff_deck = 0;
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
        if (cur[0].round.deck[i] != cur[1].round.deck[i]) {
            ++diff_deck;
        }
    }
    EXPECT_GT(diff_deck, 40);
}

TEST(V72Rl, CriticWarmupOwnLrClockAndSplitMetrics) {
    using namespace hydra3::v72;
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_r25_critic_warmup_clock");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.games = 64;
    cfg.horizon = 16;
    cfg.minibatch_steps = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.gens = 5;
    cfg.critic_warmup_gens = 4;
    cfg.lr_warmup_gens = 20;  // old bug pinned critic_lr at 1/20 = 5% during all 4 warmup gens!
    cfg.actor_lr = 1.0e-4F;
    cfg.critic_lr = 1.0e-4F;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.fork_audit_prob = 0.05F;
    cfg.fork_max_count = 16;
    cfg.fork_horizon = 4;
    cfg.regret_head = true;
    cfg.regret_use_for_dr = false;  // auxiliary-only mode!
    cfg.regret_dr_blend = 0.0F;
    cfg.tv_critic_slots = 4;
    cfg.tv_critic_cap = 256;
    cfg.tv_critic_passes = 1;
    cfg.save_every = 100;
    cfg.log_every = 1;
    cfg.seed = 72955ULL;

    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 5);
    EXPECT_EQ(s.nonfinite_steps, 0ULL);
    EXPECT_TRUE(std::isfinite(s.last_q_mse_pure));
    EXPECT_TRUE(std::isfinite(s.last_q_act_rk4_ce));
    EXPECT_GE(s.last_q_mse_pure, 0.0F);
    EXPECT_GT(s.last_q_act_rk4_ce, 0.0F);
    EXPECT_GT(s.last_regret_pool_n, 0);
    EXPECT_TRUE(std::isfinite(s.last_regret_pred_rms));
    EXPECT_TRUE(std::isfinite(s.last_regret_pool_slope));
    EXPECT_TRUE(std::isfinite(s.last_regret_pool_corr));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_q_mse));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_rk4_ce));

    // Read metrics.jsonl and prove critic_lr ramped smoothly to full 1e-4 during gens 1..4!
    std::ifstream mf(std::filesystem::path(cfg.out_dir) / "metrics.jsonl");
    ASSERT_TRUE(mf.is_open());
    std::vector<double> clrs;
    std::string line;
    while (std::getline(mf, line)) {
        const auto pos = line.find("\"critic_lr\":");
        ASSERT_NE(pos, std::string::npos) << line;
        clrs.push_back(std::stod(line.substr(pos + 12U)));
        EXPECT_NE(line.find("\"q_mse\":"), std::string::npos);
        EXPECT_NE(line.find("\"q_loss_total\":"), std::string::npos);
        EXPECT_NE(line.find("\"q_act_rk4_ce\":"), std::string::npos);
        EXPECT_NE(line.find("\"regret_pool_n\":"), std::string::npos);
        EXPECT_NE(line.find("\"tv_unif_n\":"), std::string::npos);
    }
    mf.close();
    std::filesystem::remove_all(cfg.out_dir);
    ASSERT_EQ(clrs.size(), 5U);
    EXPECT_NEAR(clrs[0], 2.5e-5, 1.0e-7);  // gen 1 of 4: 1/4 * 1e-4
    EXPECT_NEAR(clrs[1], 5.0e-5, 1.0e-7);  // gen 2 of 4: 2/4 * 1e-4
    EXPECT_NEAR(clrs[2], 7.5e-5, 1.0e-7);  // gen 3 of 4: 3/4 * 1e-4
    EXPECT_NEAR(clrs[3], 1.0e-4, 1.0e-7);  // gen 4 of 4: full 1.0x critic_lr (not 5e-6!)
    EXPECT_GT(clrs[4], 8.0e-5);  // gen 5: smooth cosine continuation, no post-warmup cliff!
}

TEST(V72Rl, PrivQFactorizationAZeroLeakageCpuAndGpu) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 2, 72971ULL, false);
    batch.reset();
    // Advance a few plies so deck/hands/rivers are mid-kyoku.
    std::vector<mahcu::State> sts(2);
    mahcu::i32 acts[2] = {};
    for (int step = 0; step < 12; ++step) {
        batch.download_states(sts.data());
        for (int g = 0; g < 2; ++g) {
            const int cp = sts[static_cast<std::size_t>(g)].current_player;
            acts[g] = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (sts[static_cast<std::size_t>(g)].players.legal_action_mask[cp][a] != 0U) {
                    acts[g] = a;
                    break;
                }
            }
        }
        batch.step(acts);
    }
    batch.download_states(sts.data());
    mahcu::State st0 = sts[0];
    mahcu::State st_mut = st0;

    // 1. Mutate face-down ura_dora_indicators[0] to a different face.
    st_mut.round.ura_dora_indicators[0] =
        static_cast<mahcu::i8>((static_cast<int>(st0.round.ura_dora_indicators[0]) + 5) % 34);
    // 2. Swap a live-wall tile (ld) with an unseen dead-wall tile (ura slot 8, distinct from
    //    revealed omote dora indicator 9 and drawn rinshan 10..13).
    const int ld = static_cast<int>(st0.round.last_deck_ix);
    const int nd = static_cast<int>(st0.round.next_deck_ix);
    ASSERT_LT(ld, nd);
    int swap_live_ix = ld;
    for (int ix = ld; ix <= nd; ++ix) {
        if (st0.round.deck[ix] != st0.round.deck[8]) {
            swap_live_ix = ix;
            break;
        }
    }
    ASSERT_NE(st0.round.deck[swap_live_ix], st0.round.deck[8]);
    std::swap(st_mut.round.deck[swap_live_ix], st_mut.round.deck[8]);

    // CPU check: Factorization-A MUST have 0.000000 diff; legacy MUST differ!
    std::vector<mahcu::u16> cpu_fa0(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_fa1(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_leg0(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_leg1(mahcu::kPrivTokenFloatsV72, 0U);
    mahcu::V72EncodeMeta meta_fa{};
    meta_fa.privq_factorization_a = true;
    mahcu::V72EncodeMeta meta_leg{};
    meta_leg.privq_factorization_a = false;
    mahcu::encode_priv_tokens_v72(tbl.view, st0, ecfg.rules, meta_fa, cpu_fa0.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st_mut, ecfg.rules, meta_fa, cpu_fa1.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st0, ecfg.rules, meta_leg, cpu_leg0.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st_mut, ecfg.rules, meta_leg, cpu_leg1.data());

    int leg_diffs = 0;
    for (std::size_t i = 0U; i < cpu_fa0.size(); ++i) {
        EXPECT_EQ(cpu_fa0[i], cpu_fa1[i]) << "Factorization-A CPU leaked at idx=" << i;
        if (cpu_leg0[i] != cpu_leg1[i]) {
            ++leg_diffs;
        }
    }
    EXPECT_GT(leg_diffs, 0);
    // Verify ura cols (tile priv col +7 & opp priv col +6) are exact zero in Factorization-A!
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        EXPECT_EQ(
            cpu_fa0[static_cast<std::size_t>(
                f * mahcu::kPrivTokenWidthV72 + mahcu::kTokenWidthV72 + 7
            )],
            0U
        );
    }
    for (int o = 0; o < 3; ++o) {
        EXPECT_EQ(
            cpu_fa0[static_cast<std::size_t>(
                (35 + o) * mahcu::kPrivTokenWidthV72 + mahcu::kTokenWidthV72 + 6
            )],
            0U
        );
    }

    // GPU check: launch_packet_v72_priv_state with privq_factorization_a=true matches CPU bit-for-bit
    // and produces 0.000000 diff between st0 and st_mut!
    std::vector<mahcu::u16> pub_h(2U * mahcu::kTokenFloatsV72, 0U);
    mahcu::encode_actor_tokens_v72(
        tbl.view,
        st0,
        ecfg.rules,
        meta_fa,
        false,
        pub_h.data(),
        nullptr
    );
    mahcu::encode_actor_tokens_v72(
        tbl.view,
        st_mut,
        ecfg.rules,
        meta_fa,
        false,
        pub_h.data() + mahcu::kTokenFloatsV72,
        nullptr
    );
    mahcu::State two_st[2] = {st0, st_mut};
    mahcu::State* d_st = nullptr;
    mahcu::u16* d_pub = nullptr;
    mahcu::u16* d_priv = nullptr;
    ASSERT_EQ(cudaMalloc(&d_st, sizeof(two_st)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pub, pub_h.size() * sizeof(mahcu::u16)), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_priv, 2U * mahcu::kPrivTokenFloatsV72 * sizeof(mahcu::u16)),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_st, two_st, sizeof(two_st), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_pub, pub_h.data(), pub_h.size() * sizeof(mahcu::u16), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    mahcu::cuda_detail::PacketV72Config pcfg{};
    pcfg.games = 2;
    pcfg.rules = ecfg.rules;
    pcfg.meta = meta_fa;
    pcfg.privq_factorization_a = true;
    mahcu::cuda_detail::PacketV72PrivViews pv{};
    pv.tok_v72_bf16 = d_pub;
    pv.out_priv72_bf16 = d_priv;
    mahcu::Tables dev_tbl{};
    batch.get_fast_device_handles(nullptr, &dev_tbl);
    mahcu::cuda_detail::launch_packet_v72_priv_state(d_st, dev_tbl, pcfg, pv, nullptr);
    std::vector<mahcu::u16> gpu_fa(2U * mahcu::kPrivTokenFloatsV72, 0U);
    ASSERT_EQ(
        cudaMemcpy(
            gpu_fa.data(),
            d_priv,
            gpu_fa.size() * sizeof(mahcu::u16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int i = 0; i < mahcu::kPrivTokenFloatsV72; ++i) {
        const auto u = static_cast<std::size_t>(i);
        EXPECT_EQ(gpu_fa[u], gpu_fa[u + mahcu::kPrivTokenFloatsV72])
            << "Factorization-A GPU leaked at idx=" << i;
        EXPECT_EQ(gpu_fa[u], cpu_fa0[u]) << "Factorization-A GPU/CPU mismatch at idx=" << i;
    }
    (void)cudaFree(d_st);
    (void)cudaFree(d_pub);
    (void)cudaFree(d_priv);
}
