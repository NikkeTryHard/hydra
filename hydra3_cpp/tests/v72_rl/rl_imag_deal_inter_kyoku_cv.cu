
#include "rl_test_support.hpp"

TEST(V72Rl, ImagDealInterKyokuCvExactDistributionAndZeroBias) {
    using namespace hydra3::v72;
    using Sz = std::size_t;

    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    // Part A: Capture real non-terminal kyoku boundaries & verify bit-exact metadata preservation
    // and exact opening-deal invariants after imag_deal_reshuffle_async!
    {
        constexpr int SB = 128;
        constexpr int kCap = 512;
        mahcu::CudaBatch src_batch(tbl.view, ecfg, SB, 720401ULL, false);
        mahcu::CudaBatch imag_batch(tbl.view, ecfg, kCap, 720402ULL, false);
        src_batch.reset_with_epoch_async(720401ULL, nullptr);
        imag_batch.reset_with_epoch_async(720402ULL, nullptr);

        std::int32_t* d_acts = nullptr;
        std::uint8_t *d_valid = nullptr, *d_kd = nullptr, *d_td = nullptr, *d_dealer = nullptr;
        int *d_kd_t = nullptr, *d_kd_g = nullptr;
        U32* d_kd_cnt = nullptr;
        mahcu::LaneRolloutMeta *d_mpre = nullptr, *d_mpost = nullptr;
        ASSERT_EQ(cudaMalloc(&d_acts, static_cast<Sz>(SB) * sizeof(std::int32_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_valid, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_td, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_dealer, static_cast<Sz>(kCap)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_t, static_cast<Sz>(kCap) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_g, static_cast<Sz>(kCap) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_cnt, sizeof(U32)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_mpre, static_cast<Sz>(SB) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(&d_mpost, static_cast<Sz>(SB) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_kd_cnt, 0, sizeof(U32)), cudaSuccess);

        std::vector<mahcu::u8> h_masks(static_cast<Sz>(SB * mahcu::kMaxActions), 0U);
        std::vector<std::int32_t> h_acts(static_cast<Sz>(SB), 0);
        std::vector<mahcu::LaneRolloutMeta> h_pre(static_cast<Sz>(SB));
        std::vector<mahcu::LaneRolloutMeta> h_post(static_cast<Sz>(SB));
        std::vector<std::uint8_t> h_v(static_cast<Sz>(SB), 0U);
        std::vector<std::uint8_t> h_k(static_cast<Sz>(SB), 0U);
        std::vector<std::uint8_t> h_t(static_cast<Sz>(SB), 0U);
        U32 h_cnt = 0U;

        for (int step = 0; step < 160 && h_cnt < 96U; ++step) {
            src_batch.extract_lane_rollout_meta_async(d_mpre, SB, nullptr);
            src_batch.download_legal_masks(h_masks.data());
            for (int g = 0; g < SB; ++g) {
                const mahcu::u8* mk = h_masks.data() + static_cast<Sz>(g * mahcu::kMaxActions);
                int chosen = mahcu::kActionDummy;
                if (mk[mahcu::kActionTsumo] != 0U) {
                    chosen = mahcu::kActionTsumo;
                } else if (mk[mahcu::kActionRon] != 0U) {
                    chosen = mahcu::kActionRon;
                } else if (mk[mahcu::kActionTsumogiri] != 0U) {
                    chosen = mahcu::kActionTsumogiri;
                } else if (mk[mahcu::kActionPass] != 0U) {
                    chosen = mahcu::kActionPass;
                } else {
                    for (int a = 0; a < mahcu::kMaxActions; ++a) {
                        if (mk[a] != 0U) {
                            chosen = a;
                            break;
                        }
                    }
                }
                h_acts[static_cast<Sz>(g)] = chosen;
            }
            ASSERT_EQ(
                cudaMemcpy(
                    d_acts,
                    h_acts.data(),
                    h_acts.size() * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            src_batch.step_cohort_async(d_acts, nullptr, false);
            src_batch.extract_lane_rollout_meta_async(d_mpost, SB, nullptr);
            ASSERT_EQ(
                cudaMemcpy(
                    h_pre.data(),
                    d_mpre,
                    h_pre.size() * sizeof(mahcu::LaneRolloutMeta),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(
                    h_post.data(),
                    d_mpost,
                    h_post.size() * sizeof(mahcu::LaneRolloutMeta),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int g = 0; g < SB; ++g) {
                const auto& mp = h_pre[static_cast<Sz>(g)];
                const auto& mn = h_post[static_cast<Sz>(g)];
                const bool valid = (mp.done == 0U);
                const bool term = valid && (mn.done != 0U);
                const bool kyoku = valid &&
                    (term || mn.round != mp.round || mn.honba != mp.honba ||
                     mn.live_wall > mp.live_wall);
                h_v[static_cast<Sz>(g)] = valid ? 1U : 0U;
                h_k[static_cast<Sz>(g)] = kyoku ? 1U : 0U;
                h_t[static_cast<Sz>(g)] = term ? 1U : 0U;
            }
            ASSERT_EQ(
                cudaMemcpy(d_valid, h_v.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(d_kd, h_k.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(d_td, h_t.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            mahcu::imag_deal_capture_step_async(
                src_batch,
                imag_batch,
                {d_valid, d_kd, d_td, d_kd_t, d_kd_g, d_dealer, d_kd_cnt, step, kCap},
                nullptr
            );
            src_batch.reset_done_lanes_async(
                static_cast<std::uint64_t>(720401ULL) + static_cast<std::uint64_t>(step + 1),
                nullptr
            );
            ASSERT_EQ(
                cudaMemcpy(&h_cnt, d_kd_cnt, sizeof(U32), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        const int n_kd = std::min<int>(static_cast<int>(h_cnt), kCap);
        ASSERT_GE(n_kd, 32);

        std::vector<mahcu::State> st_real(static_cast<Sz>(n_kd));
        std::vector<mahcu::State> st_imag(static_cast<Sz>(n_kd));
        mahcu::imag_deal_download_states(imag_batch, ecfg, st_real.data(), n_kd, nullptr);
        mahcu::imag_deal_reshuffle_async(
            imag_batch,
            {n_kd,
             987654321ULL,
             1ULL,
             1U,
             ecfg.rules.enable_ura_dora,
             ecfg.rules.enable_special_abortive_draw},
            nullptr
        );
        mahcu::imag_deal_download_states(imag_batch, ecfg, st_imag.data(), n_kd, nullptr);

        int decks_changed = 0;
        for (int k = 0; k < n_kd; ++k) {
            const mahcu::State& sr = st_real[static_cast<Sz>(k)];
            const mahcu::State& si = st_imag[static_cast<Sz>(k)];
            // Bit-identical pre-deal match metadata preservation!
            EXPECT_EQ(si.current_player, sr.current_player);
            EXPECT_EQ(si.round.dealer, sr.round.dealer);
            EXPECT_EQ(si.round.round, sr.round.round);
            EXPECT_EQ(si.round.round_limit, sr.round.round_limit);
            EXPECT_EQ(si.round.honba, sr.round.honba);
            EXPECT_EQ(si.round.kyotaku, sr.round.kyotaku);
            EXPECT_EQ(si.round.dummy_count, sr.round.dummy_count);
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                EXPECT_EQ(si.round.score[p], sr.round.score[p]);
                EXPECT_EQ(si.round.order_points[p], sr.round.order_points[p]);
                EXPECT_EQ(si.round.init_wind[p], sr.round.init_wind[p]);
                EXPECT_EQ(si.round.seat_wind[p], sr.round.seat_wind[p]);
            }
            // Exact MahCu opening-deal invariants!
            EXPECT_FALSE(si.terminated);
            EXPECT_EQ(si.round.round_step, 0);
            EXPECT_EQ(si.round.next_deck_ix, mahcu::kFirstDrawIndex - 1);
            EXPECT_EQ(si.round.last_deck_ix, mahcu::kDeadWallTiles);
            EXPECT_EQ(si.round.n_kan_doras, 0);
            EXPECT_EQ(si.round.target, -1);
            EXPECT_EQ(si.round.last_player, -1);
            EXPECT_EQ(si.round.dora_indicators[0], si.round.deck[mahcu::kFirstDoraIndicatorIndex]);
            EXPECT_EQ(
                si.round.ura_dora_indicators[0],
                si.round.deck[mahcu::kFirstDoraIndicatorIndex - 1]
            );
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                EXPECT_EQ(si.round.dora_indicators[d], -1);
                EXPECT_EQ(si.round.ura_dora_indicators[d], -1);
            }
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                EXPECT_EQ(si.players.discard_counts[p], 0);
                EXPECT_EQ(si.players.meld_counts[p], 0);
                int tiles = 0;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    tiles += static_cast<int>(si.players.hand[p][f]);
                }
                EXPECT_EQ(tiles, (p == si.round.dealer) ? 14 : 13);
            }
            int type_cnt[mahcu::kTileTypes]{};
            int red_cnt[3]{};
            bool deck_diff = false;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                const int face = static_cast<int>(si.round.deck[i]);
                ASSERT_GE(face, 0);
                ASSERT_LT(face, mahcu::kTileTypesWithRed);
                if (face >= mahcu::kTileTypes) {
                    ++red_cnt[face - mahcu::kTileTypes];
                }
                ++type_cnt[mahcu::to_tile_type(face)];
                if (si.round.deck[i] != sr.round.deck[i]) {
                    deck_diff = true;
                }
            }
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                EXPECT_EQ(type_cnt[f], 4);
            }
            EXPECT_EQ(red_cnt[0], 1);
            EXPECT_EQ(red_cnt[1], 1);
            EXPECT_EQ(red_cnt[2], 1);
            if (deck_diff) {
                ++decks_changed;
            }
        }
        EXPECT_EQ(decks_changed, n_kd);

        (void)cudaFree(d_acts);
        (void)cudaFree(d_valid);
        (void)cudaFree(d_kd);
        (void)cudaFree(d_td);
        (void)cudaFree(d_dealer);
        (void)cudaFree(d_kd_t);
        (void)cudaFree(d_kd_g);
        (void)cudaFree(d_kd_cnt);
        (void)cudaFree(d_mpre);
        (void)cudaFree(d_mpost);
    }

    // Part B: Exact Zero-Bias Proof on Random Untrained PrivQ ValueHead (|mean(deal_cv)| < 3.5 SE
    // across N=512 independent opening deals -> 2,048 seat-deals, even with random weights!).
    {
        constexpr int NZ = 512;
        constexpr int kImagM = 4;
        mahcu::CudaBatch z_batch(tbl.view, ecfg, NZ, 720501ULL, false);
        z_batch.reset_with_epoch_async(720501ULL, nullptr);

        V72ModelConfig qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams privq;
        privq.allocate_and_init(qcfg, 720509ULL, false);
        V72ModelWorkspace ws_q;
        ws_q.allocate(qcfg, NZ, 64, true, false);

        std::uint16_t *d_tok71 = nullptr, *d_tok_pub = nullptr, *d_tok_priv = nullptr;
        std::int8_t* d_desc = nullptr;
        float *d_vr = nullptr, *d_vs = nullptr, *d_cv4 = nullptr;
        int *d_zt = nullptr, *d_zg = nullptr;
        std::uint8_t* d_zd = nullptr;
        mahcu::LaneRolloutMeta* d_zm = nullptr;
        ASSERT_EQ(
            cudaMalloc(&d_tok71, static_cast<Sz>(NZ) * 39U * 64U * sizeof(std::uint16_t)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_desc, static_cast<Sz>(NZ) * 125U * 16U), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(
                &d_tok_pub,
                static_cast<Sz>(NZ) * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) *
                    sizeof(std::uint16_t)
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(
                &d_tok_priv,
                static_cast<Sz>(NZ) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) *
                    sizeof(std::uint16_t)
            ),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_vr, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vs, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_cv4, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zt, static_cast<Sz>(NZ) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zg, static_cast<Sz>(NZ) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zd, static_cast<Sz>(NZ)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_zm, static_cast<Sz>(NZ) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_vs, 0, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_cv4, 0, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);

        std::vector<int> h_zt(static_cast<Sz>(NZ), 0);
        std::vector<int> h_zg(static_cast<Sz>(NZ), 0);
        for (int i = 0; i < NZ; ++i) {
            h_zg[static_cast<Sz>(i)] = i;
        }
        ASSERT_EQ(
            cudaMemcpy(
                d_zt,
                h_zt.data(),
                static_cast<Sz>(NZ) * sizeof(int),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_zg,
                h_zg.data(),
                static_cast<Sz>(NZ) * sizeof(int),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        z_batch.extract_lane_rollout_meta_async(d_zm, NZ, nullptr);
        launch_v72_extract_cur_player(d_zm, d_zd, NZ, nullptr);

        mahcu::PacketV72DenseViews zpv{};
        zpv.tok_v71_bf16 = d_tok71;
        zpv.desc_i8 = d_desc;
        zpv.tok_v72_pub_bf16 = d_tok_pub;
        zpv.tok_v72_priv_bf16 = d_tok_priv;
        const V72PayoffVec pvec = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);

        auto eval_z = [&](bool is_real) {
            z_batch.encode_packet_v72_dense_async(zpv, nullptr);
            V72ForwardInput fin{};
            fin.batch = NZ;
            fin.total_cands = 0;
            fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok_priv);
            fin.skip_value_head = false;
            fin.skip_belief_heads = true;
            fin.q_payoff = pvec;
            V72ForwardOutput fout{};
            v72_model_forward(privq, ws_q, fin, fout, false, nullptr);
            launch_v72_imag_deal_accum_val(
                {fout.rank4_logits,
                 d_zd,
                 d_zg,
                 nullptr,
                 d_vr,
                 d_vs,
                 0,
                 NZ,
                 8.5F,
                 V72UtilityMode::TenhouUma,
                 is_real},
                nullptr
            );
        };
        eval_z(true);
        for (int m = 1; m <= kImagM; ++m) {
            mahcu::imag_deal_reshuffle_async(
                z_batch,
                {NZ,
                 720599ULL,
                 7ULL,
                 static_cast<U32>(m),
                 ecfg.rules.enable_ura_dora,
                 ecfg.rules.enable_special_abortive_draw},
                nullptr
            );
            eval_z(false);
        }
        launch_v72_imag_deal_scatter_cv({d_zt, d_zg, d_vr, d_vs, d_cv4, NZ, NZ, kImagM}, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_zcv(static_cast<Sz>(NZ * 4), 0.0F);
        ASSERT_EQ(
            cudaMemcpy(h_zcv.data(), d_cv4, h_zcv.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double sum_cv = 0.0;
        double sq_cv = 0.0;
        for (float v : h_zcv) {
            ASSERT_TRUE(std::isfinite(v));
            sum_cv += static_cast<double>(v);
            sq_cv += static_cast<double>(v) * static_cast<double>(v);
        }
        const double n_tot = static_cast<double>(h_zcv.size());
        const double mean_cv = sum_cv / n_tot;
        const double var_cv = std::max(0.0, sq_cv / n_tot - mean_cv * mean_cv);
        const double se_cv = std::sqrt(var_cv / n_tot);
        EXPECT_GT(std::sqrt(var_cv), 1.0e-5);
        EXPECT_LT(std::fabs(mean_cv), 3.5 * se_cv + 1.0e-5);

        (void)cudaFree(d_tok71);
        (void)cudaFree(d_desc);
        (void)cudaFree(d_tok_pub);
        (void)cudaFree(d_tok_priv);
        (void)cudaFree(d_vr);
        (void)cudaFree(d_vs);
        (void)cudaFree(d_cv4);
        (void)cudaFree(d_zt);
        (void)cudaFree(d_zg);
        (void)cudaFree(d_zd);
        (void)cudaFree(d_zm);
    }

    // Part C: Combined VR-2 (aivat_in_rl + imag_deal_m=4) Grad-SNR bench smoke!
    // Use horizon=48 (2 warmup + 2 eval waves => 192 total ticks/game across 16 games) so
    // multiple real inter-kyoku transitions reliably occur on every GPU architecture and exercise
    // run_imag_deal_cv_pass end-to-end.
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 16;
    cfg.horizon = 48;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.alpha_q_end = 1.0F;
    cfg.aivat_in_rl = true;
    cfg.imag_deal_m = 4;
    cfg.bench_grad_snr = 2;
    cfg.seed = 72995ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_EQ(s.total_decisions, 2ULL * 16ULL * 48ULL);
    EXPECT_TRUE(std::isfinite(s.bench_snr_rho));
    EXPECT_TRUE(std::isfinite(s.bench_snr_b));
    EXPECT_TRUE(std::isfinite(s.last_aivat_w_l2));
    EXPECT_GT(s.last_imag_deal_n, 0);
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}
