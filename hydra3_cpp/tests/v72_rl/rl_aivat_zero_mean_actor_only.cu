
#include "rl_test_support.hpp"

TEST(V72Rl, AivatInRlZeroMeanAndActorOnlyTargets) {
    using namespace hydra3::v72;
    using Sz = std::size_t;

    // Part A: Actor-only GAE isolation (PrivQ targets bit-identical) + lagged ridge recovery.
    constexpr int T = 16;
    constexpr int B = 64;
    constexpr Sz tb = static_cast<Sz>(T) * static_cast<Sz>(B);
    std::mt19937 rng(72038U);
    std::normal_distribution<float> nd(0.0F, 1.0F);

    std::vector<std::uint8_t> h_act(tb, 0U);
    std::vector<std::uint8_t> h_valid(tb, 1U);
    std::vector<std::uint8_t> h_term(tb, 0U);
    std::vector<std::uint8_t> h_kyoku(tb, 0U);
    std::vector<std::uint8_t> h_trk4(tb * 4U, 0U);
    std::vector<float> h_rew4(tb * 4U, 0.0F);
    std::vector<float> h_ds4(tb * 4U, 0.0F);
    std::vector<float> h_vexp(tb, 0.0F);
    std::vector<float> h_qch(tb, 0.0F);
    std::vector<float> h_boot_rk4(static_cast<Sz>(B) * 16U, 0.25F);
    std::vector<float> h_dch(tb * 4U * static_cast<Sz>(kV72AivatChannels), 0.0F);
    std::vector<float> h_cv4(tb * 4U, 0.0F);

    constexpr float w_true = 0.5F;
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const Sz idx = static_cast<Sz>(t) * static_cast<Sz>(B) + static_cast<Sz>(g);
            h_act[idx] = static_cast<std::uint8_t>((t + g) & 3);
            h_term[idx] = (t == 7 && (g & 1) == 0) ? 1U : 0U;
            h_kyoku[idx] = (t == 7 || t == 15) ? 1U : 0U;
            h_vexp[idx] = 0.1F * nd(rng);
            h_qch[idx] = h_vexp[idx] + 0.05F * nd(rng);
            for (int p = 0; p < 4; ++p) {
                h_trk4[idx * 4U + static_cast<Sz>(p)] = static_cast<std::uint8_t>((p + g) & 3);
                h_ds4[idx * 4U + static_cast<Sz>(p)] = 100.0F * nd(rng);
                const float x7 = nd(rng);
                const float x18 = nd(rng);
                const float x19 = nd(rng);
                const Sz base =
                    (idx * 4U + static_cast<Sz>(p)) * static_cast<Sz>(kV72AivatChannels);
                h_dch[base + 7U] = x7;
                h_dch[base + 18U] = x18;
                h_dch[base + 19U] = x19;
                // Reward contains luck = -w_true * (x7 + x18 + x19) + tiny independent noise
                // so adding cv = +w_true * (x7 + x18 + x19) cancels chance variance cleanly!
                h_rew4[idx * 4U + static_cast<Sz>(p)] =
                    -w_true * (x7 + x18 + x19) + 0.05F * nd(rng);
                h_cv4[idx * 4U + static_cast<Sz>(p)] = w_true * (x7 + x18 + x19);
            }
        }
    }

    auto dev_alloc_copy = [](const auto& hv) {
        using Elem = typename std::decay_t<decltype(hv)>::value_type;
        Elem* p = nullptr;
        EXPECT_EQ(cudaMalloc(&p, hv.size() * sizeof(Elem)), cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(p, hv.data(), hv.size() * sizeof(Elem), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        return p;
    };
    auto* d_act = dev_alloc_copy(h_act);
    auto* d_valid = dev_alloc_copy(h_valid);
    auto* d_term = dev_alloc_copy(h_term);
    auto* d_kyoku = dev_alloc_copy(h_kyoku);
    auto* d_trk4 = dev_alloc_copy(h_trk4);
    auto* d_rew4 = dev_alloc_copy(h_rew4);
    auto* d_ds4 = dev_alloc_copy(h_ds4);
    auto* d_vexp = dev_alloc_copy(h_vexp);
    auto* d_qch = dev_alloc_copy(h_qch);
    auto* d_boot_rk4 = dev_alloc_copy(h_boot_rk4);
    auto* d_dch = dev_alloc_copy(h_dch);
    auto* d_cv4 = dev_alloc_copy(h_cv4);

    float *d_adv_base = nullptr, *d_ret_base = nullptr, *d_rk4_base = nullptr;
    float *d_hlg_base = nullptr, *d_hlgm_base = nullptr;
    float *d_adv_cv = nullptr, *d_ret_cv = nullptr, *d_rk4_cv = nullptr;
    float *d_hlg_cv = nullptr, *d_hlgm_cv = nullptr;
    float* d_w_cur = nullptr;
    double* d_gram = nullptr;
    ASSERT_EQ(cudaMalloc(&d_adv_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_base, tb * 16U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_cv, tb * 16U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_w_cur, static_cast<Sz>(kV72AivatChannels) * sizeof(float)),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_gram, static_cast<Sz>(kV72AivatGramDoubles) * sizeof(double)),
        cudaSuccess
    );
    float h_w_cur[kV72AivatChannels]{};
    h_w_cur[7] = w_true;
    h_w_cur[18] = w_true;
    h_w_cur[19] = w_true;
    ASSERT_EQ(cudaMemcpy(d_w_cur, h_w_cur, sizeof(h_w_cur), cudaMemcpyHostToDevice), cudaSuccess);

    const RlSeatGaeV72Config gcfg{T, B, 1.0F, 0.95F, 8.5F, V72UtilityMode::TenhouUma, true, false};
    launch_v72_gae_4seat_semimdp(
        gcfg,
        {d_act,      d_valid, d_rew4,     d_ds4,      d_term,     d_kyoku,    d_trk4,      d_vexp,
         d_boot_rk4, nullptr, d_adv_base, d_ret_base, d_rk4_base, d_hlg_base, d_hlgm_base, d_qch,
         nullptr,    nullptr, nullptr,    nullptr,    nullptr,    nullptr},
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        gcfg,
        {d_act,      d_valid, d_rew4,   d_ds4,    d_term,   d_kyoku,  d_trk4,    d_vexp,
         d_boot_rk4, nullptr, d_adv_cv, d_ret_cv, d_rk4_cv, d_hlg_cv, d_hlgm_cv, d_qch,
         nullptr,    nullptr, nullptr,  nullptr,  d_cv4,    nullptr},
        nullptr
    );
    ASSERT_EQ(
        cudaMemset(d_gram, 0, static_cast<Sz>(kV72AivatGramDoubles) * sizeof(double)),
        cudaSuccess
    );
    launch_v72_aivat_rl_accum_gram(
        {d_act, d_valid, d_term, nullptr, d_dch, d_adv_cv, d_w_cur, d_gram, T, B, 1.0F, 0.95F},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> adv_b(tb), ret_b(tb), rk4_b(tb * 16U), hlg_b(tb), hlgm_b(tb);
    std::vector<float> adv_c(tb), ret_c(tb), rk4_c(tb * 16U), hlg_c(tb), hlgm_c(tb);
    double h_gram[kV72AivatGramDoubles]{};
    ASSERT_EQ(
        cudaMemcpy(adv_b.data(), d_adv_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(ret_b.data(), d_ret_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk4_b.data(), d_rk4_base, tb * 16U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlg_b.data(), d_hlg_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlgm_b.data(), d_hlgm_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(adv_c.data(), d_adv_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(ret_c.data(), d_ret_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk4_c.data(), d_rk4_cv, tb * 16U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlg_c.data(), d_hlg_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlgm_c.data(), d_hlgm_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_gram, d_gram, sizeof(h_gram), cudaMemcpyDeviceToHost), cudaSuccess);

    // Verify PrivQ targets are 100% BIT-IDENTICAL while actor advantage variance shrinks sharply!
    double var_b = 0.0;
    double var_c = 0.0;
    for (Sz i = 0; i < tb; ++i) {
        EXPECT_EQ(ret_c[i], ret_b[i]);
        EXPECT_EQ(hlg_c[i], hlg_b[i]);
        EXPECT_EQ(hlgm_c[i], hlgm_b[i]);
        var_b += static_cast<double>(adv_b[i]) * static_cast<double>(adv_b[i]);
        var_c += static_cast<double>(adv_c[i]) * static_cast<double>(adv_c[i]);
    }
    for (Sz i = 0; i < tb * 16U; ++i) {
        EXPECT_EQ(rk4_c[i], rk4_b[i]);
    }
    EXPECT_LT(var_c, 0.25 * var_b);

    float w_fit[kV72AivatChannels]{};
    const float w_l2 = v72_solve_aivat_ridge_20(h_gram, w_fit, 1.0F);
    EXPECT_GT(w_l2, 0.5F);
    EXPECT_NEAR(w_fit[7], w_true, 0.06F);
    EXPECT_NEAR(w_fit[18], w_true, 0.06F);
    EXPECT_NEAR(w_fit[19], w_true, 0.06F);
    EXPECT_FLOAT_EQ(w_fit[0], 0.0F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_valid);
    (void)cudaFree(d_term);
    (void)cudaFree(d_kyoku);
    (void)cudaFree(d_trk4);
    (void)cudaFree(d_rew4);
    (void)cudaFree(d_ds4);
    (void)cudaFree(d_vexp);
    (void)cudaFree(d_qch);
    (void)cudaFree(d_boot_rk4);
    (void)cudaFree(d_dch);
    (void)cudaFree(d_cv4);
    (void)cudaFree(d_adv_base);
    (void)cudaFree(d_ret_base);
    (void)cudaFree(d_rk4_base);
    (void)cudaFree(d_hlg_base);
    (void)cudaFree(d_hlgm_base);
    (void)cudaFree(d_adv_cv);
    (void)cudaFree(d_ret_cv);
    (void)cudaFree(d_rk4_cv);
    (void)cudaFree(d_hlg_cv);
    (void)cudaFree(d_hlgm_cv);
    (void)cudaFree(d_w_cur);
    (void)cudaFree(d_gram);

    // Part B: Live 4-seat MahCu Tier-0++ AIVAT reset-sync & zero-mean check across simulated turns.
    {
        mahcu::TableSet tbl{};
        std::string err;
        ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        constexpr int MB = 256;
        constexpr int kSteps = 96;
        mahcu::CudaBatch batch(tbl.view, ecfg, MB, 720381ULL, false);
        batch.reset_with_epoch_async(720381ULL, nullptr);

        mahcu::AivatLaneState* d_av = nullptr;
        float* d_step_ch = nullptr;
        std::int32_t* d_actions = nullptr;
        ASSERT_EQ(
            cudaMalloc(&d_av, static_cast<Sz>(4 * MB) * sizeof(mahcu::AivatLaneState)),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(&d_step_ch, static_cast<Sz>(4 * MB * kV72AivatChannels) * sizeof(float)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_actions, static_cast<Sz>(MB) * sizeof(std::int32_t)), cudaSuccess);

        // Sync immediately after reset: post-step observe BEFORE any action MUST emit exact 0.0!
        mahcu::aivat_rl_sync_reset_lanes_async(batch, d_av, nullptr, nullptr);
        for (int s = 0; s < 4; ++s) {
            batch.aivat_observe_post_step_async(d_av + static_cast<Sz>(s * MB), nullptr);
        }
        mahcu::aivat_rl_extract_step_delta_async(
            {d_av, nullptr, d_step_ch, nullptr, nullptr, MB},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> h_step_ch(static_cast<Sz>(4 * MB * kV72AivatChannels), 0.0F);
        ASSERT_EQ(
            cudaMemcpy(
                h_step_ch.data(),
                d_step_ch,
                h_step_ch.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (float v : h_step_ch) {
            EXPECT_FLOAT_EQ(v, 0.0F);
        }

        // Roll 96 ticks across 256 independent games with a deterministic varied legal policy
        // (exercising draws, discards, melds, kans, riichi, and real inter-kyoku deals). Evaluate
        // exact independent-game cluster standard errors (both all-4-seats combined and seat-0
        // individually), because opponent-draw channels replicate each draw across all 3
        // non-acting seats (+1.0 within-tick seat correlation, which naive IID SE underestimates
        // by sqrt(3) and collapses to sqrt(k_draws) when a rare shanten tier fires in only 1 game).
        std::vector<mahcu::u8> h_masks(static_cast<Sz>(MB * mahcu::kMaxActions), 0U);
        std::vector<std::int32_t> h_acts(static_cast<Sz>(MB), 0);
        std::vector<mahcu::u8> h_term_b(static_cast<Sz>(MB), 0U);
        std::uint8_t* d_term_b = nullptr;
        ASSERT_EQ(cudaMalloc(&d_term_b, static_cast<Sz>(MB)), cudaSuccess);
        std::vector<std::vector<double>> game_sum_all(
            static_cast<Sz>(kV72AivatChannels),
            std::vector<double>(static_cast<Sz>(MB), 0.0)
        );
        std::vector<std::vector<double>> game_sum_s0(
            static_cast<Sz>(kV72AivatChannels),
            std::vector<double>(static_cast<Sz>(MB), 0.0)
        );
        std::vector<double> ch_abs_sum(static_cast<Sz>(kV72AivatChannels), 0.0);
        std::mt19937_64 pol_rng(720381ULL ^ 0x5A5A5A5AULL);
        int deal_events = 0;
        for (int step = 0; step < kSteps; ++step) {
            batch.download_legal_masks(h_masks.data());
            for (int g = 0; g < MB; ++g) {
                const mahcu::u8* mk = h_masks.data() + static_cast<Sz>(g * mahcu::kMaxActions);
                int chosen = mahcu::kActionDummy;
                if (mk[mahcu::kActionTsumo] != 0U) {
                    chosen = mahcu::kActionTsumo;
                } else if (mk[mahcu::kActionRon] != 0U) {
                    chosen = mahcu::kActionRon;
                } else if (mk[mahcu::kActionRiichi] != 0U) {
                    chosen = mahcu::kActionRiichi;
                } else {
                    int legal[mahcu::kMaxActions];
                    int n_leg = 0;
                    for (int a = 0; a < mahcu::kMaxActions; ++a) {
                        if (mk[a] != 0U && a != mahcu::kActionKyuushu) {
                            legal[n_leg++] = a;
                        }
                    }
                    if (n_leg == 0) {
                        for (int a = 0; a < mahcu::kMaxActions; ++a) {
                            if (mk[a] != 0U) {
                                legal[n_leg++] = a;
                            }
                        }
                    }
                    chosen = (n_leg > 0)
                        ? legal[static_cast<int>(pol_rng() % static_cast<std::uint64_t>(n_leg))]
                        : mahcu::kActionDummy;
                }
                h_acts[static_cast<Sz>(g)] = chosen;
            }
            ASSERT_EQ(
                cudaMemcpy(
                    d_actions,
                    h_acts.data(),
                    h_acts.size() * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            for (int s = 0; s < 4; ++s) {
                auto* av_s = d_av + static_cast<Sz>(s * MB);
                batch.aivat_pre_action_ura_async(d_actions, av_s, nullptr);
            }
            batch.step_cohort_async(d_actions, nullptr, false);
            for (int s = 0; s < 4; ++s) {
                batch.aivat_observe_post_step_async(d_av + static_cast<Sz>(s * MB), nullptr);
            }
            mahcu::aivat_rl_extract_step_delta_async(
                {d_av, nullptr, d_step_ch, nullptr, nullptr, MB},
                nullptr
            );
            batch.download_terminated(h_term_b.data());
            ASSERT_EQ(
                cudaMemcpy(d_term_b, h_term_b.data(), static_cast<Sz>(MB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            batch.reset_done_lanes_async(
                static_cast<std::uint64_t>(720381ULL) + static_cast<std::uint64_t>(step + 1),
                nullptr
            );
            mahcu::aivat_rl_sync_reset_lanes_async(batch, d_av, d_term_b, nullptr);
            ASSERT_EQ(
                cudaMemcpy(
                    h_step_ch.data(),
                    d_step_ch,
                    h_step_ch.size() * sizeof(float),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int g = 0; g < MB; ++g) {
                bool any_deal = false;
                for (int s = 0; s < 4; ++s) {
                    const Sz base = static_cast<Sz>((g * 4 + s) * kV72AivatChannels);
                    if (h_step_ch[base + 18U] != 0.0F || h_step_ch[base + 19U] != 0.0F) {
                        any_deal = true;
                    }
                    for (int c = 0; c < kV72AivatChannels; ++c) {
                        const double v = static_cast<double>(h_step_ch[base + static_cast<Sz>(c)]);
                        ASSERT_TRUE(std::isfinite(v));
                        game_sum_all[static_cast<Sz>(c)][static_cast<Sz>(g)] += v;
                        if (s == 0) {
                            game_sum_s0[static_cast<Sz>(c)][static_cast<Sz>(g)] += v;
                        }
                        ch_abs_sum[static_cast<Sz>(c)] += std::fabs(v);
                    }
                }
                if (any_deal) {
                    ++deal_events;
                }
            }
        }
        EXPECT_GT(deal_events, 0);
        int active_channels = 0;
        double active_var_sum = 0.0;
        const double n_games_d = static_cast<double>(MB);
        auto check_cluster_zero_mean =
            [&](const std::vector<double>& g_vals, int c, const char* tag) {
                double sum = 0.0;
                for (double x : g_vals) {
                    sum += x;
                }
                const double mu = sum / n_games_d;
                double ss = 0.0;
                for (double x : g_vals) {
                    const double d = x - mu;
                    ss += d * d;
                }
                const double var = ss / static_cast<double>(MB - 1);
                if (var > 1.0e-12) {
                    const double se = std::sqrt(var / n_games_d);
                    EXPECT_LT(std::fabs(mu), 4.5 * se + 1.0e-5)
                        << "channel " << c << " (" << tag << ")";
                }
                return var;
            };
        for (int c = 0; c < kV72AivatChannels; ++c) {
            if (ch_abs_sum[static_cast<Sz>(c)] > 0.0) {
                ++active_channels;
            }
            active_var_sum += check_cluster_zero_mean(game_sum_all[static_cast<Sz>(c)], c, "all4");
            (void)check_cluster_zero_mean(game_sum_s0[static_cast<Sz>(c)], c, "seat0");
        }
        EXPECT_GE(active_channels, 8);
        EXPECT_GT(active_var_sum, 1.0e-3);

        (void)cudaFree(d_av);
        (void)cudaFree(d_step_ch);
        (void)cudaFree(d_actions);
        (void)cudaFree(d_term_b);
    }

    // Part C: End-to-end ppo-v72 smoke with aivat_in_rl=true.
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = test_util::tmp_path("v72_vr2_aivat_smoke");
    cfg.gens = 2;
    cfg.games = 8;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.aivat_in_rl = true;
    cfg.seed = 72991ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_TRUE(std::isfinite(s.last_aivat_w_l2));
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}
