#include "phase0_test_support.hpp"

TEST(V72Phase0, ConfigParamBudgetsAndWireContracts) {
    const auto actor = hydra3::v72::v72_actor_54m_config();
    const auto priv = hydra3::v72::v72_priv_qcritic_config();
    const auto fast = hydra3::v72::v72_fast_12m_config();
    const auto mvp14 = hydra3::v72::v72_actor_config_from_name("14m");
    const auto mvp_alias = hydra3::v72::v72_actor_config_from_name("mvp");
    const auto a18 = hydra3::v72::v72_actor_config_from_name("18m");
    const auto a21 = hydra3::v72::v72_actor_config_from_name("21m");
    const auto a27 = hydra3::v72::v72_actor_config_from_name("27m");
    const auto q14 = hydra3::v72::v72_privq_config_from_names("auto", "14m");
    const auto q21 = hydra3::v72::v72_privq_config_from_names("auto", "21m");
    const auto q54 = hydra3::v72::v72_privq_config_from_names("auto", "54m");
    const std::size_t p_actor = hydra3::v72::v72_estimate_param_count(actor);
    const std::size_t p_priv = hydra3::v72::v72_estimate_param_count(priv);
    const std::size_t p_fast = hydra3::v72::v72_estimate_param_count(fast);
    const std::size_t p_14 = hydra3::v72::v72_estimate_param_count(mvp14);
    const std::size_t p_18 = hydra3::v72::v72_estimate_param_count(a18);
    const std::size_t p_21 = hydra3::v72::v72_estimate_param_count(a21);
    const std::size_t p_27 = hydra3::v72::v72_estimate_param_count(a27);
    const std::size_t p_q14 = hydra3::v72::v72_estimate_param_count(q14);
    EXPECT_GT(p_actor, 50'000'000U);
    EXPECT_LT(p_actor, 60'000'000U);
    EXPECT_GT(p_priv, 46'000'000U);
    EXPECT_LT(p_priv, 56'000'000U);
    EXPECT_GT(p_fast, 10'000'000U);
    EXPECT_LT(p_fast, 25'000'000U);
    EXPECT_EQ(mvp14.width, 384);
    EXPECT_EQ(mvp14.depth, 6);
    EXPECT_TRUE(mvp14.enable_attn_res);
    EXPECT_EQ(mvp_alias.width, mvp14.width);
    EXPECT_EQ(mvp_alias.depth, mvp14.depth);
    EXPECT_GT(p_14, 13'000'000U);
    EXPECT_LT(p_14, 14'500'000U);
    EXPECT_GT(p_q14, 13'000'000U);
    EXPECT_LT(p_q14, 14'500'000U);
    EXPECT_GT(p_18, 16'800'000U);
    EXPECT_LT(p_18, 18'500'000U);
    EXPECT_GT(p_21, 20'000'000U);
    EXPECT_LT(p_21, 22'000'000U);
    EXPECT_GT(p_27, 25'800'000U);
    EXPECT_LT(p_27, 27'800'000U);
    EXPECT_EQ(q21.width, 384);
    EXPECT_TRUE(q21.is_priv_qcritic);
    EXPECT_EQ(q54.width, 640);
    EXPECT_EQ(sizeof(mahcu::PublicEventV72), 4U);
    EXPECT_EQ(mahcu::kWireVersionV72, 6);
}

TEST(V72Phase0, EstimateParamCountMatchesAllocatedSlices) {
    // Regression test for V72-11: v72_estimate_param_count must match exact unpadded slice sum
    // from build_layout() across actor, recurrent, fast, and distributional PrivQCritic presets.
    auto q14 = hydra3::v72::v72_privq_config_from_names("auto", "14m");
    auto q14_dist = q14;
    q14_dist.enable_dist_q_rank4 = true;
    const std::array<hydra3::v72::V72ModelConfig, 5> cfgs = {
        hydra3::v72::v72_actor_config_from_name("14m"),
        hydra3::v72::v72_actor_config_from_name("14m_rec"),
        hydra3::v72::v72_fast_12m_config(),
        q14,
        q14_dist,
    };
    for (std::size_t i = 0U; i < cfgs.size(); ++i) {
        hydra3::v72::V72ModelParams params;
        params.allocate_and_init(cfgs[i], 72110ULL + i, false);
        std::size_t actual_numel = 0U;
        for (const auto& s : params.slices) {
            actual_numel += s.numel;
        }
        EXPECT_EQ(hydra3::v72::v72_estimate_param_count(cfgs[i]), actual_numel) << "cfg_idx=" << i;
    }
}

TEST(V72Phase0, ExplicitGpuTargetRequiredAndVerified) {
    const auto exact = hydra3::v72::v72_detect_exact_gpu_target();
    EXPECT_NE(exact, hydra3::v72::V72GpuTarget::Unset);
    hydra3::v72::v72_reset_gpu_target_for_tests();
    EXPECT_THROW((void)hydra3::v72::v72_require_gpu_target(), std::runtime_error);
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target_by_name(""), std::invalid_argument);
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target_by_name("unknown_gpu"), std::invalid_argument);
    const auto wrong = (exact == hydra3::v72::V72GpuTarget::Gh200)
        ? hydra3::v72::V72GpuTarget::Rtx5070
        : hydra3::v72::V72GpuTarget::Gh200;
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target(wrong), std::runtime_error);
    EXPECT_NO_THROW(hydra3::v72::v72_select_gpu_target(exact));
    EXPECT_EQ(hydra3::v72::v72_require_gpu_target(), exact);
}

TEST(V72Phase0, WireV72LosslessExtendsV71AndRyuuiisouGuard) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    const mahcu::Tables& tables = ts.view;

    mahcu::State st{};
    const mahcu::RuleConfig rules{};
    mahcu::EngineConfig ecfg{};
    mahcu::PreparedRound prep{};
    mahcu::u8 deck_order[mahcu::kPhysicalTiles];
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
        deck_order[i] = static_cast<mahcu::u8>(i);
    }
    std::mt19937 deck_rng(20261210);
    std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, deck_rng);
    mahcu::prepare_round_assets(tables, rules, deck_order, prep);
    mahcu::reset_with_dealer(tables, st, 0, prep, ecfg);

    // Advance 10 deterministic legal turns so rivers & public events populate.
    for (int step_i = 0; step_i < 10 && !st.terminated && !st.round.terminated_round; ++step_i) {
        int chosen = -1;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                chosen = a;
                break;
            }
        }
        ASSERT_GE(chosen, 0);
        mahcu::step(tables, st, chosen, prep, ecfg);
    }

    std::vector<mahcu::u16> tok71(mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> tok72(mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> priv72(mahcu::kPrivTokenFloatsV72);
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;

    mahcu::encode_actor_tokens_v71(tables, st, rules, false, tok71.data(), nullptr);
    mahcu::encode_actor_tokens_v72(tables, st, rules, meta, false, tok72.data(), nullptr);
    mahcu::encode_priv_tokens_v72(tables, st, rules, meta, priv72.data());

    // Base cols 0..60 on all 39 rows must match v7.1 bit-for-bit (seat cols 61..63 are extended).
    for (std::size_t r = 0; r < static_cast<std::size_t>(mahcu::kTokenCountV72); ++r) {
        const std::size_t lim =
            (r >= 34U && r <= 37U) ? 61U : static_cast<std::size_t>(mahcu::kTokenWidthV71);
        for (std::size_t c = 0; c < lim; ++c) {
            EXPECT_EQ(
                tok72[r * static_cast<std::size_t>(mahcu::kTokenWidthV72) + c],
                tok71[r * static_cast<std::size_t>(mahcu::kTokenWidthV71) + c]
            ) << "row="
              << r << " col=" << c;
        }
        for (std::size_t c = 0; c < static_cast<std::size_t>(mahcu::kTokenWidthV72); ++c) {
            EXPECT_EQ(
                priv72[r * static_cast<std::size_t>(mahcu::kPrivTokenWidthV72) + c],
                tok72[r * static_cast<std::size_t>(mahcu::kTokenWidthV72) + c]
            );
        }
    }

    // Public events must never contain PASS_call (all kinds in 1..9).
    mahcu::PublicEventV72 evs[mahcu::kMaxEventsV72];
    const int nev = mahcu::encode_public_events_v72(st, evs);
    EXPECT_GT(nev, 0);
    for (int i = 0; i < nev; ++i) {
        EXPECT_GE(evs[i].kind, 1U);
        EXPECT_LE(evs[i].kind, 9U);
    }

    // Baisero & Amato order-invariance: reversing live wall order must yield bit-exact priv72!
    mahcu::State perm_st = st;
    if (perm_st.round.next_deck_ix > perm_st.round.last_deck_ix) {
        std::reverse(
            perm_st.round.deck + perm_st.round.last_deck_ix,
            perm_st.round.deck + perm_st.round.next_deck_ix + 1
        );
    }
    std::vector<mahcu::u16> priv72_perm(mahcu::kPrivTokenFloatsV72);
    mahcu::encode_priv_tokens_v72(tables, perm_st, rules, meta, priv72_perm.data());
    EXPECT_EQ(priv72, priv72_perm);

    // Public Ryuuiisou guard (B-2c): hidden opponent hand must NOT leak into S3 permission,
    // while 6 green tiles in the acting hero's own hand disables full S3 permutation.
    mahcu::State green_st = st;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int gf : {19, 20, 21, 23, 25, 32}) {
            green_st.players.hand[p][gf] = 0;
        }
    }
    EXPECT_TRUE(mahcu::v72_s3_full_perm_allowed(green_st));
    const int actor_p = static_cast<int>(green_st.current_player) & 3;
    const int hidden_opp = (actor_p + 1) & 3;
    green_st.players.hand[hidden_opp][19] = 3;
    green_st.players.hand[hidden_opp][20] = 3;
    EXPECT_TRUE(mahcu::v72_s3_full_perm_allowed(green_st));
    green_st.players.hand[actor_p][19] = 3;
    green_st.players.hand[actor_p][20] = 3;
    EXPECT_FALSE(mahcu::v72_s3_full_perm_allowed(green_st));
}
