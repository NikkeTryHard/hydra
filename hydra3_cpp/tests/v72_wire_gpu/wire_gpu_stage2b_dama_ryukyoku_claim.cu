
#include "wire_gpu_test_support.hpp"

TEST(V72WireGpu, Stage2BPlusDamaRyukyokuAndClaimLookaheadBitExact) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    DevBuf<mahcu::u32> d_shanten(ts.shanten.size());
    DevBuf<mahcu::u32> d_hand(ts.hand.size());
    DevBuf<mahcu::u8> d_suit_flags(ts.suit_flags.size());
    DevBuf<mahcu::u32> d_yaku(ts.yaku.size());
    d_shanten.copy_from(ts.shanten);
    d_hand.copy_from(ts.hand);
    d_suit_flags.copy_from(ts.suit_flags);
    d_yaku.copy_from(ts.yaku);
    mahcu::Tables dev_tables = ts.view;
    dev_tables.shanten = d_shanten.ptr;
    dev_tables.hand_bits = d_hand.ptr;
    dev_tables.suit_flags = d_suit_flags.ptr;
    dev_tables.yaku = d_yaku.ptr;

    auto set_hand = [](mahcu::State& s, int p, const std::vector<int>& tiles37) {
        std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
        std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
        for (int t : tiles37) {
            ++s.players.hand_with_red[p][t];
            ++s.players.hand[p][mahcu::to_tile_type(t)];
        }
    };

    constexpr int kGames = 8;
    std::vector<mahcu::State> h_states(kGames);
    for (int g = 0; g < kGames; ++g) {
        mahcu::reset_state(h_states[static_cast<std::size_t>(g)]);
        h_states[static_cast<std::size_t>(g)].round.dora_indicators[0] = 27;
    }

    // Game 0: Concealed no-yaku tenpai discard -> Riichi > Dama gain + stick risk 2/3 + hit_{1,3}.
    {
        auto& s = h_states[0];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.next_deck_ix = 40;
        s.round.last_deck_ix = 14;
        s.round.score[0] = 275;
        s.round.score[1] = 270;
        s.round.score[2] = 270;
        s.round.score[3] = 310;
        set_hand(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        s.legal_action_mask[30] = 1;
        s.legal_action_mask[mahcu::kActionTsumogiri] = 1;
        s.players.legal_action_mask[0][30] = 1;
        s.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    }
    // Game 1: South-4 4th place -> dama_win_still_4th_ends == 1.0, noten_ends_4th == 1.0, dealer renchan.
    {
        auto& s = h_states[1];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.score[0] = 100;
        s.round.score[1] = 235;
        s.round.score[2] = 260;
        s.round.score[3] = 360;
        set_hand(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        s.legal_action_mask[30] = 1;
        s.players.legal_action_mask[0][30] = 1;
    }
    // Game 2: Pon Haku -> tenpai + Yakuhai 1.0 + safe-1st noten_locks_1st_ends == 1.0.
    {
        auto& s = h_states[2];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.last_player = 1;
        s.round.target = 31;
        s.round.score[0] = 360;
        s.round.score[1] = 310;
        s.round.score[2] = 200;
        s.round.score[3] = 130;
        set_hand(s, 0, {1, 2, 3, 13, 14, 18, 19, 20, 24, 24, 31, 31, 8});
        s.players.river[1][0] = mahcu::river_pack_discard(31, false, false);
        s.players.discard_counts[1] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 3: Chi-L with suji-kuikae forbidding 5m(4) + pure Tanyao 1-shanten (0.6F).
    {
        auto& s = h_states[3];
        s.current_player = 0;
        s.round.dealer = 0;
        s.round.last_player = 3;
        s.round.target = 1;
        set_hand(s, 0, {2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24});
        s.players.river[3][0] = mahcu::river_pack_discard(1, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionChiL] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 4: Simultaneous Pon + ChiRRed (red 0m=34 in hand) -> tests SWAR red-5 hand unpack parity!
    {
        auto& s = h_states[4];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.last_player = 3;
        s.round.target = 5;  // 6m
        set_hand(s, 0, {3, 34, 5, 5, 10, 11, 12, 19, 20, 21, 24, 24, 16});
        s.players.river[3][0] = mahcu::river_pack_discard(5, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionChiRRed] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiRRed] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 5: Simultaneous need_win + need_dama (13-tile own_wait_mask) + need_claim (SMEM safety).
    {
        auto& s = h_states[5];
        s.current_player = 0;
        s.round.dealer = 0;
        s.round.last_player = 1;
        s.round.target = 15;  // 7p
        set_hand(s, 0, {1, 2, 3, 12, 13, 14, 19, 20, 23, 24, 25, 15, 15});
        s.players.river[1][0] = mahcu::river_pack_discard(15, false, false);
        s.players.discard_counts[1] = 1;
        s.players.fan[0][0] = 2;
        s.players.fu[0][0] = 30;
        s.legal_action_mask[mahcu::kActionRon] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionRon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 6: Open-hand tenpai discard -> dama active, riichi_minus_dama == 0, stick_risk == 0.
    {
        auto& s = h_states[6];
        s.current_player = 0;
        s.round.dealer = 0;
        s.players.is_hand_concealed[0] = 0;
        s.players.meld_counts[0] = 1;
        s.players.melds[0][0] = mahcu::meld_make(mahcu::kActionPon, 31, 1);
        set_hand(s, 0, {1, 2, 3, 12, 13, 14, 19, 20, 15, 15, 8});
        s.legal_action_mask[8] = 1;
        s.players.legal_action_mask[0][8] = 1;
    }
    // Game 7: Terminated state -> ALL cols 112..127 must remain strictly 0.
    {
        h_states[7] = h_states[2];
        h_states[7].terminated = true;
    }

    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};

    std::vector<mahcu::u16> h_tok71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> h_tok71_pub(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_tok72_pub(
        static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72
    );
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        mahcu::encode_actor_tokens_v71(
            ts.view,
            h_states[gu],
            rules,
            false,
            h_tok71.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v71(
            ts.view,
            h_states[gu],
            rules,
            true,
            h_tok71_pub.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            h_states[gu],
            rules,
            meta,
            false,
            ref_tok72.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            h_states[gu],
            rules,
            meta,
            true,
            ref_tok72_pub.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
    }

    // 1. GPU State path bit-exact parity (both actor view and public_view == true).
    DevBuf<mahcu::State> d_states(kGames);
    DevBuf<mahcu::u16> d_tok71(h_tok71.size());
    DevBuf<mahcu::u16> d_tok72(ref_tok72.size());
    DevBuf<mahcu::u32> d_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV72);
    DevBuf<mahcu::i32> d_ev_len(kGames);
    d_states.copy_from(h_states);
    d_tok71.copy_from(h_tok71);

    mahcu::cuda_detail::PacketV72Config cfg{kGames, rules, meta};
    cfg.tables = dev_tables;
    mahcu::cuda_detail::PacketV72PublicViews pviews{
        d_tok71.ptr,
        d_tok72.ptr,
        d_ev.ptr,
        d_ev_len.ptr
    };
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gpu_state_tok72 = d_tok72.copy_to();
    int state_err = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (gpu_state_tok72[i] != ref_tok72[i]) {
            if (state_err < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "Stage2B+ State mismatch g=" << g
                              << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << gpu_state_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++state_err;
        }
    }
    EXPECT_EQ(state_err, 0);

    // Public view zero check on GPU State path.
    d_tok71.copy_from(h_tok71_pub);
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gpu_pub_tok72 = d_tok72.copy_to();
    EXPECT_EQ(gpu_pub_tok72, ref_tok72_pub);
    for (int g = 0; g < kGames; ++g) {
        const auto base = static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72;
        for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
            for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
                EXPECT_EQ(
                    gpu_pub_tok72[base + static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)],
                    0U
                ) << "pub_view non-zero g="
                  << g << " r=" << r << " c=" << c;
            }
        }
    }

    // 2. GPU FastBatch path bit-exact parity across all 8 Stage 2B+ states!
    mahcu::CudaBatch batch(ts.view, ecfg, kGames, 72888ULL, false);
    batch.upload_states_async(h_states.data(), kGames, nullptr);
    DevBuf<mahcu::u16> df_t71(h_tok71.size());
    DevBuf<mahcu::u16> df_t72(ref_tok72.size());
    DevBuf<mahcu::i8> df_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
    mahcu::PacketV72DenseViews dv{};
    dv.tok_v71_bf16 = df_t71.ptr;
    dv.desc_i8 = df_desc.ptr;
    dv.tok_v72_pub_bf16 = df_t72.ptr;
    batch.encode_packet_v72_dense_async(dv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gpu_fast_tok72 = df_t72.copy_to();
    int fast_err = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (gpu_fast_tok72[i] != ref_tok72[i]) {
            if (fast_err < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "Stage2B+ FastBatch mismatch g=" << g
                              << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << gpu_fast_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++fast_err;
        }
    }
    EXPECT_EQ(fast_err, 0);

    // 3. Semantic spot-checks directly on GPU FastBatch output!
    auto g_at = [&](int g, int r, int c) -> float {
        return mahcu::v72_detail::bf16_bits_to_float(
            gpu_fast_tok72
                [static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72 +
                 static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)]
        );
    };
    EXPECT_NEAR(g_at(0, 30, 117), 1.0F / 6.0F, 1.0e-2F);
    EXPECT_NEAR(g_at(0, 30, 120), 2.0F / 3.0F, 1.0e-2F);
    EXPECT_GT(g_at(0, 30, 122), g_at(0, 30, 121));
    EXPECT_FLOAT_EQ(g_at(1, 30, 119), 1.0F);
    EXPECT_FLOAT_EQ(g_at(1, 38, 124), 1.0F);
    EXPECT_FLOAT_EQ(g_at(1, 37, 114), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 116), 0.5F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 117), 0.25F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 118), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 8, 123), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 38, 125), 1.0F);
    EXPECT_NEAR(g_at(3, 34, 121), 0.6F, 1.0e-2F);
    EXPECT_FLOAT_EQ(g_at(3, 4, 124), 0.0F);
    EXPECT_FLOAT_EQ(g_at(6, 8, 117), 0.0F);
    EXPECT_FLOAT_EQ(g_at(6, 8, 120), 0.0F);
    for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
        for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
            EXPECT_FLOAT_EQ(g_at(7, r, c), 0.0F) << "terminated non-zero r=" << r << " c=" << c;
        }
    }
}
