
#include "phase0_test_support.hpp"

TEST(V72Phase0, P0WireHasAka5MeldAndGpuKokushiPrivQParity) {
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

    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.next_deck_ix = 50;
    st.round.last_deck_ix = 14;
    st.round.dora_indicators[0] = 31;
    st.round.deck[mahcu::kFirstDoraIndicatorIndex] = 31;
    for (int i = 0; i <= 50; ++i) {
        if (i != mahcu::kFirstDoraIndicatorIndex) {
            st.round.deck[i] = static_cast<mahcu::i8>(i % 34);
        }
    }
    for (int p = 0; p < 4; ++p) {
        st.round.score[p] = 250;
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.is_hand_concealed[p] = (p != 3);
    }

    // Hero (seat 0): holds 1m (face 0) and 9m (face 8) so hero_deal_in reflects Kokushi waits.
    for (int f : {0, 8, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24, 25}) {
        st.players.hand[0][f] += 1;
        st.players.hand_with_red[0][f] += 1;
    }
    // Seat 1 (rel 0): 13-wait Kokushi Musou (all 13 orphans, closed hand).
    for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
        st.players.hand[1][f] += 1;
        st.players.hand_with_red[1][f] += 1;
        st.players.can_win[1][f] = true;
    }
    // Seat 2 (rel 1): 1-wait Kokushi Musou (pair of 1m, missing 9m = face 8, closed hand).
    for (int f : {0, 0, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
        st.players.hand[2][f] += 1;
        st.players.hand_with_red[2][f] += 1;
    }
    st.players.can_win[2][8] = true;
    // Seat 3 (rel 2): 4 melds testing has_aka5 where the called target tile is BLACK:
    //   m0: PonRed on black 5m (4) -> has_aka5 = 1
    //   m1: ChiLRed on black 3m (2) -> has_aka5 = 1
    //   m2: OpenKan on black 5p (13) -> has_aka5 = 1
    //   m3: plain Pon on black 5s (22) -> has_aka5 = 0
    st.players.melds[3][0] = mahcu::meld_make(mahcu::kActionPonRed, 4, 1);
    st.players.melds[3][1] = mahcu::meld_make(mahcu::kActionChiLRed, 2, 3);
    st.players.melds[3][2] = mahcu::meld_make(mahcu::kActionOpenKan, 13, 2);
    st.players.melds[3][3] = mahcu::meld_make(mahcu::kActionPon, 22, 1);
    st.players.meld_counts[3] = 4;
    st.players.n_kan[3] = 1;
    st.players.hand[3][30] = 1;
    st.players.hand_with_red[3][30] = 1;
    st.players.can_win[3][30] = true;

    const mahcu::RuleConfig rules{};
    mahcu::V72EncodeMeta meta{};
    std::vector<mahcu::u16> h_tok71(mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv72(mahcu::kPrivTokenFloatsV72);
    mahcu::encode_actor_tokens_v71(ts.view, st, rules, false, h_tok71.data(), nullptr);
    mahcu::encode_actor_tokens_v72(ts.view, st, rules, meta, false, ref_tok72.data(), nullptr);
    mahcu::encode_priv_tokens_v72(ts.view, st, rules, meta, ref_priv72.data());

    // Seat 3 is rel=3 -> row 34 + 3 = 37; meld m has_aka5 is col 65 + m*6 + 3.
    const mahcu::u16 bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);
    const mahcu::u16 bf0 = mahcu::token_wire_detail::float_to_bfloat16_bits(0.0F);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 0U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 1U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 2U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 3U * 6U + 3U)], bf0);
    // New public cols: Seat 3 has 4 open melds (1 ChiL => chi_pos_mean = 1/3), Match col 100 = 1.0, col 105 = 0.25.
    EXPECT_EQ(
        ref_tok72[37U * mahcu::kTokenWidthV72 + 110U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F / 3.0F)
    );
    EXPECT_EQ(ref_tok72[38U * mahcu::kTokenWidthV72 + 100U], bf1);
    EXPECT_EQ(
        ref_tok72[38U * mahcu::kTokenWidthV72 + 105U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(0.25F)
    );

    // Verify GPU State path AND GPU Fast path match CPU ref bit-for-bit (has_aka5 + Kokushi PrivQ)!
    DevBuf<mahcu::State> d_st(1);
    DevBuf<mahcu::u16> d_t71(h_tok71.size()), d_t72(ref_tok72.size()), d_p72(ref_priv72.size());
    d_st.copy_from({st});
    d_t71.copy_from(h_tok71);
    mahcu::cuda_detail::PacketV72Config pcfg{1, rules, meta};
    pcfg.tables = dev_tables;
    mahcu::cuda_detail::launch_packet_v72_public_state(
        d_st.ptr,
        pcfg,
        {d_t71.ptr, d_t72.ptr, nullptr, nullptr},
        nullptr
    );
    mahcu::cuda_detail::launch_packet_v72_priv_state(
        d_st.ptr,
        dev_tables,
        pcfg,
        {d_t72.ptr, d_p72.ptr, nullptr, nullptr, nullptr},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_t72.copy_to(), ref_tok72);
    EXPECT_EQ(d_p72.copy_to(), ref_priv72);

    // Check Kokushi waits & tenpai flags directly on priv72 (shifted to cols 128..143):
    constexpr std::size_t kPrivBase = static_cast<std::size_t>(mahcu::kTokenWidthV72);
    EXPECT_EQ(
        ref_priv72[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 2U],
        bf1
    );  // seat 1 tenpai == 1
    EXPECT_EQ(
        ref_priv72[36U * mahcu::kPrivTokenWidthV72 + kPrivBase + 2U],
        bf1
    );  // seat 2 tenpai == 1
    EXPECT_EQ(
        ref_priv72[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 10U],
        bf1
    );  // seat 1 dama tenpai == 1
    EXPECT_EQ(
        ref_priv72[36U * mahcu::kPrivTokenWidthV72 + kPrivBase + 10U],
        bf1
    );  // seat 2 dama tenpai == 1
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 4U],
        bf1
    );  // seat 1 waits on 1m
    EXPECT_EQ(
        ref_priv72[33U * mahcu::kPrivTokenWidthV72 + kPrivBase + 4U],
        bf1
    );  // seat 1 waits on Chun
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 8U],
        bf1
    );  // seat 1 nonfuriten danger 1m
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 14U],
        bf1
    );  // dama wait on 1m
    EXPECT_EQ(
        ref_priv72[8U * mahcu::kPrivTokenWidthV72 + kPrivBase + 5U],
        bf1
    );  // seat 2 waits on 9m
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 5U],
        bf0
    );  // seat 2 does NOT wait on 1m
    EXPECT_EQ(
        ref_priv72[38U * mahcu::kPrivTokenWidthV72 + kPrivBase + 11U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(2.0F / 3.0F)
    );

    // Also verify GPU Fast path (`CudaBatch::encode_packet_v72_dense_async`) matches bit-exact!
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(ts.view, ecfg, 1, 72655ULL, false);
    batch.upload_states_async(&st, 1, nullptr);
    DevBuf<mahcu::u16> df_t71(h_tok71.size()), df_t72(ref_tok72.size()), df_p72(ref_priv72.size());
    DevBuf<mahcu::i8> df_desc(125U * 16U);
    mahcu::PacketV72DenseViews dv{};
    dv.tok_v71_bf16 = df_t71.ptr;
    dv.desc_i8 = df_desc.ptr;
    dv.tok_v72_pub_bf16 = df_t72.ptr;
    dv.tok_v72_priv_bf16 = df_p72.ptr;
    batch.encode_packet_v72_dense_async(dv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(df_t72.copy_to(), ref_tok72);
    EXPECT_EQ(df_p72.copy_to(), ref_priv72);

    // W-01 Chankan 3-byte OOB regression check: p=3 (last player) with kan_declared=1 and red 5m
    // in hand_with_red[3] -> CPU extract_belief_targets_v71 must read hand_with_red[3] (37 bytes),
    // never OOB past hand[3] (34 bytes)!
    // Exact 13-tile hand with red 5m (slot 34): {0m, 6m, 234p, 234s, 678s, EE} -> waits on 4m & 7m!
    mahcu::State chk = st;
    chk.round.kan_declared = 1;
    chk.round.last_player = 3;
    chk.players.meld_counts[3] = 0;
    std::fill(std::begin(chk.players.hand[3]), std::end(chk.players.hand[3]), 0);
    std::fill(std::begin(chk.players.hand_with_red[3]), std::end(chk.players.hand_with_red[3]), 0);
    for (int f : {5, 10, 11, 12, 19, 20, 21, 23, 24, 25, 27, 27}) {
        chk.players.hand[3][f] += 1;
        chk.players.hand_with_red[3][f] += 1;
    }
    chk.players.hand[3][4] = 1;
    chk.players.hand_with_red[3][34] = 1;
    mahcu::BeliefTargetsV71 bel_chk{};
    mahcu::extract_belief_targets_v71(chk, bel_chk, &ts.view);
    EXPECT_EQ(bel_chk.b2a_tenpai[2], 1U);
    EXPECT_NE(bel_chk.b2b_waits[2] & (1ULL << 3U), 0ULL);  // 4m
    EXPECT_NE(bel_chk.b2b_waits[2] & (1ULL << 6U), 0ULL);  // 7m
}

TEST(V72Phase0, P04QBoost4SeatZeroRetCorruptionAndOppCvScaleZero) {
    using namespace hydra3::v72;
    constexpr int kT = 8;
    constexpr int kB = 4;
    constexpr std::size_t kTB = static_cast<std::size_t>(kT) * static_cast<std::size_t>(kB);

    std::mt19937 rng(72041);
    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<std::uint8_t> h_act(kTB);
    std::vector<std::uint8_t> h_valid(kTB, 1U);
    std::vector<std::uint8_t> h_term(kTB, 0U);
    std::vector<std::uint8_t> h_kyoku(kTB, 0U);
    std::vector<std::uint8_t> h_trk4(kTB * 4U, 0U);
    std::vector<float> h_rew4(kTB * 4U, 0.0F);
    std::vector<float> h_vexp(kTB, 0.0F);
    std::vector<float> h_qch(kTB, 0.0F);
    std::vector<float> h_ve4(kTB * 4U, 0.0F);
    std::vector<float> h_qc4(kTB * 4U, 0.0F);
    std::vector<float> h_cv4(kTB * 4U, 0.0F);
    std::vector<float> h_boot_rk4(static_cast<std::size_t>(kB) * 16U, 0.25F);

    for (int t = 0; t < kT; ++t) {
        for (int g = 0; g < kB; ++g) {
            const std::size_t i = static_cast<std::size_t>(t * kB + g);
            h_act[i] = static_cast<std::uint8_t>((t + g) & 3);
            if (t == 4 && g == 1) {
                h_term[i] = 1U;
                h_kyoku[i] = 1U;
            }
            for (int p = 0; p < 4; ++p) {
                h_trk4[i * 4U + static_cast<std::size_t>(p)] = static_cast<std::uint8_t>(p);
                h_rew4[i * 4U + static_cast<std::size_t>(p)] = 0.2F * nd(rng);
                h_ve4[i * 4U + static_cast<std::size_t>(p)] = nd(rng);
                h_qc4[i * 4U + static_cast<std::size_t>(p)] =
                    h_ve4[i * 4U + static_cast<std::size_t>(p)] + 1.5F * nd(rng);
                h_cv4[i * 4U + static_cast<std::size_t>(p)] = 0.3F * nd(rng);
            }
            h_vexp[i] = h_ve4[i * 4U];
            h_qch[i] = h_qc4[i * 4U];
        }
    }

    DevBuf<std::uint8_t> d_act(kTB), d_valid(kTB), d_term(kTB), d_kyoku(kTB), d_trk4(kTB * 4U);
    DevBuf<float> d_rew4(kTB * 4U), d_vexp(kTB), d_qch(kTB), d_ve4(kTB * 4U), d_qc4(kTB * 4U);
    DevBuf<float> d_cv4(kTB * 4U), d_boot(static_cast<std::size_t>(kB) * 16U);
    DevBuf<float> d_adv_base(kTB), d_ret_base(kTB), d_adv_s0(kTB), d_ret_s0(kTB);
    DevBuf<float> d_adv_raw(kTB), d_ocv_unit(kTB), d_adv_s65(kTB), d_ret_s65(kTB);
    DevBuf<float> d_adv_ch(kTB), d_ret_ch(kTB), d_adv_both(kTB), d_ret_both(kTB);
    DevBuf<float> d_ocv_both(kTB);
    d_act.copy_from(h_act);
    d_valid.copy_from(h_valid);
    d_term.copy_from(h_term);
    d_kyoku.copy_from(h_kyoku);
    d_trk4.copy_from(h_trk4);
    d_rew4.copy_from(h_rew4);
    d_vexp.copy_from(h_vexp);
    d_qch.copy_from(h_qch);
    d_ve4.copy_from(h_ve4);
    d_qc4.copy_from(h_qc4);
    d_cv4.copy_from(h_cv4);
    d_boot.copy_from(h_boot_rk4);

    auto make_views =
        [&](float* adv_o, float* ret_o, const float* cv4_opt, float* adv_raw_o, float* ocv_unit_o) {
            RlSeatGaeV72Views vw{};
            vw.actor_seat_tb = d_act.ptr;
            vw.valid_tb = d_valid.ptr;
            vw.rewards4_tb = d_rew4.ptr;
            vw.term_done_tb = d_term.ptr;
            vw.kyoku_done_tb = d_kyoku.ptr;
            vw.term_rank4_abs_tb = d_trk4.ptr;
            vw.v_exp_tb = d_vexp.ptr;
            vw.boot_rank4_abs_b = d_boot.ptr;
            vw.adv_out_tb = adv_o;
            vw.ret_out_tb = ret_o;
            vw.q_chosen_tb = d_qch.ptr;
            vw.v_exp4_rel_tb = d_ve4.ptr;
            vw.q_chosen4_rel_tb = d_qc4.ptr;
            vw.chance_cv4_tb = cv4_opt;
            vw.adv_raw_out_tb = adv_raw_o;
            vw.opp_cv_unit_out_tb = ocv_unit_o;
            return vw;
        };

    RlSeatGaeV72Config cfg_base{};
    cfg_base.horizon = kT;
    cfg_base.games = kB;
    cfg_base.gamma = 0.995F;
    cfg_base.gae_lambda = 0.95F;
    cfg_base.use_q_boost = true;
    cfg_base.qboost_4seat = false;
    cfg_base.opp_cv_scale = 0.0F;
    launch_v72_gae_4seat_semimdp(
        cfg_base,
        make_views(d_adv_base.ptr, d_ret_base.ptr, nullptr, nullptr, nullptr),
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        cfg_base,
        make_views(d_adv_ch.ptr, d_ret_ch.ptr, d_cv4.ptr, nullptr, nullptr),
        nullptr
    );

    RlSeatGaeV72Config cfg_s0 = cfg_base;
    cfg_s0.qboost_4seat = true;
    cfg_s0.opp_cv_scale = 0.0F;
    launch_v72_gae_4seat_semimdp(
        cfg_s0,
        make_views(d_adv_s0.ptr, d_ret_s0.ptr, nullptr, d_adv_raw.ptr, d_ocv_unit.ptr),
        nullptr
    );

    RlSeatGaeV72Config cfg_s65 = cfg_s0;
    cfg_s65.opp_cv_scale = 0.65F;
    launch_v72_gae_4seat_semimdp(
        cfg_s65,
        make_views(d_adv_s65.ptr, d_ret_s65.ptr, nullptr, nullptr, nullptr),
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        cfg_s65,
        make_views(d_adv_both.ptr, d_ret_both.ptr, d_cv4.ptr, nullptr, d_ocv_both.ptr),
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto adv_base = d_adv_base.copy_to();
    const auto ret_base = d_ret_base.copy_to();
    const auto adv_s0 = d_adv_s0.copy_to();
    const auto ret_s0 = d_ret_s0.copy_to();
    const auto adv_raw = d_adv_raw.copy_to();
    const auto ocv_unit = d_ocv_unit.copy_to();
    const auto adv_s65 = d_adv_s65.copy_to();
    const auto ret_s65 = d_ret_s65.copy_to();
    const auto adv_ch = d_adv_ch.copy_to();
    const auto adv_both = d_adv_both.copy_to();
    const auto ret_both = d_ret_both.copy_to();
    const auto ocv_both = d_ocv_both.copy_to();

    double ocv_l1 = 0.0;
    for (std::size_t i = 0U; i < kTB; ++i) {
        // [P0-4]: ret_out_tb MUST remain 100% bit-exact invariant across all qboost_4seat settings!
        EXPECT_FLOAT_EQ(ret_s0[i], ret_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(ret_s65[i], ret_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(ret_both[i], ret_base[i]) << "i=" << i;
        // opp_cv_scale == 0.0F MUST leave adv_out_tb bit-identical to qboost_4seat == false!
        EXPECT_FLOAT_EQ(adv_s0[i], adv_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(adv_raw[i], adv_base[i]) << "i=" << i;
        // opp_cv_unit_out_tb MUST be uncontaminated by chance_cv4_tb and linearly scale adv_out!
        EXPECT_FLOAT_EQ(ocv_both[i], ocv_unit[i]) << "i=" << i;
        EXPECT_NEAR(adv_s65[i], adv_base[i] + 0.65F * ocv_unit[i], 1.0e-5F) << "i=" << i;
        EXPECT_NEAR(adv_both[i], adv_ch[i] + 0.65F * ocv_unit[i], 1.0e-5F) << "i=" << i;
        ocv_l1 += std::fabs(static_cast<double>(ocv_unit[i]));
    }
    EXPECT_GT(ocv_l1, 1.0);
}
