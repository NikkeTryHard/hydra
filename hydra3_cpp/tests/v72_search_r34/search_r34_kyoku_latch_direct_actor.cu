
#include "search_r34_test_support.hpp"

TEST(V72SearchR34, Bug3ABCAtaraxosCoreKyokuLatchDirectActorAndOverrideDiag) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // 0. Direct-actor reuse config helper works for ANY architecture (not just 384x6)!
    {
        const auto cfg21 = hydra3::v72::v72_actor_21m_config();
        const auto cfg54 = hydra3::v72::v72_actor_54m_config();
        EXPECT_EQ(hydra3::v72::v72_fast_config_from_names("auto", cfg21, true).width, cfg21.width);
        EXPECT_EQ(hydra3::v72::v72_fast_config_from_names("", cfg54, true).width, cfg54.width);
        EXPECT_EQ(hydra3::v72::v72_fast_config_from_names("", cfg54, true).depth, cfg54.depth);
    }

    // 1. Bug 3C: Oorasu Riichi 1k stick deducted ONLY on no-Ron continuation branch, NOT Deal-In!
    {
        const auto acfg = hydra3::v72::v72_fast_12m_config();
        auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
        hydra3::v72::BNetV72Config bcfg{};
        bcfg.enc_width = acfg.width;
        hydra3::v72::V72SearchR34Engine eng;
        eng.init(acfg, qcfg, bcfg, acfg, tbl, 16, 32);

        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 30500;  // 1st by +500; paying 1,000 riichi stick drops to 2nd (29,500)!
        oo.scores[1] = 30000;
        oo.scores[2] = 20000;
        oo.scores[3] = 19500;
        oo.hero_seat = 0U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 10U;

        mahcu::DealInTable34 di{};
        di.world_count = 256U;
        di.deal_in_prob[0] = 0.0F;  // safe tile 0
        di.deal_in_prob[1] = 1.0F;  // tile 1 is 100% Ronned by Seat 2 for 1,000 pts
        di.opp_ron_prob[1][1] = 1.0F;
        di.opp_ron_pts[1][1] = 1000.0F;

        std::int8_t desc[4 * 16]{};
        fill_desc(desc + 0 * 16, 0, mahcu::token_wire_detail::kKindDiscard, 0);
        fill_desc(
            desc + 1 * 16,
            mahcu::kActionRiichiDiscardFirst + 0,
            mahcu::token_wire_detail::kKindRiichiDiscard,
            0
        );
        fill_desc(desc + 2 * 16, 1, mahcu::token_wire_detail::kKindDiscard, 1);
        fill_desc(
            desc + 3 * 16,
            mahcu::kActionRiichiDiscardFirst + 1,
            mahcu::token_wire_detail::kKindRiichiDiscard,
            1
        );
        const float qb[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        const float pr[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        hydra3::v72::V72SearchR34Config cfg3{};
        cfg3.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
        cfg3.oorasu_tau = 0.0F;

        const auto r3 = eng.eval_rung3_oorasu_direct(oo, di, qb, pr, desc, 4, cfg3);
        EXPECT_NEAR(r3.q_r3[0], 0.50F, 1.0e-5F);  // Normal safe discard: 0.5 * u(1st=1.0) + 0
        EXPECT_NEAR(r3.q_r3[1], 0.25F, 1.0e-5F);  // Riichi safe discard (-1k): 0.5 * u(2nd=0.5) + 0
        EXPECT_NEAR(r3.q_r3[2], 0.50F, 1.0e-5F);  // Normal deal-in (-1k): 2nd = +0.5
        EXPECT_NEAR(r3.q_r3[3], r3.q_r3[2], 1.0e-5F);  // Ronned riichi does NOT pay 1k stick!
    }

    // 2. Bug 3B: Cross-Kyoku Paired-CRN tiling propagates per-world seeds so all actions m=0..M-1
    //    for world k draw BIT-IDENTICAL next-kyoku walls when crn_round_wall_key = true!
    {
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::EngineConfig ecfg_crn = ecfg;
        ecfg_crn.crn_round_wall_key = true;

        mahcu::CudaBatch src(tbl.view, ecfg, 2, 72880ULL, false);
        src.reset();
        std::vector<mahcu::State> sts(2);
        src.download_states(sts.data());
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 0;
            s.round.dealer =
                3;  // Hero (seat 0) non-dealer Tsumo -> transitions to East-2 (round=1)
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.current_player = 0;
            s.players.has_yaku[0][0] = true;
            s.players.fan[0][0] = 2;
            s.players.fu[0][0] = 30;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                s.players.legal_action_mask[0][a] = 0U;
            }
            s.players.legal_action_mask[0][mahcu::kActionTsumo] = 1U;
            mahcu::sync_env_mask(s);
        }
        src.upload_states_async(sts.data(), 2);

        const std::uint64_t h_wseeds[2] = {0x1111222233334444ULL, 0x5555666677778888ULL};
        std::uint64_t* d_wseeds = nullptr;
        ASSERT_EQ(cudaMalloc(&d_wseeds, sizeof(h_wseeds)), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_wseeds, h_wseeds, sizeof(h_wseeds), cudaMemcpyHostToDevice),
            cudaSuccess
        );

        mahcu::CudaBatch dst(tbl.view, ecfg_crn, 4, 72881ULL, false);
        dst.tile_worlds_slice_from_async(src, 0, 2, 2, nullptr, d_wseeds);
        const mahcu::i32 acts[4] =
            {mahcu::kActionTsumo, mahcu::kActionTsumo, mahcu::kActionTsumo, mahcu::kActionTsumo};
        dst.step(acts);
        std::vector<mahcu::State> post(4);
        dst.download_states(post.data());
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(post[static_cast<std::size_t>(i)].round.round, 1);
        }
        // Candidate m=0 (lane 0) and m=1 (lane 2) for world k=0 drew identical East-2 walls!
        EXPECT_EQ(std::memcmp(post[0].round.deck, post[2].round.deck, mahcu::kPhysicalTiles), 0);
        // Candidate m=0 (lane 1) and m=1 (lane 3) for world k=1 drew identical East-2 walls!
        EXPECT_EQ(std::memcmp(post[1].round.deck, post[3].round.deck, mahcu::kPhysicalTiles), 0);
        // Distinct worlds k=0 and k=1 drew distinct East-2 walls!
        EXPECT_NE(std::memcmp(post[0].round.deck, post[1].round.deck, mahcu::kPhysicalTiles), 0);
        (void)cudaFree(d_wseeds);
    }

    // 3. Clean Ataraxos-Core + Direct &actor rollout (fast_opt=nullptr) + Kyoku-End Latch +
    //    Bug 3A (no Oorasu 50/50 R3 smearing) + V72OverrideGateRecord fields!
    {
        const auto acfg = hydra3::v72::v72_actor_14m_config();
        const auto qcfg = hydra3::v72::v72_priv_qcritic_14m_config();
        hydra3::v72::BNetV72Config bcfg{};
        bcfg.enc_width = acfg.width;

        hydra3::v72::V72ModelParams actor, privq;
        hydra3::v72::BNetV72Params bnet;
        actor.allocate_and_init(acfg, 72890ULL, false);
        privq.allocate_and_init(qcfg, 72891ULL, false);
        bnet.allocate_and_init(bcfg, 72892ULL);

        hydra3::v72::V72SearchR34Engine eng;
        eng.init(acfg, qcfg, bcfg, acfg, tbl, 32, 64);

        hydra3::v72::V72SearchR34Config ac_cfg{};
        hydra3::v72::v72_apply_ataraxos_core_defaults(ac_cfg);
        EXPECT_TRUE(ac_cfg.ataraxos_core);
        EXPECT_FLOAT_EQ(ac_cfg.tau, 0.03F);
        EXPECT_FLOAT_EQ(ac_cfg.oorasu_tau, -1.0F);
        EXPECT_FLOAT_EQ(ac_cfg.dealin_blend, 0.0F);
        EXPECT_FLOAT_EQ(ac_cfg.voi_skip_prob, 1.01F);
        EXPECT_FALSE(ac_cfg.use_sparta_guard);
        EXPECT_FLOAT_EQ(ac_cfg.sparta_z, 0.0F);
        EXPECT_FALSE(ac_cfg.use_control_variate);
        EXPECT_EQ(ac_cfg.screen_worlds, 0);
        EXPECT_EQ(ac_cfg.confirm_worlds, 0);
        EXPECT_FALSE(ac_cfg.enable_policy_portfolio);
        EXPECT_EQ(ac_cfg.init_shortlist, 4);
        EXPECT_EQ(ac_cfg.rollout_depth, 12);

        // 3a. Mid-game direct-&actor rollout (fast_opt == nullptr) -> 1 clean flat CRN wave,
        //     bit-exact determinism, and populated V72OverrideGateRecord!
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch b_mid(tbl.view, ecfg, 1, 72893ULL, false);
        b_mid.reset();
        b_mid.self_play(10);
        mahcu::State mid_st{};
        b_mid.download_states(&mid_st);

        ac_cfg.num_worlds = 16;  // m0 * K = 4 * 16 = 64 <= max_roll_lanes_(64) => 1 flat wave!
        ac_cfg.rollout_depth = 4;
        ac_cfg.rollout_to_kyoku_end = true;
        ac_cfg.rng_seed = 72894ULL;

        const auto r_a = eng.search_state(actor, &privq, &bnet, nullptr, mid_st, ac_cfg);
        const auto r_b = eng.search_state(actor, &privq, &bnet, nullptr, mid_st, ac_cfg);
        EXPECT_EQ(r_a.rounds_run, 1);
        EXPECT_EQ(r_a.base.best_idx, r_b.base.best_idx);
        EXPECT_EQ(r_a.base.best_mahcu_action, r_b.base.best_mahcu_action);
        for (int i = 0; i < r_a.base.num_actions; ++i) {
            EXPECT_FLOAT_EQ(r_a.q_r4[i], r_b.q_r4[i]);
            EXPECT_FLOAT_EQ(r_a.base.sigma_star[i], r_b.base.sigma_star[i]);
        }
        const auto& od = r_a.override_diag;
        EXPECT_EQ(od.num_legal_actions, r_a.base.num_actions);
        EXPECT_EQ(od.worlds_total, 16);
        EXPECT_EQ(od.worlds_valid, 16);
        EXPECT_EQ(od.rollout_depth, 4);
        EXPECT_EQ(od.rollout_plies, r_a.total_rollout_plies);
        EXPECT_FLOAT_EQ(od.tau_used, 0.03F);
        EXPECT_GT(od.prior_top1_prob, 0.0F);
        EXPECT_LE(od.prior_top1_prob, 1.0001F);
        EXPECT_GE(od.prior_entropy, 0.0F);
        EXPECT_GE(od.prior_log_gap, 0.0F);
        EXPECT_EQ(od.final_mahcu_action, r_a.base.best_mahcu_action);
        EXPECT_EQ(od.did_override, (r_a.base.best_idx != od.prior_idx));
        EXPECT_EQ(od.round_num, static_cast<int>(mid_st.round.round));

        // 3b. Config mismatch guard when rollout_model->cfg != fast_cfg_ under ataraxos_core!
        const auto fast12_cfg = hydra3::v72::v72_fast_12m_config();
        hydra3::v72::V72ModelParams wrong_fast;
        wrong_fast.allocate_and_init(fast12_cfg, 72895ULL, false);
        EXPECT_THROW(
            (void)eng.search_state(actor, &privq, &bnet, &wrong_fast, mid_st, ac_cfg),
            std::invalid_argument
        );

        // 3c. Bug 3A (no Oorasu 50/50 R3 smearing) + rollout_to_kyoku_end early-stop proof!
        //     South-4 (round=7), Hero (seat 0) is Dealer with 60,000 pts vs 14k/13k/13k and
        //     live_wall = 1 (next_deck_ix = 14, last_deck_ix = 14). Hero holds all 4 copies of
        //     27/28/29 and 1 copy each of 30/31 (with 3x 30 & 3x 31 in river) => NOTEN and 0%
        //     Ron probability on every legal discard.
        //     - Rung-3 sees live_wall == 1 (!= 0), so q_r3 = 0.5*cur_u(1.0) + 0.5*q_base (~0.51).
        //     - Rung-4 with rollout_to_kyoku_end=true & ataraxos_core=true settles EVERY lane to
        //       exact game-end Hero 1st (+1.0) within <= 3 plies (< D=6), stopping early AND
        //       keeping exact q_r4 == +1.0 (NOT smeared to ~0.75 with q_r3!).
        mahcu::State oo_st{};
        mahcu::reset_state(oo_st);
        oo_st.current_player = 0;
        oo_st.round.round = 7;
        oo_st.round.dealer = 0;
        oo_st.round.honba = 0;
        oo_st.round.kyotaku = 0;
        oo_st.round.next_deck_ix = 14;
        oo_st.round.last_deck_ix = 14;
        oo_st.round.dora_indicators[0] = 0;
        oo_st.round.deck[mahcu::kFirstDoraIndicatorIndex] = 0;
        oo_st.round.score[0] = 600;
        oo_st.round.score[1] = 140;
        oo_st.round.score[2] = 130;
        oo_st.round.score[3] = 130;
        for (int p = 0; p < 4; ++p) {
            oo_st.round.init_wind[p] = static_cast<mahcu::i8>(p);
            oo_st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            oo_st.players.is_hand_concealed[p] = true;
        }
        // Hero 14 tiles: 4x 27, 4x 28, 4x 29, 1x 30, 1x 31 (5 legal discards, always noten)
        for (int f : {27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 31}) {
            oo_st.players.hand[0][f] += 1;
            oo_st.players.hand_with_red[0][f] += 1;
            oo_st.players.legal_action_mask[0][f] = 1U;
        }
        // Put remaining 3x 30 and 3x 31 in Hero's river so 0 unseen copies exist of any Hero tile!
        oo_st.players.discard_counts[0] = 6;
        const int hriv[6] = {30, 30, 30, 31, 31, 31};
        for (int i = 0; i < 6; ++i) {
            oo_st.players.river[0][i] = mahcu::river_pack_discard(hriv[i], false, false);
        }
        // Fill remaining 62 river tiles across seats 1..3 so total unseen = 39 + 14 (dead+1 live) = 53
        // (matching next_deck_ix=14, skip_cnt=1 => 14 unseen deck slots + 3*13 = 53 unseen tiles!).
        int oo_rem[37]{};
        for (int f = 0; f < 37; ++f) {
            oo_rem[f] = (f >= 34) ? 1 : ((f == 4 || f == 13 || f == 22) ? 3 : 4);
        }
        oo_rem[0] -= 1;  // dora indicator
        oo_rem[27] = 0;
        oo_rem[28] = 0;
        oo_rem[29] = 0;
        oo_rem[30] = 0;
        oo_rem[31] = 0;
        // 136 - 1(dora) - 20(hero+river) = 115 tiles; place 62 into rivers 1..3 -> 53 unseen!
        int placed_riv = 0;
        const int opp_rl[3] = {21, 21, 20};
        int cur_op = 0;
        int cur_slot = 0;
        for (int f = 0; f < 37 && placed_riv < 62; ++f) {
            while (oo_rem[f] > 0 && placed_riv < 62) {
                oo_st.players.river[1 + cur_op][cur_slot++] =
                    mahcu::river_pack_discard(f, false, false);
                --oo_rem[f];
                ++placed_riv;
                if (cur_slot == opp_rl[cur_op]) {
                    oo_st.players.discard_counts[1 + cur_op] = static_cast<mahcu::i8>(cur_slot);
                    ++cur_op;
                    cur_slot = 0;
                }
            }
        }
        // Place 39 tiles into placeholder opp hands & 14 into deck[0..14] (skipping deck[9]).
        int cur_opp_h = 1;
        int cur_opp_cnt = 0;
        int d_cursor = 0;
        for (int f = 0; f < 37; ++f) {
            while (oo_rem[f] > 0) {
                if (cur_opp_h <= 3) {
                    oo_st.players.hand_with_red[cur_opp_h][f] += 1;
                    oo_st.players.hand[cur_opp_h][mahcu::to_tile_type(f)] += 1;
                    if (++cur_opp_cnt == 13) {
                        ++cur_opp_h;
                        cur_opp_cnt = 0;
                    }
                } else {
                    if (d_cursor == mahcu::kFirstDoraIndicatorIndex) {
                        ++d_cursor;
                    }
                    if (d_cursor <= 14) {
                        oo_st.round.deck[d_cursor++] = static_cast<mahcu::i8>(f);
                    }
                }
                --oo_rem[f];
            }
        }
        mahcu::sync_env_mask(oo_st);

        ac_cfg.rollout_depth = 6;
        ac_cfg.rollout_to_kyoku_end = true;
        ac_cfg.rng_seed = 72896ULL;
        const auto r_oo = eng.search_state(actor, &privq, &bnet, nullptr, oo_st, ac_cfg);
        EXPECT_TRUE(r_oo.oorasu_active);
        EXPECT_EQ(r_oo.rounds_run, 1);
        EXPECT_LE(r_oo.total_rollout_plies, 4);
        EXPECT_LT(r_oo.total_rollout_plies, ac_cfg.rollout_depth);
        EXPECT_TRUE(r_oo.override_diag.is_oorasu);
        EXPECT_EQ(r_oo.override_diag.hero_rank, 0);
        EXPECT_EQ(r_oo.override_diag.rollout_plies, r_oo.total_rollout_plies);
        const int b_oo = r_oo.base.best_idx;
        EXPECT_NEAR(r_oo.q_r4[b_oo], 1.0F, 1.0e-4F);
        EXPECT_GT(r_oo.q_r4[b_oo] - r_oo.q_r3[b_oo], 0.15F);
        std::printf(
            "[Bug 3A+KyokuLatch+AtaraxosCore] rounds=%d plies=%d/%d q_r3=%.3f q_r4=%.4f "
            "hero_rank=%d\n",
            r_oo.rounds_run,
            r_oo.total_rollout_plies,
            ac_cfg.rollout_depth,
            r_oo.q_r3[b_oo],
            r_oo.q_r4[b_oo],
            r_oo.override_diag.hero_rank
        );
    }
}
