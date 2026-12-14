#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace {

void fill_desc(std::int8_t* dst, int mahcu_act, int kind, int face, int is_red = 0) {
    std::memset(dst, 0, 16U);
    dst[mahcu::token_wire_detail::kActionId] = static_cast<std::int8_t>(mahcu_act);
    dst[mahcu::token_wire_detail::kActionKind] = static_cast<std::int8_t>(kind);
    dst[mahcu::token_wire_detail::kActionPrimaryFace] = static_cast<std::int8_t>(face);
    dst[mahcu::token_wire_detail::kActionPrimaryRed] = static_cast<std::int8_t>(is_red);
}

TEST(V72SearchR34, LeanOorasuPmcpaDifferentialContracts) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_priv_qcritic_config();
    qcfg.width = acfg.width;
    qcfg.depth = acfg.depth;
    qcfg.heads = acfg.heads;
    qcfg.swiglu_ff = acfg.swiglu_ff;
    qcfg.enable_attn_res = false;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 32, 64);

    hydra3::v72::V72SearchR34Config cfg{};
    cfg.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
    cfg.uma_lambda = 8.5F;
    cfg.oorasu_tau = 0.0F;  // exact argmax utility oracle

    // 1. Exact Oorasu Minogashi (Pass-Win): South-4 non-dealer (seat 0) in 4th by 2,500 behind 3rd,
    //    offered a 1,000-pt Ron that LOCKS 4th (-1.417) vs Pass keeping continuation EV (-0.50)!
    {
        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 17500;
        oo.scores[1] = 20000;
        oo.scores[2] = 31000;
        oo.scores[3] = 31500;
        oo.hero_seat = 0U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.can_ron = 1U;
        oo.ron_target_seat = 2U;
        oo.ron_pts = 1000;
        mahcu::DealInTable34 di{};
        di.world_count = 256U;
        std::int8_t desc[2 * 16]{};
        fill_desc(desc + 0, mahcu::kActionRon, mahcu::token_wire_detail::kKindRon, 0);
        fill_desc(desc + 16, mahcu::kActionPass, mahcu::token_wire_detail::kKindPass, 0);
        const float q_base[2] = {-0.2F, 0.2F};  // Pass keeps alive with higher cont EV
        const float prior[2] = {3.0F, 0.0F};  // naive prior strongly wants to click Ron!
        const auto res = eng.eval_rung3_oorasu_direct(oo, di, q_base, prior, desc, 2, cfg);
        EXPECT_TRUE(res.oorasu_active);
        EXPECT_EQ(res.base.best_idx, 1);  // exact Minogashi chooses Pass!
        EXPECT_LT(res.q_r3[0], res.q_r3[1]);
        std::printf(
            "[Oorasu Minogashi] Q(Ron)=%.3f vs Q(Pass)=%.3f -> chose idx=%d (Pass)\n",
            res.q_r3[0],
            res.q_r3[1],
            res.base.best_idx
        );
    }

    // 2. Exact Oorasu Sashikomi (intentional deal-in to lock 1st): South-4 non-dealer (seat 0)
    //    leading 1st by +15,000; shimocha (seat 1) is 3rd and 100% Rons tile 5m for 2,000 pts
    //    (immediately ending South-4 with hero 1st = +1.00!), whereas safe tile 1z risks dealer!
    {
        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 42000;
        oo.scores[1] = 18000;
        oo.scores[2] = 13000;
        oo.scores[3] = 27000;
        oo.hero_seat = 0U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 12U;
        mahcu::DealInTable34 di{};
        di.world_count = 256U;
        di.deal_in_prob[4] = 1.0F;
        di.opp_ron_prob[4][0] = 1.0F;  // shimocha (rel 0 = seat 1) Rons 5m
        di.opp_ron_pts[4][0] = 2000.0F;
        std::int8_t desc[2 * 16]{};
        fill_desc(desc + 0, 4, mahcu::token_wire_detail::kKindDiscard, 4);  // 5m Sashikomi!
        fill_desc(desc + 16, 27, mahcu::token_wire_detail::kKindDiscard, 27);  // safe 1z
        const float q_base[2] = {0.40F, 0.40F};  // continuation if dealer renchans has lower EV
        const float prior[2] = {0.0F, 2.0F};
        const auto res = eng.eval_rung3_oorasu_direct(oo, di, q_base, prior, desc, 2, cfg);
        EXPECT_EQ(res.base.best_idx, 0);  // exact Sashikomi chooses 5m -> locks +1.00!
        EXPECT_NEAR(res.q_r3[0], 1.0F, 1e-5F);
        EXPECT_GT(res.q_r3[0], res.q_r3[1]);
        std::printf(
            "[Oorasu Sashikomi] Q(Sashikomi 5m)=%.3f vs Q(Safe 1z)=%.3f -> chose idx=%d\n",
            res.q_r3[0],
            res.q_r3[1],
            res.base.best_idx
        );
    }

    // 3. Exact liveWall == 0 Keiten Oracle (Critique C3.2: ONLY fires on true Haitei live_wall == 0):
    //    South-4 non-dealer (seat 0) trailing 2nd by 2,000; all 3 opps noten; discarding 1m keeps tenpai
    //    (+3000 -> moves 3rd->2nd = +0.50!), whereas discarding 9p folds noten (stays 3rd = 0.00!).
    {
        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 23000;
        oo.scores[1] = 25000;
        oo.scores[2] = 36000;
        oo.scores[3] = 16000;
        oo.hero_seat = 0U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 0U;  // exact Haitei / Ryukyoku!
        oo.disc_keeps_tenpai[0] = 1U;  // 1m keeps tenpai
        oo.disc_keeps_tenpai[17] = 0U;  // 9p breaks tenpai
        mahcu::DealInTable34 di{};
        di.world_count = 256U;
        di.joint_tenpai_mask_worlds[0] = 256U;  // all 3 opps noten in all 256 worlds
        std::int8_t desc[2 * 16]{};
        fill_desc(desc + 0, 0, mahcu::token_wire_detail::kKindDiscard, 0);
        fill_desc(desc + 16, 17, mahcu::token_wire_detail::kKindDiscard, 17);
        const float q_base[2] = {0.0F, 0.0F};
        const float prior[2] = {0.0F, 1.0F};
        const auto res = eng.eval_rung3_oorasu_direct(oo, di, q_base, prior, desc, 2, cfg);
        EXPECT_EQ(res.base.best_idx, 0);
        EXPECT_NEAR(res.q_r3[0], 0.5F, 1e-5F);
        EXPECT_NEAR(res.q_r3[1], 0.0F, 1e-5F);
        std::printf(
            "[Oorasu liveWall==0 Keiten] Q(KeepTenpai)=%.3f vs Q(Fold)=%.3f -> chose idx=%d\n",
            res.q_r3[0],
            res.q_r3[1],
            res.base.best_idx
        );

        // 4. Critique C3.2 negative test: with live_wall == 2 (2 draws left!), MUST NOT collapse to static Ryukyoku!
        //    Instead uses Oorasu continuation value cont_base = 0.5*cur_u(0.0) + 0.5*q_base (-0.075 vs +0.175).
        oo.live_wall = 2U;
        const float q_base_cont[2] = {-0.15F, 0.35F};
        const auto res2 = eng.eval_rung3_oorasu_direct(oo, di, q_base_cont, prior, desc, 2, cfg);
        EXPECT_NEAR(res2.q_r3[0], -0.075F, 1e-5F);
        EXPECT_NEAR(res2.q_r3[1], 0.175F, 1e-5F);
        EXPECT_EQ(res2.base.best_idx, 1);
    }

    // 5. Critique C3.1 Exact Joint Tenpai Histogram vs Independent Marginals:
    //    Half of worlds have {opp0, opp1} BOTH tenpai (mask=0b011 -> hero+2 opps = +1000 each -> 24000 < 25000 -> 3rd = 0.0);
    //    Half of worlds have NEITHER tenpai (mask=0b000 -> hero solo tenpai = +3000 -> 26000 > 25000 -> 2nd = +0.5).
    //    Exact joint EV = 0.5 * 0.0 + 0.5 * 0.5 = 0.25!
    //    (Independent product marginals p0=p1=0.5 would give 0.25*(+0.5) + 0.5*(hero+1opp=+1500 -> 24500 -> 0.0) + 0.25*(0.0) = 0.125!)
    {
        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 23000;
        oo.scores[1] = 25000;
        oo.scores[2] = 36000;
        oo.scores[3] = 16000;
        oo.hero_seat = 0U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 0U;
        oo.disc_keeps_tenpai[0] = 1U;
        mahcu::DealInTable34 di{};
        di.world_count = 256U;
        di.tenpai_opp_worlds[0] = 128U;
        di.tenpai_opp_worlds[1] = 128U;
        di.joint_tenpai_mask_worlds[0] = 128U;  // 0b000
        di.joint_tenpai_mask_worlds[3] = 128U;  // 0b011
        std::int8_t desc[1 * 16]{};
        fill_desc(desc, 0, mahcu::token_wire_detail::kKindDiscard, 0);
        const float q_base[1] = {0.0F};
        const float prior[1] = {0.0F};
        const auto res = eng.eval_rung3_oorasu_direct(oo, di, q_base, prior, desc, 1, cfg);
        EXPECT_NEAR(res.q_r3[0], 0.25F, 1e-5F);
    }

    // 6. Critique C3.5 Live MJAI Public Ron/Tsumo Scoring (fan=0,fu=0 cache -> ZERO Yakuman explosion, ZERO ura leakage!)
    {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.current_player = 0;
        st.round.dealer = 1;  // hero is non-dealer
        st.round.round = 7;
        st.round.dora_indicators[0] = 27;  // East indicator -> South(28) is dora (not in hero hand)
        st.round.ura_dora_indicators[0] = 30;  // North indicator -> White(31) is ura-dora!
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250;
            st.round.seat_wind[p] = static_cast<mahcu::i8>((p + 3) & 3);
            st.players.is_hand_concealed[p] = true;
        }
        // Hero closed hand: 2m 3m 4m 5m 6m 7m 2p 3p 4p 6s 7s 8s + 31(White) -> wait on 31 (yakuhai 1 han, 30/40 fu -> 1000/1300 pts!)
        // Wait on 2s(19) with White triplet instead so hand is 1-han Yakuhai (White x3) + 2m3m4m 5m6m7m 2p3p4p 3s4s -> wait 2s/5s (2s=19, no dora)
        const int hh[13] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 20, 21, 31, 31};
        for (int f : hh) {
            st.players.hand[0][f]++;
            st.players.hand_with_red[0][f]++;
        }
        // Add third White via pair + Ron on White(31): wait, 13 tiles above has 31x2 + 20,21 (not tenpai).
        // Make exact 13-tile tenpai: 2m3m4m 5m6m7m 2p3p4p 6s6s 31 31 -> shanpon wait on 31(White)!
        std::memset(st.players.hand[0], 0, sizeof(st.players.hand[0]));
        std::memset(st.players.hand_with_red[0], 0, sizeof(st.players.hand_with_red[0]));
        const int hh2[13] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 23, 23, 31, 31};
        for (int f : hh2) {
            st.players.hand[0][f]++;
            st.players.hand_with_red[0][f]++;
        }
        st.round.target = 31;  // seat 2 discarded White(31)!
        st.round.last_player = 2;
        st.legal_action_mask[mahcu::kActionRon] = 1U;
        // Simulate live MJAI state: cached fan/fu are 0! (Old buggy code called yaku_score(1, 0, false) = 8000 Yakuman!)
        st.players.fan[0][0] = 0;
        st.players.fu[0][0] = 0;

        hydra3::v72::V72OorasuState oo1{};
        float r1[4]{}, c1[37]{}, r2[4]{}, c2[37]{};
        hydra3::v72::v72_extract_public_search_state(st, tbl.view, oo1, r1, c1);
        // Mutate secret ura-dora to 22 (6s=23 becomes ura-dora x2!): public oo.ron_pts MUST NOT change!
        st.round.ura_dora_indicators[0] = 22;
        st.players.riichi[0] = true;  // even under riichi, ura-dora is HIDDEN until after Ron!
        hydra3::v72::V72OorasuState oo_rii1{}, oo_rii2{};
        hydra3::v72::v72_extract_public_search_state(st, tbl.view, oo_rii1, r1, c1);
        st.round.ura_dora_indicators[0] = 0;  // 2m ura-dora instead
        hydra3::v72::v72_extract_public_search_state(st, tbl.view, oo_rii2, r2, c2);

        // Non-riichi 1-han Yakuhai Ron (40 fu closed ron -> 1300 pts; NEVER 8000 Yakuman!)
        EXPECT_EQ(oo1.can_ron, 1U);
        EXPECT_GT(oo1.ron_pts, 0);
        EXPECT_LT(oo1.ron_pts, 3000);
        // Under riichi, mutating ura_dora_indicators MUST have ZERO effect on public ron_pts!
        EXPECT_EQ(oo_rii1.ron_pts, oo_rii2.ron_pts);
        EXPECT_LT(oo_rii1.ron_pts, 6000);
        std::printf(
            "[Critique C3.5 Live MJAI Public Scoring] 1-han ron_pts=%d | riichi_public_ron=%d "
            "(ura_invariant)\n",
            oo1.ron_pts,
            oo_rii1.ron_pts
        );
    }
}

TEST(V72SearchR34, Rung3DealInAndRung4PairedCrnGumbelHalvingFullModels) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72710}, false);
    batch.reset();
    batch.self_play(18);
    mahcu::State root_state{};
    batch.download_states(&root_state);

    // Full production v7.2 stack: 50.4M Actor + 50.0M PrivQCritic + 4.74M B-Net + 13.7M v7.2-Fast!
    const auto acfg = hydra3::v72::v72_actor_54m_config();
    const auto qcfg = hydra3::v72::v72_priv_qcritic_config();
    const hydra3::v72::BNetV72Config bcfg{};
    const auto fcfg = hydra3::v72::v72_fast_12m_config();

    hydra3::v72::V72ModelParams actor, privq, fast;
    actor.allocate_and_init(acfg, std::uint64_t{72711}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72712}, false);
    fast.allocate_and_init(fcfg, std::uint64_t{72713}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72714});

    constexpr int K = 256;
    constexpr int L = 256;
    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, fcfg, tbl, K, L);

    // 1. Rung-3: B-Net K=256 + 1-ply PrivQ + Analytical 34-Tile Deal-In + Oorasu
    hydra3::v72::V72SearchR34Config c3{};
    c3.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
    c3.num_worlds = K;
    c3.voi_skip_prob = 1.1F;  // disable VoI skip for deterministic benchmark
    c3.rng_seed = std::uint64_t{72720};
    (void)eng.search_state(actor, &privq, &bnet, &fast, root_state, c3);  // warmup
    const auto t3a = std::chrono::steady_clock::now();
    const auto r3 = eng.search_state(actor, &privq, &bnet, &fast, root_state, c3);
    const double ms_r3 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3a).count();
    EXPECT_EQ(r3.dealin34.world_count, static_cast<std::uint32_t>(K));
    for (int f = 0; f < 34; ++f) {
        EXPECT_GE(r3.dealin34.deal_in_prob[f], 0.0F);
        EXPECT_LE(r3.dealin34.deal_in_prob[f], 1.0001F);
    }
    EXPECT_GE(r3.base.jensen_gap, -1e-5F);

    // Verify zero conservation errors on public unseen tiles (opp1+opp2+opp3+unseen_wall == 136-vis)
    hydra3::v72::V72OorasuState oo{};
    float rows4[4]{};
    float cols37[37]{};
    hydra3::v72::v72_extract_public_search_state(root_state, tbl.view, oo, rows4, cols37);
    std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
    ASSERT_EQ(
        cudaMemcpy(hw.data(), eng.last_worlds_dev(), hw.size(), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    int cons_errs = 0;
    for (int k = 0; k < K; ++k) {
        const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
        for (int z = 0; z < 4; ++z) {
            int rs = 0;
            for (int f = 0; f < 37; ++f) {
                rs += static_cast<int>(w[z * 37 + f]);
            }
            if (rs != static_cast<int>(rows4[z] + 0.5F)) {
                ++cons_errs;
            }
        }
        for (int f = 0; f < 37; ++f) {
            const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
            if (cs != static_cast<int>(cols37[f] + 0.5F)) {
                ++cons_errs;
            }
        }
    }
    EXPECT_EQ(cons_errs, 0);

    // 2. Rung-4: Depth-4 v7.2-Fast Paired-CRN Sequential Gumbel Halving (8 -> 4 -> 2, 256 lanes)
    //    with Critique C4 (surv-only final selection, signed SPARTA z, disjoint slices) & Sec-10 Control Variate!
    hydra3::v72::V72SearchR34Config c4 = c3;
    c4.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    c4.max_rollout_lanes = L;
    c4.init_shortlist = 8;
    c4.rollout_depth = 4;
    c4.use_control_variate = true;
    c4.sparta_z = 999.0F;  // force full Sequential Halving rounds for timing
    (void)eng.search_state(actor, &privq, &bnet, &fast, root_state, c4);  // steady-state warmup
    const auto t4a = std::chrono::steady_clock::now();
    const auto r4 = eng.search_state(actor, &privq, &bnet, &fast, root_state, c4);
    const double ms_r4 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t4a).count();
    EXPECT_GE(r4.rounds_run, 1);
    EXPECT_GE(r4.total_rollout_plies, 4);
    EXPECT_TRUE(std::isfinite(r4.sparta_z_top2));
    EXPECT_TRUE(std::isfinite(r4.sparta_z_vs_prior));
    float sp = 0.0F;
    int nonzero_sigma = 0;
    for (int i = 0; i < r4.base.num_actions; ++i) {
        EXPECT_TRUE(std::isfinite(r4.base.sigma_star[i]));
        sp += r4.base.sigma_star[i];
        if (r4.base.sigma_star[i] > 1.0e-7F) {
            ++nonzero_sigma;
        }
    }
    EXPECT_NEAR(sp, 1.0F, 1e-4F);
    // Critique C4: final selection MUST be strictly over surviving halving actions (<= 2 survivors after full halving!)
    if (r4.base.num_actions > 2) {
        EXPECT_LE(nonzero_sigma, 2);
    }
    EXPECT_GT(r4.base.sigma_star[r4.base.best_idx], 0.0F);

    // Sec 10: also verify non-CV mode runs cleanly with identical support
    auto c4_nocv = c4;
    c4_nocv.use_control_variate = false;
    const auto r4_nocv = eng.search_state(actor, &privq, &bnet, &fast, root_state, c4_nocv);
    EXPECT_TRUE(std::isfinite(r4_nocv.base.v_god));
    EXPECT_GE(r4_nocv.rounds_run, 1);
    std::printf(
        "[v7.2 Rung-3 vs Rung-4 FULL STACK (54M+50M+BNet+12MFast) A=%d] "
        "Rung3(K=%d)=%.2f ms | Rung4(D=%d,L=%d,rounds=%d,plies=%d)=%.2f ms | cons_errs=%d\n",
        r4.base.num_actions,
        K,
        ms_r3,
        c4.rollout_depth,
        L,
        r4.rounds_run,
        r4.total_rollout_plies,
        ms_r4,
        cons_errs
    );
}

TEST(V72SearchR34, EvalV72SearchRung3PairedCrnSmoke) {
    hydra3::v72::V72EvalConfig ec{};
    ec.cand_ckpt = "__synthetic__";
    ec.opp_ckpt = "__synthetic__";
    ec.cand_arch = "fast12m";
    ec.opp_type = "v72";
    ec.opp_arch = "fast12m";
    ec.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    ec.games = 4;  // 1 symmetric 4-seat CRN quad!
    ec.batch_games = 4;
    ec.search_rung = 3;
    ec.cand_privq_ckpt = "__synthetic__";
    ec.cand_bnet_ckpt = "__synthetic__";
    ec.search_worlds = 32;
    ec.seed = std::uint64_t{72799};

    const auto s = hydra3::v72::run_v72_paired_eval(ec);
    EXPECT_EQ(s.games_completed, 4);
    EXPECT_EQ(s.quads_completed, 1);
    EXPECT_TRUE(std::isfinite(s.mean_rank));
    EXPECT_TRUE(std::isfinite(s.mean_pt));
    std::printf(
        "[eval-v72 --search-rung 3] 4g CRN quad MR=%.3f pt=%+.2f (%.2f g/s)\n",
        s.mean_rank,
        s.mean_pt,
        s.games_per_sec
    );
}

TEST(V72SearchR34, FrontierUraDoraDpStratifiedResidualMaurerPontilAndPortfolio) {
    // 1. Exact Unrevealed Ura-Dora Generating-Function DP vs Exact Brute-Force Enumeration (d=2)
    int unseen[34]{};
    int hero_h[34]{};
    unseen[0] = 3;  // ind 1m -> dora 2m (hero has 3 copies of 2m!)
    unseen[1] = 2;  // ind 2m -> dora 3m (hero has 1 copy of 3m)
    unseen[9] = 4;  // ind 1p -> dora 2p (hero has 2 copies of 2p)
    unseen[27] = 3;  // ind E  -> dora S  (hero has 0 copies)
    hero_h[1] = 3;
    hero_h[2] = 1;
    hero_h[10] = 2;

    double dp_probs[21]{};
    hydra3::v72::v72_exact_uradora_hit_dist(unseen, hero_h, 2, dp_probs);

    // Brute-force enumerate all C(12, 2) = 66 unordered tile pairs
    std::vector<int> pool;
    for (int f = 0; f < 34; ++f) {
        for (int c = 0; c < unseen[f]; ++c) {
            pool.push_back(f);
        }
    }
    double bf_probs[21]{};
    int n_pairs = 0;
    for (std::size_t i = 0U; i < pool.size(); ++i) {
        for (std::size_t j = i + 1U; j < pool.size(); ++j) {
            const int hits = hero_h[mahcu::dora_of_indicator(pool[i])] +
                hero_h[mahcu::dora_of_indicator(pool[j])];
            bf_probs[hits] += 1.0;
            ++n_pairs;
        }
    }
    double max_ura_err = 0.0;
    for (int h = 0; h < 21; ++h) {
        max_ura_err = std::max(max_ura_err, std::fabs(dp_probs[h] - bf_probs[h] / n_pairs));
    }
    EXPECT_LT(max_ura_err, 1.0e-12);

    // 2. Theorem F6 Finite-Population Unbiasedness of Two-Phase Stratified Paired-Residual Estimator
    //    N=6 worlds: stratum 1 (indices 0,1,2 -> N1=3), stratum 0 (indices 3,4,5 -> N0=3).
    //    Sample 1 from stratum 1 and 1 from stratum 0; average over all 3*3=9 pairs == exact mean(G)!
    const double c_all[6] = {0.1, 0.2, 0.4, -0.1, -0.2, 0.0};
    const double g_all[6] = {0.15, 0.35, 0.90, -0.05, -0.22, 0.04};
    const int strat[6] = {1, 1, 1, 0, 0, 0};
    double true_mean_g = 0.0;
    for (double v : g_all) {
        true_mean_g += v / 6.0;
    }
    double avg_est = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 3; j < 6; ++j) {
            const int sidx[2] = {i, j};
            const double sg[2] = {g_all[i], g_all[j]};
            avg_est += hydra3::v72::v72_stratified_residual_mean(c_all, 6, strat, 2, sidx, sg, 2);
        }
    }
    avg_est /= 9.0;
    EXPECT_NEAR(avg_est, true_mean_g, 1.0e-12);

    // 3. Maurer-Pontil Empirical Bernstein LCB: clearly positive signal yields LCB > 0, noisy zero < 0
    std::vector<double> pos_d(64U, 0.60);
    std::vector<double> zero_d(64U, 0.0);
    for (std::size_t i = 0U; i < 64U; ++i) {
        zero_d[i] = ((i & 1U) == 0U) ? 0.5 : -0.5;
    }
    EXPECT_GT(hydra3::v72::v72_maurer_pontil_eb_lower(pos_d.data(), 64, 2.2, 0.05), 0.25);
    EXPECT_LT(hydra3::v72::v72_maurer_pontil_eb_lower(zero_d.data(), 64, 2.2, 0.05), -0.15);

    // 4. Full Rung-4 Stratified + Confirmation + Continuation Portfolio + Arena Mode Smoke
    mahcu::TableSet tables{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tables, err)) << err;
    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq, fast;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, 72560ULL, false);
    privq.allocate_and_init(qcfg, 72561ULL, false);
    bnet.allocate_and_init(bcfg, 72562ULL);
    fast.allocate_and_init(acfg, 72563ULL, false);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables.view, ecfg, 1, 72564ULL, false);
    batch.reset();
    mahcu::State st{};
    batch.download_states(&st);

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tables, 32, 64);
    hydra3::v72::V72SearchR34Config scfg{};
    scfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    scfg.num_worlds = 16;
    scfg.screen_worlds = 32;
    scfg.confirm_worlds = 8;
    scfg.rollout_depth = 2;
    scfg.init_shortlist = 4;
    scfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    scfg.enable_policy_portfolio = true;
    scfg.voi_skip_prob = 1.01F;  // force full Rung-4 execution
    scfg.sparta_z = 0.0F;
    const auto r = eng.search_state(actor, &privq, &bnet, &fast, st, scfg);
    EXPECT_TRUE(r.stratified_used);
    EXPECT_GE(r.best_continuation_policy, 0);
    EXPECT_LE(r.best_continuation_policy, 2);
    EXPECT_TRUE(std::isfinite(r.base.v_god));
    EXPECT_LE(std::fabs(r.sparta_z_vs_prior), 20.001F);
    EXPECT_TRUE(std::isfinite(r.confirm_eb_lower));
    std::printf(
        "[Frontier Search R4] ura_err=%.2e strat_ok=%d pol=%d confirm_k=%d welch_lcb=%+.3f\n",
        max_ura_err,
        r.stratified_used ? 1 : 0,
        r.best_continuation_policy,
        r.confirm_worlds_run,
        r.confirm_eb_lower
    );
}

}  // namespace
