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

TEST(V72SearchR34, OorasuPerWorldExactUtilityDoubleRonConditionalHaiteiStratSeAndVoiSkip) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 32, 64);

    // 1. Frontier Round-1.5 EXACT South-4 Jensen's Inequality Counterexample:
    //    Scores: Leader(seat 0)=37,000, Hydra(seat 1)=30,000, Third(seat 2)=23,000, Fourth(seat 3)=10,000.
    //    World 0: seat 0 Rons 1p (face 9) for 3,900 -> Hydra=26,100 (2nd = +50 PL120).
    //    World 1: seat 0 Rons 1p (face 9) for 8,000 -> Hydra=22,000 (3rd = -10 PL120).
    //    Average payment is 5,950 (naive point-averaging yields 24,050 -> 2nd = +50 PL120!),
    //    whereas exact per-world utility averaging MUST yield (+50 + (-10)) / 2 = +20.0 PL120!
    {
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72801ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 7;  // South-4 Oorasu
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.score[0] = 370;  // 37,000
            s.round.score[1] = 300;  // 30,000 (Hydra)
            s.round.score[2] = 230;  // 23,000
            s.round.score[3] = 100;  // 10,000
            for (int p = 0; p < 4; ++p) {
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - s.round.dealer + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.discard_counts[p] = 0;
                s.players.furiten_by_discard[p] = false;
                s.players.furiten_by_pass[p] = false;
                s.players.is_hand_concealed[p] = true;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    s.players.hand[p][f] = 0;
                    s.players.can_win[p][f] = false;
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    s.players.hand_with_red[p][f] = 0;
                }
            }
            s.current_player = 1;
            s.round.dora_indicators[0] = 2;  // 3m indicator -> 4m (face 3) is dora!
            s.round.n_kan_doras = 0;
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                s.round.dora_indicators[d] = -1;
            }
        }
        auto set_hand34 = [](mahcu::State& s, int p, const std::vector<int>& tiles) {
            for (int f : tiles) {
                s.players.hand[p][f] += 1;
                s.players.hand_with_red[p][f] += 1;
            }
        };
        // World 0: seat 0 holds Pinfu + 2 dora (4m x2), waiting on 1p/4p -> exact 3,900 on 1p!
        set_hand34(sts[0], 0, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[0][9] = true;
        sts[0].players.can_win[0][12] = true;
        // World 1: seat 0 holds Pinfu + 4 dora (4m x4), waiting on 1p/4p -> exact 8,000 on 1p!
        set_hand34(sts[1], 0, {3, 3, 1, 2, 3, 2, 3, 4, 23, 24, 25, 10, 11});
        sts[1].players.can_win[0][9] = true;
        sts[1].players.can_win[0][12] = true;
        // Give seats 1, 2, 3 valid non-tenpai dummy hands so can_win_mask is 0 for them.
        for (int k = 0; k < 2; ++k) {
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                1,
                {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28}
            );
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                2,
                {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31}
            );
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                3,
                {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33}
            );
        }
        wb.upload_states_async(sts.data(), 2);
        // Refresh fast device wait masks via inject_belief_worlds OR direct table recompute:
        // upload_states initializes fast batch with exact can_win_mask for all 4 seats!
        mahcu::DealInTable34* d_di = nullptr;
        ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
        const auto pv =
            hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::ArenaPlackettLuce, 8.5F);
        mahcu::OorasuDealInSpec oo_spec{};
        oo_spec.enabled = true;
        for (int r = 0; r < 4; ++r) {
            oo_spec.payoff[r] = pv.u[r];
        }
        wb.compute_analytical_dealin_table_async(1, 2, d_di, nullptr, &oo_spec);
        mahcu::DealInTable34 h_di{};
        ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
        (void)cudaFree(d_di);

        EXPECT_EQ(h_di.oorasu_per_world_valid, 1U);
        EXPECT_NEAR(h_di.deal_in_prob[9], 1.0F, 1e-5F);
        EXPECT_NEAR(h_di.expected_ron_pts[9], 5950.0F, 1.0F);
        EXPECT_EQ(h_di.oorasu_ron_term_worlds[9], 2U);
        EXPECT_EQ(h_di.oorasu_ron_cont_worlds[9], 0U);

        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 37000;
        oo.scores[1] = 30000;
        oo.scores[2] = 23000;
        oo.scores[3] = 10000;
        oo.hero_seat = 1U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 10U;
        hydra3::v72::V72SearchR34Config cfg{};
        cfg.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
        cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
        cfg.oorasu_tau = 0.0F;
        std::int8_t desc[16]{};
        fill_desc(desc, 9, mahcu::token_wire_detail::kKindDiscard, 9);
        const float qb[1] = {0.0F};
        const float pr[1] = {0.0F};
        const auto res = eng.eval_rung3_oorasu_direct(oo, h_di, qb, pr, desc, 1, cfg);
        // ArenaPlackettLuce payoff vec is {1.0, 0.6, 0.0, -1.2} = 1.2 * s_raw + 0.1, so
        // exact PL120 = (u_arena - 0.1) * 100.0: 2nd=+50, 3rd=-10 -> 50/50 avg = +20.00 PL120
        // (whereas buggy avg-points 5,950 stays 2nd -> +50.00 PL120, a 30 PL120 Jensen error!).
        const float exact_u = 0.5F * (pv.u[1] + pv.u[2]);
        const float pl120 = (res.q_r3[0] - 0.1F) * 100.0F;
        EXPECT_NEAR(res.q_r3[0], exact_u, 1.0e-5F);
        EXPECT_NEAR(pl120, 20.0F, 1.0e-2F);
        std::printf(
            "[Oorasu Jensen Fix] E[pts]=%.0f exact per-world u=%.3f PL120=%+.2f (expected +20.00, "
            "old buggy +50.00)\n",
            h_di.expected_ron_pts[9],
            res.q_r3[0],
            pl120
        );
    }

    // 2. Simultaneous Double-Ron Exact Score Transfer + Conditional Haitei Test:
    //    World 0: BOTH seat 0 (30k) AND seat 2 (22k) wait on 1p for 3,900 -> double-Ron (-7,800)
    //             drops Hydra (seat 1, 30k) to 22,200 < seat 2 (25,900) => 3rd (-10 PL120),
    //             whereas single-Ron would leave Hydra at 26,100 => 2nd (+50 PL120)!
    //    World 1: All 3 opponents NOTEN (mask=0) -> conditioned on NO Ron on 1p at Haitei,
    //             cond_no_ron_tenpai_mask_worlds[9] MUST have 100% weight on mask=0 (0 on mask=5)!
    {
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72802ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 7;
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.score[0] = 300;
            s.round.score[1] = 300;
            s.round.score[2] = 220;
            s.round.score[3] = 180;
            for (int p = 0; p < 4; ++p) {
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - s.round.dealer + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.discard_counts[p] = 0;
                s.players.furiten_by_discard[p] = false;
                s.players.furiten_by_pass[p] = false;
                s.players.is_hand_concealed[p] = true;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    s.players.hand[p][f] = 0;
                    s.players.can_win[p][f] = false;
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    s.players.hand_with_red[p][f] = 0;
                }
            }
            s.current_player = 1;
            s.round.dora_indicators[0] = 2;  // 4m is dora
            s.round.n_kan_doras = 0;
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                s.round.dora_indicators[d] = -1;
            }
        }
        auto set_hand34 = [](mahcu::State& s, int p, const std::vector<int>& tiles) {
            for (int f : tiles) {
                s.players.hand[p][f] += 1;
                s.players.hand_with_red[p][f] += 1;
            }
        };
        // World 0: BOTH seat 0 and seat 2 hold Pinfu + 2 dora (4m x2) waiting on 1p -> 3,900 each!
        set_hand34(sts[0], 0, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[0][9] = true;
        sts[0].players.can_win[0][12] = true;
        set_hand34(sts[0], 2, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[2][9] = true;
        sts[0].players.can_win[2][12] = true;
        set_hand34(sts[0], 1, {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28});
        set_hand34(sts[0], 3, {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33});
        // World 1: ALL 3 opponents NOTEN!
        set_hand34(sts[1], 0, {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31});
        set_hand34(sts[1], 1, {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28});
        set_hand34(sts[1], 2, {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31});
        set_hand34(sts[1], 3, {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33});
        wb.upload_states_async(sts.data(), 2);

        mahcu::DealInTable34* d_di = nullptr;
        ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
        const auto pl_raw = hydra3::v72::v72_plackett_luce_raw_scores();
        mahcu::OorasuDealInSpec oo_spec{};
        oo_spec.enabled = true;
        for (int r = 0; r < 4; ++r) {
            oo_spec.payoff[r] = pl_raw.u[r];
        }
        wb.compute_analytical_dealin_table_async(1, 2, d_di, nullptr, &oo_spec);
        mahcu::DealInTable34 h_di{};
        ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
        (void)cudaFree(d_di);

        // World 0 double-Ron: seat 0 (rel=2, bit 2) & seat 2 (rel=0, bit 0) => mask = 5!
        EXPECT_EQ(h_di.joint_tenpai_mask_worlds[5], 1U);
        EXPECT_EQ(h_di.joint_tenpai_mask_worlds[0], 1U);
        EXPECT_EQ(h_di.cond_no_ron_tenpai_mask_worlds[9][5], 0U);
        EXPECT_EQ(h_di.cond_no_ron_tenpai_mask_worlds[9][0], 1U);
        EXPECT_EQ(h_di.oorasu_ron_term_worlds[9], 1U);
        // Raw PL120 = s_raw * 120 = {+90, +50, -10, -130}: double-Ron drops Hydra to 3rd (-10)!
        EXPECT_NEAR(h_di.oorasu_ron_term_util_sum[9] * 120.0F, -10.0F, 1.0e-2F);
    }

    // 3. Stratified Paired SE Exact Limits (c=0 -> Neyman SE; mh==nh -> positive superpop SE!)
    {
        const double c_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const double g_vals[8] = {1.0, 2.0, 3.0, 4.0, 0.1, 0.2, 0.3, 0.4};
        const int strat[8] = {1, 1, 1, 1, 0, 0, 0, 0};
        const int s_sub[4] = {0, 2, 4, 6};
        const double g_sub[4] = {1.0, 3.0, 0.1, 0.3};
        // Stratum 1: nh=4, mh=2, g={1,3} -> s2=2.0; Stratum 0: nh=4, mh=2, g={0.1,0.3} -> s2=0.02
        // Exact Neyman SE = sqrt(0.25*(2.0/2) + 0.25*(0.02/2)) = sqrt(0.2525)
        const double se_ney =
            hydra3::v72::v72_stratified_paired_se(c_zero, 8, strat, 2, s_sub, g_sub, 4);
        EXPECT_NEAR(se_ney, std::sqrt(0.2525), 1.0e-12);

        // Full rollout (mh == nh): SE MUST stay strictly positive (superpopulation SE, never 0!)
        const int s_all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const double se_full =
            hydra3::v72::v72_stratified_paired_se(g_vals, 8, strat, 2, s_all, g_vals, 8);
        EXPECT_GT(se_full, 0.10);

        // Strongly correlated control variate strictly shrinks subsampling SE vs c=0!
        const double se_cv =
            hydra3::v72::v72_stratified_paired_se(g_vals, 8, strat, 2, s_sub, g_sub, 4);
        EXPECT_LT(se_cv, se_ney);
    }

    // 4. High-Confidence VoI Shortcut MUST return exact 0-ply Actor decision (zero unconfirmed 1-ply override)
    {
        hydra3::v72::V72ModelParams actor, privq, fast;
        hydra3::v72::BNetV72Params bnet;
        actor.allocate_and_init(acfg, 72810ULL, false);
        privq.allocate_and_init(qcfg, 72811ULL, false);
        bnet.allocate_and_init(bcfg, 72812ULL);
        fast.allocate_and_init(acfg, 72813ULL, false);

        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch batch(tbl.view, ecfg, 1, 72814ULL, false);
        batch.reset();
        mahcu::State st{};
        batch.download_states(&st);

        hydra3::v72::V72SearchR34Config c0{};
        c0.rung = hydra3::v72::V72Rung::Rung0;
        const auto r0 = eng.search_state(actor, &privq, &bnet, &fast, st, c0);

        hydra3::v72::V72SearchR34Config c4_skip{};
        c4_skip.rung = hydra3::v72::V72Rung::Rung4FastHalving;
        c4_skip.num_worlds = 16;
        c4_skip.voi_skip_prob = 0.0F;  // force high-confidence VoI skip on non-Oorasu move!
        const auto r4s = eng.search_state(actor, &privq, &bnet, &fast, st, c4_skip);

        EXPECT_TRUE(r4s.voi_skipped);
        EXPECT_EQ(r4s.base.best_idx, r0.base.best_idx);
        EXPECT_EQ(r4s.base.best_mahcu_action, r0.base.best_mahcu_action);
        for (int i = 0; i < r0.base.num_actions; ++i) {
            EXPECT_NEAR(r4s.base.sigma_star[i], r0.base.sigma_star[i], 1.0e-6F);
        }
    }
}

TEST(V72SearchR34, P03InjectRebuildsHeroWinCacheZeroUraLeak) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Construct two identical public Hero-Riichi Tsumo states whose ONLY difference is the
    // hidden root ura-dora indicator & stale root fan/fu cache (0 ura vs 4 ura!).
    // After injecting identical sampled wall bags & world seeds, both worlds MUST produce
    // bit-identical Hero fan/fu caches AND bit-identical post-Tsumo settlement scores!
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72850ULL, false);
    wb.reset();
    std::vector<mahcu::State> sts(2);
    wb.download_states(sts.data());

    // Hero = seat 0 (dealer), 14-tile Riichi Tsumo hand:
    //   1m 1m 2m 3m 4m 2p 3p 4p 2s 3s 4s 6s 7s 8s (last_draw = 8s = face 25)
    //   Omote dora indicator = 9z-style: 33 (Chun -> Haku dora, 0 omote dora in hand).
    const std::vector<int> hero_hand = {0, 0, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24, 25};
    for (int k = 0; k < 2; ++k) {
        auto& s = sts[static_cast<std::size_t>(k)];
        s.round.round = 0;
        s.round.dealer = 0;
        s.round.honba = 0;
        s.round.kyotaku = 1;
        s.round.next_deck_ix = 50;
        s.round.last_deck_ix = 14;
        s.round.n_kan_doras = 0;
        s.round.dora_indicators[0] = 33;  // Chun -> dora is 31 (Haku), 0 in hero hand
        for (int i = 1; i < mahcu::kMaxDoraIndicators; ++i) {
            s.round.dora_indicators[i] = -1;
            s.round.ura_dora_indicators[i] = -1;
        }
        s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 33;
        s.round.last_draw = 25;  // 8s
        s.round.target = -1;
        s.round.kan_declared = 0;
        s.round.can_after_kan = 0;
        s.round.is_haitei = 0;
        s.current_player = 0;
        for (int p = 0; p < 4; ++p) {
            s.round.score[p] = 250;
            s.round.init_wind[p] = static_cast<mahcu::i8>(p);
            s.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            s.players.riichi[p] = (p == 0);
            s.players.double_riichi[p] = false;
            s.players.ippatsu[p] = false;
            s.players.meld_counts[p] = 0;
            s.players.n_kan[p] = 0;
            s.players.discard_counts[p] = 1;
            s.players.is_hand_concealed[p] = true;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                s.players.hand[p][f] = 0;
                s.players.can_win[p][f] = false;
            }
            for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                s.players.hand_with_red[p][f] = 0;
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                s.players.legal_action_mask[p][a] = 0U;
            }
        }
        for (int f : hero_hand) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
        }
        s.players.legal_action_mask[0][mahcu::kActionTsumo] = 1U;
        s.players.legal_action_mask[0][25] = 1U;
        mahcu::sync_env_mask(s);
    }
    // Deliberately inject DIFFERENT hidden root ura indicators AND stale root fan/fu caches!
    // World 0 root: ura = 32 (Hatsu -> Chun, 0 ura dora), stale fan = 3, fu = 30.
    sts[0].round.ura_dora_indicators[0] = 32;
    sts[0].round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 32;
    sts[0].players.has_yaku[0][0] = true;
    sts[0].players.fan[0][0] = 3;
    sts[0].players.fu[0][0] = 30;
    // World 1 root: ura = 8 (9m -> 1m, +2 ura dora!), stale fan = 9, fu = 20 (or 0 in live MJAI!).
    sts[1].round.ura_dora_indicators[0] = 8;
    sts[1].round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 8;
    sts[1].players.has_yaku[0][0] = false;
    sts[1].players.fan[0][0] = 0;
    sts[1].players.fu[0][0] = 0;
    wb.upload_states_async(sts.data(), 2);

    // Inject IDENTICAL wall bag (filled solely with 8 = 9m so sampled ura MUST be 9m -> 1m x2!)
    // and identical world seed for both lanes 0 and 1!
    std::vector<std::uint8_t> h_oh(2U * 3U * 34U, 0U);
    std::vector<std::uint8_t> h_oa(2U * 3U * 3U, 0U);
    std::vector<std::uint8_t> h_wb(2U * 34U, 0U);
    std::vector<std::uint8_t> h_wa(2U * 3U, 0U);
    for (int k = 0; k < 2; ++k) {
        // Put 13 tiles in each opponent hand (arbitrary non-winning) and fill unseen deck slots
        // with face 8 (9m) so whichever tile lands in deck[8] (ura_0) is deterministically 9m!
        for (int r = 0; r < 3; ++r) {
            h_oh[(static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(r)) * 34U + 30U] =
                13U;
        }
        // max_slots = (50 + 1) - 1 = 50 slots; supply 50 copies of face 8 (9m -> dora 1m!).
        h_wb[static_cast<std::size_t>(k) * 34U + 8U] = 50U;
    }
    const std::uint64_t h_seeds[2] = {0xCAFEBABE1234ULL, 0xCAFEBABE1234ULL};
    std::uint8_t *d_oh = nullptr, *d_oa = nullptr, *d_wb = nullptr, *d_wa = nullptr;
    std::uint64_t* d_seeds = nullptr;
    ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wb, h_wb.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wa, h_wa.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_seeds, sizeof(h_seeds)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wb, h_wb.data(), h_wb.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wa, h_wa.data(), h_wa.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_seeds, h_seeds, sizeof(h_seeds), cudaMemcpyHostToDevice), cudaSuccess);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_oh;
    iv.opp_aka_3x3 = d_oa;
    iv.wall_bag_34 = d_wb;
    iv.wall_aka_3 = d_wa;
    iv.world_seeds = d_seeds;
    iv.hero_seat = 0;
    iv.num_worlds = 2;
    wb.inject_belief_worlds_async(iv, nullptr);

    std::vector<mahcu::State> post_inj(2);
    wb.download_states(post_inj.data());

    // Exact yaku: Riichi (1) + Menzen Tsumo (1) + Pinfu (1) + Sanshoku 234 (2) + Ura 1m x2 (2) = 7 han, 20 fu!
    EXPECT_TRUE(post_inj[0].players.has_yaku[0][0]);
    EXPECT_TRUE(post_inj[1].players.has_yaku[0][0]);
    EXPECT_EQ(post_inj[0].players.fan[0][0], post_inj[1].players.fan[0][0]);
    EXPECT_EQ(post_inj[0].players.fu[0][0], post_inj[1].players.fu[0][0]);
    EXPECT_EQ(post_inj[0].players.fan[0][0], 7);
    EXPECT_EQ(post_inj[0].players.fu[0][0], 20);

    // Step immediate Tsumo in both worlds -> MUST produce bit-identical haneman scores!
    const mahcu::i32 acts[2] = {mahcu::kActionTsumo, mahcu::kActionTsumo};
    wb.step(acts);
    std::vector<mahcu::State> post_win(2);
    wb.download_states(post_win.data());
    for (int p = 0; p < 4; ++p) {
        EXPECT_EQ(post_win[0].round.score[p], post_win[1].round.score[p]);
    }
    // Dealer Haneman Tsumo (6,000 all = +18,000) + 1 kyotaku (+1,000) => 25,000 + 19,000 = 44,000 (440)!
    EXPECT_EQ(post_win[0].round.score[0], 440);

    (void)cudaFree(d_oh);
    (void)cudaFree(d_oa);
    (void)cudaFree(d_wb);
    (void)cudaFree(d_wa);
    (void)cudaFree(d_seeds);
}

TEST(V72SearchR34, PublicRiichiPassFuritenReconstructedInInjectedWorlds) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Hero = seat 1.
    //   Seat 2 (rel 0): accepted Riichi, action_history shows seat 2 declared Riichi then seat 3
    //                   discarded 1p (face 9) AFTER that Riichi -> permanent public riichi pass-furiten!
    //   Seat 0 (rel 2): NOT in Riichi, root state had hidden furiten_by_pass = true -> MUST be cleared!
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72851ULL, false);
    wb.reset();
    mahcu::State s{};
    wb.download_states(&s);
    s.current_player = 1;
    s.round.target = -1;
    s.round.round_step = 3;
    // action_history layout: [0][step] = actor, [1][step] = action, [2][step] = tsumogiri
    s.round.action_history[0][0] = 2;
    s.round.action_history[1][0] = mahcu::kActionRiichi;
    s.round.action_history[2][0] = -1;
    s.round.action_history[0][1] = 2;
    s.round.action_history[1][1] = 27;  // riichi declaration discard (East)
    s.round.action_history[2][1] = 0;
    s.round.action_history[0][2] = 3;
    s.round.action_history[1][2] = 9;  // post-riichi discard of 1p (face 9) by seat 3!
    s.round.action_history[2][2] = 0;
    for (int p = 0; p < 4; ++p) {
        s.players.riichi[p] = (p == 2);
        s.players.furiten_by_discard[p] = false;
        s.players.furiten_by_pass[p] = (p == 0);  // seat 0 has hidden non-riichi pass-furiten!
        s.players.meld_counts[p] = 0;
        s.players.discard_counts[p] = 0;
        s.players.is_hand_concealed[p] = true;
    }
    wb.upload_states_async(&s, 1);

    // Inject identical tenpai hand waiting on 1p (9) & 4p (12) into BOTH seat 2 (rel 0) and seat 0 (rel 2)!
    const std::vector<int> tenpai_1p4p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
    std::vector<std::uint8_t> h_oh(3U * 34U, 0U);
    std::vector<std::uint8_t> h_oa(3U * 3U, 0U);
    for (int f : tenpai_1p4p) {
        h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = seat 2 (Riichi!)
        h_oh[2U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 2 = seat 0 (Non-Riichi!)
    }
    h_oh[1U * 34U + 30U] = 13U;  // rel 1 = seat 3 (noten)

    std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
    ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_oh;
    iv.opp_aka_3x3 = d_oa;
    iv.hero_seat = 1;
    iv.num_worlds = 1;
    wb.inject_belief_worlds_async(iv, nullptr);

    mahcu::State post{};
    wb.download_states(&post);
    EXPECT_TRUE(post.players.furiten_by_pass[2]);  // public permanent riichi pass-furiten restored!
    EXPECT_FALSE(post.players.furiten_by_pass[0]);  // hidden non-riichi pass-furiten cleared!

    mahcu::DealInTable34* d_di = nullptr;
    ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
    wb.compute_analytical_dealin_table_async(1, 1, d_di, nullptr, nullptr);
    mahcu::DealInTable34 h_di{};
    ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
    // Seat 2 (rel 0) is furiten -> opp_ron_prob[9][0] == 0! Seat 0 (rel 2) is NOT furiten -> 1!
    EXPECT_FLOAT_EQ(h_di.opp_ron_prob[9][0], 0.0F);
    EXPECT_FLOAT_EQ(h_di.opp_ron_prob[9][2], 1.0F);

    (void)cudaFree(d_oh);
    (void)cudaFree(d_oa);
    (void)cudaFree(d_di);
}

TEST(V72SearchR34, Bug2BPartialInvalidRiichiWorldsCompacted) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Construct an exact 136-tile state where all 3 opponents have declared Riichi and the
    // unseen wall bag is empty (row_sums = {4, 1, 1, 0}) with 6 unseen tiles {27x3, 28x2, 0x1}.
    // Because all 3 opponents are in Riichi and wall == 0, no repair swaps exist:
    //   - opp1 (1 tile, mc=4) & opp2 (1 tile, mc=4) are always valid tenpai;
    //   - opp0 (4 tiles of 6) is valid tenpai on 6/15 = 40% of samples and invalid on 60%!
    // Over K=64 worlds, 0 < riichi_invalid_worlds < K holds deterministically, and Bug 2B
    // compaction MUST forward K_eff = K - riichi_invalid_worlds into dealin34 and override_diag.
    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.round = 0;
    st.round.dealer = 0;
    st.round.next_deck_ix = 13;
    st.round.last_deck_ix = 14;
    st.round.n_kan_doras = 0;
    for (int p = 0; p < 4; ++p) {
        st.round.score[p] = 250;
        st.round.init_wind[p] = static_cast<mahcu::i8>(p);
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.riichi[p] = (p != 0);
        st.players.is_hand_concealed[p] = (p == 0);
        st.players.meld_counts[p] = 0;
        st.players.discard_counts[p] = 0;
    }
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        st.round.dora_indicators[d] = -1;
        st.round.ura_dora_indicators[d] = -1;
    }

    int rem[37]{};
    for (int f = 0; f < 37; ++f) {
        rem[f] = (f >= 34) ? 1 : ((f == 4 || f == 13 || f == 22) ? 3 : 4);
    }
    auto add_pon = [&](int p, int face) {
        const int slot = static_cast<int>(st.players.meld_counts[p]);
        st.players.melds[p][slot] = mahcu::meld_make(mahcu::kActionPon, face, 1);
        st.players.meld_counts[p] = static_cast<mahcu::i8>(slot + 1);
        rem[face] -= 3;
    };
    // 3 Pons on seat 1 (hsz=4), 4 Pons on seat 2 (hsz=1), 4 Pons on seat 3 (hsz=1) -> 33 tiles.
    for (int f : {1, 2, 3}) {
        add_pon(1, f);
    }
    for (int f : {5, 6, 7, 10}) {
        add_pon(2, f);
    }
    for (int f : {11, 12, 14, 15}) {
        add_pon(3, f);
    }
    // Reserve the 6 unseen tiles: 27x3, 28x2, 0x1.
    rem[27] -= 3;
    rem[28] -= 2;
    rem[0] -= 1;

    // Place 14 tiles into Hero's hand, 1 dora indicator, and 82 tiles into the 4 rivers.
    std::vector<int> vis_pool;
    vis_pool.reserve(97U);
    for (int f = 0; f < 37; ++f) {
        for (int c = 0; c < rem[f]; ++c) {
            vis_pool.push_back(f);
        }
    }
    ASSERT_EQ(vis_pool.size(), 97U);
    for (std::size_t i = 0U; i < 14U; ++i) {
        const int t = vis_pool[i];
        st.players.hand_with_red[0][t] += 1;
        st.players.hand[0][mahcu::to_tile_type(t)] += 1;
        st.players.legal_action_mask[0][t] = 1U;
    }
    st.round.dora_indicators[0] = static_cast<mahcu::i8>(vis_pool[14]);
    st.round.deck[mahcu::kFirstDoraIndicatorIndex] = static_cast<mahcu::i8>(vis_pool[14]);
    std::size_t rpos = 15U;
    const int river_lens[4] = {21, 21, 20, 20};
    for (int p = 0; p < 4; ++p) {
        st.players.discard_counts[p] = static_cast<mahcu::i8>(river_lens[p]);
        for (int i = 0; i < river_lens[p]; ++i) {
            st.players.river[p][i] = mahcu::river_pack_discard(vis_pool[rpos++], false, false);
        }
    }
    ASSERT_EQ(rpos, vis_pool.size());
    // Valid hidden placeholder hands matching the 6 unseen tiles (never read by public search).
    for (int t : {27, 27, 27, 28}) {
        st.players.hand[1][t] += 1;
        st.players.hand_with_red[1][t] += 1;
    }
    st.players.hand[2][28] = 1;
    st.players.hand_with_red[2][28] = 1;
    st.players.hand[3][0] = 1;
    st.players.hand_with_red[3][0] = 1;
    mahcu::sync_env_mask(st);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq, fast;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, 72860ULL, false);
    privq.allocate_and_init(qcfg, 72861ULL, false);
    bnet.allocate_and_init(bcfg, 72862ULL);
    fast.allocate_and_init(acfg, 72863ULL, false);

    constexpr int K = 64;
    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, K, 128);

    hydra3::v72::V72SearchR34Config cfg{};
    cfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    cfg.num_worlds = K;
    cfg.init_shortlist = 4;
    cfg.rollout_depth = 2;
    cfg.voi_skip_prob = 1.01F;
    cfg.use_control_variate = true;
    cfg.rng_seed = 72864ULL;

    const auto r = eng.search_state(actor, &privq, &bnet, &fast, st, cfg);
    EXPECT_GT(r.base.riichi_invalid_worlds, 0);
    EXPECT_LT(r.base.riichi_invalid_worlds, K);
    const int k_eff = K - r.base.riichi_invalid_worlds;
    EXPECT_EQ(r.dealin34.world_count, static_cast<std::uint32_t>(k_eff));
    EXPECT_EQ(r.override_diag.worlds_valid, k_eff);
    EXPECT_EQ(r.override_diag.worlds_total, K);
    EXPECT_TRUE(std::isfinite(r.base.v_god));
    std::printf(
        "[Bug 2B Compaction] K=%d invalid=%d K_eff=%d dealin.world_count=%u diag.worlds_valid=%d\n",
        K,
        r.base.riichi_invalid_worlds,
        k_eff,
        r.dealin34.world_count,
        r.override_diag.worlds_valid
    );
}

TEST(V72SearchR34, Bug1AHotSteppedWinCacheAndBug1BInjectedOpponentRon) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    // 1. Bug 1A: Hot-stepped discard -> Hero Riichi Tsumo (leaves non-0xFFFF lookahead tiles in
    //    kHiMasksAndYaku + yaku_stale=1). After inject_belief_worlds_async rebuilds Hero's win
    //    cache from the sampled wall bag's ura-dora, download_states() MUST retain the rebuilt
    //    Hero fan/fu cache (7 han, 20 fu) without stale-lookahead overwrite!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72870ULL, false);
        wb.reset();
        mahcu::State st{};
        wb.download_states(&st);
        st.round.round = 0;
        st.round.dealer = 0;
        st.round.honba = 0;
        st.round.kyotaku = 1;
        st.round.next_deck_ix = 50;
        st.round.last_deck_ix = 14;
        st.round.n_kan_doras = 0;
        st.round.dora_indicators[0] = 33;  // Chun -> Haku(31) dora (0 in hero hand)
        st.round.ura_dora_indicators[0] = 32;  // root hidden ura = 0 in hero hand
        st.round.deck[mahcu::kFirstDoraIndicatorIndex] = 33;
        st.round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 32;
        st.round.deck[50] = 25;  // Seat 0 (Hero) will draw 8s (25) right after Seat 3 discards 9s!
        st.round.target = -1;
        st.round.last_draw = 26;
        st.round.kan_declared = 0;
        st.round.can_after_kan = 0;
        st.round.is_haitei = 0;
        st.current_player = 3;
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250;
            st.round.init_wind[p] = static_cast<mahcu::i8>(p);
            st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            st.players.riichi[p] = (p == 0);
            st.players.double_riichi[p] = false;
            st.players.ippatsu[p] = false;
            st.players.meld_counts[p] = 0;
            st.players.n_kan[p] = 0;
            st.players.discard_counts[p] = 1;
            st.players.is_hand_concealed[p] = true;
            st.players.furiten_by_discard[p] = false;
            st.players.furiten_by_pass[p] = false;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                st.players.hand[p][f] = 0;
                st.players.can_win[p][f] = false;
            }
            for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                st.players.hand_with_red[p][f] = 0;
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                st.players.legal_action_mask[p][a] = 0U;
            }
        }
        // Hero 13-tile Riichi hand waiting on 8s(25): 1m1m 2m3m4m 2p3p4p 2s3s4s 6s7s
        for (int f : {0, 0, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24}) {
            st.players.hand[0][f] += 1;
            st.players.hand_with_red[0][f] += 1;
        }
        st.players.can_win[0][25] = true;
        // Seat 3 holds 9s(26) + 13 non-conflicting tiles and discards 9s(26).
        for (int f : {26, 4, 6, 8, 9, 13, 15, 17, 18, 22, 27, 28, 29, 30}) {
            st.players.hand[3][f] += 1;
            st.players.hand_with_red[3][f] += 1;
        }
        for (int f : {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 27, 28}) {
            st.players.hand[1][f] += 1;
            st.players.hand_with_red[1][f] += 1;
            st.players.hand[2][f] += 1;
            st.players.hand_with_red[2][f] += 1;
        }
        st.players.legal_action_mask[3][26] = 1U;
        mahcu::sync_env_mask(st);
        wb.upload_states_async(&st, 1);

        // Hot-step Seat 3 discarding 9s(26) -> Hero draws 8s(25) with legal Tsumo!
        const mahcu::i32 disc9s = 26;
        wb.step(&disc9s);

        // Inject world with wall bag of 9m(8) -> sampled ura is 9m -> 1m x2 (+2 ura => 7 han 20 fu!)
        std::vector<std::uint8_t> h_oh(3U * 34U, 0U);
        std::vector<std::uint8_t> h_oa(3U * 3U, 0U);
        std::vector<std::uint8_t> h_wb(34U, 0U);
        std::vector<std::uint8_t> h_wa(3U, 0U);
        for (int r = 0; r < 3; ++r) {
            h_oh[static_cast<std::size_t>(r) * 34U + 30U] = 13U;
        }
        h_wb[8] = 50U;
        const std::uint64_t h_seed = 0x123456789ABCDEFULL;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr, *d_wb = nullptr, *d_wa = nullptr;
        std::uint64_t* d_seed = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_wb, h_wb.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_wa, h_wa.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_seed, sizeof(h_seed)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_wb, h_wb.data(), h_wb.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_wa, h_wa.data(), h_wa.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_seed, &h_seed, sizeof(h_seed), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.wall_bag_34 = d_wb;
        iv.wall_aka_3 = d_wa;
        iv.world_seeds = d_seed;
        iv.hero_seat = 0;
        iv.num_worlds = 1;
        wb.inject_belief_worlds_async(iv, nullptr);

        mahcu::State post_inj{};
        wb.download_states(&post_inj);
        EXPECT_EQ(post_inj.current_player, 0);
        EXPECT_EQ(post_inj.legal_action_mask[mahcu::kActionTsumo], 1U);
        EXPECT_TRUE(post_inj.players.has_yaku[0][0]);
        EXPECT_EQ(post_inj.players.fan[0][0], 7);
        EXPECT_EQ(post_inj.players.fu[0][0], 20);

        const mahcu::i32 act_tsumo = mahcu::kActionTsumo;
        wb.step(&act_tsumo);
        mahcu::State post_win{};
        wb.download_states(&post_win);
        EXPECT_EQ(post_win.round.score[0], 440);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
        (void)cudaFree(d_wb);
        (void)cudaFree(d_wa);
        (void)cudaFree(d_seed);
    }

    // 2. Bug 1B: Hero claim turn (`tgt = 1p = 9` discarded by Seat 3) with injected Opponent
    //    (Seat 1) holding a legal Ron hand on `1p`:
    //      - Lane 0 (Hero chooses Ron)  -> Double Ron! Both Hero & Seat 1 win 3,900 from Seat 3!
    //      - Lane 1 (Hero chooses Pass) -> Seat 1 Rons 3,900 from Seat 3!
    {
        mahcu::CudaBatch wb2(tbl.view, ecfg, 2, 72871ULL, false);
        wb2.reset();
        std::vector<mahcu::State> sts(2);
        wb2.download_states(sts.data());
        const std::vector<int> pinfu_dora2_1p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 0;
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.next_deck_ix = 50;
            s.round.last_deck_ix = 14;
            s.round.n_kan_doras = 0;
            s.round.dora_indicators[0] = 2;  // 3m indicator -> 4m(3) is dora!
            s.round.ura_dora_indicators[0] = 32;
            s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 2;
            s.round.target = -1;
            s.round.last_draw = 9;
            s.round.kan_declared = 0;
            s.round.can_after_kan = 0;
            s.round.is_haitei = 0;
            s.current_player = 3;
            for (int p = 0; p < 4; ++p) {
                s.round.score[p] = 250;
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - 3 + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.n_kan[p] = 0;
                s.players.discard_counts[p] = 1;
                s.players.is_hand_concealed[p] = true;
                s.players.furiten_by_discard[p] = false;
                s.players.furiten_by_pass[p] = false;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    s.players.hand[p][f] = 0;
                    s.players.can_win[p][f] = false;
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    s.players.hand_with_red[p][f] = 0;
                }
                for (int a = 0; a < mahcu::kMaxActions; ++a) {
                    s.players.legal_action_mask[p][a] = 0U;
                }
            }
            // Hero (seat 0): Pinfu + 2 dora waiting on 1p(9) / 4p(12) -> 3,900 pts!
            for (int f : pinfu_dora2_1p) {
                s.players.hand[0][f] += 1;
                s.players.hand_with_red[0][f] += 1;
            }
            s.players.can_win[0][9] = true;
            s.players.can_win[0][12] = true;
            // Pre-injection opponents (seats 1 & 2) are NOT tenpai.
            for (int f : {0, 2, 4, 6, 8, 13, 15, 17, 18, 22, 27, 29, 31}) {
                s.players.hand[1][f] += 1;
                s.players.hand_with_red[1][f] += 1;
                s.players.hand[2][f] += 1;
                s.players.hand_with_red[2][f] += 1;
            }
            // Seat 3 holds 1p(9) + 13 non-winning tiles and discards 1p(9).
            for (int f : {9, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28, 30, 32}) {
                s.players.hand[3][f] += 1;
                s.players.hand_with_red[3][f] += 1;
            }
            s.players.legal_action_mask[3][9] = 1U;
            mahcu::sync_env_mask(s);
        }
        wb2.upload_states_async(sts.data(), 2);

        // Seat 3 discards 1p(9) -> Hero (Seat 0) is offered {Ron, Pass}; Seat 1 has NO Ron yet!
        const mahcu::i32 disc1p[2] = {9, 9};
        wb2.step(disc1p);

        // Inject Seat 1 (rel=1 from Hero=0) with Pinfu + 2 dora waiting on 1p(9)!
        std::vector<std::uint8_t> h_oh(2U * 3U * 34U, 0U);
        std::vector<std::uint8_t> h_oa(2U * 3U * 3U, 0U);
        for (int k = 0; k < 2; ++k) {
            for (int f : pinfu_dora2_1p) {
                h_oh[(static_cast<std::size_t>(k) * 3U + 0U) * 34U + static_cast<std::size_t>(f)] +=
                    1U;
            }
            h_oh[(static_cast<std::size_t>(k) * 3U + 1U) * 34U + 30U] = 13U;
            h_oh[(static_cast<std::size_t>(k) * 3U + 2U) * 34U + 30U] = 13U;
        }
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.hero_seat = 0;
        iv.num_worlds = 2;
        wb2.inject_belief_worlds_async(iv, nullptr);

        std::vector<mahcu::State> after_inj(2);
        wb2.download_states(after_inj.data());
        for (int k = 0; k < 2; ++k) {
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].current_player, 0);
            EXPECT_EQ(
                after_inj[static_cast<std::size_t>(k)]
                    .players.legal_action_mask[1][mahcu::kActionRon],
                1U
            );
            EXPECT_TRUE(after_inj[static_cast<std::size_t>(k)].players.has_yaku[1][0]);
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].players.fan[1][0], 3);
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].players.fu[1][0], 30);
        }

        // Step 1: Lane 0 Hero clicks Ron, Lane 1 Hero clicks Pass -> BOTH advance to Seat 1 Ron!
        const mahcu::i32 step1[2] = {mahcu::kActionRon, mahcu::kActionPass};
        wb2.step(step1);
        std::vector<mahcu::State> after_s1(2);
        wb2.download_states(after_s1.data());
        EXPECT_EQ(after_s1[0].current_player, 1);
        EXPECT_TRUE(after_s1[0].pending_winners[0]);
        EXPECT_EQ(after_s1[0].legal_action_mask[mahcu::kActionRon], 1U);
        EXPECT_EQ(after_s1[1].current_player, 1);
        EXPECT_FALSE(after_s1[1].pending_winners[0]);
        EXPECT_EQ(after_s1[1].legal_action_mask[mahcu::kActionRon], 1U);

        // Step 2: Seat 1 clicks Ron in both lanes -> Lane 0 Double Ron, Lane 1 Seat 1 Solo Ron!
        const mahcu::i32 step2[2] = {mahcu::kActionRon, mahcu::kActionRon};
        wb2.step(step2);
        std::vector<mahcu::State> after_s2(2);
        wb2.download_states(after_s2.data());
        // Lane 0 (Double Ron): Hero +3,900, Seat 1 +3,900, Seat 3 -7,800
        EXPECT_EQ(after_s2[0].round.score[0], 289);
        EXPECT_EQ(after_s2[0].round.score[1], 289);
        EXPECT_EQ(after_s2[0].round.score[2], 250);
        EXPECT_EQ(after_s2[0].round.score[3], 172);
        // Lane 1 (Hero Pass -> Opponent Ron): Hero 0, Seat 1 +3,900, Seat 3 -3,900
        EXPECT_EQ(after_s2[1].round.score[0], 250);
        EXPECT_EQ(after_s2[1].round.score[1], 289);
        EXPECT_EQ(after_s2[1].round.score[2], 250);
        EXPECT_EQ(after_s2[1].round.score[3], 211);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }
}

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

TEST(V72SearchR34, P0SearchSelfFuritenClaimPriorityAndAnkanChankan) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    const std::vector<int> pinfu_dora2_1p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
    auto reset_clean = [](mahcu::State& s, int cur_p, int dealer) {
        s.round.round = 0;
        s.round.dealer = static_cast<mahcu::i8>(dealer);
        s.round.honba = 0;
        s.round.kyotaku = 0;
        s.round.next_deck_ix = 50;
        s.round.last_deck_ix = 14;
        s.round.n_kan_doras = 0;
        s.round.dora_indicators[0] = 2;
        s.round.ura_dora_indicators[0] = 32;
        s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 2;
        s.round.target = -1;
        s.round.last_draw = -1;
        s.round.kan_declared = 0;
        s.round.can_after_kan = 0;
        s.round.is_haitei = 0;
        s.round.round_step = 0;
        s.current_player = static_cast<mahcu::i8>(cur_p);
        for (int p = 0; p < 4; ++p) {
            s.round.score[p] = 250;
            s.round.init_wind[p] = static_cast<mahcu::i8>(p);
            s.round.seat_wind[p] = static_cast<mahcu::i8>((p - dealer + 4) & 3);
            s.players.riichi[p] = false;
            s.players.riichi_declared[p] = false;
            s.players.double_riichi[p] = false;
            s.players.ippatsu[p] = false;
            s.players.meld_counts[p] = 0;
            s.players.n_kan[p] = 0;
            s.players.discard_counts[p] = 0;
            s.players.is_hand_concealed[p] = true;
            s.players.furiten_by_discard[p] = false;
            s.players.furiten_by_pass[p] = false;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                s.players.hand[p][f] = 0;
                s.players.can_win[p][f] = false;
            }
            for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                s.players.hand_with_red[p][f] = 0;
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                s.players.legal_action_mask[p][a] = 0U;
            }
        }
    };

    // 1. P1.6 self-furiten fix: Seat 1 is in accepted Riichi waiting on 1p(9). Seat 3 discards
    //    1p(9) -> history[rstep-1] IS 1p(9), Hero (Seat 0, dist=1) is offered Ron.
    //    Seat 1 (dist=2 > 1) MUST NOT be self-furitened by the current unclaimed discard 1p(9)
    //    and MUST receive kActionRon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72930ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 3, 3);
        s.round.last_draw = 9;
        s.players.riichi[1] = true;
        // Seat 1 declared Riichi earlier on East(27); NO 1p was discarded before Seat 3's discard.
        s.round.round_step = 2;
        s.round.action_history[0][0] = 1;
        s.round.action_history[1][0] = mahcu::kActionRiichi;
        s.round.action_history[2][0] = -1;
        s.round.action_history[0][1] = 1;
        s.round.action_history[1][1] = 27;
        s.round.action_history[2][1] = 0;
        for (int f : pinfu_dora2_1p) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
        }
        s.players.can_win[0][9] = true;
        for (int f : {0, 2, 4, 6, 8, 13, 15, 17, 18, 22, 27, 29, 31}) {
            s.players.hand[1][f] += 1;
            s.players.hand_with_red[1][f] += 1;
            s.players.hand[2][f] += 1;
            s.players.hand_with_red[2][f] += 1;
        }
        for (int f : {9, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28, 30, 32}) {
            s.players.hand[3][f] += 1;
            s.players.hand_with_red[3][f] += 1;
        }
        s.players.legal_action_mask[3][9] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        const mahcu::i32 disc1p = 9;
        wb.step(&disc1p);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = Seat 1 (Riichi!)
        }
        h_oh[1U * 34U + 30U] = 13U;
        h_oh[2U * 34U + 30U] = 13U;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.hero_seat = 0;
        iv.num_worlds = 1;
        wb.inject_belief_worlds_async(iv, nullptr);

        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_EQ(post.current_player, 0);
        EXPECT_FALSE(post.players.furiten_by_pass[1]);
        EXPECT_EQ(post.players.legal_action_mask[1][mahcu::kActionRon], 1U);
        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }

    // 2. Bug 1B elapsed claim priority:
    //    (a) Hero (Seat 1, dist=2 from Seat 3) is answering Ron; Seat 0 (dist=1 < 2) already passed
    //        -> injected Seat 0 waiting on 1p MUST NOT receive kActionRon!
    //    (b) Hero (Seat 0, left_p of Seat 3) is answering Chi-only -> injected Seat 1 (Ron hand)
    //        and Seat 2 (Pon pair) MUST NOT receive Ron or Pon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72931ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());

        // Lane 0: Seat 3 discards 1p(9) -> Hero=Seat 1 (dist=2) is answering Ron; Seat 0 (dist=1) passed.
        reset_clean(sts[0], 1, 3);
        sts[0].round.last_player = 3;
        sts[0].round.target = 9;
        for (int f : pinfu_dora2_1p) {
            sts[0].players.hand[1][f] += 1;
            sts[0].players.hand_with_red[1][f] += 1;
        }
        sts[0].players.can_win[1][9] = true;
        sts[0].players.legal_action_mask[1][mahcu::kActionRon] = 1U;
        sts[0].players.legal_action_mask[1][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(sts[0]);

        // Lane 1: Seat 3 discards 1p(9) -> Hero=Seat 0 (left_p) is answering Chi-only!
        reset_clean(sts[1], 0, 3);
        sts[1].round.last_player = 3;
        sts[1].round.target = 9;
        for (int f : {10, 11, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28}) {
            sts[1].players.hand[0][f] += 1;
            sts[1].players.hand_with_red[0][f] += 1;
        }
        sts[1].players.legal_action_mask[0][mahcu::kActionChiL] = 1U;
        sts[1].players.legal_action_mask[0][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(sts[1]);
        wb.upload_states_async(sts.data(), 2);

        // Inject Lane 0 (hero=1): rel 2 = Seat 0 (dist=1 < 2) gets Ron hand; rel 0 = Seat 2 (dist=3 > 2) gets Ron hand!
        // Inject Lane 1 (hero=0): rel 0 = Seat 1 gets Ron hand; rel 1 = Seat 2 gets Pon pair of 1p!
        std::vector<std::uint8_t> h_oh0(3U * 34U, 0U), h_oa0(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh0[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 2 (dist=3 > 2 -> valid!)
            h_oh0[2U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 0 (dist=1 < 2 -> elapsed!)
        }
        h_oh0[1U * 34U + 30U] = 13U;

        std::vector<std::uint8_t> h_oh1(3U * 34U, 0U), h_oa1(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh1[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 1 Ron (elapsed!)
        }
        h_oh1[1U * 34U + 9U] = 2U;  // Seat 2 Pon pair of 1p (elapsed!)
        h_oh1[1U * 34U + 30U] = 11U;
        h_oh1[2U * 34U + 30U] = 13U;

        // Run lane 0 (hero=1) and lane 1 (hero=0) separately via 1-game batches.
        mahcu::CudaBatch wb_a(tbl.view, ecfg, 1, 72932ULL, false);
        mahcu::CudaBatch wb_b(tbl.view, ecfg, 1, 72933ULL, false);
        wb_a.upload_states_async(&sts[0], 1);
        wb_b.upload_states_async(&sts[1], 1);

        std::uint8_t *d_oh0 = nullptr, *d_oa0 = nullptr, *d_oh1 = nullptr, *d_oa1 = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh0, h_oh0.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa0, h_oa0.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oh1, h_oh1.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa1, h_oa1.size()), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_oh0, h_oh0.data(), h_oh0.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oa0, h_oa0.data(), h_oa0.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oh1, h_oh1.data(), h_oh1.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oa1, h_oa1.data(), h_oa1.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );

        mahcu::BeliefWorldInjectViews iva{d_oh0, d_oa0, nullptr, nullptr, nullptr, 1, 1};
        wb_a.inject_belief_worlds_async(iva, nullptr);
        mahcu::State pa{};
        wb_a.download_states(&pa);
        EXPECT_EQ(pa.players.legal_action_mask[0][mahcu::kActionRon], 0U);  // dist 1 < 2 elapsed!
        EXPECT_EQ(pa.players.legal_action_mask[2][mahcu::kActionRon], 1U);  // dist 3 > 2 allowed!

        mahcu::BeliefWorldInjectViews ivb{d_oh1, d_oa1, nullptr, nullptr, nullptr, 0, 1};
        wb_b.inject_belief_worlds_async(ivb, nullptr);
        mahcu::State pb{};
        wb_b.download_states(&pb);
        EXPECT_EQ(
            pb.players.legal_action_mask[1][mahcu::kActionRon],
            0U
        );  // Ron elapsed behind Chi
        EXPECT_EQ(
            pb.players.legal_action_mask[2][mahcu::kActionPon],
            0U
        );  // Pon elapsed behind Chi

        (void)cudaFree(d_oh0);
        (void)cudaFree(d_oa0);
        (void)cudaFree(d_oh1);
        (void)cudaFree(d_oa1);
    }

    // 3. Bug 1B Ankan Chankan: Seat 3 declares closed kan (Ankan) of 1m(0); Hero (Seat 0, dist=1)
    //    has Kokushi Chankan Ron. Injected Seat 1 (dist=2) holds a NON-Kokushi Pinfu wait on 1m
    //    -> MUST NOT receive Ron (and MUST NOT be marked furiten!); injected Seat 2 (dist=3) holds
    //    true 13-wait Kokushi -> MUST receive kActionRon!
    {
        mahcu::EngineConfig ecfg_kok{};
        ecfg_kok.rules = mahcu::RuleConfig::majsoul_throne();
        mahcu::CudaBatch wb(tbl.view, ecfg_kok, 1, 72934ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 0, 3);
        s.round.last_player = 3;
        s.round.target = 0;  // 1m Ankan target
        s.round.kan_declared = 1;
        s.players.melds[3][0] =
            mahcu::meld_make(mahcu::kTileTypesWithRed + 0, 0, 0);  // closed kan!
        s.players.meld_counts[3] = 1;
        s.players.n_kan[3] = 1;
        // Hero (Seat 0): 13-wait Kokushi Chankan Ron on 1m.
        for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
            s.players.can_win[0][f] = true;
        }
        s.players.legal_action_mask[0][mahcu::kActionRon] = 1U;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        // Seat 1 (rel 0, dist=2): standard Pinfu wait on 1m/4m (2m 3m + 3 sequences + pair 4p)
        for (int f : {1, 2, 12, 12, 19, 20, 21, 23, 24, 25, 5, 6, 7}) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;
        }
        // Seat 2 (rel 1, dist=3): true 13-wait Kokushi waiting on 1m!
        for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
            h_oh[1U * 34U + static_cast<std::size_t>(f)] += 1U;
        }
        h_oh[2U * 34U + 30U] = 10U;

        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{d_oh, d_oa, nullptr, nullptr, nullptr, 0, 1};
        wb.inject_belief_worlds_async(iv, nullptr);
        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_EQ(post.players.legal_action_mask[1][mahcu::kActionRon], 0U);
        EXPECT_FALSE(post.players.furiten_by_pass[1]);
        EXPECT_EQ(post.players.legal_action_mask[2][mahcu::kActionRon], 1U);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }

    // 4. Bug 1B Triple-Ron preservation: Seat 3 discards 1p(9), Seat 0 (dist=1) already clicked Ron
    //    (pending_winners[0] == 1), Hero (Seat 1, dist=2) is deciding Double-Ron, and injected
    //    Seat 2 (dist=3 > 2) also holds a Ron hand on 1p -> Seat 2 MUST retain kActionRon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72935ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 1, 3);
        s.round.last_player = 3;
        s.round.target = 9;
        s.pending_winners[0] = true;  // Seat 0 already clicked Ron (post_ron == true)!
        for (int f : pinfu_dora2_1p) {
            s.players.hand[1][f] += 1;
            s.players.hand_with_red[1][f] += 1;
        }
        s.players.can_win[1][9] = true;
        s.players.legal_action_mask[1][mahcu::kActionRon] = 1U;
        s.players.legal_action_mask[1][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = Seat 2 (dist=3 > 2)
        }
        h_oh[1U * 34U + 30U] = 13U;
        h_oh[2U * 34U + 30U] = 13U;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{d_oh, d_oa, nullptr, nullptr, nullptr, 1, 1};
        wb.inject_belief_worlds_async(iv, nullptr);
        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_TRUE(post.pending_winners[0]);
        EXPECT_EQ(post.players.legal_action_mask[2][mahcu::kActionRon], 1U);
        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }
}

TEST(V72SearchR34, ConfirmationBatchSmallWorldsAndLanesNoUbOrOob) {
    // Regression test for V72-2: confirmation batch must never trigger std::clamp(lo > hi) UB
    // or GPU buffer OOB when max_worlds < 4 or max_rollout_lanes < 8.
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq, fast;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, 72910ULL, false);
    privq.allocate_and_init(qcfg, 72911ULL, false);
    bnet.allocate_and_init(bcfg, 72912ULL);
    fast.allocate_and_init(acfg, 72913ULL, false);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, 72914ULL, false);
    batch.reset();
    mahcu::State st{};
    batch.download_states(&st);

    struct SmallCase {
        int max_w;
        int max_lanes;
        int max_expected_kc;
    };

    const SmallCase cases[3] = {
        {2, 4, 2},
        {3, 6, 3},
        {1, 2, 0},
    };
    for (const auto& tc : cases) {
        hydra3::v72::V72SearchR34Engine eng;
        eng.init(acfg, qcfg, bcfg, acfg, tbl, tc.max_w, tc.max_lanes);

        hydra3::v72::V72SearchR34Config scfg{};
        scfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
        scfg.num_worlds = tc.max_w;
        scfg.screen_worlds = tc.max_w;
        scfg.confirm_worlds = 8;
        scfg.rollout_depth = 1;
        scfg.init_shortlist = 4;
        scfg.voi_skip_prob = 1.01F;  // force full Rung-4 execution
        scfg.use_sparta_guard = true;
        scfg.sparta_z = 0.0F;

        const auto r = eng.search_state(actor, &privq, &bnet, &fast, st, scfg);
        EXPECT_GT(r.base.num_actions, 0);
        EXPECT_GE(r.base.best_idx, 0);
        EXPECT_LT(r.base.best_idx, r.base.num_actions);
        EXPECT_GE(r.base.best_mahcu_action, 0);
        EXPECT_TRUE(std::isfinite(r.base.v_god));
        EXPECT_TRUE(std::isfinite(r.confirm_eb_lower));
        EXPECT_LE(r.confirm_worlds_run, tc.max_expected_kc)
            << "max_w=" << tc.max_w << " max_lanes=" << tc.max_lanes;
    }
}

}  // namespace
