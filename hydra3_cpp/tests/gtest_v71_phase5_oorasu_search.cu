#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

#include "gtest_v71_phase5_oorasu_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "hydra3/v71/trainer.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::v71::test_p5_oorasu_detail::DBuf;
using namespace hydra3::v71;

TEST(V71Phase5Oorasu, MahcuSearchPrimitivesInjectTileAndAnalyticalDealIn) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;
    mahcu::EngineConfig cfg{};
    mahcu::State root{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, root, 12345ULL, deal, cfg);
    const int hero = root.current_player;
    const int shimo = (hero + 1) & 3;
    const int toimen = (hero + 2) & 3;
    const int kami = (hero + 3) & 3;
    // Set clean deterministic state: Shimocha is in Riichi (no furiten), Toimen is non-Riichi
    // with 1p (face 9) in river so inject_belief_worlds marks 1p waits furiten, Kami concealed.
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        root.players.riichi[p] = false;
        root.players.double_riichi[p] = false;
        root.players.ippatsu[p] = false;
        root.players.furiten_by_discard[p] = false;
        root.players.furiten_by_pass[p] = false;
        root.players.is_hand_concealed[p] = true;
        root.players.meld_counts[p] = 0;
        root.players.n_kan[p] = 0;
        root.players.discard_counts[p] = 0;
        for (int r = 0; r < mahcu::kMaxRiverTiles; ++r) {
            root.players.river[p][r] = mahcu::kEmptyRiver;
        }
    }
    root.players.riichi[shimo] = true;
    // Give Toimen a discarded 1p (face 9) so if Toimen waits on 1p, inject_belief_worlds marks furiten!
    root.players.river[toimen][0] = mahcu::river_pack_discard(9, false, false);
    root.players.discard_counts[toimen] = 1;
    root.round.ura_dora_indicators[0] = 0;  // known fixed ura for deterministic score check

    constexpr int kWorlds = 64;
    constexpr int kActs = 4;
    mahcu::CudaBatch worlds(tables, cfg, kWorlds, 777ULL);
    mahcu::CudaBatch tiled(tables, cfg, kWorlds * kActs, 778ULL);
    worlds.upload_state_broadcast_async(root, kWorlds);

    std::vector<std::uint8_t> h_hands(static_cast<std::size_t>(kWorlds) * 3U * 34U, 0U);
    std::vector<std::uint8_t> h_aka(static_cast<std::size_t>(kWorlds) * 3U * 3U, 0U);
    auto set_hand = [&](int k, int rel, std::initializer_list<int> tiles) {
        const std::size_t base =
            (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel)) * 34U;
        for (int f : tiles) {
            h_hands[base + static_cast<std::size_t>(f)] += 1U;
        }
    };
    for (int k = 0; k < kWorlds; ++k) {
        // Rel 0 (Shimocha, Riichi): first 32 worlds wait on 1m(0) & 4m(3) (23m 456p 456s 789s 22p)
        // remaining 32 worlds are non-tenpai garbage.
        if (k < 32) {
            set_hand(k, 0, {1, 2, 12, 13, 14, 21, 22, 23, 24, 25, 26, 10, 10});
        } else {
            set_hand(k, 0, {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30});
        }
        // Rel 1 (Toimen, non-Riichi):
        //   worlds 0..15: waits on 5m(4) with Tanyao (234m 34m 456p 456s 55s -> waits 2m(1) & 5m(4))
        //   worlds 16..31: waits on 1p(9) which is in Toimen's river -> MUST be marked furiten!
        //   worlds 32..63: non-tenpai
        if (k < 16) {
            set_hand(k, 1, {1, 2, 3, 2, 3, 12, 13, 14, 21, 22, 23, 22, 22});
        } else if (k < 32) {
            set_hand(
                k,
                1,
                {10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 31, 31}
            );  // waits 1p(9) & 4p(12)
        } else {
            set_hand(k, 1, {0, 4, 7, 10, 13, 16, 19, 22, 25, 27, 28, 31, 32});
        }
        // Rel 2 (Kami, concealed): last 16 worlds (48..63) hold 13-way Kokushi wait!
        if (k >= 48) {
            set_hand(k, 2, {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33});
        } else {
            set_hand(k, 2, {1, 4, 7, 10, 13, 16, 19, 22, 25, 27, 28, 29, 31});
        }
    }

    DBuf<std::uint8_t> d_hands(h_hands);
    DBuf<std::uint8_t> d_aka(h_aka);
    DBuf<mahcu::DealInTable34> d_dt(1U);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_hands;
    iv.opp_aka_3x3 = d_aka;
    iv.hero_seat = hero;
    iv.num_worlds = kWorlds;
    worlds.inject_belief_worlds_async(iv);
    worlds.compute_analytical_dealin_table_async(hero, kWorlds, d_dt);

    // Also test tiling 64 worlds x 4 actions -> 256 lanes and computing identical deal-in table!
    tiled.tile_worlds_from_async(worlds, kWorlds, kActs);
    DBuf<mahcu::DealInTable34> d_dt_tiled(1U);
    tiled.compute_analytical_dealin_table_async(hero, kWorlds * kActs, d_dt_tiled);
    worlds.synchronize();
    tiled.synchronize();

    const mahcu::DealInTable34 dt = d_dt.host()[0];
    const mahcu::DealInTable34 dt_t = d_dt_tiled.host()[0];
    EXPECT_EQ(dt.world_count, static_cast<std::uint32_t>(kWorlds));
    EXPECT_EQ(dt_t.world_count, static_cast<std::uint32_t>(kWorlds * kActs));
    // Face 0 (1m): Shimocha waits in 32 worlds + Kami Kokushi waits in 16 disjoint worlds = 48/64 = 0.75!
    EXPECT_NEAR(dt.deal_in_prob[0], 0.75F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[0][0], 0.50F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[0][2], 0.25F, 1.0e-5F);
    // Face 3 (4m): Shimocha waits in 32/64 = 0.50!
    EXPECT_NEAR(dt.deal_in_prob[3], 0.50F, 1.0e-5F);
    // Face 4 (5m): Toimen Tanyao waits in 16/64 = 0.25! Red 0m (suit 0) MUST score >= normal 5m!
    EXPECT_NEAR(dt.opp_ron_prob[4][1], 0.25F, 1.0e-5F);
    EXPECT_GT(dt.opp_ron_pts[4][1], 0.0F);
    EXPECT_GT(dt.opp_ron_pts_red5[0][1], dt.opp_ron_pts[4][1]);
    // Face 9 (1p): Toimen's 16..31 worlds wait on 1p, which is in Toimen's river -> furiten -> 0.0!
    // Only Kami Kokushi (16/64 = 0.25) Rons 1p!
    EXPECT_NEAR(dt.opp_ron_prob[9][1], 0.0F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[9][2], 0.25F, 1.0e-5F);
    // Kami Kokushi is Yakuman (32,000 non-dealer or 48,000 dealer)!
    EXPECT_GE(dt.opp_ron_pts[9][2], 32000.0F);
    // Tiled 256-lane batch MUST produce bit-identical probabilities and Ron points!
    for (int f = 0; f < 34; ++f) {
        EXPECT_NEAR(dt.deal_in_prob[f], dt_t.deal_in_prob[f], 1.0e-5F) << "face=" << f;
        EXPECT_NEAR(dt.expected_ron_pts[f], dt_t.expected_ron_pts[f], 1.0e-2F) << "face=" << f;
    }
    (void)kami;
}

TEST(V71Phase5Oorasu, Rung1BeliefSamplerConservation10000States) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    mahcu::EngineConfig cfg{};
    cfg.fused_riichi = true;
    std::mt19937_64 rng(0xC05E7A710BULL);
    std::uniform_real_distribution<float> u_logit(-2.5F, 2.5F);
    std::array<float, 34U * 4U> b1{};
    std::array<float, 3U> b2a{};
    std::array<float, 3U * 34U> b2b{};
    for (float& v : b1) {
        v = u_logit(rng);
    }
    for (float& v : b2a) {
        v = u_logit(rng);
    }
    for (float& v : b2b) {
        v = u_logit(rng);
    }

    int checked_states = 0;
    int riichi_opp_checks = 0;
    int riichi_tenpai_hits = 0;
    int total_worlds_checked = 0;
    V71BeliefSampleResult res{};
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    std::uint64_t game_seed = 9001ULL;
    mahcu::reset_with_seed(tables, st, game_seed, deal, cfg);

    while (checked_states < 10000) {
        if (st.terminated || st.truncated) {
            ++game_seed;
            deal = 0U;
            mahcu::reset_with_seed(tables, st, game_seed, deal, cfg);
            continue;
        }
        const int hero = static_cast<int>(st.current_player) & 3;
        constexpr int kWorldsPerState = 4;
        sample_v71_belief_worlds_host(
            st,
            hero,
            b1.data(),
            b2a.data(),
            b2b.data(),
            kWorldsPerState,
            static_cast<std::uint64_t>(checked_states) * std::uint64_t{1315423911U} +
                std::uint64_t{7U},
            res
        );
        for (int w = 0; w < kWorldsPerState; ++w) {
            std::string err;
            ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, res, w, &err))
                << "state=" << checked_states << " w=" << w << " err=" << err;
            ++total_worlds_checked;
        }
        for (int r = 0; r < 3; ++r) {
            const int opp = (hero + 1 + r) & 3;
            if (st.players.riichi[opp] != 0) {
                riichi_opp_checks += kWorldsPerState;
                riichi_tenpai_hits +=
                    static_cast<int>(res.tenpai_worlds[static_cast<std::size_t>(r)]);
            }
        }
        ++checked_states;

        // Collect all legal actions (including fused riichi discards when legal) and step randomly.
        std::vector<int> legal;
        legal.reserve(40U);
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                legal.push_back(a);
            }
        }
        if (st.legal_action_mask[mahcu::kActionRiichi] != 0) {
            // Also exercise Riichi transitions cleanly by taking kActionRiichi directly occasionally.
            legal.push_back(mahcu::kActionRiichi);
        }
        ASSERT_FALSE(legal.empty());
        const int act = legal[static_cast<std::size_t>(rng() % legal.size())];
        mahcu::step_with_seed(tables, st, act, game_seed, deal, cfg);
    }
    EXPECT_EQ(checked_states, 10000);
    EXPECT_EQ(total_worlds_checked, 40000);
    if (riichi_opp_checks > 0) {
        const double rate =
            static_cast<double>(riichi_tenpai_hits) / static_cast<double>(riichi_opp_checks);
        EXPECT_GT(rate, 0.80) << "Riichi constructive tenpai rate too low: " << rate;
    }
}

TEST(V71Phase5Oorasu, Rung1BeliefForwardAndEndToEndSearchSmoke) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    V71ModelConfig actor_cfg{};
    actor_cfg.width = 128;
    actor_cfg.depth = 2;
    actor_cfg.heads = 2;
    actor_cfg.ff = 256;
    actor_cfg.belief_rank = 32;
    actor_cfg.enable_belief_heads = true;
    actor_cfg.is_priv_critic = false;

    V71ModelConfig priv_cfg = actor_cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;

    V71PolicyParams actor(actor_cfg, PrecisionMode::Bf16Sr);
    actor.init_seeded(101ULL);
    actor.sync_bf16_from_f32(false, 0ULL, 0U);
    V71PolicyParams priv(priv_cfg, PrecisionMode::Bf16Sr);
    priv.init_seeded(202ULL);
    priv.sync_bf16_from_f32(false, 0ULL, 0U);

    V71Rung1SearchConfig scfg{};
    scfg.enabled = true;
    scfg.num_worlds = 16;
    scfg.max_candidates = 3;
    scfg.voi_z_thresh = 0.0F;  // force full search on every turn for smoke coverage
    scfg.precision = PrecisionMode::Bf16Sr;
    scfg.prefer_bf16_vbank = true;

    V71Rung1SearchRunner searcher(tables, actor, &priv, scfg);
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, st, 4242ULL, deal, ecfg);

    // Step 8 turns with Rung-1 search (including forcing one South-4 turn), verifying legality & stats.
    for (int t = 0; t < 8 && !st.terminated; ++t) {
        if (t == 5) {
            st.round.round = st.round.round_limit;  // exercise South-4 Sashikomi + 1-orbit search
        }
        mahcu::DealInTable34 dt{};
        const int act =
            searcher.select_action(st, std::uint64_t{9000U} + static_cast<std::uint64_t>(t), &dt);
        ASSERT_GE(act, 0);
        ASSERT_LT(act, mahcu::kNumActionsV71);
        if (mahcu::is_fused_riichi_action(act)) {
            EXPECT_NE(st.legal_action_mask[mahcu::kActionRiichi], 0U);
        } else {
            EXPECT_NE(st.legal_action_mask[act], 0U) << "illegal action=" << act;
        }
        mahcu::step_with_seed(tables, st, act, 4242ULL, deal, ecfg);
    }
    EXPECT_GE(searcher.stats().rollout_turns, 4U);
    EXPECT_GT(searcher.stats().total_ms, 0.0);
}

TEST(V71Phase5Oorasu, ExtractLaneRolloutMetaExactParity) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    constexpr int kLanes = 64;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables, ecfg, kLanes, 0x7E57B001ULL);
    std::vector<mahcu::u64> seeds(kLanes);
    for (int i = 0; i < kLanes; ++i) {
        seeds[static_cast<std::size_t>(i)] =
            mahcu::u64{10000U} + static_cast<mahcu::u64>(i) * mahcu::u64{97U};
    }
    batch.reset_with_host_seeds(seeds.data());

    DBuf<mahcu::LaneRolloutMeta> d_meta(static_cast<std::size_t>(kLanes));
    DBuf<mahcu::i32> d_act(static_cast<std::size_t>(kLanes));
    std::vector<mahcu::State> h_st(static_cast<std::size_t>(kLanes));
    std::vector<mahcu::i32> h_act(static_cast<std::size_t>(kLanes), mahcu::kActionPass);
    std::mt19937_64 rng(0x51A7E2026ULL);

    for (int ply = 0; ply < 180; ++ply) {
        batch.extract_lane_rollout_meta_async(d_meta, kLanes);
        batch.download_states_on_stream(h_st.data());
        const auto h_meta = d_meta.host();

        for (int g = 0; g < kLanes; ++g) {
            const auto ug = static_cast<std::size_t>(g);
            const mahcu::State& st = h_st[ug];
            const mahcu::LaneRolloutMeta& lm = h_meta[ug];
            for (int p = 0; p < 4; ++p) {
                ASSERT_EQ(lm.scores[p], st.round.score[p]) << "ply=" << ply << " g=" << g;
                ASSERT_EQ(lm.init_wind[p], static_cast<std::uint8_t>(st.round.init_wind[p]))
                    << "ply=" << ply << " g=" << g;
            }
            ASSERT_EQ(lm.honba, st.round.honba) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.round, st.round.round) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.kyotaku, st.round.kyotaku) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.current_player, st.current_player) << "ply=" << ply << " g=" << g;
            const std::uint8_t exp_done =
                static_cast<std::uint8_t>((st.terminated ? 1U : 0U) | (st.truncated ? 2U : 0U));
            ASSERT_EQ(lm.done, exp_done) << "ply=" << ply << " g=" << g;
            const int exp_lw = std::clamp<int>(
                st.round.next_deck_ix - static_cast<int>(st.round.last_deck_ix) + 1,
                0,
                70
            );
            ASSERT_EQ(static_cast<int>(lm.live_wall), exp_lw) << "ply=" << ply << " g=" << g;
            std::uint8_t exp_rm = 0U;
            for (int p = 0; p < 4; ++p) {
                if (st.players.riichi[p]) {
                    exp_rm |= static_cast<std::uint8_t>(1U << p);
                }
            }
            ASSERT_EQ(lm.riichi_mask, exp_rm) << "ply=" << ply << " g=" << g;

            int pick = mahcu::kActionPass;
            if (!st.terminated && !st.truncated) {
                int legal_n = 0;
                int legal_buf[mahcu::kMaxActions];
                for (int a = 0; a < mahcu::kMaxActions; ++a) {
                    if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                        legal_buf[legal_n++] = a;
                    }
                }
                if (legal_n > 0) {
                    pick = legal_buf[rng() % static_cast<std::size_t>(legal_n)];
                }
            }
            h_act[ug] = static_cast<mahcu::i32>(pick);
        }
        cuda_check(
            cudaMemcpy(
                static_cast<mahcu::i32*>(d_act),
                h_act.data(),
                h_act.size() * sizeof(mahcu::i32),
                cudaMemcpyHostToDevice
            ),
            "meta parity h2d act"
        );
        batch.step_cohort_async(d_act, nullptr, /*fused_riichi=*/true);
    }
}

TEST(V71Phase5Oorasu, Rung1PrecomputedAndBatchedRootParity) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    V71ModelConfig actor_cfg{};
    actor_cfg.width = 128;
    actor_cfg.depth = 2;
    actor_cfg.heads = 2;
    actor_cfg.ff = 256;
    actor_cfg.belief_rank = 32;
    actor_cfg.enable_belief_heads = true;
    actor_cfg.is_priv_critic = false;

    V71ModelConfig priv_cfg = actor_cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;

    // In FP32, batch=1 vs batch=8 root + belief forward must match within 1e-4 across every head.
    V71PolicyParams actor(actor_cfg, PrecisionMode::Fp32);
    actor.init_seeded(303ULL);
    V71PolicyParams priv(priv_cfg, PrecisionMode::Fp32);
    priv.init_seeded(404ULL);

    constexpr int kG = 8;
    constexpr int kACap = kG * kMaxLegalCandsV71;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch env(tables, ecfg, kG, 0xBEEF1234ULL);
    std::vector<mahcu::u64> seeds(kG);
    for (int i = 0; i < kG; ++i) {
        seeds[static_cast<std::size_t>(i)] =
            mahcu::u64{7000U} + static_cast<mahcu::u64>(i) * mahcu::u64{31U};
    }
    env.reset_with_host_seeds(seeds.data());

    constexpr std::size_t kTF = static_cast<std::size_t>(kTokenCount) * kTokenWidth;
    DBuf<std::uint16_t> d_tok_u16(static_cast<std::size_t>(kG) * kTF);
    DBuf<std::uint16_t> d_slot(kG);
    DBuf<std::int8_t> d_desc_src(kACap * kActionWidth);
    DBuf<std::int8_t> d_desc_dst(kACap * kActionWidth);
    DBuf<std::uint32_t> d_off_src(kG);
    DBuf<std::uint32_t> d_off_dst(kG);
    DBuf<std::uint32_t> d_cur(8U);
    DBuf<std::uint32_t> d_ridx(kG);
    DBuf<std::uint8_t> d_lc_src(kG);
    DBuf<std::uint8_t> d_lc_dst(kG);
    DBuf<std::uint8_t> d_seat(kG);
    DBuf<std::uint8_t> d_flags(kG);
    DBuf<std::uint8_t> d_rid(kG);
    DBuf<float> d_tok_f32(static_cast<std::size_t>(kG) * kTF);
    DBuf<float> d_logits(kACap);
    DBuf<float> d_b1(static_cast<std::size_t>(kG) * 34U * 4U);
    DBuf<float> d_b2a(static_cast<std::size_t>(kG) * 3U);
    DBuf<float> d_b2b(static_cast<std::size_t>(kG) * 3U * 34U);

    mahcu::CompactArchiveViews turn{};
    turn.tokens = d_tok_u16;
    turn.slot = d_slot;
    turn.desc_i8 = d_desc_src;
    turn.offsets = d_off_src;
    turn.d_dec_cursor = d_cur;
    turn.d_act_cursor = static_cast<std::uint32_t*>(d_cur) + 1U;
    turn.d_turn_active = static_cast<std::uint32_t*>(d_cur) + 2U;
    turn.legal_count = d_lc_src;
    turn.seat = d_seat;
    turn.step_flags = d_flags;
    turn.round_id = d_rid;
    turn.cap_dec = kG;
    turn.cap_act = kACap;

    cuda_check(cudaMemset(d_cur, 0, 8U * sizeof(std::uint32_t)), "zero cur");
    env.encode_packet_v71_async(turn);
    const auto h_cur = d_cur.host();
    ASSERT_EQ(h_cur[0], static_cast<std::uint32_t>(kG));
    std::vector<std::uint32_t> ridx(kG);
    for (int i = 0; i < kG; ++i) {
        ridx[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    cuda_check(
        cudaMemcpy(
            static_cast<std::uint32_t*>(d_ridx),
            ridx.data(),
            ridx.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice
        ),
        "ridx"
    );
    kernels::BcV71GatherViews gv{};
    gv.row_idx = d_ridx;
    gv.src_tok = d_tok_u16;
    gv.src_desc = d_desc_src;
    gv.src_off = d_off_src;
    gv.src_lc = d_lc_src;
    gv.dst_tok_f32 = d_tok_f32;
    gv.dst_desc = d_desc_dst;
    gv.dst_off = d_off_dst;
    gv.dst_lc = d_lc_dst;
    gv.dst_total_cands = static_cast<std::uint32_t*>(d_cur) + 4U;
    gv.dst_overflow_cnt = static_cast<std::uint32_t*>(d_cur) + 5U;
    kernels::launch_v71_bc_gather_minibatch({kG, static_cast<int>(kTF), kACap}, gv);
    const auto h_cur2 = d_cur.host();
    const int na = static_cast<int>(h_cur2[4]);
    ASSERT_GT(na, 0);

    V71PolicyRunner runner;
    V71ForwardWorkspace ws(actor_cfg, kG, kACap, PrecisionMode::Fp32, false);
    V71ForwardInputs fi{};
    fi.tokens_f32 = d_tok_f32;
    fi.desc_i8 = d_desc_dst;
    fi.offsets = d_off_dst;
    fi.legal_count = d_lc_dst;
    fi.batch = kG;
    fi.total_cands = na;
    fi.cand_cap = na;
    V71ForwardOutputs fo{};
    fo.logits_out = d_logits;
    fo.b1_logits_out = d_b1;
    fo.b2a_logits_out = d_b2a;
    fo.b2b_logits_out = d_b2b;
    runner.forward(actor, ws, fi, fo);

    const auto h_slot = d_slot.host();
    const auto h_off = d_off_dst.host();
    const auto h_lc = d_lc_dst.host();
    const auto h_desc = d_desc_dst.host();
    const auto h_logits = d_logits.host();
    const auto h_b1 = d_b1.host();
    const auto h_b2a = d_b2a.host();
    const auto h_b2b = d_b2b.host();
    std::vector<mahcu::State> h_st(kG);
    env.download_states_on_stream(h_st.data());

    V71Rung1SearchConfig scfg{};
    scfg.enabled = true;
    scfg.num_worlds = 16;
    scfg.max_candidates = 2;
    scfg.voi_z_thresh = 0.0F;
    scfg.precision = PrecisionMode::Fp32;
    scfg.prefer_bf16_vbank = false;
    V71Rung1SearchRunner s_direct(tables, actor, &priv, scfg);
    V71Rung1SearchRunner s_pre(tables, actor, &priv, scfg);

    for (int r = 0; r < kG; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int sl = static_cast<int>(h_slot[ru]);
        const auto off = static_cast<std::size_t>(h_off[ru]);
        const int dlc = static_cast<int>(h_lc[ru]);
        V71PrecomputedRoot pre{};
        pre.lc = dlc;
        pre.has_beliefs = true;
        pre.raw_logits.assign(
            h_logits.begin() + static_cast<std::ptrdiff_t>(off),
            h_logits.begin() + static_cast<std::ptrdiff_t>(off + static_cast<std::size_t>(dlc))
        );
        pre.raw_desc.assign(
            h_desc.begin() + static_cast<std::ptrdiff_t>(off * kActionWidth),
            h_desc.begin() +
                static_cast<std::ptrdiff_t>((off + static_cast<std::size_t>(dlc)) * kActionWidth)
        );
        std::memcpy(pre.b1.data(), h_b1.data() + ru * 34U * 4U, pre.b1.size() * sizeof(float));
        std::memcpy(pre.b2a.data(), h_b2a.data() + ru * 3U, pre.b2a.size() * sizeof(float));
        std::memcpy(pre.b2b.data(), h_b2b.data() + ru * 3U * 34U, pre.b2b.size() * sizeof(float));

        const std::uint64_t tseed = mahcu::u64{55555U} + static_cast<std::uint64_t>(r);
        const int a1 = s_direct.select_action(h_st[static_cast<std::size_t>(sl)], tseed);
        const int a2 =
            s_pre.select_action_precomputed(h_st[static_cast<std::size_t>(sl)], pre, tseed);
        EXPECT_EQ(a1, a2) << "mismatch at batched row=" << r << " sl=" << sl;
    }
}

TEST(V71Phase5Oorasu, Rung1RingSwapConservation10000Moves) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    std::mt19937_64 rng(0x51A95A9ULL);
    std::uniform_real_distribution<float> u_logit(-2.0F, 2.0F);
    std::array<float, 34U * 4U> b1{};
    for (float& v : b1) {
        v = u_logit(rng);
    }

    mahcu::State st{};
    mahcu::u32 deal = 0U;
    std::uint64_t gseed = 424242ULL;
    mahcu::reset_with_seed(tables, st, gseed, deal, ecfg);

    V71BeliefSampleResult cur{};
    V71BeliefSampleResult prop{};
    int total_moves = 0;
    for (int s = 0; s < 500; ++s) {
        if (st.terminated || st.truncated) {
            ++gseed;
            deal = 0U;
            mahcu::reset_with_seed(tables, st, gseed, deal, ecfg);
        }
        const int hero = static_cast<int>(st.current_player) & 3;
        sample_v71_belief_worlds_host(
            st,
            hero,
            b1.data(),
            nullptr,
            nullptr,
            2,
            static_cast<std::uint64_t>(s) * mahcu::u64{1337U} + mahcu::u64{1U},
            cur
        );
        prop = cur;
        std::uint8_t nr_mask = 0U;
        for (int r = 0; r < 3; ++r) {
            if (st.players.riichi[(hero + 1 + r) & 3] == 0) {
                nr_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(r));
            }
        }
        for (int m = 0; m < 20; ++m) {
            const int tgt_rel = m % 3;
            const float lpr = propose_v71_ringswap_world(
                cur,
                0,
                tgt_rel,
                nr_mask,
                b1.data(),
                static_cast<std::uint64_t>(s * 31 + m + 7),
                prop.opp_hands_3x34.data(),
                prop.opp_aka_3x3.data(),
                prop.wall_bag_34.data(),
                prop.wall_aka_3.data()
            );
            ASSERT_TRUE(std::isfinite(lpr));
            std::string err;
            ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, prop, 0, &err))
                << "s=" << s << " m=" << m << " err=" << err;
            cur = prop;
            ++total_moves;
        }
        std::vector<int> legal;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                legal.push_back(a);
            }
        }
        ASSERT_FALSE(legal.empty());
        mahcu::step_with_seed(
            tables,
            st,
            legal[static_cast<std::size_t>(rng() % legal.size())],
            gseed,
            deal,
            ecfg
        );
    }
    EXPECT_EQ(total_moves, 10000);
}

TEST(V71Phase5Oorasu, Rung1PonderAdaptExactConservation) {
    mahcu::TableSet table_set{};
    std::string load_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, load_err)) << load_err;
    const mahcu::Tables& tables = table_set.view;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, st, 0xCAFEBABE1234ULL, deal, ecfg);

    // Advance until Hero (seat 0) has a 14-tile draw state, then synthesize the exact pre-draw
    // 13-tile public state (as seen right before Hero's draw during opponent think time).
    int hero = static_cast<int>(st.current_player) & 3;
    mahcu::State pre = st;
    int drawn_t37 = static_cast<int>(st.round.last_draw);
    ASSERT_GE(drawn_t37, 0);
    ASSERT_LT(drawn_t37, mahcu::kTileTypesWithRed);
    ASSERT_GT(pre.players.hand_with_red[hero][drawn_t37], 0);
    --pre.players.hand_with_red[hero][drawn_t37];
    mahcu::set_hand34(pre.players, hero);
    ++pre.round.next_deck_ix;

    constexpr int kWorlds = 64;
    V71BeliefSampleResult prev_worlds{};
    sample_v71_belief_worlds_host(
        pre,
        hero,
        nullptr,
        nullptr,
        nullptr,
        kWorlds,
        0x11223344ULL,
        prev_worlds
    );
    const V71PonderSlotKey prev_key = make_v71_ponder_key(pre, hero);

    // 1. Exact same state (claim-turn / pre-draw reuse) => 100% survival & exact conservation.
    V71BeliefSampleResult same_out{};
    const int surv_same =
        adapt_v71_pondered_worlds(pre, hero, prev_key, prev_worlds, 0x55AAULL, same_out);
    EXPECT_EQ(surv_same, kWorlds);
    for (int k = 0; k < kWorlds; ++k) {
        std::string err;
        ASSERT_TRUE(verify_v71_belief_world_conservation(pre, hero, same_out, k, &err))
            << "same k=" << k << " err=" << err;
    }

    // 2. Hero draw transition => exact wall-bag subtraction + SMC resample & 100% conservation.
    V71BeliefSampleResult draw_out{};
    const int surv_draw =
        adapt_v71_pondered_worlds(st, hero, prev_key, prev_worlds, 0x998877ULL, draw_out);
    EXPECT_GE(surv_draw, kWorlds / 4);
    for (int k = 0; k < kWorlds; ++k) {
        std::string err;
        ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, draw_out, k, &err))
            << "draw k=" << k << " err=" << err;
    }

    // 3. Incompatible state (different round) => clean -1 fallback.
    mahcu::State bad = st;
    bad.round.round = static_cast<mahcu::i8>(bad.round.round + 1);
    V71BeliefSampleResult bad_out{};
    EXPECT_EQ(adapt_v71_pondered_worlds(bad, hero, prev_key, prev_worlds, 0x1ULL, bad_out), -1);
}

}  // namespace
