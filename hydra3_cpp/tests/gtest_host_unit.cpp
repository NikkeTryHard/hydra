#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace {

std::filesystem::path resolve_assets_dir() {
#ifdef HYDRA3_TEST_ASSETS_DIR
    return {HYDRA3_TEST_ASSETS_DIR};
#else
    return {"mahcu/assets"};
#endif
}

bool load_test_tables(mahcu::TableSet& tables_out, std::string& skip_reason) {
    const std::filesystem::path assets_dir = resolve_assets_dir();
    if (!std::filesystem::exists(assets_dir) ||
        !std::filesystem::exists(assets_dir / "hand_cache.bin")) {
        skip_reason = "mahcu assets directory not present at " + assets_dir.string();
        return false;
    }
    std::string err;
    if (!mahcu::load_tables(assets_dir.string(), tables_out, err)) {
        skip_reason = "failed to load mahcu tables from " + assets_dir.string() + ": " + err;
        return false;
    }
    return true;
}

void clear_state_padding(mahcu::State& state) {
    auto* round = reinterpret_cast<unsigned char*>(&state.round);
    constexpr std::size_t kDealerEnd =
        offsetof(mahcu::RoundState, dealer) + sizeof(mahcu::RoundState::dealer);
    constexpr std::size_t kOrderPoints = offsetof(mahcu::RoundState, order_points);
    std::memset(round + kDealerEnd, 0, kOrderPoints - kDealerEnd);

    constexpr std::size_t kLastRoundField =
        offsetof(mahcu::RoundState, can_robbing_kan) + sizeof(mahcu::RoundState::can_robbing_kan);
    std::memset(round + kLastRoundField, 0, sizeof(mahcu::RoundState) - kLastRoundField);

    auto* base = reinterpret_cast<unsigned char*>(&state);
    constexpr std::size_t kLastStateField =
        offsetof(mahcu::State, truncated) + sizeof(mahcu::State::truncated);
    std::memset(base + kLastStateField, 0, sizeof(mahcu::State) - kLastStateField);
}

void clear_observation_padding(mahcu::Observation& obs) {
    auto* base = reinterpret_cast<unsigned char*>(&obs);
    constexpr std::size_t kRoundLimitEnd =
        offsetof(mahcu::Observation, round_limit) + sizeof(mahcu::Observation::round_limit);
    constexpr std::size_t kHonba = offsetof(mahcu::Observation, honba);
    std::memset(base + kRoundLimitEnd, 0, kHonba - kRoundLimitEnd);
}

void verify_state_invariants(const mahcu::State& state) {
    ASSERT_GE(state.current_player, 0);
    ASSERT_LT(state.current_player, mahcu::kPlayers);

    for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
        for (int face = 0; face < mahcu::kTileTypes; ++face) {
            const int count = state.players.hand[seat][face];
            EXPECT_GE(count, 0) << "seat=" << seat << " tile=" << face;
            EXPECT_LE(count, mahcu::kCopiesPerTile) << "seat=" << seat << " tile=" << face;
        }
        for (int face = 0; face < mahcu::kTileTypesWithRed; ++face) {
            const int count = state.players.hand_with_red[seat][face];
            EXPECT_GE(count, 0) << "seat=" << seat << " red_face=" << face;
            EXPECT_LE(count, mahcu::kCopiesPerTile) << "seat=" << seat << " red_face=" << face;
        }
        EXPECT_LE(state.players.hand_with_red[seat][34], 1);
        EXPECT_LE(state.players.hand_with_red[seat][35], 1);
        EXPECT_LE(state.players.hand_with_red[seat][36], 1);

        for (int face = 0; face < mahcu::kTileTypes; ++face) {
            int expected = state.players.hand_with_red[seat][face];
            if (face == 4) {
                expected += state.players.hand_with_red[seat][34];
            } else if (face == 13) {
                expected += state.players.hand_with_red[seat][35];
            } else if (face == 22) {
                expected += state.players.hand_with_red[seat][36];
            }
            EXPECT_EQ(state.players.hand[seat][face], expected)
                << "seat=" << seat << " tile=" << face;
        }
    }

    int legal_count = 0;
    const int cur = state.current_player;
    for (int action = 0; action < mahcu::kMaxActions; ++action) {
        const mahcu::u8 mask_val = state.legal_action_mask[action];
        EXPECT_TRUE(mask_val == 0U || mask_val == 1U) << "action=" << action;
        EXPECT_EQ(mask_val, state.players.legal_action_mask[cur][action]) << "action=" << action;
        if (mask_val != 0U) {
            ++legal_count;
        }
    }
    EXPECT_GT(legal_count, 0);
}

int find_first_illegal_in_range(const mahcu::State& state, int begin, int end_exclusive) {
    for (int action = begin; action < end_exclusive; ++action) {
        if (state.legal_action_mask[action] == 0U) {
            return action;
        }
    }
    return -1;
}

TEST(HostUnit, SeedAndPrngDeterminism) {
    // Pinned against numpy 2.5.5 SeedSequence (root=20261201).
    EXPECT_EQ(hydra3::derive_seed(20261201ULL, "eval/wall", 0ULL), 14791650645439048778ULL);
    EXPECT_EQ(hydra3::derive_seed(20261201ULL, "eval/wall", 1ULL), 4694839049572911571ULL);

    // Identical arguments yield identical seeds; distinct inputs yield distinct seeds.
    std::set<std::uint64_t> unique_seeds;
    for (std::uint64_t idx = 0U; idx < 64U; ++idx) {
        const std::uint64_t s1 = hydra3::derive_seed(42ULL, "rollout/deal", idx);
        const std::uint64_t s2 = hydra3::derive_seed(42ULL, "rollout/deal", idx);
        EXPECT_EQ(s1, s2);
        unique_seeds.insert(s1);
        unique_seeds.insert(hydra3::derive_seed(42ULL, "eval/deal", idx));
        unique_seeds.insert(hydra3::derive_seed(43ULL, "rollout/deal", idx));
    }
    EXPECT_EQ(unique_seeds.size(), 64U * 3U);

    // WallRng / splitmix64 / rng_below determinism, bounds, and distribution sanity.
    mahcu::WallRng rng_a{0x123456789ABCDEF0ULL};
    mahcu::WallRng rng_b{0x123456789ABCDEF0ULL};
    mahcu::WallRng rng_other{mahcu::lane_seed(0x123456789ABCDEF0ULL, 1)};
    bool saw_difference = false;
    for (int i = 0; i < 256; ++i) {
        const mahcu::u64 va = mahcu::splitmix64(rng_a.state);
        const mahcu::u64 vb = mahcu::splitmix64(rng_b.state);
        const mahcu::u64 vo = mahcu::splitmix64(rng_other.state);
        EXPECT_EQ(va, vb);
        if (va != vo) {
            saw_difference = true;
        }
    }
    EXPECT_TRUE(saw_difference);

    constexpr mahcu::u32 kBound = 17U;
    std::array<int, kBound> buckets{};
    mahcu::WallRng dist_rng{hydra3::derive_seed(99ULL, "prng/dist", 0ULL)};
    for (int i = 0; i < 4096; ++i) {
        const mahcu::u32 v = mahcu::rng_below(dist_rng, kBound);
        ASSERT_LT(v, kBound);
        ++buckets[v];
    }
    for (mahcu::u32 b = 0U; b < kBound; ++b) {
        EXPECT_GT(buckets[b], 100) << "bucket=" << b;
    }

    // Wall shuffle determinism and tile-count conservation.
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall1{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall2{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall3{};
    mahcu::shuffle_wall(777ULL, 0U, wall1.data());
    mahcu::shuffle_wall(777ULL, 0U, wall2.data());
    mahcu::shuffle_wall(777ULL, 1U, wall3.data());
    EXPECT_EQ(wall1, wall2);
    EXPECT_NE(wall1, wall3);

    std::array<int, mahcu::kTileTypesWithRed> face_counts{};
    for (const mahcu::i8 tile : wall1) {
        ASSERT_GE(tile, 0);
        ASSERT_LT(tile, mahcu::kTileTypesWithRed);
        ++face_counts[static_cast<std::size_t>(tile)];
    }
    for (int face = 0; face < mahcu::kTileTypes; ++face) {
        const int expected = mahcu::is_five_type(face) ? 3 : 4;
        EXPECT_EQ(face_counts[static_cast<std::size_t>(face)], expected) << "face=" << face;
    }
    EXPECT_EQ(face_counts[34], 1);
    EXPECT_EQ(face_counts[35], 1);
    EXPECT_EQ(face_counts[36], 1);
}

TEST(HostUnit, ModelConfigValidationAndHeadDim) {
    const hydra3::ModelConfig def{};
    EXPECT_NO_THROW(def.validate());
    EXPECT_EQ(def.head_dim(), 32);
    EXPECT_EQ(def.parameter_count(), 923650U);
    EXPECT_EQ(def.scorer_name(), "edit");

    hydra3::ModelConfig plain{};
    plain.scorer = hydra3::ScorerKind::Plain;
    EXPECT_NO_THROW(plain.validate());
    EXPECT_EQ(plain.head_dim(), 32);
    EXPECT_EQ(plain.parameter_count(), 840450U);
    EXPECT_EQ(plain.scorer_name(), "plain");

    const hydra3::ModelConfig wide{256, 6, 8, 512, hydra3::ScorerKind::Edit};
    EXPECT_NO_THROW(wide.validate());
    EXPECT_EQ(wide.head_dim(), 32);

    const hydra3::ModelConfig single_head{64, 2, 1, 128, hydra3::ScorerKind::Plain};
    EXPECT_NO_THROW(single_head.validate());
    EXPECT_EQ(single_head.head_dim(), 64);

    auto expect_invalid = [](hydra3::ModelConfig cfg) {
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    };
    expect_invalid({0, 4, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({-128, 4, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 0, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, -2, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 0, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, -4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 4, 0, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 4, -384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 3, 384, hydra3::ScorerKind::Edit});
    expect_invalid({100, 4, 8, 384, hydra3::ScorerKind::Plain});
}

TEST(HostUnit, MahcuCpuNeverNegativeTileCounts) {
    mahcu::TableSet table_set;
    std::string skip_reason;
    if (!load_test_tables(table_set, skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    const mahcu::Tables& tables = table_set.view;
    const mahcu::EngineConfig config{};

    for (int game = 0; game < 16; ++game) {
        const mahcu::u64 seed =
            mahcu::u64{0x9E3779B97F4A7C15ULL} + static_cast<mahcu::u64>(game) * mahcu::u64{1009U};
        mahcu::State state{};
        mahcu::u32 deal = 0U;
        mahcu::reset_with_seed(tables, state, seed, deal, config);
        verify_state_invariants(state);

        mahcu::WallRng policy_rng{seed ^ 0xCAFEBABE12345678ULL};
        for (int step = 0; step < 120 && !state.terminated && !state.truncated; ++step) {
            if (step == 0 || step == 15 || step == 40) {
                const std::array<int, 4> probes{
                    find_first_illegal_in_range(state, 0, mahcu::kTileTypesWithRed),
                    find_first_illegal_in_range(
                        state,
                        mahcu::kTileTypesWithRed,
                        mahcu::kActionTsumogiri
                    ),
                    find_first_illegal_in_range(state, mahcu::kActionTsumo, mahcu::kMaxActions),
                    mahcu::kMaxActions,
                };
                for (const int illegal_action : probes) {
                    if (illegal_action < 0) {
                        continue;
                    }
                    mahcu::State probed = state;
                    mahcu::u32 probed_deal = deal;
                    const int loser = state.current_player;
                    mahcu::step_with_seed(
                        tables,
                        probed,
                        illegal_action,
                        seed,
                        probed_deal,
                        config
                    );
                    EXPECT_TRUE(probed.terminated);
                    for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
                        const float expected_reward = (seat == loser) ? -1.0F : 3.0F;
                        EXPECT_EQ(probed.rewards[seat], expected_reward);
                    }
                    verify_state_invariants(probed);
                }
            }

            const int action = mahcu::choose_self_play_action(state, policy_rng);
            ASSERT_GE(action, 0);
            ASSERT_LT(action, mahcu::kMaxActions);
            ASSERT_EQ(state.legal_action_mask[action], 1U);
            mahcu::step_with_seed(tables, state, action, seed, deal, config);
            verify_state_invariants(state);
        }
    }
}

TEST(HostUnit, MahcuCpuDeterministicReplay) {
    mahcu::TableSet table_set;
    std::string skip_reason;
    if (!load_test_tables(table_set, skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    const mahcu::Tables& tables = table_set.view;
    const mahcu::EngineConfig config{};

    constexpr mahcu::u64 kSeed = 0x51A7E5C3D2B1F009ULL;
    mahcu::State state_a{};
    mahcu::State state_b{};
    std::memset(static_cast<void*>(&state_a), 0, sizeof(state_a));
    std::memset(static_cast<void*>(&state_b), 0, sizeof(state_b));
    mahcu::u32 deal_a = 0U;
    mahcu::u32 deal_b = 0U;

    mahcu::reset_with_seed(tables, state_a, kSeed, deal_a, config);
    mahcu::reset_with_seed(tables, state_b, kSeed, deal_b, config);

    mahcu::WallRng policy_rng{0xC0FFEE9876543210ULL};
    for (int step = 0; step < 150; ++step) {
        mahcu::State cmp_a = state_a;
        mahcu::State cmp_b = state_b;
        clear_state_padding(cmp_a);
        clear_state_padding(cmp_b);
        ASSERT_TRUE(
            std::ranges::equal(
                std::as_bytes(std::span<const mahcu::State, 1>(&cmp_a, 1)),
                std::as_bytes(std::span<const mahcu::State, 1>(&cmp_b, 1))
            )
        ) << "step="
          << step;
        ASSERT_EQ(deal_a, deal_b) << "step=" << step;
        for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
            ASSERT_EQ(
                std::bit_cast<std::uint32_t>(state_a.rewards[seat]),
                std::bit_cast<std::uint32_t>(state_b.rewards[seat])
            );
        }

        mahcu::Observation obs_a{};
        mahcu::Observation obs_b{};
        mahcu::observe(tables, state_a, obs_a);
        mahcu::observe(tables, state_b, obs_b);
        clear_observation_padding(obs_a);
        clear_observation_padding(obs_b);
        ASSERT_TRUE(
            std::ranges::equal(
                std::as_bytes(std::span<const mahcu::Observation, 1>(&obs_a, 1)),
                std::as_bytes(std::span<const mahcu::Observation, 1>(&obs_b, 1))
            )
        ) << "step="
          << step;

        if (state_a.terminated || state_a.truncated) {
            mahcu::reset_with_seed(tables, state_a, kSeed, deal_a, config);
            mahcu::reset_with_seed(tables, state_b, kSeed, deal_b, config);
            continue;
        }

        const int action = mahcu::choose_self_play_action(state_a, policy_rng);
        ASSERT_EQ(state_a.legal_action_mask[action], 1U);
        mahcu::step_with_seed(tables, state_a, action, kSeed, deal_a, config);
        mahcu::step_with_seed(tables, state_b, action, kSeed, deal_b, config);
    }

    // Distinct seeds must produce distinct initial observations/states.
    mahcu::State state_other{};
    std::memset(static_cast<void*>(&state_other), 0, sizeof(state_other));
    mahcu::u32 deal_other = 0U;
    mahcu::reset_with_seed(tables, state_other, kSeed + 1ULL, deal_other, config);
    clear_state_padding(state_other);
    mahcu::State cmp_a = state_a;
    clear_state_padding(cmp_a);
    EXPECT_FALSE(
        std::ranges::equal(
            std::as_bytes(std::span<const mahcu::State, 1>(&cmp_a, 1)),
            std::as_bytes(std::span<const mahcu::State, 1>(&state_other, 1))
        )
    );
}

TEST(HostUnit, G4DeviceProfileAndRtx5070Preservation) {
    using hydra3::make_device_profile;
    constexpr std::size_t kM = std::size_t{1024U} * 1024U;
    constexpr std::size_t kG = kM * 1024U;

    const auto rtx = make_device_profile(48, 48U * kM, 30U * kM, 128U * kM, 12U * kG, false);
    EXPECT_FALSE(rtx.is_g4);
    EXPECT_FALSE(rtx.forced_g4_env);
    EXPECT_EQ(rtx.enc_train_chunk_w512, 256);
    EXPECT_EQ(rtx.enc_rollout_chunk_w512, 128);
    EXPECT_EQ(rtx.sm_grid(3U), 144U);
    EXPECT_EQ(rtx.sm_grid(6U), 288U);
    EXPECT_EQ(rtx.sm_grid_i(3), 144);
    EXPECT_EQ(rtx.cublas_ws_bytes, 32U * kM);
    EXPECT_EQ(rtx.cublas_splitk_max_ws, 0U);
    EXPECT_EQ(rtx.cublas_splitk_sweep_lim, 4);
    EXPECT_EQ(rtx.cublas_splitk_min_k, 4096);
    EXPECT_FALSE(rtx.cublas_use_g4_splitk_grid);
    EXPECT_FALSE(rtx.cublas_probe_inplace_dw);
    EXPECT_EQ(rtx.init_perm_cap, 2U * kM);
    EXPECT_FALSE(rtx.enable_w512_attnres_l2_persist);
    EXPECT_FALSE(rtx.use_wide_bucket_steps);
    EXPECT_EQ(rtx.anchor_chunk_b, 1024);
    EXPECT_EQ(rtx.anchor_cand_cap, 16384);

    const auto g4 = make_device_profile(188, 128U * kM, 64U * kM, 128U * kM, 96U * kG, false);
    EXPECT_TRUE(g4.is_g4);
    EXPECT_FALSE(g4.forced_g4_env);
    EXPECT_EQ(g4.enc_train_chunk_w512, 1024);
    EXPECT_EQ(g4.enc_rollout_chunk_w512, 256);
    EXPECT_EQ(g4.sm_grid(3U), 564U);
    EXPECT_EQ(g4.sm_grid(6U), 1128U);
    EXPECT_EQ(g4.sm_grid_i(6), 1128);
    EXPECT_EQ(g4.cublas_ws_bytes, 128U * kM);
    EXPECT_EQ(g4.cublas_splitk_max_ws, 0U);
    EXPECT_EQ(g4.cublas_splitk_sweep_lim, 8);
    EXPECT_EQ(g4.cublas_splitk_min_k, 2048);
    EXPECT_TRUE(g4.cublas_use_g4_splitk_grid);
    EXPECT_TRUE(g4.cublas_probe_inplace_dw);
    EXPECT_EQ(g4.init_perm_cap, 8U * kM);
    EXPECT_TRUE(g4.enable_w512_attnres_l2_persist);
    EXPECT_TRUE(g4.use_wide_bucket_steps);
    EXPECT_EQ(g4.anchor_chunk_b, 2048);
    EXPECT_EQ(g4.anchor_cand_cap, 32768);

    const auto h100 =
        make_device_profile(114, 50U * kM, 25U * kM, 128U * kM, 80U * kG, false, 9, 0);
    EXPECT_TRUE(h100.is_g4);
    EXPECT_TRUE(h100.is_h100);
    EXPECT_EQ(h100.cc_major, 9);
    EXPECT_EQ(h100.cc_minor, 0);
    EXPECT_FALSE(h100.forced_g4_env);
    EXPECT_EQ(h100.sm_grid(6U), 684U);
    EXPECT_EQ(h100.cublas_ws_bytes, 128U * kM);
    EXPECT_EQ(h100.cublas_splitk_max_ws, 16U * kM);
    EXPECT_FALSE(h100.cublas_use_g4_splitk_grid);
    EXPECT_TRUE(h100.cublas_use_h100_splitk_grid);
    EXPECT_TRUE(h100.cublas_probe_hopper_clusters);
    EXPECT_TRUE(h100.cublas_probe_inplace_dw);
    EXPECT_EQ(h100.h100_enc_strip_batch, 0);
    EXPECT_FALSE(h100.enable_w512_attnres_l2_persist);
    EXPECT_EQ(h100.anchor_chunk_b, 2048);

    const auto forced =
        make_device_profile(48, 48U * kM, 30U * kM, 128U * kM, 12U * kG, true, 12, 0);
    EXPECT_TRUE(forced.is_g4);
    EXPECT_FALSE(forced.is_h100);
    EXPECT_EQ(forced.cc_major, 12);
    EXPECT_TRUE(forced.forced_g4_env);
    EXPECT_EQ(forced.enc_train_chunk_w512, 256);
    EXPECT_EQ(forced.enc_rollout_chunk_w512, 128);
    EXPECT_EQ(forced.sm_grid(6U), 288U);
    EXPECT_EQ(forced.cublas_ws_bytes, 32U * kM);
    EXPECT_EQ(forced.init_perm_cap, 2U * kM);
    EXPECT_FALSE(forced.enable_w512_attnres_l2_persist);
    EXPECT_EQ(forced.anchor_chunk_b, 1024);
    EXPECT_EQ(forced.anchor_cand_cap, 16384);
}

TEST(HostUnit, WallRngAdjacentGamesAndDealsAreIndependent) {
    constexpr int kGames = 1024;
    constexpr int kHandSize = 13;
    constexpr mahcu::u64 kBaseSeed = 72285ULL;

    auto shared_opening_tiles = [](const std::array<mahcu::i8, mahcu::kPhysicalTiles>& a,
                                   const std::array<mahcu::i8, mahcu::kPhysicalTiles>& b) -> int {
        std::array<int, mahcu::kTileTypesWithRed> ca{};
        std::array<int, mahcu::kTileTypesWithRed> cb{};
        // Opening hand for seat 0 comes from the top of the dealt wall.
        for (int i = 0; i < kHandSize; ++i) {
            ++ca[static_cast<std::size_t>(a[static_cast<std::size_t>(i)])];
            ++cb[static_cast<std::size_t>(b[static_cast<std::size_t>(i)])];
        }
        int shared = 0;
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            shared += std::min(ca[static_cast<std::size_t>(t)], cb[static_cast<std::size_t>(t)]);
        }
        return shared;
    };

    // 1. Verify all 1024 * 135 initial shuffle RNG states are distinct (regression from 1,158).
    std::unordered_set<mahcu::u64> distinct_states;
    distinct_states.reserve(static_cast<std::size_t>(kGames) * 140U);
    std::vector<std::array<mahcu::i8, mahcu::kPhysicalTiles>> walls_d0(
        static_cast<std::size_t>(kGames)
    );
    std::vector<std::array<mahcu::i8, mahcu::kPhysicalTiles>> walls_d1(
        static_cast<std::size_t>(kGames)
    );
    for (int g = 0; g < kGames; ++g) {
        const mahcu::u64 s = mahcu::lane_seed(kBaseSeed, g);
        mahcu::WallRng rng = mahcu::wall_rng_init(s, 0U);
        for (int idx = mahcu::kPhysicalTiles - 1; idx > 0; --idx) {
            (void)mahcu::splitmix64(rng.state);
            distinct_states.insert(rng.state);
        }
        mahcu::shuffle_wall(s, 0U, walls_d0[static_cast<std::size_t>(g)].data());
        mahcu::shuffle_wall(s, 1U, walls_d1[static_cast<std::size_t>(g)].data());
    }
    EXPECT_EQ(distinct_states.size(), static_cast<std::size_t>(kGames) * 135U);

    // 2. Adjacent games at B=1024 must match the independent expectation (~3.87, NOT 9.61).
    double sum_adj = 0.0;
    for (int g = 0; g + 1 < kGames; ++g) {
        sum_adj += static_cast<double>(shared_opening_tiles(
            walls_d0[static_cast<std::size_t>(g)],
            walls_d0[static_cast<std::size_t>(g + 1)]
        ));
    }
    const double mean_adj = sum_adj / static_cast<double>(kGames - 1);
    EXPECT_GT(mean_adj, 3.55) << "mean_adj=" << mean_adj;
    EXPECT_LT(mean_adj, 4.20) << "mean_adj=" << mean_adj;

    // 3. Consecutive deals within the same game must also be independent (~3.87).
    double sum_deal = 0.0;
    for (int g = 0; g < kGames; ++g) {
        sum_deal += static_cast<double>(shared_opening_tiles(
            walls_d0[static_cast<std::size_t>(g)],
            walls_d1[static_cast<std::size_t>(g)]
        ));
    }
    const double mean_deal = sum_deal / static_cast<double>(kGames);
    EXPECT_GT(mean_deal, 3.55) << "mean_deal=" << mean_deal;
    EXPECT_LT(mean_deal, 4.20) << "mean_deal=" << mean_deal;

    // 4. Duplicate-deal pairing stays 100% bit-identical for matching (seed, deal).
    std::array<mahcu::i8, mahcu::kPhysicalTiles> dup_a{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> dup_b{};
    const mahcu::u64 dup_seed = mahcu::lane_seed(kBaseSeed, 42);
    mahcu::shuffle_wall(dup_seed, 3U, dup_a.data());
    mahcu::shuffle_wall(dup_seed, 3U, dup_b.data());
    EXPECT_EQ(dup_a, dup_b);
}

}  // namespace
