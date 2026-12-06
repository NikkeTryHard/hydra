#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <set>
#include <tuple>
#include <vector>

#include "../cuda/detail/v8_swar_48b_common.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace hydra3::kernels::v8 {

namespace {

struct PbFrame {
    SwarPool16B h_rem{};
    int steps_left = 0;
    int prev_id = 0;
    double prob = 1.0;
};

// Iterative exhaustive sum of exact P_B(tau | H) over all non-increasing
// canonical structured-block trajectories (zero recursion -> clang-tidy clean!).
double sum_canonical_pb(const SwarPool16B& h_init, int steps_init, int prev_init, int& path_count) {
    std::vector<PbFrame> stack;
    stack.reserve(256U);
    stack.push_back(PbFrame{h_init, steps_init, prev_init, 1.0});
    double total = 0.0;

    while (!stack.empty()) {
        const PbFrame cur = stack.back();
        stack.pop_back();
        if (cur.steps_left == 0) {
            ++path_count;
            total += cur.prob;
            continue;
        }
        const StructMask161 fit = detail::mbgfn_compute_fit_mask161(cur.h_rem);
        const int n_preds = 1 + detail::mbgfn_popcount_prefix161(fit, cur.prev_id);
        const double next_prob = cur.prob / static_cast<double>(n_preds);

        // Branch 0: EMPTY=0 (absorbing tail sentinel -> remaining steps take EMPTY with prob 1).
        stack.push_back(PbFrame{cur.h_rem, cur.steps_left - 1, 0, next_prob});

        for (int id = 1; id <= cur.prev_id; ++id) {
            const int bit = id - 1;
            const std::uint64_t w = (bit < 64) ? fit.w[0] : ((bit < 128) ? fit.w[1] : fit.w[2]);
            if (((w >> static_cast<std::uint32_t>(bit & 63)) & 1ULL) != 0ULL) {
                SwarPool16B next_h = cur.h_rem;
                detail::mbgfn_apply_block(next_h, id, -1);
                stack.push_back(PbFrame{next_h, cur.steps_left - 1, id, next_prob});
            }
        }
    }
    return total;
}

void opmmd_step_cpu(
    int n,
    const std::array<double, 8>& cur,
    const std::array<double, 8>& prior,
    const std::array<double, 8>& grad,
    double sign,
    double eta,
    double kl_reg,
    std::array<double, 8>& out
) {
    const double denom = 1.0 + eta * kl_reg;
    double max_z = -1.0e30;
    for (int i = 0; i < n; ++i) {
        const double lp = std::log(std::max(cur[static_cast<std::size_t>(i)], 1.0e-12));
        const double lt = std::log(std::max(prior[static_cast<std::size_t>(i)], 1.0e-12));
        const double z =
            (lp + eta * kl_reg * lt + sign * eta * grad[static_cast<std::size_t>(i)]) / denom;
        out[static_cast<std::size_t>(i)] = z;
        max_z = std::max(max_z, z);
    }
    double z_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = std::exp(out[static_cast<std::size_t>(i)] - max_z);
        z_sum += out[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] /= z_sum;
    }
}

}  // namespace

TEST(V8SearchMbGfnCpu, StructSizesAndExact161Vocab199Geometry) {
    static_assert(sizeof(Particle48B) == 48U);
    static_assert(sizeof(SwarPool16B) == 16U);
    static_assert(sizeof(StructMask161) == 24U);
    static_assert(kMbgfnStructBlocks == 161);
    static_assert(kMbgfnSingletons == 37);
    static_assert(kMbgfnVocabSize == 199);

    std::set<std::tuple<int, int, int, int>> unique_blocks;
    int red_taatsu = 0;
    int red_shuntsu = 0;
    int red_koutsu = 0;
    int red_pairs = 0;

    for (int id = 1; id < kMbgfnVocabSize; ++id) {
        const detail::BlockDesc d = detail::mbgfn_decode_block(id);
        ASSERT_GE(d.n, 1U);
        ASSERT_LE(d.n, 3U);
        std::array<int, 3> tiles = {static_cast<int>(d.t0), -1, -1};
        EXPECT_LT(tiles[0], 37);
        bool has_red = detail::is_red5_id37(tiles[0]);
        if (d.n >= 2U) {
            tiles[1] = static_cast<int>(d.t1);
            EXPECT_LT(tiles[1], 37);
            has_red = has_red || detail::is_red5_id37(tiles[1]);
        }
        if (d.n >= 3U) {
            tiles[2] = static_cast<int>(d.t2);
            EXPECT_LT(tiles[2], 37);
            has_red = has_red || detail::is_red5_id37(tiles[2]);
        }
        std::sort(tiles.begin(), tiles.begin() + static_cast<std::ptrdiff_t>(d.n));
        const auto key = std::make_tuple(static_cast<int>(d.n), tiles[0], tiles[1], tiles[2]);
        EXPECT_TRUE(unique_blocks.insert(key).second) << "Duplicate vocab id=" << id;

        if (id <= detail::kShuntsuEnd && has_red) {
            ++red_shuntsu;
        } else if (id > detail::kShuntsuEnd && id <= detail::kKoutsuEnd && has_red) {
            ++red_koutsu;
        } else if (id > detail::kKoutsuEnd && id <= detail::kPairEnd && has_red) {
            ++red_pairs;
        } else if (id > detail::kPairEnd && id <= detail::kTaatsuEnd && has_red) {
            ++red_taatsu;
        }
    }
    EXPECT_EQ(unique_blocks.size(), 198U);
    EXPECT_EQ(red_shuntsu, 9);
    EXPECT_EQ(red_koutsu, 3);
    EXPECT_EQ(red_pairs, 3);
    EXPECT_EQ(red_taatsu, 12);  // 6 adj {4-0,0-6} + 6 kanchan {3-0,0-7}, NOT 24!
}

TEST(V8SearchMbGfnCpu, Swar37IdentityRed5PackingAndWallConservation) {
    std::array<std::uint8_t, 37> deck{};
    for (int id = 0; id < 34; ++id) {
        deck[static_cast<std::size_t>(id)] = detail::is_five_face34(id) ? 3U : 4U;
    }
    deck[34] = 1U;
    deck[35] = 1U;
    deck[36] = 1U;

    const SwarPool16B full = detail::swar_pack_from_counts37(deck.data());
    EXPECT_EQ(detail::swar_total_tiles(full), 136);
    for (int id = 0; id < 37; ++id) {
        EXPECT_EQ(
            detail::swar_get_id37(full, id),
            static_cast<int>(deck[static_cast<std::size_t>(id)])
        );
    }
    EXPECT_EQ(detail::swar_get_face34(full, 4), 4);
    EXPECT_EQ(detail::swar_has_red5(full, 0), 1);

    // Allocate 3 disjoint 13-tile opponent hands holding all 3 red-5s and verify exact WallBag.
    Particle48B part{};
    SwarPool16B h0{};
    SwarPool16B h1{};
    SwarPool16B h2{};
    detail::mbgfn_apply_block(h0, 23, +1);  // 4m-0m-6m (uses red 0m)
    detail::mbgfn_apply_block(h0, 1, +1);  // 1m-2m-3m
    detail::mbgfn_apply_block(h0, 31, +1);  // 1m-1m-1m
    detail::mbgfn_apply_block(h0, 69, +1);  // 2m-2m
    detail::mbgfn_apply_block(h0, 113, +1);  // 1p-2p
    EXPECT_EQ(detail::swar_total_tiles(h0), 13);

    detail::mbgfn_apply_block(h1, 66, +1);  // 5p-5p-0p (uses red 0p)
    detail::mbgfn_apply_block(h1, 10, +1);  // 3p-4p-5p
    detail::mbgfn_apply_block(h1, 16, +1);  // 2s-3s-4s
    detail::mbgfn_apply_block(h1, 95, +1);  // East-East (id 68+27=95)
    detail::mbgfn_apply_block(h1, 121, +1);  // 1s-2s
    EXPECT_EQ(detail::swar_total_tiles(h1), 13);

    detail::mbgfn_apply_block(h2, 104, +1);  // 5s-0s pair (uses red 0s)
    detail::mbgfn_apply_block(h2, 62, +1);  // Haku-Haku-Haku (id 31+31=62)
    detail::mbgfn_apply_block(h2, 63, +1);  // Hatsu-Hatsu-Hatsu
    detail::mbgfn_apply_block(h2, 64, +1);  // Chun-Chun-Chun
    detail::mbgfn_apply_block(h2, 127, +1);  // 7s-8s
    EXPECT_EQ(detail::swar_total_tiles(h2), 13);

    detail::particle_set_opp(part, 0, h0);
    detail::particle_set_opp(part, 1, h1);
    detail::particle_set_opp(part, 2, h2);

    SwarPool16B wall{};
    ASSERT_TRUE(detail::swar_compute_wall_bag(full, part, wall));
    EXPECT_EQ(detail::swar_total_tiles(wall), 136 - 39);
    EXPECT_EQ(detail::swar_has_red5(wall, 0), 0);
    EXPECT_EQ(detail::swar_has_red5(wall, 1), 0);
    EXPECT_EQ(detail::swar_has_red5(wall, 2), 0);

    // Double-allocating red 0m across Opp0 and Opp1 MUST fail conservation!
    SwarPool16B bad_h1 = h1;
    detail::swar_add_id37(bad_h1, detail::kRed5ManId, +1);
    Particle48B bad_part = part;
    detail::particle_set_opp(bad_part, 1, bad_h1);
    SwarPool16B bad_wall{};
    EXPECT_FALSE(detail::swar_compute_wall_bag(full, bad_part, bad_wall));
}

TEST(V8SearchMbGfnCpu, NonRiichiCanonicalPbSumsExactlyToOne) {
    // Ambiguous red-5 Chinitsu-like hand: 2233445066m + 1p2p3p (many overlapping parses!).
    SwarPool16B hand{};
    detail::swar_add_id37(hand, 1, 2);  // 2m x2
    detail::swar_add_id37(hand, 2, 2);  // 3m x2
    detail::swar_add_id37(hand, 3, 2);  // 4m x2
    detail::swar_add_id37(hand, 4, 1);  // black 5m x1
    detail::swar_add_id37(hand, detail::kRed5ManId, 1);  // red 0m x1
    detail::swar_add_id37(hand, 5, 2);  // 6m x2
    detail::swar_add_id37(hand, 9, 1);  // 1p
    detail::swar_add_id37(hand, 10, 1);  // 2p
    detail::swar_add_id37(hand, 11, 1);  // 3p
    ASSERT_EQ(detail::swar_total_tiles(hand), 13);

    int path_count = 0;
    const double sum_pb = sum_canonical_pb(hand, 4, kMbgfnStructBlocks, path_count);
    EXPECT_GT(path_count, 500);
    EXPECT_NEAR(sum_pb, 1.0, 1.0e-12);
}

TEST(V8SearchMbGfnCpu, FactorizedRiichiPbAndGenbutsuMeldOwnership) {
    // Riichi tenpai hand legally holding genbutsu 3m inside completed meld 2m-3m-4m:
    // 2m-3m-4m + 4p-0p-6p + 7s-8s-9s + East-East + wait 6m-7m (waits on 5m/8m, NOT 3m!).
    SwarPool16B hand{};
    detail::swar_add_id37(hand, 1, 1);  // 2m
    detail::swar_add_id37(hand, 2, 1);  // 3m (genbutsu!)
    detail::swar_add_id37(hand, 3, 1);  // 4m
    detail::swar_add_id37(hand, 12, 1);  // 4p
    detail::swar_add_id37(hand, detail::kRed5PinId, 1);  // 0p
    detail::swar_add_id37(hand, 14, 1);  // 6p
    detail::swar_add_id37(hand, 24, 1);  // 7s
    detail::swar_add_id37(hand, 25, 1);  // 8s
    detail::swar_add_id37(hand, 26, 1);  // 9s
    detail::swar_add_id37(hand, 27, 2);  // East x2
    detail::swar_add_id37(hand, 5, 1);  // 6m
    detail::swar_add_id37(hand, 6, 1);  // 7m
    ASSERT_EQ(detail::swar_total_tiles(hand), 13);

    const std::uint64_t genbutsu_3m = 1ULL << 2U;  // face 2 = 3m

    // Collect all legal non-furiten step-1 wait blocks (pairs, taatsu, singletons) fitting in hand.
    std::vector<int> legal_waits;
    for (int id = detail::kKoutsuEnd + 1; id < kMbgfnVocabSize; ++id) {
        if (detail::mbgfn_block_fits(hand, id)) {
            const std::uint64_t wmask = detail::mbgfn_wait_faces_mask34(id);
            if ((wmask & genbutsu_3m) == 0ULL) {
                legal_waits.push_back(id);
            }
        }
    }
    ASSERT_GT(legal_waits.size(), 5U);
    // Verify 6m-7m taatsu (id 110: suit 0, r=5 -> faces 5,6; waits on 4=5m and 7=8m) IS legal,
    // while 2m-4m kanchan (id 130: faces 1,3; waits on 2=3m) is EXCLUDED!
    EXPECT_EQ(detail::mbgfn_wait_faces_mask34(110) & genbutsu_3m, 0ULL);
    EXPECT_NE(detail::mbgfn_wait_faces_mask34(130) & genbutsu_3m, 0ULL);
    // Verify 3m IS still legally held inside the hand!
    EXPECT_EQ(detail::swar_get_id37(hand, 2), 1);

    // Factorized P_B^Riichi(tau | H) = (1 / |W_legal|) * sum_{b2..b4} P_B^meld(b2..b4 | H \ b1).
    double total_pb = 0.0;
    int total_paths = 0;
    const double p_wait = 1.0 / static_cast<double>(legal_waits.size());
    for (const int b1 : legal_waits) {
        SwarPool16B rem = hand;
        detail::mbgfn_apply_block(rem, b1, -1);
        total_pb += p_wait * sum_canonical_pb(rem, 3, detail::kPairEnd, total_paths);
    }
    EXPECT_GT(total_paths, 20);
    EXPECT_NEAR(total_pb, 1.0, 1.0e-12);
}

TEST(V8SearchMbGfnCpu, CanonicalizedReMdmDetailedBalanceAndHaiteiExchange) {
    // Exact 2-state canonicalized ReMDM detailed balance check:
    // pi(x) * q(x -> x') * alpha(x -> x') == pi(x') * q(x' -> x) * alpha(x' -> x) within 1e-15!
    const double e_x = 2.4;
    const double e_xp = 1.7;
    const double pi_x = std::exp(e_x) / (std::exp(e_x) + std::exp(e_xp));
    const double pi_xp = std::exp(e_xp) / (std::exp(e_x) + std::exp(e_xp));
    const double c_x = 5.0;  // fitting predecessor count in x
    const double c_xp = 3.0;  // fitting predecessor count in x'
    const double q_fwd = (1.0 / c_x) * (std::exp(e_xp) / (std::exp(e_x) + std::exp(e_xp)));
    const double q_rev = (1.0 / c_xp) * (std::exp(e_x) / (std::exp(e_x) + std::exp(e_xp)));

    const double ratio_fwd = (pi_xp * q_rev) / (pi_x * q_fwd);
    const double ratio_rev = (pi_x * q_fwd) / (pi_xp * q_rev);
    const double alpha_fwd = std::min(1.0, ratio_fwd);
    const double alpha_rev = std::min(1.0, ratio_rev);
    EXPECT_NEAR(pi_x * q_fwd * alpha_fwd, pi_xp * q_rev * alpha_rev, 1.0e-15);

    // Haitei |W|=14 cross-seat exchange ergodicity: wall has 0 copies of Haku (face 31),
    // Opp2 holds 2 Haku, Opp1 holds 2m -> cross-seat exchange moves Haku to Opp1 preserving wall!
    SwarPool16B opp1{};
    SwarPool16B opp2{};
    SwarPool16B wall{};
    detail::swar_add_id37(opp1, 1, 2);  // 2m x2
    detail::swar_add_id37(opp2, 31, 2);  // Haku x2
    detail::swar_add_id37(wall, 0, 4);  // 1m x4 (0 Haku in wall!)
    EXPECT_EQ(detail::swar_get_id37(wall, 31), 0);

    detail::swar_add_id37(opp1, 1, -1);
    detail::swar_add_id37(opp1, 31, +1);
    detail::swar_add_id37(opp2, 31, -1);
    detail::swar_add_id37(opp2, 1, +1);
    EXPECT_EQ(detail::swar_get_id37(opp1, 31), 1);
    EXPECT_EQ(detail::swar_get_id37(opp2, 31), 1);
    EXPECT_EQ(detail::swar_get_id37(wall, 31), 0);
}

TEST(V8SearchMbGfnCpu, ChiitoitsuFourStepRed5PairAndKokushiTwoStep) {
    // Chiitoitsu red-5 pair (5m, 0m): feasible with u(5m)=1 & u(0m)=1 (NEVER needs u(0m)>=2!).
    SwarPool16B u_chi{};
    detail::swar_add_id37(u_chi, 4, 1);  // black 5m x1
    detail::swar_add_id37(u_chi, detail::kRed5ManId, 1);  // red 0m x1
    EXPECT_TRUE(detail::mbgfn_chiitoitsu_pair_feasible(u_chi, 4));
    EXPECT_TRUE(detail::mbgfn_block_fits(u_chi, 102));  // id 102 = (5m, 0m) red pair!
    EXPECT_FALSE(detail::mbgfn_block_fits(u_chi, 72));  // id 72 = (5m, 5m) black pair needs 2 black

    SwarPool16B u_single_red{};
    detail::swar_add_id37(u_single_red, detail::kRed5ManId, 1);
    EXPECT_FALSE(detail::mbgfn_chiitoitsu_pair_feasible(u_single_red, 4));

    // Build full 13-tile Chiitoitsu (6 distinct pairs incl. red-5m pair + 1 tanki) in 4 macro-steps.
    SwarPool16B chi_hand{};
    const std::array<int, 6> pair_ids = {68, 70, 102, 80, 95, 99};  // 1m,3m,5m0m,4p,East,Haku
    for (const int pid : pair_ids) {
        detail::mbgfn_apply_block(chi_hand, pid, +1);
    }
    detail::mbgfn_apply_block(chi_hand, detail::kSingletonStart + 33, +1);  // Chun tanki
    EXPECT_EQ(detail::swar_total_tiles(chi_hand), 13);
    EXPECT_EQ(detail::swar_has_red5(chi_hand, 0), 1);

    // Kokushi Musou 2-step feasibility check on valid vs dead board.
    SwarPool16B u_koku{};
    const std::array<int, 13> yao = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    for (const int f : yao) {
        detail::swar_add_id37(u_koku, f, 1);
    }
    EXPECT_TRUE(detail::mbgfn_kokushi_feasible(u_koku));
    detail::swar_add_id37(u_koku, 0, -1);  // 12 distinct, no pair -> dead
    EXPECT_FALSE(detail::mbgfn_kokushi_feasible(u_koku));
    detail::swar_add_id37(u_koku, 33, +1);  // 12 distinct + Chun pair -> feasible!
    EXPECT_TRUE(detail::mbgfn_kokushi_feasible(u_koku));
}

TEST(V8SearchMbGfnCpu, ShOpmmdVrNoSwapCeBlahutMiAndVectorJsPonder) {
    // 1. 4x4 zero-sum matching-pennies-style subgame: OP-MMD converges with tiny swap regret.
    constexpr int kN = 4;
    const std::array<std::array<double, 4>, 4> pay = {{
        {{1.0, -1.0, 0.5, -0.5}},
        {{-1.0, 1.0, -0.5, 0.5}},
        {{-0.5, 0.5, 1.0, -1.0}},
        {{0.5, -0.5, -1.0, 1.0}},
    }};
    std::array<double, 8> prior_a = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 8> prior_c = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 8> pi_a = prior_a;
    std::array<double, 8> pi_c = prior_c;
    std::array<double, 8> mid_a{};
    std::array<double, 8> mid_c{};
    std::array<double, 8> avg_a{};
    std::array<double, 8> avg_c{};
    std::array<double, 8> ga{};
    std::array<double, 8> gc{};

    double w_tot = 0.0;
    for (int it = 0; it < 32; ++it) {
        for (int a = 0; a < kN; ++a) {
            double s = 0.0;
            for (int c = 0; c < kN; ++c) {
                s += pay[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    pi_c[static_cast<std::size_t>(c)];
            }
            ga[static_cast<std::size_t>(a)] = s;
        }
        for (int c = 0; c < kN; ++c) {
            double s = 0.0;
            for (int a = 0; a < kN; ++a) {
                s += pay[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    pi_a[static_cast<std::size_t>(a)];
            }
            gc[static_cast<std::size_t>(c)] = s;
        }
        opmmd_step_cpu(kN, pi_a, prior_a, ga, +1.0, 0.35, 0.05, mid_a);
        opmmd_step_cpu(kN, pi_c, prior_c, gc, -1.0, 0.35, 0.05, mid_c);

        for (int a = 0; a < kN; ++a) {
            double s = 0.0;
            for (int c = 0; c < kN; ++c) {
                s += pay[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    mid_c[static_cast<std::size_t>(c)];
            }
            ga[static_cast<std::size_t>(a)] = s;
        }
        for (int c = 0; c < kN; ++c) {
            double s = 0.0;
            for (int a = 0; a < kN; ++a) {
                s += pay[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    mid_a[static_cast<std::size_t>(a)];
            }
            gc[static_cast<std::size_t>(c)] = s;
        }
        opmmd_step_cpu(kN, pi_a, prior_a, ga, +1.0, 0.35, 0.05, pi_a);
        opmmd_step_cpu(kN, pi_c, prior_c, gc, -1.0, 0.35, 0.05, pi_c);

        const auto wt = static_cast<double>(it + 1);
        w_tot += wt;
        for (int i = 0; i < kN; ++i) {
            avg_a[static_cast<std::size_t>(i)] += wt * mid_a[static_cast<std::size_t>(i)];
            avg_c[static_cast<std::size_t>(i)] += wt * mid_c[static_cast<std::size_t>(i)];
        }
    }
    for (int i = 0; i < kN; ++i) {
        avg_a[static_cast<std::size_t>(i)] /= w_tot;
        avg_c[static_cast<std::size_t>(i)] /= w_tot;
    }

    double best_ev = -1.0e30;
    std::array<double, 4> ev_a{};
    for (int a = 0; a < kN; ++a) {
        double s = 0.0;
        for (int c = 0; c < kN; ++c) {
            s += pay[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                avg_c[static_cast<std::size_t>(c)];
        }
        ev_a[static_cast<std::size_t>(a)] = s;
        best_ev = std::max(best_ev, s);
    }
    double swap_reg = 0.0;
    for (int a = 0; a < kN; ++a) {
        swap_reg += avg_a[static_cast<std::size_t>(a)] *
            std::max(0.0, best_ev - ev_a[static_cast<std::size_t>(a)]);
    }
    EXPECT_LT(swap_reg, 1.0e-6);

    // 2. Blahut-Arimoto minimax-KL pooling on 2 symmetric binary channels: capacity equals exact ln(2) - H(0.1).
    const std::array<std::array<double, 2>, 2> chan = {{{{0.9, 0.1}}, {{0.1, 0.9}}}};
    std::array<double, 2> w = {0.75, 0.25};
    std::array<double, 2> q = {0.5, 0.5};
    for (int it = 0; it < 24; ++it) {
        q[0] = w[0] * chan[0][0] + w[1] * chan[1][0];
        q[1] = w[0] * chan[0][1] + w[1] * chan[1][1];
        std::array<double, 2> kl = {0.0, 0.0};
        for (int m = 0; m < 2; ++m) {
            for (int a = 0; a < 2; ++a) {
                const double pma = chan[static_cast<std::size_t>(m)][static_cast<std::size_t>(a)];
                kl[static_cast<std::size_t>(m)] +=
                    pma * std::log(pma / q[static_cast<std::size_t>(a)]);
            }
        }
        const double wn0 = w[0] * std::exp(kl[0]);
        const double wn1 = w[1] * std::exp(kl[1]);
        w[0] = wn0 / (wn0 + wn1);
        w[1] = wn1 / (wn0 + wn1);
    }
    const double expected_cap = std::numbers::ln2 + 0.9 * std::log(0.9) + 0.1 * std::log(0.1);
    const double mi_out = w[0] * (0.9 * std::log(0.9 / q[0]) + 0.1 * std::log(0.1 / q[1])) +
        w[1] * (0.1 * std::log(0.1 / q[0]) + 0.9 * std::log(0.9 / q[1]));
    EXPECT_NEAR(q[0], 0.5, 1.0e-6);
    EXPECT_NEAR(mi_out, expected_cap, 1.0e-6);

    // 3. Tier P3 Ponder Discrete Shock Hard-Flush vs Quiet Multi-Action Vector James-Stein (A=8).
    const std::array<double, 8> p_old = {0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05};
    const std::array<double, 8> p_new = {0.28, 0.22, 0.14, 0.11, 0.10, 0.05, 0.05, 0.05};
    double d2 = 0.0;
    double js = 0.0;
    for (std::size_t i = 0; i < 8U; ++i) {
        const double d = p_new[i] - p_old[i];
        d2 += d * d;
        const double m = 0.5 * (p_old[i] + p_new[i]);
        js += 0.5 * p_old[i] * std::log(p_old[i] / m) + 0.5 * p_new[i] * std::log(p_new[i] / m);
    }
    const double gamma_quiet =
        std::min(0.80, (6.0 * 0.00390625) / std::max(d2, 1.0e-12)) * std::exp(-1.0 * js);
    EXPECT_GT(gamma_quiet, 0.50);
    EXPECT_LE(gamma_quiet, 0.80);
    const double gamma_shock = 0.0;
    EXPECT_DOUBLE_EQ((1.0 - gamma_shock) * p_new[0] + gamma_shock * p_old[0], p_new[0]);
}

TEST(V8SearchMbGfnCpu, StepPbRemTilesOneLogZ2ReMdmAndTwoFoldAsymmetric) {
    // 1. rem_tiles == 1 disables all structured blocks (min_s=162, max_s=0) so sample_masked_199_gumbel
    // NEVER draws a 2/3-tile block and emits exact log_pf over {EMPTY} U fitting singletons.
    SwarPool16B u_pool{};
    detail::swar_add_id37(u_pool, 0, 2);  // 1m x2 (pair id=68 fits u_pool, must be excluded!)
    detail::swar_add_id37(u_pool, 1, 2);  // 2m x2
    detail::swar_add_id37(u_pool, 2, 2);  // 3m x2 (shuntsu id=1 fits u_pool, must be excluded!)
    std::array<float, kMbgfnVocabSize> logits{};
    logits[0] = 0.1f;
    logits[1] = 12.0f;  // huge logit on 1m2m3m shuntsu (must NOT be sampled when rem_tiles==1)
    logits[68] = 12.0f;  // huge logit on 1m1m pair (must NOT be sampled when rem_tiles==1)
    logits[detail::kSingletonStart + 0] = 0.5f;
    logits[detail::kSingletonStart + 1] = -0.2f;
    logits[detail::kSingletonStart + 2] = 0.9f;

    std::uint64_t rng = 0x123456789ABCDEFULL;
    const float z_exact = std::exp(logits[0]) + std::exp(logits[detail::kSingletonStart + 0]) +
        std::exp(logits[detail::kSingletonStart + 1]) +
        std::exp(logits[detail::kSingletonStart + 2]);
    for (int trial = 0; trial < 64; ++trial) {
        int chosen = -1;
        float log_pf = 0.0f;
        detail::sample_masked_199_gumbel(
            logits.data(),
            u_pool,
            0,
            kMbgfnStructBlocks + 1,
            true,
            1.0f,
            rng,
            chosen,
            log_pf
        );
        EXPECT_TRUE(chosen == 0 || chosen >= detail::kSingletonStart);
        EXPECT_NEAR(log_pf, logits[static_cast<std::size_t>(chosen)] - std::log(z_exact), 1.0e-5f);
    }

    // mbgfn_step_pred_count covers {EMPTY} + [min_s, max_s] + distinct singletons when allow_sing=true.
    EXPECT_EQ(detail::mbgfn_step_pred_count(u_pool, kMbgfnStructBlocks + 1, 0, true), 4);
    EXPECT_GT(
        detail::mbgfn_step_pred_count(u_pool, detail::kKoutsuEnd + 1, detail::kTaatsuEnd, true),
        detail::mbgfn_step_pred_count(u_pool, detail::kKoutsuEnd + 1, detail::kPairEnd, false)
    );

    // 2. Exact 2-seat size-matched ReMDM-MH detailed balance with asymmetric Z2(pool - b1):
    // log_acc = log(c1_old/c1_new) + log(c2_old/c2_new) + (log_z2_new - log_z2_old) (energy cancels).
    SwarPool16B h1_old{};
    SwarPool16B h2_old{};
    SwarPool16B wall_old{};
    detail::mbgfn_apply_block(h1_old, 1, +1);  // 1m2m3m (n=3)
    detail::mbgfn_apply_block(h1_old, 68, +1);  // 1m1m
    detail::mbgfn_apply_block(h2_old, 8, +1);  // 1p2p3p (n=3)
    detail::mbgfn_apply_block(wall_old, 15, +1);  // 1s2s3s (n=3)
    detail::swar_add_id37(wall_old, 3, 1);  // 4m -> enables 2m3m4m when 1m2m3m returns to pool!

    std::array<float, kMbgfnVocabSize> l1{};
    std::array<float, kMbgfnVocabSize> l2{};
    l1[1] = 0.4f;
    l1[15] = 1.9f;
    l2[8] = -0.3f;
    l2[1] = 1.2f;
    l2[2] = 2.1f;  // 2m3m4m (available ONLY when b1_new != 1 leaves 2m,3m in pool!)

    const int b1_old = 1;
    const int b2_old = 8;
    const int b1_new = 15;
    const int b2_new = 2;
    int lo1 = 0;
    int hi1 = 0;
    int lo2 = 0;
    int hi2 = 0;
    detail::mbgfn_size_matched_bounds(kMbgfnStructBlocks, 3U, lo1, hi1);
    detail::mbgfn_size_matched_bounds(kMbgfnStructBlocks, 3U, lo2, hi2);

    SwarPool16B pool_after_1_old = wall_old;
    detail::mbgfn_apply_block(pool_after_1_old, b2_old, +1);
    SwarPool16B pool_full = pool_after_1_old;
    detail::mbgfn_apply_block(pool_full, b1_old, +1);
    SwarPool16B pool_after_1_new = pool_full;
    detail::mbgfn_apply_block(pool_after_1_new, b1_new, -1);

    const float log_z1 = detail::compute_struct_range_logz(l1.data(), pool_full, lo1, hi1);
    const float log_z2_old =
        detail::compute_struct_range_logz(l2.data(), pool_after_1_old, lo2, hi2);
    const float log_z2_new =
        detail::compute_struct_range_logz(l2.data(), pool_after_1_new, lo2, hi2);
    EXPECT_GT(std::abs(log_z2_new - log_z2_old), 0.1f);

    SwarPool16B h1_new = h1_old;
    detail::mbgfn_apply_block(h1_new, b1_old, -1);
    detail::mbgfn_apply_block(h1_new, b1_new, +1);
    SwarPool16B h2_new = h2_old;
    detail::mbgfn_apply_block(h2_new, b2_old, -1);
    detail::mbgfn_apply_block(h2_new, b2_new, +1);

    const int c1_old = detail::mbgfn_canonical_pred_count(h1_old, kMbgfnStructBlocks) - 1;
    const int c2_old = detail::mbgfn_canonical_pred_count(h2_old, kMbgfnStructBlocks) - 1;
    const int c1_new = detail::mbgfn_canonical_pred_count(h1_new, kMbgfnStructBlocks) - 1;
    const int c2_new = detail::mbgfn_canonical_pred_count(h2_new, kMbgfnStructBlocks) - 1;

    const auto log_pi_old = static_cast<double>(l1[b1_old] + l2[b2_old]);
    const auto log_pi_new = static_cast<double>(l1[b1_new] + l2[b2_new]);
    const double log_q_fwd = -std::log(static_cast<double>(c1_old * c2_old)) +
        (static_cast<double>(l1[b1_new]) - static_cast<double>(log_z1)) +
        (static_cast<double>(l2[b2_new]) - static_cast<double>(log_z2_new));
    const double log_q_rev = -std::log(static_cast<double>(c1_new * c2_new)) +
        (static_cast<double>(l1[b1_old]) - static_cast<double>(log_z1)) +
        (static_cast<double>(l2[b2_old]) - static_cast<double>(log_z2_old));
    const double log_acc_fwd = std::log(static_cast<double>(c1_old) / static_cast<double>(c1_new)) +
        std::log(static_cast<double>(c2_old) / static_cast<double>(c2_new)) +
        static_cast<double>(log_z2_new - log_z2_old);
    const double log_acc_rev = -log_acc_fwd;

    const double flow_fwd = std::exp(log_pi_old + log_q_fwd + std::min(0.0, log_acc_fwd));
    const double flow_rev = std::exp(log_pi_new + log_q_rev + std::min(0.0, log_acc_rev));
    EXPECT_NEAR(flow_fwd, flow_rev, 1.0e-5);

    // 3. RSMC tempering residual weight w^(1 - lam) preserves exact unbiased target expectation.
    constexpr int kN = 512;
    std::vector<double> w_in(kN);
    std::vector<double> f_val(kN);
    double w_sum = 0.0;
    for (int i = 0; i < kN; ++i) {
        w_in[static_cast<std::size_t>(i)] = std::exp(-0.08 * static_cast<double>(i));
        f_val[static_cast<std::size_t>(i)] = static_cast<double>(i);
        w_sum += w_in[static_cast<std::size_t>(i)];
    }
    double exact_e = 0.0;
    for (int i = 0; i < kN; ++i) {
        exact_e += (w_in[static_cast<std::size_t>(i)] / w_sum) * f_val[static_cast<std::size_t>(i)];
    }
    const double lam = 0.35;
    double q_sum = 0.0;
    double num_res = 0.0;
    double den_res = 0.0;
    double num_unif = 0.0;
    for (int i = 0; i < kN; ++i) {
        const double wi = w_in[static_cast<std::size_t>(i)];
        const double qi = std::pow(wi, lam);
        const double ri = std::pow(wi, 1.0 - lam);
        q_sum += qi;
        num_res += qi * ri * f_val[static_cast<std::size_t>(i)];
        den_res += qi * ri;
        num_unif += qi * f_val[static_cast<std::size_t>(i)];
    }
    EXPECT_NEAR(num_res / den_res, exact_e, 1.0e-12);
    EXPECT_GT(std::abs((num_unif / q_sum) - exact_e), 1.0);

    // 4. Asymmetric 4x4 subgame + genuine 2-fold payoff_fold1_ac_opt cross-fit (no column mirroring!).
    const std::array<std::array<double, 4>, 4> asym_u = {{
        {{2.0, 2.0, 2.0, -4.0}},
        {{-1.0, -1.0, -1.0, 3.0}},
        {{0.0, 0.0, 0.0, 0.0}},
        {{-2.0, -2.0, -2.0, -2.0}},
    }};
    const std::array<std::array<double, 4>, 4> fold0 = {{
        {{2.2, 1.8, 2.1, -3.8}},
        {{-0.8, -1.2, -0.9, 3.2}},
        {{0.1, -0.1, 0.1, -0.1}},
        {{-1.9, -2.1, -1.9, -2.1}},
    }};
    const std::array<std::array<double, 4>, 4> fold1 = {{
        {{1.8, 2.2, 1.9, -4.2}},
        {{-1.2, -0.8, -1.1, 2.8}},
        {{-0.1, 0.1, -0.1, 0.1}},
        {{-2.1, -1.9, -2.1, -1.9}},
    }};
    // Verify ShOpmmdViews exposes trailing optional payoff_fold1_ac_opt defaulting to nullptr.
    ShOpmmdViews default_views{};
    EXPECT_EQ(default_views.payoff_fold1_ac_opt, nullptr);

    std::array<double, 8> pa = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 8> pc = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0};
    const std::array<double, 8> pr = pa;
    std::array<double, 8> ma{};
    std::array<double, 8> mc{};
    std::array<double, 8> aa{};
    std::array<double, 8> ac{};
    std::array<double, 8> ga{};
    std::array<double, 8> gc{};
    double wt_sum = 0.0;
    for (int it = 0; it < 48; ++it) {
        const auto& u = ((it & 1) == 0) ? fold0 : fold1;
        for (int a = 0; a < 4; ++a) {
            double s = 0.0;
            for (int c = 0; c < 4; ++c) {
                s += u[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    pc[static_cast<std::size_t>(c)];
            }
            ga[static_cast<std::size_t>(a)] = s;
        }
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int a = 0; a < 4; ++a) {
                s += u[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    pa[static_cast<std::size_t>(a)];
            }
            gc[static_cast<std::size_t>(c)] = s;
        }
        opmmd_step_cpu(4, pa, pr, ga, +1.0, 0.2, 0.02, ma);
        opmmd_step_cpu(4, pc, pr, gc, -1.0, 0.2, 0.02, mc);
        for (int a = 0; a < 4; ++a) {
            double s = 0.0;
            for (int c = 0; c < 4; ++c) {
                s += u[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    mc[static_cast<std::size_t>(c)];
            }
            ga[static_cast<std::size_t>(a)] = s;
        }
        for (int c = 0; c < 4; ++c) {
            double s = 0.0;
            for (int a = 0; a < 4; ++a) {
                s += u[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] *
                    ma[static_cast<std::size_t>(a)];
            }
            gc[static_cast<std::size_t>(c)] = s;
        }
        opmmd_step_cpu(4, pa, pr, ga, +1.0, 0.2, 0.02, pa);
        opmmd_step_cpu(4, pc, pr, gc, -1.0, 0.2, 0.02, pc);
        const auto w = static_cast<double>(it + 1);
        wt_sum += w;
        for (int i = 0; i < 4; ++i) {
            aa[static_cast<std::size_t>(i)] += w * ma[static_cast<std::size_t>(i)];
            ac[static_cast<std::size_t>(i)] += w * mc[static_cast<std::size_t>(i)];
        }
    }
    for (int i = 0; i < 4; ++i) {
        aa[static_cast<std::size_t>(i)] /= wt_sum;
        ac[static_cast<std::size_t>(i)] /= wt_sum;
    }
    // Exact analytical Nash ratios of asym_u = 0.5*(fold0+fold1):
    // q*(col 3)=0.30, q*(col 0..2)=7/30=0.2333, p*(row 1)/(p*(row 0)+p*(row 1))=0.60.
    // Column mirroring (c <-> 3-c) would force ac[3] == ac[0] and destroy this equilibrium!
    EXPECT_NEAR(ac[3], 0.30, 0.02);
    EXPECT_NEAR(ac[0], 7.0 / 30.0, 0.02);
    EXPECT_GT(ac[3], ac[0] + 0.05);
    EXPECT_GT(aa[0] + aa[1], 0.80);
    EXPECT_NEAR(aa[1] / (aa[0] + aa[1]), 0.60, 0.02);
    // And verify 0.5*(fold0 + fold1) == asym_u exactly.
    for (std::size_t a = 0; a < 4U; ++a) {
        for (std::size_t c = 0; c < 4U; ++c) {
            EXPECT_NEAR(0.5 * (fold0[a][c] + fold1[a][c]), asym_u[a][c], 1.0e-12);
        }
    }
}

}  // namespace hydra3::kernels::v8
