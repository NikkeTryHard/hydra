#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "mahcu/hand.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "v8_joint_dfa_sampler.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {
using hydra3::v8_dfa::UnifiedTenpaiAutomaton;
using hydra3::v8_dfa::detail::splitmix64_next;
using hydra3::v8_dfa::detail::uniform_unit;
using hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness;
using hydra3::v8_joint_dfa::JointDfaWorkspace;
using hydra3::v8_joint_dfa::JointTableSpec;
using hydra3::v8_joint_dfa::JointWorldSample;
using hydra3::v8_joint_dfa::kOpponents;
using hydra3::v8_joint_dfa::kTileFaces;
using hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton;
using hydra3::v8_joint_dfa::MarkedGenbutsuWorkspace;
using hydra3::v8_joint_dfa::MarkedSuitDfaCensus;
using hydra3::v8_joint_dfa::PseudolikelihoodResult;
using hydra3::v8_joint_dfa::RejectionSampleResult;
using hydra3::v8_joint_dfa::ScarcityPlan;
using hydra3::v8_joint_dfa::SeatModelWorkspace;
using hydra3::v8_joint_dfa::SeatSpec;
using hydra3::v8_joint_dfa::u16;
using hydra3::v8_joint_dfa::u32;
using hydra3::v8_joint_dfa::u64;
using hydra3::v8_joint_dfa::u8;

struct WorldKey {
    std::array<std::array<u8, kTileFaces>, kOpponents> hands{};

    bool operator==(const WorldKey& o) const noexcept {
        return hands == o.hands;
    }
};

struct WorldKeyHash {
    std::size_t operator()(const WorldKey& k) const noexcept {
        u64 x = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < kOpponents; ++i) {
            for (int f = 0; f < kTileFaces; ++f) {
                const u8 c = k.hands[static_cast<std::size_t>(i)][static_cast<std::size_t>(f)];
                if (c != 0U) {
                    const u64 tag = (static_cast<u64>(i) << 10U) | (static_cast<u64>(f) << 3U) | c;
                    x ^= tag + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
                }
            }
        }
        return static_cast<std::size_t>(x);
    }
};

struct BruteWorld {
    WorldKey key{};
    std::array<u8, kTileFaces> wall{};
    double log_gamma = 0.0;
    double gamma = 0.0;
    double exact_p = 0.0;
};

struct SingleSeatEnumCtx {
    const mahcu::Tables* tb = nullptr;
    const SeatSpec* spec = nullptr;
    const u8* supply = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::array<u8, kTileFaces> cur{};
    std::vector<std::array<u8, kTileFaces>> hands;
};

u64 kokushi_wait_mask(const u8 h34[kTileFaces]) noexcept;
bool is_complete_std_14_or_open(const mahcu::Tables& tb, const u8 h34[kTileFaces]) noexcept;
bool is_complete_chii_14(const u8 h34[kTileFaces]) noexcept;
bool is_complete_koku_14(const u8 h34[kTileFaces]) noexcept;
u64 brute_wait_mask(
    const mahcu::Tables& tb,
    const u8 h34[kTileFaces],
    int rc_o,
    bool allow_chiitoi = true,
    bool allow_kokushi = true
) noexcept;
u64 mahcu_swar_wait_mask(const mahcu::Tables& tb, const u8 h34[kTileFaces], int rc_o) noexcept;
bool brute_seat_accepts(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 h34[kTileFaces]
) noexcept;
void enum_single_seat_rec(SingleSeatEnumCtx& ctx, int idx, int rem);
std::vector<std::array<u8, kTileFaces>> enumerate_valid_hands(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 supply[kTileFaces]
);
bool check_world_conserved(
    const JointTableSpec& spec,
    const JointWorldSample& sample,
    const mahcu::Tables& tb
) noexcept;
bool run_joint_parity_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    bool test_gibbs_tv,
    bool expect_dead_ends,
    u64& rng
);
bool test_1_exact_bruteforce_joint_parity(const mahcu::Tables& tb);
bool check_pl_fd_case(
    const char* name,
    JointTableSpec spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands
);
bool test_2_pseudolikelihood_grad_parity();
bool verify_marked_exhaustive_supply(
    const char* name,
    const mahcu::Tables& tb,
    int rc_o,
    const u8 avail[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi,
    u64& rng
);
bool test_3_marked_genbutsu_exclusion_and_census(const mahcu::Tables& tb);
bool bench_scenario(
    const char* name,
    const JointTableSpec& spec,
    int n_seq,
    int n_mh,
    int n_gibbs,
    int n_pl,
    u64& rng
);
bool test_4_realistic_mahjong_3seat_benchmark();
bool verify_scarcity_price_identity_seat(
    const char* name,
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply
);
bool verify_kokushi_and_extreme_envelope(u64& rng);
bool run_scarcity_bruteforce_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    const std::array<u8, kOpponents>& order,
    bool test_pure_oneshot_gibbs,
    u64& rng
);
bool test_5_scarcity_price_and_envelope_parity(const mahcu::Tables& tb);
bool verify_half_suit_exhaustive_supply(
    const char* name,
    const mahcu::Tables& tb,
    int rc_o,
    const u8 avail[kTileFaces],
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi
);
bool test_6_half_suit_genbutsu_witness_parity(const mahcu::Tables& tb);
double compute_chain_tau_int(const std::vector<double>& trace) noexcept;
bool bench_report5_regime(
    const char* name,
    const JointTableSpec& spec,
    int n_steps,
    int n_mt_props,
    u64& rng
);
bool test_7_report5_head_to_head_benchmark();
bool test_8_wave41a_lean_conformance_regressions();
std::string resolve_tables_dir(int argc, char** argv);
}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
