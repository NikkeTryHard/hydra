#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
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
#include "v8_unified_tenpai_dfa.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {
using hydra3::v8_dfa::kChiiAllPairs;
using hydra3::v8_dfa::kChiiDead;
using hydra3::v8_dfa::kChiiOneSingle;
using hydra3::v8_dfa::kDeadState;
using hydra3::v8_dfa::kMaxConcealed;
using hydra3::v8_dfa::kOrphanFaces;
using hydra3::v8_dfa::kStdC0;
using hydra3::v8_dfa::kStdCpOnly;
using hydra3::v8_dfa::kStdCpW0;
using hydra3::v8_dfa::kStdDead;
using hydra3::v8_dfa::kStdW0Only;
using hydra3::v8_dfa::kStdWp;
using hydra3::v8_dfa::kTileFaces;
using hydra3::v8_dfa::TermInfo;
using hydra3::v8_dfa::UnifiedTenpaiAutomaton;
using hydra3::v8_dfa::UnifiedTenpaiDfaWorkspace;
using hydra3::v8_dfa::detail::splitmix64_next;
using hydra3::v8_dfa::detail::uniform_unit;

struct HandKey {
    std::array<std::uint8_t, kTileFaces> h{};

    bool operator==(const HandKey& o) const noexcept {
        return h == o.h;
    }
};

struct HandKeyHash {
    std::size_t operator()(const HandKey& k) const noexcept {
        std::uint64_t x = 0x9E3779B97F4A7C15ULL;
        for (int t = 0; t < kTileFaces; ++t) {
            x ^= static_cast<std::uint64_t>(k.h[static_cast<std::size_t>(t)]) +
                0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
        }
        return static_cast<std::size_t>(x);
    }
};

struct BruteHand {
    HandKey key{};
    double boltz_w = 0.0;
    double exact_p = 0.0;
    double eval_p = 0.0;
    int wait_cnt = 0;
    bool is_chii = false;
    bool is_std = false;
};

struct ProbDescCmp {
    const std::vector<BruteHand>* hands = nullptr;

    bool operator()(std::size_t a, std::size_t b) const noexcept {
        return (*hands)[a].exact_p > (*hands)[b].exact_p;
    }
};

struct EnumContext {
    const UnifiedTenpaiAutomaton* dfa = nullptr;
    const mahcu::Tables* tb = nullptr;
    int rc_o = 0;
    const std::uint8_t* avail = nullptr;
    const double* odds = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::uint8_t cur[kTileFaces] = {};
    int total_enumerated = 0;
    int fp = 0;
    int fn = 0;
    std::vector<BruteHand> tenpai_hands;
};

mahcu::u64 kokushi_wait_mask(const std::uint8_t h34[kTileFaces]) noexcept;
mahcu::u64 tenpai_mask_u8(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int mc
) noexcept;
int shanten_u8(const mahcu::Tables& tb, const std::uint8_t h34[kTileFaces], int mc) noexcept;
bool is_chiitoi_tenpai(const std::uint8_t h34[kTileFaces]) noexcept;
bool is_std_tenpai_ground_truth(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces]
) noexcept;
bool ground_truth_tenpai(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int rc_o
) noexcept;
std::uint8_t gt_chii_class(const std::uint8_t* v, int len) noexcept;
bool check_exhaustive_1suit_and_honors(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb);
bool test_1_language_and_sampling(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb);
void enumerate_rec(EnumContext& ctx, int idx, int rem, double prod_w);
bool run_exhaustive_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool run_mc_checks,
    std::uint64_t& rng
);
bool test_2_exhaustive_partition_and_law(
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb
);
bool test_3_speed_and_memory_budget();
bool solve_linear_system(int n, double a[16][16], double b[16], double x[16]) noexcept;
bool check_stress_case_samples(
    const char* label,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    int n_samples,
    std::uint64_t& rng,
    double& out_max_diff
);
bool test_4a_wave29a_stress_cases(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb);
bool verify_marginals_and_grad_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    std::uint64_t& rng
);
bool test_4_stress_and_exact_marginals(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb);
std::string resolve_tables_dir(int argc, char** argv);
}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
