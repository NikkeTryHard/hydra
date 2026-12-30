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
#include <limits>
#include <unordered_map>
#include <vector>

#include "v8_defensive_mis_sampler.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {
using namespace hydra3::v8_joint_dfa;
using hydra3::v8_dfa::detail::kLogBinom;
using hydra3::v8_dfa::detail::splitmix64_next;
inline constexpr int kRedFace34[3] = {4, 13, 22};

struct Hand34Key {
    std::array<u8, kTileFaces> h{};

    bool operator==(const Hand34Key& o) const noexcept {
        return h == o.h;
    }
};

struct Hand34KeyHash {
    std::size_t operator()(const Hand34Key& k) const noexcept {
        u64 x = 0x9E3779B97F4A7C15ULL;
        for (int f = 0; f < kTileFaces; ++f) {
            const u8 c = k.h[static_cast<std::size_t>(f)];
            if (c != 0U) {
                const u64 tag = (static_cast<u64>(f) << 3U) | static_cast<u64>(c);
                x ^= tag + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
            }
        }
        return static_cast<std::size_t>(x);
    }
};

struct Hand37Key {
    std::array<u8, kTileFaces> h{};
    u8 red_mask3 = 0U;

    bool operator==(const Hand37Key& o) const noexcept {
        return red_mask3 == o.red_mask3 && h == o.h;
    }
};

struct Hand37KeyHash {
    std::size_t operator()(const Hand37Key& k) const noexcept {
        u64 x = Hand34KeyHash{}(Hand34Key{k.h});
        x ^= static_cast<u64>(k.red_mask3) + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
        return static_cast<std::size_t>(x);
    }
};

struct SupplyEnumCtx {
    const u8* supply = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::array<u8, kTileFaces> cur{};
};

double dot_theta_arr(
    const std::array<double, kTileFaces>& theta,
    const std::array<u8, kTileFaces>& h34
) noexcept;
double dot_theta(const std::array<double, kTileFaces>& theta, const u8 h34[kTileFaces]) noexcept;
double hand_log_mult(
    const u8 avail34[kTileFaces],
    const u8 h34[kTileFaces],
    bool include_copy_mult
) noexcept;
int hand_dora_37(
    const u8 h34[kTileFaces],
    const u8 dora_mult34[kTileFaces],
    u8 d_meld,
    u8 red_mask3
) noexcept;
bool red_mask_valid_for_hand(
    const u8 avail34[kTileFaces],
    const u8 h34[kTileFaces],
    u8 red_unseen_mask3,
    u8 red_mask3
) noexcept;
double single_seat_37_weight(
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    const u8 h34[kTileFaces],
    u8 red_unseen_mask3,
    u8 red_mask3,
    bool include_copy_mult,
    double delta_red
) noexcept;
bool hand_within_supply(const u8 supply34[kTileFaces], const u8 h34[kTileFaces], int rc_o) noexcept;
double seat_mixture_log_a(
    const HalfSuitGenbutsuWitness& witness,
    const SeatSpec& spec,
    const u8 h34[kTileFaces],
    bool* out_is_tenpai = nullptr
) noexcept;
bool run_a2_mixture_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const SeatSpec& spec,
    const std::array<u8, kTileFaces>& supply,
    u64& rng
);
bool test_1_a2_additive_mixture(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);
bool run_a3_four_cell_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    int face_f,
    int face_g,
    bool allow_chii,
    bool allow_koku,
    bool require_all_four_pos
);
bool test_2_a3_two_action_four_cell(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
);
bool run_a3_forced_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    bool allow_chii,
    bool allow_koku,
    u64& rng
);
bool test_3_a3_forced_wait_sampling_and_grad(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);
bool test_4_a3_near_cancellation_stress(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);
bool run_a4_dora_enum_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3,
    double delta_red,
    bool allow_chii,
    bool allow_koku
);
bool test_5_a4_dora_dfa_vs_37_enum(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
);
bool run_a4_forced_hv_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3,
    double delta_red,
    u64& rng
);
bool test_6_a4_forced_hv_sampling(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);
bool check_mis_sample_conserved_37(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    const DefensiveMisSample& s,
    bool& out_exact_in_e,
    bool& out_exact_in_v
) noexcept;
void enumerate_3seat_37_integrals(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    double& out_i_tot,
    double& out_i_e,
    double& out_i_v,
    u64& out_worlds34
);
bool run_a5_mis_unbiased_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    u64& rng
);
bool test_7_a5_defensive_mis_unbiasedness(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);
bool test_8_a5_realistic_13tile_benchmark_and_collapse(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
);

template <typename Callback>
void enum_supply_rec(SupplyEnumCtx& ctx, int idx, int rem, Callback&& cb) {
    if (rem == 0) {
        cb(ctx.cur);
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const auto fi = static_cast<std::size_t>(face);
    const int max_c = std::min(static_cast<int>(ctx.supply[face]), rem);
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[fi] = static_cast<u8>(c);
            enum_supply_rec(ctx, idx + 1, rem - c, cb);
        }
    }
    ctx.cur[fi] = 0U;
}

template <typename Callback>
void for_each_hand_on_supply(const u8 supply34[kTileFaces], int rc_o, Callback&& cb) {
    SupplyEnumCtx ctx;
    ctx.supply = supply34;
    for (int f = 0; f < kTileFaces; ++f) {
        if (supply34[f] > 0U) {
            ctx.active_faces[ctx.n_active++] = f;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(supply34[ctx.active_faces[i]]);
    }
    if (rc_o <= ctx.suffix_cap[0]) {
        enum_supply_rec(ctx, 0, rc_o, cb);
    }
}
}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
