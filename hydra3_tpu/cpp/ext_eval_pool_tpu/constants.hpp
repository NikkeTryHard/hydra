#pragma once

namespace hydra3::tpu_ext {
using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu::scrub_riichi_snap_state;

enum class ExtOppKind : std::uint8_t {
    kMortal = 0U,
    kEpsilon = 1U,
    kV71 = 2U,
    kV72 = 3U,
};

enum ExtCombatSlot : int {
    kCombatKyokus = 0,
    kCombatWins = 1,
    kCombatTsumos = 2,
    kCombatDealins = 3,
    kCombatRiichis = 4,
    kCombatCalls = 5,
    kCombatDamaWins = 6,
    kCombatWinPtsSum = 7,
    kCombatDealinPtsSum = 8,
    kCombatOorasu4thWins = 9,
    kCombatCertBottomWins = 10,
    kCombatS1_2nd = 11,
    kCombatS1_2ndTo4th = 12,
    kCombatS4_4th = 13,
    kCombatS4_4thEscape = 14,
    // Deep Report #6 §18.5 — 5-Bucket Avoid4 Diagnostic (slots 15..30; Bucket 2 uses 13..14).
    kCombatS1_3rd = 15,
    kCombatS1_3rdTo4th = 16,
    kCombatKyoku2nd3rd = 17,
    kCombatKyoku2nd3rdTo4th = 18,
    kCombatS4_2nd3rd = 19,
    kCombatS4_2nd3rdTo4th = 20,
    kCombatNon1stWins = 21,
    kCombatWinNoRankImprove = 22,
    kCombatOorasuNon1stWins = 23,
    kCombatOorasuWinNoRankImprove = 24,
    kCombatDealerKyokus = 25,
    kCombatDealerExt = 26,
    kCombatDealer4thKyokus = 27,
    kCombatDealer4thExt = 28,
    kCombatDealinRankDrop = 29,
    kCombatDealinDropTo4th = 30,
    kExtCombatSlots = 31,
};

// `lane_hanchan_flags` (uint32_t) bit layout:
//   bits  0..3  : was_s1_2nd   (rank == 1 at start of South-1, round == 4)
//   bit   4     : kExtHfSeenS1 (latched once upon entering South-1)
//   bits  8..11 : was_s4_4th   (rank == 3 at start of South-4, round == 7)
//   bit   12    : kExtHfSeenS4 (latched once upon entering South-4)
//   bits 16..19 : was_s1_3rd   (rank == 2 at start of South-1, round == 4)
//   bits 20..23 : was_s4_2nd3rd (rank == 1 or 2 at start of South-4, round == 7)
inline constexpr std::uint32_t kExtHfSeenS1 = 0x00000010U;
inline constexpr std::uint32_t kExtHfSeenS4 = 0x00001000U;
inline constexpr int kExtV72MaxCands = 32;

inline ExtOppKind parse_ext_opp_kind(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (!std::isspace(ch)) {
            s.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    if (s == "mortal0308") {
        return ExtOppKind::kMortal;
    }
    if (s == "epsilon760") {
        return ExtOppKind::kEpsilon;
    }
    if (s == "v71") {
        return ExtOppKind::kV71;
    }
    if (s == "v72") {
        return ExtOppKind::kV72;
    }
    throw std::invalid_argument(
        "ExtEvalPool: unsupported opp_type '" + raw +
        "' (expected mortal0308, epsilon760, v71, or v72)"
    );
}

inline const char* ext_opp_kind_name(ExtOppKind k) noexcept {
    switch (k) {
        case ExtOppKind::kMortal:
            return "mortal0308";
        case ExtOppKind::kEpsilon:
            return "epsilon760";
        case ExtOppKind::kV71:
            return "v71";
        case ExtOppKind::kV72:
            return "v72";
    }
    return "mortal0308";
}

// Exact 1:1 parity with hydra3::v72::eval_quad_seed (`v72_eval_stats.hpp:16-25`).
inline std::uint64_t ext_eval_quad_seed(
    std::uint64_t base_seed,
    int quad_1based,
    bool swap_seats,
    bool indep_dir_seeds = true
) noexcept {
    const std::uint64_t dir_salt =
        (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
    return mahcu::lane_seed(mahcu::mix_u64(base_seed ^ dir_salt), quad_1based);
}
}  // namespace hydra3::tpu_ext
