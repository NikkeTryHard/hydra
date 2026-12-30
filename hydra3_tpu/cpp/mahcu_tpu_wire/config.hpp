#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/v73_wire_features.hpp"
#include "mahcu/yaku.hpp"
#include "v73_wire_features.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline constexpr int kTpuTokenCountV72 = kTokenCountV72;
inline constexpr int kTpuTokenWidthV72 = kTokenWidthV72;
inline constexpr int kTpuTokenFloatsV72 = kTokenFloatsV72;
inline constexpr int kTpuPrivExtraColsV72 = kPrivExtraColsV72;
inline constexpr int kTpuPrivTokenWidthV72 = kPrivTokenWidthV72;
inline constexpr int kTpuPrivTokenFloatsV72 = kPrivTokenFloatsV72;
inline constexpr int kTpuWireVersionV73 = kWireVersionV73;
inline constexpr int kTpuMaxEventsV73 = kMaxEventsV73;
inline constexpr int kTpuTokExtColsV73 = kTokExtColsV73;
inline constexpr int kTpuCandFeatColsV73 = kCandFeatColsV73;
inline constexpr int kTpuTokExtFloatsV73 = kTokenCountV72 * kTokExtColsV73;
inline constexpr int kTpuCandFeatFloatsV73 = 32 * kCandFeatColsV73;
inline constexpr int kTpuWireVersionV8 = 8;
inline constexpr int kTpuMaxEventsV8 = kMaxEventsV72;
inline constexpr int kTpuV8ExtWidth = kTokExtColsV73;
inline constexpr int kTpuTokExtFloatsV8 = kTokenCountV72 * kTpuV8ExtWidth;

static_assert(kTpuTokenWidthV72 == 128, "Hydra3 v7.2 public wire must be 128 cols");
static_assert(kTpuPrivExtraColsV72 == 16, "Hydra3 v7.2 priv extra wire must be 16 cols");
static_assert(kTpuPrivTokenWidthV72 == 144, "Hydra3 v7.2 full priv wire must be 144 cols");
static_assert(kTpuTokExtColsV73 == 16, "Hydra3 v7.3 tok_ext wire must be 16 cols");
static_assert(kTpuCandFeatColsV73 == 16, "Hydra3 v7.3 cand_feat wire must be 16 cols");
static_assert(kTpuWireVersionV8 == 8, "Hydra3 v8 (v6_ext16) wire_version must be 8");
static_assert(kTpuMaxEventsV8 == 72, "Hydra3 v8 (v6_ext16) max_events must be 72");
static_assert(kTpuV8ExtWidth == 16, "Hydra3 v8 (v6_ext16) tok_ext width must be 16");

inline constexpr bool wire_has_tok_ext(int wire_version) noexcept {
    return wire_version == kWireVersionV73 || wire_version == kTpuWireVersionV8;
}

inline constexpr bool wire_has_cand_feat(int wire_version) noexcept {
    return wire_version == kWireVersionV73;
}

inline constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
inline constexpr u64 kOrphanMask34 = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
    (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
static_assert(std::popcount(kOrphanMask34) == 13, "kOrphanMask34 must have 13 orphan bits");

inline constexpr u16 kBf16Zero = 0x0000U;
inline constexpr u16 kBf16One = 0x3F80U;
inline constexpr u16 kBf16QuarterLut[5] = {0x0000U, 0x3E80U, 0x3F00U, 0x3F40U, 0x3F80U};
inline constexpr u16 kBf16EighthClampedLut[9] =
    {0x0000U, 0x3E00U, 0x3E80U, 0x3EC0U, 0x3F00U, 0x3F20U, 0x3F40U, 0x3F60U, 0x3F80U};

inline u16 bf16_quarter_bits(int v) noexcept {
    if (static_cast<u32>(v) <= 4U) {
        return kBf16QuarterLut[v];
    }
    return token_wire_detail::float_to_bfloat16_bits(static_cast<float>(v) * 0.25F);
}

inline u16 bf16_eighth_clamped_bits(int v) noexcept {
    return kBf16EighthClampedLut[clamp_int(v, 0, 8)];
}

// Recover discards beyond kMaxRiverTiles (24) from action_history so river overflow never
// drops unseen-tile subtractions or genbutsu/furiten bits. Zero overhead when dc <= 24.
template <typename Fn>
inline void for_each_river_overflow_discard(const State& s, int p, Fn&& fn) noexcept {
    const int dc = static_cast<int>(s.players.discard_counts[p]);
    if (dc <= kMaxRiverTiles) {
        return;
    }
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    int seen_disc = 0;
    for (int hi = 0; hi < rstep; ++hi) {
        const int ep = static_cast<int>(s.round.action_history[0][hi]);
        const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
        const int tg = static_cast<int>(s.round.action_history[2][hi]);
        if (ep == p && tg >= 0 && ea >= 0 && ea < kTileTypesWithRed) {
            if (seen_disc >= kMaxRiverTiles) {
                bool claimed = false;
                if (hi + 1 < rstep) {
                    const int np = static_cast<int>(s.round.action_history[0][hi + 1]);
                    const int na = static_cast<int>(s.round.action_history[1][hi + 1]) & 0x7F;
                    if (np != p &&
                        (na == kActionPon || na == kActionPonRed || na == kActionOpenKan ||
                         is_chi_action(na))) {
                        claimed = true;
                    }
                }
                fn(ea, claimed);
            }
            ++seen_disc;
        }
    }
}

inline constexpr std::array<u8, kTileTypes> kGroupOf34 = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
};

inline constexpr std::array<int, kTileTypes> kDeltaOf34 = {
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 15625,  3125,  625,   125,  25,  5,   1,
};

}  // namespace hydra3::tpu_host
