// Shared unseen physical-deck slot classification (live wall U unseen dead wall)
// across CPU reference, TPU host, and CUDA encoders. Accurately respects
// RuleConfig::enable_kan_dora == false where only dora_indicators[0] is revealed.
#pragma once

#include "mahcu/common.hpp"

namespace mahcu {

MAHCU_HD MAHCU_INLINE int revealed_omote_dora_count(
    int n_kan_doras,
    bool enable_kan_dora = true
) noexcept {
    if (!enable_kan_dora) {
        return 1;
    }
    return clamp_int(1 + n_kan_doras, 1, kMaxDoraIndicators);
}

MAHCU_HD MAHCU_INLINE bool deck_slot_is_revealed_dora(
    int ix,
    int n_kan_doras,
    bool enable_kan_dora = true
) noexcept {
    const int n_rev = revealed_omote_dora_count(n_kan_doras, enable_kan_dora);
    return ((ix & 1) == 1) && ix <= kFirstDoraIndicatorIndex &&
        ix >= kFirstDoraIndicatorIndex - 2 * (n_rev - 1);
}

MAHCU_HD MAHCU_INLINE bool deck_slot_is_drawn_rinshan(int ix, int total_kans) noexcept {
    const int clamped_kans = clamp_int(total_kans, 0, kMaxKansPerRound);
    return ix >= kRinshanIndex && ix < kRinshanIndex + clamped_kans;
}

MAHCU_HD MAHCU_INLINE bool deck_slot_is_unseen(
    int ix,
    int hi_c,
    int n_kan_doras,
    int total_kans,
    bool enable_kan_dora = true
) noexcept {
    if (ix < 0 || ix > hi_c) {
        return false;
    }
    return !deck_slot_is_revealed_dora(ix, n_kan_doras, enable_kan_dora) &&
        !deck_slot_is_drawn_rinshan(ix, total_kans);
}

}  // namespace mahcu
