// Packed meld words, laid out exactly like MahJax's uint16 representation.
//
// bit 15      target is a red five
// bits 13-14  source seat distance: how many seats after the caller the tile
//             came from (0 means a closed kan)
// bits 7-12   target tile type (0-33)
// bits 0-6    action id that formed the meld
#pragma once

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"

namespace mahcu {

inline constexpr u16 kEmptyMeld = 0xFFFF;

MAHCU_HD inline u16 meld_make(int action, int target, int src) {
    const u16 target_is_red = is_red_tile(target) ? 1 : 0;
    const u16 target_type = static_cast<u16>(to_tile_type(target));
    return static_cast<u16>((target_is_red << 15) | (static_cast<u16>(src) << 13) |
                            (target_type << 7) | static_cast<u16>(action));
}

MAHCU_HD inline bool meld_is_empty(u16 meld) {
    return meld == kEmptyMeld;
}

MAHCU_HD inline bool meld_target_is_red(u16 meld) {
    return !meld_is_empty(meld) && ((meld >> 15) & 1U) != 0;
}

MAHCU_HD inline int meld_src(u16 meld) {
    return meld_is_empty(meld) ? -1 : static_cast<int>((meld >> 13) & 0x3U);
}

MAHCU_HD inline int meld_target_type(u16 meld) {
    return meld_is_empty(meld) ? -1 : static_cast<int>((meld >> 7) & 0x3FU);
}

MAHCU_HD inline int meld_target_tile(u16 meld) {
    const int target = meld_target_type(meld);
    return meld_target_is_red(meld) ? to_red(target) : target;
}

MAHCU_HD inline int meld_action(u16 meld) {
    return meld_is_empty(meld) ? -1 : static_cast<int>(meld & 0x7FU);
}

MAHCU_HD inline bool meld_is_kan(u16 meld) {
    const int act = meld_action(meld);
    return !meld_is_empty(meld) && (act == kActionOpenKan || is_self_kan_action(act));
}

MAHCU_HD inline bool meld_is_closed_kan(u16 meld) {
    return meld_is_kan(meld) && meld_src(meld) == 0 && is_self_kan_action(meld_action(meld));
}

MAHCU_HD inline bool meld_is_added_kan(u16 meld) {
    return meld_is_kan(meld) && meld_src(meld) != 0 && is_self_kan_action(meld_action(meld));
}

MAHCU_HD inline bool meld_is_chi(u16 meld) {
    return !meld_is_empty(meld) && is_chi_action(meld_action(meld));
}

MAHCU_HD inline bool meld_is_pon(u16 meld) {
    const int act = meld_action(meld);
    return !meld_is_empty(meld) && (act == kActionPon || act == kActionPonRed);
}

// A pon or kan whose target is terminal or honor. Chi sets are handled by
// meld_has_outside below, which checks the run's ends.
MAHCU_HD inline bool meld_is_outside(u16 meld) {
    if (meld_is_empty(meld)) {
        return false;
    }
    const int act = meld_action(meld);
    const bool pung_like = meld_is_pon(meld) || act == kActionOpenKan || is_self_kan_action(act);
    return pung_like && is_terminal_or_honor(meld_target_type(meld));
}

MAHCU_HD inline bool meld_has_outside(u16 meld) {
    if (meld_is_empty(meld)) {
        return true;
    }
    if (meld_is_outside(meld)) {
        return true;
    }
    if (!meld_is_chi(meld)) {
        return false;
    }
    const int idx = chi_index(meld_action(meld));
    const int rank = meld_target_type(meld) % 9;
    // The run is 123 or 789 exactly when the called tile's rank and position
    // put a terminal at one end.
    if (idx == 0) {
        return rank == 0 || rank == 6;
    }
    if (idx == 1) {
        return rank == 1 || rank == 7;
    }
    return rank == 2 || rank == 8;
}

MAHCU_HD inline int meld_fu(u16 meld) {
    if (meld_is_empty(meld)) {
        return 0;
    }
    const int act = meld_action(meld);
    int fu = 0;
    if (meld_is_pon(meld)) {
        fu = 2;
    } else if (act == kActionOpenKan) {
        fu = 8;
    } else if (is_self_kan_action(act)) {
        fu = (meld_src(meld) == 0) ? 16 : 8;
    }
    return fu * (meld_is_outside(meld) ? 2 : 1);
}

MAHCU_HD inline bool meld_contains_red(u16 meld) {
    if (meld_is_empty(meld)) {
        return false;
    }
    const int act = meld_action(meld);
    if (meld_target_is_red(meld) || act == kActionPonRed || is_red_chi_action(act)) {
        return true;
    }
    // A kan of a five may include the red copy even when the called tile was black.
    return meld_is_kan(meld) && is_five_type(meld_target_type(meld));
}

MAHCU_HD inline bool meld_exist_prohibitive_after_chi(int action, int target) {
    const int idx = chi_index(action);
    const int rank = to_tile_type(target) % 9;
    if (idx < 0) {
        return false;
    }
    if (idx == 0 && rank != 6) {
        return true;
    }
    return idx == 2 && rank != 2;
}

MAHCU_HD inline int meld_prohibitive_tile_type_after_chi(int action, int target) {
    if (!meld_exist_prohibitive_after_chi(action, target)) {
        return -1;
    }
    const int type = to_tile_type(target);
    return chi_index(action) == 0 ? type + 3 : type - 3;
}

} // namespace mahcu
