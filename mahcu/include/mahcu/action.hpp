// Action ids and the coarse action category used to dispatch a step.
#pragma once

#include "mahcu/common.hpp"

namespace mahcu {

// Discards occupy [0, 36], self-kans [37, 70]. The ids are part of the MahJax
// wire contract and must not be renumbered.
inline constexpr int kActionTsumogiri = 71;
inline constexpr int kActionRiichi = 72;
inline constexpr int kActionTsumo = 73;
inline constexpr int kActionRon = 74;
inline constexpr int kActionPon = 75;
inline constexpr int kActionPonRed = 76;
inline constexpr int kActionOpenKan = 77;
inline constexpr int kActionChiL = 78;  // [4]56
inline constexpr int kActionChiLRed = 79;  // [4]5r6
inline constexpr int kActionChiM = 80;  // 4[5]6
inline constexpr int kActionChiMRed = 81;  // 4[5r]6
inline constexpr int kActionChiR = 82;  // 45[6]
inline constexpr int kActionChiRRed = 83;  // 45[6r]
inline constexpr int kActionPass = 84;
inline constexpr int kActionKyuushu = 85;
inline constexpr int kActionDummy = 86;

// v7.1 single-step fused Riichi action ids:
//   87..123 = declare Riichi + tedashi discard of tile37 (action - 87)
//   124     = declare Riichi + tsumogiri discard
// Legacy kActionRiichi (72) and kMaxActions (87) remain unchanged for MahJax parity.
inline constexpr int kActionRiichiDiscardFirst = 87;
inline constexpr int kActionRiichiTsumogiri = 124;
inline constexpr int kNumActionsV71 = 125;

// Behavioural categories, matching MahJax's ACTION_KIND dispatch.
enum class ActionKind : i8 {
    kDiscard = 0,
    kKan = 1,
    kRiichi = 2,
    kRon = 3,
    kTsumo = 4,
    kPon = 5,
    kChi = 6,
    kPass = 7,
    kKyuushu = 8,
    kDummy = 9,
};

MAHCU_HD inline bool is_discard_action(int action) {
    return action >= 0 && action < kTileTypesWithRed;
}

MAHCU_HD inline bool is_self_kan_action(int action) {
    return action >= kTileTypesWithRed && action < kActionTsumogiri;
}

MAHCU_HD inline bool is_fused_riichi_action(int action) {
    return action >= kActionRiichiDiscardFirst && action <= kActionRiichiTsumogiri;
}

MAHCU_HD inline int fused_riichi_discard_action(int action) {
    return action == kActionRiichiTsumogiri ? kActionTsumogiri
                                            : (action - kActionRiichiDiscardFirst);
}

MAHCU_HD inline bool is_chi_action(int action) {
    return action >= kActionChiL && action <= kActionChiRRed;
}

MAHCU_HD inline bool is_red_chi_action(int action) {
    return action == kActionChiLRed || action == kActionChiMRed || action == kActionChiRRed;
}

// 0 = left, 1 = middle, 2 = right; -1 when the action is not a chi.
MAHCU_HD inline int chi_index(int action) {
    if (action == kActionChiL || action == kActionChiLRed) {
        return 0;
    }
    if (action == kActionChiM || action == kActionChiMRed) {
        return 1;
    }
    if (action == kActionChiR || action == kActionChiRRed) {
        return 2;
    }
    return -1;
}

MAHCU_HD inline ActionKind action_kind(int action) {
    if (is_discard_action(action) || action == kActionTsumogiri) {
        return ActionKind::kDiscard;
    }
    if (is_self_kan_action(action) || action == kActionOpenKan) {
        return ActionKind::kKan;
    }
    if (is_chi_action(action)) {
        return ActionKind::kChi;
    }
    switch (action) {
        case kActionRiichi:
            return ActionKind::kRiichi;
        case kActionRon:
            return ActionKind::kRon;
        case kActionTsumo:
            return ActionKind::kTsumo;
        case kActionPon:
        case kActionPonRed:
            return ActionKind::kPon;
        case kActionPass:
            return ActionKind::kPass;
        case kActionKyuushu:
            return ActionKind::kKyuushu;
        case kActionDummy:
            return ActionKind::kDummy;
        default:
            return ActionKind::kDummy;
    }
}

}  // namespace mahcu
