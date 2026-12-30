#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "mahcu/state.hpp"

#ifndef HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED
#define HYDRA3_TPU_RIICHI_SNAP_SLOT_DEFINED

namespace hydra3::tpu {

inline constexpr std::uint8_t kSnapEmpty = 0U;
inline constexpr std::uint8_t kSnapRiichi = 1U;
inline constexpr std::uint8_t kSnapLastDiscard = 2U;
inline constexpr std::uint8_t kSnapFlagAfterCall = 1U;  // pad bit 0: post-Pon/Chi (last_draw == -1)

struct RiichiSnapSlot {
    mahcu::State state{};  // privacy-scrubbed pre-discard state at t_R (valid==1)
    // or t_last (valid==2)
    std::uint8_t valid = 0U;  // 0 = empty/invalidated, 1 = frozen Riichi at t_R, 2
    // = non-Riichi last-discard at t_last
    std::uint8_t d_tile37 = 0U;  // exact red-aware discarded tile37 in [0, 36]
    std::uint8_t is_tsumogiri = 0U;  // 1 iff tsumogiri (kActionRiichiTsumogiri or kActionTsumogiri)
    std::uint8_t pad = 0U;  // bit 0: kSnapFlagAfterCall (1 iff post-Pon/Chi
    // discard with last_draw == -1)
};

static_assert(
    std::is_trivially_copyable_v<RiichiSnapSlot>,
    "RiichiSnapSlot must be trivially copyable"
);
static_assert(
    sizeof(RiichiSnapSlot) == sizeof(mahcu::State) + 4U,
    "RiichiSnapSlot must be 4-byte-aligned with zero tail padding"
);

inline void scrub_riichi_snap_state(mahcu::State& dst, int actor, int d_t37, bool is_tg) noexcept {
    std::memset(dst.players.hand, 0, sizeof(dst.players.hand));
    std::memset(dst.players.hand_with_red, 0, sizeof(dst.players.hand_with_red));
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int i = 0; i < mahcu::kMaxHandTiles; ++i) {
            dst.players.hand_ids[p][i] = static_cast<mahcu::i8>(-1);
        }
    }
    std::memset(dst.players.can_win, 0, sizeof(dst.players.can_win));
    std::memset(dst.players.has_yaku, 0, sizeof(dst.players.has_yaku));
    std::memset(dst.players.fan, 0, sizeof(dst.players.fan));
    std::memset(dst.players.fu, 0, sizeof(dst.players.fu));
    std::memset(dst.players.furiten_by_discard, 0, sizeof(dst.players.furiten_by_discard));
    std::memset(dst.players.furiten_by_pass, 0, sizeof(dst.players.furiten_by_pass));
    std::memset(dst.players.legal_action_mask, 0, sizeof(dst.players.legal_action_mask));
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    std::memset(dst.round.deck, 0, sizeof(dst.round.deck));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        dst.round.ura_dora_indicators[i] = static_cast<mahcu::i8>(-1);
    }
    dst.round.last_draw = is_tg ? static_cast<mahcu::i8>(d_t37) : static_cast<mahcu::i8>(-1);
    dst.current_player = static_cast<mahcu::i8>(actor & 3);
}

}  // namespace hydra3::tpu
#endif
