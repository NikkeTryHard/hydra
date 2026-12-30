// Shared batch constants, error helper, and lookahead scratch layout.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "../observe.hpp"
#include "../packet.hpp"
#include "batch_launch_decls.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/state.hpp"

namespace mahcu {

constexpr unsigned int kThreadsPerBlock = 64;
constexpr unsigned int kWarpThreads = 64;  // two warps per block, one game per warp

inline void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

// Four games share a warp, eight lanes each. The wait scatter, the four claim
// rows and the eight ron/tsumo judgements (two lanes per seat) all run with a
// fully active warp; no phase leaves 24 of 32 lanes idle. A compact shared
// record per game replaces the old whole-`State` copy, so the kernel loads and
// stores only the fields the judge reads.
inline constexpr int kLookaheadThreads = 128;
inline constexpr int kLookaheadWarps = kLookaheadThreads / 32;
inline constexpr int kLookaheadGamesPerWarp = 4;
inline constexpr int kLookaheadGamesPerBlock = kLookaheadWarps * kLookaheadGamesPerWarp;
inline constexpr int kLookaheadLanesPerGame = 32 / kLookaheadGamesPerWarp;
static_assert(kLookaheadLanesPerGame == 8, "four games per warp means eight lanes per game");

struct alignas(16) LookaheadGame {
    i8 hand_with_red[kPlayers][kTileTypesWithRed];
    u16 melds[kPlayers][kMaxMelds];
    i8 dora[2][kTileTypes];
    i8 seat_wind[kPlayers];
    i8 meld_counts[kPlayers];
    u8 riichi[kPlayers];
    u8 furiten[kPlayers];
    u8 can_win[kPlayers];
    u8 has_yaku_cur[kPlayers];
    i8 current;
    i8 prevalent_wind;
    i8 ron_tile;
    i8 tsumo_tile;
    i8 target;
    u8 haitei;
    u8 cannot_kan;
    u8 kokushi;
    u64 cur_win_mask;
};

static_assert(sizeof(LookaheadGame) % 16 == 0, "shared game record must stay 16 B aligned");
static_assert(sizeof(State) % 4 == 0, "State keeps its 4-byte field groups word aligned");
static_assert(
    (offsetof(State, players) + offsetof(PlayerState, hand_with_red)) % 4 == 0,
    "hand_with_red must be word aligned for the packed copy"
);
static_assert(
    (offsetof(State, players) + offsetof(PlayerState, melds)) % 4 == 0,
    "melds must be word aligned for the packed copy"
);
// Both byte blocks are copied as 32-bit words; their sizes are multiples of 4
// and their shared offsets (hand 0, melds 148) stay word aligned.
inline constexpr int kLookaheadHandWords = (kPlayers * kTileTypesWithRed) / 4;
inline constexpr int kLookaheadMeldWords = (kPlayers * kMaxMelds * 2) / 4;
inline constexpr int kLookaheadDoraWords = (2 * kTileTypes) / 4;
static_assert(kPlayers * kTileTypesWithRed == kLookaheadHandWords * 4, "hand copy is 148 B");
static_assert(kPlayers * kMaxMelds * 2 == kLookaheadMeldWords * 4, "meld copy is 32 B");
static_assert(2 * kTileTypes == kLookaheadDoraWords * 4, "dora rows are 68 B");

void configure_self_play_kernel_cache() noexcept;

}  // namespace mahcu
