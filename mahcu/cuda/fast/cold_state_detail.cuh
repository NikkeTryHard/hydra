// Shared cold-path block geometry, shared-memory layout, and trigger predicate.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"

namespace mahcu::fast {
namespace {

constexpr unsigned int kColdBlockThreads = 64;

// One warp of 32 threads forms one block and handles one cold game. The whole
// State and the lazily filled WallSlot live in shared memory, so the cold path
// never puts the 2,256-byte state or the 432-byte prepared round in local memory,
// and all 32 lanes cooperate on the unpack and pack. At about 2.9 KB per block,
// eight blocks stay resident per SM.
constexpr unsigned int kColdWarpThreads = 32;

struct alignas(16) ColdShared {
    State state;
    WallSlot slot;
    u32 hw[kHotWords];
    int old_dcnt[kPlayers];
    int old_mcnt[kPlayers];
    int old_nkan[kPlayers];
    u32 old_deal;
    int old_rstep;
    u32 deal;
    int hist_start;
    int write_rm;
    int round_changed;
};

constexpr int kStateU32s = static_cast<int>(sizeof(State) / sizeof(u32));
static_assert(sizeof(State) % sizeof(u32) == 0U, "State must be a whole number of u32 words");

__device__ __forceinline__ bool state_needs_cold(const State& s) {
    if (s.terminated || s.truncated) {
        return true;
    }
    if (s.round.is_haitei || s.round.can_after_kan ||
        s.round.next_deck_ix <= s.round.last_deck_ix ||
        s.round.round_step >= kActionHistoryLength - 1) {
        return true;
    }
    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        if (s.players.riichi_declared[p]) {
            return true;
        }
        tot_kan += s.players.n_kan[p];
    }
    return s.round.n_kan_doras < tot_kan;
}

}  // namespace
}  // namespace mahcu::fast
