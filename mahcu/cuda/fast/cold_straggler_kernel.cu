// Single-lane cold kernel for long-horizon cold waves and straggler drain.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "cold_launch_detail.hpp"
#include "cold_pack_state_detail.cuh"
#include "cold_state_detail.cuh"
#include "cold_unpack_state_detail.cuh"
#include "launch_utils.cuh"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"

namespace mahcu::fast {
namespace {

// Legacy single-lane cold kernel, kept for launch_fast_drain_stragglers. It uses
// one step_core<true> instantiation and a WallSlot supplied by the caller.
// When is_drain is 0, the kernel processes cold_queue and keeps stepping any game
// that remains in a cold-triggering state, such as a haitei draw continuing into
// an exhaustive draw or a round transition, or a riichi continuing into a
// discard, all inside one unpack and repack. When is_drain is nonzero, it drains
// the final straggler tail.
__global__ void self_play_cold_kernel(
    DeviceBatch batch,
    Tables tables,
    EngineConfig config,
    u64 base_seed,
    int target_decisions,
    int is_drain
) {
    const u32 count = (is_drain != 0) ? static_cast<u32>(batch.games) : *batch.cold_count;
    // Huge multi-burst waves take contiguous block chunks: one block owns a
    // run of adjacent games, so the AoSoA-32 lines it streams stay in L2, and
    // every block gets the same number of games instead of one grid-stride
    // pass whose tail blocks finish early. The straggler drain keeps the plain
    // grid-stride walk over `batch.games`.
    u32 idx_first = 0U;
    u32 idx_end = 0U;
    u32 idx_step = 0U;
    if (is_drain != 0) {
        idx_first = blockIdx.x * blockDim.x + threadIdx.x;
        idx_end = count;
        idx_step = gridDim.x * blockDim.x;
    } else {
        const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
        const u32 start = blockIdx.x * chunk;
        idx_first = start + threadIdx.x;
        idx_end = (start + chunk < count) ? (start + chunk) : count;
        idx_step = kColdBlockThreads;
    }
    for (u32 idx = idx_first; idx < idx_end; idx += idx_step) {
        const int lane = (is_drain != 0) ? static_cast<int>(idx) : batch.cold_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };

        u32 dec_done = batch.hot[hidx(kDecDone)];
        u32 mode = kColdNone;
        if (is_drain != 0) {
            if (static_cast<int>(dec_done) >= target_decisions) {
                continue;
            }
        } else {
            const u32 dmeta = batch.hot[hidx(kDiscAndMeta)];
            mode = (dmeta >> 29U) & 7U;
            if (mode == kColdNone) {
                continue;
            }
        }

        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        u32 deal = 0U;
        State state;
        u32 old_deal = 0U;
        int old_rstep = 0;
        int old_dcnt[kPlayers] = {};
        int old_mcnt[kPlayers] = {};
        int old_nkan[kPlayers] = {};
        bool have_action = false;
        int act = -1;
        bool force_one = false;
        bool rebuilt_round = false;
        // One slot for the whole game: `step_with_seed`/`reset_with_seed` each
        // built their own `WallSlot` (a 432 B local temporary) per call.
        WallSlot slot;

        if (is_drain == 0 && mode == kColdResetOnly) {
            deal = batch.cold[lane].deal;
            old_deal = deal;
            state.terminated = 1;
            state.truncated = 0;
            force_one = true;
        } else {
            unpack_fast_to_state(
                batch,
                lane,
                state,
                deal,
                tables,
                config,
                false,
                false,
                is_drain != 0
            );
            old_deal = deal;
            old_rstep = state.round.round_step;
            for (int p = 0; p < kPlayers; ++p) {
                old_dcnt[p] = static_cast<int>(state.players.discard_counts[p]);
                old_mcnt[p] = static_cast<int>(state.players.meld_counts[p]);
                old_nkan[p] = static_cast<int>(state.players.n_kan[p]);
            }
            if (is_drain == 0 && mode == kColdFullStep) {
                act = static_cast<int>(batch.hot[hidx(kColdAction)] & 0xFFU) - 1;
                have_action = true;
                force_one = true;
            } else if (is_drain == 0 && mode == kColdAdvanceOnly) {
                advance_to_next_decision(state, tables, config.rules);
                if (state.terminated || state.truncated) {
                    for (int p = 0; p < kPlayers; ++p) {
                        state.rewards[p] = 0.0F;
                    }
                }
                if (state.round.terminated_round && config.one_round) {
                    state.terminated = true;
                }
                if (config.auto_round_end && !config.one_round && state.round.terminated_round &&
                    !state.terminated) {
                    const u32 wall_key =
                        next_round_wall_key(state, deal, config.crn_round_wall_key);
                    prepare_next_wall(tables, config.rules, seed, wall_key, slot);
                    ++deal;
                    if (!start_next_round_or_end_game<true>(
                            tables,
                            state,
                            slot.round,
                            config.rules
                        )) {
                        rebuilt_round = true;
                    }
                }
                if (state.terminated) {
                    const int current = state.current_player;
                    for (int a = 0; a < kMaxActions; ++a) {
                        state.players.legal_action_mask[current][a] = 1U;
                    }
                    sync_env_mask(state);
                }
                ++dec_done;
            }
        }

        WallRng rng{
            static_cast<u64>(batch.hot[hidx(kRngLo)]) |
            (static_cast<u64>(batch.hot[hidx(kRngHi)]) << 32U)
        };
        bool rng_dirty = false;
        bool ran_step = false;
        while (force_one ||
               (target_decisions >= 0 && static_cast<int>(dec_done) < target_decisions &&
                ((is_drain != 0) || state_needs_cold(state)))) {
            if (!have_action) {
                if (state.terminated || state.truncated) {
                    // Inlined `reset_with_seed<true>`: the caller-owned slot is
                    // reused instead of a fresh 432 B local copy per reset.
                    WallRng drng = dealer_rng_init(seed);
                    const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                    const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : deal;
                    prepare_next_wall(tables, config.rules, seed, wall_key, slot);
                    ++deal;
                    reset_with_dealer<true>(tables, state, dealer, slot.round, config);
                    rebuilt_round = true;
                }
                act = choose_self_play_action(state, rng);
                rng_dirty = true;
            }
            // Inlined `step_with_seed<true>`: start from "no wall prepared" so a
            // transition inside the step shuffles a fresh wall exactly as before.
            slot.ready = false;
            const u32 pre_deal = deal;
            const int pre_rstep = state.round.round_step;
            step_core<true>(tables, state, act, slot, seed, deal, config);
            if (!state.round.terminated_round &&
                (deal != pre_deal || state.round.round_step < pre_rstep)) {
                rebuilt_round = true;
            }
            ++dec_done;
            have_action = false;
            force_one = false;
            ran_step = true;
        }

        if (rng_dirty) {
            batch.hot[hidx(kRngLo)] = static_cast<u32>(rng.state);
            batch.hot[hidx(kRngHi)] = static_cast<u32>(rng.state >> 32U);
        }
        batch.hot[hidx(kDecDone)] = dec_done;

        // A natural game end consumes a deal without re-initialising the round
        // (`terminated_round == 1`), so its deck and history were never
        // materialised by the partial unpack. By contrast, a fresh reset or a
        // round transition that subsequently terminates via an illegal action
        // (`terminated_round == 0`) DID rebuild the entire round state and must
        // rewrite deck, history, river masks, and melds.
        const bool round_changed = (deal != old_deal) || (state.round.round_step < old_rstep);
        const bool rewrote_round =
            rebuilt_round || (round_changed && !state.round.terminated_round);
        const int hist_start = rewrote_round
            ? 0
            : (old_rstep >= kActionHistoryLength ? kActionHistoryLength - 1 : old_rstep);
        const bool write_rm = ran_step || (mode != kColdAdvanceOnly) || round_changed;
        pack_state_to_fast(
            state,
            deal,
            batch,
            lane,
            true,
            rewrote_round,
            hist_start,
            write_rm,
            rewrote_round ? nullptr : old_dcnt,
            rewrote_round ? nullptr : old_mcnt,
            rewrote_round ? nullptr : old_nkan
        );
    }
}

}  // namespace

void launch_fast_cold_wave(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    unsigned int blocks,
    cudaStream_t stream
) {
    self_play_cold_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        tables,
        config,
        base_seed,
        target_decisions,
        0
    );
}

void launch_fast_drain_stragglers(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(self_play_cold_kernel, cudaFuncCachePreferL1);
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    self_play_cold_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        tables,
        config,
        base_seed,
        target_decisions,
        1
    );
}

}  // namespace mahcu::fast
