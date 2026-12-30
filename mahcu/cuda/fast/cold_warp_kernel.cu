// Warp-cooperative cold transition kernel and launchers.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "cold_launch_detail.hpp"
#include "cold_state_detail.cuh"
#include "cold_warp_pack_detail.cuh"
#include "cold_warp_unpack_detail.cuh"
#include "launch_utils.cuh"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"

namespace mahcu::fast {
namespace {

// Warp-cooperative cold kernel: 32 threads per block (one warp), one cold game
// per block. `State` and `WallSlot` stay in shared memory, so neither the
// 2,256 B state nor the 432 B prepared round is ever copied into local memory
// and the unpack/pack run across all 32 lanes. The lane-0 transition is the only
// serial part (rule code that is inherently single-game).
// `kExternalAction` drives the one-step externally supplied action variant: at
// most one decision, no policy RNG, and the supplied action is applied even
// when it is illegal so the reference penalty path runs unchanged.
template <bool kExternalAction, bool kFusedRiichi = false>
__global__ void fast_cold_warp_kernel(
    DeviceBatch batch,
    Tables tables,
    EngineConfig config,
    u64 base_seed,
    int target_decisions,
    const i32* MAHCU_RESTRICT ext_actions
) {
    __shared__ __align__(16) unsigned char shared_raw[sizeof(ColdShared)];
    ColdShared& sh = *reinterpret_cast<ColdShared*>(shared_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.cold_count;
    for (u32 idx = blockIdx.x; idx < count; idx += gridDim.x) {
        const int lane = batch.cold_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        // Every lane reads the same game, so `mode` and this early exit are
        // warp-uniform.
        const u32 mode = (batch.hot[hidx(kDiscAndMeta)] >> 29U) & 7U;
        if (mode == kColdNone) {
            continue;
        }

        for (int f = tid; f < kHotWords; f += 32) {
            sh.hw[f] = batch.hot[hidx(f)];
        }
        __syncwarp();

        if (mode != kColdResetOnly) {
            // The shared state is reused across games, so stale bytes from the
            // previous block iteration must be cleared before the partial
            // unpack: the single-lane kernel relied on a fresh default image.
            auto* words = reinterpret_cast<u32*>(&sh.state);
            for (int i = tid; i < kStateU32s; i += 32) {
                words[i] = 0U;
            }
            __syncwarp();
        }
        unpack_fast_to_state_warp(batch, lane, sh, tid, mode, config.per_seat_draw_queues);

        if (tid == 0) {
            const u64 seed = resolve_lane_seed(batch, base_seed, lane);
            u32 dec_done = batch.hot[hidx(kDecDone)];
            bool ran_step = false;
            bool rebuilt_round = false;
            if constexpr (kExternalAction) {
                if (mode != kColdResetOnly) {
                    // Same capture the single-lane kernel does right after
                    // unpack; the reset-only path recorded these in the unpack.
                    sh.old_deal = sh.deal;
                    sh.old_rstep = sh.state.round.round_step;
                }
                if (mode == kColdResetOnly) {
                    // Reset first, then apply the supplied action: the exact
                    // reset-then-step sequence of the reference `step_kernel`.
                    WallRng drng = dealer_rng_init(seed);
                    const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                    const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : sh.deal;
                    prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                    ++sh.deal;
                    reset_with_dealer<true>(tables, sh.state, dealer, sh.slot.round, config);
                    rebuilt_round = true;
                    const int act = ext_actions[lane];
                    step_core_external<true, kFusedRiichi>(
                        tables,
                        sh.state,
                        act,
                        sh.slot,
                        seed,
                        sh.deal,
                        config
                    );
                    ++dec_done;
                    ran_step = true;
                } else if (mode == kColdFullStep) {
                    // The supplied action bypasses the legal mask exactly like
                    // `step_kernel`, so out-of-range actions take the penalty.
                    const int act = ext_actions[lane];
                    step_core_external<true, kFusedRiichi>(
                        tables,
                        sh.state,
                        act,
                        sh.slot,
                        seed,
                        sh.deal,
                        config
                    );
                    ++dec_done;
                    ran_step = true;
                } else if (mode == kColdAdvanceOnly) {
                    advance_to_next_decision(sh.state, tables, config.rules);
                    if (sh.state.terminated || sh.state.truncated) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sh.state.rewards[p] = 0.0F;
                        }
                    }
                    if (sh.state.round.terminated_round && config.one_round) {
                        sh.state.terminated = true;
                    }
                    if (config.auto_round_end && !config.one_round &&
                        sh.state.round.terminated_round && !sh.state.terminated) {
                        const u32 wall_key =
                            next_round_wall_key(sh.state, sh.deal, config.crn_round_wall_key);
                        prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                        ++sh.deal;
                        if (!start_next_round_or_end_game<true>(
                                tables,
                                sh.state,
                                sh.slot.round,
                                config.rules
                            )) {
                            rebuilt_round = true;
                        }
                    }
                    if (sh.state.terminated) {
                        const int current = sh.state.current_player;
                        for (int a = 0; a < kMaxActions; ++a) {
                            sh.state.players.legal_action_mask[current][a] = 1U;
                        }
                        sync_env_mask(sh.state);
                    }
                    ++dec_done;
                }
                batch.hot[hidx(kDecDone)] = dec_done;
            } else {
                bool have_action = false;
                int act = -1;
                bool force_one = (mode == kColdResetOnly);
                if (mode != kColdResetOnly) {
                    // Same capture the single-lane kernel does right after
                    // unpack; the reset-only path recorded these in the unpack.
                    sh.old_deal = sh.deal;
                    sh.old_rstep = sh.state.round.round_step;
                }

                if (mode == kColdFullStep) {
                    act = static_cast<int>(sh.hw[kColdAction] & 0xFFU) - 1;
                    have_action = true;
                    force_one = true;
                } else if (mode == kColdAdvanceOnly) {
                    advance_to_next_decision(sh.state, tables, config.rules);
                    if (sh.state.terminated || sh.state.truncated) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sh.state.rewards[p] = 0.0F;
                        }
                    }
                    if (sh.state.round.terminated_round && config.one_round) {
                        sh.state.terminated = true;
                    }
                    if (config.auto_round_end && !config.one_round &&
                        sh.state.round.terminated_round && !sh.state.terminated) {
                        const u32 wall_key =
                            next_round_wall_key(sh.state, sh.deal, config.crn_round_wall_key);
                        prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                        ++sh.deal;
                        if (!start_next_round_or_end_game<true>(
                                tables,
                                sh.state,
                                sh.slot.round,
                                config.rules
                            )) {
                            rebuilt_round = true;
                        }
                    }
                    if (sh.state.terminated) {
                        const int current = sh.state.current_player;
                        for (int a = 0; a < kMaxActions; ++a) {
                            sh.state.players.legal_action_mask[current][a] = 1U;
                        }
                        sync_env_mask(sh.state);
                    }
                    ++dec_done;
                }

                WallRng rng{
                    static_cast<u64>(batch.hot[hidx(kRngLo)]) |
                    (static_cast<u64>(batch.hot[hidx(kRngHi)]) << 32U)
                };
                bool rng_dirty = false;

                while (force_one ||
                       (target_decisions >= 0 && static_cast<int>(dec_done) < target_decisions &&
                        state_needs_cold(sh.state))) {
                    if (!have_action) {
                        if (sh.state.terminated || sh.state.truncated) {
                            WallRng drng = dealer_rng_init(seed);
                            const int dealer = static_cast<int>(rng_below(drng, kPlayers));
                            const u32 wall_key =
                                config.crn_round_wall_key ? crn_wall_key(0, 0) : sh.deal;
                            prepare_next_wall(tables, config.rules, seed, wall_key, sh.slot);
                            ++sh.deal;
                            reset_with_dealer<true>(
                                tables,
                                sh.state,
                                dealer,
                                sh.slot.round,
                                config
                            );
                            rebuilt_round = true;
                        }
                        act = choose_self_play_action(sh.state, rng);
                        rng_dirty = true;
                    }
                    sh.slot.ready = false;
                    const u32 pre_deal = sh.deal;
                    const int pre_rstep = sh.state.round.round_step;
                    step_core<true>(tables, sh.state, act, sh.slot, seed, sh.deal, config);
                    if (!sh.state.round.terminated_round &&
                        (sh.deal != pre_deal || sh.state.round.round_step < pre_rstep)) {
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
            }

            // A natural game end consumes a deal without re-initialising the
            // round (`terminated_round == 1`), so its deck and history were
            // never materialised by the partial unpack. By contrast, a fresh
            // reset or a round transition that subsequently terminates via an
            // illegal action (`terminated_round == 0`) DID rebuild the entire
            // round state and must overwrite deck, history, river masks, and
            // melds.
            const bool round_changed =
                (sh.deal != sh.old_deal) || (sh.state.round.round_step < sh.old_rstep);
            const bool rewrote_round = (mode == kColdResetOnly) || rebuilt_round ||
                (round_changed && !sh.state.round.terminated_round);
            sh.round_changed = rewrote_round ? 1 : 0;
            sh.hist_start = rewrote_round
                ? 0
                : (sh.old_rstep >= kActionHistoryLength ? kActionHistoryLength - 1 : sh.old_rstep);
            sh.write_rm = (ran_step || (mode != kColdAdvanceOnly) || round_changed) ? 1 : 0;
        }
        __syncwarp();
        pack_state_to_fast_warp(
            sh,
            batch,
            lane,
            tid,
            sh.round_changed != 0,
            sh.hist_start,
            sh.write_rm != 0
        );
    }
}

}  // namespace

void launch_fast_cold_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        // Favour the ~2.9 KB/block shared window over L1 so 8 warps fit per SM.
        return cudaFuncSetAttribute(
            fast_cold_warp_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int games = static_cast<unsigned int>(batch.games);
    if (games == 0U) {
        return;
    }
    // Hybrid cold dispatch. A warp-per-game block runs one cold game at a time
    // with the whole State in shared memory; that wins whenever the queue is
    // short or hop-limited (single steps, small/medium batches, per-decision
    // bursts). A massive multi-burst wave (`524k x 1024` and larger) instead
    // pays the per-game block ramp over and over, so it runs the contiguous
    // block-chunk kernel: 144 blocks x 64 threads cover the queue evenly and
    // each game keeps its own AoSoA stream hot in L2.
    const unsigned int sm_count = query_device_sm_count();
    if (target_decisions < 0 || batch.games <= 65536 || target_decisions <= 32) {
        // 8 resident warps/SM across every SM on the active device.
        const unsigned int max_cold_warp_blocks = 8U * sm_count;
        const unsigned int blocks = games < max_cold_warp_blocks ? games : max_cold_warp_blocks;
        fast_cold_warp_kernel<false><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            target_decisions,
            nullptr
        );
    } else {
        // 3 blocks/SM across every SM on the active device.
        const unsigned int max_cold_blocks = 3U * sm_count;
        launch_fast_cold_wave(
            batch,
            tables,
            config,
            base_seed,
            target_decisions,
            max_cold_blocks,
            stream
        );
    }
}

void launch_fast_cold_external_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    const i32* actions,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        // Favour the ~2.9 KB/block shared window over L1 so 8 warps fit per SM.
        const cudaError_t e0 = cudaFuncSetAttribute(
            fast_cold_warp_kernel<true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            fast_cold_warp_kernel<true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int max_cold_warp_blocks = 8U * query_device_sm_count();
    const unsigned int games = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = games < max_cold_warp_blocks ? games : max_cold_warp_blocks;
    if (blocks == 0U) {
        return;
    }
    // The relative target (-1) with the external flag means "at most one
    // decision, no policy RNG"; the supplied action is applied either way.
    if (config.fused_riichi) {
        fast_cold_warp_kernel<true, true><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            -1,
            actions
        );
    } else {
        fast_cold_warp_kernel<true, false><<<blocks, kColdWarpThreads, 0, stream>>>(
            batch,
            tables,
            config,
            base_seed,
            -1,
            actions
        );
    }
}

}  // namespace mahcu::fast
