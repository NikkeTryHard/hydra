// Native initial and epoch reset kernels and launchers.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "../fast_hand.hpp"
#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "launch_utils.cuh"
#include "mahcu/engine.hpp"
#include "reset_detail.cuh"

namespace mahcu::fast {
namespace {

// Zero-spill initial reset. Mirrors reset_with_seed(tables, state, seed, 0,
// config) followed by pack_state_to_fast(state, 1, batch, lane, false) bit for
// bit, but keeps the wall and the four dealt hands in shared memory. The rare
// opening hands whose first decision needs the reference rule code (kokushi
// candidate, tenhou, or a hand that might declare riichi) are tagged
// kColdResetOnly and pushed onto cold_queue; the cold fallback replays
// reset_with_seed from deal 0 with the full reference engine.
__global__ __launch_bounds__(kResetBlockThreads, 7) void fast_init_reset_kernel(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    RuleConfig rules,
    bool per_seat_queues
) {
    __shared__ ResetShared sh;

    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * kResetBlockThreads);
    for (int base = static_cast<int>(blockIdx.x * kResetBlockThreads); base < batch.games;
         base += stride) {
        const int lane = base + tid;
        if (lane >= batch.games) {
            continue;
        }
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, static_cast<u32>(kPlayers)));
        shuffle_into_column(sh, tid, seed, 0U);
        if (commit_fresh_round(
                batch,
                tables,
                sh,
                lane,
                tid,
                dealer,
                round_limit,
                1U,
                false,
                rules.enable_ura_dora,
                rules.enable_special_abortive_draw,
                per_seat_queues
            )) {
            continue;
        }
        const u32 dm = batch.hot[hidx(kDiscAndMeta)];
        batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
        // The cold fallback replays reset_with_seed, which shuffles deal 0.
        batch.cold[lane].deal = 0U;
        const u32 pos = atomicAdd(batch.cold_count, 1U);
        batch.cold_queue[pos] = lane;
    }
}

template <bool kOnlyDone>
__global__ void __launch_bounds__(kResetBlockThreads, 4) fast_epoch_reset_kernel(
    DeviceBatch batch,
    Tables tables,
    u64 epoch_seed,
    u64 base_seed_fallback,
    bool init_active_seeds,
    u64* lane_seeds_io,
    i8 round_limit,
    RuleConfig rules,
    bool per_seat_queues
) {
    __shared__ ResetShared sh;

    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * kResetBlockThreads);
    for (int base = static_cast<int>(blockIdx.x * kResetBlockThreads); base < batch.games;
         base += stride) {
        const int lane = base + tid;
        if (lane >= batch.games) {
            continue;
        }
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        if constexpr (kOnlyDone) {
            const u32 rpack = batch.hot[hidx(kRoundPack)];
            if (((rpack >> 28U) & 3U) == 0U) {
                if (init_active_seeds && lane_seeds_io != nullptr) {
                    lane_seeds_io[lane] = lane_seed(base_seed_fallback, lane);
                }
                continue;
            }
        }
        const u64 seed = lane_seed(epoch_seed, lane);
        if (lane_seeds_io != nullptr) {
            lane_seeds_io[lane] = seed;
        }
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, static_cast<u32>(kPlayers)));
        shuffle_into_column(sh, tid, seed, 0U);
        if (commit_fresh_round(
                batch,
                tables,
                sh,
                lane,
                tid,
                dealer,
                round_limit,
                1U,
                false,
                rules.enable_ura_dora,
                rules.enable_special_abortive_draw,
                per_seat_queues
            )) {
            continue;
        }
        const u32 dm = batch.hot[hidx(kDiscAndMeta)];
        batch.hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdResetOnly << 29U);
        batch.cold[lane].deal = 0U;
        const u32 pos = atomicAdd(batch.cold_count, 1U);
        batch.cold_queue[pos] = lane;
    }
}

}  // namespace

void launch_fast_init_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            fast_init_reset_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    // The kernel runs a grid-stride loop, so one block per 64 games fills every
    // wave without a host-side block cap.
    const unsigned int needed =
        (static_cast<unsigned int>(batch.games) + kResetBlockThreads - 1U) / kResetBlockThreads;
    if (needed == 0U) {
        return;
    }
    fast_init_reset_kernel<<<needed, kResetBlockThreads, 0, stream>>>(
        batch,
        tables,
        base_seed,
        config.round_limit,
        config.rules,
        config.per_seat_draw_queues
    );
}

void launch_fast_epoch_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 epoch_seed,
    u64 base_seed_fallback,
    bool init_active_seeds,
    u64* lane_seeds_io,
    bool only_done,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        const cudaError_t e0 = cudaFuncSetAttribute(
            fast_epoch_reset_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            fast_epoch_reset_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int needed =
        (static_cast<unsigned int>(batch.games) + kResetBlockThreads - 1U) / kResetBlockThreads;
    if (needed == 0U) {
        return;
    }
    if (only_done) {
        fast_epoch_reset_kernel<true><<<needed, kResetBlockThreads, 0, stream>>>(
            batch,
            tables,
            epoch_seed,
            base_seed_fallback,
            init_active_seeds,
            lane_seeds_io,
            config.round_limit,
            config.rules,
            config.per_seat_draw_queues
        );
    } else {
        fast_epoch_reset_kernel<false><<<needed, kResetBlockThreads, 0, stream>>>(
            batch,
            tables,
            epoch_seed,
            base_seed_fallback,
            init_active_seeds,
            lane_seeds_io,
            config.round_limit,
            config.rules,
            config.per_seat_draw_queues
        );
    }
}

void launch_fast_init_reset(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    cudaStream_t stream
) {
    EngineConfig config{};
    config.round_limit = round_limit;
    launch_fast_init_reset_with_rules(batch, tables, base_seed, config, stream);
}

}  // namespace mahcu::fast
