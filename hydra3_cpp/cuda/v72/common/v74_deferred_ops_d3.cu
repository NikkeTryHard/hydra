#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"
#include "v74_deferred_ops_detail.cuh"

namespace hydra3::v72 {
using namespace v74_detail;

__global__ void __launch_bounds__(
    kThreads,
    6
) v74_d3_capture_s34_kernel(D3CaptureS34Args a, int game_offset, int chunk_games) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (local_g >= chunk_games) {
        return;
    }
    const int g = game_offset + local_g;
    int slot = -1;
    if (lane == 0) {
        const mahcu::State& st = a.live_states[g];
        const bool k_ok = (a.kyoku_done_mask == nullptr) || (a.kyoku_done_mask[g] != 0U);
        const bool t_ok = (a.term_done_mask == nullptr) || (a.term_done_mask[g] == 0U);
        if (k_ok && t_ok && !st.terminated && !st.truncated &&
            static_cast<int>(st.round.round) >= a.min_round) {
            slot = static_cast<int>(
                atomicAdd(a.archive.d_write_cursor, 1U) % static_cast<U32>(a.archive.capacity)
            );
        }
    }
    slot = __shfl_sync(kFullMask, slot, 0);
    if (slot < 0) {
        return;
    }
    warp_copy_state_u32(&a.archive.d_states[slot], &a.live_states[g], lane);
    if (lane < 4 && a.live_prof_id4_opt != nullptr && a.archive.d_prof_id4_opt != nullptr) {
        a.archive.d_prof_id4_opt[static_cast<Sz>(slot) * 4U + static_cast<Sz>(lane)] =
            a.live_prof_id4_opt[static_cast<Sz>(g) * 4U + static_cast<Sz>(lane)];
    }
}

__global__ void __launch_bounds__(kThreads, 6) v74_d3_reset_finished_lanes_kernel(
    D3ResetFinishedLanesArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.games) {
        return;
    }
    int pick = -1;
    if (lane == 0) {
        const U32 cursor = *a.archive.d_write_cursor;
        const U32 cap_u = static_cast<U32>(a.archive.capacity);
        const U32 fill = (cursor < cap_u) ? cursor : cap_u;
        const bool is_done = (a.term_done_mask != nullptr) ? (a.term_done_mask[g] != 0U)
                                                           : a.live_states[g].terminated;
        const bool is_heldout = (a.heldout_mask != nullptr) && (a.heldout_mask[g] != 0U);
        if (fill > 0U && a.s34_reset_prob > 0.0F && is_done && !is_heldout) {
            const U32 step_lo = static_cast<U32>(a.rng_step);
            const U32 step_hi = static_cast<U32>(a.rng_step >> 32U);
            const U32 k0 = static_cast<U32>(a.rng_seed) + step_hi * 0x9E3779B9U;
            const U32 k1 = static_cast<U32>(a.rng_seed >> 32U) + step_hi * 0xBB67AE85U;
            const Philox4x32Out r =
                philox4x32_10(static_cast<U32>(g), 0xD3534001U, step_lo, a.rng_stream_id, k0, k1);
            if (a.s34_reset_prob >= 1.0F || philox_u01_open(r.v0) < a.s34_reset_prob) {
                pick = static_cast<int>((static_cast<U64>(r.v1) * static_cast<U64>(fill)) >> 32U);
            }
        }
        if (a.was_reset_out_opt != nullptr) {
            a.was_reset_out_opt[g] = (pick >= 0) ? 1U : 0U;
        }
        if (pick >= 0 && a.archive.d_total_replayed != nullptr) {
            atomicAdd(a.archive.d_total_replayed, 1U);
        }
    }
    pick = __shfl_sync(kFullMask, pick, 0);
    if (pick < 0) {
        return;
    }
    warp_copy_state_u32(&a.live_states[g], &a.archive.d_states[pick], lane);
    __syncwarp(kFullMask);
    if (lane == 0) {
        a.live_states[g].terminated = false;
        a.live_states[g].truncated = false;
    }
    if (lane < 4 && a.live_prof_id4_opt != nullptr && a.archive.d_prof_id4_opt != nullptr) {
        a.live_prof_id4_opt[static_cast<Sz>(g) * 4U + static_cast<Sz>(lane)] =
            a.archive.d_prof_id4_opt[static_cast<Sz>(pick) * 4U + static_cast<Sz>(lane)];
    }
}

}  // namespace hydra3::v72
