#pragma once

#include <cstdint>

#include "rl_types.cuh"

namespace hydra3::v72::rl {

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxActV71 = 125;

__device__ __forceinline__ int seat_rank_of(
    const mahcu::LaneRolloutMeta& m,
    int target_seat
) noexcept {
    const int s_t = m.scores[target_seat];
    const int w_t = static_cast<int>(m.init_wind[target_seat]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p == target_seat) {
            continue;
        }
        if (m.scores[p] > s_t || (m.scores[p] == s_t && static_cast<int>(m.init_wind[p]) < w_t)) {
            ++rk;
        }
    }
    return rk;
}

__device__ __forceinline__ double rl_warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

}  // namespace hydra3::v72::rl
