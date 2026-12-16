// Shared header-only register-only SWAR device helpers (STACK: 0).
//
// `kokushi_wait_mask_swar` evaluates the exact 13-orphan wait bitmask for a
// closed 13-tile SWAR hand without local arrays, shared across
// `batch.cu`, `packet_v72.cu`, `search_primitives.cu`, and
// `aivat_kernels.cu`. Callers must gate on `meld_count == 0` and OR this with
// `swar::fast_can_win_mask` so all-terminal/honor standard and chiitoitsu hands
// retain their waits.
#pragma once

#include "mahcu/common.hpp"
#include "mahcu/swar_hand.hpp"

namespace mahcu::cuda_detail {

inline constexpr u64 kKokushiAll13Mask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
    (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);

__device__ __forceinline__ u64 kokushi_wait_mask_swar(u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    if (!swar::fast_kokushi_candidate(hm, hp, hs)) {
        return 0ULL;
    }
    int present = 0;
    int pairs = 0;
    int total = 0;
    int missing = -1;
    auto acc = [&](u32 cnt_u, int face_id) {
        const int cnt = static_cast<int>(cnt_u);
        total += cnt;
        if (cnt > 0) {
            ++present;
            if (cnt == 2) {
                ++pairs;
            }
        } else {
            missing = face_id;
        }
    };
    acc(hm & 7U, 0);
    acc((hm >> 24U) & 7U, 8);
    acc(hp & 7U, 9);
    acc((hp >> 24U) & 7U, 17);
    acc(hs & 7U, 18);
    acc((hs >> 24U) & 7U, 26);
    acc(hz & 7U, 27);
    acc((hz >> 3U) & 7U, 28);
    acc((hz >> 6U) & 7U, 29);
    acc((hz >> 9U) & 7U, 30);
    acc((hz >> 12U) & 7U, 31);
    acc((hz >> 15U) & 7U, 32);
    acc((hz >> 18U) & 7U, 33);
    if (total != kInitialHandTiles) {
        return 0ULL;
    }
    if (present == 13) {
        return kKokushiAll13Mask;
    }
    if (present == 12 && pairs == 1 && missing >= 0) {
        return 1ULL << static_cast<u32>(missing);
    }
    return 0ULL;
}

__device__ __forceinline__ void expand_hand37_local(
    i8* out,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz
) noexcept {
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const u32 shift = static_cast<u32>(r * 3);
        out[r] = static_cast<i8>((hm >> shift) & 7U);
        out[9 + r] = static_cast<i8>((hp >> shift) & 7U);
        out[18 + r] = static_cast<i8>((hs >> shift) & 7U);
    }
#pragma unroll
    for (int h = 0; h < 7; ++h) {
        out[27 + h] = static_cast<i8>((hz >> static_cast<u32>(h * 3)) & 7U);
    }
    const i8 rm = static_cast<i8>((hz >> 21U) & 1U);
    const i8 rp = static_cast<i8>((hz >> 22U) & 1U);
    const i8 rs = static_cast<i8>((hz >> 23U) & 1U);
    out[34] = rm;
    out[35] = rp;
    out[36] = rs;
    out[4] = static_cast<i8>(out[4] - rm);
    out[13] = static_cast<i8>(out[13] - rp);
    out[22] = static_cast<i8>(out[22] - rs);
}

}  // namespace mahcu::cuda_detail
