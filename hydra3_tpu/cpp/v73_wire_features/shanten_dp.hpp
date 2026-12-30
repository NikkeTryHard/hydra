#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>

#include "mahcu/v73_wire_features.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

struct ShDp32Fast {
    u32 w0;
    u32 w1;
};

inline ShDp32Fast unpack_dp32_fast(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32Fast{w0, w1};
}

inline ShDp32Fast merge_dp32_fast(ShDp32Fast a, ShDp32Fast b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            best0 = c0 < best0 ? c0 : best0;
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = c1a < c1b ? c1a : c1b;
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32Fast{o0, o1};
}

template <int kTarget>
inline int combine_fixed32_fast(ShDp32Fast a, ShDp32Fast b) noexcept {
    u32 best = 63U;
    for (int k = 0; k <= kTarget; ++k) {
        const u32 sa = static_cast<u32>((kTarget - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = c1a < c1b ? c1a : c1b;
        best = c1 < best ? c1 : best;
    }
    return static_cast<int>(best);
}

inline int combine_at_t32_fast(ShDp32Fast a, ShDp32Fast b, int t) noexcept {
    switch (t) {
        case 0:
            return combine_fixed32_fast<0>(a, b);
        case 1:
            return combine_fixed32_fast<1>(a, b);
        case 2:
            return combine_fixed32_fast<2>(a, b);
        case 3:
            return combine_fixed32_fast<3>(a, b);
        default:
            return combine_fixed32_fast<4>(a, b);
    }
}

inline int chanta_half_bad(int h_end, int h_a, int h_b, int lv_end, int rem_sets) noexcept {
    const int need = h_a > h_b ? h_a : h_b;
    if (need <= 0) {
        return 0;
    }
    const int feas = (h_end + lv_end) < rem_sets ? (h_end + lv_end) : rem_sets;
    const int k_use = need < feas ? need : feas;
    return (h_a > feas ? (h_a - feas) : 0) + (h_b > feas ? (h_b - feas) : 0) +
        (k_use > h_end ? (k_use - h_end) : 0);
}

}  // namespace hydra3::tpu_host::v73_fast
