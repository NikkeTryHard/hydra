// Shared imaginary-deal Philox, register-hand, and flush helpers.
#pragma once

#include "basic_detail.cuh"
#include "config_detail.cuh"

namespace mahcu::aivat_detail {

struct ImagResetShared {
    u8 deck[kPhysicalTiles][kImagBlockThreads];
    u32 h[16][kImagBlockThreads];
};

__device__ __forceinline__ void philox4x32_round_dev(
    u32& c0,
    u32& c1,
    u32& c2,
    u32& c3,
    u32 k0,
    u32 k1
) noexcept {
    constexpr u64 kMul0 = 0xD2511F53ULL;
    constexpr u64 kMul1 = 0xCD9E8D57ULL;
    const u64 p0 = kMul0 * static_cast<u64>(c0);
    const u64 p1 = kMul1 * static_cast<u64>(c2);
    const u32 hi0 = static_cast<u32>(p0 >> 32U);
    const u32 lo0 = static_cast<u32>(p0);
    const u32 hi1 = static_cast<u32>(p1 >> 32U);
    const u32 lo1 = static_cast<u32>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

__device__ __forceinline__ void philox4x32_10_dev(
    u32 c0,
    u32 c1,
    u32 c2,
    u32 c3,
    u32 k0,
    u32 k1,
    u32& o0,
    u32& o1,
    u32& o2,
    u32& o3
) noexcept {
    constexpr u32 kWeyl0 = 0x9E3779B9U;
    constexpr u32 kWeyl1 = 0xBB67AE85U;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        philox4x32_round_dev(c0, c1, c2, c3, k0, k1);
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    o0 = c0;
    o1 = c1;
    o2 = c2;
    o3 = c3;
}

__device__ __forceinline__ void imag_add_face_regs(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int face
) noexcept {
    const int type = fast::fast_tile_type(face);
    const int grp = fast::fast_tile_group(type);
    const int idx = type - grp * 9;
    const u32 add = (1U << static_cast<u32>(idx * 3)) + ((grp < 3) ? (1U << 27U) : 0U);
    if (grp == 0) {
        hm += add;
    } else if (grp == 1) {
        hp += add;
    } else if (grp == 2) {
        hs += add;
    } else {
        hz += add;
    }
    if (face >= kTileTypes) {
        hz |= 1U << static_cast<u32>(21 + (face - kTileTypes));
    }
}

__device__ __forceinline__ void imag_sub_type34_regs(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int type
) noexcept {
    const int grp = fast::fast_tile_group(type);
    const int idx = type - grp * 9;
    const u32 sub = (1U << static_cast<u32>(idx * 3)) + ((grp < 3) ? (1U << 27U) : 0U);
    if (grp == 0) {
        hm -= sub;
    } else if (grp == 1) {
        hp -= sub;
    } else if (grp == 2) {
        hs -= sub;
    } else {
        hz -= sub;
    }
}

__device__ __forceinline__ u32
imag_face_count_after_draw(int type, u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    const int grp = fast::fast_tile_group(type);
    const int idx = type - grp * 9;
    const u32 w = (grp == 0) ? hm : ((grp == 1) ? hp : ((grp == 2) ? hs : hz));
    u32 count = (w >> static_cast<u32>(idx * 3)) & 7U;
    if (is_five_type(type)) {
        count -= (hz >> static_cast<u32>(21 + grp)) & 1U;
    }
    return count;
}

// Register-only Kokushi-Musou 13-tile wait mask (ZERO stack arrays, STACK: 0!).
__device__ __forceinline__ u64 kokushi_wait_mask_reg(u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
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
        return fast::kOrphanBitMask;
    }
    if (present == 12 && pairs == 1 && missing >= 0) {
        return 1ULL << static_cast<u32>(missing);
    }
    return 0ULL;
}

__device__ __forceinline__ u64
imag_win_mask_13(const Tables& tables, u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    u64 mask = swar::fast_can_win_mask<true>(tables, hm, hp, hs, hz);
    if (swar::fast_kokushi_candidate(hm, hp, hs)) {
        mask |= kokushi_wait_mask_reg(hm, hp, hs, hz);
    }
    return mask;
}

__device__ __forceinline__ void imag_flush_deck_lane(
    const u8 deck_sh[kPhysicalTiles][kImagBlockThreads],
    u8* MAHCU_RESTRICT deck,
    int lane,
    int tid
) noexcept {
    u32* const dst = reinterpret_cast<u32*>(deck + fast::deck_idx(lane, 0));
    auto pack4 = [&](int base) -> u32 {
        u32 v = 0U;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = base + k;
            if (j < kPhysicalTiles) {
                v |= static_cast<u32>(deck_sh[j][tid]) << static_cast<u32>(8 * k);
            }
        }
        return v;
    };
#pragma unroll
    for (int q = 0; q < fast::kDeckStride / 16; ++q) {
        const int base = q * 16;
        const uint4 val =
            make_uint4(pack4(base), pack4(base + 4), pack4(base + 8), pack4(base + 12));
        *reinterpret_cast<uint4*>(dst + q * 4) = val;
    }
}

}  // namespace mahcu::aivat_detail
