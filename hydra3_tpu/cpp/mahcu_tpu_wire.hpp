#pragma once
// Bit-exact fast pure-CPU Hydra3 v7.2 wire encoding for TPU v6e/v5e host pools.
// Implements:
//   - Scalar port of mahcu/cuda/packet_v71_shanten.cu (ShDp32 + pair_dp[6], 6.58x faster,
//     0/16,384 bit mismatches vs compute_shanten_v71_cpu).
//   - Deduplicated encode_priv_extra_v72() emitting only cols 128..143 ([39, 16] BF16) +
//     optional b1_cd1_u8[4, 37] + b2_wait_u64[3] + b2_danger_u64[3] (via yaku_evaluate).
// Strictly CPU-only (zero CUDA dependencies); never modifies CUDA paths.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/v73_wire_features.hpp"
#include "mahcu/yaku.hpp"
#include "v73_wire_features.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline constexpr int kTpuTokenCountV72 = kTokenCountV72;
inline constexpr int kTpuTokenWidthV72 = kTokenWidthV72;
inline constexpr int kTpuTokenFloatsV72 = kTokenFloatsV72;
inline constexpr int kTpuPrivExtraColsV72 = kPrivExtraColsV72;
inline constexpr int kTpuPrivTokenWidthV72 = kPrivTokenWidthV72;
inline constexpr int kTpuPrivTokenFloatsV72 = kPrivTokenFloatsV72;
inline constexpr int kTpuWireVersionV73 = kWireVersionV73;
inline constexpr int kTpuMaxEventsV73 = kMaxEventsV73;
inline constexpr int kTpuTokExtColsV73 = kTokExtColsV73;
inline constexpr int kTpuCandFeatColsV73 = kCandFeatColsV73;
inline constexpr int kTpuTokExtFloatsV73 = kTokenCountV72 * kTokExtColsV73;
inline constexpr int kTpuCandFeatFloatsV73 = 32 * kCandFeatColsV73;
inline constexpr int kTpuWireVersionV8 = 8;
inline constexpr int kTpuMaxEventsV8 = kMaxEventsV72;
inline constexpr int kTpuV8ExtWidth = kTokExtColsV73;
inline constexpr int kTpuTokExtFloatsV8 = kTokenCountV72 * kTpuV8ExtWidth;

static_assert(kTpuTokenWidthV72 == 128, "Hydra3 v7.2 public wire must be 128 cols");
static_assert(kTpuPrivExtraColsV72 == 16, "Hydra3 v7.2 priv extra wire must be 16 cols");
static_assert(kTpuPrivTokenWidthV72 == 144, "Hydra3 v7.2 full priv wire must be 144 cols");
static_assert(kTpuTokExtColsV73 == 16, "Hydra3 v7.3 tok_ext wire must be 16 cols");
static_assert(kTpuCandFeatColsV73 == 16, "Hydra3 v7.3 cand_feat wire must be 16 cols");
static_assert(kTpuWireVersionV8 == 8, "Hydra3 v8 (v6_ext16) wire_version must be 8");
static_assert(kTpuMaxEventsV8 == 72, "Hydra3 v8 (v6_ext16) max_events must be 72");
static_assert(kTpuV8ExtWidth == 16, "Hydra3 v8 (v6_ext16) tok_ext width must be 16");

inline constexpr bool wire_has_tok_ext(int wire_version) noexcept {
    return wire_version == kWireVersionV73 || wire_version == kTpuWireVersionV8;
}

inline constexpr bool wire_has_cand_feat(int wire_version) noexcept {
    return wire_version == kWireVersionV73;
}

inline constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
inline constexpr u64 kOrphanMask34 = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
    (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
static_assert(std::popcount(kOrphanMask34) == 13, "kOrphanMask34 must have 13 orphan bits");

inline constexpr u16 kBf16Zero = 0x0000U;
inline constexpr u16 kBf16One = 0x3F80U;
inline constexpr u16 kBf16QuarterLut[5] = {0x0000U, 0x3E80U, 0x3F00U, 0x3F40U, 0x3F80U};
inline constexpr u16 kBf16EighthClampedLut[9] =
    {0x0000U, 0x3E00U, 0x3E80U, 0x3EC0U, 0x3F00U, 0x3F20U, 0x3F40U, 0x3F60U, 0x3F80U};

inline u16 bf16_quarter_bits(int v) noexcept {
    if (static_cast<u32>(v) <= 4U) {
        return kBf16QuarterLut[v];
    }
    return token_wire_detail::float_to_bfloat16_bits(static_cast<float>(v) * 0.25F);
}

inline u16 bf16_eighth_clamped_bits(int v) noexcept {
    return kBf16EighthClampedLut[clamp_int(v, 0, 8)];
}

// Recover discards beyond kMaxRiverTiles (24) from action_history so river overflow never
// drops unseen-tile subtractions or genbutsu/furiten bits. Zero overhead when dc <= 24.
template <typename Fn>
inline void for_each_river_overflow_discard(const State& s, int p, Fn&& fn) noexcept {
    const int dc = static_cast<int>(s.players.discard_counts[p]);
    if (dc <= kMaxRiverTiles) {
        return;
    }
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    int seen_disc = 0;
    for (int hi = 0; hi < rstep; ++hi) {
        const int ep = static_cast<int>(s.round.action_history[0][hi]);
        const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
        const int tg = static_cast<int>(s.round.action_history[2][hi]);
        if (ep == p && tg >= 0 && ea >= 0 && ea < kTileTypesWithRed) {
            if (seen_disc >= kMaxRiverTiles) {
                bool claimed = false;
                if (hi + 1 < rstep) {
                    const int np = static_cast<int>(s.round.action_history[0][hi + 1]);
                    const int na = static_cast<int>(s.round.action_history[1][hi + 1]) & 0x7F;
                    if (np != p &&
                        (na == kActionPon || na == kActionPonRed || na == kActionOpenKan ||
                         is_chi_action(na))) {
                        claimed = true;
                    }
                }
                fn(ea, claimed);
            }
            ++seen_disc;
        }
    }
}

inline constexpr std::array<u8, kTileTypes> kGroupOf34 = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
};

inline constexpr std::array<int, kTileTypes> kDeltaOf34 = {
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 15625,  3125,  625,   125,  25,  5,   1,
};

struct ShDp32 {
    u32 w0;
    u32 w1;
};

inline ShDp32 unpack_dp32_cpu(u32 packed) noexcept {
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
    return ShDp32{w0, w1};
}

inline ShDp32 merge_dp32_cpu(ShDp32 a, ShDp32 b) noexcept {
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
    return ShDp32{o0, o1};
}

template <int kTarget>
inline int combine_fixed32_cpu(ShDp32 a, ShDp32 b) noexcept {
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

inline int combine_at_t32_cpu(ShDp32 a, ShDp32 b, int t) noexcept {
    switch (t) {
        case 0:
            return combine_fixed32_cpu<0>(a, b);
        case 1:
            return combine_fixed32_cpu<1>(a, b);
        case 2:
            return combine_fixed32_cpu<2>(a, b);
        case 3:
            return combine_fixed32_cpu<3>(a, b);
        default:
            return combine_fixed32_cpu<4>(a, b);
    }
}

#if defined(__SSSE3__)
// 2 KiB L1-resident prefix-sum table mapping 4x2-bit shanten marginal deltas -> 8-byte lane:
// [s0, s1, s2, s3, s4, 63, 63, 63]. Sentinel 63 prevents unsigned u8 wraparound (63+63=126<255).
inline constexpr std::array<u64, 256> make_unpack_prefix8_lut() noexcept {
    std::array<u64, 256> lut{};
    for (u32 x = 0U; x < 256U; ++x) {
        const u64 s1 = static_cast<u64>(x & 3U);
        const u64 s2 = s1 + static_cast<u64>((x >> 2U) & 3U);
        const u64 s3 = s2 + static_cast<u64>((x >> 4U) & 3U);
        const u64 s4 = s3 + static_cast<u64>((x >> 6U) & 3U);
        lut[x] = (s1 << 8U) | (s2 << 16U) | (s3 << 24U) | (s4 << 32U) | (63ULL << 40U) |
            (63ULL << 48U) | (63ULL << 56U);
    }
    return lut;
}

inline constexpr std::array<u64, 256> kUnpackPrefix8 = make_unpack_prefix8_lut();

struct ShDpFast {
    __m128i v;
};

inline ShDpFast unpack_dp_fast_cpu(u32 packed) noexcept {
    const u64 v0 = kUnpackPrefix8[packed & 0xFFU];
    const u64 s1_base = static_cast<u64>((packed >> 8U) & 3U);
    const u64 v1 = kUnpackPrefix8[(packed >> 10U) & 0xFFU] + s1_base * 0x0000000101010101ULL;
    return ShDpFast{_mm_set_epi64x(static_cast<long long>(v1), static_cast<long long>(v0))};
}

inline ShDpFast merge_dp_fast_cpu(ShDpFast a, ShDpFast b) noexcept {
    const __m128i av = a.v;
    const __m128i bv = b.v;
    const __m128i k63 = _mm_set1_epi8(63);

    const __m128i m0 = _mm_min_epu8(
        _mm_add_epi8(av, _mm_shuffle_epi8(bv, _mm_set1_epi8(0))),
        _mm_add_epi8(
            _mm_slli_si128(av, 8),
            _mm_shuffle_epi8(bv, _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8))
        )
    );

    const __m128i a1 =
        _mm_shuffle_epi8(av, _mm_setr_epi8(7, 0, 1, 2, 3, 7, 7, 7, 7, 8, 9, 10, 11, 7, 7, 7));
    const __m128i m1 = _mm_min_epu8(
        _mm_add_epi8(a1, _mm_shuffle_epi8(bv, _mm_set1_epi8(1))),
        _mm_add_epi8(
            _mm_slli_si128(a1, 8),
            _mm_shuffle_epi8(bv, _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9))
        )
    );

    const __m128i a2 =
        _mm_shuffle_epi8(av, _mm_setr_epi8(7, 7, 0, 1, 2, 7, 7, 7, 7, 7, 8, 9, 10, 7, 7, 7));
    const __m128i m2 = _mm_min_epu8(
        _mm_add_epi8(a2, _mm_shuffle_epi8(bv, _mm_set1_epi8(2))),
        _mm_add_epi8(
            _mm_slli_si128(a2, 8),
            _mm_shuffle_epi8(
                bv,
                _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 10, 10, 10, 10, 10, 10, 10, 10)
            )
        )
    );

    const __m128i a3 =
        _mm_shuffle_epi8(av, _mm_setr_epi8(7, 7, 7, 0, 1, 7, 7, 7, 7, 7, 7, 8, 9, 7, 7, 7));
    const __m128i m3 = _mm_min_epu8(
        _mm_add_epi8(a3, _mm_shuffle_epi8(bv, _mm_set1_epi8(3))),
        _mm_add_epi8(
            _mm_slli_si128(a3, 8),
            _mm_shuffle_epi8(
                bv,
                _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11, 11, 11, 11)
            )
        )
    );

    const __m128i a4 =
        _mm_shuffle_epi8(av, _mm_setr_epi8(7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7, 8, 7, 7, 7));
    const __m128i m4 = _mm_min_epu8(
        _mm_add_epi8(a4, _mm_shuffle_epi8(bv, _mm_set1_epi8(4))),
        _mm_add_epi8(
            _mm_slli_si128(a4, 8),
            _mm_shuffle_epi8(
                bv,
                _mm_setr_epi8(7, 7, 7, 7, 7, 7, 7, 7, 12, 12, 12, 12, 12, 12, 12, 12)
            )
        )
    );

    const __m128i m01 = _mm_min_epu8(m0, m1);
    const __m128i m23 = _mm_min_epu8(m2, m3);
    const __m128i m0123 = _mm_min_epu8(m01, m23);
    return ShDpFast{_mm_min_epu8(_mm_min_epu8(m0123, m4), k63)};
}

alignas(16) inline constexpr i8 kRevCombineShuf[5][16] = {
    {8, 7, 7, 7, 7, 7, 7, 7, 0, 7, 7, 7, 7, 7, 7, 7},
    {9, 8, 7, 7, 7, 7, 7, 7, 1, 0, 7, 7, 7, 7, 7, 7},
    {10, 9, 8, 7, 7, 7, 7, 7, 2, 1, 0, 7, 7, 7, 7, 7},
    {11, 10, 9, 8, 7, 7, 7, 7, 3, 2, 1, 0, 7, 7, 7, 7},
    {12, 11, 10, 9, 8, 7, 7, 7, 4, 3, 2, 1, 0, 7, 7, 7},
};

inline int combine_at_t_fast_cpu(ShDpFast a, ShDpFast b, int t) noexcept {
    const int ti = (static_cast<u32>(t) <= 3U) ? t : 4;
    const __m128i shuf = _mm_load_si128(reinterpret_cast<const __m128i*>(kRevCombineShuf[ti]));
    const __m128i s = _mm_add_epi8(_mm_shuffle_epi8(a.v, shuf), b.v);
    __m128i m = _mm_min_epu8(s, _mm_srli_si128(s, 8));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_min_epu8(m, _mm_srli_si128(m, 1));
    const int best = _mm_cvtsi128_si32(m) & 0xFF;
    return best < 63 ? best : 63;
}
#else
using ShDpFast = ShDp32;

inline ShDpFast unpack_dp_fast_cpu(u32 packed) noexcept {
    return unpack_dp32_cpu(packed);
}

inline ShDpFast merge_dp_fast_cpu(ShDpFast a, ShDpFast b) noexcept {
    return merge_dp32_cpu(a, b);
}

inline int combine_at_t_fast_cpu(ShDpFast a, ShDpFast b, int t) noexcept {
    return combine_at_t32_cpu(a, b, t);
}
#endif

inline int complement_pair_idx_cpu(int g0, int g1) noexcept {
    const int a = g0 < g1 ? g0 : g1;
    const int b = g0 < g1 ? g1 : g0;
    const int p = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return 5 - p;
}

inline int shanten_cnt34_i8_fast_cpu(const Tables& tables, const i8* h, int meld_count) noexcept {
    const int c0 =
        (((((((h[0] * 5 + h[1]) * 5 + h[2]) * 5 + h[3]) * 5 + h[4]) * 5 + h[5]) * 5 + h[6]) * 5 +
         h[7]) *
            5 +
        h[8];
    const int c1 =
        (((((((h[9] * 5 + h[10]) * 5 + h[11]) * 5 + h[12]) * 5 + h[13]) * 5 + h[14]) * 5 + h[15]) *
             5 +
         h[16]) *
            5 +
        h[17];
    const int c2 =
        (((((((h[18] * 5 + h[19]) * 5 + h[20]) * 5 + h[21]) * 5 + h[22]) * 5 + h[23]) * 5 + h[24]) *
             5 +
         h[25]) *
            5 +
        h[26];
    const int c3 = static_cast<int>(kSuitCodeCount) +
        (((((h[27] * 5 + h[28]) * 5 + h[29]) * 5 + h[30]) * 5 + h[31]) * 5 + h[32]) * 5 + h[33];
    const ShDpFast d0 = unpack_dp_fast_cpu(shanten_word(tables, c0));
    const ShDpFast d1 = unpack_dp_fast_cpu(shanten_word(tables, c1));
    const ShDpFast d2 = unpack_dp_fast_cpu(shanten_word(tables, c2));
    const ShDpFast d3 = unpack_dp_fast_cpu(shanten_word(tables, c3));
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    int best =
        combine_at_t_fast_cpu(merge_dp_fast_cpu(d0, d1), merge_dp_fast_cpu(d2, d3), tsets) - 1;
    if (meld_count == 0) {
        u64 gt0 = 0ULL;
        u64 ge2 = 0ULL;
#if defined(__SSE2__)
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + 16));
        const __m128i z = _mm_setzero_si128();
        const __m128i one = _mm_set1_epi8(1);
        gt0 = static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_cmpgt_epi8(v0, z)))) |
            (static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_cmpgt_epi8(v1, z)))) << 16U) |
            (h[32] > 0 ? (1ULL << 32U) : 0ULL) | (h[33] > 0 ? (1ULL << 33U) : 0ULL);
        ge2 = static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_cmpgt_epi8(v0, one)))) |
            (static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_cmpgt_epi8(v1, one))))
             << 16U) |
            (h[32] >= 2 ? (1ULL << 32U) : 0ULL) | (h[33] >= 2 ? (1ULL << 33U) : 0ULL);
#else
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(h[f]);
            if (c > 0) {
                gt0 |= 1ULL << static_cast<u32>(f);
                if (c >= 2) {
                    ge2 |= 1ULL << static_cast<u32>(f);
                }
            }
        }
#endif
        const int kinds = std::popcount(gt0);
        const int pairs = std::popcount(ge2);
        const int okinds = std::popcount(gt0 & kOrphanMask34);
        const int mk = 7 - kinds;
        const int dp = 7 - pairs + (mk > 0 ? mk : 0) - 1;
        const int dor = 14 - okinds - ((ge2 & kOrphanMask34) != 0ULL ? 1 : 0) - 1;
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

inline int shanten_cnt34_int_fast_cpu(
    const Tables& tables,
    const int* cnt34,
    int meld_count
) noexcept {
    const int c0 =
        (((((((cnt34[0] * 5 + cnt34[1]) * 5 + cnt34[2]) * 5 + cnt34[3]) * 5 + cnt34[4]) * 5 +
           cnt34[5]) *
              5 +
          cnt34[6]) *
             5 +
         cnt34[7]) *
            5 +
        cnt34[8];
    const int c1 =
        (((((((cnt34[9] * 5 + cnt34[10]) * 5 + cnt34[11]) * 5 + cnt34[12]) * 5 + cnt34[13]) * 5 +
           cnt34[14]) *
              5 +
          cnt34[15]) *
             5 +
         cnt34[16]) *
            5 +
        cnt34[17];
    const int c2 =
        (((((((cnt34[18] * 5 + cnt34[19]) * 5 + cnt34[20]) * 5 + cnt34[21]) * 5 + cnt34[22]) * 5 +
           cnt34[23]) *
              5 +
          cnt34[24]) *
             5 +
         cnt34[25]) *
            5 +
        cnt34[26];
    const int c3 = static_cast<int>(kSuitCodeCount) +
        (((((cnt34[27] * 5 + cnt34[28]) * 5 + cnt34[29]) * 5 + cnt34[30]) * 5 + cnt34[31]) * 5 +
         cnt34[32]) *
            5 +
        cnt34[33];
    const ShDpFast d0 = unpack_dp_fast_cpu(shanten_word(tables, c0));
    const ShDpFast d1 = unpack_dp_fast_cpu(shanten_word(tables, c1));
    const ShDpFast d2 = unpack_dp_fast_cpu(shanten_word(tables, c2));
    const ShDpFast d3 = unpack_dp_fast_cpu(shanten_word(tables, c3));
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    int best =
        combine_at_t_fast_cpu(merge_dp_fast_cpu(d0, d1), merge_dp_fast_cpu(d2, d3), tsets) - 1;
    if (meld_count == 0) {
        u64 gt0 = 0ULL;
        u64 ge2 = 0ULL;
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = cnt34[f];
            if (c > 0) {
                gt0 |= 1ULL << static_cast<u32>(f);
                if (c >= 2) {
                    ge2 |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        const int kinds = std::popcount(gt0);
        const int pairs = std::popcount(ge2);
        const int okinds = std::popcount(gt0 & kOrphanMask34);
        const int mk = 7 - kinds;
        const int dp = 7 - pairs + (mk > 0 ? mk : 0) - 1;
        const int dor = 14 - okinds - ((ge2 & kOrphanMask34) != 0ULL ? 1 : 0) - 1;
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

// Optional cross-stage cache populated by encode_actor_tokens_v72_fast when wire_version >= 7
// so encode_v73_ext_and_cand_feat skips redundant river/meld/history/score-ladder/tenpai passes.
struct V72SharedForV73 {
    bool valid = false;
    bool public_view = false;
    bool seen_exact = false;
    bool has_ryukyoku = false;
    bool has_offered_win = false;
    int actor = 0;
    u32 pub_red_mask = 0U;
    u64 dora_mask = 0ULL;
    int seen[kTileTypes] = {};
    i8 omote_dora[kTileTypes] = {};
    u64 passed_mask[3] = {};
    u64 post_riichi_disc[kPlayers] = {};
    int pc_tsumo_streak[kPlayers] = {};
    int first_pr_slot[kPlayers] = {};
    u64 own_disc_mask[kPlayers] = {};
    int riichi_disc_slot[kPlayers] = {};
    int suit_disc_cnt[kPlayers][4] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 genbutsu_full[3] = {};
    v72_detail::ScoreLadderGrades sl_opp[3] = {};
    int order[kPlayers] = {};
    int hero_rank = 0;
    RyukyokuV72Out ryukyoku{};
    OfferedWinV72Out offered_win{};
    u64 tenpai_ev_mask = 0ULL;
    u8 tenpai_ev_rm_idx[kTileTypes] = {};
    u64 tenpai_wm[kTileTypes] = {};
    DamaRiichiEvV73Out tenpai_ev[kTileTypes]{};
};

inline void compute_shanten_v71_fast_cpu(
    const Tables& tables,
    const State& state,
    const v71_detail::ContextV71& ctx,
    bool public_view,
    ShantenOutV71& out
) noexcept {
    std::memset(&out, 0, sizeof(out));
    std::memset(out.d_min, 14, kTileTypes);
    std::memset(out.d_norm, 14, kTileTypes);
    std::memset(out.d_pairs, 14, kTileTypes);
    std::memset(out.d_orph, 14, kTileTypes);
    out.full_sh = 14;
    out.min_d_sh = 14;
    if (public_view) {
        return;
    }

    const int actor = ctx.actor;
    const int meld_count = static_cast<int>(state.players.meld_counts[actor]);
    const int tsets = clamp_int(4 - meld_count, 0, 4);

    int hand[kTileTypes];
    int base_code[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    u64 held_mask = 0ULL;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(state.players.hand[actor][f]);
        hand[f] = c;
        const int g = f >= 27 ? 3 : f / 9;
        base_code[g] += c * pow5(g < 3 ? (f - g * 9) : (f - 27 + 2));
        if (c > 0) {
            held_mask |= 1ULL << static_cast<u32>(f);
            ++base_kinds;
            if (c >= 2) {
                ++base_pairs;
            }
            if (is_orphan_tile(f)) {
                ++base_okinds;
                if (c >= 2) {
                    ++base_opairs;
                }
            }
        }
    }

    ShDpFast base_dp[4];
    for (int g = 0; g < 4; ++g) {
        base_dp[g] = unpack_dp_fast_cpu(shanten_word(tables, base_code[g]));
    }
    ShDpFast pair_dp[6];
    pair_dp[0] = merge_dp_fast_cpu(base_dp[0], base_dp[1]);
    pair_dp[1] = merge_dp_fast_cpu(base_dp[0], base_dp[2]);
    pair_dp[2] = merge_dp_fast_cpu(base_dp[0], base_dp[3]);
    pair_dp[3] = merge_dp_fast_cpu(base_dp[1], base_dp[2]);
    pair_dp[4] = merge_dp_fast_cpu(base_dp[1], base_dp[3]);
    pair_dp[5] = merge_dp_fast_cpu(base_dp[2], base_dp[3]);

    ShDpFast other_dp[4];
    other_dp[0] = merge_dp_fast_cpu(pair_dp[3], base_dp[3]);
    other_dp[1] = merge_dp_fast_cpu(pair_dp[5], base_dp[0]);
    other_dp[2] = merge_dp_fast_cpu(pair_dp[2], base_dp[1]);
    other_dp[3] = merge_dp_fast_cpu(pair_dp[0], base_dp[2]);

    int full_sh = combine_at_t_fast_cpu(other_dp[0], base_dp[0], tsets) - 1;
    if (meld_count == 0) {
        const int mk = 7 - base_kinds;
        const int fp = 7 - base_pairs + (mk > 0 ? mk : 0) - 1;
        const int fo = 14 - base_okinds - (base_opairs > 0 ? 1 : 0) - 1;
        full_sh = fp < full_sh ? fp : full_sh;
        full_sh = fo < full_sh ? fo : full_sh;
    }
    out.full_sh = static_cast<i8>(full_sh);

    ShDpFast s_plus_dp[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        if (hand[f] < 4) {
            const int g = static_cast<int>(kGroupOf34[static_cast<std::size_t>(f)]);
            const int code = base_code[g] + kDeltaOf34[static_cast<std::size_t>(f)];
            s_plus_dp[f] = unpack_dp_fast_cpu(shanten_word(tables, code));
        }
    }

    if (!ctx.is_discard_node) {
        int full_uke = 0;
        int live_waits = 0;
        for (int a = 0; a < kTileTypes; ++a) {
            const int ca = hand[a];
            if (ca >= 4) {
                continue;
            }
            const int ga = static_cast<int>(kGroupOf34[static_cast<std::size_t>(a)]);
            int nsh = combine_at_t_fast_cpu(other_dp[ga], s_plus_dp[a], tsets) - 1;
            if (meld_count == 0) {
                const int mka = 7 - (base_kinds + (ca == 0 ? 1 : 0));
                const int np = 7 - (base_pairs + (ca == 1 ? 1 : 0)) + (mka > 0 ? mka : 0) - 1;
                const bool ao = ((kOrphanMask34 >> static_cast<u32>(a)) & 1ULL) != 0ULL;
                const int no = 14 - (base_okinds + ((ao && ca == 0) ? 1 : 0)) -
                    ((base_opairs + ((ao && ca == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                nsh = np < nsh ? np : nsh;
                nsh = no < nsh ? no : nsh;
            }
            const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
            if (nsh == -1) {
                out.is_own_wait_mask |= 1ULL << static_cast<u32>(a);
                live_waits += (full_sh == 0 && live > 0) ? live : 0;
            }
            if (nsh < full_sh) {
                out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                full_uke += live > 0 ? live : 0;
            }
        }
        out.max_best_ukeire = static_cast<u8>(full_uke > 255 ? 255 : full_uke);
        out.best_tenpai_wait_live = static_cast<u8>(live_waits > 255 ? 255 : live_waits);
        return;
    }

    ShDpFast s_minus_dp[kTileTypes];
    int min_d_sh = 14;
    {
        u64 hm = held_mask;
        while (hm != 0ULL) {
            const int d = std::countr_zero(hm);
            hm &= hm - 1ULL;
            const int gd = static_cast<int>(kGroupOf34[static_cast<std::size_t>(d)]);
            const int code = base_code[gd] - kDeltaOf34[static_cast<std::size_t>(d)];
            s_minus_dp[d] = unpack_dp_fast_cpu(shanten_word(tables, code));
            const int dn = combine_at_t_fast_cpu(other_dp[gd], s_minus_dp[d], tsets) - 1;
            int dp = 14;
            int dor = 14;
            if (meld_count == 0) {
                const int cd = hand[d];
                const int mkd = 7 - (base_kinds - (cd == 1 ? 1 : 0));
                dp = 7 - (base_pairs - (cd == 2 ? 1 : 0)) + (mkd > 0 ? mkd : 0) - 1;
                const bool od = ((kOrphanMask34 >> static_cast<u32>(d)) & 1ULL) != 0ULL;
                dor = 14 - (base_okinds - ((od && cd == 1) ? 1 : 0)) -
                    ((base_opairs - ((od && cd == 2) ? 1 : 0)) > 0 ? 1 : 0) - 1;
            }
            int dm = dn < dp ? dn : dp;
            dm = dor < dm ? dor : dm;
            out.d_norm[d] = static_cast<i8>(dn);
            out.d_pairs[d] = static_cast<i8>(dp);
            out.d_orph[d] = static_cast<i8>(dor);
            out.d_min[d] = static_cast<i8>(dm);
            min_d_sh = dm < min_d_sh ? dm : min_d_sh;
        }
    }
    out.min_d_sh = static_cast<i8>(min_d_sh);

    const u64 own_river = ctx.own_disc_mask[actor];
    const u8 red_seen_mask = static_cast<u8>(ctx.own_red_mask | ctx.pub_red_mask);
    int max_best_uke = 0;
    int best_tenpai_live = 0;
    u64 hm = held_mask;
    while (hm != 0ULL) {
        const int d = std::countr_zero(hm);
        hm &= hm - 1ULL;
        const int gd = static_cast<int>(kGroupOf34[static_cast<std::size_t>(d)]);
        const int dm = static_cast<int>(out.d_min[d]);
        const int cd = hand[d];
        const int pd = base_pairs - (cd == 2 ? 1 : 0);
        const int kd = base_kinds - (cd == 1 ? 1 : 0);
        const bool od = ((kOrphanMask34 >> static_cast<u32>(d)) & 1ULL) != 0ULL;
        const int opd = base_opairs - ((od && cd == 2) ? 1 : 0);
        const int okd = base_okinds - ((od && cd == 1) ? 1 : 0);
        const int base_minus_d = base_code[gd] - kDeltaOf34[static_cast<std::size_t>(d)];

        ShDpFast d_other_dp[3];
        for (int slot = 0; slot < 3; ++slot) {
            const int ga = slot < gd ? slot : (slot + 1);
            d_other_dp[slot] =
                merge_dp_fast_cpu(s_minus_dp[d], pair_dp[complement_pair_idx_cpu(gd, ga)]);
        }

        const bool need_dead_eval = (dm == min_d_sh) || (dm == 0);
        int u_live = 0;
        int u_kinds = 0;
        int u_dora = 0;
        bool has_wait = false;
        bool has_fur = false;
        for (int a = 0; a < kTileTypes; ++a) {
            const int ca_after = hand[a] - (a == d ? 1 : 0);
            if (ca_after >= 4) {
                continue;
            }
            const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
            if (!need_dead_eval && live <= 0) {
                continue;
            }
            int nsh = full_sh;
            if (a != d) {
                const int ga = static_cast<int>(kGroupOf34[static_cast<std::size_t>(a)]);
                if (ga == gd) {
                    const int code = base_minus_d + kDeltaOf34[static_cast<std::size_t>(a)];
                    const ShDpFast w_dp = unpack_dp_fast_cpu(shanten_word(tables, code));
                    nsh = combine_at_t_fast_cpu(other_dp[gd], w_dp, tsets) - 1;
                } else {
                    const int slot = ga < gd ? ga : (ga - 1);
                    nsh = combine_at_t_fast_cpu(d_other_dp[slot], s_plus_dp[a], tsets) - 1;
                }
                if (meld_count == 0) {
                    const int mk_da = 7 - (kd + (ca_after == 0 ? 1 : 0));
                    const int np = 7 - (pd + (ca_after == 1 ? 1 : 0)) + (mk_da > 0 ? mk_da : 0) - 1;
                    const bool ao = ((kOrphanMask34 >> static_cast<u32>(a)) & 1ULL) != 0ULL;
                    const int no = 14 - (okd + ((ao && ca_after == 0) ? 1 : 0)) -
                        ((opd + ((ao && ca_after == 1) ? 1 : 0)) > 0 ? 1 : 0) - 1;
                    nsh = np < nsh ? np : nsh;
                    nsh = no < nsh ? no : nsh;
                }
            }
            if (nsh < dm) {
                if (live > 0) {
                    u_live += live;
                    ++u_kinds;
                    int db = static_cast<int>(ctx.dora_mult[a]) * live;
                    if (is_five_type(a) &&
                        ((red_seen_mask >>
                          static_cast<u32>(kGroupOf34[static_cast<std::size_t>(a)])) &
                         1U) == 0U) {
                        ++db;
                    }
                    u_dora += db;
                }
                if (dm == min_d_sh) {
                    out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                }
            }
            if (dm == 0 && nsh == -1) {
                has_wait = true;
                if (a == d || ((own_river >> static_cast<u32>(a)) & 1ULL) != 0ULL) {
                    has_fur = true;
                }
            }
        }
        out.ukeire_live[d] = static_cast<u8>(u_live > 255 ? 255 : u_live);
        out.ukeire_kinds[d] = static_cast<u8>(u_kinds);
        out.ukeire_dora[d] = static_cast<u8>(u_dora > 255 ? 255 : u_dora);
        if (dm == min_d_sh && u_live > max_best_uke) {
            max_best_uke = u_live;
        }
        if (has_wait) {
            out.riichi_tenpai_mask |= 1ULL << static_cast<u32>(d);
            if (has_fur) {
                out.disc_tenpai_furiten_mask |= 1ULL << static_cast<u32>(d);
            }
            best_tenpai_live = u_live > best_tenpai_live ? u_live : best_tenpai_live;
        }
    }
    out.max_best_ukeire = static_cast<u8>(max_best_uke > 255 ? 255 : max_best_uke);
    out.best_tenpai_wait_live = static_cast<u8>(best_tenpai_live > 255 ? 255 : best_tenpai_live);
    out.has_clean_tenpai =
        ((out.riichi_tenpai_mask & ~out.disc_tenpai_furiten_mask) != 0ULL) ? 1U : 0U;
}

inline void v8_put_ext_bf16(u16* dst, int row, int col, float v) noexcept {
    dst[static_cast<std::size_t>(row) * kTpuV8ExtWidth + static_cast<std::size_t>(col)] =
        token_wire_detail::float_to_bfloat16_bits(v);
}

inline float v8_opp_tile_suji_danger(int f, u64 gm, int seen_f) noexcept {
    const u64 fbit = 1ULL << static_cast<u32>(f);
    if ((gm & fbit) != 0ULL) {
        return 0.0F;
    }
    if (f >= 27) {
        return (seen_f >= 4) ? 0.0F : ((seen_f == 3) ? 0.15F : ((seen_f == 2) ? 0.5F : 1.0F));
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
    }
    if (r >= 6) {
        return ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
    }
    const bool lo = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    const bool hi = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    return (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
}

// Breakthrough C (wire_version=8): 7-subset retained future safe exit & leave-one-out
// reversibility D_J(d) for held faces + Seat[34] baseline min1[1..7] and active-threat min1.
inline void encode_v8_ext16_reversibility(
    const State& state,
    int actor,
    const float opp_danger[3][kTileTypes],
    u32 active_threat_mask,
    u16* out_v8_ext_bf16
) noexcept {
    using namespace v71_detail;

    float min1[8] = {0.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F};
    float min2[8] = {0.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F};
    int min1_face[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int gen_cnt[3] = {0, 0, 0};
    u64 held_mask = 0ULL;

    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = static_cast<int>(state.players.hand[actor][f]);
        if (hc <= 0) {
            continue;
        }
        held_mask |= 1ULL << static_cast<u32>(f);
        const float d0 = opp_danger[0][f];
        const float d1 = opp_danger[1][f];
        const float d2 = opp_danger[2][f];
        if (d0 == 0.0F) {
            gen_cnt[0] += hc;
        }
        if (d1 == 0.0F) {
            gen_cnt[1] += hc;
        }
        if (d2 == 0.0F) {
            gen_cnt[2] += hc;
        }
        const float d01 = (d0 > d1) ? d0 : d1;
        const float d02 = (d0 > d2) ? d0 : d2;
        const float d12 = (d1 > d2) ? d1 : d2;
        const float d012 = (d01 > d2) ? d01 : d2;
        const float r[8] = {0.0F, d0, d1, d01, d2, d02, d12, d012};
        for (int j = 1; j <= 7; ++j) {
            const float rj = r[j];
            if (rj < min1[j]) {
                min2[j] = (hc >= 2) ? rj : min1[j];
                min1[j] = rj;
                min1_face[j] = f;
            } else if (rj < min2[j]) {
                min2[j] = rj;
            }
        }
    }

    if (held_mask == 0ULL) {
        return;
    }
    for (int j = 1; j <= 7; ++j) {
        if (min1[j] > 1.0F) {
            min1[j] = 0.0F;
            min2[j] = 0.0F;
        } else if (min2[j] > 1.0F) {
            min2[j] = min1[j];
        }
    }

    for (int j = 1; j <= 7; ++j) {
        v8_put_ext_bf16(out_v8_ext_bf16, 34, 7 + j, clampf(min1[j], 0.0F, 1.0F));
    }
    const u32 j_act = active_threat_mask & 7U;
    v8_put_ext_bf16(
        out_v8_ext_bf16,
        34,
        15,
        (j_act != 0U) ? clampf(min1[j_act], 0.0F, 1.0F) : 0.0F
    );

    u64 rem = held_mask;
    while (rem != 0ULL) {
        const int d = std::countr_zero(rem);
        rem &= (rem - 1ULL);
        const int hc = static_cast<int>(state.players.hand[actor][d]);
        for (int j = 1; j <= 7; ++j) {
            const float ret_j = (d == min1_face[j] && hc == 1) ? min2[j] : min1[j];
            const float deg_j = clampf(ret_j - min1[j], 0.0F, 1.0F);
            v8_put_ext_bf16(out_v8_ext_bf16, d, 2 + j, deg_j);
        }
        for (int o = 0; o < 3; ++o) {
            const int ret_g = gen_cnt[o] - ((opp_danger[o][d] == 0.0F) ? 1 : 0);
            v8_put_ext_bf16(
                out_v8_ext_bf16,
                d,
                10 + o,
                clampf(fdiv_exact(static_cast<float>(ret_g), 14.0F), 0.0F, 1.0F)
            );
        }
    }
}

inline void encode_actor_tokens_v72_fast(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr,
    V72SharedForV73* v73_shared_opt = nullptr,
    u16* out_v8_ext_bf16 = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    ContextV71 ctx;
    prepare_context_v71(state, public_view, ctx);
    ShantenOutV71 sh;
    compute_shanten_v71_fast_cpu(tables, state, ctx, public_view, sh);
    if (shanten_out_opt != nullptr) {
        *shanten_out_opt = sh;
    }

    std::memset(out_bf16, 0, static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16));
    if (out_v8_ext_bf16 != nullptr) {
        std::memset(out_v8_ext_bf16, 0, static_cast<std::size_t>(kTpuTokExtFloatsV8) * sizeof(u16));
    }
    auto put = [&](int row, int col, float v) {
        out_bf16[row * kTpuTokenWidthV72 + col] = float_to_bfloat16_bits(v);
    };
    auto put_u16 = [&](int row, int col, u16 b) {
        out_bf16[row * kTpuTokenWidthV72 + col] = b;
    };

    const int actor = ctx.actor;
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const int target_face = tile_face(target);

    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[actor][f]);
        const bool own_red =
            !public_view && is_five_face(f) && ((ctx.own_red_mask >> static_cast<u32>(f / 9)) & 1U);
        const bool drawn_f = ctx.drawn_present && ctx.drawn_face == f;
        const int seen = static_cast<int>(ctx.tiles_seen[f]);
        const bool pub_red =
            is_five_face(f) && ((ctx.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U;
        float yakuhai = 0.0F;
        if (f >= 31) {
            yakuhai = 0.5F;
        } else if (f >= 27) {
            const int w = f - 27;
            if (w == round_wind) {
                yakuhai += 0.5F;
            }
            if (w == actor_sw) {
                yakuhai += 0.5F;
            }
        }
        const bool disc_legal = !public_view && ctx.active &&
            (state.legal_action_mask[f] != 0U ||
             (is_five_face(f) && state.legal_action_mask[red_tile(f)] != 0U) ||
             (drawn_f && state.legal_action_mask[kActionTsumogiri] != 0U));
        const bool held_disc = !public_view && ctx.is_discard_node && hc > 0;

        put(f, 0, static_cast<float>(hc));
        put(f, 1, own_red ? 1.0F : 0.0F);
        put(f, 2, drawn_f ? 1.0F : 0.0F);
        put(f, 3, (drawn_f && ctx.drawn_red) ? 1.0F : 0.0F);
        put(f, 4, static_cast<float>(seen) * 0.25F);
        put(f, 5, static_cast<float>(4 - seen) * 0.25F);
        put(f, 6, pub_red ? 1.0F : 0.0F);
        put(f, 7, fmin_f32(1.25F, static_cast<float>(ctx.dora_mult[f]) * 0.25F));
        put(f, 8, static_cast<float>(ctx.dora_ind_cnt[f]) * 0.25F);
        put(f, 9, yakuhai);
        put(f,
            10,
            (!ctx.is_discard_node && ctx.active && target >= 0 && target_face == f) ? 1.0F : 0.0F);
        put(f, 11, (held_disc && !disc_legal) ? 1.0F : 0.0F);
        put(f, 12, seen == 4 ? 1.0F : 0.0F);
        put(f, 13, seen == 3 ? 1.0F : 0.0F);
        put(f,
            14,
            ((ctx.own_disc_mask[actor] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        put(f, 15, disc_legal ? 1.0F : 0.0F);
        put(f,
            16,
            (!public_view && ((sh.is_own_wait_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        put(f,
            17,
            (!public_view && ((sh.is_effective_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        if (held_disc) {
            const int bm = 7 - static_cast<int>(sh.d_min[f]);
            const int bn = 7 - static_cast<int>(sh.d_norm[f]);
            put(f, 18, fdiv_exact(static_cast<float>(bm > 0 ? bm : 0), 7.0F));
            put(f, 19, fdiv_exact(static_cast<float>(bn > 0 ? bn : 0), 7.0F));
            if (actor_mc == 0) {
                const int bp = 7 - static_cast<int>(sh.d_pairs[f]);
                const int bo = 7 - static_cast<int>(sh.d_orph[f]);
                put(f, 20, fdiv_exact(static_cast<float>(bp > 0 ? bp : 0), 7.0F));
                put(f, 21, fdiv_exact(static_cast<float>(bo > 0 ? bo : 0), 7.0F));
            }
            put(f, 22, sh.d_min[f] == sh.min_d_sh ? 1.0F : 0.0F);
            put(f,
                23,
                ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, 24, fmin_f32(1.5F, static_cast<float>(sh.ukeire_live[f]) * (1.0F / 32.0F)));
            put(f, 25, fmin_f32(1.0F, static_cast<float>(sh.ukeire_kinds[f]) * (1.0F / 16.0F)));
            put(f,
                26,
                (sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
                 sh.ukeire_live[f] == sh.max_best_ukeire)
                    ? 1.0F
                    : 0.0F);
            put(f,
                27,
                ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F
                                                                                      : 0.0F);
            put(f, 62, fmin_f32(2.0F, static_cast<float>(sh.ukeire_dora[f]) * 0.125F));
            const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
            put(f,
                63,
                fmin_f32(
                    1.5F,
                    fdiv_exact(static_cast<float>(sh.ukeire_live[f]), static_cast<float>(du))
                ));
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            const int c0 = 28 + (rel - 1) * 6;
            const int dcnt = static_cast<int>(state.players.discard_counts[opp]);
            put(f,
                c0 + 0,
                ((ctx.genbutsu[opp] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, c0 + 1, suji_value(ctx.genbutsu[opp], f));
            if (ctx.last_disc_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 2,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[opp][f]), 0, 31)]
                );
            }
            if (ctx.last_ted_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 3,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_ted_slot[opp][f]), 0, 31)]
                );
            }
            put(f, c0 + 4, ctx.riichi_decl_face[opp] == f ? 1.0F : 0.0F);
            put(f, c0 + 5, ctx.last_tedashi_face[opp] == f ? 1.0F : 0.0F);
        }
        for (int rel = 0; rel < kPlayers; ++rel) {
            const int seat = (actor + rel) & 3;
            put(f, 46 + rel, static_cast<float>(ctx.meld_cnt_seat[seat][f]) * 0.25F);
            put(f,
                56 + rel,
                ((ctx.meld_src_abs_mask[f] >> static_cast<u32>(seat)) & 1U) != 0U ? 1.0F : 0.0F);
        }
        put(f, 50, (ctx.meld_kind_flags[f] & 1U) != 0U ? 1.0F : 0.0F);
        put(f, 51, (ctx.meld_kind_flags[f] & 2U) != 0U ? 1.0F : 0.0F);
        put(f, 52, (ctx.meld_kind_flags[f] & 4U) != 0U ? 1.0F : 0.0F);
        put(f, 53, (ctx.meld_kind_flags[f] & 8U) != 0U ? 1.0F : 0.0F);
        put(f, 54, ctx.meld_was_called[f] ? 1.0F : 0.0F);
        put(f, 55, ctx.meld_called_tsumo[f] ? 1.0F : 0.0F);
        if (ctx.meld_max_call_pos[f] > 0) {
            put_u16(
                f,
                60,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.meld_max_call_pos[f], 0, 255)]
            );
        }
        if (ctx.last_disc_slot[actor][f] != 0xFFU) {
            const int dcnt = static_cast<int>(state.players.discard_counts[actor]);
            put_u16(
                f,
                61,
                kRecencyTurnLut
                    [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[actor][f]), 0, 31)]
            );
        }
    }

    int order[kPlayers];
    rank_order(state.round, order);
    int rank_of[kPlayers] = {};
    for (int r = 0; r < kPlayers; ++r) {
        rank_of[order[r]] = r + 1;
    }

    const int actor_pts = state.round.score[actor] * 100;
    const bool any_call = state.legal_action_mask[kActionPon] != 0U ||
        state.legal_action_mask[kActionPonRed] != 0U ||
        state.legal_action_mask[kActionOpenKan] != 0U ||
        any_action_legal(state, kActionChiL, kActionChiRRed) ||
        any_action_legal(state, kTileTypesWithRed, kActionTsumogiri - 1);
    bool any_riichi_v71 = false;
    if (!public_view && ctx.active && state.legal_action_mask[kActionRiichi] != 0U) {
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            if (state.legal_action_mask[t37] != 0U &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL) {
                any_riichi_v71 = true;
                break;
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (!any_riichi_v71 && state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 &&
            ld < kTileTypesWithRed &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            any_riichi_v71 = true;
        }
    }
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int seat = (actor + rel) & 3;
        const int row = 34 + rel;
        const int s_pts = state.round.score[seat] * 100;
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        const int dden = dcnt > 0 ? dcnt : 1;
        put(row, rel, 1.0F);
        put(row, 4 + (static_cast<int>(state.round.seat_wind[seat]) & 3), 1.0F);
        put(row, 8 + (static_cast<int>(state.round.init_wind[seat]) & 3), 1.0F);
        put(row, 12, clampf(fdiv_exact(static_cast<float>(s_pts), 100000.0F), -0.5F, 1.5F));
        put(row, 13, clampf(static_cast<float>(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        put(row, 14, clampf(static_cast<float>(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        put(row, 15, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        put(row, 16, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        put(row, 17, clampf(static_cast<float>(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        put(row, 18, s_pts >= 30000 ? 1.0F : 0.0F);
        put(row, 19, s_pts < 1000 ? 1.0F : 0.0F);
        put(row, 20 + (rank_of[seat] - 1), 1.0F);
        put(row,
            24,
            (rel != 0 && state.round.init_wind[seat] < state.round.init_wind[actor]) ? 1.0F : 0.0F);
        put(row, 25, static_cast<int>(state.round.seat_wind[seat]) == round_wind ? 1.0F : 0.0F);
        put(row, 26, state.players.riichi[seat] ? 1.0F : 0.0F);
        put(row, 27, state.players.riichi_declared[seat] ? 1.0F : 0.0F);
        put(row, 28, state.players.double_riichi[seat] ? 1.0F : 0.0F);
        put(row, 29, state.players.ippatsu[seat] ? 1.0F : 0.0F);
        put(row, 30, ctx.riichi_tile_called[seat] ? 1.0F : 0.0F);
        put(row, 31, state.players.is_hand_concealed[seat] ? 1.0F : 0.0F);
        put(row, 32, static_cast<float>(state.players.meld_counts[seat]) * 0.25F);
        put(row,
            33,
            static_cast<float>(
                static_cast<int>(state.players.meld_counts[seat]) - ctx.ankan_cnt[seat]
            ) * 0.25F);
        put(row, 34, static_cast<float>(state.players.n_kan[seat]) * 0.25F);
        put(row, 35, fmin_f32(2.0F, static_cast<float>(ctx.doras_owned[seat]) * 0.125F));
        put(row, 36, fdiv_exact(static_cast<float>(ctx.aka_owned[seat]), 3.0F));
        put(row, 37, fdiv_exact(static_cast<float>(dcnt), 24.0F));
        put(row,
            38,
            fdiv_exact(static_cast<float>(ctx.tedashi_cnt[seat]), static_cast<float>(dden)));
        if (state.players.riichi[seat] && ctx.riichi_disc_slot[seat] >= 0) {
            put(row,
                39,
                fdiv_exact(
                    static_cast<float>(clamp_int(dcnt - 1 - ctx.riichi_disc_slot[seat], 0, 18)),
                    18.0F
                ));
        }
        put(row, 40, static_cast<int>(state.round.last_player) == seat ? 1.0F : 0.0F);
        put(row, 41, ctx.last_disc_tedashi[seat] ? 1.0F : 0.0F);
        put(row, 42, ctx.last_disc_dora[seat] ? 1.0F : 0.0F);
        if (ctx.last_public[seat] > 0) {
            put_u16(
                row,
                43,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_public[seat], 0, 255)]
            );
        }
        if (ctx.last_call[seat] > 0) {
            put_u16(
                row,
                44,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_call[seat], 0, 255)]
            );
        }
        for (int g = 0; g < 4; ++g) {
            put(
                row,
                45 + g,
                fdiv_exact(static_cast<float>(ctx.suit_disc_cnt[seat][g]), static_cast<float>(dden))
            );
        }
        put(row, 49, ctx.melds_all_tanyao[seat] ? 1.0F : 0.0F);
        put(row, 50, ctx.melds_has_yakuhai[seat] ? 1.0F : 0.0F);
        put(row, 51, ctx.melds_single_suit[seat] ? 1.0F : 0.0F);
        if (rel != 0 && !public_view) {
            int gh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                gh += (((ctx.genbutsu[seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL)
                    ? static_cast<int>(state.players.hand[actor][f])
                    : 0;
            }
            put(row, 52, fdiv_exact(static_cast<float>(gh), 14.0F));
        }
        if (rel == 0 && !public_view) {
            put(row, 53, state.players.furiten_by_discard[actor] ? 1.0F : 0.0F);
            put(row,
                54,
                (state.players.furiten_by_pass[actor] && !state.players.riichi[actor]) ? 1.0F
                                                                                       : 0.0F);
            put(row,
                55,
                (state.players.furiten_by_pass[actor] && state.players.riichi[actor]) ? 1.0F
                                                                                      : 0.0F);
            put(row,
                56,
                (ctx.active &&
                 (state.legal_action_mask[kActionTsumo] != 0U ||
                  state.legal_action_mask[kActionRon] != 0U))
                    ? 1.0F
                    : 0.0F);
            put(row, 57, any_riichi_v71 ? 1.0F : 0.0F);
            put(row,
                58,
                (ctx.active && state.legal_action_mask[kActionKyuushu] != 0U) ? 1.0F : 0.0F);
            put(row, 59, (ctx.active && any_call) ? 1.0F : 0.0F);
        }
        put(row, 60, ctx.nagashi_intact[seat] ? 1.0F : 0.0F);
    }

    const int mrow = 38;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int live_wall =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    int tot_kan = 0, p_kan = 0, tot_meld = 0, n_riichi = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(state.players.n_kan[p]);
        p_kan += state.players.n_kan[p] > 0 ? 1 : 0;
        tot_meld += static_cast<int>(state.players.meld_counts[p]);
        n_riichi += state.players.riichi[p] ? 1 : 0;
    }
    int doras_seen = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        doras_seen += static_cast<int>(ctx.tiles_seen[f]) * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        doras_seen += (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(r)) & 1U) ? 1 : 0;
    }
    const int s1_pts = state.round.score[order[0]] * 100;
    const int s4_pts = state.round.score[order[3]] * 100;
    const int ar = rank_of[actor] - 1;
    const int s_abv = ar > 0 ? state.round.score[order[ar - 1]] * 100 : actor_pts;
    const int s_blw = ar < 3 ? state.round.score[order[ar + 1]] * 100 : actor_pts;
    const int tbonus = static_cast<int>(state.round.kyotaku) * 1000 + state.round.honba * 300;
    const bool is_dlr = actor == static_cast<int>(state.round.dealer);

    put(mrow, round_wind < 2 ? round_wind : 2, 1.0F);
    put(mrow, 3 + (round_idx & 3), 1.0F);
    put(mrow,
        7,
        clampf(
            fdiv_exact(static_cast<float>(round_idx), static_cast<float>(rlim > 0 ? rlim : 1)),
            0.0F,
            1.5F
        ));
    put(mrow, 8, rlim >= 7 ? 1.0F : 0.0F);
    put(mrow, 9, round_idx == rlim ? 1.0F : 0.0F);
    put(mrow, 10, round_idx > rlim ? 1.0F : 0.0F);
    put(mrow, 11, round_idx >= rlim + 4 ? 1.0F : 0.0F);
    put(mrow, 12, clampf(static_cast<float>(state.round.honba) * 0.125F, 0.0F, 2.0F));
    put(mrow, 13, clampf(static_cast<float>(state.round.kyotaku) * 0.25F, 0.0F, 2.5F));
    put(mrow, 14, clampf(static_cast<float>(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
    put(mrow, 15, fdiv_exact(static_cast<float>(live_wall), 70.0F));
    put(mrow, 16, live_wall < 4 ? 1.0F : 0.0F);
    put(mrow, 17, (live_wall == 0 && !state.round.can_after_kan) ? 1.0F : 0.0F);
    put(mrow, 18, state.round.can_after_kan ? 1.0F : 0.0F);
    put(mrow,
        19,
        (tot_meld == 0 && state.players.discard_counts[actor] == 0 && live_wall >= 66) ? 1.0F
                                                                                       : 0.0F);
    put(mrow, 20, static_cast<float>(tot_kan) * 0.25F);
    put(mrow, 21, (tot_kan == 4 && p_kan >= 2) ? 1.0F : 0.0F);
    if (ctx.active) {
        const int ph =
            (ctx.is_discard_node || (!public_view && state.legal_action_mask[kActionTsumo] != 0U))
            ? 22
            : (state.round.kan_declared ? 24 : 23);
        put(mrow, ph, 1.0F);
    }
    put(mrow, 25, static_cast<float>(n_riichi) * 0.25F);
    put(mrow, 26, fdiv_exact(static_cast<float>(ctx.dora_count), 5.0F));
    put(mrow,
        27,
        clampf(
            fdiv_exact(static_cast<float>(ctx.dora_count * 4 + 3 - doras_seen), 23.0F),
            0.0F,
            1.0F
        ));
    put(mrow, 28, clampf(static_cast<float>(actor_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
    put(mrow, 29, clampf(static_cast<float>(actor_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
    put(mrow, 30, clampf(static_cast<float>(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
    put(mrow, 31, s1_pts >= 30000 ? 1.0F : 0.0F);
    put(mrow, 32, clampf(static_cast<float>(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
    put(mrow, 33, clampf(static_cast<float>(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
    put(mrow, 34, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 35, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 36, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 37, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 38, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 39, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 40, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 41, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 42, (ar > 0 && (s_abv - actor_pts) <= 1000 + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        43,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 12000 : 8000) + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        44,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 18000 : 12000) + tbonus) ? 1.0F : 0.0F);
    put(mrow, 45, (ar < 3 && (actor_pts - s4_pts) <= 8000) ? 1.0F : 0.0F);
    if (!public_view) {
        put(mrow, 46 + clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1, 1.0F);
        put(mrow, 54, fmin_f32(1.5F, static_cast<float>(sh.max_best_ukeire) * (1.0F / 32.0F)));
        put(mrow,
            55,
            fmin_f32(1.5F, static_cast<float>(sh.best_tenpai_wait_live) * (1.0F / 16.0F)));
        put(mrow, 56, (ctx.is_discard_node && sh.riichi_tenpai_mask != 0ULL) ? 1.0F : 0.0F);
        put(mrow, 57, (ctx.is_discard_node && sh.has_clean_tenpai != 0U) ? 1.0F : 0.0F);
    }
    put(mrow,
        58,
        (!ctx.is_discard_node && ctx.active && target >= 0 && is_red_tile_id(target)) ? 1.0F
                                                                                      : 0.0F);
    put(mrow, 59, rules.enable_kiriage_mangan ? 1.0F : 0.0F);
    put(mrow, 60, rules.enable_west_round ? 1.0F : 0.0F);
    put(mrow, 61, rules.enable_tobi ? 1.0F : 0.0F);
    put(mrow, 62, rules.enable_agariyame ? 1.0F : 0.0F);
    put(mrow, 63, public_view ? 1.0F : 0.0F);

    int opp_disc_cnt[3][kTileTypes] = {};
    int opp_first_slot[3][kTileTypes];
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    float uncalled_recency[3][kTileTypes] = {};

    for (int r = 0; r < 3; ++r) {
        for (int f = 0; f < kTileTypes; ++f) {
            opp_first_slot[r][f] = -1;
        }
    }

    const int dealer = static_cast<int>(state.round.dealer);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3])
    };
    u32 passed_done = 0U;
    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    u64 seen_discs = 0ULL;
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    u8 seen_call[kPlayers] = {0U, 0U, 0U, 0U};
    u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    u8 has_pf_ted[kPlayers] = {0U, 0U, 0U, 0U};
    u64 pf_ted_mask[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    bool found_hist_riichi = false;

    const bool claim_disc_win =
        (state.round.target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
         state.round.last_player < kPlayers);
    const int claim_last_p = claim_disc_win ? static_cast<int>(state.round.last_player) : -1;
    const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;

    for (int stp = rstep - 1; stp >= 0; --stp) {
        const int a = static_cast<int>(state.round.action_history[0][stp]);
        if (a < 0 || a >= kPlayers) {
            continue;
        }
        const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(state.round.action_history[2][stp]);
        const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
        const bool is_call =
            (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
        if (is_disc) {
            int tile = -1;
            bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
            if (r_idx[a] > 0) {
                --r_idx[a];
                if (r_idx[a] < kMaxRiverTiles) {
                    const u16 rv = state.players.river[a][r_idx[a]];
                    tile = river_tile(rv);
                    if (tile >= 0) {
                        is_tsumo = river_is_tsumogiri(rv);
                    }
                }
            }
            if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                tile = act;
            }
            const bool is_live_claim_disc =
                claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const int face = to_tile_type(tile);
                const u64 fbit = 1ULL << static_cast<u32>(face);
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        if (is_live_claim_disc) {
                            const int op = (actor + 1 + o) & 3;
                            const int dist_op = (op - claim_last_p) & 3;
                            if (dist_op > 0 && dist_op < claim_dist_actor) {
                                passed_mask[o] |= fbit;
                            }
                        } else {
                            passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!is_live_claim_disc) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        has_pf_ted[a] = 1U;
                        pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (riichi_step[a] < 0) {
                riichi_step[a] = stp;
                post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
            for (int q = 0; q < kPlayers; ++q) {
                first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 999;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) % kPlayers;
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                if (river_is_riichi(state.players.river[p][s])) {
                    if (s < best_rt) {
                        best_rt = s;
                        best_off = off;
                    }
                    break;
                }
            }
        }
        if (best_rt < 999) {
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (dealer + off) % kPlayers;
                first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }

    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int seat_red5_disc_cnt[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 early_soto_mask = 0ULL;

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) & 3;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++open_mc[p];
            }
        }
        const bool opp_soto_threat = (rel >= 1) && (state.players.riichi[p] || open_mc[p] >= 2);
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            const bool called = river_is_called_away(rv);
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++seat_red5_disc_cnt[p];
            }
            if (s >= first_pr_slot[p] && !tsumo) {
                ++seat_post_riichi_push[p];
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ++opp_disc_cnt[o][f];
                if (opp_first_slot[o][f] < 0) {
                    opp_first_slot[o][f] = s;
                }
                if (s >= first_pr_slot[p]) {
                    if (tsumo) {
                        ++opp_post_riichi_tsumo[o][f];
                    } else {
                        ++opp_post_riichi_ted[o][f];
                    }
                }
                if (red) {
                    opp_disc_red5[o][f] = 1U;
                }
                if (rii) {
                    opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    opp_post_call_disc[o][f] = 1U;
                }
                if (opp_soto_threat && s < 6 && f < 27) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
            }
            if (!called) {
                const float rec = clampf(1.0F - static_cast<float>(dc - 1 - s) / 18.0F, 0.0F, 1.0F);
                const int shimo = (p + 1) & 3;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) & 3;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++uncalled_pon_cnt[orel - 1][f];
                    if (rec > uncalled_recency[orel - 1][f]) {
                        uncalled_recency[orel - 1][f] = rec;
                    }
                    if (op == shimo && f < 27) {
                        ++uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        seat_post_call_streak[p] = (mc > 0) ? seat_tsumo_streak[p] : 0;
    }

    for (int f = 0; f < kTileTypes; ++f) {
        for (int o = 0; o < 3; ++o) {
            put(f, 64 + o, static_cast<float>(opp_disc_cnt[o][f]) * 0.25F);
            const int fs = opp_first_slot[o][f];
            put(f,
                67 + o,
                fs >= 0 ? clampf(1.0F - static_cast<float>(fs) / 18.0F, 0.0F, 1.0F) : 0.0F);
            put(f,
                70 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_ted[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f,
                71 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_tsumo[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f, 76 + o, opp_disc_red5[o][f] != 0U ? 1.0F : 0.0F);
            const float exp_cnt = clampf(
                static_cast<float>(uncalled_pon_cnt[o][f] + uncalled_chi_cnt[o][f]) * 0.25F,
                0.0F,
                1.0F
            );
            put(f, 79 + 2 * o, exp_cnt);
            put(f, 80 + 2 * o, uncalled_recency[o][f]);
            const int rf = opp_riichi_decl_face[o];
            float is_outer = 0.0F, is_matagi = 0.0F;
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    is_outer = 1.0F;
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    is_matagi = 1.0F;
                }
            }
            put(f, 85 + 2 * o, is_outer);
            put(f, 86 + 2 * o, is_matagi);
            put(f, 91 + o, opp_post_call_disc[o][f] != 0U ? 1.0F : 0.0F);
        }
        put(f,
            94,
            (opp_post_call_disc[0][f] | opp_post_call_disc[1][f] | opp_post_call_disc[2][f])
                ? 1.0F
                : 0.0F);
        put(f, 95, v72_detail::is_green_face(f) ? 1.0F : 0.0F);
    }

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const float ts_norm = clampf(static_cast<float>(seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F);
        const float pc_norm =
            clampf(static_cast<float>(seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F);
        put(row, 61, ts_norm);
        put(row, 62, pc_norm);
        put(row, 63, clampf(static_cast<float>(seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        put(row, 64, clampf(static_cast<float>(seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        const int mc = static_cast<int>(state.players.meld_counts[p]);
        int yakuhai_melds = 0;
        bool tanyao_possible = true;
        int suit_mask = 0;
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mc || meld_is_empty(state.players.melds[p][m])) {
                continue;
            }
            const u16 mw = state.players.melds[p][m];
            const int tf = meld_target_type(mw);
            const float kind_v = meld_is_chi(mw)
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool has_red = meld_contains_red(mw);
            const int src = meld_src(mw);
            const bool out_m = meld_has_outside(mw);
            put(row, c0 + 0, kind_v);
            put(row, c0 + 1, static_cast<float>(suit) / 3.0F);
            put(row, c0 + 2, static_cast<float>(rank) / 8.0F);
            put(row, c0 + 3, has_red ? 1.0F : 0.0F);
            put(row, c0 + 4, static_cast<float>(src) / 3.0F);
            put(row, c0 + 5, out_m ? 1.0F : 0.0F);
            if (out_m) {
                tanyao_possible = false;
            }
            if (suit < 3) {
                suit_mask |= (1 << suit);
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yakuhai_melds;
            }
        }
        put(row, 89, clampf(static_cast<float>(yakuhai_melds) * 0.25F, 0.0F, 1.0F));
        put(row, 90, (mc > 0 && tanyao_possible) ? 1.0F : 0.0F);
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        put(row, 91, (mc > 0 && n_suits == 1) ? 1.0F : 0.0F);
        put(row,
            92,
            (mc > 0 && n_suits == 1 && yakuhai_melds == 0 && !tanyao_possible) ? 1.0F : 0.0F);
        put(row, 93, clampf(static_cast<float>(mc) * 0.25F, 0.0F, 1.0F));
        put(row, 94, state.players.riichi[p] ? 1.0F : 0.0F);
        put(row, 95, state.players.is_hand_concealed[p] ? 1.0F : 0.0F);
    }

    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        put(38, 64 + i, rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        put(38, 76 + i, rv5[i]);
    }
    const int lid = clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1);
    for (int i = 0; i < kLambdaChoicesV72; ++i) {
        put(38, 81 + i, (i == lid) ? 1.0F : 0.0F);
    }
    put(38, 86, clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    put(38, 87, meta.rule_meta.era_year_norm);
    put(38, 88, meta.rule_meta.lobby_skill_tier);
    const int wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    put(38, 89, static_cast<float>(wall_rem) / 70.0F);
    put(38, 90, clampf(static_cast<float>(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    // Bit-exact mirror of mahcu::encode_actor_tokens_v72 cols 96..111.
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);

    int seen[kTileTypes] = {};
    bool hero_is_tenpai_now = false;
    const u16 bf_sh0 = float_to_bfloat16_bits(1.0F);
    const u16 bf_sh1 = float_to_bfloat16_bits(fdiv_exact(6.0F, 7.0F));
    for (int f = 0; f < kTileTypes; ++f) {
        const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
        seen[f] = static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F);
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            hero_is_tenpai_now = true;
        }
    }

    u64 dora_mask = 0ULL;
    i8 omote_dora_n[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_mask |= 1ULL << static_cast<u32>(df);
            ++omote_dora_n[df];
        }
    }
    bool dora_match_v73 = true;
    if (v73_shared_opt != nullptr) {
        for (int d = n_dora; d < kMaxDoraIndicators; ++d) {
            if (state.round.dora_indicators[d] >= 0) {
                dora_match_v73 = false;
                break;
            }
        }
    }

    const auto& own_disc_mask = ctx.own_disc_mask;
    const auto& riichi_disc_slot = ctx.riichi_disc_slot;
    const auto& suit_disc_cnt = ctx.suit_disc_cnt;

    for (int p = 0; p < kPlayers; ++p) {
        if (open_mc[p] == 0) {
            pc_tsumo_streak[p] = 0;
            has_pf_ted[p] = 0U;
            pf_ted_mask[p] = 0ULL;
        }
    }

    u64 genbutsu_full[3] = {};
    u32 active_threat_mask = 0U;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        genbutsu_full[o] = own_disc_mask[op] |
            (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
        if (state.players.riichi[op] || open_mc[op] >= 2) {
            active_threat_mask |= 1U << static_cast<u32>(o);
        }
    }

    float tile_danger34[kTileTypes] = {};
    float opp_danger[3][kTileTypes] = {};
    const bool want_v8_opp_danger =
        (out_v8_ext_bf16 != nullptr) && !public_view && ctx.active && ctx.is_discard_node;

    for (int f = 0; f < kTileTypes; ++f) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        for (int o = 0; o < 3; ++o) {
            put(f, 96 + o, (passed_mask[o] & fbit) != 0ULL ? 1.0F : 0.0F);
        }

        float adj_kabe = 0.0F;
        float no_chance = 0.0F;
        float one_chance = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            int n_sh = 0;
            int sum_sc = 0;
            if (r >= 2) {
                ++n_sh;
                const int s1 = seen[f - 2];
                const int s2 = seen[f - 1];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            if (r <= 6) {
                ++n_sh;
                const int s1 = seen[f + 1];
                const int s2 = seen[f + 2];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            adj_kabe = fdiv_exact(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    const int s_lo = seen[f - 2];
                    const int s_hi = seen[f - 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r >= 1 && r <= 7) {
                    const int s_lo = seen[f - 1];
                    const int s_hi = seen[f + 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r <= 6) {
                    const int s_lo = seen[f + 1];
                    const int s_hi = seen[f + 2];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                one_chance = (k_min == 3) ? 1.0F : 0.0F;
            }
        } else {
            adj_kabe = (seen[f] >= 3) ? 1.0F : ((seen[f] == 2) ? 0.5F : 0.0F);
        }
        put(f, 99, adj_kabe);
        put(f, 100, no_chance);
        put(f, 101, one_chance);
        put(f, 102, (early_soto_mask & fbit) != 0ULL ? 1.0F : 0.0F);

        float pf_danger = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            u64 adj_m = 0ULL;
            if (r >= 2) {
                adj_m |= 1ULL << static_cast<u32>(f - 2);
            }
            if (r >= 1) {
                adj_m |= 1ULL << static_cast<u32>(f - 1);
            }
            if (r <= 7) {
                adj_m |= 1ULL << static_cast<u32>(f + 1);
            }
            if (r <= 6) {
                adj_m |= 1ULL << static_cast<u32>(f + 2);
            }
            int pf_cnt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (open_mc[op] > 0 && (pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
            pf_danger = fdiv_exact(static_cast<float>(pf_cnt), 3.0F);
        }
        put(f, 103, pf_danger);

        const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
        float v104 = 0.0F;
        if (r71[16] != 0U && seen[f] < 4) {
            v104 = 1.0F;
        } else if (r71[24] != 0U) {
            if (r71[18] == bf_sh0) {
                v104 = 1.0F;
            } else if (r71[18] == bf_sh1) {
                v104 = 0.5F;
            }
        }
        put(f, 104, v104);
        out_bf16[f * kTpuTokenWidthV72 + 105] = r71[22];
        put(f, 106, clampf(v72_detail::bf16_bits_to_float(r71[24]), 0.0F, 1.0F));

        float dora_prox = 0.0F;
        if ((dora_mask & fbit) != 0ULL) {
            dora_prox = 1.0F;
        } else if (f < 27) {
            const int r = f % 9;
            const bool lo = (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
            const bool hi = (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
            if (lo || hi) {
                dora_prox = 0.5F;
            }
        }
        put(f, 107, dora_prox);

        float max_suji_d = 0.0F;
        const bool stash_v8_opp = want_v8_opp_danger && (state.players.hand[actor][f] > 0);
        for (int o = 0; o < 3; ++o) {
            const bool opp_active = ((active_threat_mask >> static_cast<u32>(o)) & 1U) != 0U;
            if (!opp_active && !stash_v8_opp) {
                continue;
            }
            const float d = v8_opp_tile_suji_danger(f, genbutsu_full[o], seen[f]);
            if (stash_v8_opp) {
                opp_danger[o][f] = d;
            }
            if (opp_active && d > max_suji_d) {
                max_suji_d = d;
            }
        }
        tile_danger34[f] = max_suji_d;
        put(f, 108, max_suji_d);
    }

    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    const int hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm =
        clampf(fdiv_exact(static_cast<float>(hero_draws_left), 18.0F), 0.0F, 1.0F);

    v72_detail::ScoreLadderGrades sl_opp_cache[3] = {};
    int hero_rank_v73 = 0;
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        int dw_yakuhai_han = 0;
        int suit_mask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            if (tf < 27) {
                suit_mask |= (1 << (tf / 9));
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yakuhai_han;
            } else if (tf >= 27 && tf < 31) {
                if ((tf - 27) == round_wind) {
                    ++dw_yakuhai_han;
                }
                if ((tf - 27) == p_sw) {
                    ++dw_yakuhai_han;
                }
            }
        }
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        const int omc = open_mc[p];
        const int dcp = static_cast<int>(state.players.discard_counts[p]);
        const int suited_discs = suit_disc_cnt[p][0] + suit_disc_cnt[p][1] + suit_disc_cnt[p][2];
        float other_suit_ratio = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            int keep_cnt = 0;
            if (n_suits == 1) {
                const int ts = ((suit_mask & 1) != 0) ? 0 : (((suit_mask & 2) != 0) ? 1 : 2);
                keep_cnt = suit_disc_cnt[p][ts];
            } else {
                keep_cnt = suit_disc_cnt[p][0];
                if (suit_disc_cnt[p][1] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][1];
                }
                if (suit_disc_cnt[p][2] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][2];
                }
            }
            other_suit_ratio =
                fdiv_exact(static_cast<float>(suited_discs - keep_cnt), static_cast<float>(dcp));
        }
        const float chinitsu_sig =
            ((omc >= 2 && n_suits == 1 && !has_honor_meld) ||
             (omc >= 1 && n_suits == 1 && !has_honor_meld && other_suit_ratio >= 0.70F))
            ? 1.0F
            : 0.0F;
        const float honitsu_sig =
            ((omc >= 2 && n_suits == 1 && has_honor_meld) ||
             (omc >= 1 && has_honor_meld && n_suits <= 1 && other_suit_ratio >= 0.65F))
            ? 1.0F
            : 0.0F;
        const float toitoi_sig =
            (omc >= 1 && n_chi == 0 && (omc >= 2 || n_pon_kan >= 1)) ? 1.0F : 0.0F;
        const float pc_tsumo_norm = omc > 0
            ? clampf(fdiv_exact(static_cast<float>(pc_tsumo_streak[p]), 12.0F), 0.0F, 1.0F)
            : 0.0F;
        const float dw_yak_norm = clampf(static_cast<float>(dw_yakuhai_han) * 0.25F, 0.0F, 1.0F);

        if (rel == 0) {
            const int hrk = rank_of[actor] - 1;
            hero_rank_v73 = hrk;
            const float gap_ahead = (hrk > 0)
                ? clampf(
                      fdiv_exact(
                          static_cast<float>(
                              state.round.score[order[hrk - 1]] - state.round.score[actor]
                          ),
                          300.0F
                      ),
                      0.0F,
                      1.0F
                  )
                : 0.0F;
            const float gap_behind = (hrk < 3)
                ? clampf(
                      fdiv_exact(
                          static_cast<float>(
                              state.round.score[actor] - state.round.score[order[hrk + 1]]
                          ),
                          300.0F
                      ),
                      0.0F,
                      1.0F
                  )
                : 0.0F;
            const float hero_live_w = clampf(
                v72_detail::bf16_bits_to_float(out_bf16[38 * kTpuTokenWidthV72 + 55]),
                0.0F,
                1.0F
            );
            const bool hero_fur = (out_bf16[34 * kTpuTokenWidthV72 + 53] != 0U) ||
                (out_bf16[34 * kTpuTokenWidthV72 + 54] != 0U) ||
                (out_bf16[34 * kTpuTokenWidthV72 + 55] != 0U);
            put(row, 96, hero_draws_norm);
            put(row, 97, fdiv_exact(static_cast<float>(hrk), 3.0F));
            put(row, 98, gap_ahead);
            put(row, 99, gap_behind);
            put(row, 100, hero_live_w);
            put(row, 101, pc_tsumo_norm);
            put(row, 102, dw_yak_norm);
            put(row, 103, chinitsu_sig);
            put(row, 104, honitsu_sig);
            put(row, 105, toitoi_sig);
            put(row, 106, hero_is_tenpai_now ? 1.0F : 0.0F);
            put(row, 107, hero_fur ? 1.0F : 0.0F);
        } else {
            const int o = rel - 1;
            const auto sl = v72_detail::compute_score_ladder(
                state.round.score,
                state.round.init_wind,
                dealer,
                static_cast<int>(state.round.kyotaku),
                static_cast<int>(state.round.honba),
                actor,
                p
            );
            sl_opp_cache[o] = sl;
            put(row, 96, fdiv_exact(static_cast<float>(sl.by_direct_ron), 13.0F));
            put(row, 97, fdiv_exact(static_cast<float>(sl.by_other_ron), 13.0F));
            put(row, 98, fdiv_exact(static_cast<float>(sl.by_tsumo), 13.0F));
            put(row, 99, fdiv_exact(static_cast<float>(sl.passed_by_ron), 13.0F));
            put(row, 100, fdiv_exact(static_cast<float>(sl.passed_by_tsumo), 13.0F));

            const int rslot = riichi_disc_slot[p];
            const bool r_ok = state.players.riichi[p] && rslot >= 0;
            put(row,
                101,
                r_ok ? clampf(fdiv_exact(static_cast<float>(rslot + 1), 18.0F), 0.0F, 1.0F) : 0.0F);
            put(row,
                102,
                r_ok ? (river_is_tsumogiri(state.players.river[p][rslot]) ? -1.0F : 1.0F) : 0.0F);
            put(row,
                103,
                (state.players.riichi[p] && riichi_step[p] >= 0)
                    ? clampf(
                          fdiv_exact(static_cast<float>(rstep - riichi_step[p]), 72.0F),
                          0.0F,
                          1.0F
                      )
                    : 0.0F);
            const int gcnt = v72_detail::popcnt64_v72(genbutsu_full[o] & 0x3FFFFFFFFULL);
            put(row, 104, fdiv_exact(static_cast<float>(gcnt), 34.0F));
            put(row, 105, pc_tsumo_norm);
            put(row, 106, dw_yak_norm);
            put(row, 107, chinitsu_sig);
            put(row, 108, honitsu_sig);
            put(row, 109, toitoi_sig);
            put(row,
                110,
                n_chi > 0
                    ? fdiv_exact(static_cast<float>(chi_pos_sum), 3.0F * static_cast<float>(n_chi))
                    : 0.0F);
            put(row, 111, (omc > 0 && has_pf_ted[p] != 0U) ? 1.0F : 0.0F);
        }
    }

    i32 sc_sorted[4] = {};
    const int dealer_rank = rank_of[dealer] - 1;
    int n_open_callers = 0;
    int total_kans = 0;
    for (int p = 0; p < kPlayers; ++p) {
        sc_sorted[p] = state.round.score[order[p]];
        if (open_mc[p] > 0) {
            ++n_open_callers;
        }
        total_kans += static_cast<int>(state.players.n_kan[p]);
    }
    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt_slot = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        if (open_mc[op] > max_opp_omc) {
            max_opp_omc = open_mc[op];
        }
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < min_opp_rt_slot) {
                min_opp_rt_slot = riichi_disc_slot[op];
            }
        }
    }
    put(38, 96, hero_draws_norm);
    put(38, 97, (rules.enable_west_round && round_idx >= 7 && sc_sorted[0] < 300) ? 1.0F : 0.0F);
    put(38, 98, (rules.enable_agariyame && round_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
    put(38, 99, static_cast<float>(n_open_callers) * 0.25F);
    put(38, 100, clampf(static_cast<float>(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    put(38, 101, fdiv_exact(static_cast<float>(opp_rii_cnt), 3.0F));
    put(38, 102, opp_rii_cnt > 0 ? 1.0F : 0.0F);
    put(38,
        103,
        min_opp_rt_slot < 999
            ? clampf(fdiv_exact(static_cast<float>(min_opp_rt_slot + 1), 18.0F), 0.0F, 1.0F)
            : 0.0F);
    put(38, 104, (state.round.kan_declared || state.round.can_after_kan) ? 1.0F : 0.0F);
    put(38, 105, clampf(static_cast<float>(total_kans) * 0.25F, 0.0F, 1.0F));
    put(38,
        106,
        clampf(fdiv_exact(static_cast<float>(sc_sorted[0] - sc_sorted[3]), 300.0F), 0.0F, 2.0F));
    put(38, 107, round_idx >= 7 ? 1.0F : 0.0F);
    put(38, 108, round_idx >= 4 ? 1.0F : 0.0F);
    put(38, 109, (round_idx >= 7 && (sc_sorted[2] - sc_sorted[3]) <= 80) ? 1.0F : 0.0F);
    put(38, 110, (round_idx >= 7 && (sc_sorted[0] - sc_sorted[1]) <= 80) ? 1.0F : 0.0F);

    if (v73_shared_opt != nullptr) {
        v73_shared_opt->valid = true;
        v73_shared_opt->public_view = public_view;
        v73_shared_opt->seen_exact = dora_match_v73;
        v73_shared_opt->has_ryukyoku = false;
        v73_shared_opt->has_offered_win = false;
        v73_shared_opt->actor = actor;
        v73_shared_opt->pub_red_mask =
            rules.use_red_fives ? static_cast<u32>(ctx.pub_red_mask) : 0U;
        v73_shared_opt->dora_mask = dora_mask;
        std::memcpy(v73_shared_opt->seen, seen, sizeof(seen));
        std::memcpy(v73_shared_opt->omote_dora, omote_dora_n, sizeof(omote_dora_n));
        std::memcpy(v73_shared_opt->passed_mask, passed_mask, sizeof(passed_mask));
        std::memcpy(v73_shared_opt->post_riichi_disc, post_riichi_disc, sizeof(post_riichi_disc));
        std::memcpy(v73_shared_opt->pc_tsumo_streak, pc_tsumo_streak, sizeof(pc_tsumo_streak));
        std::memcpy(v73_shared_opt->first_pr_slot, first_pr_slot, sizeof(first_pr_slot));
        std::memcpy(
            v73_shared_opt->own_disc_mask,
            own_disc_mask,
            sizeof(v73_shared_opt->own_disc_mask)
        );
        std::memcpy(
            v73_shared_opt->riichi_disc_slot,
            riichi_disc_slot,
            sizeof(v73_shared_opt->riichi_disc_slot)
        );
        std::memcpy(
            v73_shared_opt->suit_disc_cnt,
            suit_disc_cnt,
            sizeof(v73_shared_opt->suit_disc_cnt)
        );
        std::memcpy(
            v73_shared_opt->seat_post_riichi_push,
            seat_post_riichi_push,
            sizeof(seat_post_riichi_push)
        );
        std::memcpy(v73_shared_opt->open_mc, open_mc, sizeof(open_mc));
        std::memcpy(v73_shared_opt->genbutsu_full, genbutsu_full, sizeof(genbutsu_full));
        std::memcpy(v73_shared_opt->sl_opp, sl_opp_cache, sizeof(sl_opp_cache));
        std::memcpy(v73_shared_opt->order, order, sizeof(order));
        v73_shared_opt->hero_rank = hero_rank_v73;
        v73_shared_opt->tenpai_ev_mask = 0ULL;
    }

    // Stage 2B / 2B+ (wire_version=6, cols 112..127): leak-free offered-win, Dama-vs-Riichi
    // placement utility, Ryukyoku tenpai-vs-noten swing, and 13-tile post-call lookahead.
    // Bit-exact mirror of mahcu::encode_actor_tokens_v72; strictly zeroed on public_view or terminal.
    if (!public_view && ctx.active) {
        if (want_v8_opp_danger) {
            encode_v8_ext16_reversibility(
                state,
                actor,
                opp_danger,
                active_threat_mask,
                out_v8_ext_bf16
            );
        }
        const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
        const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );

        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }

        // Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114).
        {
            RyukyokuV72In ry_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ry_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ry_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ry_in.actor = actor;
            ry_in.dealer = dealer;
            ry_in.round_num = round_idx;
            ry_in.cert_rules = cert_rules;
            const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
            if (v73_shared_opt != nullptr) {
                v73_shared_opt->ryukyoku = ry;
                v73_shared_opt->has_ryukyoku = true;
            }
            put(38, 118, ry.match38_118_tenpai_1v3_gain);
            put(38, 119, ry.match38_119_tenpai_2v2_gain);
            put(38, 120, ry.match38_120_tenpai_3v1_gain);
            put(38, 121, ry.match38_121_noten_1v3_loss);
            put(38, 122, ry.match38_122_noten_2v2_loss);
            put(38, 123, ry.match38_123_noten_3v1_loss);
            put(38, 124, ry.match38_124_noten_ends_4th);
            put(38, 125, ry.match38_125_noten_locks_1st_ends);
            put(35, 112, ry.opp0_noten_drops_below_hero);
            put(35, 113, ry.opp0_tenpai_passes_hero);
            put(35, 114, ry.opp0_is_dealer_renchan_risk);
            put(36, 112, ry.opp1_noten_drops_below_hero);
            put(36, 113, ry.opp1_tenpai_passes_hero);
            put(36, 114, ry.opp1_is_dealer_renchan_risk);
            put(37, 112, ry.opp2_noten_drops_below_hero);
            put(37, 113, ry.opp2_tenpai_passes_hero);
            put(37, 114, ry.opp2_is_dealer_renchan_risk);
        }

        if (can_ron || can_tsumo) {
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
            const int win_face =
                (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
            if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                ++hero_full[win_face];
            }

            i8 state_ind[kMaxDoraIndicators];
            i8 state_ura[kMaxDoraIndicators];
            dora_indicators_for_state(state, state_ind, state_ura);
            const bool actor_rii = (state.players.riichi[actor] != 0);
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state_ind[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_rii && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(state_ura[d]);
                        if (ui >= 0 && ui < kTileTypesWithRed) {
                            const int df = v72_detail::dora_next_face(to_tile_type(ui));
                            obs_ura_k += hero_full[df];
                        }
                    }
                }
            }

            const bool pure_first_turn =
                is_uninterrupted_first_turn(state, state.round.next_deck_ix);

            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ow_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ow_in.actor = actor;
            ow_in.dealer = dealer;
            ow_in.round_num = round_idx;
            ow_in.honba = static_cast<int>(state.round.honba);
            ow_in.kyotaku = static_cast<int>(state.round.kyotaku);
            ow_in.live_wall = wall_rem;
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
            ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
            ow_in.after_kan = (state.round.can_after_kan != 0);
            ow_in.robbing_kan = (state.round.kan_declared != 0);
            ow_in.is_haitei = (state.round.is_haitei != 0);
            ow_in.pure_first_turn = pure_first_turn;
            ow_in.pao_active =
                v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;

            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
            if (v73_shared_opt != nullptr && dora_match_v73) {
                v73_shared_opt->offered_win = ow;
                v73_shared_opt->has_offered_win = true;
            }
            put(34, 112, ow.seat34_112_han_norm);
            put(34, 113, ow.seat34_113_pts_norm);
            put(34, 114, ow.seat34_114_post_rank);
            put(34, 115, ow.seat34_115_rank_gain);
            put(38, 112, ow.match38_112_ends_game);
            put(38, 113, ow.match38_113_escapes_4th);
            put(38, 114, ow.match38_114_is_cert_bottom);
            put(38, 115, ow.match38_115_wins_1st);
            put(38, 116, ow.match38_116_still_4th_ends);
        }

        u64 tenpai_disc_mask = 0ULL;
        u64 own_wait_mask = 0ULL;
        if (state.players.riichi[actor] == 0 && tables.valid()) {
            for (int f = 0; f < kTileTypes; ++f) {
                const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
                if (r71[23] != 0U) {
                    tenpai_disc_mask |= 1ULL << static_cast<u32>(f);
                }
                if (r71[16] != 0U) {
                    own_wait_mask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);

        const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
        const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
        const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
        const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
        const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
        const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
        const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
        const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
        const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
            can_chi_m_red || can_chi_r || can_chi_r_red;
        const bool need_claim = any_claim && target >= 0 && target < kTileTypesWithRed &&
            actor_mc < kMaxMelds && tables.valid();

        if (need_dama || need_claim) {
            i8 omote_dora[kTileTypes] = {};
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
                }
            }
            i8 h37[kTileTypesWithRed];
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                h37[f] = state.players.hand_with_red[actor][f];
            }
            const bool actor_concealed = (state.players.is_hand_concealed[actor] != 0);
            const int sw_actor = actor_sw & 3;

            if (need_dama) {
                DamaScoreCtxV72 sctx{};
                for (int p = 0; p < kPlayers; ++p) {
                    sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                    sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
                }
                sctx.actor = actor;
                sctx.dealer = dealer;
                sctx.round_num = round_idx;
                sctx.honba = static_cast<int>(state.round.honba);
                sctx.kyotaku = static_cast<int>(state.round.kyotaku);
                sctx.live_wall = wall_rem;
                sctx.unseen_total = unseen_total;
                sctx.cert_rules = cert_rules;

                auto emit_dama_row = [&](int row_idx, const DamaWaitV72Out& dw) {
                    put(row_idx, 112, dw.dama_yaku_live_frac);
                    put(row_idx, 113, dw.dama_han_live_avg);
                    put(row_idx, 114, dw.riichi_han_live_avg);
                    put(row_idx, 115, dw.dama_ron_avg_rank_gain);
                    put(row_idx, 116, dw.dama_tsumo_avg_rank_gain);
                    put(row_idx, 117, dw.riichi_minus_dama_rank_gain);
                    put(row_idx, 118, dw.dama_win_ends_game_frac);
                    put(row_idx, 119, dw.dama_win_still_4th_ends_frac);
                    put(row_idx, 120, dw.riichi_stick_rank_risk);
                    put(row_idx, 121, dw.hit_within_1_draw);
                    put(row_idx, 122, dw.hit_within_3_draws);
                    if (out_v8_ext_bf16 != nullptr) {
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 0, dw.eff_ron_rank_gain_rel[0]);
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 1, dw.eff_ron_rank_gain_rel[1]);
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 2, dw.eff_ron_rank_gain_rel[2]);
                    }
                };

                float best_dama_han = 0.0F;
                if (tenpai_disc_mask != 0ULL) {
                    const bool fuse_v73 = (v73_shared_opt != nullptr) &&
                        (out_v8_ext_bf16 == nullptr) && dora_match_v73 && actor_concealed &&
                        (state.players.riichi[actor] == 0);
                    int n_opp_threat_v73 = 0;
                    if (fuse_v73) {
                        for (int o = 0; o < 3; ++o) {
                            const int op = (actor + 1 + o) & 3;
                            if (state.players.riichi[op] || open_mc[op] >= 2) {
                                ++n_opp_threat_v73;
                            }
                        }
                    }
                    u64 rem = tenpai_disc_mask;
                    while (rem != 0ULL) {
                        const int d = std::countr_zero(rem);
                        rem &= (rem - 1ULL);
                        const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                        if (h37[rm_idx] <= 0) {
                            continue;
                        }
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                        const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                        DamaWaitV72Out dw{};
                        if (fuse_v73) {
                            const bool fur_d =
                                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(d)) & 1ULL) !=
                                 0ULL);
                            DamaRiichiEvV73Out ev_v73{};
                            v73_fast::compute_v72_and_v73_dama_for_waits(
                                tables,
                                h37,
                                state.players.melds[actor],
                                actor_mc,
                                true,
                                wm,
                                live_or_unseen,
                                round_wind,
                                sw_actor,
                                omote_dora,
                                rules.use_red_fives,
                                rules.enable_single_double_yakuman,
                                sctx,
                                hero_draws_left,
                                fur_d,
                                n_opp_threat_v73,
                                dw,
                                ev_v73
                            );
                            v73_shared_opt->tenpai_ev_mask |= 1ULL << static_cast<u32>(d);
                            v73_shared_opt->tenpai_ev_rm_idx[d] = static_cast<u8>(rm_idx);
                            v73_shared_opt->tenpai_wm[d] = wm;
                            v73_shared_opt->tenpai_ev[d] = ev_v73;
                        } else {
                            dw = compute_v72_dama_yaku_for_waits(
                                tables,
                                h37,
                                state.players.melds[actor],
                                actor_mc,
                                actor_concealed,
                                wm,
                                live_or_unseen,
                                round_wind,
                                sw_actor,
                                omote_dora,
                                rules.use_red_fives,
                                rules.enable_single_double_yakuman,
                                &sctx
                            );
                        }
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                        emit_dama_row(d, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                } else {
                    u64 rem = own_wait_mask;
                    while (rem != 0ULL) {
                        const int w = __builtin_ctzll(rem);
                        rem &= (rem - 1ULL);
                        const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                            tables,
                            h37,
                            state.players.melds[actor],
                            actor_mc,
                            actor_concealed,
                            1ULL << static_cast<u32>(w),
                            live_or_unseen,
                            round_wind,
                            sw_actor,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            &sctx,
                            true
                        );
                        emit_dama_row(w, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                }
                put(38, 117, best_dama_han);
            }

            if (need_claim) {
                ClaimLookaheadV72In cl_in{};
                cl_in.actor = actor;
                cl_in.last_player = static_cast<int>(state.round.last_player);
                cl_in.target = target;
                cl_in.actor_mc = actor_mc;
                cl_in.round_wind = round_wind;
                cl_in.seat_wind = sw_actor;
                cl_in.use_red_fives = rules.use_red_fives;
                cl_in.single_double_yakuman = rules.enable_single_double_yakuman;
                cl_in.can_pon = can_pon;
                cl_in.can_pon_red = can_pon_red;
                cl_in.can_chi_l = can_chi_l;
                cl_in.can_chi_l_red = can_chi_l_red;
                cl_in.can_chi_m = can_chi_m;
                cl_in.can_chi_m_red = can_chi_m_red;
                cl_in.can_chi_r = can_chi_r;
                cl_in.can_chi_r_red = can_chi_r_red;

                u16 cl_melds[kMaxMelds];
                u8 cl_tile_uke[kTileTypes];
                const ClaimLookaheadV72Out cl = compute_v72_claim_lookahead(
                    tables,
                    cl_in,
                    h37,
                    state.players.melds[actor],
                    cl_melds,
                    live_or_unseen,
                    omote_dora,
                    cl_tile_uke,
                    (out_v8_ext_bf16 != nullptr) ? tile_danger34 : nullptr
                );
                put(34, 116, cl.slot0.shanten_gain);
                put(34, 117, cl.slot0.best_ukeire_norm);
                put(34, 118, cl.slot0.yaku_ready);
                put(34, 119, cl.slot1.shanten_gain);
                put(34, 120, cl.slot1.best_ukeire_norm);
                put(34, 121, cl.slot1.yaku_ready);
                put(34, 122, cl.slot2.shanten_gain);
                put(34, 123, cl.slot2.best_ukeire_norm);
                put(34, 124, cl.slot2.yaku_ready);
                put(34, 125, cl.slot3.shanten_gain);
                put(34, 126, cl.slot3.best_ukeire_norm);
                put(34, 127, cl.slot3.yaku_ready);
                if (out_v8_ext_bf16 != nullptr) {
                    for (int s = 0; s < 4; ++s) {
                        v8_put_ext_bf16(out_v8_ext_bf16, 34, s, cl.slot_opt_safety[s]);
                        v8_put_ext_bf16(out_v8_ext_bf16, 34, 4 + s, cl.slot_min_exit_risk[s]);
                    }
                    for (int ci = 0; ci < 3; ++ci) {
                        u64 sm = cl.slot_best_mask[1 + ci];
                        while (sm != 0ULL) {
                            const int f = std::countr_zero(sm);
                            sm &= (sm - 1ULL);
                            if (f < kTileTypes) {
                                v8_put_ext_bf16(out_v8_ext_bf16, f, 13 + ci, 1.0F);
                            }
                        }
                    }
                }
                u64 pm = cl.best_pon_mask;
                while (pm != 0ULL) {
                    const int f = std::countr_zero(pm);
                    pm &= (pm - 1ULL);
                    if (f < kTileTypes) {
                        put(f, 123, 1.0F);
                    }
                }
                u64 cm = cl.best_chi_mask;
                while (cm != 0ULL) {
                    const int f = std::countr_zero(cm);
                    cm &= (cm - 1ULL);
                    if (f < kTileTypes) {
                        put(f, 124, 1.0F);
                    }
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cl_tile_uke[f] > 0U) {
                        put(f,
                            125,
                            v72_clamp_f32(
                                static_cast<float>(cl_tile_uke[f]) * (1.0F / 32.0F),
                                0.0F,
                                2.0F
                            ));
                    }
                }
            }
        }
    }
}

// Convenience wrapper encoding wire_version=8 (v6_ext16): exact v6 [39, 128] tok_pub +
// 16-col S_3-equivariant tok_ext [39, 16] (Breakthroughs A+B+C, strictly zeroed on public_view).
inline void encode_v8_ext16_tokens(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_tok_pub_bf16,
    u16* out_tok_ext_39x16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    encode_actor_tokens_v72_fast(
        tables,
        state,
        rules,
        meta,
        public_view,
        out_tok_pub_bf16,
        shanten_out_opt,
        nullptr,
        out_tok_ext_39x16
    );
}

inline void encode_priv_extra_v72(
    const Tables& tables,
    const State& state,
    u16* out_extra_39x16,
    u8* out_b1_cd1_4x37 = nullptr,
    u64* out_b2_wait3 = nullptr,
    u64* out_b2_danger3 = nullptr,
    const RuleConfig* rules_opt = nullptr,
    bool privq_factorization_a = false
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    std::memset(
        out_extra_39x16,
        0,
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    auto put = [&](int row, int col16, float v) noexcept {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = float_to_bfloat16_bits(v);
    };
    auto put_u16 = [&](int row, int col16, u16 b) noexcept {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = b;
    };

    const int actor = static_cast<int>(state.current_player) & 3;
    const int op_seat[3] = {(actor + 1) & 3, (actor + 2) & 3, (actor + 3) & 3};
    const bool fact_a = privq_factorization_a;
    const int ld = static_cast<int>(state.round.last_deck_ix);
    const int nd = static_cast<int>(state.round.next_deck_ix);
    const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
    const int hi_ix = (state.round.per_seat_queues != 0U)
        ? kFirstDrawIndex
        : ((nd < kPhysicalTiles) ? nd : (kPhysicalTiles - 1));
    const bool enable_kan_dora = (rules_opt != nullptr) ? rules_opt->enable_kan_dora : true;
    const int n_kan_doras = static_cast<int>(state.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, enable_kan_dora);

    // Accumulate raw 37-tile counts directly in a single 64-byte cache line (zero to_tile_type
    // or is_red_tile branches inside the deck loop; fold 34..36 into {4, 13, 22} once after).
    u8 wall_bag37[kTileTypesWithRed] = {};
    const i8* deck = state.round.deck;
    if (fact_a) {
        int total_kans = static_cast<int>(state.players.n_kan[0]) +
            static_cast<int>(state.players.n_kan[1]) + static_cast<int>(state.players.n_kan[2]) +
            static_cast<int>(state.players.n_kan[3]);
        if (total_kans > kMaxKansPerRound) {
            total_kans = kMaxKansPerRound;
        }
        const int hi_c = (hi_ix < kPhysicalTiles) ? hi_ix : (kPhysicalTiles - 1);
        for (int ix = 0; ix <= hi_c; ++ix) {
            if (!deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, enable_kan_dora)) {
                continue;
            }
            const u32 tile = static_cast<u32>(static_cast<int>(deck[ix]));
            if (tile < static_cast<u32>(kTileTypesWithRed)) {
                ++wall_bag37[tile];
            }
        }
    } else {
        const int lo_ix = (ld > 0) ? ld : 0;
        int live_left = wall_rem;
        for (int ix = hi_ix; ix >= lo_ix && live_left > 0; --ix) {
            const u32 tile = static_cast<u32>(static_cast<int>(deck[ix]));
            if (tile < static_cast<u32>(kTileTypesWithRed)) {
                ++wall_bag37[tile];
                --live_left;
            }
        }
    }
    const int wall_red5 = fact_a
        ? ((wall_bag37[34] != 0U ? 1 : 0) + (wall_bag37[35] != 0U ? 1 : 0) +
           (wall_bag37[36] != 0U ? 1 : 0))
        : (static_cast<int>(wall_bag37[34]) + static_cast<int>(wall_bag37[35]) +
           static_cast<int>(wall_bag37[36]));
    wall_bag37[4] = static_cast<u8>(wall_bag37[4] + wall_bag37[34]);
    wall_bag37[13] = static_cast<u8>(wall_bag37[13] + wall_bag37[35]);
    wall_bag37[22] = static_cast<u8>(wall_bag37[22] + wall_bag37[36]);

    // Track sparse dora (1..5 faces) and only touch ura when !fact_a.
    u8 dora_mult[kTileTypes] = {};
    u8 ura_mult[kTileTypes] = {};
    i8 dora_i8[kTileTypes] = {};
    int dora_faces[kMaxDoraIndicators];
    int ura_faces[kMaxDoraIndicators];
    int n_dora_faces = 0;
    int n_ura_faces = 0;
    u64 ura_nz_mask = 0ULL;
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_faces[n_dora_faces++] = df;
            ++dora_mult[df];
            ++dora_i8[df];
        }
        if (!fact_a) {
            const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
            if (ui >= 0 && ui < kTileTypesWithRed) {
                const int uf = v72_detail::dora_next_face(to_tile_type(ui));
                ura_faces[n_ura_faces++] = uf;
                ++ura_mult[uf];
                ura_nz_mask |= 1ULL << static_cast<u32>(uf);
            }
        }
    }

    // Extract opponent waits via SSE2 movemask (6 ops instead of 68-iter copy/loop).
    // W-01 P0 fix: use hand_with_red[op] (i8[37], NEVER hand[op] i8[34]) in hand_can_win_all on Chankan!
    u64 opp_waits[3] = {};
    const bool kan_decl = (state.round.kan_declared != 0);
    const int kan_lp = static_cast<int>(state.round.last_player);
    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        if (kan_decl && op == kan_lp) {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, state.players.hand_with_red[op], cw);
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            opp_waits[o] = wmask;
        } else {
            const bool* cw = state.players.can_win[op];
#if defined(__SSE2__)
            static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
            const __m128i z = _mm_setzero_si128();
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cw));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cw + 16));
            const u32 m0 = static_cast<u32>(~_mm_movemask_epi8(_mm_cmpeq_epi8(b0, z))) & 0xFFFFU;
            const u32 m1 = static_cast<u32>(~_mm_movemask_epi8(_mm_cmpeq_epi8(b1, z))) & 0xFFFFU;
            opp_waits[o] = static_cast<u64>(m0) | (static_cast<u64>(m1) << 16U) |
                (cw[32] ? (1ULL << 32U) : 0ULL) | (cw[33] ? (1ULL << 33U) : 0ULL);
#else
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            opp_waits[o] = wmask;
#endif
        }
    }

    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_ura_arr[3] = {};
    int opp_wait_live_arr[3] = {};
    bool opp_fur_arr[3] = {};
    bool opp_tenpai_arr[3] = {};
    int hero_deal_in_to_opp[3] = {};
    int total_opp_tenpai = 0;
    int n_opps_iishanten = 0;
    int n_opps_dama_tenpai = 0;
    bool any_opp_furiten_tenpai = false;
    int sum_opp_dora_plus_red = 0;
    int max_opp_dora_plus_red = 0;
    int min_opp_shanten = 14;
    int sum_opp_live_waits = 0;
    int sum_opp_red5 = 0;

    const bool use_red = (rules_opt == nullptr) || rules_opt->use_red_fives;
    const i8* hero_h34 = state.players.hand[actor];
    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        const i8* h_op = state.players.hand[op];
        int opp_dora = 0;
        for (int i = 0; i < n_dora_faces; ++i) {
            opp_dora += static_cast<int>(h_op[dora_faces[i]]);
        }
        int ura_cnt = 0;
        if (!fact_a) {
            for (int i = 0; i < n_ura_faces; ++i) {
                ura_cnt += static_cast<int>(h_op[ura_faces[i]]);
            }
        }
        const i8* h37_op = state.players.hand_with_red[op];
        int red_cnt = static_cast<int>(h37_op[34]) + static_cast<int>(h37_op[35]) +
            static_cast<int>(h37_op[36]);
        const int op_mc = static_cast<int>(state.players.meld_counts[op]);
        if (op_mc > 0) {
            const int mc_lim = (op_mc < kMaxMelds) ? op_mc : kMaxMelds;
            for (int m = 0; m < mc_lim; ++m) {
                const u16 mw = state.players.melds[op][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    opp_dora += static_cast<int>(dora_mult[lo]) +
                        static_cast<int>(dora_mult[lo + 1]) + static_cast<int>(dora_mult[lo + 2]);
                    if (!fact_a) {
                        ura_cnt += static_cast<int>(ura_mult[lo]) +
                            static_cast<int>(ura_mult[lo + 1]) + static_cast<int>(ura_mult[lo + 2]);
                    }
                } else if (tf >= 0 && tf < kTileTypes) {
                    const int mult = meld_is_kan(mw) ? 4 : 3;
                    opp_dora += mult * static_cast<int>(dora_mult[tf]);
                    if (!fact_a) {
                        ura_cnt += mult * static_cast<int>(ura_mult[tf]);
                    }
                }
                if (use_red && meld_contains_red(mw)) {
                    ++red_cnt;
                }
            }
        }
        const int opp_sh = shanten_cnt34_i8_fast_cpu(tables, h_op, op_mc);
        const u64 wmask_o = opp_waits[o] & kMask34;
        const bool tenpai = (opp_waits[o] != 0ULL);
        const bool fur = is_furiten(state.players, op);
        int opp_wait_live = 0;
        int deal_in_o = 0;
        if (wmask_o != 0ULL) {
            u64 wrem = wmask_o;
            while (wrem != 0ULL) {
                const int f = std::countr_zero(wrem);
                wrem &= wrem - 1ULL;
                opp_wait_live += static_cast<int>(wall_bag37[f]);
                if (!fur) {
                    deal_in_o += static_cast<int>(hero_h34[f]);
                }
            }
        }
        opp_sh_arr[o] = opp_sh;
        opp_dora_arr[o] = opp_dora;
        opp_red_arr[o] = red_cnt;
        opp_ura_arr[o] = ura_cnt;
        opp_wait_live_arr[o] = opp_wait_live;
        opp_fur_arr[o] = fur;
        opp_tenpai_arr[o] = tenpai;
        hero_deal_in_to_opp[o] = deal_in_o;

        if (tenpai) {
            ++total_opp_tenpai;
            if (!state.players.riichi[op] && state.players.is_hand_concealed[op]) {
                ++n_opps_dama_tenpai;
            }
            if (fur) {
                any_opp_furiten_tenpai = true;
            }
        }
        if (opp_sh == 1) {
            ++n_opps_iishanten;
        }
        const int dr = opp_dora + red_cnt;
        sum_opp_dora_plus_red += dr;
        if (dr > max_opp_dora_plus_red) {
            max_opp_dora_plus_red = dr;
        }
        if (opp_sh < min_opp_shanten) {
            min_opp_shanten = opp_sh;
        }
        sum_opp_live_waits += opp_wait_live;
        sum_opp_red5 += red_cnt;
    }

    // Tile rows 0..33: dense cols 0..3 via LUTs; sparse col 7 (ura, skipped when fact_a) and
    // sparse cols 4..6, 8..14 ONLY over set bits of any_wait_mask (0 bits on ~75-85% of turns).
    const i8* h_op0 = state.players.hand[op_seat[0]];
    const i8* h_op1 = state.players.hand[op_seat[1]];
    const i8* h_op2 = state.players.hand[op_seat[2]];
    for (int f = 0; f < kTileTypes; ++f) {
        u16* row_out = out_extra_39x16 + static_cast<std::size_t>(f) * kTpuPrivExtraColsV72;
        row_out[0] = bf16_quarter_bits(static_cast<int>(h_op0[f]));
        row_out[1] = bf16_quarter_bits(static_cast<int>(h_op1[f]));
        row_out[2] = bf16_quarter_bits(static_cast<int>(h_op2[f]));
        row_out[3] = bf16_quarter_bits(static_cast<int>(wall_bag37[f]));
    }
    if (!fact_a) {
        u64 urem = ura_nz_mask;
        while (urem != 0ULL) {
            const int f = std::countr_zero(urem);
            urem &= urem - 1ULL;
            put_u16(f, 7, bf16_quarter_bits(static_cast<int>(ura_mult[f])));
        }
    }

    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    const u64 w0_m = opp_waits[0] & kMask34;
    const u64 w1_m = opp_waits[1] & kMask34;
    const u64 w2_m = opp_waits[2] & kMask34;
    u64 any_wait_rem = w0_m | w1_m | w2_m;
    if (any_wait_rem != 0ULL) {
        const bool op_rii[3] = {
            state.players.riichi[op_seat[0]],
            state.players.riichi[op_seat[1]],
            state.players.riichi[op_seat[2]],
        };
        const bool op_conc[3] = {
            state.players.is_hand_concealed[op_seat[0]],
            state.players.is_hand_concealed[op_seat[1]],
            state.players.is_hand_concealed[op_seat[2]],
        };
        const int opp_dr[3] = {
            opp_dora_arr[0] + opp_red_arr[0],
            opp_dora_arr[1] + opp_red_arr[1],
            opp_dora_arr[2] + opp_red_arr[2],
        };
        const u64 nf_m[3] = {
            opp_fur_arr[0] ? 0ULL : w0_m,
            opp_fur_arr[1] ? 0ULL : w1_m,
            opp_fur_arr[2] ? 0ULL : w2_m,
        };
        while (any_wait_rem != 0ULL) {
            const int f = std::countr_zero(any_wait_rem);
            any_wait_rem &= any_wait_rem - 1ULL;
            const u64 fbit = 1ULL << static_cast<u32>(f);
            u16* row_out = out_extra_39x16 + static_cast<std::size_t>(f) * kTpuPrivExtraColsV72;
            bool any_nf = false;
            bool any_rii = false;
            bool any_dama = false;
            int max_dora_wait = 0;
            for (int o = 0; o < 3; ++o) {
                if ((opp_waits[o] & fbit) != 0ULL) {
                    row_out[4 + o] = kBf16One;
                    if (op_rii[o]) {
                        any_rii = true;
                    } else if (op_conc[o]) {
                        any_dama = true;
                    }
                    if ((nf_m[o] & fbit) != 0ULL) {
                        row_out[8 + o] = kBf16One;
                        any_nf = true;
                        if (opp_dr[o] > max_dora_wait) {
                            max_dora_wait = opp_dr[o];
                        }
                    }
                }
            }
            const int h_cnt = static_cast<int>(hero_h34[f]);
            hero_deal_in_cnt += h_cnt;
            if (any_nf) {
                row_out[11] = kBf16One;
                if (max_dora_wait > 0) {
                    row_out[12] = bf16_eighth_clamped_bits(max_dora_wait);
                }
                hero_nonfuriten_deal_in_cnt += h_cnt;
            }
            if (any_rii) {
                row_out[13] = kBf16One;
            }
            if (any_dama) {
                row_out[14] = kBf16One;
            }
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        const int row = 35 + o;
        put(row, 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row, 1, clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        if (opp_tenpai_arr[o]) {
            put_u16(row, 2, kBf16One);
            if (!state.players.riichi[op] && state.players.is_hand_concealed[op]) {
                put_u16(row, 10, kBf16One);
            }
        }
        if (opp_fur_arr[o]) {
            put_u16(row, 3, kBf16One);
        } else if (opp_wait_live_arr[o] > 0) {
            put(row,
                12,
                clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        }
        put(row, 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put_u16(row, 5, bf16_eighth_clamped_bits(opp_dora_arr[o]));
        if (!fact_a && opp_ura_arr[o] > 0) {
            put_u16(row, 6, bf16_eighth_clamped_bits(opp_ura_arr[o]));
        }
        if (hero_deal_in_cnt > 0) {
            put(row,
                7,
                clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        }
        if (hero_deal_in_to_opp[o] > 0) {
            put(row,
                8,
                clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        }
        if (opp_sh_arr[o] == 1) {
            put_u16(row, 9, kBf16One);
        }
        put_u16(row, 11, bf16_eighth_clamped_bits(opp_dora_arr[o] + opp_red_arr[o]));
    }

    if (hero_deal_in_cnt > 0) {
        put(34, 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    }
    put(34, 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    if (hero_nonfuriten_deal_in_cnt > 0) {
        put_u16(34, 8, kBf16One);
    }
    put(34, 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put_u16(34, 10, bf16_eighth_clamped_bits(sum_opp_dora_plus_red));
    put(34, 11, clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    if (any_opp_furiten_tenpai) {
        put_u16(34, 13, kBf16One);
    }

    put(38, 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, 2, fdiv_exact(static_cast<float>(wall_rem), 70.0F));
    put(38, 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    if (any_opp_furiten_tenpai) {
        put_u16(38, 13, kBf16One);
    }

    if (out_b1_cd1_4x37 != nullptr) {
        u8 opp_red_mask[3] = {};
        u8 hero_red_mask = 0U;
        if (use_red) {
            for (int o = 0; o < 3; ++o) {
                const i8* hr = state.players.hand_with_red[op_seat[o]];
                opp_red_mask[o] = static_cast<u8>(
                    (hr[34] > 0 ? 1U : 0U) | (hr[35] > 0 ? 2U : 0U) | (hr[36] > 0 ? 4U : 0U)
                );
            }
            const i8* hhr = state.players.hand_with_red[actor];
            hero_red_mask = static_cast<u8>(
                (hhr[34] > 0 ? 1U : 0U) | (hhr[35] > 0 ? 2U : 0U) | (hhr[36] > 0 ? 4U : 0U)
            );
        }
        u8 pub_cnt[kTileTypes] = {};
        u8 pub_red_mask = 0U;
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(state.round.dora_indicators[i]);
            if (ind >= 0 && ind < kTileTypes) {
                ++pub_cnt[ind];
            } else if (ind >= kTileTypes && ind < kTileTypesWithRed) {
                const int r = ind - kTileTypes;
                ++pub_cnt[4 + r * 9];
                if (use_red) {
                    pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                }
            }
        }
        for (int p = 0; p < kPlayers; ++p) {
            const int dcnt = static_cast<int>(state.players.discard_counts[p]);
            const int dlim = (dcnt < kMaxRiverTiles) ? dcnt : kMaxRiverTiles;
            const u16* rv_p = state.players.river[p];
            for (int s = 0; s < dlim; ++s) {
                const u16 e = rv_p[s];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    if (t < kTileTypes) {
                        ++pub_cnt[t];
                    } else if (t < kTileTypesWithRed) {
                        const int r = t - kTileTypes;
                        ++pub_cnt[4 + r * 9];
                        if (use_red) {
                            pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                        }
                    }
                }
            }
            for_each_river_overflow_discard(state, p, [&](int t, bool claimed) {
                if (claimed) {
                    return;
                }
                if (t < kTileTypes) {
                    ++pub_cnt[t];
                } else if (t < kTileTypesWithRed) {
                    const int r = t - kTileTypes;
                    ++pub_cnt[4 + r * 9];
                    if (use_red) {
                        pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
                    }
                }
            });
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            if (mc > 0) {
                const int mlim = (mc < kMaxMelds) ? mc : kMaxMelds;
                for (int m = 0; m < mlim; ++m) {
                    const u16 mw = state.players.melds[p][m];
                    if (meld_is_empty(mw)) {
                        continue;
                    }
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        ++pub_cnt[lo];
                        ++pub_cnt[lo + 1];
                        ++pub_cnt[lo + 2];
                    } else {
                        pub_cnt[tf] = static_cast<u8>(pub_cnt[tf] + (meld_is_kan(mw) ? 4U : 3U));
                    }
                    if (use_red && meld_contains_red(mw) && tf < 27) {
                        pub_red_mask |= static_cast<u8>(
                            1U << static_cast<u32>(kGroupOf34[static_cast<std::size_t>(tf)])
                        );
                    }
                }
            }
        }
        const u8 unseen_red_mask = use_red ? static_cast<u8>(
                                                 7U &
                                                 ~(hero_red_mask | pub_red_mask | opp_red_mask[0] |
                                                   opp_red_mask[1] | opp_red_mask[2])
                                             )
                                           : 0U;
        for (int o = 0; o < 3; ++o) {
            u8* dst = out_b1_cd1_4x37 + static_cast<std::size_t>(o) * 37U;
            std::memcpy(dst, state.players.hand[op_seat[o]], kTileTypes);
            const u8 om = opp_red_mask[o];
            if (om != 0U) {
                if ((om & 1U) != 0U && dst[4] > 0U) {
                    --dst[4];
                }
                if ((om & 2U) != 0U && dst[13] > 0U) {
                    --dst[13];
                }
                if ((om & 4U) != 0U && dst[22] > 0U) {
                    --dst[22];
                }
            }
            dst[34] = (om & 1U) ? 1U : 0U;
            dst[35] = (om & 2U) ? 1U : 0U;
            dst[36] = (om & 4U) ? 1U : 0U;
        }
        u8* dst_w = out_b1_cd1_4x37 + 3U * 37U;
        const i8* h0 = state.players.hand[0];
        const i8* h1 = state.players.hand[1];
        const i8* h2 = state.players.hand[2];
        const i8* h3 = state.players.hand[3];
        for (int f = 0; f < kTileTypes; ++f) {
            const int sum_h = static_cast<int>(h0[f]) + static_cast<int>(h1[f]) +
                static_cast<int>(h2[f]) + static_cast<int>(h3[f]);
            const int rem = 4 - sum_h - static_cast<int>(pub_cnt[f]);
            dst_w[f] = static_cast<u8>(rem > 0 ? rem : 0);
        }
        if (unseen_red_mask != 0U) {
            if ((unseen_red_mask & 1U) != 0U && dst_w[4] > 0U) {
                --dst_w[4];
            }
            if ((unseen_red_mask & 2U) != 0U && dst_w[13] > 0U) {
                --dst_w[13];
            }
            if ((unseen_red_mask & 4U) != 0U && dst_w[22] > 0U) {
                --dst_w[22];
            }
        }
        dst_w[34] = (unseen_red_mask & 1U) ? 1U : 0U;
        dst_w[35] = (unseen_red_mask & 2U) ? 1U : 0U;
        dst_w[36] = (unseen_red_mask & 4U) ? 1U : 0U;
    }

    if (out_b2_wait3 != nullptr) {
        out_b2_wait3[0] = opp_waits[0];
        out_b2_wait3[1] = opp_waits[1];
        out_b2_wait3[2] = opp_waits[2];
    }
    if (out_b2_danger3 != nullptr) {
        const int prev_wind = (static_cast<int>(state.round.round) / 4) % 4;
        const bool is_haitei = (wall_rem == 0);
        const bool sdy = (rules_opt != nullptr) && rules_opt->enable_single_double_yakuman;
        for (int o = 0; o < 3; ++o) {
            const int op = op_seat[o];
            const u64 cw = opp_waits[o];
            if (cw == 0ULL || opp_fur_arr[o]) {
                out_b2_danger3[o] = 0ULL;
                continue;
            }
            if (state.players.riichi[op] || is_haitei) {
                out_b2_danger3[o] = cw;
                continue;
            }
            u64 danger = 0ULL;
            u64 rest = cw & kMask34;
            const int nm = static_cast<int>(state.players.meld_counts[op]);
            const int sw = static_cast<int>(state.round.seat_wind[op]);
            while (rest != 0ULL) {
                const int t = std::countr_zero(rest);
                rest &= rest - 1ULL;
                const YakuValue yv = yaku_evaluate(
                    tables,
                    state.players.hand_with_red[op],
                    state.players.melds[op],
                    nm,
                    t,
                    false,
                    true,
                    prev_wind,
                    sw,
                    dora_i8,
                    use_red,
                    nullptr,
                    sdy
                );
                if (yv.has_yaku) {
                    danger |= 1ULL << static_cast<u32>(t);
                }
            }
            out_b2_danger3[o] = danger;
        }
    }
}

// Additive Stage S4 (wire_version=7) encoder writing tok_ext_u16 [39, 16] BF16 and
// cand_feat_u16 [32, 16] BF16 without touching frozen v7.2 cols 0..127.
// Strictly leak-free: zero reads of opponent hands, wall deck, ura-dora, or pending_winners;
// on public_view == true or terminated/truncated, cand_feat_u16 and all hand-private tok_ext
// columns are strictly zeroed and seen[] excludes Hero's concealed hand.
inline void encode_v73_ext_and_cand_feat(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const ShantenOutV71& sh,
    const i8* desc_bk_32x16,
    int legal_count,
    int ev_len_v73,
    bool public_view,
    u16* out_tok_ext_39x16,
    u16* out_cand_feat_32x16,
    const V72SharedForV73* v73_shared_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    (void)meta;

    if (out_tok_ext_39x16 != nullptr) {
        std::memset(
            out_tok_ext_39x16,
            0,
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (out_cand_feat_32x16 != nullptr) {
        std::memset(
            out_cand_feat_32x16,
            0,
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    if (out_tok_ext_39x16 == nullptr && out_cand_feat_32x16 == nullptr) {
        return;
    }
    const bool do_cand = (desc_bk_32x16 != nullptr && legal_count > 0 && tables.valid());
    if (out_tok_ext_39x16 == nullptr && !do_cand) {
        return;
    }

    auto put_ext = [&](int row, int col, float v) noexcept {
        if (out_tok_ext_39x16 != nullptr) {
            out_tok_ext_39x16
                [static_cast<std::size_t>(row) * kTpuTokExtColsV73 +
                 static_cast<std::size_t>(col)] = float_to_bfloat16_bits(v);
        }
    };
    auto put_cf = [&](int cand, int col, float v) noexcept {
        if (out_cand_feat_32x16 != nullptr) {
            out_cand_feat_32x16
                [static_cast<std::size_t>(cand) * kTpuCandFeatColsV73 +
                 static_cast<std::size_t>(col)] = float_to_bfloat16_bits(v);
        }
    };

    const int actor = clamp_int(static_cast<int>(state.current_player), 0, kPlayers - 1);
    const int dealer = clamp_int(static_cast<int>(state.round.dealer), 0, kPlayers - 1);
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]) & 3;
    const int actor_mc =
        clamp_int(static_cast<int>(state.players.meld_counts[actor]), 0, kMaxMelds);
    const bool actor_concealed = (state.players.is_hand_concealed[actor] != 0);
    const bool actor_riichi = (state.players.riichi[actor] != 0);
    const bool active = (state.terminated == 0 && state.truncated == 0);
    const int target = static_cast<int>(state.round.target);
    const int wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    const int next_draw_seat = (target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    const int hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    const bool use_shared = (v73_shared_opt != nullptr) && v73_shared_opt->valid &&
        (v73_shared_opt->public_view == public_view) && (v73_shared_opt->actor == actor);
    const bool use_shared_seen = use_shared && v73_shared_opt->seen_exact;

    // 1..3. Strictly public visible tile counts, omote dora, action history, rivers & melds.
    // Reuses V72SharedForV73 when called right after encode_actor_tokens_v72_fast, or runs a
    // single fused river+meld pass when called standalone.
    int seen[kTileTypes] = {};
    u32 pub_red_mask = 0U;
    u64 dora_mask = 0ULL;
    i8 omote_dora[kTileTypes] = {};
    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    u64 own_disc_mask[kPlayers] = {};
    int riichi_disc_slot[kPlayers] = {-1, -1, -1, -1};
    int suit_disc_cnt[kPlayers][4] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 genbutsu_full[3] = {};
    v72_detail::ScoreLadderGrades sl_opp[3] = {};
    int order[kPlayers] = {};
    int hero_rank = 0;

    if (use_shared) {
        std::memcpy(passed_mask, v73_shared_opt->passed_mask, sizeof(passed_mask));
        std::memcpy(post_riichi_disc, v73_shared_opt->post_riichi_disc, sizeof(post_riichi_disc));
        std::memcpy(pc_tsumo_streak, v73_shared_opt->pc_tsumo_streak, sizeof(pc_tsumo_streak));
        std::memcpy(first_pr_slot, v73_shared_opt->first_pr_slot, sizeof(first_pr_slot));
        std::memcpy(own_disc_mask, v73_shared_opt->own_disc_mask, sizeof(own_disc_mask));
        std::memcpy(riichi_disc_slot, v73_shared_opt->riichi_disc_slot, sizeof(riichi_disc_slot));
        std::memcpy(suit_disc_cnt, v73_shared_opt->suit_disc_cnt, sizeof(suit_disc_cnt));
        std::memcpy(
            seat_post_riichi_push,
            v73_shared_opt->seat_post_riichi_push,
            sizeof(seat_post_riichi_push)
        );
        std::memcpy(open_mc, v73_shared_opt->open_mc, sizeof(open_mc));
        std::memcpy(genbutsu_full, v73_shared_opt->genbutsu_full, sizeof(genbutsu_full));
        std::memcpy(sl_opp, v73_shared_opt->sl_opp, sizeof(sl_opp));
        std::memcpy(order, v73_shared_opt->order, sizeof(order));
        hero_rank = v73_shared_opt->hero_rank;
        dora_mask = v73_shared_opt->dora_mask;
        std::memcpy(omote_dora, v73_shared_opt->omote_dora, sizeof(omote_dora));
        if (use_shared_seen) {
            std::memcpy(seen, v73_shared_opt->seen, sizeof(seen));
            pub_red_mask = v73_shared_opt->pub_red_mask;
        }
    }

    if (!use_shared) {
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int dif = to_tile_type(di);
                ++seen[dif];
                if (rules.use_red_fives && is_red_tile(di) && dif < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(dif / 9);
                }
                const int df = v72_detail::dora_next_face(dif);
                dora_mask |= 1ULL << static_cast<u32>(df);
                ++omote_dora[df];
            }
        }

        int r_idx[kPlayers] = {
            static_cast<int>(state.players.discard_counts[0]),
            static_cast<int>(state.players.discard_counts[1]),
            static_cast<int>(state.players.discard_counts[2]),
            static_cast<int>(state.players.discard_counts[3])
        };
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        u8 seen_call_bwd[kPlayers] = {0U, 0U, 0U, 0U};
        u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};
        bool found_hist_riichi = false;

        const bool claim_disc_win =
            (target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
             state.round.last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? static_cast<int>(state.round.last_player) : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;

        for (int stp = rstep - 1; stp >= 0; --stp) {
            const int a = static_cast<int>(state.round.action_history[0][stp]);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
                if (r_idx[a] > 0) {
                    --r_idx[a];
                    if (r_idx[a] < kMaxRiverTiles) {
                        const u16 rv = state.players.river[a][r_idx[a]];
                        tile = river_tile(rv);
                        if (tile >= 0) {
                            is_tsumo = river_is_tsumogiri(rv);
                        }
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int face = to_tile_type(tile);
                    const u64 fbit = 1ULL << static_cast<u32>(face);
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    passed_mask[o] |= fbit;
                                }
                            } else {
                                passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                    if (seen_call_bwd[a] == 0U) {
                        if (is_tsumo) {
                            if (streak_done[a] == 0U) {
                                ++pc_tsumo_streak[a];
                            }
                        } else {
                            streak_done[a] = 1U;
                        }
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                seen_call_bwd[a] = 1U;
                streak_done[a] = 1U;
            } else if (act == kActionRiichi) {
                if (post_riichi_disc[a] == 0ULL) {
                    post_riichi_disc[a] = seen_discs;
                }
                found_hist_riichi = true;
                for (int q = 0; q < kPlayers; ++q) {
                    first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
                }
            }
        }

        if (!found_hist_riichi) {
            int best_rt = 999;
            int best_off = kPlayers;
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (dealer + off) % kPlayers;
                const int dc = static_cast<int>(state.players.discard_counts[p]);
                for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                    if (river_is_riichi(state.players.river[p][s])) {
                        if (s < best_rt) {
                            best_rt = s;
                            best_off = off;
                        }
                        break;
                    }
                }
            }
            if (best_rt < 999) {
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (dealer + off) % kPlayers;
                    first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
                }
            }
        }

        // Single fused pass over all 4 players' rivers & melds for seen, pub_red_mask,
        // own_disc_mask, suit_disc_cnt, riichi_disc_slot, seat_post_riichi_push, and open_mc.
        for (int p = 0; p < kPlayers; ++p) {
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                const u16 mw = state.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                if (!meld_is_closed_kan(mw)) {
                    ++open_mc[p];
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    ++seen[lo];
                    ++seen[lo + 1];
                    ++seen[lo + 2];
                } else if (tf >= 0 && tf < kTileTypes) {
                    seen[tf] += meld_is_kan(mw) ? 4 : 3;
                }
                if (rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(tf / 9);
                }
            }
            if (open_mc[p] == 0) {
                pc_tsumo_streak[p] = 0;
            }
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                const u16 rv = state.players.river[p][s];
                const int tile = river_tile(rv);
                if (tile < 0) {
                    continue;
                }
                const int f = to_tile_type(tile);
                if (rv != kEmptyRiver && !river_is_called_away(rv) && tile < kTileTypesWithRed) {
                    ++seen[f];
                    if (rules.use_red_fives && is_red_tile(tile) && f < 27) {
                        pub_red_mask |= 1U << static_cast<u32>(f / 9);
                    }
                }
                own_disc_mask[p] |= 1ULL << static_cast<u32>(f);
                ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
                if (river_is_riichi(rv)) {
                    riichi_disc_slot[p] = s;
                }
                if (s >= first_pr_slot[p] && !river_is_tsumogiri(rv)) {
                    ++seat_post_riichi_push[p];
                }
            }
        }
        if (!public_view) {
            for (int f = 0; f < kTileTypes; ++f) {
                seen[f] += static_cast<int>(state.players.hand[actor][f]);
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            genbutsu_full[o] = own_disc_mask[op] |
                (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
            sl_opp[o] = v72_detail::compute_score_ladder(
                state.round.score,
                state.round.init_wind,
                dealer,
                static_cast<int>(state.round.kyotaku),
                static_cast<int>(state.round.honba),
                actor,
                op
            );
        }
        rank_order(state.round, order);
        hero_rank = v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, actor);
    } else if (!use_shared_seen) {
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int dif = to_tile_type(di);
                ++seen[dif];
                if (rules.use_red_fives && is_red_tile(di) && dif < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(dif / 9);
                }
            }
        }
        for (int p = 0; p < kPlayers; ++p) {
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                const u16 rv = state.players.river[p][s];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        const int f = to_tile_type(t);
                        ++seen[f];
                        if (rules.use_red_fives && is_red_tile(t) && f < 27) {
                            pub_red_mask |= 1U << static_cast<u32>(f / 9);
                        }
                    }
                }
            }
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                const u16 mw = state.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    ++seen[lo];
                    ++seen[lo + 1];
                    ++seen[lo + 2];
                } else if (tf >= 0 && tf < kTileTypes) {
                    seen[tf] += meld_is_kan(mw) ? 4 : 3;
                }
                if (rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(tf / 9);
                }
            }
        }
        if (!public_view) {
            for (int f = 0; f < kTileTypes; ++f) {
                seen[f] += static_cast<int>(state.players.hand[actor][f]);
            }
        }
    }

    int live_or_unseen[kTileTypes];
    int unseen_total = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        seen[f] = clamp_int(seen[f], 0, 4);
        live_or_unseen[f] = clamp_int(4 - seen[f], 0, 4);
        unseen_total += live_or_unseen[f];
    }

    // Forward pass over action_history to count per-seat post-open-call tedashi discards
    // ONLY when at least one player has opened a meld (skipped on ~60% of turns!).
    int seat_post_call_ted[kPlayers] = {};
    if ((open_mc[0] | open_mc[1] | open_mc[2] | open_mc[3]) != 0) {
        u8 seat_opened_fwd[kPlayers] = {};
        for (int stp = 0; stp < rstep; ++stp) {
            const int a = static_cast<int>(state.round.action_history[0][stp]);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            if (act >= kActionPon && act <= kActionChiRRed) {
                seat_opened_fwd[a] = 1U;
            } else if (
                seat_opened_fwd[a] != 0U && ((act >= 0 && act < kTileTypesWithRed) && tg != 1)
            ) {
                ++seat_post_call_ted[a];
            }
        }
    }

    u64 hero_held_mask = 0ULL;
    if (!public_view && active) {
        for (int f = 0; f < kTileTypes; ++f) {
            if (state.players.hand[actor][f] > 0) {
                hero_held_mask |= 1ULL << static_cast<u32>(f);
            }
        }
    }

    bool opp_flush_sig[3] = {};
    int opp_n_suits[3] = {};
    u8 opp_target_suit_mask[3] = {};
    bool opp_has_honor_meld[3] = {};
    int n_opp_threat = 0;
    int n_opp_1m_or_r = 0;
    bool any_opp_1m_threat = false;
    u32 active_opp_danger_mask = 0U;

    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        const int mc = clamp_int(static_cast<int>(state.players.meld_counts[op]), 0, kMaxMelds);
        const int p_sw = static_cast<int>(state.round.seat_wind[op]) & 3;
        const auto ms_op = v73_detail::summarize_melds_v73(
            state.players.melds[op],
            mc,
            round_wind,
            p_sw,
            omote_dora,
            rules.use_red_fives
        );
        const int omc = open_mc[op];
        const bool is_rii = (state.players.riichi[op] != 0);
        if (is_rii || omc >= 2) {
            ++n_opp_threat;
        }
        if (is_rii || omc >= 1) {
            ++n_opp_1m_or_r;
            active_opp_danger_mask |= 1U << static_cast<u32>(o);
        }
        const bool is_1m = (!is_rii && omc == 1);
        if (is_1m) {
            any_opp_1m_threat = true;
        }

        const int n_suits = std::popcount(ms_op.suit_mask & 7U);
        opp_n_suits[o] = n_suits;
        opp_has_honor_meld[o] = ms_op.has_honor;
        const int dcp = static_cast<int>(state.players.discard_counts[op]);
        const int suited_discs = suit_disc_cnt[op][0] + suit_disc_cnt[op][1] + suit_disc_cnt[op][2];
        float other_suit_ratio = 0.0F;
        u8 tmask = 0U;
        if (n_suits == 1) {
            tmask = static_cast<u8>(ms_op.suit_mask & 7U);
            const int ts =
                ((ms_op.suit_mask & 1U) != 0U) ? 0 : (((ms_op.suit_mask & 2U) != 0U) ? 1 : 2);
            if (dcp > 0) {
                other_suit_ratio = fdiv_exact(
                    static_cast<float>(suited_discs - suit_disc_cnt[op][ts]),
                    static_cast<float>(dcp)
                );
            }
        } else if (n_suits == 0) {
            const int min_sd = std::min(
                suit_disc_cnt[op][0],
                std::min(suit_disc_cnt[op][1], suit_disc_cnt[op][2])
            );
            tmask = static_cast<u8>(
                ((suit_disc_cnt[op][0] == min_sd) ? 1U : 0U) |
                ((suit_disc_cnt[op][1] == min_sd) ? 2U : 0U) |
                ((suit_disc_cnt[op][2] == min_sd) ? 4U : 0U)
            );
            if (dcp > 0) {
                other_suit_ratio =
                    fdiv_exact(static_cast<float>(suited_discs - min_sd), static_cast<float>(dcp));
            }
        }
        opp_target_suit_mask[o] = tmask;
        const bool flush_s = (omc >= 1 && n_suits <= 1 && (omc >= 2 || other_suit_ratio >= 0.65F));
        opp_flush_sig[o] = flush_s;
        const bool tanyao_s = (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0);
        const bool yakuhai_s = (omc >= 1 && ms_op.yakuhai_han >= 1);

        int min_open_han = 0;
        if (omc >= 1) {
            const int y_floor = (flush_s && !ms_op.has_honor && n_suits == 1)
                ? 5
                : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
            min_open_han = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + y_floor;
        } else if (is_rii) {
            min_open_han = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
        }
        const float opp_speed = is_rii
            ? 1.0F
            : ((omc >= 1) ? clampf(
                                0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                                    (pc_tsumo_streak[op] >= 2 ? 0.10F : 0.0F),
                                0.0F,
                                0.95F
                            )
                          : clampf(0.035F * static_cast<float>(std::max(0, dcp - 4)), 0.0F, 0.65F));

        const auto& sl = sl_opp[o];
        const int rslot = riichi_disc_slot[op];
        const int row_o = 35 + o;
        put_ext(row_o, 0, is_1m ? 1.0F : 0.0F);
        put_ext(row_o, 1, (is_rii || omc >= 1) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            2,
            clampf(static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F, 0.0F, 1.5F)
        );
        put_ext(row_o, 3, clampf(static_cast<float>(min_open_han) * 0.125F, 0.0F, 1.5F));
        put_ext(row_o, 4, opp_speed);
        if (hero_held_mask != 0ULL) {
            int gh_cnt = 0;
            int sh_cnt = 0;
            const u64 gm_o = genbutsu_full[o];
            u64 hm = hero_held_mask;
            while (hm != 0ULL) {
                const int f = std::countr_zero(hm);
                hm &= hm - 1ULL;
                const int hc = static_cast<int>(state.players.hand[actor][f]);
                const u64 fbit = 1ULL << static_cast<u32>(f);
                if ((gm_o & fbit) != 0ULL) {
                    gh_cnt += hc;
                    sh_cnt += hc;
                } else if (v73_detail::tile_danger_1opp(f, gm_o, seen[f]) <= 0.25F) {
                    sh_cnt += hc;
                }
            }
            put_ext(row_o, 5, clampf(fdiv_exact(static_cast<float>(gh_cnt), 14.0F), 0.0F, 1.0F));
            put_ext(row_o, 6, clampf(fdiv_exact(static_cast<float>(sh_cnt), 14.0F), 0.0F, 1.0F));
        }
        put_ext(row_o, 7, flush_s ? 1.0F : 0.0F);
        put_ext(row_o, 8, tanyao_s ? 1.0F : 0.0F);
        put_ext(row_o, 9, yakuhai_s ? 1.0F : 0.0F);
        put_ext(row_o, 10, (is_rii && rslot >= 0 && rslot < 6) ? 1.0F : 0.0F);
        put_ext(row_o, 11, (is_rii && rslot >= 12) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            12,
            (op == dealer && (is_rii || omc >= 1 || seat_post_riichi_push[op] >= 1)) ? 1.0F : 0.0F
        );
        put_ext(row_o, 13, (sl.passed_by_ron >= 7 || sl.passed_by_tsumo >= 7) ? 1.0F : 0.0F);
        put_ext(row_o, 14, (sl.passed_by_ron >= 8 || sl.passed_by_tsumo >= 8) ? 1.0F : 0.0F);
        put_ext(
            row_o,
            15,
            clampf(fdiv_exact(static_cast<float>(seat_post_call_ted[op]), 6.0F), 0.0F, 1.0F)
        );
    }

    // 4. Tile rows 0..33 public 1-meld + Riichi danger columns (cols 3..6).
    // Short-circuits completely when no opponent has Riichi or an open meld (~55% of steps!).
    float max_danger_1meld[kTileTypes] = {};
    if (active_opp_danger_mask != 0U) {
        for (int f = 0; f < kTileTypes; ++f) {
            const u64 fbit = 1ULL << static_cast<u32>(f);
            const u32 suit_bit = (f < 27) ? (1U << static_cast<u32>(f / 9)) : 0U;
            float max_d1 = 0.0F;
            float sum_d1 = 0.0F;
            float flush_d1 = 0.0F;
            u32 omask = active_opp_danger_mask;
            while (omask != 0U) {
                const int o = std::countr_zero(omask);
                omask &= omask - 1U;
                const int op = (actor + 1 + o) & 3;
                const float d_o = v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]);
                if (d_o > max_d1) {
                    max_d1 = d_o;
                }
                sum_d1 += d_o;
                if (open_mc[op] >= 1 && opp_flush_sig[o] && d_o > 0.0F) {
                    if (opp_n_suits[o] == 1) {
                        if ((f < 27 &&
                             ((static_cast<u32>(opp_target_suit_mask[o]) & suit_bit) != 0U)) ||
                            (f >= 27 && opp_has_honor_meld[o])) {
                            if (d_o > flush_d1) {
                                flush_d1 = d_o;
                            }
                        }
                    } else if (opp_n_suits[o] == 0 && opp_has_honor_meld[o]) {
                        if (f >= 27 ||
                            (f < 27 &&
                             ((static_cast<u32>(opp_target_suit_mask[o]) & suit_bit) != 0U))) {
                            const float fd = 0.75F * d_o;
                            if (fd > flush_d1) {
                                flush_d1 = fd;
                            }
                        }
                    }
                }
            }
            max_danger_1meld[f] = max_d1;
            if (max_d1 <= 0.0F) {
                continue;
            }

            float dora_prox = 0.0F;
            if ((dora_mask & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int r = f % 9;
                const bool lo =
                    (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi =
                    (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            if (rules.use_red_fives && is_five_type(f) &&
                ((pub_red_mask >> static_cast<u32>(kGroupOf34[static_cast<std::size_t>(f)])) &
                 1U) == 0U &&
                dora_prox < 0.5F) {
                dora_prox = 0.5F;
            }

            put_ext(f, 3, max_d1);
            put_ext(f, 4, clampf(fdiv_exact(sum_d1, 3.0F), 0.0F, 1.0F));
            put_ext(f, 5, flush_d1);
            put_ext(f, 6, clampf(max_d1 * dora_prox, 0.0F, 1.0F));
        }
    }

    // 5. Match row 38 public summary & reversal grades (cols 2, 3, 9..15).
    const int actor_pts = static_cast<int>(state.round.score[actor]) * 100;
    const int s4_pts = static_cast<int>(state.round.score[order[3]]) * 100;
    auto min_pass_grade = [&](int tgt_seat) noexcept -> int {
        const int o = (tgt_seat - actor + 3) & 3;
        const auto& sl = sl_opp[o];
        return (sl.by_other_ron < sl.by_tsumo) ? sl.by_other_ron : sl.by_tsumo;
    };
    const int g_ahead = (hero_rank > 0) ? min_pass_grade(order[hero_rank - 1]) : 0;
    const int g_first = (hero_rank > 0) ? min_pass_grade(order[0]) : 0;
    const int g_escape4 = (hero_rank == 3) ? min_pass_grade(order[2]) : 0;

    put_ext(38, 2, clampf(fdiv_exact(static_cast<float>(n_opp_1m_or_r), 3.0F), 0.0F, 1.0F));
    put_ext(38, 3, any_opp_1m_threat ? 1.0F : 0.0F);
    put_ext(38, 9, clampf(fdiv_exact(static_cast<float>(g_ahead), 13.0F), 0.0F, 1.0F));
    put_ext(38, 10, clampf(fdiv_exact(static_cast<float>(g_first), 13.0F), 0.0F, 1.0F));
    put_ext(38, 11, clampf(fdiv_exact(static_cast<float>(g_escape4), 13.0F), 0.0F, 1.0F));
    put_ext(
        38,
        12,
        (hero_rank < 3)
            ? clampf(fdiv_exact(static_cast<float>(actor_pts - s4_pts), 16000.0F), 0.0F, 3.0F)
            : 0.0F
    );
    put_ext(38, 13, (round_idx >= rlim && hero_rank == 0) ? 1.0F : 0.0F);
    put_ext(
        38,
        14,
        (round_idx >= rlim && hero_rank < 3 && (actor_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
    );
    put_ext(38, 15, clampf(fdiv_exact(static_cast<float>(ev_len_v73), 96.0F), 0.0F, 1.0F));

    if (public_view || !active) {
        return;
    }

    // 6. Hand-private Hero Seat Row 34 (16-family Miai dp_distance) & Match 38 cols 4..5.
    // Build BaseYakuDistCtx ONCE; yields hero_yd, hero_dora, hero_aka, and O(1) post-discard deltas.
    i8 h37[kTileTypesWithRed];
    std::memcpy(h37, state.players.hand_with_red[actor], sizeof(h37));
    const u16* cur_melds = state.players.melds[actor];
    v73_fast::BaseYakuDistCtx hero_yd_ctx;
    v73_fast::build_base_yaku_dist_ctx(
        h37,
        cur_melds,
        actor_mc,
        actor_concealed,
        live_or_unseen,
        round_wind,
        actor_sw,
        omote_dora,
        rules.use_red_fives,
        hero_yd_ctx
    );
    const int hero_dora = hero_yd_ctx.hand_omote_dora + hero_yd_ctx.ms.meld_omote_dora;
    const int hero_aka = hero_yd_ctx.hand_aka + hero_yd_ctx.ms.meld_aka;
    const bool is_discard_node = (target < 0 && !state.round.kan_declared);
    YakuDist16V73 hero_yd = hero_yd_ctx.base_yd;
    if (tables.valid()) {
        const int hero_base_sh =
            is_discard_node ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
        clamp_yaku_dist_to_shanten_v73(hero_yd, tables, h37, cur_melds, actor_mc, hero_base_sh);
    }
    auto d6 = [](u8 dist) noexcept -> float {
        return clampf(fdiv_exact(static_cast<float>(6 - static_cast<int>(dist)), 6.0F), 0.0F, 1.0F);
    };
    put_ext(34, 0, d6(hero_yd.yakuhai));
    put_ext(34, 1, d6(hero_yd.tanyao));
    put_ext(34, 2, d6(hero_yd.pinfu));
    put_ext(34, 3, d6(hero_yd.iipeikou));
    put_ext(34, 4, d6(hero_yd.toitoi));
    put_ext(34, 5, d6(hero_yd.sanankou));
    put_ext(34, 6, d6(hero_yd.sanshoku));
    put_ext(34, 7, d6(hero_yd.ittsu));
    put_ext(34, 8, d6(hero_yd.chanta));
    put_ext(34, 9, d6(hero_yd.junchan));
    put_ext(34, 10, d6(hero_yd.honroutou));
    put_ext(34, 11, d6(hero_yd.honitsu));
    put_ext(34, 12, d6(hero_yd.chinitsu));
    put_ext(34, 13, d6(hero_yd.chiitoi));
    put_ext(34, 14, d6(hero_yd.shousangen));
    put_ext(34, 15, d6(hero_yd.kokushi_yakuman));

    put_ext(38, 4, clampf(static_cast<float>(hero_dora + hero_aka) * 0.125F, 0.0F, 2.0F));
    put_ext(38, 5, open_yaku_readiness_v73(hero_yd));

    // 13-tile claim-turn delta=+1 target tile yaku readiness & est-han (O(1), S3-equivariant).
    if (!is_discard_node && out_tok_ext_39x16 != nullptr && target >= 0 &&
        target < kTileTypesWithRed) {
        const int tf = to_tile_type(target);
        if (tf >= 0 && tf < kTileTypes) {
            h37[target] = static_cast<i8>(h37[target] + 1);
            YakuDist16V73 yd_plus = compute_yaku_dist16_v73(
                h37,
                cur_melds,
                actor_mc,
                actor_concealed,
                live_or_unseen,
                round_wind,
                actor_sw
            );
            if (tables.valid()) {
                clamp_yaku_dist_to_shanten_v73(yd_plus, tables, h37, cur_melds, actor_mc, -1);
            }
            h37[target] = static_cast<i8>(h37[target] - 1);
            auto d4 = [](int dist) noexcept -> float {
                return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
            };
            const int d_hon =
                std::min(static_cast<int>(yd_plus.honitsu), static_cast<int>(yd_plus.chinitsu));
            const int d_ss =
                std::min(static_cast<int>(yd_plus.sanshoku), static_cast<int>(yd_plus.ittsu));
            const int d_ch = std::min(
                static_cast<int>(yd_plus.chanta),
                std::min(static_cast<int>(yd_plus.junchan), static_cast<int>(yd_plus.honroutou))
            );
            const int d_pf =
                std::min(static_cast<int>(yd_plus.pinfu), static_cast<int>(yd_plus.iipeikou));
            const int post_dora_t = hero_dora + static_cast<int>(omote_dora[tf]);
            const int post_aka_t =
                hero_aka + ((rules.use_red_fives && is_red_tile(target)) ? 1 : 0);
            const int est_h_t =
                post_dora_t + post_aka_t + best_likely_yaku_han_v73(yd_plus, actor_concealed);

            put_ext(tf, 7, d4(static_cast<int>(yd_plus.tanyao)));
            put_ext(tf, 8, d4(d_hon));
            put_ext(tf, 9, d4(static_cast<int>(yd_plus.toitoi)));
            put_ext(tf, 10, d4(d_ss));
            put_ext(tf, 11, d4(d_ch));
            put_ext(tf, 12, actor_concealed ? d4(d_pf) : 0.0F);
            put_ext(tf, 13, open_yaku_readiness_v73(yd_plus));
            put_ext(tf, 14, clampf(static_cast<float>(est_h_t) * 0.125F, 0.0F, 1.5F));
        }
    }

    // Fast leaf/imag_deals path when legal_count == 0 (or desc_bk == nullptr):
    // skips cf_ctx, Ryukyoku, OfferedWin, CandFeatFastPrecomp, post_disc_dist[34], and
    // disc_ev_buf[37] completely while keeping tok_ext 100% bit-exact and cand_feat strictly zero.
    if (!do_cand) {
        if (out_tok_ext_39x16 == nullptr || !is_discard_node) {
            return;
        }
        auto d4 = [](int dist) noexcept -> float {
            return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
        };
        bool has_tenpai_ev = false;
        float best_tenpai_ev = -2.0F;
        float min_tenpai_ev = 2.0F;
        DamaScoreCtxV72 sctx_lazy{};
        bool sctx_lazy_init = false;
        u64 hm = hero_held_mask;
        while (hm != 0ULL) {
            const int f = std::countr_zero(hm);
            hm &= hm - 1ULL;
            const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
            if (h37[rm_idx] <= 0) {
                continue;
            }
            YakuDist16V73 yd = v73_fast::eval_yaku_dist_after_remove(hero_yd_ctx, f);
            if (tables.valid()) {
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                clamp_yaku_dist_to_shanten_v73(
                    yd,
                    tables,
                    h37,
                    cur_melds,
                    actor_mc,
                    std::max(0, static_cast<int>(sh.d_min[f]))
                );
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
            }
            const int d_hon = std::min(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
            const int d_ss = std::min(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
            const int d_ch = std::min(
                static_cast<int>(yd.chanta),
                std::min(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
            );
            const int d_pf = std::min(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
            const int post_dora_f = std::max(0, hero_dora - static_cast<int>(omote_dora[f]));
            const int post_aka_f =
                std::max(0, hero_aka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0));
            const int est_h_f =
                post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_concealed);

            put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
            put_ext(f, 8, d4(d_hon));
            put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
            put_ext(f, 10, d4(d_ss));
            put_ext(f, 11, d4(d_ch));
            put_ext(f, 12, actor_concealed ? d4(d_pf) : 0.0F);
            put_ext(f, 13, open_yaku_readiness_v73(yd));
            put_ext(f, 14, clampf(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

            if (actor_concealed && !actor_riichi && tables.valid() &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                const u64 f_bit = 1ULL << static_cast<u32>(f);
                DamaRiichiEvV73Out ev{};
                if (use_shared_seen && ((v73_shared_opt->tenpai_ev_mask & f_bit) != 0ULL) &&
                    v73_shared_opt->tenpai_ev_rm_idx[f] == static_cast<u8>(rm_idx)) {
                    ev = v73_shared_opt->tenpai_ev[f];
                } else {
                    if (!sctx_lazy_init) {
                        for (int p = 0; p < kPlayers; ++p) {
                            sctx_lazy.scores_pts[p] =
                                static_cast<std::int32_t>(state.round.score[p]) * 100;
                            sctx_lazy.init_wind[p] =
                                static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
                        }
                        sctx_lazy.actor = actor;
                        sctx_lazy.dealer = dealer;
                        sctx_lazy.round_num = round_idx;
                        sctx_lazy.honba = static_cast<int>(state.round.honba);
                        sctx_lazy.kyotaku = static_cast<int>(state.round.kyotaku);
                        sctx_lazy.live_wall = wall_rem;
                        sctx_lazy.unseen_total = unseen_total;
                        sctx_lazy.cert_rules =
                            agari_cert_rules_from_rule_config(rules, rlim, kTargetScore * 100);
                        sctx_lazy_init = true;
                    }
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                    const bool fur_d =
                        (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
                    ev = compute_v73_dama_riichi_ev(
                        tables,
                        h37,
                        cur_melds,
                        actor_mc,
                        true,
                        wm,
                        live_or_unseen,
                        round_wind,
                        actor_sw,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        sctx_lazy,
                        hero_draws_left,
                        fur_d,
                        n_opp_threat
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                }
                put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                put_ext(f, 1, ev.p_win_d);
                put_ext(f, 2, ev.p_win_r);
                if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama > best_tenpai_ev) {
                    best_tenpai_ev = ev.delta_ev_rii_minus_dama;
                }
                if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama < min_tenpai_ev) {
                    min_tenpai_ev = ev.delta_ev_rii_minus_dama;
                }
                has_tenpai_ev = true;
            }
        }
        if (has_tenpai_ev) {
            put_ext(38, 0, best_tenpai_ev);
            put_ext(38, 1, (min_tenpai_ev < -0.02F) ? 1.0F : 0.0F);
        }
        return;
    }

    // 7. Build shared score / offered-win / Ryukyoku context (strictly omote-only, 0% ura leak).
    const AgariCertRuleParams cert_rules =
        agari_cert_rules_from_rule_config(rules, rlim, kTargetScore * 100);
    CandFeatV73Ctx cf_ctx{};
    for (int p = 0; p < kPlayers; ++p) {
        cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
        cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
    }
    cf_ctx.sctx.actor = actor;
    cf_ctx.sctx.dealer = dealer;
    cf_ctx.sctx.round_num = round_idx;
    cf_ctx.sctx.honba = static_cast<int>(state.round.honba);
    cf_ctx.sctx.kyotaku = static_cast<int>(state.round.kyotaku);
    cf_ctx.sctx.live_wall = wall_rem;
    cf_ctx.sctx.unseen_total = unseen_total;
    cf_ctx.sctx.cert_rules = cert_rules;
    cf_ctx.round_wind = round_wind;
    cf_ctx.seat_wind = actor_sw;
    cf_ctx.actor_mc = actor_mc;
    cf_ctx.actor_concealed = actor_concealed;
    cf_ctx.actor_riichi = actor_riichi;
    cf_ctx.permanent_pass_furiten = (state.players.furiten_by_pass[actor] != 0 && actor_riichi);
    cf_ctx.riichi_legal = (state.legal_action_mask[kActionRiichi] != 0U);
    cf_ctx.use_red_fives = rules.use_red_fives;
    cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
    cf_ctx.base_sh = is_discard_node ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
    cf_ctx.base_uk = static_cast<int>(sh.max_best_ukeire);
    cf_ctx.target = target;
    cf_ctx.last_player = static_cast<int>(state.round.last_player);
    cf_ctx.last_draw = static_cast<int>(state.round.last_draw);
    cf_ctx.hero_draws_left = hero_draws_left;
    cf_ctx.n_opp_threat = n_opp_threat;
    cf_ctx.own_river_mask = own_disc_mask[actor];
    cf_ctx.riichi_tenpai_mask = sh.riichi_tenpai_mask;

    if (use_shared && v73_shared_opt->has_ryukyoku) {
        cf_ctx.ryukyoku = v73_shared_opt->ryukyoku;
    } else {
        RyukyokuV72In ry_in{};
        for (int p = 0; p < kPlayers; ++p) {
            ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
            ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
        }
        ry_in.actor = actor;
        ry_in.dealer = dealer;
        ry_in.round_num = round_idx;
        ry_in.cert_rules = cert_rules;
        cf_ctx.ryukyoku = compute_v72_ryukyoku_swing(ry_in);
    }

    const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
    const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
    if (can_ron || can_tsumo) {
        if (use_shared_seen && v73_shared_opt->has_offered_win) {
            cf_ctx.offered_win = v73_shared_opt->offered_win;
        } else {
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(cur_melds, actor_mc, hero_full);
            const int win_face =
                (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
            if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                ++hero_full[win_face];
            }
            i8 state_ind[kMaxDoraIndicators];
            i8 state_ura[kMaxDoraIndicators];
            dora_indicators_for_state(state, state_ind, state_ura);
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state_ind[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_riichi && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(state_ura[d]);
                        if (ui >= 0 && ui < kTileTypesWithRed) {
                            obs_ura_k += hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                        }
                    }
                }
            }
            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                ow_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
            }
            ow_in.actor = actor;
            ow_in.dealer = dealer;
            ow_in.round_num = round_idx;
            ow_in.honba = cf_ctx.sctx.honba;
            ow_in.kyotaku = cf_ctx.sctx.kyotaku;
            ow_in.live_wall = wall_rem;
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
            ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_riichi;
            ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
            ow_in.after_kan = (state.round.can_after_kan != 0);
            ow_in.robbing_kan = (state.round.kan_declared != 0);
            ow_in.is_haitei = (state.round.is_haitei != 0);
            ow_in.pure_first_turn = is_uninterrupted_first_turn(state, state.round.next_deck_ix);
            ow_in.pao_active = v72_detail::v72_pao_active_from_melds(cur_melds, actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;
            cf_ctx.offered_win = compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
        }
    }

    // 8 & 9. Hand-private post-discard yaku readiness, Dama/Riichi EV, and 16-col cand_feat.
    YakuDist16V73 post_disc_dist[kTileTypes];
    v73_fast::CandFeatFastPrecomp cf_pre{};
    cf_pre.hero = actor & 3;
    cf_pre.dlr = dealer & 3;
    cf_pre.hero_is_dlr = (cf_pre.hero == cf_pre.dlr);
    cf_pre.iw_pack = agari_pack_init_wind(cf_ctx.sctx.init_wind);
    cf_pre.pre_rank = agari_compute_rank(
        cf_ctx.sctx.scores_pts[0],
        cf_ctx.sctx.scores_pts[1],
        cf_ctx.sctx.scores_pts[2],
        cf_ctx.sctx.scores_pts[3],
        cf_pre.iw_pack,
        cf_pre.hero
    );
    cf_pre.kiriage = cf_ctx.sctx.cert_rules.kiriage_mangan;
    cf_pre.kyo_pts = static_cast<std::int32_t>(cf_ctx.sctx.kyotaku) * 1000;
    cf_pre.honba_ron = static_cast<std::int32_t>(cf_ctx.sctx.honba) * 300;
    cf_pre.can_rii_eventually =
        (cf_ctx.sctx.live_wall >= kMinLiveDrawsForRiichi &&
         cf_ctx.sctx.scores_pts[cf_pre.hero] >= 1000);
    cf_pre.hero_dora = hero_dora;
    cf_pre.hero_aka = hero_aka;
    cf_pre.hero_yd_ctx = &hero_yd_ctx;
    cf_pre.post_disc_dist = post_disc_dist;

    auto run_sections_8_and_9 = [&](DamaRiichiEvV73Out* ev_cache_37) noexcept {
        cf_pre.disc_ev_by_t37 = ev_cache_37;

        bool has_tenpai_ev = false;
        float best_tenpai_ev = -2.0F;
        float min_tenpai_ev = 2.0F;

        if (is_discard_node) {
            auto d4 = [](int dist) noexcept -> float {
                return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
            };
            u64 hm = hero_held_mask;
            while (hm != 0ULL) {
                const int f = std::countr_zero(hm);
                hm &= hm - 1ULL;
                const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
                if (h37[rm_idx] <= 0) {
                    continue;
                }

                YakuDist16V73 yd = v73_fast::eval_yaku_dist_after_remove(hero_yd_ctx, f);
                if (tables.valid()) {
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    clamp_yaku_dist_to_shanten_v73(
                        yd,
                        tables,
                        h37,
                        cur_melds,
                        actor_mc,
                        std::max(0, static_cast<int>(sh.d_min[f]))
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                }
                post_disc_dist[f] = yd;
                cf_pre.post_disc_valid_mask |= 1ULL << static_cast<u32>(f);

                const int d_hon =
                    std::min(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
                const int d_ss =
                    std::min(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
                const int d_ch = std::min(
                    static_cast<int>(yd.chanta),
                    std::min(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
                );
                const int d_pf =
                    std::min(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
                const int post_dora_f = std::max(0, hero_dora - static_cast<int>(omote_dora[f]));
                const int post_aka_f =
                    std::max(0, hero_aka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0));
                const int est_h_f =
                    post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_concealed);

                put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
                put_ext(f, 8, d4(d_hon));
                put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
                put_ext(f, 10, d4(d_ss));
                put_ext(f, 11, d4(d_ch));
                put_ext(f, 12, actor_concealed ? d4(d_pf) : 0.0F);
                put_ext(f, 13, open_yaku_readiness_v73(yd));
                put_ext(f, 14, clampf(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

                if (actor_concealed && !actor_riichi && tables.valid() &&
                    ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    const u64 f_bit = 1ULL << static_cast<u32>(f);
                    u64 wm = 0ULL;
                    DamaRiichiEvV73Out ev{};
                    if (use_shared_seen && ((v73_shared_opt->tenpai_ev_mask & f_bit) != 0ULL) &&
                        v73_shared_opt->tenpai_ev_rm_idx[f] == static_cast<u8>(rm_idx)) {
                        wm = v73_shared_opt->tenpai_wm[f];
                        ev = v73_shared_opt->tenpai_ev[f];
                    } else {
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                        wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                        const bool fur_d = (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) &
                                             1ULL) != 0ULL) ||
                            cf_ctx.permanent_pass_furiten;
                        ev = compute_v73_dama_riichi_ev(
                            tables,
                            h37,
                            cur_melds,
                            actor_mc,
                            true,
                            wm,
                            live_or_unseen,
                            round_wind,
                            actor_sw,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            cf_ctx.sctx,
                            hero_draws_left,
                            fur_d,
                            n_opp_threat
                        );
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                    }
                    cf_pre.disc_wm_by_face[f] = wm;
                    cf_pre.disc_wm_valid_mask |= f_bit;
                    if (ev_cache_37 != nullptr) {
                        ev_cache_37[rm_idx] = ev;
                        cf_pre.disc_ev_valid_mask |= 1ULL << static_cast<u32>(rm_idx);
                    }
                    put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                    put_ext(f, 1, ev.p_win_d);
                    put_ext(f, 2, ev.p_win_r);
                    if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama > best_tenpai_ev) {
                        best_tenpai_ev = ev.delta_ev_rii_minus_dama;
                    }
                    if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama < min_tenpai_ev) {
                        min_tenpai_ev = ev.delta_ev_rii_minus_dama;
                    }
                    has_tenpai_ev = true;
                }
            }
            if (has_tenpai_ev) {
                put_ext(38, 0, best_tenpai_ev);
                put_ext(38, 1, (min_tenpai_ev < -0.02F) ? 1.0F : 0.0F);
            }
        }

        if (desc_bk_32x16 != nullptr && legal_count > 0 && tables.valid()) {
            const int lc_lim = std::min(legal_count, 32);
            u16 melds_scratch[kMaxMelds];
            float best_claim_exp_by_disc[kTileTypes] = {};
            float best_claim_exp = 0.0F;
            float best_claim_han = 0.0F;
            float best_claim_da = 0.0F;
            bool any_claim_seen = false;

            for (int k = 0; k < lc_lim; ++k) {
                const i8* row = desc_bk_32x16 + static_cast<std::size_t>(k) * 16U;
                const int act_id = static_cast<int>(static_cast<u8>(row[0]));
                const int d_kind = static_cast<int>(row[1]);
                const int d_pri = static_cast<int>(row[3]);
                const int d_red = static_cast<int>(row[4]);

                const CandFeatV73Out cfo = v73_fast::compute_v73_cand_feat_fast(
                    tables,
                    cf_ctx,
                    cf_pre,
                    act_id,
                    d_kind,
                    d_pri,
                    d_red,
                    h37,
                    cur_melds,
                    melds_scratch,
                    live_or_unseen,
                    omote_dora,
                    max_danger_1meld,
                    sh
                );

                if (out_cand_feat_32x16 != nullptr) {
                    put_cf(k, 0, cfo.c0_shanten);
                    put_cf(k, 1, cfo.c1_d_sh);
                    put_cf(k, 2, cfo.c2_ukeire);
                    put_cf(k, 3, cfo.c3_d_uk);
                    put_cf(k, 4, cfo.c4_yaku_ready_all);
                    put_cf(k, 5, cfo.c5_han_min);
                    put_cf(k, 6, cfo.c6_dora);
                    put_cf(k, 7, cfo.c7_aka);
                    put_cf(k, 8, cfo.c8_exp_win_pts);
                    put_cf(k, 9, cfo.c9_waits);
                    put_cf(k, 10, cfo.c10_furiten);
                    put_cf(k, 11, cfo.c11_best_disc_safety);
                    put_cf(k, 12, cfo.c12_menzen_kept);
                    put_cf(k, 13, cfo.c13_reversal_tier);
                    put_cf(k, 14, cfo.c14_red5_call);
                    put_cf(k, 15, cfo.c15_signed_dama_vs_rii_ev);
                }

                const bool is_claim_call =
                    (act_id == kActionPon || act_id == kActionPonRed || act_id == kActionOpenKan ||
                     is_chi_action(act_id));
                if (is_claim_call) {
                    any_claim_seen = true;
                    if (cfo.c8_exp_win_pts > best_claim_exp) {
                        best_claim_exp = cfo.c8_exp_win_pts;
                    }
                    if (cfo.c5_han_min > best_claim_han) {
                        best_claim_han = cfo.c5_han_min;
                    }
                    const float da = clampf(
                        static_cast<float>(cfo.post_omote_dora + cfo.post_aka_cnt) * 0.125F,
                        0.0F,
                        2.0F
                    );
                    if (da > best_claim_da) {
                        best_claim_da = da;
                    }
                    u64 bm = cfo.best_disc_mask;
                    while (bm != 0ULL) {
                        const int bd = std::countr_zero(bm);
                        bm &= (bm - 1ULL);
                        if (bd < kTileTypes && cfo.c8_exp_win_pts > best_claim_exp_by_disc[bd]) {
                            best_claim_exp_by_disc[bd] = cfo.c8_exp_win_pts;
                        }
                    }
                }
            }
            if (any_claim_seen) {
                for (int f = 0; f < kTileTypes; ++f) {
                    if (best_claim_exp_by_disc[f] > 0.0F) {
                        put_ext(f, 15, best_claim_exp_by_disc[f]);
                    }
                }
                put_ext(38, 6, best_claim_exp);
                put_ext(38, 7, best_claim_han);
                put_ext(38, 8, best_claim_da);
            }
        }
    };

    if (is_discard_node && sh.min_d_sh <= 0) {
        DamaRiichiEvV73Out disc_ev_buf[kTileTypesWithRed];
        run_sections_8_and_9(disc_ev_buf);
    } else {
        run_sections_8_and_9(nullptr);
    }
}

}  // namespace hydra3::tpu_host
