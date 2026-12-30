#pragma once
#include "config.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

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

}  // namespace hydra3::tpu_host
