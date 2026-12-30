
#pragma once

namespace mahcu {
namespace stage2b_detail {

MAHCU_HD MAHCU_STAGE2B_INLINE float fadd_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

MAHCU_HD MAHCU_STAGE2B_INLINE float fsub_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

MAHCU_HD MAHCU_STAGE2B_INLINE float fmul_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

MAHCU_HD MAHCU_STAGE2B_INLINE float fdiv_rn(float num, float den) noexcept {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(num, den);
#else
    return num / den;
#endif
}

MAHCU_HD MAHCU_STAGE2B_INLINE int ctz64(u64 x) noexcept {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(x)) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

struct Stage2BShDp32 {
    u32 w0;
    u32 w1;
};

MAHCU_HD MAHCU_STAGE2B_INLINE Stage2BShDp32 unpack_dp32(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return Stage2BShDp32{w0, w1};
}

MAHCU_HD MAHCU_STAGE2B_INLINE Stage2BShDp32 merge_dp32(Stage2BShDp32 a, Stage2BShDp32 b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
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
    return Stage2BShDp32{o0, o1};
}

MAHCU_HD MAHCU_STAGE2B_INLINE int combine_dp32(
    Stage2BShDp32 a,
    Stage2BShDp32 b,
    int tsets
) noexcept {
    u32 best = 63U;
    for (int k = 0; k <= tsets; ++k) {
        const u32 sa = static_cast<u32>((tsets - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c = c1a < c1b ? c1a : c1b;
        best = c < best ? c : best;
    }
    return static_cast<int>(best);
}

MAHCU_HD MAHCU_STAGE2B_INLINE int h37_face_cnt(const i8* hand37, int face) noexcept {
    int c = static_cast<int>(hand37[face]);
    if (face == 4) {
        c += static_cast<int>(hand37[34]);
    } else if (face == 13) {
        c += static_cast<int>(hand37[35]);
    } else if (face == 22) {
        c += static_cast<int>(hand37[36]);
    }
    return c;
}

MAHCU_HD MAHCU_STAGE2B_INLINE int full_shanten_13(
    const Tables& tables,
    const i8* hand37,
    int meld_count
) noexcept {
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(h37_face_cnt(hand37, f), 0, 4);
        if (f < 9) {
            c0 += c * pow5(f);
        } else if (f < 18) {
            c1 += c * pow5(f - 9);
        } else if (f < 27) {
            c2 += c * pow5(f - 18);
        } else {
            c3 += c * pow5(f - 27 + 2);
        }
        pairs += (c >= 2) ? 1 : 0;
        kinds += (c > 0) ? 1 : 0;
        if (is_orphan_tile(f)) {
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
    }
    const Stage2BShDp32 d0 = unpack_dp32(shanten_word(tables, c0));
    const Stage2BShDp32 d1 = unpack_dp32(shanten_word(tables, c1));
    const Stage2BShDp32 d2 = unpack_dp32(shanten_word(tables, c2));
    const Stage2BShDp32 d3 = unpack_dp32(shanten_word(tables, c3));
    const Stage2BShDp32 m01 = merge_dp32(d0, d1);
    const Stage2BShDp32 m23 = merge_dp32(d2, d3);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    const int dn = combine_dp32(m01, m23, tsets) - 1;
    if (meld_count > 0) {
        return dn;
    }
    const int mk = 7 - kinds;
    const int dp = 7 - pairs + (mk > 0 ? mk : 0) - 1;
    const int dor = 14 - okinds - (opairs > 0 ? 1 : 0) - 1;
    const int b1 = (dn < dp) ? dn : dp;
    return (dor < b1) ? dor : b1;
}

MAHCU_HD MAHCU_STAGE2B_INLINE u64
open_wait_mask_13(const Tables& tables, const i8* hand37) noexcept {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    int tot = 0;
    if (!swar::pack_hand37(hand37, hm, hp, hs, hz, tot)) {
        return 0ULL;
    }
    if (tot != 1 && tot != 4 && tot != 7 && tot != 10 && tot != 13) {
        return 0ULL;
    }
    return swar::fast_can_win_mask(tables, hm, hp, hs, hz);
}

MAHCU_HD MAHCU_STAGE2B_INLINE int ron_rank_delta_for_tgt(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int hero,
    int tgt,
    int pre_rank,
    std::int32_t pay,
    std::int32_t gain
) noexcept {
    const std::int32_t ns0 = s0 + ((hero == 0) ? gain : ((tgt == 0) ? -pay : 0));
    const std::int32_t ns1 = s1 + ((hero == 1) ? gain : ((tgt == 1) ? -pay : 0));
    const std::int32_t ns2 = s2 + ((hero == 2) ? gain : ((tgt == 2) ? -pay : 0));
    const std::int32_t ns3 = s3 + ((hero == 3) ? gain : ((tgt == 3) ? -pay : 0));
    const int post_rk = agari_compute_rank(ns0, ns1, ns2, ns3, iw_pack, hero);
    return pre_rank - post_rk;
}

// Compute exact integer rank deltas (pre_rank - post_rk) per relative opponent
// o = (tgt - hero + 3) & 3 (0=shimo, 1=toimen, 2=kami) and return bit-identical
// average rank gain sum_delta / 9.0F (scalar outputs -> zero CUDA stack spills).
MAHCU_HD MAHCU_STAGE2B_INLINE float ron_rank_delta_per_opp(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int hero,
    bool hero_is_dlr,
    int pre_rank,
    int bp,
    std::int32_t honba_ron,
    std::int32_t kyo_pts,
    int& out_d0,
    int& out_d1,
    int& out_d2
) noexcept {
    const std::int32_t pay = agari_ceil100(bp * (hero_is_dlr ? 6 : 4)) + honba_ron;
    const std::int32_t gain = pay + kyo_pts;
    out_d0 =
        ron_rank_delta_for_tgt(s0, s1, s2, s3, iw_pack, hero, (hero + 1) & 3, pre_rank, pay, gain);
    out_d1 =
        ron_rank_delta_for_tgt(s0, s1, s2, s3, iw_pack, hero, (hero + 2) & 3, pre_rank, pay, gain);
    out_d2 =
        ron_rank_delta_for_tgt(s0, s1, s2, s3, iw_pack, hero, (hero + 3) & 3, pre_rank, pay, gain);
    return fdiv_rn(static_cast<float>(out_d0 + out_d1 + out_d2), 9.0F);
}

// Store exact payer-conditioned rank gain (pre_rank - post_rk) / 3.0F per relative opponent
// o = (tgt - hero + 3) & 3 and return bit-identical average rank gain sum_delta / 9.0F.
MAHCU_HD MAHCU_STAGE2B_INLINE float ron_rank_gain_per_opp(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int hero,
    bool hero_is_dlr,
    int pre_rank,
    int bp,
    std::int32_t honba_ron,
    std::int32_t kyo_pts,
    float out_rel[3]
) noexcept {
    int d0 = 0;
    int d1 = 0;
    int d2 = 0;
    const float avg = ron_rank_delta_per_opp(
        s0,
        s1,
        s2,
        s3,
        iw_pack,
        hero,
        hero_is_dlr,
        pre_rank,
        bp,
        honba_ron,
        kyo_pts,
        d0,
        d1,
        d2
    );
    out_rel[0] = fdiv_rn(static_cast<float>(d0), 3.0F);
    out_rel[1] = fdiv_rn(static_cast<float>(d1), 3.0F);
    out_rel[2] = fdiv_rn(static_cast<float>(d2), 3.0F);
    return avg;
}

MAHCU_HD MAHCU_STAGE2B_INLINE float ron_avg_rank_gain(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int hero,
    bool hero_is_dlr,
    int pre_rank,
    int bp,
    std::int32_t honba_ron,
    std::int32_t kyo_pts
) noexcept {
    const std::int32_t pay = agari_ceil100(bp * (hero_is_dlr ? 6 : 4)) + honba_ron;
    const std::int32_t gain = pay + kyo_pts;
    int sum_delta = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int tgt = 0; tgt < 4; ++tgt) {
        if (tgt == hero) {
            continue;
        }
        const std::int32_t ns0 = s0 + ((hero == 0) ? gain : ((tgt == 0) ? -pay : 0));
        const std::int32_t ns1 = s1 + ((hero == 1) ? gain : ((tgt == 1) ? -pay : 0));
        const std::int32_t ns2 = s2 + ((hero == 2) ? gain : ((tgt == 2) ? -pay : 0));
        const std::int32_t ns3 = s3 + ((hero == 3) ? gain : ((tgt == 3) ? -pay : 0));
        const int post_rk = agari_compute_rank(ns0, ns1, ns2, ns3, iw_pack, hero);
        sum_delta += (pre_rank - post_rk);
    }
    return fdiv_rn(static_cast<float>(sum_delta), 9.0F);
}

MAHCU_HD MAHCU_STAGE2B_INLINE void tsumo_eval(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int hero,
    int dlr,
    int round_num,
    int pre_rank,
    int bp,
    std::int32_t honba_tsumo,
    std::int32_t kyo_pts,
    const AgariCertRuleParams& cert_rules,
    float& out_rank_gain,
    bool& out_ends,
    bool& out_still_4th_ends
) noexcept {
    const bool hero_is_dlr = (hero == dlr);
    const std::int32_t pay1 = agari_ceil100(bp) + honba_tsumo;
    const std::int32_t pay2 = agari_ceil100(bp * 2) + honba_tsumo;
    std::int32_t ns0 = s0;
    std::int32_t ns1 = s1;
    std::int32_t ns2 = s2;
    std::int32_t ns3 = s3;
    std::int32_t hero_gain = kyo_pts;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int p = 0; p < 4; ++p) {
        if (p == hero) {
            continue;
        }
        const std::int32_t pay = (hero_is_dlr || p == dlr) ? pay2 : pay1;
        if (p == 0) {
            ns0 -= pay;
        } else if (p == 1) {
            ns1 -= pay;
        } else if (p == 2) {
            ns2 -= pay;
        } else {
            ns3 -= pay;
        }
        hero_gain += pay;
    }
    if (hero == 0) {
        ns0 += hero_gain;
    } else if (hero == 1) {
        ns1 += hero_gain;
    } else if (hero == 2) {
        ns2 += hero_gain;
    } else {
        ns3 += hero_gain;
    }
    const int post_rk = agari_compute_rank(ns0, ns1, ns2, ns3, iw_pack, hero);
    const bool ends =
        agari_game_ends(ns0, ns1, ns2, ns3, iw_pack, dlr, round_num, hero_is_dlr, cert_rules);
    out_rank_gain = fdiv_rn(static_cast<float>(pre_rank - post_rk), 3.0F);
    out_ends = ends;
    out_still_4th_ends = ends && (post_rk == 3);
}

MAHCU_HD MAHCU_STAGE2B_INLINE float open_yaku_readiness_non_tenpai(
    const i8* hand37,
    const u16* melds,
    int meld_count,
    int round_wind,
    int seat_wind
) noexcept {
    const int rw_tile = 27 + (round_wind & 3);
    const int sw_tile = 27 + (seat_wind & 3);
    auto is_yakuhai = [&](int f) noexcept -> bool {
        return f == 31 || f == 32 || f == 33 || f == rw_tile || f == sw_tile;
    };

    bool has_yakuhai_trip = false;
    bool has_yakuhai_pair = false;
    bool all_tanyao = true;
    u32 suit_mask = 0U;

    for (int m = 0; m < kMaxMelds; ++m) {
        if (m >= meld_count) {
            break;
        }
        const u16 mw = melds[m];
        if (meld_is_empty(mw)) {
            continue;
        }
        const int tf = meld_target_type(mw);
        if (!meld_is_chi(mw) && is_yakuhai(tf)) {
            has_yakuhai_trip = true;
        }
        if (meld_has_outside(mw)) {
            all_tanyao = false;
        }
        if (tf >= 0 && tf < 27) {
            suit_mask |= 1U << static_cast<u32>(tf / 9);
        }
    }
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = h37_face_cnt(hand37, f);
        if (c <= 0) {
            continue;
        }
        if (is_yakuhai(f)) {
            if (c >= 3) {
                has_yakuhai_trip = true;
            }
            if (c >= 2) {
                has_yakuhai_pair = true;
            }
        }
        if (!is_tanyao_tile(f)) {
            all_tanyao = false;
        }
        if (f < 27) {
            suit_mask |= 1U << static_cast<u32>(f / 9);
        }
    }
    const bool single_suit_flush =
        (suit_mask == 0U || suit_mask == 1U || suit_mask == 2U || suit_mask == 4U);
    if (has_yakuhai_trip) {
        return 1.0F;
    }
    if (all_tanyao || single_suit_flush) {
        return 0.6F;
    }
    if (has_yakuhai_pair) {
        return 0.3F;
    }
    return 0.0F;
}

}  // namespace stage2b_detail
}  // namespace mahcu
