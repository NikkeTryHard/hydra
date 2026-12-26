#pragma once
// Single-source-of-truth MAHCU_HD Stage 2B / 2B+ (wire_version=6, 128-wide public / 144-wide priv):
//   - Offered-win value, post-rank, CertBottom, and CertTop (Seat[34] 112..115, Match[38] 112..116)
//   - Per-discard / 13-tile-claim Dama-vs-Riichi yaku & placement utility (Tile[0..33] 112..122, Match[38] 117)
//   - Exact Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114)
//   - 13-tile post-call Pon/Chi lookahead with exact kuikae & yaku readiness (Seat[34] 116..127, Tile 123..125)
// Strictly leak-free: omote_dora ONLY, zero pending_winners reads, zero STACK spills.

#include <cstddef>
#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/agari_order_certified.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"

namespace mahcu {

struct OfferedWinV72In {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    bool can_ron = false;
    bool can_tsumo = false;
    int ron_target_seat = -1;
    int fan_raw = 0;
    int fu_raw = 30;
    int obs_ura_k = 0;
    bool actor_riichi = false;
    bool actor_ippatsu = false;
    bool actor_double_riichi = false;
    bool after_kan = false;
    bool robbing_kan = false;
    bool is_haitei = false;
    bool pure_first_turn = false;
    bool pao_active = false;
    int num_ura_slots = 0;
    AgariCertRuleParams cert_rules{};
};

struct OfferedWinV72Out {
    float seat34_112_han_norm = 0.0F;
    float seat34_113_pts_norm = 0.0F;
    float seat34_114_post_rank = 0.0F;
    float seat34_115_rank_gain = 0.0F;
    float match38_112_ends_game = 0.0F;
    float match38_113_escapes_4th = 0.0F;
    float match38_114_is_cert_bottom = 0.0F;
    float match38_115_wins_1st = 0.0F;
    float match38_116_still_4th_ends = 0.0F;
};

struct DamaScoreCtxV72 {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    int unseen_total = 1;
    AgariCertRuleParams cert_rules{};
};

struct DamaWaitV72Out {
    float dama_yaku_live_frac = 0.0F;
    float dama_han_live_avg = 0.0F;
    float riichi_han_live_avg = 0.0F;
    float dama_ron_avg_rank_gain = 0.0F;
    float dama_tsumo_avg_rank_gain = 0.0F;
    float riichi_minus_dama_rank_gain = 0.0F;
    float dama_win_ends_game_frac = 0.0F;
    float dama_win_still_4th_ends_frac = 0.0F;
    float riichi_stick_rank_risk = 0.0F;
    float hit_within_1_draw = 0.0F;
    float hit_within_3_draws = 0.0F;
    float eff_ron_rank_gain_rel[3] = {};
    float dama_ron_rank_gain_rel[3] = {};
};

struct RyukyokuV72In {
    std::int32_t scores_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int actor = 0;
    int dealer = 0;
    int round_num = 0;
    AgariCertRuleParams cert_rules{};
};

struct RyukyokuV72Out {
    float match38_118_tenpai_1v3_gain = 0.0F;
    float match38_119_tenpai_2v2_gain = 0.0F;
    float match38_120_tenpai_3v1_gain = 0.0F;
    float match38_121_noten_1v3_loss = 0.0F;
    float match38_122_noten_2v2_loss = 0.0F;
    float match38_123_noten_3v1_loss = 0.0F;
    float match38_124_noten_ends_4th = 0.0F;
    float match38_125_noten_locks_1st_ends = 0.0F;
    float opp0_noten_drops_below_hero = 0.0F;
    float opp0_tenpai_passes_hero = 0.0F;
    float opp0_is_dealer_renchan_risk = 0.0F;
    float opp1_noten_drops_below_hero = 0.0F;
    float opp1_tenpai_passes_hero = 0.0F;
    float opp1_is_dealer_renchan_risk = 0.0F;
    float opp2_noten_drops_below_hero = 0.0F;
    float opp2_tenpai_passes_hero = 0.0F;
    float opp2_is_dealer_renchan_risk = 0.0F;
};

struct ClaimLookaheadV72In {
    int actor = 0;
    int last_player = -1;
    int target = -1;
    int actor_mc = 0;
    int round_wind = 0;
    int seat_wind = 0;
    bool use_red_fives = true;
    bool single_double_yakuman = false;
    bool can_pon = false;
    bool can_pon_red = false;
    bool can_chi_l = false;
    bool can_chi_l_red = false;
    bool can_chi_m = false;
    bool can_chi_m_red = false;
    bool can_chi_r = false;
    bool can_chi_r_red = false;
};

struct ClaimSlotV72Out {
    float shanten_gain = 0.0F;
    float best_ukeire_norm = 0.0F;
    float yaku_ready = 0.0F;
};

struct ClaimLookaheadV72Out {
    ClaimSlotV72Out slot0{};  // Pon
    ClaimSlotV72Out slot1{};  // Chi-L
    ClaimSlotV72Out slot2{};  // Chi-M
    ClaimSlotV72Out slot3{};  // Chi-R
    int best_pon_d = -1;
    int best_chi_d = -1;
    u64 best_pon_mask = 0ULL;
    u64 best_chi_mask = 0ULL;
    u64 slot_best_mask[4] = {};
    float slot_opt_safety[4] = {};
    float slot_min_exit_risk[4] = {};
};

MAHCU_HD inline float v72_clamp_f32(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

#if defined(__CUDACC__)
#define MAHCU_STAGE2B_INLINE __forceinline__
#else
#define MAHCU_STAGE2B_INLINE inline
#endif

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

MAHCU_HD MAHCU_STAGE2B_INLINE OfferedWinV72Out compute_v72_offered_win_features(
    const OfferedWinV72In& in,
    const int unseen_face34[34],
    const int hero_full_face34[34]
) noexcept {
    OfferedWinV72Out out{};
    if (!in.can_ron && !in.can_tsumo) {
        return out;
    }
    const int hero = in.actor & 3;
    const int dlr = in.dealer & 3;
    const bool is_tsumo = in.can_tsumo;
    if (!is_tsumo &&
        (in.ron_target_seat < 0 || in.ron_target_seat >= 4 || in.ron_target_seat == hero)) {
        return out;
    }

    const bool hand_yakuman = (in.fu_raw == 0 && in.fan_raw > 0);
    const bool is_yakuman = hand_yakuman || (is_tsumo && in.pure_first_turn);
    if (!is_yakuman && in.fu_raw <= 0) {
        return out;
    }
    int fan_pre_ura = in.fan_raw;
    if (hand_yakuman) {
        fan_pre_ura += (is_tsumo && in.pure_first_turn) ? 1 : 0;
    } else if (is_tsumo && in.pure_first_turn) {
        fan_pre_ura = 1;
    } else {
        if (in.actor_riichi && in.obs_ura_k > 0) {
            fan_pre_ura -= in.obs_ura_k;
        }
        const int ip = (in.actor_ippatsu && in.actor_riichi) ? 1 : 0;
        const int dr = in.actor_double_riichi ? 1 : 0;
        if (is_tsumo) {
            const int rk = in.after_kan ? 1 : 0;
            const int ht = (in.is_haitei && !in.after_kan) ? 1 : 0;
            fan_pre_ura += rk + ip + dr + ht;
        } else {
            const int ck = in.robbing_kan ? 1 : 0;
            const int ht = (in.is_haitei && !in.robbing_kan) ? 1 : 0;
            fan_pre_ura += ip + dr + ck + ht;
        }
        if (fan_pre_ura < 1) {
            fan_pre_ura = 1;
        }
    }
    const int eff_fu = is_yakuman ? 0 : in.fu_raw;
    const int bp = is_yakuman ? (8000 * fan_pre_ura)
                              : yaku_score(fan_pre_ura, eff_fu, in.cert_rules.kiriage_mangan);

    const std::uint32_t iw_pack = agari_pack_init_wind(in.init_wind);
    const int pre_rank = agari_compute_rank(
        in.scores_pts[0],
        in.scores_pts[1],
        in.scores_pts[2],
        in.scores_pts[3],
        iw_pack,
        hero
    );

    std::int32_t s0 = in.scores_pts[0];
    std::int32_t s1 = in.scores_pts[1];
    std::int32_t s2 = in.scores_pts[2];
    std::int32_t s3 = in.scores_pts[3];
    const std::int32_t kyo_pts = static_cast<std::int32_t>(in.kyotaku) * 1000;
    const bool hero_is_dlr = (hero == dlr);
    std::int32_t hero_gain = 0;

    if (is_tsumo) {
        const std::int32_t honba_t = static_cast<std::int32_t>(in.honba) * 100;
        hero_gain = kyo_pts;
        for (int p = 0; p < 4; ++p) {
            if (p == hero) {
                continue;
            }
            const int mult = (hero_is_dlr || p == dlr) ? 2 : 1;
            const std::int32_t pay = agari_ceil100(bp * mult) + honba_t;
            if (p == 0) {
                s0 -= pay;
            } else if (p == 1) {
                s1 -= pay;
            } else if (p == 2) {
                s2 -= pay;
            } else {
                s3 -= pay;
            }
            hero_gain += pay;
        }
    } else {
        const std::int32_t honba_r = static_cast<std::int32_t>(in.honba) * 300;
        const int ron_mult = hero_is_dlr ? 6 : 4;
        const std::int32_t pay = agari_ceil100(bp * ron_mult) + honba_r;
        const int tgt = in.ron_target_seat;
        if (tgt == 0) {
            s0 -= pay;
        } else if (tgt == 1) {
            s1 -= pay;
        } else if (tgt == 2) {
            s2 -= pay;
        } else {
            s3 -= pay;
        }
        hero_gain = pay + kyo_pts;
    }

    if (hero == 0) {
        s0 += hero_gain;
    } else if (hero == 1) {
        s1 += hero_gain;
    } else if (hero == 2) {
        s2 += hero_gain;
    } else {
        s3 += hero_gain;
    }

    const int post_rank = agari_compute_rank(s0, s1, s2, s3, iw_pack, hero);
    const bool ends_game =
        agari_game_ends(s0, s1, s2, s3, iw_pack, dlr, in.round_num, hero_is_dlr, in.cert_rules);
    const bool escapes_4th = (pre_rank == 3 && post_rank < 3);
    // Tenhou Houou allows Double-Ron, so CertTop (`wins_1st`) stays conservative on Rons.
    // `still_4th_ends` stays active on non-Pao Rons so Oorasu suicide-Ron masking and RL
    // win-mask exemption do not go dead under `RuleConfig::tenhou_houou()`.
    const bool still_4th_ends = (ends_game && post_rank == 3 && !in.pao_active);
    const bool wins_1st =
        (ends_game && post_rank == 0 && !in.pao_active &&
         (is_tsumo || !in.cert_rules.allow_double_ron));

    bool is_cert_bottom = false;
    if (is_tsumo && in.live_wall > 0 && !in.pao_active && pre_rank == 3) {
        const std::uint32_t ura_mask = (unseen_face34 != nullptr && hero_full_face34 != nullptr)
            ? agari_reachable_ura_mask(
                  unseen_face34,
                  hero_full_face34,
                  in.actor_riichi,
                  in.num_ura_slots
              )
            : 1U;
        AgariCertInput ci{};
        for (int p = 0; p < 4; ++p) {
            ci.scores[p] = in.scores_pts[p];
            ci.init_wind[p] = in.init_wind[p];
        }
        ci.hero_seat = hero;
        ci.dealer = dlr;
        ci.round_num = in.round_num;
        ci.honba = in.honba;
        ci.kyotaku = in.kyotaku;
        ci.live_wall = in.live_wall;
        ci.is_tsumo = true;
        ci.ron_target_seat = -1;
        ci.base_han = fan_pre_ura;
        ci.base_fu = eff_fu;
        ci.is_yakuman = is_yakuman;
        ci.reachable_ura_mask = ura_mask;
        ci.pao_active = false;
        is_cert_bottom = (agari_certify_win(ci, in.cert_rules) == AgariCert::CertBottom);
    }

    out.seat34_112_han_norm =
        is_yakuman ? 1.5F : v72_clamp_f32(static_cast<float>(fan_pre_ura) * 0.125F, 0.0F, 1.5F);
    out.seat34_113_pts_norm =
        v72_clamp_f32(static_cast<float>(hero_gain) * (1.0F / 16000.0F), 0.0F, 3.0F);
    out.seat34_114_post_rank = static_cast<float>(post_rank) * (1.0F / 3.0F);
    out.seat34_115_rank_gain =
        v72_clamp_f32(static_cast<float>(pre_rank - post_rank) * (1.0F / 3.0F), -1.0F, 1.0F);
    out.match38_112_ends_game = ends_game ? 1.0F : 0.0F;
    out.match38_113_escapes_4th = escapes_4th ? 1.0F : 0.0F;
    out.match38_114_is_cert_bottom = is_cert_bottom ? 1.0F : 0.0F;
    out.match38_115_wins_1st = wins_1st ? 1.0F : 0.0F;
    out.match38_116_still_4th_ends = still_4th_ends ? 1.0F : 0.0F;
    return out;
}

MAHCU_HD MAHCU_STAGE2B_INLINE DamaWaitV72Out compute_v72_dama_yaku_for_waits(
    const Tables& tables,
    const i8 hand37_13[kTileTypesWithRed],
    const u16* melds,
    int meld_count,
    bool is_concealed,
    u64 wait_mask_34,
    const int* live_cnt,
    int round_wind,
    int seat_wind,
    const i8 omote_dora[kTileTypes],
    bool use_red_fives,
    bool single_double_yakuman,
    const DamaScoreCtxV72* sctx = nullptr,
    bool unit_yaku_weight = false
) noexcept {
    DamaWaitV72Out out{};
    if (wait_mask_34 == 0ULL) {
        return out;
    }

    float sum_lw_all = 0.0F;
    float sum_lw_draw = 0.0F;
    float sum_lw_yaku = 0.0F;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;
    float sum_d_ron_gain = 0.0F;
    float sum_d_tsumo_gain = 0.0F;
    float sum_rii_diff = 0.0F;
    float sum_d_ends = 0.0F;
    float sum_d_still_4th = 0.0F;
    int sum_dama_num0 = 0;
    int sum_dama_num1 = 0;
    int sum_dama_num2 = 0;
    int sum_eff_num0 = 0;
    int sum_eff_num1 = 0;
    int sum_eff_num2 = 0;

    const bool do_score = (sctx != nullptr);
    const int hero = do_score ? (sctx->actor & 3) : 0;
    const int dlr = do_score ? (sctx->dealer & 3) : 0;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = do_score ? agari_pack_init_wind(sctx->init_wind) : 0U;
    const std::int32_t b0 = do_score ? sctx->scores_pts[0] : 0;
    const std::int32_t b1 = do_score ? sctx->scores_pts[1] : 0;
    const std::int32_t b2 = do_score ? sctx->scores_pts[2] : 0;
    const std::int32_t b3 = do_score ? sctx->scores_pts[3] : 0;
    const int pre_rank = do_score ? agari_compute_rank(b0, b1, b2, b3, iw_pack, hero) : 0;
    const std::int32_t kyo_pts = do_score ? (static_cast<std::int32_t>(sctx->kyotaku) * 1000) : 0;
    const std::int32_t honba_ron = do_score ? (static_cast<std::int32_t>(sctx->honba) * 300) : 0;
    const std::int32_t honba_tsumo = do_score ? (static_cast<std::int32_t>(sctx->honba) * 100) : 0;
    const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
    const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
    const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
    const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
    const std::int32_t r_kyo_pts = kyo_pts + 1000;
    const int rank_after_dep =
        (do_score && is_concealed) ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
    const bool kiriage = do_score && sctx->cert_rules.kiriage_mangan;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
        const int w = stage2b_detail::ctz64(rem);
        rem &= (rem - 1ULL);
        const int raw_lw_i = (live_cnt != nullptr) ? live_cnt[w] : 1;
        const int lw_i = unit_yaku_weight ? 1 : raw_lw_i;
        if (lw_i <= 0) {
            continue;
        }
        const float lw = static_cast<float>(lw_i);
        const int draw_lw_i = (raw_lw_i > 0) ? raw_lw_i : 0;
        sum_lw_draw = stage2b_detail::fadd_rn(sum_lw_draw, static_cast<float>(draw_lw_i));
        const YakuValue yv = yaku_evaluate(
            tables,
            hand37_13,
            melds,
            meld_count,
            w,
            false,
            true,
            round_wind,
            seat_wind,
            omote_dora,
            use_red_fives,
            nullptr,
            single_double_yakuman
        );
        const bool is_yk = yv.has_yaku && (yv.fu == 0);
        sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);
        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
            sum_dama_han_w =
                stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));
        }
        if (is_concealed) {
            const float r_han =
                is_yk ? 13.0F : stage2b_detail::fadd_rn(1.0F, static_cast<float>(yv.fan));
            sum_riichi_han_w =
                stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han));
        }

        if (do_score) {
            const bool dama_ron_valid = yv.has_yaku;
            const bool dama_tsumo_valid = yv.has_yaku || is_concealed;
            const int safe_fu = is_yk ? 0 : ((yv.fu >= 20) ? yv.fu : 20);

            float d_ron_gain = 0.0F;
            int d_d0 = 0;
            int d_d1 = 0;
            int d_d2 = 0;
            if (dama_ron_valid) {
                const int dr_bp = is_yk ? (8000 * yv.fan) : yaku_score(yv.fan, safe_fu, kiriage);
                d_ron_gain = stage2b_detail::ron_rank_delta_per_opp(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    dr_bp,
                    honba_ron,
                    kyo_pts,
                    d_d0,
                    d_d1,
                    d_d2
                );
            }

            float d_tsumo_gain = 0.0F;
            bool d_ends = false;
            bool d_still_4th = false;
            if (dama_tsumo_valid) {
                const int t_han = is_yk ? yv.fan : (yv.fan + (is_concealed ? 1 : 0));
                const int t_fu = is_yk ? 0 : ((is_concealed && yv.fu == 30) ? 20 : safe_fu);
                const int dt_bp = is_yk ? (8000 * t_han) : yaku_score(t_han, t_fu, kiriage);
                stage2b_detail::tsumo_eval(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx->round_num,
                    pre_rank,
                    dt_bp,
                    honba_tsumo,
                    kyo_pts,
                    sctx->cert_rules,
                    d_tsumo_gain,
                    d_ends,
                    d_still_4th
                );
            }

            sum_d_ron_gain =
                stage2b_detail::fadd_rn(sum_d_ron_gain, stage2b_detail::fmul_rn(lw, d_ron_gain));
            sum_d_tsumo_gain = stage2b_detail::fadd_rn(
                sum_d_tsumo_gain,
                stage2b_detail::fmul_rn(lw, d_tsumo_gain)
            );
            if (d_ends) {
                sum_d_ends = stage2b_detail::fadd_rn(sum_d_ends, lw);
            }
            if (d_still_4th) {
                sum_d_still_4th = stage2b_detail::fadd_rn(sum_d_still_4th, lw);
            }

            int r_d0 = 0;
            int r_d1 = 0;
            int r_d2 = 0;
            if (is_concealed) {
                const int rr_han = is_yk ? yv.fan : (yv.fan + 1);
                const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
                const float r_ron_gain = stage2b_detail::ron_rank_delta_per_opp(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    rr_bp,
                    honba_ron,
                    r_kyo_pts,
                    r_d0,
                    r_d1,
                    r_d2
                );
                const int rt_han = is_yk ? yv.fan : (yv.fan + 2);
                const int rt_fu = is_yk ? 0 : ((yv.fu == 30) ? 20 : safe_fu);
                const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
                float r_tsumo_gain = 0.0F;
                bool r_ends_unused = false;
                bool r_4th_unused = false;
                stage2b_detail::tsumo_eval(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx->round_num,
                    pre_rank,
                    rt_bp,
                    honba_tsumo,
                    r_kyo_pts,
                    sctx->cert_rules,
                    r_tsumo_gain,
                    r_ends_unused,
                    r_4th_unused
                );
                const float d_avg = stage2b_detail::fmul_rn(
                    0.5F,
                    stage2b_detail::fadd_rn(d_ron_gain, d_tsumo_gain)
                );
                const float r_avg = stage2b_detail::fmul_rn(
                    0.5F,
                    stage2b_detail::fadd_rn(r_ron_gain, r_tsumo_gain)
                );
                sum_rii_diff = stage2b_detail::fadd_rn(
                    sum_rii_diff,
                    stage2b_detail::fmul_rn(lw, stage2b_detail::fsub_rn(r_avg, d_avg))
                );
            }
            sum_dama_num0 += lw_i * d_d0;
            sum_dama_num1 += lw_i * d_d1;
            sum_dama_num2 += lw_i * d_d2;
            const int eff_d0 = dama_ron_valid ? d_d0 : (is_concealed ? r_d0 : 0);
            const int eff_d1 = dama_ron_valid ? d_d1 : (is_concealed ? r_d1 : 0);
            const int eff_d2 = dama_ron_valid ? d_d2 : (is_concealed ? r_d2 : 0);
            sum_eff_num0 += lw_i * eff_d0;
            sum_eff_num1 += lw_i * eff_d1;
            sum_eff_num2 += lw_i * eff_d2;
        }
    }

    if (sum_lw_all > 0.0F) {
        out.dama_yaku_live_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_lw_yaku, sum_lw_all), 0.0F, 1.0F);
        if (sum_lw_yaku > 0.0F) {
            out.dama_han_live_avg = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_dama_han_w, sum_lw_yaku),
                    0.125F
                ),
                0.0F,
                1.5F
            );
        }
        if (is_concealed) {
            out.riichi_han_live_avg = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                    0.125F
                ),
                0.0F,
                1.5F
            );
        }
        if (do_score) {
            out.dama_ron_avg_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_gain, sum_lw_all), -1.0F, 1.0F);
            const float denom_rel = stage2b_detail::fmul_rn(3.0F, sum_lw_all);
            out.dama_ron_rank_gain_rel[0] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num0), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_ron_rank_gain_rel[1] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num1), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_ron_rank_gain_rel[2] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num2), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[0] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num0), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[1] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num1), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[2] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num2), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_tsumo_avg_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_tsumo_gain, sum_lw_all), -1.0F, 1.0F);
            if (is_concealed) {
                out.riichi_minus_dama_rank_gain =
                    v72_clamp_f32(stage2b_detail::fdiv_rn(sum_rii_diff, sum_lw_all), -1.0F, 1.0F);
                out.riichi_stick_rank_risk = v72_clamp_f32(
                    stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F),
                    0.0F,
                    1.0F
                );
            }
            out.dama_win_ends_game_frac =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ends, sum_lw_all), 0.0F, 1.0F);
            out.dama_win_still_4th_ends_frac =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_still_4th, sum_lw_all), 0.0F, 1.0F);
            if (sctx->live_wall > 0 && sum_lw_draw > 0.0F) {
                const int denom_u = (sctx->unseen_total > 1) ? sctx->unseen_total : 1;
                const float p1 = v72_clamp_f32(
                    stage2b_detail::fdiv_rn(sum_lw_draw, static_cast<float>(denom_u)),
                    0.0F,
                    1.0F
                );
                out.hit_within_1_draw = p1;
                const int k_draws = clamp_int((sctx->live_wall + 3) / 4, 1, 3);
                const float q = v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, p1), 0.0F, 1.0F);
                float qk = q;
                if (k_draws == 2) {
                    qk = stage2b_detail::fmul_rn(q, q);
                } else if (k_draws >= 3) {
                    qk = stage2b_detail::fmul_rn(stage2b_detail::fmul_rn(q, q), q);
                }
                out.hit_within_3_draws =
                    v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, qk), 0.0F, 1.0F);
            }
        }
    }
    return out;
}

MAHCU_HD MAHCU_STAGE2B_INLINE RyukyokuV72Out
compute_v72_ryukyoku_swing(const RyukyokuV72In& in) noexcept {
    RyukyokuV72Out out{};
    const int hero = in.actor & 3;
    const int dlr = in.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(in.init_wind);
    const std::int32_t s0 = in.scores_pts[0];
    const std::int32_t s1 = in.scores_pts[1];
    const std::int32_t s2 = in.scores_pts[2];
    const std::int32_t s3 = in.scores_pts[3];
    const int pre_rank = agari_compute_rank(s0, s1, s2, s3, iw_pack, hero);

    // 1. Hero alone tenpai (+3000) vs 3 opps noten (-1000).
    {
        const int rk = agari_compute_rank(
            s0 + ((hero == 0) ? 3000 : -1000),
            s1 + ((hero == 1) ? 3000 : -1000),
            s2 + ((hero == 2) ? 3000 : -1000),
            s3 + ((hero == 3) ? 3000 : -1000),
            iw_pack,
            hero
        );
        out.match38_118_tenpai_1v3_gain = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(pre_rank - rk), 3.0F),
            -1.0F,
            1.0F
        );
    }

    // 2..5. Average over the 3 opponents for 2v2 / 3v1 tenpai and 1v3 / 2v2 noten.
    int sum_tp_2v2 = 0;
    int sum_tp_3v1 = 0;
    int sum_nt_1v3 = 0;
    int sum_nt_2v2 = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int op = 0; op < 4; ++op) {
        if (op == hero) {
            continue;
        }
        // Tenpai 2v2: hero + op get +1500, other 2 get -1500.
        const int rk_t2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? 1500 : -1500),
            s1 + ((1 == hero || 1 == op) ? 1500 : -1500),
            s2 + ((2 == hero || 2 == op) ? 1500 : -1500),
            s3 + ((3 == hero || 3 == op) ? 1500 : -1500),
            iw_pack,
            hero
        );
        sum_tp_2v2 += (pre_rank - rk_t2);

        // Tenpai 3v1: op alone noten (-3000), hero + other 2 get +1000.
        const int rk_t3 = agari_compute_rank(
            s0 + ((0 == op) ? -3000 : 1000),
            s1 + ((1 == op) ? -3000 : 1000),
            s2 + ((2 == op) ? -3000 : 1000),
            s3 + ((3 == op) ? -3000 : 1000),
            iw_pack,
            hero
        );
        sum_tp_3v1 += (pre_rank - rk_t3);

        // Noten 1v3: op alone tenpai (+3000), hero + other 2 get -1000.
        const int rk_n1 = agari_compute_rank(
            s0 + ((0 == op) ? 3000 : -1000),
            s1 + ((1 == op) ? 3000 : -1000),
            s2 + ((2 == op) ? 3000 : -1000),
            s3 + ((3 == op) ? 3000 : -1000),
            iw_pack,
            hero
        );
        sum_nt_1v3 += (pre_rank - rk_n1);

        // Noten 2v2: hero + op get -1500, other 2 get +1500.
        const int rk_n2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? -1500 : 1500),
            s1 + ((1 == hero || 1 == op) ? -1500 : 1500),
            s2 + ((2 == hero || 2 == op) ? -1500 : 1500),
            s3 + ((3 == hero || 3 == op) ? -1500 : 1500),
            iw_pack,
            hero
        );
        sum_nt_2v2 += (pre_rank - rk_n2);
    }
    out.match38_119_tenpai_2v2_gain =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_tp_2v2), 9.0F), -1.0F, 1.0F);
    out.match38_120_tenpai_3v1_gain =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_tp_3v1), 9.0F), -1.0F, 1.0F);
    out.match38_121_noten_1v3_loss =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_nt_1v3), 9.0F), -1.0F, 1.0F);
    out.match38_122_noten_2v2_loss =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_nt_2v2), 9.0F), -1.0F, 1.0F);

    // 6..8. Hero alone noten (-3000) vs 3 opps tenpai (+1000).
    const std::int32_t n3_0 = s0 + ((hero == 0) ? -3000 : 1000);
    const std::int32_t n3_1 = s1 + ((hero == 1) ? -3000 : 1000);
    const std::int32_t n3_2 = s2 + ((hero == 2) ? -3000 : 1000);
    const std::int32_t n3_3 = s3 + ((hero == 3) ? -3000 : 1000);
    const int rk_n3 = agari_compute_rank(n3_0, n3_1, n3_2, n3_3, iw_pack, hero);
    out.match38_123_noten_3v1_loss = v72_clamp_f32(
        stage2b_detail::fdiv_rn(static_cast<float>(pre_rank - rk_n3), 3.0F),
        -1.0F,
        1.0F
    );
    const bool ends_n3_dc = agari_game_ends(
        n3_0,
        n3_1,
        n3_2,
        n3_3,
        iw_pack,
        dlr,
        in.round_num,
        !hero_is_dlr,
        in.cert_rules
    );
    out.match38_124_noten_ends_4th = (ends_n3_dc && rk_n3 == 3) ? 1.0F : 0.0F;
    const bool ends_n3_nodc =
        agari_game_ends(n3_0, n3_1, n3_2, n3_3, iw_pack, dlr, in.round_num, false, in.cert_rules);
    out.match38_125_noten_locks_1st_ends = (ends_n3_nodc && rk_n3 == 0) ? 1.0F : 0.0F;

    // Per-opponent Ryukyoku head-to-head swing & dealer renchan risk.
    const std::int32_t s_h = (hero == 0) ? s0 : ((hero == 1) ? s1 : ((hero == 2) ? s2 : s3));
    const std::uint32_t w_h = (iw_pack >> static_cast<std::uint32_t>(hero * 8)) & 3U;
    auto eval_opp = [&](int opp, float& out_drops, float& out_passes, float& out_renchan) noexcept {
        const std::int32_t s_o = (opp == 0) ? s0 : ((opp == 1) ? s1 : ((opp == 2) ? s2 : s3));
        const std::uint32_t w_o = (iw_pack >> static_cast<std::uint32_t>(opp * 8)) & 3U;
        const bool hero_ahead_before = (s_h > s_o) || (s_h == s_o && w_h < w_o);
        const std::int32_t s_h_tp = s_h + 3000;
        const std::int32_t s_o_nt = s_o - 1000;
        const bool hero_ahead_after = (s_h_tp > s_o_nt) || (s_h_tp == s_o_nt && w_h < w_o);
        const std::int32_t s_h_nt = s_h - 1000;
        const std::int32_t s_o_tp = s_o + 3000;
        const bool opp_ahead_after = (s_o_tp > s_h_nt) || (s_o_tp == s_h_nt && w_o < w_h);
        out_drops = (!hero_ahead_before && hero_ahead_after) ? 1.0F : 0.0F;
        out_passes = (hero_ahead_before && opp_ahead_after) ? 1.0F : 0.0F;
        out_renchan = (opp == dlr && in.round_num >= in.cert_rules.round_limit) ? 1.0F : 0.0F;
    };
    eval_opp(
        (hero + 1) & 3,
        out.opp0_noten_drops_below_hero,
        out.opp0_tenpai_passes_hero,
        out.opp0_is_dealer_renchan_risk
    );
    eval_opp(
        (hero + 2) & 3,
        out.opp1_noten_drops_below_hero,
        out.opp1_tenpai_passes_hero,
        out.opp1_is_dealer_renchan_risk
    );
    eval_opp(
        (hero + 3) & 3,
        out.opp2_noten_drops_below_hero,
        out.opp2_tenpai_passes_hero,
        out.opp2_is_dealer_renchan_risk
    );
    return out;
}

MAHCU_HD MAHCU_STAGE2B_INLINE ClaimLookaheadV72Out compute_v72_claim_lookahead(
    const Tables& tables,
    const ClaimLookaheadV72In& in,
    i8* hand37_scratch,
    const u16* cur_melds,
    u16* melds_scratch,
    const int* live_cnt,
    const i8* omote_dora,
    u8* out_tile_uke34,
    const float* tile_danger34 = nullptr
) noexcept {
    ClaimLookaheadV72Out out{};
    for (int f = 0; f < kTileTypes; ++f) {
        out_tile_uke34[f] = 0U;
    }
    const bool any_claim = in.can_pon || in.can_pon_red || in.can_chi_l || in.can_chi_l_red ||
        in.can_chi_m || in.can_chi_m_red || in.can_chi_r || in.can_chi_r_red;
    if (!any_claim || !tables.valid() || in.target < 0 || in.target >= kTileTypesWithRed ||
        in.actor_mc < 0 || in.actor_mc >= kMaxMelds) {
        return out;
    }

    const int base_sh = stage2b_detail::full_shanten_13(tables, hand37_scratch, in.actor_mc);
    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < in.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }
    const int new_mc = in.actor_mc + 1;
    const int new_tsets = clamp_int(4 - new_mc, 0, 4);
    const int tgt_face = to_tile_type(in.target);
    const int hero = in.actor & 3;
    const int pon_src = (in.last_player >= 0 && in.last_player < kPlayers && in.last_player != hero)
        ? ((in.last_player - hero + kPlayers) & 3)
        : 1;

    int best_chi_sh = 99;
    int best_chi_uke = -1;
    float best_chi_yaku = -1.0F;
    // Register-only 4-bit-per-tile best post-call shanten (0xF = unset) guarding col 125 so
    // worse-shanten Chi never overwrites better-shanten Pon (ZERO local arrays -> STACK: 0).
    u64 best_tile_sh_lo = ~0ULL;
    u64 best_tile_sh_mid = ~0ULL;
    u32 best_tile_sh_hi = 0xFFU;
    auto get_tile_sh = [&](int d) noexcept -> u32 {
        if (d < 16) {
            return static_cast<u32>((best_tile_sh_lo >> static_cast<u32>(d * 4)) & 0xFU);
        }
        if (d < 32) {
            return static_cast<u32>((best_tile_sh_mid >> static_cast<u32>((d - 16) * 4)) & 0xFU);
        }
        return (best_tile_sh_hi >> static_cast<u32>((d - 32) * 4)) & 0xFU;
    };
    auto set_tile_sh = [&](int d, u32 v4) noexcept {
        if (d < 16) {
            const u32 sh = static_cast<u32>(d * 4);
            best_tile_sh_lo = (best_tile_sh_lo & ~(0xFULL << sh)) | (static_cast<u64>(v4) << sh);
        } else if (d < 32) {
            const u32 sh = static_cast<u32>((d - 16) * 4);
            best_tile_sh_mid = (best_tile_sh_mid & ~(0xFULL << sh)) | (static_cast<u64>(v4) << sh);
        } else {
            const u32 sh = static_cast<u32>((d - 32) * 4);
            best_tile_sh_hi = (best_tile_sh_hi & ~(0xFU << sh)) | (v4 << sh);
        }
    };

    for (int slot = 0; slot < 4; ++slot) {
        int act = -1;
        if (slot == 0) {
            act = in.can_pon ? kActionPon : (in.can_pon_red ? kActionPonRed : -1);
        } else if (slot == 1) {
            act = in.can_chi_l ? kActionChiL : (in.can_chi_l_red ? kActionChiLRed : -1);
        } else if (slot == 2) {
            act = in.can_chi_m ? kActionChiM : (in.can_chi_m_red ? kActionChiMRed : -1);
        } else {
            act = in.can_chi_r ? kActionChiR : (in.can_chi_r_red ? kActionChiRRed : -1);
        }
        if (act < 0) {
            continue;
        }

        int rm1 = -1;
        int cnt1 = 0;
        int rm2 = -1;
        int cnt2 = 0;
        if (slot == 0) {
            if (act == kActionPon) {
                rm1 = tgt_face;
                cnt1 = 2;
            } else {
                if (!is_five_type(tgt_face)) {
                    continue;
                }
                rm1 = tgt_face;
                cnt1 = 1;
                rm2 = to_red(tgt_face);
                cnt2 = 1;
            }
        } else {
            if (tgt_face < 0 || tgt_face >= 27) {
                continue;
            }
            const int cidx = slot - 1;
            const int rank = tgt_face % 9;
            const int lo_rank = rank - cidx;
            if (lo_rank < 0 || lo_rank > 6) {
                continue;
            }
            const int base_f = tgt_face - cidx;
            const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
            const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
            if (is_red_chi_action(act)) {
                rm1 = hand_has_red_of(hand37_scratch, f1) ? to_red(f1) : f1;
                rm2 = hand_has_red_of(hand37_scratch, f2) ? to_red(f2) : f2;
            } else {
                rm1 = f1;
                rm2 = f2;
            }
            cnt1 = 1;
            cnt2 = 1;
        }
        if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm1]) < cnt1) {
            continue;
        }
        if (cnt2 > 0 &&
            (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm2]) < cnt2)) {
            continue;
        }

        hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
        if (cnt2 > 0) {
            hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
        }
        melds_scratch[in.actor_mc] =
            meld_make(act, in.target, (slot == 0) ? pon_src : (kPlayers - 1));

        u64 forbid = 1ULL << static_cast<u32>(tgt_face);
        if (slot > 0) {
            const int prohib = meld_prohibitive_tile_type_after_chi(act, in.target);
            if (prohib >= 0 && prohib < kTileTypes) {
                forbid |= 1ULL << static_cast<u32>(prohib);
            }
        }

        // Compute base post-call group codes & 3-group complement merges (ZERO local arrays!).
        int bc0 = 0;
        int bc1 = 0;
        int bc2 = 0;
        int bc3 = static_cast<int>(kSuitCodeCount);
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37_scratch, f), 0, 4);
            if (f < 9) {
                bc0 += c * pow5(f);
            } else if (f < 18) {
                bc1 += c * pow5(f - 9);
            } else if (f < 27) {
                bc2 += c * pow5(f - 18);
            } else {
                bc3 += c * pow5(f - 27 + 2);
            }
        }
        const stage2b_detail::Stage2BShDp32 bd0 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc0));
        const stage2b_detail::Stage2BShDp32 bd1 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc1));
        const stage2b_detail::Stage2BShDp32 bd2 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc2));
        const stage2b_detail::Stage2BShDp32 bd3 =
            stage2b_detail::unpack_dp32(shanten_word(tables, bc3));
        const stage2b_detail::Stage2BShDp32 bd01 = stage2b_detail::merge_dp32(bd0, bd1);
        const stage2b_detail::Stage2BShDp32 bd23 = stage2b_detail::merge_dp32(bd2, bd3);
        const stage2b_detail::Stage2BShDp32 bm_no0 = stage2b_detail::merge_dp32(bd1, bd23);
        const stage2b_detail::Stage2BShDp32 bm_no1 = stage2b_detail::merge_dp32(bd0, bd23);
        const stage2b_detail::Stage2BShDp32 bm_no2 = stage2b_detail::merge_dp32(bd01, bd3);
        const stage2b_detail::Stage2BShDp32 bm_no3 = stage2b_detail::merge_dp32(bd01, bd2);

        // Pass 1: exact minimum regular post-call shanten across all kuikae-legal discards,
        // plus minimum kuikae-legal exit risk R_a when tile_danger34 is provided.
        int min_post_sh = 99;
        u64 min_sh_mask = 0ULL;
        bool has_legal_exit = false;
        float min_exit_risk = 1.0F;
        for (int d = 0; d < kTileTypes; ++d) {
            if (((forbid >> static_cast<u32>(d)) & 1ULL) != 0ULL) {
                continue;
            }
            if (stage2b_detail::h37_face_cnt(hand37_scratch, d) <= 0) {
                continue;
            }
            if (tile_danger34 != nullptr) {
                const float rd = v72_clamp_f32(tile_danger34[d], 0.0F, 1.0F);
                if (!has_legal_exit || rd < min_exit_risk) {
                    min_exit_risk = rd;
                    has_legal_exit = true;
                }
            }
            int sh_d = 99;
            if (d < 9) {
                const auto dg = stage2b_detail::unpack_dp32(shanten_word(tables, bc0 - pow5(d)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no0, new_tsets) - 1;
            } else if (d < 18) {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc1 - pow5(d - 9)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no1, new_tsets) - 1;
            } else if (d < 27) {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc2 - pow5(d - 18)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no2, new_tsets) - 1;
            } else {
                const auto dg =
                    stage2b_detail::unpack_dp32(shanten_word(tables, bc3 - pow5(d - 27 + 2)));
                sh_d = stage2b_detail::combine_dp32(dg, bm_no3, new_tsets) - 1;
            }
            if (sh_d < min_post_sh) {
                min_post_sh = sh_d;
                min_sh_mask = 1ULL << static_cast<u32>(d);
            } else if (sh_d == min_post_sh) {
                min_sh_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Pass 2: exact live ukeire ONLY for discards achieving min_post_sh.
        int best_d = -1;
        int best_uke = -1;
        u64 best_uke_mask = 0ULL;
        const u32 slot_sh_u4 = static_cast<u32>(clamp_int(min_post_sh + 1, 0, 14));
        u64 d_rem = min_sh_mask;
        while (d_rem != 0ULL) {
            const int d = stage2b_detail::ctz64(d_rem);
            d_rem &= (d_rem - 1ULL);
            const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
            if (hand37_scratch[d_rm] <= 0) {
                continue;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);

            int d_uke = 0;
            if (min_post_sh <= 0) {
                const u64 d_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                while (wrem != 0ULL) {
                    const int w = stage2b_detail::ctz64(wrem);
                    wrem &= (wrem - 1ULL);
                    d_uke += live_cnt[w];
                }
            } else {
                const int dc0 = (d < 9) ? (bc0 - pow5(d)) : bc0;
                const int dc1 = (d >= 9 && d < 18) ? (bc1 - pow5(d - 9)) : bc1;
                const int dc2 = (d >= 18 && d < 27) ? (bc2 - pow5(d - 18)) : bc2;
                const int dc3 = (d >= 27) ? (bc3 - pow5(d - 27 + 2)) : bc3;
                const auto dd0 =
                    (d < 9) ? stage2b_detail::unpack_dp32(shanten_word(tables, dc0)) : bd0;
                const auto dd1 = (d >= 9 && d < 18)
                    ? stage2b_detail::unpack_dp32(shanten_word(tables, dc1))
                    : bd1;
                const auto dd2 = (d >= 18 && d < 27)
                    ? stage2b_detail::unpack_dp32(shanten_word(tables, dc2))
                    : bd2;
                const auto dd3 =
                    (d >= 27) ? stage2b_detail::unpack_dp32(shanten_word(tables, dc3)) : bd3;
                const auto dd01 = (d < 18) ? stage2b_detail::merge_dp32(dd0, dd1) : bd01;
                const auto dd23 = (d >= 18) ? stage2b_detail::merge_dp32(dd2, dd3) : bd23;
                const auto dm_no0 = stage2b_detail::merge_dp32(dd1, dd23);
                const auto dm_no1 = stage2b_detail::merge_dp32(dd0, dd23);
                const auto dm_no2 = stage2b_detail::merge_dp32(dd01, dd3);
                const auto dm_no3 = stage2b_detail::merge_dp32(dd01, dd2);
                for (int u = 0; u < kTileTypes; ++u) {
                    const int lu = live_cnt[u];
                    if (lu <= 0 || stage2b_detail::h37_face_cnt(hand37_scratch, u) >= 4) {
                        continue;
                    }
                    int new_sh = 99;
                    if (u < 9) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc0 + pow5(u)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no0, new_tsets) - 1;
                    } else if (u < 18) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc1 + pow5(u - 9)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no1, new_tsets) - 1;
                    } else if (u < 27) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc2 + pow5(u - 18)));
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no2, new_tsets) - 1;
                    } else {
                        const auto ug = stage2b_detail::unpack_dp32(
                            shanten_word(tables, dc3 + pow5(u - 27 + 2))
                        );
                        new_sh = stage2b_detail::combine_dp32(ug, dm_no3, new_tsets) - 1;
                    }
                    if (new_sh < min_post_sh) {
                        d_uke += lu;
                    }
                }
            }

            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
            const u8 uke_u8 = static_cast<u8>(clamp_int(d_uke, 0, 255));
            const u32 prev_sh = get_tile_sh(d);
            if (slot_sh_u4 < prev_sh || (slot_sh_u4 == prev_sh && uke_u8 > out_tile_uke34[d])) {
                set_tile_sh(d, slot_sh_u4);
                out_tile_uke34[d] = uke_u8;
            }
            if (best_d < 0 || d_uke > best_uke) {
                best_d = d;
                best_uke = d_uke;
                best_uke_mask = 1ULL << static_cast<u32>(d);
            } else if (d_uke == best_uke) {
                best_uke_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Pass 3: exact or structural open-yaku readiness with S_3-invariant equal-key mask.
        if (best_d >= 0) {
            float yaku_ready = -1.0F;
            u64 slot_best_mask = 0ULL;
            u64 tie_rem = best_uke_mask;
            while (tie_rem != 0ULL) {
                const int cand_d = stage2b_detail::ctz64(tie_rem);
                tie_rem &= (tie_rem - 1ULL);
                const int d_rm =
                    (is_five_type(cand_d) && hand37_scratch[cand_d] <= 0) ? to_red(cand_d) : cand_d;
                if (hand37_scratch[d_rm] <= 0) {
                    continue;
                }
                hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);
                float d_yaku = 0.0F;
                if (min_post_sh <= 0) {
                    const u64 cand_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                    const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                        tables,
                        hand37_scratch,
                        melds_scratch,
                        new_mc,
                        false,
                        cand_wm,
                        live_cnt,
                        in.round_wind,
                        in.seat_wind,
                        omote_dora,
                        in.use_red_fives,
                        in.single_double_yakuman,
                        nullptr
                    );
                    d_yaku = dw.dama_yaku_live_frac;
                } else {
                    d_yaku = stage2b_detail::open_yaku_readiness_non_tenpai(
                        hand37_scratch,
                        melds_scratch,
                        new_mc,
                        in.round_wind,
                        in.seat_wind
                    );
                }
                hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
                accumulate_best_f32_mask(d_yaku, cand_d, yaku_ready, slot_best_mask);
            }
            if (yaku_ready < 0.0F) {
                yaku_ready = 0.0F;
            }
            if (slot_best_mask == 0ULL) {
                slot_best_mask = 1ULL << static_cast<u32>(best_d);
            }
            best_d = stage2b_detail::ctz64(slot_best_mask);

            float opt_safety = 0.0F;
            if (tile_danger34 != nullptr) {
                u64 srem = slot_best_mask & ((1ULL << 34U) - 1ULL);
                while (srem != 0ULL) {
                    const int sd = stage2b_detail::ctz64(srem);
                    srem &= (srem - 1ULL);
                    const float saf = v72_clamp_f32(
                        stage2b_detail::fsub_rn(1.0F, v72_clamp_f32(tile_danger34[sd], 0.0F, 1.0F)),
                        0.0F,
                        1.0F
                    );
                    if (saf > opt_safety) {
                        opt_safety = saf;
                    }
                }
            }
            const float slot_exit_risk =
                (tile_danger34 != nullptr && has_legal_exit) ? min_exit_risk : 0.0F;

            ClaimSlotV72Out so{};
            so.shanten_gain = v72_clamp_f32(
                stage2b_detail::fmul_rn(static_cast<float>(base_sh - min_post_sh), 0.5F),
                -1.0F,
                1.5F
            );
            so.best_ukeire_norm = v72_clamp_f32(
                stage2b_detail::fmul_rn(static_cast<float>(best_uke), 1.0F / 32.0F),
                0.0F,
                2.0F
            );
            so.yaku_ready = yaku_ready;

            if (slot == 0) {
                out.slot0 = so;
                out.best_pon_d = best_d;
                out.best_pon_mask = slot_best_mask;
                out.slot_best_mask[0] = slot_best_mask;
                out.slot_opt_safety[0] = opt_safety;
                out.slot_min_exit_risk[0] = slot_exit_risk;
            } else {
                if (slot == 1) {
                    out.slot1 = so;
                    out.slot_best_mask[1] = slot_best_mask;
                    out.slot_opt_safety[1] = opt_safety;
                    out.slot_min_exit_risk[1] = slot_exit_risk;
                } else if (slot == 2) {
                    out.slot2 = so;
                    out.slot_best_mask[2] = slot_best_mask;
                    out.slot_opt_safety[2] = opt_safety;
                    out.slot_min_exit_risk[2] = slot_exit_risk;
                } else {
                    out.slot3 = so;
                    out.slot_best_mask[3] = slot_best_mask;
                    out.slot_opt_safety[3] = opt_safety;
                    out.slot_min_exit_risk[3] = slot_exit_risk;
                }
                const S3Cmp chi_cmp = compare_claim_slot_v72(
                    ClaimSlotKeyV72{min_post_sh, best_uke, yaku_ready},
                    ClaimSlotKeyV72{best_chi_sh, best_chi_uke, best_chi_yaku}
                );
                if (chi_cmp == S3Cmp::kBetter) {
                    best_chi_sh = min_post_sh;
                    best_chi_uke = best_uke;
                    best_chi_yaku = yaku_ready;
                    out.best_chi_mask = slot_best_mask;
                    out.best_chi_d = best_d;
                } else if (chi_cmp == S3Cmp::kTie) {
                    out.best_chi_mask |= slot_best_mask;
                    out.best_chi_d = stage2b_detail::ctz64(out.best_chi_mask);
                }
            }
        }

        // Restore hand37_scratch and melds_scratch in place for the next slot.
        hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] + cnt1);
        if (cnt2 > 0) {
            hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] + cnt2);
        }
        melds_scratch[in.actor_mc] = kEmptyMeld;
    }

    return out;
}

}  // namespace mahcu
