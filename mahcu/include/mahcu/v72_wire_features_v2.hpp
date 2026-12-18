#pragma once
// Single-source-of-truth MAHCU_HD Stage 2B (wire_version=6, 112->128 public / 128->144 priv)
// offered-win value/post-rank/CertBottom/CertTop and per-discard dama-yaku feature calculators.
// Strictly leak-free: omote_dora ONLY (subtracts obs_ura_k from cached fan when riichi is set),
// zero pending_winners reads, zero STACK spills.

#include <cstdint>

#include "mahcu/agari_order_certified.hpp"
#include "mahcu/common.hpp"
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

struct DamaWaitV72Out {
    float dama_yaku_live_frac = 0.0F;
    float dama_han_live_avg = 0.0F;
    float riichi_han_live_avg = 0.0F;
};

MAHCU_HD inline float v72_clamp_f32(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

#if defined(__CUDACC__)
#define MAHCU_STAGE2B_INLINE __forceinline__
#else
#define MAHCU_STAGE2B_INLINE inline
#endif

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
    const bool still_4th_ends = (ends_game && post_rank == 3);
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
    const int live_cnt[kTileTypes],
    int round_wind,
    int seat_wind,
    const i8 omote_dora[kTileTypes],
    bool use_red_fives,
    bool single_double_yakuman
) noexcept {
    DamaWaitV72Out out{};
    if (wait_mask_34 == 0ULL) {
        return out;
    }
    float sum_lw_all = 0.0F;
    float sum_lw_yaku = 0.0F;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
#if defined(__CUDA_ARCH__)
        const int w = __ffsll(static_cast<long long>(rem)) - 1;
#else
        const int w = __builtin_ctzll(rem);
#endif
        rem &= (rem - 1ULL);
        const int lw_i = live_cnt[w];
        if (lw_i <= 0) {
            continue;
        }
        const float lw = static_cast<float>(lw_i);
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
        sum_lw_all += lw;
        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku += lw;
            sum_dama_han_w += lw * d_han;
        }
        if (is_concealed) {
            const float r_han = is_yk ? 13.0F : (1.0F + static_cast<float>(yv.fan));
            sum_riichi_han_w += lw * r_han;
        }
    }

    if (sum_lw_all > 0.0F) {
        out.dama_yaku_live_frac = v72_clamp_f32(sum_lw_yaku / sum_lw_all, 0.0F, 1.0F);
        if (sum_lw_yaku > 0.0F) {
            out.dama_han_live_avg =
                v72_clamp_f32((sum_dama_han_w / sum_lw_yaku) * 0.125F, 0.0F, 1.5F);
        }
        if (is_concealed) {
            out.riichi_han_live_avg =
                v72_clamp_f32((sum_riichi_han_w / sum_lw_all) * 0.125F, 0.0F, 1.5F);
        }
    }
    return out;
}

}  // namespace mahcu
