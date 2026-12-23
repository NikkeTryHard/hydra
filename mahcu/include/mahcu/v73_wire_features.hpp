#pragma once
// Single-source-of-truth MAHCU_HD Stage S4 (wire_version=7, Zero-Init v7.3) feature kernels:
//   - 16-family capacity-aware Miai dp_distance (Hero Seat[34] tok_ext, open-yaku readiness)
//   - Unconditional signed EV(Riichi) - EV(Dama) (both signs, zero hidden-state leakage)
//   - 1-meld + Riichi suji/honor/flush/dora danger (closes open_mc < 2 blindspot)
//   - Exact 16-col per-candidate cand_feat_u16 [32, 16] with individual black/red Pon & Chi
//     evaluation, Daiminkan/Ankan/Kakan lookahead, and kuikae-legal optimal post-call discard.
// Strictly leak-free (omote dora only, zero opponent-hand/deck/ura/pending_winners reads) and
// register-only (zero local arrays -> STACK: 0 on sm_120 and sm_90a).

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
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/yaku.hpp"

namespace mahcu {

#if defined(__CUDACC__)
#define MAHCU_V73_INLINE __forceinline__
#else
#define MAHCU_V73_INLINE inline
#endif

struct YakuDist16V73 {
    u8 yakuhai = 6U;  // [0]
    u8 tanyao = 6U;  // [1]
    u8 pinfu = 6U;  // [2]
    u8 iipeikou = 6U;  // [3]
    u8 toitoi = 6U;  // [4]
    u8 sanankou = 6U;  // [5]
    u8 sanshoku = 6U;  // [6]
    u8 ittsu = 6U;  // [7]
    u8 chanta = 6U;  // [8]
    u8 junchan = 6U;  // [9]
    u8 honroutou = 6U;  // [10]
    u8 honitsu = 6U;  // [11]
    u8 chinitsu = 6U;  // [12]
    u8 chiitoi = 6U;  // [13]
    u8 shousangen = 6U;  // [14]
    u8 kokushi_yakuman = 6U;  // [15]
    u8 locked_yakuhai_han = 0U;
};

struct DamaRiichiEvV73Out {
    float dama_yaku_live_frac = 0.0F;
    float dama_han_live_avg = 0.0F;
    float riichi_han_live_avg = 0.0F;
    float dama_exp_win_pts = 0.0F;
    float riichi_exp_win_pts = 0.0F;
    float dama_ron_rank_gain = 0.0F;
    float riichi_ron_rank_gain = 0.0F;
    float p_tsumo = 0.0F;
    float p_ron_d = 0.0F;
    float p_ron_r = 0.0F;
    float p_win_d = 0.0F;
    float p_win_r = 0.0F;
    float ev_dama = 0.0F;
    float ev_rii = 0.0F;
    float delta_ev_rii_minus_dama = 0.0F;
    int live_waits_total = 0;
};

struct CandFeatV73Ctx {
    DamaScoreCtxV72 sctx{};
    int round_wind = 0;
    int seat_wind = 0;
    int actor_mc = 0;
    bool actor_concealed = true;
    bool actor_riichi = false;
    bool permanent_pass_furiten = false;
    bool riichi_legal = false;
    bool use_red_fives = true;
    bool single_double_yakuman = false;
    int base_sh = 6;
    int base_uk = 0;
    int target = -1;
    int last_player = -1;
    int last_draw = -1;
    int hero_draws_left = 1;
    int n_opp_threat = 0;
    u64 own_river_mask = 0ULL;
    u64 riichi_tenpai_mask = 0ULL;
    OfferedWinV72Out offered_win{};
    float offered_win_pts = 0.0F;
    RyukyokuV72Out ryukyoku{};
};

struct CandFeatV73Out {
    float c0_shanten = 0.0F;
    float c1_d_sh = 0.0F;
    float c2_ukeire = 0.0F;
    float c3_d_uk = 0.0F;
    float c4_yaku_ready_all = 0.0F;
    float c5_han_min = 0.0F;
    float c6_dora = 0.0F;
    float c7_aka = 0.0F;
    float c8_exp_win_pts = 0.0F;
    float c9_waits = 0.0F;
    float c10_furiten = 0.0F;
    float c11_best_disc_safety = 0.0F;
    float c12_menzen_kept = 0.0F;
    float c13_reversal_tier = 0.0F;
    float c14_red5_call = 0.0F;
    float c15_signed_dama_vs_rii_ev = 0.0F;
    int best_disc_face = -1;
    u64 best_disc_mask = 0ULL;
    int post_omote_dora = 0;
    int post_aka_cnt = 0;
};

namespace v73_detail {

MAHCU_HD MAHCU_V73_INLINE float max_f32(float a, float b) noexcept {
    return (a > b) ? a : b;
}

MAHCU_HD MAHCU_V73_INLINE int max_i32(int a, int b) noexcept {
    return (a > b) ? a : b;
}

MAHCU_HD MAHCU_V73_INLINE float pow_f32_int(float base, int exp) noexcept {
    if (exp <= 0) {
        return 1.0F;
    }
    float res = 1.0F;
    float b = v72_clamp_f32(base, 0.0F, 1.0F);
    int e = exp;
    while (e > 0) {
        if ((e & 1) != 0) {
            res = stage2b_detail::fmul_rn(res, b);
        }
        b = stage2b_detail::fmul_rn(b, b);
        e >>= 1;
    }
    return res;
}

MAHCU_HD MAHCU_V73_INLINE int win_pts_from_bp(
    int bp,
    bool is_dealer,
    int honba,
    int kyotaku
) noexcept {
    if (bp <= 0) {
        return 0;
    }
    return agari_ceil100(bp * (is_dealer ? 6 : 4)) + honba * 300 + kyotaku * 1000;
}

MAHCU_HD MAHCU_V73_INLINE int tsumo_pts_from_bp(
    int bp,
    bool is_dealer,
    int honba,
    int kyotaku
) noexcept {
    if (bp <= 0) {
        return 0;
    }
    const int p1 = agari_ceil100(bp) + honba * 100;
    const int p2 = agari_ceil100(bp * 2) + honba * 100;
    return (is_dealer ? (3 * p2) : (p2 + 2 * p1)) + kyotaku * 1000;
}

MAHCU_HD MAHCU_V73_INLINE float tile_danger_1opp(int f, u64 genbutsu_mask, int seen_f) noexcept {
    const u64 fbit = 1ULL << static_cast<u32>(f);
    if ((genbutsu_mask & fbit) != 0ULL) {
        return 0.0F;
    }
    if (f >= 27) {
        return (seen_f >= 4) ? 0.0F : ((seen_f == 3) ? 0.15F : ((seen_f == 2) ? 0.5F : 1.0F));
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return (((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL) ? 0.25F : 1.0F;
    }
    if (r >= 6) {
        return (((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL) ? 0.25F : 1.0F;
    }
    const bool lo = ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    const bool hi = ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    return (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
}

struct MeldSummaryV73 {
    int mc = 0;
    int closed_kans = 0;
    int open_melds = 0;
    bool has_chi = false;
    bool any_outside = false;
    bool all_outside = true;
    bool has_honor = false;
    bool all_honors = true;
    bool all_term_or_honor = true;
    u32 suit_mask = 0U;
    u32 chi_lo_m = 0U;
    u32 chi_lo_p = 0U;
    u32 chi_lo_s = 0U;
    u32 dragon_mask = 0U;
    int yakuhai_han = 0;
    int meld_omote_dora = 0;
    int meld_aka = 0;
};

MAHCU_HD MAHCU_V73_INLINE MeldSummaryV73 summarize_melds_v73(
    const u16* melds,
    int mc,
    int round_wind,
    int seat_wind,
    const i8* omote_dora,
    bool use_red_fives
) noexcept {
    MeldSummaryV73 s{};
    s.mc = clamp_int(mc, 0, kMaxMelds);
    const int rw_f = 27 + (round_wind & 3);
    const int sw_f = 27 + (seat_wind & 3);
    for (int m = 0; m < kMaxMelds; ++m) {
        if (m >= s.mc) {
            break;
        }
        const u16 mw = melds[m];
        if (meld_is_empty(mw)) {
            continue;
        }
        const bool is_ck = meld_is_closed_kan(mw);
        if (is_ck) {
            ++s.closed_kans;
        } else {
            ++s.open_melds;
        }
        const int tf = meld_target_type(mw);
        const bool out_m = meld_has_outside(mw);
        if (out_m) {
            s.any_outside = true;
        } else {
            s.all_outside = false;
        }
        if (meld_is_chi(mw)) {
            s.has_chi = true;
            s.all_honors = false;
            s.all_term_or_honor = false;
            if (tf >= 0 && tf < 27) {
                const int suit = tf / 9;
                const int lo_f = clamp_int(tf - chi_index(meld_action(mw)), suit * 9, suit * 9 + 6);
                const int lo_r = lo_f - suit * 9;
                s.suit_mask |= 1U << static_cast<u32>(suit);
                if (suit == 0) {
                    s.chi_lo_m |= 1U << static_cast<u32>(lo_r);
                } else if (suit == 1) {
                    s.chi_lo_p |= 1U << static_cast<u32>(lo_r);
                } else {
                    s.chi_lo_s |= 1U << static_cast<u32>(lo_r);
                }
                if (omote_dora != nullptr) {
                    s.meld_omote_dora += static_cast<int>(omote_dora[lo_f]) +
                        static_cast<int>(omote_dora[lo_f + 1]) +
                        static_cast<int>(omote_dora[lo_f + 2]);
                }
            }
        } else {
            const int mult = meld_is_kan(mw) ? 4 : 3;
            if (tf >= 0 && tf < 27) {
                s.suit_mask |= 1U << static_cast<u32>(tf / 9);
                s.all_honors = false;
                if (!is_terminal_or_honor(tf)) {
                    s.all_term_or_honor = false;
                }
            } else if (tf >= 27 && tf < kTileTypes) {
                s.has_honor = true;
                if (tf >= 31 && tf <= 33) {
                    s.dragon_mask |= 1U << static_cast<u32>(tf - 31);
                    ++s.yakuhai_han;
                } else {
                    if (tf == rw_f) {
                        ++s.yakuhai_han;
                    }
                    if (tf == sw_f) {
                        ++s.yakuhai_han;
                    }
                }
            }
            if (omote_dora != nullptr && tf >= 0 && tf < kTileTypes) {
                s.meld_omote_dora += mult * static_cast<int>(omote_dora[tf]);
            }
        }
        if (use_red_fives && meld_contains_red(mw)) {
            ++s.meld_aka;
        }
    }
    return s;
}

MAHCU_HD MAHCU_V73_INLINE int suit_pinfu_score(u32 pack, u32 live_mask) noexcept {
    // Greedy forward and backward chow + live-proto-sequence extraction in 27-bit register pack.
    auto eval_dir = [&](bool rev) noexcept -> int {
        u32 p = pack;
        int chows = 0;
        for (int step = 0; step < 7; ++step) {
            const int r = rev ? (6 - step) : step;
            const u32 s0 = static_cast<u32>(r * 3);
            const u32 s1 = static_cast<u32>((r + 1) * 3);
            const u32 s2 = static_cast<u32>((r + 2) * 3);
            u32 c0 = (p >> s0) & 7U;
            u32 c1 = (p >> s1) & 7U;
            u32 c2 = (p >> s2) & 7U;
            u32 take = c0 < c1 ? c0 : c1;
            take = c2 < take ? c2 : take;
            if (take > 0U) {
                chows += static_cast<int>(take);
                p -= (take << s0) + (take << s1) + (take << s2);
            }
        }
        int taatsu = 0;
        // Adjacent ryanmen/penchan pairs with at least one live completing tile.
        for (int r = 0; r < 8; ++r) {
            const u32 s0 = static_cast<u32>(r * 3);
            const u32 s1 = static_cast<u32>((r + 1) * 3);
            const bool has_live =
                ((r > 0) && (((live_mask >> static_cast<u32>(r - 1)) & 1U) != 0U)) ||
                ((r + 2 < 9) && (((live_mask >> static_cast<u32>(r + 2)) & 1U) != 0U));
            if (!has_live) {
                continue;
            }
            u32 c0 = (p >> s0) & 7U;
            u32 c1 = (p >> s1) & 7U;
            u32 take = c0 < c1 ? c0 : c1;
            if (take > 0U) {
                taatsu += static_cast<int>(take);
                p -= (take << s0) + (take << s1);
            }
        }
        // Kanchan (gap-1) pairs with live middle tile.
        for (int r = 0; r < 7; ++r) {
            if (((live_mask >> static_cast<u32>(r + 1)) & 1U) == 0U) {
                continue;
            }
            const u32 s0 = static_cast<u32>(r * 3);
            const u32 s2 = static_cast<u32>((r + 2) * 3);
            u32 c0 = (p >> s0) & 7U;
            u32 c2 = (p >> s2) & 7U;
            u32 take = c0 < c2 ? c0 : c2;
            if (take > 0U) {
                taatsu += static_cast<int>(take);
                p -= (take << s0) + (take << s2);
            }
        }
        return (chows << 4) | (taatsu & 0xF);
    };
    const int fwd = eval_dir(false);
    const int bwd = eval_dir(true);
    const int sf = 2 * (fwd >> 4) + (fwd & 0xF);
    const int sb = 2 * (bwd >> 4) + (bwd & 0xF);
    return (sf >= sb) ? fwd : bwd;
}

MAHCU_HD MAHCU_V73_INLINE int count_hand_omote_dora(
    const i8* hand37,
    const i8* omote_dora
) noexcept {
    int d = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        d += stage2b_detail::h37_face_cnt(hand37, f) * static_cast<int>(omote_dora[f]);
    }
    return d;
}

MAHCU_HD MAHCU_V73_INLINE int count_hand_aka(const i8* hand37, bool use_red_fives) noexcept {
    if (!use_red_fives) {
        return 0;
    }
    return static_cast<int>(hand37[34]) + static_cast<int>(hand37[35]) +
        static_cast<int>(hand37[36]);
}

MAHCU_HD MAHCU_V73_INLINE float dist_to_open_ready(u8 dist) noexcept {
    if (dist == 0U) {
        return 1.0F;
    }
    if (dist == 1U) {
        return 0.75F;
    }
    if (dist == 2U) {
        return 0.40F;
    }
    return 0.0F;
}

}  // namespace v73_detail

MAHCU_HD MAHCU_V73_INLINE YakuDist16V73 compute_yaku_dist16_v73(
    const i8* hand37,
    const u16* melds,
    int meld_count,
    bool is_concealed,
    const int* live_cnt,
    int round_wind,
    int seat_wind
) noexcept {
    YakuDist16V73 out{};
    const v73_detail::MeldSummaryV73 ms =
        v73_detail::summarize_melds_v73(melds, meld_count, round_wind, seat_wind, nullptr, false);
    const int mc = ms.mc;
    const int rw_f = 27 + (round_wind & 3);
    const int sw_f = 27 + (seat_wind & 3);
    auto is_yakuhai_face = [&](int f) noexcept -> bool {
        return f == 31 || f == 32 || f == 33 || f == rw_f || f == sw_f;
    };

    int total_h = 0;
    int c_out = 0;
    int c_simp = 0;
    int c_mid = 0;
    int c_honors = 0;
    int suit_c0 = 0;
    int suit_c1 = 0;
    int suit_c2 = 0;
    int live_tanyao = 0;
    int live_term_hon = 0;
    int live_s0 = 0;
    int live_s1 = 0;
    int live_s2 = 0;
    int live_hon = 0;
    int n3 = 0;
    int n2_live = 0;
    int n2_dead = 0;
    int n1_trip = 0;
    int n1_pair = 0;
    int n0_trip = 0;
    int n0_pair = 0;
    int pairs_ge2 = 0;
    int chiitoi_s1 = 0;
    int chiitoi_s0 = 0;
    int okinds = 0;
    int opairs = 0;
    bool all_orph_avail = true;
    int yak_min_need = 6;
    int locked_yak_hand = 0;
    bool has_non_yak_pair = false;
    bool has_non_yak_pair1 = false;
    u32 pack0 = 0U;
    u32 pack1 = 0U;
    u32 pack2 = 0U;
    u32 lmask0 = 0U;
    u32 lmask1 = 0U;
    u32 lmask2 = 0U;

    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37, f), 0, 4);
        const int lv = (live_cnt != nullptr) ? clamp_int(live_cnt[f], 0, 4) : (4 - c);
        const int cap = c + lv;
        total_h += c;

        if (is_tanyao_tile(f)) {
            c_simp += c;
            live_tanyao += cap;
        } else {
            c_out += c;
            live_term_hon += cap;
        }

        if (f < 27) {
            const int s = f / 9;
            const int r = f % 9;
            if (r >= 3 && r <= 5) {
                c_mid += c;
            }
            if (s == 0) {
                suit_c0 += c;
                live_s0 += cap;
                pack0 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask0 |= 1U << static_cast<u32>(r);
                }
            } else if (s == 1) {
                suit_c1 += c;
                live_s1 += cap;
                pack1 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask1 |= 1U << static_cast<u32>(r);
                }
            } else {
                suit_c2 += c;
                live_s2 += cap;
                pack2 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask2 |= 1U << static_cast<u32>(r);
                }
            }
        } else {
            c_honors += c;
            live_hon += cap;
        }

        if (c >= 3) {
            ++n3;
        } else if (c == 2) {
            if (lv >= 1) {
                ++n2_live;
            } else {
                ++n2_dead;
            }
        } else if (c == 1) {
            if (lv >= 2) {
                ++n1_trip;
            } else if (lv >= 1) {
                ++n1_pair;
            }
        } else {
            if (lv >= 3) {
                ++n0_trip;
            } else if (lv >= 2) {
                ++n0_pair;
            }
        }

        if (c >= 2) {
            ++pairs_ge2;
        } else if (c == 1 && lv >= 1) {
            ++chiitoi_s1;
        } else if (c == 0 && lv >= 2) {
            ++chiitoi_s0;
        }

        if (is_orphan_tile(f)) {
            if (c > 0) {
                ++okinds;
            }
            if (c >= 2) {
                ++opairs;
            }
            if (cap < 1) {
                all_orph_avail = false;
            }
        }

        if (is_yakuhai_face(f)) {
            if (c >= 3) {
                yak_min_need = 0;
                if (f >= 31) {
                    ++locked_yak_hand;
                } else {
                    if (f == rw_f) {
                        ++locked_yak_hand;
                    }
                    if (f == sw_f) {
                        ++locked_yak_hand;
                    }
                }
            } else if (cap >= 3) {
                const int need = 3 - c;
                if (need < yak_min_need) {
                    yak_min_need = need;
                }
            }
        } else {
            if (c >= 2) {
                has_non_yak_pair = true;
            } else if (c == 1 && lv >= 1) {
                has_non_yak_pair1 = true;
            }
        }
    }

    const int hand_13_target = 13 - 3 * mc;
    const bool is_14_tile = (total_h >= hand_13_target + 1);
    const int need_tiles_full = 14 - 3 * mc;
    auto adj_bad = [&](int bad) noexcept -> u8 {
        const int eb = (is_14_tile && bad > 0) ? (bad - 1) : bad;
        return static_cast<u8>(clamp_int(eb, 0, 6));
    };

    // [0] Yakuhai
    out.locked_yakuhai_han = static_cast<u8>(clamp_int(ms.yakuhai_han + locked_yak_hand, 0, 6));
    if (ms.yakuhai_han > 0) {
        out.yakuhai = 0U;
    } else if (mc < kMaxMelds) {
        out.yakuhai = static_cast<u8>(clamp_int(yak_min_need, 0, 6));
    } else {
        out.yakuhai = 6U;
    }

    // [1] Tanyao
    if (!ms.any_outside && live_tanyao >= need_tiles_full) {
        out.tanyao = adj_bad(c_out);
    } else {
        out.tanyao = 6U;
    }

    // [2] Pinfu (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        const int r0 = v73_detail::suit_pinfu_score(pack0, lmask0);
        const int r1 = v73_detail::suit_pinfu_score(pack1, lmask1);
        const int r2 = v73_detail::suit_pinfu_score(pack2, lmask2);
        const int chows = (r0 >> 4) + (r1 >> 4) + (r2 >> 4);
        const int raw_taatsu = (r0 & 0xF) + (r1 & 0xF) + (r2 & 0xF);
        const int need_s = clamp_int(4 - chows, 0, 4);
        const int used_t = raw_taatsu < need_s ? raw_taatsu : need_s;
        int sh_pf = 8 - 2 * chows - used_t - (has_non_yak_pair ? 1 : 0);
        if (!has_non_yak_pair && !has_non_yak_pair1) {
            ++sh_pf;
        }
        out.pinfu = static_cast<u8>(clamp_int(sh_pf, 0, 6));
    }

    // [3] Iipeikou / Ryanpeikou (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        int best_ii = 6;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r <= 6; ++r) {
                const int f0 = s * 9 + r;
                const int c0 = stage2b_detail::h37_face_cnt(hand37, f0);
                const int c1 = stage2b_detail::h37_face_cnt(hand37, f0 + 1);
                const int c2 = stage2b_detail::h37_face_cnt(hand37, f0 + 2);
                const int lv0 = (live_cnt != nullptr) ? live_cnt[f0] : (4 - c0);
                const int lv1 = (live_cnt != nullptr) ? live_cnt[f0 + 1] : (4 - c1);
                const int lv2 = (live_cnt != nullptr) ? live_cnt[f0 + 2] : (4 - c2);
                if (c0 + lv0 < 2 || c1 + lv1 < 2 || c2 + lv2 < 2) {
                    continue;
                }
                const int d =
                    (c0 < 2 ? (2 - c0) : 0) + (c1 < 2 ? (2 - c1) : 0) + (c2 < 2 ? (2 - c2) : 0);
                if (d < best_ii) {
                    best_ii = d;
                }
            }
        }
        out.iipeikou = static_cast<u8>(clamp_int(best_ii, 0, 6));
    }

    // [4] Toitoi (open-valid if no Chi melds)
    if (!ms.has_chi) {
        const int need_trips = clamp_int(4 - mc, 0, 4);
        const int avail_trips = n3 + n2_live + n1_trip + n0_trip;
        const int avail_pairs = avail_trips + n2_dead + n1_pair + n0_pair;
        if (avail_trips >= need_trips && avail_pairs >= need_trips + 1) {
            int rem = need_trips;
            int cost = 0;
            const int u3 = rem < n3 ? rem : n3;
            rem -= u3;
            const int u2l = rem < n2_live ? rem : n2_live;
            rem -= u2l;
            cost += u2l;
            const int u1t = rem < n1_trip ? rem : n1_trip;
            rem -= u1t;
            cost += 2 * u1t;
            const int u0t = rem < n0_trip ? rem : n0_trip;
            rem -= u0t;
            cost += 3 * u0t;
            const int left_pair0 = (n3 - u3) + (n2_live - u2l) + n2_dead;
            const int left_pair1 = (n1_trip - u1t) + n1_pair;
            if (left_pair0 > 0) {
                // Pair already available at cost 0.
            } else if (left_pair1 > 0) {
                cost += 1;
            } else {
                cost += 2;
            }
            const int sh_tt = (cost > 0) ? (cost - 1) : 0;
            out.toitoi = static_cast<u8>(clamp_int(sh_tt, 0, 6));
        }
    }

    // [5] Sanankou (open-valid when open_melds <= 1)
    if (ms.open_melds <= 1) {
        const int need_ct = clamp_int(3 - ms.closed_kans, 0, 3);
        const int avail_ct = n3 + n2_live + n1_trip + n0_trip;
        if (avail_ct >= need_ct) {
            int rem = need_ct;
            int cost = 0;
            const int u3 = rem < n3 ? rem : n3;
            rem -= u3;
            const int u2l = rem < n2_live ? rem : n2_live;
            rem -= u2l;
            cost += u2l;
            const int u1t = rem < n1_trip ? rem : n1_trip;
            rem -= u1t;
            cost += 2 * u1t;
            const int u0t = rem < n0_trip ? rem : n0_trip;
            rem -= u0t;
            cost += 3 * u0t;
            out.sanankou = static_cast<u8>(clamp_int(cost, 0, 6));
        }
    }

    // [6] Sanshoku Doujun (open-valid)
    {
        int best_ss = 6;
        for (int r = 0; r <= 6; ++r) {
            const u32 rbit = 1U << static_cast<u32>(r);
            const bool m0 = (ms.chi_lo_m & rbit) != 0U;
            const bool m1 = (ms.chi_lo_p & rbit) != 0U;
            const bool m2 = (ms.chi_lo_s & rbit) != 0U;
            const int matched = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0);
            if (mc - matched > 1) {
                continue;
            }
            int miss = 0;
            bool ok = true;
            for (int s = 0; s < 3; ++s) {
                if ((s == 0 && m0) || (s == 1 && m1) || (s == 2 && m2)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + r + k;
                    const int cf = stage2b_detail::h37_face_cnt(hand37, f);
                    const int lv = (live_cnt != nullptr) ? live_cnt[f] : (4 - cf);
                    if (cf + lv <= 0) {
                        ok = false;
                        break;
                    }
                    if (cf <= 0) {
                        ++miss;
                    }
                }
                if (!ok) {
                    break;
                }
            }
            if (ok && miss < best_ss) {
                best_ss = miss;
            }
        }
        out.sanshoku = static_cast<u8>(clamp_int(best_ss, 0, 6));
    }

    // [7] Ittsu (123 + 456 + 789 in one suit, open-valid)
    {
        int best_it = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 cm = (s == 0) ? ms.chi_lo_m : ((s == 1) ? ms.chi_lo_p : ms.chi_lo_s);
            const bool b0 = (cm & (1U << 0U)) != 0U;
            const bool b1 = (cm & (1U << 3U)) != 0U;
            const bool b2 = (cm & (1U << 6U)) != 0U;
            const int matched = (b0 ? 1 : 0) + (b1 ? 1 : 0) + (b2 ? 1 : 0);
            if (mc - matched > 1) {
                continue;
            }
            int miss = 0;
            bool ok = true;
            for (int blk = 0; blk < 3; ++blk) {
                if ((blk == 0 && b0) || (blk == 1 && b1) || (blk == 2 && b2)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + blk * 3 + k;
                    const int cf = stage2b_detail::h37_face_cnt(hand37, f);
                    const int lv = (live_cnt != nullptr) ? live_cnt[f] : (4 - cf);
                    if (cf + lv <= 0) {
                        ok = false;
                        break;
                    }
                    if (cf <= 0) {
                        ++miss;
                    }
                }
                if (!ok) {
                    break;
                }
            }
            if (ok && miss < best_it) {
                best_it = miss;
            }
        }
        out.ittsu = static_cast<u8>(clamp_int(best_it, 0, 6));
    }

    // [8] Chanta & [9] Junchan (open-valid when all melds have terminals/honors)
    if (ms.all_outside) {
        int bad_edge = c_mid;
        const int rem_sets = clamp_int(4 - mc, 0, 4);
        for (int s = 0; s < 3; ++s) {
            const int b = s * 9;
            const int h0 = stage2b_detail::h37_face_cnt(hand37, b + 0);
            const int h1 = stage2b_detail::h37_face_cnt(hand37, b + 1);
            const int h2 = stage2b_detail::h37_face_cnt(hand37, b + 2);
            const int lv0 = (live_cnt != nullptr) ? live_cnt[b + 0] : (4 - h0);
            const int need_lo = h1 > h2 ? h1 : h2;
            if (need_lo > 0) {
                const int feas = (h0 + lv0) < rem_sets ? (h0 + lv0) : rem_sets;
                const int k_use = need_lo < feas ? need_lo : feas;
                bad_edge += (h1 > feas ? (h1 - feas) : 0) + (h2 > feas ? (h2 - feas) : 0) +
                    (k_use > h0 ? (k_use - h0) : 0);
            }
            const int h6 = stage2b_detail::h37_face_cnt(hand37, b + 6);
            const int h7 = stage2b_detail::h37_face_cnt(hand37, b + 7);
            const int h8 = stage2b_detail::h37_face_cnt(hand37, b + 8);
            const int lv8 = (live_cnt != nullptr) ? live_cnt[b + 8] : (4 - h8);
            const int need_hi = h6 > h7 ? h6 : h7;
            if (need_hi > 0) {
                const int feas = (h8 + lv8) < rem_sets ? (h8 + lv8) : rem_sets;
                const int k_use = need_hi < feas ? need_hi : feas;
                bad_edge += (h6 > feas ? (h6 - feas) : 0) + (h7 > feas ? (h7 - feas) : 0) +
                    (k_use > h8 ? (k_use - h8) : 0);
            }
        }
        out.chanta = adj_bad(bad_edge);
        if (!ms.has_honor) {
            out.junchan = adj_bad(bad_edge + c_honors);
        }
    }

    // [10] Honroutou (open-valid if all melds are terminal/honor Pon/Kan)
    if (ms.all_term_or_honor && live_term_hon >= need_tiles_full) {
        out.honroutou = adj_bad(c_simp);
    }

    // [11] Honitsu & [12] Chinitsu (open-valid)
    {
        int best_hon = 6;
        int best_chi = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const int sc_s = (s == 0) ? suit_c0 : ((s == 1) ? suit_c1 : suit_c2);
            const int ls_s = (s == 0) ? live_s0 : ((s == 1) ? live_s1 : live_s2);
            const int other_suited = (suit_c0 + suit_c1 + suit_c2) - sc_s;
            if (ls_s + live_hon >= need_tiles_full) {
                const int dh = static_cast<int>(adj_bad(other_suited));
                if (dh < best_hon) {
                    best_hon = dh;
                }
            }
            if (!ms.has_honor && ls_s >= need_tiles_full) {
                const int dc = static_cast<int>(adj_bad(other_suited + c_honors));
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        out.honitsu = static_cast<u8>(best_hon);
        out.chinitsu = static_cast<u8>(best_chi);
    }

    // [13] Chiitoitsu (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        const int need_p = clamp_int(7 - pairs_ge2, 0, 7);
        if (chiitoi_s1 + chiitoi_s0 >= need_p) {
            const int u1 = need_p < chiitoi_s1 ? need_p : chiitoi_s1;
            const int u0 = need_p - u1;
            const int cost = u1 + 2 * u0;
            const int sh_ct = (cost > 0) ? (cost - 1) : 0;
            out.chiitoi = static_cast<u8>(clamp_int(sh_ct, 0, 6));
        }
    }

    // [14] Shousangen / Daisangen (open-valid)
    {
        const int dm0 = (ms.dragon_mask & 1U) != 0U ? 1 : 0;
        const int dm1 = (ms.dragon_mask & 2U) != 0U ? 1 : 0;
        const int dm2 = (ms.dragon_mask & 4U) != 0U ? 1 : 0;
        const int d_melds = dm0 + dm1 + dm2;
        if (mc - d_melds <= 2) {
            const int hc0 = stage2b_detail::h37_face_cnt(hand37, 31);
            const int hc1 = stage2b_detail::h37_face_cnt(hand37, 32);
            const int hc2 = stage2b_detail::h37_face_cnt(hand37, 33);
            const int lv0 = (live_cnt != nullptr) ? live_cnt[31] : (4 - hc0);
            const int lv1 = (live_cnt != nullptr) ? live_cnt[32] : (4 - hc1);
            const int lv2 = (live_cnt != nullptr) ? live_cnt[33] : (4 - hc2);
            int best_sg = 6;
            for (int pair_d = 0; pair_d < 3; ++pair_d) {
                int need = 0;
                bool ok = true;
                for (int d = 0; d < 3; ++d) {
                    const int has_m = (d == 0) ? dm0 : ((d == 1) ? dm1 : dm2);
                    if (has_m != 0) {
                        continue;
                    }
                    const int req = (d == pair_d) ? 2 : 3;
                    const int hc = (d == 0) ? hc0 : ((d == 1) ? hc1 : hc2);
                    const int lv = (d == 0) ? lv0 : ((d == 1) ? lv1 : lv2);
                    if (hc + lv < req) {
                        ok = false;
                        break;
                    }
                    if (hc < req) {
                        need += (req - hc);
                    }
                }
                if (ok && need < best_sg) {
                    best_sg = need;
                }
            }
            out.shousangen = static_cast<u8>(clamp_int(best_sg, 0, 6));
        }
    }

    // [15] Kokushi / Yakuman proximity (min over Kokushi, Daisangen, Suuankou, Tsuuiisou)
    {
        int best_yk = 6;
        if (is_concealed && mc == 0 && all_orph_avail) {
            const int d_kok = 13 - okinds - (opairs > 0 ? 1 : 0);
            if (d_kok < best_yk) {
                best_yk = d_kok;
            }
        }
        // Daisangen
        const int dm0 = (ms.dragon_mask & 1U) != 0U ? 1 : 0;
        const int dm1 = (ms.dragon_mask & 2U) != 0U ? 1 : 0;
        const int dm2 = (ms.dragon_mask & 4U) != 0U ? 1 : 0;
        if (mc - (dm0 + dm1 + dm2) <= 1) {
            int need_ds = 0;
            bool ok_ds = true;
            for (int d = 0; d < 3; ++d) {
                if (((ms.dragon_mask >> static_cast<u32>(d)) & 1U) != 0U) {
                    continue;
                }
                const int hc = stage2b_detail::h37_face_cnt(hand37, 31 + d);
                const int lv = (live_cnt != nullptr) ? live_cnt[31 + d] : (4 - hc);
                if (hc + lv < 3) {
                    ok_ds = false;
                    break;
                }
                if (hc < 3) {
                    need_ds += (3 - hc);
                }
            }
            if (ok_ds && need_ds < best_yk) {
                best_yk = need_ds;
            }
        }
        // Suuankou
        if (ms.open_melds == 0) {
            const int need_sa = clamp_int(4 - ms.closed_kans, 0, 4);
            if (n3 + n2_live + n1_trip + n0_trip >= need_sa) {
                int rem = need_sa;
                int cost = 0;
                const int u3 = rem < n3 ? rem : n3;
                rem -= u3;
                const int u2l = rem < n2_live ? rem : n2_live;
                rem -= u2l;
                cost += u2l;
                const int u1t = rem < n1_trip ? rem : n1_trip;
                rem -= u1t;
                cost += 2 * u1t;
                cost += 3 * rem;
                if (cost < best_yk) {
                    best_yk = cost;
                }
            }
        }
        // Tsuuiisou
        if (ms.all_honors && live_hon >= need_tiles_full) {
            const int d_ts = static_cast<int>(adj_bad(suit_c0 + suit_c1 + suit_c2));
            if (d_ts < best_yk) {
                best_yk = d_ts;
            }
        }
        out.kokushi_yakuman = static_cast<u8>(clamp_int(best_yk, 0, 6));
    }

    return out;
}

// O(1) table-backed winning-hand shanten clamp for YakuDist16V73 (Wave-3 Audit #3, <100 cycles,
// STACK: 0): eliminates the disconnected-simples bad-tile bug where 14 disconnected simples gave
// tanyao=0 and open_yaku_readiness=1.0, while keeping raw compute_yaku_dist16_v73 backwards-compat.
MAHCU_HD MAHCU_V73_INLINE void clamp_yaku_dist_to_shanten_v73(
    YakuDist16V73& yd,
    const Tables& tables,
    const i8* hand37,
    const u16* melds,
    int meld_count,
    int base_sh
) noexcept {
    const int mc = clamp_int(meld_count, 0, kMaxMelds);
    const int tsets = clamp_int(4 - mc, 0, 4);
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int t0 = 0;
    int t1 = 0;
    int t2 = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37, f), 0, 4);
        if (c <= 0) {
            continue;
        }
        if (f < 9) {
            const int pw = c * pow5(f);
            c0 += pw;
            if (f >= 1 && f <= 7) {
                t0 += pw;
            }
        } else if (f < 18) {
            const int r = f - 9;
            const int pw = c * pow5(r);
            c1 += pw;
            if (r >= 1 && r <= 7) {
                t1 += pw;
            }
        } else if (f < 27) {
            const int r = f - 18;
            const int pw = c * pow5(r);
            c2 += pw;
            if (r >= 1 && r <= 7) {
                t2 += pw;
            }
        } else {
            c3 += c * pow5(f - 27 + 2);
        }
    }
    const auto dp0 = stage2b_detail::unpack_dp32(shanten_word(tables, c0));
    const auto dp1 = stage2b_detail::unpack_dp32(shanten_word(tables, c1));
    const auto dp2 = stage2b_detail::unpack_dp32(shanten_word(tables, c2));
    const auto dp3 = stage2b_detail::unpack_dp32(shanten_word(tables, c3));

    int eff_sh = base_sh;
    if (eff_sh < 0) {
        const auto dp01 = stage2b_detail::merge_dp32(dp0, dp1);
        const auto dp23 = stage2b_detail::merge_dp32(dp2, dp3);
        eff_sh = stage2b_detail::combine_dp32(dp01, dp23, tsets) - 1;
    }
    const u8 sh_floor = static_cast<u8>(clamp_int(eff_sh, 0, 6));

    auto raise_to = [](u8& field, u8 floor_v) noexcept {
        if (field < 6U && floor_v > field) {
            field = floor_v;
        }
    };

    // Exact O(1) Tanyao winning-hand distance via terminal-stripped suit codes (3 table lookups).
    if (yd.tanyao < 6U) {
        const auto dt0 = stage2b_detail::unpack_dp32(shanten_word(tables, t0));
        const auto dt1 = stage2b_detail::unpack_dp32(shanten_word(tables, t1));
        const auto dt2 = stage2b_detail::unpack_dp32(shanten_word(tables, t2));
        const int d_tan =
            stage2b_detail::combine_dp32(stage2b_detail::merge_dp32(dt0, dt1), dt2, tsets) - 1;
        raise_to(yd.tanyao, static_cast<u8>(clamp_int(d_tan, 0, 6)));
    }

    // Exact O(1) Honitsu & Chinitsu winning-hand distance across valid single-suit masks.
    if (yd.honitsu < 6U || yd.chinitsu < 6U) {
        const v73_detail::MeldSummaryV73 ms =
            v73_detail::summarize_melds_v73(melds, mc, 0, 0, nullptr, false);
        int best_hon = 6;
        int best_chi = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const auto& dps = (s == 0) ? dp0 : ((s == 1) ? dp1 : dp2);
            const int dh = stage2b_detail::combine_dp32(dps, dp3, tsets) - 1;
            if (dh < best_hon) {
                best_hon = dh;
            }
            if (!ms.has_honor) {
                const int dc =
                    static_cast<int>((dps.w1 >> static_cast<u32>(tsets * 6)) & 0x3FU) - 1;
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        raise_to(yd.honitsu, static_cast<u8>(clamp_int(best_hon, 0, 6)));
        raise_to(yd.chinitsu, static_cast<u8>(clamp_int(best_chi, 0, 6)));
    }

    // Floor whole-hand bad-tile families by overall winning-hand shanten (preserving 6U).
    // Subset yaku (yakuhai, ittsu, sanshoku, iipeikou, sanankou, shousangen) remain untouched so
    // an already-locked Yakuhai Pon or Ittsu on a 3-shanten hand still reports open_yaku_readiness=1.
    raise_to(yd.chanta, sh_floor);
    raise_to(yd.junchan, sh_floor);
    raise_to(yd.honroutou, sh_floor);
}

MAHCU_HD MAHCU_V73_INLINE float open_yaku_readiness_v73(const YakuDist16V73& d) noexcept {
    u8 best = d.yakuhai;
    if (d.tanyao < best) {
        best = d.tanyao;
    }
    if (d.toitoi < best) {
        best = d.toitoi;
    }
    if (d.sanankou < best) {
        best = d.sanankou;
    }
    if (d.sanshoku < best) {
        best = d.sanshoku;
    }
    if (d.ittsu < best) {
        best = d.ittsu;
    }
    if (d.chanta < best) {
        best = d.chanta;
    }
    if (d.junchan < best) {
        best = d.junchan;
    }
    if (d.honroutou < best) {
        best = d.honroutou;
    }
    if (d.honitsu < best) {
        best = d.honitsu;
    }
    if (d.chinitsu < best) {
        best = d.chinitsu;
    }
    if (d.shousangen < best) {
        best = d.shousangen;
    }
    return v73_detail::dist_to_open_ready(best);
}

MAHCU_HD MAHCU_V73_INLINE float menzen_yaku_readiness_v73(const YakuDist16V73& d) noexcept {
    float r = open_yaku_readiness_v73(d);
    const float r_pf = v73_detail::dist_to_open_ready(d.pinfu);
    const float r_ii = v73_detail::dist_to_open_ready(d.iipeikou);
    const float r_ct = v73_detail::dist_to_open_ready(d.chiitoi);
    const float r_kk = v73_detail::dist_to_open_ready(d.kokushi_yakuman);
    if (r_pf > r) {
        r = r_pf;
    }
    if (r_ii > r) {
        r = r_ii;
    }
    if (r_ct > r) {
        r = r_ct;
    }
    if (r_kk > r) {
        r = r_kk;
    }
    return r;
}

MAHCU_HD MAHCU_V73_INLINE int locked_yaku_han_v73(
    const YakuDist16V73& d,
    bool is_concealed
) noexcept {
    int han = static_cast<int>(d.locked_yakuhai_han);
    if (d.tanyao == 0U) {
        han += 1;
    }
    if (d.chinitsu == 0U) {
        han += is_concealed ? 6 : 5;
    } else if (d.honitsu == 0U) {
        han += is_concealed ? 3 : 2;
    }
    if (d.toitoi == 0U) {
        han += 2;
    }
    if (d.sanankou == 0U) {
        han += 2;
    }
    if (d.honroutou == 0U) {
        han += 2;
    } else if (d.junchan == 0U) {
        han += is_concealed ? 3 : 2;
    } else if (d.chanta == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.sanshoku == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.ittsu == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.shousangen == 0U) {
        han += 2;
    }
    if (is_concealed) {
        if (d.pinfu == 0U) {
            han += 1;
        }
        if (d.iipeikou == 0U) {
            han += 1;
        }
        if (d.chiitoi == 0U && han < 2) {
            han = 2;
        }
    }
    return han;
}

MAHCU_HD MAHCU_V73_INLINE int best_likely_yaku_han_v73(
    const YakuDist16V73& d,
    bool is_concealed
) noexcept {
    const int locked = locked_yaku_han_v73(d, is_concealed);
    if (locked > 0) {
        return locked;
    }
    int best = 0;
    auto consider = [&](u8 dist, int h) noexcept {
        if (dist <= 2U && h > best) {
            best = h;
        }
    };
    consider(d.yakuhai, 1);
    consider(d.tanyao, 1);
    consider(d.toitoi, 2);
    consider(d.sanankou, 2);
    consider(d.sanshoku, is_concealed ? 2 : 1);
    consider(d.ittsu, is_concealed ? 2 : 1);
    consider(d.chanta, is_concealed ? 2 : 1);
    consider(d.junchan, is_concealed ? 3 : 2);
    consider(d.honroutou, 2);
    consider(d.honitsu, is_concealed ? 3 : 2);
    consider(d.chinitsu, is_concealed ? 6 : 5);
    consider(d.shousangen, 4);
    if (is_concealed) {
        consider(d.pinfu, 1);
        consider(d.iipeikou, 1);
        consider(d.chiitoi, 2);
    }
    return best;
}

// Section 1.3 unconditional signed EV(Riichi) - EV(Dama) with zero leakage and both signs.
MAHCU_HD MAHCU_V73_INLINE DamaRiichiEvV73Out compute_v73_dama_riichi_ev(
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
    const DamaScoreCtxV72& sctx,
    int hero_draws_left,
    bool is_furiten_after,
    int n_opp_threat,
    bool unit_yaku_weight = false
) noexcept {
    DamaRiichiEvV73Out out{};
    if (wait_mask_34 == 0ULL) {
        return out;
    }

    const int hero = sctx.actor & 3;
    const int dlr = sctx.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(sctx.init_wind);
    const std::int32_t b0 = sctx.scores_pts[0];
    const std::int32_t b1 = sctx.scores_pts[1];
    const std::int32_t b2 = sctx.scores_pts[2];
    const std::int32_t b3 = sctx.scores_pts[3];
    const int pre_rank = agari_compute_rank(b0, b1, b2, b3, iw_pack, hero);
    const std::int32_t kyo_pts = static_cast<std::int32_t>(sctx.kyotaku) * 1000;
    const std::int32_t honba_ron = static_cast<std::int32_t>(sctx.honba) * 300;
    const std::int32_t honba_tsumo = static_cast<std::int32_t>(sctx.honba) * 100;
    const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
    const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
    const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
    const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
    const std::int32_t r_kyo_pts = kyo_pts + 1000;
    const int rank_after_dep =
        is_concealed ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
    const bool kiriage = sctx.cert_rules.kiriage_mangan;

    auto u_win = [](float g_rk, float pts) noexcept -> float {
        const float p_norm =
            v72_clamp_f32(stage2b_detail::fmul_rn(pts, 1.0F / 16000.0F), 0.0F, 2.0F);
        return stage2b_detail::fadd_rn(
            stage2b_detail::fmul_rn(0.65F, g_rk),
            stage2b_detail::fmul_rn(0.35F, p_norm)
        );
    };

    float sum_lw_all = 0.0F;
    float sum_lw_yaku = 0.0F;
    int live_waits_total = 0;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;
    float sum_dama_ron_pts = 0.0F;
    float sum_rii_ron_pts = 0.0F;
    float sum_d_ron_rk = 0.0F;
    float sum_r_ron_rk = 0.0F;
    float sum_u_tsumo_d = 0.0F;
    float sum_u_ron_d = 0.0F;
    float sum_u_tsumo_r = 0.0F;
    float sum_u_ron_r = 0.0F;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
        const int w = stage2b_detail::ctz64(rem);
        rem &= (rem - 1ULL);
        const int raw_lw_i = (live_cnt != nullptr) ? clamp_int(live_cnt[w], 0, 4) : 1;
        const int lw_i = unit_yaku_weight ? 1 : raw_lw_i;
        live_waits_total += raw_lw_i;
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
        const int safe_fu = is_yk ? 0 : ((yv.fu >= 20) ? yv.fu : 20);
        sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);

        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
            sum_dama_han_w =
                stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));

            const int dr_bp = is_yk ? (8000 * yv.fan) : yaku_score(yv.fan, safe_fu, kiriage);
            const float dr_rk = stage2b_detail::ron_avg_rank_gain(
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
                kyo_pts
            );
            const float dr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(dr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_dama_ron_pts =
                stage2b_detail::fadd_rn(sum_dama_ron_pts, stage2b_detail::fmul_rn(lw, dr_pts));
            sum_d_ron_rk =
                stage2b_detail::fadd_rn(sum_d_ron_rk, stage2b_detail::fmul_rn(lw, dr_rk));
            sum_u_ron_d = stage2b_detail::fadd_rn(
                sum_u_ron_d,
                stage2b_detail::fmul_rn(lw, u_win(dr_rk, dr_pts))
            );
        }

        const bool dama_tsumo_valid = yv.has_yaku || is_concealed;
        if (dama_tsumo_valid) {
            const int dt_han = is_yk ? yv.fan : (yv.fan + (is_concealed ? 1 : 0));
            const int dt_fu = is_yk ? 0 : ((is_concealed && yv.fu == 30) ? 20 : safe_fu);
            const int dt_bp = is_yk ? (8000 * dt_han) : yaku_score(dt_han, dt_fu, kiriage);
            float dt_rk = 0.0F;
            bool d_e = false;
            bool d_4 = false;
            stage2b_detail::tsumo_eval(
                b0,
                b1,
                b2,
                b3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                dt_bp,
                honba_tsumo,
                kyo_pts,
                sctx.cert_rules,
                dt_rk,
                d_e,
                d_4
            );
            const float dt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(dt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_d = stage2b_detail::fadd_rn(
                sum_u_tsumo_d,
                stage2b_detail::fmul_rn(lw, u_win(dt_rk, dt_pts))
            );
        }

        if (is_concealed) {
            const int rr_han = is_yk ? yv.fan : (yv.fan + 1);
            const float r_han_f = is_yk ? 13.0F : static_cast<float>(rr_han);
            sum_riichi_han_w =
                stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han_f));

            const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
            const float rr_rk = stage2b_detail::ron_avg_rank_gain(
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
                r_kyo_pts
            );
            // Net hero win pts on Riichi Ron (hero's own 1000 deposit is returned, not net gain).
            const float rr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(rr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_rii_ron_pts =
                stage2b_detail::fadd_rn(sum_rii_ron_pts, stage2b_detail::fmul_rn(lw, rr_pts));
            sum_r_ron_rk =
                stage2b_detail::fadd_rn(sum_r_ron_rk, stage2b_detail::fmul_rn(lw, rr_rk));
            sum_u_ron_r = stage2b_detail::fadd_rn(
                sum_u_ron_r,
                stage2b_detail::fmul_rn(lw, u_win(rr_rk, rr_pts))
            );

            const int rt_han = is_yk ? yv.fan : (yv.fan + 2);
            const int rt_fu = is_yk ? 0 : ((yv.fu == 30) ? 20 : safe_fu);
            const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
            float rt_rk = 0.0F;
            bool r_e = false;
            bool r_4 = false;
            stage2b_detail::tsumo_eval(
                r0,
                r1,
                r2,
                r3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                rt_bp,
                honba_tsumo,
                r_kyo_pts,
                sctx.cert_rules,
                rt_rk,
                r_e,
                r_4
            );
            const float rt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(rt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_r = stage2b_detail::fadd_rn(
                sum_u_tsumo_r,
                stage2b_detail::fmul_rn(lw, u_win(rt_rk, rt_pts))
            );
        }
    }

    out.live_waits_total = live_waits_total;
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
        out.dama_exp_win_pts = stage2b_detail::fdiv_rn(sum_dama_ron_pts, sum_lw_all);
        out.dama_ron_rank_gain =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_rk, sum_lw_all), -1.0F, 1.0F);
        if (is_concealed) {
            out.riichi_han_live_avg = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                    0.125F
                ),
                0.0F,
                1.5F
            );
            out.riichi_exp_win_pts = stage2b_detail::fdiv_rn(sum_rii_ron_pts, sum_lw_all);
            out.riichi_ron_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_r_ron_rk, sum_lw_all), -1.0F, 1.0F);
        }

        const int u_tot = sctx.unseen_total > 1 ? sctx.unseen_total : 1;
        const int dh = hero_draws_left > 1 ? hero_draws_left : 1;
        const float p1 = v72_clamp_f32(
            stage2b_detail::fdiv_rn(
                static_cast<float>(live_waits_total),
                static_cast<float>(u_tot)
            ),
            0.0F,
            1.0F
        );
        const float p_tsumo =
            v72_clamp_f32(1.0F - v73_detail::pow_f32_int(1.0F - p1, dh), 0.0F, 1.0F);
        const float p_ron_d = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * out.dama_yaku_live_frac *
                      (1.0F - v73_detail::pow_f32_int(1.0F - 0.45F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_ron_r = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * (1.0F - v73_detail::pow_f32_int(1.0F - 0.20F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_win_d = v72_clamp_f32(p_tsumo + p_ron_d, 0.0F, 1.0F);
        const float p_win_r = v72_clamp_f32(p_tsumo + p_ron_r, 0.0F, 1.0F);

        out.p_tsumo = p_tsumo;
        out.p_ron_d = p_ron_d;
        out.p_ron_r = p_ron_r;
        out.p_win_d = p_win_d;
        out.p_win_r = p_win_r;

        const float u_ts_d = stage2b_detail::fdiv_rn(sum_u_tsumo_d, sum_lw_all);
        const float u_rn_d =
            (sum_lw_yaku > 0.0F) ? stage2b_detail::fdiv_rn(sum_u_ron_d, sum_lw_yaku) : 0.0F;
        out.ev_dama = p_tsumo * u_ts_d + p_ron_d * u_rn_d;

        if (is_concealed) {
            const float u_ts_r = stage2b_detail::fdiv_rn(sum_u_tsumo_r, sum_lw_all);
            const float u_rn_r = stage2b_detail::fdiv_rn(sum_u_ron_r, sum_lw_all);
            const float stick_rk_pen =
                stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F);
            const float c_stick = 0.65F * stick_rk_pen + 0.35F * (1000.0F / 16000.0F) +
                ((pre_rank == 0 && sctx.round_num >= 6) ? 0.08F : 0.0F);
            const float c_lock = 0.12F * static_cast<float>(n_opp_threat > 0 ? 1 : 0) *
                (0.5F + ((pre_rank <= 1) ? 0.5F : 0.0F));
            out.ev_rii =
                p_tsumo * u_ts_r + p_ron_r * u_rn_r - (1.0F - p_win_r) * (c_stick + c_lock);
            out.delta_ev_rii_minus_dama = v72_clamp_f32(out.ev_rii - out.ev_dama, -1.0F, 1.0F);
        }
    }
    return out;
}

// Evaluates exact post-action 13-equivalent state (hand + melds) for any single legal candidate
// action_id, populating all 16 cand_feat columns (Section 1.2).
// Caller supplies scratch arrays hand37_scratch[37] and melds_scratch[4] (restored in place).
MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out compute_v73_cand_feat_for_action(
    const Tables& tables,
    const CandFeatV73Ctx& ctx,
    int action_id,
    int desc_kind,
    int desc_pri_face,
    int desc_pri_red,
    i8* hand37_scratch,
    const u16* cur_melds,
    u16* melds_scratch,
    const int* live_cnt,
    const i8* omote_dora,
    const float* max_danger_1meld_34,
    const ShantenOutV71& sh,
    const DamaRiichiEvV73Out* disc_ev_by_face,
    const YakuDist16V73* post_disc_dist_by_face,
    const u8* post_disc_dist_valid
) noexcept {
    CandFeatV73Out out{};
    const int hero = ctx.sctx.actor & 3;
    const int dlr = ctx.sctx.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(ctx.sctx.init_wind);
    const int pre_rank = agari_compute_rank(
        ctx.sctx.scores_pts[0],
        ctx.sctx.scores_pts[1],
        ctx.sctx.scores_pts[2],
        ctx.sctx.scores_pts[3],
        iw_pack,
        hero
    );
    const bool kiriage = ctx.sctx.cert_rules.kiriage_mangan;
    const std::int32_t kyo_pts = static_cast<std::int32_t>(ctx.sctx.kyotaku) * 1000;
    const std::int32_t honba_ron = static_cast<std::int32_t>(ctx.sctx.honba) * 300;
    const bool can_rii_eventually =
        (ctx.sctx.live_wall >= kMinLiveDrawsForRiichi && ctx.sctx.scores_pts[hero] >= 1000);

    auto safety_of = [&](int df) noexcept -> float {
        if (df < 0 || df >= kTileTypes || max_danger_1meld_34 == nullptr) {
            return 1.0F;
        }
        return v72_clamp_f32(1.0F - max_danger_1meld_34[df], 0.0F, 1.0F);
    };

    auto est_rank_swing = [&](int bp, bool pay_riichi_stick) noexcept -> float {
        if (bp <= 0) {
            return 0.0F;
        }
        const std::int32_t dep = pay_riichi_stick ? 1000 : 0;
        return v72_clamp_f32(
            stage2b_detail::ron_avg_rank_gain(
                ctx.sctx.scores_pts[0] - ((hero == 0) ? dep : 0),
                ctx.sctx.scores_pts[1] - ((hero == 1) ? dep : 0),
                ctx.sctx.scores_pts[2] - ((hero == 2) ? dep : 0),
                ctx.sctx.scores_pts[3] - ((hero == 3) ? dep : 0),
                iw_pack,
                hero,
                hero_is_dlr,
                pre_rank,
                bp,
                honba_ron,
                kyo_pts + dep
            ),
            -1.0F,
            1.0F
        );
    };

    // 1. Ron / Tsumo
    if (action_id == kActionRon || action_id == kActionTsumo ||
        desc_kind == token_wire_detail::kKindRon || desc_kind == token_wire_detail::kKindTsumo) {
        const auto ms = v73_detail::summarize_melds_v73(
            cur_melds,
            ctx.actor_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        int post_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
        int post_aka = v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
        if (action_id == kActionRon && ctx.target >= 0 && ctx.target < kTileTypesWithRed) {
            post_dora += static_cast<int>(omote_dora[to_tile_type(ctx.target)]);
            if (ctx.use_red_fives && is_red_tile(ctx.target)) {
                ++post_aka;
            }
        }
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.c0_shanten = 8.0F / 7.0F;
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh + 1) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = 0.0F;
        out.c3_d_uk = 0.0F;
        out.c4_yaku_ready_all = 1.0F;
        out.c5_han_min = ctx.offered_win.seat34_112_han_norm;
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c8_exp_win_pts = ctx.offered_win.seat34_113_pts_norm;
        out.c9_waits = 0.0F;
        out.c10_furiten = 0.0F;
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        if (ctx.offered_win.match38_114_is_cert_bottom > 0.5F) {
            out.c13_reversal_tier = -1.0F;
        } else if (ctx.offered_win.match38_115_wins_1st > 0.5F) {
            out.c13_reversal_tier = 1.0F;
        } else {
            out.c13_reversal_tier = ctx.offered_win.seat34_115_rank_gain;
        }
        out.c14_red5_call = 0.0F;
        out.c15_signed_dama_vs_rii_ev = 0.0F;
        return out;
    }

    // 2. Kyuushu
    if (action_id == kActionKyuushu || desc_kind == token_wire_detail::kKindAbortNineTerminals) {
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - ctx.base_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = 0.0F;
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = 1.0F;
        return out;
    }

    // 3. Pass
    if (action_id == kActionPass || desc_kind == token_wire_detail::kKindPass) {
        const auto ms = v73_detail::summarize_melds_v73(
            cur_melds,
            ctx.actor_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        const int post_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
        const int post_aka =
            v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;

        const int post_sh = ctx.base_sh;
        const int post_uk = ctx.base_uk;
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = 0.0F;
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk = 0.0F;
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;

        int est_bp = 0;
        if (post_sh <= 0) {
            const u64 wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
            const bool is_fur = ((wm & ctx.own_river_mask) != 0ULL) || ctx.permanent_pass_furiten;
            const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                ctx.actor_concealed,
                wm,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives,
                ctx.single_double_yakuman,
                ctx.sctx,
                ctx.hero_draws_left,
                is_fur,
                ctx.n_opp_threat
            );
            out.c4_yaku_ready_all = ctx.actor_riichi ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = ctx.actor_riichi ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            const float epts = ctx.actor_riichi ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                    (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = is_fur ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (ctx.actor_riichi ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
        } else {
            YakuDist16V73 yd = compute_yaku_dist16_v73(
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                ctx.actor_concealed,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind
            );
            clamp_yaku_dist_to_shanten_v73(
                yd,
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                post_sh
            );
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return out;
    }

    // 4. Discard / Tsumogiri / RiichiDiscard
    const bool is_rii_act =
        is_fused_riichi_action(action_id) || desc_kind == token_wire_detail::kKindRiichiDiscard;
    const bool is_disc_act = is_discard_action(action_id) || action_id == kActionTsumogiri ||
        is_rii_act || desc_kind == token_wire_detail::kKindDiscard ||
        desc_kind == token_wire_detail::kKindTsumogiri;
    if (is_disc_act) {
        int t37 = -1;
        if (is_discard_action(action_id)) {
            t37 = action_id;
        } else if (action_id == kActionTsumogiri) {
            t37 = ctx.last_draw;
        } else if (is_fused_riichi_action(action_id)) {
            const int d_act = fused_riichi_discard_action(action_id);
            t37 = (d_act == kActionTsumogiri) ? ctx.last_draw : d_act;
        } else if (desc_pri_face >= 0 && desc_pri_face < kTileTypes) {
            t37 = (desc_pri_red != 0 && is_five_type(desc_pri_face)) ? to_red(desc_pri_face)
                                                                     : desc_pri_face;
        }
        const int df = (t37 >= 0 && t37 < kTileTypesWithRed) ? to_tile_type(t37)
                                                             : clamp_int(desc_pri_face, 0, 33);
        const bool disc_red = (t37 >= kTileTypes && t37 < kTileTypesWithRed) || (desc_pri_red != 0);

        const auto ms = v73_detail::summarize_melds_v73(
            cur_melds,
            ctx.actor_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        const int base_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
        const int base_aka =
            v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
        const int post_dora = v73_detail::max_i32(0, base_dora - static_cast<int>(omote_dora[df]));
        const int post_aka =
            v73_detail::max_i32(0, base_aka - ((ctx.use_red_fives && disc_red) ? 1 : 0));
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = df;
        out.best_disc_mask = (df >= 0 && df < kTileTypes) ? (1ULL << static_cast<u32>(df)) : 0ULL;

        const int post_sh = static_cast<int>(sh.d_min[df]);
        const int post_uk = static_cast<int>(sh.ukeire_live[df]);
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = safety_of(df);
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        out.c14_red5_call = disc_red ? -1.0F : 0.0F;

        const bool is_tenpai_d = (post_sh <= 0);
        if (is_tenpai_d) {
            const bool fur_d =
                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) ||
                ctx.permanent_pass_furiten;
            // Remove exact tile t37 if discarding red vs black differs from black-first precompute.
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            const bool can_rm =
                (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0);
            DamaRiichiEvV73Out ev{};
            u64 wm = 0ULL;
            if (can_rm) {
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
                const bool use_cached = (disc_ev_by_face != nullptr) && ctx.actor_concealed &&
                    !disc_red && !ctx.actor_riichi &&
                    (((ctx.riichi_tenpai_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL);
                if (use_cached) {
                    ev = disc_ev_by_face[df];
                } else {
                    ev = compute_v73_dama_riichi_ev(
                        tables,
                        hand37_scratch,
                        cur_melds,
                        ctx.actor_mc,
                        ctx.actor_concealed,
                        wm,
                        live_cnt,
                        ctx.round_wind,
                        ctx.seat_wind,
                        omote_dora,
                        ctx.use_red_fives,
                        ctx.single_double_yakuman,
                        ctx.sctx,
                        ctx.hero_draws_left,
                        fur_d,
                        ctx.n_opp_threat
                    );
                }
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
            }
            const bool eff_rii = is_rii_act || ctx.actor_riichi;
            out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            if (eff_rii && out.c5_han_min <= 0.0F) {
                out.c5_han_min = v72_clamp_f32(
                    static_cast<float>(1 + post_dora + post_aka) * 0.125F,
                    0.0F,
                    1.5F
                );
            }
            const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                    (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = fur_d ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            if (is_rii_act) {
                out.c15_signed_dama_vs_rii_ev = ev.delta_ev_rii_minus_dama;
            } else if (
                ctx.actor_concealed && !ctx.actor_riichi && ctx.riichi_legal &&
                ((ctx.riichi_tenpai_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL
            ) {
                out.c15_signed_dama_vs_rii_ev = -ev.delta_ev_rii_minus_dama;
            }
        } else {
            YakuDist16V73 yd{};
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            if (post_disc_dist_by_face != nullptr && post_disc_dist_valid != nullptr &&
                post_disc_dist_valid[df] != 0U) {
                yd = post_disc_dist_by_face[df];
                if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                    clamp_yaku_dist_to_shanten_v73(
                        yd,
                        tables,
                        hand37_scratch,
                        cur_melds,
                        ctx.actor_mc,
                        post_sh
                    );
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
                }
            } else if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                yd = compute_yaku_dist16_v73(
                    hand37_scratch,
                    cur_melds,
                    ctx.actor_mc,
                    ctx.actor_concealed,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind
                );
                clamp_yaku_dist_to_shanten_v73(
                    yd,
                    tables,
                    hand37_scratch,
                    cur_melds,
                    ctx.actor_mc,
                    post_sh
                );
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
            }
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return out;
    }

    // 5. Pon / PonRed / Chi-L/M/R / Chi-L/M/R-Red / Daiminkan / Ankan / Kakan
    const bool is_pon = (action_id == kActionPon || action_id == kActionPonRed);
    const bool is_chi = is_chi_action(action_id);
    const bool is_open_kan = (action_id == kActionOpenKan);
    const bool is_self_kan = is_self_kan_action(action_id);
    if (!is_pon && !is_chi && !is_open_kan && !is_self_kan) {
        return out;
    }

    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    int rm1 = -1;
    int cnt1 = 0;
    int rm2 = -1;
    int cnt2 = 0;
    int post_mc = ctx.actor_mc;
    bool post_conc = false;
    bool needs_discard = false;
    bool is_red_call = false;
    int kan_disc_danger_face = -1;
    u64 forbid = 0ULL;

    const int tgt = ctx.target;
    const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
    const int pon_src =
        (ctx.last_player >= 0 && ctx.last_player < kPlayers && ctx.last_player != hero)
        ? ((ctx.last_player - hero + kPlayers) & 3)
        : 1;

    if (is_pon) {
        if (tgt_face < 0 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        if (action_id == kActionPon) {
            rm1 = tgt_face;
            cnt1 = 2;
        } else {
            if (!is_five_type(tgt_face)) {
                return out;
            }
            rm1 = tgt_face;
            cnt1 = 1;
            rm2 = to_red(tgt_face);
            cnt2 = 1;
        }
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(action_id, tgt, pon_src);
        needs_discard = true;
        forbid = 1ULL << static_cast<u32>(tgt_face);
        is_red_call = (action_id == kActionPonRed) || is_red_tile(tgt);
    } else if (is_chi) {
        if (tgt_face < 0 || tgt_face >= 27 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        const int cidx = chi_index(action_id);
        const int rank = tgt_face % 9;
        const int lo_rank = rank - cidx;
        if (cidx < 0 || lo_rank < 0 || lo_rank > 6) {
            return out;
        }
        const int base_f = tgt_face - cidx;
        const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
        const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
        if (is_red_chi_action(action_id)) {
            rm1 = hand_has_red_of(hand37_scratch, f1) ? to_red(f1) : f1;
            rm2 = hand_has_red_of(hand37_scratch, f2) ? to_red(f2) : f2;
        } else {
            rm1 = f1;
            rm2 = f2;
        }
        cnt1 = 1;
        cnt2 = 1;
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(action_id, tgt, kPlayers - 1);
        needs_discard = true;
        forbid = 1ULL << static_cast<u32>(tgt_face);
        const int prohib = meld_prohibitive_tile_type_after_chi(action_id, tgt);
        if (prohib >= 0 && prohib < kTileTypes) {
            forbid |= 1ULL << static_cast<u32>(prohib);
        }
        is_red_call = is_red_chi_action(action_id) || is_red_tile(tgt);
    } else if (is_open_kan) {
        if (tgt_face < 0 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        if (is_five_type(tgt_face) && !is_red_tile(tgt) && hand37_scratch[to_red(tgt_face)] > 0) {
            rm1 = tgt_face;
            cnt1 = 2;
            rm2 = to_red(tgt_face);
            cnt2 = 1;
        } else {
            rm1 = tgt_face;
            cnt1 = 3;
        }
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(kActionOpenKan, tgt, pon_src);
        needs_discard = false;
        is_red_call = ctx.use_red_fives && is_five_type(tgt_face) &&
            (is_red_tile(tgt) || (rm2 >= kTileTypes));
    } else {
        // Self-kan: Ankan or Kakan
        const int kf = action_id - kTileTypesWithRed;
        if (kf < 0 || kf >= kTileTypes) {
            return out;
        }
        int pon_slot = -1;
        for (int m = 0; m < ctx.actor_mc && m < kMaxMelds; ++m) {
            if (meld_is_pon(cur_melds[m]) && meld_target_type(cur_melds[m]) == kf) {
                pon_slot = m;
                break;
            }
        }
        if (pon_slot >= 0) {
            // Kakan
            const int rm_k = (is_five_type(kf) && hand37_scratch[kf] <= 0) ? to_red(kf) : kf;
            rm1 = rm_k;
            cnt1 = 1;
            post_mc = ctx.actor_mc;
            post_conc = false;
            const int old_src = meld_src(cur_melds[pon_slot]);
            const bool red_k = is_red_tile(rm_k) || meld_contains_red(cur_melds[pon_slot]);
            melds_scratch[pon_slot] =
                meld_make(action_id, (red_k && is_five_type(kf)) ? to_red(kf) : kf, old_src);
            needs_discard = false;
            kan_disc_danger_face = kf;
            is_red_call = ctx.use_red_fives && is_five_type(kf) && red_k;
        } else {
            // Ankan
            if (ctx.actor_mc >= kMaxMelds) {
                return out;
            }
            const bool has_r = is_five_type(kf) && hand37_scratch[to_red(kf)] > 0;
            if (has_r) {
                rm1 = kf;
                cnt1 = 3;
                rm2 = to_red(kf);
                cnt2 = 1;
            } else {
                rm1 = kf;
                cnt1 = 4;
            }
            post_mc = ctx.actor_mc + 1;
            post_conc = ctx.actor_concealed;
            melds_scratch[ctx.actor_mc] = meld_make(action_id, has_r ? to_red(kf) : kf, 0);
            needs_discard = false;
            is_red_call = ctx.use_red_fives && has_r;
        }
    }

    if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm1]) < cnt1) {
        return out;
    }
    if (cnt2 > 0 &&
        (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm2]) < cnt2)) {
        return out;
    }

    // Apply meld removal in place (restored before return).
    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
    }

    const int new_tsets = clamp_int(4 - post_mc, 0, 4);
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

    int post_sh = 99;
    int post_uk = 0;
    int best_d = -1;
    int best_d_rm = -1;
    u64 best_mask = 0ULL;
    int tie_cnt = 0;

    if (needs_discard) {
        // Pass 1: exact minimum post-call shanten over kuikae-legal discards.
        u64 min_sh_mask = 0ULL;
        for (int d = 0; d < kTileTypes; ++d) {
            if (((forbid >> static_cast<u32>(d)) & 1ULL) != 0ULL) {
                continue;
            }
            if (stage2b_detail::h37_face_cnt(hand37_scratch, d) <= 0) {
                continue;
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
            if (sh_d < post_sh) {
                post_sh = sh_d;
                min_sh_mask = 1ULL << static_cast<u32>(d);
            } else if (sh_d == post_sh) {
                min_sh_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Pass 2: select optimal post-call discard(s) under strict suit-invariant key
        // (tier -> ukeire -> yaku_ready -> est_han -> kept_dora_aka -> safety), preserving all
        // exact ties in best_mask for S_3-equivariant tok_ext[:, 15] and scalar tie averaging.
        const bool prefer_yaku = !(post_sh <= 0 && ctx.sctx.live_wall <= 12);
        CallDiscardKeyV73 best_key{};
        u64 d_rem = min_sh_mask;
        while (d_rem != 0ULL) {
            const int d = stage2b_detail::ctz64(d_rem);
            d_rem &= (d_rem - 1ULL);
            // Prefer black 5 over red 5 if both held.
            const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
            if (hand37_scratch[d_rm] <= 0) {
                continue;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);

            const int drop_dora_aka = static_cast<int>(omote_dora[d]) +
                ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
            int d_uk = 0;
            float d_yr = 0.0F;
            float d_han = 0.0F;
            bool d_fur = false;
            if (post_sh <= 0) {
                const u64 d_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                while (wrem != 0ULL) {
                    const int w = stage2b_detail::ctz64(wrem);
                    wrem &= (wrem - 1ULL);
                    d_uk += live_cnt[w];
                }
                const u64 d_river_after = ctx.own_river_mask | (1ULL << static_cast<u32>(d));
                d_fur = ((d_wm & d_river_after) != 0ULL) || ctx.permanent_pass_furiten;
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    false,
                    d_wm,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind,
                    omote_dora,
                    ctx.use_red_fives,
                    ctx.single_double_yakuman,
                    nullptr
                );
                d_yr = dw.dama_yaku_live_frac;
                d_han = dw.dama_han_live_avg;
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
                    int nsh = 99;
                    if (u < 9) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc0 + pow5(u)));
                        nsh = stage2b_detail::combine_dp32(ug, dm_no0, new_tsets) - 1;
                    } else if (u < 18) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc1 + pow5(u - 9)));
                        nsh = stage2b_detail::combine_dp32(ug, dm_no1, new_tsets) - 1;
                    } else if (u < 27) {
                        const auto ug =
                            stage2b_detail::unpack_dp32(shanten_word(tables, dc2 + pow5(u - 18)));
                        nsh = stage2b_detail::combine_dp32(ug, dm_no2, new_tsets) - 1;
                    } else {
                        const auto ug = stage2b_detail::unpack_dp32(
                            shanten_word(tables, dc3 + pow5(u - 27 + 2))
                        );
                        nsh = stage2b_detail::combine_dp32(ug, dm_no3, new_tsets) - 1;
                    }
                    if (nsh < post_sh) {
                        d_uk += lu;
                    }
                }
                YakuDist16V73 yd_d = compute_yaku_dist16_v73(
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    false,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind
                );
                clamp_yaku_dist_to_shanten_v73(
                    yd_d,
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_sh
                );
                d_yr = open_yaku_readiness_v73(yd_d);
                if (d_yr > 0.0F) {
                    const int d_ly = best_likely_yaku_han_v73(yd_d, false);
                    d_han = static_cast<float>((d_ly > 0 ? d_ly : 1) - drop_dora_aka);
                }
            }
            const int d_tier =
                prefer_yaku ? ((d_yr > 0.0F) ? ((post_sh <= 0 && d_fur) ? 1 : 2) : 0) : 0;
            const CallDiscardKeyV73 cand_key{
                d_tier,
                d_uk,
                d_yr,
                d_han,
                -drop_dora_aka,
                safety_of(d),
            };
            const S3Cmp cmp =
                (best_mask == 0ULL) ? S3Cmp::kBetter : compare_call_discard_v73(cand_key, best_key);
            if (cmp == S3Cmp::kBetter) {
                best_key = cand_key;
                best_mask = 1ULL << static_cast<u32>(d);
                best_d = d;
                best_d_rm = d_rm;
                tie_cnt = 1;
            } else if (cmp == S3Cmp::kTie) {
                best_mask |= 1ULL << static_cast<u32>(d);
                ++tie_cnt;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
        }
        post_uk = best_key.ukeire > 0 ? best_key.ukeire : 0;
    } else {
        // Daiminkan / Ankan / Kakan: hand already has 13 - 3*post_mc tiles (no discard before draw).
        post_sh = stage2b_detail::combine_dp32(bd01, bd23, new_tsets) - 1;
        if (post_sh <= 0) {
            const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
            u64 wrem = wm & ((1ULL << 34U) - 1ULL);
            while (wrem != 0ULL) {
                const int w = stage2b_detail::ctz64(wrem);
                wrem &= (wrem - 1ULL);
                post_uk += live_cnt[w];
            }
        } else {
            for (int u = 0; u < kTileTypes; ++u) {
                const int lu = live_cnt[u];
                if (lu <= 0 || stage2b_detail::h37_face_cnt(hand37_scratch, u) >= 4) {
                    continue;
                }
                int nsh = 99;
                if (u < 9) {
                    const auto ug =
                        stage2b_detail::unpack_dp32(shanten_word(tables, bc0 + pow5(u)));
                    nsh = stage2b_detail::combine_dp32(ug, bm_no0, new_tsets) - 1;
                } else if (u < 18) {
                    const auto ug =
                        stage2b_detail::unpack_dp32(shanten_word(tables, bc1 + pow5(u - 9)));
                    nsh = stage2b_detail::combine_dp32(ug, bm_no1, new_tsets) - 1;
                } else if (u < 27) {
                    const auto ug =
                        stage2b_detail::unpack_dp32(shanten_word(tables, bc2 + pow5(u - 18)));
                    nsh = stage2b_detail::combine_dp32(ug, bm_no2, new_tsets) - 1;
                } else {
                    const auto ug =
                        stage2b_detail::unpack_dp32(shanten_word(tables, bc3 + pow5(u - 27 + 2)));
                    nsh = stage2b_detail::combine_dp32(ug, bm_no3, new_tsets) - 1;
                }
                if (nsh < post_sh) {
                    post_uk += lu;
                }
            }
        }
    }

    // Score the exact post-action 13-equivalent hand (averaging over all tied best_mask discards).
    if (post_sh < 99) {
        const auto ms_post = v73_detail::summarize_melds_v73(
            melds_scratch,
            post_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        const int call_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms_post.meld_omote_dora;
        const int call_aka =
            v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms_post.meld_aka;
        const int post_dora = call_dora -
            ((needs_discard && best_d >= 0 && best_d < kTileTypes)
                 ? static_cast<int>(omote_dora[best_d])
                 : 0);
        const int post_aka =
            call_aka - ((needs_discard && ctx.use_red_fives && best_d_rm >= kTileTypes) ? 1 : 0);
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = best_d;
        out.best_disc_mask = best_mask;

        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = s3_avg_dora_c6(post_dora, 1);
        out.c7_aka = s3_avg_aka_c7(post_aka, 1);
        out.c11_best_disc_safety =
            needs_discard ? safety_of(best_d) : safety_of(kan_disc_danger_face);
        out.c12_menzen_kept = post_conc ? 1.0F : 0.0F;
        out.c14_red5_call = is_red_call ? 1.0F : 0.0F;

        if (post_sh <= 0) {
            if (needs_discard && tie_cnt > 1) {
                CallTieAvgAccV73 acc{};
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = stage2b_detail::ctz64(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    if (hand37_scratch[d_rm] <= 0) {
                        continue;
                    }
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);
                    const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                    const u64 river_after = ctx.own_river_mask | (1ULL << static_cast<u32>(d));
                    const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                    const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                        tables,
                        hand37_scratch,
                        melds_scratch,
                        post_mc,
                        false,
                        wm,
                        live_cnt,
                        ctx.round_wind,
                        ctx.seat_wind,
                        omote_dora,
                        ctx.use_red_fives,
                        ctx.single_double_yakuman,
                        ctx.sctx,
                        ctx.hero_draws_left,
                        is_fur,
                        ctx.n_opp_threat
                    );
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
                    const int pd = call_dora - static_cast<int>(omote_dora[d]);
                    const int pa = call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                    const float c8_d =
                        v72_clamp_f32(ev.dama_exp_win_pts * (1.0F / 16000.0F), 0.0F, 3.0F);
                    const float c9_d = v72_clamp_f32(
                        static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                            (1.0F / 9.0F),
                        0.0F,
                        1.0F
                    );
                    const float c13_d = (ctx.sctx.live_wall <= 12)
                        ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                        : ev.dama_ron_rank_gain;
                    acc.add(
                        pd,
                        pa,
                        ev.dama_yaku_live_frac,
                        ev.dama_han_live_avg,
                        c8_d,
                        c9_d,
                        is_fur,
                        c13_d
                    );
                }
                acc.finalize(
                    out.c4_yaku_ready_all,
                    out.c5_han_min,
                    out.c6_dora,
                    out.c7_aka,
                    out.c8_exp_win_pts,
                    out.c9_waits,
                    out.c10_furiten,
                    out.c13_reversal_tier
                );
            } else if (!needs_discard || best_d_rm >= 0) {
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
                }
                const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                const u64 river_after = ctx.own_river_mask |
                    ((best_d >= 0 && best_d < kTileTypes) ? (1ULL << static_cast<u32>(best_d))
                                                          : 0ULL);
                const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_conc,
                    wm,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind,
                    omote_dora,
                    ctx.use_red_fives,
                    ctx.single_double_yakuman,
                    ctx.sctx,
                    ctx.hero_draws_left,
                    is_fur,
                    ctx.n_opp_threat
                );
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
                }
                const bool eff_rii = post_conc && ctx.actor_riichi;
                out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
                out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
                const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                out.c9_waits = v72_clamp_f32(
                    static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                        (1.0F / 9.0F),
                    0.0F,
                    1.0F
                );
                out.c10_furiten = is_fur ? 1.0F : 0.0F;
                out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                    ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                    : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            }
        } else {
            if (needs_discard && tie_cnt > 1) {
                int sum_dora = 0;
                int sum_aka = 0;
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = stage2b_detail::ctz64(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    sum_dora += call_dora - static_cast<int>(omote_dora[d]);
                    sum_aka += call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                }
                out.c6_dora = s3_avg_dora_c6(sum_dora, tie_cnt);
                out.c7_aka = s3_avg_aka_c7(sum_aka, tie_cnt);
            }
            if (needs_discard && best_d_rm >= 0) {
                hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
            }
            YakuDist16V73 yd = compute_yaku_dist16_v73(
                hand37_scratch,
                melds_scratch,
                post_mc,
                post_conc,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind
            );
            clamp_yaku_dist_to_shanten_v73(
                yd,
                tables,
                hand37_scratch,
                melds_scratch,
                post_mc,
                post_sh
            );
            if (needs_discard && best_d_rm >= 0) {
                hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
            }
            const float yr = post_conc ? v73_detail::max_f32(
                                             menzen_yaku_readiness_v73(yd),
                                             can_rii_eventually ? 0.5F : 0.0F
                                         )
                                       : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, post_conc);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
    }

    // Restore scratch buffers in place.
    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] + cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] + cnt2);
    }
    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    return out;
}

}  // namespace mahcu
