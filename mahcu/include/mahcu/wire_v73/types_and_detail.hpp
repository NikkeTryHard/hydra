#pragma once

namespace mahcu {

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

}  // namespace mahcu
