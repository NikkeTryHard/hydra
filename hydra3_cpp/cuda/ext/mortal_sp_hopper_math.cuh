#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "mortal_sp_cache.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

// 100% bit-exact SWAR-native tsumo yaku evaluator for Hopper SP leaves matching mahcu::yaku_evaluate
// (is_ron=false, use_red_fives=true, enable_single_double_yakuman=false) across ALL 52 yaku
// including all 13 yakuman, chiitoitsu, kokushi, and multi-yakuman stacking.
// Uses sm.sh_base.code[0..2] (zero suit-code loops), precomputed SpMeldInfo (zero meld loops),
// precomputed base_hand_dora (zero 34-face dora loops), and 1-pattern register reuse (STACK: 0!).
__device__ __forceinline__ YakuValue sp_leaf_yaku_tsumo_hopper(
    const Tables& tables,
    const SpWorkerSmemHopper& sm,
    u32 wm,
    u32 wp,
    u32 ws,
    u32 wz,
    int win_t37,
    int wf,
    int prev_w,
    int seat_w,
    bool assume_r,
    int base_hand_dora,
    int base_red_fan
) noexcept {
    const SpMeldInfo& mi = sm.meld_info;
    const bool is_hand_concealed = (mi.meld_flags & kMeldConcealed) != 0U;
    const bool meld_outside = (mi.meld_flags & kMeldHasOutside) != 0U;

    const u32 h_ge3 = ((wz & (wz >> 1U)) | (wz >> 2U)) & 0x00049249U;
    const u32 h_eq2 = (~wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 h_eq3 = (wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 flat_h_ge3 = mahcu::swar::pack7_step3(h_ge3) | static_cast<u32>(mi.meld_hz_triplets);
    const u32 flat_h_ge2 = mahcu::swar::pack7_step3(((wz >> 1U) | (wz >> 2U)) & 0x00049249U) |
        static_cast<u32>(mi.meld_hz_triplets);

    const int four_winds = __popc(flat_h_ge3 & 0x0FU);
    const int three_dragons = __popc((flat_h_ge3 >> 4U) & 0x07U);

    const u32 suited_or = wm | wp | ws;
    const bool has_tanyao =
        ((mi.meld_flags & kMeldHasTanyao) != 0U) || ((suited_or & 0x00FFFFF8U) != 0U);
    const bool has_honor = ((mi.meld_flags & kMeldHasHonor) != 0U) || ((wz & 0x001FFFFFU) != 0U);
    const bool suited0 = ((mi.meld_flags & kMeldSuited0) != 0U) || ((wm & 0x07FFFFFFU) != 0U);
    const bool suited1 = ((mi.meld_flags & kMeldSuited1) != 0U) || ((wp & 0x07FFFFFFU) != 0U);
    const bool suited2 = ((mi.meld_flags & kMeldSuited2) != 0U) || ((ws & 0x07FFFFFFU) != 0U);
    const int flush_suits = (suited0 ? 1 : 0) + (suited1 ? 1 : 0) + (suited2 ? 1 : 0);
    const bool is_flush = (flush_suits == 1);
    const bool has_suited = (flush_suits > 0);
    const bool has_outside_in_flatten =
        ((mi.meld_flags & kMeldHasTerminal) != 0U) || ((suited_or & 0x07000007U) != 0U);
    const bool is_all_green = ((mi.meld_flags & kMeldAllGreen) != 0U) &&
        ((wm & 0x07FFFFFFU) == 0U) && ((wp & 0x07FFFFFFU) == 0U) && ((ws & 0x071C7007U) == 0U) &&
        ((wz & 0x001C7FFFU) == 0U);

    const int c_seat = static_cast<int>((wz >> static_cast<u32>(seat_w * 3)) & 7U);
    const int c_prev = static_cast<int>((wz >> static_cast<u32>(prev_w * 3)) & 7U);
    const bool is_pinfu_base = is_hand_concealed && (mi.mc == 0U) && (wf < 27) &&
        ((h_ge3 & 0x00000249U) == 0U) && (c_seat == 0) && (c_prev == 0) &&
        ((wz & 0x001FF000U) == 0U);

    const int concealed_honor_pungs = __popc(h_ge3) + static_cast<int>(mi.n_closed_kan);
    const bool seat_pair = (c_seat == 2);
    const bool prev_pair = (c_prev == 2);
    const int wind_pair_fu =
        (seat_w == prev_w && seat_pair) ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    const bool any_dragon_pair = (h_eq2 & 0x00049000U) != 0U;
    int fu_base = 2 + static_cast<int>(mi.meld_fu_total) + wind_pair_fu +
        (any_dragon_pair ? 2 : 0) + 8 * __popc(h_eq3);
    if (wf >= 27 && ((wz >> static_cast<u32>((wf - 27) * 3)) & 7U) == 2U) {
        fu_base += 2;
    }

    const int code0 = sm.sh_base.code[0] + ((wf < 9) ? pow5(wf) : 0);
    const int code1 = sm.sh_base.code[1] + ((wf >= 9 && wf < 18) ? pow5(wf - 9) : 0);
    const int code2 = sm.sh_base.code[2] + ((wf >= 18 && wf < 27) ? pow5(wf - 18) : 0);
    const int wf_suit = (wf < 27) ? (wf / 9) : -1;
    const int wf_pos = (wf < 27) ? (wf - wf_suit * 9) : 0;

    int best_key = -1;
    int best_p_fan = 0;
    bool best_p_has_yaku = false;
    bool best_p_ryan = false;
    int fu_best = 20;
    bool four_pungs = false;
    bool any_nine_gates = false;

#pragma unroll 1
    for (int pat = 0; pat < 3; ++pat) {
        bool ps_pinfu = is_pinfu_base;
        bool ps_outside = meld_outside;
        int ps_dc = 0;
        u32 ps_chow = mi.meld_chow;
        u32 ps_pung = mi.meld_pung;
        int ps_cpung = concealed_honor_pungs;
        bool ps_ng = false;
        int ps_fu = fu_base;

#pragma unroll 1
        for (int suit = 0; suit < 3; ++suit) {
            const int scode = (suit == 0) ? code0 : ((suit == 1) ? code1 : code2);
            const u32 entry = mahcu::swar::table_ldg(
                tables.yaku + static_cast<std::size_t>(scode) * 3U + static_cast<std::size_t>(pat)
            );
            const int head = static_cast<int>(entry & 0xFU);
            const int chow = static_cast<int>((entry >> 4U) & 0x7FU);
            const int pung = static_cast<int>((entry >> 11U) & 0x1FFU);
            const int n_pung = static_cast<int>((entry >> 20U) & 0x7U);
            const int n_dc = static_cast<int>((entry >> 23U) & 0x3U);
            const int out_c = static_cast<int>((entry >> 25U) & 0x1U);
            const int ng_c = static_cast<int>(entry >> 26U);

            const bool in_range = (suit == wf_suit);
            const int open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
            ps_pinfu = ps_pinfu && (!in_range || (((open_end >> wf_pos) & 1) == 1)) && (pung == 0);
            ps_outside = ps_outside && (out_c == 1);
            ps_dc += n_dc;
            ps_chow |= static_cast<u32>(chow) << static_cast<u32>(9 * suit);
            ps_pung |= static_cast<u32>(pung) << static_cast<u32>(9 * suit);
            ps_cpung += n_pung;
            ps_ng = ps_ng || (ng_c == 1);

            const int outside_pung = pung & 0x101;
            const int n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
            const bool strong = in_range &&
                (((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> wf_pos) &
                  1) == 1);
            ps_fu += 4 * n_pung + 4 * n_outside_pung + (strong ? 2 : 0);
        }

        if (ps_pinfu) {
            ps_fu = 0;
        }
        ps_fu += 20;
        if (!is_hand_concealed && ps_fu == 20) {
            ps_fu += 10;
        }

        four_pungs = four_pungs || (ps_cpung == 4);
        any_nine_gates = any_nine_gates || ps_ng;

        int p_fan = 0;
        bool p_has_yaku = false;
        const bool p_ryan = (ps_dc == 2);
        if (ps_pinfu) {
            p_fan += is_hand_concealed ? 1 : 0;
            p_has_yaku = true;
        }
        if (is_hand_concealed && ps_dc == 1) {
            p_fan += 1;
            p_has_yaku = true;
        }
        if (p_ryan) {
            p_fan += is_hand_concealed ? 3 : 0;
            p_has_yaku = true;
        }
        if (ps_outside && has_honor && has_tanyao) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if (ps_outside && !has_honor) {
            p_fan += is_hand_concealed ? 3 : 2;
            p_has_yaku = true;
        }
        if (((ps_chow & 0x49U) == 0x49U) || (((ps_chow >> 9U) & 0x49U) == 0x49U) ||
            (((ps_chow >> 18U) & 0x49U) == 0x49U)) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_chow & (ps_chow >> 9U) & (ps_chow >> 18U) & 0xFFU) != 0U) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_pung & (ps_pung >> 9U) & (ps_pung >> 18U) & 0x1FFU) != 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_chow == 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_cpung == 3) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (mi.n_kan == 3U) {
            p_fan += 2;
            p_has_yaku = true;
        }

        const int key = p_fan * 200 + ps_fu;
        if (pat == 0 || key > best_key) {
            best_key = key;
            best_p_fan = p_fan;
            best_p_has_yaku = p_has_yaku;
            best_p_ryan = p_ryan;
            fu_best = ps_fu;
        }
    }
    const int rem10 = fu_best % 10;
    if (rem10 != 0) {
        fu_best += 10 - rem10;
    }

    if (!best_p_ryan && mi.mc == 0U) {
        const u32 p_m = (~wm & (wm >> 1U) & ~(wm >> 2U)) & 0x01249249U;
        const u32 p_p = (~wp & (wp >> 1U) & ~(wp >> 2U)) & 0x01249249U;
        const u32 p_s = (~ws & (ws >> 1U) & ~(ws >> 2U)) & 0x01249249U;
        const int hand_pairs = __popc(p_m | (p_p << 1U) | (p_s << 2U)) + __popc(h_eq2);
        if (hand_pairs == 7) {
            best_p_fan = 2;
            best_p_has_yaku = true;
            fu_best = 25;
        }
    }

    // All 13 yakuman checks (enable_single_double_yakuman=false -> double_ym == 1, is_ron=false).
    if (three_dragons == 3 || four_pungs || !has_suited || is_all_green || !has_tanyao ||
        any_nine_gates || four_winds >= 3 || mi.n_kan == 4U) {
        int ym = 0;
        if (three_dragons == 3) {
            ++ym;
        }
        if (four_pungs) {
            const int wtc = mortal_swar_cnt(wm, wp, ws, wz, wf);
            if (wtc >= 3) {
                ++ym;
            }
            if (wtc == 2) {
                ++ym;
            }
        }
        if (!has_suited) {
            ++ym;
        }
        if (is_all_green) {
            ++ym;
        }
        if (!has_tanyao && !has_honor) {
            ++ym;
        }
        if (any_nine_gates) {
            ++ym;
        }
        if (!has_tanyao) {
            const bool all_o = ((wm & 7U) != 0U) && (((wm >> 24U) & 7U) != 0U) &&
                ((wp & 7U) != 0U) && (((wp >> 24U) & 7U) != 0U) && ((ws & 7U) != 0U) &&
                (((ws >> 24U) & 7U) != 0U) &&
                (((wz | (wz >> 1U) | (wz >> 2U)) & 0x00049249U) == 0x00049249U);
            if (all_o) {
                ++ym;
            }
        }
        if (four_winds == 4) {
            ++ym;
        }
        if (four_winds == 3 && ((flat_h_ge2 & 0x0FU) == 0x0FU)) {
            ++ym;
        }
        if (mi.n_kan == 4U) {
            ++ym;
        }
        if (ym > 0) {
            return {true, ym, 0};
        }
    }

    int h_fan = 0;
    bool h_has_yaku = false;
    if (!has_honor && !has_outside_in_flatten) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (is_flush && has_honor) {
        h_fan += is_hand_concealed ? 3 : 2;
        h_has_yaku = true;
    }
    if (is_flush && !has_honor) {
        h_fan += is_hand_concealed ? 6 : 5;
        h_has_yaku = true;
    }
    if (!has_tanyao) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x10U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x20U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x40U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge2 & 0x70U) == 0x70U) && (three_dragons >= 2)) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if (is_hand_concealed) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (assume_r) {
        h_fan += is_hand_concealed ? 1 : 0;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(prev_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(seat_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }

    const bool has_yaku = best_p_has_yaku || h_has_yaku;
    const int fan_dora =
        base_hand_dora + static_cast<int>(sm.dora34[wf]) + static_cast<int>(mi.meld_dora_fan);
    const int red_fan = base_red_fan + ((win_t37 >= 34) ? 1 : 0);
    return {has_yaku, best_p_fan + h_fan + fan_dora + red_fan, fu_best};
}

// Hopper-isolated fast leaf scorer: O(1) uradora delta from warp-precomputed base + __constant__
// kTsumoPtsLut (zero ceil100 divisions, zero 34-face scalar loops, 100% bit-exact FP32!).
__device__ __forceinline__ bool compute_leaf_scores_lane_hopper(
    const MortalExtractedState& e,
    const Tables& tables,
    const SpWorkerSmemHopper& sm,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_t37,
    int base_hand_dora,
    int base_red_fan,
    int base_tot_w,
    int base_n1,
    int base_n2,
    int base_n3,
    int base_n4,
    float* out_sc4
) noexcept {
    const int wf = to_tile_type(win_t37);
    const int c_old = mortal_swar_cnt(hm, hp, hs, hz, wf);
    u32 wm = hm;
    u32 wp = hp;
    u32 ws = hs;
    u32 wz = hz;
    mortal_swar_add_t37(wm, wp, ws, wz, win_t37);

    const bool assume_r = (sm.assume_riichi != 0U);
    const bool is_oya = (sm.is_oya != 0U);
    const YakuValue yv = sp_leaf_yaku_tsumo_hopper(
        tables,
        sm,
        wm,
        wp,
        ws,
        wz,
        win_t37,
        wf,
        static_cast<int>(e.bakaze) - 27,
        static_cast<int>(e.jikaze) - 27,
        assume_r,
        base_hand_dora,
        base_red_fan
    );
    if (!yv.has_yaku) {
        return false;
    }
    if (yv.fu == 0) {
        const float ypts =
            static_cast<float>((is_oya ? 48000 : 32000) * ((yv.fan > 0) ? yv.fan : 1));
        out_sc4[0] = ypts;
        out_sc4[1] = ypts;
        out_sc4[2] = ypts;
        out_sc4[3] = ypts;
        return true;
    }
    const int fu = yv.fu;
    const int han = yv.fan;
    const int fu_idx = (fu == 25) ? 15 : ((fu >= 20 && fu <= 160) ? (((fu - 20) * 205) >> 11) : -1);

    if (assume_r && e.n_dora_ind == 1U) {
        const int dec_wf = (sm.cur_wall[wf] > 0U) ? 1 : 0;
        const int tot_w = base_tot_w - dec_wf;
        int n1 = base_n1;
        int n2 = base_n2;
        int n3 = base_n3;
        int n4 = base_n4;
        const int wc_pf = static_cast<int>(sm.cur_wall[mortal_dora_prev(wf)]);
        if (c_old == 1) {
            n1 -= wc_pf;
        } else if (c_old == 2) {
            n2 -= wc_pf;
        } else if (c_old == 3) {
            n3 -= wc_pf;
        } else if (c_old == 4) {
            n4 -= wc_pf;
        }
        const int c_new = c_old + 1;
        if (c_new == 1) {
            n1 += wc_pf;
        } else if (c_new == 2) {
            n2 += wc_pf;
        } else if (c_new == 3) {
            n3 += wc_pf;
        } else if (c_new == 4) {
            n4 += wc_pf;
        }
        if (dec_wf != 0) {
            const int c_nxt = mortal_swar_cnt(hm, hp, hs, hz, mortal_dora_next(wf));
            if (c_nxt == 1) {
                --n1;
            } else if (c_nxt == 2) {
                --n2;
            } else if (c_nxt == 3) {
                --n3;
            } else if (c_nxt == 4) {
                --n4;
            }
        }
        const int sum_ind = n1 + n2 + n3 + n4;
        const int n0 = (tot_w > sum_ind) ? (tot_w - sum_ind) : 0;
        const float inv_w = (tot_w > 0) ? (1.0F / static_cast<float>(tot_w)) : 0.0F;
        const float p0 = static_cast<float>(n0) * inv_w;
        const float p1 = static_cast<float>(n1) * inv_w;
        const float p2 = static_cast<float>(n2) * inv_w;
        const float p3 = static_cast<float>(n3) * inv_w;
        const float p4 = static_cast<float>(n4) * inv_w;
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            if (n0 > 0) {
                ev += p0 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i);
            }
            if (n1 > 0) {
                ev += p1 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 1);
            }
            if (n2 > 0) {
                ev += p2 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 2);
            }
            if (n3 > 0) {
                ev += p3 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 3);
            }
            if (n4 > 0) {
                ev += p4 * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + 4);
            }
            out_sc4[i] = ev;
        }
    } else if (assume_r && e.n_dora_ind > 1U) {
        const int row = (e.n_dora_ind <= 5U) ? (static_cast<int>(e.n_dora_ind) - 1) : 4;
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            float ev = 0.0F;
            for (int j = 0; j < 13; ++j) {
                const float p = kUradoraProb[row][j];
                if (p > 0.0F) {
                    ev += p * mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i + j);
                }
            }
            out_sc4[i] = ev;
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            out_sc4[i] = mortal_tsumo_pts_fast(is_oya, fu_idx, fu, han + i);
        }
    }
    return true;
}

__device__ __forceinline__ void rebuild_wall_from_drawn_warp_hopper(
    SpWorkerSmemHopper& sm,
    u32 dk,
    int lane
) noexcept {
    sm.cur_wall[lane] = sm.init_wall[lane];
    if (lane < 2) {
        sm.cur_wall[32 + lane] = sm.init_wall[32 + lane];
    }
    __syncwarp();
    if (lane == 0) {
        u8 aka_out = sm.init_aka_wall;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const u8 t = static_cast<u8>((dk >> static_cast<u32>(i * 8)) & 0xFFU);
            if (t == 0xFFU) {
                break;
            }
            const int f = to_tile_type(static_cast<int>(t));
            if (sm.cur_wall[f] > 0U) {
                --sm.cur_wall[f];
            }
            if (t >= 34U) {
                aka_out &= static_cast<u8>(~(1U << static_cast<u32>(t - 34U)));
            }
        }
        sm.cur_aka_wall = aka_out;
    }
    __syncwarp();
}

__device__ __forceinline__ u32 mortal_swar_honor_sum_hopper(u32 hz) noexcept {
    const u32 z0 = hz & 0x001FFFFFU;
    const u32 z1 = (z0 & 0x001C71C7U) + ((z0 >> 3U) & 0x000071C7U);
    const u32 z2 = (z1 + (z1 >> 6U)) & 0x0003F03FU;
    return (z2 + (z2 >> 12U)) & 0x3FU;
}

__device__ __forceinline__ bool mortal_sh_d0_is_zero(u32 w, u32 k) noexcept {
    return (w & ((1U << (2U * k)) - 1U)) == 0U;
}

__device__ __forceinline__ bool mortal_sh_d1_is_zero(u32 w, u32 k) noexcept {
    return (w & (((1U << (2U * (k + 1U))) - 1U) << 8U)) == 0U;
}

__device__ __forceinline__ bool mortal_sh_d0_is_one(u32 w, u32 k) noexcept {
    const u32 x = w & ((1U << (2U * k)) - 1U);
    return ((x & 0xAAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}

__device__ __forceinline__ bool mortal_sh_d1_is_one(u32 w, u32 k) noexcept {
    const u32 x = (w >> 8U) & ((1U << (2U * (k + 1U))) - 1U);
    return ((x & 0x2AAU) == 0U) && (x != 0U) && ((x & (x - 1U)) == 0U);
}
}  // namespace
}  // namespace hydra3::ext::mortal_detail
