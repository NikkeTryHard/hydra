#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void sp_eval_draw_miss_sh0(
    SpCpuCtx& ctx,
    const SpHandKey& hk,
    int sh,
    int depth,
    SpTurnOut& out,
    const SpParentStep* pstep
) noexcept {
    const u32 hm = hk.hm;
    const u32 hp = hk.hp;
    const u32 hs = hk.hs;
    const u32 hz = hk.hz;
    const u32 dk = hk.dk;
    const u32 h0 = hk.h0;
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    float* const out_tp = out.tp;
    float* const out_wp = out.wp;
    float* const out_ev = out.ev;

    ShantenBase6 sb;
    const u32 hand_words[4] = {hm, hp, hs, hz};
    u8 item_t37[37];
    u8 item_cnt[37];
    u8 item_old_c[37];
    u32 item_row_w[37];
    int n_items = 0;
    int sum_req = 0;
    u64 rmask = 0ULL;
    if (pstep != nullptr) {
        shanten_base_step_header_from_parent(
            *pstep->parent_sb,
            pstep->changed_f,
            pstep->changed_old_c,
            pstep->changed_delta,
            pstep->changed_row_w,
            ctx.len_div3,
            sb
        );
    } else {
        shanten_base_init_header(*ctx.tables, hm, hp, hs, hz, ctx.len_div3, sb);
    }

    const u32 c0 = hm >> 27U;
    const u32 c1 = hp >> 27U;
    const u32 c2 = hs >> 27U;
    const u32 c3 = swar_honor_sum(hz);
    if (c0 + c1 + c2 + c3 == static_cast<u32>(3 * ctx.len_div3 + 1)) {
        u32 std_win_suit_mask = 0U;
        u32 win_zero_mask[4] = {};
        const u32 k_arr[4] = {c0 / 3U, c1 / 3U, c2 / 3U, c3 / 3U};
        const u32 m0 = c0 - 3U * k_arr[0];
        const u32 m1 = c1 - 3U * k_arr[1];
        const u32 m2 = c2 - 3U * k_arr[2];
        const u32 m3 = c3 - 3U * k_arr[3];
        const u32 mask1 = ((m0 == 1U) ? 1U : 0U) | ((m1 == 1U) ? 2U : 0U) | ((m2 == 1U) ? 4U : 0U) |
            ((m3 == 1U) ? 8U : 0U);
        const u32 mask2 = ((m0 == 2U) ? 1U : 0U) | ((m1 == 2U) ? 2U : 0U) | ((m2 == 2U) ? 4U : 0U) |
            ((m3 == 2U) ? 8U : 0U);
        const int n1 = std::popcount(mask1);
        const int n2 = std::popcount(mask2);
        if (n1 == 1 && n2 == 0) {
            const int s1 = std::countr_zero(mask1);
            bool others_ok = true;
            for (int g = 0; g < 4; ++g) {
                if (g != s1 && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                    others_ok = false;
                    break;
                }
            }
            if (others_ok) {
                std_win_suit_mask = mask1;
                win_zero_mask[s1] = ((1U << (2U * (k_arr[s1] + 1U))) - 1U) << 8U;
            }
        } else if (n1 == 0 && n2 == 2) {
            const int sA = std::countr_zero(mask2);
            const int sB = std::countr_zero(mask2 & (mask2 - 1U));
            bool zeros_ok = true;
            for (int g = 0; g < 4; ++g) {
                if (g != sA && g != sB && !sh_d0_is_zero(sb.row_w[g], k_arr[g])) {
                    zeros_ok = false;
                    break;
                }
            }
            if (zeros_ok) {
                if (sh_d1_is_zero(sb.row_w[sB], k_arr[sB])) {
                    std_win_suit_mask |= (1U << static_cast<u32>(sA));
                    win_zero_mask[sA] = (1U << (2U * (k_arr[sA] + 1U))) - 1U;
                }
                if (sh_d1_is_zero(sb.row_w[sA], k_arr[sA])) {
                    std_win_suit_mask |= (1U << static_cast<u32>(sB));
                    win_zero_mask[sB] = (1U << (2U * (k_arr[sB] + 1U))) - 1U;
                }
            }
        }

        u32 sp_suit_bits[4] = {0U, 0U, 0U, 0U};
        if (ctx.len_div3 == 4) {
            if (sb.base_pairs == 6U && sb.base_kinds >= 7U) {
                constexpr u32 kSuitLsb = 0x01249249U;
                constexpr u32 kHonorLsb = 0x00049249U;
                for (int s = 0; s < 4; ++s) {
                    const u32 w = hand_words[s];
                    const u32 eq1 =
                        (w & ~(w >> 1U) & ~(w >> 2U)) & ((s < 3) ? kSuitLsb : kHonorLsb);
                    if (eq1 != 0U) {
                        sp_suit_bits[s] |=
                            (s < 3) ? mahcu::swar::pack9_step3(eq1) : mahcu::swar::pack7_step3(eq1);
                    }
                }
            }
            if (sb.base_okinds == 13U) {
                sp_suit_bits[0] |= 0x101U;
                sp_suit_bits[1] |= 0x101U;
                sp_suit_bits[2] |= 0x101U;
                sp_suit_bits[3] |= 0x7FU;
            } else if (sb.base_okinds == 12U && sb.base_opairs > 0U) {
                for (int s = 0; s < 3; ++s) {
                    if ((hand_words[s] & 7U) == 0U) {
                        sp_suit_bits[s] |= 1U;
                    }
                    if (((hand_words[s] >> 24U) & 7U) == 0U) {
                        sp_suit_bits[s] |= 0x100U;
                    }
                }
                const u32 hnz = (hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U;
                sp_suit_bits[3] |= (~mahcu::swar::pack7_step3(hnz)) & 0x7FU;
            }
        }

        u8 cand_f[34];
        u8 cand_c[34];
        u8 cand_wcnt[34];
        u8 cand_suit[34];
        u8 cand_forced[34];
        int cand_code[34];
        int n_cand = 0;

        for (int s = 0; s < 4; ++s) {
            const bool do_std = ((std_win_suit_mask >> static_cast<u32>(s)) & 1U) != 0U;
            const u32 sp_b = sp_suit_bits[s];
            if (!do_std && sp_b == 0U) {
                continue;
            }
            const u32 w = hand_words[s];
            const int base_f = s * 9;
            const int base_code = sb.code[s];
            u32 std_b = 0U;
            if (do_std) {
                if (s < 3) {
                    constexpr u32 kSuitLsb = 0x01249249U;
                    const u32 nz = (w | (w >> 1U) | (w >> 2U)) & kSuitLsb;
                    const u32 act = (nz | (nz << 3U) | (nz >> 3U)) & kSuitLsb;
                    std_b = mahcu::swar::pack9_step3(act);
                } else {
                    constexpr u32 kHonorLsb = 0x00049249U;
                    const u32 act = (w ^ (w >> 1U)) & kHonorLsb;
                    std_b = mahcu::swar::pack7_step3(act);
                }
            }
            u32 comb = std_b | sp_b;
            while (comb != 0U) {
                const int r = std::countr_zero(comb);
                comb &= (comb - 1U);
                const int c = static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U);
                const int f = base_f + r;
                const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
                if (w_cnt <= 0 || c >= 4) {
                    continue;
                }
                const bool forced = ((sp_b >> static_cast<u32>(r)) & 1U) != 0U;
                cand_f[n_cand] = static_cast<u8>(f);
                cand_c[n_cand] = static_cast<u8>(c);
                cand_wcnt[n_cand] = static_cast<u8>(w_cnt);
                cand_suit[n_cand] = static_cast<u8>(s);
                cand_forced[n_cand] = forced ? 1U : 0U;
                if (!forced) {
                    const int new_code = base_code + kFaceGroupDelta[static_cast<std::size_t>(f)];
                    cand_code[n_cand] = new_code;
                    __builtin_prefetch(&ctx.tables->shanten[new_code], 0, 1);
                } else {
                    cand_code[n_cand] = 0;
                }
                ++n_cand;
            }
        }
        for (int i = 0; i < n_cand; ++i) {
            if (cand_forced[i] != 0U) {
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    0U,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            } else {
                const u32 new_w = ctx.tables->shanten[cand_code[i]];
                if ((new_w & win_zero_mask[cand_suit[i]]) != 0U) {
                    continue;
                }
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    static_cast<int>(cand_f[i]),
                    static_cast<int>(cand_c[i]),
                    static_cast<int>(cand_wcnt[i]),
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
        }
    } else {
        shanten_base_finish_excl_from_words(sb);
        for (int f = 0; f < 34; ++f) {
            const int w_cnt = static_cast<int>(ctx.cur_wall[f]);
            const int c = swar_cnt(hm, hp, hs, hz, f);
            if (w_cnt <= 0 || c >= 4) {
                continue;
            }
            const auto fu = static_cast<std::size_t>(f);
            const int s = static_cast<int>(kFaceSuit[fu]);
            const u32 new_w = ctx.tables->shanten[sb.code[s] + kFaceGroupDelta[fu]];
            if (shanten_inc_1tile_from_word(sb, f, c, 1, ctx.len_div3, new_w) == -1) {
                sp_push_draw_item(
                    ctx.cur_aka_wall,
                    f,
                    c,
                    w_cnt,
                    new_w,
                    rmask,
                    sum_req,
                    item_t37,
                    item_cnt,
                    item_old_c,
                    item_row_w,
                    n_items
                );
            }
        }
    }

    if (depth == 0) {
        ctx.root_rmask = rmask;
        ctx.root_rcnt = sum_req;
    }
    sp_eval_draw_leaf(
        ctx,
        sb,
        hm,
        hp,
        hs,
        hz,
        item_t37,
        item_cnt,
        n_items,
        sum_req,
        t_min,
        out_wp,
        out_ev
    );
    if (do_cache) {
        ctx.cache->store_h(h0, hm, hp, hs, hz, dk, kind_sh, 0, t_min, T, out_tp, out_wp, out_ev);
    }
    return;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
