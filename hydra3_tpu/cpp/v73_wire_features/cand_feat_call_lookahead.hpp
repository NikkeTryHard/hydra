#pragma once

#include "cand_feat_work.hpp"

namespace hydra3::tpu_host::v73_fast {

HYDRA3_TPU_ALWAYS_INLINE bool ComputeV73CandFeatWork::stage2() noexcept {
    post_mc = ctx.actor_mc;

    u64 forbid = 0ULL;

    const int tgt = ctx.target;
    const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
    const int pon_src =
        (ctx.last_player >= 0 && ctx.last_player < kPlayers && ctx.last_player != hero)
        ? ((ctx.last_player - hero + kPlayers) & 3)
        : 1;

    if (is_pon) {
        if (tgt_face < 0 || ctx.actor_mc >= kMaxMelds) {
            return false;
        }
        if (action_id == kActionPon) {
            rm1 = tgt_face;
            cnt1 = 2;
        } else {
            if (!is_five_type(tgt_face)) {
                return false;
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
            return false;
        }
        const int cidx = chi_index(action_id);
        const int rank = tgt_face % 9;
        const int lo_rank = rank - cidx;
        if (cidx < 0 || lo_rank < 0 || lo_rank > 6) {
            return false;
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
            return false;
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
        const int kf = action_id - kTileTypesWithRed;
        if (kf < 0 || kf >= kTileTypes) {
            return false;
        }
        int pon_slot = -1;
        for (int m = 0; m < ctx.actor_mc && m < kMaxMelds; ++m) {
            if (meld_is_pon(cur_melds[m]) && meld_target_type(cur_melds[m]) == kf) {
                pon_slot = m;
                break;
            }
        }
        if (pon_slot >= 0) {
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
            if (ctx.actor_mc >= kMaxMelds) {
                return false;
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
        return false;
    }
    if (cnt2 > 0 &&
        (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm2]) < cnt2)) {
        return false;
    }

    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
    }

    const int new_tsets = clamp_int(4 - post_mc, 0, 4);
    int cnt34_post[kTileTypes];
    u64 held_post_mask = 0ULL;
    int bc[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37_scratch, f), 0, 4);
        cnt34_post[f] = c;
        if (c > 0) {
            held_post_mask |= 1ULL << static_cast<u32>(f);
            if (f < 9) {
                bc[0] += c * pow5(f);
            } else if (f < 18) {
                bc[1] += c * pow5(f - 9);
            } else if (f < 27) {
                bc[2] += c * pow5(f - 18);
            } else {
                bc[3] += c * pow5(f - 27 + 2);
            }
        }
    }
    const ShDp32Fast bd0 = unpack_dp32_fast(shanten_word(tables, bc[0]));
    const ShDp32Fast bd1 = unpack_dp32_fast(shanten_word(tables, bc[1]));
    const ShDp32Fast bd2 = unpack_dp32_fast(shanten_word(tables, bc[2]));
    const ShDp32Fast bd3 = unpack_dp32_fast(shanten_word(tables, bc[3]));
    const ShDp32Fast bd01 = merge_dp32_fast(bd0, bd1);
    const ShDp32Fast bd23 = merge_dp32_fast(bd2, bd3);
    const ShDp32Fast bm_no[4] = {
        merge_dp32_fast(bd1, bd23),
        merge_dp32_fast(bd0, bd23),
        merge_dp32_fast(bd01, bd3),
        merge_dp32_fast(bd01, bd2),
    };

    if (needs_discard) {
        u64 min_sh_mask = 0ULL;
        u64 cand_d_mask = held_post_mask & ~forbid;
        while (cand_d_mask != 0ULL) {
            const int d = std::countr_zero(cand_d_mask);
            cand_d_mask &= (cand_d_mask - 1ULL);
            const int gd = (d < 9) ? 0 : ((d < 18) ? 1 : ((d < 27) ? 2 : 3));
            const int delta_d = (gd < 3) ? pow5(d - gd * 9) : pow5(d - 27 + 2);
            const ShDp32Fast dg = unpack_dp32_fast(shanten_word(tables, bc[gd] - delta_d));
            const int sh_d = combine_at_t32_fast(dg, bm_no[gd], new_tsets) - 1;
            if (sh_d < post_sh) {
                post_sh = sh_d;
                min_sh_mask = 1ULL << static_cast<u32>(d);
            } else if (sh_d == post_sh) {
                min_sh_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Precompute s_plus_dp[34] and BaseYakuDistCtx ONCE across all min_sh_mask discards.
        ShDp32Fast s_plus_dp[kTileTypes];
        BaseYakuDistCtx call_yd_ctx;
        if (post_sh > 0 && post_sh < 99 && min_sh_mask != 0ULL) {
            for (int u = 0; u < kTileTypes; ++u) {
                if (live_cnt[u] > 0 && cnt34_post[u] < 4) {
                    const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                    const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                    s_plus_dp[u] = unpack_dp32_fast(shanten_word(tables, bc[gu] + delta_u));
                }
            }
            build_base_yaku_dist_ctx(
                hand37_scratch,
                melds_scratch,
                post_mc,
                false,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives,
                call_yd_ctx
            );
            ms_post = call_yd_ctx.ms;
            has_ms_post = true;
            call_hand_dora = call_yd_ctx.hand_omote_dora;
            call_hand_aka = call_yd_ctx.hand_aka;
        }

        const bool prefer_yaku = !(post_sh <= 0 && ctx.sctx.live_wall <= 12);
        CallDiscardKeyV73 best_key{};
        u64 d_rem = min_sh_mask;
        while (d_rem != 0ULL) {
            const int d = std::countr_zero(d_rem);
            d_rem &= (d_rem - 1ULL);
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
            u64 d_wm = 0ULL;
            YakuDist16V73 yd_d{};
            if (post_sh <= 0) {
                d_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                while (wrem != 0ULL) {
                    const int w = std::countr_zero(wrem);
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
                const int gd = (d < 9) ? 0 : ((d < 18) ? 1 : ((d < 27) ? 2 : 3));
                const int delta_d = (gd < 3) ? pow5(d - gd * 9) : pow5(d - 27 + 2);
                const int dc_gd = bc[gd] - delta_d;
                const ShDp32Fast dd_gd = unpack_dp32_fast(shanten_word(tables, dc_gd));
                ShDp32Fast dm_no[4];
                if (gd == 0) {
                    const ShDp32Fast dd01 = merge_dp32_fast(dd_gd, bd1);
                    dm_no[0] = bm_no[0];
                    dm_no[1] = merge_dp32_fast(dd_gd, bd23);
                    dm_no[2] = merge_dp32_fast(dd01, bd3);
                    dm_no[3] = merge_dp32_fast(dd01, bd2);
                } else if (gd == 1) {
                    const ShDp32Fast dd01 = merge_dp32_fast(bd0, dd_gd);
                    dm_no[0] = merge_dp32_fast(dd_gd, bd23);
                    dm_no[1] = bm_no[1];
                    dm_no[2] = merge_dp32_fast(dd01, bd3);
                    dm_no[3] = merge_dp32_fast(dd01, bd2);
                } else if (gd == 2) {
                    const ShDp32Fast dd23 = merge_dp32_fast(dd_gd, bd3);
                    dm_no[0] = merge_dp32_fast(bd1, dd23);
                    dm_no[1] = merge_dp32_fast(bd0, dd23);
                    dm_no[2] = bm_no[2];
                    dm_no[3] = merge_dp32_fast(bd01, dd_gd);
                } else {
                    const ShDp32Fast dd23 = merge_dp32_fast(bd2, dd_gd);
                    dm_no[0] = merge_dp32_fast(bd1, dd23);
                    dm_no[1] = merge_dp32_fast(bd0, dd23);
                    dm_no[2] = merge_dp32_fast(bd01, dd_gd);
                    dm_no[3] = bm_no[3];
                }
                for (int u = 0; u < kTileTypes; ++u) {
                    const int lu = live_cnt[u];
                    if (lu <= 0) {
                        continue;
                    }
                    const int cu_after = cnt34_post[u] - (u == d ? 1 : 0);
                    if (cu_after >= 4) {
                        continue;
                    }
                    const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                    ShDp32Fast ug;
                    if (gu != gd) {
                        ug = s_plus_dp[u];
                    } else if (u == d) {
                        ug = (gd == 0) ? bd0 : ((gd == 1) ? bd1 : ((gd == 2) ? bd2 : bd3));
                    } else {
                        const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                        ug = unpack_dp32_fast(shanten_word(tables, dc_gd + delta_u));
                    }
                    const int nsh = combine_at_t32_fast(ug, dm_no[gu], new_tsets) - 1;
                    if (nsh < post_sh) {
                        d_uk += lu;
                    }
                }
                yd_d = eval_yaku_dist_after_remove(call_yd_ctx, d);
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
                if (post_sh <= 0) {
                    cached_post_wm = d_wm;
                    has_cached_post_wm = true;
                } else {
                    cached_post_yd = yd_d;
                    has_cached_post_yd = true;
                }
            } else if (cmp == S3Cmp::kTie) {
                best_mask |= 1ULL << static_cast<u32>(d);
                ++tie_cnt;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
        }
        post_uk = best_key.ukeire > 0 ? best_key.ukeire : 0;
    } else {
        post_sh = combine_at_t32_fast(bd01, bd23, new_tsets) - 1;
        if (post_sh <= 0) {
            cached_post_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
            has_cached_post_wm = true;
            u64 wrem = cached_post_wm & ((1ULL << 34U) - 1ULL);
            while (wrem != 0ULL) {
                const int w = std::countr_zero(wrem);
                wrem &= (wrem - 1ULL);
                post_uk += live_cnt[w];
            }
        } else {
            for (int u = 0; u < kTileTypes; ++u) {
                const int lu = live_cnt[u];
                if (lu <= 0 || cnt34_post[u] >= 4) {
                    continue;
                }
                const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                const ShDp32Fast ug = unpack_dp32_fast(shanten_word(tables, bc[gu] + delta_u));
                const int nsh = combine_at_t32_fast(ug, bm_no[gu], new_tsets) - 1;
                if (nsh < post_sh) {
                    post_uk += lu;
                }
            }
        }
    }

    return true;
}

}  // namespace hydra3::tpu_host::v73_fast
