#pragma once

#include "mahcu/wire_v73/cand_feat_meld_state.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE void cand_feat_meld_select(
    const CandFeatEvalContext& ec,
    CandFeatMeldState& st
) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    const Tables& tables = *ec.tables;
    const int* live_cnt = ec.live_cnt;
    const i8* omote_dora = ec.omote_dora;
    i8* hand37_scratch = st.hand37_scratch;
    u16* melds_scratch = st.melds_scratch;
    const u64 forbid = st.forbid;
    const int post_mc = st.post_mc;
    const int new_tsets = st.new_tsets;
    const int bc0 = st.bc0;
    const int bc1 = st.bc1;
    const int bc2 = st.bc2;
    const int bc3 = st.bc3;
    const auto bd0 = st.bd0;
    const auto bd1 = st.bd1;
    const auto bd2 = st.bd2;
    const auto bd3 = st.bd3;
    const auto bd01 = st.bd01;
    const auto bd23 = st.bd23;
    const auto bm_no0 = st.bm_no0;
    const auto bm_no1 = st.bm_no1;
    const auto bm_no2 = st.bm_no2;
    const auto bm_no3 = st.bm_no3;
    int& post_sh = st.post_sh;
    int& post_uk = st.post_uk;
    int& best_d = st.best_d;
    int& best_d_rm = st.best_d_rm;
    u64& best_mask = st.best_mask;
    int& tie_cnt = st.tie_cnt;
    auto safety_of = [&](int df) noexcept -> float {
        return cand_feat_safety_of(ec, df);
    };

    if (st.needs_discard) {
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
}

}  // namespace mahcu
