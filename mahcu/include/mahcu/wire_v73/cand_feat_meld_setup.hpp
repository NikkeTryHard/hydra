#pragma once

#include "mahcu/wire_v73/cand_feat_meld_state.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE bool cand_feat_meld_setup(
    const CandFeatEvalContext& ec,
    CandFeatMeldState& st
) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    const Tables& tables = *ec.tables;
    const int action_id = ec.action_id;
    i8* hand37_scratch = st.hand37_scratch = ec.hand37_scratch;
    const u16* cur_melds = st.cur_melds = ec.cur_melds;
    u16* melds_scratch = st.melds_scratch = ec.melds_scratch;

    // 5. Pon / PonRed / Chi-L/M/R / Chi-L/M/R-Red / Daiminkan / Ankan / Kakan
    const bool is_pon = (action_id == kActionPon || action_id == kActionPonRed);
    const bool is_chi = is_chi_action(action_id);
    const bool is_open_kan = (action_id == kActionOpenKan);
    const bool is_self_kan = is_self_kan_action(action_id);
    if (!is_pon && !is_chi && !is_open_kan && !is_self_kan) {
        return false;
    }

    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    int& rm1 = st.rm1;
    int& cnt1 = st.cnt1;
    int& rm2 = st.rm2;
    int& cnt2 = st.cnt2;
    int& post_mc = st.post_mc;
    bool& post_conc = st.post_conc;
    bool& needs_discard = st.needs_discard;
    bool& is_red_call = st.is_red_call;
    int& kan_disc_danger_face = st.kan_disc_danger_face;
    u64& forbid = st.forbid;

    const int tgt = ctx.target;
    const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
    const int pon_src =
        (ctx.last_player >= 0 && ctx.last_player < kPlayers && ctx.last_player != ec.hero)
        ? ((ctx.last_player - ec.hero + kPlayers) & 3)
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
        // Self-kan: Ankan or Kakan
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

    // Apply meld removal in place (restored before return).
    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
    }

    int& new_tsets = st.new_tsets;
    int& bc0 = st.bc0;
    int& bc1 = st.bc1;
    int& bc2 = st.bc2;
    int& bc3 = st.bc3;
    new_tsets = clamp_int(4 - post_mc, 0, 4);
    bc0 = 0;
    bc1 = 0;
    bc2 = 0;
    bc3 = static_cast<int>(kSuitCodeCount);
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
    auto& bd0 = st.bd0;
    auto& bd1 = st.bd1;
    auto& bd2 = st.bd2;
    auto& bd3 = st.bd3;
    auto& bd01 = st.bd01;
    auto& bd23 = st.bd23;
    auto& bm_no0 = st.bm_no0;
    auto& bm_no1 = st.bm_no1;
    auto& bm_no2 = st.bm_no2;
    auto& bm_no3 = st.bm_no3;
    bd0 = stage2b_detail::unpack_dp32(shanten_word(tables, bc0));
    bd1 = stage2b_detail::unpack_dp32(shanten_word(tables, bc1));
    bd2 = stage2b_detail::unpack_dp32(shanten_word(tables, bc2));
    bd3 = stage2b_detail::unpack_dp32(shanten_word(tables, bc3));
    bd01 = stage2b_detail::merge_dp32(bd0, bd1);
    bd23 = stage2b_detail::merge_dp32(bd2, bd3);
    bm_no0 = stage2b_detail::merge_dp32(bd1, bd23);
    bm_no1 = stage2b_detail::merge_dp32(bd0, bd23);
    bm_no2 = stage2b_detail::merge_dp32(bd01, bd3);
    bm_no3 = stage2b_detail::merge_dp32(bd01, bd2);

    st.post_sh = 99;
    st.post_uk = 0;
    st.best_d = -1;
    st.best_d_rm = -1;
    st.best_mask = 0ULL;
    st.tie_cnt = 0;
    return true;
}

}  // namespace mahcu
