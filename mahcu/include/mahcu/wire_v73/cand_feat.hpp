#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"
#include "mahcu/wire_v73/cand_feat_discard.hpp"
#include "mahcu/wire_v73/cand_feat_kyuushu.hpp"
#include "mahcu/wire_v73/cand_feat_meld.hpp"
#include "mahcu/wire_v73/cand_feat_pass.hpp"
#include "mahcu/wire_v73/cand_feat_ron_tsumo.hpp"

namespace mahcu {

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
    using namespace token_wire_detail;

    CandFeatEvalContext ec(
        tables,
        ctx,
        action_id,
        desc_kind,
        desc_pri_face,
        desc_pri_red,
        hand37_scratch,
        cur_melds,
        melds_scratch,
        live_cnt,
        omote_dora,
        max_danger_1meld_34,
        sh,
        disc_ev_by_face,
        post_disc_dist_by_face,
        post_disc_dist_valid
    );

    // 1. Ron / Tsumo
    if (action_id == kActionRon || action_id == kActionTsumo ||
        desc_kind == token_wire_detail::kKindRon || desc_kind == token_wire_detail::kKindTsumo) {
        return eval_cand_feat_ron_tsumo(ec);
    }

    // 2. Kyuushu
    if (action_id == kActionKyuushu || desc_kind == token_wire_detail::kKindAbortNineTerminals) {
        return eval_cand_feat_kyuushu(ec);
    }

    // 3. Pass
    if (action_id == kActionPass || desc_kind == token_wire_detail::kKindPass) {
        return eval_cand_feat_pass(ec);
    }

    // 4. Discard / Tsumogiri / RiichiDiscard
    const bool is_rii_act =
        is_fused_riichi_action(action_id) || desc_kind == token_wire_detail::kKindRiichiDiscard;
    const bool is_disc_act = is_discard_action(action_id) || action_id == kActionTsumogiri ||
        is_rii_act || desc_kind == token_wire_detail::kKindDiscard ||
        desc_kind == token_wire_detail::kKindTsumogiri;
    if (is_disc_act) {
        return eval_cand_feat_discard(ec);
    }

    // 5. Pon / PonRed / Chi-L/M/R / Chi-L/M/R-Red / Daiminkan / Ankan / Kakan
    return eval_cand_feat_meld(ec);
}

}  // namespace mahcu
