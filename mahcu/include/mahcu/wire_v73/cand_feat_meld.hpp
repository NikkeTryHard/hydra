#pragma once

#include "mahcu/wire_v73/cand_feat_meld_score.hpp"
#include "mahcu/wire_v73/cand_feat_meld_select.hpp"
#include "mahcu/wire_v73/cand_feat_meld_setup.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out
eval_cand_feat_meld(const CandFeatEvalContext& ec) noexcept {
    CandFeatV73Out out{};
    CandFeatMeldState st{};
    if (!cand_feat_meld_setup(ec, st)) {
        return out;
    }
    cand_feat_meld_select(ec, st);
    cand_feat_meld_score(ec, st, out);
    return out;
}

}  // namespace mahcu
