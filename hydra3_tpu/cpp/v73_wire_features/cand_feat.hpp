#pragma once
#include "dama_waits.hpp"

// clang-format off
#include "v73_wire_features/cand_feat_work.hpp"
#include "v73_wire_features/cand_feat_actions.hpp"
#include "v73_wire_features/cand_feat_call_lookahead.hpp"
#include "v73_wire_features/cand_feat_finalize.hpp"
// clang-format on

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

inline CandFeatV73Out compute_v73_cand_feat_fast(
    const Tables& tables,
    const CandFeatV73Ctx& ctx,
    CandFeatFastPrecomp& pre,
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
    const ShantenOutV71& sh
) noexcept {
    ComputeV73CandFeatWork work(
        tables,
        ctx,
        pre,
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
        sh
    );
    if (!work.stage1()) {
        return work.out;
    }
    if (!work.stage2()) {
        return work.out;
    }
    return work.stage3();
}

}  // namespace hydra3::tpu_host::v73_fast
