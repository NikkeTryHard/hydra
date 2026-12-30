#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out
eval_cand_feat_kyuushu(const CandFeatEvalContext& ec) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    CandFeatV73Out out{};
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

}  // namespace mahcu
