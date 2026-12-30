#pragma once
#include "priv_extra_v72.hpp"

// clang-format off
#include "mahcu_tpu_wire/v73_ext_cand_work.hpp"
#include "mahcu_tpu_wire/v73_ext_cand_public.hpp"
#include "mahcu_tpu_wire/v73_ext_cand_danger_yaku.hpp"
#include "mahcu_tpu_wire/v73_ext_cand_ready_ev.hpp"
// clang-format on

namespace hydra3::tpu_host {

using namespace mahcu;

// Additive Stage S4 (wire_version=7) encoder writing tok_ext_u16 [39, 16] BF16 and
// cand_feat_u16 [32, 16] BF16 without touching frozen v7.2 cols 0..127.
// Strictly leak-free: zero reads of opponent hands, wall deck, ura-dora, or pending_winners;
// on public_view == true or terminated/truncated, cand_feat_u16 and all hand-private tok_ext
// columns are strictly zeroed and seen[] excludes Hero's concealed hand.

inline void encode_v73_ext_and_cand_feat(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const ShantenOutV71& sh,
    const i8* desc_bk_32x16,
    int legal_count,
    int ev_len_v73,
    bool public_view,
    u16* out_tok_ext_39x16,
    u16* out_cand_feat_32x16,
    const V72SharedForV73* v73_shared_opt = nullptr
) noexcept {
    EncodeV73ExtAndCandFeatWork work(
        tables,
        state,
        rules,
        meta,
        sh,
        desc_bk_32x16,
        legal_count,
        ev_len_v73,
        public_view,
        out_tok_ext_39x16,
        out_cand_feat_32x16,
        v73_shared_opt
    );
    if (!work.stage1()) {
        return;
    }
    if (!work.stage2()) {
        return;
    }
    work.stage3();
}

}  // namespace hydra3::tpu_host
