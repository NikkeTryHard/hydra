#pragma once
#include "shanten_fast.hpp"

// clang-format off
#include "mahcu_tpu_wire/tokens_v72_work.hpp"
#include "mahcu_tpu_wire/tokens_v72_base_rows.hpp"
#include "mahcu_tpu_wire/tokens_v72_history_dora.hpp"
#include "mahcu_tpu_wire/tokens_v72_danger_rows.hpp"
#include "mahcu_tpu_wire/tokens_v72_stage2b_features.hpp"
// clang-format on

namespace hydra3::tpu_host {

using namespace mahcu;

inline void encode_actor_tokens_v72_fast(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr,
    V72SharedForV73* v73_shared_opt = nullptr,
    u16* out_v8_ext_bf16 = nullptr
) noexcept {
    EncodeActorTokensV72Work work(
        tables,
        state,
        rules,
        meta,
        public_view,
        out_bf16,
        shanten_out_opt,
        v73_shared_opt,
        out_v8_ext_bf16
    );
    work.stage1();
    work.stage2();
    work.stage3();
    work.stage4();
}

}  // namespace hydra3::tpu_host
