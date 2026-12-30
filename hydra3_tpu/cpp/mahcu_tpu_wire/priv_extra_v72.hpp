#pragma once
#include "v8_ext16_tokens.hpp"

// clang-format off
#include "mahcu_tpu_wire/priv_extra_v72_work.hpp"
#include "mahcu_tpu_wire/priv_extra_features.hpp"
#include "mahcu_tpu_wire/priv_extra_aux_outputs.hpp"
// clang-format on

namespace hydra3::tpu_host {

using namespace mahcu;

inline void encode_priv_extra_v72(
    const Tables& tables,
    const State& state,
    u16* out_extra_39x16,
    u8* out_b1_cd1_4x37 = nullptr,
    u64* out_b2_wait3 = nullptr,
    u64* out_b2_danger3 = nullptr,
    const RuleConfig* rules_opt = nullptr,
    bool privq_factorization_a = false
) noexcept {
    EncodePrivExtraV72Work work(
        tables,
        state,
        out_extra_39x16,
        out_b1_cd1_4x37,
        out_b2_wait3,
        out_b2_danger3,
        rules_opt,
        privq_factorization_a
    );
    work.stage1();
    work.stage2();
}

}  // namespace hydra3::tpu_host
