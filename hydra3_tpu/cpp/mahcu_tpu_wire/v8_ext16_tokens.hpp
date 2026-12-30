#pragma once
#include "tokens_v72.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

// Convenience wrapper encoding wire_version=8 (v6_ext16): exact v6 [39, 128] tok_pub +
// 16-col S_3-equivariant tok_ext [39, 16] (Breakthroughs A+B+C, strictly zeroed on public_view).
inline void encode_v8_ext16_tokens(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_tok_pub_bf16,
    u16* out_tok_ext_39x16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    encode_actor_tokens_v72_fast(
        tables,
        state,
        rules,
        meta,
        public_view,
        out_tok_pub_bf16,
        shanten_out_opt,
        nullptr,
        out_tok_ext_39x16
    );
}

}  // namespace hydra3::tpu_host
