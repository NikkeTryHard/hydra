#pragma once

#include "mahcu/wire_v72/base_and_history.hpp"
#include "mahcu/wire_v72/encode_context.hpp"
#include "mahcu/wire_v72/match_tokens.hpp"
#include "mahcu/wire_v72/seat_tokens.hpp"
#include "mahcu/wire_v72/stage2b.hpp"
#include "mahcu/wire_v72/tile_tokens.hpp"

namespace mahcu {

// Encodes lossless [39, 128] public spatial tokens (BF16) cleanly extending v7.1 [39, 64].
// Zero hidden-hand leakage: reads only hero hand (when !public_view) and strictly public table
// state (rivers, melds, dora indicators, scores, rules, discrete lambda conditioning).
inline void encode_actor_tokens_v72(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    u16 base64[kTokenFloatsV71];
    int opp_first_slot[3][kTileTypes];
    V72EncodeContext context{
        tables,
        state,
        rules,
        meta,
        public_view,
        out_bf16,
        shanten_out_opt,
        base64,
        opp_first_slot
    };
    v72_encode_base_tokens(context);
    v72_encode_history_and_rivers(context);
    v72_encode_tile_tokens(context);
    v72_encode_seat_tokens(context);
    v72_encode_match_tokens(context);
    v72_encode_stage2b(context);
}

}  // namespace mahcu
