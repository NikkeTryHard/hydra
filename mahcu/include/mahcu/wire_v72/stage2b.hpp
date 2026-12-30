#pragma once

#include "mahcu/wire_v72/encode_context.hpp"
#include "mahcu/wire_v72/stage2b_dama_and_claim.hpp"
#include "mahcu/wire_v72/stage2b_offered.hpp"
#include "mahcu/wire_v72/stage2b_ryukyoku.hpp"

namespace mahcu {

inline void v72_encode_stage2b(V72EncodeContext& c) {
    using namespace token_wire_detail;

    const State& state = *c.state;
    const RuleConfig& rules = *c.rules;

    // 4. Stage 2B / 2B+ (wire_version=6, cols 112..127): leak-free offered-win, Dama-vs-Riichi
    // placement utility, Ryukyoku tenpai-vs-noten swing, and 13-tile post-call lookahead.
    // Strictly zeroed when public_view == true or terminal/truncated (guaranteed by memset above).
    const bool active = (state.terminated == 0 && state.truncated == 0);
    if (!c.public_view && active) {
        const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
        const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
        const int actor_mc = static_cast<int>(state.players.meld_counts[c.actor]);
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );

        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - c.seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }

        v72_encode_stage2b_ryukyoku(c, cert_rules);
        v72_encode_stage2b_offered(c, cert_rules, can_tsumo, can_ron, actor_mc, live_or_unseen);
        v72_encode_stage2b_dama_and_claim(c, cert_rules, actor_mc, live_or_unseen, unseen_total);
    }
}

}  // namespace mahcu
