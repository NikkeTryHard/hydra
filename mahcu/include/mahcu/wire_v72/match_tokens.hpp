#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_match_tokens(V72EncodeContext& c) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    const State& state = *c.state;
    const RuleConfig& rules = *c.rules;
    const V72EncodeMeta& meta = *c.meta;
    const int actor = c.actor;
    const int dealer = c.dealer;
    const int round_idx = c.round_idx;
    const int wall_rem = c.wall_rem;
    const float hero_draws_norm = c.hero_draws_norm;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };
    auto& open_mc = c.open_mc;
    auto& riichi_disc_slot = c.riichi_disc_slot;

    // 3. Match token 38: cols 64..111.
    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        put(38, 64 + i, rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        put(38, 76 + i, rv5[i]);
    }
    const int lid = clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1);
    for (int i = 0; i < kLambdaChoicesV72; ++i) {
        put(38, 81 + i, (i == lid) ? 1.0F : 0.0F);
    }
    put(38, 86, clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    put(38, 87, meta.rule_meta.era_year_norm);
    put(38, 88, meta.rule_meta.lobby_skill_tier);
    put(38, 89, static_cast<float>(wall_rem) / 70.0F);
    put(38, 90, clampf(static_cast<float>(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    // Match cols 96..111.
    i32 sc_sorted[4] = {};
    int dealer_rank = 0;
    int n_open_callers = 0;
    int total_kans = 0;
    for (int p = 0; p < kPlayers; ++p) {
        const int r = v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, p);
        sc_sorted[r] = state.round.score[p];
        if (p == dealer) {
            dealer_rank = r;
        }
        if (open_mc[p] > 0) {
            ++n_open_callers;
        }
        total_kans += static_cast<int>(state.players.n_kan[p]);
    }
    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt_slot = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        if (open_mc[op] > max_opp_omc) {
            max_opp_omc = open_mc[op];
        }
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < min_opp_rt_slot) {
                min_opp_rt_slot = riichi_disc_slot[op];
            }
        }
    }
    put(38, 96, hero_draws_norm);
    put(38, 97, (rules.enable_west_round && round_idx >= 7 && sc_sorted[0] < 300) ? 1.0F : 0.0F);
    put(38, 98, (rules.enable_agariyame && round_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
    put(38, 99, static_cast<float>(n_open_callers) * 0.25F);
    put(38, 100, clampf(static_cast<float>(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    put(38, 101, fdiv_exact(static_cast<float>(opp_rii_cnt), 3.0F));
    put(38, 102, opp_rii_cnt > 0 ? 1.0F : 0.0F);
    put(38,
        103,
        min_opp_rt_slot < 999
            ? clampf(fdiv_exact(static_cast<float>(min_opp_rt_slot + 1), 18.0F), 0.0F, 1.0F)
            : 0.0F);
    put(38, 104, (state.round.kan_declared || state.round.can_after_kan) ? 1.0F : 0.0F);
    put(38, 105, clampf(static_cast<float>(total_kans) * 0.25F, 0.0F, 1.0F));
    put(38,
        106,
        clampf(fdiv_exact(static_cast<float>(sc_sorted[0] - sc_sorted[3]), 300.0F), 0.0F, 2.0F));
    put(38, 107, round_idx >= 7 ? 1.0F : 0.0F);
    put(38, 108, round_idx >= 4 ? 1.0F : 0.0F);
    put(38, 109, (round_idx >= 7 && (sc_sorted[2] - sc_sorted[3]) <= 80) ? 1.0F : 0.0F);
    put(38, 110, (round_idx >= 7 && (sc_sorted[0] - sc_sorted[1]) <= 80) ? 1.0F : 0.0F);
}

}  // namespace mahcu
