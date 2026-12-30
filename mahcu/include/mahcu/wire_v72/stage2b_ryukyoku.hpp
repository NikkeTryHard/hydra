#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_stage2b_ryukyoku(
    V72EncodeContext& c,
    const AgariCertRuleParams& cert_rules
) {
    using namespace token_wire_detail;

    const State& state = *c.state;
    const int actor = c.actor;
    const int dealer = c.dealer;
    const int round_idx = c.round_idx;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };

    // 4a. Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114).
    {
        RyukyokuV72In ry_in{};
        for (int p = 0; p < kPlayers; ++p) {
            ry_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
            ry_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
        }
        ry_in.actor = actor;
        ry_in.dealer = dealer;
        ry_in.round_num = round_idx;
        ry_in.cert_rules = cert_rules;
        const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
        put(38, 118, ry.match38_118_tenpai_1v3_gain);
        put(38, 119, ry.match38_119_tenpai_2v2_gain);
        put(38, 120, ry.match38_120_tenpai_3v1_gain);
        put(38, 121, ry.match38_121_noten_1v3_loss);
        put(38, 122, ry.match38_122_noten_2v2_loss);
        put(38, 123, ry.match38_123_noten_3v1_loss);
        put(38, 124, ry.match38_124_noten_ends_4th);
        put(38, 125, ry.match38_125_noten_locks_1st_ends);
        put(35, 112, ry.opp0_noten_drops_below_hero);
        put(35, 113, ry.opp0_tenpai_passes_hero);
        put(35, 114, ry.opp0_is_dealer_renchan_risk);
        put(36, 112, ry.opp1_noten_drops_below_hero);
        put(36, 113, ry.opp1_tenpai_passes_hero);
        put(36, 114, ry.opp1_is_dealer_renchan_risk);
        put(37, 112, ry.opp2_noten_drops_below_hero);
        put(37, 113, ry.opp2_tenpai_passes_hero);
        put(37, 114, ry.opp2_is_dealer_renchan_risk);
    }
}

}  // namespace mahcu
