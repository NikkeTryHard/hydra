#ifndef HYDRA3_AIVAT_MJAI_ENCODE_PRIV_CUH
#define HYDRA3_AIVAT_MJAI_ENCODE_PRIV_CUH

#include "types.cuh"

namespace hydra3::aivat {

// Factorization-A privileged [39, 128] token encoder:
// NEVER reads st.round.deck or st.round.ura_dora_indicators (both must be -1).
// Populates wall_bag / wall_red5 / opp_wait_live strictly from unified pre-reveal unseen37
// scaled by (wall_rem / N_unseen) and forces col 119 & rows 35..37 col 118 == 0.0F!
inline void encode_priv_tokens_factorA(
    const mahcu::Tables& tables,
    const mahcu::State& st_in,
    const int unseen37[37],
    int n_unseen,
    int wall_rem,
    U16* out_priv_bf16
) noexcept {
    mahcu::State st = st_in;
    // Hard enforce zero deck / zero ura indicators!
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i)
        st.round.deck[i] = -1;
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d)
        st.round.ura_dora_indicators[d] = -1;
    st.round.last_deck_ix = 14;
    st.round.next_deck_ix = static_cast<mahcu::i32>(14 + std::max(0, wall_rem) - 1);

    mahcu::RuleConfig rules{};
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;
    meta.privq_factorization_a = true;
    mahcu::encode_priv_tokens_v72(tables, st, rules, meta, out_priv_bf16);

    // Overwrite wall-derived cols strictly from unified unseen37 * (wall_rem / n_unseen)
    const float scale = (n_unseen > 0)
        ? (static_cast<float>(std::max(0, wall_rem)) / static_cast<float>(n_unseen))
        : 0.0F;
    int u34[34] = {};
    for (int f = 0; f < 34; ++f)
        u34[f] = unseen37[f];
    u34[4] += unseen37[34];
    u34[13] += unseen37[35];
    u34[22] += unseen37[36];
    const int u_red5 = unseen37[34] + unseen37[35] + unseen37[36];

    auto put = [&](int row, int col, float v) {
        out_priv_bf16[row * mahcu::kPrivTokenWidthV72 + col] =
            mahcu::token_wire_detail::float_to_bfloat16_bits(v);
    };

    for (int f = 0; f < 34; ++f) {
        put(f, 115, static_cast<float>(u34[f]) * scale * 0.25F);
        put(f, 119, 0.0F);  // strictly zero ura_mult
    }
    put(38, 112, std::clamp(static_cast<float>(u_red5) * scale / 3.0F, 0.0F, 1.0F));

    mahcu::BeliefTargetsV71 bel{};
    mahcu::extract_belief_targets_v71(st, bel, &tables);
    const int actor = static_cast<int>(st.current_player);
    float sum_opp_wait_exp = 0.0F;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        float opp_wait_exp = 0.0F;
        for (int f = 0; f < 34; ++f) {
            if (((bel.b2b_waits[o] >> static_cast<U32>(f)) & 1ULL) != 0ULL) {
                opp_wait_exp += static_cast<float>(u34[f]) * scale;
            }
        }
        sum_opp_wait_exp += opp_wait_exp;
        const float wait_norm = std::clamp(opp_wait_exp / 32.0F, 0.0F, 1.0F);
        put(35 + o, 113, wait_norm);
        put(35 + o, 118, 0.0F);  // strictly zero ura_cnt
        put(35 + o, 124, !mahcu::is_furiten(st.players, op) ? wait_norm : 0.0F);
    }
    put(38, 121, std::clamp(sum_opp_wait_exp / 32.0F, 0.0F, 1.0F));
}

}  // namespace hydra3::aivat

#endif
