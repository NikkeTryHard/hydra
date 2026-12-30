#pragma once

#include "sample_worlds_batch.hpp"

namespace hydra3::tpu_host {

struct ExtractTrueWorldsBatchResult {
    int G = 0;
    AlignedSlab<u8> worlds_4x37;  // [G, 1, 4, 37]
    AlignedSlab<u8> world_valid;  // [G, 1]
};

// Extract each root state's exact ground-truth hidden tile counts [opp0, opp1,
// opp2, wall] in the exact 37-tile red-separated format (0..33 regular + 34..36
// red 5m/5p/5s, relative to hero = root.current_player & 3), matching
// sample_conserved_worlds_b1_b2_batch, b1_cd1_u8, and
// inject_world_into_state_cpu bit-for-bit.
inline ExtractTrueWorldsBatchResult extract_true_worlds_batch(
    const State* roots,
    int G,
    const RuleConfig& rules = RuleConfig::tenhou_houou()
) {
    if (G < 0) {
        throw std::invalid_argument("extract_true_worlds_batch: G must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("extract_true_worlds_batch: null roots");
    }
    ExtractTrueWorldsBatchResult out{};
    out.G = G;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    out.worlds_4x37.allocate(gu_tot * 148U);
    out.world_valid.allocate(gu_tot);

    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& s = roots[g];
        const int hero = static_cast<int>(s.current_player) & 3;
        int unseen[37] = {};
        int zone_sz[4] = {};
        u64 genb[3] = {};
        int rmask = 0;
        belief_detail::collect_public_unseen(s, rules, hero, unseen, zone_sz, genb, rmask);

        u8 w4[4][37] = {};
        bool ok = !s.terminated;
        for (int o = 0; o < 3; ++o) {
            const int op = (hero + 1 + o) & 3;
            for (int t = 0; t < 37; ++t) {
                const int raw = static_cast<int>(s.players.hand_with_red[op][t]);
                if (raw < 0) {
                    ok = false;
                    w4[o][t] = 0U;
                } else {
                    w4[o][t] = static_cast<u8>(raw);
                }
            }
        }
        for (int t = 0; t < 37; ++t) {
            const int opp_sum = static_cast<int>(w4[0][t]) + static_cast<int>(w4[1][t]) +
                static_cast<int>(w4[2][t]);
            if (opp_sum > unseen[t]) {
                ok = false;
                w4[3][t] = 0U;
            } else {
                w4[3][t] = static_cast<u8>(unseen[t] - opp_sum);
            }
        }
        if (ok) {
            ok = belief_detail::check_world_conserved(w4, unseen, zone_sz);
        }
        std::memcpy(out.worlds_4x37.ptr + gu * 148U, w4, 148U);
        out.world_valid.ptr[gu] = ok ? 1U : 0U;
    }
    return out;
}

inline ExtractTrueWorldsBatchResult extract_true_worlds_batch(
    const std::vector<State>& roots,
    const RuleConfig& rules = RuleConfig::tenhou_houou()
) {
    return extract_true_worlds_batch(roots.data(), static_cast<int>(roots.size()), rules);
}

}  // namespace hydra3::tpu_host
