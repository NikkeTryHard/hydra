#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave16_lean_conformance_guards() {
    // 1. sinkhorn_6_4x37: 1e-12 floor, finite guards for NaN/+inf, and single-active-row zero w.
    {
        int ru[37] = {};
        for (int t = 0; t < 10; ++t) {
            ru[t] = 2;
        }
        const int rc_single[4] = {0, 0, 0, 20};
        float w_bad[4][37] = {};
        w_bad[3][0] = 0.0F;
        w_bad[3][1] = 1.0e-10F;
        w_bad[3][2] = std::numeric_limits<float>::quiet_NaN();
        w_bad[3][3] = std::numeric_limits<float>::infinity();
        for (int t = 4; t < 10; ++t) {
            w_bad[3][t] = 0.5F;
        }
        float q_out[4][37] = {};
        belief_detail::sinkhorn_6_4x37(ru, rc_single, w_bad, q_out);
        for (int t = 0; t < 10; ++t) {
            if (!std::isfinite(q_out[3][t]) || std::fabs(q_out[3][t] - 2.0F) > 1.0e-4F) {
                std::fprintf(
                    stderr,
                    "FAIL[27-sk]: single-row sinkhorn t=%d got=%.6f (exp 2.0)\n",
                    t,
                    q_out[3][t]
                );
                return false;
            }
        }

        // 2. sample_one_conserved_world_raw with NaN/+inf/1e-10 b1 weights stays conserved.
        belief_detail::BeliefGameMeta meta{};
        for (int t = 0; t < 20; ++t) {
            meta.unseen_37[t] = 2;
        }
        meta.zone_sz[0] = 13;
        meta.zone_sz[1] = 13;
        meta.zone_sz[2] = 0;
        meta.zone_sz[3] = 14;
        float b1_bad[4 * 37];
        for (int i = 0; i < 4 * 37; ++i) {
            b1_bad[i] = 1.0e-10F;
        }
        b1_bad[0] = std::numeric_limits<float>::quiet_NaN();
        b1_bad[1] = std::numeric_limits<float>::infinity();
        b1_bad[37 + 2] = -std::numeric_limits<float>::infinity();
        for (bool is_def : {false, true}) {
            u8 w4[4][37] = {};
            belief_detail::sample_one_conserved_world_raw(
                meta,
                b1_bad,
                nullptr,
                0x16A55ULL,
                is_def ? 1 : 0,
                is_def,
                1.0F / 1.35F,
                0.0F,
                w4
            );
            if (!belief_detail::check_world_conserved(w4, meta.unseen_37, meta.zone_sz)) {
                std::fprintf(
                    stderr,
                    "FAIL[27-wb1]: world conservation failed for is_def=%d with non-finite b1\n",
                    is_def ? 1 : 0
                );
                return false;
            }
        }
    }

    // 3. build_belief_game_meta ORs state_genb into gb_3x34_opt so river overflow (>24) survives.
    {
        State st{};
        reset_state(st);
        st.current_player = 0;
        st.players.discard_counts[1] = 25;
        for (int i = 0; i < kMaxRiverTiles; ++i) {
            st.players.river[1][i] = river_pack_discard(1, false, false);
            st.round.action_history[0][i] = 1;
            st.round.action_history[1][i] = 1;
            st.round.action_history[2][i] = 0;
        }
        // Overflow discard #25 by seat 1 (opp 0): Haku (face 31).
        st.round.action_history[0][24] = 1;
        st.round.action_history[1][24] = 31;
        st.round.action_history[2][24] = 0;
        st.round.round_step = 25;
        u8 gb_zero[3 * 34] = {};
        belief_detail::BeliefGameMeta meta{};
        belief_detail::build_belief_game_meta(
            st,
            RuleConfig::tenhou_houou(),
            gb_zero,
            nullptr,
            meta
        );
        if (((meta.genb[0] >> 31U) & 1ULL) == 0ULL) {
            std::fprintf(
                stderr,
                "FAIL[27-genb]: river-overflow discard #25 (face 31) lost when gb_3x34_opt!=null\n"
            );
            return false;
        }
    }

    std::printf(
        "[TEST 27] Wave-16 Lean conformance: sinkhorn 1e-12/isfinite floor, wb1 non-finite "
        "conservation, and build_belief_game_meta state_genb OR under river overflow OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
