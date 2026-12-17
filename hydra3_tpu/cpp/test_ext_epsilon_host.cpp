// Pure-CPU verification test for Hydra3 v7.2 Epsilon-Prism v760 host encoder (`ext_epsilon_tpu.hpp`):
//   1. Starting & mid-game single-state encoding (`encode_epsilon_single`): strict embedding table
//      bounds, finite scalars, RulePrior normalization, valid action/transition links, and 100%
//      legal MahCu actions (including fused Riichi 87..124).
//   2. Multi-threaded `prepare_epsilon_batch_mt` bit-exact parity vs `encode_epsilon_single` across
//      mixed batches with trivial bypasses, calls, riichi, and kan-dora events.
//   3. Dynamic event bucket estimation (`estimate_epsilon_ev_bucket`) and zero-tail padding.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ext_epsilon_tpu.hpp"
#include "mahcu/action.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using namespace mahcu;
using namespace hydra3::tpu_ext;

constexpr int kEmbG[11] = {0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19};
constexpr int kOffG[11] = {0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143};
constexpr int kEmbP[15] = {0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20};
constexpr int kOffP[15] = {0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223};
constexpr int kEmbT[12] = {0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15};
constexpr int kOffT[12] = {0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84};
constexpr int kEmbE[8] = {0, 1, 2, 6, 7, 8, 9, 10};
constexpr int kOffE[8] = {0, 8, 13, 54, 59, 94, 99, 104};
constexpr int kEmbC[16] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
constexpr int kOffC[16] =
    {0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249};

bool action_is_legal_fused(const State& s, int act) noexcept {
    if (act >= 0 && act < kMaxActions) {
        return s.legal_action_mask[act] != 0U;
    }
    if (is_fused_riichi_action(act)) {
        if (s.legal_action_mask[kActionRiichi] == 0U) {
            return false;
        }
        const int d = fused_riichi_discard_action(act);
        return (d >= 0 && d < kMaxActions && s.legal_action_mask[d] != 0U);
    }
    return false;
}

bool validate_single_row(const State& st, const EpsilonSingleRow& row, const char* tag) {
    if (row.overflow) {
        std::fprintf(stderr, "FAIL [%s]: unexpected overflow\n", tag);
        return false;
    }
    if (row.is_trivial) {
        if (!action_is_legal_fused(st, row.quick_action)) {
            std::fprintf(stderr, "FAIL [%s]: illegal trivial action %d\n", tag, row.quick_action);
            return false;
        }
        return true;
    }
    if (row.n_events < 0 || row.n_events > kEpsMaxEvents) {
        std::fprintf(stderr, "FAIL [%s]: n_events=%d out of bounds\n", tag, row.n_events);
        return false;
    }
    if (row.n_trans <= 0 || row.n_trans > kEpsMaxTrans) {
        std::fprintf(stderr, "FAIL [%s]: n_trans=%d out of bounds\n", tag, row.n_trans);
        return false;
    }
    if (row.n_actions <= 0 || row.n_actions > kEpsMaxActions) {
        std::fprintf(stderr, "FAIL [%s]: n_actions=%d out of bounds\n", tag, row.n_actions);
        return false;
    }
    if (!std::isfinite(row.round_scalar)) {
        std::fprintf(stderr, "FAIL [%s]: non-finite round_scalar\n", tag);
        return false;
    }
    for (int k = 0; k < 11; ++k) {
        const int id = row.round_cat[static_cast<std::size_t>(kEmbG[k])] + kOffG[k];
        if (id < 0 || id >= 149) {
            std::fprintf(stderr, "FAIL [%s]: tableG idx %d out of [0,149)\n", tag, id);
            return false;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 15; ++k) {
            const int id =
                row.seat_cat[static_cast<std::size_t>(r * kEpsSeatCatW + kEmbP[k])] + kOffP[k];
            if (id < 0 || id >= 238) {
                std::fprintf(stderr, "FAIL [%s]: tableP idx %d out of [0,238)\n", tag, id);
                return false;
            }
        }
        for (int j = 0; j < kEpsSeatScalarW; ++j) {
            if (!std::isfinite(
                    row.seat_scalar[static_cast<std::size_t>(r * kEpsSeatScalarW + j)]
                )) {
                std::fprintf(stderr, "FAIL [%s]: non-finite seat_scalar\n", tag);
                return false;
            }
        }
    }
    for (int c = 0; c < 34; ++c) {
        for (int k = 0; k < 12; ++k) {
            const int id =
                row.tile_cat[static_cast<std::size_t>(c * kEpsTileCatW + kEmbT[k])] + kOffT[k];
            if (id < 0 || id >= 91) {
                std::fprintf(stderr, "FAIL [%s]: tableT idx %d out of [0,91)\n", tag, id);
                return false;
            }
        }
    }
    for (int e = 0; e < row.n_events; ++e) {
        for (int k = 0; k < 8; ++k) {
            const int id =
                row.event_cat[static_cast<std::size_t>(e * kEpsEventCatW + kEmbE[k])] + kOffE[k];
            if (id < 0 || id >= 193) {
                std::fprintf(stderr, "FAIL [%s]: tableE idx %d out of [0,193)\n", tag, id);
                return false;
            }
        }
        if (!std::isfinite(row.event_scalar[static_cast<std::size_t>(e)])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite event_scalar\n", tag);
            return false;
        }
    }
    const std::size_t S = static_cast<std::size_t>(kEpsFixed + row.n_events);
    if (row.rel_codes.size() != S * S * 2U) {
        std::fprintf(stderr, "FAIL [%s]: rel_codes size mismatch\n", tag);
        return false;
    }
    for (int t = 0; t < row.n_trans; ++t) {
        for (int k = 0; k < 16; ++k) {
            const int id =
                row.trans_cat[static_cast<std::size_t>(t * kEpsTransCatW + kEmbC[k])] + kOffC[k];
            if (id < 0 || id >= 255) {
                std::fprintf(stderr, "FAIL [%s]: tableC idx %d out of [0,255)\n", tag, id);
                return false;
            }
        }
        for (int j = 0; j < kEpsTransScalarW; ++j) {
            if (!std::isfinite(
                    row.trans_scalar[static_cast<std::size_t>(t * kEpsTransScalarW + j)]
                )) {
                std::fprintf(stderr, "FAIL [%s]: non-finite trans_scalar\n", tag);
                return false;
            }
        }
        for (int j = 0; j < kEpsDiscardExactW; ++j) {
            if (!std::isfinite(
                    row.discard_exact[static_cast<std::size_t>(t * kEpsDiscardExactW + j)]
                )) {
                std::fprintf(stderr, "FAIL [%s]: non-finite discard_exact\n", tag);
                return false;
            }
        }
        for (int k = 0; k < kEpsFixed; ++k) {
            const int cd = row.trans_code[static_cast<std::size_t>(t * kEpsFixed + k)];
            if (cd < 0 || cd >= kEpsCandCodes) {
                std::fprintf(stderr, "FAIL [%s]: trans_code %d out of [0,109)\n", tag, cd);
                return false;
            }
        }
    }
    double prior_sum = 0.0;
    for (int a = 0; a < row.n_actions; ++a) {
        const std::size_t off = static_cast<std::size_t>(a * kEpsActionColW);
        const int tf = row.action_col[off + 1U];
        const int tc = row.action_col[off + 2U];
        const int role = row.action_col[off + 3U];
        const int base_act = row.action_col[off + 4U];
        const int rep = row.action_col[off + 5U];
        if (tf < 0 || tf >= row.n_trans || tc < 0 || tf + tc > row.n_trans) {
            std::fprintf(
                stderr,
                "FAIL [%s]: invalid transition span [%d, +%d) vs n_trans=%d\n",
                tag,
                tf,
                tc,
                row.n_trans
            );
            return false;
        }
        if (role < 0 || role > 7) {
            std::fprintf(stderr, "FAIL [%s]: invalid action role %d\n", tag, role);
            return false;
        }
        if (base_act < -1 || base_act >= row.n_actions) {
            std::fprintf(stderr, "FAIL [%s]: invalid base_act %d\n", tag, base_act);
            return false;
        }
        if (rep < 0 || rep >= row.n_actions) {
            std::fprintf(stderr, "FAIL [%s]: invalid rep %d\n", tag, rep);
            return false;
        }
        for (int j = 0; j < kEpsActionExactW; ++j) {
            if (!std::isfinite(
                    row.action_exact[static_cast<std::size_t>(a * kEpsActionExactW + j)]
                )) {
                std::fprintf(stderr, "FAIL [%s]: non-finite action_exact\n", tag);
                return false;
            }
        }
        const float pr = row.prior[static_cast<std::size_t>(a)];
        if (!std::isfinite(pr) || pr <= 0.0F) {
            std::fprintf(stderr, "FAIL [%s]: invalid prior %g\n", tag, static_cast<double>(pr));
            return false;
        }
        prior_sum += static_cast<double>(pr);
        const int mid = row.cand_mahcu_actions[static_cast<std::size_t>(a)];
        if (!action_is_legal_fused(st, mid)) {
            std::fprintf(stderr, "FAIL [%s]: illegal cand_mahcu_action %d\n", tag, mid);
            return false;
        }
    }
    if (std::abs(prior_sum - 1.0) > 1.0e-3) {
        std::fprintf(stderr, "FAIL [%s]: prior_sum=%.6f != 1.0\n", tag, prior_sum);
        return false;
    }
    return true;
}

bool compare_batch_slot_vs_single(
    const EpsilonBatchBuffers& buf,
    int slot,
    const EpsilonSingleRow& ref
) {
    const std::size_t s = static_cast<std::size_t>(slot);
    if (buf.n_events[s] != ref.n_events || buf.n_trans[s] != ref.n_trans ||
        buf.n_actions[s] != ref.n_actions) {
        return false;
    }
    if (std::memcmp(
            buf.round_cat.data() + s * kEpsRoundCatW,
            ref.round_cat.data(),
            kEpsRoundCatW * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    if (buf.round_scalar[s] != ref.round_scalar) {
        return false;
    }
    if (std::memcmp(
            buf.seat_cat.data() + s * 4U * kEpsSeatCatW,
            ref.seat_cat.data(),
            4U * kEpsSeatCatW * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.seat_scalar.data() + s * 4U * kEpsSeatScalarW,
            ref.seat_scalar.data(),
            4U * kEpsSeatScalarW * sizeof(float)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.tile_cat.data() + s * 34U * kEpsTileCatW,
            ref.tile_cat.data(),
            34U * kEpsTileCatW * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    const std::size_t E = static_cast<std::size_t>(ref.n_events);
    const std::size_t E_cap = static_cast<std::size_t>(buf.max_ev);
    if (E > 0U) {
        if (std::memcmp(
                buf.event_cat.data() + s * E_cap * kEpsEventCatW,
                ref.event_cat.data(),
                E * kEpsEventCatW * sizeof(std::int32_t)
            ) != 0) {
            return false;
        }
        if (std::memcmp(
                buf.event_scalar.data() + s * E_cap,
                ref.event_scalar.data(),
                E * sizeof(float)
            ) != 0) {
            return false;
        }
    }
    const std::size_t S_val = static_cast<std::size_t>(kEpsFixed + ref.n_events);
    const std::size_t S_cap = static_cast<std::size_t>(kEpsFixed + buf.max_ev);
    const std::int16_t* b_rel = buf.rel_codes.data() + s * S_cap * S_cap * 2U;
    for (std::size_t q = 0U; q < S_val; ++q) {
        if (std::memcmp(
                b_rel + q * S_cap * 2U,
                ref.rel_codes.data() + q * S_val * 2U,
                S_val * 2U * sizeof(std::int16_t)
            ) != 0) {
            return false;
        }
    }
    const std::size_t T = static_cast<std::size_t>(ref.n_trans);
    const std::size_t T_cap = static_cast<std::size_t>(buf.max_tr);
    if (std::memcmp(
            buf.trans_cat.data() + s * T_cap * kEpsTransCatW,
            ref.trans_cat.data(),
            T * kEpsTransCatW * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.trans_scalar.data() + s * T_cap * kEpsTransScalarW,
            ref.trans_scalar.data(),
            T * kEpsTransScalarW * sizeof(float)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.trans_code.data() + s * T_cap * kEpsFixed,
            ref.trans_code.data(),
            T * kEpsFixed * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.discard_exact.data() + s * T_cap * kEpsDiscardExactW,
            ref.discard_exact.data(),
            T * kEpsDiscardExactW * sizeof(float)
        ) != 0) {
        return false;
    }
    const std::size_t A = static_cast<std::size_t>(ref.n_actions);
    const std::size_t A_cap = static_cast<std::size_t>(buf.max_act);
    if (std::memcmp(
            buf.action_col.data() + s * A_cap * kEpsActionColW,
            ref.action_col.data(),
            A * kEpsActionColW * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.action_exact.data() + s * A_cap * kEpsActionExactW,
            ref.action_exact.data(),
            A * kEpsActionExactW * sizeof(float)
        ) != 0) {
        return false;
    }
    if (std::memcmp(buf.prior.data() + s * A_cap, ref.prior.data(), A * sizeof(float)) != 0) {
        return false;
    }
    if (std::memcmp(
            buf.cand_mahcu_actions.data() + s * A_cap,
            ref.cand_mahcu_actions.data(),
            A * sizeof(std::int32_t)
        ) != 0) {
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    TableSet ts{};
    std::string err;
    if (!load_tables(tables_dir, ts, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }

    EngineConfig cfg{};
    cfg.fused_riichi = true;
    cfg.crn_round_wall_key = true;

    constexpr int kGames = 64;
    std::vector<State> states(kGames);
    std::vector<u32> deals(kGames, 0U);
    std::vector<int> all_lanes(kGames);
    for (int g = 0; g < kGames; ++g) {
        reset_with_seed(ts.view, states[static_cast<std::size_t>(g)], 91000ULL + g, deals[g], cfg);
        all_lanes[static_cast<std::size_t>(g)] = g;
    }

    // 1. Verify starting states with encode_epsilon_single
    for (int g = 0; g < kGames; ++g) {
        EpsilonSingleRow row{};
        const bool need_nn =
            encode_epsilon_single(states[static_cast<std::size_t>(g)], ts.view, row);
        if (!need_nn || row.n_events != 0 || row.n_actions < 2) {
            std::fprintf(
                stderr,
                "FAIL: opening state g=%d expected non-trivial turn, got need_nn=%d ev=%d act=%d\n",
                g,
                need_nn ? 1 : 0,
                row.n_events,
                row.n_actions
            );
            return 1;
        }
        if (!validate_single_row(states[static_cast<std::size_t>(g)], row, "start")) {
            return 1;
        }
    }
    std::printf("[TEST 1] Starting states single-row encoding PASS (%d games)\n", kGames);

    // 2. Roll out 120 steps per game verifying single-row invariants + MT batch bit-exact parity
    EpsilonBatchBuffers batch_buf{};
    std::vector<int> nn_lanes(kGames, -1);
    std::vector<int> quick_actions(kGames, -1);
    int total_nn = 0;
    int total_quick = 0;
    int max_ev_seen = 0;
    int max_tr_seen = 0;
    int max_act_seen = 0;
    int riichi_cands_seen = 0;

    for (int step = 0; step < 120; ++step) {
        const int ev_bucket = estimate_epsilon_ev_bucket(states.data(), all_lanes.data(), kGames);
        const int n_nn = prepare_epsilon_batch_mt(
            states.data(),
            ts.view,
            all_lanes.data(),
            kGames,
            batch_buf,
            ev_bucket,
            kEpsMaxTrans,
            kEpsMaxActions,
            nn_lanes.data(),
            quick_actions.data(),
            4
        );
        if (batch_buf.overflow_count != 0) {
            std::fprintf(
                stderr,
                "FAIL: step=%d unexpected batch overflow=%d (ev_bucket=%d)\n",
                step,
                batch_buf.overflow_count,
                ev_bucket
            );
            return 1;
        }
        if (batch_buf.actual_max_ev > max_ev_seen) {
            max_ev_seen = batch_buf.actual_max_ev;
        }
        if (batch_buf.actual_max_tr > max_tr_seen) {
            max_tr_seen = batch_buf.actual_max_tr;
        }
        if (batch_buf.actual_max_act > max_act_seen) {
            max_act_seen = batch_buf.actual_max_act;
        }
        total_nn += n_nn;
        total_quick += (kGames - n_nn);

        // Verify bit-exact parity between MT batch slots and encode_epsilon_single
        for (int slot = 0; slot < n_nn; ++slot) {
            const int lane = nn_lanes[static_cast<std::size_t>(slot)];
            EpsilonSingleRow ref{};
            const bool need_nn =
                encode_epsilon_single(states[static_cast<std::size_t>(lane)], ts.view, ref, true);
            if (!need_nn ||
                !validate_single_row(states[static_cast<std::size_t>(lane)], ref, "midgame")) {
                return 1;
            }
            if (!compare_batch_slot_vs_single(batch_buf, slot, ref)) {
                std::fprintf(
                    stderr,
                    "FAIL: MT batch mismatch vs single at step=%d slot=%d lane=%d\n",
                    step,
                    slot,
                    lane
                );
                return 1;
            }
            for (int act_id : ref.cand_mahcu_actions) {
                if (is_fused_riichi_action(act_id)) {
                    ++riichi_cands_seen;
                }
            }
        }

        // Step every game with a legal action produced by the encoder
        std::vector<int> chosen_act(kGames, kActionDummy);
        for (int g = 0; g < kGames; ++g) {
            if (quick_actions[static_cast<std::size_t>(g)] >= 0) {
                chosen_act[static_cast<std::size_t>(g)] =
                    quick_actions[static_cast<std::size_t>(g)];
            }
        }
        for (int slot = 0; slot < n_nn; ++slot) {
            const int lane = nn_lanes[static_cast<std::size_t>(slot)];
            const int na = batch_buf.n_actions[static_cast<std::size_t>(slot)];
            const int pick = (step + lane) % na;
            chosen_act[static_cast<std::size_t>(lane)] =
                batch_buf.cand_mahcu_actions
                    [static_cast<std::size_t>(slot) * kEpsMaxActions +
                     static_cast<std::size_t>(pick)];
        }
        for (int g = 0; g < kGames; ++g) {
            State& st = states[static_cast<std::size_t>(g)];
            if (st.terminated) {
                reset_with_seed(ts.view, st, 95000ULL + g + step * 1000ULL, deals[g], cfg);
                continue;
            }
            const int act = chosen_act[static_cast<std::size_t>(g)];
            if (!action_is_legal_fused(st, act)) {
                std::fprintf(stderr, "FAIL: step=%d g=%d illegal chosen act=%d\n", step, g, act);
                return 1;
            }
            step_with_seed(ts.view, st, act, 91000ULL + g, deals[g], cfg);
        }
    }

    // 3. Verify tail zeroing helper cleanly zeros padded batch rows
    batch_buf.zero_slot_range(0, kGames);
    for (int g = 0; g < kGames; ++g) {
        if (batch_buf.n_events[static_cast<std::size_t>(g)] != 0 ||
            batch_buf.n_actions[static_cast<std::size_t>(g)] != 0) {
            std::fprintf(stderr, "FAIL: zero_slot_range did not zero counters\n");
            return 1;
        }
    }

    std::printf(
        "[TEST 2] 120-step x %d-game MT parity PASS | nn=%d quick=%d | max_ev=%d max_tr=%d "
        "max_act=%d | fused_riichi_cands=%d\n",
        kGames,
        total_nn,
        total_quick,
        max_ev_seen,
        max_tr_seen,
        max_act_seen,
        riichi_cands_seen
    );
    return 0;
}
