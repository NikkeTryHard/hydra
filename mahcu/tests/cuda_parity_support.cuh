#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace cuda_parity_test {

inline int g_failures = 0;

inline void fail_msg(int game, int step, const char* field) {
    if (g_failures < 32) {
        std::printf("MISMATCH game=%d step=%d field=%s\n", game, step, field);
    }
    ++g_failures;
}

#define CHECK_ARR(game, step, left, right, member)                              \
    do {                                                                        \
        if (std::memcmp(left.member, right.member, sizeof(left.member)) != 0) { \
            fail_msg(game, step, #member);                                      \
        }                                                                       \
    } while (false)

#define CHECK_VAL(game, step, left, right, member) \
    do {                                           \
        if (left.member != right.member) {         \
            fail_msg(game, step, #member);         \
        }                                          \
    } while (false)

inline void compare_states_exact(
    int game,
    int step,
    const mahcu::State& cpu,
    const mahcu::State& gpu,
    bool check_yaku = false
) {
    CHECK_VAL(game, step, cpu, gpu, current_player);
    CHECK_ARR(game, step, cpu, gpu, legal_action_mask);
    CHECK_VAL(game, step, cpu, gpu, step_count);
    CHECK_ARR(game, step, cpu, gpu, rewards);
    CHECK_ARR(game, step, cpu, gpu, pending_rewards);
    CHECK_ARR(game, step, cpu, gpu, pending_winners);
    CHECK_VAL(game, step, cpu, gpu, terminated);
    CHECK_VAL(game, step, cpu, gpu, truncated);

    const mahcu::PlayerState& c = cpu.players;
    const mahcu::PlayerState& g = gpu.players;
    CHECK_ARR(game, step, c, g, hand);
    CHECK_ARR(game, step, c, g, hand_with_red);
    CHECK_ARR(game, step, c, g, legal_action_mask);
    CHECK_ARR(game, step, c, g, can_win);
    if (check_yaku) {
        CHECK_ARR(game, step, c, g, has_yaku);
        CHECK_ARR(game, step, c, g, fan);
        CHECK_ARR(game, step, c, g, fu);
    }
    CHECK_ARR(game, step, c, g, melds);
    CHECK_ARR(game, step, c, g, meld_counts);
    CHECK_ARR(game, step, c, g, river);
    CHECK_ARR(game, step, c, g, discard_counts);
    CHECK_ARR(game, step, c, g, riichi);
    CHECK_ARR(game, step, c, g, riichi_declared);
    CHECK_ARR(game, step, c, g, double_riichi);
    CHECK_ARR(game, step, c, g, ippatsu);
    CHECK_ARR(game, step, c, g, furiten_by_discard);
    CHECK_ARR(game, step, c, g, furiten_by_pass);
    CHECK_ARR(game, step, c, g, is_hand_concealed);
    CHECK_ARR(game, step, c, g, pon);
    CHECK_ARR(game, step, c, g, has_won);
    CHECK_ARR(game, step, c, g, n_kan);
    CHECK_ARR(game, step, c, g, has_nagashi_mangan);

    const mahcu::RoundState& cr = cpu.round;
    const mahcu::RoundState& gr = gpu.round;
    CHECK_ARR(game, step, cr, gr, action_history);
    CHECK_VAL(game, step, cr, gr, round_step);
    CHECK_VAL(game, step, cr, gr, history_overflow);
    CHECK_VAL(game, step, cr, gr, round);
    CHECK_VAL(game, step, cr, gr, round_limit);
    CHECK_VAL(game, step, cr, gr, terminated_round);
    CHECK_VAL(game, step, cr, gr, honba);
    CHECK_VAL(game, step, cr, gr, kyotaku);
    CHECK_ARR(game, step, cr, gr, init_wind);
    CHECK_ARR(game, step, cr, gr, seat_wind);
    CHECK_VAL(game, step, cr, gr, dealer);
    CHECK_ARR(game, step, cr, gr, order_points);
    CHECK_ARR(game, step, cr, gr, score);
    CHECK_ARR(game, step, cr, gr, deck);
    CHECK_VAL(game, step, cr, gr, next_deck_ix);
    CHECK_VAL(game, step, cr, gr, last_deck_ix);
    CHECK_VAL(game, step, cr, gr, draw_next);
    CHECK_VAL(game, step, cr, gr, last_draw);
    CHECK_VAL(game, step, cr, gr, last_player);
    CHECK_ARR(game, step, cr, gr, dora_indicators);
    CHECK_ARR(game, step, cr, gr, ura_dora_indicators);
    CHECK_VAL(game, step, cr, gr, is_abortive_draw_normal);
    CHECK_VAL(game, step, cr, gr, dummy_count);
    CHECK_VAL(game, step, cr, gr, is_haitei);
    CHECK_VAL(game, step, cr, gr, target);
    CHECK_VAL(game, step, cr, gr, n_kan_doras);
    CHECK_VAL(game, step, cr, gr, kan_declared);
    CHECK_VAL(game, step, cr, gr, can_after_kan);
    CHECK_VAL(game, step, cr, gr, can_robbing_kan);
    CHECK_ARR(game, step, cr, gr, seat_draw_cnt);
    CHECK_VAL(game, step, cr, gr, per_seat_queues);
}

inline void verify_deck_invariants(int game, int step, const mahcu::State& st) {
    if (st.round.per_seat_queues == 0U) {
        fail_msg(game, step, "per_seat_queues==0");
        return;
    }
    int sum_cnt = 0;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        sum_cnt += static_cast<int>(st.round.seat_draw_cnt[p]);
    }
    const int expected_draws = mahcu::kFirstDrawIndex - st.round.next_deck_ix;
    if (sum_cnt != expected_draws) {
        fail_msg(game, step, "seat_draw_cnt_sum!=draws");
    }
    int sentinel_cnt = 0;
    for (int i = 0; i < mahcu::kDeadWallTiles; ++i) {
        if (static_cast<mahcu::u8>(st.round.deck[i]) >=
            static_cast<mahcu::u8>(mahcu::kTileTypesWithRed)) {
            fail_msg(game, step, "dead_wall_corrupted");
            break;
        }
    }
    for (int i = mahcu::kDeadWallTiles; i <= mahcu::kFirstDrawIndex; ++i) {
        const mahcu::u8 v = static_cast<mahcu::u8>(st.round.deck[i]);
        if (v == mahcu::kDrawnDeckSentinel) {
            ++sentinel_cnt;
        } else if (v >= static_cast<mahcu::u8>(mahcu::kTileTypesWithRed)) {
            fail_msg(game, step, "invalid_live_deck_tile");
            break;
        }
    }
    if (sentinel_cnt != expected_draws) {
        fail_msg(game, step, "sentinel_cnt!=draws");
    }
}

// Greedy meld/kan policy to drive heavy calls, 4-kan rounds, and >18-draw seat
// overflows so every branch of peek_seat_draw_ix + fast_hot/yaku/kan/cold fires.
inline int choose_call_heavy_action(const mahcu::State& st, mahcu::WallRng& rng) {
    if (st.legal_action_mask[mahcu::kActionOpenKan] != 0U) {
        return mahcu::kActionOpenKan;
    }
    for (int a = mahcu::kTileTypesWithRed; a < mahcu::kActionTsumogiri; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            return a;
        }
    }
    if (st.legal_action_mask[mahcu::kActionPonRed] != 0U) {
        return mahcu::kActionPonRed;
    }
    if (st.legal_action_mask[mahcu::kActionPon] != 0U) {
        return mahcu::kActionPon;
    }
    for (int a = mahcu::kActionChiL; a <= mahcu::kActionChiRRed; ++a) {
        if (st.legal_action_mask[a] != 0U) {
            return a;
        }
    }
    return mahcu::choose_self_play_action(st, rng);
}

// Never-call policy to verify zero-call bijection equivalence with linear wall.
inline int choose_no_call_action(const mahcu::State& st, mahcu::WallRng& rng) {
    if (st.legal_action_mask[mahcu::kActionTsumo] != 0U) {
        return mahcu::kActionTsumo;
    }
    if (st.legal_action_mask[mahcu::kActionRon] != 0U) {
        return mahcu::kActionRon;
    }
    if (st.legal_action_mask[mahcu::kActionPass] != 0U) {
        return mahcu::kActionPass;
    }
    const mahcu::u32 start = mahcu::rng_below(rng, static_cast<mahcu::u32>(mahcu::kMaxActions));
    for (int off = 0; off < mahcu::kMaxActions; ++off) {
        const int act = static_cast<int>(
            (start + static_cast<mahcu::u32>(off)) % static_cast<mahcu::u32>(mahcu::kMaxActions)
        );
        if (st.legal_action_mask[act] == 0U) {
            continue;
        }
        if (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri) {
            continue;  // skip self-kan
        }
        return act;
    }
    return mahcu::choose_self_play_action(st, rng);
}

bool run_self_play_2048_parity(const mahcu::Tables& tables);
bool run_forced_meld_kan_overflow_stress(const mahcu::Tables& tables);
bool run_zero_call_identity_test(const mahcu::Tables& tables);
bool run_marginal_uniformity_100k(const mahcu::Tables& tables);
bool run_chi_pon_crn_sync_test(const mahcu::Tables& tables);

}  // namespace cuda_parity_test
