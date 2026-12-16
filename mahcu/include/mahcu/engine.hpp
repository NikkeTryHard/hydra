// Engine entry points: reset and step, including MahJax's env-level
// postprocessing (illegal-action penalty and the in-step round transition).
#pragma once

#include "mahcu/common.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/wall.hpp"

namespace mahcu {

// The half-game Table MahJax calls "red_4p" with no placement bonus.
struct EngineConfig {
    RuleConfig rules{};
    i8 round_limit = 7;  // South-4 is index 7
    bool one_round = false;
    bool auto_round_end = true;
    // v7.1 extensions (default false preserves 100% MahJax red_4p parity):
    bool fused_riichi = false;
    bool crn_round_wall_key = false;
    // v7.2 call-resilient per-seat draw queues (default false preserves red_4p parity):
    bool per_seat_draw_queues = false;
};

// Deterministic CRN wall key from (round, honba) so same-kyoku siblings see
// identical walls regardless of earlier renchan/abort deal counts.
MAHCU_HD constexpr u32 crn_wall_key(int round_idx, int honba) noexcept {
    return (static_cast<u32>(round_idx & 0xFFFF) << 16U) | static_cast<u32>(honba & 0xFFFF);
}

MAHCU_HD inline u32 next_round_wall_key(const State& state, u32 deal, bool crn_key) noexcept {
    if (!crn_key) {
        return deal;
    }
    const bool dealer_continues = will_dealer_continue(state);
    bool any_won = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_won = any_won || state.players.has_won[player] != 0;
    }
    const int next_round = dealer_continues ? static_cast<int>(state.round.round)
                                            : static_cast<int>(state.round.round) + 1;
    const int next_honba = (!any_won || dealer_continues) ? (state.round.honba + 1) : 0;
    return crn_wall_key(next_round, next_honba);
}

MAHCU_HD inline void calc_wind(int east_player, i8* wind) {
    for (int player = 0; player < kPlayers; ++player) {
        wind[player] = static_cast<i8>((player - east_player + kPlayers) % kPlayers);
    }
}

// Equivalent to env.init: the caller has already chosen the dealer and
// shuffled the first wall.
template <bool kLazyYaku = false>
MAHCU_HD inline void reset_with_dealer(
    const Tables& tables,
    State& state,
    int dealer,
    const PreparedRound& first,
    const EngineConfig& config
) {
    reset_state(state);
    state.current_player = static_cast<i8>(dealer);
    state.round.dealer = static_cast<i8>(dealer);
    calc_wind(dealer, state.round.init_wind);
    calc_wind(dealer, state.round.seat_wind);
    state.round.round_limit = config.round_limit;
    state.round.per_seat_queues = config.per_seat_draw_queues ? 1U : 0U;
    init_round_from_prepared<kLazyYaku>(tables, state, first, config.rules);
}

// A lazily filled wall slot. `ready` distinguishes "the caller supplied the
// round's wall" from "the step must generate one only if it needs it".
struct WallSlot {
    PreparedRound round{};
    bool ready = false;
};

MAHCU_HD inline void prepare_next_wall(
    const Tables& tables,
    const RuleConfig& rules,
    u64 seed,
    u32 deal,
    WallSlot& slot
) {
    i8 wall[kPhysicalTiles];
    shuffle_wall(seed, deal, wall);
    prepare_round_assets_from_faces(tables, rules, wall, slot.round);
    slot.ready = true;
}

// One env.step, shared by the injected-wall and generated-wall callers.
// `lazy` permits a missing slot until a branch actually reads it.
template <bool kLazyYaku = false>
MAHCU_HD inline void step_core(
    const Tables& tables,
    State& state,
    int action,
    WallSlot& slot,
    u64 seed,
    u32& deal,
    const EngineConfig& config
) {
    const bool is_illegal =
        action < 0 || action >= kMaxActions || state.legal_action_mask[action] == 0;
    // MahJax's env.step keeps the entry state when it is already terminal.
    // Handle that path before touching the state: it never transitions, so the
    // 2.2 KiB pre-step copy is pure local-memory traffic in the hot kernel.
    const bool was_done = state.terminated || state.truncated;
    const int loser = state.current_player;
    if (was_done) {
        for (int player = 0; player < kPlayers; ++player) {
            state.rewards[player] = 0.0F;
        }
        if (is_illegal) {
            for (int player = 0; player < kPlayers; ++player) {
                state.rewards[player] = 3.0F;
            }
            state.rewards[loser] = -1.0F;
            state.terminated = 1;
        }
        if (state.terminated) {
            const int current = state.current_player;
            for (int action_index = 0; action_index < kMaxActions; ++action_index) {
                state.players.legal_action_mask[current][action_index] = 1;
            }
            sync_env_mask(state);
        }
        return;
    }

    const i32 previous_step_count = state.step_count;
    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = 0.0F;
    }

    if (action == kActionKyuushu && !slot.ready) {
        const u32 wall_key = config.crn_round_wall_key
            ? crn_wall_key(static_cast<int>(state.round.round), state.round.honba + 1)
            : deal;
        prepare_next_wall(tables, config.rules, seed, wall_key, slot);
        ++deal;
    }

    apply_action<kLazyYaku>(state, action, tables, slot.round, config.rules);
    // A KYUUSHU branch builds a fresh round state; the env-level counter is
    // whatever the caller's step had plus one, independent of that reset.
    state.step_count = previous_step_count + 1;

    if (state.terminated || state.truncated) {
        for (int player = 0; player < kPlayers; ++player) {
            state.rewards[player] = 0.0F;
        }
    }
    if (state.round.terminated_round && config.one_round) {
        state.terminated = 1;
    }
    if (config.auto_round_end && !config.one_round && state.round.terminated_round &&
        !state.terminated) {
        if (!slot.ready) {
            const u32 wall_key = next_round_wall_key(state, deal, config.crn_round_wall_key);
            prepare_next_wall(tables, config.rules, seed, wall_key, slot);
            ++deal;
        }
        start_next_round_or_end_game<kLazyYaku>(tables, state, slot.round, config.rules);
    }

    if (is_illegal) {
        // JAX uses the player that was to act at entry, even when the illegal
        // action also advanced the round.
        for (int player = 0; player < kPlayers; ++player) {
            state.rewards[player] = 3.0F;
        }
        state.rewards[loser] = -1.0F;
        state.terminated = 1;
    }

    if (state.terminated) {
        const int current = state.current_player;
        for (int action_index = 0; action_index < kMaxActions; ++action_index) {
            state.players.legal_action_mask[current][action_index] = 1;
        }
        sync_env_mask(state);
    }
}

// Injected-wall entry point used by parity tests and the CPU batch engine.
MAHCU_HD inline void step(
    const Tables& tables,
    State& state,
    int action,
    const PreparedRound& next_round,
    const EngineConfig& config
) {
    WallSlot slot;
    slot.round = next_round;
    slot.ready = true;
    u32 unused_deal = 0;
    step_core<false>(tables, state, action, slot, 0, unused_deal, config);
}

// External action step supporting optional single-step fused Riichi (87..124).
// When kFusedRiichi is enabled and action is in [87, 124] with kActionRiichi
// legal, executes step_core(kActionRiichi) followed immediately by
// step_core(tile_act) atomically; callers count this as one decision.
template <bool kLazyYaku = false, bool kFusedRiichi = false>
MAHCU_HD inline void step_core_external(
    const Tables& tables,
    State& state,
    int action,
    WallSlot& slot,
    u64 seed,
    u32& deal,
    const EngineConfig& config
) {
    if constexpr (kFusedRiichi) {
        if (is_fused_riichi_action(action) && !state.terminated && !state.truncated &&
            state.players.legal_action_mask[state.current_player][kActionRiichi] != 0) {
            const int tile_act = fused_riichi_discard_action(action);
            slot.ready = false;
            step_core<kLazyYaku>(tables, state, kActionRiichi, slot, seed, deal, config);
            slot.ready = false;
            step_core<kLazyYaku>(tables, state, tile_act, slot, seed, deal, config);
            return;
        }
    }
    slot.ready = false;
    step_core<kLazyYaku>(tables, state, action, slot, seed, deal, config);
}

// Generated-wall entry point: the round wall is produced only when the step
// actually transitions. This removes MahJax's per-step dead shuffle.
template <bool kLazyYaku = false>
MAHCU_HD inline void step_with_seed(
    const Tables& tables,
    State& state,
    int action,
    u64 seed,
    u32& deal,
    const EngineConfig& config
) {
    WallSlot slot;
    if (config.fused_riichi) {
        step_core_external<kLazyYaku, true>(tables, state, action, slot, seed, deal, config);
    } else {
        step_core<kLazyYaku>(tables, state, action, slot, seed, deal, config);
    }
}

// Start a fresh hanchan. `deal` advances only when a wall is drawn.
template <bool kLazyYaku = false>
MAHCU_HD inline void reset_with_seed(
    const Tables& tables,
    State& state,
    u64 seed,
    u32& deal,
    const EngineConfig& config
) {
    WallRng rng = dealer_rng_init(seed);
    const int dealer = static_cast<int>(rng_below(rng, kPlayers));
    WallSlot slot;
    const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : deal;
    prepare_next_wall(tables, config.rules, seed, wall_key, slot);
    ++deal;
    reset_with_dealer<kLazyYaku>(tables, state, dealer, slot.round, config);
}

// Cheap self-play policy for throughput measurement and smoke runs: always
// take a win, otherwise scan the legal mask from a pseudo-random offset.
MAHCU_HD inline int choose_self_play_action(const State& state, WallRng& rng) {
    if (state.legal_action_mask[kActionTsumo] != 0) {
        return kActionTsumo;
    }
    if (state.legal_action_mask[kActionRon] != 0) {
        return kActionRon;
    }
    const u32 start = rng_below(rng, static_cast<u32>(kMaxActions));
    for (int offset = 0; offset < kMaxActions; ++offset) {
        const int action =
            static_cast<int>((start + static_cast<u32>(offset)) % static_cast<u32>(kMaxActions));
        if (state.legal_action_mask[action] != 0) {
            return action;
        }
    }
    return 0;
}

}  // namespace mahcu
