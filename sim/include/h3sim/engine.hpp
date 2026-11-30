// Engine entry points: reset and step, including MahJax's env-level
// postprocessing (illegal-action penalty and the in-step round transition).
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/round.hpp"
#include "h3sim/rules.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"
#include "h3sim/wall.hpp"

namespace h3sim {

// The half-game Table MahJax calls "red_4p" with no placement bonus.
struct EngineConfig {
    RuleConfig rules{};
    i8 round_limit = 7; // South-4 is index 7
    bool one_round = false;
    bool auto_round_end = true;
};

H3SIM_HD inline void calc_wind(int east_player, i8 *wind) {
    for (int player = 0; player < kPlayers; ++player) {
        wind[player] = static_cast<i8>((player - east_player + kPlayers) % kPlayers);
    }
}

// Equivalent to env.init: the caller has already chosen the dealer and
// shuffled the first wall.
template <bool kLazyYaku = false>
H3SIM_HD inline void reset_with_dealer(const Tables &tables, State &state, int dealer,
                                       const PreparedRound &first, const EngineConfig &config) {
    reset_state(state);
    state.current_player = static_cast<i8>(dealer);
    state.round.dealer = static_cast<i8>(dealer);
    calc_wind(dealer, state.round.init_wind);
    calc_wind(dealer, state.round.seat_wind);
    state.round.round_limit = config.round_limit;
    init_round_from_prepared<kLazyYaku>(tables, state, first, config.rules);
}

// A lazily filled wall slot. `ready` distinguishes "the caller supplied the
// round's wall" from "the step must generate one only if it needs it".
struct WallSlot {
    PreparedRound round{};
    bool ready = false;
};

H3SIM_HD inline void prepare_next_wall(const Tables &tables, const RuleConfig &rules, u64 seed,
                                       u32 deal, WallSlot &slot) {
    i8 wall[kPhysicalTiles];
    shuffle_wall(seed, deal, wall);
    prepare_round_assets_from_faces(tables, rules, wall, slot.round);
    slot.ready = true;
}

// One env.step, shared by the injected-wall and generated-wall callers.
// `lazy` permits a missing slot until a branch actually reads it.
template <bool kLazyYaku = false>
H3SIM_HD inline void step_core(const Tables &tables, State &state, int action, WallSlot &slot,
                               u64 seed, u32 &deal, const EngineConfig &config) {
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
        prepare_next_wall(tables, config.rules, seed, deal, slot);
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
            prepare_next_wall(tables, config.rules, seed, deal, slot);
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
H3SIM_HD inline void step(const Tables &tables, State &state, int action,
                          const PreparedRound &next_round, const EngineConfig &config) {
    WallSlot slot;
    slot.round = next_round;
    slot.ready = true;
    u32 unused_deal = 0;
    step_core<false>(tables, state, action, slot, 0, unused_deal, config);
}

// Generated-wall entry point: the round wall is produced only when the step
// actually transitions. This removes MahJax's per-step dead shuffle.
template <bool kLazyYaku = false>
H3SIM_HD inline void step_with_seed(const Tables &tables, State &state, int action, u64 seed,
                                    u32 &deal, const EngineConfig &config) {
    WallSlot slot;
    step_core<kLazyYaku>(tables, state, action, slot, seed, deal, config);
}

// Start a fresh hanchan. `deal` advances only when a wall is drawn.
template <bool kLazyYaku = false>
H3SIM_HD inline void reset_with_seed(const Tables &tables, State &state, u64 seed, u32 &deal,
                                     const EngineConfig &config) {
    WallRng rng{seed ^ 0xA5A5A5A5DEADBEEFULL};
    const int dealer = static_cast<int>(rng_below(rng, kPlayers));
    WallSlot slot;
    prepare_next_wall(tables, config.rules, seed, deal, slot);
    ++deal;
    reset_with_dealer<kLazyYaku>(tables, state, dealer, slot.round, config);
}

// Cheap self-play policy for throughput measurement and smoke runs: always
// take a win, otherwise scan the legal mask from a pseudo-random offset.
H3SIM_HD inline int choose_self_play_action(const State &state, WallRng &rng) {
    if (state.legal_action_mask[kActionTsumo] != 0) {
        return kActionTsumo;
    }
    if (state.legal_action_mask[kActionRon] != 0) {
        return kActionRon;
    }
    const u32 start = rng_below(rng, static_cast<u32>(kMaxActions));
    for (int offset = 0; offset < kMaxActions; ++offset) {
        const int action = static_cast<int>((start + static_cast<u32>(offset)) %
                                            static_cast<u32>(kMaxActions));
        if (state.legal_action_mask[action] != 0) {
            return action;
        }
    }
    return 0;
}

} // namespace h3sim
