
#include "parity_support.hpp"

namespace mahcu_parity_test {

bool run_lookahead_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
) {
    // 4. lookahead(): waits, the eight yaku caches and the four claim rows.
    {
        const int la_games = 64;
        const int la_steps = 24;
        mahcu::CudaBatch la_gpu(tables.view, config, la_games, sp_seed);
        la_gpu.reset();
        la_gpu.self_play(la_steps);
        la_gpu.lookahead();
        const auto la_count = static_cast<std::size_t>(la_games);
        std::vector<mahcu::State> la_states(la_count);
        la_gpu.download_states(la_states.data());
        for (int game = 0; game < la_games; ++game) {
            const auto index = static_cast<std::size_t>(game);
            const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
            mahcu::u32 deal = 0U;
            mahcu::State cpu_state{};
            mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            mahcu::WallRng la_policy{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < la_steps; ++d) {
                if (cpu_state.terminated || cpu_state.truncated) {
                    mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                }
                const int act = mahcu::choose_self_play_action(cpu_state, la_policy);
                mahcu::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
            }
            const mahcu::State& gpu_state = la_states[index];
            const int current = cpu_state.current_player;
            bool expected_win[mahcu::kTileTypes] = {};
            mahcu::hand_can_win_all(
                tables.view,
                cpu_state.players.hand_with_red[current],
                expected_win
            );
            // The claim lanes run after the judging lanes, so they read the
            // refreshed look-ahead caches. Mirror that by judging against the
            // pre-lookahead state and then writing the results into a copy.
            mahcu::State ref_state = cpu_state;
            for (int type = 0; type < mahcu::kTileTypes; ++type) {
                ref_state.players.can_win[current][type] = expected_win[type];
                if ((gpu_state.players.can_win[current][type] != 0) != expected_win[type]) {
                    fail_state(game, la_steps, "can_win (lookahead)");
                    break;
                }
            }
            mahcu::i8 indicators[mahcu::kMaxDoraIndicators];
            mahcu::i8 ura[mahcu::kMaxDoraIndicators];
            mahcu::dora_indicators_for_state(cpu_state, indicators, ura);
            mahcu::i8 rows[2][mahcu::kTileTypes] = {};
            mahcu::dora_rows(config.rules, indicators, ura, rows);
            for (int player = 0; player < mahcu::kPlayers; ++player) {
                mahcu::i8 dora[mahcu::kTileTypes];
                mahcu::select_dora(rows, cpu_state.players.riichi[player] != 0, dora);
                for (int is_ron = 0; is_ron < 2; ++is_ron) {
                    int tile = static_cast<int>(cpu_state.round.deck[cpu_state.round.next_deck_ix]);
                    if (is_ron != 0) {
                        tile = (cpu_state.round.target >= 0)
                            ? static_cast<int>(cpu_state.round.target)
                            : static_cast<int>(cpu_state.round.last_draw);
                    }
                    const mahcu::YakuValue value = mahcu::judge_hand(
                        tables.view,
                        cpu_state,
                        config.rules,
                        player,
                        is_ron != 0,
                        tile,
                        dora
                    );
                    const int column = is_ron != 0 ? mahcu::kWinCurrentTile : mahcu::kWinNextDraw;
                    ref_state.players.has_yaku[player][column] = value.has_yaku ? 1 : 0;
                    ref_state.players.fan[player][column] = value.fan;
                    ref_state.players.fu[player][column] = value.fu;
                    const int gpu_yaku = gpu_state.players.has_yaku[player][column] ? 1 : 0;
                    if (gpu_yaku != (value.has_yaku ? 1 : 0) ||
                        gpu_state.players.fan[player][column] != value.fan ||
                        gpu_state.players.fu[player][column] != value.fu) {
                        fail_state(game, la_steps, "lookahead_yaku");
                    }
                }
            }
            if (cpu_state.round.target >= 0) {
                for (int player = 0; player < mahcu::kPlayers; ++player) {
                    mahcu::u8 expected[mahcu::kMaxActions];
                    for (int action = 0; action < mahcu::kMaxActions; ++action) {
                        expected[action] = ref_state.players.legal_action_mask[player][action];
                    }
                    mahcu::mask_after_discard_no_chi(
                        ref_state,
                        ref_state.players.hand_with_red[player],
                        player,
                        ref_state.round.target,
                        config.rules,
                        expected
                    );
                    if (std::memcmp(
                            expected,
                            gpu_state.players.legal_action_mask[player],
                            static_cast<std::size_t>(mahcu::kMaxActions)
                        ) != 0) {
                        fail_state(game, la_steps, "lookahead_claim_mask");
                    }
                }
            }
        }
        if (failures != 0) {
            return false;
        }
        std::printf("OK: CUDA lookahead() matches CPU waits/yaku/claims for %d games\n", la_games);
    }
    return true;
}

}  // namespace mahcu_parity_test
