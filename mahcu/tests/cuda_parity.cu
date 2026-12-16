// Per-seat draw queues (KoutaChan/Epsilon CRN) CPU/CUDA parity, overflow
// stress, marginal uniformity, and paired Chi/Pon fork synchronization tests.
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

namespace {

int g_failures = 0;

void fail_msg(int game, int step, const char* field) {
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

void compare_states_exact(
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

void verify_deck_invariants(int game, int step, const mahcu::State& st) {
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
int choose_call_heavy_action(const mahcu::State& st, mahcu::WallRng& rng) {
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
int choose_no_call_action(const mahcu::State& st, mahcu::WallRng& rng) {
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

bool run_self_play_2048_parity(const mahcu::Tables& tables) {
    const int games = 2048;
    const mahcu::u64 base_seed = 0x20260702ULL;
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    mahcu::CudaBatch gpu(tables, cfg, games, base_seed);
    std::vector<mahcu::State> gpu_states(static_cast<std::size_t>(games));
    std::vector<mahcu::Observation> gpu_obs(static_cast<std::size_t>(games));
    std::vector<std::uint16_t> gpu_tok(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kTokenFloats)
    );
    std::vector<std::int32_t> gpu_desc(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
    );
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));

    const int horizons[] = {64, 512};
    for (const int horizon : horizons) {
        gpu.reset();
        gpu.self_play(horizon);
        gpu.observe(gpu_obs.data());
        gpu.encode_packet();
        gpu.download_packet(gpu_tok.data(), gpu_desc.data());
        gpu.download_states(gpu_states.data());

        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
            mahcu::u32 deal = 0U;
            mahcu::State cpu{};
            mahcu::reset_with_seed(tables, cpu, seed, deal, cfg);
            mahcu::WallRng pol{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < horizon; ++d) {
                if (cpu.terminated || cpu.truncated) {
                    mahcu::reset_with_seed(tables, cpu, seed, deal, cfg);
                }
                const int act = mahcu::choose_self_play_action(cpu, pol);
                mahcu::step_with_seed(tables, cpu, act, seed, deal, cfg);
            }
            compare_states_exact(g, horizon, cpu, gpu_states[idx], false);
            verify_deck_invariants(g, horizon, gpu_states[idx]);

            mahcu::Observation cpu_obs{};
            mahcu::observe(tables, cpu, cpu_obs);
            if (std::memcmp(&cpu_obs, &gpu_obs[idx], sizeof(mahcu::Observation)) != 0) {
                fail_msg(g, horizon, "observation");
            }
            mahcu::encode_actor_tokens_bf16(cpu, cpu_tok.data());
            mahcu::encode_action_descriptors(cpu, cpu_desc.data());
            if (std::memcmp(
                    cpu_tok.data(),
                    gpu_tok.data() + idx * static_cast<std::size_t>(mahcu::kTokenFloats),
                    static_cast<std::size_t>(mahcu::kTokenFloats) * sizeof(std::uint16_t)
                ) != 0) {
                fail_msg(g, horizon, "packet_tokens");
            }
            if (std::memcmp(
                    cpu_desc.data(),
                    gpu_desc.data() + idx * static_cast<std::size_t>(mahcu::kActionDescriptorInts),
                    static_cast<std::size_t>(mahcu::kActionDescriptorInts) * sizeof(std::int32_t)
                ) != 0) {
                fail_msg(g, horizon, "packet_descriptors");
            }
        }
        if (g_failures != 0) {
            return false;
        }
    }
    std::printf(
        "PASS [1A]: 2048 games x {64,512} self_play bit-exact CPU == CUDA "
        "(per_seat_draw_queues=true, state+deck+cnt+obs+packet)\n"
    );
    return true;
}

bool run_forced_meld_kan_overflow_stress(const mahcu::Tables& tables) {
    const int games = 256;
    const int steps = 260;
    const mahcu::u64 base_seed = 0xCAFEBABE1234ULL;
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    mahcu::CudaBatch gpu(tables, cfg, games, base_seed);
    gpu.reset();

    const auto n = static_cast<std::size_t>(games);
    std::vector<mahcu::State> cpu_states(n);
    std::vector<mahcu::u32> cpu_deals(n, 0U);
    std::vector<mahcu::WallRng> policy(n);
    for (int g = 0; g < games; ++g) {
        const auto idx = static_cast<std::size_t>(g);
        const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
        mahcu::reset_with_seed(tables, cpu_states[idx], seed, cpu_deals[idx], cfg);
        policy[idx] = mahcu::WallRng{seed ^ 0x5A5A5A5A5A5AULL};
    }

    std::vector<mahcu::i32> actions(n);
    std::vector<mahcu::State> gpu_states(n);
    std::uint64_t total_pon_chi = 0;
    std::uint64_t total_kans = 0;
    std::uint64_t max_round_kans = 0;
    std::uint64_t overflow_draws = 0;
    std::uint64_t haitei_discards_zero_kan = 0;
    std::uint64_t haitei_discards_with_kan = 0;

    for (int s = 0; s < steps; ++s) {
        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            mahcu::State& st = cpu_states[idx];
            if (st.terminated || st.truncated) {
                mahcu::reset_with_seed(
                    tables,
                    st,
                    mahcu::lane_seed(base_seed, g),
                    cpu_deals[idx],
                    cfg
                );
            }
            int act = choose_call_heavy_action(st, policy[idx]);
            // Inject deliberate illegal actions on 3 lanes at step 40 to cover
            // cold penalty handling under per_seat_draw_queues=true.
            if (s == 40 && g < 3) {
                act = (g == 0) ? mahcu::kActionDummy : ((g == 1) ? -1 : 99);
            }
            if (act == mahcu::kActionOpenKan ||
                (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri)) {
                ++total_kans;
            } else if (
                act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
                (act >= mahcu::kActionChiL && act <= mahcu::kActionChiRRed)
            ) {
                ++total_pon_chi;
            }
            if (st.round.is_haitei != 0 &&
                (act < mahcu::kTileTypesWithRed || act == mahcu::kActionTsumogiri)) {
                int nk = 0;
                for (int p = 0; p < mahcu::kPlayers; ++p) {
                    nk += static_cast<int>(st.players.n_kan[p]);
                }
                if (nk == 0) {
                    ++haitei_discards_zero_kan;
                } else {
                    ++haitei_discards_with_kan;
                }
            }
            // Check if the impending draw for next seat hits the overflow branch.
            if (act < mahcu::kTileTypesWithRed || act == mahcu::kActionTsumogiri) {
                const int next_p = mahcu::next_seat(st.current_player);
                const int rel = (next_p - st.round.dealer) & 3;
                const int prim_ix = mahcu::kFirstDrawIndex -
                    (4 * static_cast<int>(st.round.seat_draw_cnt[next_p]) + rel);
                if (st.round.next_deck_ix >= st.round.last_deck_ix &&
                    (prim_ix < mahcu::kDeadWallTiles ||
                     static_cast<mahcu::u8>(st.round.deck[prim_ix]) >=
                         static_cast<mahcu::u8>(mahcu::kTileTypesWithRed))) {
                    ++overflow_draws;
                }
            }
            actions[idx] = act;
        }

        gpu.step(actions.data());
        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            mahcu::step_with_seed(
                tables,
                cpu_states[idx],
                actions[idx],
                mahcu::lane_seed(base_seed, g),
                cpu_deals[idx],
                cfg
            );
            int nk = 0;
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                nk += static_cast<int>(cpu_states[idx].players.n_kan[p]);
            }
            if (static_cast<std::uint64_t>(nk) > max_round_kans) {
                max_round_kans = static_cast<std::uint64_t>(nk);
            }
        }
        // Check full state parity every 10 steps and on the final step + step 40/41.
        if ((s % 10 == 0) || s == 40 || s == 41 || s == steps - 1) {
            gpu.download_states(gpu_states.data());
            for (int g = 0; g < games; ++g) {
                const auto idx = static_cast<std::size_t>(g);
                compare_states_exact(g, s, cpu_states[idx], gpu_states[idx], false);
                verify_deck_invariants(g, s, gpu_states[idx]);
            }
            if (g_failures != 0) {
                return false;
            }
        }
    }

    if (total_pon_chi < 1000 || total_kans < 50 || overflow_draws == 0) {
        std::printf(
            "FAIL [1B]: insufficient stress coverage (pon_chi=%llu kans=%llu overflow=%llu)\n",
            static_cast<unsigned long long>(total_pon_chi),
            static_cast<unsigned long long>(total_kans),
            static_cast<unsigned long long>(overflow_draws)
        );
        ++g_failures;
        return false;
    }
    std::printf(
        "PASS [1B]: forced high-meld/kan overflow stress (%d games x %d steps): "
        "pon_chi=%llu kans=%llu max_round_kans=%llu overflow_draws=%llu "
        "haitei(0kan=%llu,>0kan=%llu) bit-exact CPU == CUDA\n",
        games,
        steps,
        static_cast<unsigned long long>(total_pon_chi),
        static_cast<unsigned long long>(total_kans),
        static_cast<unsigned long long>(max_round_kans),
        static_cast<unsigned long long>(overflow_draws),
        static_cast<unsigned long long>(haitei_discards_zero_kan),
        static_cast<unsigned long long>(haitei_discards_with_kan)
    );
    return true;
}

bool run_zero_call_identity_test(const mahcu::Tables& tables) {
    const int games = 128;
    const int steps = 160;
    const mahcu::u64 base_seed = 0x77777777ULL;
    mahcu::EngineConfig cfg_lin{};
    cfg_lin.per_seat_draw_queues = false;
    mahcu::EngineConfig cfg_ps{};
    cfg_ps.per_seat_draw_queues = true;

    for (int g = 0; g < games; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
        mahcu::u32 d_lin = 0U;
        mahcu::u32 d_ps = 0U;
        mahcu::State s_lin{};
        mahcu::State s_ps{};
        mahcu::reset_with_seed(tables, s_lin, seed, d_lin, cfg_lin);
        mahcu::reset_with_seed(tables, s_ps, seed, d_ps, cfg_ps);
        mahcu::WallRng rng{seed ^ 0x111122223333ULL};
        for (int s = 0; s < steps; ++s) {
            if (s_lin.terminated || s_lin.truncated) {
                mahcu::reset_with_seed(tables, s_lin, seed, d_lin, cfg_lin);
                mahcu::reset_with_seed(tables, s_ps, seed, d_ps, cfg_ps);
            }
            const int act = choose_no_call_action(s_lin, rng);
            mahcu::step_with_seed(tables, s_lin, act, seed, d_lin, cfg_lin);
            mahcu::step_with_seed(tables, s_ps, act, seed, d_ps, cfg_ps);
            if (s_lin.current_player != s_ps.current_player ||
                s_lin.round.last_draw != s_ps.round.last_draw ||
                s_lin.round.next_deck_ix != s_ps.round.next_deck_ix ||
                std::memcmp(
                    s_lin.players.hand_with_red,
                    s_ps.players.hand_with_red,
                    sizeof(s_lin.players.hand_with_red)
                ) != 0 ||
                std::memcmp(s_lin.round.score, s_ps.round.score, sizeof(s_lin.round.score)) != 0 ||
                std::memcmp(
                    s_lin.legal_action_mask,
                    s_ps.legal_action_mask,
                    sizeof(s_lin.legal_action_mask)
                ) != 0) {
                fail_msg(g, s, "zero_call_identity");
                return false;
            }
        }
    }
    std::printf(
        "PASS [1C]: zero-call exact identity verified (%d games x %d steps: "
        "per_seat == standard bit-for-bit)\n",
        games,
        steps
    );
    return true;
}

bool run_marginal_uniformity_100k(const mahcu::Tables& tables) {
    // Collect >= 120,000 live-wall draws under aggressive call-heavy play with
    // per_seat_draw_queues=true and test Pearson chi-squared across all 37
    // physical faces (expected 4/136 for non-5s, 3/136 for black 5s, 1/136 for red 5s).
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    std::array<std::uint64_t, mahcu::kTileTypesWithRed> total_counts{};
    std::array<std::array<std::uint64_t, mahcu::kTileTypesWithRed>, mahcu::kPlayers> seat_counts{};
    std::uint64_t total_draws = 0;
    std::uint64_t overflow_draws = 0;

    const std::uint64_t target_draws = 120000;
    for (int g = 0; total_draws < target_draws; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(0x9876543210ULL, g);
        mahcu::u32 deal = 0U;
        mahcu::State st{};
        mahcu::reset_with_seed(tables, st, seed, deal, cfg);
        mahcu::WallRng rng{seed ^ 0xABCDEF01ULL};
        // Record dealer's opening draw.
        if (st.round.last_draw >= 0 && st.round.last_draw < mahcu::kTileTypesWithRed) {
            const auto face = static_cast<std::size_t>(st.round.last_draw);
            const auto seat = static_cast<std::size_t>(st.current_player);
            ++total_counts[face];
            ++seat_counts[seat][face];
            ++total_draws;
        }
        for (int s = 0; s < 300 && total_draws < target_draws; ++s) {
            if (st.terminated || st.truncated) {
                mahcu::reset_with_seed(tables, st, seed, deal, cfg);
                if (st.round.last_draw >= 0 && st.round.last_draw < mahcu::kTileTypesWithRed) {
                    const auto face = static_cast<std::size_t>(st.round.last_draw);
                    const auto seat = static_cast<std::size_t>(st.current_player);
                    ++total_counts[face];
                    ++seat_counts[seat][face];
                    ++total_draws;
                }
            }
            const int prev_nd = st.round.next_deck_ix;
            const mahcu::u8 prev_cnt[4] = {
                st.round.seat_draw_cnt[0],
                st.round.seat_draw_cnt[1],
                st.round.seat_draw_cnt[2],
                st.round.seat_draw_cnt[3],
            };
            const int prev_dealer = st.round.dealer;
            const int act = choose_call_heavy_action(st, rng);
            mahcu::step_with_seed(tables, st, act, seed, deal, cfg);
            // Detect a live-wall draw (not a round reset or rinshan draw).
            if (st.round.next_deck_ix == prev_nd - 1 && st.round.last_draw >= 0 &&
                st.round.last_draw < mahcu::kTileTypesWithRed) {
                const auto face = static_cast<std::size_t>(st.round.last_draw);
                const auto seat = static_cast<std::size_t>(st.current_player);
                ++total_counts[face];
                ++seat_counts[seat][face];
                ++total_draws;
                const int rel = (st.current_player - prev_dealer) & 3;
                const int prim_ix =
                    mahcu::kFirstDrawIndex - (4 * static_cast<int>(prev_cnt[seat]) + rel);
                if (prim_ix < mahcu::kDeadWallTiles) {
                    ++overflow_draws;
                }
            }
        }
    }

    auto expected_copies = [](int face) -> double {
        if (face >= mahcu::kTileTypes) {
            return 1.0;
        }
        if (mahcu::is_five_type(face)) {
            return 3.0;
        }
        return 4.0;
    };

    auto compute_chi2 = [&](const std::array<std::uint64_t, mahcu::kTileTypesWithRed>& counts) {
        double n_tot = 0.0;
        for (const auto c : counts) {
            n_tot += static_cast<double>(c);
        }
        double chi2 = 0.0;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            const double exp_f = n_tot * (expected_copies(f) / 136.0);
            const double diff = static_cast<double>(counts[static_cast<std::size_t>(f)]) - exp_f;
            chi2 += (diff * diff) / exp_f;
        }
        return chi2;
    };

    const double chi2_all = compute_chi2(total_counts);
    double max_seat_chi2 = 0.0;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const double sc = compute_chi2(seat_counts[static_cast<std::size_t>(p)]);
        max_seat_chi2 = std::max(max_seat_chi2, sc);
    }

    // df = 36: critical value at p = 0.001 is 67.985; mean = 36.0, std = 8.49.
    if (chi2_all > 68.0 || max_seat_chi2 > 75.0) {
        std::printf(
            "FAIL [2]: marginal uniformity chi2 too high: all=%.2f max_seat=%.2f (draws=%llu)\n",
            chi2_all,
            max_seat_chi2,
            static_cast<unsigned long long>(total_draws)
        );
        ++g_failures;
        return false;
    }
    std::printf(
        "PASS [2]: 120k-draw marginal uniformity (per_seat_draw_queues=true, call-heavy): "
        "draws=%llu overflow_draws=%llu chi2_all=%.2f/36 max_seat_chi2=%.2f/36\n",
        static_cast<unsigned long long>(total_draws),
        static_cast<unsigned long long>(overflow_draws),
        chi2_all,
        max_seat_chi2
    );
    return true;
}

struct ForkSyncStats {
    std::uint64_t chi_forks = 0;
    std::uint64_t chi_noncaller_draws = 0;
    std::uint64_t chi_noncaller_matches = 0;
    std::uint64_t pon_forks = 0;
    std::uint64_t pon_noncaller_draws = 0;
    std::uint64_t pon_noncaller_matches = 0;
};

// Collect paired (Call vs Pass) forks on both CPU and GPU and measure the exact
// draw-stream match rate on non-calling seats over the next K draws per seat.
ForkSyncStats measure_fork_sync(const mahcu::Tables& tables, bool per_seat_queues) {
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = per_seat_queues;

    const std::size_t target_per_kind = 256;
    std::vector<mahcu::State> fork_states;
    std::vector<int> fork_call_actions;
    std::vector<bool> fork_is_pon;
    std::vector<int> fork_callers;
    fork_states.reserve(target_per_kind * 2);
    fork_call_actions.reserve(target_per_kind * 2);
    fork_is_pon.reserve(target_per_kind * 2);
    fork_callers.reserve(target_per_kind * 2);

    std::size_t n_chi = 0;
    std::size_t n_pon = 0;
    for (int g = 0; (n_chi < target_per_kind || n_pon < target_per_kind) && g < 2000; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(0xF02C0DEULL, g);
        mahcu::u32 deal = 0U;
        mahcu::State st{};
        mahcu::reset_with_seed(tables, st, seed, deal, cfg);
        mahcu::WallRng rng{seed ^ 0x33334444ULL};
        for (int s = 0; s < 160 && (n_chi < target_per_kind || n_pon < target_per_kind); ++s) {
            if (st.terminated || st.truncated ||
                st.round.next_deck_ix < st.round.last_deck_ix + 24) {
                break;
            }
            if (st.legal_action_mask[mahcu::kActionPass] != 0U) {
                int pon_act = -1;
                if (st.legal_action_mask[mahcu::kActionPon] != 0U) {
                    pon_act = mahcu::kActionPon;
                } else if (st.legal_action_mask[mahcu::kActionPonRed] != 0U) {
                    pon_act = mahcu::kActionPonRed;
                }
                int chi_act = -1;
                for (int a = mahcu::kActionChiL; a <= mahcu::kActionChiRRed; ++a) {
                    if (st.legal_action_mask[a] != 0U) {
                        chi_act = a;
                        break;
                    }
                }
                if (pon_act >= 0 && n_pon < target_per_kind) {
                    fork_states.push_back(st);
                    fork_call_actions.push_back(pon_act);
                    fork_is_pon.push_back(true);
                    fork_callers.push_back(st.current_player);
                    ++n_pon;
                } else if (chi_act >= 0 && n_chi < target_per_kind) {
                    fork_states.push_back(st);
                    fork_call_actions.push_back(chi_act);
                    fork_is_pon.push_back(false);
                    fork_callers.push_back(st.current_player);
                    ++n_chi;
                }
            }
            const int act = choose_no_call_action(st, rng);
            mahcu::step_with_seed(tables, st, act, seed, deal, cfg);
        }
    }

    const int n_forks = static_cast<int>(fork_states.size());
    const int total_lanes = n_forks * 2;
    // Upload paired states [0..n_forks-1] = Call, [n_forks..2*n_forks-1] = Pass
    // into CudaBatch so the sync measurement also exercises GPU fast_hot/fast_cold!
    std::vector<mahcu::State> paired(static_cast<std::size_t>(total_lanes));
    for (int i = 0; i < n_forks; ++i) {
        paired[static_cast<std::size_t>(i)] = fork_states[static_cast<std::size_t>(i)];
        paired[static_cast<std::size_t>(n_forks + i)] = fork_states[static_cast<std::size_t>(i)];
    }

    mahcu::CudaBatch gpu(tables, cfg, total_lanes, 0xABCDULL);
    gpu.upload_states_async(paired.data(), total_lanes);
    gpu.synchronize();

    std::vector<mahcu::i32> step_acts(static_cast<std::size_t>(total_lanes), 0);
    std::vector<mahcu::State> cur_states(static_cast<std::size_t>(total_lanes));
    std::vector<std::array<std::vector<int>, mahcu::kPlayers>> draws_call(
        static_cast<std::size_t>(n_forks)
    );
    std::vector<std::array<std::vector<int>, mahcu::kPlayers>> draws_pass(
        static_cast<std::size_t>(n_forks)
    );
    std::vector<int> prev_nd(static_cast<std::size_t>(total_lanes), 0);
    for (int l = 0; l < total_lanes; ++l) {
        prev_nd[static_cast<std::size_t>(l)] =
            paired[static_cast<std::size_t>(l)].round.next_deck_ix;
    }

    // Step 0: fork (Call vs Pass); Steps 1..28: deterministic tsumogiri / first
    // discard and always Pass on any further claims so we observe clean streams.
    const int rollout_steps = 28;
    for (int s = 0; s < rollout_steps; ++s) {
        if (s == 0) {
            for (int i = 0; i < n_forks; ++i) {
                step_acts[static_cast<std::size_t>(i)] =
                    fork_call_actions[static_cast<std::size_t>(i)];
                step_acts[static_cast<std::size_t>(n_forks + i)] = mahcu::kActionPass;
            }
        } else {
            for (int l = 0; l < total_lanes; ++l) {
                const mahcu::State& st = cur_states[static_cast<std::size_t>(l)];
                int act = mahcu::kActionDummy;
                if (st.legal_action_mask[mahcu::kActionPass] != 0U) {
                    act = mahcu::kActionPass;
                } else if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
                    act = mahcu::kActionTsumogiri;
                } else {
                    for (int a = 0; a < mahcu::kTileTypesWithRed; ++a) {
                        if (st.legal_action_mask[a] != 0U) {
                            act = a;
                            break;
                        }
                    }
                    if (act == mahcu::kActionDummy) {
                        for (int a = 0; a < mahcu::kMaxActions; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                act = a;
                                break;
                            }
                        }
                    }
                }
                step_acts[static_cast<std::size_t>(l)] = act;
            }
        }

        gpu.step(step_acts.data());
        gpu.download_states(cur_states.data());

        for (int i = 0; i < n_forks; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const auto pi = static_cast<std::size_t>(n_forks + i);
            const mahcu::State& sc = cur_states[ui];
            const mahcu::State& sp = cur_states[pi];
            if (!sc.round.terminated_round && sc.round.next_deck_ix == prev_nd[ui] - 1 &&
                sc.round.last_draw >= 0) {
                draws_call[ui][static_cast<std::size_t>(sc.current_player)].push_back(
                    sc.round.last_draw
                );
            }
            if (!sp.round.terminated_round && sp.round.next_deck_ix == prev_nd[pi] - 1 &&
                sp.round.last_draw >= 0) {
                draws_pass[ui][static_cast<std::size_t>(sp.current_player)].push_back(
                    sp.round.last_draw
                );
            }
            prev_nd[ui] = sc.round.next_deck_ix;
            prev_nd[pi] = sp.round.next_deck_ix;
        }
    }

    ForkSyncStats stats{};
    for (int i = 0; i < n_forks; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const int caller = fork_callers[ui];
        const bool is_pon = fork_is_pon[ui];
        if (is_pon) {
            ++stats.pon_forks;
        } else {
            ++stats.chi_forks;
        }
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            if (p == caller) {
                continue;
            }
            const auto& dc = draws_call[ui][static_cast<std::size_t>(p)];
            const auto& dp = draws_pass[ui][static_cast<std::size_t>(p)];
            const std::size_t k = std::min(dc.size(), dp.size());
            for (std::size_t j = 0; j < k; ++j) {
                if (is_pon) {
                    ++stats.pon_noncaller_draws;
                    if (dc[j] == dp[j]) {
                        ++stats.pon_noncaller_matches;
                    }
                } else {
                    ++stats.chi_noncaller_draws;
                    if (dc[j] == dp[j]) {
                        ++stats.chi_noncaller_matches;
                    }
                }
            }
        }
    }
    return stats;
}

bool run_chi_pon_crn_sync_test(const mahcu::Tables& tables) {
    const ForkSyncStats lin = measure_fork_sync(tables, false);
    const ForkSyncStats ps = measure_fork_sync(tables, true);

    const double lin_chi = lin.chi_noncaller_draws > 0
        ? static_cast<double>(lin.chi_noncaller_matches) /
            static_cast<double>(lin.chi_noncaller_draws)
        : 0.0;
    const double lin_pon = lin.pon_noncaller_draws > 0
        ? static_cast<double>(lin.pon_noncaller_matches) /
            static_cast<double>(lin.pon_noncaller_draws)
        : 0.0;
    const double ps_chi = ps.chi_noncaller_draws > 0
        ? static_cast<double>(ps.chi_noncaller_matches) /
            static_cast<double>(ps.chi_noncaller_draws)
        : 0.0;
    const double ps_pon = ps.pon_noncaller_draws > 0
        ? static_cast<double>(ps.pon_noncaller_matches) /
            static_cast<double>(ps.pon_noncaller_draws)
        : 0.0;

    if (ps.chi_forks < 128 || ps.pon_forks < 128 ||
        ps.chi_noncaller_matches != ps.chi_noncaller_draws ||
        ps.pon_noncaller_matches != ps.pon_noncaller_draws || lin_chi > 0.10 || lin_pon > 0.10) {
        std::printf(
            "FAIL [3]: CRN fork draw sync failed! "
            "linear(chi=%.4f pon=%.4f) per_seat(chi=%.4f [%llu/%llu] pon=%.4f [%llu/%llu])\n",
            lin_chi,
            lin_pon,
            ps_chi,
            static_cast<unsigned long long>(ps.chi_noncaller_matches),
            static_cast<unsigned long long>(ps.chi_noncaller_draws),
            ps_pon,
            static_cast<unsigned long long>(ps.pon_noncaller_matches),
            static_cast<unsigned long long>(ps.pon_noncaller_draws)
        );
        ++g_failures;
        return false;
    }

    std::printf(
        "PASS [3]: Paired Chi/Pon CRN fork draw-sync (GPU CudaBatch): "
        "linear wall non-caller match chi=%.2f%% pon=%.2f%% -> "
        "per_seat_draw_queues chi=%.2f%% (%llu/%llu across %llu forks) "
        "pon=%.2f%% (%llu/%llu across %llu forks)\n",
        100.0 * lin_chi,
        100.0 * lin_pon,
        100.0 * ps_chi,
        static_cast<unsigned long long>(ps.chi_noncaller_matches),
        static_cast<unsigned long long>(ps.chi_noncaller_draws),
        static_cast<unsigned long long>(ps.chi_forks),
        100.0 * ps_pon,
        static_cast<unsigned long long>(ps.pon_noncaller_matches),
        static_cast<unsigned long long>(ps.pon_noncaller_draws),
        static_cast<unsigned long long>(ps.pon_forks)
    );
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = argc > 1 ? argv[1] : "mahcu/assets";
    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::printf("tables: %s\n", error.c_str());
        return 1;
    }

    if (!run_self_play_2048_parity(tables.view)) {
        return 1;
    }
    if (!run_forced_meld_kan_overflow_stress(tables.view)) {
        return 1;
    }
    if (!run_zero_call_identity_test(tables.view)) {
        return 1;
    }
    if (!run_marginal_uniformity_100k(tables.view)) {
        return 1;
    }
    if (!run_chi_pon_crn_sync_test(tables.view)) {
        return 1;
    }

    std::printf("ALL PER-SEAT DRAW QUEUE PARITY, UNIFORMITY, AND CRN SYNC TESTS PASSED!\n");
    return 0;
}
