#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_step_wave_skip_hero_turn(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 424242ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 256, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 8;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 256
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), -1);
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            4000ULL + static_cast<u64>(g),
            1.35F,
            2,
            sp.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * K) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(K) * 148U
        );
        std::memcpy(wvalid.data() + static_cast<std::size_t>(g * K), sw.world_valid.data(), K);
        const int lc = bf.legal_counts.ptr[g];
        for (int a = 0; a < m; ++a) {
            cand_acts[static_cast<std::size_t>(g * m + a)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (a % lc)] : 0;
        }
    }

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0xC4A119ULL;

    (void)sp.load_stage2_wave(0, in, N);
    const auto& bk = sp.slot_bank(0);
    std::vector<i32> roll_acts(N, 0);

    // Step normally until we have both Hero-turn and non-Hero-turn active lanes.
    int hero_act = 0;
    int nonhero_act = 0;
    for (int ply = 0; ply < 20; ++ply) {
        hero_act = 0;
        nonhero_act = 0;
        for (int lane = 0; lane < N; ++lane) {
            if (bk.active.ptr[lane] != 0U) {
                if (bk.actor_seat.ptr[lane] == bk.root_seat.ptr[lane]) {
                    ++hero_act;
                } else {
                    ++nonhero_act;
                }
            }
        }
        if (hero_act > 0 && nonhero_act > 0) {
            break;
        }
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, false);
    }
    if (hero_act == 0 || nonhero_act == 0) {
        std::fprintf(
            stderr,
            "FAIL[8]: failed to reach mixed hero/non-hero turn state (hero=%d nonhero=%d)\n",
            hero_act,
            nonhero_act
        );
        return false;
    }
    if (sp.count_nonhero_active(0) != nonhero_act) {
        std::fprintf(
            stderr,
            "FAIL[8]: count_nonhero_active=%d expected %d\n",
            sp.count_nonhero_active(0),
            nonhero_act
        );
        return false;
    }

    // Snapshot every active Hero-turn lane and non-Hero lane state before skip_hero_turn step.
    struct HeroSnap {
        int lane = -1;
        State st{};
        std::vector<u16> tok;
        std::vector<u32> ev;
        std::vector<i8> desc;
        i32 el = 0;
        i32 lc = 0;
        i32 actor = 0;
    };

    std::vector<HeroSnap> hero_snaps;
    std::vector<std::pair<int, State>> nonhero_snaps;
    for (int lane = 0; lane < N; ++lane) {
        if (bk.active.ptr[lane] == 0U) {
            continue;
        }
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.actor_seat.ptr[lane] == bk.root_seat.ptr[lane]) {
            HeroSnap snap;
            snap.lane = lane;
            snap.st = bk.states[lu];
            snap.tok.assign(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                bk.tok_pub_u16.ptr + (lu + 1U) * 39U * 128U
            );
            snap.ev.assign(bk.events_u32.ptr + lu * 72U, bk.events_u32.ptr + (lu + 1U) * 72U);
            snap.desc.assign(
                bk.desc_bk.ptr + lu * 32U * 16U,
                bk.desc_bk.ptr + (lu + 1U) * 32U * 16U
            );
            snap.el = bk.event_lens.ptr[lu];
            snap.lc = bk.legal_counts.ptr[lu];
            snap.actor = bk.actor_seat.ptr[lu];
            hero_snaps.push_back(std::move(snap));
        } else {
            nonhero_snaps.emplace_back(lane, bk.states[lu]);
        }
    }

    for (int lane = 0; lane < N; ++lane) {
        const int lc = bk.legal_counts.ptr[lane];
        roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (lane % lc) : 0;
    }
    const int n_act_after = sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, true);
    int manual_act = 0;
    for (int lane = 0; lane < N; ++lane) {
        manual_act += (bk.active.ptr[lane] != 0U) ? 1 : 0;
    }
    if (n_act_after != manual_act) {
        std::fprintf(
            stderr,
            "FAIL[8]: step_wave(skip_hero_turn=true) returned %d expected %d\n",
            n_act_after,
            manual_act
        );
        return false;
    }
    for (const auto& snap : hero_snaps) {
        const auto lu = static_cast<std::size_t>(snap.lane);
        if (bk.active.ptr[lu] != 1U || bk.actor_seat.ptr[lu] != snap.actor ||
            bk.actor_seat.ptr[lu] != bk.root_seat.ptr[lu] || bk.event_lens.ptr[lu] != snap.el ||
            bk.legal_counts.ptr[lu] != snap.lc ||
            std::memcmp(&bk.states[lu], &snap.st, sizeof(State)) != 0 ||
            std::memcmp(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                snap.tok.data(),
                39U * 128U * sizeof(u16)
            ) != 0 ||
            std::memcmp(bk.events_u32.ptr + lu * 72U, snap.ev.data(), 72U * sizeof(u32)) != 0 ||
            std::memcmp(bk.desc_bk.ptr + lu * 32U * 16U, snap.desc.data(), 32U * 16U) != 0) {
            std::fprintf(
                stderr,
                "FAIL[8]: Hero-turn lane %d mutated under skip_hero_turn=true\n",
                snap.lane
            );
            return false;
        }
    }
    int nonhero_changed = 0;
    for (const auto& [lane, prev_st] : nonhero_snaps) {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] == 0U || std::memcmp(&bk.states[lu], &prev_st, sizeof(State)) != 0) {
            ++nonhero_changed;
        }
    }
    if (nonhero_changed != static_cast<int>(nonhero_snaps.size())) {
        std::fprintf(
            stderr,
            "FAIL[8]: only %d/%zu non-Hero lanes advanced under skip_hero_turn=true\n",
            nonhero_changed,
            nonhero_snaps.size()
        );
        return false;
    }

    // Drain remaining non-Hero lanes to Hero turn (or kyoku latch) with skip_hero_turn=true.
    for (int ply = 0; ply < 32 && sp.count_nonhero_active(0) > 0; ++ply) {
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true, kDefaultPayoffPl120, true);
    }
    if (sp.count_nonhero_active(0) != 0) {
        std::fprintf(
            stderr,
            "FAIL[8]: %d non-Hero lanes still active after cleanup plies\n",
            sp.count_nonhero_active(0)
        );
        return false;
    }
    for (int lane = 0; lane < N; ++lane) {
        if (bk.active.ptr[lane] != 0U && bk.actor_seat.ptr[lane] != bk.root_seat.ptr[lane]) {
            std::fprintf(stderr, "FAIL[8]: active lane %d not aligned to Hero turn\n", lane);
            return false;
        }
    }
    for (const auto& snap : hero_snaps) {
        const auto lu = static_cast<std::size_t>(snap.lane);
        if (bk.active.ptr[lu] != 1U || std::memcmp(&bk.states[lu], &snap.st, sizeof(State)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[8]: original Hero-turn lane %d drifted during cleanup\n",
                snap.lane
            );
            return false;
        }
    }

    std::printf(
        "[TEST 8] Path C4 step_wave(skip_hero_turn=true) froze %zu Hero lanes, advanced %d "
        "non-Hero lanes, aligned 100%% OK\n",
        hero_snaps.size(),
        nonhero_changed
    );
    return true;
}

bool test_eval_open_leaves_vgrp(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 654321ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 256, 4);
    constexpr int G = 4;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 128
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), -1);
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            5000ULL + static_cast<u64>(g),
            1.35F,
            2,
            sp.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * K) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(K) * 148U
        );
        std::memcpy(wvalid.data() + static_cast<std::size_t>(g * K), sw.world_valid.data(), K);
        const int lc = bf.legal_counts.ptr[g];
        for (int a = 0; a < m; ++a) {
            cand_acts[static_cast<std::size_t>(g * m + a)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (a % lc)] : 0;
        }
    }

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0x76677270ULL;

    (void)sp.load_stage2_wave(0, in, N);

    // Must throw std::runtime_error when V_GRP is not loaded.
    bool threw_unloaded = false;
    try {
        (void)sp.eval_open_leaves_vgrp(0);
    } catch (const std::runtime_error&) {
        threw_unloaded = true;
    }
    if (!threw_unloaded) {
        std::fprintf(stderr, "FAIL[9]: eval_open_leaves_vgrp did not throw without V_GRP loaded\n");
        return false;
    }

    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp.set_vgrp(vgrp);
    (void)sp.load_stage2_wave(0, in, N);
    auto& bk = sp.slot_bank(0);

    std::vector<i32> roll_acts(N, 0);
    int latched_cnt = 0;
    int open_cnt = 0;
    for (int ply = 0; ply < 90; ++ply) {
        for (int lane = 0; lane < N; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        open_cnt = sp.step_wave(0, roll_acts.data(), true);
        latched_cnt = 0;
        for (int lane = 0; lane < N; ++lane) {
            latched_cnt += (bk.latched.ptr[lane] != 0U) ? 1 : 0;
        }
        if (latched_cnt > 0 && open_cnt > 0) {
            break;
        }
    }
    if (latched_cnt == 0 || open_cnt == 0) {
        std::fprintf(
            stderr,
            "FAIL[9]: expected both latched and open lanes (latched=%d open=%d)\n",
            latched_cnt,
            open_cnt
        );
        return false;
    }

    std::vector<float> snap_lat_u(N, 0.0F);
    std::vector<float> snap_lat_r4(static_cast<std::size_t>(N) * 4U, 0.0F);
    for (int lane = 0; lane < N; ++lane) {
        snap_lat_u[static_cast<std::size_t>(lane)] = bk.leaf_util.ptr[lane];
        std::memcpy(
            snap_lat_r4.data() + static_cast<std::size_t>(lane) * 4U,
            bk.leaf_rank4.ptr + static_cast<std::size_t>(lane) * 4U,
            4U * sizeof(float)
        );
    }

    const float custom_pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const int n_eval = sp.eval_open_leaves_vgrp(0, custom_pf);
    if (n_eval != open_cnt) {
        std::fprintf(
            stderr,
            "FAIL[9]: eval_open_leaves_vgrp evaluated %d expected %d\n",
            n_eval,
            open_cnt
        );
        return false;
    }
    int first_open = -1;
    for (int lane = 0; lane < N; ++lane) {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] != 0U) {
            if (first_open < 0) {
                first_open = lane;
            }
            const State& s = bk.states[lu];
            const int hero = bk.root_seat.ptr[lu] & 3;
            const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                sp.rules(),
                static_cast<int>(s.round.round_limit),
                kTargetScore * 100
            );
            const GrpEvalResult ref = vgrp.eval_state(s, custom_pf, lane_cr);
            if (!approx(bk.leaf_util.ptr[lu], ref.util[hero], 1.0e-6F)) {
                std::fprintf(stderr, "FAIL[9]: open leaf util mismatch lane=%d\n", lane);
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                if (!approx(bk.leaf_rank4.ptr[lu * 4U + r], ref.probs[hero][r], 1.0e-6F)) {
                    std::fprintf(
                        stderr,
                        "FAIL[9]: open leaf rank4 mismatch lane=%d r=%d\n",
                        lane,
                        r
                    );
                    return false;
                }
            }
        } else if (bk.latched.ptr[lu] != 0U) {
            if (!approx(bk.leaf_util.ptr[lu], snap_lat_u[lu], 1.0e-7F) ||
                std::memcmp(
                    bk.leaf_rank4.ptr + lu * 4U,
                    snap_lat_r4.data() + lu * 4U,
                    4U * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[9]: latched lane %d overwritten\n", lane);
                return false;
            }
        }
    }

    // Verify per-lane round_limit (Tonpuusen = 3) is honored instead of hardcoded 7.
    if (first_open >= 0) {
        const auto fu = static_cast<std::size_t>(first_open);
        bk.states[fu].round.round_limit = 3;
        bk.states[fu].round.round = 3;
        (void)sp.eval_open_leaves_vgrp(0, custom_pf);
        const int hero = bk.root_seat.ptr[fu] & 3;
        const AgariCertRuleParams cr_tonpuu =
            agari_cert_rules_from_rule_config(sp.rules(), 3, kTargetScore * 100);
        const GrpEvalResult ref_tp = vgrp.eval_state(bk.states[fu], custom_pf, cr_tonpuu);
        if (!approx(bk.leaf_util.ptr[fu], ref_tp.util[hero], 1.0e-6F)) {
            std::fprintf(stderr, "FAIL[9]: Tonpuusen round_limit=3 mismatch\n");
            return false;
        }
    }

    std::printf(
        "[TEST 9] PathB-P0-1 eval_open_leaves_vgrp throw-on-unloaded + exact match (%d open, %d "
        "latched untouched) OK\n",
        n_eval,
        latched_cnt
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
