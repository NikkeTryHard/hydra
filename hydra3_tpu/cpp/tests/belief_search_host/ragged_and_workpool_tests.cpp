#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_load_stage2_wave_ragged_parity_and_per_lane_max_ply(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 2026121901ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((s + g) % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 512, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 4;
    constexpr int K = 16;
    constexpr int m_max = 3;
    const int m_per_root[G] = {2, 3, 2, 3};
    const int depth_per_root[G] = {4, 8, 8, 4};

    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> rect_cands(static_cast<std::size_t>(G * m_max), -1);
    std::vector<i32> pair_root_idx;
    std::vector<i32> pair_cand_actions;
    std::vector<i32> pair_max_ply;
    std::vector<int> pair_cand_slot;

    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            7000ULL + static_cast<u64>(g),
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
        for (int a = 0; a < m_per_root[g]; ++a) {
            const i32 aid = (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (a % lc)] : 0;
            rect_cands[static_cast<std::size_t>(g * m_max + a)] = aid;
            pair_root_idx.push_back(g);
            pair_cand_actions.push_back(aid);
            pair_max_ply.push_back(depth_per_root[g]);
            pair_cand_slot.push_back(a);
        }
    }

    const int n_pairs = static_cast<int>(pair_root_idx.size());  // 10 pairs -> 160 lanes
    const int n_rag_lanes = n_pairs * K;
    constexpr int n_rect_lanes = G * m_max * K;  // 192 lanes
    constexpr u64 kWaveSeed = 0x2A66ED12ULL;

    struct LaneSnap {
        State st{};
        std::vector<u16> tok;
        std::vector<u32> ev;
        std::vector<i8> desc;
        i32 el = 0;
        i32 lc = 0;
        u8 active = 0U;
        u8 latched = 0U;
        float leaf_util = 0.0F;
        float leaf_rank4[4] = {};
    };

    auto snap_lane = [](const SearchSlotBank& bk, int lane) -> LaneSnap {
        const auto lu = static_cast<std::size_t>(lane);
        LaneSnap s;
        s.st = bk.states[lu];
        s.tok.assign(
            bk.tok_pub_u16.ptr + lu * 39U * 128U,
            bk.tok_pub_u16.ptr + (lu + 1U) * 39U * 128U
        );
        s.ev.assign(bk.events_u32.ptr + lu * 72U, bk.events_u32.ptr + (lu + 1U) * 72U);
        s.desc.assign(bk.desc_bk.ptr + lu * 32U * 16U, bk.desc_bk.ptr + (lu + 1U) * 32U * 16U);
        s.el = bk.event_lens.ptr[lu];
        s.lc = bk.legal_counts.ptr[lu];
        s.active = bk.active.ptr[lu];
        s.latched = bk.latched.ptr[lu];
        s.leaf_util = bk.leaf_util.ptr[lu];
        std::memcpy(s.leaf_rank4, bk.leaf_rank4.ptr + lu * 4U, 4U * sizeof(float));
        return s;
    };

    auto check_lane_eq =
        [](const SearchSlotBank& bk, int lane, const LaneSnap& ref, const char* tag) -> bool {
        const auto lu = static_cast<std::size_t>(lane);
        if (bk.active.ptr[lu] != ref.active || bk.latched.ptr[lu] != ref.latched ||
            bk.event_lens.ptr[lu] != ref.el || bk.legal_counts.ptr[lu] != ref.lc ||
            std::memcmp(&bk.states[lu], &ref.st, sizeof(State)) != 0 ||
            std::memcmp(
                bk.tok_pub_u16.ptr + lu * 39U * 128U,
                ref.tok.data(),
                39U * 128U * sizeof(u16)
            ) != 0 ||
            std::memcmp(bk.events_u32.ptr + lu * 72U, ref.ev.data(), 72U * sizeof(u32)) != 0 ||
            std::memcmp(bk.desc_bk.ptr + lu * 32U * 16U, ref.desc.data(), 32U * 16U) != 0 ||
            std::memcmp(&bk.leaf_util.ptr[lu], &ref.leaf_util, sizeof(float)) != 0 ||
            std::memcmp(bk.leaf_rank4.ptr + lu * 4U, ref.leaf_rank4, 4U * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[12-%s]: lane=%d diverged from reference\n", tag, lane);
            return false;
        }
        return true;
    };

    // Load rectangular reference on Slot 1 (m=3 with -1 padding for m=2 roots).
    Stage2WaveInput in_rect{};
    in_rect.root_states = roots.data();
    in_rect.G = G;
    in_rect.m = m_max;
    in_rect.K = K;
    in_rect.worlds_g_k_4x37 = worlds.data();
    in_rect.cand_actions_g_m = rect_cands.data();
    in_rect.world_valid_g_k = wvalid.data();
    in_rect.wave_seed = kWaveSeed;
    const int act_rect0 = sp.load_stage2_wave(1, in_rect, 256);

    // Load ragged wave on Slot 0 mixing m=2/m=3 roots and max_ply=4/8.
    Stage2WaveRaggedInput in_rag{};
    in_rag.root_states = roots.data();
    in_rag.G = G;
    in_rag.K = K;
    in_rag.n_pairs = n_pairs;
    in_rag.worlds_g_k_4x37 = worlds.data();
    in_rag.pair_root_idx = pair_root_idx.data();
    in_rag.pair_cand_actions = pair_cand_actions.data();
    in_rag.world_valid_g_k = wvalid.data();
    in_rag.pair_max_ply = pair_max_ply.data();
    in_rag.wave_seed = kWaveSeed;
    const int act_rag0 = sp.load_stage2_wave_ragged(0, in_rag, 256);

    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    if (act_rag0 != act_rect0 || act_rag0 <= 0 || bk0.n_lanes != n_rag_lanes ||
        bk0.active_pub_bucket != 256 || sp.count_steppable_active(0) != act_rag0) {
        std::fprintf(
            stderr,
            "FAIL[12]: init mismatch rag=%d rect=%d n_lanes=%d steppable=%d\n",
            act_rag0,
            act_rect0,
            bk0.n_lanes,
            sp.count_steppable_active(0)
        );
        return false;
    }

    // Verify ply-0 bit-for-bit parity and max_ply/ply_done initialization.
    for (int p = 0; p < n_pairs; ++p) {
        const int g = pair_root_idx[static_cast<std::size_t>(p)];
        const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
        for (int k = 0; k < K; ++k) {
            const int l_rag = p * K + k;
            const int l_ref = (g * m_max + ai) * K + k;
            if (bk0.max_ply.ptr[l_rag] != pair_max_ply[static_cast<std::size_t>(p)] ||
                bk0.ply_done.ptr[l_rag] != 0 || bk1.max_ply.ptr[l_ref] != 0 ||
                bk1.ply_done.ptr[l_ref] != 0) {
                std::fprintf(stderr, "FAIL[12]: ply-0 max_ply/ply_done init mismatch\n");
                return false;
            }
            const LaneSnap ref0 = snap_lane(bk1, l_ref);
            if (!check_lane_eq(bk0, l_rag, ref0, "ply0")) {
                return false;
            }
        }
    }

    // Step rectangular reference on Slot 1 and capture exact ply-4 and ply-8 snapshots.
    std::vector<LaneSnap> ref_ply4(static_cast<std::size_t>(n_rect_lanes));
    std::vector<LaneSnap> ref_ply8(static_cast<std::size_t>(n_rect_lanes));
    std::vector<i32> rect_acts(static_cast<std::size_t>(n_rect_lanes), 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int g = 0; g < G; ++g) {
            for (int ai = 0; ai < m_max; ++ai) {
                for (int k = 0; k < K; ++k) {
                    const int l_ref = (g * m_max + ai) * K + k;
                    const int lc = bk1.legal_counts.ptr[l_ref];
                    rect_acts[static_cast<std::size_t>(l_ref)] =
                        (lc > 0) ? ((ply + g * 17 + ai * 7 + k) % lc) : 0;
                }
            }
        }
        (void)sp.step_wave(1, rect_acts.data(), true);
        if (ply == 3) {
            for (int l = 0; l < n_rect_lanes; ++l) {
                ref_ply4[static_cast<std::size_t>(l)] = snap_lane(bk1, l);
            }
        } else if (ply == 7) {
            for (int l = 0; l < n_rect_lanes; ++l) {
                ref_ply8[static_cast<std::size_t>(l)] = snap_lane(bk1, l);
            }
        }
    }

    // Step ragged wave on Slot 0 for 8 plies with identical per-(g, ai, k) actions.
    std::vector<i32> rag_acts(static_cast<std::size_t>(n_rag_lanes), 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int p = 0; p < n_pairs; ++p) {
            const int g = pair_root_idx[static_cast<std::size_t>(p)];
            const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
            for (int k = 0; k < K; ++k) {
                const int l_rag = p * K + k;
                const int lc = bk0.legal_counts.ptr[l_rag];
                rag_acts[static_cast<std::size_t>(l_rag)] =
                    (lc > 0) ? ((ply + g * 17 + ai * 7 + k) % lc) : 0;
            }
        }
        const int n_act_now = sp.step_wave(0, rag_acts.data(), true);
        const int steppable = sp.count_steppable_active(0);
        int exp_steppable = 0;
        int exp_active = 0;
        for (int l = 0; l < n_rag_lanes; ++l) {
            if (bk0.active.ptr[l] != 0U) {
                ++exp_active;
                if (bk0.max_ply.ptr[l] <= 0 || bk0.ply_done.ptr[l] < bk0.max_ply.ptr[l]) {
                    ++exp_steppable;
                }
            }
        }
        if (n_act_now != exp_active || steppable != exp_steppable) {
            std::fprintf(
                stderr,
                "FAIL[12]: ply=%d count mismatch act=(%d vs %d) step=(%d vs %d)\n",
                ply,
                n_act_now,
                exp_active,
                steppable,
                exp_steppable
            );
            return false;
        }
        if (ply == 3) {
            if (steppable == 0 || steppable >= n_act_now) {
                std::fprintf(
                    stderr,
                    "FAIL[12]: at ply=4 expected 0 < steppable(%d) < n_active(%d)\n",
                    steppable,
                    n_act_now
                );
                return false;
            }
        }
    }

    if (sp.count_steppable_active(0) != 0 || bk0.n_active <= 0) {
        std::fprintf(
            stderr,
            "FAIL[12]: after ply=8 expected steppable=0 and n_active>0 (step=%d act=%d)\n",
            sp.count_steppable_active(0),
            bk0.n_active
        );
        return false;
    }

    // Verify exact bit-for-bit parity of every ragged lane at its own target depth (4 vs 8).
    for (int p = 0; p < n_pairs; ++p) {
        const int g = pair_root_idx[static_cast<std::size_t>(p)];
        const int ai = pair_cand_slot[static_cast<std::size_t>(p)];
        const int target_d = pair_max_ply[static_cast<std::size_t>(p)];
        for (int k = 0; k < K; ++k) {
            const int l_rag = p * K + k;
            const int l_ref = (g * m_max + ai) * K + k;
            const LaneSnap& want = (target_d == 4) ? ref_ply4[static_cast<std::size_t>(l_ref)]
                                                   : ref_ply8[static_cast<std::size_t>(l_ref)];
            if (bk0.active.ptr[l_rag] != 0U && bk0.ply_done.ptr[l_rag] != target_d) {
                std::fprintf(
                    stderr,
                    "FAIL[12]: lane=%d ply_done=%d expected %d\n",
                    l_rag,
                    bk0.ply_done.ptr[l_rag],
                    target_d
                );
                return false;
            }
            if (!check_lane_eq(bk0, l_rag, want, target_d == 4 ? "depth4" : "depth8")) {
                return false;
            }
        }
    }
    for (int lane = 256; lane < 512; ++lane) {
        if (bk0.max_ply.ptr[lane] != 0 || bk0.ply_done.ptr[lane] != 0) {
            std::fprintf(stderr, "FAIL[12]: stale tail max_ply/ply_done at lane=%d\n", lane);
            return false;
        }
    }

    // Path C4 bypass check: when every open lane already has ply_done >= max_ply,
    // step_wave(..., skip_hero_turn=true) MUST still advance non-Hero lanes while freezing Hero!
    const int nh_before = sp.count_nonhero_active(0);
    if (nh_before <= 0) {
        std::fprintf(stderr, "FAIL[12]: expected non-Hero active lanes before Path C4 cleanup\n");
        return false;
    }
    std::vector<std::pair<int, LaneSnap>> hero_snaps;
    std::vector<std::tuple<int, State, i32>> nonhero_snaps;
    for (int l = 0; l < n_rag_lanes; ++l) {
        if (bk0.active.ptr[l] == 0U) {
            continue;
        }
        if (bk0.actor_seat.ptr[l] == bk0.root_seat.ptr[l]) {
            hero_snaps.emplace_back(l, snap_lane(bk0, l));
        } else {
            nonhero_snaps
                .emplace_back(l, bk0.states[static_cast<std::size_t>(l)], bk0.ply_done.ptr[l]);
        }
    }
    for (int l = 0; l < n_rag_lanes; ++l) {
        const int lc = bk0.legal_counts.ptr[l];
        rag_acts[static_cast<std::size_t>(l)] = (lc > 0) ? (l % lc) : 0;
    }
    (void)sp.step_wave(0, rag_acts.data(), true, kDefaultPayoffPl120, true);
    for (const auto& [l, snap] : hero_snaps) {
        if (!check_lane_eq(bk0, l, snap, "c4-hero-freeze")) {
            return false;
        }
    }
    for (const auto& [l, prev_st, prev_pd] : nonhero_snaps) {
        if (bk0.ply_done.ptr[l] != prev_pd + 1 ||
            (bk0.active.ptr[l] != 0U &&
             std::memcmp(&bk0.states[static_cast<std::size_t>(l)], &prev_st, sizeof(State)) == 0)) {
            std::fprintf(
                stderr,
                "FAIL[12]: non-Hero lane %d blocked by max_ply under skip_hero_turn=true\n",
                l
            );
            return false;
        }
    }
    for (int ply = 0; ply < 32 && sp.count_nonhero_active(0) > 0; ++ply) {
        for (int l = 0; l < n_rag_lanes; ++l) {
            const int lc = bk0.legal_counts.ptr[l];
            rag_acts[static_cast<std::size_t>(l)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, rag_acts.data(), true, kDefaultPayoffPl120, true);
    }
    if (sp.count_nonhero_active(0) != 0) {
        std::fprintf(
            stderr,
            "FAIL[12]: %d non-Hero lanes remained after skip_hero_turn cleanup\n",
            sp.count_nonhero_active(0)
        );
        return false;
    }

    // Verify OOB pair_root_idx throws std::out_of_range, and pair_max_ply=nullptr => unlimited.
    std::vector<i32> bad_roots = pair_root_idx;
    bad_roots[0] = G;
    Stage2WaveRaggedInput in_bad = in_rag;
    in_bad.pair_root_idx = bad_roots.data();
    bool threw_oob = false;
    try {
        (void)sp.load_stage2_wave_ragged(0, in_bad, 256);
    } catch (const std::out_of_range&) {
        threw_oob = true;
    }
    if (!threw_oob) {
        std::fprintf(stderr, "FAIL[12]: OOB pair_root_idx did not throw std::out_of_range\n");
        return false;
    }
    Stage2WaveRaggedInput in_unlim = in_rag;
    in_unlim.pair_max_ply = nullptr;
    const int act_unlim = sp.load_stage2_wave_ragged(0, in_unlim, 256);
    if (act_unlim != act_rag0 || sp.count_steppable_active(0) != act_unlim) {
        std::fprintf(stderr, "FAIL[12]: unlimited pair_max_ply=nullptr init failed\n");
        return false;
    }
    for (int ply = 0; ply < 5; ++ply) {
        std::fill(rag_acts.begin(), rag_acts.end(), 0);
        const int a = sp.step_wave(0, rag_acts.data(), true);
        if (sp.count_steppable_active(0) != a) {
            std::fprintf(stderr, "FAIL[12]: unlimited max_ply=0 unexpectedly paused lanes\n");
            return false;
        }
    }

    std::printf(
        "[TEST 12] load_stage2_wave_ragged parity (m=2/3, max_ply=4/8, %d lanes) + Path C4 "
        "skip_hero_turn bypass (%d->0 non-Hero) OK\n",
        n_rag_lanes,
        nh_before
    );
    return true;
}

bool test_workpool_spin_wakeup_correctness() {
    WorkPool wp(8);

    // 200 back-to-back dispatches mixing inline (16), small capped (64), medium (256), large (2048)
    // plus a 2 ms idle gap midway to cover hot spin -> park -> futex wake -> hot spin transitions.
    const int sizes[4] = {16, 64, 256, 2048};
    for (int iter = 0; iter < 200; ++iter) {
        if (iter == 100) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const int total = sizes[iter % 4];
        std::vector<std::uint8_t> visited(static_cast<std::size_t>(total), 0U);
        std::atomic<std::int64_t> sum{0};
        wp.parallel_for_dynamic(total, 16, [&](int lo, int hi) {
            std::int64_t loc = 0;
            for (int i = lo; i < hi; ++i) {
                visited[static_cast<std::size_t>(i)] += 1U;
                loc += i;
            }
            sum.fetch_add(loc, std::memory_order_relaxed);
        });
        const std::int64_t exp_sum =
            static_cast<std::int64_t>(total) * static_cast<std::int64_t>(total - 1) / 2;
        if (sum.load(std::memory_order_relaxed) != exp_sum) {
            std::fprintf(
                stderr,
                "FAIL[13]: iter=%d total=%d sum=%lld expected=%lld\n",
                iter,
                total,
                static_cast<long long>(sum.load()),
                static_cast<long long>(exp_sum)
            );
            return false;
        }
        for (int i = 0; i < total; ++i) {
            if (visited[static_cast<std::size_t>(i)] != 1U) {
                std::fprintf(
                    stderr,
                    "FAIL[13]: iter=%d total=%d idx=%d visited=%u\n",
                    iter,
                    total,
                    i,
                    static_cast<unsigned>(visited[static_cast<std::size_t>(i)])
                );
                return false;
            }
        }
    }

    // Verify preserved WorkPool::busy_ nested reentrancy on inline (16), capped (64), and large (2048).
    for (int total : {16, 64, 2048}) {
        std::atomic<int> threw{0};
        wp.parallel_for_dynamic(total, 16, [&](int lo, int) {
            if (lo == 0) {
                try {
                    wp.parallel_for_dynamic(16, 16, [&](int, int) {});
                } catch (const std::logic_error&) {
                    threw.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        if (threw.load(std::memory_order_relaxed) != 1) {
            std::fprintf(
                stderr,
                "FAIL[13]: nested busy_ reentrancy guard failed for total=%d\n",
                total
            );
            return false;
        }
    }

    // Verify concurrent reentrancy from a second thread throws std::logic_error and recovers cleanly.
    std::atomic<bool> in_outer{false};
    std::atomic<bool> release_outer{false};
    std::thread outer_thr([&] {
        wp.parallel_for_dynamic(64, 8, [&](int lo, int) {
            if (lo == 0) {
                in_outer.store(true, std::memory_order_release);
                while (!release_outer.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
        });
    });
    while (!in_outer.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    bool conc_threw = false;
    try {
        wp.parallel_for_dynamic(32, 8, [&](int, int) {});
    } catch (const std::logic_error&) {
        conc_threw = true;
    }
    release_outer.store(true, std::memory_order_release);
    outer_thr.join();

    std::atomic<int> post_sum{0};
    wp.parallel_for_dynamic(64, 16, [&](int lo, int hi) {
        post_sum.fetch_add(hi - lo, std::memory_order_relaxed);
    });
    if (!conc_threw || post_sum.load(std::memory_order_relaxed) != 64) {
        std::fprintf(
            stderr,
            "FAIL[13]: concurrent busy_ guard/recovery failed (threw=%d post_sum=%d)\n",
            conc_threw ? 1 : 0,
            post_sum.load()
        );
        return false;
    }

    std::printf(
        "[TEST 13] WorkPool adaptive spin-then-park (200x 16/64/256/2048 + park/wake + busy_ "
        "guard) OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
