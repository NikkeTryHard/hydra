#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_parallel_boot_pack_and_indexed(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 314159ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 10; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 1024, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 3;
    constexpr int m = 4;
    constexpr int K = 32;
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
            3000ULL + static_cast<u64>(g),
            1.35F,
            4,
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
    in.wave_seed = 0xB0071234ULL;

    (void)sp.load_stage2_wave(0, in, 512);
    const auto& bk = sp.slot_bank(0);
    std::vector<i32> roll_acts(512, 0);
    for (int ply = 0; ply < 8; ++ply) {
        for (int lane = 0; lane < 384; ++lane) {
            const int lc = bk.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        (void)sp.step_wave(0, roll_acts.data(), true);
    }
    sp.encode_open_leaves_priv(0);

    auto check_boot_lane =
        [&](const FlatBootBuffer& fb, int dst_i, int src_lane, const char* tag) -> bool {
        const auto& L = fb.layout;
        const u32* base = fb.flat_u32.ptr;
        const auto bu = static_cast<std::size_t>(L.bsz);
        const auto di = static_cast<std::size_t>(dst_i);
        const auto* tok_p = reinterpret_cast<const u16*>(base + L.tok_pub_u16.start);
        const auto* priv_p = reinterpret_cast<const u16*>(base + L.priv_extra_u16.start);
        const u32* ev_p = base + L.ev_u32.start;
        const auto* el_p = reinterpret_cast<const i32*>(base + L.meta_i32.start);
        const auto* rh_p = reinterpret_cast<const i32*>(base + L.meta_i32.start + bu);
        if (src_lane >= 0) {
            const auto su = static_cast<std::size_t>(src_lane);
            if (std::memcmp(
                    tok_p + di * 39U * 128U,
                    bk.tok_pub_u16.ptr + su * 39U * 128U,
                    39U * 128U * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    priv_p + di * 39U * 16U,
                    bk.priv_extra_u16.ptr + su * 39U * 16U,
                    39U * 16U * sizeof(u16)
                ) != 0 ||
                std::memcmp(ev_p + di * 72U, bk.events_u32.ptr + su * 72U, 72U * sizeof(u32)) !=
                    0) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: payload mismatch dst=%d src=%d\n",
                    tag,
                    dst_i,
                    src_lane
                );
                return false;
            }
            const i32 exp_rh = (bk.root_seat.ptr[su] - bk.actor_seat.ptr[su]) & 3;
            if (el_p[di] != bk.event_lens.ptr[su] || rh_p[di] != exp_rh) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: meta mismatch dst=%d src=%d el=(%d vs %d) rh=(%d vs %d)\n",
                    tag,
                    dst_i,
                    src_lane,
                    el_p[di],
                    bk.event_lens.ptr[su],
                    rh_p[di],
                    exp_rh
                );
                return false;
            }
        } else {
            for (std::size_t k = 0U; k < 39U * 128U; ++k) {
                if (tok_p[di * 39U * 128U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad tok non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            for (std::size_t k = 0U; k < 39U * 16U; ++k) {
                if (priv_p[di * 39U * 16U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad priv non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            for (std::size_t k = 0U; k < 72U; ++k) {
                if (ev_p[di * 72U + k] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad ev non-zero dst=%d\n", tag, dst_i);
                    return false;
                }
            }
            if (el_p[di] != 0 || rh_p[di] != 0) {
                std::fprintf(stderr, "FAIL[%s]: pad meta non-zero dst=%d\n", tag, dst_i);
                return false;
            }
        }
        return true;
    };

    // 1. Parallel pack_slot_flat_boot_u32(0, 512) bit-exact check.
    const FlatBootBuffer& fb512 = sp.pack_slot_flat_boot_u32(0, 512);
    for (int i = 0; i < 512; ++i) {
        if (!check_boot_lane(fb512, i, i, "6a-boot512")) {
            return false;
        }
    }

    // 2. pack_slot_flat_boot_u32(0, 1024) when active_pub_bucket=512 -> [0..512) copy + [512..1024) zero.
    const FlatBootBuffer& fb1024 = sp.pack_slot_flat_boot_u32(0, 1024);
    for (int i = 0; i < 1024; ++i) {
        if (!check_boot_lane(fb1024, i, (i < 512) ? i : -1, "6b-boot1024")) {
            return false;
        }
    }

    // 3. Parallel pack_slot_flat_boot_indexed_u32 with non-contiguous reversed open-lane subset.
    std::vector<i32> sel;
    for (int lane = 383; lane >= 0; lane -= 2) {
        sel.push_back(lane);
    }
    const int n_sel =
        static_cast<int>(sel.size());  // 192 lanes (>= 64 -> parallel, < 256 -> padded!)
    const FlatBootBuffer& fb_idx = sp.pack_slot_flat_boot_indexed_u32(0, sel.data(), n_sel, 256);
    for (int i = 0; i < 256; ++i) {
        const int src = (i < n_sel) ? sel[static_cast<std::size_t>(i)] : -1;
        if (!check_boot_lane(fb_idx, i, src, "6c-boot-idx")) {
            return false;
        }
    }

    // 4. Bounds safety: lane_id >= active_pub_bucket (512) must throw out_of_range on both indexed packers.
    const i32 oob_id = 512;
    bool pub_threw = false;
    bool boot_threw = false;
    try {
        (void)sp.pack_slot_flat_pub_indexed_u32(0, &oob_id, 1, 64);
    } catch (const std::out_of_range&) {
        pub_threw = true;
    }
    try {
        (void)sp.pack_slot_flat_boot_indexed_u32(0, &oob_id, 1, 64);
    } catch (const std::out_of_range&) {
        boot_threw = true;
    }
    if (!pub_threw || !boot_threw) {
        std::fprintf(
            stderr,
            "FAIL[6]: OOB active_pub_bucket guard failed (pub=%d boot=%d)\n",
            pub_threw ? 1 : 0,
            boot_threw ? 1 : 0
        );
        return false;
    }

    std::printf(
        "[TEST 6] Parallel pack_slot_flat_boot_u32 (512/1024) + indexed (%d->256) + OOB guards "
        "OK\n",
        n_sel
    );
    return true;
}

bool test_extract_true_worlds_batch(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 64, 1, 4, 20261219ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);

    std::vector<State> roots;
    roots.reserve(64U);
    std::vector<i32> acts(64, 0);
    for (int step = 0; step < 50 && roots.size() < 64U; ++step) {
        const auto& bf = pool.buffers(0);
        if (step == 10 || step == 22 || step == 35 || step == 48) {
            for (int g = 0; g < 64 && roots.size() < 64U; ++g) {
                const State& st = pool.state(0, g);
                if (!st.terminated && (g % 4 == (step % 4))) {
                    roots.push_back(st);
                }
            }
        }
        for (int g = 0; g < 64; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            // Pick diverse actions including calls/melds/riichi to stress red-5 & meld accounting.
            acts[static_cast<std::size_t>(g)] = (lc > 0) ? aids[(step * 3 + g) % lc] : 0;
        }
        pool.step_and_encode(0, acts.data(), false, true, true);
    }
    if (roots.size() < 32U) {
        std::fprintf(stderr, "FAIL[7]: collected only %zu live roots\n", roots.size());
        return false;
    }

    const int G = static_cast<int>(roots.size());
    const ExtractTrueWorldsBatchResult res = extract_true_worlds_batch(roots, pool.rules());
    if (res.G != G) {
        std::fprintf(stderr, "FAIL[7]: result G=%d expected %d\n", res.G, G);
        return false;
    }

    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& root = roots[gu];
        if (res.world_valid.ptr[gu] != 1U) {
            std::fprintf(stderr, "FAIL[7]: live state g=%d marked invalid\n", g);
            return false;
        }
        const u8* w4 = res.worlds_4x37.ptr + gu * 148U;

        // 1. Exact bit-for-bit parity against encode_priv_extra_v72's b1_cd1_u8 target.
        u16 dummy_priv[39 * 16];
        u8 b1_ref[4 * 37] = {};
        encode_priv_extra_v72(
            pool.tables(),
            root,
            dummy_priv,
            b1_ref,
            nullptr,
            nullptr,
            &pool.rules(),
            true
        );
        if (std::memcmp(w4, b1_ref, 148U) != 0) {
            std::fprintf(stderr, "FAIL[7]: worlds_4x37 != b1_cd1_u8 parity mismatch g=%d\n", g);
            return false;
        }

        // 2. Explicit 37-tile red-separated conservation check against total 4 copies per tile.
        const int hero = root.current_player & 3;
        int total_37[37] = {};
        for (int t = 0; t < 37; ++t) {
            total_37[t] = static_cast<int>(root.players.hand_with_red[hero][t]);
            for (int z = 0; z < 4; ++z) {
                total_37[t] += static_cast<int>(w4[z * 37 + t]);
            }
        }
        auto add_vis = [&](int t) {
            if (t >= 0 && t < 37) {
                ++total_37[t];
            }
        };
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            add_vis(root.round.dora_indicators[i]);
        }
        for (int p = 0; p < kPlayers; ++p) {
            for (int i = 0; i < std::min<int>(root.players.discard_counts[p], kMaxRiverTiles);
                 ++i) {
                const u16 e = root.players.river[p][i];
                if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                    add_vis(static_cast<int>(e & kRiverTileMask));
                }
            }
            for (int m = 0; m < std::min<int>(root.players.meld_counts[p], kMaxMelds); ++m) {
                const u16 mw = root.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                const bool red = pool.rules().use_red_fives && meld_contains_red(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    for (int k = 0; k < 3; ++k) {
                        add_vis((red && is_five_type(lo + k)) ? to_red(lo + k) : (lo + k));
                    }
                } else {
                    for (int k = 0; k < (meld_is_kan(mw) ? 4 : 3); ++k) {
                        add_vis((k == 0 && red && is_five_type(tf)) ? to_red(tf) : tf);
                    }
                }
            }
        }
        for (int t = 0; t < 37; ++t) {
            const int exp_cnt = (t >= 34) ? 1 : ((t == 4 || t == 13 || t == 22) ? 3 : 4);
            if (total_37[t] != exp_cnt) {
                std::fprintf(
                    stderr,
                    "FAIL[7]: conservation mismatch g=%d t=%d got=%d exp=%d\n",
                    g,
                    t,
                    total_37[t],
                    exp_cnt
                );
                return false;
            }
        }

        // 3. Round-trip identity through inject_world_into_state_cpu after scrambling opponent hands.
        State rt = root;
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            std::memset(rt.players.hand[opp], 0, kTileTypes);
            std::memset(rt.players.hand_with_red[opp], 0, kTileTypesWithRed);
            std::fill_n(rt.players.hand_ids[opp], kMaxHandTiles, static_cast<i8>(-1));
            std::memset(rt.players.can_win[opp], 0, kTileTypes);
        }
        inject_world_into_state_cpu(
            pool.tables(),
            pool.rules(),
            rt,
            hero,
            w4,
            123456ULL + static_cast<u64>(g),
            false
        );
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            if (std::memcmp(
                    rt.players.hand_with_red[opp],
                    root.players.hand_with_red[opp],
                    kTileTypesWithRed
                ) != 0 ||
                std::memcmp(rt.players.hand[opp], root.players.hand[opp], kTileTypes) != 0 ||
                std::memcmp(rt.players.can_win[opp], root.players.can_win[opp], kTileTypes) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[7]: inject_world_into_state_cpu round-trip mismatch g=%d opp=%d\n",
                    g,
                    opp
                );
                return false;
            }
        }
    }

    // 4. Edge cases: empty batch and terminated state.
    const std::vector<State> empty_roots;
    const ExtractTrueWorldsBatchResult empty_res = extract_true_worlds_batch(empty_roots);
    if (empty_res.G != 0) {
        std::fprintf(stderr, "FAIL[7]: empty batch returned G=%d\n", empty_res.G);
        return false;
    }
    State term_st = roots[0];
    term_st.terminated = true;
    const ExtractTrueWorldsBatchResult term_res =
        extract_true_worlds_batch(&term_st, 1, pool.rules());
    if (term_res.G != 1 || term_res.world_valid.ptr[0] != 0U) {
        std::fprintf(stderr, "FAIL[7]: terminated state must return world_valid=0\n");
        return false;
    }

    std::printf(
        "[TEST 7] extract_true_worlds_batch G=%d (100%% 37-tile conservation + b1_cd1_u8 + "
        "inject round-trip) OK\n",
        G
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
