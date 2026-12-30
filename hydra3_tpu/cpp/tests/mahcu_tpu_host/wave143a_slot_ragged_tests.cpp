#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave143a_slot_defaults_and_ragged_wave(
    const std::string& tables_dir,
    int& mid_wave_harvests
) {
    // Part B: BeliefSearchPool num_slots=9 + root_active_cnt + pop_finished_roots mid-wave
    // harvest 0-ULP diff vs end-of-wave readout.
    static_assert(BeliefSearchPool::kMaxSlots == 12);

    if (!expect_throws<std::invalid_argument>(
            [&] {
                BeliefSearchPool bad13(
                    tables_dir,
                    64,
                    2,
                    RuleConfig::tenhou_houou(),
                    kWireVersionV72,
                    BeliefSearchPool::kMaxSlots + 1
                );
                (void)bad13;
            },
            "TEST 42b num_slots=13"
        )) {
        return false;
    }

    constexpr int kCap = 64;

    constexpr int kG = 4;

    constexpr int kK = 8;

    constexpr int kTotal = kG * kK;

    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);

    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x143A524F4F54ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }

    H3Grp2Mlp vgrp;

    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp_mid(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 9);

    BeliefSearchPool sp_ref(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 2);

    if (sp_mid.num_slots() != 9) {
        std::fprintf(stderr, "FAIL[TEST 42b]: expected num_slots=9, got %d\n", sp_mid.num_slots());
        return false;
    }

    sp_mid.set_vgrp(vgrp);

    sp_ref.set_vgrp(vgrp);

    const std::vector<int> s_buckets = {16, 32, 64};

    const float pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};

    sp_mid.configure_step_defaults(s_buckets, pf);

    // Root 0: immediate ply-0 Tsumo latch; Roots 1..3: real states at staggered ticks (45, 22, 0).
    std::array<State, kG> roots{};

    std::array<i32, kG> root_acts{};

    {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = sp_mid.rules();
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(sp_mid.tables(), sp_mid.rules(), 0x143A4000ULL, 1U, wslot);
        State rb_root{};
        reset_with_dealer(sp_mid.tables(), rb_root, 0, wslot.round, ecfg_lin);
        rb_root.current_player = 0;
        rb_root.round.dealer = 1;
        rb_root.round.round = 2;
        rb_root.round.round_limit = 7;
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            rb_root.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            rb_root.players.discard_counts[p] = 1;
        }
        rb_root.round.next_deck_ix = kFirstDrawIndex - 5;
        rb_root.round.dora_indicators[0] = 27;
        rb_root.round.deck[kFirstDoraIndicatorIndex] = 27;
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 15, 15, 15, 21, 22, 22, 22, 36, 23, 16, 16};
        for (int tile : tiles14) {
            ++h37[tile];
        }
        set_player_hand(rb_root.players, 0, h37);
        rb_root.round.last_draw = 16;
        rb_root.players.riichi[0] = true;
        rb_root.players.is_hand_concealed[0] = true;
        clear_mask(rb_root.legal_action_mask);
        clear_mask(rb_root.players.legal_action_mask[0]);
        rb_root.legal_action_mask[kActionTsumo] = 1U;
        rb_root.players.legal_action_mask[0][kActionTsumo] = 1U;
        roots[0] = rb_root;
        root_acts[0] = kActionTsumo;
    }

    MahCuTpuPool seed_pool(tables_dir, 16, 1, 2, 0x143A0001ULL, 0, 16);

    seed_pool.reset_cohort(0, true);

    std::vector<i32> step_a(16, 0);

    const std::array<int, 3> capture_ticks = {0, 22, 45};

    std::array<bool, 3> captured{false, false, false};

    for (int tick = 0; tick <= 48; ++tick) {
        const CohortBuffers& cb = seed_pool.buffers(0);
        for (int ci = 0; ci < 3; ++ci) {
            if (!captured[static_cast<std::size_t>(ci)] &&
                tick >= capture_ticks[static_cast<std::size_t>(ci)]) {
                for (int g = 0; g < 16; ++g) {
                    const State& st = seed_pool.state(0, g);
                    if (!st.terminated && !st.truncated && st.round.round < st.round.round_limit) {
                        int fa = -1;
                        for (int a = 0; a < 34; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                fa = a;
                                break;
                            }
                        }
                        if (fa >= 0) {
                            roots[static_cast<std::size_t>(3 - ci)] = st;
                            root_acts[static_cast<std::size_t>(3 - ci)] = fa;
                            captured[static_cast<std::size_t>(ci)] = true;
                            break;
                        }
                    }
                }
            }
        }
        for (int g = 0; g < 16; ++g) {
            const int lc = cb.legal_counts.ptr[g];
            step_a[static_cast<std::size_t>(g)] =
                (lc > 0) ? cb.cand_action_id_bk.ptr[g * 32 + (tick % lc)] : 0;
        }
        (void)seed_pool.step_and_encode(0, step_a.data(), true, true, true);
    }

    if (!(captured[0] && captured[1] && captured[2])) {
        std::fprintf(stderr, "FAIL[TEST 42b]: failed to gather staggered roots\n");
        return false;
    }

    std::vector<u8> worlds(static_cast<std::size_t>(kTotal) * 148U, 0U);

    std::vector<u8> wvalid(static_cast<std::size_t>(kTotal), 1U);

    for (int g = 0; g < kG; ++g) {
        const auto sw = sample_conserved_worlds_b1_b2(
            sp_mid.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            kK,
            0x143A1000ULL + static_cast<u64>(g),
            1.35F,
            0,
            sp_mid.rules()
        );
        std::memcpy(
            worlds.data() + static_cast<std::size_t>(g * kK) * 148U,
            sw.worlds_4x37.data(),
            static_cast<std::size_t>(kK) * 148U
        );
    }

    const std::array<i32, kG> pair_root = {0, 1, 2, 3};

    Stage2WaveRaggedInput rin{};

    rin.root_states = roots.data();

    rin.G = kG;

    rin.K = kK;

    rin.n_pairs = kG;

    rin.worlds_g_k_4x37 = worlds.data();

    rin.pair_root_idx = pair_root.data();

    rin.pair_cand_actions = root_acts.data();

    rin.world_valid_g_k = wvalid.data();

    rin.wave_seed = 0x143A2000ULL;

    rin.payoff = pf;

    constexpr int kSlot = 8;
    // 9th slot!
    int n_mid = sp_mid.load_stage2_wave_ragged(kSlot, rin, 32, true);

    int n_ref = sp_ref.load_stage2_wave_ragged(0, rin, 32, true);

    if (n_mid != n_ref || n_mid <= 0) {
        std::fprintf(stderr, "FAIL[TEST 42b]: load mismatch n_mid=%d n_ref=%d\n", n_mid, n_ref);
        return false;
    }

    std::vector<float> mid_u(static_cast<std::size_t>(kTotal), 0.0F);

    std::vector<float> mid_u4(static_cast<std::size_t>(kTotal) * 4U, 0.0F);

    std::array<int, kG> emit_cnt{};

    auto harvest_roots = [&](const std::vector<i32>& done_roots, bool is_mid_wave) -> bool {
        const auto& bk = sp_mid.slot_bank(kSlot);
        for (const i32 r : done_roots) {
            if (r < 0 || r >= kG) {
                std::fprintf(stderr, "FAIL[TEST 42b]: out-of-range done root %d\n", r);
                return false;
            }
            const auto ru = static_cast<std::size_t>(r);
            ++emit_cnt[ru];
            if (bk.root_active_cnt[ru] != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 42b]: emitted root %d still has active_cnt=%d\n",
                    r,
                    bk.root_active_cnt[ru]
                );
                return false;
            }
            for (int k = 0; k < kK; ++k) {
                const auto lu = static_cast<std::size_t>(r * kK + k);
                if (bk.active.ptr[lu] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 42b]: done root %d lane %d still active\n",
                        r,
                        k
                    );
                    return false;
                }
                mid_u[lu] = bk.leaf_util.ptr[lu];
                std::memcpy(
                    mid_u4.data() + lu * 4U,
                    bk.leaf_util4.ptr + lu * 4U,
                    4U * sizeof(float)
                );
            }
            if (is_mid_wave) {
                ++mid_wave_harvests;
            }
        }
        return true;
    };

    const std::vector<i32> ply0_done = sp_mid.pop_finished_roots(kSlot);

    if (std::find(ply0_done.begin(), ply0_done.end(), 0) == ply0_done.end()) {
        std::fprintf(stderr, "FAIL[TEST 42b]: ply-0 latched root 0 not emitted after load\n");
        return false;
    }

    if (!harvest_roots(ply0_done, true) || !sp_mid.pop_finished_roots(kSlot).empty()) {
        return false;
    }

    std::vector<i32> c_acts(static_cast<std::size_t>(kCap), 0);

    for (int ply = 0; ply < 256 && n_mid > 0; ++ply) {
        const auto& bk_ref = sp_ref.slot_bank(0);
        const int nc = bk_ref.n_compacted;
        const FlatPartBuffer* fb_cur =
            (bk_ref.cur_pub_buf != nullptr) ? bk_ref.cur_pub_buf : &bk_ref.flat_pub;
        const auto* lc_cur = reinterpret_cast<const i32*>(
            fb_cur->flat_u32.ptr + fb_cur->layout.meta_i32.start +
            static_cast<std::size_t>(fb_cur->layout.b_maj)
        );
        for (int i = 0; i < nc; ++i) {
            const int lc = lc_cur[static_cast<std::size_t>(i)];
            c_acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply + i) % lc) : 0;
        }
        const StepAndPackResult r_mid =
            sp_mid.step_wave_and_pack_pub_fast(kSlot, c_acts.data(), nc, true, true, true);
        const StepAndPackResult r_ref = sp_ref.step_wave_and_pack_pub(
            0,
            c_acts.data(),
            nc,
            true,
            s_buckets.data(),
            static_cast<int>(s_buckets.size()),
            pf,
            true
        );
        if (r_mid.n_active != r_ref.n_active || r_mid.bucket != r_ref.bucket) {
            std::fprintf(stderr, "FAIL[TEST 42b]: ply=%d step mismatch\n", ply);
            return false;
        }
        n_mid = r_mid.n_active;
        n_ref = r_ref.n_active;
        if (r_mid.n_newly_done_roots > 0) {
            const std::vector<i32> done = sp_mid.pop_finished_roots(kSlot);
            if (static_cast<int>(done.size()) != r_mid.n_newly_done_roots ||
                !harvest_roots(done, n_mid > 0) || !sp_mid.pop_finished_roots(kSlot).empty()) {
                return false;
            }
        }
    }

    if (n_mid != 0 || n_ref != 0) {
        std::fprintf(stderr, "FAIL[TEST 42b]: wave did not finish within 256 plies\n");
        return false;
    }

    for (int r = 0; r < kG; ++r) {
        if (emit_cnt[static_cast<std::size_t>(r)] != 1) {
            std::fprintf(
                stderr,
                "FAIL[TEST 42b]: root %d emit_cnt=%d (expected 1)\n",
                r,
                emit_cnt[static_cast<std::size_t>(r)]
            );
            return false;
        }
    }

    if (mid_wave_harvests < 2) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42b]: expected >=2 mid-wave root harvests, got %d\n",
            mid_wave_harvests
        );
        return false;
    }

    const auto& bk_ref_end = sp_ref.slot_bank(0);

    if (std::memcmp(
            mid_u.data(),
            bk_ref_end.leaf_util.ptr,
            static_cast<std::size_t>(kTotal) * sizeof(float)
        ) != 0 ||
        std::memcmp(
            mid_u4.data(),
            bk_ref_end.leaf_util4.ptr,
            static_cast<std::size_t>(kTotal) * 4U * sizeof(float)
        ) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42b]: mid-wave harvested leaf_util/leaf_util4 diverged from end-of-wave\n"
        );
        return false;
    }
    return true;
}

bool test_wave143a_fix_c_primitives(const std::string& tables_dir) {
    std::vector<u64> base_uids;
    int total_pauses = 0;
    int max_hold_seen = 0;
    int mid_wave_harvests = 0;
    if (!verify_wave143a_ext_eval_pause_resume(
            tables_dir,
            base_uids,
            total_pauses,
            max_hold_seen
        )) {
        return false;
    }
    if (!verify_wave143a_slot_defaults_and_ragged_wave(tables_dir, mid_wave_harvests)) {
        return false;
    }
    std::printf(
        "[TEST 42] Wave-143A ExtEvalPool pause/unpause(0-bit qseats/combat/State, pauses=%d "
        "max_hold=%d) + root_uid(%zu unique) + BeliefSearchPool(slots=9, mid_harvest=%d, 0-ULP) "
        "OK\n",
        total_pauses,
        max_hold_seen,
        base_uids.size(),
        mid_wave_harvests
    );
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
