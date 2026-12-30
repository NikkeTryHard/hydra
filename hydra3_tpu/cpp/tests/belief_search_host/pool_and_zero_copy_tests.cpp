#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_belief_search_pool(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 512000ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    // Advance a few plies so roots have non-empty rivers/events.
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 12; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 512, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G = 4;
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
            1000ULL + static_cast<u64>(g),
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

    // Paired-CRN check on Slot 0: set cand_acts[0, 0] == cand_acts[0, 1] and verify identical lanes!
    cand_acts[1] = cand_acts[0];
    Stage2WaveInput in0{};
    in0.root_states = roots.data();
    in0.G = G;
    in0.m = m;
    in0.K = K;
    in0.worlds_g_k_4x37 = worlds.data();
    in0.cand_actions_g_m = cand_acts.data();
    in0.world_valid_g_k = wvalid.data();
    in0.wave_seed = 0xBEEF42ULL;
    const int n_act0 = sp.load_stage2_wave(0, in0);
    if (n_act0 <= 0) {
        std::fprintf(stderr, "FAIL[4]: load_stage2_wave returned %d active lanes\n", n_act0);
        return false;
    }
    const auto& bk0 = sp.slot_bank(0);
    for (int k = 0; k < K; ++k) {
        const int l0 = 0 * K + k;
        const int l1 = 1 * K + k;
        if (std::memcmp(bk0.states[l0].round.deck, bk0.states[l1].round.deck, kPhysicalTiles) !=
                0 ||
            bk0.states[l0].round.per_seat_queues != 1U ||
            std::memcmp(
                bk0.tok_pub_u16.ptr + static_cast<std::size_t>(l0) * 39U * 128U,
                bk0.tok_pub_u16.ptr + static_cast<std::size_t>(l1) * 39U * 128U,
                39U * 128U * sizeof(u16)
            ) != 0) {
            std::fprintf(
                stderr,
                "FAIL[4]: Paired-CRN mismatch between identical root actions k=%d\n",
                k
            );
            return false;
        }
    }

    // P1-23 copy-salted wall check on Slot 1: same world copied twice with copy_idx=0 vs copy_idx=1.
    std::vector<u8> w_dup = worlds;
    std::memcpy(w_dup.data() + 1U * 148U, w_dup.data() + 0U * 148U, 148U);
    std::vector<i32> src_kw(static_cast<std::size_t>(G * K), 0);
    std::vector<i32> copy_ix(static_cast<std::size_t>(G * K), 0);
    for (int g = 0; g < G; ++g) {
        for (int k = 0; k < K; ++k) {
            src_kw[static_cast<std::size_t>(g * K + k)] = k;
        }
    }
    src_kw[1] = 0;
    copy_ix[1] = 1;
    Stage2WaveInput in1 = in0;
    in1.worlds_g_k_4x37 = w_dup.data();
    in1.src_kw_g_k = src_kw.data();
    in1.copy_idx_g_k = copy_ix.data();
    (void)sp.load_stage2_wave(1, in1);
    const auto& bk1 = sp.slot_bank(1);
    if (std::memcmp(bk1.states[0].round.deck, bk1.states[1].round.deck, kPhysicalTiles) == 0) {
        std::fprintf(stderr, "FAIL[4]: P1-23 copy_idx=0 vs copy_idx=1 produced identical walls!\n");
        return false;
    }

    // Roll Slot 0 forward until at least one lane latches at kyoku-end (and verify Slot 0 != Slot 1).
    std::vector<i32> roll_acts(512, 0);
    int latched_cnt = 0;
    int open_cnt = n_act0;
    for (int ply = 0; ply < 90 && open_cnt > 0; ++ply) {
        for (int lane = 0; lane < 512; ++lane) {
            const int lc = bk0.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? (ply % lc) : 0;
        }
        open_cnt = sp.step_wave(0, roll_acts.data(), true);
        latched_cnt = 0;
        for (int lane = 0; lane < 512; ++lane) {
            if (bk0.latched.ptr[lane] != 0U) {
                ++latched_cnt;
            }
        }
        if (latched_cnt > 0 && open_cnt > 0) {
            break;
        }
    }
    if (latched_cnt == 0) {
        std::fprintf(stderr, "FAIL[4]: no lane latched on kyoku-end across 90 plies\n");
        return false;
    }
    sp.encode_open_leaves_priv(0);
    for (int lane = 0; lane < 512; ++lane) {
        if (bk0.latched.ptr[lane] != 0U) {
            if (bk0.active.ptr[lane] != 0U) {
                std::fprintf(stderr, "FAIL[4]: latched lane %d still marked active\n", lane);
                return false;
            }
            float rsum = 0.0F;
            for (int r = 0; r < 4; ++r) {
                rsum += bk0.leaf_rank4.ptr[lane * 4 + r];
            }
            if (!approx(rsum, 1.0F, 1.0e-4F) || !std::isfinite(bk0.leaf_util.ptr[lane])) {
                std::fprintf(stderr, "FAIL[4]: invalid latched leaf rank4/util lane=%d\n", lane);
                return false;
            }
        } else if (bk0.active.ptr[lane] != 0U) {
            // Open leaf must have 0% ura leak on priv_extra!
            const u16* ext = bk0.priv_extra_u16.ptr + static_cast<std::size_t>(lane) * 39U * 16U;
            for (int f = 0; f < 34; ++f) {
                if (ext[f * 16 + 7] != 0U) {
                    std::fprintf(stderr, "FAIL[4]: open leaf ura leak lane=%d f=%d\n", lane, f);
                    return false;
                }
            }
        }
    }
    std::printf(
        "[TEST 4] BeliefSearchPool 2-slot B=512 Paired-CRN + P1-23 copy-salt + latch (%d latched, "
        "%d open) OK\n",
        latched_cnt,
        open_cnt
    );
    return true;
}

bool test_zero_copy_active_bucket_pub(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 987654ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(32, 0);
    for (int s = 0; s < 14; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 2048, 4);
    sp.set_vgrp(make_test_vgrp());

    constexpr int G_max = 16;
    constexpr int m = 4;
    constexpr int K = 32;
    std::vector<State> roots(G_max);
    std::vector<u8> worlds(static_cast<std::size_t>(G_max * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G_max * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G_max * m), -1);
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < G_max; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
        const auto sw = sample_conserved_worlds_b1_b2(
            sp.tables(),
            roots[static_cast<std::size_t>(g)],
            nullptr,
            nullptr,
            K,
            2000ULL + static_cast<u64>(g),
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

    // Subwave: G=3, m=4, K=32 -> 384 active lanes packed into active_bucket=512 vs 0 (2048).
    Stage2WaveInput in_sub{};
    in_sub.root_states = roots.data();
    in_sub.G = 3;
    in_sub.m = m;
    in_sub.K = K;
    in_sub.worlds_g_k_4x37 = worlds.data();
    in_sub.cand_actions_g_m = cand_acts.data();
    in_sub.world_valid_g_k = wvalid.data();
    in_sub.wave_seed = 0x512CAFEULL;

    const int n_act0 = sp.load_stage2_wave(0, in_sub, 512);
    const int n_act1 = sp.load_stage2_wave(1, in_sub, 0);
    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    if (n_act0 != n_act1 || bk0.active_pub_bucket != 512 || bk1.active_pub_bucket != 2048) {
        std::fprintf(
            stderr,
            "FAIL[5]: active/bucket mismatch act=(%d vs %d) ab=(%d vs %d)\n",
            n_act0,
            n_act1,
            bk0.active_pub_bucket,
            bk1.active_pub_bucket
        );
        return false;
    }

    // Verify true zero-copy pointer identity on Slot 0 and parallel fallback parity on Slot 1.
    const FlatPartBuffer& fb0 = sp.pack_slot_flat_pub_u32(0, 512);
    const FlatPartBuffer& fb1_512 = sp.pack_slot_flat_pub_u32(1, 512);
    if (&fb0 != &bk0.flat_pub || fb0.flat_u32.ptr != bk0.flat_pub.flat_u32.ptr ||
        &fb1_512 == &bk1.flat_pub) {
        std::fprintf(stderr, "FAIL[5]: zero-copy / fallback buffer identity check failed\n");
        return false;
    }
    if (fb0.layout.total_words != fb1_512.layout.total_words ||
        std::memcmp(fb0.flat_u32.ptr, fb1_512.flat_u32.ptr, fb0.layout.total_words * sizeof(u32)) !=
            0) {
        std::fprintf(stderr, "FAIL[5]: initial active_bucket=512 flat_u32 mismatch vs cap=2048\n");
        return false;
    }
    if (!compare_flat_pub_lanes(fb0, bk1, 512, 512, "5a-init512")) {
        return false;
    }

    // Requesting bucket > active_pub_bucket (1024 > 512) must copy [0..512) and cleanly pad tail.
    const FlatPartBuffer& fb0_1024 = sp.pack_slot_flat_pub_u32(0, 1024);
    if (!compare_flat_pub_lanes(fb0_1024, bk1, 1024, 512, "5b-up1024")) {
        return false;
    }

    // Step 12 plies on both slots and verify bit-exact parity + zero slice overwrite every ply.
    std::vector<i32> roll_acts(2048, 0);
    for (int ply = 0; ply < 12; ++ply) {
        for (int lane = 0; lane < 384; ++lane) {
            const int lc = bk1.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        const int a0 = sp.step_wave(0, roll_acts.data(), true);
        const int a1 = sp.step_wave(1, roll_acts.data(), true);
        if (a0 != a1) {
            std::fprintf(stderr, "FAIL[5]: ply=%d n_active mismatch (%d vs %d)\n", ply, a0, a1);
            return false;
        }
        const FlatPartBuffer& p0 = sp.pack_slot_flat_pub_u32(0, 512);
        const FlatPartBuffer& p1 = sp.pack_slot_flat_pub_u32(1, 512);
        if (&p0 != &bk0.flat_pub ||
            std::memcmp(p0.flat_u32.ptr, p1.flat_u32.ptr, p0.layout.total_words * sizeof(u32)) !=
                0) {
            std::fprintf(stderr, "FAIL[5]: ply=%d flat_pub_u32 diverged (slice overwrite!)\n", ply);
            return false;
        }
        if (std::memcmp(bk0.active.ptr, bk1.active.ptr, 512U) != 0 ||
            std::memcmp(bk0.latched.ptr, bk1.latched.ptr, 512U) != 0 ||
            std::memcmp(bk0.leaf_util.ptr, bk1.leaf_util.ptr, 512U * sizeof(float)) != 0 ||
            std::memcmp(bk0.leaf_rank4.ptr, bk1.leaf_rank4.ptr, 512U * 4U * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL[5]: ply=%d leaf/latch metadata mismatch\n", ply);
            return false;
        }
    }

    // Clamp check: active_bucket=256 < total=384 must safely clamp up to capacity=2048.
    (void)sp.load_stage2_wave(0, in_sub, 256);
    if (bk0.active_pub_bucket != 2048) {
        std::fprintf(
            stderr,
            "FAIL[5]: active_bucket=256 < total=384 did not clamp to 2048 (got %d)\n",
            bk0.active_pub_bucket
        );
        return false;
    }

    // Switch back up to full 2048-lane wave (G=16, m=4, K=32) with active_bucket=2048 vs 0.
    Stage2WaveInput in_full = in_sub;
    in_full.G = G_max;
    in_full.wave_seed = 0x2048BEEFULL;
    const int fa0 = sp.load_stage2_wave(0, in_full, 2048);
    const int fa1 = sp.load_stage2_wave(1, in_full, 0);
    if (fa0 != fa1 || bk0.active_pub_bucket != 2048 || bk1.active_pub_bucket != 2048) {
        std::fprintf(stderr, "FAIL[5]: switch back to 2048 wave failed\n");
        return false;
    }
    for (int ply = 0; ply < 4; ++ply) {
        for (int lane = 0; lane < 2048; ++lane) {
            const int lc = bk1.legal_counts.ptr[lane];
            roll_acts[static_cast<std::size_t>(lane)] = (lc > 0) ? ((ply + lane) % lc) : 0;
        }
        if (sp.step_wave(0, roll_acts.data(), true) != sp.step_wave(1, roll_acts.data(), true)) {
            std::fprintf(stderr, "FAIL[5]: 2048 wave ply=%d n_active mismatch\n", ply);
            return false;
        }
    }
    const FlatPartBuffer& f0 = sp.pack_slot_flat_pub_u32(0, 2048);
    const FlatPartBuffer& f1 = sp.pack_slot_flat_pub_u32(1, 2048);
    if (&f0 != &bk0.flat_pub ||
        std::memcmp(f0.flat_u32.ptr, f1.flat_u32.ptr, f0.layout.total_words * sizeof(u32)) != 0) {
        std::fprintf(stderr, "FAIL[5]: switch back to 2048 flat_u32 mismatch\n");
        return false;
    }

    // Switch back down to active_bucket=512 and confirm tail [512..2048) non-pub arrays are clean.
    (void)sp.load_stage2_wave(0, in_sub, 512);
    for (int lane = 512; lane < 2048; ++lane) {
        if (bk0.active.ptr[lane] != 0U || bk0.latched.ptr[lane] != 0U ||
            bk0.latched_term.ptr[lane] != 0U || bk0.leaf_util.ptr[lane] != 0.0F ||
            bk0.root_seat.ptr[lane] != 0 || bk0.actor_seat.ptr[lane] != 0 ||
            bk0.cand_action_id_bk.ptr[lane * 32] != -1) {
            std::fprintf(stderr, "FAIL[5]: stale non-pub tail after 2048->512 lane=%d\n", lane);
            return false;
        }
    }

    std::printf(
        "[TEST 5] H1 zero-copy active_bucket=512 vs 2048 + 12-ply step + 512->2048->512 switch OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
