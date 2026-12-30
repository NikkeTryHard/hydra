#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_configurable_num_slots_three_slot_isolation(const std::string& tables_dir) {
    // 1. Bounds checks on num_slots constructor parameter and default 2-slot behavior.
    bool threw_zero = false;
    try {
        BeliefSearchPool bad0(tables_dir, 64, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 0);
        (void)bad0;
    } catch (const std::invalid_argument&) {
        threw_zero = true;
    }
    bool threw_over_max = false;
    try {
        BeliefSearchPool bad_max(
            tables_dir,
            64,
            2,
            RuleConfig::tenhou_houou(),
            kWireVersionV72,
            BeliefSearchPool::kMaxSlots + 1
        );
        (void)bad_max;
    } catch (const std::invalid_argument&) {
        threw_over_max = true;
    }
    if (!threw_zero || !threw_over_max) {
        std::fprintf(stderr, "FAIL[15]: invalid num_slots did not throw invalid_argument\n");
        return false;
    }

    BeliefSearchPool sp_def(tables_dir, 64, 2);
    if (sp_def.num_slots() != 2) {
        std::fprintf(stderr, "FAIL[15]: default num_slots=%d expected 2\n", sp_def.num_slots());
        return false;
    }
    bool threw_def_s2 = false;
    try {
        (void)sp_def.slot_bank(2);
    } catch (const std::out_of_range&) {
        threw_def_s2 = true;
    }
    if (!threw_def_s2) {
        std::fprintf(stderr, "FAIL[15]: default 2-slot pool did not reject slot=2\n");
        return false;
    }

    // 2. 3-slot pool: independent load/step/pack across slots 0, 1, 2 with zero cross-slot drift.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261226ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 12; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    BeliefSearchPool sp(tables_dir, 128, 4, RuleConfig::tenhou_houou(), kWireVersionV72, 3);
    sp.set_vgrp(make_test_vgrp());
    if (sp.num_slots() != 3) {
        std::fprintf(stderr, "FAIL[15]: 3-slot pool num_slots=%d expected 3\n", sp.num_slots());
        return false;
    }
    bool threw_neg = false;
    bool threw_s3 = false;
    try {
        (void)sp.slot_bank(-1);
    } catch (const std::out_of_range&) {
        threw_neg = true;
    }
    try {
        (void)sp.slot_bank(3);
    } catch (const std::out_of_range&) {
        threw_s3 = true;
    }
    if (!threw_neg || !threw_s3) {
        std::fprintf(stderr, "FAIL[15]: 3-slot pool failed bounds check on -1 or 3\n");
        return false;
    }

    constexpr int G = 2;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 64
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
            15000ULL + static_cast<u64>(g),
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

    Stage2WaveInput in0{};
    in0.root_states = roots.data();
    in0.G = G;
    in0.m = m;
    in0.K = K;
    in0.worlds_g_k_4x37 = worlds.data();
    in0.cand_actions_g_m = cand_acts.data();
    in0.world_valid_g_k = wvalid.data();
    in0.wave_seed = 0x1500ULL;

    Stage2WaveInput in1 = in0;
    in1.wave_seed = 0x1501ULL;
    Stage2WaveInput in2 = in0;
    in2.wave_seed = 0x1502ULL;

    const int n0 = sp.load_stage2_wave(0, in0, 64);
    const int n1 = sp.load_stage2_wave(1, in1, 128);
    const int n2 = sp.load_stage2_wave(2, in2, 64);
    if (n0 <= 0 || n1 <= 0 || n2 <= 0) {
        std::fprintf(
            stderr,
            "FAIL[15]: expected active lanes across all 3 slots (%d,%d,%d)\n",
            n0,
            n1,
            n2
        );
        return false;
    }

    const auto& bk0 = sp.slot_bank(0);
    const auto& bk1 = sp.slot_bank(1);
    const auto& bk2 = sp.slot_bank(2);
    if (bk0.active_pub_bucket != 64 || bk1.active_pub_bucket != 128 ||
        bk2.active_pub_bucket != 64) {
        std::fprintf(stderr, "FAIL[15]: unexpected per-slot active_pub_bucket\n");
        return false;
    }

    // Snapshot slot 0 before stepping slots 1 and 2.
    std::vector<u32> snap0_pub(
        bk0.flat_pub.flat_u32.ptr,
        bk0.flat_pub.flat_u32.ptr + bk0.flat_pub.layout.total_words
    );
    std::vector<u8> snap0_act(bk0.active.ptr, bk0.active.ptr + N);
    std::vector<float> snap0_util(bk0.leaf_util.ptr, bk0.leaf_util.ptr + N);

    // Step slot 1 four times and verify slot 0 is 100% untouched.
    std::vector<i32> acts(N, 0);
    for (int st = 0; st < 4; ++st) {
        for (int l = 0; l < N; ++l) {
            const int lc = bk1.legal_counts.ptr[l];
            acts[static_cast<std::size_t>(l)] = (lc > 0) ? ((st + l) % lc) : 0;
        }
        (void)sp.step_wave(1, acts.data(), true);
    }
    std::vector<u32> snap1_pub(
        bk1.flat_pub.flat_u32.ptr,
        bk1.flat_pub.flat_u32.ptr + bk1.flat_pub.layout.total_words
    );
    std::vector<u8> snap1_act(bk1.active.ptr, bk1.active.ptr + N);

    // Step slot 2 via fused step_wave_and_pack_pub and verify slots 0 and 1 are 100% untouched.
    const int buckets[3] = {16, 32, 64};
    for (int st = 0; st < 3; ++st) {
        for (int l = 0; l < N; ++l) {
            const int lc = bk2.legal_counts.ptr[l];
            acts[static_cast<std::size_t>(l)] = (lc > 0) ? ((st * 3 + l) % lc) : 0;
        }
        (void)sp.step_wave_and_pack_pub(2, acts.data(), N, true, buckets, 3);
    }

    if (std::memcmp(bk0.flat_pub.flat_u32.ptr, snap0_pub.data(), snap0_pub.size() * sizeof(u32)) !=
            0 ||
        std::memcmp(bk0.active.ptr, snap0_act.data(), static_cast<std::size_t>(N)) != 0 ||
        std::memcmp(
            bk0.leaf_util.ptr,
            snap0_util.data(),
            static_cast<std::size_t>(N) * sizeof(float)
        ) != 0) {
        std::fprintf(stderr, "FAIL[15]: slot 0 corrupted after stepping slots 1 and 2\n");
        return false;
    }
    if (std::memcmp(bk1.flat_pub.flat_u32.ptr, snap1_pub.data(), snap1_pub.size() * sizeof(u32)) !=
            0 ||
        std::memcmp(bk1.active.ptr, snap1_act.data(), static_cast<std::size_t>(N)) != 0) {
        std::fprintf(stderr, "FAIL[15]: slot 1 corrupted after stepping slot 2\n");
        return false;
    }

    std::printf(
        "[TEST 15] Configurable num_slots=3 independent load/step/pack isolation (n0=%d, n1=%d, "
        "n2=%d) OK\n",
        n0,
        n1,
        n2
    );
    return true;
}

bool test_dirty_lanes_tail_zeroing_indexed_pub(const std::string& tables_dir) {
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 991516ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 14; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            step_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + (s % lc)] : 0;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G = 4;
    constexpr int m = 2;
    constexpr int K = 16;
    constexpr int N = G * m * K;  // 128
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), -1);
    const auto& bf = pool.buffers(0);
    {
        BeliefSearchPool sp_tmp(tables_dir, 128, 4);
        for (int g = 0; g < G; ++g) {
            roots[static_cast<std::size_t>(g)] = pool.state(0, g);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp_tmp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                16000ULL + static_cast<u64>(g),
                1.35F,
                2,
                sp_tmp.rules()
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
    }

    Stage2WaveInput in{};
    in.root_states = roots.data();
    in.G = G;
    in.m = m;
    in.K = K;
    in.worlds_g_k_4x37 = worlds.data();
    in.cand_actions_g_m = cand_acts.data();
    in.world_valid_g_k = wvalid.data();
    in.wave_seed = 0xD1A700ULL;

    for (const int wv : {kWireVersionV72, kWireVersionV73}) {
        BeliefSearchPool sp(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
        sp.set_vgrp(make_test_vgrp());
        (void)sp.load_stage2_wave(0, in, 256);

        // Verify exact bit-identical flat_u32 against a brand-new pool buffer across both
        // serial (bucket=64: 40 -> 15 -> 25 -> 5 -> 0 -> 30) and parallel (bucket=128: 100 -> 35
        // -> 75 -> 12) sequences, plus an interleaved pack_slot_flat_pub_u32(0, 64) dirtying pass.
        auto verify_seq = [&](int bucket, std::initializer_list<int> seq) -> bool {
            int step_idx = 0;
            for (const int n_sel : seq) {
                std::vector<i32> ids(static_cast<std::size_t>(n_sel));
                for (int i = 0; i < n_sel; ++i) {
                    ids[static_cast<std::size_t>(i)] = (i * 3 + step_idx * 5) % N;
                }
                const FlatPartBuffer& fb = sp.pack_slot_flat_pub_indexed_u32(
                    0,
                    n_sel > 0 ? ids.data() : nullptr,
                    n_sel,
                    bucket
                );
                if (fb.dirty_maj != n_sel) {
                    std::fprintf(
                        stderr,
                        "FAIL[16]: wv=%d bucket=%d n_sel=%d dirty_maj=%d expected %d\n",
                        wv,
                        bucket,
                        n_sel,
                        fb.dirty_maj,
                        n_sel
                    );
                    return false;
                }

                // Fresh zeroed reference pool with never-used cached buffer.
                BeliefSearchPool sp_ref(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
                sp_ref.set_vgrp(make_test_vgrp());
                (void)sp_ref.load_stage2_wave(0, in, 256);
                const FlatPartBuffer& ref = sp_ref.pack_slot_flat_pub_indexed_u32(
                    0,
                    n_sel > 0 ? ids.data() : nullptr,
                    n_sel,
                    bucket
                );
                if (fb.layout.total_words != ref.layout.total_words ||
                    std::memcmp(
                        fb.flat_u32.ptr,
                        ref.flat_u32.ptr,
                        fb.layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[16]: wv=%d bucket=%d step=%d n_sel=%d flat_u32 mismatch vs fresh\n",
                        wv,
                        bucket,
                        step_idx,
                        n_sel
                    );
                    return false;
                }

                // Explicitly verify padded lanes [n_sel..bucket) have lc == 1 and el == 0.
                const auto* el_p =
                    reinterpret_cast<const i32*>(fb.flat_u32.ptr + fb.layout.meta_i32.start);
                const auto* lc_p = reinterpret_cast<const i32*>(
                    fb.flat_u32.ptr + fb.layout.meta_i32.start + static_cast<std::size_t>(bucket)
                );
                for (int i = n_sel; i < bucket; ++i) {
                    if (el_p[i] != 0 || lc_p[i] != 1) {
                        std::fprintf(
                            stderr,
                            "FAIL[16]: wv=%d bucket=%d n_sel=%d pad lane %d el=%d lc=%d\n",
                            wv,
                            bucket,
                            n_sel,
                            i,
                            el_p[i],
                            lc_p[i]
                        );
                        return false;
                    }
                }
                ++step_idx;
            }
            return true;
        };

        if (!verify_seq(64, {40, 15, 25, 5, 0, 30})) {
            return false;
        }
        // Interleave pack_slot_flat_pub_u32(0, 64) to dirty all 64 lanes, then shrink to 5.
        const FlatPartBuffer& full64 = sp.pack_slot_flat_pub_u32(0, 64);
        if (full64.dirty_maj != 64) {
            std::fprintf(
                stderr,
                "FAIL[16]: wv=%d pack_slot_flat_pub_u32 dirty_maj=%d expected 64\n",
                wv,
                full64.dirty_maj
            );
            return false;
        }
        if (!verify_seq(64, {5, 19, 3})) {
            return false;
        }
        if (!verify_seq(128, {100, 35, 75, 12})) {
            return false;
        }
    }

    std::printf(
        "[TEST 16] dirty_maj tail zeroing in pack_slot_flat_pub_indexed_u32 (v7.2 + v7.3, "
        "bucket=64 40->15->25->5->0->30 + pub_u32 interleave + bucket=128 parallel) OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
