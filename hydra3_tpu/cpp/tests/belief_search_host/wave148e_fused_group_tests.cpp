#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave148e_fused_group_step_and_coalesce(const std::string& tables_dir) {
    constexpr int kCap = 192;

    constexpr int kG = 4;

    constexpr int kM = 3;

    const std::array<int, 3> k_worlds = {11, 11, 10};
    // (132, 132, 120) asymmetric P=3 splits
    const std::vector<int> buckets = {16, 32, 48, 64, 96, 128, 160};

    const int kMaxInitBucket = 160;

    std::vector<float> flat_w(kH3Grp2PayloadFloats, 0.0F);

    for (std::size_t i = 0U; i < flat_w.size(); ++i) {
        const u64 h = splitmix64(0x148E0001ULL + static_cast<u64>(i));
        flat_w[i] = (static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F) * 0.14F;
    }

    H3Grp2Mlp vgrp;

    vgrp.set_flat_weights(flat_w.data(), flat_w.size());

    // Gather 4 real mid-round roots with >= 3 legal discard candidates and 32 worlds each.
    MahCuTpuPool seed_p(tables_dir, 24, 1, 2, 0x148E1000ULL, 0, 16);

    seed_p.reset_cohort(0, false, true);

    std::vector<i32> s_acts(24, 0);

    for (int stp = 0; stp < 18; ++stp) {
        const auto& bf = seed_p.buffers(0);
        for (int g = 0; g < 24; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            s_acts[static_cast<std::size_t>(g)] =
                (lc > 0) ? bf.cand_action_id_bk.ptr[g * 32 + ((stp + g) % std::min(lc, 32))] : 0;
        }
        seed_p.step_and_encode(0, s_acts.data(), false, true, true);
    }

    std::vector<State> roots(kG);

    std::vector<i32> pair_roots;

    std::vector<i32> pair_cands;

    std::vector<u8> worlds32(static_cast<std::size_t>(kG * 32) * 148U, 0U);

    int found_g = 0;

    for (int g = 0; g < 24 && found_g < kG; ++g) {
        const State& st = seed_p.state(0, g);
        if (st.terminated) {
            continue;
        }
        std::vector<i32> legal_d;
        for (int a = 0; a < 34; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                legal_d.push_back(a);
            }
        }
        if (static_cast<int>(legal_d.size()) < kM) {
            continue;
        }
        roots[static_cast<std::size_t>(found_g)] = st;
        for (int mi = 0; mi < kM; ++mi) {
            pair_roots.push_back(found_g);
            pair_cands.push_back(legal_d[static_cast<std::size_t>(mi)]);
        }
        const auto sw = sample_conserved_worlds_b1_b2(
            seed_p.tables(),
            st,
            nullptr,
            nullptr,
            32,
            0x148E2000ULL + static_cast<u64>(found_g),
            1.35F,
            0,
            seed_p.rules()
        );
        std::memcpy(
            worlds32.data() + static_cast<std::size_t>(found_g * 32) * 148U,
            sw.worlds_4x37.data(),
            32U * 148U
        );
        ++found_g;
    }

    if (found_g != kG) {
        std::fprintf(stderr, "FAIL[TEST 32]: failed to gather %d roots\n", kG);
        return false;
    }

    // Slice worlds32 into 3 disjoint contiguous subsets of sizes (11, 11, 10).
    std::array<std::vector<u8>, 3> sub_worlds;

    std::array<std::vector<u8>, 3> sub_wvalid;

    std::array<std::vector<i32>, 3> sub_src_kw;

    std::array<std::vector<i32>, 3> sub_copy_idx;

    int w_off = 0;

    for (int k = 0; k < 3; ++k) {
        const int kw = k_worlds[static_cast<std::size_t>(k)];
        sub_worlds[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw) * 148U);
        sub_wvalid[static_cast<std::size_t>(k)].assign(static_cast<std::size_t>(kG * kw), 1U);
        sub_src_kw[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw));
        sub_copy_idx[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(kG * kw));
        for (int g = 0; g < kG; ++g) {
            std::memcpy(
                sub_worlds[static_cast<std::size_t>(k)].data() +
                    static_cast<std::size_t>(g * kw) * 148U,
                worlds32.data() + static_cast<std::size_t>(g * 32 + w_off) * 148U,
                static_cast<std::size_t>(kw) * 148U
            );
            for (int wi = 0; wi < kw; ++wi) {
                sub_src_kw[static_cast<std::size_t>(k)][static_cast<std::size_t>(g * kw + wi)] =
                    w_off + wi;
                sub_copy_idx[static_cast<std::size_t>(k)][static_cast<std::size_t>(g * kw + wi)] =
                    g;
            }
        }
        w_off += kw;
    }

    auto load_slot_k =
        [&](BeliefSearchPool& sp, int sid, int k_idx, int active_b, int min_b, u64 wseed) -> int {
        const auto ku = static_cast<std::size_t>(k_idx);
        Stage2WaveRaggedInput rin{};
        rin.root_states = roots.data();
        rin.G = kG;
        rin.K = k_worlds[ku];
        rin.n_pairs = static_cast<int>(pair_roots.size());
        rin.worlds_g_k_4x37 = sub_worlds[ku].data();
        rin.pair_root_idx = pair_roots.data();
        rin.pair_cand_actions = pair_cands.data();
        rin.world_valid_g_k = sub_wvalid[ku].data();
        rin.src_kw_g_k = sub_src_kw[ku].data();
        rin.copy_idx_g_k = sub_copy_idx[ku].data();
        rin.wave_seed = wseed;
        rin.payoff = kDefaultPayoffPl120;
        return sp.load_stage2_wave_ragged(sid, rin, active_b, true, min_b);
    };

    // 1. Negative guards (unconfigured, n_slots bounds, duplicate slot_ids, unloaded slot,
    //    action_stride too small, dst_bucket too small, min_bucket OOB).
    {
        BeliefSearchPool sp_g(tables_dir, kCap, 2, RuleConfig::tenhou_houou(), kWireVersionV72, 4);
        const std::array<int, 3> sids = {0, 1, 2};
        const std::array<int, 3> dup_sids = {0, 1, 0};
        std::vector<i32> acts_g(3U * static_cast<std::size_t>(kCap), 0);
        if (!expect_throws_ex<std::logic_error>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 3, acts_g.data(), kCap);
                },
                "unconfigured step_fused_group_and_pack_pub_fast"
            )) {
            return false;
        }
        sp_g.configure_step_defaults(buckets, kDefaultPayoffPl120);
        if (!expect_throws_ex<std::out_of_range>(
                [&]() {
                    (void)load_slot_k(sp_g, 0, 0, 160, -1, 0x148E3000ULL);
                },
                "load_stage2_wave_ragged min_bucket < 0"
            ) ||
            !expect_throws_ex<std::out_of_range>(
                [&]() {
                    (void)load_slot_k(sp_g, 0, 0, 160, kCap + 1, 0x148E3000ULL);
                },
                "load_stage2_wave_ragged min_bucket > cap"
            )) {
            return false;
        }
        (void)load_slot_k(sp_g, 0, 0, 160, 0, 0x148E3000ULL);
        (void)load_slot_k(sp_g, 1, 1, 160, 0, 0x148E3000ULL);
        // Slot 2 intentionally left unloaded.
        if (!expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 0, acts_g.data(), kCap);
                },
                "n_slots == 0"
            ) ||
            !expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 4, acts_g.data(), kCap);
                },
                "n_slots == 4"
            ) ||
            !expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)sp_g.step_fused_group_and_pack_pub_fast(
                        dup_sids.data(),
                        3,
                        acts_g.data(),
                        kCap
                    );
                },
                "duplicate slot_ids"
            ) ||
            !expect_throws_ex<std::logic_error>(
                [&]() {
                    (void)sp_g
                        .step_fused_group_and_pack_pub_fast(sids.data(), 3, acts_g.data(), kCap);
                },
                "unloaded slot 2"
            ) ||
            !expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)
                        sp_g.step_fused_group_and_pack_pub_fast(sids.data(), 2, acts_g.data(), 10);
                },
                "action_stride too small"
            ) ||
            !expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 0, 64);
                },
                "coalesce n_slots == 0"
            ) ||
            !expect_throws_ex<std::invalid_argument>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(dup_sids.data(), 3, 256);
                },
                "coalesce duplicate slot_ids"
            ) ||
            !expect_throws_ex<std::logic_error>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 3, 512);
                },
                "coalesce unloaded slot 2"
            ) ||
            !expect_throws_ex<std::out_of_range>(
                [&]() {
                    (void)sp_g.coalesce_slots_flat_pub_u32(sids.data(), 2, 16);
                },
                "coalesce dst_bucket too small"
            )) {
            return false;
        }
    }

    // 2. Full 40+ ply matrix across (wv=6, wv=8) x (packed=false, packed=true), plus v7 check.
    struct ConfigCase {
        int wv;
        bool packed;
        int n_plies;
        const char* name;
    };

    const std::array<ConfigCase, 5> cases = {{
        {kWireVersionV72, false, 44, "v6_unpacked"},
        {kWireVersionV72, true, 44, "v6_packed"},
        {kTpuWireVersionV8, false, 44, "v8_unpacked"},
        {kTpuWireVersionV8, true, 44, "v8_packed"},
        {kWireVersionV73, false, 6, "v7_unpacked"},
    }};

    int total_asym_prevented = 0;

    int total_s4w_parallel_plies = 0;

    int total_coalesce_checks = 0;

    const std::array<int, 3> sids3 = {0, 1, 2};

    for (const ConfigCase& cc : cases) {
        BeliefSearchPool
            sp_ref(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        BeliefSearchPool
            sp_unlk(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        BeliefSearchPool
            sp_lock(tables_dir, kCap, 4, RuleConfig::tenhou_houou(), cc.wv, 3, cc.packed);
        for (BeliefSearchPool* sp : {&sp_ref, &sp_unlk, &sp_lock}) {
            sp->set_vgrp(vgrp);
            sp->configure_step_defaults(buckets, kDefaultPayoffPl120);
        }

        auto reload_all = [&](u64 wseed) -> bool {
            for (int k = 0; k < 3; ++k) {
                const int b0 = (k < 2) ? 160 : 128;  // Slot 2 naturally fits in 128 (< 160)!
                const int nr = load_slot_k(sp_ref, k, k, b0, 0, wseed);
                const int nu = load_slot_k(sp_unlk, k, k, b0, 0, wseed);
                const int nl = load_slot_k(sp_lock, k, k, b0, kMaxInitBucket, wseed);
                if (nr != nu || nr != nl || nr <= 0 ||
                    sp_lock.slot_bank(k).active_pub_bucket != kMaxInitBucket) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s]: reload_all mismatch k=%d (%d,%d,%d) b=%d\n",
                        cc.name,
                        k,
                        nr,
                        nu,
                        nl,
                        sp_lock.slot_bank(k).active_pub_bucket
                    );
                    return false;
                }
                (void)sp_ref.pop_finished_roots(k);
                (void)sp_unlk.pop_finished_roots(k);
                (void)sp_lock.pop_finished_roots(k);
            }
            return true;
        };

        int reload_idx = 0;
        if (!reload_all(0x148E4000ULL + static_cast<u64>(cc.wv) * 31ULL)) {
            return false;
        }

        // Verify zero-malloc reuse + dirty_maj tail zeroing on coalesce_slots_flat_pub_u32!
        {
            const std::array<int, 2> sids2 = {0, 2};
            const u32* ptr1 =
                sp_lock.coalesce_slots_flat_pub_u32(sids2.data(), 2, 288).flat_u32.ptr;
            if (!verify_coalesce_parity(sp_lock, sids2.data(), 2, 288, cc.name)) {
                return false;
            }
            const u32* ptr2 =
                sp_lock.coalesce_slots_flat_pub_u32(sids2.data(), 1, 288).flat_u32.ptr;
            if (ptr1 != ptr2 || !verify_coalesce_parity(sp_lock, sids2.data(), 1, 288, cc.name)) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s]: coalesce_slots_flat_pub_u32 reallocated or dirty tail\n",
                    cc.name
                );
                return false;
            }
            total_coalesce_checks += 2;
        }

        std::vector<i32> acts_ref(static_cast<std::size_t>(kCap), 0);
        std::vector<i32> acts_unlk_2d(3U * static_cast<std::size_t>(kCap), 0);
        std::vector<i32> acts_lock_2d(3U * static_cast<std::size_t>(kCap), 0);

        for (int ply = 0; ply < cc.n_plies; ++ply) {
            int max_act_now = 0;
            int sum_act_now = 0;
            bool all_le48 = true;
            for (int k = 0; k < 3; ++k) {
                const int na = sp_ref.slot_bank(k).n_active;
                max_act_now = std::max(max_act_now, na);
                sum_act_now += na;
                if (na > BeliefSearchPool::kStepSerialMaxWork) {
                    all_le48 = false;
                }
            }
            if (max_act_now <= 0) {
                ++reload_idx;
                if (!reload_all(
                        0x148E4000ULL + static_cast<u64>(cc.wv) * 31ULL +
                        static_cast<u64>(reload_idx) * 101ULL
                    )) {
                    return false;
                }
                continue;
            }
            if (all_le48 && sum_act_now > BeliefSearchPool::kStepSerialMaxWork) {
                ++total_s4w_parallel_plies;
            }

            // Pick deterministic actions keyed by orig lane so ref, unlk, and lock take the EXACT
            // same candidate action per orig lane even when pub_slot indices differ across buckets!
            auto fill_slot_acts = [&](const SearchSlotBank& bk, i32* dst) {
                const int nc = bk.n_compacted;
                const FlatPartBuffer& fb =
                    *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
                const auto* lc_p = reinterpret_cast<const i32*>(
                    fb.flat_u32.ptr + fb.layout.meta_i32.start +
                    static_cast<std::size_t>(fb.layout.b_maj)
                );
                for (int i = 0; i < nc; ++i) {
                    const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[i] : i;
                    const int lc = lc_p[static_cast<std::size_t>(i)];
                    dst[i] = (lc > 0) ? ((ply * 5 + orig) % lc) : 0;
                }
            };

            std::array<StepAndPackResult, 3> r_seq{};
            std::array<std::vector<i32>, 3> done_seq;
            for (int k = 0; k < 3; ++k) {
                const auto& bk_r = sp_ref.slot_bank(k);
                fill_slot_acts(bk_r, acts_ref.data());
                fill_slot_acts(
                    sp_unlk.slot_bank(k),
                    acts_unlk_2d.data() +
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(kCap)
                );
                fill_slot_acts(
                    sp_lock.slot_bank(k),
                    acts_lock_2d.data() +
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(kCap)
                );
                if (bk_r.n_active > 0) {
                    r_seq[static_cast<std::size_t>(k)] = sp_ref.step_wave_and_pack_pub_fast(
                        k,
                        acts_ref.data(),
                        bk_r.n_compacted,
                        true,
                        true,
                        true
                    );
                    done_seq[static_cast<std::size_t>(k)] = sp_ref.pop_finished_roots(k);
                }
            }

            const FusedStepGroupResult r_unlk = sp_unlk.step_fused_group_and_pack_pub_fast(
                sids3.data(),
                3,
                acts_unlk_2d.data(),
                kCap,
                true,
                true,
                false
            );
            const FusedStepGroupResult r_lock = sp_lock.step_fused_group_and_pack_pub_fast(
                sids3.data(),
                3,
                acts_lock_2d.data(),
                kCap,
                true,
                true,
                true
            );

            bool seq_asym = false;
            int seq_b_first = -1;
            int any_nonempty = 0;
            for (int k = 0; k < 3; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                const int exp_act = r_seq[ku].n_active;
                const int exp_bkt = (exp_act > 0) ? r_seq[ku].bucket : 0;
                if (exp_act > 0) {
                    ++any_nonempty;
                    if (seq_b_first < 0) {
                        seq_b_first = exp_bkt;
                    } else if (exp_bkt != seq_b_first) {
                        seq_asym = true;
                    }
                }
                const auto d_unlk = sp_unlk.pop_finished_roots(k);
                const auto d_lock = sp_lock.pop_finished_roots(k);
                if (r_unlk.n_active[k] != exp_act || r_unlk.slot_bucket[k] != exp_bkt ||
                    r_unlk.n_newly_done_roots[k] != static_cast<int>(done_seq[ku].size()) ||
                    d_unlk != done_seq[ku]) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: unlocked mismatch (%d,%d) vs (%d,%d)\n",
                        cc.name,
                        ply,
                        k,
                        r_unlk.n_active[k],
                        r_unlk.slot_bucket[k],
                        exp_act,
                        exp_bkt
                    );
                    return false;
                }
                if (r_lock.n_active[k] != exp_act ||
                    r_lock.n_newly_done_roots[k] != static_cast<int>(done_seq[ku].size()) ||
                    d_lock != done_seq[ku]) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: locked n_active/done mismatch\n",
                        cc.name,
                        ply,
                        k
                    );
                    return false;
                }
                if (exp_act > 0 && r_lock.slot_bucket[k] != r_lock.fused_bucket) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: locked bucket %d != fused_bucket %d\n",
                        cc.name,
                        ply,
                        k,
                        r_lock.slot_bucket[k],
                        r_lock.fused_bucket
                    );
                    return false;
                }
                if (exp_act == 0 && r_lock.slot_bucket[k] != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d k=%d]: empty slot had non-zero bucket %d\n",
                        cc.name,
                        ply,
                        k,
                        r_lock.slot_bucket[k]
                    );
                    return false;
                }
                if (!verify_slot_pub_active_and_tail(
                        sp_ref.slot_bank(k),
                        sp_unlk.slot_bank(k),
                        ply,
                        k,
                        "unlocked"
                    ) ||
                    !verify_slot_pub_active_and_tail(
                        sp_ref.slot_bank(k),
                        sp_lock.slot_bank(k),
                        ply,
                        k,
                        "locked"
                    )) {
                    return false;
                }
                // Full flat_u32 0-bit check for unlocked mode (identical bucket & slot ordering).
                if (exp_act > 0) {
                    const FlatPartBuffer& f_r = sp_ref.pack_slot_flat_pub_u32(k, exp_bkt);
                    const FlatPartBuffer& f_u = sp_unlk.pack_slot_flat_pub_u32(k, exp_bkt);
                    if (f_r.layout.total_words != f_u.layout.total_words ||
                        std::memcmp(
                            f_r.flat_u32.ptr,
                            f_u.flat_u32.ptr,
                            f_r.layout.total_words * sizeof(u32)
                        ) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[TEST 32 %s ply=%d k=%d]: unlocked full flat_u32 mismatch\n",
                            cc.name,
                            ply,
                            k
                        );
                        return false;
                    }
                }
            }
            if (r_lock.fused_ok != (any_nonempty > 0)) {
                std::fprintf(stderr, "FAIL[TEST 32 %s ply=%d]: fused_ok mismatch\n", cc.name, ply);
                return false;
            }
            if (seq_asym && r_lock.fused_ok) {
                ++total_asym_prevented;
            }
            // Spot-check coalesce_slots_flat_pub_u32 whenever 3-slot tail fits <= 160.
            int sum_pub = 0;
            for (int k = 0; k < 3; ++k) {
                const auto& bkl = sp_lock.slot_bank(k);
                sum_pub += (bkl.n_active > 0) ? bkl.n_compacted : 0;
            }
            if (sum_pub > 0 && sum_pub <= 160 && (ply % 7) == 0) {
                int dst_b = 160;
                for (const int bi : buckets) {
                    if (bi >= sum_pub) {
                        dst_b = bi;
                        break;
                    }
                }
                if (!verify_coalesce_parity(sp_lock, sids3.data(), 3, dst_b, cc.name)) {
                    return false;
                }
                ++total_coalesce_checks;
            }
        }
    }

    if (total_asym_prevented <= 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 32]: expected >=1 asymmetric bucket split prevented across (11,11,10) runs\n"
        );
        return false;
    }

    std::printf(
        "[TEST 32] Wave-148E step_fused_group_and_pack_pub_fast + coalesce_slots_flat_pub_u32 OK: "
        "v6/v7/v8 packed+unpacked 0-bit parity, asym_splits_prevented=%d, "
        "s4w_parallel_plies=%d, coalesce_checks=%d, guards=OK\n",
        total_asym_prevented,
        total_s4w_parallel_plies,
        total_coalesce_checks
    );

    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
