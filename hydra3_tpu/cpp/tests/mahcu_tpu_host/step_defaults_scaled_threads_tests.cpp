#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_step_defaults_and_scaled_threads_parity(const std::string& tables_dir) {
    static_assert(BeliefSearchPool::kStepSerialMaxWork == 48);
    constexpr int kCap = 128;
    constexpr int kMtThreads = 16;

    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x141C574550ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.18F;
    }
    H3Grp2Mlp vgrp;
    vgrp.set_flat_weights(flat.data(), flat.size());

    BeliefSearchPool sp_ref(tables_dir, kCap, 1, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    BeliefSearchPool
        sp_mt(tables_dir, kCap, kMtThreads, RuleConfig::tenhou_houou(), kWireVersionV72, 2);
    sp_ref.set_vgrp(vgrp);
    sp_mt.set_vgrp(vgrp);

    // Verify kStepSerialMaxWork=48 and worker-capping chunk sizes on 16-thread pool.
    if (sp_mt.step_chunk_for_work(1) != 1 || sp_mt.step_chunk_for_work(24) != 24 ||
        sp_mt.step_chunk_for_work(48) != 48 || sp_mt.step_chunk_for_work(49) != 13 ||
        sp_mt.step_chunk_for_work(128) != 16) {
        std::fprintf(
            stderr,
            "FAIL[TEST 41]: unexpected step_chunk_for_work=(%d,%d,%d,%d,%d)\n",
            sp_mt.step_chunk_for_work(1),
            sp_mt.step_chunk_for_work(24),
            sp_mt.step_chunk_for_work(48),
            sp_mt.step_chunk_for_work(49),
            sp_mt.step_chunk_for_work(128)
        );
        return false;
    }

    // Fail-closed checks before configure_step_defaults and invalid default inputs.
    const float custom_pf[4] = {0.9F, 0.5F, -0.1F, -1.3F};
    const float nan_pf[4] = {std::numeric_limits<float>::quiet_NaN(), 0.5F, -0.1F, -1.3F};
    const float inf_pf[4] = {0.9F, std::numeric_limits<float>::infinity(), -0.1F, -1.3F};
    const std::vector<int> valid_buckets = {16, 32, 48, 64, 128};
    const i32 dummy_act[1] = {0};
    if (!expect_throws<std::logic_error>(
            [&] {
                (void)sp_mt.step_wave_and_pack_pub_fast(0, dummy_act, 1);
            },
            "TEST 41 unconfigured step_wave_and_pack_pub_fast"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({}, custom_pf);
            },
            "TEST 41 empty buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({0, 64}, custom_pf);
            },
            "TEST 41 zero bucket"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({64, 32}, custom_pf);
            },
            "TEST 41 unsorted buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({64, 64}, custom_pf);
            },
            "TEST 41 duplicate buckets"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults(valid_buckets, nan_pf);
            },
            "TEST 41 NaN payoff"
        ) ||
        !expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults(valid_buckets, inf_pf);
            },
            "TEST 41 Inf payoff"
        )) {
        return false;
    }
    if (!sp_mt.cached_step_buckets().empty()) {
        std::fprintf(stderr, "FAIL[TEST 41]: invalid configure_step_defaults mutated cache\n");
        return false;
    }
    sp_mt.configure_step_defaults(valid_buckets, custom_pf);
    if (sp_mt.cached_step_buckets() != valid_buckets ||
        std::memcmp(sp_mt.cached_step_payoff(), custom_pf, 4U * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: cached step defaults mismatch\n");
        return false;
    }
    // Strong exception safety: subsequent invalid call preserves prior valid defaults.
    if (!expect_throws<std::invalid_argument>(
            [&] {
                sp_mt.configure_step_defaults({128, 64}, nan_pf);
            },
            "TEST 41 strong exception safety"
        ) ||
        sp_mt.cached_step_buckets() != valid_buckets ||
        std::memcmp(sp_mt.cached_step_payoff(), custom_pf, 4U * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: failed configure_step_defaults corrupted cache\n");
        return false;
    }

    // Gather a real East-1 opening root state and a discard action so all nw lanes start active.
    MahCuTpuPool seed_pool(tables_dir, 16, 1, 2, 0x141C0001ULL, 0, 16);
    seed_pool.reset_cohort(0, true);
    State root = seed_pool.state(0, 0);
    int root_act = -1;
    for (int a = 0; a < 34; ++a) {
        if (root.legal_action_mask[a] != 0U) {
            root_act = a;
            break;
        }
    }
    if (root_act < 0) {
        std::fprintf(stderr, "FAIL[TEST 41]: no legal discard on opening root\n");
        return false;
    }

    const auto sw = sample_conserved_worlds_b1_b2(
        sp_ref.tables(),
        root,
        nullptr,
        nullptr,
        kCap,
        0x141C1000ULL,
        1.35F,
        0,
        sp_ref.rules()
    );
    std::vector<u8> wvalid(static_cast<std::size_t>(kCap), 1U);

    auto compare_slot_state = [&](const SearchSlotBank& a,
                                  const SearchSlotBank& b,
                                  int nw,
                                  int ply,
                                  const char* tag) -> bool {
        if (a.n_active != b.n_active || a.active_pub_bucket != b.active_pub_bucket ||
            a.n_compacted != b.n_compacted || a.compact_mode != b.compact_mode) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 %s nw=%d ply=%d]: meta mismatch (%d,%d,%d,%d) vs (%d,%d,%d,%d)\n",
                tag,
                nw,
                ply,
                a.n_active,
                a.active_pub_bucket,
                a.n_compacted,
                a.compact_mode ? 1 : 0,
                b.n_active,
                b.active_pub_bucket,
                b.n_compacted,
                b.compact_mode ? 1 : 0
            );
            return false;
        }
        if (std::memcmp(a.leaf_util.ptr, b.leaf_util.ptr, static_cast<std::size_t>(kCap) * 4U) !=
                0 ||
            std::memcmp(a.leaf_util4.ptr, b.leaf_util4.ptr, static_cast<std::size_t>(kCap) * 16U) !=
                0 ||
            std::memcmp(a.leaf_rank4.ptr, b.leaf_rank4.ptr, static_cast<std::size_t>(kCap) * 16U) !=
                0 ||
            std::memcmp(a.active.ptr, b.active.ptr, static_cast<std::size_t>(kCap)) != 0 ||
            std::memcmp(a.latched.ptr, b.latched.ptr, static_cast<std::size_t>(kCap)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 %s nw=%d ply=%d]: leaf/active/latched bit mismatch\n",
                tag,
                nw,
                ply
            );
            return false;
        }
        return true;
    };

    const std::array<int, 5> work_sizes = {1, 24, 48, 49, 128};
    int total_plies_checked = 0;
    for (const int nw : work_sizes) {
        int init_b = kCap;
        for (const int b : valid_buckets) {
            if (b >= nw) {
                init_b = b;
                break;
            }
        }
        const i32 pair_root[1] = {0};
        const i32 pair_act[1] = {root_act};
        Stage2WaveRaggedInput rin{};
        rin.root_states = &root;
        rin.G = 1;
        rin.K = nw;
        rin.n_pairs = 1;
        rin.worlds_g_k_4x37 = sw.worlds_4x37.data();
        rin.pair_root_idx = pair_root;
        rin.pair_cand_actions = pair_act;
        rin.world_valid_g_k = wvalid.data();
        rin.wave_seed = 0x141C2000ULL + static_cast<u64>(nw);
        rin.payoff = custom_pf;

        // Slot 0: step_wave_and_pack_pub (1T) vs step_wave_and_pack_pub_fast (16T, compact=true).
        const int n_ref0 = sp_ref.load_stage2_wave_ragged(0, rin, init_b, true);
        const int n_mt0 = sp_mt.load_stage2_wave_ragged(0, rin, init_b, true);
        if (n_ref0 != nw || n_mt0 != nw) {
            std::fprintf(
                stderr,
                "FAIL[TEST 41 nw=%d]: expected all %d lanes active at ply 0 (got ref=%d mt=%d)\n",
                nw,
                nw,
                n_ref0,
                n_mt0
            );
            return false;
        }
        std::vector<i32> acts(static_cast<std::size_t>(kCap), 0);
        int n_act = nw;
        for (int ply = 0; ply < 16 && n_act > 0; ++ply) {
            const auto& bk_ref = sp_ref.slot_bank(0);
            const auto& bk_mt = sp_mt.slot_bank(0);
            const int nc = bk_ref.n_compacted;
            const FlatPartBuffer* fb_cur =
                (bk_ref.cur_pub_buf != nullptr) ? bk_ref.cur_pub_buf : &bk_ref.flat_pub;
            const auto* lc_cur = reinterpret_cast<const i32*>(
                fb_cur->flat_u32.ptr + fb_cur->layout.meta_i32.start +
                static_cast<std::size_t>(fb_cur->layout.b_maj)
            );
            for (int i = 0; i < nc; ++i) {
                const int lc = lc_cur[static_cast<std::size_t>(i)];
                acts[static_cast<std::size_t>(i)] = (lc > 0) ? ((ply + i) % lc) : 0;
            }
            const StepAndPackResult r_ref = sp_ref.step_wave_and_pack_pub(
                0,
                acts.data(),
                nc,
                true,
                valid_buckets.data(),
                static_cast<int>(valid_buckets.size()),
                custom_pf,
                true
            );
            const StepAndPackResult r_mt =
                sp_mt.step_wave_and_pack_pub_fast(0, acts.data(), nc, true, true, true);
            if (r_ref.n_active != r_mt.n_active || r_ref.bucket != r_mt.bucket ||
                r_ref.is_indexed != r_mt.is_indexed) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 41 fast nw=%d ply=%d]: result mismatch (%d,%d,%d) vs (%d,%d,%d)\n",
                    nw,
                    ply,
                    r_ref.n_active,
                    r_ref.bucket,
                    r_ref.is_indexed ? 1 : 0,
                    r_mt.n_active,
                    r_mt.bucket,
                    r_mt.is_indexed ? 1 : 0
                );
                return false;
            }
            if (r_ref.n_active > 0) {
                if (r_ref.flat_buf == nullptr || r_mt.flat_buf == nullptr ||
                    r_ref.flat_buf->layout.total_words != r_mt.flat_buf->layout.total_words ||
                    std::memcmp(
                        r_ref.flat_buf->flat_u32.ptr,
                        r_mt.flat_buf->flat_u32.ptr,
                        r_ref.flat_buf->layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 41 fast nw=%d ply=%d]: flat_u32 bit mismatch\n",
                        nw,
                        ply
                    );
                    return false;
                }
            }
            if (!compare_slot_state(bk_ref, bk_mt, nw, ply, "fast_compact")) {
                return false;
            }
            n_act = r_ref.n_active;
            ++total_plies_checked;
        }

        // Slot 1: step_wave_and_pack_pub_fast(compact_mode=false) + step_wave parity (1T vs 16T).
        (void)sp_ref.load_stage2_wave_ragged(1, rin, init_b, true);
        (void)sp_mt.load_stage2_wave_ragged(1, rin, init_b, true);
        for (int i = 0; i < nw; ++i) {
            const int lc = sp_ref.slot_bank(1).legal_counts.ptr[i];
            acts[static_cast<std::size_t>(i)] = (lc > 0) ? (i % lc) : 0;
        }
        const StepAndPackResult r_nc_ref =
            sp_ref.step_wave_and_pack_pub(1, acts.data(), nw, true, &init_b, 1, custom_pf, true);
        const StepAndPackResult r_nc_mt =
            sp_mt.step_wave_and_pack_pub_fast(1, acts.data(), nw, false, true, true);
        if (r_nc_ref.n_active != r_nc_mt.n_active || r_nc_ref.bucket != r_nc_mt.bucket ||
            sp_mt.slot_bank(1).compact_mode ||
            (r_nc_ref.n_active > 0 &&
             (r_nc_ref.flat_buf == nullptr || r_nc_mt.flat_buf == nullptr ||
              std::memcmp(
                  r_nc_ref.flat_buf->flat_u32.ptr,
                  r_nc_mt.flat_buf->flat_u32.ptr,
                  r_nc_ref.flat_buf->layout.total_words * sizeof(u32)
              ) != 0)) ||
            !compare_slot_state(sp_ref.slot_bank(1), sp_mt.slot_bank(1), nw, 0, "fast_nocompact")) {
            std::fprintf(stderr, "FAIL[TEST 41 nw=%d]: compact_mode=false parity failed\n", nw);
            return false;
        }

        (void)sp_ref.load_stage2_wave_ragged(1, rin, init_b, true);
        (void)sp_mt.load_stage2_wave_ragged(1, rin, init_b, true);
        const int w_ref = sp_ref.step_wave(1, acts.data(), true, custom_pf, false, true);
        const int w_mt = sp_mt.step_wave(1, acts.data(), true, custom_pf, false, true);
        if (w_ref != w_mt ||
            std::memcmp(
                sp_ref.slot_bank(1).flat_pub.flat_u32.ptr,
                sp_mt.slot_bank(1).flat_pub.flat_u32.ptr,
                sp_ref.slot_bank(1).flat_pub.layout.total_words * sizeof(u32)
            ) != 0 ||
            !compare_slot_state(sp_ref.slot_bank(1), sp_mt.slot_bank(1), nw, 0, "step_wave")) {
            std::fprintf(stderr, "FAIL[TEST 41 nw=%d]: step_wave 1T vs 16T parity failed\n", nw);
            return false;
        }
    }

    std::printf(
        "[TEST 41] Wave-141C configure_step_defaults + kStepSerialMaxWork=48 + scaled threads "
        "bit-exact parity OK (n_work in {1,24,48,49,128}, plies=%d)\n",
        total_plies_checked
    );
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
