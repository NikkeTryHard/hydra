#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_compact_mode_guards(const std::string& tables_dir, const H3Grp2Mlp& vgrp) {
    // Part A: Fail-closed std::logic_error guards on all 5 uncompacted paths once compact_mode==true.
    {
        MahCuTpuPool pool(tables_dir, 8, 1, 4, 20262101ULL, 0, 16, true);
        pool.reset_cohort(0, false, true);
        std::vector<i32> step_acts(8, 0);
        for (int s = 0; s < 16; ++s) {
            const auto& bf = pool.buffers(0);
            for (int g = 0; g < 8; ++g) {
                const int lc = bf.legal_counts.ptr[g];
                const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                i32 pick = (lc > 0) ? aids[(s * 3 + g) % lc] : 0;
                for (int c = 0; c < lc && c < 32; ++c) {
                    if (is_fused_riichi_action(aids[c])) {
                        pick = aids[c];
                        break;
                    }
                }
                step_acts[static_cast<std::size_t>(g)] = pick;
            }
            pool.step_and_encode(0, step_acts.data(), false, true, true);
        }

        BeliefSearchPool sp(tables_dir, 128, 4);
        sp.set_vgrp(vgrp);
        constexpr int G = 2;
        constexpr int m = 2;
        constexpr int K = 16;
        constexpr int N = G * m * K;  // 64
        std::vector<State> roots(G);
        std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
        std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
        std::vector<i32> cand_acts(static_cast<std::size_t>(G * m), 0);
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < G; ++g) {
            roots[static_cast<std::size_t>(g)] = pool.state(0, g);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                21000ULL + static_cast<u64>(g),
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
        in.wave_seed = 0x21A000ULL;

        int n_act = sp.load_stage2_wave(0, in, N, true);
        const int buckets[3] = {16, 32, 64};
        std::vector<i32> f_acts;
        int guard_waves = 0;
        while (n_act > 0 && !sp.slot_bank(0).compact_mode && guard_waves < 512) {
            const auto& bk = sp.slot_bank(0);
            f_acts.assign(
                static_cast<std::size_t>(std::max(bk.active_pub_bucket, bk.n_compacted)),
                0
            );
            const StepAndPackResult r = sp.step_wave_and_pack_pub(
                0,
                f_acts.data(),
                static_cast<int>(f_acts.size()),
                true,
                buckets,
                3,
                kDefaultPayoffPl120,
                true
            );
            n_act = r.n_active;
            ++guard_waves;
        }
        const auto& bk = sp.slot_bank(0);
        if (!bk.compact_mode || bk.active_pub_bucket >= N) {
            std::fprintf(
                stderr,
                "FAIL[21a]: did not trigger compact_mode bucket drop (compact=%d b=%d)\n",
                bk.compact_mode ? 1 : 0,
                bk.active_pub_bucket
            );
            return false;
        }
        // Zero-copy active bucket pack MUST still succeed in compact_mode.
        const FlatPartBuffer& cur_ok = sp.pack_slot_flat_pub_u32(0, bk.active_pub_bucket);
        if (&cur_ok != bk.cur_pub_buf) {
            std::fprintf(
                stderr,
                "FAIL[21a]: active-bucket zero-copy pack failed in compact_mode\n"
            );
            return false;
        }

        const i32 lane0[1] = {0};
        std::vector<i32> dummy_acts(N, 0);
        auto expect_logic_err = [](auto&& fn, const char* name) -> bool {
            try {
                fn();
            } catch (const std::logic_error&) {
                return true;
            } catch (...) {
                std::fprintf(stderr, "FAIL[21a]: %s threw wrong exception type\n", name);
                return false;
            }
            std::fprintf(stderr, "FAIL[21a]: %s did NOT throw std::logic_error\n", name);
            return false;
        };
        if (!expect_logic_err(
                [&]() {
                    (void)sp.step_wave(0, dummy_acts.data(), true);
                },
                "step_wave"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_pub_u32(0, N);
                },
                "pack_slot_flat_pub_u32(fallback)"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_pub_indexed_u32(0, lane0, 1, bk.active_pub_bucket);
                },
                "pack_slot_flat_pub_indexed_u32"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_boot_u32(0, bk.active_pub_bucket);
                },
                "pack_slot_flat_boot_u32"
            ) ||
            !expect_logic_err(
                [&]() {
                    (void)sp.pack_slot_flat_boot_indexed_u32(0, lane0, 1, bk.active_pub_bucket);
                },
                "pack_slot_flat_boot_indexed_u32"
            )) {
            return false;
        }

        // Reloading the slot clears compact_mode and restores all 5 methods.
        (void)sp.load_stage2_wave(0, in, N, false);
        if (sp.slot_bank(0).compact_mode) {
            std::fprintf(stderr, "FAIL[21a]: reload did not clear compact_mode\n");
            return false;
        }
        (void)sp.pack_slot_flat_pub_u32(0, 32);
        (void)sp.pack_slot_flat_pub_indexed_u32(0, lane0, 1, 32);
        (void)sp.pack_slot_flat_boot_u32(0, 32);
        (void)sp.pack_slot_flat_boot_indexed_u32(0, lane0, 1, 32);
        (void)sp.step_wave(0, dummy_acts.data(), true);
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
