#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool check_world_physics_sampled_worlds(
    const std::string& tables_dir,
    BeliefSearchPool& sp,
    const RuleConfig& rules
) {
    // Real sampled worlds from sample_conserved_worlds_b1_b2_batch (G=12 >= 8 parallel path, K=16).
    MahCuTpuPool pool(tables_dir, 32, 1, 4, 20261220ULL, 0, 16, true);

    pool.reset_cohort(0, false, true);

    std::vector<i32> step_acts(32, 0);

    for (int s = 0; s < 24; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 32; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(s + g) % lc] : 0;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (is_fused_riichi_action(aids[i])) {
                    pick = aids[i];
                    break;
                }
            }
            step_acts[static_cast<std::size_t>(g)] = pick;
        }
        pool.step_and_encode(0, step_acts.data(), false, true, true);
    }

    constexpr int G_real = 12;

    constexpr int K_real = 16;

    std::vector<State> roots(G_real);

    for (int g = 0; g < G_real; ++g) {
        roots[static_cast<std::size_t>(g)] = pool.state(0, g);
    }

    SampleWorldsBatchOpts opts{};

    opts.seed = 0x51A7BEEFULL;

    opts.defensive_count = 2;

    const SampleWorldsBatchResult sw = sample_conserved_worlds_b1_b2_batch(
        sp,
        roots.data(),
        G_real,
        nullptr,
        nullptr,
        K_real,
        opts
    );

    const WorldPhysicsBatchResult real_res = compute_world_physics_batch(
        sp,
        roots.data(),
        G_real,
        sw.worlds_4x37.ptr,
        K_real,
        sw.world_valid.ptr,
        rules
    );

    int checked_valid = 0;

    int checked_tenpai = 0;

    for (int g = 0; g < G_real; ++g) {
        const State& root = roots[static_cast<std::size_t>(g)];
        const int hero = root.current_player & 3;
        for (int k = 0; k < K_real; ++k) {
            const std::size_t idx = static_cast<std::size_t>(g) * static_cast<std::size_t>(K_real) +
                static_cast<std::size_t>(k);
            const u32* base_w = real_res.phys_u32.ptr + idx * 12U;
            if (sw.world_valid.ptr[idx] == 0U) {
                for (int i = 0; i < 12; ++i) {
                    if (base_w[i] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real invalid world (%d,%d) non-zero word[%d]\n",
                            g,
                            k,
                            i
                        );
                        return false;
                    }
                }
                continue;
            }
            ++checked_valid;
            const u8* w4 = sw.worlds_4x37.ptr + idx * 148U;
            for (int o = 0; o < 3; ++o) {
                const int op = (hero + 1 + o) & 3;
                const UnpackedWorldPhys p =
                    unpack_world_phys(base_w + static_cast<std::size_t>(o) * 4U);
                if (p.legal_ron_34 == 0ULL) {
                    if (p.w3 != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) no-ron w3=0x%08x != 0\n",
                            g,
                            k,
                            o,
                            p.w3
                        );
                        return false;
                    }
                } else {
                    const u32 exp_nlr =
                        std::min<u32>(static_cast<u32>(std::popcount(p.legal_ron_34)), 15U);
                    const u32 max_t = unpack_world_phys_w3_max_tier(p.w3);
                    const u32 mean_t = unpack_world_phys_w3_mean_tier(p.w3);
                    const u32 max_bp10 = unpack_world_phys_w3_max_bp10(p.w3);
                    const u32 mean_bp10 = unpack_world_phys_w3_mean_bp10(p.w3);
                    if ((p.w3 >> 29U) != 0U || max_t < 1U || mean_t < 1U || mean_t > max_t ||
                        mean_bp10 > max_bp10 || unpack_world_phys_w3_n_lr_waits(p.w3) != exp_nlr) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) invalid w3=0x%08x lr=%llx\n",
                            g,
                            k,
                            o,
                            p.w3,
                            static_cast<unsigned long long>(p.legal_ron_34)
                        );
                        return false;
                    }
                }
                const u8* src = w4 + static_cast<std::size_t>(o) * 37U;
                i8 h37[kTileTypesWithRed];
                i8 h34[kTileTypes] = {};
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    h37[t] = static_cast<i8>(src[t]);
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    const int rf = belief_detail::red_slot(f);
                    h34[f] = static_cast<i8>(
                        static_cast<int>(src[f]) + ((rf >= 0) ? static_cast<int>(src[rf]) : 0)
                    );
                }
                bool cw_ref[kTileTypes] = {};
                hand_can_win_all(sp.tables(), h37, cw_ref);
                u64 exp_cw = 0ULL;
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cw_ref[f]) {
                        exp_cw |= 1ULL << static_cast<u32>(f);
                    }
                }
                const int exp_sh = std::clamp(
                    vr2_detail::shanten_counts34_fast(
                        sp.tables(),
                        h34,
                        static_cast<int>(root.players.meld_counts[op])
                    ),
                    0,
                    8
                );
                const bool exp_ten = (exp_cw != 0ULL);
                const bool exp_rii = root.players.riichi[op] || root.players.riichi_declared[op];
                if (p.can_win_34 != exp_cw || p.shanten != exp_sh || p.is_tenpai != exp_ten ||
                    p.is_riichi != exp_rii || ((p.legal_ron_34 & ~p.can_win_34) != 0ULL)) {
                    std::fprintf(
                        stderr,
                        "FAIL[14]: real (%d,%d,o=%d) invariant mismatch cw=(%llx vs %llx) "
                        "sh=(%d vs %d) ten=(%d vs %d) rii=(%d vs %d)\n",
                        g,
                        k,
                        o,
                        static_cast<unsigned long long>(p.can_win_34),
                        static_cast<unsigned long long>(exp_cw),
                        p.shanten,
                        exp_sh,
                        p.is_tenpai ? 1 : 0,
                        exp_ten ? 1 : 0,
                        p.is_riichi ? 1 : 0,
                        exp_rii ? 1 : 0
                    );
                    return false;
                }
                if (!p.is_tenpai) {
                    if (p.is_furiten || p.has_ron_yaku || p.legal_ron_34 != 0ULL ||
                        p.wait_live != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) non-tenpai dirty flags\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                } else {
                    ++checked_tenpai;
                    if (p.shanten != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) tenpai with shanten=%d\n",
                            g,
                            k,
                            o,
                            p.shanten
                        );
                        return false;
                    }
                    if (p.is_furiten && p.legal_ron_34 != 0ULL) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) furiten with non-zero legal_ron\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                    if (!p.is_furiten && ((p.legal_ron_34 != 0ULL) != p.has_ron_yaku)) {
                        std::fprintf(
                            stderr,
                            "FAIL[14]: real (%d,%d,o=%d) non-furiten has_ron_yaku mismatch\n",
                            g,
                            k,
                            o
                        );
                        return false;
                    }
                    if (p.is_riichi) {
                        const u64 exp_lr = p.is_furiten ? 0ULL : p.can_win_34;
                        if (!p.has_ron_yaku || p.legal_ron_34 != exp_lr) {
                            std::fprintf(
                                stderr,
                                "FAIL[14]: real (%d,%d,o=%d) riichi legal_ron mismatch\n",
                                g,
                                k,
                                o
                            );
                            return false;
                        }
                    }
                }
            }
        }
    }

    if (checked_valid == 0) {
        std::fprintf(stderr, "FAIL[14]: no valid sampled worlds checked\n");
        return false;
    }

    std::printf(
        "[TEST 14] compute_world_physics_batch (synthetic Hatsu/Chun + furiten + kata-agari + "
        "yakuless + Houtei + riichi_declared + OOB clamp + invalid + %d real sampled worlds / "
        "%d tenpai) OK\n",
        checked_valid,
        checked_tenpai
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
