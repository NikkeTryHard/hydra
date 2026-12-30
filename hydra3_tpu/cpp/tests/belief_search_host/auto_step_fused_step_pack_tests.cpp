#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_auto_step_forced_and_fused_step_pack_parity(const std::string& tables_dir) {
    // Advance real games preferring fused Riichi so rollouts hit abundant forced 1-legal turns.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261717ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 22; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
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

    constexpr int G = 4;
    constexpr int K = 16;
    std::vector<int> chosen_g;
    const auto& bf = pool.buffers(0);
    // Prefer active mid-kyoku games with at least one seat already in Riichi and lc >= 2.
    for (int pass = 0; pass < 2 && static_cast<int>(chosen_g.size()) < G; ++pass) {
        for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
            if (std::find(chosen_g.begin(), chosen_g.end(), g) != chosen_g.end()) {
                continue;
            }
            const State& st = pool.state(0, g);
            if (st.terminated != 0 || bf.legal_counts.ptr[g] < 2) {
                continue;
            }
            const bool any_riichi = st.players.riichi[0] || st.players.riichi[1] ||
                st.players.riichi[2] || st.players.riichi[3];
            if (pass == 0 && !any_riichi) {
                continue;
            }
            chosen_g.push_back(g);
        }
    }
    if (static_cast<int>(chosen_g.size()) < G) {
        for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
            if (std::find(chosen_g.begin(), chosen_g.end(), g) == chosen_g.end()) {
                chosen_g.push_back(g);
            }
        }
    }
    std::vector<State> roots(G);
    std::vector<u8> worlds(static_cast<std::size_t>(G * K) * 148U, 0U);
    std::vector<u8> wvalid(static_cast<std::size_t>(G * K), 1U);
    std::vector<i32> pair_root_idx;
    std::vector<i32> pair_cand_actions;
    {
        BeliefSearchPool sp_tmp(tables_dir, 256, 4);
        for (int g = 0; g < G; ++g) {
            const int pg = chosen_g[static_cast<std::size_t>(g)];
            roots[static_cast<std::size_t>(g)] = pool.state(0, pg);
            const auto sw = sample_conserved_worlds_b1_b2(
                sp_tmp.tables(),
                roots[static_cast<std::size_t>(g)],
                nullptr,
                nullptr,
                K,
                17000ULL + static_cast<u64>(g),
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
            const int lc = bf.legal_counts.ptr[pg];
            for (int a = 0; a < 2; ++a) {
                pair_root_idx.push_back(g);
                pair_cand_actions.push_back(
                    (lc > 0) ? bf.cand_action_id_bk.ptr[pg * 32 + (a % lc)] : 0
                );
            }
        }
    }
    const int n_pairs = static_cast<int>(pair_root_idx.size());
    const int N = n_pairs * K;  // <= 128

    Stage2WaveRaggedInput in_rag{};
    in_rag.root_states = roots.data();
    in_rag.G = G;
    in_rag.K = K;
    in_rag.n_pairs = n_pairs;
    in_rag.worlds_g_k_4x37 = worlds.data();
    in_rag.pair_root_idx = pair_root_idx.data();
    in_rag.pair_cand_actions = pair_cand_actions.data();
    in_rag.world_valid_g_k = wvalid.data();
    in_rag.wave_seed = 0xF0ACED17ULL;

    // Pure state-dependent deterministic policy (invariant to outer wave index; lc==1 always -> 0).
    auto fill_policy_acts = [](const SearchSlotBank& bk, int total, std::vector<i32>& out) {
        out.assign(static_cast<std::size_t>(total), 0);
        for (int l = 0; l < total; ++l) {
            if (bk.active.ptr[l] == 0U) {
                continue;
            }
            const int lc = bk.legal_counts.ptr[l];
            if (lc <= 1) {
                out[static_cast<std::size_t>(l)] = 0;
                continue;
            }
            const i32* aids = bk.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U;
            int pick = -1;
            for (int i = 0; i < lc && i < 32; ++i) {
                if (aids[i] == kActionTsumo || aids[i] == kActionRon) {
                    pick = i;
                    break;
                }
            }
            if (pick < 0) {
                for (int i = 0; i < lc && i < 32; ++i) {
                    if (is_fused_riichi_action(aids[i])) {
                        pick = i;
                        break;
                    }
                }
            }
            if (pick < 0) {
                const State& st = bk.states[static_cast<std::size_t>(l)];
                pick = static_cast<int>(
                    (static_cast<u32>(st.step_count) * 13U +
                     static_cast<u32>(st.current_player) * 7U + static_cast<u32>(l)) %
                    static_cast<u32>(lc)
                );
            }
            out[static_cast<std::size_t>(l)] = pick;
        }
    };

    // Part A: Full-kyoku auto_step_forced=true vs false bit-exact parity.
    BeliefSearchPool sp_base(tables_dir, 256, 4);
    BeliefSearchPool sp_fast(tables_dir, 256, 4);
    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp_base.set_vgrp(vgrp);
    sp_fast.set_vgrp(vgrp);

    int act_base = sp_base.load_stage2_wave_ragged(0, in_rag, 128, false);
    int act_fast = sp_fast.load_stage2_wave_ragged(0, in_rag, 128, true);
    int base_waves = 0;
    int fast_waves = 0;
    int base_lane_evals = 0;
    int fast_lane_evals = 0;
    std::vector<i32> acts;
    while (act_base > 0 && base_waves < 512) {
        base_lane_evals += act_base;
        fill_policy_acts(sp_base.slot_bank(0), N, acts);
        act_base = sp_base.step_wave(0, acts.data(), true, kDefaultPayoffPl120, false, false);
        ++base_waves;
    }
    while (act_fast > 0 && fast_waves < 512) {
        fast_lane_evals += act_fast;
        fill_policy_acts(sp_fast.slot_bank(0), N, acts);
        act_fast = sp_fast.step_wave(0, acts.data(), true, kDefaultPayoffPl120, false, true);
        ++fast_waves;
    }
    if (act_base != 0 || act_fast != 0) {
        std::fprintf(
            stderr,
            "FAIL[17]: rollouts did not finish act_base=%d act_fast=%d\n",
            act_base,
            act_fast
        );
        return false;
    }
    if (fast_waves > base_waves || fast_lane_evals >= base_lane_evals) {
        std::fprintf(
            stderr,
            "FAIL[17]: expected fast_waves <= base_waves and strictly fewer lane evals with "
            "auto_step_forced (fast=%d/%d vs base=%d/%d)\n",
            fast_waves,
            fast_lane_evals,
            base_waves,
            base_lane_evals
        );
        return false;
    }
    const auto& bkb = sp_base.slot_bank(0);
    const auto& bkf = sp_fast.slot_bank(0);
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        if (bkf.latched.ptr[lu] != bkb.latched.ptr[lu] ||
            bkf.latched_term.ptr[lu] != bkb.latched_term.ptr[lu] ||
            std::memcmp(&bkf.leaf_util.ptr[lu], &bkb.leaf_util.ptr[lu], sizeof(float)) != 0 ||
            std::memcmp(
                bkf.leaf_rank4.ptr + lu * 4U,
                bkb.leaf_rank4.ptr + lu * 4U,
                4U * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bkf.states[lu].round.score,
                bkb.states[lu].round.score,
                sizeof(bkb.states[lu].round.score)
            ) != 0 ||
            bkf.states[lu].step_count != bkb.states[lu].step_count) {
            std::fprintf(
                stderr,
                "FAIL[17]: bit-exact parity mismatch at lane=%d util=(%.8f vs %.8f) "
                "latched=(%u vs %u) step_cnt=(%d vs %d)\n",
                l,
                bkf.leaf_util.ptr[lu],
                bkb.leaf_util.ptr[lu],
                static_cast<unsigned>(bkf.latched.ptr[lu]),
                static_cast<unsigned>(bkb.latched.ptr[lu]),
                bkf.states[lu].step_count,
                bkb.states[lu].step_count
            );
            return false;
        }
    }

    // Verify fixed-ply (pair_max_ply > 0) is 100% unaffected by auto_step_forced=true.
    std::vector<i32> fixed_mp(static_cast<std::size_t>(n_pairs), 4);
    Stage2WaveRaggedInput in_fixed = in_rag;
    in_fixed.pair_max_ply = fixed_mp.data();
    const int fa_b = sp_base.load_stage2_wave_ragged(1, in_fixed, 128, false);
    const int fa_f = sp_fast.load_stage2_wave_ragged(1, in_fixed, 128, true);
    if (fa_b != fa_f) {
        std::fprintf(stderr, "FAIL[17]: fixed-ply load active mismatch %d vs %d\n", fa_f, fa_b);
        return false;
    }
    for (int st = 0; st < 4; ++st) {
        fill_policy_acts(sp_base.slot_bank(1), N, acts);
        const int ab = sp_base.step_wave(1, acts.data(), true, kDefaultPayoffPl120, false, false);
        const int af = sp_fast.step_wave(1, acts.data(), true, kDefaultPayoffPl120, false, true);
        if (ab != af) {
            std::fprintf(
                stderr,
                "FAIL[17]: fixed-ply step %d active mismatch %d vs %d\n",
                st,
                af,
                ab
            );
            return false;
        }
    }
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        if (sp_fast.slot_bank(1).states[lu].step_count !=
            sp_base.slot_bank(1).states[lu].step_count) {
            std::fprintf(stderr, "FAIL[17]: fixed-ply step_count drifted at lane=%d\n", l);
            return false;
        }
    }

    // Part B: Fused step_wave_and_pack_pub exact parity against separate step_wave + pack_pub_*.
    BeliefSearchPool sp_cmp(tables_dir, 256, 4);
    sp_cmp.set_vgrp(vgrp);
    int n_sep = sp_cmp.load_stage2_wave_ragged(0, in_rag, 128, true);
    int n_fus = sp_cmp.load_stage2_wave_ragged(1, in_rag, 128, true);
    if (n_sep != n_fus || n_sep <= 0) {
        std::fprintf(stderr, "FAIL[17]: Part B load mismatch %d vs %d\n", n_sep, n_fus);
        return false;
    }

    // Error checks on step_wave_and_pack_pub must throw without mutating slot state.
    const int buckets[4] = {16, 32, 64, 128};
    const int bad_buckets[1] = {0};
    std::vector<i32> short_acts(static_cast<std::size_t>(std::max(0, N - 1)), 0);
    bool threw_short = false;
    bool threw_empty_b = false;
    bool threw_bad_b = false;
    try {
        (void)sp_cmp.step_wave_and_pack_pub(
            1,
            short_acts.data(),
            static_cast<int>(short_acts.size()),
            true,
            buckets,
            4
        );
    } catch (const std::invalid_argument&) {
        threw_short = true;
    }
    try {
        fill_policy_acts(sp_cmp.slot_bank(1), N, acts);
        (void)sp_cmp.step_wave_and_pack_pub(1, acts.data(), N, true, nullptr, 0);
    } catch (const std::invalid_argument&) {
        threw_empty_b = true;
    }
    try {
        (void)sp_cmp.step_wave_and_pack_pub(1, acts.data(), N, true, bad_buckets, 1);
    } catch (const std::invalid_argument&) {
        threw_bad_b = true;
    }
    if (!threw_short || !threw_empty_b || !threw_bad_b || sp_cmp.slot_bank(1).n_active != n_fus) {
        std::fprintf(stderr, "FAIL[17]: step_wave_and_pack_pub error validation failed\n");
        return false;
    }

    bool saw_zero_copy_same_bucket = false;
    bool saw_bucket_drop_swap = false;
    bool saw_compact_fast_path = false;
    int cmp_waves = 0;
    int prev_b = sp_cmp.slot_bank(1).active_pub_bucket;
    const FlatPartBuffer* prev_fb = sp_cmp.slot_bank(1).cur_pub_buf;
    std::vector<i32> acts0, acts1, sep_ids;

    auto fill_compact_policy_acts = [](const SearchSlotBank& bk, std::vector<i32>& out) {
        const int b_cur = bk.active_pub_bucket;
        const int n_comp = bk.n_compacted;
        // Mimic search_v8_tpu.py: TPU returns arr[0..b_cur) and Python slices arr[:n_lanes].
        const int out_len = std::min(bk.n_lanes, b_cur);
        out.assign(static_cast<std::size_t>(std::max(out_len, n_comp)), 0);
        const FlatPartBuffer& fb = *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
        const auto* lc_d = reinterpret_cast<const i32*>(
            fb.flat_u32.ptr + fb.layout.meta_i32.start + static_cast<std::size_t>(fb.layout.b_maj)
        );
        for (int i = 0; i < n_comp; ++i) {
            const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[i] : i;
            if (bk.active.ptr[orig] == 0U) {
                continue;
            }
            const int lc = lc_d[static_cast<std::size_t>(i)];
            if (lc <= 1) {
                out[static_cast<std::size_t>(i)] = 0;
                continue;
            }
            const i32* aids = bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
            int pick = -1;
            for (int c = 0; c < lc && c < 32; ++c) {
                if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                    pick = c;
                    break;
                }
            }
            if (pick < 0) {
                for (int c = 0; c < lc && c < 32; ++c) {
                    if (is_fused_riichi_action(aids[c])) {
                        pick = c;
                        break;
                    }
                }
            }
            if (pick < 0) {
                const State& st = bk.states[static_cast<std::size_t>(orig)];
                pick = static_cast<int>(
                    (static_cast<u32>(st.step_count) * 13U +
                     static_cast<u32>(st.current_player) * 7U + static_cast<u32>(orig)) %
                    static_cast<u32>(lc)
                );
            }
            out[static_cast<std::size_t>(i)] = pick;
        }
    };

    while (n_sep > 0 && cmp_waves < 512) {
        fill_policy_acts(sp_cmp.slot_bank(0), N, acts0);
        fill_compact_policy_acts(sp_cmp.slot_bank(1), acts1);
        n_sep = sp_cmp.step_wave(0, acts0.data(), true, kDefaultPayoffPl120, false, true);
        const StepAndPackResult r = sp_cmp.step_wave_and_pack_pub(
            1,
            acts1.data(),
            static_cast<int>(acts1.size()),
            true,
            buckets,
            4,
            kDefaultPayoffPl120,
            true
        );
        if (r.n_active != n_sep) {
            std::fprintf(
                stderr,
                "FAIL[17]: Part B wave=%d n_active mismatch %d vs %d\n",
                cmp_waves,
                r.n_active,
                n_sep
            );
            return false;
        }
        if (n_sep == 0) {
            if (r.bucket != 0 || r.is_indexed || r.flat_buf != nullptr || r.act_ids != nullptr) {
                std::fprintf(stderr, "FAIL[17]: Part B terminal result not empty\n");
                return false;
            }
            break;
        }
        int b_exp = buckets[3];
        for (int bi : buckets) {
            if (bi >= n_sep) {
                b_exp = bi;
                break;
            }
        }
        const auto& bk0 = sp_cmp.slot_bank(0);
        const auto& bk1 = sp_cmp.slot_bank(1);
        if (r.bucket != b_exp || r.is_indexed || r.act_ids != nullptr || r.flat_buf == nullptr ||
            r.flat_buf != bk1.cur_pub_buf) {
            std::fprintf(
                stderr,
                "FAIL[17]: Part B wave=%d compact contract violated b=%d exp=%d idx=%d\n",
                cmp_waves,
                r.bucket,
                b_exp,
                r.is_indexed ? 1 : 0
            );
            return false;
        }
        if (b_exp == prev_b) {
            saw_zero_copy_same_bucket = true;
            if (bk1.compact_mode) {
                saw_compact_fast_path = true;
            }
            if (r.flat_buf != prev_fb) {
                std::fprintf(
                    stderr,
                    "FAIL[17]: Part B wave=%d same-bucket path was not zero-copy\n",
                    cmp_waves
                );
                return false;
            }
            if (!bk1.compact_mode) {
                const FlatPartBuffer& ref_fb = sp_cmp.pack_slot_flat_pub_u32(0, b_exp);
                if (r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                    std::memcmp(
                        r.flat_buf->flat_u32.ptr,
                        ref_fb.flat_u32.ptr,
                        ref_fb.layout.total_words * sizeof(u32)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL[17]: Part B wave=%d pre-compact zero-copy mismatch\n",
                        cmp_waves
                    );
                    return false;
                }
            }
        } else {
            saw_bucket_drop_swap = true;
            sep_ids.clear();
            for (int l = 0; l < bk0.n_lanes; ++l) {
                if (bk0.active.ptr[l] != 0U) {
                    sep_ids.push_back(l);
                }
            }
            const FlatPartBuffer& ref_fb = sp_cmp.pack_slot_flat_pub_indexed_u32(
                0,
                sep_ids.data(),
                static_cast<int>(sep_ids.size()),
                b_exp
            );
            if (!bk1.compact_mode || bk1.n_compacted != n_sep || r.flat_buf == prev_fb ||
                static_cast<int>(sep_ids.size()) != n_sep ||
                std::memcmp(
                    bk1.active_orig_idx.ptr,
                    sep_ids.data(),
                    static_cast<std::size_t>(n_sep) * sizeof(i32)
                ) != 0 ||
                r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                std::memcmp(
                    r.flat_buf->flat_u32.ptr,
                    ref_fb.flat_u32.ptr,
                    ref_fb.layout.total_words * sizeof(u32)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[17]: Part B wave=%d bucket-drop swap mismatch (%d->%d)\n",
                    cmp_waves,
                    prev_b,
                    b_exp
                );
                return false;
            }
        }
        prev_b = b_exp;
        prev_fb = r.flat_buf;
        ++cmp_waves;
    }
    if (!saw_zero_copy_same_bucket || !saw_bucket_drop_swap || !saw_compact_fast_path) {
        std::fprintf(
            stderr,
            "FAIL[17]: Part B coverage gap zc=%d drop=%d compact_fast=%d\n",
            saw_zero_copy_same_bucket ? 1 : 0,
            saw_bucket_drop_swap ? 1 : 0,
            saw_compact_fast_path ? 1 : 0
        );
        return false;
    }
    for (int l = 0; l < N; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& bk0 = sp_cmp.slot_bank(0);
        const auto& bk1 = sp_cmp.slot_bank(1);
        if (bk1.latched.ptr[lu] != bk0.latched.ptr[lu] ||
            bk1.latched_term.ptr[lu] != bk0.latched_term.ptr[lu] ||
            std::memcmp(&bk1.leaf_util.ptr[lu], &bk0.leaf_util.ptr[lu], sizeof(float)) != 0 ||
            std::memcmp(
                bk1.leaf_rank4.ptr + lu * 4U,
                bk0.leaf_rank4.ptr + lu * 4U,
                4U * sizeof(float)
            ) != 0 ||
            std::memcmp(
                bk1.states[lu].round.score,
                bk0.states[lu].round.score,
                sizeof(bk0.states[lu].round.score)
            ) != 0 ||
            bk1.states[lu].step_count != bk0.states[lu].step_count) {
            std::fprintf(stderr, "FAIL[17]: Part B final bit-exact mismatch at lane=%d\n", l);
            return false;
        }
    }

    std::printf(
        "[TEST 17] auto_step_forced bit-exact full-kyoku parity (waves %d->%d, lane_evals "
        "%d->%d) + fixed-ply guard + compact-swap step_wave_and_pack_pub parity (%d waves) OK\n",
        base_waves,
        fast_waves,
        base_lane_evals,
        fast_lane_evals,
        cmp_waves
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
