#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_compact_swap_multi_bucket_drop_v72_v73_parity(const std::string& tables_dir) {
    // Advance real games preferring fused Riichi so rollouts traverse 128 -> 64 -> 32 -> 16 -> 0.
    MahCuTpuPool pool(tables_dir, 16, 1, 4, 20261818ULL, 0, 16, true);
    pool.reset_cohort(0, false, true);
    std::vector<i32> step_acts(16, 0);
    for (int s = 0; s < 16; ++s) {
        const auto& bf = pool.buffers(0);
        for (int g = 0; g < 16; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            const i32* aids = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
            i32 pick = (lc > 0) ? aids[(s * 3 + g) % lc] : 0;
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
    constexpr int N = G * 2 * K;  // 128
    std::vector<int> chosen_g;
    const auto& bf = pool.buffers(0);
    for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
        if (pool.state(0, g).terminated == 0 && bf.legal_counts.ptr[g] >= 2) {
            chosen_g.push_back(g);
        }
    }
    for (int g = 0; g < 16 && static_cast<int>(chosen_g.size()) < G; ++g) {
        if (std::find(chosen_g.begin(), chosen_g.end(), g) == chosen_g.end()) {
            chosen_g.push_back(g);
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
                18000ULL + static_cast<u64>(g),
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

    auto pick_state_cand = [](const State& st, const i32* aids, int lc, int orig) -> int {
        if (lc <= 1) {
            return 0;
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (is_fused_riichi_action(aids[c])) {
                return c;
            }
        }
        return static_cast<int>(
            (static_cast<u32>(st.step_count) * 17U + static_cast<u32>(st.current_player) * 5U +
             static_cast<u32>(orig)) %
            static_cast<u32>(lc)
        );
    };

    const H3Grp2Mlp vgrp = make_test_vgrp();
    const int buckets[4] = {16, 32, 64, 128};
    int total_drops_all = 0;
    int total_fast_all = 0;

    for (const int wv : {kWireVersionV72, kWireVersionV73}) {
        BeliefSearchPool sp(tables_dir, 256, 4, RuleConfig::tenhou_houou(), wv);
        sp.set_vgrp(vgrp);
        const bool is_v73 = (wv >= kWireVersionV73);
        const auto evu = static_cast<std::size_t>(sp.max_events());

        // Run 2 consecutive waves on the SAME slots (wave 2 exercises dirty_maj reuse on cached
        // bucket buffers after wave 1 left compact_mode == true).
        for (int wave_idx = 0; wave_idx < 2; ++wave_idx) {
            Stage2WaveRaggedInput in{};
            in.root_states = roots.data();
            in.G = G;
            in.K = K;
            in.n_pairs = static_cast<int>(pair_root_idx.size());
            in.worlds_g_k_4x37 = worlds.data();
            in.pair_root_idx = pair_root_idx.data();
            in.pair_cand_actions = pair_cand_actions.data();
            in.world_valid_g_k = wvalid.data();
            in.wave_seed = 0x18C0A100ULL + static_cast<u64>(wave_idx) * 0x9E37U;

            int n_sep = sp.load_stage2_wave_ragged(0, in, 128, true);
            const int n_fus = sp.load_stage2_wave_ragged(1, in, 128, true);
            const auto& bk0 = sp.slot_bank(0);
            const auto& bk1 = sp.slot_bank(1);
            if (n_sep != n_fus || n_sep <= 0 || bk1.compact_mode ||
                bk1.cur_pub_buf != &bk1.flat_pub || bk1.active_pub_bucket != 128 ||
                bk1.n_compacted != N) {
                std::fprintf(
                    stderr,
                    "FAIL[18]: wv=%d wave=%d load reset invariant violated\n",
                    wv,
                    wave_idx
                );
                return false;
            }

            int prev_b = 128;
            const FlatPartBuffer* prev_fb = bk1.cur_pub_buf;
            int drops = 0;
            int compact_fast = 0;
            int ply = 0;
            std::vector<i32> acts0(N, 0), acts1, sep_ids;
            while (n_sep > 0 && ply < 512) {
                // Legacy slot 0 actions (orig-indexed).
                for (int l = 0; l < N; ++l) {
                    if (bk0.active.ptr[l] == 0U) {
                        acts0[static_cast<std::size_t>(l)] = 0;
                        continue;
                    }
                    acts0[static_cast<std::size_t>(l)] = pick_state_cand(
                        bk0.states[static_cast<std::size_t>(l)],
                        bk0.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                        bk0.legal_counts.ptr[l],
                        l
                    );
                }
                // Compact slot 1 actions (compact-slot indexed, length min(N, active_pub_bucket)).
                const int n_comp = bk1.n_compacted;
                acts1.assign(
                    static_cast<std::size_t>(std::max(std::min(N, bk1.active_pub_bucket), n_comp)),
                    0
                );
                const FlatPartBuffer& cur_fb = *bk1.cur_pub_buf;
                const auto* lc1 = reinterpret_cast<const i32*>(
                    cur_fb.flat_u32.ptr + cur_fb.layout.meta_i32.start +
                    static_cast<std::size_t>(cur_fb.layout.b_maj)
                );
                for (int i = 0; i < n_comp; ++i) {
                    const int orig = bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i;
                    if (bk1.active.ptr[orig] == 0U) {
                        continue;
                    }
                    acts1[static_cast<std::size_t>(i)] = pick_state_cand(
                        bk1.states[static_cast<std::size_t>(orig)],
                        bk1.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U,
                        lc1[static_cast<std::size_t>(i)],
                        orig
                    );
                }

                n_sep = sp.step_wave(0, acts0.data(), true, kDefaultPayoffPl120, false, true);
                const StepAndPackResult r = sp.step_wave_and_pack_pub(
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
                        "FAIL[18]: wv=%d wave=%d ply=%d n_act %d vs %d\n",
                        wv,
                        wave_idx,
                        ply,
                        r.n_active,
                        n_sep
                    );
                    return false;
                }
                if (n_sep == 0) {
                    if (r.bucket != 0 || r.is_indexed || r.flat_buf != nullptr ||
                        r.act_ids != nullptr) {
                        std::fprintf(stderr, "FAIL[18]: wv=%d terminal result dirty\n", wv);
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
                if (r.bucket != b_exp || r.is_indexed || r.act_ids != nullptr ||
                    r.flat_buf == nullptr || r.flat_buf != bk1.cur_pub_buf) {
                    std::fprintf(
                        stderr,
                        "FAIL[18]: wv=%d wave=%d ply=%d result metadata mismatch\n",
                        wv,
                        wave_idx,
                        ply
                    );
                    return false;
                }

                if (b_exp < prev_b) {
                    ++drops;
                    sep_ids.clear();
                    for (int l = 0; l < N; ++l) {
                        if (bk0.active.ptr[l] != 0U) {
                            sep_ids.push_back(l);
                        }
                    }
                    const FlatPartBuffer& ref_fb = sp.pack_slot_flat_pub_indexed_u32(
                        0,
                        sep_ids.data(),
                        static_cast<int>(sep_ids.size()),
                        b_exp
                    );
                    if (r.flat_buf == prev_fb || !bk1.compact_mode || bk1.n_compacted != n_sep ||
                        r.flat_buf->dirty_maj != n_sep ||
                        r.flat_buf->layout.total_words != ref_fb.layout.total_words ||
                        std::memcmp(
                            r.flat_buf->flat_u32.ptr,
                            ref_fb.flat_u32.ptr,
                            ref_fb.layout.total_words * sizeof(u32)
                        ) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL[18]: wv=%d wave=%d ply=%d drop %d->%d flat_u32 mismatch\n",
                            wv,
                            wave_idx,
                            ply,
                            prev_b,
                            b_exp
                        );
                        return false;
                    }
                } else {
                    if (r.flat_buf != prev_fb) {
                        std::fprintf(
                            stderr,
                            "FAIL[18]: wv=%d wave=%d ply=%d same-bucket copied unexpectedly\n",
                            wv,
                            wave_idx,
                            ply
                        );
                        return false;
                    }
                    if (bk1.compact_mode) {
                        ++compact_fast;
                    }
                    // Verify every compact slot [0..bk1.n_compacted) and padded tail [n_comp..b_exp)
                    // matches slot 0 bit-for-bit (including v7.3 tok_ext/cand_feat and cleared lc=1).
                    const auto& DL = r.flat_buf->layout;
                    const u32* base = r.flat_buf->flat_u32.ptr;
                    const auto bu = static_cast<std::size_t>(b_exp);
                    const auto* tok_p = reinterpret_cast<const u16*>(base + DL.maj_tok_u16.start);
                    const auto* ext_p = is_v73
                        ? reinterpret_cast<const u16*>(base + DL.maj_tok_ext_u16.start)
                        : nullptr;
                    const auto* cf_p = is_v73
                        ? reinterpret_cast<const u16*>(base + DL.maj_cand_feat_u16.start)
                        : nullptr;
                    const u32* ev_p = base + DL.maj_ev_u32.start;
                    const auto* db_p = reinterpret_cast<const i8*>(base + DL.maj_desc_bk_i8.start);
                    const auto* el_p = reinterpret_cast<const i32*>(base + DL.meta_i32.start);
                    const auto* lc_p = reinterpret_cast<const i32*>(base + DL.meta_i32.start + bu);
                    for (int i = 0; i < b_exp; ++i) {
                        const auto iu = static_cast<std::size_t>(i);
                        const int orig = (i < bk1.n_compacted)
                            ? (bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i)
                            : -1;
                        if (orig >= 0 && bk1.active.ptr[orig] != 0U) {
                            const auto ou = static_cast<std::size_t>(orig);
                            const bool ok_base = std::memcmp(
                                                     tok_p + iu * 39U * 128U,
                                                     bk0.tok_pub_u16.ptr + ou * 39U * 128U,
                                                     39U * 128U * sizeof(u16)
                                                 ) == 0 &&
                                std::memcmp(
                                    ev_p + iu * evu,
                                    bk0.events_u32.ptr + ou * evu,
                                    evu * sizeof(u32)
                                ) == 0 &&
                                std::memcmp(
                                    db_p + iu * 32U * 16U,
                                    bk0.desc_bk.ptr + ou * 32U * 16U,
                                    32U * 16U
                                ) == 0 &&
                                el_p[iu] == bk0.event_lens.ptr[ou] &&
                                lc_p[iu] == bk0.legal_counts.ptr[ou];
                            const bool ok_v73 = !is_v73 ||
                                (std::memcmp(
                                     ext_p + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                     bk0.tok_ext_u16.ptr +
                                         ou * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                     static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                                 ) == 0 &&
                                 std::memcmp(
                                     cf_p + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                     bk0.cand_feat_u16.ptr +
                                         ou * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                     static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                                 ) == 0);
                            if (!ok_base || !ok_v73) {
                                std::fprintf(
                                    stderr,
                                    "FAIL[18]: wv=%d wave=%d ply=%d active slot i=%d orig=%d "
                                    "mismatch\n",
                                    wv,
                                    wave_idx,
                                    ply,
                                    i,
                                    orig
                                );
                                return false;
                            }
                        } else {
                            if (el_p[iu] != 0 || lc_p[iu] != 1) {
                                std::fprintf(
                                    stderr,
                                    "FAIL[18]: wv=%d wave=%d ply=%d inactive/pad slot i=%d "
                                    "el=%d lc=%d\n",
                                    wv,
                                    wave_idx,
                                    ply,
                                    i,
                                    el_p[iu],
                                    lc_p[iu]
                                );
                                return false;
                            }
                        }
                    }
                }
                prev_b = b_exp;
                prev_fb = r.flat_buf;
                ++ply;
            }

            if (n_sep != 0 || drops < 3 || compact_fast < 2) {
                std::fprintf(
                    stderr,
                    "FAIL[18]: wv=%d wave=%d insufficient bucket drops/fast plies (n_sep=%d "
                    "drops=%d compact_fast=%d)\n",
                    wv,
                    wave_idx,
                    n_sep,
                    drops,
                    compact_fast
                );
                return false;
            }
            for (int l = 0; l < N; ++l) {
                const auto lu = static_cast<std::size_t>(l);
                if (bk1.latched.ptr[lu] != bk0.latched.ptr[lu] ||
                    bk1.latched_term.ptr[lu] != bk0.latched_term.ptr[lu] ||
                    std::memcmp(&bk1.leaf_util.ptr[lu], &bk0.leaf_util.ptr[lu], sizeof(float)) !=
                        0 ||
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
                    std::fprintf(
                        stderr,
                        "FAIL[18]: wv=%d wave=%d final bit-exact mismatch at lane=%d\n",
                        wv,
                        wave_idx,
                        l
                    );
                    return false;
                }
            }
            total_drops_all += drops;
            total_fast_all += compact_fast;
        }
    }

    std::printf(
        "[TEST 18] compact-swap multi-bucket-drop 128->64->32->16->0 parity (v7.2 + v7.3, 2 "
        "consecutive waves/wire, total_drops=%d, compact_fast_plies=%d) OK\n",
        total_drops_all,
        total_fast_all
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
