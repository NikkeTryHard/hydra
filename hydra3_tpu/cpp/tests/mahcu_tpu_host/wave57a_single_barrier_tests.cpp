#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_wave57a_single_barrier_league_and_bridge(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        constexpr int B36 = 128;
        constexpr int kBMaj36 = 120;
        constexpr int kBMin36 = 48;
        constexpr int K36 = 16;
        constexpr int kThreads36 = 12;
        const std::size_t bu36 = static_cast<std::size_t>(B36);
        const std::size_t evu36 = static_cast<std::size_t>(kMaxEventsV73);

        MahCuTpuPool p_ref(
            tables_dir,
            B36,
            1,
            kThreads36,
            0x57575757ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );
        MahCuTpuPool p_fus(
            tables_dir,
            B36,
            1,
            kThreads36,
            0x57575757ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );
        p_ref.reset_cohort(0, true);
        p_fus.reset_cohort(0, true);

        // Position all 128 lanes in South-4 so ticks 56..71 hit real kyoku_done & term_done waves
        // (exercising replacement_seat_is_minor, hero_kyoku/fuuro/dama/dealin, and hero_s1..s4).
        std::vector<i32> spec_rnd(bu36, 7);
        std::vector<i32> spec_hb(bu36, 0);
        std::vector<i32> spec_kyo(bu36, 0);
        std::vector<i32> spec_sc(bu36 * 4U, 0);
        std::vector<i32> spec_dlr(bu36, 0);
        std::vector<u64> spec_sd(bu36, 0ULL);
        for (int g = 0; g < B36; ++g) {
            const std::size_t gu = static_cast<std::size_t>(g);
            spec_dlr[gu] = g & 3;
            spec_sd[gu] = 0x57A00000ULL + static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL;
            spec_sc[gu * 4U + 0U] = 2000;
            spec_sc[gu * 4U + 1U] = 33000;
            spec_sc[gu * 4U + 2U] = 33000;
            spec_sc[gu * 4U + 3U] = 32000;
        }
        MahCuTpuPool::KyokuSpecArrays kspecs{};
        kspecs.round_idx = spec_rnd.data();
        kspecs.honba = spec_hb.data();
        kspecs.riichi_sticks = spec_kyo.data();
        kspecs.scores_4 = spec_sc.data();
        kspecs.init_dealer = spec_dlr.data();
        kspecs.seeds = spec_sd.data();
        kspecs.scores_in_pts = true;
        p_ref.reset_cohort_from_kyoku_specs(0, kspecs, true, true);
        p_fus.reset_cohort_from_kyoku_specs(0, kspecs, true, true);

        p_ref.init_raw_k_staging(K36, 4);
        p_fus.init_raw_k_staging(K36, 4);
        const FlatRawKLayout rk_l36 = compute_flat_raw_k_layout(K36, B36, kWireVersionV73);

        std::mt19937_64 rng36(0x5757C0DEULL);
        // Identical 80-tick warmup so the 16 parity ticks land squarely across kyoku/hanchan ends.
        std::vector<i32> warm_acts(bu36, 0);
        for (int w = 0; w < 80; ++w) {
            const CohortBuffers& br = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                warm_acts[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            (void)p_ref.step_and_encode(0, warm_acts.data(), true, true, true, false, false, true);
            (void)p_fus.step_and_encode(0, warm_acts.data(), true, true, true, false, false, true);
        }

        // (a) 16 ticks of TRUE 1-barrier 2-phase league step_encode_and_pack_flat_split parity
        //     with per_seat_mask=true, replacement_seat_is_minor, ch_local_input=true, and stats.
        std::vector<u8> seat_minor(bu36 * 4U, 0U);
        std::vector<u8> repl_minor(bu36 * 4U, 0U);
        std::vector<u8> hero_mask(bu36 * 4U, 1U);
        for (int g = 0; g < B36; ++g) {
            const int opp_seat = g & 3;
            const int repl_opp = (g + 2) & 3;
            for (int p = 0; p < 4; ++p) {
                const std::size_t idx =
                    static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p);
                seat_minor[idx] = (p == opp_seat) ? 1U : 0U;
                repl_minor[idx] = (p == repl_opp) ? 1U : 0U;
                hero_mask[idx] = (seat_minor[idx] == 0U) ? 1U : 0U;
            }
        }

        int split_mm = 0;
        int rk_mm = 0;
        int gids_mm = 0;
        int comb_mm = 0;
        int stats_mm = 0;
        int ovf_mm = 0;
        int exc_mm = 0;
        u32 total_kyoku_36 = 0U;
        u32 total_term_36 = 0U;
        u32 total_ev_trunc_36 = 0U;

        std::vector<i32> acts_ext(bu36, 0);
        std::vector<i32> acts_ch(bu36, 0);
        std::vector<u8> um_post_ref(bu36, 0U);
        std::vector<i32> comb_ref(bu36, -1);
        std::vector<i32> comb_fus(bu36, -1);

        for (int t = 0; t < K36; ++t) {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                acts_ch[static_cast<std::size_t>(g)] = pick;
                acts_ext[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const bool use_ch_local = ((t & 1) == 0);
            const bool skip_belief = ((t & 2) != 0);
            const int rk_slot = skip_belief ? 1 : 0;

            // Reference: separate step_and_encode + manual replacement mask + pack_and_stage_flat_split
            const int tc_ref =
                p_ref.step_and_encode(0, acts_ext.data(), true, true, true, false, false, true);
            const CohortBuffers& br = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int st_g = static_cast<int>(br.actor_seat.ptr[g]) & 3;
                const bool td_g = (br.term_done.ptr[g] != 0U);
                const u8* m_g = td_g ? repl_minor.data() : seat_minor.data();
                um_post_ref[static_cast<std::size_t>(g)] =
                    m_g[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(st_g)];
            }
            std::fill(comb_ref.begin(), comb_ref.end(), -1);
            const FlatPartSplitView ref_sp = p_ref.pack_and_stage_flat_split(
                0,
                um_post_ref.data(),
                kBMaj36,
                kBMin36,
                RawKStageSpec{rk_slot, t, K36, skip_belief},
                comb_ref.data()
            );

            // Reference 26-counter StepStatsOut (exact mirror of _accumulate_hero_kyoku_outcomes)
            StepStatsOut ref_st{};
            ref_st.call_opp = br.step_stats_u32.ptr[0];
            ref_st.call_ch = br.step_stats_u32.ptr[1];
            ref_st.riichi_opp = br.step_stats_u32.ptr[2];
            ref_st.riichi_ch = br.step_stats_u32.ptr[3];
            ref_st.win_legal = br.step_stats_u32.ptr[4];
            ref_st.win_ch = br.step_stats_u32.ptr[5];
            ref_st.ron = br.step_stats_u32.ptr[6];
            ref_st.tsumo = br.step_stats_u32.ptr[7];
            ref_st.kyoku_done = br.step_stats_u32.ptr[8];
            ref_st.term_done = br.step_stats_u32.ptr[9];
            for (int g = 0; g < B36; ++g) {
                if (br.event_lens.ptr[g] >= kMaxEventsV73) {
                    ++ref_st.ev_trunc_cnt;
                }
                const int pre_s = static_cast<int>(br.prev_actor_seat.ptr[g]) & 3;
                const bool pre_h =
                    hero_mask[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(pre_s)] !=
                    0U;
                if (pre_h) {
                    ref_st.hero_riichi_decl += br.step_riichi_ch.ptr[g];
                    ref_st.hero_wins += br.step_win_chosen.ptr[g];
                    ref_st.hero_ron += br.step_ron.ptr[g];
                    ref_st.hero_tsumo += br.step_tsumo.ptr[g];
                    ref_st.hero_call_ch += br.step_call_chosen.ptr[g];
                }
                if (br.kyoku_done.ptr[g] != 0U) {
                    int n_pos = 0;
                    int n_neg = 0;
                    int n_h = 0;
                    for (int p = 0; p < 4; ++p) {
                        const bool is_h =
                            hero_mask
                                [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                            0U;
                        const float d = br.ds4_pts.ptr[g * 4 + p];
                        if (d > 0.0F) {
                            ++n_pos;
                        } else if (d < 0.0F) {
                            ++n_neg;
                        }
                        if (is_h) {
                            ++n_h;
                            if (((br.kyoku_open_mask.ptr[g] >> p) & 1U) != 0U) {
                                ++ref_st.hero_fuuro;
                            }
                            if (br.kyoku_dama_win_mask.ptr[g * 4 + p] != 0U) {
                                ++ref_st.hero_dama_wins;
                            }
                            if (br.kyoku_open_win_mask.ptr[g * 4 + p] != 0U) {
                                ++ref_st.hero_open_wins;
                            }
                        }
                    }
                    ref_st.hero_kyoku += static_cast<u32>(n_h);
                    const bool ron_b = (br.step_ron.ptr[g] != 0U);
                    const bool is_ron_settle =
                        (n_neg == 1) && ((n_pos == 1) || (n_pos == 2) || (n_pos == 3 && ron_b));
                    if (is_ron_settle) {
                        for (int p = 0; p < 4; ++p) {
                            const bool is_h = hero_mask
                                                  [static_cast<std::size_t>(g) * 4U +
                                                   static_cast<std::size_t>(p)] != 0U;
                            if (is_h && br.ds4_pts.ptr[g * 4 + p] < 0.0F) {
                                ref_st.hero_dealin_x4 += 4U;
                            }
                        }
                    } else if (ron_b && n_pos == 0 && n_neg == 0) {
                        ref_st.hero_dealin_x4 += static_cast<u32>(n_h);
                    }
                }
                if (br.term_done.ptr[g] != 0U) {
                    for (int p = 0; p < 4; ++p) {
                        const bool is_h =
                            hero_mask
                                [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                            0U;
                        if (is_h) {
                            ++ref_st.hero_term_seats;
                            const int rk = static_cast<int>(br.term_rank4.ptr[g * 4 + p]);
                            if (rk == 0) {
                                ++ref_st.hero_s1;
                            } else if (rk == 1) {
                                ++ref_st.hero_s2;
                            } else if (rk == 2) {
                                ++ref_st.hero_s3;
                            } else if (rk == 3) {
                                ++ref_st.hero_s4;
                            }
                        }
                    }
                }
            }
            total_kyoku_36 += ref_st.kyoku_done;
            total_term_36 += ref_st.term_done;
            total_ev_trunc_36 += ref_st.ev_trunc_cnt;

            // Fused TRUE 1-barrier 2-phase league step_encode_and_pack_flat_split
            std::fill(comb_fus.begin(), comb_fus.end(), -1);
            StepStatsOut fus_st{};
            const StepEncodeOpts opts36{true, true, true, false, false, true, use_ch_local};
            const StepPackFlatSplitResult fus_res = p_fus.step_encode_and_pack_flat_split(
                0,
                use_ch_local ? acts_ch.data() : acts_ext.data(),
                seat_minor.data(),
                true,
                kBMaj36,
                kBMin36,
                opts36,
                RawKStageSpec{rk_slot, t, K36, skip_belief},
                comb_fus.data(),
                repl_minor.data(),
                hero_mask.data(),
                &fus_st
            );

            if (fus_res.actual_tc != tc_ref ||
                fus_res.view.fb->last_overflow != ref_sp.fb->last_overflow ||
                fus_res.view.fb->last_n_maj != ref_sp.fb->last_n_maj ||
                fus_res.view.fb->last_n_min != ref_sp.fb->last_n_min ||
                fus_res.view.bf16_u16_len != ref_sp.bf16_u16_len ||
                fus_res.view.tail_u32_len != ref_sp.tail_u32_len) {
                ++split_mm;
            } else if (!ref_sp.fb->last_overflow) {
                if (std::memcmp(
                        fus_res.view.bf16_u16,
                        ref_sp.bf16_u16,
                        ref_sp.bf16_u16_len * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        fus_res.view.tail_u32,
                        ref_sp.tail_u32,
                        ref_sp.tail_u32_len * sizeof(u32)
                    ) != 0) {
                    ++split_mm;
                }
                if (std::memcmp(
                        fus_res.view.fb->maj_gids.ptr,
                        ref_sp.fb->maj_gids.ptr,
                        static_cast<std::size_t>(kBMaj36) * sizeof(i32)
                    ) != 0 ||
                    std::memcmp(
                        fus_res.view.fb->min_gids.ptr,
                        ref_sp.fb->min_gids.ptr,
                        static_cast<std::size_t>(kBMin36) * sizeof(i32)
                    ) != 0) {
                    ++gids_mm;
                }
                if (comb_fus != comb_ref) {
                    ++comb_mm;
                }
            }

            u32 ref_u32[kStepStatsExtCount] = {};
            u32 fus_u32[kStepStatsExtCount] = {};
            ref_st.store_to_u32(ref_u32);
            fus_st.store_to_u32(fus_u32);
            if (std::memcmp(ref_u32, fus_u32, sizeof(ref_u32)) != 0 ||
                std::memcmp(ref_u32, p_fus.buffers(0).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0) {
                ++stats_mm;
            }

            // Apply terminal seat replacement persistently for subsequent ticks (mirrors trainer.py).
            for (int g = 0; g < B36; ++g) {
                if (br.term_done.ptr[g] != 0U) {
                    for (int p = 0; p < 4; ++p) {
                        const std::size_t idx =
                            static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p);
                        seat_minor[idx] = repl_minor[idx];
                        hero_mask[idx] = (seat_minor[idx] == 0U) ? 1U : 0U;
                        repl_minor[idx] = ((p == ((g + t + 1) & 3)) ? 1U : 0U);
                    }
                }
            }
        }

        // Verify both full (slot 0) and lean (slot 1) raw_k slabs are 0-byte identical!
        if (std::memcmp(
                p_fus.raw_k_buffer(0).flat_u32.ptr,
                p_ref.raw_k_buffer(0).flat_u32.ptr,
                rk_l36.total_words * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(1).flat_u32.ptr,
                p_ref.raw_k_buffer(1).flat_u32.ptr,
                rk_l36.lean_total_words() * sizeof(u32)
            ) != 0) {
            ++rk_mm;
        }

        // Overflow fallback check on 2-phase league path (b_maj=4, b_min=4)
        {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B36; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng36() % static_cast<u64>(lc)) : 0;
                acts_ch[static_cast<std::size_t>(g)] = pick;
                acts_ext[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const int tc_ref_ovf =
                p_ref.step_and_encode(0, acts_ext.data(), true, true, true, false, false, true);
            p_ref.stage_raw_tick(0, 2, 0, K36, false);
            int ref_nmaj = 0;
            int ref_nmin = 0;
            for (int g = 0; g < B36; ++g) {
                const int s_g = static_cast<int>(p_ref.buffers(0).actor_seat.ptr[g]) & 3;
                const u8* m_g = (p_ref.buffers(0).term_done.ptr[g] != 0U) ? repl_minor.data()
                                                                          : seat_minor.data();
                if (m_g[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s_g)] == 0U) {
                    ++ref_nmaj;
                } else {
                    ++ref_nmin;
                }
            }
            std::fill(comb_fus.begin(), comb_fus.end(), -77);
            const StepPackFlatSplitResult fus_ovf = p_fus.step_encode_and_pack_flat_split(
                0,
                acts_ch.data(),
                seat_minor.data(),
                true,
                4,
                4,
                StepEncodeOpts{true, true, true, false, false, true, true},
                RawKStageSpec{2, 0, K36, false},
                comb_fus.data(),
                repl_minor.data(),
                hero_mask.data(),
                nullptr
            );
            bool comb_untouched = true;
            for (i32 v : comb_fus) {
                if (v != -77) {
                    comb_untouched = false;
                    break;
                }
            }
            if (fus_ovf.actual_tc != tc_ref_ovf || !fus_ovf.view.fb->last_overflow ||
                fus_ovf.view.fb->last_n_maj != ref_nmaj ||
                fus_ovf.view.fb->last_n_min != ref_nmin || !comb_untouched ||
                std::memcmp(
                    p_fus.raw_k_buffer(2).flat_u32.ptr,
                    p_ref.raw_k_buffer(2).flat_u32.ptr,
                    rk_l36.total_words * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }
        }

        // Exception safety on 12-thread 2-phase in-pool barrier (must throw cleanly, 0 deadlock!)
        {
            std::vector<i32> bad_ch(bu36, 0);
            bad_ch[73] = 32;  // OOB local candidate index
            const bool threw_oob = expect_throws<std::out_of_range>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_split(
                        0,
                        bad_ch.data(),
                        seat_minor.data(),
                        true,
                        kBMaj36,
                        kBMin36,
                        StepEncodeOpts{true, true, true, false, false, true, true},
                        RawKStageSpec{},
                        nullptr,
                        repl_minor.data(),
                        hero_mask.data(),
                        nullptr
                    );
                },
                "TEST 36 2-phase league OOB ch_local exception safety"
            );
            // Verify WorkPool remains 100% healthy after an exception!
            std::vector<i32> ok_ch(bu36, 0);
            const StepPackFlatSplitResult after_res = p_fus.step_encode_and_pack_flat_split(
                0,
                ok_ch.data(),
                seat_minor.data(),
                true,
                kBMaj36,
                kBMin36,
                StepEncodeOpts{true, true, true, false, false, true, true},
                RawKStageSpec{},
                nullptr,
                nullptr,
                hero_mask.data(),
                nullptr
            );
            if (!threw_oob || after_res.actual_tc <= 0) {
                ++exc_mm;
            }
        }
        int bridge_mm = 0;
        int bridge_sel_total = 0;
        if (!verify_wave57a_tv_bridge(
                p_ref,
                B36,
                bu36,
                evu36,
                hero_mask,
                bridge_mm,
                bridge_sel_total
            )) {
            return 1;
        }
        std::printf(
            "[TEST 36] Wave-57A 2-phase league & TvHostRingBridge OK: "
            "split_mm=%d rk_mm=%d gids_mm=%d comb_mm=%d stats_mm=%d ovf_mm=%d exc_mm=%d "
            "bridge_mm=%d kyoku=%u term=%u ev_trunc=%u tv_sel=%d\n",
            split_mm,
            rk_mm,
            gids_mm,
            comb_mm,
            stats_mm,
            ovf_mm,
            exc_mm,
            bridge_mm,
            total_kyoku_36,
            total_term_36,
            total_ev_trunc_36,
            bridge_sel_total
        );
        if (split_mm != 0 || rk_mm != 0 || gids_mm != 0 || comb_mm != 0 || stats_mm != 0 ||
            ovf_mm != 0 || exc_mm != 0 || bridge_mm != 0 || total_kyoku_36 == 0U ||
            total_term_36 == 0U || bridge_sel_total == 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 36 Wave-57A check failed! "
                "split=%d rk=%d gids=%d comb=%d stats=%d ovf=%d exc=%d bridge=%d "
                "kyoku=%u term=%u tv_sel=%d\n",
                split_mm,
                rk_mm,
                gids_mm,
                comb_mm,
                stats_mm,
                ovf_mm,
                exc_mm,
                bridge_mm,
                total_kyoku_36,
                total_term_36,
                bridge_sel_total
            );
            return 1;
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
