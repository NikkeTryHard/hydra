#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_wave64a_single_barrier_3opp_split(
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
        constexpr int B37 = 128;
        constexpr int C37 = 2;
        constexpr int kThreads37 = 4;
        constexpr int K37 = 16;
        constexpr int kBH37 = 80;
        constexpr int kBO0_37 = 48;
        constexpr int kBO1_37 = 48;
        constexpr int kBO2_37 = 48;
        const int b_caps37[4] = {kBH37, kBO0_37, kBO1_37, kBO2_37};
        const std::size_t bu37 = static_cast<std::size_t>(B37);
        const std::array<i32, 3> def_pal37{11, 22, 33};

        MahCuTpuPool p_ref(
            tables_dir,
            B37,
            C37,
            kThreads37,
            0x64A64A64ULL,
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
            B37,
            C37,
            kThreads37,
            0x64A64A64ULL,
            0,
            16,
            false,
            4,
            true,
            false,
            kWireVersionV73
        );

        // Verify WorkPool::set_rollout_spin_us default & clamping contract before the rollout loop.
        int spin_mm = 0;
        if (p_fus.rollout_spin_us() != 0 || p_ref.rollout_spin_us() != 0) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(-25);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(99999);
        if (p_fus.rollout_spin_us() != 5000) {
            ++spin_mm;
        }
        p_fus.set_rollout_spin_us(0);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }

        // Position both cohorts in South-4 with 80 warmup ticks so hanchans terminate cleanly
        // across the parity window (exercising replacement_seat_opp_slot on real term_done waves).
        std::vector<i32> spec_rnd(bu37, 7);
        std::vector<i32> spec_hb(bu37, 0);
        std::vector<i32> spec_kyo(bu37, 0);
        std::vector<i32> spec_sc(bu37 * 4U, 0);
        std::vector<i32> spec_dlr(bu37, 0);
        std::vector<u64> spec_sd(bu37, 0ULL);
        for (int c = 0; c < C37; ++c) {
            p_ref.reset_cohort(c, true);
            p_fus.reset_cohort(c, true);
            for (int g = 0; g < B37; ++g) {
                const std::size_t gu = static_cast<std::size_t>(g);
                spec_dlr[gu] = (g + c) & 3;
                spec_sd[gu] = 0x64A00000ULL + static_cast<u64>(c) * 0x100000ULL +
                    static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL;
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
            p_ref.reset_cohort_from_kyoku_specs(c, kspecs, true, true);
            p_fus.reset_cohort_from_kyoku_specs(c, kspecs, true, true);
        }

        p_ref.init_raw_k_staging(K37, 4);
        p_fus.init_raw_k_staging(K37, 4);
        const FlatRawKLayout rk_l37 = compute_flat_raw_k_layout(K37, B37, kWireVersionV73);

        std::mt19937_64 rng37(0x64A5C0DEULL);
        std::vector<i32> warm_acts(bu37, 0);
        for (int c = 0; c < C37; ++c) {
            for (int w = 0; w < 80; ++w) {
                const CohortBuffers& br = p_ref.buffers(c);
                for (int g = 0; g < B37; ++g) {
                    const int lc = std::min(br.legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                    warm_acts[static_cast<std::size_t>(g)] =
                        (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                (void)p_ref
                    .step_and_encode(c, warm_acts.data(), true, true, true, false, false, true);
                (void)p_fus
                    .step_and_encode(c, warm_acts.data(), true, true, true, false, false, true);
            }
        }

        // Exact 2-barrier reference bucketizer mirroring run_prefix_sum_4 / Python _try_pack_flat_part_3opp_host.

        std::array<std::vector<i32>, C37> seat_slots37;
        std::array<std::vector<i32>, C37> repl_slots37;
        std::array<std::vector<u8>, C37> hero_mask37;
        for (int c = 0; c < C37; ++c) {
            seat_slots37[static_cast<std::size_t>(c)].assign(bu37 * 4U, -1);
            repl_slots37[static_cast<std::size_t>(c)].assign(bu37 * 4U, -1);
            hero_mask37[static_cast<std::size_t>(c)].assign(bu37 * 4U, 0U);
        }

        std::vector<i32> acts_ext37(bu37, 0);
        std::vector<i32> acts_ch37(bu37, 0);
        std::vector<u8> ref_bid37(bu37, 0U);
        std::vector<i32> ref_ss37(bu37, 0);
        std::vector<u8> fus_bid37(bu37, 0U);
        std::vector<i32> fus_ss37(bu37, 0);
        std::vector<i32> comb_ref37(bu37, -1);
        std::vector<i32> comb_fus37(bu37, -1);

        int split_mm = 0;
        int gids_mm = 0;
        int comb_mm = 0;
        int rk_mm = 0;
        int stats_mm = 0;
        int ovf_mm = 0;
        int exc_mm = 0;
        int seen_regime[4] = {0, 0, 0, 0};
        u32 term_cnt37 = 0U;
        u32 kyoku_cnt37 = 0U;
        u32 ev_trunc_total37 = 0U;
        int n_strag_total37 = 0;

        // Enable adaptive rollout spin during the tight multi-cohort parity loop.
        p_fus.set_rollout_spin_us(200);
        if (p_fus.rollout_spin_us() != 200) {
            ++spin_mm;
        }

        for (int tick = 0; tick < C37 * K37; ++tick) {
            const int c = tick & 1;
            const std::size_t cu = static_cast<std::size_t>(c);
            const int tk = tick >> 1;
            const int regime = (tk >> 2) & 3;
            const bool skip_belief = (c == 1);
            const int rk_slot = c;
            const bool use_ch_local = ((tk & 3) != 3);

            if ((tk & 3) == 0) {
                fill_regime_slots(regime, c, seat_slots37[cu], repl_slots37[cu], hero_mask37[cu]);
            }

            const CohortBuffers& br_pre = p_ref.buffers(c);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }

            // 2-barrier reference: step_and_encode + bucketize + pack_and_stage_flat_3opp_split
            StepStatsOut ref_st{};
            const int tc_ref = p_ref.step_and_encode(
                c,
                acts_ext37.data(),
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                hero_mask37[cu].data(),
                &ref_st
            );
            const CohortBuffers& br = p_ref.buffers(c);
            u32 manual_ev_trunc = 0U;
            for (int g = 0; g < B37; ++g) {
                if (br.event_lens.ptr[g] >= kMaxEventsV73) {
                    ++manual_ev_trunc;
                }
            }
            const RefRoute37 rr = compute_ref_3opp_route(
                br,
                seat_slots37[cu].data(),
                repl_slots37[cu].data(),
                def_pal37,
                b_caps37,
                ref_bid37,
                ref_ss37
            );
            if (rr.n_distinct >= 1) {
                ++seen_regime[std::min(rr.n_distinct, 4) - 1];
            }
            std::fill(comb_ref37.begin(), comb_ref37.end(), -1);
            const FlatPart4SplitView ref_sp = p_ref.pack_and_stage_flat_3opp_split(
                c,
                ref_bid37.data(),
                kBH37,
                kBO0_37,
                kBO1_37,
                kBO2_37,
                RawKStageSpec{rk_slot, tk, K37, skip_belief},
                comb_ref37.data()
            );

            // 1-barrier fused: step_encode_and_pack_flat_3opp_split
            std::fill(comb_fus37.begin(), comb_fus37.end(), -1);
            std::fill(fus_bid37.begin(), fus_bid37.end(), 99U);
            std::fill(fus_ss37.begin(), fus_ss37.end(), -99);
            StepStatsOut fus_st{};
            StepPack3OppArgs args37{};
            args37.actions_ext = use_ch_local ? acts_ch37.data() : acts_ext37.data();
            args37.seat_opp_slot = seat_slots37[cu].data();
            args37.replacement_seat_opp_slot = repl_slots37[cu].data();
            args37.default_palette = def_pal37;
            args37.b_h = kBH37;
            args37.b_o0 = kBO0_37;
            args37.b_o1 = kBO1_37;
            args37.b_o2 = kBO2_37;
            args37.step_opts = StepEncodeOpts{true, true, true, false, false, true, use_ch_local};
            args37.stage = RawKStageSpec{rk_slot, tk, K37, skip_belief};
            args37.comb_out = comb_fus37.data();
            args37.hero_seat_mask = hero_mask37[cu].data();
            args37.out_stats = &fus_st;
            args37.out_bucket_id_u8 = fus_bid37.data();
            args37.out_seat_slot_i32 = fus_ss37.data();

            const StepPackFlat4SplitResult fus_res =
                p_fus.step_encode_and_pack_flat_3opp_split(c, args37);

            // Bit-exact comparison across all outputs.
            if (fus_res.actual_tc != tc_ref ||
                fus_res.view.fb->last_overflow != ref_sp.fb->last_overflow ||
                fus_res.view.fb->last_overflow != rr.overflow ||
                fus_res.view.fb->last_n_alive != ref_sp.fb->last_n_alive ||
                fus_res.b_slots != rr.b_slots || fus_res.n_strag != rr.n_strag ||
                std::memcmp(fus_res.view.fb->counts.ptr, ref_sp.fb->counts.ptr, 4U * sizeof(i32)) !=
                    0 ||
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
                if (comb_fus37 != comb_ref37) {
                    ++comb_mm;
                }
            }

            if (fus_bid37 != ref_bid37 || fus_ss37 != ref_ss37) {
                ++gids_mm;
            }
            for (int k = 0; k < 4; ++k) {
                if (fus_res.view.fb->last_counts[k] != ref_sp.fb->last_counts[k] ||
                    fus_res.view.fb->last_counts[k] != rr.counts[k] ||
                    std::memcmp(
                        fus_res.view.fb->gids[k].ptr,
                        ref_sp.fb->gids[k].ptr,
                        static_cast<std::size_t>(b_caps37[k]) * sizeof(i32)
                    ) != 0) {
                    ++gids_mm;
                }
            }

            u32 ref_u32[kStepStatsExtCount] = {};
            u32 fus_u32[kStepStatsExtCount] = {};
            ref_st.store_to_u32(ref_u32);
            fus_st.store_to_u32(fus_u32);
            if (std::memcmp(ref_u32, fus_u32, sizeof(ref_u32)) != 0 ||
                std::memcmp(ref_u32, p_fus.buffers(c).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0 ||
                std::memcmp(ref_u32, p_ref.buffers(c).step_stats_ext_u32.ptr, sizeof(ref_u32)) !=
                    0 ||
                std::memcmp(ref_u32, p_fus.buffers(c).step_stats_u32.ptr, 10U * sizeof(u32)) != 0 ||
                fus_st.ev_trunc_cnt != manual_ev_trunc || ref_st.ev_trunc_cnt != manual_ev_trunc) {
                ++stats_mm;
            }

            term_cnt37 += fus_st.term_done;
            kyoku_cnt37 += fus_st.kyoku_done;
            ev_trunc_total37 += fus_st.ev_trunc_cnt;
            n_strag_total37 += fus_res.n_strag;

            // Persist terminal seat replacements within the regime (mirrors trainer.py).
            for (int g = 0; g < B37; ++g) {
                if (br.term_done.ptr[g] != 0U) {
                    const std::size_t base = static_cast<std::size_t>(g) * 4U;
                    for (int p = 0; p < 4; ++p) {
                        const std::size_t idx = base + static_cast<std::size_t>(p);
                        seat_slots37[cu][idx] = repl_slots37[cu][idx];
                        hero_mask37[cu][idx] = (seat_slots37[cu][idx] == -1) ? 1U : 0U;
                    }
                    const i32 saved0 = repl_slots37[cu][base];
                    repl_slots37[cu][base] = repl_slots37[cu][base + 1U];
                    repl_slots37[cu][base + 1U] = repl_slots37[cu][base + 2U];
                    repl_slots37[cu][base + 2U] = repl_slots37[cu][base + 3U];
                    repl_slots37[cu][base + 3U] = saved0;
                }
            }
        }

        // Disable adaptive rollout spin after the loop and verify exact reset to 0.
        p_fus.set_rollout_spin_us(0);
        if (p_fus.rollout_spin_us() != 0) {
            ++spin_mm;
        }

        // Verify staged raw_k buffers (both bf16 prefix & tail_u32 suffix) for full (slot 0)
        // and lean (slot 1) cohorts are 0-byte identical across all 16 ticks (including stragglers).
        const std::size_t rk_split37 = rk_l37.split_tail_u32();
        const std::size_t rk_tail_full37 = rk_l37.total_words - rk_split37;
        const std::size_t rk_tail_lean37 = rk_l37.lean_total_words() - rk_split37;
        if (std::memcmp(
                reinterpret_cast<const u16*>(p_fus.raw_k_buffer(0).flat_u32.ptr),
                reinterpret_cast<const u16*>(p_ref.raw_k_buffer(0).flat_u32.ptr),
                rk_split37 * 2U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(0).flat_u32.ptr + rk_split37,
                p_ref.raw_k_buffer(0).flat_u32.ptr + rk_split37,
                rk_tail_full37 * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                reinterpret_cast<const u16*>(p_fus.raw_k_buffer(1).flat_u32.ptr),
                reinterpret_cast<const u16*>(p_ref.raw_k_buffer(1).flat_u32.ptr),
                rk_split37 * 2U * sizeof(u16)
            ) != 0 ||
            std::memcmp(
                p_fus.raw_k_buffer(1).flat_u32.ptr + rk_split37,
                p_ref.raw_k_buffer(1).flat_u32.ptr + rk_split37,
                rk_tail_lean37 * sizeof(u32)
            ) != 0) {
            ++rk_mm;
        }

        // Edge checks: (a) n_distinct == 0 default_palette preservation, (b) hero-bucket overflow
        // fallback (raw_k slot 2 staged cleanly, comb_out untouched), and (c) exception safety.
        {
            const CohortBuffers& br_pre = p_ref.buffers(0);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_pre.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_pre.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            std::vector<i32> all_hero_slots(bu37 * 4U, -1);
            std::vector<u8> all_hero_mask(bu37 * 4U, 1U);
            const int tc_ref_z = p_ref.step_and_encode(
                0,
                acts_ext37.data(),
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                all_hero_mask.data(),
                nullptr
            );
            const int caps_z[4] = {B37, 8, 8, 8};
            const RefRoute37 rr_z = compute_ref_3opp_route(
                p_ref.buffers(0),
                all_hero_slots.data(),
                nullptr,
                def_pal37,
                caps_z,
                ref_bid37,
                ref_ss37
            );
            std::fill(comb_ref37.begin(), comb_ref37.end(), -1);
            const FlatPart4SplitView ref_sp_z = p_ref.pack_and_stage_flat_3opp_split(
                0,
                ref_bid37.data(),
                B37,
                8,
                8,
                8,
                RawKStageSpec{},
                comb_ref37.data()
            );
            std::fill(comb_fus37.begin(), comb_fus37.end(), -1);
            StepPack3OppArgs args_z{};
            args_z.actions_ext = acts_ch37.data();
            args_z.seat_opp_slot = all_hero_slots.data();
            args_z.default_palette = def_pal37;
            args_z.b_h = B37;
            args_z.b_o0 = 8;
            args_z.b_o1 = 8;
            args_z.b_o2 = 8;
            args_z.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            args_z.comb_out = comb_fus37.data();
            args_z.hero_seat_mask = all_hero_mask.data();
            args_z.out_bucket_id_u8 = fus_bid37.data();
            args_z.out_seat_slot_i32 = fus_ss37.data();
            const StepPackFlat4SplitResult fus_z =
                p_fus.step_encode_and_pack_flat_3opp_split(0, args_z);
            if (fus_z.actual_tc != tc_ref_z || fus_z.view.fb->last_overflow ||
                fus_z.b_slots != def_pal37 || fus_z.n_strag != 0 || rr_z.n_distinct != 0 ||
                fus_z.view.fb->last_counts[0] != B37 || fus_bid37 != ref_bid37 ||
                fus_ss37 != ref_ss37 || comb_fus37 != comb_ref37 ||
                std::memcmp(
                    fus_z.view.bf16_u16,
                    ref_sp_z.bf16_u16,
                    ref_sp_z.bf16_u16_len * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    fus_z.view.tail_u32,
                    ref_sp_z.tail_u32,
                    ref_sp_z.tail_u32_len * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }

            // Hero-bucket overflow check (b_h = 4) with raw_k slot 2 staged cleanly.
            const CohortBuffers& br_ovf = p_ref.buffers(0);
            for (int g = 0; g < B37; ++g) {
                const int lc = std::min(br_ovf.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng37() % static_cast<u64>(lc)) : 0;
                acts_ch37[static_cast<std::size_t>(g)] = pick;
                acts_ext37[static_cast<std::size_t>(g)] =
                    (lc > 0) ? br_ovf.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            const int tc_ref_ovf =
                p_ref.step_and_encode(0, acts_ext37.data(), true, true, true, false, false, true);
            const int caps_ovf[4] = {4, 16, 16, 16};
            const RefRoute37 rr_ovf = compute_ref_3opp_route(
                p_ref.buffers(0),
                seat_slots37[0].data(),
                repl_slots37[0].data(),
                def_pal37,
                caps_ovf,
                ref_bid37,
                ref_ss37
            );
            const FlatPart4SplitView ref_sp_ovf = p_ref.pack_and_stage_flat_3opp_split(
                0,
                ref_bid37.data(),
                4,
                16,
                16,
                16,
                RawKStageSpec{2, 0, K37, false},
                nullptr
            );
            std::fill(comb_fus37.begin(), comb_fus37.end(), -77);
            StepPack3OppArgs args_ovf{};
            args_ovf.actions_ext = acts_ch37.data();
            args_ovf.seat_opp_slot = seat_slots37[0].data();
            args_ovf.replacement_seat_opp_slot = repl_slots37[0].data();
            args_ovf.default_palette = def_pal37;
            args_ovf.b_h = 4;
            args_ovf.b_o0 = 16;
            args_ovf.b_o1 = 16;
            args_ovf.b_o2 = 16;
            args_ovf.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            args_ovf.stage = RawKStageSpec{2, 0, K37, false};
            args_ovf.comb_out = comb_fus37.data();
            args_ovf.hero_seat_mask = hero_mask37[0].data();
            args_ovf.out_bucket_id_u8 = fus_bid37.data();
            args_ovf.out_seat_slot_i32 = fus_ss37.data();
            const StepPackFlat4SplitResult fus_ovf =
                p_fus.step_encode_and_pack_flat_3opp_split(0, args_ovf);
            bool comb_untouched = true;
            for (i32 v : comb_fus37) {
                if (v != -77) {
                    comb_untouched = false;
                    break;
                }
            }
            if (fus_ovf.actual_tc != tc_ref_ovf || !fus_ovf.view.fb->last_overflow ||
                !ref_sp_ovf.fb->last_overflow || fus_ovf.b_slots != rr_ovf.b_slots ||
                fus_ovf.n_strag != rr_ovf.n_strag || fus_bid37 != ref_bid37 ||
                fus_ss37 != ref_ss37 || !comb_untouched ||
                std::memcmp(
                    fus_ovf.view.fb->counts.ptr,
                    ref_sp_ovf.fb->counts.ptr,
                    4U * sizeof(i32)
                ) != 0 ||
                std::memcmp(
                    p_fus.raw_k_buffer(2).flat_u32.ptr,
                    p_ref.raw_k_buffer(2).flat_u32.ptr,
                    rk_l37.total_words * sizeof(u32)
                ) != 0) {
                ++ovf_mm;
            }

            // Exception safety: null args & OOB ch_local on 2-phase 3-opp barrier (0 deadlock).
            StepPack3OppArgs bad_null_act{};
            bad_null_act.seat_opp_slot = seat_slots37[0].data();
            const bool threw_null_act = expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_null_act);
                },
                "TEST 37 3-opp null actions_ext"
            );
            StepPack3OppArgs bad_null_slot{};
            bad_null_slot.actions_ext = acts_ch37.data();
            const bool threw_null_slot = expect_throws<std::invalid_argument>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_null_slot);
                },
                "TEST 37 3-opp null seat_opp_slot"
            );
            std::vector<i32> bad_ch37(bu37, 0);
            bad_ch37[73] = 32;
            StepPack3OppArgs bad_oob{};
            bad_oob.actions_ext = bad_ch37.data();
            bad_oob.seat_opp_slot = seat_slots37[0].data();
            bad_oob.replacement_seat_opp_slot = repl_slots37[0].data();
            bad_oob.default_palette = def_pal37;
            bad_oob.b_h = kBH37;
            bad_oob.b_o0 = kBO0_37;
            bad_oob.b_o1 = kBO1_37;
            bad_oob.b_o2 = kBO2_37;
            bad_oob.step_opts = StepEncodeOpts{true, true, true, false, false, true, true};
            bad_oob.hero_seat_mask = hero_mask37[0].data();
            const bool threw_oob = expect_throws<std::out_of_range>(
                [&]() {
                    (void)p_fus.step_encode_and_pack_flat_3opp_split(0, bad_oob);
                },
                "TEST 37 3-opp OOB ch_local exception safety"
            );
            std::vector<i32> ok_ch37(bu37, 0);
            StepPack3OppArgs ok_after = bad_oob;
            ok_after.actions_ext = ok_ch37.data();
            const StepPackFlat4SplitResult after_res =
                p_fus.step_encode_and_pack_flat_3opp_split(0, ok_after);
            if (!threw_null_act || !threw_null_slot || !threw_oob || after_res.actual_tc <= 0) {
                ++exc_mm;
            }
        }

        if (!verify_wave64a_summary(
                split_mm,
                gids_mm,
                comb_mm,
                rk_mm,
                stats_mm,
                spin_mm,
                ovf_mm,
                exc_mm,
                seen_regime,
                kyoku_cnt37,
                term_cnt37,
                n_strag_total37,
                ev_trunc_total37
            )) {
            return 1;
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
