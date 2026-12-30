#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_wave52a_fused_pack_stage_and_tv_uniform(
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
        // 35. Wave-52A fused single-barrier pack+stage (2-bucket, 4-bucket 3opp, split-BF16,
        // step_encode_and_pack_flat_*) and zero-allocation C++ select_tv_uniform_into parity.
        {
            constexpr int B35 = 128;
            constexpr int K35 = 4;
            constexpr int kBMaj = 120;
            constexpr int kBMin = 40;
            const std::size_t bu35 = static_cast<std::size_t>(B35);

            MahCuTpuPool
                p_ref(tables_dir, B35, 1, 8, 3535ULL, 0, 16, true, 1, true, false, kWireVersionV73);
            MahCuTpuPool
                p_fus(tables_dir, B35, 1, 8, 3535ULL, 0, 16, true, 1, true, false, kWireVersionV73);
            p_ref.reset_cohort(0, true, true);
            p_fus.reset_cohort(0, true, true);
            p_ref.init_raw_k_staging(K35, 6);
            p_fus.init_raw_k_staging(K35, 6);

            const FlatRawKLayout rk_l = compute_flat_raw_k_layout(K35, B35, kWireVersionV73);
            std::vector<u32> manual_full(rk_l.total_words, 0U);
            std::vector<u32> manual_lean(rk_l.lean_total_words(), 0U);
            const std::size_t evu = static_cast<std::size_t>(rk_l.max_events);

            auto manual_stage_tick = [&](const CohortBuffers& bf, int tick, bool lean) {
                u32* dst = lean ? manual_lean.data() : manual_full.data();
                const std::size_t tb = static_cast<std::size_t>(tick) * bu35;
                for (std::size_t g = 0; g < bu35; ++g) {
                    const std::size_t dg = tb + g;
                    std::memcpy(
                        dst + rk_l.tok_pub_pad128_u16.start + dg * 39U * 64U,
                        bf.tok_pub_pad128.ptr + g * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                    std::memcpy(
                        dst + rk_l.priv_extra_u16.start +
                            dg * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                        bf.priv_extra.ptr +
                            g * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    );
                    std::memcpy(
                        dst + rk_l.tok_ext_u16.start +
                            dg * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        bf.tok_ext.ptr + g * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                    std::memcpy(
                        dst + rk_l.cand_feat_u16.start +
                            dg * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        bf.cand_feat.ptr + g * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                    std::memcpy(
                        dst + rk_l.events_u32.start + dg * evu,
                        bf.events_u32.ptr + g * evu,
                        evu * sizeof(u32)
                    );
                    dst[rk_l.event_lens.start + dg] = static_cast<u32>(bf.event_lens.ptr[g]);
                    std::memcpy(
                        dst + rk_l.desc_bk.start + dg * 32U * 4U,
                        bf.desc_bk.ptr + g * 32U * 16U,
                        32U * 16U
                    );
                    dst[rk_l.legal_counts.start + dg] = static_cast<u32>(bf.legal_counts.ptr[g]);
                    if (!lean) {
                        std::memcpy(
                            dst + rk_l.b1_cd1_u8.start + dg * 37U,
                            bf.b1_cd1_u8.ptr + g * 4U * 37U,
                            4U * 37U
                        );
                        std::memcpy(
                            dst + rk_l.b2_wait_u32.start + dg * 6U,
                            bf.b2_wait_u64.ptr + g * 3U,
                            3U * sizeof(u64)
                        );
                        std::memcpy(
                            dst + rk_l.b2_danger_u32.start + dg * 6U,
                            bf.b2_danger_u64.ptr + g * 3U,
                            3U * sizeof(u64)
                        );
                        dst[rk_l.actor_seat.start + dg] = static_cast<u32>(bf.actor_seat.ptr[g]);
                    } else {
                        dst[rk_l.lean_actor_seat_start() + dg] =
                            static_cast<u32>(bf.actor_seat.ptr[g]);
                    }
                }
            };

            std::mt19937_64 rng35(35001ULL);
            const int minor_mods[K35] = {4, 7, 5, 11};
            int pack_mm = 0;
            int split_mm = 0;
            int pack4_mm = 0;
            int comb_mm = 0;

            for (int t = 0; t < K35; ++t) {
                const CohortBuffers& br = p_ref.buffers(0);
                std::vector<u8> um(bu35, 0U);
                std::vector<u8> bid4(bu35, 0U);
                for (int g = 0; g < B35; ++g) {
                    um[static_cast<std::size_t>(g)] = ((g + t) % minor_mods[t] == 0) ? 1U : 0U;
                    if (g < 4) {
                        bid4[static_cast<std::size_t>(g)] = 255U;  // Straggler lanes still staged!
                    } else {
                        bid4[static_cast<std::size_t>(g)] = static_cast<u8>((g + t) & 3);
                    }
                }

                // Reference: separate pack_rollout_step_flat_u32 + manual raw_k copy
                const FlatPartBuffer& fb_ref =
                    p_ref.pack_rollout_step_flat_u32(0, um.data(), kBMaj, kBMin);
                manual_stage_tick(br, t, false);
                manual_stage_tick(br, t, true);

                // Fused 2-bucket flat_u32 (slot 0 full) + split-BF16 (slot 1 lean)
                std::vector<i32> comb_u32(bu35, -1);
                std::vector<i32> comb_spl(bu35, -1);
                const FlatPartBuffer& fb_fus = p_fus.pack_and_stage_flat_u32(
                    0,
                    um.data(),
                    kBMaj,
                    kBMin,
                    RawKStageSpec{0, t, K35, false},
                    comb_u32.data()
                );
                const FlatPartSplitView sv_fus = p_fus.pack_and_stage_flat_split(
                    0,
                    um.data(),
                    kBMaj,
                    kBMin,
                    RawKStageSpec{1, t, K35, true},
                    comb_spl.data()
                );

                if (fb_ref.last_overflow || fb_fus.last_overflow ||
                    fb_fus.last_n_maj != fb_ref.last_n_maj ||
                    fb_fus.last_n_min != fb_ref.last_n_min ||
                    std::memcmp(
                        fb_fus.flat_u32.ptr,
                        fb_ref.flat_u32.ptr,
                        fb_ref.layout.total_words * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        fb_fus.maj_gids.ptr,
                        fb_ref.maj_gids.ptr,
                        static_cast<std::size_t>(kBMaj) * sizeof(i32)
                    ) != 0 ||
                    std::memcmp(
                        fb_fus.min_gids.ptr,
                        fb_ref.min_gids.ptr,
                        static_cast<std::size_t>(kBMin) * sizeof(i32)
                    ) != 0) {
                    ++pack_mm;
                }

                const std::size_t s_tail = fb_ref.layout.split_tail_u32();
                if (sv_fus.bf16_u16_len != s_tail * 2U ||
                    sv_fus.tail_u32_len != fb_ref.layout.total_words - s_tail ||
                    std::memcmp(sv_fus.bf16_u16, fb_ref.flat_u32.ptr, s_tail * sizeof(u32)) != 0 ||
                    std::memcmp(
                        sv_fus.tail_u32,
                        fb_ref.flat_u32.ptr + s_tail,
                        (fb_ref.layout.total_words - s_tail) * sizeof(u32)
                    ) != 0) {
                    ++split_mm;
                }

                std::vector<i32> comb_ref(bu35, -1);
                for (int j = 0; j < fb_ref.last_n_maj; ++j) {
                    comb_ref[static_cast<std::size_t>(fb_ref.maj_gids.ptr[j])] =
                        static_cast<i32>(j);
                }
                for (int j = 0; j < fb_ref.last_n_min; ++j) {
                    comb_ref[static_cast<std::size_t>(fb_ref.min_gids.ptr[j])] =
                        static_cast<i32>(kBMaj + j);
                }
                if (comb_u32 != comb_ref || comb_spl != comb_ref) {
                    ++comb_mm;
                }

                // Fused 4-bucket 3-opp split-BF16 + stragglers (slot 2 full)
                const FlatPart4Buffer& fb4_ref =
                    p_ref.pack_rollout_step_flat_3opp_u32(0, bid4.data(), 36, 36, 36, 36);
                std::vector<i32> comb4_fus(bu35, -1);
                const FlatPart4SplitView sv4_fus = p_fus.pack_and_stage_flat_3opp_split(
                    0,
                    bid4.data(),
                    36,
                    36,
                    36,
                    36,
                    RawKStageSpec{2, t, K35, false},
                    comb4_fus.data()
                );
                const std::size_t s_tail4 = fb4_ref.layout.split_tail_u32();
                if (fb4_ref.last_overflow || sv4_fus.fb->last_overflow ||
                    sv4_fus.bf16_u16_len != s_tail4 * 2U ||
                    sv4_fus.tail_u32_len != fb4_ref.layout.total_words - s_tail4 ||
                    std::memcmp(sv4_fus.bf16_u16, fb4_ref.flat_u32.ptr, s_tail4 * sizeof(u32)) !=
                        0 ||
                    std::memcmp(
                        sv4_fus.tail_u32,
                        fb4_ref.flat_u32.ptr + s_tail4,
                        (fb4_ref.layout.total_words - s_tail4) * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(sv4_fus.fb->counts.ptr, fb4_ref.counts.ptr, 4U * sizeof(i32)) !=
                        0) {
                    ++pack4_mm;
                }
                std::vector<i32> comb4_ref(bu35, 0);
                const int bo4[4] = {0, 36, 72, 108};
                for (int k = 0; k < 4; ++k) {
                    for (int j = 0; j < fb4_ref.last_counts[k]; ++j) {
                        comb4_ref[static_cast<std::size_t>(fb4_ref.gids[k].ptr[j])] =
                            static_cast<i32>(bo4[k] + j);
                    }
                }
                if (comb4_fus != comb4_ref) {
                    ++comb_mm;
                }

                // Overflow fallback: raw_k slot 3 MUST still be staged cleanly on overflow=true
                const FlatPartBuffer& fb_ovf = p_fus.pack_and_stage_flat_u32(
                    0,
                    um.data(),
                    1,
                    1,
                    RawKStageSpec{3, t, K35, false},
                    nullptr
                );
                if (!fb_ovf.last_overflow) {
                    ++pack_mm;
                }

                if (t + 1 < K35) {
                    std::vector<i32> acts35(bu35, 0);
                    for (int g = 0; g < B35; ++g) {
                        const int lc = std::min(br.legal_counts.ptr[g], 32);
                        const int pick =
                            (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                        acts35[static_cast<std::size_t>(g)] =
                            (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                    }
                    p_ref.step_and_encode(0, acts35.data(), true, true, true, false, true, true);
                    p_fus.step_and_encode(0, acts35.data(), true, true, true, false, true, true);
                }
            }

            const RawKFlatBuffer& rk0 = p_fus.raw_k_buffer(0);
            const RawKFlatBuffer& rk1 = p_fus.raw_k_buffer(1);
            const RawKFlatBuffer& rk2 = p_fus.raw_k_buffer(2);
            const RawKFlatBuffer& rk3 = p_fus.raw_k_buffer(3);
            const int rk_full_mm = (std::memcmp(
                                        rk0.flat_u32.ptr,
                                        manual_full.data(),
                                        rk_l.total_words * sizeof(u32)
                                    ) != 0)
                ? 1
                : 0;
            const int rk_lean_mm = (std::memcmp(
                                        rk1.flat_u32.ptr,
                                        manual_lean.data(),
                                        rk_l.lean_total_words() * sizeof(u32)
                                    ) != 0)
                ? 1
                : 0;
            const int rk_3opp_mm = (std::memcmp(
                                        rk2.flat_u32.ptr,
                                        manual_full.data(),
                                        rk_l.total_words * sizeof(u32)
                                    ) != 0)
                ? 1
                : 0;
            const int rk_ovf_mm = (std::memcmp(
                                       rk3.flat_u32.ptr,
                                       manual_full.data(),
                                       rk_l.total_words * sizeof(u32)
                                   ) != 0)
                ? 1
                : 0;

            // Also verify step_encode_and_pack_flat_u32 (per_seat_mask) and
            // step_encode_and_pack_flat_split (single-barrier direct_maj) 0-byte parity!
            int step_pack_mm = 0;
            {
                const CohortBuffers& br = p_ref.buffers(0);
                std::vector<i32> acts_sp(bu35, 0);
                for (int g = 0; g < B35; ++g) {
                    const int lc = std::min(br.legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                    acts_sp[static_cast<std::size_t>(g)] =
                        (lc > 0) ? br.cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                std::vector<u8> seat_minor(bu35 * 4U, 0U);
                for (int g = 0; g < B35; ++g) {
                    seat_minor[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(g & 3)] =
                        1U;
                }
                const int tc_ref1 =
                    p_ref.step_and_encode(0, acts_sp.data(), true, true, true, false, true, true);
                std::vector<u8> um_post(bu35, 0U);
                for (int g = 0; g < B35; ++g) {
                    const int st_g = static_cast<int>(p_ref.buffers(0).actor_seat.ptr[g]) & 3;
                    um_post[static_cast<std::size_t>(g)] = seat_minor
                        [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(st_g)];
                }
                const FlatPartBuffer& fb_r1 =
                    p_ref.pack_rollout_step_flat_u32(0, um_post.data(), kBMaj, kBMin);
                p_ref.stage_raw_tick(0, 4, 0, K35, true);

                std::vector<i32> comb_sp(bu35, -1);
                const StepPackFlatResult sp1 = p_fus.step_encode_and_pack_flat_u32(
                    0,
                    acts_sp.data(),
                    seat_minor.data(),
                    true,
                    kBMaj,
                    kBMin,
                    StepEncodeOpts{true, true, true, false, true, true},
                    RawKStageSpec{4, 0, K35, true},
                    comb_sp.data()
                );
                std::vector<i32> comb_sp_ref(bu35, -1);
                for (int j = 0; j < fb_r1.last_n_maj; ++j) {
                    comb_sp_ref[static_cast<std::size_t>(fb_r1.maj_gids.ptr[j])] =
                        static_cast<i32>(j);
                }
                for (int j = 0; j < fb_r1.last_n_min; ++j) {
                    comb_sp_ref[static_cast<std::size_t>(fb_r1.min_gids.ptr[j])] =
                        static_cast<i32>(kBMaj + j);
                }
                if (sp1.actual_tc != tc_ref1 || sp1.fb->last_overflow != fb_r1.last_overflow ||
                    comb_sp != comb_sp_ref ||
                    std::memcmp(
                        sp1.fb->flat_u32.ptr,
                        fb_r1.flat_u32.ptr,
                        fb_r1.layout.total_words * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        p_fus.raw_k_buffer(4).flat_u32.ptr,
                        p_ref.raw_k_buffer(4).flat_u32.ptr,
                        rk_l.lean_total_words() * sizeof(u32)
                    ) != 0) {
                    ++step_pack_mm;
                }

                // Direct-maj single-barrier split-BF16 step + pack + stage (b_maj=128, b_min=0)
                for (int g = 0; g < B35; ++g) {
                    const int lc = std::min(p_ref.buffers(0).legal_counts.ptr[g], 32);
                    const int pick =
                        (lc > 0) ? static_cast<int>(rng35() % static_cast<u64>(lc)) : 0;
                    acts_sp[static_cast<std::size_t>(g)] =
                        (lc > 0) ? p_ref.buffers(0).cand_action_id_bk.ptr[g * 32 + pick] : 0;
                }
                const int tc_ref2 =
                    p_ref.step_and_encode(0, acts_sp.data(), true, true, true, false, true, true);
                const FlatPartBuffer& fb_r2 = p_ref.pack_slice_actor_flat_u32(0, B35);
                p_ref.stage_raw_tick(0, 5, 1, K35, false);

                const StepPackFlatSplitResult sp2 = p_fus.step_encode_and_pack_flat_split(
                    0,
                    acts_sp.data(),
                    nullptr,
                    false,
                    B35,
                    0,
                    StepEncodeOpts{true, true, true, false, true, true},
                    RawKStageSpec{5, 1, K35, false},
                    nullptr
                );
                const std::size_t st2 = fb_r2.layout.split_tail_u32();
                if (sp2.actual_tc != tc_ref2 || sp2.view.fb->last_overflow ||
                    sp2.view.bf16_u16_len != st2 * 2U ||
                    std::memcmp(sp2.view.bf16_u16, fb_r2.flat_u32.ptr, st2 * sizeof(u32)) != 0 ||
                    std::memcmp(
                        sp2.view.tail_u32,
                        fb_r2.flat_u32.ptr + st2,
                        (fb_r2.layout.total_words - st2) * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        p_fus.raw_k_buffer(5).flat_u32.ptr,
                        p_ref.raw_k_buffer(5).flat_u32.ptr,
                        rk_l.total_words * sizeof(u32)
                    ) != 0) {
                    ++step_pack_mm;
                }
            }

            int tv_mm = 0;
            int tv_total_sel = 0;
            if (!verify_wave52a_tv_uniform(p_fus, B35, bu35, evu, tv_mm, tv_total_sel)) {
                return 1;
            }

            std::printf(
                "[TEST 35] Wave-52A fused pack+stage & TV uniform_into OK: "
                "pack_mm=%d split_mm=%d pack4_mm=%d comb_mm=%d rk=(%d,%d,%d,%d) "
                "step_pack_mm=%d tv_mm=%d tv_sel=%d\n",
                pack_mm,
                split_mm,
                pack4_mm,
                comb_mm,
                rk_full_mm,
                rk_lean_mm,
                rk_3opp_mm,
                rk_ovf_mm,
                step_pack_mm,
                tv_mm,
                tv_total_sel
            );
            if (pack_mm != 0 || split_mm != 0 || pack4_mm != 0 || comb_mm != 0 || rk_full_mm != 0 ||
                rk_lean_mm != 0 || rk_3opp_mm != 0 || rk_ovf_mm != 0 || step_pack_mm != 0 ||
                tv_mm != 0 || tv_total_sel == 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 35 Wave-52A parity check failed! "
                    "pack=%d split=%d pack4=%d comb=%d rk=(%d,%d,%d,%d) step_pack=%d tv=%d "
                    "sel=%d\n",
                    pack_mm,
                    split_mm,
                    pack4_mm,
                    comb_mm,
                    rk_full_mm,
                    rk_lean_mm,
                    rk_3opp_mm,
                    rk_ovf_mm,
                    step_pack_mm,
                    tv_mm,
                    tv_total_sel
                );
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
