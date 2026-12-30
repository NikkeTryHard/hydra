#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_report5_wire8_pool_parity(
    const std::string& tables_dir,
    const Tables& tbl34,
    const RuleConfig& rules34,
    const V72EncodeMeta& meta34,
    std::vector<State>& live_v8_states,
    int& out_v6_v8_mm,
    int& out_v8_ext_nonzero
) {
    (void)tables_dir;
    (void)tbl34;
    (void)rules34;
    (void)meta34;
    (void)live_v8_states;
    (void)out_v6_v8_mm;
    (void)out_v8_ext_nonzero;
    return [&]() -> int {
        // (a) Verify ron_rank_gain_per_opp bit-exactness vs ron_avg_rank_gain + v6/v7 parity.
        {
            const std::uint8_t iw_arr[4] = {0U, 1U, 2U, 3U};
            const std::uint32_t iw_p = agari_pack_init_wind(iw_arr);
            const std::int32_t sc_cases[4][4] = {
                {20000, 27000, 29000, 34000},
                {25000, 25000, 25000, 25000},
                {12000, 19800, 31000, 37200},
                {38000, 32000, 21000, 9000},
            };
            for (int ci = 0; ci < 4; ++ci) {
                for (int hero = 0; hero < 4; ++hero) {
                    const int pre_rk = agari_compute_rank(
                        sc_cases[ci][0],
                        sc_cases[ci][1],
                        sc_cases[ci][2],
                        sc_cases[ci][3],
                        iw_p,
                        hero
                    );
                    for (const int bp : {240, 480, 960, 2000}) {
                        float rel3[3] = {};
                        const float avg_new = stage2b_detail::ron_rank_gain_per_opp(
                            sc_cases[ci][0],
                            sc_cases[ci][1],
                            sc_cases[ci][2],
                            sc_cases[ci][3],
                            iw_p,
                            hero,
                            hero == 0,
                            pre_rk,
                            bp,
                            300,
                            1000,
                            rel3
                        );
                        const float avg_old = stage2b_detail::ron_avg_rank_gain(
                            sc_cases[ci][0],
                            sc_cases[ci][1],
                            sc_cases[ci][2],
                            sc_cases[ci][3],
                            iw_p,
                            hero,
                            hero == 0,
                            pre_rk,
                            bp,
                            300,
                            1000
                        );
                        if (std::memcmp(&avg_new, &avg_old, sizeof(float)) != 0) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 34a ron_rank_gain_per_opp avg mismatch!\n"
                            );
                            return 1;
                        }
                    }
                }
            }
            if (!expect_throws<std::invalid_argument>(
                    [&]() {
                        (void)validate_wire_version(5);
                    },
                    "validate_wire_version(5)"
                ) ||
                !expect_throws<std::invalid_argument>(
                    [&]() {
                        (void)validate_wire_version(9);
                    },
                    "validate_wire_version(9)"
                )) {
                return 1;
            }
            if (validate_wire_version(kTpuWireVersionV8) != 8 ||
                max_events_for_wire(kWireVersionV72) != 72 ||
                max_events_for_wire(kWireVersionV73) != 96 ||
                max_events_for_wire(kTpuWireVersionV8) != 72) {
                std::fprintf(stderr, "FAIL: TEST 34a wire version/max_events contract failed!\n");
                return 1;
            }
        }

        // (a)+(b) Multi-step pool parity across v6, v7, and v8 (v6_ext16).
        constexpr int B34 = 64;
        constexpr int kSteps34 = 40;
        const u64 seed34 = 20264040ULL;
        MahCuTpuPool
            p6(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kWireVersionV72);
        MahCuTpuPool
            p7(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kWireVersionV73);
        MahCuTpuPool
            p8(tables_dir, B34, 1, 4, seed34, 0, 16, true, 1, true, false, kTpuWireVersionV8);
        if (p6.wire_version() != 6 || p6.max_events() != 72 ||
            p6.buffers(0).tok_ext.ptr != nullptr || p6.buffers(0).cand_feat.ptr != nullptr ||
            p7.wire_version() != 7 || p7.max_events() != 96 ||
            p7.buffers(0).tok_ext.ptr == nullptr || p7.buffers(0).cand_feat.ptr == nullptr ||
            p8.wire_version() != 8 || p8.max_events() != 72 ||
            p8.buffers(0).tok_ext.ptr == nullptr || p8.buffers(0).cand_feat.ptr != nullptr) {
            std::fprintf(stderr, "FAIL: TEST 34b pool wire_version/slab allocation mismatch!\n");
            return 1;
        }
        {
            const FlatPartLayout lp8 = compute_flat_part_layout(48, 16, kTpuWireVersionV8);
            const FlatPart4Layout lp48 =
                compute_flat_part4_layout(16, 16, 16, 16, kTpuWireVersionV8);
            const FlatRawKLayout lrk8 = compute_flat_raw_k_layout(4, B34, kTpuWireVersionV8);
            if (lp8.max_events != 72 || lp8.maj_tok_ext_u16.end <= lp8.maj_tok_ext_u16.start ||
                lp8.min_tok_ext_u16.end <= lp8.min_tok_ext_u16.start ||
                lp8.maj_cand_feat_u16.end != lp8.maj_cand_feat_u16.start ||
                lp8.min_cand_feat_u16.end != lp8.min_cand_feat_u16.start || lp48.max_events != 72 ||
                lp48.tok_ext_u16[0].end <= lp48.tok_ext_u16[0].start ||
                lp48.cand_feat_u16[0].end != lp48.cand_feat_u16[0].start || lrk8.max_events != 72 ||
                lrk8.tok_ext_u16.end <= lrk8.tok_ext_u16.start ||
                lrk8.tok_ext_u16.end > lrk8.events_u32.start ||
                lrk8.cand_feat_u16.end != lrk8.cand_feat_u16.start) {
                std::fprintf(stderr, "FAIL: TEST 34b flat layout contract for v8 failed!\n");
                return 1;
            }
        }

        p6.reset_cohort(0, true);
        p7.reset_cohort(0, true);
        p8.reset_cohort(0, true);
        p8.init_raw_k_staging(4, 1);

        int v6_v8_mm = 0;
        int v6_v7_pub_mm = 0;
        int v7_ext_ref_mm = 0;
        int v8_ext_nonzero = 0;
        int v8_tail_row_nz = 0;
        std::mt19937_64 rng34(0x80804040ULL);
        std::vector<i32> acts34(static_cast<std::size_t>(B34), 0);
        const std::size_t bu34 = static_cast<std::size_t>(B34);

        for (int stp = 0; stp <= kSteps34; ++stp) {
            const auto& b6 = p6.buffers(0);
            const auto& b7 = p7.buffers(0);
            const auto& b8 = p8.buffers(0);
            if (std::memcmp(
                    b6.tok_pub.ptr,
                    b8.tok_pub.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    b6.events_u32.ptr,
                    b8.events_u32.ptr,
                    bu34 * static_cast<std::size_t>(kMaxEventsV72) * sizeof(u32)
                ) != 0 ||
                std::memcmp(b6.event_lens.ptr, b8.event_lens.ptr, bu34 * sizeof(i32)) != 0 ||
                std::memcmp(b6.desc_bk.ptr, b8.desc_bk.ptr, bu34 * 32U * 16U) != 0 ||
                std::memcmp(b6.legal_counts.ptr, b8.legal_counts.ptr, bu34 * sizeof(i32)) != 0 ||
                std::memcmp(
                    b6.priv_extra.ptr,
                    b8.priv_extra.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                        sizeof(u16)
                ) != 0) {
                ++v6_v8_mm;
            }
            if (std::memcmp(
                    b6.tok_pub.ptr,
                    b7.tok_pub.ptr,
                    bu34 * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                ) != 0 ||
                std::memcmp(b6.desc_bk.ptr, b7.desc_bk.ptr, bu34 * 32U * 16U) != 0) {
                ++v6_v7_pub_mm;
            }
            if (stp == 10 || stp == 25) {
                std::vector<u16> ref_pub34(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                std::vector<u16> ref_ext34(static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
                std::vector<u16> ref_cf34(static_cast<std::size_t>(kTpuCandFeatFloatsV73), 0U);
                for (int g = 0; g < 8; ++g) {
                    const State& stg = p7.state(0, g);
                    ShantenOutV71 shg{};
                    V72SharedForV73 shv73{};
                    encode_actor_tokens_v72_fast(
                        tbl34,
                        stg,
                        rules34,
                        meta34,
                        false,
                        ref_pub34.data(),
                        &shg,
                        &shv73
                    );
                    encode_v73_ext_and_cand_feat(
                        tbl34,
                        stg,
                        rules34,
                        meta34,
                        shg,
                        b7.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U,
                        std::min(std::max(b7.legal_counts.ptr[g], 0), 32),
                        b7.event_lens.ptr[g],
                        false,
                        ref_ext34.data(),
                        ref_cf34.data(),
                        &shv73
                    );
                    if (std::memcmp(
                            ref_ext34.data(),
                            b7.tok_ext.ptr +
                                static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(kTpuTokExtFloatsV73),
                            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                        ) != 0 ||
                        std::memcmp(
                            ref_cf34.data(),
                            b7.cand_feat.ptr +
                                static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        ) != 0) {
                        ++v7_ext_ref_mm;
                    }
                }
            }
            for (int g = 0; g < B34; ++g) {
                const u16* ext_g = b8.tok_ext.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokExtFloatsV8);
                for (int r = 0; r < 35; ++r) {
                    for (int c = 0; c < kTpuV8ExtWidth; ++c) {
                        if (ext_g[r * kTpuV8ExtWidth + c] != 0U) {
                            ++v8_ext_nonzero;
                        }
                    }
                }
                for (int r = 35; r < kTpuTokenCountV72; ++r) {
                    for (int c = 0; c < kTpuV8ExtWidth; ++c) {
                        if (ext_g[r * kTpuV8ExtWidth + c] != 0U) {
                            ++v8_tail_row_nz;
                        }
                    }
                }
                if (stp >= 8 && live_v8_states.size() < 160U && !p8.state(0, g).terminated &&
                    (p8.state(0, g).round.target >= 0 || ((stp * 13 + g) % 17) == 0)) {
                    live_v8_states.push_back(p8.state(0, g));
                }
            }
            if (stp < 4) {
                p8.stage_raw_tick(0, 0, stp, 4);
            }
            if (stp == 12) {
                std::vector<u8> um(bu34, 0U);
                std::vector<u8> bid(bu34, 0U);
                for (int g = 0; g < B34; ++g) {
                    um[static_cast<std::size_t>(g)] = ((g & 3) == 0) ? 1U : 0U;
                    bid[static_cast<std::size_t>(g)] = static_cast<u8>(g & 3);
                }
                const bool fits_p8 = p8.pack_partitioned_step(0, um.data(), 48, 16);
                const FlatPartBuffer& fb8 = p8.pack_rollout_step_flat_u32(0, um.data(), 48, 16);
                const FlatPart4Buffer& fb48 =
                    p8.pack_rollout_step_flat_3opp_u32(0, bid.data(), 16, 16, 16, 16);
                auto ib8 = p8.materialize_imag_deals(0, 2, 3434ULL, true, false, false);
                if (!fits_p8 || fb8.last_overflow || fb48.last_overflow ||
                    ib8->wire_version != kTpuWireVersionV8 || ib8->max_events != 72 ||
                    ib8->tok_ext_u16.ptr == nullptr) {
                    std::fprintf(stderr, "FAIL: TEST 34b v8 pack/flat/imag path failed!\n");
                    return 1;
                }
            }
            if (stp == kSteps34) {
                break;
            }
            for (int g = 0; g < B34; ++g) {
                const int lc = std::min(b6.legal_counts.ptr[g], 32);
                const int pick = (lc > 0) ? static_cast<int>(rng34() % static_cast<u64>(lc)) : 0;
                acts34[static_cast<std::size_t>(g)] =
                    (lc > 0) ? b6.cand_action_id_bk.ptr[g * 32 + pick] : 0;
            }
            p6.step_and_encode(0, acts34.data(), true, true, false, false, true);
            p7.step_and_encode(0, acts34.data(), true, true, false, false, true);
            p8.step_and_encode(0, acts34.data(), true, true, false, false, true);
        }

        if (v6_v8_mm != 0 || v6_v7_pub_mm != 0 || v7_ext_ref_mm != 0 || v8_ext_nonzero <= 0 ||
            v8_tail_row_nz != 0) {
            std::fprintf(
                stderr,
                "FAIL: TEST 34b parity check failed: v6_v8_mm=%d v6_v7_pub_mm=%d "
                "v7_ext_ref_mm=%d v8_ext_nz=%d tail_nz=%d\n",
                v6_v8_mm,
                v6_v7_pub_mm,
                v7_ext_ref_mm,
                v8_ext_nonzero,
                v8_tail_row_nz
            );
            return 1;
        }

        out_v6_v8_mm = v6_v8_mm;
        out_v8_ext_nonzero = v8_ext_nonzero;
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
