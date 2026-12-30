#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave52a_tv_uniform(
    MahCuTpuPool& p_fus,
    int B35,
    std::size_t bu35,
    std::size_t evu,
    int& tv_mm,
    int& tv_total_sel
) {
    (void)p_fus;
    (void)B35;
    (void)bu35;
    (void)evu;
    (void)tv_mm;
    (void)tv_total_sel;
    // (b) C++ select_tv_uniform_into & select_tv_capture(uniform_train=true/false) parity
    {
        const CohortBuffers& bf = p_fus.buffers(0);
        std::vector<u8> hmask(bu35, 1U);
        std::vector<i32> ch_loc(bu35, 0);
        for (int g = 0; g < B35; ++g) {
            hmask[static_cast<std::size_t>(g)] = ((g % 5) == 0) ? 0U : 1U;
            const int lc = std::max(1, std::min(bf.legal_counts.ptr[g], 32));
            ch_loc[static_cast<std::size_t>(g)] = g % lc;
        }

        std::vector<i32> out_gid(bu35, -1);
        std::vector<u16> out_tok(bu35 * static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
        std::vector<u16> out_priv(
            bu35 * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0U
        );
        std::vector<u32> out_ev(bu35 * evu, 0U);
        std::vector<i32> out_el(bu35, -1);
        std::vector<i8> out_desc(bu35 * 16U, 0);
        std::vector<i8> out_seat8(bu35, -1);
        std::vector<i32> out_seat32(bu35, -1);
        std::vector<float> out_w(bu35, -1.0F);
        std::vector<u16> out_ext(bu35 * static_cast<std::size_t>(kTpuTokExtFloatsV73), 0U);
        std::vector<u16> out_cf(bu35 * static_cast<std::size_t>(kTpuCandFeatColsV73), 0U);

        TvCaptureOutBufs bufs{};
        bufs.capacity = B35;
        bufs.out_game_id = out_gid.data();
        bufs.ch_local = ch_loc.data();
        bufs.out_tok_pub = out_tok.data();
        bufs.out_priv_extra = out_priv.data();
        bufs.out_events = out_ev.data();
        bufs.out_event_lens = out_el.data();
        bufs.out_ch_desc = out_desc.data();
        bufs.out_seat_i8 = out_seat8.data();
        bufs.out_seat_i32 = out_seat32.data();
        bufs.out_weight = out_w.data();
        bufs.out_tok_ext = out_ext.data();
        bufs.out_ch_cand_feat = out_cf.data();

        for (int mode = 0; mode < 4; ++mode) {
            const bool uniform = (mode < 2);
            const int crn_g = ((mode & 1) == 0) ? 4 : 1;
            const float c_tv = 0.25F;
            const float p_cal = 0.15F;
            const int tot_lanes = B35 * 2;
            const u64 seed_m = 0xCAFEBABE12345678ULL + static_cast<u64>(mode) * 997ULL;
            const u8* hm_ptr = ((mode & 1) == 0) ? hmask.data() : nullptr;

            // Exact reference selection formula
            std::vector<i32> ref_idx;
            std::vector<float> ref_w;
            for (int g = 0; g < B35; ++g) {
                if (bf.legal_counts.ptr[g] < 2) {
                    continue;
                }
                if (hm_ptr != nullptr && hm_ptr[g] == 0U) {
                    continue;
                }
                const bool is_ho = (crn_g == 4) ? (((g >> 2) & 7) == 0) : ((g & 7) == 0);
                const float w_t = uniform ? 1.0F : bf.tv_weight_f32.ptr[g];
                const float p_t = is_ho ? p_cal : std::min(1.0F, c_tv * w_t);
                u64 z = seed_m + (static_cast<u64>(g) + 1ULL) * 0x9E3779B97F4A7C15ULL;
                z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31U);
                const float u = static_cast<float>(z >> 40U) * (1.0F / 16777216.0F);
                if (u < p_t) {
                    ref_idx.push_back(static_cast<i32>(g));
                    ref_w.push_back(w_t);
                }
            }

            const std::vector<i32> vec_idx =
                p_fus.select_tv_capture(0, c_tv, p_cal, crn_g, tot_lanes, seed_m, hm_ptr, uniform);
            TvCaptureParams tp{};
            tp.c_tv = c_tv;
            tp.p_calib = p_cal;
            tp.crn_group = crn_g;
            tp.total_lanes = tot_lanes;
            tp.step_seed = seed_m;
            tp.hero_mask = hm_ptr;
            tp.uniform_train = uniform;
            const int n_sel = uniform ? p_fus.select_tv_uniform_into(0, tp, bufs)
                                      : p_fus.select_tv_capture_into(0, tp, bufs);

            if (vec_idx != ref_idx || n_sel != static_cast<int>(ref_idx.size())) {
                ++tv_mm;
                continue;
            }
            tv_total_sel += n_sel;
            for (int k = 0; k < n_sel; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                const int g = ref_idx[ku];
                const std::size_t gu = static_cast<std::size_t>(g);
                const std::size_t chu = static_cast<std::size_t>(ch_loc[gu]);
                if (out_gid[ku] != g || out_w[ku] != ref_w[ku] ||
                    out_el[ku] != bf.event_lens.ptr[gu] ||
                    out_seat8[ku] != static_cast<i8>(bf.actor_seat.ptr[gu]) ||
                    out_seat32[ku] != bf.actor_seat.ptr[gu] ||
                    std::memcmp(
                        out_tok.data() + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        out_priv.data() +
                            ku * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                        bf.priv_extra.ptr +
                            gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        out_ev.data() + ku * evu,
                        bf.events_u32.ptr + gu * evu,
                        evu * sizeof(u32)
                    ) != 0 ||
                    std::memcmp(
                        out_desc.data() + ku * 16U,
                        bf.desc_bk.ptr + (gu * 32U + chu) * 16U,
                        16U
                    ) != 0 ||
                    std::memcmp(
                        out_ext.data() + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    ) != 0 ||
                    std::memcmp(
                        out_cf.data() + ku * static_cast<std::size_t>(kTpuCandFeatColsV73),
                        bf.cand_feat.ptr +
                            (gu * 32U + chu) * static_cast<std::size_t>(kTpuCandFeatColsV73),
                        static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
                    ) != 0) {
                    ++tv_mm;
                }
            }
        }

        // Fail-closed guards: capacity overflow & missing/OOB ch_local
        TvCaptureParams tp_all{};
        tp_all.c_tv = 1.0F;
        tp_all.p_calib = 1.0F;
        tp_all.crn_group = 4;
        tp_all.total_lanes = B35;
        tp_all.step_seed = 42ULL;
        tp_all.uniform_train = true;
        TvCaptureOutBufs tiny_bufs = bufs;
        tiny_bufs.capacity = 1;
        const bool cap_ok = expect_throws<std::length_error>(
            [&]() {
                (void)p_fus.select_tv_uniform_into(0, tp_all, tiny_bufs);
            },
            "TEST 35 select_tv_uniform_into tiny capacity"
        );
        TvCaptureOutBufs no_ch_bufs = bufs;
        no_ch_bufs.ch_local = nullptr;
        const bool noch_ok = expect_throws<std::invalid_argument>(
            [&]() {
                (void)p_fus.select_tv_uniform_into(0, tp_all, no_ch_bufs);
            },
            "TEST 35 select_tv_uniform_into missing ch_local"
        );
        std::vector<i32> bad_ch(bu35, 32);
        TvCaptureOutBufs bad_ch_bufs = bufs;
        bad_ch_bufs.ch_local = bad_ch.data();
        const bool oobch_ok = expect_throws<std::out_of_range>(
            [&]() {
                (void)p_fus.select_tv_uniform_into(0, tp_all, bad_ch_bufs);
            },
            "TEST 35 select_tv_uniform_into OOB ch_local"
        );
        if (!cap_ok || !noch_ok || !oobch_ok) {
            ++tv_mm;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
