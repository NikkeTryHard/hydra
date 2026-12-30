
#include "rl_test_support.hpp"

TEST(V72Rl, LeagueSlicePackAndActiveStartBitExact) {
    using namespace hydra3::v72;

    // 1. Verify trailing-slice table geometry for 80/10/10 (205 non-self -> slice [768, 1024))
    //    and 75/12.5/12.5 (256 non-self -> slice [768, 1024)), plus small B=16 -> slice_start=0.
    const auto osm80 = v72_build_league_seat_table(1024, 1, {0U}, true, 0.10F, 74123ULL, 0.80F);
    EXPECT_EQ(v72_league_active_slice_start(osm80, 1024), 768);
    int n_self = 0, n_3v1 = 0, n_2v2 = 0, n_1v3 = 0;
    for (int g = 0; g < 1024; ++g) {
        int opp_s = 0;
        for (int s = 0; s < 4; ++s) {
            const std::uint8_t m =
                osm80[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s)];
            if (g < 768) {
                EXPECT_EQ(m, 255U) << "lane " << g << " seat " << s << " must be pure __self__";
            }
            if (m != 255U) {
                ++opp_s;
            }
        }
        if (opp_s == 0) {
            ++n_self;
        } else if (opp_s == 1) {
            ++n_3v1;
        } else if (opp_s == 2) {
            ++n_2v2;
        } else if (opp_s == 3) {
            ++n_1v3;
        }
    }
    EXPECT_EQ(n_self, 819);
    EXPECT_EQ(n_3v1, 103);
    EXPECT_EQ(n_2v2, 0);
    EXPECT_EQ(n_1v3, 102);

    const auto osm75 = v72_build_league_seat_table(1024, 1, {0U}, true, 0.125F, 74124ULL, 0.75F);
    EXPECT_EQ(v72_league_active_slice_start(osm75, 1024), 768);
    const auto osm16 = v72_build_league_seat_table(16, 1, {0U}, true, 0.10F, 74125ULL, 0.80F);
    EXPECT_EQ(v72_league_active_slice_start(osm16, 16), 0);

    // 2. Verify GPU candidate packer bit-exactness with non-monotonic permuted input offsets
    //    (matching early_compact_desc_evlen_kernel's atomicAdd order), including lc == 0 lanes.
    constexpr int kB = 1024;
    constexpr int kSliceStart = 768;
    constexpr int kSliceLen = 256;
    constexpr int kCfCols = kV73CandFeatCols;

    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(kB), 0U);
    std::vector<int> perm(static_cast<std::size_t>(kB), 0);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(74901U);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<U32> h_off(static_cast<std::size_t>(kB), 0U);
    U32 cur_off = 0U;
    U32 expected_tc_opp = 0U;
    for (int idx = 0; idx < kB; ++idx) {
        const int g = perm[static_cast<std::size_t>(idx)];
        const std::uint8_t lc =
            ((g % 19) == 0) ? 0U : static_cast<std::uint8_t>(1 + ((g * 7) % 14));
        h_lc[static_cast<std::size_t>(g)] = lc;
        h_off[static_cast<std::size_t>(g)] = cur_off;
        cur_off += static_cast<U32>(lc);
        if (g >= kSliceStart) {
            expected_tc_opp += static_cast<U32>(lc);
        }
    }
    const U32 total_cands = cur_off;
    const U32 opp_cap_cands = expected_tc_opp + 64U;

    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(total_cands) * 16U, 0);
    std::vector<std::uint16_t> h_cf(
        static_cast<std::size_t>(total_cands) * static_cast<std::size_t>(kCfCols),
        0U
    );
    for (U32 c = 0U; c < total_cands; ++c) {
        const U32 tag = c * 2654435761U;
        for (int k = 0; k < 16; ++k) {
            h_desc[static_cast<std::size_t>(c) * 16U + static_cast<std::size_t>(k)] =
                static_cast<std::int8_t>(((tag >> (k & 15)) + static_cast<U32>(k * 5)) & 0x7FU);
        }
        for (int k = 0; k < kCfCols; ++k) {
            h_cf
                [static_cast<std::size_t>(c) * static_cast<std::size_t>(kCfCols) +
                 static_cast<std::size_t>(k)] =
                    static_cast<std::uint16_t>((tag + static_cast<U32>(k * 17)) & 0x7FFFU);
        }
    }

    std::int8_t *d_desc_in = nullptr, *d_desc_out = nullptr;
    std::uint16_t *d_cf_in = nullptr, *d_cf_out = nullptr;
    U32 *d_off_in = nullptr, *d_off_out = nullptr, *d_tc_opp = nullptr;
    std::uint8_t* d_lc_in = nullptr;
    ASSERT_EQ(cudaMalloc(&d_desc_in, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cf_in, h_cf.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off_in, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc_in, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc_out, static_cast<std::size_t>(opp_cap_cands) * 16U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(
            &d_cf_out,
            static_cast<std::size_t>(opp_cap_cands) * static_cast<std::size_t>(kCfCols) *
                sizeof(std::uint16_t)
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_off_out, static_cast<std::size_t>(kSliceLen) * sizeof(U32)),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_tc_opp, sizeof(U32)), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(d_desc_in, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_cf_in,
            h_cf.data(),
            h_cf.size() * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off_in, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc_in, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    RlLeagueSlicePackArgs pa{};
    pa.desc_compact_in = d_desc_in;
    pa.cand_feat_in = d_cf_in;
    pa.offsets_in = d_off_in;
    pa.lc_in = d_lc_in;
    pa.opp_desc_out = d_desc_out;
    pa.opp_cand_feat_out = d_cf_out;
    pa.opp_offsets_out = d_off_out;
    pa.d_tc_opp_out = d_tc_opp;
    pa.slice_start = kSliceStart;
    pa.slice_len = kSliceLen;
    pa.opp_cap_cands = opp_cap_cands;
    launch_v72_league_slice_pack_cands(pa, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    U32 h_tc_opp = 0U;
    std::vector<U32> h_off_out(static_cast<std::size_t>(kSliceLen), 0U);
    ASSERT_EQ(cudaMemcpy(&h_tc_opp, d_tc_opp, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(h_tc_opp, expected_tc_opp);
    ASSERT_EQ(
        cudaMemcpy(
            h_off_out.data(),
            d_off_out,
            h_off_out.size() * sizeof(U32),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    std::vector<std::int8_t> h_desc_out(static_cast<std::size_t>(h_tc_opp) * 16U, 0);
    std::vector<std::uint16_t> h_cf_out(
        static_cast<std::size_t>(h_tc_opp) * static_cast<std::size_t>(kCfCols),
        0U
    );
    ASSERT_EQ(
        cudaMemcpy(h_desc_out.data(), d_desc_out, h_desc_out.size(), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_cf_out.data(),
            d_cf_out,
            h_cf_out.size() * sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    std::vector<std::uint8_t> covered(static_cast<std::size_t>(h_tc_opp), 0U);
    for (int sg = 0; sg < kSliceLen; ++sg) {
        const int g = kSliceStart + sg;
        const U32 lc = static_cast<U32>(h_lc[static_cast<std::size_t>(g)]);
        const U32 s0 = h_off[static_cast<std::size_t>(g)];
        const U32 d0 = h_off_out[static_cast<std::size_t>(sg)];
        for (U32 a = 0U; a < lc; ++a) {
            ASSERT_LT(d0 + a, h_tc_opp);
            EXPECT_EQ(covered[static_cast<std::size_t>(d0 + a)], 0U);
            covered[static_cast<std::size_t>(d0 + a)] = 1U;
            for (int k = 0; k < 16; ++k) {
                EXPECT_EQ(
                    h_desc_out
                        [static_cast<std::size_t>(d0 + a) * 16U + static_cast<std::size_t>(k)],
                    h_desc[static_cast<std::size_t>(s0 + a) * 16U + static_cast<std::size_t>(k)]
                );
            }
            for (int k = 0; k < kCfCols; ++k) {
                EXPECT_EQ(
                    h_cf_out
                        [static_cast<std::size_t>(d0 + a) * static_cast<std::size_t>(kCfCols) +
                         static_cast<std::size_t>(k)],
                    h_cf
                        [static_cast<std::size_t>(s0 + a) * static_cast<std::size_t>(kCfCols) +
                         static_cast<std::size_t>(k)]
                );
            }
        }
    }
    for (std::uint8_t v : covered) {
        EXPECT_EQ(v, 1U);
    }

    static_cast<void>(cudaFree(d_desc_in));
    static_cast<void>(cudaFree(d_cf_in));
    static_cast<void>(cudaFree(d_off_in));
    static_cast<void>(cudaFree(d_lc_in));
    static_cast<void>(cudaFree(d_desc_out));
    static_cast<void>(cudaFree(d_cf_out));
    static_cast<void>(cudaFree(d_off_out));
    static_cast<void>(cudaFree(d_tc_opp));
}
