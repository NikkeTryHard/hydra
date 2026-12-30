#include <cmath>
#include <cstdint>
#include <vector>

#include "v73_wire_ext_cpu_ref.hpp"
#include "v73_wire_ext_helpers.hpp"

void verify_v73_dense_packet(
    const mahcu::TableSet& ts,
    const std::vector<mahcu::State>& h_states,
    const V73CpuRefs& refs
) {
    constexpr int kGames = 10;
    const mahcu::EngineConfig ecfg{};
    const auto& ref_tok72 = refs.tok72;
    const auto& ref_ext = refs.ext;
    const auto& ref_cf = refs.cf;
    const auto& ref_ropp = refs.ropp;
    const auto& ref_rtile = refs.rtile;
    const auto& ref_ev96 = refs.ev96;
    const auto& ref_ev_len = refs.ev_len;

    // 1. Verify CudaBatch::encode_packet_v72_dense_async (wire v7, max_events=96,
    // enable_s3_equiv=true)
    {
        mahcu::CudaBatch batch(ts.view, ecfg, kGames, 73001ULL, false);
        batch.upload_states_async(h_states.data(), kGames, nullptr);

        DevBuf<mahcu::u16> d_t71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
        DevBuf<mahcu::u16> d_t72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
        DevBuf<mahcu::u16> d_priv(static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72);
        DevBuf<mahcu::i8> d_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<mahcu::u32> d_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV73);
        DevBuf<mahcu::i32> d_evl(kGames);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kGames) * 39U * 16U);
        DevBuf<mahcu::u16> d_cf(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<float> d_ropp(static_cast<std::size_t>(kGames) * 3U * 8U);
        DevBuf<float> d_rtile(static_cast<std::size_t>(kGames) * 34U * 3U);

        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_t71.ptr;
        pv.desc_i8 = d_desc.ptr;
        pv.tok_v72_pub_bf16 = d_t72.ptr;
        pv.tok_v72_priv_bf16 = d_priv.ptr;
        pv.events_u32 = d_ev.ptr;
        pv.event_lens = d_evl.ptr;
        pv.tok_ext_bf16 = d_ext.ptr;
        pv.cand_feat_bf16 = d_cf.ptr;
        pv.reading_opp_f32 = d_ropp.ptr;
        pv.reading_tile_f32 = d_rtile.ptr;
        pv.max_events = mahcu::kMaxEventsV73;
        pv.enable_s3_equiv = true;

        batch.encode_packet_v72_dense_async(pv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_t72 = d_t72.copy_to();
        const auto got_priv = d_priv.copy_to();
        const auto got_ev = d_ev.copy_to();
        const auto got_evl = d_evl.copy_to();
        const auto got_ext = d_ext.copy_to();
        const auto got_cf = d_cf.copy_to();
        const auto got_ropp = d_ropp.copy_to();
        const auto got_rtile = d_rtile.copy_to();

        // Game 8 MUST retain > 72 events (83 = 1 dora + 82 discards)!
        EXPECT_EQ(got_evl[8], 83);

        for (int g = 0; g < kGames; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            EXPECT_EQ(got_evl[gu], ref_ev_len[gu]) << "ev_len g=" << g;
            for (int e = 0; e < mahcu::kMaxEventsV73; ++e) {
                EXPECT_EQ(
                    got_ev[gu * mahcu::kMaxEventsV73 + static_cast<std::size_t>(e)],
                    ref_ev96[gu][static_cast<std::size_t>(e)]
                ) << "ev96 g="
                  << g << " e=" << e;
            }
            for (int i = 0; i < mahcu::kTokenFloatsV72; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const float gv = bf_to_f(got_t72[gu * mahcu::kTokenFloatsV72 + iu]);
                const float rv = bf_to_f(ref_tok72[gu][iu]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F) << "tok72_s3 g=" << g << " i=" << i;
                // PrivQ cols 0..127 must inherit S3-C sanitized tok_pub bit-exact!
                const int row = i / mahcu::kTokenWidthV72;
                const int col = i % mahcu::kTokenWidthV72;
                EXPECT_EQ(
                    got_priv
                        [gu * mahcu::kPrivTokenFloatsV72 +
                         static_cast<std::size_t>(row * mahcu::kPrivTokenWidthV72 + col)],
                    got_t72[gu * mahcu::kTokenFloatsV72 + iu]
                ) << "priv s3 copy g="
                  << g << " r=" << row << " c=" << col;
            }
            for (std::size_t i = 0U; i < 39U * 16U; ++i) {
                const float gv = bf_to_f(got_ext[gu * 39U * 16U + i]);
                const float rv = bf_to_f(ref_ext[gu][i]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F)
                    << "tok_ext g=" << g << " r=" << (i / 16U) << " c=" << (i % 16U);
            }
            for (std::size_t i = 0U; i < 125U * 16U; ++i) {
                const float gv = bf_to_f(got_cf[gu * 125U * 16U + i]);
                const float rv = bf_to_f(ref_cf[gu][i]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F)
                    << "cand_feat g=" << g << " a=" << (i / 16U) << " c=" << (i % 16U);
            }
            for (int o = 0; o < 3; ++o) {
                float oh_sum = 0.0F;
                for (int c = 0; c < 8; ++c) {
                    const float gv = got_ropp
                        [(gu * 3U + static_cast<std::size_t>(o)) * 8U +
                         static_cast<std::size_t>(c)];
                    const float rv = ref_ropp[gu][static_cast<std::size_t>(o * 8 + c)];
                    ASSERT_TRUE(std::isfinite(gv));
                    EXPECT_NEAR(gv, rv, 1.0e-2F) << "ropp g=" << g << " o=" << o << " c=" << c;
                    if (c >= 1 && c <= 4) {
                        oh_sum += gv;
                    }
                }
                EXPECT_NEAR(oh_sum, 1.0F, 1.0e-5F) << "ropp shanten one-hot g=" << g << " o=" << o;
            }
            for (std::size_t i = 0U; i < 34U * 3U; ++i) {
                const float gv = got_rtile[gu * 34U * 3U + i];
                const float rv = ref_rtile[gu][i];
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F) << "rtile g=" << g << " i=" << i;
            }
        }

        // Semantic assertions:
        // - Game 4 (disconnected simples): clamped tanyao distance > 0 => tok_ext[34, 1] < 1.0!
        EXPECT_LT(bf_to_f(got_ext[4U * 39U * 16U + 34U * 16U + 1U]), 0.95F);
        // - Game 6 (13-tile claim turn target=5): offered target delta=+1 populated in tok_ext[5,
        // 14]!
        EXPECT_GT(bf_to_f(got_ext[6U * 39U * 16U + 5U * 16U + 14U]), 0.0F);
        // - Game 7 (S3-C sanitizer): suited col 95 == 0, Hatsu row 32 col 95 == 1.0,
        //   seat 1 honor meld col 66 == 1.0, seat 2 suited meld col 66 == 0.5!
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 19U * 128U + 95U]), 0.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 32U * 128U + 95U]), 1.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 35U * 128U + 66U]), 1.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 36U * 128U + 66U]), 0.5F);
    }
}
