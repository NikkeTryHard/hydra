#include <cstddef>
#include <cstdint>
#include <vector>

#include "v73_wire_ext_cpu_ref.hpp"
#include "v73_wire_ext_helpers.hpp"

void verify_v73_s3_equivariance(
    const mahcu::TableSet& ts,
    const std::vector<mahcu::State>& h_states
) {
    const mahcu::EngineConfig ecfg{};

    // 3. Exact 0.0F S_3 equivariance across ALL 6 suit permutations on Game 6 (claim + red5) &
    // Game 7 (Trap #4)!
    {
        constexpr int kBaseGames = 2;
        constexpr int kTotalPerms = kBaseGames * 6;
        std::vector<mahcu::State> p_states(kTotalPerms);
        const mahcu::State base_pair[kBaseGames] = {h_states[6], h_states[7]};
        for (int bi = 0; bi < kBaseGames; ++bi) {
            for (int pi = 0; pi < 6; ++pi) {
                p_states[static_cast<std::size_t>(bi * 6 + pi)] =
                    permute_state_s3(base_pair[bi], mahcu::kS3SuitPerm[pi]);
            }
        }

        mahcu::CudaBatch batch(ts.view, ecfg, kTotalPerms, 73006ULL, false);
        batch.upload_states_async(p_states.data(), kTotalPerms, nullptr);
        DevBuf<mahcu::u16> d_t71(static_cast<std::size_t>(kTotalPerms) * mahcu::kTokenFloatsV71);
        DevBuf<mahcu::u16> d_t72(static_cast<std::size_t>(kTotalPerms) * mahcu::kTokenFloatsV72);
        DevBuf<mahcu::i8> d_desc(static_cast<std::size_t>(kTotalPerms) * 125U * 16U);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kTotalPerms) * 39U * 16U);
        DevBuf<mahcu::u16> d_cf(static_cast<std::size_t>(kTotalPerms) * 125U * 16U);
        DevBuf<float> d_ropp(static_cast<std::size_t>(kTotalPerms) * 3U * 8U);
        DevBuf<float> d_rtile(static_cast<std::size_t>(kTotalPerms) * 34U * 3U);

        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_t71.ptr;
        pv.desc_i8 = d_desc.ptr;
        pv.tok_v72_pub_bf16 = d_t72.ptr;
        pv.tok_ext_bf16 = d_ext.ptr;
        pv.cand_feat_bf16 = d_cf.ptr;
        pv.reading_opp_f32 = d_ropp.ptr;
        pv.reading_tile_f32 = d_rtile.ptr;
        pv.max_events = mahcu::kMaxEventsV73;
        pv.enable_s3_equiv = true;

        batch.encode_packet_v72_dense_async(pv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto t72 = d_t72.copy_to();
        const auto ext = d_ext.copy_to();
        const auto cf = d_cf.copy_to();
        const auto ropp = d_ropp.copy_to();
        const auto rtile = d_rtile.copy_to();

        for (int bi = 0; bi < kBaseGames; ++bi) {
            const auto g0 = static_cast<std::size_t>(bi * 6);
            for (int pi = 1; pi < 6; ++pi) {
                const auto gp = static_cast<std::size_t>(bi * 6 + pi);
                const int* perm = mahcu::kS3SuitPerm[pi];
                for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
                    const int pr = (r < 27) ? perm_face34(r, perm) : r;
                    for (int c = 0; c < mahcu::kTokenWidthV72; ++c) {
                        const float v0 = bf_to_f(
                            t72[g0 * mahcu::kTokenFloatsV72 + static_cast<std::size_t>(r * 128 + c)]
                        );
                        const float vp = bf_to_f(
                            t72[gp * mahcu::kTokenFloatsV72 +
                                static_cast<std::size_t>(pr * 128 + c)]
                        );
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 tok_pub drift bi=" << bi << " pi=" << pi
                                                << " r=" << r << " c=" << c;
                    }
                    for (int c = 0; c < 16; ++c) {
                        const float v0 =
                            bf_to_f(ext[g0 * 39U * 16U + static_cast<std::size_t>(r * 16 + c)]);
                        const float vp =
                            bf_to_f(ext[gp * 39U * 16U + static_cast<std::size_t>(pr * 16 + c)]);
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 tok_ext drift bi=" << bi << " pi=" << pi
                                                << " r=" << r << " c=" << c;
                    }
                }
                for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
                    const int pact = perm_action_id(act, perm);
                    for (int c = 0; c < 16; ++c) {
                        const float v0 =
                            bf_to_f(cf[g0 * 125U * 16U + static_cast<std::size_t>(act * 16 + c)]);
                        const float vp =
                            bf_to_f(cf[gp * 125U * 16U + static_cast<std::size_t>(pact * 16 + c)]);
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 cand_feat drift bi=" << bi << " pi=" << pi
                                                << " act=" << act << " c=" << c;
                    }
                }
                for (std::size_t i = 0U; i < 3U * 8U; ++i) {
                    EXPECT_FLOAT_EQ(ropp[gp * 3U * 8U + i], ropp[g0 * 3U * 8U + i])
                        << "S3 reading_opp drift bi=" << bi << " pi=" << pi << " i=" << i;
                }
                for (int f = 0; f < 34; ++f) {
                    const int pf = perm_face34(f, perm);
                    for (int c = 0; c < 3; ++c) {
                        EXPECT_FLOAT_EQ(
                            rtile[gp * 34U * 3U + static_cast<std::size_t>(pf * 3 + c)],
                            rtile[g0 * 34U * 3U + static_cast<std::size_t>(f * 3 + c)]
                        ) << "S3 reading_tile drift bi="
                          << bi << " pi=" << pi << " f=" << f << " c=" << c;
                    }
                }
            }
        }
    }
}
