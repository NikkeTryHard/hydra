#include <cstdint>
#include <vector>

#include "v73_wire_ext_cpu_ref.hpp"
#include "v73_wire_ext_helpers.hpp"

void verify_v73_public_state(
    const mahcu::Tables& dev_tables,
    const std::vector<mahcu::State>& h_states,
    const V73CpuRefs& refs
) {
    constexpr int kGames = 10;
    const mahcu::RuleConfig rules{};
    const mahcu::V72EncodeMeta meta{};
    const auto& ref_ext = refs.ext;
    const auto& ref_cf = refs.cf;
    const auto& h_desc_compact = refs.desc_compact;
    const auto& h_offsets = refs.offsets;
    const auto& h_lc = refs.lc;

    // 2. Verify standalone launch_packet_v73_public_state (compact cand_feat + sanitize_s3 row
    // 38 guard)
    {
        DevBuf<mahcu::State> d_st(kGames);
        d_st.copy_from(h_states);
        DevBuf<mahcu::i8> d_desc_c(h_desc_compact.size());
        d_desc_c.copy_from(h_desc_compact);
        DevBuf<std::uint32_t> d_off(kGames);
        d_off.copy_from(h_offsets);
        DevBuf<std::uint8_t> d_lc(kGames);
        d_lc.copy_from(h_lc);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kGames) * 39U * 16U);
        const std::size_t tc = h_desc_compact.size() / 16U;
        DevBuf<mahcu::u16> d_cf_c(tc * 16U);

        // Seed tok_v72 row 38 cols 91..95 with sentinel values to prove sanitize_s3 never touches
        // them!
        std::vector<mahcu::u16> h_tok_sent(
            static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72,
            0U
        );
        for (int g = 0; g < kGames; ++g) {
            const auto base = static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72;
            h_tok_sent[base + 19U * 128U + 95U] = f_to_bf(1.0F);
            h_tok_sent[base + 32U * 128U + 95U] = f_to_bf(1.0F);
            for (int c = 91; c <= 95; ++c) {
                h_tok_sent[base + 38U * 128U + static_cast<std::size_t>(c)] =
                    f_to_bf(0.125F * static_cast<float>(c - 90));
            }
        }
        DevBuf<mahcu::u16> d_tok_sent(h_tok_sent.size());
        d_tok_sent.copy_from(h_tok_sent);

        mahcu::cuda_detail::PacketV73Config v73cfg{};
        v73cfg.games = kGames;
        v73cfg.max_events = mahcu::kMaxEventsV73;
        v73cfg.enable_s3_equiv = true;
        v73cfg.emit_reading_targets = false;
        v73cfg.rules = rules;
        v73cfg.meta = meta;
        v73cfg.tables = dev_tables;

        mahcu::cuda_detail::PacketV73Views v73v{};
        v73v.tok_v72_pub_bf16 = d_tok_sent.ptr;
        v73v.desc_i8 = d_desc_c.ptr;
        v73v.offsets = d_off.ptr;
        v73v.legal_count = d_lc.ptr;
        v73v.out_tok_ext_bf16 = d_ext.ptr;
        v73v.out_cand_feat_bf16 = d_cf_c.ptr;

        mahcu::cuda_detail::launch_packet_v73_public_state(d_st.ptr, v73cfg, v73v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_tok_s = d_tok_sent.copy_to();
        const auto got_ext_s = d_ext.copy_to();
        const auto got_cf_c = d_cf_c.copy_to();

        for (int g = 0; g < kGames; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const auto base = gu * mahcu::kTokenFloatsV72;
            EXPECT_EQ(got_tok_s[base + 19U * 128U + 95U], 0U);
            EXPECT_EQ(got_tok_s[base + 32U * 128U + 95U], f_to_bf(1.0F));
            for (int c = 91; c <= 95; ++c) {
                EXPECT_EQ(
                    got_tok_s[base + 38U * 128U + static_cast<std::size_t>(c)],
                    f_to_bf(0.125F * static_cast<float>(c - 90))
                ) << "row 38 untouched g="
                  << g << " c=" << c;
            }
            for (std::size_t i = 0U; i < 39U * 16U; ++i) {
                EXPECT_NEAR(
                    bf_to_f(got_ext_s[gu * 39U * 16U + i]),
                    bf_to_f(ref_ext[gu][i]),
                    1.0e-2F
                ) << "state tok_ext g="
                  << g << " i=" << i;
            }
            const std::size_t off = h_offsets[gu];
            const int lc = static_cast<int>(h_lc[gu]);
            for (int k = 0; k < lc; ++k) {
                const int act_id =
                    static_cast<int>(h_desc_compact[(off + static_cast<std::size_t>(k)) * 16U]);
                for (int c = 0; c < 16; ++c) {
                    const float gv = bf_to_f(
                        got_cf_c
                            [(off + static_cast<std::size_t>(k)) * 16U +
                             static_cast<std::size_t>(c)]
                    );
                    const float rv = bf_to_f(ref_cf[gu][static_cast<std::size_t>(act_id * 16 + c)]);
                    EXPECT_NEAR(gv, rv, 1.0e-2F)
                        << "compact cand_feat g=" << g << " k=" << k << " c=" << c;
                }
            }
        }
    }
}
