
#include "rl_batched_tv_verify.hpp"
#include "rl_test_support.hpp"

void verify_rl_batched_uint4_tv_roundtrip(
    const hydra3::v72::detail::V72TerminalCriticRing& ring_leg,
    const hydra3::v72::detail::V72TerminalCriticRing& ring_bat
) {
    using namespace hydra3::v72;
    using namespace hydra3::v72::detail;
    constexpr int kB = 32;
    constexpr int kMaxEv = kV73MaxEvents;
    constexpr int kPrivF = kV72PrivWireFloats;
    constexpr int kExtF = kV72SeqLen * kV73TokExtCols;
    constexpr int kCfF = kV73CandFeatCols;

    auto read_u32 = [](const U32* p) {
        U32 v = 0U;
        EXPECT_EQ(cudaMemcpy(&v, p, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
        return v;
    };
    auto read_i32 = [](const int* p) {
        int v = 0;
        EXPECT_EQ(cudaMemcpy(&v, p, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
        return v;
    };

    const U32 w_leg = read_u32(ring_leg.d_write_cursor);
    const U32 w_bat = read_u32(ring_bat.d_write_cursor);
    const U32 c_leg = read_u32(ring_leg.d_calib_cursor);
    const U32 c_bat = read_u32(ring_bat.d_calib_cursor);
    EXPECT_GT(w_leg, 20U);
    EXPECT_GT(c_leg, 4U);
    EXPECT_EQ(w_bat, w_leg);
    EXPECT_EQ(c_bat, c_leg);
    EXPECT_EQ(read_u32(ring_bat.d_gen_verified), read_u32(ring_leg.d_gen_verified));
    EXPECT_EQ(read_u32(ring_leg.d_pend_overflow), 0U);
    EXPECT_EQ(read_u32(ring_bat.d_pend_overflow), 0U);
    EXPECT_EQ(read_i32(ring_bat.d_train_free_top), read_i32(ring_leg.d_train_free_top));
    EXPECT_EQ(read_i32(ring_bat.d_calib_free_top), read_i32(ring_leg.d_calib_free_top));

    struct RingRow {
        std::uint16_t key0 = 0U;
        std::uint16_t key1 = 0U;
        std::vector<std::uint16_t> tok;
        std::vector<std::uint16_t> ext;
        std::vector<U32> ev;
        std::int32_t evl = 0;
        std::vector<std::int8_t> desc;
        std::vector<std::uint16_t> cf;
        std::vector<std::uint8_t> rk4;
        float hero_u = 0.0F;
        float lam = 0.0F;
    };

    auto dump_ring = [&](const V72TerminalCriticRing& r, bool is_calib, U32 count) {
        const std::size_t n = std::min<std::size_t>(
            static_cast<std::size_t>(count),
            static_cast<std::size_t>(is_calib ? r.calib_cap : r.cap)
        );
        std::vector<std::uint16_t> tok(n * static_cast<std::size_t>(kPrivF));
        std::vector<std::uint16_t> ext(n * static_cast<std::size_t>(kExtF));
        std::vector<U32> ev(n * static_cast<std::size_t>(kMaxEv));
        std::vector<std::int32_t> evl(n);
        std::vector<std::int8_t> desc(n * 16U);
        std::vector<std::uint16_t> cf(n * static_cast<std::size_t>(kCfF));
        std::vector<std::uint8_t> rk4(n * 4U);
        std::vector<float> hu(n), lm(n);
        EXPECT_EQ(
            cudaMemcpy(
                tok.data(),
                is_calib ? r.calib_tok_priv : r.ring_tok_priv,
                tok.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                ext.data(),
                is_calib ? r.calib_tok_ext : r.ring_tok_ext,
                ext.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                ev.data(),
                is_calib ? r.calib_events : r.ring_events,
                ev.size() * sizeof(U32),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                evl.data(),
                is_calib ? r.calib_event_lens : r.ring_event_lens,
                evl.size() * sizeof(std::int32_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                desc.data(),
                is_calib ? r.calib_desc16 : r.ring_desc16,
                desc.size(),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                cf.data(),
                is_calib ? r.calib_cand_feat16 : r.ring_cand_feat16,
                cf.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                rk4.data(),
                is_calib ? r.calib_rank4_rel : r.ring_rank4_rel,
                rk4.size(),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                hu.data(),
                is_calib ? r.calib_hero_u : r.ring_hero_u,
                hu.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                lm.data(),
                is_calib ? r.calib_lambda : r.ring_lambda,
                lm.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        std::vector<RingRow> rows(n);
        for (std::size_t i = 0U; i < n; ++i) {
            rows[i].tok.assign(
                tok.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kPrivF)),
                tok.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kPrivF))
            );
            rows[i].key0 = rows[i].tok[0];
            rows[i].key1 = rows[i].tok[1];
            rows[i].ext.assign(
                ext.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kExtF)),
                ext.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kExtF))
            );
            rows[i].ev.assign(
                ev.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kMaxEv)),
                ev.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kMaxEv))
            );
            rows[i].evl = evl[i];
            rows[i].desc.assign(
                desc.begin() + static_cast<std::ptrdiff_t>(i * 16U),
                desc.begin() + static_cast<std::ptrdiff_t>((i + 1U) * 16U)
            );
            rows[i].cf.assign(
                cf.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kCfF)),
                cf.begin() + static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kCfF))
            );
            rows[i].rk4.assign(
                rk4.begin() + static_cast<std::ptrdiff_t>(i * 4U),
                rk4.begin() + static_cast<std::ptrdiff_t>((i + 1U) * 4U)
            );
            rows[i].hero_u = hu[i];
            rows[i].lam = lm[i];
        }
        std::sort(rows.begin(), rows.end(), [](const RingRow& a, const RingRow& b) {
            return std::tie(a.key0, a.key1) < std::tie(b.key0, b.key1);
        });
        return rows;
    };

    auto check_rows = [](const std::vector<RingRow>& leg, const std::vector<RingRow>& bat) {
        ASSERT_EQ(bat.size(), leg.size());
        for (std::size_t i = 0U; i < leg.size(); ++i) {
            EXPECT_EQ(bat[i].tok, leg[i].tok) << "tok mismatch row " << i;
            EXPECT_EQ(bat[i].ext, leg[i].ext) << "ext mismatch row " << i;
            EXPECT_EQ(bat[i].ev, leg[i].ev) << "ev mismatch row " << i;
            EXPECT_EQ(bat[i].evl, leg[i].evl) << "evl mismatch row " << i;
            EXPECT_EQ(bat[i].desc, leg[i].desc) << "desc mismatch row " << i;
            EXPECT_EQ(bat[i].cf, leg[i].cf) << "cf mismatch row " << i;
            EXPECT_EQ(bat[i].rk4, leg[i].rk4) << "rk4 mismatch row " << i;
            EXPECT_FLOAT_EQ(bat[i].hero_u, leg[i].hero_u) << "hero_u mismatch row " << i;
            EXPECT_FLOAT_EQ(bat[i].lam, leg[i].lam) << "lam mismatch row " << i;
        }
    };

    // Only compare full multiset if ring did not wrap (< cap); guaranteed for kRingCap=128 here.
    ASSERT_LE(w_leg, static_cast<U32>(ring_leg.cap));
    ASSERT_LE(c_leg, static_cast<U32>(ring_leg.calib_cap));
    check_rows(dump_ring(ring_leg, false, w_leg), dump_ring(ring_bat, false, w_bat));
    check_rows(dump_ring(ring_leg, true, c_leg), dump_ring(ring_bat, true, c_bat));

    // Also verify surviving per-lane pending lists match bit-for-bit after Gen 2!
    // Copy only live linked-list nodes (avoid reading unallocated pend slots under initcheck).
    auto dump_lane_pend_keys = [&](const V72TerminalCriticRing& r) {
        std::vector<int> head(static_cast<std::size_t>(kB), -1);
        std::vector<int> next(static_cast<std::size_t>(r.pend_cap), -1);
        EXPECT_EQ(
            cudaMemcpy(head.data(), r.pend_head, head.size() * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(next.data(), r.pend_next, next.size() * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        std::vector<std::vector<std::tuple<std::uint16_t, std::uint16_t, std::uint8_t>>> out(
            static_cast<std::size_t>(kB)
        );
        for (int g = 0; g < kB; ++g) {
            auto& v = out[static_cast<std::size_t>(g)];
            int guard = 0;
            for (int cur = head[static_cast<std::size_t>(g)];
                 cur >= 0 && cur < r.pend_cap && guard < r.pend_cap;
                 cur = next[static_cast<std::size_t>(cur)], ++guard) {
                std::uint16_t keys2[2]{0U, 0U};
                std::uint8_t seat_v = 0U;
                const std::size_t off =
                    static_cast<std::size_t>(cur) * static_cast<std::size_t>(kPrivF);
                EXPECT_EQ(
                    cudaMemcpy(
                        keys2,
                        r.pend_tok_priv + off,
                        2U * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                EXPECT_EQ(
                    cudaMemcpy(
                        &seat_v,
                        r.pend_seat + static_cast<std::size_t>(cur),
                        sizeof(std::uint8_t),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                v.emplace_back(keys2[0], keys2[1], seat_v);
            }
            std::sort(v.begin(), v.end());
        }
        return out;
    };
    EXPECT_EQ(dump_lane_pend_keys(ring_bat), dump_lane_pend_keys(ring_leg));
}
