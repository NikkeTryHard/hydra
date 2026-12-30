
#include "blocks_test_support.hpp"

TEST(V72Blocks, EventGruT96LengthBucketedGh200Parity) {
    using namespace hydra3::v72;
    constexpr int kB = 27;
    constexpr int kT = 96;
    constexpr int kD = 128;
    constexpr int kK = 5;

    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);

    std::mt19937 rng(20261222);
    std::normal_distribution<float> nd(0.0F, 0.2F);
    auto mk_f = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };

    const std::vector<std::int32_t> lens_pat = {0, 96, 12, 72, 95, 3, 48, 85, 1, 64, 96, 27};
    std::vector<std::int32_t> h_lens(kB);
    std::vector<std::uint32_t> h_ev(static_cast<std::size_t>(kB) * kT, 0U);
    for (int b = 0; b < kB; ++b) {
        h_lens[static_cast<std::size_t>(b)] =
            lens_pat[static_cast<std::size_t>(b) % lens_pat.size()];
        for (int t = 0; t < h_lens[static_cast<std::size_t>(b)]; ++t) {
            const std::uint32_t seat = static_cast<std::uint32_t>((b + t) & 3);
            const std::uint32_t kind = static_cast<std::uint32_t>(1 + ((b * 3 + t) % 8));
            const std::uint32_t t37 = static_cast<std::uint32_t>((b * 7 + t * 5) % 37);
            const std::uint32_t pr = static_cast<std::uint32_t>((t > 40) ? 1 : 0);
            const std::uint32_t tb = static_cast<std::uint32_t>(t / 12);
            h_ev[static_cast<std::size_t>(b * kT + t)] =
                seat | (kind << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U);
        }
    }

    DevBuf<std::uint32_t> d_ev(h_ev.size());
    DevBuf<std::int32_t> d_lens(kB);
    d_ev.copy_from(h_ev);
    d_lens.copy_from(h_lens);

    DevBuf<float> d_emb(static_cast<std::size_t>(kEventEmbTotalRows) * kD);
    DevBuf<float> d_dw1w(static_cast<std::size_t>(kK) * kD), d_dw1b(kD);
    DevBuf<float> d_dw2w(static_cast<std::size_t>(kK) * kD), d_dw2b(kD);
    DevBuf<float> d_wx(static_cast<std::size_t>(kD) * 3U * kD),
        d_wh(static_cast<std::size_t>(kD) * 3U * kD);
    DevBuf<float> d_bx(3U * kD), d_bh(3U * kD);
    d_emb.copy_from(mk_f(d_emb.n));
    d_dw1w.copy_from(mk_f(d_dw1w.n));
    d_dw1b.copy_from(mk_f(d_dw1b.n));
    d_dw2w.copy_from(mk_f(d_dw2w.n));
    d_dw2b.copy_from(mk_f(d_dw2b.n));
    d_wx.copy_from(mk_f(d_wx.n));
    d_wh.copy_from(mk_f(d_wh.n));
    d_bx.copy_from(mk_f(d_bx.n));
    d_bh.copy_from(mk_f(d_bh.n));
    EventGruWeights w{
        d_emb.ptr,
        d_dw1w.ptr,
        d_dw1b.ptr,
        d_dw2w.ptr,
        d_dw2b.ptr,
        d_wx.ptr,
        d_wh.ptr,
        d_bx.ptr,
        d_bh.ptr
    };

    const EventGruConfig cfg{kB, kT, kD, kK, false, kT};
    const std::size_t ws_n = v72_event_gru_workspace_floats(cfg, true);
    const std::size_t out_n = static_cast<std::size_t>(kB) * 39U * 2U * kD;
    const std::size_t tbd = static_cast<std::size_t>(kT) * kB * kD;
    DevBuf<float> d_dout(out_n);
    d_dout.copy_from(mk_f(out_n));

    auto run_pair = [&](bool use_gh,
                        std::vector<float>& out_tok,
                        std::vector<float>& g_emb,
                        std::vector<float>& g_wx,
                        std::vector<float>& g_wh,
                        std::vector<float>& g_bx,
                        std::vector<float>& g_bh,
                        std::vector<std::int32_t>* perm_out) {
        DevBuf<float> d_ws(ws_n), d_out(out_n), d_cx0(tbd), d_cc1(tbd), d_cc2(tbd), d_ch(tbd),
            d_cg(3U * tbd);
        DevBuf<float> ge(d_emb.n), gd1w(d_dw1w.n), gd1b(kD), gd2w(d_dw2w.n), gd2b(kD), gwx(d_wx.n),
            gwh(d_wh.n), gbx(3U * kD), gbh(3U * kD);
        EventGruWorkspace ws = bind_event_gru_workspace(d_ws.ptr, cfg, true);
        EventGruFwdViews fv{
            d_ev.ptr,
            d_lens.ptr,
            d_out.ptr,
            d_cx0.ptr,
            d_cc1.ptr,
            d_cc2.ptr,
            d_ch.ptr,
            d_cg.ptr
        };
        EventGruGradViews gv{
            d_ev.ptr,
            d_lens.ptr,
            d_dout.ptr,
            d_cx0.ptr,
            d_cc1.ptr,
            d_cc2.ptr,
            d_ch.ptr,
            d_cg.ptr,
            ge.ptr,
            gd1w.ptr,
            gd1b.ptr,
            gd2w.ptr,
            gd2b.ptr,
            gwx.ptr,
            gwh.ptr,
            gbx.ptr,
            gbh.ptr
        };
        if (use_gh) {
            gh200::launch_v72_event_gru_fwd_gh200(cublas, cfg, w, fv, ws, nullptr);
            if (perm_out != nullptr) {
                perm_out->resize(kB);
                ASSERT_EQ(
                    cudaMemcpy(
                        perm_out->data(),
                        ws.len_perm,
                        static_cast<std::size_t>(kB) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
            }
            gh200::launch_v72_event_gru_bwd_gh200(cublas, cfg, w, gv, ws, nullptr);
        } else {
            launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
            launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        out_tok = d_out.copy_to();
        g_emb = ge.copy_to();
        g_wx = gwx.copy_to();
        g_wh = gwh.copy_to();
        g_bx = gbx.copy_to();
        g_bh = gbh.copy_to();
    };

    std::vector<float> ref_out, ref_emb, ref_wx, ref_wh, ref_bx, ref_bh;
    std::vector<float> gh_out, gh_emb, gh_wx, gh_wh, gh_bx, gh_bh;
    std::vector<std::int32_t> perm;
    run_pair(false, ref_out, ref_emb, ref_wx, ref_wh, ref_bx, ref_bh, nullptr);
    run_pair(true, gh_out, gh_emb, gh_wx, gh_wh, gh_bx, gh_bh, &perm);

    // Verify len_perm is a valid descending length-bucketed permutation of [0..kB-1].
    ASSERT_EQ(perm.size(), static_cast<std::size_t>(kB));
    std::vector<int> seen(kB, 0);
    for (int i = 0; i < kB; ++i) {
        ASSERT_GE(perm[static_cast<std::size_t>(i)], 0);
        ASSERT_LT(perm[static_cast<std::size_t>(i)], kB);
        seen[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])] += 1;
        if (i > 0) {
            EXPECT_GE(
                h_lens[static_cast<std::size_t>(perm[static_cast<std::size_t>(i - 1)])],
                h_lens[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])]
            );
        }
    }
    for (int b = 0; b < kB; ++b) {
        EXPECT_EQ(seen[static_cast<std::size_t>(b)], 1);
    }

    EXPECT_LT(rel_l2_f32(gh_out, ref_out), 2.0e-2);
    EXPECT_LT(rel_l2_f32(gh_emb, ref_emb), 2.5e-2);
    EXPECT_LT(rel_l2_f32(gh_wx, ref_wx), 2.5e-2);
    EXPECT_LT(rel_l2_f32(gh_wh, ref_wh), 2.5e-2);
    EXPECT_LT(rel_l2_f32(gh_bx, ref_bx), 2.5e-2);
    EXPECT_LT(rel_l2_f32(gh_bh, ref_bh), 2.5e-2);

    ASSERT_EQ(cublasDestroy(cublas), CUBLAS_STATUS_SUCCESS);
}
