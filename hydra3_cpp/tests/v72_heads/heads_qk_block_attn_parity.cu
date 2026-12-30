#include "heads_test_support.hpp"

TEST(V72Heads, QkRmsNormExactFp64ParityAndSlotIsolation) {
    std::mt19937 rng(72101);
    constexpr Sz R = 39U * 3U;
    constexpr Sz H = 10U;
    constexpr Sz D = 64U;
    constexpr Sz W = H * D;
    constexpr float kEps = 1.0e-6F;

    const auto qgkv = rand_bf16(R * 4U * W, rng, 0.7F);
    const auto gq = rand_bf16(W, rng, 1.0F);
    const auto gk = rand_bf16(W, rng, 1.0F);
    const auto dq_in = rand_bf16(R * W, rng, 0.5F);
    const auto dk_in = rand_bf16(R * W, rng, 0.5F);
    const auto dqgkv_init = rand_bf16(R * 4U * W, rng, 0.4F);

    DevBuf<Bf16> d_qgkv(qgkv.size()), d_gq(W), d_gk(W), d_qn(R * W), d_kn(R * W);
    DevBuf<Bf16> d_dqn(dq_in.size()), d_dkn(dk_in.size()), d_dqgkv(dqgkv_init.size());
    DevBuf<float> d_rq(R * H), d_rk(R * H), d_dgq(W), d_dgk(W);
    d_qgkv.upload(qgkv);
    d_gq.upload(gq);
    d_gk.upload(gk);
    d_dqn.upload(dq_in);
    d_dkn.upload(dk_in);
    d_dqgkv.upload(dqgkv_init);

    QkRmsNormV72Config cfg{static_cast<int>(R), static_cast<int>(H), static_cast<int>(D), kEps};
    launch_v72_qk_rmsnorm_fwd(
        cfg,
        {d_qgkv.get(), d_gq.get(), d_gk.get(), d_qn.get(), d_kn.get(), d_rq.get(), d_rk.get()},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        cfg,
        {d_dqn.get(),
         d_dkn.get(),
         d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         d_rq.get(),
         d_rk.get(),
         d_dqgkv.get(),
         d_dgq.get(),
         d_dgk.get()},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto qgkv_d = to_f64(qgkv);
    const auto gq_d = to_f64(gq);
    const auto gk_d = to_f64(gk);
    const auto dqn_d = to_f64(dq_in);
    const auto dkn_d = to_f64(dk_in);

    std::vector<double> ref_qn(R * W, 0.0), ref_kn(R * W, 0.0);
    std::vector<double> ref_dqgkv = to_f64(dqgkv_init);
    std::vector<double> ref_dgq(W, 0.0), ref_dgk(W, 0.0);

    for (Sz r = 0U; r < R; ++r) {
        for (Sz is_k = 0U; is_k < 2U; ++is_k) {
            const auto& gv = (is_k != 0U) ? gk_d : gq_d;
            const auto& dyv = (is_k != 0U) ? dkn_d : dqn_d;
            auto& yref = (is_k != 0U) ? ref_kn : ref_qn;
            auto& dgref = (is_k != 0U) ? ref_dgk : ref_dgq;
            const Sz slot_off = (is_k != 0U) ? (2U * W) : 0U;
            for (Sz h = 0U; h < H; ++h) {
                double ss = 0.0;
                for (Sz d = 0U; d < D; ++d) {
                    const double x = qgkv_d[r * 4U * W + slot_off + h * D + d];
                    ss += x * x;
                }
                const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(D) + kEps);
                double dot = 0.0;
                for (Sz d = 0U; d < D; ++d) {
                    const Sz c = h * D + d;
                    const double x = qgkv_d[r * 4U * W + slot_off + c];
                    yref[r * W + c] = x * rstd * gv[c];
                    const double dy = dyv[r * W + c];
                    dgref[c] += dy * x * rstd;
                    dot += dy * gv[c] * x;
                }
                const double coeff = dot * rstd * rstd / static_cast<double>(D);
                for (Sz d = 0U; d < D; ++d) {
                    const Sz c = h * D + d;
                    const double x = qgkv_d[r * 4U * W + slot_off + c];
                    const double dy = dyv[r * W + c];
                    ref_dqgkv[r * 4U * W + slot_off + c] = rstd * (dy * gv[c] - x * coeff);
                }
            }
        }
    }

    const auto got_dgq_f = d_dgq.download();
    const auto got_dgk_f = d_dgk.download();
    EXPECT_LT(rel_l2(to_f64(d_qn.download()), ref_qn), 5.0e-3);
    EXPECT_LT(rel_l2(to_f64(d_kn.download()), ref_kn), 5.0e-3);
    EXPECT_LT(rel_l2(to_f64(d_dqgkv.download()), ref_dqgkv), 6.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dgq_f.begin(), got_dgq_f.end()), ref_dgq), 6.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dgk_f.begin(), got_dgk_f.end()), ref_dgk), 6.0e-3);
}

TEST(V72Heads, BlockAttnResW640ExactFp64ParityAndGradcheck) {
    std::mt19937 rng(72102);
    constexpr Sz R = 48U;
    constexpr Sz W = 640U;
    constexpr Sz S = 5U;
    constexpr float kEps = 1.0e-6F;

    std::vector<std::vector<Bf16>> h_src(S);
    std::vector<std::unique_ptr<DevBuf<Bf16>>> d_src;
    std::vector<std::unique_ptr<DevBuf<float>>> d_dsrc;
    BlockAttnResV72FwdViews fv{};
    BlockAttnResV72BwdViews bv{};
    for (Sz s = 0U; s < S; ++s) {
        h_src[s] = rand_bf16(R * W, rng, 0.5F);
        d_src.push_back(std::make_unique<DevBuf<Bf16>>(R * W));
        d_src.back()->upload(h_src[s]);
        d_dsrc.push_back(std::make_unique<DevBuf<float>>(R * W));
        fv.sources_bf16[s] = d_src.back()->get();
        bv.sources_bf16[s] = d_src.back()->get();
        bv.d_sources_f32_io[s] = d_dsrc.back()->get();
    }
    const auto h_q = rand_bf16(W, rng, 0.25F);
    const auto h_dh = rand_bf16(R * W, rng, 0.4F);
    DevBuf<Bf16> d_q(W), d_out(R * W), d_dh(R * W);
    DevBuf<float> d_alpha(R * S), d_rstd(R * S), d_dq(W);
    d_q.upload(h_q);
    d_dh.upload(h_dh);

    fv.query_bf16 = d_q.get();
    fv.out_bf16 = d_out.get();
    fv.alpha_out = d_alpha.get();
    fv.rstd_out = d_rstd.get();
    bv.query_bf16 = d_q.get();
    bv.d_out_bf16 = d_dh.get();
    bv.alpha = d_alpha.get();
    bv.rstd = d_rstd.get();
    bv.d_query_f32_io = d_dq.get();

    BlockAttnResV72Config cfg{static_cast<int>(R), static_cast<int>(W), static_cast<int>(S), kEps};
    launch_v72_block_attnres_fwd(cfg, fv, nullptr);
    launch_v72_block_attnres_bwd(cfg, bv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<double>> src_d(S);
    for (Sz s = 0U; s < S; ++s) {
        src_d[s] = to_f64(h_src[s]);
    }
    const auto q_d = to_f64(h_q);
    const auto dh_d = to_f64(h_dh);

    std::vector<double> ref_out(R * W, 0.0);
    std::vector<double> ref_dq(W, 0.0);
    std::vector<std::vector<double>> ref_dsrc(S, std::vector<double>(R * W, 0.0));

    for (Sz r = 0U; r < R; ++r) {
        double rstd[S]{}, z[S]{}, a[S]{}, da[S]{}, qd[S]{};
        double mx = -1e30;
        for (Sz s = 0U; s < S; ++s) {
            double ss = 0.0;
            double dot = 0.0;
            for (Sz j = 0U; j < W; ++j) {
                const double x = src_d[s][r * W + j];
                ss += x * x;
                dot += q_d[j] * x;
            }
            rstd[s] = 1.0 / std::sqrt(ss / static_cast<double>(W) + kEps);
            qd[s] = dot;
            z[s] = dot * rstd[s];
            mx = std::max(mx, z[s]);
        }
        double sm = 0.0;
        for (Sz s = 0U; s < S; ++s) {
            a[s] = std::exp(z[s] - mx);
            sm += a[s];
        }
        for (Sz s = 0U; s < S; ++s) {
            a[s] /= sm;
        }
        for (Sz j = 0U; j < W; ++j) {
            double acc = 0.0;
            for (Sz s = 0U; s < S; ++s) {
                acc += a[s] * src_d[s][r * W + j];
            }
            ref_out[r * W + j] = acc;
        }
        double m = 0.0;
        for (Sz s = 0U; s < S; ++s) {
            double d = 0.0;
            for (Sz j = 0U; j < W; ++j) {
                d += dh_d[r * W + j] * src_d[s][r * W + j];
            }
            da[s] = d;
            m += a[s] * d;
        }
        for (Sz s = 0U; s < S; ++s) {
            const double dz = a[s] * (da[s] - m);
            const double dz_r = dz * rstd[s];
            const double cs = dz_r * rstd[s] * rstd[s] * qd[s] / static_cast<double>(W);
            for (Sz j = 0U; j < W; ++j) {
                const double x = src_d[s][r * W + j];
                ref_dsrc[s][r * W + j] += a[s] * dh_d[r * W + j] + dz_r * q_d[j] - cs * x;
                ref_dq[j] += dz_r * x;
            }
        }
    }

    EXPECT_LT(rel_l2(to_f64(d_out.download()), ref_out), 6.0e-3);
    const auto got_dq_f = d_dq.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_dq_f.begin(), got_dq_f.end()), ref_dq), 6.0e-3);
    for (Sz s = 0U; s < S; ++s) {
        const auto got_f = d_dsrc[s]->download();
        EXPECT_LT(rel_l2(std::vector<double>(got_f.begin(), got_f.end()), ref_dsrc[s]), 6.0e-3);
    }
}
