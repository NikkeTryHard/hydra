
#include "phase0_test_support.hpp"

TEST(V72Phase0, EventGruIncrementalStepParityAndCentralFdGradcheck) {
    using namespace hydra3::v72;
    constexpr std::size_t B = 4U;
    constexpr std::size_t T = 14U;
    constexpr std::size_t D = 128U;
    constexpr std::size_t K = 5U;

    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0F, 0.12F);
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };

    std::vector<float> h_emb = rand_vec(static_cast<std::size_t>(kEventEmbTotalRows) * D);
    std::vector<float> h_dw1_w = rand_vec(K * D);
    std::vector<float> h_dw1_b = rand_vec(D);
    std::vector<float> h_dw2_w = rand_vec(K * D);
    std::vector<float> h_dw2_b = rand_vec(D);
    std::vector<float> h_wx = rand_vec(3U * D * D);
    std::vector<float> h_wh = rand_vec(3U * D * D);
    std::vector<float> h_bx = rand_vec(3U * D);
    std::vector<float> h_bh = rand_vec(3U * D);

    std::vector<std::uint32_t> h_ev(B * T, 0U);
    std::vector<std::int32_t> h_len = {14, 9, 5, 11};
    for (std::size_t b = 0U; b < B; ++b) {
        const auto lb = static_cast<std::size_t>(h_len[b]);
        for (std::size_t t = 0U; t < lb; ++t) {
            const std::uint32_t rs = static_cast<std::uint32_t>((b + t) % 4U);
            const std::uint32_t kd = static_cast<std::uint32_t>(1U + ((b * 3U + t) % 9U));
            const std::uint32_t t37 = static_cast<std::uint32_t>((b * 7U + t * 5U) % 37U);
            const std::uint32_t pr = static_cast<std::uint32_t>(t >= 6U ? 1U : 0U);
            const std::uint32_t tb = static_cast<std::uint32_t>((t / 3U) & 7U);
            std::uint32_t meld_lo = 0U;
            if (kd == mahcu::kPubEvChi && t37 < 27U) {
                const std::uint32_t suit_base = (t37 / 9U) * 9U;
                const std::uint32_t r = t37 % 9U;
                const std::uint32_t off = static_cast<std::uint32_t>((b + t) % 3U);
                meld_lo =
                    suit_base + ((r >= off && (r - off) <= 6U) ? (r - off) : (r <= 6U ? r : 6U));
            }
            h_ev[b * T + t] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U) | (meld_lo << 16U);
        }
    }

    DevBuf<float> d_emb(h_emb.size()), d_dw1_w(h_dw1_w.size()), d_dw1_b(h_dw1_b.size());
    DevBuf<float> d_dw2_w(h_dw2_w.size()), d_dw2_b(h_dw2_b.size());
    DevBuf<float> d_wx(h_wx.size()), d_wh(h_wh.size()), d_bx(h_bx.size()), d_bh(h_bh.size());
    d_emb.copy_from(h_emb);
    d_dw1_w.copy_from(h_dw1_w);
    d_dw1_b.copy_from(h_dw1_b);
    d_dw2_w.copy_from(h_dw2_w);
    d_dw2_b.copy_from(h_dw2_b);
    d_wx.copy_from(h_wx);
    d_wh.copy_from(h_wh);
    d_bx.copy_from(h_bx);
    d_bh.copy_from(h_bh);

    DevBuf<std::uint32_t> d_ev(h_ev.size());
    DevBuf<std::int32_t> d_len(h_len.size());
    d_ev.copy_from(h_ev);
    d_len.copy_from(h_len);

    const std::size_t out_n = B * 39U * 2U * D;
    const std::size_t seq_n = B * T * D;
    DevBuf<float> d_out(out_n), d_x0(seq_n), d_c1(seq_n), d_c2(seq_n), d_h(seq_n);
    DevBuf<float> d_gates(seq_n * 3U);

    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);

    EventGruConfig cfg{
        static_cast<int>(B),
        static_cast<int>(T),
        static_cast<int>(D),
        static_cast<int>(K),
        false
    };
    DevBuf<float> d_ws(v72_event_gru_workspace_floats(cfg, true));
    const EventGruWorkspace ws = bind_event_gru_workspace(d_ws.ptr, cfg, true);
    DevBuf<float> d_sws(v72_event_gru_step_workspace_floats(cfg));
    const EventGruStepWorkspace sws = bind_event_gru_step_workspace(d_sws.ptr, cfg);

    EventGruWeights w{
        d_emb.ptr,
        d_dw1_w.ptr,
        d_dw1_b.ptr,
        d_dw2_w.ptr,
        d_dw2_b.ptr,
        d_wx.ptr,
        d_wh.ptr,
        d_bx.ptr,
        d_bh.ptr
    };
    EventGruFwdViews
        fv{d_ev.ptr, d_len.ptr, d_out.ptr, d_x0.ptr, d_c1.ptr, d_c2.ptr, d_h.ptr, d_gates.ptr};
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> h_out_full = d_out.copy_to();

    // 1. Verify O(1) incremental step matches full-sequence forward!
    DevBuf<float> s_r1(B * K * D), s_r2(B * K * D), s_h(B * D);
    DevBuf<float> s_tsum(B * 39U * D), s_tlast(B * 39U * D);
    DevBuf<std::int32_t> s_step(B), s_tcnt(B * 39U);
    DevBuf<std::uint32_t> s_ev_one(B);
    DevBuf<std::uint8_t> s_act(B);
    for (std::size_t t = 0U; t < T; ++t) {
        std::vector<std::uint32_t> ev1(B, 0U);
        std::vector<std::uint8_t> act1(B, 0U);
        for (std::size_t b = 0U; b < B; ++b) {
            if (t < static_cast<std::size_t>(h_len[b])) {
                ev1[b] = h_ev[b * T + t];
                act1[b] = 1U;
            }
        }
        s_ev_one.copy_from(ev1);
        s_act.copy_from(act1);
        EventGruStepViews sv{
            s_ev_one.ptr,
            s_act.ptr,
            s_r1.ptr,
            s_r2.ptr,
            s_step.ptr,
            s_h.ptr,
            s_tsum.ptr,
            s_tcnt.ptr,
            s_tlast.ptr
        };
        launch_v72_event_gru_step(cublas, cfg, w, sv, sws, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto h_tsum = s_tsum.copy_to();
    const auto h_tlast = s_tlast.copy_to();
    const auto h_tcnt = s_tcnt.copy_to();
    float max_step_diff = 0.0F;
    for (std::size_t b = 0U; b < B; ++b) {
        for (std::size_t tok = 0U; tok < 39U; ++tok) {
            const int cnt = h_tcnt[b * 39U + tok];
            const float inv = (cnt > 1) ? (1.0F / static_cast<float>(cnt)) : 1.0F;
            for (std::size_t d = 0U; d < D; ++d) {
                const float mean_v = h_tsum[(b * 39U + tok) * D + d] * inv;
                const float last_v = h_tlast[(b * 39U + tok) * D + d];
                const float ref_m = h_out_full[(b * 39U + tok) * 2U * D + d];
                const float ref_l = h_out_full[(b * 39U + tok) * 2U * D + D + d];
                max_step_diff = std::max(max_step_diff, std::fabs(mean_v - ref_m));
                max_step_diff = std::max(max_step_diff, std::fabs(last_v - ref_l));
            }
        }
    }
    EXPECT_LT(max_step_diff, 1.0e-5F);

    // 2. Exact FP64 CPU forward reference + FP64 central-FD gradcheck on ALL parameter groups!
    auto eval_fwd_fp64 = [&](std::vector<double>& out_fp64) {
        out_fp64.assign(out_n, 0.0);
        auto sig64 = [](double x) {
            return 1.0 / (1.0 + std::exp(-x));
        };
        auto silu64 = [&](double x) {
            return x * sig64(x);
        };
        auto t37_face = [](std::uint32_t t37) -> int {
            if (t37 < 34U) {
                return static_cast<int>(t37);
            }
            if (t37 == 34U) {
                return 4;
            }
            if (t37 == 35U) {
                return 13;
            }
            if (t37 == 36U) {
                return 22;
            }
            return -1;
        };
        for (std::size_t b = 0U; b < B; ++b) {
            const std::size_t lb = static_cast<std::size_t>(h_len[b]);
            std::vector<double> r1(K * D, 0.0);
            std::vector<double> r2(K * D, 0.0);
            std::array<double, D> h{};
            std::array<int, 39U> cnt{};
            for (std::size_t t = 0U; t < lb; ++t) {
                const std::uint32_t ev = h_ev[b * T + t];
                const int rs = static_cast<int>(ev & 3U);
                const int kd = static_cast<int>((ev >> 2U) & 15U);
                const int t37 = static_cast<int>((ev >> 6U) & 63U);
                const int pr = static_cast<int>((ev >> 12U) & 1U);
                const int tb = static_cast<int>((ev >> 13U) & 7U);
                const int meld_lo = static_cast<int>((ev >> 16U) & 63U);
                int cg = 0;
                if (kd == static_cast<int>(mahcu::kPubEvChi)) {
                    const int f_chi = t37_face(static_cast<std::uint32_t>(t37));
                    const int diff = f_chi - meld_lo;
                    if (f_chi >= 0 && f_chi < 27 && meld_lo >= 0 && meld_lo < 27 && diff >= 0 &&
                        diff <= 2) {
                        cg = diff + 1;
                    }
                }
                const std::size_t slot = t % K;
                std::array<double, D> c2{};
                for (std::size_t d = 0U; d < D; ++d) {
                    const double x0 = (kd == 0)
                        ? 0.0
                        : (static_cast<double>(h_emb[(0U + static_cast<std::size_t>(rs)) * D + d]) +
                           static_cast<double>(h_emb[(4U + static_cast<std::size_t>(kd)) * D + d]) +
                           static_cast<double>(
                               h_emb[(14U + static_cast<std::size_t>(t37)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(52U + static_cast<std::size_t>(tb)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(60U + static_cast<std::size_t>(pr)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(62U + static_cast<std::size_t>(cg)) * D + d]
                           ));
                    r1[slot * D + d] = x0;
                    double p1 = static_cast<double>(h_dw1_b[d]);
                    for (std::size_t k = 0U; k < K; ++k) {
                        const std::size_t src = (t + k + 1U) % K;
                        p1 += static_cast<double>(h_dw1_w[k * D + d]) * r1[src * D + d];
                    }
                    const double c1 = silu64(p1);
                    r2[slot * D + d] = c1;
                    double p2 = static_cast<double>(h_dw2_b[d]);
                    for (std::size_t k = 0U; k < K; ++k) {
                        const std::size_t src = (t + k + 1U) % K;
                        p2 += static_cast<double>(h_dw2_w[k * D + d]) * r2[src * D + d];
                    }
                    c2[d] = silu64(p2);
                }
                std::array<double, D> h_new{};
                for (std::size_t d = 0U; d < D; ++d) {
                    double rx = static_cast<double>(h_bx[d]);
                    double zx = static_cast<double>(h_bx[D + d]);
                    double nx = static_cast<double>(h_bx[2U * D + d]);
                    double rh = static_cast<double>(h_bh[d]);
                    double zh = static_cast<double>(h_bh[D + d]);
                    double nh = static_cast<double>(h_bh[2U * D + d]);
                    for (std::size_t k = 0U; k < D; ++k) {
                        const std::size_t row = k * 3U * D + d;
                        rx += c2[k] * static_cast<double>(h_wx[row]);
                        zx += c2[k] * static_cast<double>(h_wx[row + D]);
                        nx += c2[k] * static_cast<double>(h_wx[row + 2U * D]);
                        rh += h[k] * static_cast<double>(h_wh[row]);
                        zh += h[k] * static_cast<double>(h_wh[row + D]);
                        nh += h[k] * static_cast<double>(h_wh[row + 2U * D]);
                    }
                    const double rg = sig64(rx + rh);
                    const double zg = sig64(zx + zh);
                    const double ng = std::tanh(nx + rg * nh);
                    h_new[d] = (1.0 - zg) * ng + zg * h[d];
                }
                h = h_new;
                if (kd != 0) {
                    const int face = t37_face(static_cast<std::uint32_t>(t37));
                    auto acc_tok = [&](int tok) {
                        cnt[static_cast<std::size_t>(tok)] += 1;
                        const std::size_t base = (b * 39U + static_cast<std::size_t>(tok)) * 2U * D;
                        for (std::size_t d = 0U; d < D; ++d) {
                            out_fp64[base + d] += h[d];
                            out_fp64[base + D + d] = h[d];
                        }
                    };
                    if (face >= 0) {
                        acc_tok(face);
                    }
                    if (kd <= 8) {
                        acc_tok(34 + rs);
                    }
                    acc_tok(38);
                }
            }
            for (std::size_t tok = 0U; tok < 39U; ++tok) {
                if (cnt[tok] > 1) {
                    const double inv = 1.0 / static_cast<double>(cnt[tok]);
                    const std::size_t base = (b * 39U + tok) * 2U * D;
                    for (std::size_t d = 0U; d < D; ++d) {
                        out_fp64[base + d] *= inv;
                    }
                }
            }
        }
    };

    std::vector<double> ref_out64;
    eval_fwd_fp64(ref_out64);
    double max_fwd_diff = 0.0;
    for (std::size_t i = 0U; i < out_n; ++i) {
        max_fwd_diff =
            std::max(max_fwd_diff, std::fabs(static_cast<double>(h_out_full[i]) - ref_out64[i]));
    }
    EXPECT_LT(max_fwd_diff, 1.0e-5);

    std::normal_distribution<float> nd_out(0.0F, 1.0F);
    std::vector<float> h_dout(out_n);
    for (float& x : h_dout) {
        x = nd_out(rng);
    }
    DevBuf<float> d_dout(out_n);
    d_dout.copy_from(h_dout);

    DevBuf<float> g_emb(h_emb.size()), g_dw1_w(h_dw1_w.size()), g_dw1_b(h_dw1_b.size());
    DevBuf<float> g_dw2_w(h_dw2_w.size()), g_dw2_b(h_dw2_b.size());
    DevBuf<float> g_wx(h_wx.size()), g_wh(h_wh.size()), g_bx(h_bx.size()), g_bh(h_bh.size());
    EventGruGradViews gv{
        d_ev.ptr,
        d_len.ptr,
        d_dout.ptr,
        d_x0.ptr,
        d_c1.ptr,
        d_c2.ptr,
        d_h.ptr,
        d_gates.ptr,
        g_emb.ptr,
        g_dw1_w.ptr,
        g_dw1_b.ptr,
        g_dw2_w.ptr,
        g_dw2_b.ptr,
        g_wx.ptr,
        g_wh.ptr,
        g_bx.ptr,
        g_bh.ptr
    };
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cublasDestroy(cublas);

    std::vector<double> tmp_out64;
    auto eval_loss_fp64 = [&]() -> double {
        eval_fwd_fp64(tmp_out64);
        double s = 0.0;
        for (std::size_t i = 0U; i < out_n; ++i) {
            s += tmp_out64[i] * static_cast<double>(h_dout[i]);
        }
        return s;
    };

    auto check_param = [&](std::vector<float>& hp, const DevBuf<float>& dg, const char* name) {
        const auto ag = dg.copy_to();
        const double eps = 1.0e-5;
        for (int probe = 0; probe < 8; ++probe) {
            const std::size_t idx = (static_cast<std::size_t>(probe) * 131U + 17U) % hp.size();
            const float orig = hp[idx];
            const float eps_f = 5.0e-4F;
            const float hp_p = orig + eps_f;
            const float hp_m = orig - eps_f;
            hp[idx] = hp_p;
            const double lp = eval_loss_fp64();
            hp[idx] = hp_m;
            const double lm = eval_loss_fp64();
            hp[idx] = orig;
            const double fd = (lp - lm) / (static_cast<double>(hp_p) - static_cast<double>(hp_m));
            const double an = static_cast<double>(ag[idx]);
            const double denom = std::max(1.0e-4, std::max(std::fabs(fd), std::fabs(an)));
            EXPECT_LT(std::fabs(fd - an) / denom, 1.0e-3)
                << name << "[" << idx << "] fd=" << fd << " an=" << an;
            (void)eps;
        }
    };

    check_param(h_emb, g_emb, "emb");
    check_param(h_dw1_w, g_dw1_w, "dw1_w");
    check_param(h_dw1_b, g_dw1_b, "dw1_b");
    check_param(h_dw2_w, g_dw2_w, "dw2_w");
    check_param(h_dw2_b, g_dw2_b, "dw2_b");
    check_param(h_wx, g_wx, "gru_wx");
    check_param(h_wh, g_wh, "gru_wh");
    check_param(h_bx, g_bx, "gru_bx");
    check_param(h_bh, g_bh, "gru_bh");
}

TEST(V72Phase0, AllActionsQPrivCentralFdGradcheck) {
    using namespace hydra3::v72;
    constexpr std::size_t B = 8U;
    std::vector<std::uint8_t> h_lc = {14, 7, 2, 1, 18, 9, 4, 11};
    std::vector<std::uint32_t> h_off(B);
    std::uint32_t total = 0U;
    for (std::size_t b = 0U; b < B; ++b) {
        h_off[b] = total;
        total += h_lc[b];
    }

    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    std::vector<float> h_logits(total), h_old_lp(total), h_q(total), h_adv(B);
    std::vector<std::uint8_t> h_chosen(B);
    for (std::size_t b = 0U; b < B; ++b) {
        h_chosen[b] = static_cast<std::uint8_t>(b % h_lc[b]);
        h_adv[b] = (b % 2U == 0U) ? 0.65F : -0.80F;
        float mx = -1e9F;
        const std::size_t base = h_off[b];
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            const float v = nd(rng);
            h_logits[base + a] = v + 0.05F * nd(rng);
            h_old_lp[base + a] = v;
            h_q[base + a] = nd(rng) * 2.0F;
            mx = std::max(mx, v);
        }
        float se = 0.0F;
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            se += std::exp(h_old_lp[base + a] - mx);
        }
        const float lz = mx + std::log(se);
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            h_old_lp[base + a] -= lz;
        }
    }

    DevBuf<std::uint32_t> d_off(B);
    DevBuf<std::uint8_t> d_lc(B), d_ch(B);
    DevBuf<float> d_logits(total), d_old_lp(total), d_q(total), d_adv(B), d_dlogits(total),
        d_loss(2);
    d_off.copy_from(h_off);
    d_lc.copy_from(h_lc);
    d_ch.copy_from(h_chosen);
    d_logits.copy_from(h_logits);
    d_old_lp.copy_from(h_old_lp);
    d_q.copy_from(h_q);
    d_adv.copy_from(h_adv);

    AllActionsQPrivConfig
        cfg{static_cast<int>(B), 0.5F, 5.0F, 0.20F, 0.28F, 2.0F, 1.0F / static_cast<float>(B)};
    AllActionsQPrivViews v{
        d_off.ptr,
        d_lc.ptr,
        d_ch.ptr,
        d_logits.ptr,
        d_old_lp.ptr,
        d_q.ptr,
        d_adv.ptr,
        d_dlogits.ptr,
        d_loss.ptr
    };
    launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto an = d_dlogits.copy_to();

    auto eval_total_loss = [&]() -> double {
        d_loss.zero();
        launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.copy_to();
        // [P1-2c]: ls[0] already includes w_q (cfg.alpha_q).
        return static_cast<double>(ls[0]) +
            static_cast<double>(1.0F - cfg.alpha_q) * static_cast<double>(ls[1]);
    };

    const float eps = 2.0e-3F;
    for (std::size_t i = 0; i < total; ++i) {
        const float orig = h_logits[i];
        h_logits[i] = orig + eps;
        d_logits.copy_from(h_logits);
        const double lp = eval_total_loss();
        h_logits[i] = orig - eps;
        d_logits.copy_from(h_logits);
        const double lm = eval_total_loss();
        h_logits[i] = orig;
        d_logits.copy_from(h_logits);
        const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double denom =
            std::max(1.0e-3, std::max(std::fabs(fd), std::fabs(static_cast<double>(an[i]))));
        EXPECT_LT(std::fabs(fd - static_cast<double>(an[i])) / denom, 1.5e-2)
            << "row=" << i << " fd=" << fd << " an=" << an[i];
    }
}
