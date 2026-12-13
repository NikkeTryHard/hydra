#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/v72_block_ops.hpp"

namespace {

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t n = 0;

    explicit DevBuf(std::size_t count) : n(count) {
        EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(T)), cudaSuccess);
        EXPECT_EQ(cudaMemset(ptr, 0, count * sizeof(T)), cudaSuccess);
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void copy_from(const std::vector<T>& src) {
        ASSERT_EQ(src.size(), n);
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }

    std::vector<T> copy_to() const {
        std::vector<T> out(n);
        EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    }

    void zero() {
        EXPECT_EQ(cudaMemset(ptr, 0, n * sizeof(T)), cudaSuccess);
    }
};

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& f) {
    std::vector<__nv_bfloat16> out(f.size());
    for (std::size_t i = 0U; i < f.size(); ++i) {
        out[i] = __float2bfloat16_rn(f[i]);
    }
    return out;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& b) {
    std::vector<float> out(b.size());
    for (std::size_t i = 0U; i < b.size(); ++i) {
        out[i] = __bfloat162float(b[i]);
    }
    return out;
}

TEST(V72Blocks, RmsNormAndSwiGluExactFp64ParityAndGradcheck) {
    using namespace hydra3::v72;
    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0F, 0.6F);

    // 1. RMSNorm W=640 fwd + bwd vs FP64 analytical reference.
    constexpr int kRows = 16;
    constexpr int kW = 640;
    std::vector<float> hx(static_cast<std::size_t>(kRows) * kW);
    std::vector<float> hg(kW);
    std::vector<float> hdy(hx.size());
    for (float& v : hx) {
        v = nd(rng);
    }
    for (float& v : hg) {
        v = 1.0F + 0.2F * nd(rng);
    }
    for (float& v : hdy) {
        v = nd(rng);
    }
    auto bx = to_bf16(hx);
    auto bg = to_bf16(hg);
    auto bdy = to_bf16(hdy);
    const auto qx = from_bf16(bx);
    const auto qg = from_bf16(bg);
    const auto qdy = from_bf16(bdy);

    DevBuf<__nv_bfloat16> d_x(bx.size()), d_g(bg.size()), d_y(bx.size()), d_dy(bdy.size()),
        d_dx(bx.size());
    DevBuf<float> d_rstd(kRows), d_dg(kW);
    d_x.copy_from(bx);
    d_g.copy_from(bg);
    d_dy.copy_from(bdy);

    RmsNormV72Config rcfg{kRows, kW, 1.0e-6F};
    launch_v72_rmsnorm_fwd(rcfg, {d_x.ptr, d_g.ptr, d_y.ptr, d_rstd.ptr}, nullptr);
    launch_v72_rmsnorm_bwd(
        rcfg,
        {d_dy.ptr, d_x.ptr, d_g.ptr, d_rstd.ptr, d_dx.ptr, d_dg.ptr},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_y = from_bf16(d_y.copy_to());
    const auto got_dx = from_bf16(d_dx.copy_to());
    const auto got_dg = d_dg.copy_to();

    std::vector<double> ref_dg(kW, 0.0);
    double max_y = 0.0;
    double max_dx = 0.0;
    for (int r = 0; r < kRows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * kW;
        double ss = 0.0;
        for (int c = 0; c < kW; ++c) {
            const double xv = static_cast<double>(qx[base + static_cast<std::size_t>(c)]);
            ss += xv * xv;
        }
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(kW) + 1.0e-6);
        double dot = 0.0;
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const double yref = qx[base + cu] * rstd * qg[cu];
            max_y = std::max(max_y, std::fabs(yref - got_y[base + cu]));
            dot += static_cast<double>(qdy[base + cu]) * qg[cu] * qx[base + cu];
            ref_dg[cu] += static_cast<double>(qdy[base + cu]) * qx[base + cu] * rstd;
        }
        const double coeff = dot * rstd * rstd * rstd / static_cast<double>(kW);
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const double dxref = qdy[base + cu] * qg[cu] * rstd - qx[base + cu] * coeff;
            max_dx = std::max(max_dx, std::fabs(dxref - got_dx[base + cu]));
        }
    }
    double max_dg = 0.0;
    for (int c = 0; c < kW; ++c) {
        max_dg = std::max(
            max_dg,
            std::fabs(ref_dg[static_cast<std::size_t>(c)] - got_dg[static_cast<std::size_t>(c)])
        );
    }
    EXPECT_LT(max_y, 2.0e-2);
    EXPECT_LT(max_dx, 3.0e-2);
    EXPECT_LT(max_dg, 1.0e-3);

    // 2. SwiGLU F=1280 fwd + bwd vs FP64 analytical reference.
    constexpr int kF = 1280;
    std::vector<float> hgu(static_cast<std::size_t>(kRows) * 2U * kF);
    std::vector<float> hdo(static_cast<std::size_t>(kRows) * kF);
    for (float& v : hgu) {
        v = nd(rng);
    }
    for (float& v : hdo) {
        v = nd(rng);
    }
    auto bgu = to_bf16(hgu);
    auto bdo = to_bf16(hdo);
    const auto qgu = from_bf16(bgu);
    const auto qdo = from_bf16(bdo);

    DevBuf<__nv_bfloat16> d_gu(bgu.size()), d_out(bdo.size()), d_do(bdo.size()), d_dgu(bgu.size());
    d_gu.copy_from(bgu);
    d_do.copy_from(bdo);

    SwiGluV72Config scfg{kRows, kF};
    launch_v72_swiglu_fwd(scfg, {d_gu.ptr, d_out.ptr, nullptr, nullptr}, nullptr);
    launch_v72_swiglu_bwd(scfg, {d_gu.ptr, nullptr, d_do.ptr, d_dgu.ptr}, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_o = from_bf16(d_out.copy_to());
    const auto got_dgu = from_bf16(d_dgu.copy_to());
    double max_o = 0.0;
    double max_dg_s = 0.0;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kF; ++c) {
            const std::size_t g_idx =
                static_cast<std::size_t>(r) * 2U * kF + static_cast<std::size_t>(c);
            const std::size_t u_idx = g_idx + kF;
            const std::size_t o_idx =
                static_cast<std::size_t>(r) * kF + static_cast<std::size_t>(c);
            const double gv = qgu[g_idx];
            const double uv = qgu[u_idx];
            const double dy = qdo[o_idx];
            const double sg = 1.0 / (1.0 + std::exp(-gv));
            const double silu = gv * sg;
            const double dsilu = sg * (1.0 + gv * (1.0 - sg));
            max_o = std::max(max_o, std::fabs(silu * uv - got_o[o_idx]));
            max_dg_s = std::max(max_dg_s, std::fabs(dy * uv * dsilu - got_dgu[g_idx]));
            max_dg_s = std::max(max_dg_s, std::fabs(dy * silu - got_dgu[u_idx]));
        }
    }
    EXPECT_LT(max_o, 2.0e-2);
    EXPECT_LT(max_dg_s, 3.0e-2);
}

TEST(V72Blocks, AttnG1GraphBiasExactFp64ParityAndGradcheck) {
    using namespace hydra3::v72;
    constexpr int kB = 2;
    constexpr int kS = 39;
    constexpr int kH = 10;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;  // 640

    std::mt19937 rng(20261211);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    auto make_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };

    auto bq = to_bf16(make_vec(static_cast<std::size_t>(kB) * kS * kW));
    auto bk = to_bf16(make_vec(static_cast<std::size_t>(kB) * kS * kW));
    auto bqgkv = to_bf16(make_vec(static_cast<std::size_t>(kB) * kS * 4U * kW));
    auto bbias = to_bf16(make_vec(static_cast<std::size_t>(kB) * kH * kS * kS));
    auto bdo = to_bf16(make_vec(static_cast<std::size_t>(kB) * kS * kW));

    const auto fq = from_bf16(bq);
    const auto fk = from_bf16(bk);
    const auto fqgkv = from_bf16(bqgkv);
    const auto fbias = from_bf16(bbias);
    const auto fdo = from_bf16(bdo);

    DevBuf<__nv_bfloat16> dq(bq.size()), dk(bk.size()), dqgkv(bqgkv.size()), dbias(bbias.size()),
        ddo(bdo.size()), draw(bq.size()), dout(bq.size()), ddq(bq.size()), ddk(bk.size()),
        ddqgkv(bqgkv.size());
    DevBuf<float> dlse(static_cast<std::size_t>(kB) * kH * kS),
        ddbias(static_cast<std::size_t>(kB) * kH * kS * kS);
    dq.copy_from(bq);
    dk.copy_from(bk);
    dqgkv.copy_from(bqgkv);
    dbias.copy_from(bbias);
    ddo.copy_from(bdo);

    AttnG1GraphConfig cfg{kB, kS, kH, kD};
    launch_v72_attn_g1_graph_fwd(
        cfg,
        {dq.ptr, dk.ptr, dqgkv.ptr, dbias.ptr, draw.ptr, dout.ptr, dlse.ptr},
        nullptr
    );
    launch_v72_attn_g1_graph_bwd(
        cfg,
        {dq.ptr,
         dk.ptr,
         dqgkv.ptr,
         dbias.ptr,
         draw.ptr,
         dlse.ptr,
         ddo.ptr,
         ddq.ptr,
         ddk.ptr,
         ddqgkv.ptr,
         ddbias.ptr},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_out = from_bf16(dout.copy_to());
    const auto got_dq = from_bf16(ddq.copy_to());
    const auto got_dk = from_bf16(ddk.copy_to());
    const auto got_dqgkv = from_bf16(ddqgkv.copy_to());
    const auto got_dbias = ddbias.copy_to();

    // Exact FP64 analytical reference for all (b, h).
    double max_out_err = 0.0;
    double max_dbias_err = 0.0;
    double max_dq_err = 0.0;
    double max_dk_err = 0.0;
    double max_dv_err = 0.0;
    double max_dg_err = 0.0;

    for (int b = 0; b < kB; ++b) {
        for (int h = 0; h < kH; ++h) {
            const int bh = b * kH + h;
            auto q_at = [&](int i, int d) -> double {
                return fq
                    [((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * kW) +
                     static_cast<std::size_t>(h * kD + d)];
            };
            auto k_at = [&](int j, int d) -> double {
                return fk
                    [((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(j)) * kW) +
                     static_cast<std::size_t>(h * kD + d)];
            };
            auto g_at = [&](int i, int d) -> double {
                return fqgkv
                    [((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * 4U * kW) +
                     static_cast<std::size_t>(kW + h * kD + d)];
            };
            auto v_at = [&](int j, int d) -> double {
                return fqgkv
                    [((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(j)) * 4U * kW) +
                     static_cast<std::size_t>(3 * kW + h * kD + d)];
            };
            auto do_at = [&](int i, int d) -> double {
                return fdo
                    [((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * kW) +
                     static_cast<std::size_t>(h * kD + d)];
            };

            double P[kS][kS];
            for (int i = 0; i < kS; ++i) {
                double mx = -1e30;
                double sc[kS];
                for (int j = 0; j < kS; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < kD; ++d) {
                        dot += q_at(i, d) * k_at(j, d);
                    }
                    const double bv = fbias
                        [(static_cast<std::size_t>(bh) * kS + static_cast<std::size_t>(i)) * kS +
                         static_cast<std::size_t>(j)];
                    sc[j] = dot * 0.125 + bv;
                    mx = std::max(mx, sc[j]);
                }
                double sm = 0.0;
                for (int j = 0; j < kS; ++j) {
                    P[i][j] = std::exp(sc[j] - mx);
                    sm += P[i][j];
                }
                for (int j = 0; j < kS; ++j) {
                    P[i][j] /= sm;
                }
            }

            double dr[kS][kD];
            double Di[kS];
            for (int i = 0; i < kS; ++i) {
                Di[i] = 0.0;
                for (int d = 0; d < kD; ++d) {
                    double o = 0.0;
                    for (int j = 0; j < kS; ++j) {
                        o += P[i][j] * v_at(j, d);
                    }
                    const double sg = 1.0 / (1.0 + std::exp(-g_at(i, d)));
                    const std::size_t idx =
                        ((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * kW) +
                        static_cast<std::size_t>(h * kD + d);
                    max_out_err = std::max(max_out_err, std::fabs(o * sg - got_out[idx]));
                    dr[i][d] = do_at(i, d) * sg;
                    Di[i] += dr[i][d] * o;
                    const double dg_ref = dr[i][d] * o * (1.0 - sg);
                    const std::size_t gidx =
                        ((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * 4U *
                         kW) +
                        static_cast<std::size_t>(kW + h * kD + d);
                    max_dg_err = std::max(max_dg_err, std::fabs(dg_ref - got_dqgkv[gidx]));
                }
            }

            double dB[kS][kS];
            for (int i = 0; i < kS; ++i) {
                for (int j = 0; j < kS; ++j) {
                    double dp = 0.0;
                    for (int d = 0; d < kD; ++d) {
                        dp += dr[i][d] * v_at(j, d);
                    }
                    dB[i][j] = P[i][j] * (dp - Di[i]);
                    const std::size_t bidx =
                        (static_cast<std::size_t>(bh) * kS + static_cast<std::size_t>(i)) * kS +
                        static_cast<std::size_t>(j);
                    max_dbias_err = std::max(max_dbias_err, std::fabs(dB[i][j] - got_dbias[bidx]));
                }
            }

            for (int i = 0; i < kS; ++i) {
                for (int d = 0; d < kD; ++d) {
                    double dq_r = 0.0;
                    double dk_r = 0.0;
                    double dv_r = 0.0;
                    for (int j = 0; j < kS; ++j) {
                        dq_r += dB[i][j] * 0.125 * k_at(j, d);
                        dk_r += dB[j][i] * 0.125 * q_at(j, d);
                        dv_r += P[j][i] * dr[j][d];
                    }
                    const std::size_t idx =
                        ((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * kW) +
                        static_cast<std::size_t>(h * kD + d);
                    const std::size_t vidx =
                        ((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(i)) * 4U *
                         kW) +
                        static_cast<std::size_t>(3 * kW + h * kD + d);
                    max_dq_err = std::max(max_dq_err, std::fabs(dq_r - got_dq[idx]));
                    max_dk_err = std::max(max_dk_err, std::fabs(dk_r - got_dk[idx]));
                    max_dv_err = std::max(max_dv_err, std::fabs(dv_r - got_dqgkv[vidx]));
                }
            }
        }
    }
    EXPECT_LT(max_out_err, 1.5e-2);
    EXPECT_LT(max_dbias_err, 2.0e-2);
    EXPECT_LT(max_dq_err, 2.0e-2);
    EXPECT_LT(max_dk_err, 2.0e-2);
    EXPECT_LT(max_dv_err, 2.0e-2);
    EXPECT_LT(max_dg_err, 2.0e-2);
}

TEST(V72Blocks, SoftKlDistillationCentralFdGradcheck) {
    using namespace hydra3::v72;
    constexpr int kB = 6;
    std::vector<std::uint8_t> h_lc = {14, 5, 2, 1, 18, 9};
    std::vector<std::uint32_t> h_off(kB);
    std::uint32_t total = 0U;
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<std::size_t>(b)] = total;
        total += h_lc[static_cast<std::size_t>(b)];
    }

    std::mt19937 rng(20261212);
    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<float> h_t(total), h_s(total);
    for (std::size_t i = 0U; i < total; ++i) {
        h_t[i] = nd(rng);
        h_s[i] = nd(rng);
    }

    DevBuf<std::uint32_t> d_off(kB);
    DevBuf<std::uint8_t> d_lc(kB);
    DevBuf<float> d_t(total), d_s(total), d_ds(total), d_m(2);
    d_off.copy_from(h_off);
    d_lc.copy_from(h_lc);
    d_t.copy_from(h_t);
    d_s.copy_from(h_s);

    DistillKlV72Config cfg{kB, 1.5F, 1.0F / static_cast<float>(kB)};
    DistillKlV72Views v{d_off.ptr, d_lc.ptr, d_t.ptr, d_s.ptr, d_ds.ptr, d_m.ptr};
    launch_v72_distill_kl_loss_bwd(cfg, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto an = d_ds.copy_to();

    auto eval_kl_fp64 = [&](const std::vector<double>& s_vec) -> double {
        const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
        const double t2 =
            static_cast<double>(cfg.temperature) * static_cast<double>(cfg.temperature);
        double total_kl = 0.0;
        for (int b = 0; b < kB; ++b) {
            const std::size_t off = h_off[static_cast<std::size_t>(b)];
            const std::size_t lc = h_lc[static_cast<std::size_t>(b)];
            double mt = -1e30;
            double ms = -1e30;
            for (std::size_t a = 0U; a < lc; ++a) {
                mt = std::max(mt, static_cast<double>(h_t[off + a]) * inv_t);
                ms = std::max(ms, s_vec[off + a] * inv_t);
            }
            double st = 0.0;
            double ss = 0.0;
            for (std::size_t a = 0U; a < lc; ++a) {
                st += std::exp(static_cast<double>(h_t[off + a]) * inv_t - mt);
                ss += std::exp(s_vec[off + a] * inv_t - ms);
            }
            const double lset = mt + std::log(st);
            const double lses = ms + std::log(ss);
            for (std::size_t a = 0U; a < lc; ++a) {
                const double lpt = static_cast<double>(h_t[off + a]) * inv_t - lset;
                const double lps = s_vec[off + a] * inv_t - lses;
                total_kl += std::exp(lpt) * (lpt - lps) * t2 * static_cast<double>(cfg.loss_scale);
            }
        }
        return total_kl;
    };
    std::vector<double> h_s64(h_s.begin(), h_s.end());
    EXPECT_NEAR(static_cast<double>(d_m.copy_to()[0]), eval_kl_fp64(h_s64), 1.0e-5);
    const double eps = 1.0e-6;
    for (std::size_t i = 0U; i < total; ++i) {
        const double orig = h_s64[i];
        h_s64[i] = orig + eps;
        const double lp = eval_kl_fp64(h_s64);
        h_s64[i] = orig - eps;
        const double lm = eval_kl_fp64(h_s64);
        h_s64[i] = orig;
        const double fd = (lp - lm) / (2.0 * eps);
        const double denom =
            std::max(1.0e-5, std::max(std::fabs(fd), std::fabs(static_cast<double>(an[i]))));
        EXPECT_LT(std::fabs(fd - static_cast<double>(an[i])) / denom, 5.0e-4)
            << "row=" << i << " fd=" << fd << " an=" << an[i];
    }
}

}  // namespace
