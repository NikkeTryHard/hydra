#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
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

double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0U; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num) / std::max(1.0e-7, std::sqrt(den));
}

TEST(V72Blocks, Gh200W256AndF512ParityAndStemExt) {
    using namespace hydra3::v72;
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    auto mk_f = [&](std::size_t n, float bias = 0.0F) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = bias + nd(rng);
        }
        return v;
    };

    // 1. SwiGLU F=512 (2-row/CTA zero-dead-warp specialization) fwd + bwd vs FP64.
    constexpr int kRowsSwi = 39;
    constexpr int kF = 512;
    auto bgu = to_bf16(mk_f(static_cast<std::size_t>(kRowsSwi) * 2U * kF));
    auto bdo = to_bf16(mk_f(static_cast<std::size_t>(kRowsSwi) * kF));
    const auto qgu = from_bf16(bgu);
    const auto qdo = from_bf16(bdo);
    DevBuf<__nv_bfloat16> d_gu(bgu.size()), d_o(bdo.size()), d_do(bdo.size()), d_dgu(bgu.size());
    d_gu.copy_from(bgu);
    d_do.copy_from(bdo);
    launch_v72_swiglu_fwd({kRowsSwi, kF}, {d_gu.ptr, d_o.ptr, nullptr, nullptr}, nullptr);
    launch_v72_swiglu_bwd({kRowsSwi, kF}, {d_gu.ptr, nullptr, d_do.ptr, d_dgu.ptr}, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_o = from_bf16(d_o.copy_to());
    const auto got_dgu = from_bf16(d_dgu.copy_to());
    double max_o = 0.0;
    double max_dgu = 0.0;
    for (int r = 0; r < kRowsSwi; ++r) {
        for (int c = 0; c < kF; ++c) {
            const std::size_t gi =
                static_cast<std::size_t>(r) * 2U * kF + static_cast<std::size_t>(c);
            const std::size_t oi = static_cast<std::size_t>(r) * kF + static_cast<std::size_t>(c);
            const double gv = qgu[gi];
            const double uv = qgu[gi + kF];
            const double dy = qdo[oi];
            const double sg = 1.0 / (1.0 + std::exp(-gv));
            const double silu = gv * sg;
            const double dsilu = sg * (1.0 + gv * (1.0 - sg));
            max_o = std::max(max_o, std::fabs(silu * uv - got_o[oi]));
            max_dgu = std::max(max_dgu, std::fabs(dy * uv * dsilu - got_dgu[gi]));
            max_dgu = std::max(max_dgu, std::fabs(dy * silu - got_dgu[gi + kF]));
        }
    }
    EXPECT_LT(max_o, 2.0e-2);
    EXPECT_LT(max_dgu, 3.0e-2);

    // 2. GH200 W=256 Stem Fuse-Add (+ ext_proj) + RMSNorm forward vs FP64.
    constexpr int kB = 2;
    constexpr int kS = 39;
    constexpr int kW = 256;
    constexpr std::size_t kStemRows = static_cast<std::size_t>(kB) * kS;
    auto b_sp = to_bf16(mk_f(kStemRows * kW));
    auto b_ev = to_bf16(mk_f(kStemRows * kW));
    auto b_ext = to_bf16(mk_f(kStemRows * kW));
    auto b_rl = to_bf16(mk_f(static_cast<std::size_t>(kS) * kW));
    auto b_gm = to_bf16(mk_f(kW, 1.0F));
    DevBuf<__nv_bfloat16> d_sp(b_sp.size()), d_ev(b_ev.size()), d_ext(b_ext.size()),
        d_rl(b_rl.size()), d_gm(kW), d_pre(b_sp.size()), d_y(b_sp.size());
    DevBuf<float> d_rs(kStemRows);
    d_sp.copy_from(b_sp);
    d_ev.copy_from(b_ev);
    d_ext.copy_from(b_ext);
    d_rl.copy_from(b_rl);
    d_gm.copy_from(b_gm);
    gh200::StemFuseRmsNormFwdGh200Views sfv{};
    sfv.spatial_proj = d_sp.ptr;
    sfv.event_proj = d_ev.ptr;
    sfv.role_emb = d_rl.ptr;
    sfv.gamma = d_gm.ptr;
    sfv.stem_pre_out_opt = d_pre.ptr;
    sfv.y_out = d_y.ptr;
    sfv.rstd_out = d_rs.ptr;
    sfv.ext_proj = d_ext.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_stem_fuse_rmsnorm_fwd_gh200({kB, kS, kW, 1.0e-6F}, sfv, nullptr)
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto qsp = from_bf16(b_sp);
    const auto qev = from_bf16(b_ev);
    const auto qext = from_bf16(b_ext);
    const auto qrl = from_bf16(b_rl);
    const auto qgm = from_bf16(b_gm);
    const auto got_pre = from_bf16(d_pre.copy_to());
    const auto got_y = from_bf16(d_y.copy_to());
    double max_pre = 0.0;
    double max_sy = 0.0;
    for (std::size_t r = 0U; r < kStemRows; ++r) {
        const std::size_t tok = r % kS;
        double ss = 0.0;
        double p[kW];
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t kwu = static_cast<std::size_t>(kW);
            p[c] = static_cast<double>(qsp[r * kwu + cu]) + static_cast<double>(qev[r * kwu + cu]) +
                static_cast<double>(qext[r * kwu + cu]) + static_cast<double>(qrl[tok * kwu + cu]);
            max_pre =
                std::max(max_pre, std::fabs(p[c] - static_cast<double>(got_pre[r * kwu + cu])));
            ss += p[c] * p[c];
        }
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(kW) + 1.0e-6);
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t kwu = static_cast<std::size_t>(kW);
            max_sy = std::max(
                max_sy,
                std::fabs(
                    p[c] * rstd * static_cast<double>(qgm[cu]) -
                    static_cast<double>(got_y[r * kwu + cu])
                )
            );
        }
    }
    EXPECT_LT(max_pre, 2.0e-2);
    EXPECT_LT(max_sy, 2.5e-2);

    // 3. GH200 W=256 BlockAttnRes + RMSNorm fused fwd/bwd + standalone RMSNorm bwd vs reference.
    constexpr int kR = 41;
    constexpr int kNs = 4;
    std::vector<std::unique_ptr<DevBuf<__nv_bfloat16>>> d_src, d_dsrc_ref, d_dsrc_gh;
    gh200::BlockAttnResRmsNormFwdGh200Views afv{};
    gh200::BlockAttnResRmsNormBwdGh200Views abv{};
    BlockAttnResV72FwdViews rfv{};
    BlockAttnResV72BwdBf16Views rbv{};
    for (int s = 0; s < kNs; ++s) {
        auto bs = to_bf16(mk_f(static_cast<std::size_t>(kR) * kW));
        d_src.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        d_src.back()->copy_from(bs);
        d_dsrc_ref.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        d_dsrc_gh.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        afv.sources_bf16[s] = d_src.back()->ptr;
        abv.sources_bf16[s] = d_src.back()->ptr;
        abv.d_sources_bf16_io[s] = d_dsrc_gh.back()->ptr;
        rfv.sources_bf16[s] = d_src.back()->ptr;
        rbv.sources_bf16[s] = d_src.back()->ptr;
        rbv.d_sources_bf16_io[s] = d_dsrc_ref.back()->ptr;
    }
    auto bq = to_bf16(mk_f(kW));
    auto bdy = to_bf16(mk_f(static_cast<std::size_t>(kR) * kW));
    DevBuf<__nv_bfloat16> d_q(kW), d_dy(bdy.size()), d_ar(bdy.size()), d_ln_ref(bdy.size()),
        d_ln_gh(bdy.size()), d_dar(bdy.size());
    DevBuf<float> d_al_ref(static_cast<std::size_t>(kR) * kNs),
        d_rs_ref(static_cast<std::size_t>(kR) * kNs), d_lnrs_ref(kR), d_dq_ref(kW), d_dg_ref(kW);
    DevBuf<float> d_al_gh(static_cast<std::size_t>(kR) * kNs),
        d_rs_gh(static_cast<std::size_t>(kR) * kNs), d_lnrs_gh(kR), d_dq_gh(kW), d_dg_gh(kW);
    d_q.copy_from(bq);
    d_dy.copy_from(bdy);

    rfv.query_bf16 = d_q.ptr;
    rfv.out_bf16 = d_ar.ptr;
    rfv.alpha_out = d_al_ref.ptr;
    rfv.rstd_out = d_rs_ref.ptr;
    launch_v72_block_attnres_fwd({kR, kW, kNs, 1.0e-6F}, rfv, nullptr);
    launch_v72_rmsnorm_fwd(
        {kR, kW, 1.0e-6F},
        {d_ar.ptr, d_gm.ptr, d_ln_ref.ptr, d_lnrs_ref.ptr},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_rmsnorm_bwd_gh200(
            {kR, kW, 1.0e-6F},
            {d_dy.ptr, d_ar.ptr, d_gm.ptr, d_lnrs_ref.ptr, d_dar.ptr, d_dg_ref.ptr},
            nullptr
        )
    );
    rbv.query_bf16 = d_q.ptr;
    rbv.d_out_bf16 = d_dar.ptr;
    rbv.alpha = d_al_ref.ptr;
    rbv.rstd = d_rs_ref.ptr;
    rbv.d_query_f32_io = d_dq_ref.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
            {kR, kW, kNs, 1.0e-6F},
            rbv,
            {nullptr, true},
            nullptr
        )
    );

    afv.query_bf16 = d_q.ptr;
    afv.rms_gamma_bf16 = d_gm.ptr;
    afv.alpha_out = d_al_gh.ptr;
    afv.rstd_out = d_rs_gh.ptr;
    afv.ln_out_bf16 = d_ln_gh.ptr;
    afv.ln_rstd_out = d_lnrs_gh.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200({kR, kW, kNs, 1.0e-6F}, afv, nullptr)
    );
    abv.query_bf16 = d_q.ptr;
    abv.rms_gamma_bf16 = d_gm.ptr;
    abv.d_ln_out_bf16 = d_dy.ptr;
    abv.alpha = d_al_gh.ptr;
    abv.rstd_src = d_rs_gh.ptr;
    abv.ln_rstd = d_lnrs_gh.ptr;
    abv.d_query_f32_io = d_dq_gh.ptr;
    abv.d_rms_gamma_f32_io = d_dg_gh.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
            {kR, kW, kNs, 1.0e-6F},
            abv,
            {nullptr, true},
            nullptr
        )
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_LT(rel_l2_f32(from_bf16(d_ln_gh.copy_to()), from_bf16(d_ln_ref.copy_to())), 1.0e-2);
    EXPECT_LT(rel_l2_f32(d_dg_gh.copy_to(), d_dg_ref.copy_to()), 1.0e-2);
    EXPECT_LT(rel_l2_f32(d_dq_gh.copy_to(), d_dq_ref.copy_to()), 1.0e-2);
    for (int s = 0; s < kNs; ++s) {
        EXPECT_LT(
            rel_l2_f32(from_bf16(d_dsrc_gh[s]->copy_to()), from_bf16(d_dsrc_ref[s]->copy_to())),
            1.5e-2
        );
    }
}

TEST(V72Blocks, Directed24EdgeGraphAttentionAll24EdgesParity) {
    using namespace hydra3::v72;
    constexpr int kB = 4;
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;  // 256
    constexpr int kEdges = 24;
    constexpr float kEps = 1.0e-6F;

    std::mt19937 rng(20261221);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    auto mk = [&](std::size_t n, float bias = 0.0F) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = bias + nd(rng);
        }
        return to_bf16(v);
    };

    const auto h_qgkv = mk(static_cast<std::size_t>(kB) * kS * 4U * kW);
    const auto h_gq = mk(kW, 1.0F);
    const auto h_gk = mk(kW, 1.0F);
    const auto h_bg = mk(static_cast<std::size_t>(kH) * kEdges);
    const auto h_do = mk(static_cast<std::size_t>(kB) * kS * kW);

    DevBuf<__nv_bfloat16> d_qgkv(h_qgkv.size()), d_gq(kW), d_gk(kW), d_bg(h_bg.size()),
        d_do(h_do.size());
    d_qgkv.copy_from(h_qgkv);
    d_gq.copy_from(h_gq);
    d_gk.copy_from(h_gk);
    d_bg.copy_from(h_bg);
    d_do.copy_from(h_do);

    // Path A: non-GH200 fallback (v8_smolgen num_edges=24 + qk_rmsnorm + attn_g1_graph_tc).
    const std::size_t bw = static_cast<std::size_t>(kB) * kS * kW;
    const std::size_t bhs2 = static_cast<std::size_t>(kB) * kH * kS * kS;
    DevBuf<__nv_bfloat16> d_qn(bw), d_kn(bw), d_bsh(bhs2), d_raw(bw), d_out_ref(bw);
    DevBuf<__nv_bfloat16> d_dqn(bw), d_dkn(bw), d_dqgkv_ref(h_qgkv.size());
    DevBuf<float> d_rq(static_cast<std::size_t>(kB) * kS * kH),
        d_rk(static_cast<std::size_t>(kB) * kS * kH),
        d_lse_ref(static_cast<std::size_t>(kB) * kH * kS), d_dbsh(bhs2);
    DevBuf<float> d_dgq_ref(kW), d_dgk_ref(kW), d_dbg_ref(static_cast<std::size_t>(kH) * kEdges);

    launch_v72_qk_rmsnorm_fwd(
        {kB * kS, kH, kD, kEps},
        {d_qgkv.ptr, d_gq.ptr, d_gk.ptr, d_qn.ptr, d_kn.ptr, d_rq.ptr, d_rk.ptr},
        nullptr
    );
    hydra3::kernels::v8::SmolgenBiasConfig scfg{kB, kH, kS, 0, kEdges};
    hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(
        scfg,
        {nullptr, nullptr, d_bg.ptr, d_bsh.ptr},
        nullptr
    );
    launch_v72_attn_g1_graph_fwd(
        {kB, kS, kH, kD},
        {d_qn.ptr, d_kn.ptr, d_qgkv.ptr, d_bsh.ptr, d_raw.ptr, d_out_ref.ptr, d_lse_ref.ptr},
        nullptr
    );
    launch_v72_attn_g1_graph_bwd(
        {kB, kS, kH, kD},
        {d_qn.ptr,
         d_kn.ptr,
         d_qgkv.ptr,
         d_bsh.ptr,
         d_raw.ptr,
         d_lse_ref.ptr,
         d_do.ptr,
         d_dqn.ptr,
         d_dkn.ptr,
         d_dqgkv_ref.ptr,
         d_dbsh.ptr},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(
        scfg,
        {d_dbsh.ptr, nullptr, nullptr, nullptr, nullptr, d_dbg_ref.ptr},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        {kB * kS, kH, kD, kEps},
        {d_dqn.ptr,
         d_dkn.ptr,
         d_qgkv.ptr,
         d_gq.ptr,
         d_gk.ptr,
         d_rq.ptr,
         d_rk.ptr,
         d_dqgkv_ref.ptr,
         d_dgq_ref.ptr,
         d_dgk_ref.ptr},
        nullptr
    );

    // Path B: GH200 fused QK + direct 24-edge DF1b fwd & bwd.
    DevBuf<__nv_bfloat16> d_out_gh(bw), d_dqgkv_gh(h_qgkv.size());
    DevBuf<float> d_lse_gh(static_cast<std::size_t>(kB) * kH * kS),
        d_rq_gh(static_cast<std::size_t>(kB) * kS * kH),
        d_rk_gh(static_cast<std::size_t>(kB) * kS * kH), d_dgq_gh(kW), d_dgk_gh(kW),
        d_dbg_gh(static_cast<std::size_t>(kH) * kEdges);
    gh200::AttnG1FusedQkGraphConfig gcfg{kB, kS, kH, kD, kEps, kEdges};
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
            gcfg,
            {d_qgkv.ptr,
             d_gq.ptr,
             d_gk.ptr,
             d_bg.ptr,
             nullptr,
             d_out_gh.ptr,
             d_lse_gh.ptr,
             d_rq_gh.ptr,
             d_rk_gh.ptr},
            nullptr
        )
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
            gcfg,
            {d_qgkv.ptr,
             d_gq.ptr,
             d_gk.ptr,
             d_bg.ptr,
             nullptr,
             d_lse_gh.ptr,
             d_rq_gh.ptr,
             d_rk_gh.ptr,
             d_do.ptr,
             d_dqgkv_gh.ptr,
             d_dgq_gh.ptr,
             d_dgk_gh.ptr,
             d_dbg_gh.ptr},
            nullptr
        )
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_LT(rel_l2_f32(from_bf16(d_out_gh.copy_to()), from_bf16(d_out_ref.copy_to())), 2.0e-2);
    EXPECT_LT(
        rel_l2_f32(from_bf16(d_dqgkv_gh.copy_to()), from_bf16(d_dqgkv_ref.copy_to())),
        2.5e-2
    );
    EXPECT_LT(rel_l2_f32(d_dgq_gh.copy_to(), d_dgq_ref.copy_to()), 2.5e-2);
    EXPECT_LT(rel_l2_f32(d_dgk_gh.copy_to(), d_dgk_ref.copy_to()), 2.5e-2);

    const auto dbg_ref = d_dbg_ref.copy_to();
    const auto dbg_gh = d_dbg_gh.copy_to();
    EXPECT_LT(rel_l2_f32(dbg_gh, dbg_ref), 2.5e-2);
    for (int h = 0; h < kH; ++h) {
        for (int e = 0; e < kEdges; ++e) {
            const std::size_t idx = static_cast<std::size_t>(h * kEdges + e);
            EXPECT_TRUE(std::isfinite(dbg_ref[idx])) << "ref h=" << h << " e=" << e;
            EXPECT_TRUE(std::isfinite(dbg_gh[idx])) << "gh h=" << h << " e=" << e;
            EXPECT_GT(std::fabs(dbg_ref[idx]), 1.0e-6F) << "ref zero grad h=" << h << " e=" << e;
            EXPECT_GT(std::fabs(dbg_gh[idx]), 1.0e-6F) << "gh zero grad h=" << h << " e=" << e;
        }
    }
}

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

}  // namespace
