#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace {

using hydra3::cuda_check;
namespace hk = hydra3::kernels;
using E4 = __nv_fp8_e4m3;
using E5 = __nv_fp8_e5m2;
using Bf16 = __nv_bfloat16;

constexpr float kLnEps = 1e-5f;

#define SKIP_IF_NO_MXFP8()                                       \
    do {                                                         \
        if (!hk::mxfp8_fused_gemm_available()) {                 \
            GTEST_SKIP() << "sm_120a MXFP8 GEMMs not available"; \
        }                                                        \
        hk::prepare_mxfp8_gemm_kernels();                        \
    } while (false)

template <typename T>
class DevBuf {
public:
    explicit DevBuf(std::size_t n) : n_(n) {
        if (n_ > 0U) {
            cuda_check(cudaMalloc(&ptr_, n_ * sizeof(T)), "cudaMalloc");
            cuda_check(cudaMemset(ptr_, 0, n_ * sizeof(T)), "cudaMemset");
        }
    }

    explicit DevBuf(const std::vector<T>& src) : n_(src.size()) {
        if (n_ > 0U) {
            cuda_check(cudaMalloc(&ptr_, n_ * sizeof(T)), "cudaMalloc");
            upload(src);
        }
    }

    static DevBuf scalar(T v) {
        return DevBuf(std::vector<T>{v});
    }

    ~DevBuf() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& src) {
        if (!src.empty()) {
            cuda_check(
                cudaMemcpy(ptr_, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
                "h2d"
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> out(n_);
        if (n_ > 0U) {
            cuda_check(cudaMemcpy(out.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
        }
        return out;
    }

    T* ptr() {
        return ptr_;
    }

    operator T*() {
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t n_ = 0U;
};

float u32_to_f32(std::uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> make_rand(std::mt19937_64& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

template <typename Fp8T>
std::vector<std::uint8_t> quant_fp8(const std::vector<float>& src, float scale) {
    const float inv = 1.0f / scale;
    std::vector<std::uint8_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = Fp8T(src[i] * inv).__x;
    }
    return dst;
}

template <typename Fp8T>
std::vector<float> dequant_fp8(const std::vector<std::uint8_t>& src, float scale) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        Fp8T q{};
        q.__x = src[i];
        dst[i] = static_cast<float>(q) * scale;
    }
    return dst;
}

std::vector<Bf16> to_bf16(const std::vector<float>& src) {
    std::vector<Bf16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

std::vector<float> from_bf16(const std::vector<Bf16>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __bfloat162float(src[i]);
    }
    return dst;
}

std::vector<float> gemm_nt(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int rows,
    int cols,
    int k_dim
) {
    std::vector<float> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* ar = a.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_dim);
        float* cr = out.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
        for (int n = 0; n < cols; ++n) {
            const float* bn =
                b.data() + static_cast<std::size_t>(n) * static_cast<std::size_t>(k_dim);
            double acc = 0.0;
            for (int k = 0; k < k_dim; ++k) {
                acc += static_cast<double>(ar[k]) * static_cast<double>(bn[k]);
            }
            cr[n] = static_cast<float>(acc);
        }
    }
    return out;
}

float max_abs_vec(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) {
        EXPECT_TRUE(std::isfinite(x));
        m = std::max(m, std::fabs(x));
    }
    return m;
}

void check_vecs(
    const std::vector<float>& got,
    const std::vector<float>& ref,
    double min_cos,
    float max_err
) {
    ASSERT_EQ(got.size(), ref.size());
    double dot = 0.0, ng = 0.0, nr = 0.0;
    float me = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "non-finite at " << i;
        ASSERT_TRUE(std::isfinite(ref[i])) << "non-finite ref at " << i;
        const double g = static_cast<double>(got[i]), r = static_cast<double>(ref[i]);
        dot += g * r;
        ng += g * g;
        nr += r * r;
        me = std::max(me, std::fabs(got[i] - ref[i]));
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    EXPECT_GE(cos_sim, min_cos);
    if (max_err >= 0.0f) {
        EXPECT_LE(me, max_err);
    }
}

float bf16_tol(const std::vector<float>& ref) {
    return 0.015f * max_abs_vec(ref) + 0.02f;
}

std::size_t sz(int i) {
    return static_cast<std::size_t>(i);
}

void ln_stats_128(
    const std::vector<float>& x,
    int rows,
    std::vector<float>& mean,
    std::vector<float>& rstd
) {
    mean.resize(sz(rows));
    rstd.resize(sz(rows));
    for (int r = 0; r < rows; ++r) {
        double s1 = 0.0, s2 = 0.0;
        for (int c = 0; c < 128; ++c) {
            const double v = static_cast<double>(x[sz(r) * 128U + sz(c)]);
            s1 += v;
            s2 += v * v;
        }
        const double m = s1 / 128.0;
        mean[sz(r)] = static_cast<float>(m);
        rstd[sz(r)] =
            static_cast<float>(1.0 / std::sqrt(std::max(s2 / 128.0 - m * m, 0.0) + kLnEps));
    }
}

TEST(Mxfp8Gemm, QkvFwdNormalAndTailRows) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{101});
    const float sx = 0.25f, sw = 0.125f, s_out = 0.5f;

    for (int rows : {1, 7, 39, 127, 129, 507, 1024}) {
        const auto rows_s = static_cast<std::size_t>(rows);
        const auto x_q = quant_fp8<E4>(make_rand(rng, rows_s * 128U, -1.5f, 1.5f), sx);
        const auto w_q = quant_fp8<E4>(make_rand(rng, 384U * 128U, -1.2f, 1.2f), sw);
        const auto bias_bf = to_bf16(make_rand(rng, 384U, -0.5f, 0.5f));
        const auto bias_f = from_bf16(bias_bf);

        DevBuf<std::uint8_t> d_x(x_q), d_w(w_q), d_y(rows_s * 384U);
        DevBuf<Bf16> d_b(bias_bf);
        auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw),
             d_inv = DevBuf<float>::scalar(1.0f / s_out);
        DevBuf<std::uint32_t> d_am(1U);

        hk::launch_mxfp8_qkv_fwd_fp8(d_x, d_sx, d_w, d_sw, d_b, d_y, d_inv, d_am, rows, nullptr);
        cuda_check(cudaDeviceSynchronize(), "qkv fwd");

        auto ref = gemm_nt(dequant_fp8<E4>(x_q, sx), dequant_fp8<E4>(w_q, sw), rows, 384, 128);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 384; ++c) {
                ref[sz(r) * 384U + sz(c)] += bias_f[sz(c)];
            }
        }
        const float ref_am = max_abs_vec(ref);
        check_vecs(
            dequant_fp8<E4>(d_y.download(), s_out),
            ref,
            0.995,
            std::max(0.25f, 0.1f * ref_am)
        );
        EXPECT_NEAR(u32_to_f32(d_am.download()[0]), ref_am, 1e-3f + 1e-3f * ref_am);
    }
}

TEST(Mxfp8Gemm, Ff0FwdGeluAndInt8) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{202});
    constexpr int kFf = 384;
    const float sx = 0.25f, sw = 0.25f, s_out = 0.5f;

    for (int rows : {7, 39, 129, 257}) {
        const auto rows_s = static_cast<std::size_t>(rows);
        const auto x_q = quant_fp8<E4>(make_rand(rng, rows_s * 128U, -2.0f, 2.0f), sx);
        const auto w_q = quant_fp8<E4>(make_rand(rng, kFf * 128U, -1.5f, 1.5f), sw);
        auto bias_raw = make_rand(rng, kFf, -1.0f, 1.0f);
        bias_raw[0] = 8.0f;
        bias_raw[1] = -8.0f;
        const auto bias_bf = to_bf16(bias_raw);
        const auto bias_f = from_bf16(bias_bf);

        DevBuf<std::uint8_t> d_x(x_q), d_w(w_q), d_y1(rows_s * kFf), d_y2(rows_s * kFf);
        DevBuf<Bf16> d_b(bias_bf);
        DevBuf<std::int8_t> d_i8(rows_s * kFf);
        auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw),
             d_inv = DevBuf<float>::scalar(1.0f / s_out);
        DevBuf<std::uint32_t> d_am1(1U), d_am2(1U);

        for (bool with_i8 : {true, false}) {
            hk::launch_mxfp8_ff0_fwd_gelu_fp8(
                d_x.ptr(),
                d_sx.ptr(),
                d_w.ptr(),
                d_sw.ptr(),
                d_b.ptr(),
                with_i8 ? d_y1.ptr() : d_y2.ptr(),
                with_i8 ? d_i8.ptr() : nullptr,
                d_inv.ptr(),
                with_i8 ? d_am1.ptr() : d_am2.ptr(),
                rows,
                kFf,
                nullptr
            );
        }
        cuda_check(cudaDeviceSynchronize(), "ff0 sync");

        auto pre_ref = gemm_nt(dequant_fp8<E4>(x_q, sx), dequant_fp8<E4>(w_q, sw), rows, kFf, 128);
        std::vector<float> gelu_ref(pre_ref.size());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < kFf; ++c) {
                const std::size_t idx = sz(r) * kFf + sz(c);
                pre_ref[idx] += bias_f[sz(c)];
                const double xd = static_cast<double>(pre_ref[idx]);
                gelu_ref[idx] =
                    static_cast<float>(0.5 * xd * (1.0 + std::erf(xd * 0.7071067811865475)));
            }
        }
        const auto y1_raw = d_y1.download();
        EXPECT_EQ(y1_raw, d_y2.download());
        check_vecs(dequant_fp8<E4>(y1_raw, s_out), gelu_ref, 0.995, -1.0f);
        EXPECT_NEAR(u32_to_f32(d_am1.download()[0]), max_abs_vec(gelu_ref), 0.05f);

        const auto got_i8 = d_i8.download();
        for (std::size_t i = 0; i < got_i8.size(); ++i) {
            const int rq =
                static_cast<int>(std::nearbyintf(std::clamp(pre_ref[i] * 20.0f, -127.0f, 127.0f)));
            EXPECT_LE(std::abs(static_cast<int>(got_i8[i]) - rq), 1);
        }
    }
}

TEST(Mxfp8Gemm, Ff1DxDgeluBgradE5m2) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{303});
    constexpr int kFf = 384;
    const float s_dy = 0.25f, s_w = 0.125f, s_out = 0.25f;

    for (int rows : {7, 39, 129, 260}) {
        const auto rows_s = static_cast<std::size_t>(rows);
        const auto dy_q = quant_fp8<E5>(make_rand(rng, rows_s * 128U, -1.5f, 1.5f), s_dy);
        const auto wt_q = quant_fp8<E4>(make_rand(rng, kFf * 128U, -1.2f, 1.2f), s_w);
        std::uniform_int_distribution<int> i8_dist(-127, 127);
        std::vector<std::int8_t> pre_i8(rows_s * kFf);
        for (std::int8_t& v : pre_i8) {
            v = static_cast<std::int8_t>(i8_dist(rng));
        }
        const auto init_db = make_rand(rng, kFf, -0.5f, 0.5f);

        DevBuf<std::uint8_t> d_dy(dy_q), d_wt(wt_q), d_dz(rows_s * kFf);
        DevBuf<std::int8_t> d_i8(pre_i8);
        DevBuf<float> d_db(init_db);
        auto d_sdy = DevBuf<float>::scalar(s_dy), d_sw = DevBuf<float>::scalar(s_w),
             d_inv = DevBuf<float>::scalar(1.0f / s_out);
        DevBuf<std::uint32_t> d_am(1U);

        hk::launch_mxfp8_ff1_dx_dgelu_bgrad_e5m2(
            d_dy.ptr(),
            d_sdy.ptr(),
            d_wt.ptr(),
            d_sw.ptr(),
            d_i8.ptr(),
            d_dz.ptr(),
            d_db.ptr(),
            d_inv.ptr(),
            d_am.ptr(),
            rows,
            kFf,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "ff1 bgrad");

        auto dz_ref =
            gemm_nt(dequant_fp8<E5>(dy_q, s_dy), dequant_fp8<E4>(wt_q, s_w), rows, kFf, 128);
        std::vector<float> db_ref = init_db;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < kFf; ++c) {
                const std::size_t idx = sz(r) * kFf + sz(c);
                const double xd = static_cast<double>(pre_i8[idx]) * 0.05;
                const double dg = 0.5 * (1.0 + std::erf(xd * 0.7071067811865475)) +
                    xd * 0.3989422804014327 * std::exp(-0.5 * xd * xd);
                dz_ref[idx] *= static_cast<float>(dg);
                db_ref[sz(c)] += dz_ref[idx];
            }
        }
        check_vecs(dequant_fp8<E5>(d_dz.download(), s_out), dz_ref, 0.995, -1.0f);
        check_vecs(d_db.download(), db_ref, 0.9999, 5e-3f);
        const float ref_am = max_abs_vec(dz_ref);
        EXPECT_NEAR(u32_to_f32(d_am.download()[0]), ref_am, 1e-3f + 1e-3f * ref_am);
    }
}

void run_add_ln(
    bool k384,
    bool fp8_out,
    bool inplace,
    bool null_ro,
    bool stats,
    bool bias,
    int rows,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    const int k_dim = k384 ? 384 : 128;
    const auto rows_s = static_cast<std::size_t>(rows);
    const float sx = 0.25f, sw = 0.125f, s_out = 0.25f;

    const auto x_q =
        quant_fp8<E4>(make_rand(rng, rows_s * static_cast<std::size_t>(k_dim), -1.5f, 1.5f), sx);
    const auto w_q =
        quant_fp8<E4>(make_rand(rng, 128U * static_cast<std::size_t>(k_dim), -1.0f, 1.0f), sw);
    const auto b_bf = to_bf16(make_rand(rng, 128U, -0.4f, 0.4f));
    const auto ri_bf = to_bf16(make_rand(rng, rows_s * 128U, -1.2f, 1.2f));
    const auto g_bf = to_bf16(make_rand(rng, 128U, 0.6f, 1.4f));
    const auto bt_bf = to_bf16(make_rand(rng, 128U, -0.4f, 0.4f));

    DevBuf<std::uint8_t> d_x(x_q), d_w(w_q), d_y8(rows_s * 128U);
    DevBuf<Bf16> d_b(b_bf), d_ri(ri_bf), d_ro(rows_s * 128U), d_g(g_bf), d_bt(bt_bf),
        d_y16(rows_s * 128U);
    DevBuf<float> d_m(rows_s), d_rs(rows_s);
    auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw),
         d_inv = DevBuf<float>::scalar(1.0f / s_out);
    DevBuf<std::uint32_t> d_am(1U);

    const Bf16* pb = bias ? d_b.ptr() : nullptr;
    Bf16* pro = null_ro ? nullptr : (inplace ? d_ri.ptr() : d_ro.ptr());
    float *pm = stats ? d_m.ptr() : nullptr, *prs = stats ? d_rs.ptr() : nullptr;

    if (!k384 || fp8_out) {
        auto fn =
            k384 ? hk::launch_mxfp8_ff2_fwd_add_ln_fp8 : hk::launch_mxfp8_attn_o_fwd_add_ln_fp8;
        fn(d_x,
           d_sx,
           d_w,
           d_sw,
           pb,
           d_ri,
           pro,
           d_g,
           d_bt,
           d_y8,
           pm,
           prs,
           d_inv,
           d_am,
           rows,
           nullptr);
    } else {
        auto* fn = hk::launch_mxfp8_ff2_fwd_add_ln_bf16;
        fn(d_x, d_sx, d_w, d_sw, pb, d_ri, pro, d_g, d_bt, d_y16, pm, prs, rows, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "add_ln");

    const auto b_f = from_bf16(b_bf), ri_f = from_bf16(ri_bf), g_f = from_bf16(g_bf),
               bt_f = from_bf16(bt_bf);
    auto res_ref = gemm_nt(dequant_fp8<E4>(x_q, sx), dequant_fp8<E4>(w_q, sw), rows, 128, k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 128; ++c) {
            res_ref[sz(r) * 128U + sz(c)] +=
                ri_f[sz(r) * 128U + sz(c)] + (bias ? b_f[sz(c)] : 0.0f);
        }
    }
    std::vector<float> y_ref(res_ref.size()), m_ref, rs_ref;
    ln_stats_128(res_ref, rows, m_ref, rs_ref);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 128; ++c) {
            const std::size_t idx = sz(r) * 128U + sz(c);
            y_ref[idx] = (res_ref[idx] - m_ref[sz(r)]) * rs_ref[sz(r)] * g_f[sz(c)] + bt_f[sz(c)];
        }
    }

    if (!null_ro) {
        std::vector<Bf16> res_dl(rows_s * 128U);
        cuda_check(
            cudaMemcpy(res_dl.data(), pro, res_dl.size() * sizeof(Bf16), cudaMemcpyDeviceToHost),
            "res d2h"
        );
        check_vecs(from_bf16(res_dl), res_ref, 0.9999, bf16_tol(res_ref));
    }
    if (stats) {
        check_vecs(d_m.download(), m_ref, 0.9999, 1e-3f);
        check_vecs(d_rs.download(), rs_ref, 0.9999, 1e-3f);
    }
    if (fp8_out) {
        check_vecs(dequant_fp8<E4>(d_y8.download(), s_out), y_ref, 0.995, -1.0f);
        EXPECT_NEAR(u32_to_f32(d_am.download()[0]), max_abs_vec(y_ref), 5e-3f);
    } else {
        check_vecs(from_bf16(d_y16.download()), y_ref, 0.9999, bf16_tol(y_ref));
    }
}

TEST(Mxfp8Gemm, AttnOFwdAddLnFp8) {
    SKIP_IF_NO_MXFP8();
    run_add_ln(false, true, false, false, true, true, 39, std::uint64_t{401});
    run_add_ln(false, true, true, false, false, false, 129, std::uint64_t{402});
    run_add_ln(false, true, false, true, true, true, 257, std::uint64_t{403});
}

TEST(Mxfp8Gemm, Ff2FwdAddLnFp8AndBf16) {
    SKIP_IF_NO_MXFP8();
    for (int rows : {39, 129, 513}) {
        const auto r_u = static_cast<std::uint64_t>(rows);
        run_add_ln(true, true, false, false, true, true, rows, std::uint64_t{500} + r_u);
        run_add_ln(true, true, true, false, false, false, rows, std::uint64_t{510} + r_u);
        run_add_ln(true, false, false, true, true, true, rows, std::uint64_t{520} + r_u);
        run_add_ln(true, false, true, false, false, true, rows, std::uint64_t{530} + r_u);
    }
}

TEST(Mxfp8Gemm, K384DxLnBwdWithAndWithoutFp8) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{606});
    const float s_dy = 0.25f, s_w = 0.125f, s_out = 0.25f;

    for (bool emit_fp8 : {true, false}) {
        for (int rows : {7, 39, 129, 257}) {
            const auto rows_s = static_cast<std::size_t>(rows);
            const auto dy_q = quant_fp8<E5>(make_rand(rng, rows_s * 384U, -1.5f, 1.5f), s_dy);
            const auto wt_q = quant_fp8<E4>(make_rand(rng, 128U * 384U, -1.0f, 1.0f), s_w);
            const auto x_bf = to_bf16(make_rand(rng, rows_s * 128U, -1.5f, 1.5f));
            const auto g_bf = to_bf16(make_rand(rng, 128U, 0.5f, 1.5f));
            const auto dr_init_bf = to_bf16(make_rand(rng, rows_s * 128U, -0.8f, 0.8f));
            const auto dg_init = make_rand(rng, 128U, -0.3f, 0.3f);
            const auto db_init = make_rand(rng, 128U, -0.3f, 0.3f);
            const auto dbp_init = make_rand(rng, 128U, -0.3f, 0.3f);

            const auto x_f = from_bf16(x_bf);
            std::vector<float> m_f, rs_f;
            ln_stats_128(x_f, rows, m_f, rs_f);

            DevBuf<std::uint8_t> d_dy(dy_q), d_wt(wt_q), d_dx8(rows_s * 128U);
            DevBuf<Bf16> d_x(x_bf), d_g(g_bf), d_dr(dr_init_bf);
            DevBuf<float> d_m(m_f), d_rs(rs_f), d_dg(dg_init), d_db(db_init), d_dbp(dbp_init);
            auto d_sdy = DevBuf<float>::scalar(s_dy), d_sw = DevBuf<float>::scalar(s_w),
                 d_inv = DevBuf<float>::scalar(1.0f / s_out);
            DevBuf<std::uint32_t> d_am(1U);

            hk::launch_mxfp8_k384_dx_ln_bwd(
                d_dy.ptr(),
                d_sdy.ptr(),
                d_wt.ptr(),
                d_sw.ptr(),
                d_x.ptr(),
                d_g.ptr(),
                d_m.ptr(),
                d_rs.ptr(),
                d_dr.ptr(),
                d_dg.ptr(),
                d_db.ptr(),
                emit_fp8 ? d_dbp.ptr() : nullptr,
                emit_fp8 ? d_dx8.ptr() : nullptr,
                emit_fp8 ? d_inv.ptr() : nullptr,
                emit_fp8 ? d_am.ptr() : nullptr,
                rows,
                nullptr
            );
            cuda_check(cudaDeviceSynchronize(), "k384 dx ln bwd");

            const auto dy_ln =
                gemm_nt(dequant_fp8<E5>(dy_q, s_dy), dequant_fp8<E4>(wt_q, s_w), rows, 128, 384);
            const auto g_f = from_bf16(g_bf), dr_init_f = from_bf16(dr_init_bf);
            std::vector<float> dr_ref(dr_init_f.size()), dg_ref = dg_init, db_ref = db_init,
                                                         dbp_ref = dbp_init;
            for (int r = 0; r < rows; ++r) {
                const float m = m_f[sz(r)], rs = rs_f[sz(r)];
                double s1 = 0.0, s2 = 0.0;
                for (int c = 0; c < 128; ++c) {
                    const std::size_t idx = sz(r) * 128U + sz(c);
                    const double xh = (static_cast<double>(x_f[idx]) - m) * rs;
                    const double dy_v = static_cast<double>(dy_ln[idx]);
                    dg_ref[sz(c)] += static_cast<float>(dy_v * xh);
                    db_ref[sz(c)] += static_cast<float>(dy_v);
                    const double gdy = dy_v * static_cast<double>(g_f[sz(c)]);
                    s1 += gdy;
                    s2 += gdy * xh;
                }
                s1 /= 128.0;
                s2 /= 128.0;
                for (int c = 0; c < 128; ++c) {
                    const std::size_t idx = sz(r) * 128U + sz(c);
                    const double xh = (static_cast<double>(x_f[idx]) - m) * rs;
                    const double gdy =
                        static_cast<double>(dy_ln[idx]) * static_cast<double>(g_f[sz(c)]);
                    const float dx_v = static_cast<float>(
                        rs * (gdy - s1 - xh * s2) + static_cast<double>(dr_init_f[idx])
                    );
                    dr_ref[idx] = dx_v;
                    dbp_ref[sz(c)] += dx_v;
                }
            }
            check_vecs(from_bf16(d_dr.download()), dr_ref, 0.9999, bf16_tol(dr_ref));
            check_vecs(d_dg.download(), dg_ref, 0.999, 1e-2f);
            check_vecs(d_db.download(), db_ref, 0.999, 1e-2f);
            if (emit_fp8) {
                check_vecs(d_dbp.download(), dbp_ref, 0.999, 2e-2f);
                check_vecs(dequant_fp8<E5>(d_dx8.download(), s_out), dr_ref, 0.995, -1.0f);
                EXPECT_NEAR(u32_to_f32(d_am.download()[0]), max_abs_vec(dr_ref), 5e-2f);
            }
        }
    }
}

TEST(Mxfp8Gemm, K128AndK384Bf16Linear) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{707});
    const float sx = 0.25f, sw = 0.125f;

    for (int rows : {7, 39, 129, 257}) {
        const auto rows_s = static_cast<std::size_t>(rows);
        for (int out_cols : {128, 256, 384}) {
            const auto out_s = static_cast<std::size_t>(out_cols);
            const auto x_q = quant_fp8<E4>(make_rand(rng, rows_s * 128U, -1.5f, 1.5f), sx);
            const auto w_q = quant_fp8<E4>(make_rand(rng, out_s * 128U, -1.2f, 1.2f), sw);
            DevBuf<std::uint8_t> d_x(x_q), d_w(w_q);
            DevBuf<Bf16> d_c(rows_s * out_s);
            auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw);
            hk::launch_mxfp8_k128_fwd_bf16(d_x, d_sx, d_w, d_sw, d_c, rows, out_cols, nullptr);
            cuda_check(cudaDeviceSynchronize(), "k128 fwd bf16");
            const auto ref =
                gemm_nt(dequant_fp8<E4>(x_q, sx), dequant_fp8<E4>(w_q, sw), rows, out_cols, 128);
            check_vecs(from_bf16(d_c.download()), ref, 0.9999, bf16_tol(ref));
        }
        for (int k_dim : {128, 384}) {
            const auto k_s = static_cast<std::size_t>(k_dim);
            const auto dy_q = quant_fp8<E5>(make_rand(rng, rows_s * k_s, -1.5f, 1.5f), sx);
            const auto wt_q = quant_fp8<E4>(make_rand(rng, 128U * k_s, -1.0f, 1.0f), sw);
            DevBuf<std::uint8_t> d_dy(dy_q), d_wt(wt_q);
            DevBuf<Bf16> d_dx(rows_s * 128U);
            auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw);
            auto fn =
                (k_dim == 128) ? hk::launch_mxfp8_k128_dx_bf16 : hk::launch_mxfp8_k384_dx_bf16;
            fn(d_dy, d_sx, d_wt, d_sw, d_dx, rows, nullptr);
            cuda_check(cudaDeviceSynchronize(), "dx bf16");
            const auto ref =
                gemm_nt(dequant_fp8<E5>(dy_q, sx), dequant_fp8<E4>(wt_q, sw), rows, 128, k_dim);
            check_vecs(from_bf16(d_dx.download()), ref, 0.9999, bf16_tol(ref));
        }
    }
}

TEST(Mxfp8Gemm, DwSplitKAllShapesAndAccumulate) {
    SKIP_IF_NO_MXFP8();
    std::mt19937_64 rng(std::uint64_t{808});
    const float s_dy = 0.25f, s_x = 0.125f;

    for (auto [out_dim, in_dim] :
         std::vector<std::pair<int, int>>{{128, 128}, {384, 128}, {128, 384}}) {
        const auto out_s = static_cast<std::size_t>(out_dim),
                   in_s = static_cast<std::size_t>(in_dim), dw_n = out_s * in_s;
        for (int rows : {39, 127, 256, 2048, 19968}) {
            const auto rows_s = static_cast<std::size_t>(rows);
            const auto dy_q = quant_fp8<E5>(make_rand(rng, rows_s * out_s, -0.5f, 0.5f), s_dy);
            const auto x_q = quant_fp8<E4>(make_rand(rng, rows_s * in_s, -0.5f, 0.5f), s_x);
            const auto init_acc = make_rand(rng, dw_n, -2.0f, 2.0f);

            DevBuf<std::uint8_t> d_dy(dy_q), d_x(x_q);
            DevBuf<float> d_dw(std::vector<float>(dw_n, -7.25f));
            auto d_sdy = DevBuf<float>::scalar(s_dy), d_sx = DevBuf<float>::scalar(s_x);

            std::vector<float> got_ovw, got_acc;
            for (bool acc : {false, true}) {
                if (acc) {
                    d_dw.upload(init_acc);
                }
                hk::launch_mxfp8_dw_fp32(
                    d_dy,
                    d_sdy,
                    d_x,
                    d_sx,
                    d_dw,
                    rows,
                    out_dim,
                    in_dim,
                    acc,
                    nullptr
                );
                cuda_check(cudaDeviceSynchronize(), "dw");
                (acc ? got_acc : got_ovw) = d_dw.download();
            }

            const auto dy_dq = dequant_fp8<E5>(dy_q, s_dy), x_dq = dequant_fp8<E4>(x_q, s_x);
            std::vector<float> ref(dw_n, 0.0f);
            for (int r = 0; r < rows; ++r) {
                const float* dy_r = dy_dq.data() + static_cast<std::size_t>(r) * out_s;
                const float* x_r = x_dq.data() + static_cast<std::size_t>(r) * in_s;
                for (int o = 0; o < out_dim; ++o) {
                    const float dv = dy_r[o];
                    float* ref_o = ref.data() + static_cast<std::size_t>(o) * in_s;
                    for (int i = 0; i < in_dim; ++i) {
                        ref_o[i] += dv * x_r[i];
                    }
                }
            }
            check_vecs(got_ovw, ref, 0.9999, 5e-3f + 1e-4f * max_abs_vec(ref));
            std::vector<float> ref_acc(dw_n);
            for (std::size_t k = 0; k < dw_n; ++k) {
                ref_acc[k] = init_acc[k] + ref[k];
            }
            check_vecs(got_acc, ref_acc, 0.9999, 5e-3f + 1e-4f * max_abs_vec(ref_acc));
        }
    }
}

TEST(Mxfp8Gemm, ZeroInputsAndScaleInvariance) {
    SKIP_IF_NO_MXFP8();
    constexpr int kRows = 39;
    DevBuf<std::uint8_t> d_x0(kRows * 384U), d_w0(384U * 384U), d_y8(kRows * 384U);
    DevBuf<Bf16> d_b0(384U), d_y16(kRows * 384U), d_c1(kRows * 128U), d_c2(kRows * 128U);
    DevBuf<float> d_dw(128U * 128U);
    auto d_s1 = DevBuf<float>::scalar(1.0f), d_s05 = DevBuf<float>::scalar(0.5f);
    DevBuf<std::uint32_t> d_am(1U);

    hk::launch_mxfp8_qkv_fwd_fp8(d_x0, d_s1, d_w0, d_s1, d_b0, d_y8, d_s1, d_am, kRows, nullptr);
    hk::launch_mxfp8_k128_fwd_bf16(d_x0, d_s1, d_w0, d_s1, d_y16, kRows, 128, nullptr);
    hk::launch_mxfp8_dw_fp32(d_x0, d_s1, d_x0, d_s1, d_dw, kRows, 128, 128, false, nullptr);
    cuda_check(cudaDeviceSynchronize(), "zero sync");

    for (const auto& zvec :
         {dequant_fp8<E4>(d_y8.download(), 1.0f), from_bf16(d_y16.download()), d_dw.download()}) {
        for (float v : zvec) {
            EXPECT_EQ(v, 0.0f);
        }
    }
    EXPECT_EQ(u32_to_f32(d_am.download()[0]), 0.0f);

    std::mt19937_64 rng(std::uint64_t{909});
    const auto x_raw = make_rand(rng, kRows * 128U, 0.25f, 2.0f);
    std::vector<float> x_2x(x_raw.size());
    for (std::size_t i = 0; i < x_raw.size(); ++i) {
        x_2x[i] = 2.0f * x_raw[i];
    }
    DevBuf<std::uint8_t> d_x1(quant_fp8<E4>(x_raw, 1.0f)), d_x2(quant_fp8<E4>(x_2x, 1.0f)),
        d_w(quant_fp8<E4>(make_rand(rng, 128U * 128U, -1.0f, 1.0f), 1.0f));
    for (int p = 0; p < 2; ++p) {
        hk::launch_mxfp8_k128_fwd_bf16(
            p == 0 ? d_x1.ptr() : d_x2.ptr(),
            p == 0 ? d_s1.ptr() : d_s05.ptr(),
            d_w.ptr(),
            d_s1.ptr(),
            p == 0 ? d_c1.ptr() : d_c2.ptr(),
            kRows,
            128,
            nullptr
        );
    }
    cuda_check(cudaDeviceSynchronize(), "scale inv");
    EXPECT_EQ(from_bf16(d_c1.download()), from_bf16(d_c2.download()));
}

TEST(Mxfp8Gemm, Sm120aFfnFwdAndFf2DxParity) {
    if (!hk::sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a fused FFN kernels not available";
    }
    hk::prepare_mxfp8_ffn_sm120a_kernels();
    EXPECT_TRUE(hk::sm120a_ffn_fused_supported(257, 512, 1408));
    EXPECT_FALSE(hk::sm120a_ffn_fused_supported(257, 500, 1408));

    std::mt19937_64 rng(std::uint64_t{1201});
    constexpr int kW = 512, kF = 1408;
    const float sx = 0.25f, sw = 0.125f, s0 = 0.5f, s2 = 0.25f;
    const auto w0_q = quant_fp8<E4>(make_rand(rng, sz(kF * kW), -1.2f, 1.2f), sw);
    const auto w2_q = quant_fp8<E4>(make_rand(rng, sz(kW * kF), -1.2f, 1.2f), sw);
    const auto w0_dq = dequant_fp8<E4>(w0_q, sw), w2_dq = dequant_fp8<E4>(w2_q, sw);
    auto b_raw = make_rand(rng, sz(kF), -0.8f, 0.8f);
    b_raw[0] = 8.0f;
    b_raw[1] = -8.0f;
    const auto b_bf = to_bf16(b_raw);
    const auto b_f = from_bf16(b_bf);
    DevBuf<std::uint8_t> d_w0(w0_q), d_w2(w2_q);
    DevBuf<Bf16> d_b(b_bf);
    auto d_sx = DevBuf<float>::scalar(sx), d_sw = DevBuf<float>::scalar(sw);
    auto d_i0 = DevBuf<float>::scalar(1.0f / s0), d_i2 = DevBuf<float>::scalar(1.0f / s2);
    auto dgelu = [](std::int8_t qi) {
        const double x = static_cast<double>(qi) * 0.05;
        return 0.5 * (1.0 + std::erf(x * 0.7071067811865475)) +
            x * 0.3989422804014327 * std::exp(-0.5 * x * x);
    };

    for (int rows : {1, 39, 127, 257, 9984}) {
        const std::size_t n_rf = sz(rows) * sz(kF), n_rw = sz(rows) * sz(kW);
        const auto x_q = quant_fp8<E4>(make_rand(rng, n_rw, -1.5f, 1.5f), sx);
        const auto dy_q = quant_fp8<E5>(make_rand(rng, n_rw, -1.0f, 1.0f), sx);
        const auto x_dq = dequant_fp8<E4>(x_q, sx), dy_dq = dequant_fp8<E5>(dy_q, sx);
        std::vector<std::int8_t> pre_i8(n_rf);
        std::vector<double> dy_sum(sz(kW), 0.0);
        std::uniform_int_distribution<int> idist(-127, 127);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; rows > 257 && k < kW; ++k) {
                dy_sum[sz(k)] += static_cast<double>(dy_dq[sz(r) * sz(kW) + sz(k)]);
            }
            for (int c = 0; c < kF; ++c) {
                const int qv = (rows <= 257) ? idist(rng) : (((c * 17) % 255) - 127);
                pre_i8[sz(r) * sz(kF) + sz(c)] = static_cast<std::int8_t>(qv);
            }
        }
        const auto init_db =
            (rows == 257) ? make_rand(rng, sz(kF), -1.5f, 1.5f) : std::vector<float>(sz(kF), 0.0f);
        DevBuf<std::uint8_t> d_x(x_q), d_dy(dy_q), d_y1(n_rf), d_y2(n_rf), d_dz(n_rf);
        DevBuf<std::int8_t> d_i8(n_rf), d_pre(pre_i8);
        DevBuf<float> d_db(init_db);
        DevBuf<std::uint32_t> d_a1(1U), d_a2(1U), d_a3(1U);

        auto* f0 = hk::launch_mxfp8_ff0_fwd_gelu_fp8_sm120a;
        auto* f2 = hk::launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a;
        for (int m = 0; m < ((rows == 39) ? 3 : 2); ++m) {
            const bool tr = (m == 0), nb = (m == 2);
            const Bf16* bp = nb ? nullptr : d_b.ptr();
            auto* yp = tr ? d_y1.ptr() : (nb ? d_dz.ptr() : d_y2.ptr());
            auto* ip = tr ? d_i8.ptr() : nullptr;
            auto* ap = nb ? nullptr : (tr ? d_a1.ptr() : d_a2.ptr());
            f0(d_x, d_sx, d_w0, d_sw, bp, yp, ip, d_i0, ap, rows, kW, kF, nullptr);
        }
        for (int m = 0; m < ((rows == 39) ? 2 : 1); ++m) {
            float* dbp = (m == 0) ? d_db.ptr() : nullptr;
            auto* ap = (m == 0) ? d_a3.ptr() : nullptr;
            f2(d_dy, d_sx, d_w2, d_sw, d_pre, d_dz, dbp, d_i2, ap, rows, kW, kF, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "sm120a ffn");

        const auto y1 = d_y1.download(), dz = d_dz.download();
        const auto y1_dq = dequant_fp8<E4>(y1, s0), dz_dq = dequant_fp8<E5>(dz, s2);
        const auto got_i8 = d_i8.download();
        EXPECT_EQ(y1, d_y2.download());
        EXPECT_EQ(d_a1.download()[0], d_a2.download()[0]);

        std::vector<float> g0, r0, g2, r2, ref_db = init_db;
        const int step = (rows <= 257) ? 1 : 509;
        for (int r = 0; r < rows;
             r = (r + step < rows) ? (r + step) : ((r == rows - 1) ? rows : rows - 1)) {
            const float* xr = x_dq.data() + sz(r) * sz(kW);
            const float* dyr = dy_dq.data() + sz(r) * sz(kW);
            for (int c = 0; c < kF; ++c) {
                const std::size_t idx = sz(r) * sz(kF) + sz(c);
                double a0 = 0.0, a2 = 0.0;
                for (int k = 0; k < kW; ++k) {
                    const float w0v = w0_dq[sz(c) * sz(kW) + sz(k)];
                    const float w2v = w2_dq[sz(k) * sz(kF) + sz(c)];
                    a0 += static_cast<double>(xr[k]) * static_cast<double>(w0v);
                    a2 += static_cast<double>(dyr[k]) * static_cast<double>(w2v);
                }
                const float pre = static_cast<float>(a0) + b_f[sz(c)];
                const double xd = static_cast<double>(pre);
                r0.push_back(
                    static_cast<float>(0.5 * xd * (1.0 + std::erf(xd * 0.7071067811865475)))
                );
                g0.push_back(y1_dq[idx]);
                const int rq =
                    static_cast<int>(std::nearbyintf(std::clamp(pre * 20.0f, -127.0f, 127.0f)));
                EXPECT_LE(std::abs(static_cast<int>(got_i8[idx]) - rq), 1);

                const float dzv = static_cast<float>(a2 * dgelu(pre_i8[idx]));
                if (rows <= 257) {
                    ref_db[sz(c)] += dzv;
                }
                r2.push_back(dzv);
                g2.push_back(dz_dq[idx]);
            }
        }
        for (int c = 0; rows > 257 && c < kF; ++c) {
            double dc = 0.0;
            for (int k = 0; k < kW; ++k) {
                dc += dy_sum[sz(k)] * static_cast<double>(w2_dq[sz(k) * sz(kF) + sz(c)]);
            }
            ref_db[sz(c)] += static_cast<float>(dc * dgelu(pre_i8[sz(c)]));
        }
        check_vecs(g0, r0, 0.995, -1.0f);
        check_vecs(g2, r2, 0.995, -1.0f);
        check_vecs(d_db.download(), ref_db, 0.9999, 5e-3f + 1e-3f * max_abs_vec(ref_db));
        const float am0 = u32_to_f32(d_a1.download()[0]), am2 = u32_to_f32(d_a3.download()[0]);
        EXPECT_GE(am0, max_abs_vec(r0) - 0.05f);
        EXPECT_GE(am2, max_abs_vec(r2) - 1e-2f);
        if (rows <= 257) {
            EXPECT_LE(am0, max_abs_vec(r0) + 0.05f);
            EXPECT_LE(am2, max_abs_vec(r2) + 1e-2f);
        }
    }
}

}  // namespace
