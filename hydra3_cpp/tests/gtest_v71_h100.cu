#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_ffn_evt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
namespace vk = hydra3::v71::kernels;

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    Sz n = 0U;

    explicit DevBuf(Sz count) : n(count) {
        hydra3::cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "DevBuf alloc");
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) const {
        hydra3::cuda_check(
            cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice),
            "DevBuf upload"
        );
    }

    void zero() const {
        hydra3::cuda_check(cudaMemset(ptr, 0, n * sizeof(T)), "DevBuf zero");
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> h(n);
        hydra3::cuda_check(
            cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost),
            "DevBuf download"
        );
        return h;
    }
};

[[nodiscard]] std::vector<float> rand_f32(Sz n, std::uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

[[nodiscard]] std::vector<Bf16> to_bf16(const std::vector<float>& src) {
    std::vector<Bf16> dst(src.size());
    for (Sz i = 0U; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

[[nodiscard]] std::vector<float> from_bf16(const std::vector<Bf16>& src) {
    std::vector<float> dst(src.size());
    for (Sz i = 0U; i < src.size(); ++i) {
        dst[i] = __bfloat162float(src[i]);
    }
    return dst;
}

[[nodiscard]] float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    for (Sz i = 0U; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

[[nodiscard]] std::uint16_t max_bf16_ulp_diff(
    const std::vector<Bf16>& a,
    const std::vector<Bf16>& b
) {
    EXPECT_EQ(a.size(), b.size());
    auto ord = [](Bf16 x) noexcept -> std::int32_t {
        const std::uint16_t u = __bfloat16_as_ushort(x);
        return ((u & 0x8000U) != 0U) ? -static_cast<std::int32_t>(u & 0x7FFFU)
                                     : static_cast<std::int32_t>(u);
    };
    std::uint16_t mx = 0U;
    for (Sz i = 0U; i < a.size(); ++i) {
        const std::int32_t d = std::abs(ord(a[i]) - ord(b[i]));
        mx = std::max(mx, static_cast<std::uint16_t>(d));
    }
    return mx;
}

TEST(V71H100Opt, GeluFwdBwdParity) {
    constexpr int kRows = 128;
    constexpr int kF = 1408;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kF);
    const auto hx = rand_f32(n, 101U, -4.0F, 4.0F);
    const auto hb = rand_f32(kF, 102U, -0.5F, 0.5F);
    const auto hdy = rand_f32(n, 103U, -1.0F, 1.0F);
    const auto hxb = to_bf16(hx);
    const auto hdyb = to_bf16(hdy);

    DevBuf<Bf16> d_x(n), d_dy(n), d_y_ref(n), d_pre_ref(n), d_dx_ref(n);
    DevBuf<Bf16> d_y_h(n), d_pre_h(n), d_dx_h(n);
    DevBuf<float> d_b(kF), d_db_ref(kF), d_db_h(kF);
    d_x.upload(hxb);
    d_dy.upload(hdyb);
    d_b.upload(hb);
    d_db_ref.zero();
    d_db_h.zero();

    const vk::GeluErffConfig cfg{kRows, kF, true};
    vk::GeluBf16G4Views fv_ref{};
    fv_ref.x_bf16_in = d_x.ptr;
    fv_ref.bias = d_b.ptr;
    fv_ref.y_bf16_out = d_y_ref.ptr;
    fv_ref.pre_bf16_out = d_pre_ref.ptr;
    vk::launch_v71_gelu_erff_fwd_bf16_g4(cfg, fv_ref, nullptr);

    vk::GeluBf16G4Views fv_h = fv_ref;
    fv_h.y_bf16_out = d_y_h.ptr;
    fv_h.pre_bf16_out = d_pre_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_gelu_erff_fwd_bf16_h100(cfg, fv_h, nullptr));

    vk::GeluBf16G4Views bv_ref{};
    bv_ref.x_bf16_in = d_x.ptr;
    bv_ref.bias = d_b.ptr;
    bv_ref.dy_bf16 = d_dy.ptr;
    bv_ref.y_bf16_out = d_dx_ref.ptr;
    bv_ref.dbias = d_db_ref.ptr;
    vk::launch_v71_gelu_erff_bwd_bf16_g4(cfg, bv_ref, nullptr);

    vk::GeluBf16G4Views bv_h = bv_ref;
    bv_h.y_bf16_out = d_dx_h.ptr;
    bv_h.dbias = d_db_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_gelu_erff_bwd_bf16_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "gelu sync");

    EXPECT_EQ(max_bf16_ulp_diff(d_pre_ref.download(), d_pre_h.download()), 0U);
    EXPECT_LE(max_bf16_ulp_diff(d_y_ref.download(), d_y_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_dx_ref.download(), d_dx_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_db_ref.download(), d_db_h.download()), 1e-3F);
}

TEST(V71H100Opt, QkRmsNormBwdParity) {
    constexpr int kRows = 156;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_qgkv = static_cast<Sz>(kRows) * static_cast<Sz>(4 * kW);
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_dq(n_qk), d_dk(n_qk), d_out_ref(n_qgkv), d_out_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW), d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 201U, -1.5F, 1.5F)));
    d_dq.upload(to_bf16(rand_f32(n_qk, 202U, -1.0F, 1.0F)));
    d_dk.upload(to_bf16(rand_f32(n_qk, 203U, -1.0F, 1.0F)));
    d_qg.upload(rand_f32(kW, 204U, 0.5F, 1.5F));
    d_kg.upload(rand_f32(kW, 205U, 0.5F, 1.5F));
    d_out_ref.zero();
    d_out_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    const vk::QkRmsNormConfig cfg{kRows, kH, kHd, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4BwdViews v_ref{};
    v_ref.qgkv_bf16 = d_qgkv.ptr;
    v_ref.dq_norm_bf16 = d_dq.ptr;
    v_ref.dk_norm_bf16 = d_dk.ptr;
    v_ref.q_gamma = d_qg.ptr;
    v_ref.k_gamma = d_kg.ptr;
    v_ref.dqgkv_bf16_out = d_out_ref.ptr;
    v_ref.dq_gamma = d_dqg_ref.ptr;
    v_ref.dk_gamma = d_dkg_ref.ptr;
    vk::launch_v71_qk_rmsnorm_bwd_bf16_g4(cfg, v_ref, nullptr);

    vk::QkRmsNormBf16G4BwdViews v_h = v_ref;
    v_h.dqgkv_bf16_out = d_out_h.ptr;
    v_h.dq_gamma = d_dqg_h.ptr;
    v_h.dk_gamma = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_qk_rmsnorm_bwd_bf16_h100(cfg, v_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "qk bwd sync");

    EXPECT_LE(max_abs_diff(from_bf16(d_out_ref.download()), from_bf16(d_out_h.download())), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 1e-3F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 1e-3F);
}

TEST(V71H100Opt, Pma4FwdBwdParity) {
    constexpr int kB = 16;
    constexpr int kT = 39;
    constexpr int kSeeds = 4;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_kv = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_q = static_cast<Sz>(kSeeds) * static_cast<Sz>(kW);
    const Sz n_pool = static_cast<Sz>(kB) * static_cast<Sz>(kSeeds) * static_cast<Sz>(kW);
    const Sz n_prob =
        static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kSeeds) * static_cast<Sz>(kT);

    DevBuf<float> d_sq(n_q), d_kp(n_kv), d_vp(n_kv), d_dp(n_pool);
    DevBuf<float> d_pool_ref(n_pool), d_prob_ref(n_prob), d_pool_h(n_pool), d_prob_h(n_prob);
    DevBuf<float> d_dsq_ref(n_q), d_dk_ref(n_kv), d_dv_ref(n_kv);
    DevBuf<float> d_dsq_h(n_q), d_dk_h(n_kv), d_dv_h(n_kv);
    d_sq.upload(rand_f32(n_q, 301U, -1.0F, 1.0F));
    d_kp.upload(rand_f32(n_kv, 302U, -1.0F, 1.0F));
    d_vp.upload(rand_f32(n_kv, 303U, -1.0F, 1.0F));
    d_dp.upload(rand_f32(n_pool, 304U, -1.0F, 1.0F));
    d_dsq_ref.zero();
    d_dsq_h.zero();

    const vk::Pma4Config cfg{kB, kT, kSeeds, kH, kHd};
    vk::launch_v71_pma4_fwd(
        cfg,
        {d_sq.ptr, d_kp.ptr, d_vp.ptr, d_pool_ref.ptr, d_prob_ref.ptr},
        nullptr
    );
    EXPECT_TRUE(
        vk::try_launch_v71_pma4_fwd_h100(
            cfg,
            {d_sq.ptr, d_kp.ptr, d_vp.ptr, d_pool_h.ptr, d_prob_h.ptr},
            nullptr
        )
    );

    vk::launch_v71_pma4_bwd(
        cfg,
        {d_sq.ptr,
         d_kp.ptr,
         d_vp.ptr,
         d_prob_ref.ptr,
         d_dp.ptr,
         d_dsq_ref.ptr,
         d_dk_ref.ptr,
         d_dv_ref.ptr},
        nullptr
    );
    EXPECT_TRUE(
        vk::try_launch_v71_pma4_bwd_h100(
            cfg,
            {d_sq.ptr,
             d_kp.ptr,
             d_vp.ptr,
             d_prob_h.ptr,
             d_dp.ptr,
             d_dsq_h.ptr,
             d_dk_h.ptr,
             d_dv_h.ptr},
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "pma4 sync");

    EXPECT_LE(max_abs_diff(d_prob_ref.download(), d_prob_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_pool_ref.download(), d_pool_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dk_ref.download(), d_dk_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dv_ref.download(), d_dv_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dsq_ref.download(), d_dsq_h.download()), 1e-4F);
}

TEST(V71H100Opt, AttnResFwdBwdParity) {
    constexpr int kRows = 156;
    constexpr int kW = 512;
    constexpr int kQ = 9;
    constexpr int kSrc = 3;
    const Sz n_bank = static_cast<Sz>(kQ) * static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_row = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_ar = static_cast<Sz>(kQ) * static_cast<Sz>(kRows) * static_cast<Sz>(kQ);
    const Sz n_mda = static_cast<Sz>(kQ) * static_cast<Sz>(kRows);
    const Sz n_coeff = static_cast<Sz>(kQ - kSrc) * static_cast<Sz>(kRows);

    DevBuf<Bf16> d_vb(n_bank), d_dyb(n_bank), d_px(n_row);
    DevBuf<Bf16> d_x_ref(n_row), d_ln_ref(n_row), d_x_h(n_row), d_ln_h(n_row);
    DevBuf<Bf16> d_dx_ref(n_row), d_dx_h(n_row), d_cf_ref(n_coeff), d_cf_h(n_coeff);
    DevBuf<float> d_qs(static_cast<Sz>(kQ) * static_cast<Sz>(kW)), d_g(kW);
    DevBuf<float> d_a_ref(static_cast<Sz>(kRows) * static_cast<Sz>(kQ)),
        d_r_ref(static_cast<Sz>(kRows) * static_cast<Sz>(kQ));
    DevBuf<float> d_a_h(static_cast<Sz>(kRows) * static_cast<Sz>(kQ)),
        d_r_h(static_cast<Sz>(kRows) * static_cast<Sz>(kQ));
    DevBuf<float> d_lrs_ref(kRows), d_lrs_h(kRows);
    DevBuf<float> d_ab(n_ar), d_rb(n_ar), d_mda(n_mda), d_dg_ref(kW), d_dg_h(kW);

    d_vb.upload(to_bf16(rand_f32(n_bank, 401U, -1.0F, 1.0F)));
    d_dyb.upload(to_bf16(rand_f32(n_bank, 402U, -0.5F, 0.5F)));
    d_px.upload(to_bf16(rand_f32(n_row, 403U, -1.0F, 1.0F)));
    d_qs.upload(rand_f32(static_cast<Sz>(kQ) * static_cast<Sz>(kW), 404U, -0.5F, 0.5F));
    d_g.upload(rand_f32(kW, 405U, 0.5F, 1.5F));
    d_ab.upload(rand_f32(n_ar, 406U, 0.05F, 0.3F));
    d_rb.upload(rand_f32(n_ar, 407U, 0.5F, 1.5F));
    d_mda.upload(rand_f32(n_mda, 408U, -0.5F, 0.5F));
    d_dg_ref.zero();
    d_dg_h.zero();

    const vk::SublayerAttnResConfig fcfg{kRows, kW, kQ, kQ, 1e-6F};
    vk::AttnResRmsNormBf16G4FwdViews fv_ref{};
    fv_ref.v_bank_bf16 = d_vb.ptr;
    fv_ref.query = d_qs.ptr;
    fv_ref.norm_gamma = d_g.ptr;
    fv_ref.x_in_bf16_out = d_x_ref.ptr;
    fv_ref.ln_bf16_out = d_ln_ref.ptr;
    fv_ref.ln_rstd_out = d_lrs_ref.ptr;
    fv_ref.alpha_out = d_a_ref.ptr;
    fv_ref.rstd_out = d_r_ref.ptr;
    vk::launch_v71_attnres_rmsnorm_fwd_bf16_g4(fcfg, fv_ref, nullptr);

    vk::AttnResRmsNormBf16G4FwdViews fv_h = fv_ref;
    fv_h.x_in_bf16_out = d_x_h.ptr;
    fv_h.ln_bf16_out = d_ln_h.ptr;
    fv_h.ln_rstd_out = d_lrs_h.ptr;
    fv_h.alpha_out = d_a_h.ptr;
    fv_h.rstd_out = d_r_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fcfg, fv_h, 2, nullptr));

    vk::AttnResPullPostNormBf16G4BwdViews bv_ref{};
    bv_ref.v_bank_bf16 = d_vb.ptr;
    bv_ref.queries = d_qs.ptr;
    bv_ref.dy_bank_bf16 = d_dyb.ptr;
    bv_ref.alpha_bank = d_ab.ptr;
    bv_ref.rstd_bank = d_rb.ptr;
    bv_ref.mean_da_bank = d_mda.ptr;
    bv_ref.src_index = kSrc;
    bv_ref.total_queries = kQ;
    bv_ref.post_gamma = d_g.ptr;
    bv_ref.dx_bf16_out = d_dx_ref.ptr;
    bv_ref.dgamma_post = d_dg_ref.ptr;
    bv_ref.post_x_bf16_in = d_px.ptr;
    bv_ref.coeff_bf16_out = d_cf_ref.ptr;
    vk::launch_v71_attnres_pull_postnorm_bwd_bf16_g4(fcfg, bv_ref, nullptr);

    vk::AttnResPullPostNormBf16G4BwdViews bv_h = bv_ref;
    bv_h.dx_bf16_out = d_dx_h.ptr;
    bv_h.dgamma_post = d_dg_h.ptr;
    bv_h.coeff_bf16_out = d_cf_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(fcfg, bv_h, kQ, 2, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "attnres sync");

    EXPECT_LE(max_bf16_ulp_diff(d_x_ref.download(), d_x_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_ln_ref.download(), d_ln_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_a_ref.download(), d_a_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_r_ref.download(), d_r_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_lrs_ref.download(), d_lrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dx_ref.download()), from_bf16(d_dx_h.download())), 1e-3F);
    EXPECT_LE(max_bf16_ulp_diff(d_cf_ref.download(), d_cf_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_h.download()), 5e-3F);
}

TEST(V71H100Opt, AttnG1TcFwdBwdParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    const Sz n_qk = static_cast<Sz>(kB) * static_cast<Sz>(kS) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);

    DevBuf<Bf16> d_q(n_qk), d_k(n_qk), d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk), d_raw_h(n_qk);
    DevBuf<Bf16> d_dq_ref(n_qk), d_dk_ref(n_qk), d_dgv_ref(n_qgkv);
    DevBuf<Bf16> d_dq_h(n_qk), d_dk_h(n_qk), d_dgv_h(n_qgkv);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse), d_st_ref(kH * 4), d_st_h(kH * 4);

    d_q.upload(to_bf16(rand_f32(n_qk, 501U, -1.0F, 1.0F)));
    d_k.upload(to_bf16(rand_f32(n_qk, 502U, -1.0F, 1.0F)));
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 503U, -1.0F, 1.0F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 504U, -0.5F, 0.5F)));
    d_dgv_ref.zero();
    d_dgv_h.zero();
    d_st_ref.zero();
    d_st_h.zero();

    const vk::AttnG1Config cfg{kB, kS, kH, kD, true};
    vk::AttnG1TcG4FwdViews fv_ref{};
    fv_ref.q_norm_bf16 = d_q.ptr;
    fv_ref.k_norm_bf16 = d_k.ptr;
    fv_ref.qgkv_bf16 = d_qgkv.ptr;
    fv_ref.out_gated_bf16 = d_og_ref.ptr;
    fv_ref.lse_out = d_lse_ref.ptr;
    fv_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    fv_ref.g1_head_stats = d_st_ref.ptr;
    vk::launch_v71_attn_g1_fwd_tc_g4(cfg, fv_ref, nullptr);

    vk::AttnG1TcG4FwdViews fv_h = fv_ref;
    fv_h.out_gated_bf16 = d_og_h.ptr;
    fv_h.lse_out = d_lse_h.ptr;
    fv_h.attn_raw_bf16_out = d_raw_h.ptr;
    fv_h.g1_head_stats = d_st_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fwd_tc_h100(cfg, fv_h, nullptr));

    vk::AttnG1TcG4BwdViews bv_ref{};
    bv_ref.q_norm_bf16 = d_q.ptr;
    bv_ref.k_norm_bf16 = d_k.ptr;
    bv_ref.qgkv_bf16 = d_qgkv.ptr;
    bv_ref.attn_raw_bf16 = d_raw_ref.ptr;
    bv_ref.lse = d_lse_ref.ptr;
    bv_ref.d_out_gated_bf16 = d_do.ptr;
    bv_ref.dq_norm_bf16 = d_dq_ref.ptr;
    bv_ref.dk_norm_bf16 = d_dk_ref.ptr;
    bv_ref.dqgkv_gv_bf16_out = d_dgv_ref.ptr;
    vk::launch_v71_attn_g1_bwd_tc_g4(cfg, bv_ref, nullptr);

    vk::AttnG1TcG4BwdViews bv_h = bv_ref;
    bv_h.attn_raw_bf16 = d_raw_h.ptr;
    bv_h.lse = d_lse_h.ptr;
    bv_h.dq_norm_bf16 = d_dq_h.ptr;
    bv_h.dk_norm_bf16 = d_dk_h.ptr;
    bv_h.dqgkv_gv_bf16_out = d_dgv_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_bwd_tc_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "attn g1 sync");

    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(from_bf16(d_raw_ref.download()), from_bf16(d_raw_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_og_ref.download()), from_bf16(d_og_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(d_st_ref.download(), d_st_h.download()), 1e-2F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dq_ref.download()), from_bf16(d_dq_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dk_ref.download()), from_bf16(d_dk_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dgv_ref.download()), from_bf16(d_dgv_h.download())), 2e-3F);
}

TEST(V71H100Opt, RmsNormFwdBwdParity) {
    constexpr int kRows = 156;
    constexpr int kW = 512;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kW);

    DevBuf<Bf16> d_x(n), d_dy(n), d_y_ref(n), d_y_h(n), d_dx_ref(n), d_dx_h(n);
    DevBuf<float> d_g(kW), d_rs_ref(kRows), d_rs_h(kRows), d_dg_ref(kW), d_dg_h(kW);
    DevBuf<float> d_dot_ref(kRows), d_dot_h(kRows);
    d_x.upload(to_bf16(rand_f32(n, 601U, -1.5F, 1.5F)));
    d_dy.upload(to_bf16(rand_f32(n, 602U, -1.0F, 1.0F)));
    d_g.upload(rand_f32(kW, 603U, 0.5F, 1.5F));
    d_dg_ref.zero();
    d_dg_h.zero();

    const vk::RmsNormConfig cfg{kRows, kW, 1e-6F, false};
    vk::RmsNormBf16G4FwdViews fv_ref{};
    fv_ref.x_bf16_in = d_x.ptr;
    fv_ref.gamma = d_g.ptr;
    fv_ref.y_bf16_out = d_y_ref.ptr;
    fv_ref.rstd_out = d_rs_ref.ptr;
    vk::launch_v71_rmsnorm_fwd_bf16_g4(cfg, fv_ref, nullptr);

    vk::RmsNormBf16G4FwdViews fv_h = fv_ref;
    fv_h.y_bf16_out = d_y_h.ptr;
    fv_h.rstd_out = d_rs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_rmsnorm_fwd_bf16_h100(cfg, fv_h, nullptr));

    vk::RmsNormBf16G4BwdViews bv_ref{};
    bv_ref.x_bf16_in = d_x.ptr;
    bv_ref.dy_bf16_in = d_dy.ptr;
    bv_ref.gamma = d_g.ptr;
    bv_ref.rstd = d_rs_ref.ptr;
    bv_ref.dx_bf16 = d_dx_ref.ptr;
    bv_ref.dgamma = d_dg_ref.ptr;
    bv_ref.dot_dx_x_out = d_dot_ref.ptr;
    vk::launch_v71_rmsnorm_bwd_bf16_g4(cfg, bv_ref, nullptr);

    vk::RmsNormBf16G4BwdViews bv_h = bv_ref;
    bv_h.rstd = d_rs_h.ptr;
    bv_h.dx_bf16 = d_dx_h.ptr;
    bv_h.dgamma = d_dg_h.ptr;
    bv_h.dot_dx_x_out = d_dot_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_rmsnorm_bwd_bf16_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "rmsnorm sync");

    EXPECT_LE(max_bf16_ulp_diff(d_y_ref.download(), d_y_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_rs_ref.download(), d_rs_h.download()), 1e-5F);
    EXPECT_LE(max_bf16_ulp_diff(d_dx_ref.download(), d_dx_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_dot_ref.download(), d_dot_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_h.download()), 1e-3F);
}

TEST(V71H100Opt, GradNormAndCautiousAdamWParity) {
    constexpr Sz kN = 16387U;  // intentionally non-multiple-of-4 to test tail path
    const auto hp = rand_f32(kN, 701U, -1.5F, 2.0F);
    auto hg = rand_f32(kN, 702U, -0.5F, 0.5F);
    const Sz n_vec = kN & ~Sz{3U};
    for (Sz i = 0U; i + 4U <= n_vec; i += 64U) {
        hg[i] = 0.0F;
        hg[i + 1U] = 0.0F;
        hg[i + 2U] = 0.0F;
        hg[i + 3U] = 0.0F;
        if (i + 5U < n_vec) {
            hg[i + 5U] = 0.0F;  // mixed zero/active inside a float4
        }
    }
    const auto hm = rand_f32(kN, 703U, -0.2F, 0.2F);
    const auto hv = rand_f32(kN, 704U, 0.01F, 0.25F);
    const auto hpb = to_bf16(hp);
    std::vector<std::uint8_t> hgrp(kN);
    std::vector<std::uint8_t> hwd(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hgrp[i] = static_cast<std::uint8_t>(i % 3U);
        hwd[i] = static_cast<std::uint8_t>((i / 3U) % 3U);
    }
    hwd[kN - 3U] = 0U;
    hwd[kN - 2U] = 1U;
    hwd[kN - 1U] = 2U;

    DevBuf<float> d_g(kN), d_p_ref(kN), d_m_ref(kN), d_v_ref(kN);
    DevBuf<float> d_p_h(kN), d_m_h(kN), d_v_h(kN);
    DevBuf<Bf16> d_pb_ref(kN), d_pb_h(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq_ref(1U), d_nsq_h(1U);
    DevBuf<std::uint32_t> d_nf_ref(1U), d_nf_h(1U);

    d_g.upload(hg);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq_ref.zero();
    d_nsq_h.zero();
    d_nf_ref.zero();
    d_nf_h.zero();

    vk::launch_v71_grad_norm_sq(d_g.ptr, kN, d_nsq_ref.ptr, d_nf_ref.ptr, nullptr);
    EXPECT_TRUE(
        vk::try_launch_v71_grad_norm_sq_h100(d_g.ptr, kN, d_nsq_h.ptr, d_nf_h.ptr, nullptr)
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_norm sync");
    EXPECT_EQ(d_nf_h.download()[0], 0U);
    EXPECT_NEAR(d_nsq_ref.download()[0], d_nsq_h.download()[0], 1e-3F);

    vk::CautiousAdamWConfig cfg{};
    cfg.total_numel = kN;
    cfg.step = 7U;
    cfg.lr_enc = 4e-4F;
    cfg.lr_scorer = 2e-4F;
    cfg.lr_critic = 1e-4F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.98F;
    cfg.eps = 1e-8F;
    cfg.weight_decay = 0.01F;
    cfg.max_grad_norm = 1.0F;
    cfg.weight_decay_critic = 0.08F;
    cfg.norm_wd = 0.02F;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(cfg.step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(cfg.step));
    const float bc1_inv = static_cast<float>(1.0 / bc1);
    const float bc2_inv = static_cast<float>(1.0 / bc2);

    vk::CautiousAdamWViews v_ref{};
    v_ref.param_f32 = d_p_ref.ptr;
    v_ref.param_bf16 = d_pb_ref.ptr;
    v_ref.grad_f32 = d_g.ptr;
    v_ref.m_f32 = d_m_ref.ptr;
    v_ref.v_f32 = d_v_ref.ptr;
    v_ref.apply_wd_mask = d_wd.ptr;
    v_ref.lr_group_id = d_grp.ptr;
    v_ref.grad_norm_sq = d_nsq_ref.ptr;
    v_ref.nonfinite_flag = d_nf_ref.ptr;

    vk::CautiousAdamWViews v_h = v_ref;
    v_h.param_f32 = d_p_h.ptr;
    v_h.param_bf16 = d_pb_h.ptr;
    v_h.m_f32 = d_m_h.ptr;
    v_h.v_f32 = d_v_h.ptr;
    v_h.nonfinite_flag = d_nf_h.ptr;

    auto run_parity = [&](bool use_cautious, bool use_cautious_wd) -> std::vector<float> {
        d_p_ref.upload(hp);
        d_p_h.upload(hp);
        d_m_ref.upload(hm);
        d_m_h.upload(hm);
        d_v_ref.upload(hv);
        d_v_h.upload(hv);
        d_pb_ref.upload(hpb);
        d_pb_h.upload(hpb);

        cfg.cautious = use_cautious;
        cfg.cautious_wd = use_cautious_wd;
        cfg.fair_cast_sr = false;
        v_h.grad_norm_sq = use_cautious ? d_nsq_ref.ptr : d_nsq_h.ptr;

        vk::launch_v71_cautious_adamw_step(cfg, v_ref, nullptr);
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(cfg, v_h, bc1_inv, bc2_inv, nullptr)
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "adamw parity sync");

        const auto p_ref = d_p_ref.download();
        const auto p_h = d_p_h.download();
        EXPECT_LE(max_abs_diff(p_ref, p_h), 1e-6F);
        EXPECT_LE(max_abs_diff(d_m_ref.download(), d_m_h.download()), 1e-6F);
        EXPECT_LE(max_abs_diff(d_v_ref.download(), d_v_h.download()), 1e-6F);
        EXPECT_LE(max_bf16_ulp_diff(d_pb_ref.download(), d_pb_h.download()), 1U);
        if (use_cautious) {
            for (Sz i = 0U; i < kN; ++i) {
                if (hg[i] == 0.0F) {
                    EXPECT_FLOAT_EQ(p_ref[i], hp[i]) << "ref zero-grad idx=" << i;
                    EXPECT_FLOAT_EQ(p_h[i], hp[i]) << "h100 zero-grad idx=" << i;
                }
            }
        }
        return p_h;
    };

    // Non-cautious RTN parity and cautious parity for both standard WD and legacy CWD.
    (void)run_parity(false, false);
    const auto p_std = run_parity(true, false);
    const auto p_cwd = run_parity(true, true);
    EXPECT_GT(max_abs_diff(p_std, p_cwd), 1e-7F);

    // Also exercise cautious + Fair Cast SR path on Hopper kernel (finite, <=1 ULP BF16 from w).
    d_p_h.upload(hp);
    d_m_h.upload(hm);
    d_v_h.upload(hv);
    d_pb_h.upload(hpb);
    v_h.grad_norm_sq = d_nsq_h.ptr;
    cfg.cautious = true;
    cfg.cautious_wd = false;
    cfg.fair_cast_sr = true;
    cfg.sr_seed = 0x123456789ABCDEF0ULL;
    EXPECT_TRUE(vk::try_launch_v71_cautious_adamw_step_h100(cfg, v_h, bc1_inv, bc2_inv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "adamw cautious sr sync");
    const auto wp = d_p_h.download();
    const auto wb = from_bf16(d_pb_h.download());
    for (Sz i = 0U; i < kN; ++i) {
        ASSERT_TRUE(std::isfinite(wp[i]));
        ASSERT_TRUE(std::isfinite(wb[i]));
        EXPECT_LE(std::fabs(wp[i] - wb[i]), std::max(1e-2F, 0.02F * std::fabs(wp[i])));
        if (hg[i] == 0.0F) {
            EXPECT_FLOAT_EQ(wp[i], hp[i]);
        }
    }
}

TEST(V71H100Opt, CautiousAdamWPartialLaneFrozenZeroGradNoSrDrift) {
    // 64 float4 vectors = 256 params covering all 16 4-lane active/unchanged masks (0..15)
    // across both frozen (lr == 0) and zero-grad (grad == 0 under cautious) unchanged lanes.
    constexpr Sz kN = 256U;
    std::vector<float> hp(kN);
    std::vector<float> hg(kN, 0.0F);
    std::vector<float> hm(kN, 0.0F);
    std::vector<float> hv(kN, 0.01F);
    std::vector<std::uint8_t> hgrp(kN, 0U);
    std::vector<std::uint8_t> hwd(kN, 1U);
    std::vector<bool> expect_unchanged(kN, false);

    for (Sz v4 = 0U; v4 < (kN / 4U); ++v4) {
        const unsigned int mask = static_cast<unsigned int>(v4 & 15U);
        const bool use_frozen = ((v4 & 16U) != 0U);
        for (unsigned int lane = 0U; lane < 4U; ++lane) {
            const Sz idx = v4 * 4U + static_cast<Sz>(lane);
            // Midpoint between two BF16 values (1.0 + 0.5 ULP_bf16) maximizes SR drift probability.
            hp[idx] = 1.0F + 0.00390625F + static_cast<float>(lane) * 0.015625F;
            const bool active = ((mask & (1U << lane)) != 0U);
            if (active) {
                hgrp[idx] = 0U;
                hg[idx] = 0.25F;
                hm[idx] = 0.05F;
                expect_unchanged[idx] = false;
            } else if (use_frozen) {
                hgrp[idx] = 2U;  // lr_critic == 0.0F -> frozen even with non-zero grad
                hg[idx] = 0.75F;
                hm[idx] = 0.1F;
                expect_unchanged[idx] = true;
            } else {
                hgrp[idx] = 0U;
                hg[idx] = 0.0F;  // zero grad under cautious -> w_new == w_old
                hm[idx] = 0.05F;
                expect_unchanged[idx] = true;
            }
        }
    }
    const auto hpb_init = to_bf16(hp);

    DevBuf<float> d_p(kN), d_g(kN), d_m(kN), d_v(kN);
    DevBuf<Bf16> d_pb(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq(1U);
    DevBuf<std::uint32_t> d_nf(1U);

    d_p.upload(hp);
    d_g.upload(hg);
    d_m.upload(hm);
    d_v.upload(hv);
    d_pb.upload(hpb_init);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq.zero();
    d_nf.zero();
    EXPECT_TRUE(vk::try_launch_v71_grad_norm_sq_h100(d_g.ptr, kN, d_nsq.ptr, d_nf.ptr, nullptr));

    vk::CautiousAdamWConfig cfg{};
    cfg.total_numel = kN;
    cfg.lr_enc = 1.0e-2F;
    cfg.lr_scorer = 1.0e-2F;
    cfg.lr_critic = 0.0F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.98F;
    cfg.eps = 1.0e-8F;
    cfg.weight_decay = 0.01F;
    cfg.max_grad_norm = 10.0F;
    cfg.cautious = true;
    cfg.cautious_wd = false;
    cfg.fair_cast_sr = true;
    cfg.sr_seed = 0xCAFEBABE12345678ULL;

    vk::CautiousAdamWViews v{};
    v.param_f32 = d_p.ptr;
    v.param_bf16 = d_pb.ptr;
    v.grad_f32 = d_g.ptr;
    v.m_f32 = d_m.ptr;
    v.v_f32 = d_v.ptr;
    v.apply_wd_mask = d_wd.ptr;
    v.lr_group_id = d_grp.ptr;
    v.grad_norm_sq = d_nsq.ptr;
    v.nonfinite_flag = d_nf.ptr;

    for (std::uint32_t step = 1U; step <= 50U; ++step) {
        cfg.step = step;
        const double bc1 =
            1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(step));
        const double bc2 =
            1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(step));
        ASSERT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(
                cfg,
                v,
                static_cast<float>(1.0 / bc1),
                static_cast<float>(1.0 / bc2),
                nullptr
            )
        );
    }
    hydra3::cuda_check(cudaDeviceSynchronize(), "adamw partial-lane sr drift sync");

    const auto p_out = d_p.download();
    const auto pb_out = d_pb.download();
    std::size_t active_changed = 0U;
    for (Sz i = 0U; i < kN; ++i) {
        if (expect_unchanged[i]) {
            EXPECT_FLOAT_EQ(p_out[i], hp[i]) << "unchanged f32 idx=" << i;
            EXPECT_EQ(__bfloat16_as_ushort(pb_out[i]), __bfloat16_as_ushort(hpb_init[i]))
                << "unchanged bf16 drifted idx=" << i;
        } else {
            if (p_out[i] != hp[i]) {
                ++active_changed;
            }
        }
    }
    EXPECT_GT(active_changed, 0U);
}

TEST(V71H100Opt, GradScaleFusedOptimParity) {
    constexpr Sz kN = 16387U;
    constexpr float kGradScale = 0.25F;
    const auto hp = rand_f32(kN, 711U, -1.5F, 2.0F);
    auto hg = rand_f32(kN, 712U, -1.2F, 1.2F);
    for (Sz i = 0U; i < kN; i += 37U) {
        hg[i] = 0.0F;
    }
    std::vector<float> hg_scaled(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hg_scaled[i] = hg[i] * kGradScale;
    }
    const auto hm = rand_f32(kN, 713U, -0.2F, 0.2F);
    const auto hv = rand_f32(kN, 714U, 0.01F, 0.25F);
    const auto hpb = to_bf16(hp);
    std::vector<std::uint8_t> hgrp(kN);
    std::vector<std::uint8_t> hwd(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hgrp[i] = static_cast<std::uint8_t>(i % 3U);
        hwd[i] = static_cast<std::uint8_t>((i / 3U) % 3U);
    }

    DevBuf<float> d_g(kN), d_g_scaled(kN), d_p_ref(kN), d_m_ref(kN), d_v_ref(kN);
    DevBuf<float> d_p_h(kN), d_m_h(kN), d_v_h(kN);
    DevBuf<Bf16> d_pb_ref(kN), d_pb_h(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq_ref(1U), d_nsq_h(1U);
    DevBuf<std::uint32_t> d_nf_ref(1U), d_nf_h(1U);

    d_g.upload(hg);
    d_g_scaled.upload(hg_scaled);
    d_p_ref.upload(hp);
    d_p_h.upload(hp);
    d_m_ref.upload(hm);
    d_m_h.upload(hm);
    d_v_ref.upload(hv);
    d_v_h.upload(hv);
    d_pb_ref.upload(hpb);
    d_pb_h.upload(hpb);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq_ref.zero();
    d_nsq_h.zero();
    d_nf_ref.zero();
    d_nf_h.zero();

    vk::launch_v71_grad_norm_sq(d_g_scaled.ptr, kN, d_nsq_ref.ptr, d_nf_ref.ptr, nullptr, 1.0F);
    EXPECT_TRUE(
        vk::try_launch_v71_grad_norm_sq_h100(
            d_g.ptr,
            kN,
            d_nsq_h.ptr,
            d_nf_h.ptr,
            nullptr,
            kGradScale
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_scale norm sync");
    EXPECT_EQ(d_nf_h.download()[0], 0U);
    EXPECT_NEAR(d_nsq_ref.download()[0], d_nsq_h.download()[0], 1e-3F);

    vk::CautiousAdamWConfig cfg_ref{};
    cfg_ref.total_numel = kN;
    cfg_ref.step = 9U;
    cfg_ref.lr_enc = 4e-4F;
    cfg_ref.lr_scorer = 2e-4F;
    cfg_ref.lr_critic = 1e-4F;
    cfg_ref.beta1 = 0.9F;
    cfg_ref.beta2 = 0.98F;
    cfg_ref.eps = 1e-8F;
    cfg_ref.weight_decay = 0.01F;
    cfg_ref.max_grad_norm = 0.5F;
    cfg_ref.weight_decay_critic = 0.08F;
    cfg_ref.norm_wd = 0.02F;
    cfg_ref.cautious = true;
    cfg_ref.cautious_wd = false;
    cfg_ref.fair_cast_sr = false;
    cfg_ref.grad_scale = 1.0F;

    vk::CautiousAdamWConfig cfg_h = cfg_ref;
    cfg_h.grad_scale = kGradScale;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg_ref.beta1), static_cast<double>(cfg_ref.step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg_ref.beta2), static_cast<double>(cfg_ref.step));
    const float bc1_inv = static_cast<float>(1.0 / bc1);
    const float bc2_inv = static_cast<float>(1.0 / bc2);

    vk::CautiousAdamWViews v_ref{};
    v_ref.param_f32 = d_p_ref.ptr;
    v_ref.param_bf16 = d_pb_ref.ptr;
    v_ref.grad_f32 = d_g_scaled.ptr;
    v_ref.m_f32 = d_m_ref.ptr;
    v_ref.v_f32 = d_v_ref.ptr;
    v_ref.apply_wd_mask = d_wd.ptr;
    v_ref.lr_group_id = d_grp.ptr;
    v_ref.grad_norm_sq = d_nsq_ref.ptr;
    v_ref.nonfinite_flag = d_nf_ref.ptr;

    vk::CautiousAdamWViews v_h = v_ref;
    v_h.param_f32 = d_p_h.ptr;
    v_h.param_bf16 = d_pb_h.ptr;
    v_h.grad_f32 = d_g.ptr;
    v_h.m_f32 = d_m_h.ptr;
    v_h.v_f32 = d_v_h.ptr;
    v_h.grad_norm_sq = d_nsq_h.ptr;
    v_h.nonfinite_flag = d_nf_h.ptr;

    vk::launch_v71_cautious_adamw_step(cfg_ref, v_ref, nullptr);
    EXPECT_TRUE(vk::try_launch_v71_cautious_adamw_step_h100(cfg_h, v_h, bc1_inv, bc2_inv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_scale adamw sync");

    EXPECT_LE(max_abs_diff(d_p_ref.download(), d_p_h.download()), 2e-6F);
    EXPECT_LE(max_abs_diff(d_m_ref.download(), d_m_h.download()), 2e-6F);
    EXPECT_LE(max_abs_diff(d_v_ref.download(), d_v_h.download()), 2e-6F);
    EXPECT_LE(max_bf16_ulp_diff(d_pb_ref.download(), d_pb_h.download()), 1U);
}

TEST(V71H100Opt, QkRmsNormFwdParity) {
    constexpr int kRows = 156;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_qgkv = static_cast<Sz>(kRows) * static_cast<Sz>(4 * kW);
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_qn_ref(n_qk), d_kn_ref(n_qk), d_qn_h(n_qk), d_kn_h(n_qk);
    DevBuf<float> d_qg(kW), d_kg(kW), d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs),
        d_krs_h(n_rs);
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 801U, -1.5F, 1.5F)));
    d_qg.upload(rand_f32(kW, 802U, 0.5F, 1.5F));
    d_kg.upload(rand_f32(kW, 803U, 0.5F, 1.5F));

    const vk::QkRmsNormConfig cfg{kRows, kH, kHd, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4FwdViews v_ref{};
    v_ref.qgkv_bf16 = d_qgkv.ptr;
    v_ref.q_gamma = d_qg.ptr;
    v_ref.k_gamma = d_kg.ptr;
    v_ref.q_norm_bf16 = d_qn_ref.ptr;
    v_ref.k_norm_bf16 = d_kn_ref.ptr;
    v_ref.q_rstd = d_qrs_ref.ptr;
    v_ref.k_rstd = d_krs_ref.ptr;
    vk::launch_v71_qk_rmsnorm_fwd_bf16_g4(cfg, v_ref, nullptr);

    vk::QkRmsNormBf16G4FwdViews v_h = v_ref;
    v_h.q_norm_bf16 = d_qn_h.ptr;
    v_h.k_norm_bf16 = d_kn_h.ptr;
    v_h.q_rstd = d_qrs_h.ptr;
    v_h.k_rstd = d_krs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_qk_rmsnorm_fwd_bf16_h100(cfg, v_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "qk fwd sync");

    EXPECT_LE(max_bf16_ulp_diff(d_qn_ref.download(), d_qn_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_kn_ref.download(), d_kn_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_h.download()), 1e-5F);
}

TEST(V71H100Opt, FusedQkAttnG1FwdBwdParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr int kRows = kB * kS;
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_qn_ref(n_qk), d_kn_ref(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk), d_raw_h(n_qk);
    DevBuf<Bf16> d_dq_ref(n_qk), d_dk_ref(n_qk), d_dqgkv_ref(n_qgkv), d_dqgkv_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW);
    DevBuf<float> d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs), d_krs_h(n_rs);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse);
    DevBuf<float> d_st_ref(kH * 4), d_st_h(kH * 4);
    DevBuf<float> d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);

    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 851U, -1.2F, 1.2F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 852U, -0.5F, 0.5F)));
    d_qg.upload(rand_f32(kW, 853U, 0.6F, 1.4F));
    d_kg.upload(rand_f32(kW, 854U, 0.6F, 1.4F));
    d_dqgkv_ref.zero();
    d_dqgkv_h.zero();
    d_st_ref.zero();
    d_st_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    // Unfused G4 reference: QK-RMSNorm fwd -> FlashAttn-G1 fwd -> FlashAttn-G1 bwd -> QK-RMSNorm
    // bwd.
    const vk::QkRmsNormConfig qk_cfg{kRows, kH, kD, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4FwdViews qkf_ref{};
    qkf_ref.qgkv_bf16 = d_qgkv.ptr;
    qkf_ref.q_gamma = d_qg.ptr;
    qkf_ref.k_gamma = d_kg.ptr;
    qkf_ref.q_norm_bf16 = d_qn_ref.ptr;
    qkf_ref.k_norm_bf16 = d_kn_ref.ptr;
    qkf_ref.q_rstd = d_qrs_ref.ptr;
    qkf_ref.k_rstd = d_krs_ref.ptr;
    vk::launch_v71_qk_rmsnorm_fwd_bf16_g4(qk_cfg, qkf_ref, nullptr);

    const vk::AttnG1Config att_cfg{kB, kS, kH, kD, true};
    vk::AttnG1TcG4FwdViews af_ref{};
    af_ref.q_norm_bf16 = d_qn_ref.ptr;
    af_ref.k_norm_bf16 = d_kn_ref.ptr;
    af_ref.qgkv_bf16 = d_qgkv.ptr;
    af_ref.out_gated_bf16 = d_og_ref.ptr;
    af_ref.lse_out = d_lse_ref.ptr;
    af_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    af_ref.g1_head_stats = d_st_ref.ptr;
    vk::launch_v71_attn_g1_fwd_tc_g4(att_cfg, af_ref, nullptr);

    vk::AttnG1TcG4BwdViews ab_ref{};
    ab_ref.q_norm_bf16 = d_qn_ref.ptr;
    ab_ref.k_norm_bf16 = d_kn_ref.ptr;
    ab_ref.qgkv_bf16 = d_qgkv.ptr;
    ab_ref.attn_raw_bf16 = d_raw_ref.ptr;
    ab_ref.lse = d_lse_ref.ptr;
    ab_ref.d_out_gated_bf16 = d_do.ptr;
    ab_ref.dq_norm_bf16 = d_dq_ref.ptr;
    ab_ref.dk_norm_bf16 = d_dk_ref.ptr;
    ab_ref.dqgkv_gv_bf16_out = d_dqgkv_ref.ptr;
    vk::launch_v71_attn_g1_bwd_tc_g4(att_cfg, ab_ref, nullptr);

    vk::QkRmsNormBf16G4BwdViews qkb_ref{};
    qkb_ref.qgkv_bf16 = d_qgkv.ptr;
    qkb_ref.q_gamma = d_qg.ptr;
    qkb_ref.k_gamma = d_kg.ptr;
    qkb_ref.q_rstd = d_qrs_ref.ptr;
    qkb_ref.k_rstd = d_krs_ref.ptr;
    qkb_ref.dq_norm_bf16 = d_dq_ref.ptr;
    qkb_ref.dk_norm_bf16 = d_dk_ref.ptr;
    qkb_ref.dqgkv_bf16_out = d_dqgkv_ref.ptr;
    qkb_ref.dq_gamma = d_dqg_ref.ptr;
    qkb_ref.dk_gamma = d_dkg_ref.ptr;
    vk::launch_v71_qk_rmsnorm_bwd_bf16_g4(qk_cfg, qkb_ref, nullptr);

    // Hopper fused QK-RMSNorm + FlashAttn-G1 forward & backward.
    const vk::AttnG1FusedQkConfig fcfg{kB, kS, kH, kD, 0.125F, 1e-6F, true};
    vk::AttnG1FusedQkFwdViews ff_h{};
    ff_h.qgkv_bf16 = d_qgkv.ptr;
    ff_h.q_gamma = d_qg.ptr;
    ff_h.k_gamma = d_kg.ptr;
    ff_h.out_gated_bf16 = d_og_h.ptr;
    ff_h.attn_raw_bf16_out = d_raw_h.ptr;
    ff_h.lse_out = d_lse_h.ptr;
    ff_h.q_rstd_out = d_qrs_h.ptr;
    ff_h.k_rstd_out = d_krs_h.ptr;
    ff_h.g1_head_stats = d_st_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(fcfg, ff_h, nullptr));

    vk::AttnG1FusedQkBwdViews fb_h{};
    fb_h.qgkv_bf16 = d_qgkv.ptr;
    fb_h.attn_raw_bf16 = d_raw_h.ptr;
    fb_h.d_out_gated_bf16 = d_do.ptr;
    fb_h.q_gamma = d_qg.ptr;
    fb_h.k_gamma = d_kg.ptr;
    fb_h.q_rstd = d_qrs_h.ptr;
    fb_h.k_rstd = d_krs_h.ptr;
    fb_h.lse = d_lse_h.ptr;
    fb_h.dqgkv_bf16_out = d_dqgkv_h.ptr;
    fb_h.dq_gamma_out = d_dqg_h.ptr;
    fb_h.dk_gamma_out = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(fcfg, fb_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "fused qk attn sync");

    EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_raw_ref.download()), from_bf16(d_raw_h.download())), 8e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_og_ref.download()), from_bf16(d_og_h.download())), 8e-3F);
    EXPECT_LE(max_abs_diff(d_st_ref.download(), d_st_h.download()), 2e-2F);
    EXPECT_LE(
        max_abs_diff(from_bf16(d_dqgkv_ref.download()), from_bf16(d_dqgkv_h.download())),
        1.5e-2F
    );
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 2e-2F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 2e-2F);
}

TEST(V71H100Opt, AttnResDqTcParityAndNoOobOverwrite) {
    constexpr int kRows = 234;  // intentionally non-multiple of 32 to exercise BK tail
    constexpr int kW = 512;
    constexpr int kCanaryRows = 2;
    constexpr float kCanaryVal = -9876.5F;
    const Sz n_v = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    DevBuf<Bf16> d_v(n_v);
    d_v.upload(to_bf16(rand_f32(n_v, 901U, -1.0F, 1.0F)));

    for (const int ndq : {1, 4, 7, 13, 16}) {
        const Sz n_coeff = static_cast<Sz>(ndq) * static_cast<Sz>(kRows);
        const Sz n_dq = static_cast<Sz>(ndq) * static_cast<Sz>(kW);
        const Sz n_dq_guard = static_cast<Sz>(ndq + kCanaryRows) * static_cast<Sz>(kW);

        DevBuf<Bf16> d_coeff(n_coeff);
        DevBuf<float> d_dq_ref(n_dq_guard), d_dq_h(n_dq_guard);
        d_coeff.upload(
            to_bf16(rand_f32(n_coeff, 910U + static_cast<std::uint32_t>(ndq), -1.0F, 1.0F))
        );
        auto h_init = rand_f32(n_dq_guard, 950U + static_cast<std::uint32_t>(ndq), -0.5F, 0.5F);
        for (Sz i = n_dq; i < n_dq_guard; ++i) {
            h_init[i] = kCanaryVal;
        }
        d_dq_ref.upload(h_init);
        d_dq_h.upload(h_init);

        const vk::SublayerAttnResConfig cfg{kRows, kW, 17, 17, 1e-6F};
        const vk::AttnResDqBf16G4Views v_ref{d_coeff.ptr, d_v.ptr, d_dq_ref.ptr, ndq};
        const vk::AttnResDqBf16G4Views v_h{d_coeff.ptr, d_v.ptr, d_dq_h.ptr, ndq};
        vk::launch_v71_attnres_dq_bf16_g4(cfg, v_ref, nullptr);
        EXPECT_TRUE(vk::try_launch_v71_attnres_dq_bf16_h100(cfg, v_h, nullptr)) << "ndq=" << ndq;
        hydra3::cuda_check(cudaDeviceSynchronize(), "attnres dq sync");

        const auto out_ref = d_dq_ref.download();
        const auto out_h = d_dq_h.download();
        float mx = 0.0F;
        for (Sz i = 0U; i < n_dq; ++i) {
            mx = std::max(mx, std::fabs(out_ref[i] - out_h[i]));
        }
        EXPECT_LE(mx, 2e-2F) << "ndq=" << ndq;
        // Guard canary rows immediately past [ndq, kW] must remain untouched!
        for (Sz i = n_dq; i < n_dq_guard; ++i) {
            EXPECT_FLOAT_EQ(out_h[i], kCanaryVal) << "OOB overwrite ndq=" << ndq << " idx=" << i;
        }
    }
}

TEST(V71H100Opt, SimBaV2DualProjParity) {
    constexpr int kRows = 512;
    constexpr int kCols = 512;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kCols);
    auto hw1 = rand_f32(n, 1001U, -1.0F, 1.0F);
    auto hw2 = rand_f32(n, 1002U, -1.0F, 1.0F);
    auto hg1 = rand_f32(n, 1003U, -0.5F, 0.5F);
    auto hg2 = rand_f32(n, 1004U, -0.5F, 0.5F);
    // Make row 17 in w1 and row 33 in w2 exact zero-grad unit rows to verify bit-exact skip guard.
    for (int r : {17, 255}) {
        double ssq = 0.0;
        for (int c = 0; c < kCols; ++c) {
            const Sz idx = static_cast<Sz>(r) * static_cast<Sz>(kCols) + static_cast<Sz>(c);
            hg1[idx] = 0.0F;
            ssq += static_cast<double>(hw1[idx]) * static_cast<double>(hw1[idx]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ssq));
        for (int c = 0; c < kCols; ++c) {
            hw1[static_cast<Sz>(r) * static_cast<Sz>(kCols) + static_cast<Sz>(c)] *= inv;
        }
    }
    for (int c = 0; c < kCols; ++c) {
        hg2[static_cast<Sz>(33) * static_cast<Sz>(kCols) + static_cast<Sz>(c)] = 0.0F;
    }

    DevBuf<float> d_w1_ref(n), d_w2_ref(n), d_w1_h(n), d_w2_h(n), d_g1(n), d_g2(n);
    DevBuf<Bf16> d_b1_ref(n), d_b2_ref(n), d_b1_h(n), d_b2_h(n);
    DevBuf<std::uint32_t> d_nf(1U);
    d_w1_ref.upload(hw1);
    d_w1_h.upload(hw1);
    d_w2_ref.upload(hw2);
    d_w2_h.upload(hw2);
    d_b1_ref.upload(to_bf16(hw1));
    d_b1_h.upload(to_bf16(hw1));
    d_b2_ref.upload(to_bf16(hw2));
    d_b2_h.upload(to_bf16(hw2));
    d_g1.upload(hg1);
    d_g2.upload(hg2);
    d_nf.zero();

    const vk::SimBaV2WeightProjConfig scfg{kRows, kCols, 1e-6F};
    vk::launch_v71_simbav2_weight_l2_proj(
        scfg,
        {d_w1_ref.ptr, d_b1_ref.ptr, d_nf.ptr, d_g1.ptr},
        nullptr
    );
    vk::launch_v71_simbav2_weight_l2_proj(
        scfg,
        {d_w2_ref.ptr, d_b2_ref.ptr, d_nf.ptr, d_g2.ptr},
        nullptr
    );

    const vk::SimBaV2DualProjConfig dcfg{kRows, kCols, 1e-6F};
    const vk::SimBaV2DualProjViews
        dv{d_w1_h.ptr, d_b1_h.ptr, d_g1.ptr, d_w2_h.ptr, d_b2_h.ptr, d_g2.ptr, d_nf.ptr};
    EXPECT_TRUE(vk::try_launch_v71_simbav2_weight_l2_proj_dual_h100(dcfg, dv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "simbav2 dual sync");

    EXPECT_LE(max_abs_diff(d_w1_ref.download(), d_w1_h.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(d_w2_ref.download(), d_w2_h.download()), 1e-6F);
    EXPECT_LE(max_bf16_ulp_diff(d_b1_ref.download(), d_b1_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_b2_ref.download(), d_b2_h.download()), 1U);
}

TEST(V71H100Opt, TailKernelsParity) {
    // 1. Scorer Edit Gather Fwd + Bwd (with BF16 outputs)
    constexpr int kB = 8;
    constexpr int kT = 39;
    constexpr int kW = 512;
    constexpr int kTw = 64;
    constexpr int kCandCap = 64;
    constexpr int kTotalCands = 48;
    const Sz n_tok = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kTw);
    const Sz n_enc = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_edit = static_cast<Sz>(kCandCap) * static_cast<Sz>(6 * kW);
    const Sz n_desc_out = static_cast<Sz>(kCandCap) * static_cast<Sz>(4 * kW);

    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(kCandCap) * 16U, 0);
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<Sz>(b)] = static_cast<std::uint32_t>(b * 6);
        h_lc[static_cast<Sz>(b)] = 6U;
    }
    for (int i = 0; i < kTotalCands; ++i) {
        const Sz base = static_cast<Sz>(i) * 16U;
        h_desc[base + 0U] = static_cast<std::int8_t>(i % 34);
        h_desc[base + 1U] = 1;
        h_desc[base + 2U] = static_cast<std::int8_t>(i % 13);
        h_desc[base + 3U] = static_cast<std::int8_t>((i + 3) % 34);
        h_desc[base + 7U] = static_cast<std::int8_t>((i + 7) % 34);
        h_desc[base + 8U] = static_cast<std::int8_t>((i % 2 == 0) ? ((i + 1) % 34) : -1);
        h_desc[base + 9U] = -1;
        h_desc[base + 10U] = -1;
    }

    DevBuf<float> d_tok(n_tok), d_enc(n_enc), d_kind(13U * kW), d_null(kW);
    DevBuf<std::int8_t> d_desc(static_cast<Sz>(kCandCap) * 16U);
    DevBuf<std::uint32_t> d_off(kB);
    DevBuf<std::uint8_t> d_lc(kB);
    DevBuf<float> d_edit_ref(n_edit), d_desc_ref(n_desc_out), d_edit_h(n_edit),
        d_desc_h(n_desc_out);
    DevBuf<Bf16> d_edit_b_ref(n_edit), d_desc_b_ref(n_desc_out), d_edit_b_h(n_edit),
        d_desc_b_h(n_desc_out);
    DevBuf<float> d_dedit(n_edit), d_ddesc(n_desc_out);
    DevBuf<float> d_denc_ref(n_enc), d_dkind_ref(13U * kW), d_dnull_ref(kW);
    DevBuf<float> d_denc_h(n_enc), d_dkind_h(13U * kW), d_dnull_h(kW);

    d_tok.upload(rand_f32(n_tok, 1101U, 0.0F, 4.0F));
    d_enc.upload(rand_f32(n_enc, 1102U, -1.0F, 1.0F));
    d_kind.upload(rand_f32(13U * kW, 1103U, -1.0F, 1.0F));
    d_null.upload(rand_f32(kW, 1104U, -1.0F, 1.0F));
    d_desc.upload(h_desc);
    d_off.upload(h_off);
    d_lc.upload(h_lc);
    d_dedit.upload(rand_f32(n_edit, 1105U, -0.5F, 0.5F));
    d_ddesc.upload(rand_f32(n_desc_out, 1106U, -0.5F, 0.5F));
    d_denc_ref.zero();
    d_dkind_ref.zero();
    d_dnull_ref.zero();
    d_denc_h.zero();
    d_dkind_h.zero();
    d_dnull_h.zero();
    d_edit_h.zero();
    d_desc_h.zero();
    d_edit_b_h.zero();
    d_desc_b_h.zero();

    const vk::ScorerEditV71Config scfg{kB, kTotalCands, kCandCap, kW, kTw, 18.0F, 1e-6F};
    vk::ScorerEditV71FwdViews sf_ref{
        d_tok.ptr,
        d_enc.ptr,
        d_desc.ptr,
        d_off.ptr,
        d_lc.ptr,
        d_kind.ptr,
        d_null.ptr,
        d_edit_ref.ptr,
        d_desc_ref.ptr,
        d_edit_b_ref.ptr,
        d_desc_b_ref.ptr
    };
    vk::launch_v71_scorer_edit_gather_fwd(scfg, sf_ref, nullptr);

    vk::ScorerEditV71FwdViews sf_h = sf_ref;
    sf_h.edit_in_out = d_edit_h.ptr;
    sf_h.desc_in_out = d_desc_h.ptr;
    sf_h.edit_in_bf16_out = d_edit_b_h.ptr;
    sf_h.desc_in_bf16_out = d_desc_b_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_scorer_edit_gather_fwd_h100(scfg, sf_h, nullptr));

    vk::ScorerEditV71BwdViews sb_ref{
        d_tok.ptr,
        d_enc.ptr,
        d_desc.ptr,
        d_off.ptr,
        d_lc.ptr,
        d_dedit.ptr,
        d_ddesc.ptr,
        d_denc_ref.ptr,
        d_dkind_ref.ptr,
        d_dnull_ref.ptr
    };
    vk::launch_v71_scorer_edit_gather_bwd(scfg, sb_ref, nullptr);

    vk::ScorerEditV71BwdViews sb_h = sb_ref;
    sb_h.d_enc_h = d_denc_h.ptr;
    sb_h.d_kind_emb = d_dkind_h.ptr;
    sb_h.d_null_tile = d_dnull_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_scorer_edit_gather_bwd_h100(scfg, sb_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "scorer gather sync");

    EXPECT_LE(max_abs_diff(d_edit_ref.download(), d_edit_h.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(d_desc_ref.download(), d_desc_h.download()), 1e-6F);
    EXPECT_EQ(max_bf16_ulp_diff(d_edit_b_ref.download(), d_edit_b_h.download()), 0U);
    EXPECT_EQ(max_bf16_ulp_diff(d_desc_b_ref.download(), d_desc_b_h.download()), 0U);
    EXPECT_LE(max_abs_diff(d_denc_ref.download(), d_denc_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dkind_ref.download(), d_dkind_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dnull_ref.download(), d_dnull_h.download()), 1e-4F);

    // 2. BC Gather Payload Parity
    constexpr int kChunkDecs = 16;
    constexpr int kTokElems = kT * kTw;
    const Sz n_src_tok = static_cast<Sz>(kChunkDecs) * static_cast<Sz>(kTokElems);
    const Sz n_dst_tok = static_cast<Sz>(kB) * static_cast<Sz>(kTokElems);
    std::vector<std::uint32_t> h_row_idx{15U, 2U, 9U, 0U, 12U, 4U, 7U, 1U};
    std::vector<std::uint16_t> h_src_tok(n_src_tok);
    const auto h_src_tok_b = to_bf16(rand_f32(n_src_tok, 1201U, -3.0F, 3.0F));
    for (Sz i = 0U; i < n_src_tok; ++i) {
        h_src_tok[i] = __bfloat16_as_ushort(h_src_tok_b[i]);
    }
    std::vector<std::uint32_t> h_src_off(kChunkDecs);
    std::vector<std::uint8_t> h_src_lc(kChunkDecs);
    std::uint32_t cur_off = 0U;
    for (int i = 0; i < kChunkDecs; ++i) {
        h_src_off[static_cast<Sz>(i)] = cur_off;
        h_src_lc[static_cast<Sz>(i)] = static_cast<std::uint8_t>(2 + (i % 5));
        cur_off += h_src_lc[static_cast<Sz>(i)];
    }
    std::vector<std::int8_t> h_src_desc(static_cast<Sz>(cur_off) * 16U);
    for (Sz i = 0U; i < h_src_desc.size(); ++i) {
        h_src_desc[i] = static_cast<std::int8_t>((i * 7U + 3U) % 97U);
    }
    std::vector<std::uint8_t> h_src_b1(static_cast<Sz>(kChunkDecs) * 34U);
    for (Sz i = 0U; i < h_src_b1.size(); ++i) {
        h_src_b1[i] = static_cast<std::uint8_t>(i % 4U);
    }

    DevBuf<std::uint32_t> d_ridx(kB), d_soff(kChunkDecs), d_doff(kB), d_tot(1U), d_ov(1U);
    DevBuf<std::uint16_t> d_stok(n_src_tok);
    DevBuf<std::int8_t> d_sdesc(h_src_desc.size()), d_ddesc_ref(static_cast<Sz>(kCandCap) * 16U),
        d_ddesc_h(static_cast<Sz>(kCandCap) * 16U);
    DevBuf<std::uint8_t> d_slc(kChunkDecs), d_dlc(kB), d_sb1(h_src_b1.size()),
        d_db1_ref(static_cast<Sz>(kB) * 34U), d_db1_h(static_cast<Sz>(kB) * 34U);
    DevBuf<float> d_dtok_ref(n_dst_tok), d_dtok_h(n_dst_tok);
    d_ridx.upload(h_row_idx);
    d_stok.upload(h_src_tok);
    d_sdesc.upload(h_src_desc);
    d_soff.upload(h_src_off);
    d_slc.upload(h_src_lc);
    d_sb1.upload(h_src_b1);
    d_ddesc_ref.zero();
    d_ddesc_h.zero();
    d_db1_ref.zero();
    d_db1_h.zero();
    d_dtok_ref.zero();
    d_dtok_h.zero();
    d_tot.zero();
    d_ov.zero();

    const vk::BcV71GatherConfig gcfg{kB, kTokElems, kCandCap};
    vk::BcV71GatherViews gv_ref{};
    gv_ref.row_idx = d_ridx.ptr;
    gv_ref.src_tok = d_stok.ptr;
    gv_ref.src_desc = d_sdesc.ptr;
    gv_ref.src_off = d_soff.ptr;
    gv_ref.src_lc = d_slc.ptr;
    gv_ref.src_b1 = d_sb1.ptr;
    gv_ref.dst_tok_f32 = d_dtok_ref.ptr;
    gv_ref.dst_desc = d_ddesc_ref.ptr;
    gv_ref.dst_off = d_doff.ptr;
    gv_ref.dst_lc = d_dlc.ptr;
    gv_ref.dst_b1 = d_db1_ref.ptr;
    gv_ref.dst_total_cands = d_tot.ptr;
    gv_ref.dst_overflow_cnt = d_ov.ptr;
    vk::launch_v71_bc_gather_minibatch(gcfg, gv_ref, nullptr);

    vk::BcV71GatherViews gv_h = gv_ref;
    gv_h.dst_tok_f32 = d_dtok_h.ptr;
    gv_h.dst_desc = d_ddesc_h.ptr;
    gv_h.dst_b1 = d_db1_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_bc_gather_payload_h100(gcfg, gv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "bc gather payload sync");

    EXPECT_EQ(d_dtok_ref.download(), d_dtok_h.download());
    EXPECT_EQ(d_ddesc_ref.download(), d_ddesc_h.download());
    EXPECT_EQ(d_db1_ref.download(), d_db1_h.download());

    // 3. Stem Roles & Bias Backward Accumulators (FP32 + Fused BF16)
    const auto h_dstem_f32 = rand_f32(n_enc, 1301U, -1.0F, 1.0F);
    const auto h_dstem_bf16 = to_bf16(h_dstem_f32);
    const auto h_dstem_bf16_f32 = from_bf16(h_dstem_bf16);

    std::vector<float> ref_roles_f32(static_cast<Sz>(kT) * static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_bias_f32(static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_roles_bf16(static_cast<Sz>(kT) * static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_bias_bf16(static_cast<Sz>(kW), 0.0F);
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kT; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz idx =
                    (static_cast<Sz>(b * kT + t) * static_cast<Sz>(kW)) + static_cast<Sz>(c);
                const Sz ridx = static_cast<Sz>(t) * static_cast<Sz>(kW) + static_cast<Sz>(c);
                ref_roles_f32[ridx] += h_dstem_f32[idx];
                ref_bias_f32[static_cast<Sz>(c)] += h_dstem_f32[idx];
                ref_roles_bf16[ridx] += h_dstem_bf16_f32[idx];
                ref_bias_bf16[static_cast<Sz>(c)] += h_dstem_bf16_f32[idx];
            }
        }
    }

    DevBuf<float> d_stem_f32(n_enc), d_roles_f(static_cast<Sz>(kT) * static_cast<Sz>(kW)),
        d_bias_f(kW);
    DevBuf<Bf16> d_stem_b(n_enc);
    DevBuf<float> d_roles_b(static_cast<Sz>(kT) * static_cast<Sz>(kW)), d_bias_b(kW);
    d_stem_f32.upload(h_dstem_f32);
    d_stem_b.upload(h_dstem_bf16);
    d_roles_f.zero();
    d_bias_f.zero();
    d_roles_b.zero();
    d_bias_b.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_roles_bwd_accum_h100(d_stem_f32.ptr, d_roles_f.ptr, kB, kT, kW, nullptr)
    );
    EXPECT_TRUE(
        vk::try_launch_v71_bias_bwd_accum_h100(d_stem_f32.ptr, d_bias_f.ptr, kB * kT, kW, nullptr)
    );
    EXPECT_TRUE(
        vk::try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
            d_stem_b.ptr,
            d_roles_b.ptr,
            d_bias_b.ptr,
            kB,
            kT,
            kW,
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "roles/bias accum sync");

    EXPECT_LE(max_abs_diff(ref_roles_f32, d_roles_f.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_bias_f32, d_bias_f.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_roles_bf16, d_roles_b.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_bias_bf16, d_bias_b.download()), 1e-4F);
}

TEST(V71H100Opt, FusedQkAttnG1RecomputeAttnRawParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr int kRows = kB * kS;
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk);
    DevBuf<Bf16> d_dqgkv_ref(n_qgkv), d_dqgkv_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW);
    DevBuf<float> d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs), d_krs_h(n_rs);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse);
    DevBuf<float> d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);

    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 1401U, -1.2F, 1.2F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 1402U, -0.5F, 0.5F)));
    d_qg.upload(rand_f32(kW, 1403U, 0.6F, 1.4F));
    d_kg.upload(rand_f32(kW, 1404U, 0.6F, 1.4F));
    d_dqgkv_ref.zero();
    d_dqgkv_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    const vk::AttnG1FusedQkConfig cfg{kB, kS, kH, kD, 0.125F, 1e-6F, false};
    vk::AttnG1FusedQkFwdViews fv_ref{};
    fv_ref.qgkv_bf16 = d_qgkv.ptr;
    fv_ref.q_gamma = d_qg.ptr;
    fv_ref.k_gamma = d_kg.ptr;
    fv_ref.out_gated_bf16 = d_og_ref.ptr;
    fv_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    fv_ref.lse_out = d_lse_ref.ptr;
    fv_ref.q_rstd_out = d_qrs_ref.ptr;
    fv_ref.k_rstd_out = d_krs_ref.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(cfg, fv_ref, nullptr));

    vk::AttnG1FusedQkBwdViews bv_ref{};
    bv_ref.qgkv_bf16 = d_qgkv.ptr;
    bv_ref.attn_raw_bf16 = d_raw_ref.ptr;
    bv_ref.d_out_gated_bf16 = d_do.ptr;
    bv_ref.q_gamma = d_qg.ptr;
    bv_ref.k_gamma = d_kg.ptr;
    bv_ref.q_rstd = d_qrs_ref.ptr;
    bv_ref.k_rstd = d_krs_ref.ptr;
    bv_ref.lse = d_lse_ref.ptr;
    bv_ref.dqgkv_bf16_out = d_dqgkv_ref.ptr;
    bv_ref.dq_gamma_out = d_dqg_ref.ptr;
    bv_ref.dk_gamma_out = d_dkg_ref.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_ref, nullptr));

    // DF1b zero-HBM recomputed attn_raw = P @ V path (attn_raw_bf16_out = nullptr, attn_raw_bf16 = nullptr)
    vk::AttnG1FusedQkFwdViews fv_h = fv_ref;
    fv_h.out_gated_bf16 = d_og_h.ptr;
    fv_h.attn_raw_bf16_out = nullptr;
    fv_h.lse_out = d_lse_h.ptr;
    fv_h.q_rstd_out = d_qrs_h.ptr;
    fv_h.k_rstd_out = d_krs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(cfg, fv_h, nullptr));

    vk::AttnG1FusedQkBwdViews bv_h = bv_ref;
    bv_h.attn_raw_bf16 = nullptr;
    bv_h.q_rstd = d_qrs_h.ptr;
    bv_h.k_rstd = d_krs_h.ptr;
    bv_h.lse = d_lse_h.ptr;
    bv_h.dqgkv_bf16_out = d_dqgkv_h.ptr;
    bv_h.dq_gamma_out = d_dqg_h.ptr;
    bv_h.dk_gamma_out = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "df1b recompute sync");

    EXPECT_EQ(max_bf16_ulp_diff(d_og_ref.download(), d_og_h.download()), 0U);
    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 1e-6F);
    EXPECT_LE(
        max_abs_diff(from_bf16(d_dqgkv_ref.download()), from_bf16(d_dqgkv_h.download())),
        1.5e-2F
    );
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 2e-2F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 2e-2F);

    // Wave H6 dynamic work-stealing (2 consecutive calls proving self-reset + bit-exact dqgkv)
    DevBuf<std::uint32_t> d_wctr(static_cast<Sz>(2 * kH));
    d_wctr.zero();
    DevBuf<__nv_bfloat16> d_dqgkv_ws(n_qgkv);
    DevBuf<float> d_dqg_ws(kW), d_dkg_ws(kW);
    for (int rep = 0; rep < 2; ++rep) {
        d_dqgkv_ws.zero();
        d_dqg_ws.zero();
        d_dkg_ws.zero();
        vk::AttnG1FusedQkBwdViews bv_ws = bv_h;
        bv_ws.dqgkv_bf16_out = d_dqgkv_ws.ptr;
        bv_ws.dq_gamma_out = d_dqg_ws.ptr;
        bv_ws.dk_gamma_out = d_dkg_ws.ptr;
        bv_ws.work_ctr = d_wctr.ptr;
        EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_ws, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "ws fused qk bwd sync");
        EXPECT_EQ(max_bf16_ulp_diff(d_dqgkv_h.download(), d_dqgkv_ws.download()), 0U)
            << "rep=" << rep;
        EXPECT_LE(max_abs_diff(d_dqg_h.download(), d_dqg_ws.download()), 1e-4F) << "rep=" << rep;
        EXPECT_LE(max_abs_diff(d_dkg_h.download(), d_dkg_ws.download()), 1e-4F) << "rep=" << rep;
        const auto wctr_h = d_wctr.download();
        for (const std::uint32_t v : wctr_h) {
            EXPECT_EQ(v, 0U) << "work_ctr failed to self-reset on rep=" << rep;
        }
    }
}

TEST(V71H100Opt, WaveH5SliceRolesAndCriticCompactParity) {
    constexpr int kB = 12;
    constexpr int kT = 39;
    constexpr int kW = 512;
    constexpr int kStartTok = 34;
    constexpr int kSliceCnt = 4;
    constexpr int kCritCap = 8;
    const Sz n_enc = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_sl = static_cast<Sz>(kB) * static_cast<Sz>(kSliceCnt) * static_cast<Sz>(kW);
    const Sz n_roles = static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_cc = static_cast<Sz>(kCritCap) * static_cast<Sz>(kT) * static_cast<Sz>(kW);

    const auto h_enc = rand_f32(n_enc, 1501U, -1.5F, 1.5F);
    const auto h_dslice = rand_f32(n_sl, 1502U, -0.5F, 0.5F);
    const auto h_roles = rand_f32(n_roles, 1503U, -0.5F, 0.5F);
    const auto h_denc_init = rand_f32(n_enc, 1504U, -0.3F, 0.3F);

    // 1. Gather & scatter-add token slice + add_roles_f32
    std::vector<float> ref_sl(n_sl, 0.0F);
    std::vector<float> ref_denc = h_denc_init;
    std::vector<float> ref_roles_added = h_enc;
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kSliceCnt; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz si =
                    (static_cast<Sz>(b) * kSliceCnt + static_cast<Sz>(t)) * kW + static_cast<Sz>(c);
                const Sz ei = (static_cast<Sz>(b) * kT + static_cast<Sz>(kStartTok + t)) * kW +
                    static_cast<Sz>(c);
                ref_sl[si] = h_enc[ei];
                ref_denc[ei] += h_dslice[si];
            }
        }
        for (int t = 0; t < kT; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz ei =
                    (static_cast<Sz>(b) * kT + static_cast<Sz>(t)) * kW + static_cast<Sz>(c);
                const Sz ri = static_cast<Sz>(t) * kW + static_cast<Sz>(c);
                ref_roles_added[ei] += h_roles[ri];
            }
        }
    }

    DevBuf<float> d_enc(n_enc), d_sl(n_sl), d_dslice(n_sl), d_denc(n_enc), d_roles(n_roles);
    d_enc.upload(h_enc);
    d_dslice.upload(h_dslice);
    d_denc.upload(h_denc_init);
    d_roles.upload(h_roles);
    d_sl.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_gather_token_slice_h100(
            d_enc.ptr,
            d_sl.ptr,
            kB,
            kStartTok,
            kSliceCnt,
            kW,
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_scatter_add_token_slice_h100(
            d_dslice.ptr,
            d_denc.ptr,
            kB,
            kStartTok,
            kSliceCnt,
            kW,
            nullptr
        )
    );
    EXPECT_TRUE(vk::try_launch_v71_add_roles_f32_h100(d_enc.ptr, d_roles.ptr, kB, kT, kW, nullptr));

    // 2. Critic compaction gather/scatter (enc + val4/dval4) with padded 0xFFFFU entries
    const std::vector<std::uint16_t> h_idx{1U, 4U, 7U, 10U, 11U, 0xFFFFU, 0xFFFFU, 0xFFFFU};
    const auto h_vc = rand_f32(static_cast<Sz>(kCritCap) * 4U, 1505U, -2.0F, 2.0F);
    const auto h_dv_full = rand_f32(static_cast<Sz>(kB) * 4U, 1506U, -1.0F, 1.0F);
    const auto h_denc_cc = rand_f32(n_cc, 1507U, -0.4F, 0.4F);

    DevBuf<std::uint16_t> d_idx(kCritCap);
    DevBuf<float> d_enc_orig(n_enc), d_enc_cc(n_cc), d_denc_cc(n_cc), d_denc_sc(n_enc);
    DevBuf<float> d_vc(static_cast<Sz>(kCritCap) * 4U), d_vfull(static_cast<Sz>(kB) * 4U);
    DevBuf<float> d_dvfull(static_cast<Sz>(kB) * 4U), d_dvc(static_cast<Sz>(kCritCap) * 4U);
    d_idx.upload(h_idx);
    d_enc_orig.upload(h_enc);
    d_denc_cc.upload(h_denc_cc);
    d_denc_sc.upload(h_denc_init);
    d_vc.upload(h_vc);
    d_vfull.zero();
    d_dvfull.upload(h_dv_full);
    d_dvc.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_gather_h100(
            {d_enc_orig.ptr, d_idx.ptr, d_enc_cc.ptr, kB, kCritCap, kT, kW},
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_scatter_h100(
            {d_denc_cc.ptr, d_idx.ptr, d_denc_sc.ptr, kB, kCritCap, kT, kW},
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_scatter_val4_h100(
            d_vc.ptr,
            d_idx.ptr,
            d_vfull.ptr,
            kCritCap,
            kB,
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_gather_dval4_h100(
            d_dvfull.ptr,
            d_idx.ptr,
            d_dvc.ptr,
            kCritCap,
            kB,
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "wave h5 tail sync");

    EXPECT_EQ(ref_sl, d_sl.download());
    EXPECT_LE(max_abs_diff(ref_denc, d_denc.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(ref_roles_added, d_enc.download()), 1e-6F);

    const auto out_cc = d_enc_cc.download();
    const auto out_sc = d_denc_sc.download();
    const auto out_vf = d_vfull.download();
    const auto out_dvc = d_dvc.download();
    std::vector<float> ref_sc = h_denc_init;
    for (int i = 0; i < kCritCap; ++i) {
        const std::uint16_t src = h_idx[static_cast<Sz>(i)];
        for (int tc = 0; tc < kT * kW; ++tc) {
            const Sz ci = static_cast<Sz>(i) * static_cast<Sz>(kT * kW) + static_cast<Sz>(tc);
            if (src < static_cast<std::uint16_t>(kB)) {
                const Sz si = static_cast<Sz>(src) * static_cast<Sz>(kT * kW) + static_cast<Sz>(tc);
                EXPECT_FLOAT_EQ(out_cc[ci], h_enc[si]);
                ref_sc[si] += h_denc_cc[ci];
            } else {
                EXPECT_FLOAT_EQ(out_cc[ci], 0.0F);
            }
        }
        for (int j = 0; j < 4; ++j) {
            const Sz ci4 = static_cast<Sz>(i) * 4U + static_cast<Sz>(j);
            if (src < static_cast<std::uint16_t>(kB)) {
                const Sz si4 = static_cast<Sz>(src) * 4U + static_cast<Sz>(j);
                EXPECT_FLOAT_EQ(out_vf[si4], h_vc[ci4]);
                EXPECT_FLOAT_EQ(out_dvc[ci4], h_dv_full[si4]);
            } else {
                EXPECT_FLOAT_EQ(out_dvc[ci4], 0.0F);
            }
        }
    }
    EXPECT_LE(max_abs_diff(ref_sc, out_sc), 1e-6F);
}

TEST(V71H100Opt, WaveH6HopperKernelsParity) {
    // 1. AttnRes Fwd + Bwd with alpha_src_major=true and rstd_bank=nullptr vs standard layout
    {
        constexpr int kR = 73;
        constexpr int kW = 512;
        constexpr int kQ = 5;
        constexpr float kEps = 1.0e-6F;
        const Sz n_rw = static_cast<Sz>(kR) * kW;
        const auto h_vb = to_bf16(rand_f32(static_cast<Sz>(kQ) * n_rw, 1601U, -1.0F, 1.0F));
        const auto h_q = rand_f32(static_cast<Sz>(kQ) * kW, 1602U, -0.5F, 0.5F);
        const auto h_g = rand_f32(kW, 1603U, 0.5F, 1.5F);
        const auto h_dy = to_bf16(rand_f32(static_cast<Sz>(kQ) * n_rw, 1604U, -0.5F, 0.5F));
        const auto h_mda = rand_f32(static_cast<Sz>(kQ) * kR, 1605U, -0.3F, 0.3F);
        const auto h_px = to_bf16(rand_f32(n_rw, 1606U, -1.0F, 1.0F));
        const auto h_pg = rand_f32(kW, 1607U, 0.5F, 1.5F);
        const auto h_prs = rand_f32(kR, 1608U, 0.5F, 1.5F);

        DevBuf<__nv_bfloat16> d_vb(static_cast<Sz>(kQ) * n_rw), d_dy(static_cast<Sz>(kQ) * n_rw),
            d_px(n_rw);
        DevBuf<float> d_q(static_cast<Sz>(kQ) * kW), d_g(kW), d_mda(static_cast<Sz>(kQ) * kR),
            d_pg(kW), d_prs(kR);
        d_vb.upload(h_vb);
        d_q.upload(h_q);
        d_g.upload(h_g);
        d_dy.upload(h_dy);
        d_mda.upload(h_mda);
        d_px.upload(h_px);
        d_pg.upload(h_pg);
        d_prs.upload(h_prs);

        const Sz n_ab = static_cast<Sz>(kQ) * kR * kQ;
        DevBuf<float> d_ab_ref(n_ab), d_rb_ref(n_ab), d_ab_sm(n_ab);
        DevBuf<__nv_bfloat16> d_x_ref(n_rw), d_ln_ref(n_rw), d_x_sm(n_rw), d_ln_sm(n_rw);
        DevBuf<float> d_lrs_ref(kR), d_lrs_sm(kR);
        d_ab_ref.zero();
        d_rb_ref.zero();
        d_ab_sm.zero();
        for (int s = 0; s < kQ; ++s) {
            const vk::SublayerAttnResConfig fc{kR, kW, s + 1, kQ, kEps};
            const Sz off_q = static_cast<Sz>(s) * kW;
            const Sz off_a = static_cast<Sz>(s) * kR * kQ;
            vk::AttnResRmsNormBf16G4FwdViews vr{
                d_vb.ptr,
                d_q.ptr + off_q,
                d_g.ptr,
                nullptr,
                nullptr,
                d_ln_ref.ptr,
                d_lrs_ref.ptr,
                d_ab_ref.ptr + off_a,
                d_rb_ref.ptr + off_a,
                d_x_ref.ptr,
                false
            };
            vk::AttnResRmsNormBf16G4FwdViews vs{
                d_vb.ptr,
                d_q.ptr + off_q,
                d_g.ptr,
                nullptr,
                nullptr,
                d_ln_sm.ptr,
                d_lrs_sm.ptr,
                d_ab_sm.ptr + off_a,
                nullptr,
                d_x_sm.ptr,
                true
            };
            EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fc, vr, 0, nullptr));
            EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fc, vs, 0, nullptr));
        }

        DevBuf<__nv_bfloat16> d_dx_ref(n_rw), d_dx_sm(n_rw);
        DevBuf<__nv_bfloat16> d_cf_ref(static_cast<Sz>(kQ) * kR), d_cf_sm(static_cast<Sz>(kQ) * kR);
        DevBuf<float> d_dg_ref(kW), d_dg_sm(kW);
        d_dg_ref.zero();
        d_dg_sm.zero();
        d_cf_ref.zero();
        d_cf_sm.zero();
        const vk::SublayerAttnResConfig bc{kR, kW, kQ, kQ, kEps};
        for (int sk = 0; sk < kQ; ++sk) {
            vk::AttnResPullPostNormBf16G4BwdViews br{
                d_vb.ptr,
                d_q.ptr,
                d_dy.ptr,
                d_ab_ref.ptr,
                d_rb_ref.ptr,
                d_mda.ptr,
                nullptr,
                sk,
                kQ,
                nullptr,
                d_pg.ptr,
                d_prs.ptr,
                nullptr,
                d_dx_ref.ptr,
                d_dg_ref.ptr,
                d_px.ptr,
                d_cf_ref.ptr,
                false
            };
            vk::AttnResPullPostNormBf16G4BwdViews bs{
                d_vb.ptr,
                d_q.ptr,
                d_dy.ptr,
                d_ab_sm.ptr,
                nullptr,
                d_mda.ptr,
                nullptr,
                sk,
                kQ,
                nullptr,
                d_pg.ptr,
                d_prs.ptr,
                nullptr,
                d_dx_sm.ptr,
                d_dg_sm.ptr,
                d_px.ptr,
                d_cf_sm.ptr,
                true
            };
            EXPECT_TRUE(
                vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(bc, br, kQ, 0, nullptr)
            );
            EXPECT_TRUE(
                vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(bc, bs, kQ, 0, nullptr)
            );
        }
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 attnres sync");
        EXPECT_LE(
            max_abs_diff(from_bf16(d_ln_ref.download()), from_bf16(d_ln_sm.download())),
            1e-4F
        );
        EXPECT_LE(
            max_abs_diff(from_bf16(d_dx_ref.download()), from_bf16(d_dx_sm.download())),
            1e-4F
        );
        EXPECT_LE(
            max_abs_diff(from_bf16(d_cf_ref.download()), from_bf16(d_cf_sm.download())),
            1e-4F
        );
        EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_sm.download()), 1e-3F);
    }

    // 2. Mixed-dtype RMSNorm Bwd (<true,false> and <false,false>) + FP32 GELU Bwd vs G4
    {
        constexpr int kR = 131;
        constexpr int kW = 512;
        const Sz n = static_cast<Sz>(kR) * kW;
        const auto h_x = rand_f32(n, 1611U, -1.5F, 1.5F);
        const auto h_xb = to_bf16(h_x);
        const auto h_dy = rand_f32(n, 1612U, -0.5F, 0.5F);
        const auto h_g = rand_f32(kW, 1613U, 0.5F, 1.5F);
        const auto h_b = rand_f32(kW, 1614U, -0.2F, 0.2F);
        std::vector<float> h_rs(kR, 1.0F);
        for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float v = h_x[r * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(v) * v;
            }
            h_rs[r] = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
        }
        DevBuf<float> d_x(n), d_dy(n), d_g(kW), d_b(kW), d_rs(kR);
        DevBuf<__nv_bfloat16> d_xb(n);
        d_x.upload(h_x);
        d_xb.upload(h_xb);
        d_dy.upload(h_dy);
        d_g.upload(h_g);
        d_b.upload(h_b);
        d_rs.upload(h_rs);

        DevBuf<float> d_dx_r(n), d_dx_h(n), d_dg_r(kW), d_dg_h(kW), d_db_r(kW), d_db_h(kW);
        DevBuf<__nv_bfloat16> d_dxb_r(n), d_dxb_h(n);
        d_dg_r.zero();
        d_dg_h.zero();
        d_db_r.zero();
        d_db_h.zero();

        const vk::RmsNormConfig rc{kR, kW, 1.0e-6F, false};
        vk::launch_v71_rmsnorm_bwd_bf16_g4(
            rc,
            {d_x.ptr,
             d_g.ptr,
             d_rs.ptr,
             d_dy.ptr,
             d_dx_r.ptr,
             d_dxb_r.ptr,
             d_dg_r.ptr,
             nullptr,
             nullptr,
             nullptr},
            nullptr
        );
        EXPECT_TRUE(
            vk::try_launch_v71_rmsnorm_bwd_bf16_h100(
                rc,
                {d_x.ptr,
                 d_g.ptr,
                 d_rs.ptr,
                 d_dy.ptr,
                 d_dx_h.ptr,
                 d_dxb_h.ptr,
                 d_dg_h.ptr,
                 nullptr,
                 nullptr,
                 nullptr},
                nullptr
            )
        );
        DevBuf<float> d_gdx_r(n), d_gdx_h(n);
        DevBuf<__nv_bfloat16> d_gdxb_r(n), d_gdxb_h(n);
        const vk::GeluErffConfig gc{kR, kW, true};
        vk::launch_v71_gelu_erff_bwd_bf16_g4(
            gc,
            {d_x.ptr,
             d_b.ptr,
             d_gdx_r.ptr,
             d_gdxb_r.ptr,
             nullptr,
             d_dy.ptr,
             d_db_r.ptr,
             nullptr,
             nullptr,
             nullptr},
            nullptr
        );
        EXPECT_TRUE(
            vk::try_launch_v71_gelu_erff_bwd_bf16_h100(
                gc,
                {d_x.ptr,
                 d_b.ptr,
                 d_gdx_h.ptr,
                 d_gdxb_h.ptr,
                 nullptr,
                 d_dy.ptr,
                 d_db_h.ptr,
                 nullptr,
                 nullptr,
                 nullptr},
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 rms/gelu sync");
        EXPECT_LE(max_abs_diff(d_dx_r.download(), d_dx_h.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(d_dg_r.download(), d_dg_h.download()), 1e-3F);
        EXPECT_LE(max_abs_diff(d_gdx_r.download(), d_gdx_h.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(d_db_r.download(), d_db_h.download()), 1e-3F);
    }

    // 3. Cautious-AdamW meta_spans bit-exact parity vs per-element masks
    {
        constexpr Sz kN = 16387U;
        const auto h_p = rand_f32(kN, 1621U, -1.0F, 1.0F);
        const auto h_g = rand_f32(kN, 1622U, -0.5F, 0.5F);
        const auto h_m = rand_f32(kN, 1623U, -0.1F, 0.1F);
        const auto h_v = rand_f32(kN, 1624U, 0.01F, 0.2F);
        std::vector<std::uint8_t> h_wd(kN), h_grp(kN);
        std::vector<vk::AdamWMetaSpan> h_spans{
            {4096U, 1U, 0U, 0U},
            {9000U, 2U, 1U, 0U},
            {13001U, 0U, 2U, 0U},
            {static_cast<std::uint32_t>(kN), 1U, 2U, 0U},
        };
        std::uint32_t cur = 0U;
        for (const auto& sp : h_spans) {
            for (std::uint32_t i = cur; i < sp.end_elem; ++i) {
                h_wd[i] = sp.wd_mode;
                h_grp[i] = sp.lr_group;
            }
            cur = sp.end_elem;
        }
        DevBuf<float> d_p1(kN), d_p2(kN), d_g(kN), d_m1(kN), d_m2(kN), d_v1(kN), d_v2(kN),
            d_nsq(1U);
        DevBuf<__nv_bfloat16> d_pb1(kN), d_pb2(kN);
        DevBuf<std::uint8_t> d_wd(kN), d_grp(kN);
        DevBuf<std::uint32_t> d_nf(1U);
        DevBuf<vk::AdamWMetaSpan> d_sp(h_spans.size());
        d_p1.upload(h_p);
        d_p2.upload(h_p);
        d_g.upload(h_g);
        d_m1.upload(h_m);
        d_m2.upload(h_m);
        d_v1.upload(h_v);
        d_v2.upload(h_v);
        d_wd.upload(h_wd);
        d_grp.upload(h_grp);
        d_sp.upload(h_spans);
        d_nsq.upload({1.5F});
        d_nf.zero();

        vk::CautiousAdamWConfig ac{};
        ac.total_numel = kN;
        ac.step = 7U;
        ac.lr_enc = 3e-4F;
        ac.lr_scorer = 3e-4F;
        ac.lr_critic = 1e-4F;
        ac.weight_decay = 0.04F;
        ac.weight_decay_critic = 0.08F;
        ac.norm_wd = 0.01F;
        ac.cautious = true;
        ac.cautious_wd = false;
        ac.fair_cast_sr = true;
        const float bc1_inv = 1.0F / (1.0F - std::pow(ac.beta1, 7.0F));
        const float bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, 7.0F));

        vk::CautiousAdamWViews v_mask{
            d_p1.ptr,
            d_pb1.ptr,
            d_g.ptr,
            d_m1.ptr,
            d_v1.ptr,
            nullptr,
            d_wd.ptr,
            d_grp.ptr,
            d_nsq.ptr,
            d_nf.ptr,
            nullptr,
            0
        };
        vk::CautiousAdamWViews v_span{
            d_p2.ptr,
            d_pb2.ptr,
            d_g.ptr,
            d_m2.ptr,
            d_v2.ptr,
            nullptr,
            nullptr,
            nullptr,
            d_nsq.ptr,
            d_nf.ptr,
            d_sp.ptr,
            static_cast<int>(h_spans.size())
        };
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(ac, v_mask, bc1_inv, bc2_inv, nullptr)
        );
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(ac, v_span, bc1_inv, bc2_inv, nullptr)
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 adamw sync");
        EXPECT_EQ(d_p1.download(), d_p2.download());
        EXPECT_EQ(d_m1.download(), d_m2.download());
        EXPECT_EQ(d_v1.download(), d_v2.download());
    }

    // 4. Belief Bilinear Fwd + Scorer SoftCap Bwd + Fused Stem/Scorer Norm vs exact CPU refs
    {
        constexpr int kB = 6;
        constexpr int kR = 128;
        const auto h_b1t = rand_f32(static_cast<Sz>(kB) * 34U * kR, 1631U, -0.5F, 0.5F);
        const auto h_b1s = rand_f32(static_cast<Sz>(kB) * 4U * kR, 1632U, -0.5F, 0.5F);
        const auto h_b1b = rand_f32(4U, 1633U, -0.2F, 0.2F);
        const auto h_b2t = rand_f32(static_cast<Sz>(kB) * 34U * kR, 1634U, -0.5F, 0.5F);
        const auto h_b2s = rand_f32(static_cast<Sz>(kB) * 3U * kR, 1635U, -0.5F, 0.5F);
        const auto h_b2b = rand_f32(1U, 1636U, -0.2F, 0.2F);
        DevBuf<float> d_b1t(h_b1t.size()), d_b1s(h_b1s.size()), d_b1b(4U), d_b2t(h_b2t.size()),
            d_b2s(h_b2s.size()), d_b2b(1U);
        DevBuf<float> d_b1o(static_cast<Sz>(kB) * 34U * 4U), d_b2o(static_cast<Sz>(kB) * 3U * 34U);
        d_b1t.upload(h_b1t);
        d_b1s.upload(h_b1s);
        d_b1b.upload(h_b1b);
        d_b2t.upload(h_b2t);
        d_b2s.upload(h_b2s);
        d_b2b.upload(h_b2b);
        d_b1o.zero();
        d_b2o.zero();
        EXPECT_TRUE(
            vk::try_launch_v71_belief_bilinear_fwd_h100(
                {kB, kR},
                {d_b1t.ptr,
                 d_b1s.ptr,
                 d_b1b.ptr,
                 d_b2t.ptr,
                 d_b2s.ptr,
                 d_b2b.ptr,
                 d_b1o.ptr,
                 d_b2o.ptr},
                nullptr
            )
        );

        constexpr int kCap = 64;
        constexpr int kTot = 49;
        constexpr int kW = 512;
        constexpr float kSoftCap = 18.0F;
        const auto h_h1 = rand_f32(static_cast<Sz>(kCap) * kW, 1641U, -1.0F, 1.0F);
        const auto h_w3 = rand_f32(kW, 1642U, -0.5F, 0.5F);
        const auto h_dl = rand_f32(kCap, 1643U, -0.5F, 0.5F);
        std::vector<float> h_h1rs(kCap, 0.0F), h_z(kCap, 0.0F);
        for (Sz i = 0U; i < static_cast<Sz>(kTot); ++i) {
            double sq = 0.0, dot = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x = h_h1[i * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(x) * x;
                dot += static_cast<double>(x) * h_w3[c];
            }
            h_h1rs[i] = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            h_z[i] = static_cast<float>(dot) * h_h1rs[i];
        }
        DevBuf<float> d_h1(h_h1.size()), d_w3(kW), d_h1rs(kCap), d_z(kCap), d_dl(kCap);
        DevBuf<float> d_dh1(h_h1.size()), d_dw3(kW);
        d_h1.upload(h_h1);
        d_w3.upload(h_w3);
        d_h1rs.upload(h_h1rs);
        d_z.upload(h_z);
        d_dl.upload(h_dl);
        d_dh1.upload(std::vector<float>(h_h1.size(), 9.0F));
        d_dw3.zero();
        EXPECT_TRUE(
            vk::try_launch_v71_scorer_dot_softcap_bwd_h100(
                {kTot, kCap, kW, kSoftCap, 1.0e-6F},
                {d_h1.ptr, d_w3.ptr, d_h1rs.ptr, d_z.ptr, d_dl.ptr, d_dh1.ptr, d_dw3.ptr},
                nullptr
            )
        );

        // Stem fused roles + RMSNorm and Scorer fused add + RMSNorm
        constexpr int kT = 39;
        const Sz n_st = static_cast<Sz>(kB) * kT * kW;
        const auto h_st = rand_f32(n_st, 1651U, -1.0F, 1.0F);
        const auto h_rl = rand_f32(static_cast<Sz>(kT) * kW, 1652U, -0.3F, 0.3F);
        const auto h_sg = rand_f32(kW, 1653U, 0.5F, 1.5F);
        DevBuf<float> d_st(n_st), d_rl(h_rl.size()), d_sg(kW), d_srs(static_cast<Sz>(kB) * kT);
        DevBuf<__nv_bfloat16> d_v0(n_st);
        d_st.upload(h_st);
        d_rl.upload(h_rl);
        d_sg.upload(h_sg);
        EXPECT_TRUE(
            vk::try_launch_v71_stem_roles_rmsnorm_fwd_h100(
                {d_st.ptr, d_rl.ptr, d_sg.ptr, d_v0.ptr, d_srs.ptr, kB, kT, kW, 1.0e-6F},
                nullptr
            )
        );
        const auto h_sc_dst = rand_f32(static_cast<Sz>(kCap) * kW, 1654U, -1.0F, 1.0F);
        const auto h_sc_add = rand_f32(static_cast<Sz>(kCap) * kW, 1655U, -1.0F, 1.0F);
        DevBuf<float> d_sd(h_sc_dst.size()), d_sa(h_sc_add.size()), d_syf(h_sc_dst.size()),
            d_scrs(kCap);
        DevBuf<__nv_bfloat16> d_syb(h_sc_dst.size());
        d_sd.upload(h_sc_dst);
        d_sa.upload(h_sc_add);
        EXPECT_TRUE(
            vk::try_launch_v71_scorer_add_rmsnorm_fwd_h100(
                {d_sd.ptr, d_sa.ptr, d_sg.ptr, d_syf.ptr, d_syb.ptr, d_scrs.ptr, kCap, kW, 1.0e-6F},
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 tail sync");

        const float inv_sr = 1.0F / std::sqrt(static_cast<float>(kR));
        const auto out_b1 = d_b1o.download();
        const auto out_b2 = d_b2o.download();
        for (Sz b = 0U; b < static_cast<Sz>(kB); ++b) {
            for (Sz t = 0U; t < 34U; ++t) {
                for (Sz s = 0U; s < 4U; ++s) {
                    float acc = 0.0F;
                    for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
                        acc += h_b1t[(b * 34U + t) * static_cast<Sz>(kR) + r] *
                            h_b1s[(b * 4U + s) * static_cast<Sz>(kR) + r];
                    }
                    EXPECT_NEAR(out_b1[(b * 34U + t) * 4U + s], acc * inv_sr + h_b1b[s], 1e-4F);
                }
                for (Sz s = 0U; s < 3U; ++s) {
                    float acc = 0.0F;
                    for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
                        acc += h_b2t[(b * 34U + t) * static_cast<Sz>(kR) + r] *
                            h_b2s[(b * 3U + s) * static_cast<Sz>(kR) + r];
                    }
                    EXPECT_NEAR(out_b2[(b * 3U + s) * 34U + t], acc * inv_sr + h_b2b[0], 1e-4F);
                }
            }
        }
        const auto out_dh1 = d_dh1.download();
        const auto out_dw3 = d_dw3.download();
        std::vector<float> ref_dw3(static_cast<Sz>(kW), 0.0F);
        for (Sz i = 0U; i < static_cast<Sz>(kCap); ++i) {
            if (i >= static_cast<Sz>(kTot)) {
                for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                    EXPECT_FLOAT_EQ(out_dh1[i * static_cast<Sz>(kW) + c], 0.0F);
                }
                continue;
            }
            const float th = std::tanh(h_z[i] / kSoftCap);
            const float dz = h_dl[i] * (1.0F - th * th);
            const float rs = h_h1rs[i];
            const float coeff = (h_z[i] * rs * rs) / static_cast<float>(kW);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x = h_h1[i * static_cast<Sz>(kW) + c];
                const float ref_dx = dz * (h_w3[c] * rs - x * coeff);
                EXPECT_NEAR(out_dh1[i * static_cast<Sz>(kW) + c], ref_dx, 2e-4F);
                ref_dw3[c] += dz * x * rs;
            }
        }
        EXPECT_LE(max_abs_diff(ref_dw3, out_dw3), 5e-4F);

        const auto out_st = d_st.download();
        const auto out_v0 = from_bf16(d_v0.download());
        for (Sz r = 0U; r < static_cast<Sz>(kB * kT); ++r) {
            const Sz t = r % static_cast<Sz>(kT);
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_st[r * static_cast<Sz>(kW) + c] + h_rl[t * static_cast<Sz>(kW) + c];
                EXPECT_NEAR(out_st[r * static_cast<Sz>(kW) + c], x, 1e-6F);
                sq += static_cast<double>(x) * x;
            }
            const float rs = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float y = out_st[r * static_cast<Sz>(kW) + c] * rs * h_sg[c];
                EXPECT_NEAR(out_v0[r * static_cast<Sz>(kW) + c], y, 2e-2F);
            }
        }
        const auto out_syf = d_syf.download();
        for (Sz r = 0U; r < static_cast<Sz>(kCap); ++r) {
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_sc_dst[r * static_cast<Sz>(kW) + c] + h_sc_add[r * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(x) * x;
            }
            const float rs = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_sc_dst[r * static_cast<Sz>(kW) + c] + h_sc_add[r * static_cast<Sz>(kW) + c];
                EXPECT_NEAR(out_syf[r * static_cast<Sz>(kW) + c], x * rs * h_sg[c], 1e-4F);
            }
        }
    }
}

TEST(V71H100Opt, BeliefBilinearBwdH100Parity) {
    for (int rank : {128, 196}) {
        constexpr int kB = 12;
        const Sz n_t = static_cast<Sz>(kB) * 34U * static_cast<Sz>(rank);
        const Sz n_s1 = static_cast<Sz>(kB) * 4U * static_cast<Sz>(rank);
        const Sz n_s2 = static_cast<Sz>(kB) * 3U * static_cast<Sz>(rank);
        const Sz n_l1 = static_cast<Sz>(kB) * 34U * 4U;
        const Sz n_l2 = static_cast<Sz>(kB) * 3U * 34U;
        const auto h_b1t = rand_f32(n_t, static_cast<std::uint32_t>(1800 + rank), -0.8F, 0.8F);
        const auto h_b1s = rand_f32(n_s1, static_cast<std::uint32_t>(1801 + rank), -0.8F, 0.8F);
        const auto h_b2t = rand_f32(n_t, static_cast<std::uint32_t>(1802 + rank), -0.8F, 0.8F);
        const auto h_b2s = rand_f32(n_s2, static_cast<std::uint32_t>(1803 + rank), -0.8F, 0.8F);
        const auto h_dl1 = rand_f32(n_l1, static_cast<std::uint32_t>(1804 + rank), -0.5F, 0.5F);
        const auto h_dl2 = rand_f32(n_l2, static_cast<std::uint32_t>(1805 + rank), -0.5F, 0.5F);
        const std::vector<float> h_b1b_init = {0.25F, -0.5F, 0.125F, 0.75F};
        const std::vector<float> h_b2b_init = {-0.375F};

        DevBuf<float> d_b1t(n_t), d_b1s(n_s1), d_b2t(n_t), d_b2s(n_s2), d_dl1(n_l1), d_dl2(n_l2);
        DevBuf<float> d_db1t(n_t), d_db1s(n_s1), d_db1b(4U), d_db2t(n_t), d_db2s(n_s2), d_db2b(1U);
        d_b1t.upload(h_b1t);
        d_b1s.upload(h_b1s);
        d_b2t.upload(h_b2t);
        d_b2s.upload(h_b2s);
        d_dl1.upload(h_dl1);
        d_dl2.upload(h_dl2);
        d_db1b.upload(h_b1b_init);
        d_db2b.upload(h_b2b_init);

        const vk::BeliefV71Config cfg{kB, rank};
        const vk::BeliefV71BwdViews v{
            .b1_tile = d_b1t.ptr,
            .b1_seat = d_b1s.ptr,
            .b2b_tile = d_b2t.ptr,
            .b2b_seat = d_b2s.ptr,
            .db1_logits = d_dl1.ptr,
            .db2b_logits = d_dl2.ptr,
            .db1_tile = d_db1t.ptr,
            .db1_seat = d_db1s.ptr,
            .db1_bias = d_db1b.ptr,
            .db2b_tile = d_db2t.ptr,
            .db2b_seat = d_db2s.ptr,
            .db2b_bias = d_db2b.ptr,
        };
        EXPECT_TRUE(vk::try_launch_v71_belief_bilinear_bwd_h100(cfg, v, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b belief bwd sync");

        const float inv_sr = 1.0F / std::sqrt(static_cast<float>(rank));
        std::vector<float> ref_db1t(n_t, 0.0F), ref_db1s(n_s1, 0.0F);
        std::vector<float> ref_db2t(n_t, 0.0F), ref_db2s(n_s2, 0.0F);
        std::vector<float> ref_db1b = h_b1b_init;
        std::vector<float> ref_db2b = h_b2b_init;
        for (Sz b = 0U; b < static_cast<Sz>(kB); ++b) {
            for (Sz t = 0U; t < 34U; ++t) {
                for (Sz s = 0U; s < 4U; ++s) {
                    const float dl = h_dl1[(b * 34U + t) * 4U + s];
                    ref_db1b[s] += dl;
                    const float g = dl * inv_sr;
                    for (Sz r = 0U; r < static_cast<Sz>(rank); ++r) {
                        ref_db1t[(b * 34U + t) * static_cast<Sz>(rank) + r] +=
                            g * h_b1s[(b * 4U + s) * static_cast<Sz>(rank) + r];
                        ref_db1s[(b * 4U + s) * static_cast<Sz>(rank) + r] +=
                            g * h_b1t[(b * 34U + t) * static_cast<Sz>(rank) + r];
                    }
                }
                for (Sz s = 0U; s < 3U; ++s) {
                    const float dl = h_dl2[(b * 3U + s) * 34U + t];
                    ref_db2b[0] += dl;
                    const float g = dl * inv_sr;
                    for (Sz r = 0U; r < static_cast<Sz>(rank); ++r) {
                        ref_db2t[(b * 34U + t) * static_cast<Sz>(rank) + r] +=
                            g * h_b2s[(b * 3U + s) * static_cast<Sz>(rank) + r];
                        ref_db2s[(b * 3U + s) * static_cast<Sz>(rank) + r] +=
                            g * h_b2t[(b * 34U + t) * static_cast<Sz>(rank) + r];
                    }
                }
            }
        }
        EXPECT_LE(max_abs_diff(ref_db1t, d_db1t.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(ref_db1s, d_db1s.download()), 2e-4F);
        EXPECT_LE(max_abs_diff(ref_db1b, d_db1b.download()), 5e-4F);
        EXPECT_LE(max_abs_diff(ref_db2t, d_db2t.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(ref_db2s, d_db2s.download()), 2e-4F);
        EXPECT_LE(max_abs_diff(ref_db2b, d_db2b.download()), 5e-4F);
    }
}

TEST(V71H100Opt, CutlassFfnEvtParityAndAccum) {
    constexpr int kW = 512;
    constexpr int kF = 1408;
    constexpr float kInvSqrt2 = 0.70710678118654752440F;
    constexpr float kInvSqrt2Pi = 0.39894228040143267794F;
    hydra3::CublasLtContext cublas(32U * 1024U * 1024U);

    // Test both odd M-tiles (BT=312 -> exact B=8 gtest_v71_g4_wave6 shape) and even M-tiles (BT=512).
    for (int bt : {312, 512}) {
        const Sz n_x = static_cast<Sz>(bt) * kW;
        const Sz n_w1 = static_cast<Sz>(kF) * kW;
        const Sz n_w2 = static_cast<Sz>(kW) * kF;
        const Sz n_h = static_cast<Sz>(bt) * kF;

        const auto h_x = to_bf16(rand_f32(n_x, static_cast<std::uint32_t>(2100 + bt), -0.5F, 0.5F));
        const auto h_w1 =
            to_bf16(rand_f32(n_w1, static_cast<std::uint32_t>(2101 + bt), -0.15F, 0.15F));
        const auto h_b1 = rand_f32(kF, static_cast<std::uint32_t>(2102 + bt), -0.3F, 0.3F);
        const auto h_dout =
            to_bf16(rand_f32(n_x, static_cast<std::uint32_t>(2103 + bt), -0.5F, 0.5F));
        const auto h_w2 =
            to_bf16(rand_f32(n_w2, static_cast<std::uint32_t>(2104 + bt), -0.15F, 0.15F));

        DevBuf<Bf16> d_x(n_x), d_w1(n_w1), d_pre(n_h), d_act_tr(n_h), d_act_rn(n_h);
        DevBuf<Bf16> d_dout(n_x), d_w2(n_w2), d_dpre(n_h);
        DevBuf<float> d_b1(kF), d_db1(kF);
        d_x.upload(h_x);
        d_w1.upload(h_w1);
        d_b1.upload(h_b1);
        d_dout.upload(h_dout);
        d_w2.upload(h_w2);

        const vk::H100Ff0GeluEvtArgs
            ff0_tr{bt, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, d_pre.ptr, d_act_tr.ptr};
        if (!vk::try_launch_v71_ff0_fwd_bias_gelu_h100(ff0_tr, nullptr)) {
            GTEST_SKIP() << "CUTLASS sm_90a FFN EVT unavailable on this build/device";
        }
        const vk::H100Ff0GeluEvtArgs
            ff0_rn{bt, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, nullptr, d_act_rn.ptr};
        ASSERT_TRUE(vk::try_launch_v71_ff0_fwd_bias_gelu_h100(ff0_rn, nullptr));

        // Seed db1 with a non-zero initial vector and run twice to verify accumulate_dbias (+=).
        const auto h_db1_init = rand_f32(kF, static_cast<std::uint32_t>(2105 + bt), -0.5F, 0.5F);
        d_db1.upload(h_db1_init);
        const vk::H100Ff2DgeluEvtArgs ff2_bwd{
            bt,
            kF,
            kW,
            d_dout.ptr,
            d_w2.ptr,
            d_pre.ptr,
            d_dpre.ptr,
            d_db1.ptr,
            cublas.workspace(),
            cublas.workspace_bytes(),
            true
        };
        ASSERT_TRUE(vk::try_launch_v71_ff2_dx_dgelu_dbias_h100(ff2_bwd, nullptr));
        ASSERT_TRUE(vk::try_launch_v71_ff2_dx_dgelu_dbias_h100(ff2_bwd, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b cutlass ffn evt sync");

        // 1. Runner vs Trainer bit-exact 0.0F parity when pre_bf16_out == nullptr.
        const auto out_act_tr = from_bf16(d_act_tr.download());
        const auto out_act_rn = from_bf16(d_act_rn.download());
        EXPECT_FLOAT_EQ(max_abs_diff(out_act_tr, out_act_rn), 0.0F);

        // 2. Compare against cuBLASLt + exact CPU GELU/dGELU reference.
        DevBuf<Bf16> d_ref_pre(n_h), d_ref_dh(n_h);
        cublas.linear_bf16(
            bt,
            kF,
            kW,
            d_x.ptr,
            d_w1.ptr,
            nullptr,
            d_ref_pre.ptr,
            hydra3::GemmEpilogue::Default,
            nullptr,
            nullptr
        );
        cublas.linear_bwd_dx_bf16(bt, kW, kF, d_dout.ptr, d_w2.ptr, d_ref_dh.ptr, false, nullptr);
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b cutlass ref cublas sync");

        const auto ref_pre_raw = from_bf16(d_ref_pre.download());
        const auto ref_dh = from_bf16(d_ref_dh.download());
        const auto out_pre = from_bf16(d_pre.download());
        const auto out_dpre = from_bf16(d_dpre.download());
        const auto out_db1 = d_db1.download();

        std::vector<float> ref_pre(n_h), ref_act(n_h), ref_dpre(n_h);
        std::vector<float> ref_db1 = h_db1_init;
        for (Sz r = 0U; r < static_cast<Sz>(bt); ++r) {
            for (Sz c = 0U; c < static_cast<Sz>(kF); ++c) {
                const Sz idx = r * kF + c;
                const float z = __bfloat162float(__float2bfloat16_rn(ref_pre_raw[idx] + h_b1[c]));
                ref_pre[idx] = z;
                const float cdf = 0.5F * (1.0F + std::erff(z * kInvSqrt2));
                const float pdf = kInvSqrt2Pi * std::expf(-0.5F * z * z);
                ref_act[idx] = z * cdf;
                const float dp = ref_dh[idx] * (cdf + z * pdf);
                ref_dpre[idx] = dp;
                ref_db1[c] += 2.0F * dp;
            }
        }
        EXPECT_LE(max_abs_diff(ref_pre, out_pre), 2.5e-2F);
        EXPECT_LE(max_abs_diff(ref_act, out_act_tr), 2.5e-2F);
        EXPECT_LE(max_abs_diff(ref_dpre, out_dpre), 3.0e-2F);
        EXPECT_LE(max_abs_diff(ref_db1, out_db1), 0.35F);
    }
}

}  // namespace
