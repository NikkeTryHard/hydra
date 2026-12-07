#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/g4_opt.cuh"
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

}  // namespace
