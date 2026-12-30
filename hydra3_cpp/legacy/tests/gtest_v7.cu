#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

namespace {

using bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using vf = std::vector<float>;
using vd = std::vector<double>;
using vbf = std::vector<bf16>;
using vu8 = std::vector<u8>;
using hydra3::cuda_check;
using hydra3::GpuArena;

constexpr double kLnEps = 1e-5;

class TempPathGuard {
public:
    TempPathGuard(std::string_view tag, std::string_view ext) {
        static std::atomic<std::uint64_t> seq{0U};
        const auto s = seq.fetch_add(1U, std::memory_order_relaxed);
        const auto dir = std::filesystem::temp_directory_path();
        path_ = dir /
            ("hydra3_gtest_v7_" + std::to_string(::getpid()) + "_" + std::string(tag) + "_" +
             std::to_string(s) + std::string(ext));
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    ~TempPathGuard() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    TempPathGuard(const TempPathGuard&) = delete;
    TempPathGuard& operator=(const TempPathGuard&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

vf make_rand(std::mt19937_64& rng, std::size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    vf out(n);
    for (float& x : out) {
        x = dist(rng);
    }
    return out;
}

vbf to_bf16(const vf& src) {
    vbf out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = __float2bfloat16(src[i]);
    }
    return out;
}

vd qbf64(const vf& src) {
    vd out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(__float2bfloat16(src[i])));
    }
    return out;
}

float fp8_to_f32(u8 b, bool e5m2) {
    const float s = ((b & 0x80U) != 0U) ? -1.0f : 1.0f;
    const int eb = e5m2 ? 5 : 4;
    const int mb = e5m2 ? 2 : 3;
    const int bias = e5m2 ? 15 : 7;
    const int e = static_cast<int>((b >> mb) & ((1 << eb) - 1));
    const int m = static_cast<int>(b & ((1 << mb) - 1));
    if (e == ((1 << eb) - 1) && (e5m2 || m == 7)) {
        return (e5m2 && m == 0) ? (s * INFINITY) : NAN;
    }
    const float f = static_cast<float>(m) / static_cast<float>(1 << mb);
    return (e == 0) ? (s * std::ldexp(f, 1 - bias)) : (s * std::ldexp(1.0f + f, e - bias));
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "h2d"
        );
    }
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    }
    return out;
}

TEST(V7Test, ConfigValidationAndParamCount) {
    hydra3::ModelConfig cfg{};
    cfg.width = 512;
    cfg.depth = 8;
    cfg.heads = 8;
    cfg.ff = 1408;
    cfg.scorer = hydra3::ScorerKind::Edit;
    cfg.critic_classes = 4;
    cfg.gated_attn = true;
    cfg.attn_res = true;

    EXPECT_NO_THROW(cfg.validate());
    EXPECT_EQ(cfg.attn_res_segments(), 4);
    EXPECT_EQ(cfg.attn_res_seg_len(), 2);
    EXPECT_EQ(cfg.parameter_count(), 24007749ULL);

    hydra3::ModelConfig bad = cfg;
    bad.critic_classes = 2;
    EXPECT_THROW(bad.validate(), std::invalid_argument);
}

TEST(V7Test, CheckpointV2RoundTripAndInit) {
    hydra3::ModelConfig cfg{};
    cfg.width = 64;
    cfg.depth = 4;
    cfg.heads = 2;
    cfg.ff = 128;
    cfg.scorer = hydra3::ScorerKind::Edit;
    cfg.critic_classes = 4;
    cfg.gated_attn = true;
    cfg.attn_res = true;

    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, 77ULL);
    EXPECT_EQ(params.total_numel(), cfg.parameter_count());

    const auto& ids = params.ids();
    const auto& specs = params.specs();
    const auto q_host =
        d2h(params.fp32(ids.attn_res_q), specs[static_cast<std::size_t>(ids.attn_res_q)].numel);
    for (float x : q_host) {
        EXPECT_FLOAT_EQ(x, 0.0f);
    }
    for (int l = 0; l < cfg.depth; ++l) {
        const int bid = ids.blocks[static_cast<std::size_t>(l)].attn_gate_b;
        const auto gb_host = d2h(params.fp32(bid), specs[static_cast<std::size_t>(bid)].numel);
        for (float x : gb_host) {
            EXPECT_FLOAT_EQ(x, 1.0f);
        }
    }

    TempPathGuard guard("ckpt", ".safetensors");
    hydra3::CheckpointMeta meta{};
    meta.config = cfg;
    meta.updates = 3U;
    meta.has_rng = true;
    meta.rng_seed = 77ULL;
    hydra3::save_checkpoint_v2(guard.path(), params, nullptr, meta);

    hydra3::CheckpointMeta loaded_meta{};
    auto reloaded = hydra3::load_checkpoint_v2_new(guard.path(), &loaded_meta);
    EXPECT_EQ(loaded_meta.config.width, cfg.width);
    EXPECT_EQ(loaded_meta.config.critic_classes, 4);
    EXPECT_TRUE(loaded_meta.config.gated_attn);
    EXPECT_TRUE(loaded_meta.config.attn_res);
    EXPECT_FALSE(loaded_meta.has_ppo_best_eval_pt10);
    EXPECT_EQ(reloaded->total_numel(), params.total_numel());

    // Verify ppo_best_eval_pt10 round-trips cleanly (both positive and negative finite values).
    for (const double best_val : {14.375, -7.25}) {
        hydra3::CheckpointMeta best_meta = meta;
        best_meta.has_ppo_best_eval_pt10 = true;
        best_meta.ppo_best_eval_pt10 = best_val;
        hydra3::save_checkpoint_v2(guard.path(), params, nullptr, best_meta);
        const hydra3::CheckpointMeta read_back = hydra3::read_checkpoint_meta(guard.path());
        EXPECT_TRUE(read_back.has_ppo_best_eval_pt10);
        EXPECT_NEAR(read_back.ppo_best_eval_pt10, best_val, 1e-9);
    }

    const auto w_orig = d2h(params.fp32_base(), params.padded_numel());
    const auto w_load = d2h(reloaded->fp32_base(), reloaded->padded_numel());
    ASSERT_EQ(w_orig.size(), w_load.size());
    for (std::size_t i = 0; i < w_orig.size(); ++i) {
        EXPECT_FLOAT_EQ(w_orig[i], w_load[i]);
    }

    hydra3::ModelConfig wrong_cfg = cfg;
    wrong_cfg.gated_attn = false;
    hydra3::PolicyParams mismatch(wrong_cfg);
    EXPECT_THROW(hydra3::load_checkpoint_v2(guard.path(), mismatch, nullptr), std::runtime_error);
}

TEST(V7Test, PopulatePhoenixMetrics) {
    hydra3::EvalResult res{};
    res.placements_first_to_fourth = {30, 24, 26, 20};
    std::vector<std::array<int, 4>> blocks;
    for (int i = 0; i < 20; ++i) {
        blocks.push_back({(i < 10) ? 2 : 1, (i < 4) ? 2 : 1, (i < 6) ? 2 : 1, 1});
    }
    hydra3::populate_phoenix_metrics(res, blocks, 12345ULL);

    EXPECT_TRUE(res.has_d_star);
    EXPECT_NEAR(res.d_star_phoenix, (6.0 * 30.0 + 3.0 * 24.0) / 20.0 - 2.0, 1e-12);
    EXPECT_NEAR(res.delta_pt_7d, 90.0 * 0.30 + 45.0 * 0.24 - 135.0 * 0.20, 1e-12);
    EXPECT_NEAR(res.delta_pt_9d, 90.0 * 0.30 + 45.0 * 0.24 - 165.0 * 0.20, 1e-12);
    EXPECT_NEAR(res.delta_pt_10d, 90.0 * 0.30 + 45.0 * 0.24 - 180.0 * 0.20, 1e-12);
    EXPECT_TRUE(res.has_pt10_ci);
    EXPECT_TRUE(res.has_d_star_ci);
    EXPECT_EQ(res.p4_zero_replicates, 0);
    EXPECT_LT(res.d_star_ci_low, res.d_star_ci_high);

    hydra3::EvalResult res2{};
    res2.placements_first_to_fourth = res.placements_first_to_fourth;
    hydra3::populate_phoenix_metrics(res2, blocks, 12345ULL);
    EXPECT_DOUBLE_EQ(res.d_star_ci_low, res2.d_star_ci_low);
    EXPECT_DOUBLE_EQ(res.pt10_ci_high, res2.pt10_ci_high);

    hydra3::EvalResult sparse{};
    sparse.placements_first_to_fourth = {3, 3, 1, 1};
    const std::vector<std::array<int, 4>> sparse_blocks{{2, 1, 1, 0}, {1, 2, 0, 1}};
    hydra3::populate_phoenix_metrics(sparse, sparse_blocks, 99ULL);
    EXPECT_TRUE(sparse.has_d_star);
    EXPECT_GT(sparse.p4_zero_replicates, 0);
    EXPECT_FALSE(sparse.has_d_star_ci);
}

TEST(V7Test, WideFp8LayerNormAndCat2Bwd512) {
    std::mt19937_64 rng(0x5070BEEFULL);
    for (const int W : {256, 512}) {
        constexpr int R = 48;
        const auto x_f =
            make_rand(rng, static_cast<std::size_t>(R) * static_cast<std::size_t>(W), -1.5f, 1.5f);
        const auto br_f =
            make_rand(rng, static_cast<std::size_t>(R) * static_cast<std::size_t>(W), -0.8f, 0.8f);
        const auto bb_f = make_rand(rng, static_cast<std::size_t>(W), -0.3f, 0.3f);
        const auto g_f = make_rand(rng, static_cast<std::size_t>(W), 0.5f, 1.5f);
        const auto b_f = make_rand(rng, static_cast<std::size_t>(W), -0.5f, 0.5f);
        const auto dy_f =
            make_rand(rng, static_cast<std::size_t>(R) * static_cast<std::size_t>(W), -1.0f, 1.0f);
        const auto dx0_f =
            make_rand(rng, static_cast<std::size_t>(R) * static_cast<std::size_t>(W), -0.4f, 0.4f);

        const auto x_q = qbf64(x_f);
        const auto br_q = qbf64(br_f);
        const auto bb_q = qbf64(bb_f);
        const auto g_q = qbf64(g_f);
        const auto b_q = qbf64(b_f);
        const auto dy_q = qbf64(dy_f);
        const auto dx0_q = qbf64(dx0_f);

        GpuArena d_x(x_f.size() * sizeof(bf16));
        GpuArena d_br(br_f.size() * sizeof(bf16));
        GpuArena d_bb(bb_f.size() * sizeof(bf16));
        GpuArena d_res(x_f.size() * sizeof(bf16));
        GpuArena d_res_ip(x_f.size() * sizeof(bf16));
        GpuArena d_g(g_f.size() * sizeof(bf16));
        GpuArena d_b(b_f.size() * sizeof(bf16));
        GpuArena d_dy(dy_f.size() * sizeof(bf16));
        GpuArena d_dx(dx0_f.size() * sizeof(bf16));
        GpuArena d_mean(static_cast<std::size_t>(R) * sizeof(float));
        GpuArena d_rstd(static_cast<std::size_t>(R) * sizeof(float));
        GpuArena d_y8(x_f.size());
        GpuArena d_y8_ip(x_f.size());
        GpuArena d_dx8(x_f.size());
        GpuArena d_dg(static_cast<std::size_t>(W) * sizeof(float));
        GpuArena d_db(static_cast<std::size_t>(W) * sizeof(float));
        GpuArena d_bg(static_cast<std::size_t>(W) * sizeof(float));
        GpuArena d_sc(sizeof(float));
        GpuArena d_amax(sizeof(u32));

        h2d(d_x.at<bf16>(0U), to_bf16(x_f));
        h2d(d_br.at<bf16>(0U), to_bf16(br_f));
        h2d(d_bb.at<bf16>(0U), to_bf16(bb_f));
        h2d(d_g.at<bf16>(0U), to_bf16(g_f));
        h2d(d_b.at<bf16>(0U), to_bf16(b_f));
        h2d(d_dy.at<bf16>(0U), to_bf16(dy_f));

        constexpr float kScale = 0.05f;
        const float inv_s = 1.0f / kScale;
        h2d(d_sc.at<float>(0U), vf{inv_s});

        // 1. ln_fwd_bf16_to_fp8_e4m3 (wide)
        d_amax.zero_async(nullptr);
        hydra3::kernels::launch_ln_fwd_bf16_to_fp8_e4m3(
            d_x.at<bf16>(0U),
            d_g.at<bf16>(0U),
            d_b.at<bf16>(0U),
            d_y8.at<u8>(0U),
            d_mean.at<float>(0U),
            d_rstd.at<float>(0U),
            d_sc.at<float>(0U),
            d_amax.at<u32>(0U),
            R,
            W,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "ln_fwd_wide sync");
        const auto y8_host = d2h(d_y8.at<u8>(0U), x_f.size());
        for (int r = 0; r < R; ++r) {
            const auto ro = static_cast<std::size_t>(r) * static_cast<std::size_t>(W);
            double sum = 0.0;
            for (int c = 0; c < W; ++c) {
                sum += x_q[ro + static_cast<std::size_t>(c)];
            }
            const double mean = sum / static_cast<double>(W);
            double vs = 0.0;
            for (int c = 0; c < W; ++c) {
                const double d = x_q[ro + static_cast<std::size_t>(c)] - mean;
                vs += d * d;
            }
            const double rstd = 1.0 / std::sqrt(vs / static_cast<double>(W) + kLnEps);
            for (int c = 0; c < W; ++c) {
                const double ref = (x_q[ro + static_cast<std::size_t>(c)] - mean) * rstd *
                        g_q[static_cast<std::size_t>(c)] +
                    b_q[static_cast<std::size_t>(c)];
                const float got =
                    fp8_to_f32(y8_host[ro + static_cast<std::size_t>(c)], false) * kScale;
                EXPECT_NEAR(
                    got,
                    static_cast<float>(ref),
                    0.15f * std::fabs(static_cast<float>(ref)) + 3e-2f
                );
            }
        }

        // 2. add_ln_fwd_bf16_to_fp8_e4m3: out-of-place vs in-place (res_out == res)
        h2d(d_res_ip.at<bf16>(0U), to_bf16(x_f));
        d_amax.zero_async(nullptr);
        hydra3::kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
            d_x.at<bf16>(0U),
            d_br.at<bf16>(0U),
            d_res.at<bf16>(0U),
            d_g.at<bf16>(0U),
            d_b.at<bf16>(0U),
            d_y8.at<u8>(0U),
            d_mean.at<float>(0U),
            d_rstd.at<float>(0U),
            d_sc.at<float>(0U),
            d_amax.at<u32>(0U),
            R,
            W,
            nullptr,
            d_bb.at<bf16>(0U)
        );
        d_amax.zero_async(nullptr);
        hydra3::kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
            d_res_ip.at<bf16>(0U),
            d_br.at<bf16>(0U),
            d_res_ip.at<bf16>(0U),
            d_g.at<bf16>(0U),
            d_b.at<bf16>(0U),
            d_y8_ip.at<u8>(0U),
            nullptr,
            nullptr,
            d_sc.at<float>(0U),
            d_amax.at<u32>(0U),
            R,
            W,
            nullptr,
            d_bb.at<bf16>(0U)
        );
        cuda_check(cudaDeviceSynchronize(), "add_ln_wide sync");
        EXPECT_EQ(d2h(d_y8.at<u8>(0U), x_f.size()), d2h(d_y8_ip.at<u8>(0U), x_f.size()));
        const auto res_h = d2h(d_res.at<bf16>(0U), x_f.size());
        const auto res_ip_h = d2h(d_res_ip.at<bf16>(0U), x_f.size());
        for (std::size_t i = 0; i < res_h.size(); ++i) {
            EXPECT_FLOAT_EQ(__bfloat162float(res_h[i]), __bfloat162float(res_ip_h[i]));
        }

        // 3. ln_bwd_bf16 (wide E5M2): add_dx=true + dx_bias_grad_f32
        d_dg.zero_async(nullptr);
        d_db.zero_async(nullptr);
        d_bg.zero_async(nullptr);
        d_amax.zero_async(nullptr);
        h2d(d_dx.at<bf16>(0U), to_bf16(dx0_f));
        // Compute mean/rstd of x on GPU for exact consistency with bwd kernel
        hydra3::kernels::launch_ln_fwd_bf16(
            d_x.at<bf16>(0U),
            d_g.at<bf16>(0U),
            d_b.at<bf16>(0U),
            d_res.at<bf16>(0U),
            d_mean.at<float>(0U),
            d_rstd.at<float>(0U),
            R,
            W,
            nullptr
        );
        hydra3::kernels::launch_ln_bwd_bf16(
            d_dy.at<bf16>(0U),
            d_x.at<bf16>(0U),
            d_g.at<bf16>(0U),
            d_mean.at<float>(0U),
            d_rstd.at<float>(0U),
            d_dx.at<bf16>(0U),
            d_dg.at<float>(0U),
            d_db.at<float>(0U),
            R,
            W,
            true,
            nullptr,
            d_bg.at<float>(0U),
            d_dx8.at<u8>(0U),
            d_sc.at<float>(0U),
            d_amax.at<u32>(0U)
        );
        cuda_check(cudaDeviceSynchronize(), "ln_bwd_wide sync");
        vd ref_dx(x_f.size(), 0.0);
        vd ref_dg(static_cast<std::size_t>(W), 0.0);
        vd ref_db(static_cast<std::size_t>(W), 0.0);
        vd ref_bg(static_cast<std::size_t>(W), 0.0);
        for (int r = 0; r < R; ++r) {
            const auto ro = static_cast<std::size_t>(r) * static_cast<std::size_t>(W);
            double sum = 0.0;
            for (int c = 0; c < W; ++c) {
                sum += x_q[ro + static_cast<std::size_t>(c)];
            }
            const double mean = sum / static_cast<double>(W);
            double vs = 0.0;
            for (int c = 0; c < W; ++c) {
                const double d = x_q[ro + static_cast<std::size_t>(c)] - mean;
                vs += d * d;
            }
            const double rstd = 1.0 / std::sqrt(vs / static_cast<double>(W) + kLnEps);
            double s1 = 0.0;
            double s2 = 0.0;
            for (int c = 0; c < W; ++c) {
                const auto cu = static_cast<std::size_t>(c);
                const double xh = (x_q[ro + cu] - mean) * rstd;
                const double dyv = dy_q[ro + cu];
                ref_dg[cu] += dyv * xh;
                ref_db[cu] += dyv;
                s1 += dyv * g_q[cu];
                s2 += dyv * g_q[cu] * xh;
            }
            s1 /= static_cast<double>(W);
            s2 /= static_cast<double>(W);
            for (int c = 0; c < W; ++c) {
                const auto cu = static_cast<std::size_t>(c);
                const double xh = (x_q[ro + cu] - mean) * rstd;
                const double dxv = dx0_q[ro + cu] + rstd * (dy_q[ro + cu] * g_q[cu] - s1 - xh * s2);
                ref_dx[ro + cu] = dxv;
                ref_bg[cu] += static_cast<double>(
                    __bfloat162float(__float2bfloat16(static_cast<float>(dxv)))
                );
            }
        }
        const auto got_dx = d2h(d_dx.at<bf16>(0U), x_f.size());
        const auto got_dx8 = d2h(d_dx8.at<u8>(0U), x_f.size());
        const auto got_dg = d2h(d_dg.at<float>(0U), static_cast<std::size_t>(W));
        const auto got_db = d2h(d_db.at<float>(0U), static_cast<std::size_t>(W));
        const auto got_bg = d2h(d_bg.at<float>(0U), static_cast<std::size_t>(W));
        for (std::size_t i = 0; i < got_dx.size(); ++i) {
            const float dx_got = __bfloat162float(got_dx[i]);
            const float dx8_got = fp8_to_f32(got_dx8[i], true) * kScale;
            EXPECT_NEAR(
                dx_got,
                static_cast<float>(ref_dx[i]),
                3e-2f * std::fabs(static_cast<float>(ref_dx[i])) + 2e-2f
            );
            EXPECT_NEAR(
                dx8_got,
                static_cast<float>(ref_dx[i]),
                0.25f * std::fabs(static_cast<float>(ref_dx[i])) + 6e-2f
            );
        }
        for (int c = 0; c < W; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            EXPECT_NEAR(
                got_dg[cu],
                static_cast<float>(ref_dg[cu]),
                5e-2f * std::fabs(static_cast<float>(ref_dg[cu])) + 5e-2f
            );
            EXPECT_NEAR(
                got_db[cu],
                static_cast<float>(ref_db[cu]),
                3e-2f * std::fabs(static_cast<float>(ref_db[cu])) + 3e-2f
            );
            EXPECT_NEAR(
                got_bg[cu],
                static_cast<float>(ref_bg[cu]),
                3e-2f * std::fabs(static_cast<float>(ref_bg[cu])) + 5e-2f
            );
        }
    }

    // 4. Regression check for sg[4][1024] SMEM fix: cat2_ln_bwd at half_width = 512 (full = 1024)
    constexpr int R2 = 16;
    constexpr int HW = 512;
    const auto l_f = make_rand(rng, static_cast<std::size_t>(R2) * HW, -1.0f, 1.0f);
    const auto r_f = make_rand(rng, static_cast<std::size_t>(R2) * HW, -1.0f, 1.0f);
    const auto g2_f = make_rand(rng, 2U * HW, 0.5f, 1.5f);
    const auto b2_f = make_rand(rng, 2U * HW, -0.4f, 0.4f);
    const auto dy2_f = make_rand(rng, static_cast<std::size_t>(R2) * 2U * HW, -1.0f, 1.0f);
    GpuArena d_l(l_f.size() * sizeof(bf16));
    GpuArena d_r(r_f.size() * sizeof(bf16));
    GpuArena d_g2(g2_f.size() * sizeof(bf16));
    GpuArena d_b2(b2_f.size() * sizeof(bf16));
    GpuArena d_y2(dy2_f.size() * sizeof(bf16));
    GpuArena d_dy2(dy2_f.size() * sizeof(bf16));
    GpuArena d_dl(l_f.size() * sizeof(bf16));
    GpuArena d_dr(r_f.size() * sizeof(bf16));
    GpuArena d_m2(R2 * sizeof(float));
    GpuArena d_rs2(R2 * sizeof(float));
    GpuArena d_dg2(2U * HW * sizeof(float));
    GpuArena d_db2(2U * HW * sizeof(float));
    h2d(d_l.at<bf16>(0U), to_bf16(l_f));
    h2d(d_r.at<bf16>(0U), to_bf16(r_f));
    h2d(d_g2.at<bf16>(0U), to_bf16(g2_f));
    h2d(d_b2.at<bf16>(0U), to_bf16(b2_f));
    h2d(d_dy2.at<bf16>(0U), to_bf16(dy2_f));
    d_dg2.zero_async(nullptr);
    d_db2.zero_async(nullptr);
    hydra3::kernels::launch_cat2_ln_fwd_bf16(
        d_l.at<bf16>(0U),
        d_r.at<bf16>(0U),
        d_g2.at<bf16>(0U),
        d_b2.at<bf16>(0U),
        d_y2.at<bf16>(0U),
        d_m2.at<float>(0U),
        d_rs2.at<float>(0U),
        R2,
        HW,
        nullptr
    );
    hydra3::kernels::launch_cat2_ln_bwd_bf16(
        d_dy2.at<bf16>(0U),
        d_l.at<bf16>(0U),
        d_r.at<bf16>(0U),
        d_g2.at<bf16>(0U),
        d_m2.at<float>(0U),
        d_rs2.at<float>(0U),
        d_dl.at<bf16>(0U),
        d_dr.at<bf16>(0U),
        d_dg2.at<float>(0U),
        d_db2.at<float>(0U),
        R2,
        HW,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "cat2 1024 sync");
    const auto got_dg2 = d2h(d_dg2.at<float>(0U), 2U * HW);
    for (float x : got_dg2) {
        EXPECT_TRUE(std::isfinite(x));
    }

    // 5. Regression check: add_ln_fwd_{bf16,fp32} at W=512 with res_out=nullptr and in-place res_out==res
    constexpr int R5 = 16;
    constexpr int W5 = 512;
    const auto x5_f = make_rand(rng, static_cast<std::size_t>(R5) * W5, -1.2f, 1.2f);
    const auto br5_f = make_rand(rng, static_cast<std::size_t>(R5) * W5, -0.7f, 0.7f);
    const auto bb5_f = make_rand(rng, static_cast<std::size_t>(W5), -0.3f, 0.3f);
    const auto g5_f = make_rand(rng, static_cast<std::size_t>(W5), 0.5f, 1.5f);
    const auto b5_f = make_rand(rng, static_cast<std::size_t>(W5), -0.5f, 0.5f);
    GpuArena a5_x(x5_f.size() * sizeof(bf16));
    GpuArena a5_x_ip(x5_f.size() * sizeof(bf16));
    GpuArena a5_br(br5_f.size() * sizeof(bf16));
    GpuArena a5_bb(bb5_f.size() * sizeof(bf16));
    GpuArena a5_g(g5_f.size() * sizeof(bf16));
    GpuArena a5_b(b5_f.size() * sizeof(bf16));
    GpuArena a5_res(x5_f.size() * sizeof(bf16));
    GpuArena a5_y_ref(x5_f.size() * sizeof(bf16));
    GpuArena a5_y_null(x5_f.size() * sizeof(bf16));
    GpuArena a5_y_ip(x5_f.size() * sizeof(bf16));
    h2d(a5_x.at<bf16>(0U), to_bf16(x5_f));
    h2d(a5_x_ip.at<bf16>(0U), to_bf16(x5_f));
    h2d(a5_br.at<bf16>(0U), to_bf16(br5_f));
    h2d(a5_bb.at<bf16>(0U), to_bf16(bb5_f));
    h2d(a5_g.at<bf16>(0U), to_bf16(g5_f));
    h2d(a5_b.at<bf16>(0U), to_bf16(b5_f));
    hydra3::kernels::launch_add_ln_fwd_bf16(
        a5_x.at<bf16>(0U),
        a5_br.at<bf16>(0U),
        a5_res.at<bf16>(0U),
        a5_g.at<bf16>(0U),
        a5_b.at<bf16>(0U),
        a5_y_ref.at<bf16>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr,
        a5_bb.at<bf16>(0U)
    );
    hydra3::kernels::launch_add_ln_fwd_bf16(
        a5_x.at<bf16>(0U),
        a5_br.at<bf16>(0U),
        nullptr,
        a5_g.at<bf16>(0U),
        a5_b.at<bf16>(0U),
        a5_y_null.at<bf16>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr,
        a5_bb.at<bf16>(0U)
    );
    hydra3::kernels::launch_add_ln_fwd_bf16(
        a5_x_ip.at<bf16>(0U),
        a5_br.at<bf16>(0U),
        a5_x_ip.at<bf16>(0U),
        a5_g.at<bf16>(0U),
        a5_b.at<bf16>(0U),
        a5_y_ip.at<bf16>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr,
        a5_bb.at<bf16>(0U)
    );

    GpuArena f5_x(x5_f.size() * sizeof(float));
    GpuArena f5_x_ip(x5_f.size() * sizeof(float));
    GpuArena f5_br(br5_f.size() * sizeof(float));
    GpuArena f5_g(g5_f.size() * sizeof(float));
    GpuArena f5_b(b5_f.size() * sizeof(float));
    GpuArena f5_res(x5_f.size() * sizeof(float));
    GpuArena f5_y_ref(x5_f.size() * sizeof(float));
    GpuArena f5_y_null(x5_f.size() * sizeof(float));
    GpuArena f5_y_ip(x5_f.size() * sizeof(float));
    h2d(f5_x.at<float>(0U), x5_f);
    h2d(f5_x_ip.at<float>(0U), x5_f);
    h2d(f5_br.at<float>(0U), br5_f);
    h2d(f5_g.at<float>(0U), g5_f);
    h2d(f5_b.at<float>(0U), b5_f);
    hydra3::kernels::launch_add_ln_fwd_fp32(
        f5_x.at<float>(0U),
        f5_br.at<float>(0U),
        f5_res.at<float>(0U),
        f5_g.at<float>(0U),
        f5_b.at<float>(0U),
        f5_y_ref.at<float>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr
    );
    hydra3::kernels::launch_add_ln_fwd_fp32(
        f5_x.at<float>(0U),
        f5_br.at<float>(0U),
        nullptr,
        f5_g.at<float>(0U),
        f5_b.at<float>(0U),
        f5_y_null.at<float>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr
    );
    hydra3::kernels::launch_add_ln_fwd_fp32(
        f5_x_ip.at<float>(0U),
        f5_br.at<float>(0U),
        f5_x_ip.at<float>(0U),
        f5_g.at<float>(0U),
        f5_b.at<float>(0U),
        f5_y_ip.at<float>(0U),
        nullptr,
        nullptr,
        R5,
        W5,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "add_ln null/inplace 512 sync");

    const auto by_ref = d2h(a5_y_ref.at<bf16>(0U), x5_f.size());
    const auto by_null = d2h(a5_y_null.at<bf16>(0U), x5_f.size());
    const auto by_ip = d2h(a5_y_ip.at<bf16>(0U), x5_f.size());
    const auto br_ref = d2h(a5_res.at<bf16>(0U), x5_f.size());
    const auto br_ip = d2h(a5_x_ip.at<bf16>(0U), x5_f.size());
    const auto fy_ref = d2h(f5_y_ref.at<float>(0U), x5_f.size());
    const auto fy_null = d2h(f5_y_null.at<float>(0U), x5_f.size());
    const auto fy_ip = d2h(f5_y_ip.at<float>(0U), x5_f.size());
    const auto fr_ref = d2h(f5_res.at<float>(0U), x5_f.size());
    const auto fr_ip = d2h(f5_x_ip.at<float>(0U), x5_f.size());
    for (std::size_t i = 0U; i < x5_f.size(); ++i) {
        EXPECT_FLOAT_EQ(__bfloat162float(by_null[i]), __bfloat162float(by_ref[i]));
        EXPECT_FLOAT_EQ(__bfloat162float(by_ip[i]), __bfloat162float(by_ref[i]));
        EXPECT_FLOAT_EQ(__bfloat162float(br_ip[i]), __bfloat162float(br_ref[i]));
        EXPECT_FLOAT_EQ(fy_null[i], fy_ref[i]);
        EXPECT_FLOAT_EQ(fy_ip[i], fy_ref[i]);
        EXPECT_FLOAT_EQ(fr_ip[i], fr_ref[i]);
    }
}

template <typename... A>
__host__ void call_fn(void (*fn)(A...), std::type_identity_t<std::tuple<A...>> args) {
    std::apply(fn, std::move(args));
}

TEST(V7Test, FourClassLossZeroingAndRolloutScalarization) {
    std::mt19937_64 rng(0x1234ABCDULL);
    constexpr int G = 6, D = 5, N = 54;
    const std::vector<std::int32_t> turn_map{0, 1, -1, 2, 3, 4};
    const std::vector<u8> h_lc{3U, 8U, 1U, 37U, 5U};
    const std::vector<u32> h_off{0U, 3U, 11U, 12U, 49U};
    const auto logits = make_rand(rng, static_cast<std::size_t>(N), -2.0f, 2.0f);
    const auto vals4 = make_rand(rng, static_cast<std::size_t>(D) * 4U, -1.5f, 1.5f);
    std::vector<std::int8_t> desc(static_cast<std::size_t>(N) * hydra3::kActionWidth, 0);
    for (int k = 0; k < N; ++k) {
        desc[static_cast<std::size_t>(k) * hydra3::kActionWidth] = static_cast<std::int8_t>(k & 31);
    }

    GpuArena d_log(logits.size() * 4U), d_val(vals4.size() * 4U), d_desc(desc.size());
    GpuArena d_off(D * 4U), d_lc(D), d_map(G * 4U), d_ext(G * 4U), d_ch(D);
    GpuArena d_olp(D * 4U), d_oval(D * 4U), d_seed(8U), d_step(4U);
    GpuArena d_dv(vals4.size() * 4U), d_dl(logits.size() * 4U), d_tgt(D * 4U);
    GpuArena d_met(hydra3::slot_idx(hydra3::LossMetricSlot::Count) * 4U), d_act(4U);

    h2d(d_log.at<float>(0U), logits);
    h2d(d_val.at<float>(0U), vals4);
    h2d(d_desc.at<std::int8_t>(0U), desc);
    h2d(d_off.at<u32>(0U), h_off);
    h2d(d_lc.at<u8>(0U), h_lc);
    h2d(d_map.at<std::int32_t>(0U), turn_map);
    h2d(d_seed.at<std::uint64_t>(0U), std::vector<std::uint64_t>{987654321ULL});
    d_step.zero_async(nullptr);

    constexpr float kLam = 12.0f;
    hydra3::kernels::launch_ragged_sample_or_argmax_f32(
        d_log.at<float>(0U),
        d_val.at<float>(0U),
        d_desc.at<std::int8_t>(0U),
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_map.at<std::int32_t>(0U),
        d_ext.at<std::int32_t>(0U),
        d_ch.at<u8>(0U),
        d_olp.at<float>(0U),
        d_oval.at<float>(0U),
        d_seed.at<std::uint64_t>(0U),
        d_step.at<u32>(0U),
        false,
        G,
        nullptr,
        4,
        kLam
    );
    cuda_check(cudaDeviceSynchronize(), "rollout c4 sync");
    const auto got_oval = d2h(d_oval.at<float>(0U), D);
    for (int d = 0; d < D; ++d) {
        const auto du = static_cast<std::size_t>(d) * 4U;
        const float mx = std::max({vals4[du], vals4[du + 1U], vals4[du + 2U], vals4[du + 3U]});
        double e[4]{};
        for (std::size_t c = 0U; c < 4U; ++c) {
            e[c] = std::exp(static_cast<double>(vals4[du + c] - mx));
        }
        const double se = e[0] + e[1] + e[2] + e[3];
        const double ref_u =
            (6.0 * (e[0] / se) + 3.0 * (e[1] / se) - static_cast<double>(kLam) * (e[3] / se)) / 6.0;
        EXPECT_NEAR(got_oval[static_cast<std::size_t>(d)], static_cast<float>(ref_u), 1e-6f);
    }

    // Verify BC value_coef=0 zeroes d_value_f32 for critic_classes=4
    auto *pl0 = d_log.at<float>(0U), *pv0 = d_val.at<float>(0U), *polp = d_olp.at<float>(0U),
         *poval = d_oval.at<float>(0U), *pdv = d_dv.at<float>(0U), *pdl = d_dl.at<float>(0U),
         *ptgt = d_tgt.at<float>(0U), *pmet = d_met.at<float>(0U);
    auto *poff = d_off.at<u32>(0U), *pact = d_act.at<u32>(0U);
    auto *plc = d_lc.at<u8>(0U), *pch = d_ch.at<u8>(0U);
    h2d(pdv, vf(vals4.size(), 9.0f));
    h2d(ptgt, vf{1.5f, 0.5f, -0.5f, -1.5f, 1.5f});
    auto* fn_l = hydra3::kernels::launch_ppo_or_bc_loss_bwd;
    call_fn(fn_l, {pl0,   pv0,   poff,    plc,  pch,     ptgt,    polp,    poval,
                   pdl,   pdv,   pmet,    pact, D,       N,       true,    0.2f,
                   0.0f,  0.01f, nullptr, 4,    kLam,    nullptr, nullptr, nullptr,
                   false, false, nullptr, 0.0f, nullptr, nullptr, 0U});
    cuda_check(cudaDeviceSynchronize(), "bc zero dval sync");
    const vf got_dv = d2h(pdv, vals4.size());
    EXPECT_FLOAT_EQ(*std::max_element(got_dv.begin(), got_dv.end()), 0.0f);
    EXPECT_FLOAT_EQ(*std::min_element(got_dv.begin(), got_dv.end()), 0.0f);
}

TEST(V7Test, AnchorKlForwardAndSymmetricFiniteDiff) {
    constexpr int kB = 3, kN = 10;
    constexpr float kCf = 0.08f;
    const vu8 h_lc{1U, 4U, 5U}, h_ch{0U, 2U, 1U};
    const std::vector<u32> h_off{0U, 1U, 5U};
    const vf h_log{0.4f, -1.8f, 0.7f, 1.5f, -0.3f, 2.2f, -2.5f, 0.1f, -0.9f, 0.6f};
    const vf h_raw{0.0f, -0.3f, -2.5f, -24.0f, -1.1f, -3.2f, -0.2f, -1.7f, -4.5f, -0.9f};
    std::vector<__half> h_anc(kN);
    vf h_lpr(kN);
    for (std::size_t i = 0U; i < kN; ++i) {
        h_anc[i] = __float2half_rn(h_raw[i]);
        h_lpr[i] = std::max(__half2float(h_anc[i]), -20.0f);
    }
    const auto kMs = hydra3::slot_idx(hydra3::LossMetricSlot::Count);
    const auto kKs = hydra3::slot_idx(hydra3::ExactKlStatSlot::Count);
    GpuArena dl(kN * 4U), dof(kB * 4U), dlc(kB), dch(kB), dz(kB * 4U), ddl(kN * 4U), da(kN * 2U),
        dar(4U), dm(kMs * 4U), de(kKs * 4U);
    auto *pl = dl.at<float>(0U), *pz = dz.at<float>(0U), *pg = ddl.at<float>(0U),
         *pm = dm.at<float>(0U), *pe = de.at<float>(0U);
    auto *po = dof.at<u32>(0U), *pr = dar.at<u32>(0U);
    auto *pc = dlc.at<u8>(0U), *ph = dch.at<u8>(0U);
    auto* pa = da.at<__half>(0U);
    h2d(pl, h_log);
    h2d(po, h_off);
    h2d(pc, h_lc);
    h2d(ph, h_ch);
    dz.zero_async(nullptr);
    cuda_check(cudaMemcpy(da.raw(), h_anc.data(), da.bytes(), cudaMemcpyHostToDevice), "anc");
    auto ref = [&](const vd& z, u32 m) -> std::pair<double, double> {
        double ls = 0.0, ks = 0.0;
        for (std::size_t b = 1U; b < kB; ++b) {
            const std::size_t o = h_off[b], n = h_lc[b];
            const auto bo = static_cast<std::ptrdiff_t>(o), bn = static_cast<std::ptrdiff_t>(n);
            const double mx = *std::max_element(z.begin() + bo, z.begin() + bo + bn);
            double se = 0.0, qs = 0.0, rkl = 0.0, fkl = 0.0;
            for (std::size_t k = 0U; k < n; ++k) {
                se += std::exp(z[o + k] - mx);
                qs += std::exp(static_cast<double>(h_lpr[o + k]));
            }
            const double lse = mx + std::log(se), lqs = std::log(qs);
            for (std::size_t k = 0U; k < n; ++k) {
                const double lp = z[o + k] - lse, lpr = h_lpr[o + k];
                rkl += std::exp(lp) * (lp - lpr);
                fkl += (std::exp(lpr) / qs) * ((lpr - lqs) - lp);
            }
            const double rk = (m == 0U) ? rkl : ((m == 1U) ? fkl : 0.5 * (rkl + lqs + fkl));
            ls += rk;
            ks += (m != 0U) ? std::max(rk, 0.0) : rk;
        }
        return {static_cast<double>(kCf) * ls * 0.5, ks};
    };
    auto run = [&](u32 m) {
        auto* fn = hydra3::kernels::launch_ppo_or_bc_loss_bwd;
        call_fn(fn, {pl,      nullptr, po,    pc,    ph,   pz,   pz,   pz,      pg, nullptr, pm,
                     pr,      kB,      kN,    false, 0.2f, 0.0f, 0.0f, nullptr, 4,  12.0f,   pz,
                     nullptr, nullptr, false, false, pa,   kCf,  pe,   nullptr, m});
        cuda_check(cudaDeviceSynchronize(), "kl mode");
        return d2h(pg, kN);
    };
    const vd z0(h_log.begin(), h_log.end());
    std::array<vf, 3> gr{};
    for (u32 m : {0U, 1U, 2U}) {
        gr[m] = run(m);
        const auto [rl, rk] = ref(z0, m);
        EXPECT_NEAR(d2h(pm, kMs)[hydra3::slot_idx(hydra3::LossMetricSlot::TotalLoss)], rl, 1e-5);
        EXPECT_NEAR(d2h(pe, kKs)[hydra3::slot_idx(hydra3::ExactKlStatSlot::Sum)], rk, 1e-4);
        EXPECT_FLOAT_EQ(gr[m][0], 0.0f);
        for (std::size_t b = 1U; b < kB; ++b) {
            double gs = 0.0;
            for (std::size_t k = 0U; k < h_lc[b]; ++k) {
                const std::size_t j = h_off[b] + k;
                vd zp = z0, zm = z0;
                zp[j] += 1e-5;
                zm[j] -= 1e-5;
                EXPECT_NEAR(gr[m][j], (ref(zp, m).first - ref(zm, m).first) / 2e-5, 1e-5);
                gs += gr[m][j];
            }
            EXPECT_NEAR(gs, 0.0, 1e-5);
        }
    }
    for (std::size_t i = 1U; i < kN; ++i) {
        EXPECT_NEAR(gr[2][i], 0.5f * (gr[0][i] + gr[1][i]), 1e-5f);
    }
    h2d(pl, h_lpr);
    for (u32 m : {1U, 2U}) {
        const vf gm = run(m);
        EXPECT_LT(d2h(pe, kKs)[hydra3::slot_idx(hydra3::ExactKlStatSlot::Sum)], 1e-4f);
        EXPECT_LT(*std::max_element(gm.begin(), gm.end()), 1e-5f);
        EXPECT_GT(*std::min_element(gm.begin(), gm.end()), -1e-5f);
    }
}

}  // namespace
