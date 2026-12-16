#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "gtest_v71_phase6_common.cuh"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/mxfp8_sm120a.cuh"

namespace {

using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using namespace hydra3::v71::test_phase6;

constexpr double kInvSqrt2F64 = 0.70710678118654752440;

// Exact OCP FP8 E4M3FN host decoder (1 sign, 4 exp bias 7, 3 mantissa; no Inf; 0x7F/0xFF = NaN).
[[nodiscard]] float fp8_e4m3_to_f32(u8 raw) noexcept {
    const bool neg = ((raw & 0x80U) != 0U);
    const unsigned int exp = (static_cast<unsigned int>(raw) >> 3U) & 0x0FU;
    const unsigned int man = static_cast<unsigned int>(raw) & 0x07U;
    if (exp == 0x0FU && man == 0x07U) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    double val = 0.0;
    if (exp == 0U) {
        val = std::ldexp(static_cast<double>(man), -9);
    } else {
        val = std::ldexp(8.0 + static_cast<double>(man), static_cast<int>(exp) - 10);
    }
    return static_cast<float>(neg ? -val : val);
}

[[nodiscard]] double gelu_erff_f64(double x) noexcept {
    return x * (0.5 * (1.0 + std::erf(x * kInvSqrt2F64)));
}

void verify_mxfp8_quant_output(
    int rows,
    int cols,
    const Vd& ref_f64,
    const Vu8& out_e4m3,
    const Vu8& out_ue8m0,
    const std::vector<bool>& zero_block_mask,
    const char* label
) {
    ASSERT_EQ(cols % kV71Mxfp8BlockSize, 0) << label;
    const int num_blks = cols / kV71Mxfp8BlockSize;
    const std::size_t total = sz(rows) * sz(cols);
    const std::size_t total_blks = sz(rows) * sz(num_blks);
    ASSERT_EQ(ref_f64.size(), total) << label;
    ASSERT_EQ(out_e4m3.size(), total) << label;
    ASSERT_EQ(out_ue8m0.size(), total_blks) << label;
    ASSERT_EQ(zero_block_mask.size(), total_blks) << label;

    u8 min_sf = 255U;
    u8 max_sf = 0U;
    int zero_blocks_checked = 0;
    Vd deq(total, 0.0);

    for (int r = 0; r < rows; ++r) {
        for (int blk = 0; blk < num_blks; ++blk) {
            const std::size_t blk_idx = sz(r) * sz(num_blks) + sz(blk);
            const u8 sf = out_ue8m0[blk_idx];
            EXPECT_GE(sf, kV71Mxfp8Ue8m0Min) << label << " row=" << r << " blk=" << blk;
            EXPECT_LE(sf, kV71Mxfp8Ue8m0Max) << label << " row=" << r << " blk=" << blk;
            min_sf = std::min(min_sf, sf);
            max_sf = std::max(max_sf, sf);

            const double scale = std::ldexp(1.0, static_cast<int>(sf) - 127);
            const std::size_t elem_base = sz(r) * sz(cols) + sz(blk * kV71Mxfp8BlockSize);
            if (zero_block_mask[blk_idx]) {
                ++zero_blocks_checked;
                EXPECT_EQ(sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " row=" << r << " blk=" << blk;
                for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                    EXPECT_EQ(out_e4m3[elem_base + sz(k)], static_cast<u8>(0x00U))
                        << label << " row=" << r << " blk=" << blk << " k=" << k;
                }
            }
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                const u8 raw = out_e4m3[elem_base + sz(k)];
                EXPECT_NE(static_cast<u8>(raw & 0x7FU), static_cast<u8>(0x7FU))
                    << label << " NaN e4m3 at row=" << r << " blk=" << blk << " k=" << k;
                deq[elem_base + sz(k)] = static_cast<double>(fp8_e4m3_to_f32(raw)) * scale;
            }
        }
    }

    EXPECT_GT(zero_blocks_checked, 0) << label;
    EXPECT_GT(max_sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " outlier should force ue8m0 > 127";
    EXPECT_LT(min_sf, kV71Mxfp8Ue8m0ZeroBlock) << label << " tiny block should force ue8m0 < 127";

    double all_err_sq = 0.0;
    double all_ref_sq = 0.0;
    double all_deq_sq = 0.0;
    double all_dot = 0.0;

    for (int r = 0; r < rows; ++r) {
        double err_sq = 0.0;
        double ref_sq = 0.0;
        double deq_sq = 0.0;
        double dot = 0.0;
        const std::size_t row_base = sz(r) * sz(cols);
        for (int c = 0; c < cols; ++c) {
            const double rv = ref_f64[row_base + sz(c)];
            const double dv = deq[row_base + sz(c)];
            EXPECT_TRUE(std::isfinite(dv)) << label << " row=" << r << " col=" << c;
            const double diff = dv - rv;
            err_sq += diff * diff;
            ref_sq += rv * rv;
            deq_sq += dv * dv;
            dot += dv * rv;
        }
        all_err_sq += err_sq;
        all_ref_sq += ref_sq;
        all_deq_sq += deq_sq;
        all_dot += dot;

        if (ref_sq == 0.0) {
            EXPECT_DOUBLE_EQ(deq_sq, 0.0) << label << " all-zero row=" << r;
        } else {
            const double rel_l2 = std::sqrt(err_sq) / (std::sqrt(ref_sq) + 1.0e-30);
            const double cos_sim = dot / (std::sqrt(deq_sq) * std::sqrt(ref_sq) + 1.0e-30);
            EXPECT_LT(rel_l2, 0.05) << label << " row=" << r;
            EXPECT_GT(cos_sim, 0.998) << label << " row=" << r;
        }
    }

    const double total_rel_l2 = std::sqrt(all_err_sq) / (std::sqrt(all_ref_sq) + 1.0e-30);
    const double total_cos = all_dot / (std::sqrt(all_deq_sq) * std::sqrt(all_ref_sq) + 1.0e-30);
    EXPECT_LT(total_rel_l2, 0.05) << label << " overall";
    EXPECT_GT(total_cos, 0.998) << label << " overall";
}

}  // namespace

TEST(V71Phase6Rtx5070, Mxfp8QuantUe8m0StrictCeilRangeAndZeroBlocks) {
    Rng rng(6401ULL);

    // 1. launch_v71_quant_f32_to_ue8m0_1x32
    {
        constexpr int kRows = 4;
        constexpr int kCols = 256;
        constexpr int kBlks = kCols / kV71Mxfp8BlockSize;
        Vf src = make_rand(rng, sz(kRows * kCols), -2.0F, 2.0F);
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kCols + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                src[base + sz(k)] = vals[sz(k)];
            }
        };
        auto zero_block = [&](int r, int blk) {
            const std::size_t base = sz(r * kCols + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                src[base + sz(k)] = 0.0F;
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: normal + large outlier (~500) + tiny (1e-6) + all-zero blocks.
        fill_block(0, 1, -480.0F, 480.0F);
        src[sz(0 * kCols + 1 * kV71Mxfp8BlockSize + 0)] = 500.0F;
        src[sz(0 * kCols + 1 * kV71Mxfp8BlockSize + 1)] = -495.0F;
        fill_block(0, 2, -1.0e-6F, 1.0e-6F);
        zero_block(0, 3);
        zero_block(0, 6);

        // Row 1: entire non-zero signal at tiny 1e-6 scale + one all-zero block.
        for (int blk = 0; blk < kBlks; ++blk) {
            fill_block(1, blk, -2.0e-6F, 2.0e-6F);
        }
        zero_block(1, 4);

        // Row 2: completely all-zero row.
        for (int blk = 0; blk < kBlks; ++blk) {
            zero_block(2, blk);
        }

        // Row 3: large outlier + tiny + all-zero block.
        fill_block(3, 0, -250.0F, 250.0F);
        src[sz(3 * kCols + 5)] = 520.0F;
        fill_block(3, 5, -1.0e-6F, 1.0e-6F);
        zero_block(3, 7);

        Vd ref_f64(src.size());
        for (std::size_t i = 0U; i < src.size(); ++i) {
            ref_f64[i] = static_cast<double>(src[i]);
        }

        const Df d_src(src);
        // Pre-fill outputs with non-zero sentinel so zero blocks must be actively written.
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kCols), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));
        launch_v71_quant_f32_to_ue8m0_1x32({kRows, kCols}, {d_src, d_e4m3, d_ue8m0}, nullptr);
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kCols,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "quant_f32_to_ue8m0_1x32"
        );
    }

    // 2. launch_v71_rmsnorm_quant_ue8m0_1x32 (with emit_bf16 = true)
    {
        constexpr int kRows = 4;
        constexpr int kWidth = 512;
        constexpr int kBlks = kWidth / kV71Mxfp8BlockSize;
        constexpr float kEps = 1.0e-5F;

        Vf x = make_rand(rng, sz(kRows * kWidth), -2.0F, 2.0F);
        Vf gamma = make_rand(rng, sz(kWidth), 0.5F, 1.5F);
        // Amplify block 1 gamma so a 500.0F input outlier yields RMSNorm output > 448.0F (ue8m0 >
        // 127).
        for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
            gamma[sz(1 * kV71Mxfp8BlockSize + k)] = 32.0F;
        }
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x[base + sz(k)] = vals[sz(k)];
            }
        };
        auto zero_block = [&](int r, int blk) {
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x[base + sz(k)] = 0.0F;
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: large outlier block (~500) + tiny block (1e-6) + all-zero blocks.
        fill_block(0, 1, -20.0F, 20.0F);
        x[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 0)] = 500.0F;
        x[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 1)] = -480.0F;
        fill_block(0, 2, -1.0e-6F, 1.0e-6F);
        zero_block(0, 3);
        zero_block(0, 11);

        // Row 1: normal + tiny (1e-6) + all-zero block.
        fill_block(1, 2, -1.0e-6F, 1.0e-6F);
        zero_block(1, 7);

        // Row 2: completely all-zero row.
        for (int blk = 0; blk < kBlks; ++blk) {
            zero_block(2, blk);
        }

        // Row 3: all tiny (1e-6) + one all-zero block.
        for (int blk = 0; blk < kBlks; ++blk) {
            fill_block(3, blk, -1.0e-6F, 1.0e-6F);
        }
        zero_block(3, 5);

        Vd ref_f64(x.size(), 0.0);
        for (int r = 0; r < kRows; ++r) {
            const std::size_t rbase = sz(r * kWidth);
            double sq_sum = 0.0;
            for (int c = 0; c < kWidth; ++c) {
                const double xv = static_cast<double>(x[rbase + sz(c)]);
                sq_sum += xv * xv;
            }
            const double rstd =
                1.0 / std::sqrt(sq_sum / static_cast<double>(kWidth) + static_cast<double>(kEps));
            for (int c = 0; c < kWidth; ++c) {
                ref_f64[rbase + sz(c)] = static_cast<double>(x[rbase + sz(c)]) * rstd *
                    static_cast<double>(gamma[sz(c)]);
            }
        }

        const Df d_x(x);
        const Df d_gamma(gamma);
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kWidth), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));
        DevVec<__nv_bfloat16> d_bf16(sz(kRows * kWidth));

        launch_v71_rmsnorm_quant_ue8m0_1x32(
            {kRows, kWidth, kEps, /*emit_bf16=*/true},
            {d_x, d_gamma, d_e4m3, d_ue8m0, d_bf16},
            nullptr
        );
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kWidth,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "rmsnorm_quant_ue8m0_1x32"
        );

        const std::vector<__nv_bfloat16> bf16_h = d2h<__nv_bfloat16>(d_bf16, d_bf16.n);
        for (int r = 0; r < kRows; ++r) {
            double err_sq = 0.0;
            double ref_sq = 0.0;
            double got_sq = 0.0;
            double dot = 0.0;
            const std::size_t rbase = sz(r * kWidth);
            for (int c = 0; c < kWidth; ++c) {
                const double rv = ref_f64[rbase + sz(c)];
                const double bv = static_cast<double>(__bfloat162float(bf16_h[rbase + sz(c)]));
                EXPECT_TRUE(std::isfinite(bv)) << "rmsnorm bf16 row=" << r << " col=" << c;
                const int blk = c / kV71Mxfp8BlockSize;
                if (zero_blks[sz(r * kBlks + blk)]) {
                    EXPECT_DOUBLE_EQ(bv, 0.0) << "rmsnorm bf16 zero block";
                }
                const double diff = bv - rv;
                err_sq += diff * diff;
                ref_sq += rv * rv;
                got_sq += bv * bv;
                dot += bv * rv;
            }
            if (ref_sq > 0.0) {
                EXPECT_LT(std::sqrt(err_sq) / (std::sqrt(ref_sq) + 1.0e-30), 1.0e-2)
                    << "rmsnorm bf16 row=" << r;
                EXPECT_GT(dot / (std::sqrt(got_sq) * std::sqrt(ref_sq) + 1.0e-30), 0.9999)
                    << "rmsnorm bf16 row=" << r;
            }
        }
    }

    // 3. launch_v71_gelu_erff_quant_ue8m0_1x32 (with non-null FP32 bias)
    {
        constexpr int kRows = 4;
        constexpr int kWidth = 1408;
        constexpr int kBlks = kWidth / kV71Mxfp8BlockSize;

        Vf bias = make_rand(rng, sz(kWidth), -0.30F, 0.30F);
        // Round non-zero FP32 biases to BF16-representable values so x_bf16 = -bias cancels to
        // exact +0.0F (avoiding IEEE -0.0F) on zero-output blocks while keeping non-zero bias
        // active.
        for (float& bval : bias) {
            bval = __bfloat162float(__float2bfloat16(bval));
        }
        // Zero bias in block 2 (tiny 1e-6 test) and block 3 (exact 0 + 0 zero block).
        for (int blk : {2, 3}) {
            const std::size_t base = sz(blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                bias[base + sz(k)] = 0.0F;
            }
        }

        const Vf x_init = make_rand(rng, sz(kRows * kWidth), -2.0F, 2.0F);
        std::vector<__nv_bfloat16> x_bf16(x_init.size());
        for (std::size_t i = 0U; i < x_init.size(); ++i) {
            x_bf16[i] = __float2bfloat16(x_init[i]);
        }
        std::vector<bool> zero_blks(sz(kRows * kBlks), false);

        auto fill_bf16_block = [&](int r, int blk, float lo, float hi) {
            const Vf vals = make_rand(rng, sz(kV71Mxfp8BlockSize), lo, hi);
            const std::size_t base = sz(r * kWidth + blk * kV71Mxfp8BlockSize);
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                x_bf16[base + sz(k)] = __float2bfloat16(vals[sz(k)]);
            }
        };
        auto cancel_to_zero_block = [&](int r, int blk) {
            const std::size_t col_base = sz(blk * kV71Mxfp8BlockSize);
            const std::size_t row_base = sz(r * kWidth) + col_base;
            for (int k = 0; k < kV71Mxfp8BlockSize; ++k) {
                const float bval = bias[col_base + sz(k)];
                x_bf16[row_base + sz(k)] = __float2bfloat16((bval == 0.0F) ? 0.0F : -bval);
            }
            zero_blks[sz(r * kBlks + blk)] = true;
        };

        // Row 0: normal + large positive outliers (~500) + tiny (1e-6) + zero blocks (0+0 and
        // -b+b).
        fill_bf16_block(0, 1, 150.0F, 480.0F);
        x_bf16[sz(0 * kWidth + 1 * kV71Mxfp8BlockSize + 0)] = __float2bfloat16(500.0F);
        fill_bf16_block(0, 2, -1.0e-6F, 1.0e-6F);
        cancel_to_zero_block(0, 3);
        cancel_to_zero_block(0, 7);

        // Row 1: normal + zero blocks.
        cancel_to_zero_block(1, 3);
        cancel_to_zero_block(1, 15);

        // Row 2: completely all-zero GELU output row.
        for (int blk = 0; blk < kBlks; ++blk) {
            cancel_to_zero_block(2, blk);
        }

        // Row 3: entire non-zero signal is tiny ~1e-6F in block 2; all other blocks zeroed.
        for (int blk = 0; blk < kBlks; ++blk) {
            if (blk == 2) {
                fill_bf16_block(3, blk, -2.0e-6F, 2.0e-6F);
            } else {
                cancel_to_zero_block(3, blk);
            }
        }

        Vd ref_f64(x_bf16.size(), 0.0);
        for (int r = 0; r < kRows; ++r) {
            const std::size_t rbase = sz(r * kWidth);
            for (int c = 0; c < kWidth; ++c) {
                const double xv = static_cast<double>(__bfloat162float(x_bf16[rbase + sz(c)])) +
                    static_cast<double>(bias[sz(c)]);
                ref_f64[rbase + sz(c)] = gelu_erff_f64(xv);
            }
        }

        const DevVec<__nv_bfloat16> d_x(x_bf16);
        const Df d_bias(bias);
        DevVec<u8> d_e4m3(Vu8(sz(kRows * kWidth), static_cast<u8>(0xA5U)));
        DevVec<u8> d_ue8m0(Vu8(sz(kRows * kBlks), static_cast<u8>(0xFFU)));

        launch_v71_gelu_erff_quant_ue8m0_1x32(
            {kRows, kWidth},
            {d_x, d_bias, d_e4m3, d_ue8m0},
            nullptr
        );
        sync_gpu();

        verify_mxfp8_quant_output(
            kRows,
            kWidth,
            ref_f64,
            d2h<u8>(d_e4m3, d_e4m3.n),
            d2h<u8>(d_ue8m0, d_ue8m0.n),
            zero_blks,
            "gelu_erff_quant_ue8m0_1x32"
        );
    }
}

TEST(V71Phase6Rtx5070, Mxfp8Sm120aEncoderForwardParityAndFallback) {
    V71PolicyRunner runner;

    // 1. Unaligned fallback (v71_tiny_test with W=64, F=192): must match eager bit-for-bit.
    {
        const V71ModelConfig tiny = V71ModelConfig::v71_tiny_test(false);
        ASSERT_NE(tiny.width % 128, 0);

        Rng rng(6501ULL);
        const HostBatch hb = make_actor_batch(4, tiny.token_width, 4, rng);
        const GpuActorBatch gb(hb);

        V71PolicyParams params(tiny, PrecisionMode::Fp32);
        init_params_with_active_paths(params, 6502ULL);

        V71Mxfp8WeightPack pack(tiny);
        pack.sync_from_params(params, nullptr);
        V71Mxfp8EncoderWorkspace mx_ws(tiny, hb.batch);
        V71ForwardWorkspace ref_ws(tiny, hb.batch, hb.cand_cap, PrecisionMode::Fp32);
        V71ForwardWorkspace mx_base_ws(tiny, hb.batch, hb.cand_cap, PrecisionMode::Fp32);

        Df ref_log(sz(hb.cand_cap));
        Df ref_v4(sz(hb.batch * tiny.critic_classes));
        Df ref_vhl(sz(hb.batch * tiny.hl_gauss_bins));
        runner.forward(params, ref_ws, gb.in, {ref_log, ref_v4, ref_vhl, nullptr}, nullptr);

        Df mx_log(sz(hb.cand_cap));
        Df mx_v4(sz(hb.batch * tiny.critic_classes));
        Df mx_vhl(sz(hb.batch * tiny.hl_gauss_bins));
        v71_forward_mxfp8_sm120a(
            runner,
            params,
            pack,
            mx_base_ws,
            mx_ws,
            gb.in,
            {mx_log, mx_v4, mx_vhl, nullptr},
            nullptr
        );
        sync_gpu();

        EXPECT_EQ(max_abs_diff(d2h<float>(ref_log, ref_log.n), d2h<float>(mx_log, mx_log.n)), 0.0F);
        EXPECT_EQ(max_abs_diff(d2h<float>(ref_v4, ref_v4.n), d2h<float>(mx_v4, mx_v4.n)), 0.0F);
        EXPECT_EQ(max_abs_diff(d2h<float>(ref_vhl, ref_vhl.n), d2h<float>(mx_vhl, mx_vhl.n)), 0.0F);
    }

    // 2. Aligned sm_120a forward parity on both compact (W=128, D=2, H=2, F=256) and full 24M.
    const auto check_aligned =
        [&](const V71ModelConfig& cfg, int batch, u64 seed, double max_kl, const char* label) {
            ASSERT_EQ(cfg.width % 128, 0) << label;
            ASSERT_EQ(cfg.ff % 128, 0) << label;

            Rng rng(seed);
            const HostBatch hb = make_actor_batch(batch, cfg.token_width, 4, rng);
            const GpuActorBatch gb(hb);

            V71PolicyParams params(cfg, PrecisionMode::Fp32);
            init_params_with_active_paths(params, seed + 1ULL);

            V71Mxfp8WeightPack pack(cfg);
            EXPECT_GT(pack.bytes(), 0U) << label;
            for (int l = 0; l < cfg.depth; ++l) {
                const auto& blk = pack.block(l);
                EXPECT_NE(blk.qgkv_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.qgkv_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.attn_out_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.attn_out_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff0_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff0_sf, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff2_e4m3, nullptr) << label << " block=" << l;
                EXPECT_NE(blk.ff2_sf, nullptr) << label << " block=" << l;
            }
            pack.sync_from_params(params, nullptr);

            V71Mxfp8EncoderWorkspace mx_ws(cfg, hb.batch);
            EXPECT_GT(mx_ws.bytes(), 0U) << label;
            V71ForwardWorkspace ref_ws(cfg, hb.batch, hb.cand_cap, PrecisionMode::Fp32);
            V71ForwardWorkspace mx_base_ws(cfg, hb.batch, hb.cand_cap, PrecisionMode::Fp32);

            Df ref_log(sz(hb.cand_cap));
            Df ref_v4(sz(hb.batch * cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * cfg.hl_gauss_bins));
            runner.forward(params, ref_ws, gb.in, {ref_log, ref_v4, ref_vhl, nullptr}, nullptr);

            Df mx_log(sz(hb.cand_cap));
            Df mx_v4(sz(hb.batch * cfg.critic_classes));
            Df mx_vhl(sz(hb.batch * cfg.hl_gauss_bins));
            v71_forward_mxfp8_sm120a(
                runner,
                params,
                pack,
                mx_base_ws,
                mx_ws,
                gb.in,
                {mx_log, mx_v4, mx_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            const Vf ref_log_h = d2h<float>(ref_log, ref_log.n);
            const Vf mx_log_h = d2h<float>(mx_log, mx_log.n);
            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf mx_v4_h = d2h<float>(mx_v4, mx_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf mx_vhl_h = d2h<float>(mx_vhl, mx_vhl.n);

            // Verify all valid logits, value_4c, and value_hl are finite and non-degenerate.
            float logit_min = std::numeric_limits<float>::infinity();
            float logit_max = -std::numeric_limits<float>::infinity();
            float logit_abs_max = 0.0F;
            for (std::size_t b = 0U; b < hb.lc.size(); ++b) {
                const std::size_t off = hb.offsets[b];
                const std::size_t cnt = hb.lc[b];
                for (std::size_t k = 0U; k < cnt; ++k) {
                    const float v = mx_log_h[off + k];
                    EXPECT_TRUE(std::isfinite(v)) << label << " b=" << b << " k=" << k;
                    logit_min = std::min(logit_min, v);
                    logit_max = std::max(logit_max, v);
                    logit_abs_max = std::max(logit_abs_max, std::fabs(v));
                }
            }
            EXPECT_GT(logit_abs_max, 1.0e-5F) << label;
            EXPECT_GT(logit_max - logit_min, 1.0e-5F) << label;
            EXPECT_GT(max_abs_value(mx_v4_h), 1.0e-5F) << label;
            EXPECT_GT(max_abs_value(mx_vhl_h), 1.0e-5F) << label;

            if (v71_mxfp8_sm120a_supported()) {
                const auto [kl, tv] = policy_kl_and_tv(ref_log_h, mx_log_h, hb.offsets, hb.lc);
                EXPECT_GE(kl, -1.0e-12) << label;
                EXPECT_LT(kl, max_kl) << label << " tv=" << tv;
                EXPECT_LT(max_abs_diff(ref_v4_h, mx_v4_h), 0.15F) << label;
            } else {
                EXPECT_EQ(max_abs_diff(ref_log_h, mx_log_h), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(ref_v4_h, mx_v4_h), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(ref_vhl_h, mx_vhl_h), 0.0F) << label;
            }
            if (batch == 4) {
                const std::size_t nb1 = sz(hb.batch) * 34U * 4U;
                const std::size_t nb2a = sz(hb.batch) * 3U;
                const std::size_t nb2b = sz(hb.batch) * 3U * 34U;
                Df rb1(nb1), rb2a(nb2a), rb2b(nb2b), mb1(nb1), mb2a(nb2a), mb2b(nb2b);
                runner.forward(
                    params,
                    ref_ws,
                    gb.in,
                    {ref_log, nullptr, nullptr, nullptr, rb1, rb2a, rb2b},
                    nullptr
                );
                v71_forward_mxfp8_sm120a(
                    runner,
                    params,
                    pack,
                    mx_base_ws,
                    mx_ws,
                    gb.in,
                    {mx_log, nullptr, nullptr, nullptr, mb1, mb2a, mb2b},
                    nullptr
                );
                sync_gpu();
                const Vf rb1_h = d2h<float>(rb1, nb1);
                const Vf rb2a_h = d2h<float>(rb2a, nb2a);
                const Vf rb2b_h = d2h<float>(rb2b, nb2b);
                EXPECT_GT(max_abs_value(rb1_h), 1.0e-5F) << label;
                EXPECT_EQ(max_abs_diff(rb1_h, d2h<float>(mb1, nb1)), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(rb2a_h, d2h<float>(mb2a, nb2a)), 0.0F) << label;
                EXPECT_EQ(max_abs_diff(rb2b_h, d2h<float>(mb2b, nb2b)), 0.0F) << label;
            }
        };

    V71ModelConfig aligned_small{};
    aligned_small.width = 128;
    aligned_small.depth = 2;
    aligned_small.heads = 2;
    aligned_small.ff = 256;
    aligned_small.belief_rank = 64;
    check_aligned(aligned_small, /*batch=*/4, 6601ULL, 2.0e-3, "aligned_w128_d2_f256");

    const V71ModelConfig full_cfg = V71ModelConfig::v71_default_24m();
    check_aligned(full_cfg, /*batch=*/2, 6701ULL, 5.0e-3, "v71_default_24m_w512_d8_f1408");
}
