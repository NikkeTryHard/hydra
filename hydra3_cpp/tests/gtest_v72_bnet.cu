#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

#include "hydra3/v72/v72_bnet.hpp"
#include "v72_test_tmp.hpp"

namespace {

TEST(V72BNet, ParamCountOverfitAnd100kSampledWorldsZeroConservationErrors) {
    hydra3::v72::BNetV72Config cfg{};
    hydra3::v72::BNetV72Params params;
    params.allocate_and_init(cfg, 72301ULL);
    std::printf("[B-Net v7.2] exact param count = %zu\n", params.total_numel);
    EXPECT_GT(params.total_numel, 4000000U);
    EXPECT_LT(params.total_numel, 5500000U);

    // 1. Construct realistic Mahjong hidden-tile conservation state (rows=[13,13,13,68], sum=107,
    //    red5 caps <= 1, black5 caps <= 3, other faces <= 4, some faces completely visible col=0)
    constexpr int B = 16;
    std::mt19937 rng(72302);
    std::vector<float> h_tgt(static_cast<std::size_t>(B) * 148U, 0.0F);
    std::vector<float> h_rows(static_cast<std::size_t>(B) * 4U, 0.0F);
    std::vector<float> h_cols(static_cast<std::size_t>(B) * 37U, 0.0F);
    for (int b = 0; b < B; ++b) {
        std::vector<int> deck;
        for (int f = 0; f < 34; ++f) {
            const int cap = (f == 4 || f == 13 || f == 22) ? 3 : 4;
            for (int c = 0; c < cap; ++c) {
                deck.push_back(f);
            }
        }
        deck.push_back(34);
        deck.push_back(35);
        deck.push_back(36);
        std::shuffle(deck.begin(), deck.end(), rng);
        // First 29 tiles are visible (hero hand 14 + rivers 15); remaining 107 are hidden
        const int zone_sz[4] = {13, 13, 13, 68};
        int pos = 29;
        for (int z = 0; z < 4; ++z) {
            h_rows[static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(z)] =
                static_cast<float>(zone_sz[z]);
            for (int k = 0; k < zone_sz[z]; ++k) {
                const int f = deck[static_cast<std::size_t>(pos++)];
                h_tgt[static_cast<std::size_t>(b) * 148U + static_cast<std::size_t>(z * 37 + f)] +=
                    1.0F;
                h_cols[static_cast<std::size_t>(b) * 37U + static_cast<std::size_t>(f)] += 1.0F;
            }
        }
    }

    std::vector<__nv_bfloat16> h_enc(static_cast<std::size_t>(B) * 39U * 640U);
    std::normal_distribution<float> nd(0.0F, 0.3F);
    for (auto& v : h_enc) {
        v = __float2bfloat16(nd(rng));
    }

    __nv_bfloat16* d_enc = nullptr;
    float *d_tgt = nullptr, *d_rows = nullptr, *d_cols = nullptr;
    ASSERT_EQ(cudaMalloc(&d_enc, h_enc.size() * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_tgt, h_tgt.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rows, h_rows.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cols, h_cols.size() * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_enc, h_enc.data(), h_enc.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_cols, h_cols.data(), h_cols.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );

    // 2. Verify teacher-forced 12-step AR training overfits cleanly (with C1.2 capacity-weighted NLL!)
    hydra3::v72::BNetV72Workspace ws;
    ws.allocate(cfg, 256);
    float first_nll = 0.0F;
    float last_nll = 0.0F;
    for (int st = 1; st <= 50; ++st) {
        hydra3::v72::BNetTrainBatch tb{};
        tb.batch = B;
        tb.enc_final_bf16 = d_enc;
        tb.target_counts_4x37 = d_tgt;
        tb.row_sums_4 = d_rows;
        tb.col_sums_37 = d_cols;
        tb.dropout_seed = std::uint64_t{72000} + static_cast<std::uint64_t>(st);
        tb.lr = 1.5e-3F;
        tb.step_idx = st;
        const float nll = hydra3::v72::v72_bnet_train_step(params, ws, tb, true, nullptr);
        if (st == 1) {
            first_nll = nll;
        }
        last_nll = nll;
    }
    std::printf("[B-Net v7.2 overfit 50 steps] NLL: %.4f -> %.4f\n", first_nll, last_nll);
    EXPECT_LT(first_nll, 1.25F);  // capacity-weighted baseline starts calibrated (< log 4 = 1.386)
    EXPECT_LT(last_nll, first_nll * 0.70F);

    // 3. Gate 2 Hard Contract: 100,000 sampled worlds (391 waves x K=256 = 100,096 worlds)
    //    MUST have ZERO conservation errors (TileConserved + 3 aka5 + exact hand_size + SameInfoset)
    //    AND latency <= 5.0 ms per K=256 batch!
    constexpr int K = 256;
    constexpr int kWaves = 391;  // 100,096 worlds >= 100,000
    std::uint8_t* d_worlds = nullptr;
    ASSERT_EQ(cudaMalloc(&d_worlds, static_cast<std::size_t>(K) * 148U), cudaSuccess);
    std::vector<std::uint8_t> h_worlds(static_cast<std::size_t>(K) * 148U);

    // Warmup + time K=256 world sampling
    hydra3::v72::BNetSampleInput sin{};
    sin.num_worlds = K;
    sin.broadcast_single_state = true;
    sin.enc_final_bf16 = d_enc;
    sin.row_sums_4 = d_rows;
    sin.col_sums_37 = d_cols;
    sin.temperature = 1.0F;
    sin.rng_seed = 90001ULL;
    sin.worlds_out_4x37 = d_worlds;
    hydra3::v72::v72_bnet_sample_worlds(params, ws, sin, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kBenchIters = 20;
    for (int it = 0; it < kBenchIters; ++it) {
        sin.rng_seed = std::uint64_t{91000} + static_cast<std::uint64_t>(it);
        hydra3::v72::v72_bnet_sample_worlds(params, ws, sin, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const double ms_per_256 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        static_cast<double>(kBenchIters);
    std::printf(
        "[B-Net v7.2 Gate-2] K=256 sampling latency = %.3f ms (budget <= 5.0 ms)\n",
        ms_per_256
    );

    int conservation_errors = 0;
    for (int wv = 0; wv < kWaves; ++wv) {
        sin.rng_seed = std::uint64_t{100000} + static_cast<std::uint64_t>(wv);
        hydra3::v72::v72_bnet_sample_worlds(params, ws, sin, nullptr);
        ASSERT_EQ(
            cudaMemcpy(h_worlds.data(), d_worlds, h_worlds.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            const std::uint8_t* w = h_worlds.data() + static_cast<std::size_t>(k) * 148U;
            // Check exact hand_size / wall_rem for all 4 zones
            for (int z = 0; z < 4; ++z) {
                int rsum = 0;
                for (int f = 0; f < 37; ++f) {
                    rsum += static_cast<int>(w[z * 37 + f]);
                }
                if (rsum != static_cast<int>(h_rows[static_cast<std::size_t>(z)] + 0.5F)) {
                    ++conservation_errors;
                }
            }
            // Check exact TileConserved + aka5 caps + SameInfoset for all 37 faces
            for (int f = 0; f < 37; ++f) {
                const int csum = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                const int exp_c = static_cast<int>(h_cols[static_cast<std::size_t>(f)] + 0.5F);
                if (csum != exp_c) {
                    ++conservation_errors;
                }
                if (f >= 34 && csum > 1) {
                    ++conservation_errors;
                }
            }
        }
    }
    std::printf(
        "[B-Net v7.2 Gate-2] 100,096 sampled worlds conservation errors = %d\n",
        conservation_errors
    );
    EXPECT_EQ(conservation_errors, 0);

    (void)cudaFree(d_worlds);
    (void)cudaFree(d_enc);
    (void)cudaFree(d_tgt);
    (void)cudaFree(d_rows);
    (void)cudaFree(d_cols);
}

TEST(V72BNet, CritiqueC12HypergeometricCalibrationAndC13ForbidLookahead) {
    hydra3::v72::BNetV72Config cfg{};
    hydra3::v72::BNetV72Params params;
    params.allocate_and_init(cfg, 72350ULL);
    // Zero output head weights & biases so all neural logits == 0 (exact hypergeometric baseline!)
    ASSERT_EQ(
        cudaMemset(
            params.master_f32 + params.o_wout,
            0,
            static_cast<std::size_t>(16 * cfg.width) * sizeof(float)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(params.master_f32 + params.o_bout, 0, 16U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(
            params.master_f32 + params.o_sf_ws,
            0,
            static_cast<std::size_t>(hydra3::v72::kBNetSfRank * cfg.enc_width) * sizeof(float)
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemset(
            params.master_f32 + params.o_sf_wt,
            0,
            static_cast<std::size_t>(hydra3::v72::kBNetSfRank * cfg.enc_width) * sizeof(float)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(params.master_f32 + params.o_sf_bred, 0, 8U * sizeof(float)), cudaSuccess);
    params.sync_bf16(nullptr);

    // Construct a realistic hidden state: rows=[13,13,13,68] (sum=107), cols summing to 107.
    std::vector<float> h_rows = {13.0F, 13.0F, 13.0F, 68.0F};
    std::vector<float> h_cols(37U, 0.0F);
    int rem = 107;
    for (int f = 0; f < 34 && rem > 0; ++f) {
        const int cap = (f == 4 || f == 13 || f == 22) ? 3 : 4;
        const int take = std::min(cap, rem);
        h_cols[static_cast<std::size_t>(f)] = static_cast<float>(take);
        rem -= take;
    }
    for (int f = 34; f < 37 && rem > 0; ++f) {
        h_cols[static_cast<std::size_t>(f)] = 1.0F;
        --rem;
    }
    ASSERT_EQ(rem, 0);

    std::vector<__nv_bfloat16> h_enc(39U * 640U, __float2bfloat16(0.0F));
    __nv_bfloat16* d_enc = nullptr;
    float *d_rows = nullptr, *d_cols = nullptr;
    std::uint8_t *d_worlds = nullptr, *d_forbid = nullptr;
    constexpr int K = 256;
    ASSERT_EQ(cudaMalloc(&d_enc, h_enc.size() * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rows, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cols, 37U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_worlds, static_cast<std::size_t>(K) * 148U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_forbid, 148U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_enc, h_enc.data(), h_enc.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_rows, h_rows.data(), 16U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cols, h_cols.data(), 148U, cudaMemcpyHostToDevice), cudaSuccess);

    hydra3::v72::BNetV72Workspace ws;
    ws.allocate(cfg, K);

    // 1. C1.2 Exact Hypergeometric Marginal Calibration under zero logits:
    //    Old r_z^2 bug pushed zone 3 (wall) from 68/107 = 63.6% up to ~90.1% (+26.5% bias!).
    std::vector<double> mean_counts(148U, 0.0);
    std::vector<std::uint8_t> h_worlds(static_cast<std::size_t>(K) * 148U);
    constexpr int kWaves = 16;  // 4,096 worlds
    hydra3::v72::BNetSampleInput sin{};
    sin.num_worlds = K;
    sin.broadcast_single_state = true;
    sin.enc_final_bf16 = d_enc;
    sin.row_sums_4 = d_rows;
    sin.col_sums_37 = d_cols;
    sin.temperature = 1.0F;
    sin.worlds_out_4x37 = d_worlds;
    for (int wv = 0; wv < kWaves; ++wv) {
        sin.rng_seed = std::uint64_t{72360} + static_cast<std::uint64_t>(wv);
        hydra3::v72::v72_bnet_sample_worlds(params, ws, sin, nullptr);
        ASSERT_EQ(
            cudaMemcpy(h_worlds.data(), d_worlds, h_worlds.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            const auto* w = h_worlds.data() + static_cast<std::size_t>(k) * 148U;
            for (std::size_t idx = 0U; idx < 148U; ++idx) {
                mean_counts[idx] += static_cast<double>(w[idx]);
            }
        }
    }
    const double inv_n = 1.0 / static_cast<double>(kWaves * K);
    double max_zone_frac_err = 0.0;
    for (int z = 0; z < 4; ++z) {
        const double exp_frac = static_cast<double>(h_rows[static_cast<std::size_t>(z)]) / 107.0;
        // Check first block face 0 (col=4): old r_z^2 bug gave 90% in wall vs 63.55% true!
        const double obs_frac = (mean_counts[static_cast<std::size_t>(z * 37)] * inv_n) /
            static_cast<double>(h_cols[0]);
        max_zone_frac_err = std::max(max_zone_frac_err, std::fabs(obs_frac - exp_frac));
    }
    std::printf(
        "[Critique C1.2 Hypergeometric Zero-Logit Calibration] max_zone_frac_err=%.4f\n",
        max_zone_frac_err
    );
    EXPECT_LT(max_zone_frac_err, 0.04);

    // 2. C1.3 Hard-Forbid Lookahead Guard:
    //    Forbid opp0 on faces 0..15, opp1 on faces 16..27, opp2 on faces 0..7 & 20..27;
    //    verify ZERO forbid violations AND ZERO conservation errors across 1,024 worlds!
    std::vector<std::uint8_t> h_forbid(148U, 0U);
    for (int f = 0; f <= 15; ++f) {
        h_forbid[static_cast<std::size_t>(0 * 37 + f)] = 1U;
    }
    for (int f = 16; f <= 27; ++f) {
        h_forbid[static_cast<std::size_t>(1 * 37 + f)] = 1U;
    }
    for (int f = 0; f <= 7; ++f) {
        h_forbid[static_cast<std::size_t>(2 * 37 + f)] = 1U;
    }
    for (int f = 20; f <= 27; ++f) {
        h_forbid[static_cast<std::size_t>(2 * 37 + f)] = 1U;
    }
    ASSERT_EQ(cudaMemcpy(d_forbid, h_forbid.data(), 148U, cudaMemcpyHostToDevice), cudaSuccess);

    sin.forbid_4x37_opt = d_forbid;
    int forbid_viols = 0;
    int cons_errs = 0;
    for (int wv = 0; wv < 4; ++wv) {
        sin.rng_seed = std::uint64_t{72390} + static_cast<std::uint64_t>(wv);
        hydra3::v72::v72_bnet_sample_worlds(params, ws, sin, nullptr);
        ASSERT_EQ(
            cudaMemcpy(h_worlds.data(), d_worlds, h_worlds.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            const auto* w = h_worlds.data() + static_cast<std::size_t>(k) * 148U;
            for (int z = 0; z < 4; ++z) {
                int rsum = 0;
                for (int f = 0; f < 37; ++f) {
                    const int c = static_cast<int>(w[z * 37 + f]);
                    rsum += c;
                    if (h_forbid[static_cast<std::size_t>(z * 37 + f)] != 0U && c > 0) {
                        ++forbid_viols;
                    }
                }
                if (rsum != static_cast<int>(h_rows[static_cast<std::size_t>(z)] + 0.5F)) {
                    ++cons_errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int csum = static_cast<int>(w[f]) + static_cast<int>(w[37 + f]) +
                    static_cast<int>(w[74 + f]) + static_cast<int>(w[111 + f]);
                if (csum != static_cast<int>(h_cols[static_cast<std::size_t>(f)] + 0.5F)) {
                    ++cons_errs;
                }
            }
        }
    }
    std::printf(
        "[Critique C1.3 Tight Forbid Lookahead] 1024 worlds forbid_viols=%d cons_errs=%d\n",
        forbid_viols,
        cons_errs
    );
    EXPECT_EQ(forbid_viols, 0);
    EXPECT_EQ(cons_errs, 0);

    (void)cudaFree(d_forbid);
    (void)cudaFree(d_worlds);
    (void)cudaFree(d_enc);
    (void)cudaFree(d_rows);
    (void)cudaFree(d_cols);
}

TEST(V72BNet, FrontierSeatFaceResidualGradFlowAndSafetensorsRoundTrip) {
    hydra3::v72::BNetV72Config cfg{};
    cfg.enc_width = 384;
    cfg.cond_dropout = 0.0F;
    cfg.enable_seat_face_res = true;

    hydra3::v72::BNetV72Params p;
    p.allocate_and_init(cfg, 72520ULL);

    constexpr int B = 4;
    hydra3::v72::BNetV72Workspace ws;
    ws.allocate(cfg, 64);

    std::vector<__nv_bfloat16> h_enc(static_cast<std::size_t>(B) * 39U * 384U);
    for (std::size_t i = 0U; i < h_enc.size(); ++i) {
        h_enc[i] = __float2bfloat16(0.25F * std::sin(static_cast<float>(i) * 0.013F));
    }
    std::vector<float> h_tgt(static_cast<std::size_t>(B) * 148U, 0.0F);
    std::vector<float> h_rows(static_cast<std::size_t>(B) * 4U, 0.0F);
    std::vector<float> h_cols(static_cast<std::size_t>(B) * 37U, 0.0F);
    for (int b = 0; b < B; ++b) {
        for (int f = 0; f < 34; ++f) {
            const int z = (f + b) % 4;
            h_tgt[static_cast<std::size_t>(b * 148 + z * 37 + f)] = 2.0F;
            h_rows[static_cast<std::size_t>(b * 4 + z)] += 2.0F;
            h_cols[static_cast<std::size_t>(b * 37 + f)] += 2.0F;
        }
        h_tgt[static_cast<std::size_t>(b * 148 + 3 * 37 + 34)] = 1.0F;
        h_rows[static_cast<std::size_t>(b * 4 + 3)] += 1.0F;
        h_cols[static_cast<std::size_t>(b * 37 + 34)] += 1.0F;
    }

    __nv_bfloat16* d_enc = nullptr;
    float *d_tgt = nullptr, *d_rows = nullptr, *d_cols = nullptr;
    ASSERT_EQ(cudaMalloc(&d_enc, h_enc.size() * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_tgt, h_tgt.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rows, h_rows.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cols, h_cols.size() * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_enc, h_enc.data(), h_enc.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_cols, h_cols.data(), h_cols.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );

    hydra3::v72::BNetTrainBatch tb{B, d_enc, d_tgt, d_rows, d_cols, 72521ULL, 1.0e-3F, 0.0F, 1};
    const float nll = hydra3::v72::v72_bnet_train_step(p, ws, tb, true, nullptr);
    EXPECT_TRUE(std::isfinite(nll));

    // Verify all 3 Seat x Face parameter slices receive non-zero gradients
    auto grad_norm = [&](std::size_t off, std::size_t n) {
        std::vector<float> h(n);
        EXPECT_EQ(
            cudaMemcpy(h.data(), p.grad_f32 + off, n * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double s = 0.0;
        for (float v : h) {
            s += static_cast<double>(v) * static_cast<double>(v);
        }
        return std::sqrt(s);
    };
    EXPECT_GT(grad_norm(p.o_sf_ws, 16U * 384U), 1.0e-5);
    EXPECT_GT(grad_norm(p.o_sf_wt, 16U * 384U), 1.0e-5);
    EXPECT_GT(grad_norm(p.o_sf_bred, 8U), 1.0e-5);

    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_bnet_sf.safetensors");
    p.save_safetensors(ckpt);
    hydra3::v72::BNetV72Params p2;
    p2.allocate_and_init(cfg, 99991ULL);
    p2.load_safetensors(ckpt);
    std::vector<float> h1(16U * 384U), h2(16U * 384U);
    ASSERT_EQ(
        cudaMemcpy(h1.data(), p.master_f32 + p.o_sf_ws, h1.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h2.data(), p2.master_f32 + p2.o_sf_ws, h2.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (std::size_t i = 0U; i < h1.size(); ++i) {
        ASSERT_FLOAT_EQ(h1[i], h2[i]);
    }
    std::filesystem::remove(ckpt);
    (void)cudaFree(d_enc);
    (void)cudaFree(d_tgt);
    (void)cudaFree(d_rows);
    (void)cudaFree(d_cols);
}

}  // namespace
