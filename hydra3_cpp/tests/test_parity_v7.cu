#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "test_parity_common.hpp"

namespace hydra3::test_parity {

namespace {

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "parity_v7 h2d"
        );
    }
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(
            cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost),
            "parity_v7 d2h"
        );
    }
    return out;
}

float max_row_prob_tv(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int rows,
    int cols
) {
    float max_tv = 0.0f;
    for (int r = 0; r < rows; ++r) {
        const auto ro = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
        float mxa = -INFINITY;
        float mxb = -INFINITY;
        for (int c = 0; c < cols; ++c) {
            mxa = std::max(mxa, a[ro + static_cast<std::size_t>(c)]);
            mxb = std::max(mxb, b[ro + static_cast<std::size_t>(c)]);
        }
        float sa = 0.0f;
        float sb = 0.0f;
        for (int c = 0; c < cols; ++c) {
            sa += std::exp(a[ro + static_cast<std::size_t>(c)] - mxa);
            sb += std::exp(b[ro + static_cast<std::size_t>(c)] - mxb);
        }
        float tv = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float pa = std::exp(a[ro + static_cast<std::size_t>(c)] - mxa) / sa;
            const float pb = std::exp(b[ro + static_cast<std::size_t>(c)] - mxb) / sb;
            tv += std::fabs(pa - pb);
        }
        max_tv = std::max(max_tv, 0.5f * tv);
    }
    return max_tv;
}

void run_wide_v7_case(
    const char* label,
    int width,
    int depth,
    int heads,
    int ff,
    bool gated_attn,
    bool attn_res,
    int critic_classes,
    std::mt19937_64& rng
) {
    std::printf(
        "=== V7 parity case %s W=%d D=%d H=%d F=%d gated=%d attn_res=%d C=%d ===\n",
        label,
        width,
        depth,
        heads,
        ff,
        gated_attn ? 1 : 0,
        attn_res ? 1 : 0,
        critic_classes
    );
    ModelConfig cfg{};
    cfg.width = width;
    cfg.depth = depth;
    cfg.heads = heads;
    cfg.ff = ff;
    cfg.scorer = ScorerKind::Edit;
    cfg.critic_classes = critic_classes;
    cfg.gated_attn = gated_attn;
    cfg.attn_res = attn_res;

    constexpr int B = 32;  // divisible by 16 so FP8 encoder & scorer run
    constexpr int kCands = 8;
    const int N = B * kCands;
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<float> tok_f(static_cast<std::size_t>(B) * kTokenCount * kTokenWidth);
    for (float& x : tok_f) {
        x = dist(rng);
    }
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < kTileFaces; ++t) {
            const auto base =
                (static_cast<std::size_t>(b) * kTokenCount + static_cast<std::size_t>(t)) *
                kTokenWidth;
            tok_f[base + 0U] = static_cast<float>((b + t) % 5);
            tok_f[base + 1U] = static_cast<float>((b + t) & 1);
        }
    }
    std::vector<__nv_bfloat16> tok_bf(tok_f.size());
    for (std::size_t i = 0; i < tok_f.size(); ++i) {
        tok_bf[i] = __float2bfloat16(tok_f[i]);
    }

    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(N) * kActionWidth, -1);
    std::vector<std::uint32_t> h_off(B);
    std::vector<std::uint8_t> h_lc(B, kCands);
    std::vector<std::uint8_t> h_ch(B);
    std::vector<float> h_tgt(B);
    std::vector<float> h_olp(B);
    std::vector<float> h_ov(B);
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(b * kCands);
        h_ch[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(b % kCands);
        h_tgt[static_cast<std::size_t>(b)] = 2.5f - static_cast<float>((b & 3) + 1);
        h_olp[static_cast<std::size_t>(b)] = -1.2f - 0.1f * static_cast<float>(b & 3);
        h_ov[static_cast<std::size_t>(b)] = 0.25f - 0.15f * static_cast<float>(b & 3);
    }
    for (int r = 0; r < N; ++r) {
        const auto base = static_cast<std::size_t>(r) * kActionWidth;
        h_desc[base + 1U] = static_cast<std::int8_t>(r % kActionKindCount);
        h_desc[base + 2U] = static_cast<std::int8_t>((r % 5 == 4) ? -1 : (r & 3));
        h_desc[base + 3U] = static_cast<std::int8_t>((r * 7) % kTileFaces);
        h_desc[base + 4U] = static_cast<std::int8_t>(r & 1);
        h_desc[base + 5U] = static_cast<std::int8_t>((r >> 1) & 1);
        h_desc[base + 6U] = static_cast<std::int8_t>((r % 3) == 0 ? 1 : 0);
        h_desc[base + 7U] = static_cast<std::int8_t>((r * 5 + 1) % kTileFaces);
        h_desc[base + 8U] = static_cast<std::int8_t>((r * 3 + 2) % kTileFaces);
        h_desc[base + 11U] = static_cast<std::int8_t>(r & 1);
        h_desc[base + 15U] = static_cast<std::int8_t>((r >> 2) & 1);
    }

    ArenaPlanner pl;
    const auto otf = pl.reserve<float>(tok_f.size());
    const auto otb = pl.reserve<__nv_bfloat16>(tok_bf.size());
    const auto odesc = pl.reserve<std::int8_t>(h_desc.size());
    const auto ooff = pl.reserve<std::uint32_t>(B);
    const auto olc = pl.reserve<std::uint8_t>(B);
    const auto och = pl.reserve<std::uint8_t>(B);
    const auto otgt = pl.reserve<float>(B);
    const auto oolp = pl.reserve<float>(B);
    const auto oov = pl.reserve<float>(B);
    const auto olog = pl.reserve<float>(N);
    const auto oval = pl.reserve<float>(static_cast<std::size_t>(B) * 4U);
    GpuArena io(pl.total_bytes(256U));

    h2d(io.at<float>(otf), tok_f);
    h2d(io.at<__nv_bfloat16>(otb), tok_bf);
    h2d(io.at<std::int8_t>(odesc), h_desc);
    h2d(io.at<std::uint32_t>(ooff), h_off);
    h2d(io.at<std::uint8_t>(olc), h_lc);
    h2d(io.at<std::uint8_t>(och), h_ch);
    h2d(io.at<float>(otgt), h_tgt);
    h2d(io.at<float>(oolp), h_olp);
    h2d(io.at<float>(oov), h_ov);

    PolicyParams params(cfg);
    init_policy_seeded(params, static_cast<std::uint64_t>(width + 17));
    const auto& ids = params.ids();
    if (attn_res) {
        std::uniform_real_distribution<float> q_dist(
            -0.5f / std::sqrt(static_cast<float>(width)),
            0.5f / std::sqrt(static_cast<float>(width))
        );
        std::vector<float> q_init(
            (static_cast<std::size_t>(depth) + 1U) * static_cast<std::size_t>(width)
        );
        for (float& x : q_init) {
            x = q_dist(rng);
        }
        h2d(params.fp32(ids.attn_res_q), q_init);
    }
    params.sync_bf16_and_derived();
    params.sync_fp32_derived();

    // 1. Inference parity: FP32 vs BF16 vs FP8
    PolicyForwardWorkspace fws(cfg, B, N, true);
    PolicyRunner runner_bf16(32U * 1024U * 1024U, true, false);
    PolicyRunner runner_fp8(32U * 1024U * 1024U, true, true);
    runner_bf16.prepare_bf16(cfg, B, N, nullptr);
    runner_fp8.prepare_bf16(cfg, B, N, nullptr);

    const std::size_t val_n =
        static_cast<std::size_t>(B) * static_cast<std::size_t>(critic_classes);
    runner_bf16.forward_ragged_fp32(
        params,
        fws,
        io.at<float>(otf),
        io.at<std::int8_t>(odesc),
        io.at<std::uint32_t>(ooff),
        io.at<std::uint8_t>(olc),
        B,
        N,
        io.at<float>(olog),
        io.at<float>(oval),
        nullptr
    );
    const auto log_fp32 = d2h(io.at<float>(olog), static_cast<std::size_t>(N));
    const auto val_fp32 = d2h(io.at<float>(oval), val_n);

    runner_bf16.forward_ragged_bf16(
        params,
        fws,
        io.at<__nv_bfloat16>(otb),
        io.at<std::int8_t>(odesc),
        io.at<std::uint32_t>(ooff),
        io.at<std::uint8_t>(olc),
        B,
        N,
        io.at<float>(olog),
        io.at<float>(oval),
        nullptr
    );
    const auto log_bf16 = d2h(io.at<float>(olog), static_cast<std::size_t>(N));
    const auto val_bf16 = d2h(io.at<float>(oval), val_n);

    for (int warm = 0; warm < 2; ++warm) {
        runner_fp8.forward_ragged_bf16(
            params,
            fws,
            io.at<__nv_bfloat16>(otb),
            io.at<std::int8_t>(odesc),
            io.at<std::uint32_t>(ooff),
            io.at<std::uint8_t>(olc),
            B,
            N,
            io.at<float>(olog),
            io.at<float>(oval),
            nullptr
        );
    }
    const auto log_fp8 = d2h(io.at<float>(olog), static_cast<std::size_t>(N));
    const auto val_fp8 = d2h(io.at<float>(oval), val_n);

    auto max_abs_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
        float mx = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return mx;
    };
    const float tv_log_bf16 = max_row_prob_tv(log_bf16, log_fp32, B, kCands);
    const float tv_val_bf16 = (critic_classes == 4) ? max_row_prob_tv(val_bf16, val_fp32, B, 4)
                                                    : max_abs_vec(val_bf16, val_fp32);
    const float tv_log_fp8 = max_row_prob_tv(log_fp8, log_bf16, B, kCands);
    const float tv_val_fp8 = (critic_classes == 4) ? max_row_prob_tv(val_fp8, val_bf16, B, 4)
                                                   : max_abs_vec(val_fp8, val_bf16);
    std::printf(
        "  [FWD] BF16/FP32 tv_log=%.2e tv_val=%.2e | FP8/BF16 tv_log=%.2e tv_val=%.2e\n",
        static_cast<double>(tv_log_bf16),
        static_cast<double>(tv_val_bf16),
        static_cast<double>(tv_log_fp8),
        static_cast<double>(tv_val_fp8)
    );
    check_cond(tv_log_bf16 <= 3e-2f && tv_val_bf16 <= 3e-2f, "v7 FWD BF16 vs FP32 TV <= 3e-2");
    check_cond(tv_log_fp8 <= 8e-2f && tv_val_fp8 <= 8e-2f, "v7 FWD FP8 vs BF16 TV <= 8e-2");

    // 2. Training parity (BC with value_coef=0.5 & PPO with lambda=12.0)
    PolicyOptimState optim(params);
    PolicyTrainWorkspace tws(cfg, B, N, true, true);
    PolicyTrainer trainer_bf16(32U * 1024U * 1024U, false);
    PolicyTrainer trainer_fp8(32U * 1024U * 1024U, true);
    trainer_bf16.prepare_bf16(cfg, B, N, nullptr, false);
    trainer_fp8.prepare_bf16(cfg, B, N, nullptr, false);

    for (const bool bc_mode : {true, false}) {
        PpoConfig ppo_cfg{};
        ppo_cfg.bc_mode = bc_mode;
        ppo_cfg.value_coef = 0.5f;
        ppo_cfg.ppo_lambda = 12.0f;

        trainer_bf16.forward_backward_fp32(
            params,
            optim,
            tws,
            io.at<float>(otf),
            io.at<std::int8_t>(odesc),
            io.at<std::uint32_t>(ooff),
            io.at<std::uint8_t>(olc),
            io.at<std::uint8_t>(och),
            io.at<float>(otgt),
            io.at<float>(oolp),
            io.at<float>(oov),
            B,
            N,
            ppo_cfg,
            nullptr
        );
        const auto m_f32 = PolicyTrainer::download_metrics(tws, nullptr);
        const auto g_f32 = d2h(optim.grad_base(), params.padded_numel());

        trainer_bf16.forward_backward_bf16(
            params,
            optim,
            tws,
            io.at<__nv_bfloat16>(otb),
            io.at<std::int8_t>(odesc),
            io.at<std::uint32_t>(ooff),
            io.at<std::uint8_t>(olc),
            io.at<std::uint8_t>(och),
            io.at<float>(otgt),
            io.at<float>(oolp),
            io.at<float>(oov),
            B,
            N,
            ppo_cfg,
            nullptr
        );
        const auto m_bf = PolicyTrainer::download_metrics(tws, nullptr);
        const auto g_bf = d2h(optim.grad_base(), params.padded_numel());

        kernels::launch_fp8_init_delayed_scales(tws.fp8_scales, nullptr);
        for (int warm = 0; warm < 4; ++warm) {
            trainer_fp8.forward_backward_bf16(
                params,
                optim,
                tws,
                io.at<__nv_bfloat16>(otb),
                io.at<std::int8_t>(odesc),
                io.at<std::uint32_t>(ooff),
                io.at<std::uint8_t>(olc),
                io.at<std::uint8_t>(och),
                io.at<float>(otgt),
                io.at<float>(oolp),
                io.at<float>(oov),
                B,
                N,
                ppo_cfg,
                nullptr
            );
        }
        const auto m_f8 = PolicyTrainer::download_metrics(tws, nullptr);
        const auto g_f8 = d2h(optim.grad_base(), params.padded_numel());

        int bf_tensor_fails = 0;
        int f8_tensor_fails = 0;
        int bf_elem_fails = 0;
        int f8_elem_fails = 0;
        double worst_bf_rel = 0.0;
        double min_bf_cos = 1.0;
        double worst_f8_rel = 0.0;
        double min_f8_cos = 1.0;
        std::string worst_bf_rel_name;
        std::string min_bf_cos_name;
        std::string worst_f8_rel_name;
        std::string min_f8_cos_name;
        for (const auto& sp : params.specs()) {
            double ref_sq = 0.0;
            double bf_sq = 0.0;
            double f8_sq = 0.0;
            double dot_bf = 0.0;
            double dot_f8 = 0.0;
            double diff_bf_sq = 0.0;
            double diff_f8_sq = 0.0;
            double max_abs_bf = 0.0;
            double max_abs_f8 = 0.0;
            bool finite_bf = true;
            bool finite_f8 = true;
            for (std::size_t i = 0; i < sp.numel; ++i) {
                const auto idx = sp.offset_elems + i;
                const float r = g_f32[idx];
                const float b = g_bf[idx];
                const float e = g_f8[idx];
                if (!std::isfinite(b)) {
                    finite_bf = false;
                    ++bf_elem_fails;
                }
                if (!std::isfinite(e)) {
                    finite_f8 = false;
                    ++f8_elem_fails;
                }
                if (!std::isfinite(r) || !std::isfinite(b) || !std::isfinite(e)) {
                    continue;
                }
                const double dr = static_cast<double>(r);
                const double db = static_cast<double>(b);
                const double de = static_cast<double>(e);
                ref_sq += dr * dr;
                bf_sq += db * db;
                f8_sq += de * de;
                dot_bf += dr * db;
                dot_f8 += db * de;
                const double d_bf = db - dr;
                const double d_f8 = de - db;
                diff_bf_sq += d_bf * d_bf;
                diff_f8_sq += d_f8 * d_f8;
                max_abs_bf = std::max(max_abs_bf, std::fabs(d_bf));
                max_abs_f8 = std::max(max_abs_f8, std::fabs(d_f8));
            }
            const double n_elems = static_cast<double>(std::max<std::size_t>(sp.numel, 1U));
            const double ref_l2 = std::sqrt(ref_sq);
            const double bf_l2 = std::sqrt(bf_sq);
            const double f8_l2 = std::sqrt(f8_sq);
            const float rms_ref = static_cast<float>(std::sqrt(ref_sq / n_elems));
            const float rms_bf = static_cast<float>(std::sqrt(bf_sq / n_elems));

            const double rel_l2_bf = (ref_l2 > 1e-3) ? (std::sqrt(diff_bf_sq) / ref_l2) : 0.0;
            const double cos_bf =
                (ref_l2 > 1e-3) ? ((bf_l2 > 0.0) ? (dot_bf / (ref_l2 * bf_l2)) : 0.0) : 1.0;
            bool bf_vec_ok = finite_bf;
            if (ref_l2 > 1e-2) {
                bf_vec_ok = bf_vec_ok && (rel_l2_bf <= 0.05 && cos_bf >= 0.998);
            } else if (ref_l2 > 1e-3) {
                bf_vec_ok = bf_vec_ok && (rel_l2_bf <= 0.08 && cos_bf >= 0.995);
            } else {
                bf_vec_ok = bf_vec_ok && (max_abs_bf <= 2e-3);
            }
            if (ref_l2 > 1e-3) {
                if (rel_l2_bf > worst_bf_rel) {
                    worst_bf_rel = rel_l2_bf;
                    worst_bf_rel_name = sp.name;
                }
                if (cos_bf < min_bf_cos) {
                    min_bf_cos = cos_bf;
                    min_bf_cos_name = sp.name;
                }
            }

            const double rel_l2_f8 = (bf_l2 > 1e-3) ? (std::sqrt(diff_f8_sq) / bf_l2) : 0.0;
            const double cos_f8 =
                (bf_l2 > 1e-3) ? ((f8_l2 > 0.0) ? (dot_f8 / (bf_l2 * f8_l2)) : 0.0) : 1.0;
            bool f8_vec_ok = finite_f8;
            if (bf_l2 > 1e-2) {
                f8_vec_ok = f8_vec_ok && (rel_l2_f8 <= 0.25 && cos_f8 >= 0.965);
            } else if (bf_l2 > 1e-3) {
                f8_vec_ok = f8_vec_ok && (rel_l2_f8 <= 0.30 && cos_f8 >= 0.95);
            } else {
                f8_vec_ok = f8_vec_ok && (max_abs_f8 <= 1e-2);
            }
            if (bf_l2 > 1e-3) {
                if (rel_l2_f8 > worst_f8_rel) {
                    worst_f8_rel = rel_l2_f8;
                    worst_f8_rel_name = sp.name;
                }
                if (cos_f8 < min_f8_cos) {
                    min_f8_cos = cos_f8;
                    min_f8_cos_name = sp.name;
                }
            }

            int tensor_elem_bf_fails = 0;
            int tensor_elem_f8_fails = 0;
            for (std::size_t i = 0; i < sp.numel; ++i) {
                const auto idx = sp.offset_elems + i;
                const float r = g_f32[idx];
                const float b = g_bf[idx];
                const float e = g_f8[idx];
                const float tol_b = 3e-3f + 5e-2f * std::max(std::fabs(r), 2.0f * rms_ref);
                const float tol_8 = 8e-3f + 1.2e-1f * std::max(std::fabs(b), 2.5f * rms_bf);
                if (std::isfinite(b) && std::fabs(b - r) > tol_b) {
                    ++tensor_elem_bf_fails;
                }
                if (std::isfinite(e) && std::fabs(e - b) > tol_8) {
                    ++tensor_elem_f8_fails;
                }
            }
            bf_elem_fails += tensor_elem_bf_fails;
            f8_elem_fails += tensor_elem_f8_fails;
            if (!bf_vec_ok) {
                ++bf_tensor_fails;
            }
            if (!f8_vec_ok) {
                ++f8_tensor_fails;
            }
            if (!bf_vec_ok || tensor_elem_bf_fails > 0) {
                std::printf(
                    "    [FAIL %s BF16] %s rel_l2=%.4f cos=%.5f ref_l2=%.4f max_abs=%.5f "
                    "elem_fails=%d\n",
                    bc_mode ? "BC" : "PPO",
                    sp.name.c_str(),
                    rel_l2_bf,
                    cos_bf,
                    ref_l2,
                    max_abs_bf,
                    tensor_elem_bf_fails
                );
            }
            if (!f8_vec_ok || tensor_elem_f8_fails > 0) {
                std::printf(
                    "    [FAIL %s FP8] %s rel_l2=%.4f cos=%.5f bf_l2=%.4f max_abs=%.5f "
                    "elem_fails=%d\n",
                    bc_mode ? "BC" : "PPO",
                    sp.name.c_str(),
                    rel_l2_f8,
                    cos_f8,
                    bf_l2,
                    max_abs_f8,
                    tensor_elem_f8_fails
                );
            }
        }
        std::printf(
            "  [BWD %s] loss(f32=%.4f bf16=%.4f fp8=%.4f) bf16(worst_rel=%.4f [%s], "
            "min_cos=%.5f [%s], t_fails=%d, e_fails=%d) fp8(worst_rel=%.4f [%s], "
            "min_cos=%.5f [%s], t_fails=%d, e_fails=%d)\n",
            bc_mode ? "BC" : "PPO",
            static_cast<double>(m_f32.loss),
            static_cast<double>(m_bf.loss),
            static_cast<double>(m_f8.loss),
            worst_bf_rel,
            worst_bf_rel_name.c_str(),
            min_bf_cos,
            min_bf_cos_name.c_str(),
            bf_tensor_fails,
            bf_elem_fails,
            worst_f8_rel,
            worst_f8_rel_name.c_str(),
            min_f8_cos,
            min_f8_cos_name.c_str(),
            f8_tensor_fails,
            f8_elem_fails
        );
        check_cond(
            std::fabs(m_bf.loss - m_f32.loss) <= 2e-2f,
            "v7 train BF16 vs FP32 loss <= 2e-2"
        );
        check_cond(std::fabs(m_f8.loss - m_bf.loss) <= 5e-2f, "v7 train FP8 vs BF16 loss <= 5e-2");
        check_cond(bf_tensor_fails == 0 && bf_elem_fails == 0, "v7 train BF16 grads within tol");
        check_cond(f8_tensor_fails == 0 && f8_elem_fails == 0, "v7 train FP8 grads within tol");
    }

    // 3. 2 AdamW steps in FP8 with zero nonfinite skips
    optim.reset_optimizer_async(nullptr);
    const OptimizerConfig opt_cfg{};
    PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;
    ppo_cfg.ppo_lambda = 12.0f;
    for (int s = 0; s < 2; ++s) {
        trainer_fp8.forward_backward_bf16(
            params,
            optim,
            tws,
            io.at<__nv_bfloat16>(otb),
            io.at<std::int8_t>(odesc),
            io.at<std::uint32_t>(ooff),
            io.at<std::uint8_t>(olc),
            io.at<std::uint8_t>(och),
            io.at<float>(otgt),
            io.at<float>(oolp),
            io.at<float>(oov),
            B,
            N,
            ppo_cfg,
            nullptr
        );
        trainer_fp8.step_optimizer_bf16(params, optim, opt_cfg, nullptr);
    }
    cuda_check(cudaDeviceSynchronize(), "v7 step sync");
    check_cond(
        optim.download_step(nullptr) == 2U && optim.download_epoch_nonfinite(nullptr) == 0U,
        "v7 FP8 2 AdamW steps completed with 0 nonfinite skips"
    );
}

}  // namespace

void run_v7_parity() {
    std::mt19937_64 rng(0x77770001ULL);
    run_wide_v7_case("wide-256-plain", 256, 4, 4, 512, false, false, 4, rng);
    run_wide_v7_case("wide-256-v7", 256, 4, 4, 512, true, true, 4, rng);
    run_wide_v7_case("wide-512-v7", 512, 2, 8, 1408, true, true, 4, rng);
}

}  // namespace hydra3::test_parity
