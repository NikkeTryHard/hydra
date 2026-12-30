#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "test_gradcheck_common.hpp"

namespace hydra3::test_gc {

namespace {

void test_g1_attn_gate_gradcheck(std::mt19937_64& rng, bool inplace) {
    std::printf("Test V1 (%s): g1_attn_gate_fp32\n", inplace ? "inplace" : "out-of-place");
    constexpr int rows = 12;
    constexpr int W = 64;
    constexpr int H = 4;
    constexpr int hd = W / H;

    const auto pre_f = make_rand(rng, static_cast<std::size_t>(rows) * W, -0.7f, 0.7f);
    const auto xin_f = make_rand(rng, static_cast<std::size_t>(rows) * W, -0.7f, 0.7f);
    const auto wg_f = make_rand(rng, static_cast<std::size_t>(H) * W, -0.4f, 0.4f);
    const auto bg_f = make_rand(rng, static_cast<std::size_t>(H), -0.5f, 0.5f);
    const auto dy_f = make_rand(rng, static_cast<std::size_t>(rows) * W, -0.7f, 0.7f);

    std::vector<double> pre(pre_f.begin(), pre_f.end());
    std::vector<double> xin(xin_f.begin(), xin_f.end());
    std::vector<double> wg(wg_f.begin(), wg_f.end());
    std::vector<double> bg(bg_f.begin(), bg_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int r = 0; r < rows; ++r) {
            const auto ro = static_cast<std::size_t>(r) * W;
            for (int h = 0; h < H; ++h) {
                const auto wo = static_cast<std::size_t>(h) * W;
                double z = bg[static_cast<std::size_t>(h)];
                for (int c = 0; c < W; ++c) {
                    z += xin[ro + static_cast<std::size_t>(c)] *
                        wg[wo + static_cast<std::size_t>(c)];
                }
                const double g = 1.0 / (1.0 + std::exp(-z));
                const auto ho = ro + static_cast<std::size_t>(h) * hd;
                for (int k = 0; k < hd; ++k) {
                    const auto idx = ho + static_cast<std::size_t>(k);
                    L += static_cast<double>(dy_f[idx]) * pre[idx] * g;
                }
            }
        }
        return L;
    };

    ArenaPlanner pl;
    const auto opre = pl.reserve<float>(pre_f.size());
    const auto oout = inplace ? opre : pl.reserve<float>(pre_f.size());
    const auto ox = pl.reserve<float>(xin_f.size());
    const auto ow = pl.reserve<float>(wg_f.size());
    const auto ob = pl.reserve<float>(bg_f.size());
    const auto ogp = pl.reserve<float>(static_cast<std::size_t>(rows) * H);
    const auto ody = pl.reserve<float>(dy_f.size());
    const auto odpre = inplace ? ody : pl.reserve<float>(pre_f.size());
    const auto odz = pl.reserve<float>(static_cast<std::size_t>(rows) * H);
    const auto odx = pl.reserve<float>(xin_f.size());
    const auto odw = pl.reserve<float>(wg_f.size());
    const auto odb = pl.reserve<float>(bg_f.size());
    GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(opre), pre_f);
    h2d(a.at<float>(ox), xin_f);
    h2d(a.at<float>(ow), wg_f);
    h2d(a.at<float>(ob), bg_f);
    h2d(a.at<float>(ody), dy_f);

    kernels::launch_g1_attn_gate_fwd_fp32(
        a.at<float>(opre),
        a.at<float>(ox),
        a.at<float>(ow),
        a.at<float>(ob),
        a.at<float>(oout),
        a.at<float>(ogp),
        rows,
        W,
        H,
        nullptr
    );
    kernels::launch_g1_attn_gate_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(opre),
        a.at<float>(ogp),
        a.at<float>(odpre),
        a.at<float>(odz),
        a.at<float>(odb),
        rows,
        W,
        H,
        nullptr
    );
    // For inplace backward verification, recompute uncorrupted pre when checking fwd+bwd:
    if (inplace) {
        // Restore pre & dy since attn_o_pre was overwritten in-place above:
        h2d(a.at<float>(opre), pre_f);
        kernels::launch_g1_attn_gate_fwd_fp32(
            a.at<float>(opre),
            a.at<float>(ox),
            a.at<float>(ow),
            a.at<float>(ob),
            a.at<float>(oout),
            a.at<float>(ogp),
            rows,
            W,
            H,
            nullptr
        );
        // Save uncorrupted pre in a separate host check? Notice G1 backward only needs
        // attn_o_pre in d_g = dot(dy, pre)! So for genuine in-place G1 bwd (which takes
        // saved pre + dy_in and overwrites dy_in in-place into d_pre), restore pre cleanly:
        h2d(a.at<float>(opre), pre_f);
        h2d(a.at<float>(ody), dy_f);
        cuda_check(cudaMemset(a.at<float>(odb), 0, bg_f.size() * sizeof(float)), "zero db");
        kernels::launch_g1_attn_gate_bwd_fp32(
            a.at<float>(ody),
            a.at<float>(opre),
            a.at<float>(ogp),
            a.at<float>(odpre),
            a.at<float>(odz),
            a.at<float>(odb),
            rows,
            W,
            H,
            nullptr
        );
    }
    kernels::launch_g1_gate_proj_bwd_fp32(
        a.at<float>(odz),
        a.at<float>(ox),
        a.at<float>(ow),
        a.at<float>(odx),
        a.at<float>(odw),
        rows,
        W,
        H,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "g1 gate sync");

    const auto got_dpre = d2h(a.at<float>(odpre), pre_f.size());
    const auto got_dx = d2h(a.at<float>(odx), xin_f.size());
    const auto got_dw = d2h(a.at<float>(odw), wg_f.size());
    const auto got_db = d2h(a.at<float>(odb), bg_f.size());

    auto fd_check = [&](const char* name, std::vector<double>& arr, const std::vector<float>& got) {
        const auto idx = sample_indices(arr.size(), 32U, rng);
        std::vector<double> ref(idx.size());
        for (std::size_t i = 0; i < idx.size(); ++i) {
            const double orig = arr[idx[i]];
            arr[idx[i]] = orig + kStepH;
            const double lp = loss_fn();
            arr[idx[i]] = orig - kStepH;
            const double lm = loss_fn();
            arr[idx[i]] = orig;
            ref[i] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec_tol(name, got, ref, idx, 1e-5);
    };
    fd_check("g1.d_attn_o_pre", pre, got_dpre);
    fd_check("g1.d_x_in", xin, got_dx);
    fd_check("g1.d_w_gate", wg, got_dw);
    fd_check("g1.d_b_gate", bg, got_db);
}

void test_block_attnres_gradcheck(std::mt19937_64& rng, int K) {
    std::printf("Test V2 (K=%d): block_attnres_fp32\n", K);
    constexpr int rows = 12;
    constexpr int W = 64;
    const auto n_src = static_cast<std::size_t>(rows) * W;

    std::vector<std::vector<float>> src_f(static_cast<std::size_t>(K));
    std::vector<std::vector<double>> src(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        src_f[static_cast<std::size_t>(k)] = make_rand(rng, n_src, -0.7f, 0.7f);
        src[static_cast<std::size_t>(k)].assign(
            src_f[static_cast<std::size_t>(k)].begin(),
            src_f[static_cast<std::size_t>(k)].end()
        );
    }
    const auto q_f = make_rand(rng, W, -0.5f, 0.5f);
    const auto dy_f = make_rand(rng, n_src, -0.7f, 0.7f);
    std::vector<double> q(q_f.begin(), q_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int r = 0; r < rows; ++r) {
            const auto ro = static_cast<std::size_t>(r) * W;
            std::array<double, 5> scores{};
            double mx = -1e300;
            for (int k = 0; k < K; ++k) {
                double sq = 0.0;
                double qd = 0.0;
                for (int c = 0; c < W; ++c) {
                    const double v =
                        src[static_cast<std::size_t>(k)][ro + static_cast<std::size_t>(c)];
                    sq += v * v;
                    qd += q[static_cast<std::size_t>(c)] * v;
                }
                const double r_k = 1.0 / std::sqrt(sq / static_cast<double>(W) + 1e-5);
                scores[static_cast<std::size_t>(k)] = qd * r_k;
                mx = std::max(mx, scores[static_cast<std::size_t>(k)]);
            }
            double se = 0.0;
            for (int k = 0; k < K; ++k) {
                scores[static_cast<std::size_t>(k)] =
                    std::exp(scores[static_cast<std::size_t>(k)] - mx);
                se += scores[static_cast<std::size_t>(k)];
            }
            for (int c = 0; c < W; ++c) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += (scores[static_cast<std::size_t>(k)] / se) *
                        src[static_cast<std::size_t>(k)][ro + static_cast<std::size_t>(c)];
                }
                L += acc * static_cast<double>(dy_f[ro + static_cast<std::size_t>(c)]);
            }
        }
        return L;
    };

    ArenaPlanner pl;
    std::array<std::size_t, 5> osrc{};
    std::array<std::size_t, 5> odsrc{};
    for (int k = 0; k < K; ++k) {
        osrc[static_cast<std::size_t>(k)] = pl.reserve<float>(n_src);
        odsrc[static_cast<std::size_t>(k)] = pl.reserve<float>(n_src);
    }
    const auto oq = pl.reserve<float>(W);
    const auto oout = pl.reserve<float>(n_src);
    const auto oalpha = pl.reserve<float>(static_cast<std::size_t>(rows) * 5U);
    const auto orms = pl.reserve<float>(static_cast<std::size_t>(rows) * 5U);
    const auto ody = pl.reserve<float>(n_src);
    const auto odq = pl.reserve<float>(W);
    GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    kernels::AttnResPtrs<float> s_ptrs{};
    kernels::AttnResGradPtrs ds_ptrs{};
    for (int k = 0; k < K; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        h2d(a.at<float>(osrc[ku]), src_f[ku]);
        s_ptrs.ptr[k] = a.at<float>(osrc[ku]);
        ds_ptrs.ptr[k] = a.at<float>(odsrc[ku]);
    }
    h2d(a.at<float>(oq), q_f);
    h2d(a.at<float>(ody), dy_f);

    kernels::launch_block_attnres_fwd_fp32(
        s_ptrs,
        K,
        a.at<float>(oq),
        a.at<float>(oout),
        a.at<float>(oalpha),
        a.at<float>(orms),
        rows,
        W,
        nullptr
    );
    kernels::launch_block_attnres_bwd_fp32(
        a.at<float>(ody),
        s_ptrs,
        K,
        a.at<float>(oq),
        a.at<float>(oalpha),
        a.at<float>(orms),
        ds_ptrs,
        a.at<float>(odq),
        rows,
        W,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "block_attnres sync");

    const auto got_dq = d2h(a.at<float>(odq), W);
    {
        const auto idx = all_indices(W);
        std::vector<double> ref(W);
        for (std::size_t i = 0; i < W; ++i) {
            const double orig = q[i];
            q[i] = orig + kStepH;
            const double lp = loss_fn();
            q[i] = orig - kStepH;
            const double lm = loss_fn();
            q[i] = orig;
            ref[i] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec_tol("attnres.d_query", got_dq, ref, idx, 1e-5);
    }
    for (int k = 0; k < K; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        const auto got_ds = d2h(a.at<float>(odsrc[ku]), n_src);
        const auto idx = sample_indices(n_src, 24U, rng);
        std::vector<double> ref(idx.size());
        for (std::size_t i = 0; i < idx.size(); ++i) {
            const double orig = src[ku][idx[i]];
            src[ku][idx[i]] = orig + kStepH;
            const double lp = loss_fn();
            src[ku][idx[i]] = orig - kStepH;
            const double lm = loss_fn();
            src[ku][idx[i]] = orig;
            ref[i] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec_tol("attnres.d_src", got_ds, ref, idx, 1e-5);
    }
}

void test_critic_head_c_gradcheck(std::mt19937_64& rng) {
    std::printf("Test V3: critic_head_c_fp32\n");
    constexpr int B = 10;
    constexpr int W = 64;
    constexpr int C = 4;

    const auto h1_f = make_rand(rng, static_cast<std::size_t>(B) * W, -0.7f, 0.7f);
    const auto w_f = make_rand(rng, static_cast<std::size_t>(C) * W, -0.5f, 0.5f);
    const auto b_f = make_rand(rng, C, -0.5f, 0.5f);
    const auto dy_f = make_rand(rng, static_cast<std::size_t>(B) * C, -0.7f, 0.7f);

    std::vector<double> h1(h1_f.begin(), h1_f.end());
    std::vector<double> w(w_f.begin(), w_f.end());
    std::vector<double> bw(b_f.begin(), b_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < C; ++c) {
                double y = bw[static_cast<std::size_t>(c)];
                for (int k = 0; k < W; ++k) {
                    y += h1[static_cast<std::size_t>(b * W + k)] *
                        w[static_cast<std::size_t>(c * W + k)];
                }
                L += y * static_cast<double>(dy_f[static_cast<std::size_t>(b * C + c)]);
            }
        }
        return L;
    };

    ArenaPlanner pl;
    const auto oh1 = pl.reserve<float>(h1_f.size());
    const auto ow = pl.reserve<float>(w_f.size());
    const auto ob = pl.reserve<float>(b_f.size());
    const auto oout = pl.reserve<float>(dy_f.size());
    const auto ody = pl.reserve<float>(dy_f.size());
    const auto odh1 = pl.reserve<float>(h1_f.size());
    const auto odw = pl.reserve<float>(w_f.size());
    const auto odb = pl.reserve<float>(b_f.size());
    GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(oh1), h1_f);
    h2d(a.at<float>(ow), w_f);
    h2d(a.at<float>(ob), b_f);
    h2d(a.at<float>(ody), dy_f);

    kernels::launch_critic_head_c_fwd_fp32(
        a.at<float>(oh1),
        a.at<float>(ow),
        a.at<float>(ob),
        a.at<float>(oout),
        B,
        W,
        C,
        nullptr
    );
    kernels::launch_critic_head_c_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(oh1),
        a.at<float>(ow),
        a.at<float>(odh1),
        a.at<float>(odw),
        a.at<float>(odb),
        B,
        W,
        C,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "critic_head_c sync");

    const auto got_dh1 = d2h(a.at<float>(odh1), h1_f.size());
    const auto got_dw = d2h(a.at<float>(odw), w_f.size());
    const auto got_db = d2h(a.at<float>(odb), b_f.size());

    auto fd_check = [&](const char* name, std::vector<double>& arr, const std::vector<float>& got) {
        const auto idx = sample_indices(arr.size(), 32U, rng);
        std::vector<double> ref(idx.size());
        for (std::size_t i = 0; i < idx.size(); ++i) {
            const double orig = arr[idx[i]];
            arr[idx[i]] = orig + kStepH;
            const double lp = loss_fn();
            arr[idx[i]] = orig - kStepH;
            const double lm = loss_fn();
            arr[idx[i]] = orig;
            ref[i] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec_tol(name, got, ref, idx, 1e-5);
    };
    fd_check("critic_c.d_h1", h1, got_dh1);
    fd_check("critic_c.d_w", w, got_dw);
    fd_check("critic_c.d_b", bw, got_db);
}

void test_ppo_bc_loss_c4_gradcheck(std::mt19937_64& rng, bool bc_mode) {
    std::printf("Test V4 (%s): ppo_or_bc_loss_bwd critic_classes=4\n", bc_mode ? "BC" : "PPO");
    constexpr int B = 6;
    constexpr int C = 4;
    const std::vector<std::uint8_t> h_lc{1U, 6U, 19U, 5U, 9U, 3U};
    const std::vector<std::uint8_t> h_ch{0U, 3U, 12U, 2U, 7U, 1U};
    std::vector<std::uint32_t> h_off(B);
    int N = 0;
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(N);
        N += static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
    }
    const auto logits_f = make_rand(rng, static_cast<std::size_t>(N), -1.5f, 1.5f);
    const auto val_f = make_rand(rng, static_cast<std::size_t>(B) * C, -1.2f, 1.2f);
    const std::vector<float> tgt_f{1.5f, 0.5f, -0.5f, -1.5f, 1.5f, -1.5f};
    const auto old_lp_f = make_rand(rng, B, -2.5f, -0.2f);
    const auto old_val_f = make_rand(rng, B, -1.5f, 1.0f);
    constexpr float kClip = 0.2f;
    constexpr float kVcoef = 0.5f;
    constexpr float kEcoef = 0.01f;
    constexpr float kLam = 12.0f;

    std::vector<double> z(logits_f.begin(), logits_f.end());
    std::vector<double> v(val_f.begin(), val_f.end());

    int actor_rows = 0;
    for (const auto lc : h_lc) {
        if (lc > 1U) {
            ++actor_rows;
        }
    }

    auto loss_fn = [&]() {
        double total = 0.0;
        for (int b = 0; b < B; ++b) {
            const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
            const int off = static_cast<int>(h_off[static_cast<std::size_t>(b)]);
            const int ch = static_cast<int>(h_ch[static_cast<std::size_t>(b)]);
            double mx = -1e300;
            for (int k = 0; k < lc; ++k) {
                mx = std::max(mx, z[static_cast<std::size_t>(off + k)]);
            }
            double se = 0.0;
            for (int k = 0; k < lc; ++k) {
                se += std::exp(z[static_cast<std::size_t>(off + k)] - mx);
            }
            const double lse = mx + std::log(se);
            const double lp_c = z[static_cast<std::size_t>(off + ch)] - lse;
            double H = 0.0;
            for (int k = 0; k < lc; ++k) {
                const double lp = z[static_cast<std::size_t>(off + k)] - lse;
                H -= std::exp(lp) * lp;
            }
            const int cls = std::clamp(
                static_cast<int>(std::lround(1.5f - tgt_f[static_cast<std::size_t>(b)])),
                0,
                3
            );
            const std::size_t vb = static_cast<std::size_t>(b) * C;
            double mx_v = -1e300;
            for (int c = 0; c < C; ++c) {
                mx_v = std::max(mx_v, v[vb + static_cast<std::size_t>(c)]);
            }
            double sev = 0.0;
            for (int c = 0; c < C; ++c) {
                sev += std::exp(v[vb + static_cast<std::size_t>(c)] - mx_v);
            }
            const double lsev = mx_v + std::log(sev);
            const double ce_v = lsev - v[vb + static_cast<std::size_t>(cls)];
            total += static_cast<double>(kVcoef) * ce_v / static_cast<double>(B);

            if (lc > 1 && actor_rows > 0) {
                if (bc_mode) {
                    total += (-lp_c) / static_cast<double>(actor_rows);
                } else {
                    const double u_real =
                        ((cls == 0)
                             ? 6.0
                             : ((cls == 1) ? 3.0
                                           : ((cls == 3) ? -static_cast<double>(kLam) : 0.0))) /
                        6.0;
                    const double adv =
                        u_real - static_cast<double>(old_val_f[static_cast<std::size_t>(b)]);
                    const double lr =
                        lp_c - static_cast<double>(old_lp_f[static_cast<std::size_t>(b)]);
                    const double ratio = std::exp(std::min(lr, 20.0));
                    const double clipped = std::clamp(
                        ratio,
                        1.0 - static_cast<double>(kClip),
                        1.0 + static_cast<double>(kClip)
                    );
                    double surr = std::min(ratio * adv, clipped * adv);
                    constexpr double kDualClip = 3.0;
                    if (adv < 0.0 && ratio > kDualClip) {
                        surr = std::max(surr, kDualClip * adv);
                    }
                    const double pol = -surr;
                    total +=
                        (pol - static_cast<double>(kEcoef) * H) / static_cast<double>(actor_rows);
                }
            }
        }
        return total;
    };

    ArenaPlanner pl;
    const auto oz = pl.reserve<float>(static_cast<std::size_t>(N));
    const auto ov = pl.reserve<float>(static_cast<std::size_t>(B) * C);
    const auto ooff = pl.reserve<std::uint32_t>(B);
    const auto olc = pl.reserve<std::uint8_t>(B);
    const auto och = pl.reserve<std::uint8_t>(B);
    const auto otgt = pl.reserve<float>(B);
    const auto oolp = pl.reserve<float>(B);
    const auto oov = pl.reserve<float>(B);
    const auto odz = pl.reserve<float>(static_cast<std::size_t>(N));
    const auto odv = pl.reserve<float>(static_cast<std::size_t>(B) * C);
    const auto omet = pl.reserve<float>(slot_idx(LossMetricSlot::Count));
    const auto oact = pl.reserve<std::uint32_t>(1U);
    GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(oz), logits_f);
    h2d(a.at<float>(ov), val_f);
    h2d(a.at<std::uint32_t>(ooff), h_off);
    h2d(a.at<std::uint8_t>(olc), h_lc);
    h2d(a.at<std::uint8_t>(och), h_ch);
    h2d(a.at<float>(otgt), tgt_f);
    h2d(a.at<float>(oolp), old_lp_f);
    h2d(a.at<float>(oov), old_val_f);

    kernels::launch_ppo_or_bc_loss_bwd(
        a.at<float>(oz),
        a.at<float>(ov),
        a.at<std::uint32_t>(ooff),
        a.at<std::uint8_t>(olc),
        a.at<std::uint8_t>(och),
        a.at<float>(otgt),
        a.at<float>(oolp),
        a.at<float>(oov),
        a.at<float>(odz),
        a.at<float>(odv),
        a.at<float>(omet),
        a.at<std::uint32_t>(oact),
        B,
        N,
        bc_mode,
        kClip,
        kVcoef,
        kEcoef,
        nullptr,
        C,
        kLam
    );
    cuda_check(cudaDeviceSynchronize(), "c4 loss sync");

    const auto got_dz = d2h(a.at<float>(odz), static_cast<std::size_t>(N));
    const auto got_dv = d2h(a.at<float>(odv), static_cast<std::size_t>(B) * C);
    const auto iz = all_indices(static_cast<std::size_t>(N));
    std::vector<double> ref_dz(iz.size());
    for (std::size_t i = 0; i < iz.size(); ++i) {
        const double o = z[i];
        z[i] = o + kStepH;
        const double lp = loss_fn();
        z[i] = o - kStepH;
        const double lm = loss_fn();
        z[i] = o;
        ref_dz[i] = (lp - lm) / (2.0 * kStepH);
    }
    const auto iv = all_indices(static_cast<std::size_t>(B) * C);
    std::vector<double> ref_dv(iv.size());
    for (std::size_t i = 0; i < iv.size(); ++i) {
        const double o = v[i];
        v[i] = o + kStepH;
        const double lp = loss_fn();
        v[i] = o - kStepH;
        const double lm = loss_fn();
        v[i] = o;
        ref_dv[i] = (lp - lm) / (2.0 * kStepH);
    }
    check_grad_vec_tol(bc_mode ? "bc_c4.d_logits" : "ppo_c4.d_logits", got_dz, ref_dz, iz, 1e-5);
    check_grad_vec_tol(bc_mode ? "bc_c4.d_value" : "ppo_c4.d_value", got_dv, ref_dv, iv, 1e-5);
}

void test_end_to_end_v7_gradcheck(std::mt19937_64& rng) {
    std::printf("Test V5: end_to_end tiny v7 (W=64, D=4, H=2, F=128, Edit, v7) FP32\n");
    ModelConfig cfg{};
    cfg.width = 64;
    cfg.depth = 4;
    cfg.heads = 2;
    cfg.ff = 128;
    cfg.scorer = ScorerKind::Edit;
    cfg.critic_classes = 4;
    cfg.gated_attn = true;
    cfg.attn_res = true;

    constexpr int B = 4;
    const std::vector<std::uint8_t> h_lc{1U, 4U, 6U, 3U};
    const std::vector<std::uint8_t> h_ch{0U, 2U, 4U, 1U};
    std::vector<std::uint32_t> h_off(B);
    int N = 0;
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(N);
        N += static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
    }

    auto tok_f =
        make_rand(rng, static_cast<std::size_t>(B) * kTokenCount * kTokenWidth, -0.35f, 0.35f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < kTileFaces; ++t) {
            const auto base =
                (static_cast<std::size_t>(b) * kTokenCount + static_cast<std::size_t>(t)) *
                kTokenWidth;
            tok_f[base + 0U] = static_cast<float>((b + t) % 5);
            tok_f[base + 1U] = static_cast<float>((b + t) % 2);
        }
    }
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(N) * kActionWidth, -1);
    for (int r = 0; r < N; ++r) {
        const auto base = static_cast<std::size_t>(r) * kActionWidth;
        h_desc[base + 1U] = static_cast<std::int8_t>(r % kActionKindCount);
        h_desc[base + 2U] = static_cast<std::int8_t>((r % 5 == 4) ? -1 : (r % 4));
        h_desc[base + 3U] = static_cast<std::int8_t>((r * 7) % kTileFaces);
        h_desc[base + 4U] = static_cast<std::int8_t>(r & 1);
        h_desc[base + 5U] = static_cast<std::int8_t>((r >> 1) & 1);
        h_desc[base + 6U] = static_cast<std::int8_t>((r % 3) == 0 ? 1 : 0);
        h_desc[base + 7U] = static_cast<std::int8_t>((r * 5 + 1) % kTileFaces);
        h_desc[base + 8U] = static_cast<std::int8_t>((r * 3 + 2) % kTileFaces);
        h_desc[base + 11U] = static_cast<std::int8_t>(r & 1);
        h_desc[base + 15U] = static_cast<std::int8_t>((r >> 2) & 1);
    }
    const std::vector<float> tgt_f{1.5f, 0.5f, -0.5f, -1.5f};
    const auto old_lp_f = make_rand(rng, B, -2.5f, -0.3f);
    const auto old_val_f = make_rand(rng, B, -1.2f, 0.8f);

    ArenaPlanner pl;
    const auto otok = pl.reserve<float>(tok_f.size());
    const auto odesc = pl.reserve<std::int8_t>(h_desc.size());
    const auto ooff = pl.reserve<std::uint32_t>(B);
    const auto olc = pl.reserve<std::uint8_t>(B);
    const auto och = pl.reserve<std::uint8_t>(B);
    const auto otgt = pl.reserve<float>(B);
    const auto oolp = pl.reserve<float>(B);
    const auto oov = pl.reserve<float>(B);
    GpuArena io(pl.total_bytes(256U));
    h2d(io.at<float>(otok), tok_f);
    h2d(io.at<std::int8_t>(odesc), h_desc);
    h2d(io.at<std::uint32_t>(ooff), h_off);
    h2d(io.at<std::uint8_t>(olc), h_lc);
    h2d(io.at<std::uint8_t>(och), h_ch);
    h2d(io.at<float>(otgt), tgt_f);
    h2d(io.at<float>(oolp), old_lp_f);
    h2d(io.at<float>(oov), old_val_f);

    PolicyParams params(cfg);
    init_policy_seeded(params, 42ULL);
    const auto& ids = params.ids();
    const auto q_init = make_rand(
        rng,
        (static_cast<std::size_t>(cfg.depth) + 1U) * static_cast<std::size_t>(cfg.width),
        -0.35f,
        0.35f
    );
    h2d(params.fp32(ids.attn_res_q), q_init);
    params.sync_bf16_and_derived();
    params.sync_fp32_derived();

    PolicyOptimState optim(params);
    PolicyOptimState scratch_optim(params);
    PolicyTrainWorkspace ws(cfg, B, N, /*enable_fp32=*/true, /*enable_fp8=*/false);
    PolicyTrainer trainer;
    PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;
    ppo_cfg.value_coef = 0.5f;
    ppo_cfg.ppo_lambda = 12.0f;

    trainer.forward_backward_fp32(
        params,
        optim,
        ws,
        io.at<float>(otok),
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
    cuda_check(cudaDeviceSynchronize(), "e2e v7 bwd sync");

    auto eval_param_loss = [&](int param_id, std::size_t elem_idx, float val) {
        cuda_check(
            cudaMemcpy(
                params.fp32(param_id) + elem_idx,
                &val,
                sizeof(float),
                cudaMemcpyHostToDevice
            ),
            "fd write param"
        );
        trainer.forward_backward_fp32(
            params,
            scratch_optim,
            ws,
            io.at<float>(otok),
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
        return static_cast<double>(PolicyTrainer::download_metrics(ws, nullptr).loss);
    };

    constexpr float kE2eH = 2e-3f;
    auto check_param = [&](const char* label, int param_id, const std::vector<std::size_t>& idxs) {
        const auto n_p = params.specs()[static_cast<std::size_t>(param_id)].numel;
        const auto got_all = d2h(optim.grad(params, param_id), n_p);
        const auto w_orig = d2h(params.fp32(param_id), n_p);
        std::vector<double> ref(idxs.size());
        for (std::size_t k = 0; k < idxs.size(); ++k) {
            const std::size_t idx = idxs[k];
            const float orig = w_orig[idx];
            const double lp = eval_param_loss(param_id, idx, orig + kE2eH);
            const double lm = eval_param_loss(param_id, idx, orig - kE2eH);
            cuda_check(
                cudaMemcpy(
                    params.fp32(param_id) + idx,
                    &orig,
                    sizeof(float),
                    cudaMemcpyHostToDevice
                ),
                "fd restore param"
            );
            ref[k] = (lp - lm) / (2.0 * static_cast<double>(kE2eH));
        }
        check_grad_vec_tol(label, got_all, ref, idxs, 1e-3);
    };

    check_param("e2e.attn_res_q", ids.attn_res_q, {0U, 15U, 2U * 64U + 9U, 4U * 64U + 31U});
    check_param("e2e.b0.attn_gate_w", ids.blocks[0].attn_gate_w, {0U, 27U, 64U + 5U, 64U + 60U});
    check_param("e2e.b0.attn_gate_b", ids.blocks[0].attn_gate_b, {0U, 1U});
    check_param("e2e.b3.attn_gate_b", ids.blocks[3].attn_gate_b, {0U, 1U});
    check_param("e2e.b0.ff2_b", ids.blocks[0].ff2_b, {0U, 11U, 33U, 63U});
    check_param("e2e.norm_out_w", ids.norm_out_w, {1U, 19U, 42U, 62U});
    check_param("e2e.critic3_w", ids.critic3_w, {0U, 31U, 64U + 12U, 3U * 64U + 55U});
    check_param("e2e.critic3_b", ids.critic3_b, {0U, 1U, 2U, 3U});
}

}  // namespace

void run_v7_gradchecks(std::mt19937_64& rng) {
    test_g1_attn_gate_gradcheck(rng, false);
    test_g1_attn_gate_gradcheck(rng, true);
    test_block_attnres_gradcheck(rng, 1);
    test_block_attnres_gradcheck(rng, 2);
    test_block_attnres_gradcheck(rng, 3);
    test_block_attnres_gradcheck(rng, 5);
    test_critic_head_c_gradcheck(rng);
    test_ppo_bc_loss_c4_gradcheck(rng, true);
    test_ppo_bc_loss_c4_gradcheck(rng, false);
    test_end_to_end_v7_gradcheck(rng);
}

}  // namespace hydra3::test_gc
