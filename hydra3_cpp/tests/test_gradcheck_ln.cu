#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/kernels.cuh"
#include "test_gradcheck_common.hpp"

namespace hydra3::test_gc {

// 1. LayerNorm backward (add_dx = false and true)
void test_ln_bwd(std::mt19937_64& rng) {
    std::printf("Test 1: ln_bwd_fp32\n");
    constexpr int rows = 4;
    constexpr int W = 128;
    const auto x_f = make_rand(rng, rows * W);
    const auto g_f = make_rand(rng, W, 0.5f, 1.5f);
    const auto b_f = make_rand(rng, W);
    const auto dy_f = make_rand(rng, rows * W);
    const auto dx_init = make_rand(rng, rows * W);

    std::vector<double> x(x_f.begin(), x_f.end());
    std::vector<double> g(g_f.begin(), g_f.end());
    std::vector<double> b(b_f.begin(), b_f.end());
    std::vector<double> dy(dy_f.begin(), dy_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (int c = 0; c < W; ++c) {
                mean += x[static_cast<std::size_t>(r * W + c)];
            }
            mean /= static_cast<double>(W);
            double var = 0.0;
            for (int c = 0; c < W; ++c) {
                const double d = x[static_cast<std::size_t>(r * W + c)] - mean;
                var += d * d;
            }
            var /= static_cast<double>(W);
            const double rstd = 1.0 / std::sqrt(var + 1e-5);
            for (int c = 0; c < W; ++c) {
                const std::size_t idx = static_cast<std::size_t>(r * W + c);
                const double y = (x[idx] - mean) * rstd * g[static_cast<std::size_t>(c)] +
                    b[static_cast<std::size_t>(c)];
                L += y * dy[idx];
            }
        }
        return L;
    };

    hydra3::ArenaPlanner pl;
    const auto ox = pl.reserve<float>(rows * W);
    const auto og = pl.reserve<float>(W);
    const auto ob = pl.reserve<float>(W);
    const auto oy = pl.reserve<float>(rows * W);
    const auto om = pl.reserve<float>(rows);
    const auto orst = pl.reserve<float>(rows);
    const auto ody = pl.reserve<float>(rows * W);
    const auto odx = pl.reserve<float>(rows * W);
    const auto odg = pl.reserve<float>(W);
    const auto odb = pl.reserve<float>(W);
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(ox), x_f);
    h2d(a.at<float>(og), g_f);
    h2d(a.at<float>(ob), b_f);
    h2d(a.at<float>(ody), dy_f);
    hydra3::kernels::launch_ln_fwd_fp32(
        a.at<float>(ox),
        a.at<float>(og),
        a.at<float>(ob),
        a.at<float>(oy),
        a.at<float>(om),
        a.at<float>(orst),
        rows,
        W,
        nullptr
    );
    hydra3::kernels::launch_ln_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(ox),
        a.at<float>(og),
        a.at<float>(om),
        a.at<float>(orst),
        a.at<float>(odx),
        a.at<float>(odg),
        a.at<float>(odb),
        rows,
        W,
        false,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "ln_bwd sync");

    const auto got_dx = d2h(a.at<float>(odx), rows * W);
    const auto got_dg = d2h(a.at<float>(odg), W);
    const auto got_db = d2h(a.at<float>(odb), W);

    const auto ix = all_indices(rows * W);
    std::vector<double> ref_dx(ix.size());
    for (std::size_t k = 0; k < ix.size(); ++k) {
        const double orig = x[ix[k]];
        x[ix[k]] = orig + kStepH;
        const double lp = loss_fn();
        x[ix[k]] = orig - kStepH;
        const double lm = loss_fn();
        x[ix[k]] = orig;
        ref_dx[k] = (lp - lm) / (2.0 * kStepH);
    }
    const auto ig = all_indices(W);
    std::vector<double> ref_dg(W), ref_db(W);
    for (std::size_t c = 0; c < W; ++c) {
        const double ogv = g[c];
        g[c] = ogv + kStepH;
        const double lp = loss_fn();
        g[c] = ogv - kStepH;
        const double lm = loss_fn();
        g[c] = ogv;
        ref_dg[c] = (lp - lm) / (2.0 * kStepH);

        const double obv = b[c];
        b[c] = obv + kStepH;
        const double bp = loss_fn();
        b[c] = obv - kStepH;
        const double bm = loss_fn();
        b[c] = obv;
        ref_db[c] = (bp - bm) / (2.0 * kStepH);
    }
    check_grad_vec("ln_bwd.dx", got_dx, ref_dx, ix);
    check_grad_vec("ln_bwd.dgamma", got_dg, ref_dg, ig);
    check_grad_vec("ln_bwd.dbeta", got_db, ref_db, ig);

    // Check add_dx = true
    h2d(a.at<float>(odx), dx_init);
    hydra3::kernels::launch_ln_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(ox),
        a.at<float>(og),
        a.at<float>(om),
        a.at<float>(orst),
        a.at<float>(odx),
        a.at<float>(odg),
        a.at<float>(odb),
        rows,
        W,
        true,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "ln_bwd add sync");
    const auto got_dx_add = d2h(a.at<float>(odx), rows * W);
    std::vector<double> ref_dx_add(rows * W);
    for (std::size_t i = 0; i < rows * W; ++i) {
        ref_dx_add[i] = static_cast<double>(dx_init[i]) + ref_dx[i];
    }
    check_grad_vec("ln_bwd.dx_add", got_dx_add, ref_dx_add, ix);
}

// 2. cat2_ln_bwd
void test_cat2_ln_bwd(std::mt19937_64& rng) {
    std::printf("Test 2: cat2_ln_bwd_fp32\n");
    constexpr int rows = 3;
    constexpr int H = 128;
    constexpr int W = 2 * H;
    const auto l_f = make_rand(rng, rows * H);
    const auto r_f = make_rand(rng, rows * H);
    const auto g_f = make_rand(rng, W, 0.5f, 1.5f);
    const auto b_f = make_rand(rng, W);
    const auto dy_f = make_rand(rng, rows * W);

    std::vector<double> lv(l_f.begin(), l_f.end()), rv(r_f.begin(), r_f.end());
    std::vector<double> gv(g_f.begin(), g_f.end()), bv(b_f.begin(), b_f.end());
    std::vector<double> dy(dy_f.begin(), dy_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (int c = 0; c < H; ++c) {
                mean += lv[static_cast<std::size_t>(r * H + c)] +
                    rv[static_cast<std::size_t>(r * H + c)];
            }
            mean /= static_cast<double>(W);
            double var = 0.0;
            for (int c = 0; c < H; ++c) {
                const double d0 = lv[static_cast<std::size_t>(r * H + c)] - mean;
                const double d1 = rv[static_cast<std::size_t>(r * H + c)] - mean;
                var += d0 * d0 + d1 * d1;
            }
            var /= static_cast<double>(W);
            const double rstd = 1.0 / std::sqrt(var + 1e-5);
            for (int c = 0; c < H; ++c) {
                const double y0 = (lv[static_cast<std::size_t>(r * H + c)] - mean) * rstd *
                        gv[static_cast<std::size_t>(c)] +
                    bv[static_cast<std::size_t>(c)];
                const double y1 = (rv[static_cast<std::size_t>(r * H + c)] - mean) * rstd *
                        gv[static_cast<std::size_t>(H + c)] +
                    bv[static_cast<std::size_t>(H + c)];
                L += y0 * dy[static_cast<std::size_t>(r * W + c)] +
                    y1 * dy[static_cast<std::size_t>(r * W + H + c)];
            }
        }
        return L;
    };

    hydra3::ArenaPlanner pl;
    const auto ol = pl.reserve<float>(rows * H);
    const auto orr = pl.reserve<float>(rows * H);
    const auto og = pl.reserve<float>(W);
    const auto ob = pl.reserve<float>(W);
    const auto oy = pl.reserve<float>(rows * W);
    const auto om = pl.reserve<float>(rows);
    const auto orst = pl.reserve<float>(rows);
    const auto ody = pl.reserve<float>(rows * W);
    const auto odl = pl.reserve<float>(rows * H);
    const auto odr = pl.reserve<float>(rows * H);
    const auto odg = pl.reserve<float>(W);
    const auto odb = pl.reserve<float>(W);
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(ol), l_f);
    h2d(a.at<float>(orr), r_f);
    h2d(a.at<float>(og), g_f);
    h2d(a.at<float>(ob), b_f);
    h2d(a.at<float>(ody), dy_f);
    hydra3::kernels::launch_cat2_ln_fwd_fp32(
        a.at<float>(ol),
        a.at<float>(orr),
        a.at<float>(og),
        a.at<float>(ob),
        a.at<float>(oy),
        a.at<float>(om),
        a.at<float>(orst),
        rows,
        H,
        nullptr
    );
    hydra3::kernels::launch_cat2_ln_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(ol),
        a.at<float>(orr),
        a.at<float>(og),
        a.at<float>(om),
        a.at<float>(orst),
        a.at<float>(odl),
        a.at<float>(odr),
        a.at<float>(odg),
        a.at<float>(odb),
        rows,
        H,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "cat2_ln_bwd sync");

    const auto got_dl = d2h(a.at<float>(odl), rows * H);
    const auto got_dr = d2h(a.at<float>(odr), rows * H);
    const auto got_dg = d2h(a.at<float>(odg), W);
    const auto got_db = d2h(a.at<float>(odb), W);

    const auto ih = all_indices(rows * H);
    std::vector<double> ref_dl(ih.size()), ref_dr(ih.size());
    for (std::size_t i = 0; i < ih.size(); ++i) {
        const double o0 = lv[i];
        lv[i] = o0 + kStepH;
        const double lp = loss_fn();
        lv[i] = o0 - kStepH;
        const double lm = loss_fn();
        lv[i] = o0;
        ref_dl[i] = (lp - lm) / (2.0 * kStepH);

        const double o1 = rv[i];
        rv[i] = o1 + kStepH;
        const double rp = loss_fn();
        rv[i] = o1 - kStepH;
        const double rm = loss_fn();
        rv[i] = o1;
        ref_dr[i] = (rp - rm) / (2.0 * kStepH);
    }
    const auto iw = all_indices(W);
    std::vector<double> ref_dg(W), ref_db(W);
    for (std::size_t c = 0; c < W; ++c) {
        const double o0 = gv[c];
        gv[c] = o0 + kStepH;
        const double gp = loss_fn();
        gv[c] = o0 - kStepH;
        const double gm = loss_fn();
        gv[c] = o0;
        ref_dg[c] = (gp - gm) / (2.0 * kStepH);

        const double o1 = bv[c];
        bv[c] = o1 + kStepH;
        const double bp = loss_fn();
        bv[c] = o1 - kStepH;
        const double bm = loss_fn();
        bv[c] = o1;
        ref_db[c] = (bp - bm) / (2.0 * kStepH);
    }
    check_grad_vec("cat2_ln_bwd.d_left", got_dl, ref_dl, ih);
    check_grad_vec("cat2_ln_bwd.d_right", got_dr, ref_dr, ih);
    check_grad_vec("cat2_ln_bwd.dgamma", got_dg, ref_dg, iw);
    check_grad_vec("cat2_ln_bwd.dbeta", got_db, ref_db, iw);
}

// 3. gather_pair_ln_bwd
void test_gather_pair_ln_bwd(std::mt19937_64& rng) {
    std::printf("Test 3: gather_pair_ln_bwd_fp32\n");
    constexpr int B = 2;
    constexpr int S = 39;
    constexpr int W = 128;
    constexpr int idx0 = 38;
    constexpr int idx1 = 34;
    const auto enc_f = make_rand(rng, B * S * W);
    const auto g_f = make_rand(rng, 2 * W, 0.5f, 1.5f);
    const auto b_f = make_rand(rng, 2 * W);
    const auto dy_f = make_rand(rng, B * 2 * W);

    std::vector<double> enc(enc_f.begin(), enc_f.end());
    std::vector<double> gv(g_f.begin(), g_f.end()), bv(b_f.begin(), b_f.end());
    std::vector<double> dy(dy_f.begin(), dy_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int b = 0; b < B; ++b) {
            const std::size_t p0 = static_cast<std::size_t>((b * S + idx0) * W);
            const std::size_t p1 = static_cast<std::size_t>((b * S + idx1) * W);
            double mean = 0.0;
            for (int c = 0; c < W; ++c) {
                mean +=
                    enc[p0 + static_cast<std::size_t>(c)] + enc[p1 + static_cast<std::size_t>(c)];
            }
            mean /= static_cast<double>(2 * W);
            double var = 0.0;
            for (int c = 0; c < W; ++c) {
                const double d0 = enc[p0 + static_cast<std::size_t>(c)] - mean;
                const double d1 = enc[p1 + static_cast<std::size_t>(c)] - mean;
                var += d0 * d0 + d1 * d1;
            }
            var /= static_cast<double>(2 * W);
            const double rstd = 1.0 / std::sqrt(var + 1e-5);
            for (int c = 0; c < W; ++c) {
                const double y0 = (enc[p0 + static_cast<std::size_t>(c)] - mean) * rstd *
                        gv[static_cast<std::size_t>(c)] +
                    bv[static_cast<std::size_t>(c)];
                const double y1 = (enc[p1 + static_cast<std::size_t>(c)] - mean) * rstd *
                        gv[static_cast<std::size_t>(W + c)] +
                    bv[static_cast<std::size_t>(W + c)];
                L += y0 * dy[static_cast<std::size_t>(b * 2 * W + c)] +
                    y1 * dy[static_cast<std::size_t>(b * 2 * W + W + c)];
            }
        }
        return L;
    };

    hydra3::ArenaPlanner pl;
    const auto oe = pl.reserve<float>(B * S * W);
    const auto og = pl.reserve<float>(2 * W);
    const auto ob = pl.reserve<float>(2 * W);
    const auto oy = pl.reserve<float>(B * 2 * W);
    const auto om = pl.reserve<float>(B);
    const auto orst = pl.reserve<float>(B);
    const auto ody = pl.reserve<float>(B * 2 * W);
    const auto ode = pl.reserve<float>(B * S * W);
    const auto odg = pl.reserve<float>(2 * W);
    const auto odb = pl.reserve<float>(2 * W);
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(oe), enc_f);
    h2d(a.at<float>(og), g_f);
    h2d(a.at<float>(ob), b_f);
    h2d(a.at<float>(ody), dy_f);
    hydra3::kernels::launch_gather_pair_ln_fwd_fp32(
        a.at<float>(oe),
        a.at<float>(og),
        a.at<float>(ob),
        a.at<float>(oy),
        a.at<float>(om),
        a.at<float>(orst),
        B,
        S,
        idx0,
        idx1,
        W,
        nullptr
    );
    hydra3::kernels::launch_gather_pair_ln_bwd_fp32(
        a.at<float>(ody),
        a.at<float>(oe),
        a.at<float>(og),
        a.at<float>(om),
        a.at<float>(orst),
        a.at<float>(ode),
        a.at<float>(odg),
        a.at<float>(odb),
        B,
        S,
        idx0,
        idx1,
        W,
        false,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "gather_pair_ln_bwd sync");

    const auto got_de = d2h(a.at<float>(ode), B * S * W);
    const auto got_dg = d2h(a.at<float>(odg), 2 * W);
    const auto got_db = d2h(a.at<float>(odb), 2 * W);

    std::vector<std::size_t> active_idx;
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < W; ++c) {
            active_idx.push_back(static_cast<std::size_t>((b * S + idx0) * W + c));
            active_idx.push_back(static_cast<std::size_t>((b * S + idx1) * W + c));
        }
    }
    std::vector<double> ref_de(active_idx.size());
    for (std::size_t k = 0; k < active_idx.size(); ++k) {
        const double o = enc[active_idx[k]];
        enc[active_idx[k]] = o + kStepH;
        const double lp = loss_fn();
        enc[active_idx[k]] = o - kStepH;
        const double lm = loss_fn();
        enc[active_idx[k]] = o;
        ref_de[k] = (lp - lm) / (2.0 * kStepH);
    }
    const auto iw = all_indices(2 * W);
    std::vector<double> ref_dg(2 * W), ref_db(2 * W);
    for (std::size_t c = 0; c < 2 * W; ++c) {
        const double o0 = gv[c];
        gv[c] = o0 + kStepH;
        const double gp = loss_fn();
        gv[c] = o0 - kStepH;
        const double gm = loss_fn();
        gv[c] = o0;
        ref_dg[c] = (gp - gm) / (2.0 * kStepH);

        const double o1 = bv[c];
        bv[c] = o1 + kStepH;
        const double bp = loss_fn();
        bv[c] = o1 - kStepH;
        const double bm = loss_fn();
        bv[c] = o1;
        ref_db[c] = (bp - bm) / (2.0 * kStepH);
    }
    check_grad_vec("gather_pair_ln.d_enc", got_de, ref_de, active_idx);
    check_grad_vec("gather_pair_ln.dgamma", got_dg, ref_dg, iw);
    check_grad_vec("gather_pair_ln.dbeta", got_db, ref_db, iw);
}

// 4. role_table_bwd + dgelu_bgrad + bias_grad + dot1_bias_bwd
void test_elementwise_and_small_bwd(std::mt19937_64& rng) {
    std::printf("Test 4: role_table_bwd, dgelu_bgrad, bias_grad, dot1_bias_bwd\n");
    constexpr int B = 3;
    constexpr int W = 128;

    // 4a. role_table_bwd
    {
        const auto dy_f = make_rand(rng, B * 39 * W);
        std::vector<double> suit(3 * W, 0.0), rank(9 * W, 0.0), honor(7 * W, 0.0), seat(4 * W, 0.0),
            match(W, 0.0);
        auto loss_fn = [&]() {
            double L = 0.0;
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < 39; ++t) {
                    for (int c = 0; c < W; ++c) {
                        double rv = 0.0;
                        if (t < 27) {
                            rv = suit[static_cast<std::size_t>((t / 9) * W + c)] +
                                rank[static_cast<std::size_t>((t % 9) * W + c)];
                        } else if (t < 34) {
                            rv = honor[static_cast<std::size_t>((t - 27) * W + c)];
                        } else if (t < 38) {
                            rv = seat[static_cast<std::size_t>((t - 34) * W + c)];
                        } else {
                            rv = match[static_cast<std::size_t>(c)];
                        }
                        L += rv *
                            static_cast<double>(
                                 dy_f[static_cast<std::size_t>((b * 39 + t) * W + c)]
                            );
                    }
                }
            }
            return L;
        };
        hydra3::ArenaPlanner pl;
        const auto ody = pl.reserve<float>(B * 39 * W);
        const auto os = pl.reserve<float>(3 * W);
        const auto ork = pl.reserve<float>(9 * W);
        const auto oh = pl.reserve<float>(7 * W);
        const auto ose = pl.reserve<float>(4 * W);
        const auto om = pl.reserve<float>(W);
        hydra3::GpuArena a(pl.total_bytes(256U));
        a.zero_async(nullptr);
        h2d(a.at<float>(ody), dy_f);
        hydra3::kernels::launch_role_table_bwd_fp32(
            a.at<float>(ody),
            a.at<float>(os),
            a.at<float>(ork),
            a.at<float>(oh),
            a.at<float>(ose),
            a.at<float>(om),
            B,
            W,
            nullptr
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "role_table_bwd sync");

        auto chk = [&](const char* nm, std::vector<double>& param, const float* dptr) {
            const auto got = d2h(dptr, param.size());
            const auto idx = all_indices(param.size());
            std::vector<double> ref(idx.size());
            for (std::size_t i = 0; i < idx.size(); ++i) {
                param[i] = kStepH;
                const double lp = loss_fn();
                param[i] = -kStepH;
                const double lm = loss_fn();
                param[i] = 0.0;
                ref[i] = (lp - lm) / (2.0 * kStepH);
            }
            check_grad_vec(nm, got, ref, idx);
        };
        chk("role_bwd.suit", suit, a.at<float>(os));
        chk("role_bwd.rank", rank, a.at<float>(ork));
        chk("role_bwd.honor", honor, a.at<float>(oh));
        chk("role_bwd.seat", seat, a.at<float>(ose));
        chk("role_bwd.match", match, a.at<float>(om));
    }

    // 4b. dgelu_bgrad + bias_grad
    {
        constexpr int rows = 5;
        const auto pre_f = make_rand(rng, rows * W, -2.0f, 2.0f);
        const auto dy_f = make_rand(rng, rows * W);
        std::vector<double> pre(pre_f.begin(), pre_f.end()), bias(W, 0.0);
        auto loss_fn = [&]() {
            double L = 0.0;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < W; ++c) {
                    const std::size_t i = static_cast<std::size_t>(r * W + c);
                    L += exact_gelu_f64(pre[i] + bias[static_cast<std::size_t>(c)]) *
                        static_cast<double>(dy_f[i]);
                }
            }
            return L;
        };
        hydra3::ArenaPlanner pl;
        const auto op = pl.reserve<float>(rows * W);
        const auto ody = pl.reserve<float>(rows * W);
        const auto odz = pl.reserve<float>(rows * W);
        const auto odb = pl.reserve<float>(W);
        const auto odb2 = pl.reserve<float>(W);
        hydra3::GpuArena a(pl.total_bytes(256U));
        a.zero_async(nullptr);
        h2d(a.at<float>(op), pre_f);
        h2d(a.at<float>(ody), dy_f);
        hydra3::kernels::launch_dgelu_bgrad_fp32(
            a.at<float>(ody),
            a.at<float>(op),
            a.at<float>(odz),
            a.at<float>(odb),
            rows,
            W,
            nullptr
        );
        hydra3::kernels::launch_bias_grad_fp32(
            a.at<float>(odz),
            a.at<float>(odb2),
            rows,
            W,
            nullptr
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "dgelu/bias sync");

        const auto got_dz = d2h(a.at<float>(odz), rows * W);
        const auto got_db = d2h(a.at<float>(odb), W);
        const auto got_db2 = d2h(a.at<float>(odb2), W);
        const auto ix = all_indices(rows * W);
        std::vector<double> ref_dz(ix.size());
        for (std::size_t i = 0; i < ix.size(); ++i) {
            const double o = pre[i];
            pre[i] = o + kStepH;
            const double lp = loss_fn();
            pre[i] = o - kStepH;
            const double lm = loss_fn();
            pre[i] = o;
            ref_dz[i] = (lp - lm) / (2.0 * kStepH);
        }
        const auto ib = all_indices(W);
        std::vector<double> ref_db(W);
        for (std::size_t c = 0; c < W; ++c) {
            bias[c] = kStepH;
            const double lp = loss_fn();
            bias[c] = -kStepH;
            const double lm = loss_fn();
            bias[c] = 0.0;
            ref_db[c] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec("dgelu_bgrad.dz", got_dz, ref_dz, ix);
        check_grad_vec("dgelu_bgrad.dbias", got_db, ref_db, ib);
        check_grad_vec("bias_grad.dbias", got_db2, ref_db, ib);
    }

    // 4c. dot1_bias_bwd
    {
        constexpr int rows = 5;
        const auto x_f = make_rand(rng, rows * W);
        const auto w_f = make_rand(rng, W);
        const auto dy_f = make_rand(rng, rows);
        std::vector<double> xv(x_f.begin(), x_f.end()), wv(w_f.begin(), w_f.end());
        double bv = 0.13;
        auto loss_fn = [&]() {
            double L = 0.0;
            for (int r = 0; r < rows; ++r) {
                double s = bv;
                for (int c = 0; c < W; ++c) {
                    s += xv[static_cast<std::size_t>(r * W + c)] * wv[static_cast<std::size_t>(c)];
                }
                L += s * static_cast<double>(dy_f[static_cast<std::size_t>(r)]);
            }
            return L;
        };
        hydra3::ArenaPlanner pl;
        const auto ox = pl.reserve<float>(rows * W);
        const auto ow = pl.reserve<float>(W);
        const auto ody = pl.reserve<float>(rows);
        const auto odx = pl.reserve<float>(rows * W);
        const auto odw = pl.reserve<float>(W);
        const auto odb = pl.reserve<float>(1U);
        hydra3::GpuArena a(pl.total_bytes(256U));
        a.zero_async(nullptr);
        h2d(a.at<float>(ox), x_f);
        h2d(a.at<float>(ow), w_f);
        h2d(a.at<float>(ody), dy_f);
        hydra3::kernels::launch_dot1_bias_bwd_fp32(
            a.at<float>(ody),
            a.at<float>(ox),
            a.at<float>(ow),
            a.at<float>(odx),
            a.at<float>(odw),
            a.at<float>(odb),
            rows,
            W,
            nullptr
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "dot1_bwd sync");

        const auto got_dx = d2h(a.at<float>(odx), rows * W);
        const auto got_dw = d2h(a.at<float>(odw), W);
        const auto got_db = d2h(a.at<float>(odb), 1U);
        const auto ix = all_indices(rows * W);
        std::vector<double> ref_dx(ix.size());
        for (std::size_t i = 0; i < ix.size(); ++i) {
            const double o = xv[i];
            xv[i] = o + kStepH;
            const double lp = loss_fn();
            xv[i] = o - kStepH;
            const double lm = loss_fn();
            xv[i] = o;
            ref_dx[i] = (lp - lm) / (2.0 * kStepH);
        }
        const auto iw = all_indices(W);
        std::vector<double> ref_dw(W);
        for (std::size_t c = 0; c < W; ++c) {
            const double o = wv[c];
            wv[c] = o + kStepH;
            const double lp = loss_fn();
            wv[c] = o - kStepH;
            const double lm = loss_fn();
            wv[c] = o;
            ref_dw[c] = (lp - lm) / (2.0 * kStepH);
        }
        bv += kStepH;
        const double bp = loss_fn();
        bv -= 2.0 * kStepH;
        const double bm = loss_fn();
        std::vector<double> ref_db{(bp - bm) / (2.0 * kStepH)};
        check_grad_vec("dot1_bwd.dx", got_dx, ref_dx, ix);
        check_grad_vec("dot1_bwd.dw", got_dw, ref_dw, iw);
        check_grad_vec("dot1_bwd.db", got_db, ref_db, {0U});
    }
}

}  // namespace hydra3::test_gc
