#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace {

int g_failures = 0;
constexpr double kStepH = 1e-5;
constexpr double kGradTol = 1e-6;

std::vector<float> make_rand(
    std::mt19937_64& rng,
    std::size_t n,
    float lo = -0.8f,
    float hi = 0.8f
) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        hydra3::cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "gradcheck h2d"
        );
    }
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        hydra3::cuda_check(
            cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost),
            "gradcheck d2h"
        );
    }
    return out;
}

double exact_gelu_f64(double x) {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
}

bool check_grad_vec(
    const char* name,
    const std::vector<float>& got,
    const std::vector<double>& ref,
    const std::vector<std::size_t>& indices
) {
    double max_err = 0.0;
    double max_ratio = 0.0;
    std::size_t worst_idx = 0U;
    double worst_got = 0.0;
    double worst_ref = 0.0;
    for (std::size_t k = 0; k < indices.size(); ++k) {
        const std::size_t idx = indices[k];
        const double g = static_cast<double>(got[idx]);
        const double r = ref[k];
        const double err = std::fabs(g - r);
        const double denom = 1.0 + std::fabs(r);
        const double ratio = err / denom;
        if (ratio > max_ratio || !std::isfinite(err)) {
            max_ratio = std::isfinite(err) ? ratio : 1e9;
            max_err = err;
            worst_idx = idx;
            worst_got = g;
            worst_ref = r;
        }
    }
    const bool ok = (max_ratio <= kGradTol);
    std::printf(
        "  [%s] %-26s checked=%zu max_err=%.2e max_rel=%.2e (idx=%zu got=%.7f fd=%.7f)\n",
        ok ? "PASS" : "FAIL",
        name,
        indices.size(),
        max_err,
        max_ratio,
        worst_idx,
        worst_got,
        worst_ref
    );
    if (!ok) {
        ++g_failures;
    }
    return ok;
}

std::vector<std::size_t> all_indices(std::size_t n) {
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    return idx;
}

std::vector<std::size_t> sample_indices(std::size_t n, std::size_t count, std::mt19937_64& rng) {
    if (n <= count) {
        return all_indices(n);
    }
    std::vector<std::size_t> out;
    out.reserve(count);
    std::uniform_int_distribution<std::size_t> dist(0U, n - 1U);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(dist(rng));
    }
    return out;
}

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

// 5. attn_bwd_qkv_fp32 (S=39, H=4, D=32)
void test_attn_bwd(std::mt19937_64& rng) {
    std::printf("Test 5: attn_bwd_qkv_fp32\n");
    constexpr int B = 1;
    constexpr int S = 39;
    constexpr int H = 4;
    constexpr int D = 32;
    constexpr int W = H * D;
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));

    const auto qkv_f = make_rand(rng, B * S * 3 * W, -0.5f, 0.5f);
    const auto dout_f = make_rand(rng, B * S * W, -0.5f, 0.5f);
    std::vector<double> qkv(qkv_f.begin(), qkv_f.end());
    std::vector<double> dout(dout_f.begin(), dout_f.end());

    // Head-isolated exact FP64 attention scalar loss for head h:
    auto head_loss = [&](int h) {
        double L = 0.0;
        const int ho = h * D;
        double scores[S];
        for (int i = 0; i < S; ++i) {
            double mx = -1e300;
            for (int j = 0; j < S; ++j) {
                double s = 0.0;
                const std::size_t qb = static_cast<std::size_t>(i * 3 * W + ho);
                const std::size_t kb = static_cast<std::size_t>(j * 3 * W + W + ho);
                for (int d = 0; d < D; ++d) {
                    s += qkv[qb + static_cast<std::size_t>(d)] *
                        qkv[kb + static_cast<std::size_t>(d)];
                }
                scores[j] = s * scale;
                mx = std::max(mx, scores[j]);
            }
            double sum_e = 0.0;
            for (int j = 0; j < S; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum_e += scores[j];
            }
            const double inv = 1.0 / sum_e;
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int j = 0; j < S; ++j) {
                    o += (scores[j] * inv) *
                        qkv[static_cast<std::size_t>(j * 3 * W + 2 * W + ho + d)];
                }
                L += o * dout[static_cast<std::size_t>(i * W + ho + d)];
            }
        }
        return L;
    };

    hydra3::ArenaPlanner pl;
    const auto oqkv = pl.reserve<float>(B * S * 3 * W);
    const auto oout = pl.reserve<float>(B * S * W);
    const auto olse = pl.reserve<float>(B * H * S);
    const auto odo = pl.reserve<float>(B * S * W);
    const auto odqkv = pl.reserve<float>(B * S * 3 * W);
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(oqkv), qkv_f);
    h2d(a.at<float>(odo), dout_f);
    hydra3::kernels::launch_attn_fwd_qkv_fp32(
        a.at<float>(oqkv),
        a.at<float>(oout),
        a.at<float>(olse),
        B,
        S,
        H,
        D,
        nullptr
    );
    hydra3::kernels::launch_attn_bwd_qkv_fp32(
        a.at<float>(oqkv),
        a.at<float>(odo),
        a.at<float>(olse),
        a.at<float>(odqkv),
        B,
        S,
        H,
        D,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "attn_bwd sync");

    const auto got = d2h(a.at<float>(odqkv), B * S * 3 * W);

    // Check 256 random indices that span all three Q, K, and V components and all
    // four heads.
    const auto idx = sample_indices(B * S * 3 * W, 256U, rng);
    std::vector<double> ref(idx.size());
    for (std::size_t k = 0; k < idx.size(); ++k) {
        const std::size_t pos = idx[k];
        const int col_in_3w = static_cast<int>(pos % static_cast<std::size_t>(3 * W));
        const int col_in_w = col_in_3w % W;
        const int h = col_in_w / D;
        const double orig = qkv[pos];
        qkv[pos] = orig + kStepH;
        const double lp = head_loss(h);
        qkv[pos] = orig - kStepH;
        const double lm = head_loss(h);
        qkv[pos] = orig;
        ref[k] = (lp - lm) / (2.0 * kStepH);
    }
    check_grad_vec("attn_bwd.dqkv", got, ref, idx);
}

// 6. fused_desc_edit_bwd_fp32 (both edit and plain)
void test_fused_desc_edit_bwd(std::mt19937_64& rng, bool is_edit) {
    std::printf("Test 6 (%s): fused_desc_edit_bwd_fp32\n", is_edit ? "edit" : "plain");
    constexpr int B = 2;
    constexpr int W = 128;
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // Build rich ragged descriptors exercising pass (null seat/prim), discard (1 rem),
    // chi (2 distinct rem), pon (2 dup rem), daiminkan (3 dup rem), ankan (4 dup rem).
    const std::vector<std::uint8_t> h_lc{3U, 4U};
    const std::vector<std::uint32_t> h_off{0U, 3U};
    const int N = 7;
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(N * hydra3::kActionWidth), -1);
    auto set_row = [&](int r,
                       int kind,
                       int src,
                       int pri,
                       int pri_red,
                       int drawn,
                       int riichi,
                       int r0,
                       int r1,
                       int r2,
                       int r3,
                       int rr0,
                       int rr1,
                       int rr2,
                       int rr3,
                       int claim) {
        std::int8_t* p = h_desc.data() + static_cast<std::size_t>(r * hydra3::kActionWidth);
        p[0] = static_cast<std::int8_t>(r);
        p[1] = static_cast<std::int8_t>(kind);
        p[2] = static_cast<std::int8_t>(src);
        p[3] = static_cast<std::int8_t>(pri);
        p[4] = static_cast<std::int8_t>(pri_red);
        p[5] = static_cast<std::int8_t>(drawn);
        p[6] = static_cast<std::int8_t>(riichi);
        p[7] = static_cast<std::int8_t>(r0);
        p[8] = static_cast<std::int8_t>(r1);
        p[9] = static_cast<std::int8_t>(r2);
        p[10] = static_cast<std::int8_t>(r3);
        p[11] = static_cast<std::int8_t>(rr0);
        p[12] = static_cast<std::int8_t>(rr1);
        p[13] = static_cast<std::int8_t>(rr2);
        p[14] = static_cast<std::int8_t>(rr3);
        p[15] = static_cast<std::int8_t>(claim);
    };
    set_row(0, 0, 4, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0);  // pass (null seat & prim)
    set_row(1, 3, 4, 4, 1, 1, 1, 4, -1, -1, -1, 1, 0, 0, 0, 0);  // riichi red discard
    set_row(2, 5, 2, 13, 0, 0, 0, 13, 13, -1, -1, 1, 0, 0, 0, 1);  // pon (2 dup)
    set_row(3, 4, 3, 12, 0, 0, 0, 13, 14, -1, -1, 1, 0, 0, 0, 1);  // chi (2 distinct)
    set_row(4, 6, 1, 22, 1, 0, 0, 22, 22, 22, -1, 1, 0, 0, 0, 1);  // daiminkan (3 dup)
    set_row(5, 7, 4, 30, 0, 0, 0, 30, 30, 30, 30, 0, 0, 0, 0, 0);  // ankan (4 dup)
    set_row(6, 8, 4, 1, 0, 0, 0, 1, -1, -1, -1, 0, 0, 0, 0, 0);  // kakan

    std::vector<float> tok_f(
        static_cast<std::size_t>(B * hydra3::kTokenCount * hydra3::kTokenWidth),
        0.0f
    );
    for (int b = 0; b < B; ++b) {
        for (int f = 0; f < hydra3::kTileFaces; ++f) {
            const std::size_t base =
                static_cast<std::size_t>((b * hydra3::kTokenCount + f) * hydra3::kTokenWidth);
            tok_f[base + 0U] = static_cast<float>((f + b) % 4 + 1);
            tok_f[base + 1U] = ((f % 3) == 0) ? 1.0f : 0.0f;
        }
    }

    const auto kind_f = make_rand(rng, hydra3::kActionKindCount * W);
    const auto seat_f = make_rand(rng, B * hydra3::kSeatTokens * W);
    const auto ns_f = make_rand(rng, W);
    const auto tile_f =
        make_rand(rng, static_cast<std::size_t>(B * hydra3::kTileFaces * tile_cols));
    const auto np_f = make_rand(rng, W);
    const auto glob_f = make_rand(rng, B * W);
    const auto scal_f = make_rand(rng, 14 * W);
    const auto wc_f = make_rand(rng, W);
    const auto wr_f = make_rand(rng, W);
    const auto be_f = make_rand(rng, W);
    const auto d_dh_f = make_rand(rng, N * W);
    const auto d_del_f = make_rand(rng, N * W);

    std::vector<double> kind(kind_f.begin(), kind_f.end());
    std::vector<double> seat(seat_f.begin(), seat_f.end());
    std::vector<double> ns(ns_f.begin(), ns_f.end());
    std::vector<double> tile(tile_f.begin(), tile_f.end());
    std::vector<double> np(np_f.begin(), np_f.end());
    std::vector<double> glob(glob_f.begin(), glob_f.end());
    std::vector<double> scal(scal_f.begin(), scal_f.end());
    std::vector<double> wc(wc_f.begin(), wc_f.end());
    std::vector<double> wr(wr_f.begin(), wr_f.end());
    std::vector<double> be(be_f.begin(), be_f.end());

    auto loss_fn = [&]() {
        double L = 0.0;
        for (int b = 0; b < B; ++b) {
            const int off = static_cast<int>(h_off[static_cast<std::size_t>(b)]);
            const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
            for (int k = 0; k < lc; ++k) {
                const int r = off + k;
                const std::int8_t* d =
                    h_desc.data() + static_cast<std::size_t>(r * hydra3::kActionWidth);
                const int kd = static_cast<int>(d[1]);
                const int src = static_cast<int>(d[2]);
                const bool src_ok = (src >= 0 && src < hydra3::kSeatTokens);
                const int pri = static_cast<int>(d[3]);
                const bool pri_ok = (pri >= 0 && pri < hydra3::kTileFaces);
                const bool pri_red = pri_ok && (d[4] > 0);
                const bool drawn = (d[5] > 0);
                const bool riichi = (d[6] > 0);
                const bool claim = (d[15] > 0);
                int rem[4], rem_red[4];
                bool rem_ok[4];
                for (int j = 0; j < 4; ++j) {
                    const int rr = static_cast<int>(d[7 + j]);
                    rem_ok[j] = (rr >= 0 && rr < hydra3::kTileFaces);
                    rem[j] = rem_ok[j] ? rr : 0;
                    rem_red[j] = (rem_ok[j] && d[11 + j] > 0) ? 1 : 0;
                }
                for (int c = 0; c < W; ++c) {
                    double acc = glob[static_cast<std::size_t>(b * W + c)] +
                        kind[static_cast<std::size_t>(kd * W + c)];
                    acc += src_ok ? seat[static_cast<std::size_t>((b * 4 + src) * W + c)]
                                  : ns[static_cast<std::size_t>(c)];
                    acc += pri_ok ? tile[static_cast<std::size_t>(
                                        (b * hydra3::kTileFaces + pri) * tile_cols + c
                                    )]
                                  : np[static_cast<std::size_t>(c)];
                    for (int j = 0; j < 4; ++j) {
                        if (rem_ok[j]) {
                            acc += tile[static_cast<std::size_t>(
                                (b * hydra3::kTileFaces + rem[j]) * tile_cols + W + c
                            )];
                        }
                    }
                    if (pri_red)
                        acc += scal[static_cast<std::size_t>(0 * W + c)];
                    if (drawn)
                        acc += scal[static_cast<std::size_t>(1 * W + c)];
                    if (riichi)
                        acc += scal[static_cast<std::size_t>(2 * W + c)];
                    if (claim)
                        acc += scal[static_cast<std::size_t>(3 * W + c)];
                    if (src_ok)
                        acc += scal[static_cast<std::size_t>(4 * W + c)];
                    if (pri_ok)
                        acc += scal[static_cast<std::size_t>(5 * W + c)];
                    for (int j = 0; j < 4; ++j) {
                        if (rem_ok[j])
                            acc += scal[static_cast<std::size_t>((6 + j) * W + c)];
                        if (rem_red[j])
                            acc += scal[static_cast<std::size_t>((10 + j) * W + c)];
                    }
                    L += exact_gelu_f64(acc) *
                        static_cast<double>(d_dh_f[static_cast<std::size_t>(r * W + c)]);

                    if (is_edit) {
                        double d_edit = 0.0;
                        for (int i = 0; i < 4; ++i) {
                            if (!rem_ok[i])
                                continue;
                            const int f = rem[i];
                            bool dup = false;
                            for (int j = 0; j < i; ++j) {
                                if (rem_ok[j] && rem[j] == f)
                                    dup = true;
                            }
                            if (dup)
                                continue;
                            int rc = 0, rr = 0;
                            for (int j = i; j < 4; ++j) {
                                if (rem_ok[j] && rem[j] == f) {
                                    ++rc;
                                    rr += rem_red[j];
                                }
                            }
                            const std::size_t tb = static_cast<std::size_t>(
                                (b * hydra3::kTokenCount + f) * hydra3::kTokenWidth
                            );
                            const double bc = std::clamp(static_cast<double>(tok_f[tb]), 0.0, 4.0);
                            const double br =
                                std::clamp(static_cast<double>(tok_f[tb + 1U]), 0.0, 1.0);
                            const double ac = std::clamp(bc - static_cast<double>(rc), 0.0, 4.0);
                            const double ar = std::clamp(br - static_cast<double>(rr), 0.0, 1.0);
                            const double base =
                                tile[static_cast<std::size_t>(
                                    (b * hydra3::kTileFaces + f) * tile_cols + 2 * W + c
                                )] +
                                be[static_cast<std::size_t>(c)];
                            d_edit += exact_gelu_f64(
                                          base + ac * wc[static_cast<std::size_t>(c)] +
                                          ar * wr[static_cast<std::size_t>(c)]
                                      ) -
                                exact_gelu_f64(
                                          base + bc * wc[static_cast<std::size_t>(c)] +
                                          br * wr[static_cast<std::size_t>(c)]
                                );
                        }
                        L += d_edit *
                            static_cast<double>(d_del_f[static_cast<std::size_t>(r * W + c)]);
                    }
                }
            }
        }
        return L;
    };

    hydra3::ArenaPlanner pl;
    const auto odesc = pl.reserve<std::int8_t>(h_desc.size());
    const auto ooff = pl.reserve<std::uint32_t>(h_off.size());
    const auto olc = pl.reserve<std::uint8_t>(h_lc.size());
    const auto otok = pl.reserve<float>(tok_f.size());
    const auto okind = pl.reserve<float>(kind_f.size());
    const auto oseat = pl.reserve<float>(seat_f.size());
    const auto ons = pl.reserve<float>(ns_f.size());
    const auto otile = pl.reserve<float>(tile_f.size());
    const auto onp = pl.reserve<float>(np_f.size());
    const auto oglob = pl.reserve<float>(glob_f.size());
    const auto oscal = pl.reserve<float>(scal_f.size());
    const auto owc = pl.reserve<float>(wc_f.size());
    const auto owr = pl.reserve<float>(wr_f.size());
    const auto obe = pl.reserve<float>(be_f.size());
    const auto odpre = pl.reserve<float>(N * W);
    const auto odhid = pl.reserve<float>(N * W);
    const auto odelh = pl.reserve<float>(N * W);
    const auto oddh = pl.reserve<float>(N * W);
    const auto oddel = pl.reserve<float>(N * W);
    const auto odtile = pl.reserve<float>(tile_f.size());
    const auto odseat = pl.reserve<float>(seat_f.size());
    const auto odglob = pl.reserve<float>(glob_f.size());
    const auto odkind = pl.reserve<float>(kind_f.size());
    const auto odns = pl.reserve<float>(ns_f.size());
    const auto odnp = pl.reserve<float>(np_f.size());
    const auto odscal = pl.reserve<float>(scal_f.size());
    const auto odwc = pl.reserve<float>(wc_f.size());
    const auto odwr = pl.reserve<float>(wr_f.size());
    const auto odbe = pl.reserve<float>(be_f.size());
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<std::int8_t>(odesc), h_desc);
    h2d(a.at<std::uint32_t>(ooff), h_off);
    h2d(a.at<std::uint8_t>(olc), h_lc);
    h2d(a.at<float>(otok), tok_f);
    h2d(a.at<float>(okind), kind_f);
    h2d(a.at<float>(oseat), seat_f);
    h2d(a.at<float>(ons), ns_f);
    h2d(a.at<float>(otile), tile_f);
    h2d(a.at<float>(onp), np_f);
    h2d(a.at<float>(oglob), glob_f);
    h2d(a.at<float>(oscal), scal_f);
    h2d(a.at<float>(owc), wc_f);
    h2d(a.at<float>(owr), wr_f);
    h2d(a.at<float>(obe), be_f);
    h2d(a.at<float>(oddh), d_dh_f);
    h2d(a.at<float>(oddel), d_del_f);

    hydra3::kernels::launch_fused_desc_edit_fwd_fp32(
        a.at<std::int8_t>(odesc),
        a.at<std::uint32_t>(ooff),
        a.at<std::uint8_t>(olc),
        a.at<float>(otok),
        a.at<float>(okind),
        a.at<float>(oseat),
        a.at<float>(ons),
        a.at<float>(otile),
        a.at<float>(onp),
        a.at<float>(oglob),
        a.at<float>(oscal),
        a.at<float>(owc),
        a.at<float>(owr),
        a.at<float>(obe),
        a.at<float>(odpre),
        a.at<float>(odhid),
        a.at<float>(odelh),
        is_edit,
        B,
        W,
        nullptr
    );

    hydra3::kernels::PackedScorerGradsF32 sg{};
    sg.d_kind_table = a.at<float>(odkind);
    sg.d_null_seat_proj = a.at<float>(odns);
    sg.d_null_prim = a.at<float>(odnp);
    sg.d_w_scal_t = a.at<float>(odscal);
    sg.d_w_count = a.at<float>(odwc);
    sg.d_w_red = a.at<float>(odwr);
    sg.d_b_edit = a.at<float>(odbe);

    hydra3::kernels::launch_fused_desc_edit_bwd_fp32(
        a.at<std::int8_t>(odesc),
        a.at<std::uint32_t>(ooff),
        a.at<std::uint8_t>(olc),
        a.at<float>(otok),
        a.at<float>(otile),
        a.at<float>(owc),
        a.at<float>(owr),
        a.at<float>(obe),
        a.at<float>(odpre),
        a.at<float>(oddh),
        a.at<float>(oddel),
        a.at<float>(odtile),
        a.at<float>(odseat),
        a.at<float>(odglob),
        sg,
        is_edit,
        B,
        W,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "fused_desc_edit_bwd sync");

    auto chk = [&](const char* nm, std::vector<double>& param, const float* dptr, std::size_t n) {
        const auto got = d2h(dptr, param.size());
        const auto idx = sample_indices(param.size(), n, rng);
        std::vector<double> ref(idx.size());
        for (std::size_t k = 0; k < idx.size(); ++k) {
            const std::size_t p = idx[k];
            const double orig = param[p];
            param[p] = orig + kStepH;
            const double lp = loss_fn();
            param[p] = orig - kStepH;
            const double lm = loss_fn();
            param[p] = orig;
            ref[k] = (lp - lm) / (2.0 * kStepH);
        }
        check_grad_vec(nm, got, ref, idx);
    };

    chk("desc_bwd.d_tile_all", tile, a.at<float>(odtile), 256U);
    chk("desc_bwd.d_seat_proj", seat, a.at<float>(odseat), 128U);
    chk("desc_bwd.d_global_term", glob, a.at<float>(odglob), 128U);
    chk("desc_bwd.d_kind_table", kind, a.at<float>(odkind), 128U);
    chk("desc_bwd.d_null_seat", ns, a.at<float>(odns), 64U);
    chk("desc_bwd.d_null_prim", np, a.at<float>(odnp), 64U);
    chk("desc_bwd.d_w_scal_t", scal, a.at<float>(odscal), 128U);
    if (is_edit) {
        chk("desc_bwd.d_w_count", wc, a.at<float>(odwc), 64U);
        chk("desc_bwd.d_w_red", wr, a.at<float>(odwr), 64U);
        chk("desc_bwd.d_b_edit", be, a.at<float>(odbe), 64U);
    }
}

// 7. ppo_or_bc_loss_bwd (both PPO and BC)
void test_ppo_bc_loss_bwd(std::mt19937_64& rng, bool bc_mode) {
    std::printf("Test 7 (%s): ppo_or_bc_loss_bwd\n", bc_mode ? "BC" : "PPO");
    constexpr int B = 6;
    // Row 0 is forced, with a legal count of one. Rows 1 through 5 are active,
    // with varied advantage and ratio signs, including clipped and unclipped rows.
    const std::vector<std::uint8_t> h_lc{1U, 4U, 5U, 3U, 6U, 2U};
    std::vector<std::uint32_t> h_off(B);
    int N = 0;
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(N);
        N += static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
    }
    const std::vector<std::uint8_t> h_ch{0U, 2U, 0U, 1U, 4U, 1U};
    const auto logits_f = make_rand(rng, static_cast<std::size_t>(N), -1.5f, 1.5f);
    const auto val_f = make_rand(rng, B, -1.0f, 1.0f);
    const std::vector<float> tgt_f{1.5f, -1.5f, 0.5f, -0.5f, 1.5f, -0.5f};
    const std::vector<float> old_val_f{0.2f, 0.3f, -0.4f, 0.8f, -0.1f, 0.1f};
    // Craft old_logp so some rows clip above 1.2, some below 0.8, and some stay unclipped.
    const std::vector<float> old_lp_f{-0.5f, -1.8f, -0.4f, -1.2f, -3.5f, -0.7f};

    constexpr float clip = 0.2f;
    constexpr float vcoef = 0.5f;
    constexpr float ecoef = 0.01f;

    std::vector<double> z(logits_f.begin(), logits_f.end());
    std::vector<double> v(val_f.begin(), val_f.end());

    auto loss_fn = [&]() {
        int rows = 0;
        for (int b = 0; b < B; ++b) {
            if (h_lc[static_cast<std::size_t>(b)] > 1U)
                ++rows;
        }
        double total = 0.0;
        for (int b = 0; b < B; ++b) {
            const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
            const int off = static_cast<int>(h_off[static_cast<std::size_t>(b)]);
            const int ch = static_cast<int>(h_ch[static_cast<std::size_t>(b)]);
            double mx = -1e300;
            for (int k = 0; k < lc; ++k) {
                mx = std::max(mx, z[static_cast<std::size_t>(off + k)]);
            }
            double sum_e = 0.0;
            for (int k = 0; k < lc; ++k) {
                sum_e += std::exp(z[static_cast<std::size_t>(off + k)] - mx);
            }
            const double lse = mx + std::log(sum_e);
            const double lp_c = z[static_cast<std::size_t>(off + ch)] - lse;
            double H = 0.0;
            for (int k = 0; k < lc; ++k) {
                const double lp = z[static_cast<std::size_t>(off + k)] - lse;
                const double p = std::exp(lp);
                H -= p * lp;
            }
            if (bc_mode) {
                if (lc > 1 && rows > 0) {
                    total += (-lp_c) / static_cast<double>(rows);
                }
            } else {
                const double diff = v[static_cast<std::size_t>(b)] -
                    static_cast<double>(tgt_f[static_cast<std::size_t>(b)]);
                total += static_cast<double>(vcoef) * (0.5 * diff * diff) / static_cast<double>(B);
                if (lc > 1 && rows > 0) {
                    const double adv = static_cast<double>(tgt_f[static_cast<std::size_t>(b)]) -
                        static_cast<double>(old_val_f[static_cast<std::size_t>(b)]);
                    const double lr =
                        lp_c - static_cast<double>(old_lp_f[static_cast<std::size_t>(b)]);
                    const double ratio = std::exp(std::min(lr, 20.0));
                    const double clipped = std::clamp(
                        ratio,
                        1.0 - static_cast<double>(clip),
                        1.0 + static_cast<double>(clip)
                    );
                    const double pol = -std::min(ratio * adv, clipped * adv);
                    total += (pol - static_cast<double>(ecoef) * H) / static_cast<double>(rows);
                }
            }
        }
        return total;
    };

    hydra3::ArenaPlanner pl;
    const auto oz = pl.reserve<float>(static_cast<std::size_t>(N));
    const auto ov = pl.reserve<float>(B);
    const auto ooff = pl.reserve<std::uint32_t>(B);
    const auto olc = pl.reserve<std::uint8_t>(B);
    const auto och = pl.reserve<std::uint8_t>(B);
    const auto otgt = pl.reserve<float>(B);
    const auto oolp = pl.reserve<float>(B);
    const auto oov = pl.reserve<float>(B);
    const auto odz = pl.reserve<float>(static_cast<std::size_t>(N));
    const auto odv = pl.reserve<float>(B);
    const auto omet = pl.reserve<float>(6U);
    const auto oact = pl.reserve<std::uint32_t>(1U);
    hydra3::GpuArena a(pl.total_bytes(256U));
    a.zero_async(nullptr);

    h2d(a.at<float>(oz), logits_f);
    h2d(a.at<float>(ov), val_f);
    h2d(a.at<std::uint32_t>(ooff), h_off);
    h2d(a.at<std::uint8_t>(olc), h_lc);
    h2d(a.at<std::uint8_t>(och), h_ch);
    h2d(a.at<float>(otgt), tgt_f);
    h2d(a.at<float>(oolp), old_lp_f);
    h2d(a.at<float>(oov), old_val_f);

    hydra3::kernels::launch_ppo_or_bc_loss_bwd(
        a.at<float>(oz),
        bc_mode ? nullptr : a.at<float>(ov),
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
        clip,
        vcoef,
        ecoef,
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "ppo_bc_loss sync");

    const auto got_dz = d2h(a.at<float>(odz), static_cast<std::size_t>(N));
    const auto got_dv = d2h(a.at<float>(odv), B);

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
    const auto iv = all_indices(B);
    std::vector<double> ref_dv(B);
    for (std::size_t i = 0; i < B; ++i) {
        const double o = v[i];
        v[i] = o + kStepH;
        const double lp = loss_fn();
        v[i] = o - kStepH;
        const double lm = loss_fn();
        v[i] = o;
        ref_dv[i] = (lp - lm) / (2.0 * kStepH);
    }
    check_grad_vec(bc_mode ? "bc_loss.d_logits" : "ppo_loss.d_logits", got_dz, ref_dz, iz);
    check_grad_vec(bc_mode ? "bc_loss.d_value" : "ppo_loss.d_value", got_dv, ref_dv, iv);
}

}  // namespace

int main() {
    try {
        std::mt19937_64 rng(0xC0FFEE12345ULL);
        test_ln_bwd(rng);
        test_cat2_ln_bwd(rng);
        test_gather_pair_ln_bwd(rng);
        test_elementwise_and_small_bwd(rng);
        test_attn_bwd(rng);
        test_fused_desc_edit_bwd(rng, true);
        test_fused_desc_edit_bwd(rng, false);
        test_ppo_bc_loss_bwd(rng, false);
        test_ppo_bc_loss_bwd(rng, true);

        if (g_failures == 0) {
            std::printf("OK: hydra3_gradcheck passed (0 failures)\n");
            return 0;
        }
        std::printf("FAIL: hydra3_gradcheck had %d failures\n", g_failures);
        return 1;
    } catch (const std::exception& ex) {
        std::printf("EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
