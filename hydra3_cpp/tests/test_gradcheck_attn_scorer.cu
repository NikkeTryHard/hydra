#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "test_gradcheck_common.hpp"

namespace hydra3::test_gc {

int g_failures = 0;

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

// 7. ppo_or_bc_loss_bwd (PPO, pure BC, and BC+critic)
void test_ppo_bc_loss_bwd(std::mt19937_64& rng, bool bc_mode, bool train_value_in_bc) {
    std::printf(
        "Test 7 (%s): ppo_or_bc_loss_bwd\n",
        bc_mode ? (train_value_in_bc ? "BC+critic" : "BC") : "PPO"
    );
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
                if (train_value_in_bc) {
                    const double diff = v[static_cast<std::size_t>(b)] -
                        static_cast<double>(tgt_f[static_cast<std::size_t>(b)]);
                    total +=
                        static_cast<double>(vcoef) * (0.5 * diff * diff) / static_cast<double>(B);
                }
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
                    double surr = std::min(ratio * adv, clipped * adv);
                    constexpr double kDualClip = 3.0;
                    if (adv < 0.0 && ratio > kDualClip) {
                        surr = std::max(surr, kDualClip * adv);
                    }
                    const double pol = -surr;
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
    const auto omet = pl.reserve<float>(hydra3::slot_idx(hydra3::LossMetricSlot::Count));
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
        (!bc_mode || train_value_in_bc) ? a.at<float>(ov) : nullptr,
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

}  // namespace hydra3::test_gc

int main() {
    try {
        std::mt19937_64 rng(0xC0FFEE12345ULL);
        hydra3::test_gc::test_ln_bwd(rng);
        hydra3::test_gc::test_cat2_ln_bwd(rng);
        hydra3::test_gc::test_gather_pair_ln_bwd(rng);
        hydra3::test_gc::test_elementwise_and_small_bwd(rng);
        hydra3::test_gc::test_attn_bwd(rng);
        hydra3::test_gc::test_fused_desc_edit_bwd(rng, true);
        hydra3::test_gc::test_fused_desc_edit_bwd(rng, false);
        hydra3::test_gc::test_ppo_bc_loss_bwd(rng, false);
        hydra3::test_gc::test_ppo_bc_loss_bwd(rng, true, false);
        hydra3::test_gc::test_ppo_bc_loss_bwd(rng, true, true);
        hydra3::test_gc::run_v7_gradchecks(rng);

        if (hydra3::test_gc::g_failures == 0) {
            std::printf("OK: hydra3_gradcheck passed (0 failures)\n");
            return 0;
        }
        std::printf("FAIL: hydra3_gradcheck had %d failures\n", hydra3::test_gc::g_failures);
        return 1;
    } catch (const std::exception& ex) {
        std::printf("EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
