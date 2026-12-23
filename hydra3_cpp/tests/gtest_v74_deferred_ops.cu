#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "hydra3/v72/v74_deferred_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using Sz = std::size_t;
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using namespace hydra3::v72;

template <typename T>
class DevBuf {
public:
    explicit DevBuf(Sz count) : n_(count) {
        if (count > 0U) {
            EXPECT_EQ(cudaMalloc(&ptr_, count * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(ptr_, 0, count * sizeof(T)), cudaSuccess);
        }
    }

    ~DevBuf() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        ASSERT_EQ(h.size(), n_);
        if (n_ > 0U) {
            ASSERT_EQ(
                cudaMemcpy(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> out(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(out.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return out;
    }

    void zero() {
        if (n_ > 0U) {
            ASSERT_EQ(cudaMemset(ptr_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    T* get() const noexcept {
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
    Sz n_ = 0U;
};

double cpu_draw_cv37_loss(
    const std::vector<float>& d_hat,
    const std::vector<std::int8_t>& obs,
    const std::vector<U8>& u37,
    const std::vector<U8>& draw_seat,
    const std::vector<U8>& draw_valid,
    const std::vector<float>& target,
    int batch,
    float weight,
    float loss_scale,
    float huber_delta,
    float gauge_weight
) {
    double total = 0.0;
    const double sc = static_cast<double>(weight) * static_cast<double>(loss_scale);
    for (int b = 0; b < batch; ++b) {
        const Sz bs = static_cast<Sz>(b);
        double u_sum = 0.0;
        for (int t = 0; t < kV74DrawCvTiles; ++t) {
            u_sum += static_cast<double>(u37[bs * 37U + static_cast<Sz>(t)]);
        }
        const int ob = static_cast<int>(obs[bs]);
        const int st = static_cast<int>(draw_seat[bs]);
        if (draw_valid[bs] == 0U || !(u_sum > 0.5) || ob < 0 || ob >= 37 || st < 0 || st >= 4) {
            continue;
        }
        double mean4[4] = {0.0, 0.0, 0.0, 0.0};
        for (int t = 0; t < kV74DrawCvTiles; ++t) {
            const double pt = static_cast<double>(u37[bs * 37U + static_cast<Sz>(t)]) / u_sum;
            const Sz base = (bs * 37U + static_cast<Sz>(t)) * 4U;
            for (int r = 0; r < 4; ++r) {
                mean4[r] += pt * static_cast<double>(d_hat[base + static_cast<Sz>(r)]);
            }
        }
        double l_main = 0.0;
        double l_gauge = 0.0;
        const Sz obs_base = (bs * 37U + static_cast<Sz>(ob)) * 4U;
        for (int r = 0; r < 4; ++r) {
            const Sz rs = static_cast<Sz>(r);
            const double d_obs = static_cast<double>(d_hat[obs_base + rs]);
            const double e = (d_obs - mean4[r]) - static_cast<double>(target[bs * 4U + rs]);
            if (huber_delta > 0.0F) {
                const double dd = static_cast<double>(huber_delta);
                const double ae = std::abs(e);
                l_main += (ae <= dd) ? (0.5 * e * e) : (dd * (ae - 0.5 * dd));
            } else {
                l_main += 0.5 * e * e;
            }
            l_gauge += 0.5 * mean4[r] * mean4[r];
        }
        total += sc * (0.25 * l_main + static_cast<double>(gauge_weight) * 0.25 * l_gauge);
    }
    return total;
}

TEST(V74DeferredOps, Vr3OppCv4CatZeroMeanActingSeatZeroAndTrustClamp) {
    constexpr int kT = 10;
    constexpr int kB = 9;  // Non-multiple of 8 verifies warp-uniform shuffle safety.
    constexpr int kActions = 4;
    constexpr int kStep = 6;
    const Sz tb = static_cast<Sz>(kT) * static_cast<Sz>(kB);

    std::mt19937 rng(7401);
    std::uniform_real_distribution<float> ud(-1.5F, 1.5F);
    std::vector<U8> actor_seat(tb, 0U);
    std::vector<U8> cat_win(tb, 0U);
    for (int t = 0; t < kT; ++t) {
        for (int g = 0; g < kB; ++g) {
            const Sz idx = static_cast<Sz>(t) * static_cast<Sz>(kB) + static_cast<Sz>(g);
            actor_seat[idx] = static_cast<U8>((t + g) & 3);
            cat_win[idx] = static_cast<U8>((t * 3 + g) & 3);
        }
    }

    const float pi_old[kActions] = {0.10F, 0.45F, 0.30F, 0.15F};
    std::vector<float> q_all(static_cast<Sz>(kB) * kActions * 4U, 0.0F);
    std::vector<float> v_exp_k(static_cast<Sz>(kB) * 4U, 0.0F);
    for (int g = 0; g < kB; ++g) {
        for (int r = 0; r < 4; ++r) {
            float ve = 0.0F;
            for (int a = 0; a < kActions; ++a) {
                const float qv = ud(rng);
                const Sz q_idx =
                    (static_cast<Sz>(g) * kActions + static_cast<Sz>(a)) * 4U + static_cast<Sz>(r);
                q_all[q_idx] = qv;
                ve += pi_old[a] * qv;
            }
            v_exp_k[static_cast<Sz>(g) * 4U + static_cast<Sz>(r)] = ve;
        }
    }

    DevBuf<U8> d_seat(tb);
    DevBuf<U8> d_cat(tb);
    DevBuf<float> d_vexp(tb * 4U);
    DevBuf<float> d_qch(tb * 4U);
    DevBuf<float> d_adv(tb);
    DevBuf<float> d_tr(tb * 4U);
    d_seat.upload(actor_seat);
    d_cat.upload(cat_win);

    std::vector<double> exp_adv(tb, 0.0);
    std::vector<double> exp_tr(tb * 4U, 0.0);
    double max_abs_single = 0.0;
    for (int a_idx = 0; a_idx < kActions; ++a_idx) {
        std::vector<float> v_exp_tb(tb * 4U, 0.0F);
        std::vector<float> q_ch_tb(tb * 4U, 0.0F);
        for (int g = 0; g < kB; ++g) {
            const Sz idx = static_cast<Sz>(kStep) * static_cast<Sz>(kB) + static_cast<Sz>(g);
            const Sz q_base = (static_cast<Sz>(g) * kActions + static_cast<Sz>(a_idx)) * 4U;
            for (Sz r = 0U; r < 4U; ++r) {
                v_exp_tb[idx * 4U + r] = v_exp_k[static_cast<Sz>(g) * 4U + r];
                q_ch_tb[idx * 4U + r] = q_all[q_base + r];
            }
        }
        d_vexp.upload(v_exp_tb);
        d_qch.upload(q_ch_tb);
        d_adv.zero();
        d_tr.zero();

        Vr3OppCv4CatArgs args{};
        args.actor_seat_tb = d_seat.get();
        args.cat_win_tb = d_cat.get();
        args.v_exp4_rel_tb = d_vexp.get();
        args.q_chosen4_rel_tb = d_qch.get();
        args.adv_io_tb = d_adv.get();
        args.opp_trace_out_tb4 = d_tr.get();
        args.horizon = kT;
        args.games = kB;
        args.gae_lambda = 0.96F;
        args.gamma_chance = 0.85F;
        args.w_opp_cat4[0] = 0.7F;
        args.w_opp_cat4[1] = 1.5F;  // Trust-region clamped to 1.0.
        args.w_opp_cat4[2] = -0.4F;  // Trust-region clamped to 0.0.
        args.w_opp_cat4[3] = 0.5F;
        launch_v74_vr3_opp_cv_4cat(args, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_adv = d_adv.download();
        const auto h_tr = d_tr.download();
        for (int g = 0; g < kB; ++g) {
            const Sz idx = static_cast<Sz>(kStep) * static_cast<Sz>(kB) + static_cast<Sz>(g);
            EXPECT_FLOAT_EQ(h_adv[idx], 0.0F);
            for (Sz c = 0U; c < 4U; ++c) {
                EXPECT_FLOAT_EQ(h_tr[idx * 4U + c], 0.0F);
            }
        }
        for (Sz i = 0U; i < tb; ++i) {
            const float ref_a = 0.85F *
                (0.7F * h_tr[i * 4U + 0U] + 1.0F * h_tr[i * 4U + 1U] + 0.5F * h_tr[i * 4U + 3U]);
            EXPECT_NEAR(h_adv[i], ref_a, 1.0e-5F);
            max_abs_single = std::max(max_abs_single, std::abs(static_cast<double>(h_adv[i])));
            exp_adv[i] += static_cast<double>(pi_old[a_idx]) * static_cast<double>(h_adv[i]);
            for (Sz c = 0U; c < 4U; ++c) {
                exp_tr[i * 4U + c] +=
                    static_cast<double>(pi_old[a_idx]) * static_cast<double>(h_tr[i * 4U + c]);
            }
        }
    }
    EXPECT_GT(max_abs_single, 0.2);
    for (Sz i = 0U; i < tb; ++i) {
        EXPECT_NEAR(exp_adv[i], 0.0, 1.0e-5);
        for (Sz c = 0U; c < 4U; ++c) {
            EXPECT_NEAR(exp_tr[i * 4U + c], 0.0, 1.0e-5);
        }
    }
}

TEST(V74DeferredOps, DrawCv37ZeroMeanSplitAndGaugeInvariance) {
    constexpr int kB = 24;
    std::mt19937 rng(7402);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    std::uniform_int_distribution<int> u_cnt(0, 4);

    std::vector<float> d_hat(static_cast<Sz>(kB) * 37U * 4U);
    for (float& v : d_hat) {
        v = nd(rng);
    }
    std::vector<U8> u37(static_cast<Sz>(kB) * 37U, 0U);
    for (int b = 0; b < kB - 2; ++b) {
        for (int t = 0; t < 37; ++t) {
            u37[static_cast<Sz>(b) * 37U + static_cast<Sz>(t)] = static_cast<U8>(u_cnt(rng));
        }
    }
    // Row kB-2: empty wall; Row kB-1: draw_valid == 0 -> both emit exact 0.0.
    std::vector<U8> draw_seat(static_cast<Sz>(kB));
    std::vector<U8> actor_seat(static_cast<Sz>(kB));
    std::vector<U8> draw_valid(static_cast<Sz>(kB), 1U);
    draw_valid[static_cast<Sz>(kB - 1)] = 0U;
    for (int b = 0; b < kB; ++b) {
        draw_seat[static_cast<Sz>(b)] = static_cast<U8>(b & 3);
        actor_seat[static_cast<Sz>(b)] = static_cast<U8>((b + 1) & 3);
    }

    DevBuf<float> d_dhat(d_hat.size());
    DevBuf<std::int8_t> d_obs(static_cast<Sz>(kB));
    DevBuf<U8> d_u37(u37.size());
    DevBuf<U8> d_dseat(static_cast<Sz>(kB));
    DevBuf<U8> d_aseat(static_cast<Sz>(kB));
    DevBuf<U8> d_valid(static_cast<Sz>(kB));
    DevBuf<float> d_delta(static_cast<Sz>(kB) * 4U);
    DevBuf<float> d_split(static_cast<Sz>(kB) * 8U);
    d_dhat.upload(d_hat);
    d_u37.upload(u37);
    d_dseat.upload(draw_seat);
    d_aseat.upload(actor_seat);
    d_valid.upload(draw_valid);

    std::vector<double> exp_delta(static_cast<Sz>(kB) * 4U, 0.0);
    std::vector<double> exp_own(static_cast<Sz>(kB) * 4U, 0.0);
    std::vector<double> exp_opp(static_cast<Sz>(kB) * 4U, 0.0);
    for (int tile = 0; tile < 37; ++tile) {
        d_obs.upload(std::vector<std::int8_t>(static_cast<Sz>(kB), static_cast<std::int8_t>(tile)));
        Vr3DrawCv37TraceArgs ta{};
        ta.d_hat_b37_4 = d_dhat.get();
        ta.obs_tile37_b = d_obs.get();
        ta.u37_b37 = d_u37.get();
        ta.draw_seat_b = d_dseat.get();
        ta.draw_valid_b = d_valid.get();
        ta.actor_seat_b = d_aseat.get();
        ta.delta_out_b4 = d_delta.get();
        ta.split_own_opp_out_b4x2 = d_split.get();
        ta.batch = kB;
        launch_v74_draw_cv37_trace(ta, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_delta = d_delta.download();
        const auto h_split = d_split.download();
        for (int b = 0; b < kB; ++b) {
            const Sz bs = static_cast<Sz>(b);
            double u_sum = 0.0;
            for (int t = 0; t < 37; ++t) {
                u_sum += static_cast<double>(u37[bs * 37U + static_cast<Sz>(t)]);
            }
            if (b >= kB - 2) {
                for (Sz s = 0U; s < 4U; ++s) {
                    EXPECT_FLOAT_EQ(h_delta[bs * 4U + s], 0.0F);
                    EXPECT_FLOAT_EQ(h_split[(bs * 4U + s) * 2U + 0U], 0.0F);
                    EXPECT_FLOAT_EQ(h_split[(bs * 4U + s) * 2U + 1U], 0.0F);
                }
                continue;
            }
            const double pt = static_cast<double>(u37[bs * 37U + static_cast<Sz>(tile)]) / u_sum;
            for (int s = 0; s < 4; ++s) {
                const Sz ss = static_cast<Sz>(s);
                const float dv = h_delta[bs * 4U + ss];
                const float own_v = h_split[(bs * 4U + ss) * 2U + 0U];
                const float opp_v = h_split[(bs * 4U + ss) * 2U + 1U];
                EXPECT_FLOAT_EQ(own_v, (s == static_cast<int>(draw_seat[bs])) ? dv : 0.0F);
                EXPECT_FLOAT_EQ(opp_v, (s == static_cast<int>(draw_seat[bs])) ? 0.0F : dv);
                exp_delta[bs * 4U + ss] += pt * static_cast<double>(dv);
                exp_own[bs * 4U + ss] += pt * static_cast<double>(own_v);
                exp_opp[bs * 4U + ss] += pt * static_cast<double>(opp_v);
            }
        }
    }
    for (Sz i = 0U; i < exp_delta.size(); ++i) {
        EXPECT_NEAR(exp_delta[i], 0.0, 1.0e-5);
        EXPECT_NEAR(exp_own[i], 0.0, 1.0e-5);
        EXPECT_NEAR(exp_opp[i], 0.0, 1.0e-5);
    }
}

TEST(V74DeferredOps, DrawCv37LossBwdExactFdGradcheckMseAndHuber) {
    constexpr int kB = 6;
    std::mt19937 rng(7403);
    std::normal_distribution<float> nd(0.0F, 1.2F);
    std::uniform_int_distribution<int> u_cnt(1, 4);

    std::vector<float> d_hat(static_cast<Sz>(kB) * 37U * 4U);
    std::vector<float> target(static_cast<Sz>(kB) * 4U);
    std::vector<U8> u37(static_cast<Sz>(kB) * 37U);
    for (float& v : d_hat) {
        v = nd(rng);
    }
    for (float& v : target) {
        v = nd(rng);
    }
    for (U8& v : u37) {
        v = static_cast<U8>(u_cnt(rng));
    }
    const std::vector<std::int8_t> obs = {0, 13, 31, 32, 36, 5};
    const std::vector<U8> draw_seat = {0U, 1U, 2U, 3U, 1U, 2U};
    const std::vector<U8> draw_valid = {1U, 1U, 1U, 1U, 1U, 0U};  // Row 5 invalid -> exact 0 grad.

    DevBuf<float> d_dhat(d_hat.size());
    DevBuf<std::int8_t> d_obs(obs.size());
    DevBuf<U8> d_u37(u37.size());
    DevBuf<U8> d_seat(draw_seat.size());
    DevBuf<U8> d_valid(draw_valid.size());
    DevBuf<float> d_tgt(target.size());
    DevBuf<float> d_grad(d_hat.size());
    DevBuf<float> d_loss2(2U);
    d_dhat.upload(d_hat);
    d_obs.upload(obs);
    d_u37.upload(u37);
    d_seat.upload(draw_seat);
    d_valid.upload(draw_valid);
    d_tgt.upload(target);

    for (const float hdelta : {0.0F, 0.35F}) {
        const float gw = (hdelta > 0.0F) ? 0.15F : 0.0F;
        d_loss2.zero();
        Vr3DrawCv37LossBwdArgs ba{};
        ba.d_hat_b37_4 = d_dhat.get();
        ba.obs_tile37_b = d_obs.get();
        ba.u37_b37 = d_u37.get();
        ba.draw_seat_b = d_seat.get();
        ba.draw_valid_b = d_valid.get();
        ba.target_dv4_b4 = d_tgt.get();
        ba.d_d_hat_out = d_grad.get();
        ba.loss_out2 = d_loss2.get();
        ba.batch = kB;
        ba.weight = 0.75F;
        ba.loss_scale = 0.2F;
        ba.huber_delta = hdelta;
        ba.gauge_weight = gw;
        launch_v74_draw_cv37_loss_bwd(ba, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_grad = d_grad.download();
        const auto h_loss2 = d_loss2.download();
        const double ref_loss = cpu_draw_cv37_loss(
            d_hat,
            obs,
            u37,
            draw_seat,
            draw_valid,
            target,
            kB,
            ba.weight,
            ba.loss_scale,
            hdelta,
            gw
        );
        EXPECT_NEAR(static_cast<double>(h_loss2[0]), ref_loss, 1.0e-5);
        EXPECT_FLOAT_EQ(h_loss2[1], 5.0F);
        for (Sz t = 0U; t < 37U; ++t) {
            for (Sz r = 0U; r < 4U; ++r) {
                EXPECT_FLOAT_EQ(h_grad[(5U * 37U + t) * 4U + r], 0.0F);
            }
        }
        if (gw == 0.0F) {
            for (Sz b = 0U; b < 5U; ++b) {
                for (Sz r = 0U; r < 4U; ++r) {
                    double gsum = 0.0;
                    for (Sz t = 0U; t < 37U; ++t) {
                        gsum += static_cast<double>(h_grad[(b * 37U + t) * 4U + r]);
                    }
                    EXPECT_NEAR(gsum, 0.0, 1.0e-5);
                }
            }
        }
        constexpr float kEps = 1.0e-3F;
        for (int b = 0; b < 5; ++b) {
            for (const int t : {0, 13, 31, 32, 36}) {
                for (int r = 0; r < 4; ++r) {
                    const Sz idx =
                        (static_cast<Sz>(b) * 37U + static_cast<Sz>(t)) * 4U + static_cast<Sz>(r);
                    std::vector<float> p = d_hat;
                    std::vector<float> m = d_hat;
                    p[idx] += kEps;
                    m[idx] -= kEps;
                    const double lp = cpu_draw_cv37_loss(
                        p,
                        obs,
                        u37,
                        draw_seat,
                        draw_valid,
                        target,
                        kB,
                        ba.weight,
                        ba.loss_scale,
                        hdelta,
                        gw
                    );
                    const double lm = cpu_draw_cv37_loss(
                        m,
                        obs,
                        u37,
                        draw_seat,
                        draw_valid,
                        target,
                        kB,
                        ba.weight,
                        ba.loss_scale,
                        hdelta,
                        gw
                    );
                    EXPECT_NEAR(
                        static_cast<double>(h_grad[idx]),
                        (lp - lm) / (2.0 * static_cast<double>(kEps)),
                        2.0e-4
                    );
                }
            }
        }
    }
}

TEST(V74DeferredOps, AivatOosRidgeShrinkageClampAndZeroRankSafety) {
    constexpr int kN = 2048;
    constexpr int kC = 35;  // 28 AIVAT + 1 ImagDeal + 4 Opp4Cat + 2 DrawCV-37.
    std::mt19937 rng(7404);
    std::normal_distribution<float> nd(0.0F, 1.0F);

    std::vector<float> x(static_cast<Sz>(kN) * kC);
    std::vector<float> y_sig(static_cast<Sz>(kN), 0.0F);
    std::vector<float> y_noise(static_cast<Sz>(kN), 0.0F);
    std::vector<float> w_true(kC, 0.0F);
    w_true[0] = 2.2F;
    w_true[15] = -1.4F;
    w_true[28] = 0.85F;
    w_true[29] = -1.7F;  // Opp col -> clamped to 0.0.
    w_true[30] = 2.5F;  // Opp col -> clamped to 1.0.
    w_true[31] = 0.45F;  // Opp col in [0, 1].
    w_true[33] = -1.1F;  // DrawCV-37 col allowed in [-4, 4].

    for (int i = 0; i < kN; ++i) {
        double dot = 0.0;
        for (int c = 0; c < kC; ++c) {
            const float xv = nd(rng) * ((c == 15) ? 0.005F : 1.0F);  // 40,000x variance ratio.
            x[static_cast<Sz>(i) * kC + static_cast<Sz>(c)] = xv;
            dot += static_cast<double>(xv) * static_cast<double>(w_true[static_cast<Sz>(c)]);
        }
        y_sig[static_cast<Sz>(i)] = static_cast<float>(-dot) + 0.02F * nd(rng);
        y_noise[static_cast<Sz>(i)] = nd(rng);
    }

    std::vector<float> w_sig(kC, 0.0F);
    std::vector<float> w_raw(kC, 0.0F);
    Vr3AivatOosRidgeArgs args{};
    args.samples_x = x.data();
    args.samples_y = y_sig.data();
    args.num_samples = kN;
    args.num_channels = kC;
    args.num_folds = 4;
    args.w_out = w_sig.data();
    args.w_raw_out = w_raw.data();
    args.opp_col_begin = 29;
    args.opp_col_end = 33;

    const Vr3AivatOosRidgeResult r_sig = solve_v74_aivat_oos_ridge_host(args);
    EXPECT_EQ(r_sig.active_channels, kC);
    EXPECT_GT(r_sig.gamma_oos, 0.90F);
    EXPECT_LE(r_sig.gamma_oos, 1.0F);
    EXPECT_FLOAT_EQ(w_raw[29], 0.0F);
    EXPECT_FLOAT_EQ(w_raw[30], 1.0F);
    EXPECT_NEAR(w_raw[0], 2.2F, 0.08F);
    EXPECT_NEAR(w_raw[15], -1.4F, 0.15F);
    EXPECT_NEAR(w_raw[31], 0.45F, 0.08F);
    EXPECT_NEAR(w_raw[33], -1.1F, 0.08F);

    // Pure-noise shrinkage: for K=35 folds, single-draw Std(-cov_oos/var_oos) = 1/sqrt(4K/3) ~ 0.15
    // (independent of N), so verify both mean gamma_oos across 8 noise draws <= 0.15 and tiny w_l2.
    double noise_gamma_sum = 0.0;
    for (int trial = 0; trial < 8; ++trial) {
        for (int i = 0; i < kN; ++i) {
            y_noise[static_cast<Sz>(i)] = nd(rng);
        }
        std::vector<float> w_noise(kC, 0.0F);
        Vr3AivatOosRidgeArgs noise_args = args;
        noise_args.samples_y = y_noise.data();
        noise_args.w_out = w_noise.data();
        noise_args.w_raw_out = nullptr;
        const Vr3AivatOosRidgeResult r_noise = solve_v74_aivat_oos_ridge_host(noise_args);
        EXPECT_LE(r_noise.gamma_oos, 0.55F);
        EXPECT_LE(r_noise.w_l2, 0.25F);
        noise_gamma_sum += static_cast<double>(r_noise.gamma_oos);
    }
    EXPECT_LE(noise_gamma_sum / 8.0, 0.15);

    // Inverted lagged weights (single-fold OOS check): must clamp gamma_oos to exact 0.0.
    std::vector<float> w_inv(kC, 0.0F);
    for (int c = 0; c < kC; ++c) {
        w_inv[static_cast<Sz>(c)] = -w_raw[static_cast<Sz>(c)];
    }
    std::vector<float> w_inv_out(kC, 9.0F);
    Vr3AivatOosRidgeArgs inv_args = args;
    inv_args.num_folds = 1;
    inv_args.w_lag_prev = w_inv.data();
    inv_args.w_out = w_inv_out.data();
    inv_args.w_raw_out = nullptr;
    const Vr3AivatOosRidgeResult r_inv = solve_v74_aivat_oos_ridge_host(inv_args);
    EXPECT_FLOAT_EQ(r_inv.gamma_oos, 0.0F);
    EXPECT_FLOAT_EQ(r_inv.w_l2, 0.0F);

    std::vector<double> zero_g(64U, 0.0);
    std::vector<double> zero_b(16U, 0.0);
    std::vector<double> zero_n(4U, 100.0);
    std::vector<float> w_zero(4U, 9.0F);
    Vr3AivatOosRidgeArgs z_args{};
    z_args.fold_xtx = zero_g.data();
    z_args.fold_xty = zero_b.data();
    z_args.fold_cnt = zero_n.data();
    z_args.num_channels = 4;
    z_args.num_folds = 4;
    z_args.w_out = w_zero.data();
    const Vr3AivatOosRidgeResult r_zero = solve_v74_aivat_oos_ridge_host(z_args);
    EXPECT_EQ(r_zero.active_channels, 0);
    EXPECT_FLOAT_EQ(r_zero.gamma_oos, 0.0F);
    EXPECT_FLOAT_EQ(r_zero.w_l2, 0.0F);
    for (float v : w_zero) {
        EXPECT_FLOAT_EQ(v, 0.0F);
    }
    zero_g[0] = std::numeric_limits<double>::quiet_NaN();
    const Vr3AivatOosRidgeResult r_nan = solve_v74_aivat_oos_ridge_host(z_args);
    EXPECT_EQ(r_nan.active_channels, 0);
    EXPECT_TRUE(std::isfinite(r_nan.w_l2));
}

TEST(V74DeferredOps, D3OorasuCaptureAndProbabilisticResetInvariants) {
    constexpr int kGames = 64;
    constexpr int kCap = 16;  // < kGames to verify chunked race-free capture.
    D3OorasuArchive ar = v74_d3_archive_alloc(kCap, true);
    ASSERT_NE(ar.d_states, nullptr);

    std::vector<mahcu::State> h_states(kGames);
    std::vector<std::int32_t> h_prof(static_cast<Sz>(kGames) * 4U, 0);
    std::vector<U8> h_kd(kGames, 1U);
    std::vector<U8> h_td(kGames, 0U);
    for (int g = 0; g < kGames; ++g) {
        const Sz gs = static_cast<Sz>(g);
        mahcu::reset_state(h_states[gs]);
        if (g < 24) {
            h_states[gs].round.round = static_cast<mahcu::i8>(g % 6);
        } else if (g < 48) {
            h_states[gs].round.round = static_cast<mahcu::i8>(6 + (g & 1));
            h_states[gs].round.score[0] = 300 + g;
        } else {
            h_states[gs].round.round = 7;
            h_states[gs].terminated = true;
            h_td[gs] = 1U;
        }
        for (int s = 0; s < 4; ++s) {
            h_prof[gs * 4U + static_cast<Sz>(s)] = (g + s) % 5;
        }
    }

    DevBuf<mahcu::State> d_states(kGames);
    DevBuf<std::int32_t> d_prof(static_cast<Sz>(kGames) * 4U);
    DevBuf<U8> d_kd(kGames);
    DevBuf<U8> d_td(kGames);
    d_states.upload(h_states);
    d_prof.upload(h_prof);
    d_kd.upload(h_kd);
    d_td.upload(h_td);

    D3CaptureS34Args cap_a{};
    cap_a.archive = ar;
    cap_a.live_states = d_states.get();
    cap_a.kyoku_done_mask = d_kd.get();
    cap_a.term_done_mask = d_td.get();
    cap_a.live_prof_id4_opt = d_prof.get();
    cap_a.games = kGames;
    launch_v74_d3_capture_s34(cap_a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    U32 h_cursor = 0U;
    ASSERT_EQ(
        cudaMemcpy(&h_cursor, ar.d_write_cursor, sizeof(U32), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    EXPECT_EQ(h_cursor, 24U);

    constexpr int kResetB = 256;
    std::vector<mahcu::State> r_states(kResetB);
    std::vector<U8> r_td(kResetB, 1U);
    std::vector<U8> r_ho(kResetB, 0U);
    for (int g = 0; g < kResetB; ++g) {
        const Sz gs = static_cast<Sz>(g);
        mahcu::reset_state(r_states[gs]);
        r_states[gs].round.round = 1;
        r_states[gs].round.score[0] = 250 + g;
        r_states[gs].players.hand[0][0] = 3;
        r_td[gs] = (g < 16) ? 0U : 1U;
        r_states[gs].terminated = (g >= 16);
        r_ho[gs] = ((g & 7) == 0) ? 1U : 0U;
    }

    DevBuf<mahcu::State> d_rst(kResetB);
    DevBuf<U8> d_rtd(kResetB);
    DevBuf<U8> d_rho(kResetB);
    DevBuf<U8> d_rflag(kResetB);
    DevBuf<std::int32_t> d_rprof(static_cast<Sz>(kResetB) * 4U);
    d_rst.upload(r_states);
    d_rtd.upload(r_td);
    d_rho.upload(r_ho);
    d_rprof.upload(std::vector<std::int32_t>(static_cast<Sz>(kResetB) * 4U, 99));

    D3ResetFinishedLanesArgs rst_a{};
    rst_a.archive = ar;
    rst_a.live_states = d_rst.get();
    rst_a.term_done_mask = d_rtd.get();
    rst_a.heldout_mask = d_rho.get();
    rst_a.live_prof_id4_opt = d_rprof.get();
    rst_a.was_reset_out_opt = d_rflag.get();
    rst_a.games = kResetB;
    rst_a.s34_reset_prob = 0.5F;
    rst_a.rng_seed = 0x74D32026ULL;
    rst_a.rng_step = 7ULL;
    rst_a.rng_stream_id = 1U;
    launch_v74_d3_reset_finished_lanes(rst_a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto out_states = d_rst.download();
    const auto out_flags = d_rflag.download();
    const auto out_prof = d_rprof.download();
    int elig = 0;
    int resets = 0;
    for (int g = 0; g < kResetB; ++g) {
        const Sz gs = static_cast<Sz>(g);
        if (g < 16 || (g & 7) == 0) {
            EXPECT_EQ(out_flags[gs], 0U);
            EXPECT_EQ(out_states[gs].round.round, 1);
            EXPECT_EQ(out_states[gs].round.score[0], 250 + g);
            EXPECT_EQ(out_states[gs].players.hand[0][0], 3);
            EXPECT_EQ(out_prof[gs * 4U], 99);
        } else {
            ++elig;
            if (out_flags[gs] != 0U) {
                ++resets;
                EXPECT_GE(static_cast<int>(out_states[gs].round.round), 6);
                EXPECT_FALSE(out_states[gs].terminated);
                EXPECT_GE(out_states[gs].round.score[0], 324);
                const int src_g = out_states[gs].round.score[0] - 300;
                EXPECT_EQ(out_prof[gs * 4U], src_g % 5);
            } else {
                EXPECT_EQ(out_states[gs].round.round, 1);
                EXPECT_TRUE(out_states[gs].terminated);
                EXPECT_EQ(out_prof[gs * 4U], 99);
            }
        }
    }
    const double emp_p = static_cast<double>(resets) / static_cast<double>(elig);
    EXPECT_GT(emp_p, 0.35);
    EXPECT_LT(emp_p, 0.65);
    v74_d3_archive_free(ar);
}

TEST(V74DeferredOps, A4MultiUtilityPayoffsAndStyleShapingBonusExact) {
    constexpr int kP = kV74NumUtilProfiles;
    const std::vector<U8> prof_ids = {0U, 1U, 2U, 3U, 4U, 5U};
    const std::vector<U8> ranks = {
        0U, 1U, 2U, 3U, 3U, 2U, 1U, 0U, 2U, 3U, 0U, 1U,
        1U, 0U, 3U, 2U, 0U, 2U, 3U, 1U, 3U, 1U, 0U, 2U,
    };
    DevBuf<U8> d_pid(kP);
    DevBuf<U8> d_rk(ranks.size());
    DevBuf<float> d_u4_lane(static_cast<Sz>(kP) * 4U);
    DevBuf<float> d_term(ranks.size());
    d_pid.upload(prof_ids);
    d_rk.upload(ranks);

    A4MultiUtilPayoffArgs mu_a{};
    mu_a.profile_id_in = d_pid.get();
    mu_a.term_rank4_abs_opt = d_rk.get();
    mu_a.u4_lane_out_b4 = d_u4_lane.get();
    mu_a.term_payoff_out_b4 = d_term.get();
    mu_a.games = kP;
    mu_a.uma_lambda = 9.0F;
    mu_a.per_seat = false;
    launch_v74_multi_util_payoffs(mu_a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto h_lane = d_u4_lane.download();
    const auto h_term = d_term.download();
    for (int p = 0; p < kP; ++p) {
        const V72PayoffVec ref =
            v74_util_profile_payoff(static_cast<V74UtilProfile>(p), mu_a.uma_lambda);
        for (Sz r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(h_lane[static_cast<Sz>(p) * 4U + r], ref.u[r], 1.0e-6F);
        }
        for (Sz s = 0U; s < 4U; ++s) {
            const int rk = static_cast<int>(ranks[static_cast<Sz>(p) * 4U + s]);
            EXPECT_NEAR(h_term[static_cast<Sz>(p) * 4U + s], ref.u[rk], 1.0e-6F);
        }
    }

    constexpr int kSampleB = 512;
    DevBuf<U8> d_spid(static_cast<Sz>(kSampleB) * 4U);
    A4MultiUtilPayoffArgs sp_a{};
    sp_a.profile_id_out = d_spid.get();
    sp_a.games = kSampleB;
    sp_a.profile_probs[static_cast<int>(V74UtilProfile::Arena)] = 0.50F;
    sp_a.profile_probs[static_cast<int>(V74UtilProfile::MiaiA)] = 0.30F;
    sp_a.profile_probs[static_cast<int>(V74UtilProfile::Avoid4)] = 0.20F;
    sp_a.rng_seed = 0xA42026ULL;
    sp_a.rng_step = 3ULL;
    launch_v74_multi_util_payoffs(sp_a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    int cnt[kV74NumUtilProfiles] = {};
    for (U8 pid : d_spid.download()) {
        ASSERT_LT(pid, static_cast<U8>(kV74NumUtilProfiles));
        ++cnt[pid];
    }
    const double n_tot = static_cast<double>(kSampleB * 4);
    EXPECT_NEAR(static_cast<double>(cnt[0]) / n_tot, 0.50, 0.04);
    EXPECT_NEAR(static_cast<double>(cnt[1]) / n_tot, 0.30, 0.04);
    EXPECT_NEAR(static_cast<double>(cnt[2]) / n_tot, 0.20, 0.04);
    EXPECT_EQ(cnt[3] + cnt[4] + cnt[5], 0);

    constexpr int kT = 4;
    constexpr int kB = 2;
    const Sz tb = static_cast<Sz>(kT) * static_cast<Sz>(kB);
    std::vector<U8> open_w(tb * 4U, 0U);
    std::vector<U8> dama_w(tb * 4U, 0U);
    std::vector<U8> rii_d(tb * 4U, 0U);
    open_w[(2U * kB + 0U) * 4U + 1U] = 1U;
    rii_d[(2U * kB + 0U) * 4U + 0U] = 1U;
    dama_w[(3U * kB + 1U) * 4U + 0U] = 1U;
    dama_w[(3U * kB + 1U) * 4U + 2U] = 1U;
    const std::vector<U8> a_seat = {0U, 0U, 1U, 1U, 0U, 2U, 2U, 3U};

    DevBuf<U8> d_ow(open_w.size());
    DevBuf<U8> d_dw(dama_w.size());
    DevBuf<U8> d_rd(rii_d.size());
    DevBuf<U8> d_as(a_seat.size());
    DevBuf<float> d_bon4(tb * 4U);
    DevBuf<float> d_tr(tb);
    DevBuf<float> d_adv(tb);
    d_ow.upload(open_w);
    d_dw.upload(dama_w);
    d_rd.upload(rii_d);
    d_as.upload(a_seat);
    d_adv.upload(std::vector<float>(tb, 1.0F));

    StyleShapingBonusArgs sb{};
    sb.open_win4_tb = d_ow.get();
    sb.dama_win4_tb = d_dw.get();
    sb.riichi_decl4_tb = d_rd.get();
    sb.actor_seat_tb = d_as.get();
    sb.bonus4_out_tb4 = d_bon4.get();
    sb.adv_bonus_out_tb = d_tr.get();
    sb.adv_io_tb = d_adv.get();
    sb.horizon = kT;
    sb.games = kB;
    sb.open_win_bonus = 0.12F;
    sb.dama_win_bonus = 0.09F;
    sb.riichi_penalty = 0.06F;
    sb.gae_lambda = 0.5F;
    launch_v74_style_shaping_bonus(sb, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto h_bon4 = d_bon4.download();
    const auto h_tr = d_tr.download();
    const auto h_adv = d_adv.download();
    for (Sz i = 0U; i < tb; ++i) {
        const float sum4 =
            h_bon4[i * 4U + 0U] + h_bon4[i * 4U + 1U] + h_bon4[i * 4U + 2U] + h_bon4[i * 4U + 3U];
        EXPECT_NEAR(sum4, 0.0F, 1.0e-6F);
        EXPECT_NEAR(h_adv[i], 1.0F + h_tr[i], 1.0e-6F);
    }
    EXPECT_NEAR(h_bon4[(2U * kB + 0U) * 4U + 0U], -0.10F, 1.0e-6F);
    EXPECT_NEAR(h_bon4[(2U * kB + 0U) * 4U + 1U], 0.14F, 1.0e-6F);
    EXPECT_NEAR(h_tr[2U * kB + 0U], -0.10F, 1.0e-6F);
    EXPECT_NEAR(h_tr[0U * kB + 0U], -0.05F, 1.0e-6F);
    EXPECT_NEAR(h_tr[1U * kB + 0U], 0.14F, 1.0e-6F);
    EXPECT_NEAR(h_bon4[(3U * kB + 1U) * 4U + 0U], 0.06F, 1.0e-6F);
    EXPECT_NEAR(h_bon4[(3U * kB + 1U) * 4U + 1U], -0.06F, 1.0e-6F);
    EXPECT_NEAR(h_tr[3U * kB + 1U], -0.06F, 1.0e-6F);
    EXPECT_NEAR(h_tr[2U * kB + 1U], 0.06F, 1.0e-6F);
}

TEST(V74DeferredOps, MahcuVr3Aivat28AndDrawCv37SmokeAndVgrpQuery) {
    constexpr int kB = 16;
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(ts.view, ecfg, kB, 74007ULL, false);
    batch.reset();

    // 1. Standalone GPU H3GRP2 Vgrp query (no weights loaded => Plackett-Luce exact fallback).
    mahcu::AivatV28Config cfg{};
    cfg.enable_v28 = true;
    DevBuf<mahcu::AivatV28VgrpQuery> d_q(2U);
    std::vector<mahcu::AivatV28VgrpQuery> h_q(2U);
    h_q[0].scores4_pts[0] = 35000;
    h_q[0].scores4_pts[1] = 25000;
    h_q[0].scores4_pts[2] = 22000;
    h_q[0].scores4_pts[3] = 18000;
    h_q[0].round = 6;
    h_q[1].scores4_pts[0] = 25000;
    h_q[1].scores4_pts[1] = 25000;
    h_q[1].scores4_pts[2] = 25000;
    h_q[1].scores4_pts[3] = 25000;
    h_q[1].round = 0;
    d_q.upload(h_q);
    DevBuf<float> d_u4(8U);
    mahcu::aivat_v28_eval_vgrp_batch_async(cfg, d_q.get(), 2, d_u4.get(), nullptr);

    // 2. AIVAT-28 extra-8 accumulation on live reset batch.
    DevBuf<mahcu::AivatV28LaneKey> d_keys(static_cast<Sz>(kB));
    mahcu::aivat_v28_sync_reset_lanes_async(batch, d_keys.get(), nullptr, nullptr);
    DevBuf<float> d_extra8(static_cast<Sz>(kB) * 4U * 8U);
    mahcu::AivatV28AccumExtra8Desc desc{};
    desc.config = cfg;
    desc.d_out = d_extra8.get();
    desc.d_lane_keys_opt = d_keys.get();
    desc.out_stride = mahcu::kAivatV28ExtraChannels;
    desc.out_channel_offset = 0;
    desc.num_seats = 4;
    desc.accumulate = false;
    mahcu::aivat_v28_accumulate_extra8_async(batch, desc, nullptr);

    // 3. DrawCV-37 physical unseen counts U_k[0..36] capture.
    DevBuf<U8> d_u37(static_cast<Sz>(kB) * 37U);
    DevBuf<std::int8_t> d_obs(static_cast<Sz>(kB));
    DevBuf<U8> d_new(static_cast<Sz>(kB));
    DevBuf<U8> d_seat(static_cast<Sz>(kB));
    DevBuf<U32> d_dkeys(static_cast<Sz>(kB));
    batch.sync_draw_cv37_keys_async(d_dkeys.get(), nullptr);
    mahcu::DrawCv37BatchOut draw_out{};
    draw_out.u37_u8 = d_u37.get();
    draw_out.obs_tile_i8 = d_obs.get();
    draw_out.is_new_draw_u8 = d_new.get();
    draw_out.draw_seat_u8 = d_seat.get();
    draw_out.last_draw_key_b_io = d_dkeys.get();
    draw_out.emit_draw_cv37 = true;
    batch.extract_draw_cv37_async(draw_out, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto h_u4 = d_u4.download();
    for (float v : h_u4) {
        EXPECT_TRUE(std::isfinite(v));
    }
    // Leader (35k) > 4th place (18k) in South-3.
    EXPECT_GT(h_u4[0], h_u4[3]);
    const auto h_extra8 = d_extra8.download();
    for (float v : h_extra8) {
        EXPECT_TRUE(std::isfinite(v));
    }
    const auto h_u37 = d_u37.download();
    const auto h_new = d_new.download();
    const auto h_obs = d_obs.download();
    for (int g = 0; g < kB; ++g) {
        if (h_new[static_cast<Sz>(g)] != 0U) {
            const int obs = static_cast<int>(h_obs[static_cast<Sz>(g)]);
            ASSERT_GE(obs, 0);
            ASSERT_LT(obs, 37);
            int sum_u = 0;
            for (int k = 0; k < 37; ++k) {
                sum_u += static_cast<int>(h_u37[static_cast<Sz>(g) * 37U + static_cast<Sz>(k)]);
            }
            EXPECT_GT(sum_u, 0);
            EXPECT_GE(static_cast<int>(h_u37[static_cast<Sz>(g) * 37U + static_cast<Sz>(obs)]), 1);
        }
    }
}

}  // namespace
