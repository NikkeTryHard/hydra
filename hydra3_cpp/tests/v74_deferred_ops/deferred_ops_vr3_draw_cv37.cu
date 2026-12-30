#include "deferred_ops_test_support.hpp"

static double cpu_draw_cv37_loss(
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
