
#include "rl_test_support.hpp"

TEST(V72Rl, PhiloxGumbelSamplerHasNoXorStepCollision) {
    constexpr int B = 4096;
    constexpr int kLc = 4;
    constexpr int TC = B * kLc;

    std::vector<float> h_logits(static_cast<std::size_t>(TC), 0.0F);
    std::vector<U32> h_offs(static_cast<std::size_t>(B));
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(B), static_cast<std::uint8_t>(kLc));
    for (int g = 0; g < B; ++g) {
        h_offs[static_cast<std::size_t>(g)] = static_cast<U32>(g * kLc);
    }

    float* d_logits = nullptr;
    U32* d_offs = nullptr;
    std::uint8_t* d_lc = nullptr;
    std::uint8_t* d_ch = nullptr;
    ASSERT_EQ(cudaMalloc(&d_logits, static_cast<std::size_t>(TC) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_offs, static_cast<std::size_t>(B) * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, static_cast<std::size_t>(B)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, static_cast<std::size_t>(B)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_logits,
            h_logits.data(),
            static_cast<std::size_t>(TC) * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_offs,
            h_offs.data(),
            static_cast<std::size_t>(B) * sizeof(U32),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_lc, h_lc.data(), static_cast<std::size_t>(B), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    auto run_sample = [&](std::uint64_t step, U32 stream_id) {
        hydra3::v72::launch_v72_logsoftmax_sample(
            {B, 1.0F, step, 72285ULL, stream_id},
            {d_logits, nullptr, d_offs, d_lc, nullptr, d_ch, nullptr, nullptr, nullptr},
            nullptr
        );
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(B));
        EXPECT_EQ(
            cudaMemcpy(out.data(), d_ch, static_cast<std::size_t>(B), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        return out;
    };

    const U32 s_actor0 =
        hydra3::v72::make_v72_rng_stream(hydra3::v72::V72RngDomain::ActorRollout, 0, 0);
    const U32 s_actor1 =
        hydra3::v72::make_v72_rng_stream(hydra3::v72::V72RngDomain::ActorRollout, 1, 0);
    const U32 s_opp =
        hydra3::v72::make_v72_rng_stream(hydra3::v72::V72RngDomain::LeagueOpponent, 0, 1);

    const auto c100 = run_sample(100ULL, s_actor0);
    const auto c101 = run_sample(101ULL, s_actor0);
    const auto c102 = run_sample(102ULL, s_actor0);
    const auto c100_r1 = run_sample(100ULL, s_actor1);
    const auto c100_opp = run_sample(100ULL, s_opp);

    // Marginal uniformity + zero deterministic XOR permutation at +1 and +2 tick increments.
    int counts[kLc] = {0, 0, 0, 0};
    int xor1_hits = 0;
    int xor2_hits = 0;
    int rank_eq = 0;
    int opp_eq = 0;
    for (int g = 0; g < B; ++g) {
        const auto a = c100[static_cast<std::size_t>(g)];
        ASSERT_LT(a, static_cast<std::uint8_t>(kLc));
        ++counts[a];
        if (c101[static_cast<std::size_t>(g)] == static_cast<std::uint8_t>(a ^ 1U)) {
            ++xor1_hits;
        }
        if (c102[static_cast<std::size_t>(g)] == static_cast<std::uint8_t>(a ^ 2U)) {
            ++xor2_hits;
        }
        if (c100_r1[static_cast<std::size_t>(g)] == a) {
            ++rank_eq;
        }
        if (c100_opp[static_cast<std::size_t>(g)] == a) {
            ++opp_eq;
        }
    }
    for (int k = 0; k < kLc; ++k) {
        EXPECT_NEAR(static_cast<double>(counts[k]) / static_cast<double>(B), 0.25, 0.03)
            << "k=" << k;
    }
    EXPECT_NEAR(static_cast<double>(xor1_hits) / static_cast<double>(B), 0.25, 0.03);
    EXPECT_NEAR(static_cast<double>(xor2_hits) / static_cast<double>(B), 0.25, 0.03);
    EXPECT_NEAR(static_cast<double>(rank_eq) / static_cast<double>(B), 0.25, 0.03);
    EXPECT_NEAR(static_cast<double>(opp_eq) / static_cast<double>(B), 0.25, 0.03);

    (void)cudaFree(d_logits);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
}

TEST(V72Rl, LeagueMergeUpdatesExecutedActionBehLogpAndCriticTargets) {
    constexpr int B = 8;
    constexpr int kLc = 4;
    constexpr int TC = B * kLc;

    std::vector<mahcu::LaneRolloutMeta> h_meta(static_cast<std::size_t>(B));
    std::vector<std::uint8_t> h_osm(static_cast<std::size_t>(B * 4), 255U);
    std::vector<U32> h_offs(static_cast<std::size_t>(B));
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(B), static_cast<std::uint8_t>(kLc));
    std::vector<float> h_actor_lp(static_cast<std::size_t>(TC));
    std::vector<float> h_opp_lp(static_cast<std::size_t>(TC));
    std::vector<float> h_qpriv(static_cast<std::size_t>(TC));
    std::vector<float> h_ret(static_cast<std::size_t>(B), 0.75F);
    std::vector<float> h_adv(static_cast<std::size_t>(B), 0.50F);
    std::vector<std::uint8_t> h_cat_win(static_cast<std::size_t>(B), 0U);

    // Exact normalized log-probs for live actor (peaks at cand 0) and frozen opp (peaks at cand 2).
    const float a_probs[kLc] = {0.70F, 0.15F, 0.10F, 0.05F};
    const float o_probs[kLc] = {0.05F, 0.10F, 0.75F, 0.10F};
    const float q_vals[kLc] = {1.0F, -0.5F, 3.0F, -1.0F};
    float exp_v_actor = 0.0F;
    float exp_v_opp = 0.0F;
    for (int k = 0; k < kLc; ++k) {
        exp_v_actor += a_probs[k] * q_vals[k];
        exp_v_opp += o_probs[k] * q_vals[k];
    }

    for (int g = 0; g < B; ++g) {
        const int hero = g & 3;
        const int opp_seat = (hero + 1) & 3;
        h_osm[static_cast<std::size_t>(g * 4 + opp_seat)] = 0U;  // frozen opp model 0
        // Even games: hero/self acts; Odd games: frozen opp model 0 acts.
        h_meta[static_cast<std::size_t>(g)].current_player =
            static_cast<std::int8_t>((g % 2 == 0) ? hero : opp_seat);
        h_offs[static_cast<std::size_t>(g)] = static_cast<U32>(g * kLc);
        for (int k = 0; k < kLc; ++k) {
            const auto idx = static_cast<std::size_t>(g * kLc + k);
            h_actor_lp[idx] = std::log(a_probs[k]);
            h_opp_lp[idx] = std::log(o_probs[k]);
            h_qpriv[idx] = q_vals[k];
        }
    }

    std::vector<std::int32_t> h_acts(static_cast<std::size_t>(B), 10);
    std::vector<std::int32_t> h_opp_acts(static_cast<std::size_t>(B), 30);
    std::vector<std::uint8_t> h_ch(static_cast<std::size_t>(B), 0U);
    std::vector<std::uint8_t> h_opp_ch(static_cast<std::size_t>(B), 2U);

    mahcu::LaneRolloutMeta* d_meta = nullptr;
    std::uint8_t *d_osm = nullptr, *d_lc = nullptr, *d_ch = nullptr, *d_opp_ch = nullptr,
                 *d_hmask = nullptr, *d_cw = nullptr;
    U32* d_offs = nullptr;
    std::int32_t *d_acts = nullptr, *d_opp_acts = nullptr;
    float *d_actor_lp = nullptr, *d_opp_lp = nullptr, *d_beh_lp = nullptr, *d_qpriv = nullptr;
    float *d_vexp = nullptr, *d_qch = nullptr, *d_ret = nullptr, *d_adv = nullptr;
    float *d_qtgt = nullptr, *d_qmask = nullptr, *d_dlogits = nullptr, *d_reg6 = nullptr,
          *d_diag6 = nullptr;

    auto mal = [](auto*& p, std::size_t n) {
        ASSERT_EQ(cudaMalloc(&p, n * sizeof(*p)), cudaSuccess);
        ASSERT_EQ(cudaMemset(p, 0, n * sizeof(*p)), cudaSuccess);
    };
    mal(d_meta, B);
    mal(d_osm, B * 4);
    mal(d_offs, B);
    mal(d_lc, B);
    mal(d_ch, B);
    mal(d_opp_ch, B);
    mal(d_hmask, B);
    mal(d_cw, B);
    mal(d_acts, B);
    mal(d_opp_acts, B);
    mal(d_actor_lp, TC);
    mal(d_opp_lp, TC);
    mal(d_beh_lp, TC);
    mal(d_qpriv, TC);
    mal(d_vexp, B);
    mal(d_qch, B);
    mal(d_ret, B);
    mal(d_adv, B);
    mal(d_qtgt, TC);
    mal(d_qmask, TC);
    mal(d_dlogits, TC);
    mal(d_reg6, 6);
    mal(d_diag6, 6);

    ASSERT_EQ(
        cudaMemcpy(d_meta, h_meta.data(), B * sizeof(*d_meta), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_osm, h_osm.data(), B * 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_offs, h_offs.data(), B * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_opp_ch, h_opp_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cat_win.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_acts, h_acts.data(), B * sizeof(std::int32_t), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_opp_acts, h_opp_acts.data(), B * sizeof(std::int32_t), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_actor_lp, h_actor_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_opp_lp, h_opp_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_qpriv, h_qpriv.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ret, h_ret.data(), B * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_adv, h_adv.data(), B * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    hydra3::v72::launch_v72_rl_league_merge(
        {d_meta,
         d_osm,
         d_offs,
         d_lc,
         d_actor_lp,
         d_opp_lp,
         d_opp_ch,
         d_opp_acts,
         d_acts,
         d_ch,
         d_beh_lp,
         d_hmask,
         B,
         0,
         0},
        nullptr
    );
    hydra3::v72::launch_v72_compute_v_exp(
        B,
        {d_offs, d_lc, d_beh_lp, d_qpriv, d_vexp, d_ch, d_qch},
        nullptr
    );
    hydra3::v72::launch_v72_scatter_chosen_q_targets(
        B,
        {d_offs, d_lc, d_ch, d_ret, d_qtgt, d_qmask, nullptr, nullptr, nullptr},
        nullptr
    );
    // Actor update with current logits == old actor_logp: hero turns must give ep0_kl == 0,
    // opp turns must be skipped from both d_logits and telemetry counters!
    hydra3::v72::launch_v72_all_actions_qpriv_loss(
        {B, 0.35F, 5.0F, 0.04F, 0.06F, 2.0F, 1.0F / static_cast<float>(B), true},
        {d_offs,
         d_lc,
         d_ch,
         d_actor_lp,
         d_actor_lp,
         d_qpriv,
         d_adv,
         d_dlogits,
         nullptr,
         d_diag6,
         d_hmask},
        nullptr
    );
    hydra3::v72::RlRegV72Config rcfg{};
    rcfg.batch = B;
    rcfg.kl_ema_beta = 0.0F;
    rcfg.kl_bc_beta = 0.0F;
    rcfg.kl_old_beta = 0.15F;
    rcfg.loss_scale = 1.0F / static_cast<float>(B);
    hydra3::v72::launch_v72_rl_reg_loss_bwd(
        rcfg,
        {d_offs, d_lc, d_cw, d_actor_lp, d_actor_lp, nullptr, nullptr, d_dlogits, d_reg6, d_hmask},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::int32_t> out_acts(B);
    std::vector<std::uint8_t> out_ch(B), out_hmask(B);
    std::vector<float> out_beh(TC), out_vexp(B), out_qch(B), out_qtgt(TC), out_qmask(TC),
        out_dl(TC), out_reg6(6), out_diag6(6);
    ASSERT_EQ(
        cudaMemcpy(out_acts.data(), d_acts, B * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(out_ch.data(), d_ch, B, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_hmask.data(), d_hmask, B, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(out_beh.data(), d_beh_lp, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_vexp.data(), d_vexp, B * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_qch.data(), d_qch, B * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_qtgt.data(), d_qtgt, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_qmask.data(), d_qmask, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_dl.data(), d_dlogits, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_reg6.data(), d_reg6, 6 * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(out_diag6.data(), d_diag6, 6 * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    for (int g = 0; g < B; ++g) {
        const bool is_hero = (g % 2 == 0);
        EXPECT_EQ(out_hmask[static_cast<std::size_t>(g)], is_hero ? 1U : 0U);
        EXPECT_EQ(out_acts[static_cast<std::size_t>(g)], is_hero ? 10 : 30);
        EXPECT_EQ(out_ch[static_cast<std::size_t>(g)], is_hero ? 0U : 2U);
        EXPECT_NEAR(
            out_vexp[static_cast<std::size_t>(g)],
            is_hero ? exp_v_actor : exp_v_opp,
            1.0e-5F
        );
        EXPECT_NEAR(out_qch[static_cast<std::size_t>(g)], is_hero ? q_vals[0] : q_vals[2], 1.0e-5F);
        for (int k = 0; k < kLc; ++k) {
            const auto idx = static_cast<std::size_t>(g * kLc + k);
            EXPECT_NEAR(out_beh[idx], is_hero ? h_actor_lp[idx] : h_opp_lp[idx], 1.0e-6F);
            const bool is_exec = (k == (is_hero ? 0 : 2));
            EXPECT_FLOAT_EQ(out_qmask[idx], is_exec ? 1.0F : 0.0F);
            EXPECT_FLOAT_EQ(out_qtgt[idx], is_exec ? 0.75F : 0.0F);
            if (!is_hero) {
                EXPECT_FLOAT_EQ(out_dl[idx], 0.0F);
            }
        }
    }
    // Only the 4 hero games contribute to actor PPO diagnostics & ep0_init_kl == 0!
    EXPECT_FLOAT_EQ(out_diag6[2], 4.0F);
    EXPECT_FLOAT_EQ(out_reg6[4], 4.0F);
    EXPECT_NEAR(out_reg6[3], 0.0F, 1.0e-6F);

    (void)cudaFree(d_meta);
    (void)cudaFree(d_osm);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_opp_ch);
    (void)cudaFree(d_hmask);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_acts);
    (void)cudaFree(d_opp_acts);
    (void)cudaFree(d_actor_lp);
    (void)cudaFree(d_opp_lp);
    (void)cudaFree(d_beh_lp);
    (void)cudaFree(d_qpriv);
    (void)cudaFree(d_vexp);
    (void)cudaFree(d_qch);
    (void)cudaFree(d_ret);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_qtgt);
    (void)cudaFree(d_qmask);
    (void)cudaFree(d_dlogits);
    (void)cudaFree(d_reg6);
    (void)cudaFree(d_diag6);
}

TEST(V72Rl, CriticOptStepsInvariantToRolloutAccum) {
    using namespace hydra3::v72;
    auto run_with_accum = [](int accum, const std::string& tag) -> V72RlSummary {
        V72RlConfig cfg{};
        cfg.from_scratch = true;
        cfg.init_actor_ckpt = "__scratch__";
        cfg.arch = "fast12m";
        cfg.critic_arch = "fast12m";
        cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_accum_decouple_" + tag);
        std::filesystem::remove_all(cfg.out_dir);
        cfg.games = 16;
        cfg.horizon = 4;
        cfg.minibatch_steps = 2;
        cfg.ppo_epochs = 1;
        cfg.critic_epochs = 2;
        cfg.rollout_accum = accum;
        cfg.gens = 4;
        cfg.critic_warmup_gens = 0;
        cfg.save_every = 100;
        cfg.log_every = 1;
        cfg.seed = 72911ULL;
        const V72RlSummary s = run_v72_stage2a_ppo(cfg);
        std::filesystem::remove_all(cfg.out_dir);
        return s;
    };

    const V72RlSummary s1 = run_with_accum(1, "a1");
    const V72RlSummary s2 = run_with_accum(2, "a2");
    // T=4, minibatch_steps=2 => 2 critic minibatches/epoch * 2 critic_epochs * 4 gens = 16 critic
    // optimizer steps regardless of rollout_accum!
    EXPECT_EQ(s1.critic_opt_steps, 16ULL);
    EXPECT_EQ(s2.critic_opt_steps, s1.critic_opt_steps);
    // Actor updates: accum=1 => 2 mb/gen * 4 gens = 8 steps; accum=2 => 1 step every 2 gens = 2.
    EXPECT_EQ(s1.actor_opt_steps, 8ULL);
    EXPECT_EQ(s2.actor_opt_steps, 2ULL);
}
