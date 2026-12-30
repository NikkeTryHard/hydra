
#include "rl_batched_tv_verify.hpp"
#include "rl_test_support.hpp"

TEST(V72Rl, SinglePassTerminalOnlyCriticSmoke) {
    using namespace hydra3::v72;
    const std::string out_dir = test_util::tmp_path("test_v72_rl_single_pass_tv_smoke");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);

    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 32;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 8;
    cfg.alpha_q_start = 0.0F;
    cfg.alpha_q_end = 0.0F;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = false;
    cfg.live_vpi = true;
    cfg.unify_trunc_head = true;
    cfg.q_rk4_weight = 0.0F;
    cfg.q_mse_weight = 0.0F;
    cfg.critic_rollout_weight = 0.0F;
    cfg.tv_critic_slots = 16;
    cfg.tv_critic_cap = 256;
    cfg.tv_critic_passes = 1;
    cfg.tv_min_fill = 1;
    cfg.tv_batch_size = 32;
    cfg.tv_c_scale = 0.25F;
    cfg.tv_p_calib = 0.25F;
    cfg.tv_every_mb = false;
    cfg.tv_uniform_train = true;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 74001ULL;

    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_EQ(s.total_decisions, 2ULL * 16ULL * 32ULL);
    EXPECT_EQ(s.nonfinite_steps, 0ULL);
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-5F);
    EXPECT_TRUE(std::isfinite(s.last_kl_ema));
    EXPECT_TRUE(std::isfinite(s.last_entropy));
    EXPECT_TRUE(std::isfinite(s.last_q_mse));
    EXPECT_TRUE(std::isfinite(s.last_q_mse_pure));
    EXPECT_TRUE(std::isfinite(s.last_q_act_rk4_ce));
    EXPECT_TRUE(std::isfinite(s.last_tv_q_mse));
    EXPECT_TRUE(std::isfinite(s.last_tv_rk4_ce));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_q_mse));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_rk4_ce));
    EXPECT_TRUE(std::isfinite(s.last_critic_ev));
    EXPECT_TRUE(std::isfinite(s.last_critic_bias));
    EXPECT_GT(s.critic_opt_steps, 0ULL);

    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, GaeSkipsLc1ForcedTicksZeroOodBias) {
    using namespace hydra3::v72;
    constexpr std::size_t kT = 10U;
    constexpr std::size_t kB = 2U;
    constexpr std::size_t kTB = kT * kB;

    std::vector<std::uint8_t> h_seat(kTB, 0U);
    std::vector<std::uint8_t> h_valid(kTB, 1U);
    std::vector<std::uint8_t> h_td(kTB, 0U);
    std::vector<std::uint8_t> h_kd(kTB, 0U);
    std::vector<std::uint8_t> h_trk(kTB * 4U, 0U);
    std::vector<std::uint8_t> h_lc(kTB, 1U);
    std::vector<float> h_rew(kTB * 4U, 0.0F);
    std::vector<float> h_ds(kTB * 4U, 0.0F);
    std::vector<float> h_v_clean(kTB, 0.0F);
    std::vector<float> h_v_ood(kTB, 100.0F);
    std::vector<float> h_boot_rp(kB * 16U, 0.25F);

    // t=0: real Riichi decision (lc=2, v=0.25); t=1..7: forced tsumogiri (lc=1, OOD v=+100);
    // t=8: terminal deal-in/win (lc=1, r=-1.0 for lane 0, +1.0 for lane 1).
    for (std::size_t g = 0U; g < kB; ++g) {
        h_lc[g] = 2U;
        h_v_clean[g] = 0.25F;
        h_v_ood[g] = 0.25F;
        h_td[8U * kB + g] = 1U;
        h_kd[8U * kB + g] = 1U;
        h_rew[(8U * kB + g) * 4U + 0U] = (g == 0U) ? -1.0F : 1.0F;
    }

    auto run_gae = [&](const std::vector<float>& h_v) -> std::vector<float> {
        std::uint8_t *d_seat = nullptr, *d_valid = nullptr, *d_td = nullptr, *d_kd = nullptr,
                     *d_trk = nullptr, *d_lc = nullptr;
        float *d_rew = nullptr, *d_ds = nullptr, *d_v = nullptr, *d_boot = nullptr,
              *d_adv = nullptr, *d_ret = nullptr;
        EXPECT_EQ(cudaMalloc(&d_seat, h_seat.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_valid, h_valid.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_td, h_td.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_kd, h_kd.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_trk, h_trk.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_rew, h_rew.size() * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_ds, h_ds.size() * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_v, h_v.size() * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_boot, h_boot_rp.size() * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_adv, kTB * sizeof(float)), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d_ret, kTB * sizeof(float)), cudaSuccess);

        cudaMemcpy(d_seat, h_seat.data(), h_seat.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_valid, h_valid.data(), h_valid.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_td, h_td.data(), h_td.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kd, h_kd.data(), h_kd.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_trk, h_trk.data(), h_trk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rew, h_rew.data(), h_rew.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ds, h_ds.data(), h_ds.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(
            d_boot,
            h_boot_rp.data(),
            h_boot_rp.size() * sizeof(float),
            cudaMemcpyHostToDevice
        );

        RlSeatGaeV72Config gcfg{};
        gcfg.horizon = static_cast<int>(kT);
        gcfg.games = static_cast<int>(kB);
        gcfg.gamma = 1.0F;
        gcfg.gae_lambda = 0.98F;
        gcfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
        gcfg.use_q_boost = false;

        RlSeatGaeV72Views gv{};
        gv.actor_seat_tb = d_seat;
        gv.valid_tb = d_valid;
        gv.rewards4_tb = d_rew;
        gv.ds4_pts_tb = d_ds;
        gv.term_done_tb = d_td;
        gv.kyoku_done_tb = d_kd;
        gv.term_rank4_abs_tb = d_trk;
        gv.v_exp_tb = d_v;
        gv.boot_rank4_abs_b = d_boot;
        gv.adv_out_tb = d_adv;
        gv.ret_out_tb = d_ret;
        gv.legal_count_tb = d_lc;

        launch_v72_gae_4seat_semimdp(gcfg, gv, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_adv(kTB, 0.0F);
        cudaMemcpy(h_adv.data(), d_adv, kTB * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(d_seat);
        cudaFree(d_valid);
        cudaFree(d_td);
        cudaFree(d_kd);
        cudaFree(d_trk);
        cudaFree(d_lc);
        cudaFree(d_rew);
        cudaFree(d_ds);
        cudaFree(d_v);
        cudaFree(d_boot);
        cudaFree(d_adv);
        cudaFree(d_ret);
        return h_adv;
    };

    const auto adv_clean = run_gae(h_v_clean);
    const auto adv_ood = run_gae(h_v_ood);
    EXPECT_NEAR(adv_ood[0], -1.25F, 1.0e-5F);
    EXPECT_NEAR(adv_ood[1], 0.75F, 1.0e-5F);
    EXPECT_NEAR(adv_ood[0], adv_clean[0], 1.0e-6F);
    EXPECT_NEAR(adv_ood[1], adv_clean[1], 1.0e-6F);
    for (std::size_t i = kB; i < 9U * kB; ++i) {
        EXPECT_FLOAT_EQ(adv_ood[i], 0.0F) << "forced lc==1 adv non-zero at " << i;
    }
}

TEST(V72Rl, BatchedUint4TvMatchesLegacySingleStepBitExact) {
    using namespace hydra3::v72;
    using namespace hydra3::v72::detail;

    constexpr int kB = 32;
    constexpr int kT = 16;
    constexpr int kCapCands = kB * 4;
    constexpr int kMaxEv = kV73MaxEvents;
    constexpr int kRingCap = 1024;
    constexpr int kPrivF = kV72PrivWireFloats;
    constexpr int kExtF = kV72SeqLen * kV73TokExtCols;
    constexpr int kCfF = kV73CandFeatCols;
    constexpr std::size_t kTB = static_cast<std::size_t>(kT) * static_cast<std::size_t>(kB);
    constexpr std::size_t kTC = static_cast<std::size_t>(kT) * static_cast<std::size_t>(kCapCands);

    V72TerminalCriticRing ring_leg;
    V72TerminalCriticRing ring_bat;
    ring_leg.allocate(kB, kT, 8, kRingCap, true, true, nullptr, 7, kMaxEv, 32);
    ring_bat.allocate(kB, kT, 8, kRingCap, true, true, nullptr, 7, kMaxEv, 32);

    std::vector<std::uint16_t> h_tok(kTB * static_cast<std::size_t>(kPrivF));
    std::vector<std::uint16_t> h_ext(kTB * static_cast<std::size_t>(kExtF));
    std::vector<U32> h_ev(kTB * static_cast<std::size_t>(kMaxEv));
    std::vector<std::int32_t> h_evl(kTB);
    std::vector<std::int8_t> h_desc(kTC * 16U);
    std::vector<std::uint16_t> h_cf(kTC * static_cast<std::size_t>(kCfF));
    std::vector<U32> h_off(kTB);
    std::vector<std::uint8_t> h_lc(kTB);
    std::vector<std::uint8_t> h_ch(kTB);
    std::vector<std::uint8_t> h_cw(kTB);
    std::vector<std::uint8_t> h_hmask(kTB);
    std::vector<std::uint8_t> h_td(kTB);
    std::vector<std::uint8_t> h_trk(kTB * 4U);
    std::vector<mahcu::LaneRolloutMeta> h_meta(kTB);
    std::vector<float> h_lam(static_cast<std::size_t>(kB));
    for (int g = 0; g < kB; ++g) {
        h_lam[static_cast<std::size_t>(g)] = 6.0F + 0.25F * static_cast<float>(g % 11);
    }

    std::uint16_t *d_tok = nullptr, *d_ext = nullptr, *d_cf = nullptr;
    U32 *d_ev = nullptr, *d_off = nullptr;
    std::int32_t* d_evl = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cw = nullptr, *d_hmask = nullptr,
                 *d_td = nullptr, *d_trk = nullptr;
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    float* d_lam = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ext, h_ext.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, h_ev.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, h_evl.size() * sizeof(std::int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cf, h_cf.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, h_ch.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, h_cw.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hmask, h_hmask.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_td, h_td.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_trk, h_trk.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_meta, h_meta.size() * sizeof(mahcu::LaneRolloutMeta)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lam, h_lam.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_lam, h_lam.data(), h_lam.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    auto run_gen = [&](int gen_idx, std::uint64_t rng_base) {
        for (int t = 0; t < kT; ++t) {
            for (int g = 0; g < kB; ++g) {
                const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(kB) +
                    static_cast<std::size_t>(g);
                const std::uint32_t tag =
                    static_cast<std::uint32_t>(gen_idx * 1024 + t * 32 + g) * 2654435761U;
                std::uint16_t* tok_row = h_tok.data() + idx * static_cast<std::size_t>(kPrivF);
                tok_row[0] = static_cast<std::uint16_t>(gen_idx * 4096 + t * 64 + g);
                tok_row[1] = static_cast<std::uint16_t>(tag & 0xFFFFU);
                for (int k = 2; k < kPrivF; ++k) {
                    tok_row[k] =
                        static_cast<std::uint16_t>((tag + static_cast<U32>(k * 13)) & 0x7FFFU);
                }
                std::uint16_t* ext_row = h_ext.data() + idx * static_cast<std::size_t>(kExtF);
                for (int k = 0; k < kExtF; ++k) {
                    ext_row[k] =
                        static_cast<std::uint16_t>((tag ^ static_cast<U32>(k * 29)) & 0x7FFFU);
                }
                U32* ev_row = h_ev.data() + idx * static_cast<std::size_t>(kMaxEv);
                for (int k = 0; k < kMaxEv; ++k) {
                    ev_row[k] = tag ^ static_cast<U32>(k * 17 + 3);
                }
                h_evl[idx] = 1 + static_cast<std::int32_t>((gen_idx + t + g) % kMaxEv);

                const U32 off = static_cast<U32>(g * 4);
                h_off[idx] = off;
                const bool forced_lc1 = ((t + g) % 7 == 0);
                h_lc[idx] = forced_lc1 ? 1U : 4U;
                h_ch[idx] = forced_lc1 ? 0U : static_cast<std::uint8_t>((gen_idx + t + g) & 3);
                h_cw[idx] = static_cast<std::uint8_t>(
                    static_cast<U32>((t + g) & 3) | (((t % 5) == 0) ? 0x80U : 0U)
                );
                h_hmask[idx] = (((t + g) % 9) == 0) ? 0U : 1U;

                mahcu::LaneRolloutMeta mp{};
                mp.current_player = static_cast<std::uint8_t>((gen_idx + t + g) & 3);
                mp.done = (((t + g) % 11) == 0) ? 1U : 0U;
                mp.round = static_cast<std::uint8_t>((t + g) & 7);
                mp.riichi_mask = static_cast<std::uint8_t>(static_cast<U32>(t + g) & 0xFU);
                mp.open_meld_mask = static_cast<std::uint8_t>(static_cast<U32>(t * 3 + g) & 0xFFU);
                mp.scores[0] = 250;
                mp.scores[1] = 260;
                mp.scores[2] = 240;
                mp.scores[3] = 250;
                h_meta[idx] = mp;

                // Gen 1: half of lanes survive in pend, half terminate at t=11.
                // Gen 2: lanes terminate twice (t=4 and t=12) + surviving captures at t=13..15.
                bool term = false;
                if (gen_idx == 1) {
                    term = (t == 11 && (g % 2 == 0));
                } else {
                    term = (t == 4 && (g % 3 != 0)) || (t == 12 && (g % 2 == 1)) ||
                        (t == 9 && (g % 4 == 0));
                }
                h_td[idx] = term ? 1U : 0U;
                const int rot = (gen_idx + t + g) & 3;
                for (int s = 0; s < 4; ++s) {
                    h_trk[idx * 4U + static_cast<std::size_t>(s)] =
                        static_cast<std::uint8_t>((s + rot) & 3);
                }

                for (int c = 0; c < 4; ++c) {
                    const std::size_t cidx =
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kCapCands) +
                        static_cast<std::size_t>(off) + static_cast<std::size_t>(c);
                    for (int k = 0; k < 16; ++k) {
                        h_desc[cidx * 16U + static_cast<std::size_t>(k)] = static_cast<std::int8_t>(
                            ((tag >> (k & 15)) + static_cast<U32>(c + k)) & 0x7FU
                        );
                    }
                    for (int k = 0; k < kCfF; ++k) {
                        h_cf[cidx * static_cast<std::size_t>(kCfF) + static_cast<std::size_t>(k)] =
                            static_cast<std::uint16_t>(
                                (tag + static_cast<U32>(c * 31 + k)) & 0x7FFFU
                            );
                    }
                }
            }
        }

        ASSERT_EQ(
            cudaMemcpy(
                d_tok,
                h_tok.data(),
                h_tok.size() * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_ext,
                h_ext.data(),
                h_ext.size() * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_ev, h_ev.data(), h_ev.size() * sizeof(U32), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_evl,
                h_evl.data(),
                h_evl.size() * sizeof(std::int32_t),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_cf,
                h_cf.data(),
                h_cf.size() * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), h_ch.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), h_cw.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_hmask, h_hmask.data(), h_hmask.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_td, h_td.data(), h_td.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_trk, h_trk.data(), h_trk.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_meta,
                h_meta.data(),
                h_meta.size() * sizeof(mahcu::LaneRolloutMeta),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );

        constexpr float kCTv = 0.45F;
        constexpr float kPCalib = 0.50F;
        constexpr std::uint64_t kSeed = 749101ULL;
        constexpr U32 kStreamId = 72441U;

        // 1. Legacy single-step capture + commit loop
        ASSERT_EQ(cudaMemset(ring_leg.d_gen_verified, 0, sizeof(U32)), cudaSuccess);
        for (int t = 0; t < kT; ++t) {
            const std::size_t off_b = static_cast<std::size_t>(t) * static_cast<std::size_t>(kB);
            const std::size_t off_c =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(kCapCands);
            RlTvCaptureArgs ca{};
            ca.tok_priv_b = d_tok + off_b * static_cast<std::size_t>(kPrivF);
            ca.events_b = d_ev + off_b * static_cast<std::size_t>(kMaxEv);
            ca.event_lens_b = d_evl + off_b;
            ca.desc_compact_c = d_desc + off_c * 16U;
            ca.offsets_b = d_off + off_b;
            ca.lc_b = d_lc + off_b;
            ca.chosen_idx_b = d_ch + off_b;
            ca.cat_win_b = d_cw + off_b;
            ca.meta_pre_b = d_meta + off_b;
            ca.hero_mask_b = d_hmask + off_b;
            ca.lane_lambda_b = d_lam;
            ca.pend_tok_priv = ring_leg.pend_tok_priv;
            ca.pend_events = ring_leg.pend_events;
            ca.pend_event_lens = ring_leg.pend_event_lens;
            ca.pend_desc16 = ring_leg.pend_desc16;
            ca.pend_seat = ring_leg.pend_seat;
            ca.pend_lambda = ring_leg.pend_lambda;
            ca.pend_head = ring_leg.pend_head;
            ca.pend_next = ring_leg.pend_next;
            ca.free_stack = ring_leg.train_free_stack;
            ca.d_free_top = ring_leg.d_train_free_top;
            ca.calib_free_stack = ring_leg.calib_free_stack;
            ca.d_calib_free_top = ring_leg.d_calib_free_top;
            ca.d_pend_overflow = ring_leg.d_pend_overflow;
            ca.games = kB;
            ca.pend_cap = ring_leg.pend_cap;
            ca.calib_pend_cap = ring_leg.calib_pend_cap;
            ca.c_tv = kCTv;
            ca.p_calib = kPCalib;
            ca.default_lambda = 8.5F;
            ca.rng_seed = kSeed;
            ca.rng_step = rng_base + static_cast<std::uint64_t>(t);
            ca.rng_stream_id = kStreamId;
            ca.uniform_train = false;
            launch_v72_tv_capture_step_v73(
                ca,
                ring_leg.capture_v73_ext(
                    d_ext + off_b * static_cast<std::size_t>(kExtF),
                    d_cf + off_c * static_cast<std::size_t>(kCfF)
                ),
                nullptr
            );

            RlTvCommitArgs cm{};
            cm.term_done_b = d_td + off_b;
            cm.term_rank4_abs_b = d_trk + off_b * 4U;
            cm.pend_tok_priv = ring_leg.pend_tok_priv;
            cm.pend_events = ring_leg.pend_events;
            cm.pend_event_lens = ring_leg.pend_event_lens;
            cm.pend_desc16 = ring_leg.pend_desc16;
            cm.pend_seat = ring_leg.pend_seat;
            cm.pend_lambda = ring_leg.pend_lambda;
            cm.pend_head = ring_leg.pend_head;
            cm.pend_next = ring_leg.pend_next;
            cm.free_stack = ring_leg.train_free_stack;
            cm.d_free_top = ring_leg.d_train_free_top;
            cm.calib_free_stack = ring_leg.calib_free_stack;
            cm.d_calib_free_top = ring_leg.d_calib_free_top;
            cm.ring_tok_priv = ring_leg.ring_tok_priv;
            cm.ring_events = ring_leg.ring_events;
            cm.ring_event_lens = ring_leg.ring_event_lens;
            cm.ring_desc16 = ring_leg.ring_desc16;
            cm.ring_rank4_rel = ring_leg.ring_rank4_rel;
            cm.ring_hero_u = ring_leg.ring_hero_u;
            cm.ring_lambda = ring_leg.ring_lambda;
            cm.ring_write_cursor = ring_leg.d_write_cursor;
            cm.calib_tok_priv = ring_leg.calib_tok_priv;
            cm.calib_events = ring_leg.calib_events;
            cm.calib_event_lens = ring_leg.calib_event_lens;
            cm.calib_desc16 = ring_leg.calib_desc16;
            cm.calib_rank4_rel = ring_leg.calib_rank4_rel;
            cm.calib_hero_u = ring_leg.calib_hero_u;
            cm.calib_lambda = ring_leg.calib_lambda;
            cm.calib_write_cursor = ring_leg.d_calib_cursor;
            cm.gen_verified_cnt = ring_leg.d_gen_verified;
            cm.games = kB;
            cm.pend_cap = ring_leg.pend_cap;
            cm.calib_pend_cap = ring_leg.calib_pend_cap;
            cm.ring_cap = ring_leg.cap;
            cm.calib_cap = ring_leg.calib_cap;
            cm.uma_lambda = 8.5F;
            cm.utility_mode = V72UtilityMode::TenhouUma;
            cm.has_multi_lambda = true;
            launch_v72_tv_commit_completed_v73(cm, ring_leg.commit_v73_ext(), nullptr);
        }

        // 2. New 3-kernel batched uint4 capture + commit
        V72TvRolloutInput rin{};
        rin.tok_priv_tb = d_tok;
        rin.tok_ext_tb = d_ext;
        rin.events_tb = d_ev;
        rin.event_lens_tb = d_evl;
        rin.desc_compact_tc = d_desc;
        rin.cand_feat_tc = d_cf;
        rin.offsets_tb = d_off;
        rin.lc_tb = d_lc;
        rin.chosen_idx_tb = d_ch;
        rin.cat_win_tb = d_cw;
        rin.hero_mask_tb = d_hmask;
        rin.term_done_tb = d_td;
        rin.term_rank4_abs_tb = d_trk;
        rin.lane_lambda_b = d_lam;
        rin.meta_pre_tb_opt = d_meta;
        rin.horizon = kT;
        rin.cap_cands = static_cast<U32>(kCapCands);
        rin.c_tv = kCTv;
        rin.p_calib = kPCalib;
        rin.uma_lambda = 8.5F;
        rin.utility_mode = V72UtilityMode::TenhouUma;
        rin.rng_seed = kSeed;
        rin.rng_step_base = rng_base;
        rin.rng_stream_id = kStreamId;
        rin.uniform_train = false;
        rin.has_multi_lambda = true;
        rin.reset_gen_verified = true;
        ring_bat.capture_and_commit_rollout_batched(rin, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    run_gen(1, 1ULL);
    run_gen(2, 100ULL);

    verify_rl_batched_uint4_tv_roundtrip(ring_leg, ring_bat);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_ext));
    static_cast<void>(cudaFree(d_ev));
    static_cast<void>(cudaFree(d_evl));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_cf));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_ch));
    static_cast<void>(cudaFree(d_cw));
    static_cast<void>(cudaFree(d_hmask));
    static_cast<void>(cudaFree(d_td));
    static_cast<void>(cudaFree(d_trk));
    static_cast<void>(cudaFree(d_meta));
    static_cast<void>(cudaFree(d_lam));
}
