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
#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_search.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "v72_test_tmp.hpp"

namespace {

TEST(V72SearchAndBNet, BNetSafetensorsRoundtripAndTrainerSmoke) {
    // 1. Bit-exact Safetensors save/load roundtrip on BNetV72Params
    hydra3::v72::BNetV72Config bcfg{};
    hydra3::v72::BNetV72Params p1;
    p1.allocate_and_init(bcfg, std::uint64_t{72601});
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_bnet_rt.safetensors");
    p1.save_safetensors(ckpt);

    hydra3::v72::BNetV72Params p2;
    p2.allocate_and_init(bcfg, std::uint64_t{99999});
    p2.load_safetensors(ckpt);
    std::vector<float> h1(p1.total_numel), h2(p2.total_numel);
    ASSERT_EQ(
        cudaMemcpy(h1.data(), p1.master_f32, h1.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h2.data(), p2.master_f32, h2.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_diff = 0.0F;
    for (std::size_t i = 0U; i < h1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(h1[i] - h2[i]));
    }
    EXPECT_EQ(max_diff, 0.0F);
    std::filesystem::remove(ckpt);

    // 2. End-to-end Phase-2 B-Net GPU trainer smoke on real MahCu states with OOD perturbation
    hydra3::v72::V72BNetTrainConfig tcfg{};
    tcfg.actor_ckpt = "__synthetic__";
    tcfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    tcfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_bnet_train");
    tcfg.arch = "fast12m";
    tcfg.games = 32;
    tcfg.steps = 6;
    tcfg.warmup_ticks = 4;
    tcfg.rollout_stride = 1;
    tcfg.ood_eps = 0.15F;
    tcfg.cond_dropout = 0.20F;
    tcfg.warmup_steps = 2;
    tcfg.log_every = 2;
    tcfg.save_every = 6;
    tcfg.seed = std::uint64_t{72602};

    std::filesystem::remove_all(tcfg.out_dir);
    const auto ts = hydra3::v72::run_v72_bnet_train(tcfg);
    EXPECT_EQ(ts.steps_done, 6);
    EXPECT_EQ(ts.total_states, 6ULL * 32ULL);
    EXPECT_TRUE(std::isfinite(ts.first_nll));
    EXPECT_TRUE(std::isfinite(ts.last_nll));
    EXPECT_LT(ts.last_nll, ts.first_nll);
    EXPECT_TRUE(std::filesystem::exists(tcfg.out_dir + "/bnet.safetensors"));
    std::filesystem::remove_all(tcfg.out_dir);
}

TEST(V72SearchAndBNet, LeanGodEquationDifferentialContracts) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_priv_qcritic_config();
    qcfg.width = acfg.width;
    qcfg.depth = acfg.depth;
    qcfg.heads = acfg.heads;
    qcfg.swiglu_ff = acfg.swiglu_ff;
    qcfg.enable_attn_res = false;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, 64);

    constexpr int K = 64;
    constexpr int A = 12;
    std::mt19937 rng(72603);
    std::normal_distribution<float> nd(0.0F, 1.2F);
    std::vector<float> h_actor(A), h_eq(A), h_q(K * A), h_q_shift(K * A), h_q_pert(K * A);
    for (int a = 0; a < A; ++a) {
        h_actor[static_cast<std::size_t>(a)] = nd(rng);
        h_eq[static_cast<std::size_t>(a)] = nd(rng);
    }
    constexpr float kShift = 17.3F;
    constexpr float kEps = 0.08F;
    std::uniform_real_distribution<float> ud(-kEps, kEps);
    for (int i = 0; i < K * A; ++i) {
        const float v = nd(rng);
        h_q[static_cast<std::size_t>(i)] = v;
        h_q_shift[static_cast<std::size_t>(i)] = v + kShift;
        h_q_pert[static_cast<std::size_t>(i)] = v + ud(rng);
    }

    float *d_a = nullptr, *d_eq = nullptr, *d_q = nullptr, *d_qs = nullptr, *d_qp = nullptr;
    ASSERT_EQ(cudaMalloc(&d_a, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_eq, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, K * A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qs, K * A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qp, K * A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, h_actor.data(), A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_eq, h_eq.data(), A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, h_q.data(), K * A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qs, h_q_shift.data(), K * A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qp, h_q_pert.data(), K * A * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    // Contract 1 (Theorem G0/G1): Q=0, beta=0 => sigma* == softmax(actor_logits), V_god == 0
    const auto r0 = eng.eval_god_equation_from_q(nullptr, d_a, nullptr, nullptr, 0, A, 0.25F, 0.0F);
    float mx = *std::max_element(h_actor.begin(), h_actor.end());
    float sm = 0.0F;
    for (float v : h_actor) {
        sm += std::exp(v - mx);
    }
    for (int i = 0; i < A; ++i) {
        EXPECT_NEAR(
            r0.sigma_star[i],
            std::exp(h_actor[static_cast<std::size_t>(i)] - mx) / sm,
            1e-6F
        );
    }
    EXPECT_NEAR(r0.v_god, 0.0F, 1e-5F);

    // Contract 2 (Theorem G5c — Baseline Shift-Invariance): Q -> Q + c leaves sigma* invariant & shifts V by +c
    const auto r1 = eng.eval_god_equation_from_q(d_q, d_a, d_eq, nullptr, K, A, 0.30F, 0.15F);
    const auto r1s = eng.eval_god_equation_from_q(d_qs, d_a, d_eq, nullptr, K, A, 0.30F, 0.15F);
    for (int i = 0; i < A; ++i) {
        EXPECT_NEAR(r1.sigma_star[i], r1s.sigma_star[i], 1e-5F);
    }
    EXPECT_NEAR(r1s.v_god - r1.v_god, kShift, 1e-4F);

    // Contract 3 (Theorem G5a — L_inf 1-Lipschitz Stability): |V(Q') - V(Q)| <= ||Q' - Q||_inf
    const auto r1p = eng.eval_god_equation_from_q(d_qp, d_a, d_eq, nullptr, K, A, 0.30F, 0.15F);
    EXPECT_LE(std::fabs(r1p.v_god - r1.v_god), kEps + 1e-5F);

    // Contract 4 (Theorem G4 — Anti-Strategy-Fusion Jensen Gap): V*(E_w[Q_w]) <= E_w[V*(Q_w)]
    EXPECT_GT(r1.jensen_gap, 0.05F);
    EXPECT_GE(r1.v_clairvoyant, r1.v_god);
    std::printf(
        "[GodEquation Lean Contracts] V_god=%.4f V_clair=%.4f jensen_gap=+%.4f shift_err=%.2e\n",
        r1.v_god,
        r1.v_clairvoyant,
        r1.jensen_gap,
        std::fabs((r1s.v_god - r1.v_god) - kShift)
    );

    (void)cudaFree(d_a);
    (void)cudaFree(d_eq);
    (void)cudaFree(d_q);
    (void)cudaFree(d_qs);
    (void)cudaFree(d_qp);
}

TEST(V72SearchAndBNet, Rung0Rung1Rung2RealMahcuStateAndZeroConservationErrors) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72604}, false);
    batch.reset();
    batch.self_play(14);  // reach a mid-game decision state with public rivers & events!

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_t72, 39U * 96U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dd, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dc, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1c, 148U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1k, 37U * 4U), cudaSuccess);

    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71;
    pv.desc_i8 = d_dd;
    pv.tok_v72_pub_bf16 = d_t72;
    pv.events_u32 = d_ev;
    pv.event_lens = d_evl;
    pv.b1_cd1_4x37 = d_b1c;
    pv.b1_row_sums_4 = d_b1r;
    pv.b1_col_sums_37 = d_b1k;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    std::vector<float> h_rows(4U), h_cols(37U);
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows.data(), d_b1r, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_cols.data(), d_b1k, 148U, cudaMemcpyDeviceToHost), cudaSuccess);
    int legal_cnt = 0;
    for (int a = 0; a < 125; ++a) {
        if (h_dd[static_cast<std::size_t>(a) * 16U] >= 0) {
            h_dc.insert(
                h_dc.end(),
                h_dd.begin() + static_cast<std::ptrdiff_t>(a * 16),
                h_dd.begin() + static_cast<std::ptrdiff_t>((a + 1) * 16)
            );
            ++legal_cnt;
        }
    }
    ASSERT_GT(legal_cnt, 0);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    // Full 54M Actor + 50M PrivQCritic + 4.74M B-Net v7.2!
    const auto acfg = hydra3::v72::v72_actor_54m_config();
    const auto qcfg = hydra3::v72::v72_priv_qcritic_config();
    const hydra3::v72::BNetV72Config bcfg{};

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72611}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72612}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72613});

    constexpr int K = 256;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    hydra3::v72::V72SearchStateInput st{};
    st.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st.desc_i8 = d_dc;
    st.legal_count = legal_cnt;
    st.events_u32 = d_ev;
    st.event_len = h_evl;
    st.row_sums_4 = d_b1r;
    st.col_sums_37 = d_b1k;

    auto verify_worlds = [&](const char* tag) {
        std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
        ASSERT_EQ(
            cudaMemcpy(hw.data(), eng.last_worlds_dev(), hw.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        int errs = 0;
        for (int k = 0; k < K; ++k) {
            const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
            for (int z = 0; z < 4; ++z) {
                int rs = 0;
                for (int f = 0; f < 37; ++f) {
                    rs += static_cast<int>(w[z * 37 + f]);
                }
                if (rs != static_cast<int>(h_rows[static_cast<std::size_t>(z)] + 0.5F)) {
                    ++errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                if (cs != static_cast<int>(h_cols[static_cast<std::size_t>(f)] + 0.5F)) {
                    ++errs;
                }
            }
        }
        EXPECT_EQ(errs, 0) << tag;
    };

    // Rung 0, Rung 1 (B1_CD1 K=256), Rung 2 (B-Net v7.2 K=256)
    hydra3::v72::V72SearchConfig c0{hydra3::v72::V72SearchMode::Rung0, K, 0.25F, 0.0F, 1.0F, 1ULL};
    const auto r0 = eng.search_decision(actor, &privq, &bnet, st, c0);
    EXPECT_EQ(r0.num_actions, legal_cnt);
    EXPECT_GE(r0.best_idx, 0);
    EXPECT_LT(r0.best_idx, legal_cnt);

    hydra3::v72::V72SearchConfig
        c1{hydra3::v72::V72SearchMode::Rung1B1, K, 0.25F, 0.0F, 1.0F, 2ULL};
    const auto r1 = eng.search_decision(actor, &privq, &bnet, st, c1);
    verify_worlds("Rung1-B1_CD1");
    EXPECT_GE(r1.jensen_gap, -1e-5F);

    hydra3::v72::V72SearchConfig
        c2{hydra3::v72::V72SearchMode::Rung2BNet, K, 0.25F, 0.0F, 1.0F, 3ULL};
    // Warmup graph capture once, then time 5 steady-state Rung-2 K=256 searches!
    (void)eng.search_decision(actor, &privq, &bnet, st, c2);
    const auto t0 = std::chrono::steady_clock::now();
    hydra3::v72::V72SearchResult r2{};
    for (int it = 0; it < 5; ++it) {
        c2.rng_seed = std::uint64_t{100} + static_cast<std::uint64_t>(it);
        r2 = eng.search_decision(actor, &privq, &bnet, st, c2);
    }
    const double ms_r2 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        5.0;
    verify_worlds("Rung2-BNet");
    EXPECT_GE(r2.jensen_gap, -1e-5F);

    // Critique C2 verification: inspect injected [K, 39, 104] priv tokens from v72_search_inject_worlds_kernel!
    //   1. Ura-dora indicators (tile col 103) MUST be non-zero in every sampled world (old code left col 103 == 0).
    //   2. Live wall bag sum (tile col 101 * 4) MUST equal live_wall (< unseen_wall = live + unseen_dead_wall)!
    {
        mahcu::State h_st{};
        batch.download_states(&h_st);
        const int true_live_wall = std::max(
            0,
            static_cast<int>(h_st.round.next_deck_ix) - static_cast<int>(h_st.round.last_deck_ix) +
                1
        );
        const int unseen_wall_tot = static_cast<int>(h_rows[3] + 0.5F);
        std::vector<__nv_bfloat16> h_priv(static_cast<std::size_t>(K) * 39U * 104U);
        ASSERT_EQ(
            cudaMemcpy(
                h_priv.data(),
                eng.last_tok_priv_dev(),
                h_priv.size() * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        int ura_nonzero_worlds = 0;
        int wall_exact_worlds = 0;
        for (int k = 0; k < K; ++k) {
            const auto* tp = h_priv.data() + static_cast<std::size_t>(k) * 39U * 104U;
            float ura_sum = 0.0F;
            float wall_sum = 0.0F;
            for (int f = 0; f < 34; ++f) {
                ura_sum += __bfloat162float(tp[f * 104 + 103]) * 4.0F;
                wall_sum += __bfloat162float(tp[f * 104 + 99]) * 4.0F;
            }
            const float g_wall_rem = __bfloat162float(tp[38 * 104 + 98]) * 70.0F;
            if (ura_sum >= 0.9F) {
                ++ura_nonzero_worlds;
            }
            if (std::fabs(wall_sum - static_cast<float>(true_live_wall)) < 0.5F &&
                std::fabs(g_wall_rem - static_cast<float>(true_live_wall)) < 1.0F) {
                ++wall_exact_worlds;
            }
        }
        EXPECT_EQ(ura_nonzero_worlds, K);
        EXPECT_EQ(wall_exact_worlds, K);
        EXPECT_LT(true_live_wall, unseen_wall_tot);
    }

    float sum_p = 0.0F;
    for (int i = 0; i < legal_cnt; ++i) {
        sum_p += r2.sigma_star[i];
    }
    EXPECT_NEAR(sum_p, 1.0F, 1e-4F);
    std::printf(
        "[v7.2 Rung-2 Search 54M+50M+BNet K=%d A=%d ev=%d] latency=%.2f ms/decision "
        "best_act=%d V_god=%.4f jensen_gap=%.2e\n",
        K,
        legal_cnt,
        h_evl,
        ms_r2,
        r2.best_mahcu_action,
        r2.v_god,
        r2.jensen_gap
    );

    (void)cudaFree(d_t71);
    (void)cudaFree(d_t72);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_dc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_b1c);
    (void)cudaFree(d_b1r);
    (void)cudaFree(d_b1k);
}

TEST(V72SearchAndBNet, OpponentDoraFeatureParityAndDeclaredRiichiTenpaiLegality) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72650}, false);
    batch.reset();
    batch.self_play(12);

    // Download state, set explicit dora indicator 1m (dora = 2m, face 1), and mark opponents
    // rel=0 and rel=1 as declared riichi so BOTH dora parity AND multi-riichi legality are tested!
    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    const int opp1 = (hero + 2) & 3;
    st_cpu.round.dora_indicators[0] = 0;  // 1m indicator -> 2m (face 1) is omote dora!
    st_cpu.round.n_kan_doras = 0;
    st_cpu.players.riichi[opp0] = true;
    st_cpu.players.riichi[opp1] = true;
    batch.upload_states_async(&st_cpu, 1);

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr, *d_tpriv_ref = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_t72, 39U * 96U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_tpriv_ref, 39U * 104U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dd, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dc, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1c, 148U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1k, 37U * 4U), cudaSuccess);

    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71;
    pv.desc_i8 = d_dd;
    pv.tok_v72_pub_bf16 = d_t72;
    pv.tok_v72_priv_bf16 = d_tpriv_ref;
    pv.events_u32 = d_ev;
    pv.event_lens = d_evl;
    pv.b1_cd1_4x37 = d_b1c;
    pv.b1_row_sums_4 = d_b1r;
    pv.b1_col_sums_37 = d_b1k;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint16_t> h_t72(39U * 96U);
    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    std::vector<float> h_rows(4U), h_cols(37U);
    ASSERT_EQ(
        cudaMemcpy(h_t72.data(), d_t72, h_t72.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows.data(), d_b1r, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_cols.data(), d_b1k, 148U, cudaMemcpyDeviceToHost), cudaSuccess);

    // Confirm public token encodes declared riichi on rows 35 & 36 col 94 and dora_mult on col 7!
    EXPECT_GT(__bfloat162float(__ushort_as_bfloat16(h_t72[35U * 96U + 94U])), 0.5F);
    EXPECT_GT(__bfloat162float(__ushort_as_bfloat16(h_t72[36U * 96U + 94U])), 0.5F);
    std::vector<int> dora_mult(34U, 0);
    for (int f = 0; f < 34; ++f) {
        dora_mult[static_cast<std::size_t>(f)] = static_cast<int>(std::max(
            0.0F,
            __bfloat162float(__ushort_as_bfloat16(h_t72[static_cast<std::size_t>(f) * 96U + 7U])) *
                    4.0F +
                0.5F
        ));
    }
    ASSERT_GE(dora_mult[1], 1);

    int legal_cnt = 0;
    for (int a = 0; a < 125; ++a) {
        if (h_dd[static_cast<std::size_t>(a) * 16U] >= 0) {
            h_dc.insert(
                h_dc.end(),
                h_dd.begin() + static_cast<std::ptrdiff_t>(a * 16),
                h_dd.begin() + static_cast<std::ptrdiff_t>((a + 1) * 16)
            );
            ++legal_cnt;
        }
    }
    ASSERT_GT(legal_cnt, 0);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72651}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72652}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72653});

    constexpr int K = 64;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    hydra3::v72::V72SearchStateInput st{};
    st.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st.desc_i8 = d_dc;
    st.legal_count = legal_cnt;
    st.events_u32 = d_ev;
    st.event_len = h_evl;
    st.row_sums_4 = d_b1r;
    st.col_sums_37 = d_b1k;

    auto is_tenpai_cpu = [&](const std::uint8_t* w4_z) -> bool {
        mahcu::u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U, sm = 0U, sp = 0U, ss = 0U;
        int tot = 0;
        int term_tot = 0;
        int term_pres = 0;
        int term_pairs = 0;
        for (int f = 0; f < 34; ++f) {
            const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
            const mahcu::u32 c = static_cast<mahcu::u32>(w4_z[f]) +
                ((rf >= 0) ? static_cast<mahcu::u32>(w4_z[rf]) : 0U);
            tot += static_cast<int>(c);
            if (f < 9) {
                hm |= c << static_cast<mahcu::u32>(f * 3);
                sm += c;
            } else if (f < 18) {
                hp |= c << static_cast<mahcu::u32>((f - 9) * 3);
                sp += c;
            } else if (f < 27) {
                hs |= c << static_cast<mahcu::u32>((f - 18) * 3);
                ss += c;
            } else {
                hz |= c << static_cast<mahcu::u32>((f - 27) * 3);
            }
            if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
                term_tot += static_cast<int>(c);
                if (c > 0U) {
                    ++term_pres;
                    if (c == 2U) {
                        ++term_pairs;
                    }
                }
            }
        }
        const mahcu::u64 cw = mahcu::swar::fast_can_win_mask(
            tbl.view,
            hm | (sm << 27U),
            hp | (sp << 27U),
            hs | (ss << 27U),
            hz
        );
        const bool is_kokushi =
            (tot == 13 && term_tot == 13 &&
             (term_pres == 13 || (term_pres == 12 && term_pairs == 1)));
        return ((cw != 0ULL) || is_kokushi) && (tot % 3 == 1);
    };

    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72655ULL};
        (void)eng.search_decision(actor, &privq, &bnet, st, sc);

        std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
        std::vector<std::uint16_t> hpriv(static_cast<std::size_t>(K) * 39U * 104U);
        ASSERT_EQ(
            cudaMemcpy(hw.data(), eng.last_worlds_dev(), hw.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                hpriv.data(),
                eng.last_tok_priv_dev(),
                hpriv.size() * 2U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        int cons_errs = 0;
        int tenpai_ok0 = 0;
        int tenpai_ok1 = 0;
        int dora_mismatch = 0;
        int dora_nonzero_seen = 0;
        int distinct_w0 = 0;
        for (int k = 0; k < K; ++k) {
            const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
            if (k > 0 && std::memcmp(w, hw.data(), 37U) != 0) {
                ++distinct_w0;
            }
            for (int z = 0; z < 4; ++z) {
                int rs = 0;
                for (int f = 0; f < 37; ++f) {
                    rs += static_cast<int>(w[z * 37 + f]);
                }
                if (rs != static_cast<int>(h_rows[static_cast<std::size_t>(z)] + 0.5F)) {
                    ++cons_errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                if (cs != static_cast<int>(h_cols[static_cast<std::size_t>(f)] + 0.5F)) {
                    ++cons_errs;
                }
            }
            if (is_tenpai_cpu(w + 0 * 37)) {
                ++tenpai_ok0;
            }
            if (is_tenpai_cpu(w + 1 * 37)) {
                ++tenpai_ok1;
            }
            // Verify col 101 == clamp01(opp_dora * 0.125F) (exact omote dora, NOT red_cnt!)
            for (int z = 0; z < 3; ++z) {
                int opp_dora = 0;
                for (int f = 0; f < 34; ++f) {
                    const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
                    const int cnt = static_cast<int>(w[z * 37 + f]) +
                        ((rf >= 0) ? static_cast<int>(w[z * 37 + rf]) : 0);
                    opp_dora += cnt * dora_mult[static_cast<std::size_t>(f)];
                }
                if (opp_dora > 0) {
                    ++dora_nonzero_seen;
                }
                const float exp_v = std::min(1.0F, static_cast<float>(opp_dora) * 0.125F);
                const float got_v = __bfloat162float(__ushort_as_bfloat16(
                    hpriv
                        [(static_cast<std::size_t>(k) * 39U + 35U + static_cast<std::size_t>(z)) *
                             104U +
                         101U]
                ));
                if (std::fabs(got_v - exp_v) > 1.0e-2F) {
                    ++dora_mismatch;
                }
            }
        }
        EXPECT_EQ(cons_errs, 0);
        EXPECT_EQ(tenpai_ok0, K);
        EXPECT_EQ(tenpai_ok1, K);
        EXPECT_EQ(dora_mismatch, 0);
        EXPECT_GT(dora_nonzero_seen, 0);
        EXPECT_GT(distinct_w0, K / 2);
    }

    (void)cudaFree(d_t71);
    (void)cudaFree(d_t72);
    (void)cudaFree(d_tpriv_ref);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_dc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_b1c);
    (void)cudaFree(d_b1r);
    (void)cudaFree(d_b1k);
}

TEST(V72SearchAndBNet, Bug2ARiichiValidationGateManzuRiverAndImpossibleHand) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72660}, false);
    batch.reset();
    batch.self_play(12);

    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    st_cpu.players.riichi[opp0] = true;
    st_cpu.players.meld_counts[opp0] = 0;
    // Populate opp0's river with >= 50% Manzu discards (4 Manzu out of 6 = 66.7%), so seat row col
    // 45 (`suit_disc_cnt[0] / dden`) >= 0.5F. Old buggy validation read col 45 as meld_count!
    st_cpu.players.discard_counts[opp0] = 6;
    const int manzu_river[6] = {0, 1, 2, 3, 27, 28};
    for (int i = 0; i < 6; ++i) {
        st_cpu.players.river[opp0][i] = mahcu::river_pack_discard(manzu_river[i], false, i == 5);
    }
    batch.upload_states_async(&st_cpu, 1);

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    float *d_imp_r = nullptr, *d_imp_k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_t72, 39U * 96U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dd, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dc, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1c, 148U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1k, 37U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_imp_r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_imp_k, 37U * 4U), cudaSuccess);

    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71;
    pv.desc_i8 = d_dd;
    pv.tok_v72_pub_bf16 = d_t72;
    pv.events_u32 = d_ev;
    pv.event_lens = d_evl;
    pv.b1_cd1_4x37 = d_b1c;
    pv.b1_row_sums_4 = d_b1r;
    pv.b1_col_sums_37 = d_b1k;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint16_t> h_t72(39U * 96U);
    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    ASSERT_EQ(
        cudaMemcpy(h_t72.data(), d_t72, h_t72.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);

    // Confirm opp0 (row 35) has declared riichi (col 94 > 0.5) AND >= 50% Manzu river (col 45 >= 0.5)!
    EXPECT_GT(__bfloat162float(__ushort_as_bfloat16(h_t72[35U * 96U + 94U])), 0.5F);
    EXPECT_GE(__bfloat162float(__ushort_as_bfloat16(h_t72[35U * 96U + 45U])), 0.5F);

    int legal_cnt = 0;
    for (int a = 0; a < 125; ++a) {
        if (h_dd[static_cast<std::size_t>(a) * 16U] >= 0) {
            h_dc.insert(
                h_dc.end(),
                h_dd.begin() + static_cast<std::ptrdiff_t>(a * 16),
                h_dd.begin() + static_cast<std::ptrdiff_t>((a + 1) * 16)
            );
            ++legal_cnt;
        }
    }
    ASSERT_GT(legal_cnt, 0);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72661}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72662}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72663});

    constexpr int K = 64;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    hydra3::v72::V72SearchStateInput st{};
    st.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st.desc_i8 = d_dc;
    st.legal_count = legal_cnt;
    st.events_u32 = d_ev;
    st.event_len = h_evl;
    st.row_sums_4 = d_b1r;
    st.col_sums_37 = d_b1k;

    // 1. Valid Manzu-heavy river riichi opponent: ALL K worlds MUST validate as legal tenpai (1U).
    std::vector<std::uint8_t> h_valid(static_cast<std::size_t>(K), 0U);
    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72665ULL};
        const auto res = eng.search_decision(actor, &privq, &bnet, st, sc);
        EXPECT_EQ(res.riichi_invalid_worlds, 0);
        ASSERT_EQ(
            cudaMemcpy(h_valid.data(), eng.last_world_valid_dev(), K, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            EXPECT_EQ(h_valid[static_cast<std::size_t>(k)], 1U);
        }
    }

    // 2. Mathematically impossible unseen pool for 13-tile riichi hand: 19 distinct non-terminal
    //    faces with max copy count 1 and suit step >= 2 -> zero pairs, zero sequences, zero
    //    triplets, max 7 honors (no kokushi). ALL K worlds MUST fail validation!
    const float h_imp_rows[4] = {13.0F, 1.0F, 1.0F, 4.0F};
    float h_imp_cols[37]{};
    const int isolated19[19] =
        {1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 27, 28, 29, 30, 31, 32, 33};
    for (int f : isolated19) {
        h_imp_cols[f] = 1.0F;
    }
    ASSERT_EQ(
        cudaMemcpy(d_imp_r, h_imp_rows, sizeof(h_imp_rows), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_imp_k, h_imp_cols, sizeof(h_imp_cols), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    hydra3::v72::V72SearchStateInput st_imp = st;
    st_imp.row_sums_4 = d_imp_r;
    st_imp.col_sums_37 = d_imp_k;
    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72669ULL};
        const auto res_imp = eng.search_decision(actor, &privq, &bnet, st_imp, sc);
        EXPECT_EQ(res_imp.riichi_invalid_worlds, K);
        ASSERT_EQ(
            cudaMemcpy(h_valid.data(), eng.last_world_valid_dev(), K, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            EXPECT_EQ(h_valid[static_cast<std::size_t>(k)], 0U);
        }
    }

    (void)cudaFree(d_t71);
    (void)cudaFree(d_t72);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_dc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_b1c);
    (void)cudaFree(d_b1r);
    (void)cudaFree(d_b1k);
    (void)cudaFree(d_imp_r);
    (void)cudaFree(d_imp_k);
}

}  // namespace
