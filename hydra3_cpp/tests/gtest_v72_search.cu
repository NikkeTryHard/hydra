#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <thread>
#include <vector>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "hydra3/v72/v72_search.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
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
    tcfg.steps = 12;
    tcfg.warmup_ticks = 4;
    tcfg.rollout_stride = 1;
    tcfg.ood_eps = 0.15F;
    tcfg.cond_dropout = 0.20F;
    tcfg.warmup_steps = 2;
    tcfg.log_every = 2;
    tcfg.save_every = 12;
    tcfg.seed = std::uint64_t{72602};

    std::filesystem::remove_all(tcfg.out_dir);
    const auto ts = hydra3::v72::run_v72_bnet_train(tcfg);
    EXPECT_EQ(ts.steps_done, 12);
    EXPECT_EQ(ts.total_states, 12ULL * 32ULL);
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
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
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

    // Critique C2 verification: inspect injected [K, 39, 128] priv tokens from v72_search_inject_worlds_kernel!
    //   1. Ura-dora indicators (tile col 119) MUST be non-zero in every sampled world.
    //   2. Live wall bag sum (tile col 115 * 4) MUST equal live_wall (< unseen_wall = live + unseen_dead_wall)!
    {
        mahcu::State h_st{};
        batch.download_states(&h_st);
        const int true_live_wall = std::max(
            0,
            static_cast<int>(h_st.round.next_deck_ix) - static_cast<int>(h_st.round.last_deck_ix) +
                1
        );
        const int unseen_wall_tot = static_cast<int>(h_rows[3] + 0.5F);
        std::vector<__nv_bfloat16> h_priv(
            static_cast<std::size_t>(K) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
        );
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
            const auto* tp = h_priv.data() +
                static_cast<std::size_t>(k) *
                    static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats);
            float ura_sum = 0.0F;
            float wall_sum = 0.0F;
            for (int f = 0; f < 34; ++f) {
                ura_sum += __bfloat162float(
                               tp[f * hydra3::v72::kV72PrivWireWidth +
                                  hydra3::v72::kV72PublicWireWidth + 7]
                           ) *
                    4.0F;
                wall_sum += __bfloat162float(
                                tp[f * hydra3::v72::kV72PrivWireWidth +
                                   hydra3::v72::kV72PublicWireWidth + 3]
                            ) *
                    4.0F;
            }
            const float g_wall_rem =
                __bfloat162float(
                    tp[38 * hydra3::v72::kV72PrivWireWidth + hydra3::v72::kV72PublicWireWidth + 2]
                ) *
                70.0F;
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
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_tpriv_ref, static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U),
        cudaSuccess
    );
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

    std::vector<std::uint16_t> h_t72(static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats));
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
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[36U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    std::vector<int> dora_mult(34U, 0);
    for (int f = 0; f < 34; ++f) {
        dora_mult[static_cast<std::size_t>(f)] = static_cast<int>(std::max(
            0.0F,
            __bfloat162float(__ushort_as_bfloat16(
                h_t72[static_cast<std::size_t>(f) * hydra3::v72::kV72PublicWireWidth + 7U]
            )) * 4.0F +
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
        std::vector<std::uint16_t> hpriv(
            static_cast<std::size_t>(K) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
        );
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
            // Verify priv col +5 == clamp01(opp_dora * 0.125F) (exact omote dora, NOT red_cnt!)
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
                             static_cast<std::size_t>(hydra3::v72::kV72PrivWireWidth) +
                         static_cast<std::size_t>(hydra3::v72::kV72PublicWireWidth) + 5U]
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
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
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

    std::vector<std::uint16_t> h_t72(static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats));
    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    ASSERT_EQ(
        cudaMemcpy(h_t72.data(), d_t72, h_t72.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);

    // Confirm opp0 (row 35) has declared riichi (col 94 > 0.5) AND >= 50% Manzu river (col 45 >= 0.5)!
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    EXPECT_GE(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 45U])),
        0.5F
    );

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

TEST(V72SearchAndBNet, AgariOrderCertifiedExactUraDpAndDoubleRonAsymmetry) {
    // 1. Exact 32-bit reachable-ura bitmask DP vs brute-force subset enumeration over U in {1..4}.
    int unseen[34]{};
    int hero_full[34]{};
    // Indicator face 0 (1m -> dora 2m=face 1): 2 unseen copies, hero holds 3 copies of 2m (w=3)
    unseen[0] = 2;
    hero_full[1] = 3;
    // Indicator face 9 (1p -> dora 2p=face 10): 1 unseen copy, hero holds 2 copies of 2p (w=2)
    unseen[9] = 1;
    hero_full[10] = 2;
    // Indicator face 18 (1s -> dora 2s=face 19): 0 unseen copies, hero holds 4 copies of 2s (impossible!)
    unseen[18] = 0;
    hero_full[19] = 4;
    // Indicator face 27 (East -> dora South=28): 3 unseen copies, hero holds 0 copies of South (w=0)
    unseen[27] = 3;
    hero_full[28] = 0;
    // Indicator face 31 (White -> dora Green=32): 1 unseen copy, hero holds 4 copies of Green (w=4)
    unseen[31] = 1;
    hero_full[32] = 4;

    // Build flat physical tile weights list (total 7 physical tiles) for brute force check.
    std::vector<int> phys_w;
    for (int f = 0; f < 34; ++f) {
        const int df = hydra3::v72::agari_dora_next_face(f);
        for (int c = 0; c < unseen[f]; ++c) {
            phys_w.push_back(hero_full[df]);
        }
    }
    const int n_phys = static_cast<int>(phys_w.size());
    ASSERT_EQ(n_phys, 7);
    for (int U = 1; U <= 5; ++U) {
        std::uint32_t brute_mask = 0U;
        for (int subset = 0; subset < (1 << n_phys); ++subset) {
            if (__builtin_popcount(static_cast<unsigned int>(subset)) != U) {
                continue;
            }
            int s = 0;
            for (int i = 0; i < n_phys; ++i) {
                if ((subset >> i) & 1) {
                    s += phys_w[static_cast<std::size_t>(i)];
                }
            }
            brute_mask |= (1U << static_cast<unsigned int>(s));
        }
        const std::uint32_t dp_mask =
            hydra3::v72::agari_reachable_ura_mask(unseen, hero_full, true, U);
        EXPECT_EQ(dp_mask, brute_mask) << "U=" << U;
    }
    // Non-riichi always returns bit 0 only (1U).
    EXPECT_EQ(hydra3::v72::agari_reachable_ura_mask(unseen, hero_full, false, 3), 1U);

    // 2. CERT_TOP (Tsumo + non-dealer Ron) and Tsumo-only CERT_BOTTOM (NEVER Ron!).
    hydra3::v72::AgariCertRuleParams rules{};
    hydra3::v72::AgariCertInput top_tsumo{};
    top_tsumo.scores[0] = 31000;
    top_tsumo.scores[1] = 28000;
    top_tsumo.scores[2] = 21000;
    top_tsumo.scores[3] = 20000;
    top_tsumo.hero_seat = 0;
    top_tsumo.dealer = 3;
    top_tsumo.round_num = 7;  // South-4 Oorasu
    top_tsumo.live_wall = 12;
    top_tsumo.is_tsumo = true;
    top_tsumo.base_han = 2;
    top_tsumo.base_fu = 30;
    top_tsumo.reachable_ura_mask = (1U << 0U) | (1U << 2U) | (1U << 4U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(top_tsumo, rules), hydra3::v72::AgariCert::CertTop);

    // Non-dealer Ron with Double-Ron enabled stays conservative (None: Triple-Ron Sanchahou abort,
    // Double-Ron Kamicha head-bump, or Dealer-Ron renchan can override), while single-ron -> CertTop.
    hydra3::v72::AgariCertInput top_ron = top_tsumo;
    top_ron.is_tsumo = false;
    top_ron.ron_target_seat = 1;
    hydra3::v72::AgariCertRuleParams single_ron_rules = rules;
    single_ron_rules.allow_double_ron = false;
    EXPECT_EQ(hydra3::v72::agari_certify_win(top_ron, rules), hydra3::v72::AgariCert::None);
    EXPECT_EQ(
        hydra3::v72::agari_certify_win(top_ron, single_ron_rules),
        hydra3::v72::AgariCert::CertTop
    );

    // Dealer Ron with Double-Ron enabled stays conservative (None), with single-ron -> CertTop.
    hydra3::v72::AgariCertInput dlr_ron = top_ron;
    dlr_ron.dealer = 0;
    EXPECT_EQ(hydra3::v72::agari_certify_win(dlr_ron, rules), hydra3::v72::AgariCert::None);
    EXPECT_EQ(
        hydra3::v72::agari_certify_win(dlr_ron, single_ron_rules),
        hydra3::v72::AgariCert::CertTop
    );

    // Oorasu 4th place: hero=seat 0 has 10,000, 3rd has 24,000 (gap = 14,000).
    // Base 1 han 30 fu Tsumo (300/500 = +1,100) with max reachable ura = +1 (2 han 30 fu = +2,000):
    // EVERY reachable k in {0, 1} leaves hero in 4th and ends game -> CERT_BOTTOM on Tsumo!
    hydra3::v72::AgariCertInput bot_tsumo{};
    bot_tsumo.scores[0] = 10000;
    bot_tsumo.scores[1] = 36000;
    bot_tsumo.scores[2] = 30000;
    bot_tsumo.scores[3] = 24000;
    bot_tsumo.hero_seat = 0;
    bot_tsumo.dealer = 3;
    bot_tsumo.round_num = 7;
    bot_tsumo.live_wall = 15;
    bot_tsumo.is_tsumo = true;
    bot_tsumo.base_han = 1;
    bot_tsumo.base_fu = 30;
    bot_tsumo.reachable_ura_mask = (1U << 0U) | (1U << 1U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(bot_tsumo, rules), hydra3::v72::AgariCert::CertBottom);

    // If +7 ura (baiman 4000/8000 -> +16,000, hero 26k vs dealer 16k!) IS reachable -> NOT CertBottom!
    hydra3::v72::AgariCertInput escape_tsumo = bot_tsumo;
    escape_tsumo.reachable_ura_mask |= (1U << 7U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(escape_tsumo, rules), hydra3::v72::AgariCert::None);

    // Haitei (live_wall == 0): MUST NOT certify CertBottom!
    hydra3::v72::AgariCertInput haitei_tsumo = bot_tsumo;
    haitei_tsumo.live_wall = 0;
    EXPECT_EQ(hydra3::v72::agari_certify_win(haitei_tsumo, rules), hydra3::v72::AgariCert::None);

    // CRITICAL ASYMMETRY: Same 4th-place hand on Ron MUST NEVER certify CertBottom!
    hydra3::v72::AgariCertInput bot_ron = bot_tsumo;
    bot_ron.is_tsumo = false;
    bot_ron.ron_target_seat = 1;
    EXPECT_EQ(hydra3::v72::agari_certify_win(bot_ron, rules), hydra3::v72::AgariCert::None);

    // 3. End-to-end Rung-3 Oorasu kernel certification test (overrides adversarial prior!).
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;
    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 16, 32);

    hydra3::v72::V72OorasuState oo{};
    oo.scores[0] = 10000;
    oo.scores[1] = 36000;
    oo.scores[2] = 30000;
    oo.scores[3] = 24000;
    oo.hero_seat = 0;
    oo.dealer = 3;
    oo.round_num = 7;
    oo.live_wall = 15;
    oo.can_tsumo = 1U;
    oo.tsumo_basic_pts = 240;
    oo.tsumo_cert = static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertBottom);

    mahcu::DealInTable34 di{};
    std::int8_t desc[2 * 16]{};
    desc[0 * 16 + mahcu::token_wire_detail::kActionId] = mahcu::kActionTsumo;
    desc[0 * 16 + mahcu::token_wire_detail::kActionKind] = mahcu::token_wire_detail::kKindTsumo;
    desc[1 * 16 + mahcu::token_wire_detail::kActionId] = 0;
    desc[1 * 16 + mahcu::token_wire_detail::kActionKind] = mahcu::token_wire_detail::kKindDiscard;
    desc[1 * 16 + mahcu::token_wire_detail::kActionPrimaryFace] = 0;

    const float q_base[2] = {0.0F, -1.0F};
    const float adv_prior[2] = {10.0F, -10.0F};  // strongly prefers certified-4th Tsumo!
    hydra3::v72::V72SearchR34Config cfg{};
    cfg.enable_agari_certified = true;
    cfg.tau = 0.25F;
    const auto res_bot = eng.eval_rung3_oorasu_direct(oo, di, q_base, adv_prior, desc, 2, cfg);
    EXPECT_EQ(
        res_bot.agari_cert_applied,
        static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertBottom)
    );
    EXPECT_EQ(res_bot.base.best_idx, 1);  // Certified 4th-place Tsumo suppressed!
    EXPECT_FLOAT_EQ(res_bot.base.sigma_star[0], 0.0F);
    EXPECT_NEAR(res_bot.base.sigma_star[1], 1.0F, 1e-5F);

    oo.tsumo_cert = static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertTop);
    const float anti_prior[2] = {-10.0F, 10.0F};  // strongly prefers discard over CERT_TOP Tsumo!
    const auto res_top = eng.eval_rung3_oorasu_direct(oo, di, q_base, anti_prior, desc, 2, cfg);
    EXPECT_EQ(
        res_top.agari_cert_applied,
        static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertTop)
    );
    EXPECT_EQ(res_top.base.best_idx, 0);  // CERT_TOP Tsumo strictly enforced!
    EXPECT_FLOAT_EQ(res_top.base.sigma_star[0], 1.0F);
    EXPECT_FLOAT_EQ(res_top.base.sigma_star[1], 0.0F);
}

TEST(V72SearchAndBNet, R4CompactDescSkipsDoneAndLatchedLanesWithoutOverflow) {
    constexpr int kLanes = 100;
    constexpr int kMaxA = 125;
    constexpr int kLivePerLane = 14;
    constexpr int kDonePerLane = 87;  // full reset mask on terminated lanes (> 64!)
    constexpr std::uint32_t kCapOld = static_cast<std::uint32_t>(kLanes) * 64U;

    std::vector<std::int8_t> h_dense(static_cast<std::size_t>(kLanes) * kMaxA * 16U, -1);
    std::vector<std::uint8_t> h_latch(static_cast<std::size_t>(kLanes), 0U);
    std::vector<std::uint8_t> h_done(static_cast<std::size_t>(kLanes), 0U);
    std::vector<std::int32_t> h_evl(static_cast<std::size_t>(kLanes), 12);

    // 90% of lanes done/latched with all 87 actions populated (would be 90*87=7830 > 6400 overflow!)
    for (int g = 0; g < kLanes; ++g) {
        const bool is_live = (g % 10 == 0);  // 10 live lanes: 0, 10, ..., 90
        if (!is_live) {
            if (g % 2 == 0) {
                h_latch[static_cast<std::size_t>(g)] = 1U;
            } else {
                h_done[static_cast<std::size_t>(g)] = 1U;
            }
            for (int a = 0; a < kDonePerLane; ++a) {
                h_dense[(static_cast<std::size_t>(g) * kMaxA + static_cast<std::size_t>(a)) * 16U] =
                    static_cast<std::int8_t>(a);
            }
        } else {
            for (int a = 0; a < kLivePerLane; ++a) {
                const std::size_t row =
                    (static_cast<std::size_t>(g) * kMaxA + static_cast<std::size_t>(a)) * 16U;
                h_dense[row + 0U] = static_cast<std::int8_t>(a + 1);
                h_dense[row + 3U] = static_cast<std::int8_t>(g);  // tag with lane id
            }
        }
    }

    std::int8_t *d_dense = nullptr, *d_compact = nullptr;
    std::int32_t* d_evl = nullptr;
    std::uint8_t *d_latch = nullptr, *d_done = nullptr, *d_lc = nullptr;
    std::uint32_t *d_offs = nullptr, *d_tc2 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_dense, h_dense.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_compact, static_cast<std::size_t>(kCapOld) * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, h_evl.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_latch, h_latch.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_done, h_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, kLanes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_offs, kLanes * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_tc2, 8U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_dense, h_dense.data(), h_dense.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_evl, h_evl.data(), h_evl.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_latch, h_latch.data(), h_latch.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_done, h_done.data(), h_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_tc2, 0, 8U), cudaSuccess);

    hydra3::v72::V72R4CompactDescParams p{};
    p.dense_desc = d_dense;
    p.ev_lens = d_evl;
    p.latch_done = d_latch;
    p.roll_done = d_done;
    p.compact_desc = d_compact;
    p.offsets_out = d_offs;
    p.lc_out = d_lc;
    p.d_tc2 = d_tc2;
    p.lanes = kLanes;
    p.cap_cands = kCapOld;
    hydra3::v72::v72_r4_compact_desc_run(p, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::uint32_t h_tc2[2]{};
    std::vector<std::uint8_t> h_lc(kLanes, 99U);
    std::vector<std::uint32_t> h_offs(kLanes, 9999U);
    std::vector<std::int8_t> h_compact(static_cast<std::size_t>(kCapOld) * 16U, -1);
    ASSERT_EQ(cudaMemcpy(h_tc2, d_tc2, 8U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_lc.data(), d_lc, kLanes, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_offs.data(), d_offs, kLanes * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    const std::size_t copy_bytes =
        std::min<std::size_t>(static_cast<std::size_t>(h_tc2[0]) * 16U, h_compact.size());
    if (copy_bytes > 0U) {
        ASSERT_EQ(
            cudaMemcpy(h_compact.data(), d_compact, copy_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
    }

    EXPECT_EQ(h_tc2[0], static_cast<std::uint32_t>(10 * kLivePerLane));
    EXPECT_EQ(h_tc2[1], 12U);
    for (int g = 0; g < kLanes; ++g) {
        const bool is_live = (g % 10 == 0);
        if (!is_live) {
            EXPECT_EQ(h_lc[static_cast<std::size_t>(g)], 0U);
            EXPECT_EQ(h_offs[static_cast<std::size_t>(g)], 0U);
        } else {
            EXPECT_EQ(h_lc[static_cast<std::size_t>(g)], static_cast<std::uint8_t>(kLivePerLane));
            const std::uint32_t off = h_offs[static_cast<std::size_t>(g)];
            for (int a = 0; a < kLivePerLane; ++a) {
                const std::size_t row =
                    (static_cast<std::size_t>(off) + static_cast<std::size_t>(a)) * 16U;
                EXPECT_EQ(h_compact[row + 0U], static_cast<std::int8_t>(a + 1));
                EXPECT_EQ(h_compact[row + 3U], static_cast<std::int8_t>(g));
            }
        }
    }

    (void)cudaFree(d_dense);
    (void)cudaFree(d_compact);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_latch);
    (void)cudaFree(d_done);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_tc2);
}

TEST(V72SearchAndBNet, ValidCntZeroGracefulPriorFallbackAndFactorizationA) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72680}, false);
    batch.reset();
    batch.self_play(12);

    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    st_cpu.players.riichi[opp0] = true;
    batch.upload_states_async(&st_cpu, 1);

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    float *d_imp_r = nullptr, *d_imp_k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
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

    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    std::vector<float> h_rows(4U);
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows.data(), d_b1r, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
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
    ASSERT_GT(legal_cnt, 1);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72681}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72682}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72683});

    constexpr int K = 32;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    // 1. valid_cnt == 0 graceful Rung-0 Actor prior fallback (zero NaNs, q_bar == 0, exact softmax).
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

    hydra3::v72::V72SearchStateInput st_imp{};
    st_imp.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st_imp.desc_i8 = d_dc;
    st_imp.legal_count = legal_cnt;
    st_imp.events_u32 = d_ev;
    st_imp.event_len = h_evl;
    st_imp.row_sums_4 = d_imp_r;
    st_imp.col_sums_37 = d_imp_k;

    const hydra3::v72::V72SearchConfig
        c0{hydra3::v72::V72SearchMode::Rung0, 0, 0.25F, 0.0F, 1.0F, 1ULL};
    const auto r0 = eng.search_decision(actor, &privq, &bnet, st_imp, c0);
    const hydra3::v72::V72SearchConfig
        c2{hydra3::v72::V72SearchMode::Rung2BNet, K, 0.25F, 0.0F, 1.0F, 2ULL};
    const auto r2_imp = eng.search_decision(actor, &privq, &bnet, st_imp, c2);
    EXPECT_EQ(r2_imp.riichi_invalid_worlds, K);
    EXPECT_EQ(r2_imp.best_idx, r0.best_idx);
    EXPECT_EQ(r2_imp.best_mahcu_action, r0.best_mahcu_action);
    EXPECT_NEAR(r2_imp.jensen_gap, 0.0F, 1e-5F);
    for (int a = 0; a < legal_cnt; ++a) {
        EXPECT_TRUE(std::isfinite(r2_imp.sigma_star[a]));
        EXPECT_FLOAT_EQ(r2_imp.q_bar[a], 0.0F);
        EXPECT_NEAR(r2_imp.sigma_star[a], r0.sigma_star[a], 1e-5F);
    }

    // 2. VR-1B privq_factorization_a propagation into v72_search_inject_worlds_kernel:
    //    tile col 103 == 0, opp seat col 102 == 0, tile col 99 sum == full unseen wall pool U!
    hydra3::v72::V72SearchStateInput st_ok = st_imp;
    st_ok.row_sums_4 = d_b1r;
    st_ok.col_sums_37 = d_b1k;
    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA guard(true);
        (void)eng.search_decision(actor, &privq, &bnet, st_ok, c2);
    }
    const int unseen_wall_tot = static_cast<int>(h_rows[3] + 0.5F);
    std::vector<__nv_bfloat16> h_priv(
        static_cast<std::size_t>(K) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_priv.data(),
            eng.last_tok_priv_dev(),
            h_priv.size() * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int k = 0; k < K; ++k) {
        const auto* tp = h_priv.data() +
            static_cast<std::size_t>(k) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats);
        float wall_sum = 0.0F;
        for (int f = 0; f < 34; ++f) {
            EXPECT_FLOAT_EQ(
                __bfloat162float(
                    tp[f * hydra3::v72::kV72PrivWireWidth + hydra3::v72::kV72PublicWireWidth + 7]
                ),
                0.0F
            );
            wall_sum +=
                __bfloat162float(
                    tp[f * hydra3::v72::kV72PrivWireWidth + hydra3::v72::kV72PublicWireWidth + 3]
                ) *
                4.0F;
        }
        for (int z = 0; z < 3; ++z) {
            EXPECT_FLOAT_EQ(
                __bfloat162float(
                    tp[(35 + z) * hydra3::v72::kV72PrivWireWidth +
                       hydra3::v72::kV72PublicWireWidth + 6]
                ),
                0.0F
            );
        }
        EXPECT_NEAR(wall_sum, static_cast<float>(unseen_wall_tot), 0.5F);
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

TEST(V72SearchAndBNet, BNet14SubsetHallFeasibilityExact) {
    // Construct BOTH a 2-zone tight Hall trap (S = {0, 1}) AND a 3-zone tight Hall trap
    // (S = {0, 1, 2}) where EVERY singleton zone check passes, so the old 1-zone check fails
    // and violates hard forbids, while our exact 14-subset Hall lookahead yields 0 violations!
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = 64;
    bcfg.width = 64;
    bcfg.depth = 1;
    bcfg.heads = 1;
    bcfg.swiglu_ff = 128;

    constexpr int K = 128;
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72690});
    // Bias block-0 output strongly toward zone 2 (for 2-zone trap) / zone 3 (for 3-zone trap).
    std::vector<float> h_bout(16U, 0.0F);
    h_bout[0 * 4 + 2] = 12.0F;  // face 0 strongly pulled toward trap zone 2!
    h_bout[0 * 4 + 3] = 12.0F;  // and trap zone 3!
    ASSERT_EQ(
        cudaMemcpy(
            bnet.master_f32 + bnet.o_bout,
            h_bout.data(),
            h_bout.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    bnet.sync_bf16(nullptr);

    hydra3::v72::BNetV72Workspace ws;
    ws.allocate(bcfg, K);

    __nv_bfloat16* d_enc = nullptr;
    float *d_rows = nullptr, *d_cols = nullptr;
    std::uint8_t *d_fb = nullptr, *d_worlds = nullptr;
    ASSERT_EQ(cudaMalloc(&d_enc, 39U * static_cast<std::size_t>(bcfg.enc_width) * 2U), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_enc, 0, 39U * static_cast<std::size_t>(bcfg.enc_width) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_rows, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cols, 37U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fb, 148U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_worlds, static_cast<std::size_t>(K) * 148U), cudaSuccess);

    auto run_trap = [&](const char* label,
                        const float h_rows[4],
                        const float h_cols[37],
                        const std::uint8_t h_fb[148],
                        std::uint64_t seed) {
        ASSERT_EQ(cudaMemcpy(d_rows, h_rows, 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cols, h_cols, 148U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fb, h_fb, 148U, cudaMemcpyHostToDevice), cudaSuccess);

        hydra3::v72::BNetSampleInput in{};
        in.num_worlds = K;
        in.broadcast_single_state = true;
        in.enc_final_bf16 = d_enc;
        in.row_sums_4 = d_rows;
        in.col_sums_37 = d_cols;
        in.forbid_4x37_opt = d_fb;
        in.temperature = 1.0F;
        in.rng_seed = seed;
        in.worlds_out_4x37 = d_worlds;
        hydra3::v72::v72_bnet_sample_worlds(bnet, ws, in, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
        ASSERT_EQ(cudaMemcpy(hw.data(), d_worlds, hw.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        int cons_errs = 0;
        int fb_viols = 0;
        for (int k = 0; k < K; ++k) {
            const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
            for (int z = 0; z < 4; ++z) {
                int rs = 0;
                for (int f = 0; f < 37; ++f) {
                    rs += static_cast<int>(w[z * 37 + f]);
                    if (h_fb[z * 37 + f] != 0U && w[z * 37 + f] > 0U) {
                        ++fb_viols;
                    }
                }
                if (rs != static_cast<int>(h_rows[z] + 0.5F)) {
                    ++cons_errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                if (cs != static_cast<int>(h_cols[f] + 0.5F)) {
                    ++cons_errs;
                }
            }
        }
        EXPECT_EQ(cons_errs, 0) << label;
        EXPECT_EQ(fb_viols, 0) << label;
    };

    // Case A: 2-zone tight Hall trap (S = {0, 1}):
    //   face 0 (1 copy): allowed {0, 1, 2} (forbid 3)
    //   face 1 (1 copy): allowed {0, 1}    (forbid 2, 3)
    //   face 2 (1 copy): allowed {2}       (forbid 0, 1, 3)
    //   rows = {1, 1, 1, 0}. All 4 singletons pass on face 0, yet picking zone 2 starves face 2!
    {
        const float h_rows[4] = {1.0F, 1.0F, 1.0F, 0.0F};
        float h_cols[37]{};
        h_cols[0] = 1.0F;
        h_cols[1] = 1.0F;
        h_cols[2] = 1.0F;
        std::uint8_t h_fb[148]{};
        for (int z = 0; z < 4; ++z) {
            for (int f = 3; f < 37; ++f) {
                h_fb[z * 37 + f] = 1U;
            }
        }
        h_fb[3 * 37 + 0] = 1U;
        h_fb[2 * 37 + 1] = 1U;
        h_fb[3 * 37 + 1] = 1U;
        h_fb[0 * 37 + 2] = 1U;
        h_fb[1 * 37 + 2] = 1U;
        h_fb[3 * 37 + 2] = 1U;
        run_trap("2-zone Hall trap S={0,1}", h_rows, h_cols, h_fb, 72691ULL);
    }

    // Case B: 3-zone tight Hall trap (S = {0, 1, 2}):
    //   face 0 (1 copy): allowed {0, 1, 2, 3}
    //   face 1 (2 copies): allowed {0, 1, 2} (forbid 3)
    //   face 2 (1 copy): allowed {3}         (forbid 0, 1, 2)
    //   rows = {1, 1, 1, 1}. Singletons & pairs pass on face 0, yet picking zone 3 starves face 2!
    {
        const float h_rows[4] = {1.0F, 1.0F, 1.0F, 1.0F};
        float h_cols[37]{};
        h_cols[0] = 1.0F;
        h_cols[1] = 2.0F;
        h_cols[2] = 1.0F;
        std::uint8_t h_fb[148]{};
        for (int z = 0; z < 4; ++z) {
            for (int f = 3; f < 37; ++f) {
                h_fb[z * 37 + f] = 1U;
            }
        }
        h_fb[3 * 37 + 1] = 1U;
        h_fb[0 * 37 + 2] = 1U;
        h_fb[1 * 37 + 2] = 1U;
        h_fb[2 * 37 + 2] = 1U;
        run_trap("3-zone Hall trap S={0,1,2}", h_rows, h_cols, h_fb, 72692ULL);
    }

    (void)cudaFree(d_enc);
    (void)cudaFree(d_rows);
    (void)cudaFree(d_cols);
    (void)cudaFree(d_fb);
    (void)cudaFree(d_worlds);
}

TEST(V72SearchAndBNet, PonderJobGenCancellationTsumogiriPriorityAndDrawGuard) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72710}, false);
    batch.reset();
    mahcu::State st{};
    batch.download_states(&st);

    // Construct a clean 13-tile hero hand with multiple pairs (Pon callable) while opp 1 is acting.
    mahcu::reset_state(st);
    const int hero = 0;
    const int opp = 1;
    st.current_player = static_cast<mahcu::i8>(opp);
    st.round.next_deck_ix = 50;
    st.round.last_deck_ix = 14;
    st.round.dora_indicators[0] = 2;
    mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
    // 13-tile hand with pairs of 1m(0), 2p(10), 3s(20) and singles -> callable Pon on 0, 10, 20.
    h37[0] = 2;
    h37[10] = 2;
    h37[20] = 2;
    h37[3] = 1;
    h37[5] = 1;
    h37[14] = 1;
    h37[16] = 1;
    h37[23] = 1;
    h37[25] = 1;
    h37[27] = 1;
    mahcu::set_player_hand(st.players, hero, h37);

    // 1. Opponent turn: Priority-1 draws MUST be guarded off (0 draw cands); Priority-0 has both
    //    tsumogiri and tedashi variants with distinct hashes.
    const auto cands_non_rii = hydra3::v72::v72_build_ponder_candidates(st, hero, tbl.view, 12, 10);
    ASSERT_GE(cands_non_rii.size(), 2U);
    int n_p0 = 0, n_p1 = 0, n_tsu = 0, n_ted = 0;
    for (const auto& c : cands_non_rii) {
        if (c.priority == 0) {
            ++n_p0;
            if (c.is_tsumogiri) {
                ++n_tsu;
            } else {
                ++n_ted;
            }
        } else if (c.priority == 1) {
            ++n_p1;
        }
    }
    EXPECT_EQ(n_p1, 0);  // Draw ponder guarded off while opponent discard is pending!
    EXPECT_GT(n_tsu, 0);
    EXPECT_GT(n_ted, 0);
    EXPECT_EQ(n_p0, static_cast<int>(cands_non_rii.size()));

    // 2. When acting opponent is in Riichi, tsumogiri=true candidates MUST rank strictly first!
    st.players.riichi[opp] = true;
    const auto cands_rii = hydra3::v72::v72_build_ponder_candidates(st, hero, tbl.view, 6, 10);
    ASSERT_GE(cands_rii.size(), 3U);
    EXPECT_TRUE(cands_rii[0].is_tsumogiri);
    EXPECT_TRUE(cands_rii[1].is_tsumogiri);
    EXPECT_TRUE(cands_rii[2].is_tsumogiri);

    // 3. When hero's draw IS imminent (current_player == hero, target == -1), Priority-1 draws run!
    mahcu::State st_draw_imm = st;
    st_draw_imm.current_player = static_cast<mahcu::i8>(hero);
    st_draw_imm.round.target = -1;
    st_draw_imm.round.draw_next = true;
    const auto cands_imm =
        hydra3::v72::v72_build_ponder_candidates(st_draw_imm, hero, tbl.view, 0, 5);
    EXPECT_GT(cands_imm.size(), 0U);
    for (const auto& c : cands_imm) {
        EXPECT_EQ(c.priority, 1);
    }

    // 4. Monotonic job_gen_ cancellation safety under rapid start_ponder_async / search_or_hit!
    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72711}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72712}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72713});

    hydra3::v72::V72PonderEngine ponder;
    ponder.init(acfg, qcfg, bcfg, acfg, tbl, 16, 16);

    hydra3::v72::V72PonderConfig pcfg{};
    pcfg.search.rung = hydra3::v72::V72Rung::Rung0;
    pcfg.search.num_worlds = 8;
    pcfg.max_callable_candidates = 6;
    pcfg.max_draw_candidates = 4;

    std::uint64_t prev_gen = ponder.current_job_gen();
    for (int it = 0; it < 20; ++it) {
        ponder.start_ponder_async(st, hero, &actor, &privq, &bnet, &actor, pcfg);
        const std::uint64_t g1 = ponder.current_job_gen();
        EXPECT_GT(g1, prev_gen);
        bool hit = false;
        const auto sr =
            ponder.search_or_hit(cands_rii[0].state, actor, &privq, &bnet, &actor, pcfg, &hit);
        EXPECT_GE(sr.base.best_mahcu_action, 0);
        const std::uint64_t g2 = ponder.current_job_gen();
        EXPECT_GT(g2, g1);
        prev_gen = g2;
    }
    ponder.shutdown();
}

TEST(V72SearchAndBNet, BayesAutoTemperBisectionMonotonicityAndEndToEndReweight) {
    // 1. Direct GPU verification of 1-warp 6-step bisection ESS auto-tempering.
    constexpr int K = 256;
    constexpr float kEssFloor = 0.45F;
    float *d_ll = nullptr, *d_w = nullptr, *d_m2 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ll, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m2, 2U * sizeof(float)), cudaSuccess);

    std::vector<float> h_ll(K, 0.0F);
    std::vector<float> h_w(K, 0.0F);
    float h_m2[2]{};

    auto run_temper = [&](const std::vector<float>& ll_in) {
        ASSERT_EQ(
            cudaMemcpy(d_ll, ll_in.data(), K * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        hydra3::v72::v72_bayes_auto_temper_gpu(d_ll, K, kEssFloor, d_w, d_m2, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_w.data(), d_w, K * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(h_m2, d_m2, 2U * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    };

    // Case A: Uniform log-likelihood -> beta* == 1.0, ESS ratio == 1.0, uniform weights.
    run_temper(h_ll);
    EXPECT_FLOAT_EQ(h_m2[0], 1.0F);
    EXPECT_NEAR(h_m2[1], 1.0F, 1e-4F);
    float w_sum = 0.0F;
    for (int k = 0; k < K; ++k) {
        w_sum += h_w[static_cast<std::size_t>(k)];
        EXPECT_NEAR(h_w[static_cast<std::size_t>(k)], 1.0F / static_cast<float>(K), 1e-5F);
    }
    EXPECT_NEAR(w_sum, 1.0F, 1e-4F);

    // Case B: Extreme spike (1 high-likelihood world vs 255 low-likelihood worlds):
    //         beta* MUST bisect strictly < 1.0 and guarantee ESS(beta*) >= 0.45 * K!
    std::vector<float> h_spike(K, -50.0F);
    h_spike[0] = 0.0F;
    for (int k = 1; k < 32; ++k) {
        h_spike[static_cast<std::size_t>(k)] = -5.0F * static_cast<float>(k);
    }
    run_temper(h_spike);
    EXPECT_GE(h_m2[0], 0.0F);
    EXPECT_LT(h_m2[0], 1.0F);
    EXPECT_GE(h_m2[1], kEssFloor - 1e-4F);
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    for (int k = 0; k < K; ++k) {
        const float wk = h_w[static_cast<std::size_t>(k)];
        EXPECT_TRUE(std::isfinite(wk));
        EXPECT_GE(wk, 0.0F);
        sum_w += static_cast<double>(wk);
        sum_w2 += static_cast<double>(wk) * static_cast<double>(wk);
    }
    EXPECT_NEAR(sum_w, 1.0, 1e-4);
    const double ess_cpu = 1.0 / std::max(sum_w2, 1e-30);
    EXPECT_GE(ess_cpu / static_cast<double>(K), static_cast<double>(kEssFloor) - 1e-4);
    EXPECT_NEAR(ess_cpu / static_cast<double>(K), static_cast<double>(h_m2[1]), 1e-3);

    // Monotonicity check across beta grid in [0, 1]: ESS(beta) strictly non-increasing!
    auto cpu_ess_ratio = [&](double beta) -> double {
        double lmax = *std::max_element(h_spike.begin(), h_spike.end());
        double se = 0.0;
        double se2 = 0.0;
        for (float v : h_spike) {
            const double e = std::exp(std::max(-80.0, beta * (static_cast<double>(v) - lmax)));
            se += e;
            se2 += e * e;
        }
        return (se * se / se2) / static_cast<double>(K);
    };
    double prev_ess = cpu_ess_ratio(0.0);
    for (double b : {0.02, 0.05, 0.1, 0.25, 0.5, 1.0}) {
        const double cur_ess = cpu_ess_ratio(b);
        EXPECT_LE(cur_ess, prev_ess + 1e-9);
        prev_ess = cur_ess;
    }

    (void)cudaFree(d_ll);
    (void)cudaFree(d_w);
    (void)cudaFree(d_m2);

    // 2. End-to-end V72SearchR34Engine::search_state smoke with enable_bayes_reweight = true.
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72720}, false);
    batch.reset();
    batch.self_play(16);
    mahcu::State root_st{};
    batch.download_states(&root_st);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72721}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72722}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72723});

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 64, 128);

    hydra3::v72::V72SearchR34Config cfg{};
    cfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    cfg.num_worlds = 16;
    cfg.init_shortlist = 4;
    cfg.rollout_depth = 2;
    cfg.voi_skip_prob = 1.1F;
    cfg.enable_bayes_reweight = true;
    cfg.bayes_ess_floor = 0.45F;
    cfg.bayes_eps_opp = 0.05F;
    cfg.bayes_max_events = 3;
    cfg.rng_seed = 72725ULL;

    const auto res = eng.search_state(actor, &privq, &bnet, &actor, root_st, cfg);
    EXPECT_GE(res.base.best_mahcu_action, 0);
    EXPECT_GE(res.bayes_n_events, 1);
    EXPECT_LE(res.bayes_n_events, 3);
    EXPECT_GE(res.bayes_beta_star, 0.0F);
    EXPECT_LE(res.bayes_beta_star, 1.0F);
    EXPECT_GE(res.bayes_ess_ratio, 0.45F - 1e-3F);
    EXPECT_GE(res.bayes_ms, 0.0F);
    EXPECT_EQ(res.override_diag.bayes_n_events, res.bayes_n_events);
    EXPECT_FLOAT_EQ(res.override_diag.bayes_beta_star, res.bayes_beta_star);
    EXPECT_FLOAT_EQ(res.override_diag.bayes_ess_ratio, res.bayes_ess_ratio);
}

}  // namespace
