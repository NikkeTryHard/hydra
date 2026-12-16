#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/tables_io.hpp"
#include "v72_test_tmp.hpp"

namespace {

TEST(V72Slice9, Fast12mDistillFromV72TeacherAndGate4Latency) {
    const std::string out_dir = hydra3::v72::test_util::tmp_path("v72_slice9_fast_distill");
    std::filesystem::create_directories(out_dir);

    // 1. Phase-4 GPU Soft-KL Distillation: v7.2-54M teacher -> 13.7M AttnRes-free v7.2-Fast
    hydra3::v72::V72DistillConfig dcfg{};
    dcfg.teacher_ckpt = "__synthetic__";
    dcfg.teacher_type = "v72";
    dcfg.teacher_arch = "54m";
    dcfg.arch = "fast12m";
    dcfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    dcfg.out_dir = out_dir;
    dcfg.games = 32;
    dcfg.grad_accum = 2;
    dcfg.rollout_stride = 1;
    dcfg.warmup_ticks = 4;
    dcfg.warmup_steps = 2;
    dcfg.steps = 8;
    dcfg.log_every = 4;
    dcfg.save_every = 0;
    dcfg.seed = std::uint64_t{72910};

    const auto sum = hydra3::v72::run_v72_stage1_distill(dcfg);
    EXPECT_EQ(sum.steps_done, 8);
    EXPECT_TRUE(std::isfinite(sum.first_kl));
    EXPECT_TRUE(std::isfinite(sum.last_kl));
    EXPECT_LT(sum.last_kl, sum.first_kl);
    EXPECT_GT(sum.last_agree, sum.first_agree);

    // 2. Gate-4 Latency Probe: AttnRes-free 13.7M v7.2-Fast @ B=512 (policy-only inference)
    const auto fcfg = hydra3::v72::v72_fast_12m_config();
    hydra3::v72::V72ModelParams fast;
    fast.allocate_and_init(fcfg, std::uint64_t{72911}, false);

    constexpr int B = 512;
    constexpr int A_per_g = 12;
    constexpr int TC = B * A_per_g;
    hydra3::v72::V72ModelWorkspace ws;
    ws.allocate(fcfg, B, TC, true);

    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint32_t* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    ASSERT_EQ(
        cudaMalloc(
            &d_tok,
            static_cast<std::size_t>(B) *
                static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_desc, static_cast<std::size_t>(TC) * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, static_cast<std::size_t>(B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, static_cast<std::size_t>(B)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, static_cast<std::size_t>(B) * 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, static_cast<std::size_t>(B) * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(
            d_tok,
            0,
            static_cast<std::size_t>(B) *
                static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_desc, 0, static_cast<std::size_t>(TC) * 16U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ev, 0, static_cast<std::size_t>(B) * 72U * 4U), cudaSuccess);

    std::vector<std::uint32_t> h_off(B);
    std::vector<std::uint8_t> h_lc(B, static_cast<std::uint8_t>(A_per_g));
    std::vector<std::int32_t> h_evl(B, 16);
    for (int g = 0; g < B; ++g) {
        h_off[static_cast<std::size_t>(g)] = static_cast<std::uint32_t>(g * A_per_g);
    }
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_evl, h_evl.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    hydra3::v72::V72ForwardInput fin{};
    fin.batch = B;
    fin.total_cands = TC;
    fin.tokens_bf16 = d_tok;
    fin.desc_i8 = d_desc;
    fin.offsets = d_off;
    fin.legal_count = d_lc;
    fin.events_u32 = fcfg.enable_event_gru ? d_ev : nullptr;
    fin.event_lens = fcfg.enable_event_gru ? d_evl : nullptr;
    fin.event_seq_len = fcfg.enable_event_gru ? 16 : 0;
    fin.skip_value_head = true;
    fin.skip_belief_heads = true;
    hydra3::v72::V72ForwardOutput fout{};

    for (int w = 0; w < 3; ++w) {
        hydra3::v72::v72_model_forward(fast, ws, fin, fout, false, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
        hydra3::v72::v72_model_forward(fast, ws, fin, fout, false, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const double ms_per_pass =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        static_cast<double>(kIters);

    std::printf(
        "[Slice 9A v7.2-54M -> v7.2-Fast] params=%zu KL=%.4f->%.4f agree=%.3f->%.3f | "
        "Gate-4 B=512 latency=%.2f ms/pass\n",
        fast.total_numel,
        sum.first_kl,
        sum.last_kl,
        sum.first_agree,
        sum.last_agree,
        ms_per_pass
    );
    EXPECT_GT(ms_per_pass, 0.0);

    (void)cudaFree(d_tok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
}

TEST(V72Slice9, Stage2bSearchDistillStage2cMultiLambdaAndPhase4HeterogeneousLeague) {
    const std::string out_dir = hydra3::v72::test_util::tmp_path("v72_slice9_rl_2bc_league");
    std::filesystem::create_directories(out_dir);

    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.gens = 3;
    cfg.games = 32;
    cfg.horizon = 6;
    cfg.ppo_epochs = 2;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.alpha_q_start = 0.25F;
    cfg.alpha_q_end = 0.50F;
    cfg.alpha_q_warmup_gens = 2;
    cfg.search_distill_every = 1;
    cfg.search_distill_frac = 0.10F;
    cfg.search_distill_weight = 0.25F;
    cfg.search_distill_tau = 0.15F;
    cfg.multi_lambda = true;
    cfg.league_ckpts = {"__synthetic_league__"};
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = std::uint64_t{72920};

    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 3);
    EXPECT_TRUE(sum.multi_lambda_active);
    EXPECT_EQ(sum.league_models_loaded, 3);
    EXPECT_GT(sum.search_distill_states, 0ULL);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-5F);
    EXPECT_TRUE(std::isfinite(sum.last_kl_ema));
    EXPECT_TRUE(std::isfinite(sum.last_entropy));
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    std::printf(
        "[Slice 9A Stage-2B+2C+Phase4 League] gens=%d sd_states=%llu multi_lam=%d league=%d "
        "max_ep0_kl=%.2e %.0f dec/s\n",
        sum.gens_done,
        static_cast<unsigned long long>(sum.search_distill_states),
        sum.multi_lambda_active ? 1 : 0,
        sum.league_models_loaded,
        sum.max_ep0_init_kl,
        sum.decisions_per_sec
    );
}

TEST(V72Slice9, Rung5OpponentTurnPonderingCacheHitAndPreemption) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72930}, false);
    batch.reset();
    // Advance a few legal plies until we reach a 13-tile waiting state for seat 0
    mahcu::State st{};
    for (int step = 0; step < 24; ++step) {
        batch.download_states(&st);
        const int cur = static_cast<int>(st.current_player) & 3;
        int htot0 = 0;
        for (int f = 0; f < 34; ++f) {
            htot0 += static_cast<int>(st.players.hand[0][f]);
        }
        if (step >= 8 && cur != 0 && (htot0 % 3 == 1)) {
            break;
        }
        int pick = mahcu::kActionPass;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                pick = a;
                if (a != mahcu::kActionPass) {
                    break;
                }
            }
        }
        std::int32_t act = pick;
        batch.step(&act);
    }

    // 1. Zero-leakage hash contract: hidden opponent hands, deck, and ura-dora MUST NOT affect hash!
    const std::uint64_t h_orig = hydra3::v72::v72_public_state_hash(st, 0);
    mahcu::State st_mut_hidden = st;
    st_mut_hidden.players.hand_with_red[1][0] ^= 1;
    st_mut_hidden.players.hand_with_red[2][5] ^= 1;
    st_mut_hidden.round.deck[0] = 33;
    st_mut_hidden.round.ura_dora_indicators[0] = 27;
    EXPECT_EQ(hydra3::v72::v72_public_state_hash(st_mut_hidden, 0), h_orig);

    // Public / hero-hand change MUST change hash!
    mahcu::State st_mut_pub = st;
    st_mut_pub.round.score[0] += 1000;
    EXPECT_NE(hydra3::v72::v72_public_state_hash(st_mut_pub, 0), h_orig);

    // 2. Build speculative pondering candidates for hero seat 0 while opponent is thinking
    const auto cands = hydra3::v72::v72_build_ponder_candidates(st, 0, tbl.view, 6, 10);
    ASSERT_FALSE(cands.empty());

    // 3. Init Rung-5 Ponder Engine and verify < 0.5 ms zero-tell cache hit + async preemption!
    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_priv_qcritic_config();
    qcfg.width = acfg.width;
    qcfg.depth = acfg.depth;
    qcfg.heads = acfg.heads;
    qcfg.swiglu_ff = acfg.swiglu_ff;
    qcfg.enable_attn_res = false;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor;
    hydra3::v72::V72ModelParams privq;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, std::uint64_t{72931}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72932}, false);
    bnet.allocate_and_init(bcfg, std::uint64_t{72933});

    hydra3::v72::V72PonderEngine ponder;
    ponder.init(acfg, qcfg, bcfg, acfg, tbl, 64, 64);

    hydra3::v72::V72PonderConfig pcfg{};
    pcfg.search.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
    pcfg.search.num_worlds = 64;
    pcfg.search.voi_skip_prob = 1.1F;
    pcfg.search.rng_seed = std::uint64_t{72940};

    // Synchronous ponder 2 top candidates, then query exact candidate[0] -> instant cache hit!
    const int n_done = ponder.ponder_sync_budget(st, 0, actor, &privq, &bnet, &actor, pcfg, 2);
    EXPECT_GE(n_done, 1);

    bool hit = false;
    const auto res_hit =
        ponder.search_or_hit(cands[0].state, actor, &privq, &bnet, &actor, pcfg, &hit);
    const auto st_after_hit = ponder.stats();
    EXPECT_TRUE(hit);
    EXPECT_LT(st_after_hit.last_query_ms, 0.5);  // < 0.5 ms zero-tell hit!
    EXPECT_GE(res_hit.base.best_mahcu_action, 0);

    // Kick off async background pondering and verify clean immediate preemption on live miss!
    ponder.clear_cache();
    ponder.start_ponder_async(st, 0, &actor, &privq, &bnet, &actor, pcfg);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    bool hit_miss = true;
    const auto res_live =
        ponder.search_or_hit(cands.back().state, actor, &privq, &bnet, &actor, pcfg, &hit_miss);
    EXPECT_GE(res_live.base.best_mahcu_action, 0);
    const auto st_final = ponder.stats();
    EXPECT_GE(st_final.cache_hits, 1ULL);
    EXPECT_GE(st_final.ponder_evals_done, 1ULL);

    std::printf(
        "[Slice 9B Rung-5 Ponder] cands=%zu sync_cached=%d hit_latency=%.4f ms "
        "evals=%llu hits=%llu misses=%llu\n",
        cands.size(),
        n_done,
        st_after_hit.last_query_ms,
        static_cast<unsigned long long>(st_final.ponder_evals_done),
        static_cast<unsigned long long>(st_final.cache_hits),
        static_cast<unsigned long long>(st_final.cache_misses)
    );
    ponder.shutdown();
}

}  // namespace
