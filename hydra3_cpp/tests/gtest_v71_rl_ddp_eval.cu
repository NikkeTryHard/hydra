#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "gtest_v71_rl_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using hydra3::cuda_check;
using namespace hydra3::v71;
using namespace hydra3::v71::test_rl;

void verify_v71_eval_multi_gpu_parity(int blocks) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.enable_belief_heads = false;

    V71PolicyParams cand(cfg, kFp32);
    V71PolicyParams ref(cfg, kFp32);
    cand.init_seeded(0x7101ULL);
    ref.init_seeded(0x7102ULL);
    cuda_check(cudaDeviceSynchronize(), "eval multi init sync");

    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    V71PolicyRunner r0(8U << 20U, false);
    V71PolicyRunner r1(8U << 20U, false);
    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "eval multi s0");
    cuda_check(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "eval multi s1");

    struct StreamClean {
        cudaStream_t a = nullptr;
        cudaStream_t b = nullptr;

        ~StreamClean() noexcept {
            if (a != nullptr) {
                (void)cudaStreamSynchronize(a);
                (void)cudaStreamDestroy(a);
            }
            if (b != nullptr) {
                (void)cudaStreamSynchronize(b);
                (void)cudaStreamDestroy(b);
            }
        }
    } const sc{s0, s1};

    const std::uint64_t seed = std::uint64_t{0x5A00U} + static_cast<std::uint64_t>(blocks);
    const V71EvalResult single =
        evaluate_v71_paired_gpu(ts.view, cand, ref, r0, blocks, seed, kFp32, 2, s0);
    const std::array<const V71PolicyParams*, 2U> cands{&cand, &cand};
    const std::array<const V71PolicyParams*, 2U> refs{&ref, &ref};
    const std::array<V71PolicyRunner*, 2U> runners{&r0, &r1};
    const std::array<int, 2U> devs{0, 0};
    const std::array<cudaStream_t, 2U> streams{s0, s1};
    const V71EvalResult multi = evaluate_v71_paired_multi_gpu(
        ts.view,
        cands,
        refs,
        runners,
        devs,
        blocks,
        seed,
        kFp32,
        2,
        streams
    );
    EXPECT_EQ(multi.core.wall_blocks, single.core.wall_blocks);
    EXPECT_EQ(multi.core.completed_hanchan, single.core.completed_hanchan);
    EXPECT_DOUBLE_EQ(multi.core.candidate_mean_rank, single.core.candidate_mean_rank);
    EXPECT_DOUBLE_EQ(multi.core.rank_delta, single.core.rank_delta);
    EXPECT_DOUBLE_EQ(multi.core.ci_low, single.core.ci_low);
    EXPECT_DOUBLE_EQ(multi.core.ci_high, single.core.ci_high);
    EXPECT_DOUBLE_EQ(multi.core.delta_pt_10d, single.core.delta_pt_10d);
    EXPECT_DOUBLE_EQ(multi.core.cand_riichi_rate, single.core.cand_riichi_rate);
    EXPECT_DOUBLE_EQ(multi.core.cand_call_rate, single.core.cand_call_rate);
    EXPECT_DOUBLE_EQ(multi.d_win, single.d_win);
    EXPECT_DOUBLE_EQ(multi.d_houjuu, single.d_houjuu);
    for (std::size_t b = 0U; b < 4U; ++b) {
        EXPECT_DOUBLE_EQ(multi.cand_fuuro_by_round[b], single.cand_fuuro_by_round[b]);
        EXPECT_DOUBLE_EQ(multi.ref_fuuro_by_round[b], single.ref_fuuro_by_round[b]);
    }
}

void verify_v71_ppo_ddp_two_rank_parity(PrecisionMode prec, std::uint64_t seed) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    V71PpoOptions opt{};
    opt.precision = prec;
    opt.seed = seed;
    opt.games = 8;
    opt.league_frac = 0.5F;
    opt.crn_group = 2;
    opt.league_sub_cohorts = 2;
    opt.epochs = 1;
    opt.minibatch = 32;
    opt.grad_accum = 2;
    opt.critic_warmup_gens = 0;
    opt.enable_priv_critic = true;
    opt.critic_steps_per_gen = 2;
    opt.kl_bc_coef = 0.01F;
    opt.kl_ema_coef = 0.02F;
    opt.num_gpus = 2;

    const V71PpoDdpTestSummary res =
        run_v71_ppo_ddp_test_generation(opt, ts.view, cfg, 2, /*use_host_only_comm=*/true);
    EXPECT_GT(res.decisions, 0U);
    EXPECT_GT(res.updates, 0U);
    EXPECT_GT(res.critic_steps, 0U);
    EXPECT_LE(res.max_actor_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_ema_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_priv_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_priv_ema_weight_diff, 1.0e-6F);
}

TEST(V71RlTest, V71EvalMultiGpuBitExactParityEvenBlocks) {
    verify_v71_eval_multi_gpu_parity(2);
}

TEST(V71RlTest, V71EvalMultiGpuBitExactParityUnevenBlocks) {
    verify_v71_eval_multi_gpu_parity(3);
}

TEST(V71RlTest, V71PpoDdpTwoRankSyncParityFp32) {
    verify_v71_ppo_ddp_two_rank_parity(PrecisionMode::Fp32, 0xD101ULL);
}

TEST(V71RlTest, V71PpoDdpTwoRankSyncParityBf16Sr) {
    verify_v71_ppo_ddp_two_rank_parity(PrecisionMode::Bf16Sr, 0xD102ULL);
}

TEST(V71RlTest, PrivCriticSplitBackwardAllReduceParity) {
    V71ModelConfig cfg{};
    cfg.depth = 8;
    cfg.width = 64;
    cfg.heads = 4;
    cfg.ff = 128;
    cfg.is_priv_critic = true;
    cfg.enable_belief_heads = false;

    const V71PolicyParams probe_params(cfg, PrecisionMode::Fp32);
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(probe_params);
    ASSERT_EQ(plan.num_stages, 8);

    static constexpr std::size_t kWorld = 2U;
    constexpr u32 kN = 32U;
    Arch arch(kN, kN * 4U, 4);
    cudaStream_t setup_st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&setup_st, cudaStreamNonBlocking), "priv split setup st");
    Vu8 h_lc(kN, 4U);
    Vu8 h_ptok(sz(kN) * kPackedTokenBytesV71);
    Vf h_cw(kN, 1.0F);
    Vf h_priv(sz(kN) * sz(kPrivFeatDim));
    Vf h_ret(sz(kN) * 4U);
    Vf h_qp(sz(kN) * 4U, 0.25F);
    Vf h_sd(kN);
    for (u32 i = 0U; i < kN; ++i) {
        for (std::size_t j = 0U; j < kPackedTokenBytesV71; ++j) {
            h_ptok[sz(i) * kPackedTokenBytesV71 + j] = static_cast<u8>((i * 11U + j * 5U) & 0x3FU);
        }
        for (std::size_t j = 0U; j < sz(kPrivFeatDim); ++j) {
            h_priv[sz(i) * sz(kPrivFeatDim) + j] =
                0.02F * static_cast<float>((static_cast<int>(i + j) % 13) - 6);
        }
        h_ret[sz(i) * 4U + 0U] = 0.4F;
        h_ret[sz(i) * 4U + 1U] = 0.25F;
        h_ret[sz(i) * 4U + 2U] = 0.20F;
        h_ret[sz(i) * 4U + 3U] = 0.15F;
        h_sd[i] = 0.1F * static_cast<float>(static_cast<int>(i % 7U) - 3);
    }
    cuda_check(
        cudaMemcpyAsync(
            arch.packed_tokens,
            h_ptok.data(),
            h_ptok.size(),
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split ptok"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.priv_f32,
            h_priv.data(),
            h_priv.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split priv"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.ret_v4,
            h_ret.data(),
            h_ret.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split ret"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.kyoku_start_p4,
            h_qp.data(),
            h_qp.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split qp"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.kyoku_score_delta,
            h_sd.data(),
            h_sd.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split sd"
    );
    cuda_check(cudaStreamSynchronize(setup_st), "priv split setup sync");

    V71PolicyParams init_p(cfg, kFp32);
    init_p.init_seeded(12345ULL, setup_st);
    Vf init_h;
    init_p.copy_f32_to_host(init_h, setup_st);
    (void)cudaStreamDestroy(setup_st);

    struct RunResult {
        Vf w0;
        Vf w1;
        Vf ema0;
        V71CriticTrainDiag d0{};
    };

    struct CaseCfg {
        std::uint64_t done_gen;
        int pb;
        int forced_ga;
        int steps;
    };

    auto run_case = [&](bool use_split, const CaseCfg& cc) {
        V71DdpCollective coll;
        coll.init_test_dma_same_device(std::array<int, kWorld>{0, 0});

        std::array<cudaStream_t, kWorld> train_streams{};
        std::array<cudaStream_t, kWorld> nccl_streams{};
        std::array<std::array<cudaEvent_t, kMaxDdpSplitStages>, kWorld> ev_stage{};
        std::array<cudaEvent_t, kWorld> ev_ar_done{};
        for (std::size_t r = 0U; r < kWorld; ++r) {
            cuda_check(
                cudaStreamCreateWithFlags(&train_streams[r], cudaStreamNonBlocking),
                "train st"
            );
            cuda_check(
                cudaStreamCreateWithFlags(&nccl_streams[r], cudaStreamNonBlocking),
                "nccl st"
            );
            for (cudaEvent_t& e : ev_stage[r]) {
                cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "ev_stage");
            }
            cuda_check(
                cudaEventCreateWithFlags(&ev_ar_done[r], cudaEventDisableTiming),
                "ev_ar_done"
            );
        }

        std::array<std::unique_ptr<V71PolicyParams>, kWorld> pr{};
        std::array<std::unique_ptr<V71PolicyParams>, kWorld> pe{};
        std::array<std::unique_ptr<V71OptimState>, kWorld> po{};
        std::array<std::unique_ptr<V71PolicyTrainer>, kWorld> tr{};
        std::array<std::unique_ptr<V71TrainWorkspace>, kWorld> ws{};
        std::array<std::unique_ptr<V71CriticReplayFifo>, kWorld> fifo{};
        std::array<float*, kWorld> grad_ptrs{};
        for (std::size_t r = 0U; r < kWorld; ++r) {
            pr[r] = std::make_unique<V71PolicyParams>(cfg, kFp32);
            pe[r] = std::make_unique<V71PolicyParams>(cfg, kFp32);
            pr[r]->copy_f32_from_host(init_h, train_streams[r]);
            pe[r]->copy_f32_from_host(init_h, train_streams[r]);
            po[r] = std::make_unique<V71OptimState>(*pr[r]);
            tr[r] = std::make_unique<V71PolicyTrainer>(8U * 1024U * 1024U, false);
            ws[r] = std::make_unique<V71TrainWorkspace>(cfg, cc.pb, 0, kFp32);
            fifo[r] = std::make_unique<V71CriticReplayFifo>(3, V71CriticFifoMode::Gpu);
            fifo[r]->push_from_archive(arch, kN, h_lc.data(), h_cw.data(), train_streams[r]);
            grad_ptrs[r] = po[r]->grad_base();
            cuda_check(cudaStreamSynchronize(train_streams[r]), "rank init sync");
        }

        struct Shared {
            V71DdpCollective* coll = nullptr;
            const V71DdpStagePlan* plan = nullptr;
            std::array<float*, kWorld> grad_ptrs{};
            std::array<cudaStream_t, kWorld> train_streams{};
            std::array<cudaStream_t, kWorld> nccl_streams{};
            std::array<std::array<cudaEvent_t, kMaxDdpSplitStages>, kWorld>* ev_stage = nullptr;
            std::array<cudaEvent_t, kWorld>* ev_ar_done = nullptr;
            std::barrier<> bar{static_cast<std::ptrdiff_t>(kWorld)};
            std::array<bool, kWorld> nf{};
            bool any_nf = false;
        } sh{&coll, &plan, grad_ptrs, train_streams, nccl_streams, &ev_stage, &ev_ar_done};

        struct RankCtx {
            Shared* sh = nullptr;
            std::size_t r = 0U;
        };
        auto ar_cb = [](void* raw, float*, std::size_t numel, cudaStream_t) {
            auto* c = static_cast<RankCtx*>(raw);
            c->sh->bar.arrive_and_wait();
            if (c->r == 0U) {
                c->sh->coll->allreduce_sum_f32(c->sh->grad_ptrs, numel, c->sh->train_streams);
            }
            c->sh->bar.arrive_and_wait();
        };
        auto split_cb = [](void* raw, bool detached_only) {
            auto* c = static_cast<RankCtx*>(raw);
            Shared& s = *c->sh;
            s.bar.arrive_and_wait();
            if (c->r == 0U) {
                if (detached_only) {
                    const auto& sp = s.plan->buckets[0][0];
                    const std::array<V71DdpBucketSpec, 1U> spec{{{sp.off_elems, sp.numel}}};
                    s.coll->allreduce_bucket_sum_f32(s.grad_ptrs, spec, s.train_streams);
                } else {
                    for (int k = 0; k < s.plan->num_stages; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        for (std::size_t r = 0U; r < kWorld; ++r) {
                            cuda_check(
                                cudaStreamWaitEvent(s.nccl_streams[r], (*s.ev_stage)[r][ku], 0U),
                                "test split wait"
                            );
                        }
                        const int n_sp = s.plan->bucket_spans[ku];
                        std::array<V71DdpBucketSpec, 2U> specs{};
                        for (int j = 0; j < n_sp; ++j) {
                            const auto ju = static_cast<std::size_t>(j);
                            specs[ju] = {
                                s.plan->buckets[ku][ju].off_elems,
                                s.plan->buckets[ku][ju].numel
                            };
                        }
                        s.coll->allreduce_bucket_sum_f32(
                            s.grad_ptrs,
                            std::span<const V71DdpBucketSpec>(
                                specs.data(),
                                static_cast<std::size_t>(n_sp)
                            ),
                            s.nccl_streams
                        );
                    }
                    for (std::size_t r = 0U; r < kWorld; ++r) {
                        cuda_check(
                            cudaEventRecord((*s.ev_ar_done)[r], s.nccl_streams[r]),
                            "test split rec"
                        );
                    }
                }
            }
            s.bar.arrive_and_wait();
        };
        auto nf_cb = [](void* raw, bool local_nf) -> bool {
            auto* c = static_cast<RankCtx*>(raw);
            c->sh->nf[c->r] = local_nf;
            c->sh->bar.arrive_and_wait();
            if (c->r == 0U) {
                c->sh->any_nf = c->sh->nf[0] || c->sh->nf[1];
            }
            c->sh->bar.arrive_and_wait();
            return c->sh->any_nf;
        };

        V71PpoOptions opt{};
        opt.minibatch = cc.pb;
        opt.critic_steps_per_gen = cc.steps;
        opt.critic_warmup_gens = 1;
        V71RlPhaseValues ph{};
        ph.w_hl21 = 0.35F;
        ph.lambda_sp = 3.0F;
        ph.critic_ema_decay = 0.99F;

        std::array<V71CriticTrainDiag, kWorld> diags{};
        {
            std::vector<std::jthread> ths;
            for (std::size_t r = 0U; r < kWorld; ++r) {
                ths.emplace_back([&, r] {
                    RankCtx rc{&sh, r};
                    const auto split_fn = static_cast<void (*)(void*, bool)>(split_cb);
                    const V71CriticDdpHook hook{
                        static_cast<int>(kWorld),
                        static_cast<int>(r),
                        static_cast<std::size_t>(kN) * kWorld,
                        cc.steps,
                        cc.pb,
                        cc.forced_ga,
                        &rc,
                        ar_cb,
                        nf_cb,
                        use_split ? &plan : nullptr,
                        use_split ? ev_stage[r].data() : nullptr,
                        use_split ? ev_ar_done[r] : nullptr,
                        use_split ? split_fn : nullptr
                    };
                    diags[r] = fifo[r]->train_generation(
                        opt,
                        ph,
                        cc.done_gen,
                        10ULL,
                        777ULL,
                        *pr[r],
                        *pe[r],
                        *po[r],
                        *tr[r],
                        *ws[r],
                        train_streams[r],
                        &hook
                    );
                });
            }
        }
        RunResult res{};
        pr[0]->copy_f32_to_host(res.w0, train_streams[0]);
        pr[1]->copy_f32_to_host(res.w1, train_streams[1]);
        pe[0]->copy_f32_to_host(res.ema0, train_streams[0]);
        res.d0 = diags[0];
        for (std::size_t r = 0U; r < kWorld; ++r) {
            for (cudaEvent_t e : ev_stage[r]) {
                (void)cudaEventDestroy(e);
            }
            (void)cudaEventDestroy(ev_ar_done[r]);
            (void)cudaStreamDestroy(train_streams[r]);
            (void)cudaStreamDestroy(nccl_streams[r]);
        }
        return res;
    };

    // Exercises: (1) warmup det=true ga=1, (2) unfrozen det=false ga=1, (3) unfrozen ga=2 prefix+split.
    const std::array<CaseCfg, 3U> cases{{
        {0ULL, 8, 1, 2},
        {2ULL, 8, 1, 2},
        {2ULL, 8, 2, 1},
    }};
    for (const CaseCfg& cc : cases) {
        const RunResult ref = run_case(false, cc);
        const RunResult got = run_case(true, cc);
        EXPECT_EQ(got.d0.steps_completed, ref.d0.steps_completed);
        EXPECT_EQ(got.d0.nonfinite_skips, 0);
        EXPECT_NEAR(got.d0.mean_ce_loss, ref.d0.mean_ce_loss, 1.0e-5);
        EXPECT_NEAR(got.d0.mean_hl_loss, ref.d0.mean_hl_loss, 1.0e-5);
        EXPECT_NEAR(got.d0.last_grad_norm, ref.d0.last_grad_norm, 1.0e-5);
        ASSERT_EQ(got.w0.size(), ref.w0.size());
        float max_diff = 0.0F;
        float max_rank_diff = 0.0F;
        float max_ema_diff = 0.0F;
        for (std::size_t i = 0U; i < got.w0.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(got.w0[i] - ref.w0[i]));
            max_rank_diff = std::max(max_rank_diff, std::fabs(got.w0[i] - got.w1[i]));
            max_ema_diff = std::max(max_ema_diff, std::fabs(got.ema0[i] - ref.ema0[i]));
        }
        EXPECT_LT(max_diff, 1.0e-5F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
        EXPECT_LE(max_rank_diff, 1.0e-6F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
        EXPECT_LT(max_ema_diff, 1.0e-5F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
    }

    // Also verify GPU compute_v71_adamw_momentum_snr matches exact FP64 CPU reference (w/ NaN/neg v).
    V71OptimState snr_opt(init_p);
    const std::size_t fn_id = static_cast<std::size_t>(init_p.ids().final_norm);
    const std::size_t en = init_p.specs()[fn_id].offset_elems + init_p.specs()[fn_id].numel;
    Vf hm(en);
    Vf hv(en);
    double ref_s0 = 0.0;
    double ref_s1 = 0.0;
    for (std::size_t i = 0U; i < en; ++i) {
        hm[i] = (i % 101U == 0U) ? std::numeric_limits<float>::quiet_NaN()
                                 : (0.01F * static_cast<float>((static_cast<int>(i) % 19) - 9));
        hv[i] = (i % 131U == 0U) ? std::numeric_limits<float>::infinity()
                                 : ((i % 7U == 0U) ? -0.5F : (0.02F * static_cast<float>(i % 23U)));
        if (std::isfinite(hm[i]) && std::isfinite(hv[i])) {
            ref_s0 += static_cast<double>(hm[i]) * static_cast<double>(hm[i]);
            ref_s1 += std::max(0.0, static_cast<double>(hv[i]));
        }
    }
    cudaStream_t snr_st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&snr_st, cudaStreamNonBlocking), "snr st");
    cuda_check(
        cudaMemcpyAsync(snr_opt.m_base(), hm.data(), en * 4U, cudaMemcpyHostToDevice, snr_st),
        "snr h2d m"
    );
    cuda_check(
        cudaMemcpyAsync(snr_opt.v_base(), hv.data(), en * 4U, cudaMemcpyHostToDevice, snr_st),
        "snr h2d v"
    );
    const double got_snr = compute_v71_adamw_momentum_snr(init_p, snr_opt, snr_st);
    const double ref_snr = std::sqrt(ref_s0) / std::sqrt(ref_s1 + 1.0e-12);
    EXPECT_NEAR(got_snr, ref_snr, 1.0e-12);
    (void)cudaStreamDestroy(snr_st);
}

}  // namespace
