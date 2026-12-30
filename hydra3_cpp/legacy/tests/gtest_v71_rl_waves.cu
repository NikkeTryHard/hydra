#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "gtest_v71_rl_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using namespace hydra3::v71::test_rl;

TEST(V71RlTest, WaveRl1KyokuSummaryRefPairAndSkipCriticParity) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    mahcu::EngineConfig ec{};
    ec.fused_riichi = true;
    mahcu::CudaBatch sp_batch(ts.view, ec, 4, 0x9101ULL);
    const auto cfg = V71ModelConfig::v71_tiny_test();
    V71PolicyParams actor(cfg, kFp32), ema(cfg, kFp32);
    actor.init_seeded(0x9102ULL);
    ema.init_seeded(0x9103ULL);
    V71PolicyRunner runner(8U << 20U, false);
    Arch arch(8192U, 8192U * 20U, 8);
    V71RolloutCollector sp_col(cfg, 4, kFp32);
    const std::uint64_t seeds[4] = {0x501ULL, 0x502ULL, 0x503ULL, 0x504ULL};
    const auto sp = sp_col.collect_self_play(sp_batch, actor, runner, arch, seeds, 0x9104ULL, 1.0F);
    ASSERT_GT(sp.decisions, 16U);

    // 1. Bit-exact parity: launch_v71_extract_kyoku_summary vs full gather_unpack_mb.
    const int n_chk = std::min(32, static_cast<int>(sp.decisions));
    const int cap = compute_safe_cand_cap(n_chk);
    std::vector<u32> idx(sz(n_chk));
    std::iota(idx.begin(), idx.end(), 0U);
    GpuArena idx_b(sz(n_chk) * 4U), tok_b(sz(n_chk * kTokenCount * kTokenWidth) * 4U);
    GpuArena sum_b(sz(n_chk) * sizeof(V71KyokuTokenSummary));
    h2d(idx_b.at<u32>(0U), idx);
    Arch md(static_cast<u32>(n_chk), static_cast<u32>(cap), 1);
    run_gather(arch, md, idx_b.at<u32>(0U), tok_b.at<float>(0U), {n_chk, cap});
    launch_v71_extract_kyoku_summary(
        arch.packed_tokens,
        idx_b.at<u32>(0U),
        sum_b.at<V71KyokuTokenSummary>(0U),
        n_chk
    );
    const Vf h_tok = d2h(tok_b.at<float>(0U), sz(n_chk * kTokenCount * kTokenWidth));
    const auto h_sum = d2h(sum_b.at<V71KyokuTokenSummary>(0U), sz(n_chk));
    for (int i = 0; i < n_chk; ++i) {
        const float* tk = h_tok.data() + sz(i) * 2496U;
        const auto& sm = h_sum[sz(i)];
        EXPECT_FLOAT_EQ(sm.honba_raw, tk[2444]);
        EXPECT_FLOAT_EQ(sm.kyotaku_raw, tk[2445]);
        for (int q = 0; q < 4; ++q) {
            const float* sr = tk + sz(34 + q) * 64U;
            EXPECT_FLOAT_EQ(sm.score_raw[q], sr[13]);
            u8 ref_w = 4U;
            for (u8 w = 0U; w < 4U; ++w) {
                if (sr[8 + w] > 0.5F) {
                    ref_w = w;
                    break;
                }
            }
            EXPECT_EQ(sm.init_wind_code[q], ref_w);
        }
    }

    // 2. Bit-exact parity: compute_ref_cand_logp_pair vs two compute_ref_cand_logp calls.
    GpuArena lp0_ref(sz(sp.candidates) * 4U), lp1_ref(sz(sp.candidates) * 4U);
    sp_col.compute_ref_cand_logp(actor, runner, arch, sp.decisions, lp0_ref.at<float>(0U));
    sp_col.compute_ref_cand_logp(ema, runner, arch, sp.decisions, lp1_ref.at<float>(0U));
    sp_col.compute_ref_cand_logp_pair(
        actor,
        arch.anchor_cand_logp,
        ema,
        arch.ema_cand_logp,
        runner,
        arch,
        sp.decisions
    );
    const Vf r0 = d2h(lp0_ref.at<float>(0U), sp.candidates);
    const Vf r1 = d2h(lp1_ref.at<float>(0U), sp.candidates);
    const Vf p0 = d2h(arch.anchor_cand_logp, sp.candidates);
    const Vf p1 = d2h(arch.ema_cand_logp, sp.candidates);
    for (std::size_t k = 0U; k < sp.candidates; ++k) {
        EXPECT_FLOAT_EQ(p0[k], r0[k]);
        EXPECT_FLOAT_EQ(p1[k], r1[k]);
    }
    // Verify host legal_count zero-sync path matches device-synced path bit-for-bit.
    const Vu8 h_lc_all = d2h(arch.legal_count, sp.decisions);
    cuda_check(cudaMemset(arch.anchor_cand_logp, 0, sz(sp.candidates) * 4U), "z_hlc0");
    cuda_check(cudaMemset(arch.ema_cand_logp, 0, sz(sp.candidates) * 4U), "z_hlc1");
    sp_col.compute_ref_cand_logp_pair(
        actor,
        arch.anchor_cand_logp,
        ema,
        arch.ema_cand_logp,
        runner,
        arch,
        sp.decisions,
        nullptr,
        h_lc_all.data()
    );
    const Vf p0_hlc = d2h(arch.anchor_cand_logp, sp.candidates);
    const Vf p1_hlc = d2h(arch.ema_cand_logp, sp.candidates);
    for (std::size_t k = 0U; k < sp.candidates; ++k) {
        EXPECT_FLOAT_EQ(p0_hlc[k], r0[k]);
        EXPECT_FLOAT_EQ(p1_hlc[k], r1[k]);
    }

    // 3. Bit-exact logits parity when run_critic=false vs run_critic=true.
    const auto cur = d2h(md.d_cursors, 2U);
    const int tc = static_cast<int>(cur[0]);
    ASSERT_GT(tc, 0);
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(cfg, n_chk, cap, kFp32);
    V71ForwardInputs
        fi{tok_b.at<float>(0U), md.desc_i8, md.offsets, md.legal_count, N, n_chk, tc, cap};
    fi.run_critic = true;
    tr.forward(actor, tws, fi);
    const Vf lg_full = d2h(tws.logits, sz(tc));
    fi.run_critic = false;
    fi.run_value_hl = false;
    fi.run_belief_b12 = false;
    fi.run_belief_b3 = false;
    tr.forward(actor, tws, fi);
    const Vf lg_skip = d2h(tws.logits, sz(tc));
    for (int k = 0; k < tc; ++k) {
        EXPECT_FLOAT_EQ(lg_skip[sz(k)], lg_full[sz(k)]);
    }

    // 4. Compacted opponent critic in collect_pfsp_cohorts populates seen & finite logits.
    V71LeagueRolloutCollector lc_col(cfg, 4, kFp32);
    const std::vector<V71LeagueSubCohort> cs{{&ema, "ema", 4, 0}};
    const auto lg = lc_col.collect_pfsp_cohorts(ts.view, actor, runner, arch, cs, 0x9105ULL, 1, 4);
    ASSERT_GT(lg.focal_decisions, 0U);
    const std::size_t base_cidx = sz(4) * 4U * sz(kCrnKeyCount);
    const std::size_t opp_cnt = sz(4) * 4U * sz(kCrnKeyCount);
    const auto seen = d2h(arch.crn_opp_seen + base_cidx, opp_cnt);
    const Vf ov4 = d2h(arch.crn_opp_v4_logits + base_cidx * 4U, opp_cnt * 4U);
    int seen_n = 0;
    for (std::size_t i = 0U; i < opp_cnt; ++i) {
        if (seen[i] != 0U) {
            ++seen_n;
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_TRUE(std::isfinite(ov4[i * 4U + l]));
            }
        }
    }
    EXPECT_GT(seen_n, 0);
}

TEST(V71RlTest, WaveRl3GpuCriticFifoBitExactParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.is_priv_critic = true;
    cfg.enable_belief_heads = false;

    V71PolicyParams p_cpu(cfg, kFp32), e_cpu(cfg, kFp32), p_gpu(cfg, kFp32), e_gpu(cfg, kFp32);
    p_cpu.init_seeded(0xC301ULL);
    cuda_check(
        cudaMemcpy(
            p_gpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy p_gpu"
    );
    cuda_check(
        cudaMemcpy(
            e_cpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy e_cpu"
    );
    cuda_check(
        cudaMemcpy(
            e_gpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy e_gpu"
    );
    V71OptimState o_cpu(p_cpu), o_gpu(p_gpu);

    V71CriticReplayFifo f_cpu(3, V71CriticFifoMode::Cpu);
    V71CriticReplayFifo f_gpu(3, V71CriticFifoMode::Gpu);
    ASSERT_FALSE(f_cpu.is_gpu_resident());
    ASSERT_TRUE(f_gpu.is_gpu_resident());

    constexpr u32 kN = 48U;
    Arch arch(kN, kN * 4U, 4);
    cudaStream_t st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "fifo test stream");

    for (u32 gen = 0U; gen < 4U; ++gen) {
        Vu8 h_lc(kN), h_ptok(sz(kN) * kPackedTokenBytesV71);
        Vf h_cw(kN), h_priv(sz(kN) * sz(kPrivFeatDim)), h_ret(sz(kN) * 4U);
        Vf h_qp(sz(kN) * 4U), h_sd(kN);
        for (u32 i = 0U; i < kN; ++i) {
            h_lc[i] = static_cast<u8>((i % 5U == 0U) ? 1U : 4U);
            h_cw[i] = (i % 7U == 0U) ? 0.0F : (0.5F + 0.1F * static_cast<float>((i + gen) % 4U));
            for (std::size_t j = 0U; j < kPackedTokenBytesV71; ++j) {
                h_ptok[sz(i) * kPackedTokenBytesV71 + j] =
                    static_cast<u8>((i * 13U + gen * 29U + j * 7U) & 0x3FU);
            }
            for (std::size_t j = 0U; j < sz(kPrivFeatDim); ++j) {
                h_priv[sz(i) * sz(kPrivFeatDim) + j] =
                    0.01F * static_cast<float>((static_cast<int>(i + j + gen) % 17) - 8);
            }
            const float a0 = 0.25F + 0.05F * static_cast<float>((i + gen) % 3U);
            h_ret[sz(i) * 4U + 0U] = a0;
            h_ret[sz(i) * 4U + 1U] = 0.25F;
            h_ret[sz(i) * 4U + 2U] = 0.25F;
            h_ret[sz(i) * 4U + 3U] = 0.75F - a0;
            // Include invalid sum <= 0.5 edge case on i % 6 == 0.
            const float qv = (i % 6U == 0U) ? 0.05F : 0.25F;
            for (std::size_t c = 0U; c < 4U; ++c) {
                h_qp[sz(i) * 4U + c] = qv;
            }
            // Exercise both raw-points (|r| > 10) scaling, small normalized, and NaN zeroing.
            h_sd[i] = (i % 9U == 0U)
                ? std::numeric_limits<float>::quiet_NaN()
                : ((i % 3U == 0U) ? (12000.0F * (i % 2U == 0U ? 1.0F : -1.0F))
                                  : (0.2F * static_cast<float>(static_cast<int>(i % 5U) - 2)));
        }
        cuda_check(
            cudaMemcpyAsync(
                arch.packed_tokens,
                h_ptok.data(),
                h_ptok.size(),
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d ptok"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.priv_f32,
                h_priv.data(),
                h_priv.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d priv"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.ret_v4,
                h_ret.data(),
                h_ret.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d ret"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.kyoku_start_p4,
                h_qp.data(),
                h_qp.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d qp"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.kyoku_score_delta,
                h_sd.data(),
                h_sd.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d sd"
        );
        f_cpu.push_from_archive(arch, kN, h_lc.data(), h_cw.data(), st);
        f_gpu.push_from_archive(arch, kN, h_lc.data(), h_cw.data(), st);
        EXPECT_EQ(f_gpu.num_slices(), f_cpu.num_slices());
        EXPECT_EQ(f_gpu.total_samples(), f_cpu.total_samples());
    }
    EXPECT_EQ(f_gpu.num_slices(), 3U);

    V71PpoOptions opt{};
    opt.minibatch = 16;
    opt.critic_steps_per_gen = 2;
    opt.critic_warmup_gens = 0;
    const V71RlPhaseValues ph{};
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(cfg, 16, 0, kFp32);

    const auto d_cpu =
        f_cpu.train_generation(opt, ph, 3ULL, 10ULL, 0x777ULL, p_cpu, e_cpu, o_cpu, tr, tws, st);
    const auto d_gpu =
        f_gpu.train_generation(opt, ph, 3ULL, 10ULL, 0x777ULL, p_gpu, e_gpu, o_gpu, tr, tws, st);
    cuda_check(cudaStreamDestroy(st), "destroy fifo stream");

    EXPECT_EQ(d_gpu.steps_completed, d_cpu.steps_completed);
    EXPECT_EQ(d_gpu.nonfinite_skips, d_cpu.nonfinite_skips);
    EXPECT_NEAR(d_gpu.mean_ce_loss, d_cpu.mean_ce_loss, 1.0e-6);
    EXPECT_NEAR(d_gpu.mean_hl_loss, d_cpu.mean_hl_loss, 1.0e-6);
    EXPECT_NEAR(d_gpu.last_grad_norm, d_cpu.last_grad_norm, 1.0e-6);
    const Vf w_cpu = d2h(p_cpu.f32_base(), p_cpu.total_numel());
    const Vf w_gpu = d2h(p_gpu.f32_base(), p_gpu.total_numel());
    const Vf ew_cpu = d2h(e_cpu.f32_base(), e_cpu.total_numel());
    const Vf ew_gpu = d2h(e_gpu.f32_base(), e_gpu.total_numel());
    for (std::size_t i = 0U; i < w_cpu.size(); ++i) {
        EXPECT_NEAR(w_gpu[i], w_cpu[i], 1.0e-6F);
        EXPECT_NEAR(ew_gpu[i], ew_cpu[i], 1.0e-6F);
    }
}

TEST(V71RlTest, WaveRl3EvalGpuKernelsBitExactParity) {
    constexpr int kG = 32;
    constexpr int kCapAct = 512;
    std::vector<std::uint16_t> h_slot(kG);
    Vu8 h_seat(kG), h_lc(kG), h_flags(kG), h_round(kG);
    std::vector<u32> h_off(kG);
    std::vector<i8> h_desc(sz(kCapAct) * 16U, i8{0});
    u32 cur_off = 0U;
    for (int d = 0; d < kG; ++d) {
        h_slot[sz(d)] = static_cast<std::uint16_t>(kG - 1 - d);
        h_seat[sz(d)] = static_cast<u8>(d & 3);
        h_lc[sz(d)] = static_cast<u8>((d % 5 == 0) ? 1 : (2 + (d % 4)));
        h_flags[sz(d)] = static_cast<u8>((d % 3 == 0) ? kStepFlagOppRiichi : 0U);
        h_round[sz(d)] = static_cast<u8>(d % 8);
        h_off[sz(d)] = cur_off;
        for (int k = 0; k < static_cast<int>(h_lc[sz(d)]); ++k) {
            const std::size_t cr = sz(cur_off + static_cast<u32>(k)) * 16U;
            h_desc[cr + 0U] = static_cast<i8>((d * 7 + k * 3 + 1) & 0x7F);
            // Cover pass(0), tedashi(1), tsumogiri(2), riichi(3), chi/pon/kan(4..6), ron(9), tsumo(10).
            static constexpr i8 kKinds[] = {0, 1, 2, 3, 4, 5, 6, 9, 10};
            h_desc[cr + 1U] = kKinds[(d + k * 2) % 9];
            h_desc[cr + 2U] = static_cast<i8>((d + k) % 4);
        }
        cur_off += h_lc[sz(d)];
    }

    // Build synthetic logits for all candidates (including NaN and ties).
    Vf h_all_logits(cur_off);
    for (u32 c = 0U; c < cur_off; ++c) {
        h_all_logits[c] = (c % 11U == 0U)
            ? std::numeric_limits<float>::quiet_NaN()
            : static_cast<float>((static_cast<int>(c * 17U) % 23) - 11) * 0.25F;
    }

    // CPU reference matching evaluator_v71.cpp exactly.
    std::vector<std::int32_t> ref_act(kG, 0);
    std::array<std::array<std::uint64_t, kEvalSideCombatSlots>, 2> ref_combat{};
    constexpr std::array<unsigned int, 13>
        kKindBit{8U, 1U, 1U, 2U, 4U, 4U, 4U, 0U, 0U, 0U, 0U, 0U, 0U};
    auto cpu_rec = [&](int d, int bk) {
        const int focal = static_cast<int>(h_slot[sz(d)]) & 3;
        const int seat = static_cast<int>(h_seat[sz(d)]);
        const int lc = static_cast<int>(h_lc[sz(d)]);
        const std::size_t off = h_off[sz(d)];
        const std::size_t cr = (off + sz(bk)) * 16U;
        const int ck = static_cast<int>(h_desc[cr + 1U]);
        const int sr = static_cast<int>(h_desc[cr + 2U]);
        auto& sc = ref_combat[(seat == focal) ? 0U : 1U];
        sc[0] += (ck == 9) ? 1U : 0U;
        sc[1] += (ck == 10) ? 1U : 0U;
        if (ck == 9 && sr >= 0 && sr < 4) {
            ++ref_combat[(((seat + sr) & 3) == focal) ? 0U : 1U][2];
        }
        if (lc <= 1) {
            return;
        }
        unsigned int lf = 0U;
        for (int k = 0; k < lc; ++k) {
            const int kd = static_cast<int>(h_desc[(off + sz(k)) * 16U + 1U]);
            lf |= (kd >= 0 && kd < 13) ? kKindBit[sz(kd)] : 0U;
        }
        sc[9] += (ck == 1) ? 1U : 0U;
        sc[10] += (ck == 2) ? 1U : 0U;
        const std::uint64_t tc = (ck >= 4 && ck <= 6) ? 1U : 0U;
        if ((lf & 12U) == 12U) {
            ++sc[5];
            sc[6] += tc;
            const std::size_t rb = std::min<std::size_t>(h_round[sz(d)] / 2U, 3U);
            ++sc[11U + rb];
            sc[15U + rb] += tc;
            if ((h_flags[sz(d)] & kStepFlagOppRiichi) != 0U) {
                ++sc[7];
                sc[8] += tc;
            }
        }
        if ((lf & 3U) == 3U) {
            ++sc[3];
            sc[4] += (ck == 3) ? 1U : 0U;
        }
    };
    u32 ref_cn = 0U, ref_ca = 0U, ref_rn = 0U, ref_ra = 0U;
    for (int d = 0; d < kG; ++d) {
        const int lc = static_cast<int>(h_lc[sz(d)]);
        const int sl = static_cast<int>(h_slot[sz(d)]);
        if (lc == 1) {
            ref_act[sz(sl)] = static_cast<u8>(h_desc[sz(h_off[sz(d)]) * 16U]);
            cpu_rec(d, 0);
        } else {
            const bool ic = ((sl & 3) == static_cast<int>(h_seat[sz(d)]));
            (ic ? ref_cn : ref_rn) += 1U;
            (ic ? ref_ca : ref_ra) += static_cast<u32>(lc);
            int bk = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < lc; ++k) {
                const float z = h_all_logits[h_off[sz(d)] + static_cast<u32>(k)];
                if (std::isfinite(z) && z > bv) {
                    bv = z;
                    bk = k;
                }
            }
            ref_act[sz(sl)] = static_cast<u8>(h_desc[(sz(h_off[sz(d)]) + sz(bk)) * 16U]);
            cpu_rec(d, bk);
        }
    }

    // GPU execution
    GpuArena ar;
    hydra3::ArenaPlanner pl;
    const std::size_t o_cur = pl.reserve<u32>(8U, 64U);
    const std::size_t o_sl = pl.reserve<std::uint16_t>(kG, 64U);
    const std::size_t o_u8 = pl.reserve<u8>(kG * 4U, 64U);
    const std::size_t o_off = pl.reserve<u32>(kG, 64U);
    const std::size_t o_desc = pl.reserve<i8>(sz(kCapAct) * 16U, 64U);
    const std::size_t o_ext = pl.reserve<std::int32_t>(kG, 64U);
    const std::size_t o_rows = pl.reserve<u32>(kG * 2U, 64U);
    const std::size_t o_comb = pl.reserve<unsigned long long>(2U * sz(kEvalSideCombatSlots), 64U);
    const std::size_t o_lg = pl.reserve<float>(kCapAct, 64U);
    ar.allocate(pl.total_bytes(256U));
    ar.zero_async(nullptr);

    auto* d_cur = ar.at<u32>(o_cur);
    const u32 na_val = static_cast<u32>(kG);
    cuda_check(cudaMemcpy(d_cur, &na_val, 4U, cudaMemcpyHostToDevice), "h2d na");
    auto* d_sl = ar.at<std::uint16_t>(o_sl);
    auto* d_seat = ar.at<u8>(o_u8);
    auto* d_lc = d_seat + kG;
    auto* d_fl = d_lc + kG;
    auto* d_rd = d_fl + kG;
    auto* d_off = ar.at<u32>(o_off);
    auto* d_desc = ar.at<i8>(o_desc);
    auto* d_ext = ar.at<std::int32_t>(o_ext);
    auto* d_cr = ar.at<u32>(o_rows);
    auto* d_rr = d_cr + kG;
    auto* d_cnt = d_cur + 4;
    auto* d_comb = ar.at<unsigned long long>(o_comb);
    auto* d_lg = ar.at<float>(o_lg);

    cuda_check(cudaMemcpy(d_sl, h_slot.data(), kG * 2U, cudaMemcpyHostToDevice), "h2d sl");
    cuda_check(cudaMemcpy(d_seat, h_seat.data(), kG, cudaMemcpyHostToDevice), "h2d seat");
    cuda_check(cudaMemcpy(d_lc, h_lc.data(), kG, cudaMemcpyHostToDevice), "h2d lc");
    cuda_check(cudaMemcpy(d_fl, h_flags.data(), kG, cudaMemcpyHostToDevice), "h2d fl");
    cuda_check(cudaMemcpy(d_rd, h_round.data(), kG, cudaMemcpyHostToDevice), "h2d rd");
    cuda_check(cudaMemcpy(d_off, h_off.data(), kG * 4U, cudaMemcpyHostToDevice), "h2d off");
    cuda_check(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        "h2d desc"
    );
    cuda_check(
        cudaMemcpy(d_lg, h_all_logits.data(), cur_off * 4U, cudaMemcpyHostToDevice),
        "h2d lg"
    );

    const V71EvalGpuViews
        ev{d_cur, d_sl, d_seat, d_lc, d_fl, d_rd, d_off, d_desc, d_ext, d_cr, d_rr, d_cnt, d_comb};
    launch_v71_eval_partition(ev, kG, nullptr);
    const auto g_cnt = d2h(d_cnt, 4U);
    ASSERT_EQ(g_cnt[0], ref_cn);
    ASSERT_EQ(g_cnt[1], ref_ca);
    ASSERT_EQ(g_cnt[2], ref_rn);
    ASSERT_EQ(g_cnt[3], ref_ra);

    // Run argmax+combat for both sides using direct gathered sub_off/sub_lc = orig off/lc.
    auto run_side = [&](const u32* d_rows, u32 ns) {
        if (ns == 0U) {
            return;
        }
        const auto rows_h = d2h(d_rows, ns);
        std::vector<u32> sub_off(ns);
        Vu8 sub_lc(ns);
        for (u32 i = 0U; i < ns; ++i) {
            sub_off[i] = h_off[rows_h[i]];
            sub_lc[i] = h_lc[rows_h[i]];
        }
        GpuArena tmp;
        hydra3::ArenaPlanner tp;
        const std::size_t oo = tp.reserve<u32>(ns, 64U);
        const std::size_t ol = tp.reserve<u8>(ns, 64U);
        tmp.allocate(tp.total_bytes(256U));
        cuda_check(
            cudaMemcpy(tmp.at<u32>(oo), sub_off.data(), ns * 4U, cudaMemcpyHostToDevice),
            "so"
        );
        cuda_check(cudaMemcpy(tmp.at<u8>(ol), sub_lc.data(), ns, cudaMemcpyHostToDevice), "sl");
        launch_v71_eval_argmax_combat(
            ev,
            d_rows,
            tmp.at<u32>(oo),
            tmp.at<u8>(ol),
            d_lg,
            static_cast<int>(ns),
            nullptr
        );
    };
    run_side(d_cr, g_cnt[0]);
    run_side(d_rr, g_cnt[2]);
    cuda_check(cudaDeviceSynchronize(), "eval gpu test sync");

    const auto gpu_act = d2h(d_ext, kG);
    const auto gpu_comb = d2h(d_comb, 2U * sz(kEvalSideCombatSlots));
    for (int g = 0; g < kG; ++g) {
        EXPECT_EQ(gpu_act[sz(g)], ref_act[sz(g)]) << "slot=" << g;
    }
    for (std::size_t s = 0U; s < 2U; ++s) {
        for (std::size_t k = 0U; k < sz(kEvalSideCombatSlots); ++k) {
            EXPECT_EQ(gpu_comb[s * sz(kEvalSideCombatSlots) + k], ref_combat[s][k])
                << "side=" << s << " slot=" << k;
        }
    }
}

TEST(V71RlTest, WaveRl4UnifiedLeagueBitExactParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.enable_belief_heads = false;
    V71ModelConfig pcfg = cfg;
    pcfg.is_priv_critic = true;

    V71PolicyParams cand(cfg, kFp32), opp0(cfg, kFp32), opp1(cfg, kFp32), priv(pcfg, kFp32);
    cand.init_seeded(0x4B01ULL);
    opp0.init_seeded(0x4B02ULL);
    opp1.init_seeded(0x4B03ULL);
    priv.init_seeded(0x4B04ULL);

    V71PolicyRunner runner(8U << 20U, false);
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    constexpr int kSubG = 4;
    constexpr int kTotG = kSubG * 3;
    constexpr int kSlotOff = 2;
    const std::vector<V71LeagueSubCohort> cohorts{
        {&opp0, "opp0_a", kSubG, 0},
        {&opp1, "opp1", kSubG, 1},
        {&opp0, "opp0_b", kSubG, 2},
    };

    Arch a_seq(16384U, 16384U * 16U, kSlotOff + kTotG);
    Arch a_uni(16384U, 16384U * 16U, kSlotOff + kTotG);
    a_seq.reset_cursors();
    a_uni.reset_cursors();

    V71LeagueRolloutCollector col_seq(cfg, kTotG, kFp32, &pcfg);
    V71LeagueRolloutCollector col_uni(cfg, kTotG, kFp32, &pcfg);
    col_seq.set_crn_group(2);
    col_uni.set_crn_group(2);
    col_seq.set_unified_cohorts(0);
    col_uni.set_unified_cohorts(1);

    const auto st_seq = col_seq.collect_pfsp_cohorts(
        ts.view,
        cand,
        runner,
        a_seq,
        cohorts,
        0x51A7ULL,
        1.0F,
        kSlotOff,
        &priv
    );
    const auto st_uni = col_uni.collect_pfsp_cohorts(
        ts.view,
        cand,
        runner,
        a_uni,
        cohorts,
        0x51A7ULL,
        1.0F,
        kSlotOff,
        &priv
    );

    EXPECT_EQ(st_uni.total_games, st_seq.total_games);
    EXPECT_EQ(st_uni.focal_decisions, st_seq.focal_decisions);
    EXPECT_EQ(st_uni.focal_candidates, st_seq.focal_candidates);
    EXPECT_EQ(st_uni.cand_overflows, st_seq.cand_overflows);
    for (std::size_t s = 0U; s < cohorts.size(); ++s) {
        EXPECT_EQ(st_uni.sub_games[s], st_seq.sub_games[s]);
        EXPECT_DOUBLE_EQ(st_uni.sub_focal_mean_rank[s], st_seq.sub_focal_mean_rank[s]);
    }

    const std::size_t n4 = sz(kSlotOff + kTotG) * 4U;
    const auto sc_seq = d2h(a_seq.d_scores4, n4);
    const auto sc_uni = d2h(a_uni.d_scores4, n4);
    const auto rk_seq = d2h(a_seq.d_ranks4, n4);
    const auto rk_uni = d2h(a_uni.d_ranks4, n4);
    for (std::size_t i = sz(kSlotOff) * 4U; i < n4; ++i) {
        EXPECT_EQ(sc_uni[i], sc_seq[i]) << "score idx=" << i;
        EXPECT_EQ(rk_uni[i], rk_seq[i]) << "rank idx=" << i;
    }

    // Verify per-game focal trajectories match step-by-step via traj_head -> prev_dec.
    const u32 nd = st_seq.focal_decisions;
    ASSERT_GT(nd, 0U);
    const auto head_seq = d2h(a_seq.traj_head, n4);
    const auto head_uni = d2h(a_uni.traj_head, n4);
    const auto prev_seq = d2h(a_seq.prev_dec, nd);
    const auto prev_uni = d2h(a_uni.prev_dec, nd);
    const auto ch_seq = d2h(a_seq.chosen_idx, nd);
    const auto ch_uni = d2h(a_uni.chosen_idx, nd);
    const auto lc_seq = d2h(a_seq.legal_count, nd);
    const auto lc_uni = d2h(a_uni.legal_count, nd);
    const auto lp_seq = d2h(a_seq.old_logp, nd);
    const auto lp_uni = d2h(a_uni.old_logp, nd);
    const auto v4_seq = d2h(a_seq.old_value4_logits, sz(nd) * 4U);
    const auto v4_uni = d2h(a_uni.old_value4_logits, sz(nd) * 4U);
    for (std::size_t key = sz(kSlotOff) * 4U; key < n4; ++key) {
        std::int32_t p0 = head_seq[key];
        std::int32_t p1 = head_uni[key];
        while (p0 >= 0 && p1 >= 0) {
            const auto i0 = static_cast<std::size_t>(p0);
            const auto i1 = static_cast<std::size_t>(p1);
            EXPECT_EQ(ch_uni[i1], ch_seq[i0]);
            EXPECT_EQ(lc_uni[i1], lc_seq[i0]);
            EXPECT_NEAR(lp_uni[i1], lp_seq[i0], 1.0e-5F);
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_NEAR(v4_uni[i1 * 4U + l], v4_seq[i0 * 4U + l], 1.0e-5F);
            }
            p0 = prev_seq[i0];
            p1 = prev_uni[i1];
        }
        EXPECT_EQ(p0, p1) << "trajectory length mismatch for key=" << key;
    }

    // Verify CRN opponent critic table matches across all slots/seats/keys.
    const std::size_t c_base = sz(kSlotOff) * 4U * sz(kCrnKeyCount);
    const std::size_t c_cnt = sz(kTotG) * 4U * sz(kCrnKeyCount);
    const auto seen_seq = d2h(a_seq.crn_opp_seen + c_base, c_cnt);
    const auto seen_uni = d2h(a_uni.crn_opp_seen + c_base, c_cnt);
    const auto ov4_seq = d2h(a_seq.crn_opp_v4_logits + c_base * 4U, c_cnt * 4U);
    const auto ov4_uni = d2h(a_uni.crn_opp_v4_logits + c_base * 4U, c_cnt * 4U);
    int seen_n = 0;
    for (std::size_t i = 0U; i < c_cnt; ++i) {
        EXPECT_EQ(seen_uni[i], seen_seq[i]);
        if (seen_seq[i] != 0U) {
            ++seen_n;
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_NEAR(ov4_uni[i * 4U + l], ov4_seq[i * 4U + l], 1.0e-5F);
            }
        }
    }
    EXPECT_GT(seen_n, 0);
}

TEST(V71RlTest, UnifiedLeaguePartitionScatterSanitizerSmoke) {
    // Minimal 4-game unified-cohort smoke so v71_pfsp_unified_part_k and
    // v71_league_pfsp_scatter_kernel stay covered under default uncapped racecheck.
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.enable_belief_heads = false;
    V71ModelConfig pcfg = cfg;
    pcfg.is_priv_critic = true;

    V71PolicyParams cand(cfg, kFp32), opp0(cfg, kFp32), opp1(cfg, kFp32), priv(pcfg, kFp32);
    cand.init_seeded(0x5B01ULL);
    opp0.init_seeded(0x5B02ULL);
    opp1.init_seeded(0x5B03ULL);
    priv.init_seeded(0x5B04ULL);

    V71PolicyRunner runner(8U << 20U, false);
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    constexpr int kSubG = 2;
    constexpr int kTotG = kSubG * 2;
    const std::vector<V71LeagueSubCohort> cohorts{
        {&opp0, "opp0", kSubG, 0},
        {&opp1, "opp1", kSubG, 1},
    };
    Arch a_uni(8192U, 8192U * 16U, kTotG);
    a_uni.reset_cursors();
    V71LeagueRolloutCollector col_uni(cfg, kTotG, kFp32, &pcfg);
    col_uni.set_crn_group(2);
    col_uni.set_unified_cohorts(1);
    col_uni.set_max_turns(8);
    const auto st =
        col_uni
            .collect_pfsp_cohorts(ts.view, cand, runner, a_uni, cohorts, 0x61A7ULL, 1.0F, 0, &priv);
    EXPECT_EQ(st.total_games, static_cast<u32>(kTotG));
    EXPECT_GT(st.focal_decisions, 0U);
}

}  // namespace
