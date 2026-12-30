#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../cuda/detail/token_pack.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/league.hpp"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using hydra3::cuda_check;
using hydra3::GpuArena;

__global__ void test_pack_unpack_roundtrip_kernel(
    const u16* __restrict__ src_bf16,
    u8* __restrict__ packed_buf,
    u16* __restrict__ dst_bf16
) {
    hydra3::kernels::detail::pack_token_block_bf16_to_816b(src_bf16, packed_buf);
    __syncthreads();
    hydra3::kernels::detail::unpack_token_block_816b_to_bf16(packed_buf, dst_bf16);
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "test upload"
        );
    }
}

template <typename T>
std::vector<T> download(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(
            cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost),
            "test download"
        );
    }
    return out;
}

template <typename T>
GpuArena make_dev(const std::vector<T>& src) {
    GpuArena a(std::max<std::size_t>(src.size(), 1U) * sizeof(T));
    upload(a.at<T>(0U), src);
    return a;
}

u16 bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

float ref_utility_from_rank(u8 rank, int critic_classes, float ppo_lambda) {
    if (critic_classes != 4) {
        return 2.5f - static_cast<float>(rank);
    }
    const int cls = (rank < 1U) ? 0 : ((rank > 4U) ? 3 : static_cast<int>(rank) - 1);
    const float raw = (cls == 0) ? 6.0f : ((cls == 1) ? 3.0f : ((cls == 3) ? -ppo_lambda : 0.0f));
    return raw * (1.0f / 6.0f);
}

hydra3::ModelConfig make_small_v7_cfg() {
    hydra3::ModelConfig cfg{};
    cfg.scorer = hydra3::ScorerKind::Edit;
    cfg.width = 64;
    cfg.depth = 2;
    cfg.heads = 2;
    cfg.ff = 128;
    cfg.critic_classes = 4;
    cfg.gated_attn = true;
    cfg.attn_res = true;
    cfg.validate();
    return cfg;
}

TEST(V7RlTest, TokenPackRoundTripV7) {
    constexpr std::size_t kElems = hydra3::kernels::detail::kUnpackedTokenElems;
    std::vector<u16> h_src(kElems, 0U);
    std::mt19937_64 rng(202607U);

    for (std::size_t r = 0U; r < 34U; ++r) {
        const std::size_t base = r * 48U;
        h_src[base + 0U] = bf16_bits(static_cast<float>((r + rng()) % 5U));
        h_src[base + 1U] = bf16_bits((r % 2U == 0U) ? 1.0f : 0.0f);
        h_src[base + 2U] = bf16_bits((r % 3U == 0U) ? 1.0f : 0.0f);
        h_src[base + 3U] = bf16_bits((r % 5U == 0U) ? 1.0f : 0.0f);
        h_src[base + 4U] = bf16_bits(static_cast<float>(r % 5U));
        h_src[base + 5U] = bf16_bits((r % 4U == 0U) ? 1.0f : 0.0f);
        for (std::size_t d = 6U; d <= 10U; ++d) {
            h_src[base + d] = bf16_bits(((r + d) % 7U == 0U) ? 1.0f : 0.0f);
        }
        for (std::size_t j = 0U; j < 4U; ++j) {
            const std::size_t cb = base + 11U + j * 9U;
            const bool present = ((r + j) % 2U == 0U);
            h_src[cb + 0U] = bf16_bits(present ? 1.0f : 0.0f);
            h_src[cb + 1U] = bf16_bits(static_cast<float>((r + j) % 8U));
            h_src[cb + 2U] = bf16_bits(static_cast<float>((r * 2U + j) % 4U));
            h_src[cb + 3U] = bf16_bits(static_cast<float>((r * 3U + j) % 4U));
            const auto e_cnt = static_cast<u32>((r * 11U + j * 37U) % 202U);
            const auto c_cnt = static_cast<u32>((r * 19U + j * 23U) % 202U);
            h_src[cb + 4U] =
                (e_cnt > 0U) ? bf16_bits(static_cast<float>(e_cnt) * (1.0f / 201.0f)) : 0U;
            h_src[cb + 5U] =
                (c_cnt > 0U) ? bf16_bits(static_cast<float>(c_cnt) * (1.0f / 201.0f)) : 0U;
            h_src[cb + 6U] = bf16_bits(((r + j) % 3U == 0U) ? 1.0f : 0.0f);
            h_src[cb + 7U] = bf16_bits(((r + j) % 4U == 0U) ? 1.0f : 0.0f);
            h_src[cb + 8U] = bf16_bits(static_cast<float>((r + j * 3U) % 16U));
        }
        // tile[r][47]: riichi_tile_present
        h_src[base + 47U] = bf16_bits((r % 3U == 0U) ? 1.0f : 0.0f);
    }

    for (std::size_t s = 0U; s < 4U; ++s) {
        const std::size_t base = (34U + s) * 48U;
        for (std::size_t c = 0U; c < 20U; ++c) {
            h_src[base + c] = bf16_bits(0.125f * static_cast<float>(s * 20U + c) - 4.0f);
        }
        // seat[s][20]: riichi_called
        h_src[base + 20U] = bf16_bits((s == 0U || s == 2U) ? 1.0f : 0.0f);
    }
    for (std::size_t c = 0U; c < 16U; ++c) {
        h_src[38U * 48U + c] = bf16_bits(static_cast<float>(c) * 0.25f - 1.5f);
    }

    GpuArena d_src(kElems * sizeof(u16));
    GpuArena d_pack(hydra3::kernels::detail::kPackedTokenBytes);
    GpuArena d_dst(kElems * sizeof(u16));
    upload(d_src.at<u16>(0U), h_src);
    test_pack_unpack_roundtrip_kernel<<<1U, 128U>>>(
        d_src.at<u16>(0U),
        d_pack.at<u8>(0U),
        d_dst.at<u16>(0U)
    );
    cuda_check(cudaDeviceSynchronize(), "token pack roundtrip sync");

    const auto h_dst = download(d_dst.at<u16>(0U), kElems);
    for (std::size_t i = 0U; i < kElems; ++i) {
        ASSERT_EQ(h_dst[i], h_src[i]) << "mismatch at flat token idx " << i;
    }
    EXPECT_EQ(h_dst[0U * 48U + 47U], bf16_bits(1.0f));
    EXPECT_EQ(h_dst[34U * 48U + 20U], bf16_bits(1.0f));
    EXPECT_EQ(h_dst[35U * 48U + 20U], bf16_bits(0.0f));
    EXPECT_EQ(h_dst[36U * 48U + 20U], bf16_bits(1.0f));
}

TEST(V7RlTest, LrScheduleAndCriticOnlyFreeze) {
    // Part A: warmup + cosine decay + min_lr clamp in AdamW
    constexpr std::size_t kN = 16U;
    GpuArena d_p = make_dev(std::vector<float>(kN, 1.0f));
    GpuArena d_m(kN * sizeof(float));
    GpuArena d_v(kN * sizeof(float));
    GpuArena d_g = make_dev(std::vector<float>(kN, 0.25f));
    GpuArena d_b(kN * sizeof(__nv_bfloat16));
    GpuArena d_ss(sizeof(float) + sizeof(u32));
    GpuArena d_ep(sizeof(u32));
    GpuArena d_st(sizeof(u32));
    d_m.zero_async(nullptr);
    d_v.zero_async(nullptr);
    d_ep.zero_async(nullptr);
    d_st.zero_async(nullptr);

    constexpr float kLr = 1e-2f, kMinLr = 1e-3f, kB1 = 0.9f, kB2 = 0.999f, kEps = 1e-8f;
    constexpr u32 kWarmup = 4U, kTotal = 10U;
    float ref_p = 1.0f, ref_m = 0.0f, ref_v = 0.0f;

    for (u32 step = 1U; step <= 12U; ++step) {
        hydra3::kernels::launch_gradnorm_and_adamw_vec4(
            d_p.at<float>(0U),
            d_m.at<float>(0U),
            d_v.at<float>(0U),
            d_g.at<float>(0U),
            d_b.at<__nv_bfloat16>(0U),
            kN,
            kLr,
            kB1,
            kB2,
            kEps,
            0.0f,
            10.0f,
            d_ss.at<float>(0U),
            d_ss.at<u32>(sizeof(float)),
            d_ep.at<u32>(0U),
            d_st.at<u32>(0U),
            nullptr,
            kMinLr,
            kWarmup,
            kTotal,
            0U
        );
        cuda_check(cudaDeviceSynchronize(), "adamw schedule step");

        float eff_lr = kLr;
        if (step <= kWarmup) {
            eff_lr = kLr * (static_cast<float>(step) / static_cast<float>(kWarmup));
        } else {
            const float prog = std::min(
                1.0f,
                std::max(
                    0.0f,
                    static_cast<float>(step - kWarmup) / static_cast<float>(kTotal - kWarmup)
                )
            );
            eff_lr =
                kMinLr + 0.5f * (kLr - kMinLr) * (1.0f + std::cos(3.14159265358979323846f * prog));
        }
        const float bc1 = 1.0f - std::pow(kB1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(kB2, static_cast<float>(step));
        ref_m = kB1 * ref_m + (1.0f - kB1) * 0.25f;
        ref_v = kB2 * ref_v + (1.0f - kB2) * (0.25f * 0.25f);
        ref_p -= (eff_lr / bc1) * ref_m / (std::sqrt(ref_v) / std::sqrt(bc2) + kEps);

        const auto got_p = download(d_p.at<float>(0U), kN);
        EXPECT_NEAR(got_p[0], ref_p, 1e-6f) << "failed at LR schedule step " << step;
    }

    // Part B: critic_only freezes encoder/actor weights bit-exact
    const auto cfg = make_small_v7_cfg();
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, 123ULL);
    hydra3::PolicyOptimState optim(params);
    hydra3::PolicyTrainer trainer(8U * 1024U * 1024U, false);
    constexpr int kB = 16, kCandCap = 64;
    hydra3::PolicyTrainWorkspace ws(cfg, kB, kCandCap, false, false);

    const std::size_t p_n = params.padded_numel(), critic_off = params.critic_param_offset();
    ASSERT_GT(critic_off, 0U);
    ASSERT_LT(critic_off, p_n);
    const auto p_before = download(params.fp32_base(), p_n);

    std::vector<u32> h_off(kB);
    std::vector<float> h_tgt(kB, 1.5f);
    for (int i = 0; i < kB; ++i) {
        h_off[static_cast<std::size_t>(i)] = static_cast<u32>(i * 3);
        h_tgt[static_cast<std::size_t>(i)] = 1.5f - static_cast<float>(i % 4);
    }
    GpuArena g_tok =
        make_dev(std::vector<u16>(static_cast<std::size_t>(kB) * 1872U, bf16_bits(0.5f)));
    GpuArena g_desc = make_dev(
        std::vector<std::int8_t>(static_cast<std::size_t>(kB) * 3U * hydra3::kActionWidth, 1)
    );
    GpuArena g_off = make_dev(h_off);
    GpuArena g_lc = make_dev(std::vector<u8>(kB, 3U));
    GpuArena g_ch = make_dev(std::vector<u8>(kB, 0U));
    GpuArena g_tgt = make_dev(h_tgt);
    GpuArena g_olp = make_dev(std::vector<float>(kB, -1.0f));
    GpuArena g_oval = make_dev(std::vector<float>(kB, 0.2f));

    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;
    ppo_cfg.critic_only = true;
    ppo_cfg.value_coef = 0.5f;
    hydra3::OptimizerConfig opt_cfg{};
    opt_cfg.lr = 1e-3f;

    trainer.prepare_bf16(cfg, kB, kCandCap, nullptr, false);
    trainer.forward_backward_bf16(
        params,
        optim,
        ws,
        reinterpret_cast<const __nv_bfloat16*>(g_tok.at<u16>(0U)),
        g_desc.at<std::int8_t>(0U),
        g_off.at<u32>(0U),
        g_lc.at<u8>(0U),
        g_ch.at<u8>(0U),
        g_tgt.at<float>(0U),
        g_olp.at<float>(0U),
        g_oval.at<float>(0U),
        kB,
        kCandCap,
        ppo_cfg,
        nullptr
    );
    trainer.step_optimizer_bf16(params, optim, opt_cfg, nullptr, true);
    cuda_check(cudaDeviceSynchronize(), "critic_only step sync");

    const auto nf = download(optim.d_epoch_nonfinite(), 1U);
    EXPECT_EQ(nf[0], 0U);
    const auto p_after = download(params.fp32_base(), p_n);
    for (std::size_t i = 0U; i < critic_off; ++i) {
        ASSERT_EQ(p_after[i], p_before[i]) << "actor/encoder param drifted at idx " << i;
    }
    float max_critic_diff = 0.0f;
    for (std::size_t i = critic_off; i < p_n; ++i) {
        ASSERT_TRUE(std::isfinite(p_after[i]));
        max_critic_diff = std::max(max_critic_diff, std::fabs(p_after[i] - p_before[i]));
    }
    EXPECT_GT(max_critic_diff, 1e-6f);
}

TEST(V7RlTest, GaeEasyPpoAtaraxosAndAnchorKl) {
    // Part A: anchor logp check
    constexpr int kBatch = 6;
    const std::vector<u8> h_lc_a{1U, 3U, 5U, 1U, 37U, 4U};
    const std::vector<u8> h_ch_a{0U, 2U, 1U, 0U, 19U, 3U};
    std::vector<u32> h_off_a(kBatch);
    int n_cand_a = 0;
    for (int i = 0; i < kBatch; ++i) {
        h_off_a[static_cast<std::size_t>(i)] = static_cast<u32>(n_cand_a);
        n_cand_a += static_cast<int>(h_lc_a[static_cast<std::size_t>(i)]);
    }
    std::mt19937_64 rng(77U);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_log_a(static_cast<std::size_t>(n_cand_a));
    for (float& v : h_log_a) {
        v = dist(rng);
    }

    GpuArena d_loga = make_dev(h_log_a), d_offa = make_dev(h_off_a);
    GpuArena d_lca = make_dev(h_lc_a), d_cha = make_dev(h_ch_a);
    GpuArena d_out_lp(kBatch * sizeof(float));
    hydra3::kernels::launch_compute_anchor_logp(
        d_loga.at<float>(0U),
        d_offa.at<u32>(0U),
        d_lca.at<u8>(0U),
        d_cha.at<u8>(0U),
        d_out_lp.at<float>(0U),
        kBatch,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "anchor logp test sync");
    const auto got_alp = download(d_out_lp.at<float>(0U), kBatch);
    for (int i = 0; i < kBatch; ++i) {
        const int lc = static_cast<int>(h_lc_a[static_cast<std::size_t>(i)]);
        if (lc <= 1) {
            EXPECT_FLOAT_EQ(got_alp[static_cast<std::size_t>(i)], 0.0f);
        } else {
            const u32 off = h_off_a[static_cast<std::size_t>(i)];
            float mx = -1e30f;
            for (int k = 0; k < lc; ++k) {
                mx = std::max(mx, h_log_a[off + static_cast<u32>(k)]);
            }
            double se = 0.0;
            for (int k = 0; k < lc; ++k) {
                se += std::exp(static_cast<double>(h_log_a[off + static_cast<u32>(k)] - mx));
            }
            const double ref_lp =
                static_cast<double>(h_log_a[off + h_ch_a[static_cast<std::size_t>(i)]]) -
                (static_cast<double>(mx) + std::log(se));
            EXPECT_NEAR(got_alp[static_cast<std::size_t>(i)], static_cast<float>(ref_lp), 1e-5f);
        }
    }

    // Part B: 8-game (2 CRN blocks) GAE + EasyPPO CRN + Ataraxos + anchor KL
    constexpr int kGames = 8;
    constexpr int kTraj = kGames * 4;
    // Block 0 (games 0..3): identical ranks per seat (0 variance); Block 1 (games 4..7): high variance on seat 0
    const std::vector<u8> h_ranks{
        1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
        1, 2, 3, 4, 4, 1, 2, 3, 1, 4, 2, 3, 4, 2, 1, 3,
    };

    // 3 decisions per trajectory = 96 decisions; mark traj 0 dec 0 as lc=1, dec 1 as high-lev (sf=2),
    // traj 4 dec 0 as round_id=7 (high-lev).
    constexpr int kSteps = 3;
    constexpr int kDec = kTraj * kSteps;
    std::vector<u16> h_slot(kDec);
    std::vector<u8> h_seat(kDec);
    std::vector<u8> h_lc(kDec, 4U);
    std::vector<u8> h_rid(kDec, 1U);
    std::vector<u8> h_sf(kDec, 0U);
    std::vector<i32> h_prev(kDec, -1);
    std::vector<i32> h_thead(kTraj, -1);
    std::vector<float> h_olp(kDec, -1.2f);
    std::vector<float> h_oval(kDec, 0.1f);
    std::vector<float> h_alp(kDec, -1.5f);

    for (int tid = 0; tid < kTraj; ++tid) {
        const int g = tid >> 2;
        const int s = tid & 3;
        i32 prev = -1;
        for (int t = 0; t < kSteps; ++t) {
            const int d = tid * kSteps + t;
            h_slot[static_cast<std::size_t>(d)] = static_cast<u16>(g);
            h_seat[static_cast<std::size_t>(d)] = static_cast<u8>(s);
            h_prev[static_cast<std::size_t>(d)] = prev;
            prev = d;
            h_oval[static_cast<std::size_t>(d)] = 0.05f * static_cast<float>((tid + t) % 7 - 3);
            h_olp[static_cast<std::size_t>(d)] = -0.8f - 0.1f * static_cast<float>(t);
            h_alp[static_cast<std::size_t>(d)] = -1.1f;
        }
        h_thead[static_cast<std::size_t>(tid)] = prev;
    }
    h_lc[0] = 1U;
    h_sf[1] = 2U;
    h_rid[4 * kSteps + 0] = 7U;

    constexpr int kCriticC = 4;
    constexpr float kLam = 12.0f;
    constexpr float kGamma = 1.0f;
    constexpr float kGaeLam = 0.95f;
    constexpr float kKl = 0.05f;
    constexpr float kKeep = 0.5f;

    // CPU reference for GAE + stats
    std::vector<float> ref_adv(kDec, 0.0f);
    double su = 0.0, su2 = 0.0, serr2 = 0.0, cnt_all = 0.0;
    double sa = 0.0, sa2 = 0.0, skl = 0.0, cnt_act = 0.0;
    for (int tid = 0; tid < kTraj; ++tid) {
        const float u =
            ref_utility_from_rank(h_ranks[static_cast<std::size_t>(tid)], kCriticC, kLam);
        float gae = 0.0f;
        float v_next = 0.0f;
        bool has_next = false;
        for (i32 d = h_thead[static_cast<std::size_t>(tid)]; d >= 0;
             d = h_prev[static_cast<std::size_t>(d)]) {
            const bool is_act = (h_lc[static_cast<std::size_t>(d)] > 1U);
            const float v_cur = h_oval[static_cast<std::size_t>(d)];
            const float rkl = is_act
                ? std::clamp(
                      h_olp[static_cast<std::size_t>(d)] - h_alp[static_cast<std::size_t>(d)],
                      -10.0f,
                      10.0f
                  )
                : 0.0f;
            const float r = (has_next ? 0.0f : u) - kKl * rkl;
            const float delta = r + kGamma * v_next - v_cur;
            gae = delta + kGamma * kGaeLam * gae;
            ref_adv[static_cast<std::size_t>(d)] = gae;
            su += static_cast<double>(u);
            su2 += static_cast<double>(u) * static_cast<double>(u);
            const double derr = static_cast<double>(u - v_cur);
            serr2 += derr * derr;
            cnt_all += 1.0;
            if (is_act) {
                sa += static_cast<double>(gae);
                sa2 += static_cast<double>(gae) * static_cast<double>(gae);
                skl += static_cast<double>(rkl);
                cnt_act += 1.0;
            }
            v_next = v_cur;
            has_next = true;
        }
    }
    const double mean_u = su / cnt_all;
    const double ref_ev = 1.0 - (serr2 / cnt_all) / (su2 / cnt_all - mean_u * mean_u);
    const double ref_am = sa / cnt_act;
    const double ref_as = std::sqrt(sa2 / cnt_act - ref_am * ref_am);
    const double ref_kl = skl / cnt_act;

    GpuArena d_slot = make_dev(h_slot), d_seat = make_dev(h_seat), d_lc = make_dev(h_lc);
    GpuArena d_rid = make_dev(h_rid), d_sf = make_dev(h_sf), d_prev = make_dev(h_prev);
    GpuArena d_thead = make_dev(h_thead), d_ranks = make_dev(h_ranks);
    GpuArena d_olp = make_dev(h_olp), d_oval = make_dev(h_oval), d_alp = make_dev(h_alp);
    GpuArena d_tgt(kDec * sizeof(float)), d_adv(kDec * sizeof(float));
    GpuArena d_aw(kDec * sizeof(float)), d_cw(kDec * sizeof(float));
    GpuArena d_tcw(kTraj * sizeof(float)),
        d_scr(hydra3::kernels::kAdvScratchDoubles * sizeof(double));

    hydra3::kernels::PpoAdvConfig cfg{};
    cfg.games = kGames;
    cfg.num_dec = kDec;
    cfg.critic_classes = kCriticC;
    cfg.crn_group = 4;
    cfg.ppo_lambda = kLam;
    cfg.gamma = kGamma;
    cfg.gae_lambda = kGaeLam;
    cfg.kl_coef = kKl;
    cfg.actor_keep_frac = kKeep;
    cfg.adv_norm = true;
    cfg.easyppo_norm = true;

    auto run_adv = [&]() {
        return hydra3::kernels::launch_prepare_ppo_advantages_and_weights(
            cfg,
            d_slot.at<u16>(0U),
            d_seat.at<u8>(0U),
            d_lc.at<u8>(0U),
            d_rid.at<u8>(0U),
            d_sf.at<u8>(0U),
            d_prev.at<i32>(0U),
            d_thead.at<i32>(0U),
            d_ranks.at<u8>(0U),
            d_olp.at<float>(0U),
            d_oval.at<float>(0U),
            d_alp.at<float>(0U),
            d_tgt.at<float>(0U),
            d_adv.at<float>(0U),
            d_aw.at<float>(0U),
            d_cw.at<float>(0U),
            d_tcw.at<float>(0U),
            d_scr.at<double>(0U),
            nullptr
        );
    };
    const auto stats = run_adv();

    EXPECT_NEAR(stats.critic_ev, ref_ev, 1e-4);
    EXPECT_NEAR(stats.mean_kl_anchor, ref_kl, 1e-5);
    EXPECT_GE(stats.critic_weight_min, 0.25);
    EXPECT_LE(stats.critic_weight_max, 4.0);
    EXPECT_EQ(stats.actor_total, static_cast<std::uint64_t>(cnt_act));
    EXPECT_GE(stats.actor_kept_frac, 0.45);
    EXPECT_LE(stats.actor_kept_frac, 0.65);

    const auto got_adv = download(d_adv.at<float>(0U), kDec);
    const auto got_aw = download(d_aw.at<float>(0U), kDec);
    const auto got_cw = download(d_cw.at<float>(0U), kDec);
    for (int d = 0; d < kDec; ++d) {
        const float expected = static_cast<float>(
            (static_cast<double>(ref_adv[static_cast<std::size_t>(d)]) - ref_am) / (ref_as + 1e-6)
        );
        EXPECT_NEAR(got_adv[static_cast<std::size_t>(d)], expected, 1e-4f);
    }
    EXPECT_FLOAT_EQ(got_aw[0], 0.0f);  // lc <= 1 forced move
    EXPECT_FLOAT_EQ(got_aw[1], 1.0f);  // step_flags & 2 high leverage
    EXPECT_FLOAT_EQ(got_aw[4 * kSteps], 1.0f);  // round_id >= 7 high leverage
    // Block 0 (game 0, zero variance across wall copies) > Block 1 (game 4, high variance on seat 0)
    EXPECT_GT(got_cw[0], got_cw[4 * 4 * kSteps]);

    // Verify anchor KL is still reported accurately when kl_coef == 0.0f.
    cfg.kl_coef = 0.0f;
    const auto stats_kl0 = run_adv();
    EXPECT_NEAR(stats_kl0.mean_kl_anchor, ref_kl, 1e-5);
    EXPECT_GT(stats_kl0.mean_kl_anchor_abs, 0.0);
}

TEST(V7RlTest, ChordParabolicAndBcEvalMetrics) {
    constexpr int kBatch = 8;
    const std::vector<u8> h_lc{3U, 5U, 1U, 12U, 4U, 2U, 6U, 8U};
    const std::vector<u8> h_ch{1U, 3U, 0U, 7U, 2U, 1U, 4U, 0U};
    std::vector<u32> h_off(kBatch);
    int n_cand = 0;
    for (int i = 0; i < kBatch; ++i) {
        h_off[static_cast<std::size_t>(i)] = static_cast<u32>(n_cand);
        n_cand += static_cast<int>(h_lc[static_cast<std::size_t>(i)]);
    }

    std::mt19937_64 rng(909U);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_logits(static_cast<std::size_t>(n_cand));
    std::vector<float> h_vals(static_cast<std::size_t>(kBatch) * 4U);
    std::vector<float> h_tgt(kBatch);
    for (float& x : h_logits) {
        x = dist(rng);
    }
    for (float& x : h_vals) {
        x = dist(rng);
    }
    for (int i = 0; i < kBatch; ++i) {
        h_tgt[static_cast<std::size_t>(i)] = 1.5f - static_cast<float>(i % 4);
    }

    GpuArena d_log = make_dev(h_logits), d_val = make_dev(h_vals), d_off = make_dev(h_off);
    GpuArena d_lc = make_dev(h_lc), d_ch = make_dev(h_ch), d_tgt = make_dev(h_tgt);
    GpuArena d_dl_plain(h_logits.size() * sizeof(float)),
        d_dl_chord(h_logits.size() * sizeof(float));
    GpuArena d_dv(h_vals.size() * sizeof(float)),
        d_met(hydra3::slot_idx(hydra3::LossMetricSlot::Count) * sizeof(float)), d_act(sizeof(u32));
    GpuArena d_m7(7U * sizeof(double));
    d_m7.zero_async(nullptr);

    hydra3::kernels::launch_ppo_or_bc_loss_bwd(
        d_log.at<float>(0U),
        nullptr,
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_ch.at<u8>(0U),
        d_tgt.at<float>(0U),
        nullptr,
        nullptr,
        d_dl_plain.at<float>(0U),
        d_dv.at<float>(0U),
        d_met.at<float>(0U),
        d_act.at<u32>(0U),
        kBatch,
        n_cand,
        true,
        0.2f,
        0.0f,
        0.0f,
        nullptr,
        4,
        12.0f,
        nullptr,
        nullptr,
        nullptr,
        false,
        false
    );
    hydra3::kernels::launch_ppo_or_bc_loss_bwd(
        d_log.at<float>(0U),
        nullptr,
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_ch.at<u8>(0U),
        d_tgt.at<float>(0U),
        nullptr,
        nullptr,
        d_dl_chord.at<float>(0U),
        d_dv.at<float>(0U),
        d_met.at<float>(0U),
        d_act.at<u32>(0U),
        kBatch,
        n_cand,
        true,
        0.2f,
        0.0f,
        0.0f,
        nullptr,
        4,
        12.0f,
        nullptr,
        nullptr,
        nullptr,
        true,
        false
    );
    hydra3::kernels::launch_bc_eval_metrics(
        d_log.at<float>(0U),
        d_val.at<float>(0U),
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_ch.at<u8>(0U),
        d_tgt.at<float>(0U),
        kBatch,
        4,
        d_m7.at<double>(0U),
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "chord & bc eval sync");

    const auto dl_plain = download(d_dl_plain.at<float>(0U), h_logits.size());
    const auto dl_chord = download(d_dl_chord.at<float>(0U), h_logits.size());
    const auto m7 = download(d_m7.at<double>(0U), 7U);

    double ref_ce = 0.0, ref_top1 = 0.0, ref_ent = 0.0, ref_vl = 0.0, ref_br = 0.0;
    int ref_act = 0;
    for (int i = 0; i < kBatch; ++i) {
        const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(i)]);
        const u32 off = h_off[static_cast<std::size_t>(i)];
        const int ch = static_cast<int>(h_ch[static_cast<std::size_t>(i)]);
        if (lc > 1) {
            ++ref_act;
            float mx = -1e30f;
            int arg = 0;
            for (int k = 0; k < lc; ++k) {
                const float z = h_logits[off + static_cast<u32>(k)];
                if (z > mx) {
                    mx = z;
                    arg = k;
                }
            }
            double se = 0.0;
            for (int k = 0; k < lc; ++k) {
                se += std::exp(static_cast<double>(h_logits[off + static_cast<u32>(k)] - mx));
            }
            const double lse = static_cast<double>(mx) + std::log(se);
            const double lp_c = static_cast<double>(h_logits[off + static_cast<u32>(ch)]) - lse;
            const double p_c = std::exp(lp_c);
            const double phi = 4.0 * p_c * (1.0 - p_c);
            for (int k = 0; k < lc; ++k) {
                EXPECT_NEAR(
                    dl_chord[off + static_cast<u32>(k)],
                    static_cast<float>(phi) * dl_plain[off + static_cast<u32>(k)],
                    1e-5f
                );
            }
            ref_ce += -lp_c;
            ref_top1 += (arg == ch) ? 1.0 : 0.0;
            for (int k = 0; k < lc; ++k) {
                const double lp = static_cast<double>(h_logits[off + static_cast<u32>(k)]) - lse;
                ref_ent -= std::exp(lp) * lp;
            }
        }
        const int cls = std::clamp(
            static_cast<int>(std::lround(1.5f - h_tgt[static_cast<std::size_t>(i)])),
            0,
            3
        );
        const auto vb = static_cast<std::size_t>(i) * 4U;
        const float mv = std::max({h_vals[vb], h_vals[vb + 1U], h_vals[vb + 2U], h_vals[vb + 3U]});
        double sv = 0.0;
        std::array<double, 4> ev{};
        for (std::size_t c = 0U; c < 4U; ++c) {
            ev[c] = std::exp(static_cast<double>(h_vals[vb + c] - mv));
            sv += ev[c];
        }
        ref_vl += (static_cast<double>(mv) + std::log(sv)) -
            static_cast<double>(h_vals[vb + static_cast<std::size_t>(cls)]);
        for (std::size_t c = 0U; c < 4U; ++c) {
            const double diff = (ev[c] / sv) - (c == static_cast<std::size_t>(cls) ? 1.0 : 0.0);
            ref_br += diff * diff;
        }
    }
    EXPECT_NEAR(m7[0], ref_ce, 1e-4);
    EXPECT_NEAR(m7[1], ref_top1, 1e-6);
    EXPECT_NEAR(m7[2], ref_ent, 1e-4);
    EXPECT_NEAR(m7[3], ref_vl, 1e-4);
    EXPECT_NEAR(m7[4], ref_br, 1e-4);
    EXPECT_DOUBLE_EQ(m7[5], static_cast<double>(ref_act));
    EXPECT_DOUBLE_EQ(m7[6], static_cast<double>(kBatch));
}

TEST(V7RlTest, LeagueRollout1v3CrnAndCriticWarmup) {
    mahcu::TableSet tables{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tables, err)) << err;

    const auto cfg = make_small_v7_cfg();
    hydra3::PolicyParams cand(cfg), opp(cfg);
    hydra3::init_policy_seeded(cand, 101ULL);
    hydra3::init_policy_seeded(opp, 202ULL);
    hydra3::PolicyOptimState optim(cand);
    hydra3::PolicyRunner runner(16U * 1024U * 1024U, true, false);
    hydra3::PolicyTrainer trainer(16U * 1024U * 1024U, false);

    constexpr int kGames = 4;
    constexpr u32 kCapDec = 8192U;
    constexpr u32 kCapAct = 81920U;
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, kGames, 42ULL);
    const std::array<std::uint64_t, 4> crn_seeds{777ULL, 777ULL, 777ULL, 777ULL};
    batch.reset_with_host_seeds(crn_seeds.data());

    hydra3::ArenaPlanner p;
    const auto o_tok = p.reserve<u8>(kCapDec * hydra3::kernels::kPackedTokenBytes);
    const auto o_desc = p.reserve<std::int8_t>(kCapAct * hydra3::kActionWidth);
    const auto o_off = p.reserve<u32>(kCapDec);
    const auto o_lc = p.reserve<u8>(kCapDec);
    const auto o_slot = p.reserve<u16>(kCapDec);
    const auto o_seat = p.reserve<u8>(kCapDec);
    const auto o_rid = p.reserve<u8>(kCapDec);
    const auto o_sf = p.reserve<u8>(kCapDec);
    const auto o_ch = p.reserve<u8>(kCapDec);
    const auto o_olp = p.reserve<float>(kCapDec);
    const auto o_oval = p.reserve<float>(kCapDec);
    const auto o_tgt = p.reserve<float>(kCapDec);
    const auto o_prev = p.reserve<i32>(kCapDec);
    const auto o_thead = p.reserve<i32>(kGames * 4U);
    const auto o_cur = p.reserve<u32>(4U);
    const auto o_sc = p.reserve<i32>(kGames * 4U);
    const auto o_rk = p.reserve<u8>(kGames * 4U);
    const auto o_adv = p.reserve<float>(kCapDec);
    const auto o_aw = p.reserve<float>(kCapDec);
    const auto o_cw = p.reserve<float>(kCapDec);
    const auto o_tcw = p.reserve<float>(kGames * 4U);
    const auto o_scr = p.reserve<double>(hydra3::kernels::kAdvScratchDoubles);
    GpuArena arch(p.total_bytes(256U));
    arch.zero_async(nullptr);
    cuda_check(cudaMemset(arch.at<i32>(o_thead), 0xFF, kGames * 4U * sizeof(i32)), "init thead");

    hydra3::kernels::EpisodeAppendViews ep{};
    ep.tokens_packed = arch.at<u8>(o_tok);
    ep.desc_i8 = arch.at<std::int8_t>(o_desc);
    ep.offsets = arch.at<u32>(o_off);
    ep.legal_count = arch.at<u8>(o_lc);
    ep.slot = arch.at<u16>(o_slot);
    ep.seat = arch.at<u8>(o_seat);
    ep.round_id = arch.at<u8>(o_rid);
    ep.step_flags = arch.at<u8>(o_sf);
    ep.chosen_idx = arch.at<u8>(o_ch);
    ep.old_logp = arch.at<float>(o_olp);
    ep.old_value = arch.at<float>(o_oval);
    ep.prev_dec = arch.at<i32>(o_prev);
    ep.d_traj_head = arch.at<i32>(o_thead);
    ep.d_dec_cursor = arch.at<u32>(o_cur) + 0;
    ep.d_act_cursor = arch.at<u32>(o_cur) + 1;
    ep.d_scratch_bases = arch.at<u32>(o_cur) + 2;
    ep.cap_dec = kCapDec;
    ep.cap_act = kCapAct;

    hydra3::LeagueRolloutCollector collector(cfg, kGames, 16);
    const auto lstats = collector.collect_cohort(
        batch,
        cand,
        opp,
        runner,
        999ULL,
        &ep,
        arch.at<i32>(o_sc),
        arch.at<u8>(o_rk),
        12.0f,
        false
    );
    EXPECT_GT(lstats.turns_executed, 0);
    EXPECT_GT(lstats.candidate_decisions, 0U);

    const auto n_dec = static_cast<int>(lstats.candidate_decisions);
    const auto h_slot = download(ep.slot, static_cast<std::size_t>(n_dec));
    const auto h_seat = download(ep.seat, static_cast<std::size_t>(n_dec));
    const auto h_lc = download(ep.legal_count, static_cast<std::size_t>(n_dec));
    const auto h_thead = download(ep.d_traj_head, kGames * 4U);
    for (int d = 0; d < n_dec; ++d) {
        ASSERT_EQ(h_seat[static_cast<std::size_t>(d)], h_slot[static_cast<std::size_t>(d)] & 3U);
    }
    for (int g = 0; g < kGames; ++g) {
        for (int s = 0; s < 4; ++s) {
            const i32 head = h_thead[static_cast<std::size_t>(g * 4 + s)];
            if (s == (g & 3)) {
                EXPECT_GE(head, 0);
            } else {
                EXPECT_EQ(head, -1);
            }
        }
    }

    hydra3::kernels::PpoAdvConfig acfg{};
    acfg.games = kGames;
    acfg.num_dec = n_dec;
    acfg.critic_classes = 4;
    acfg.crn_group = 4;
    acfg.ppo_lambda = 12.0f;
    acfg.gae_lambda = 0.98f;
    acfg.actor_keep_frac = 0.5f;
    acfg.adv_norm = true;
    acfg.easyppo_norm = true;
    const auto astats = hydra3::kernels::launch_prepare_ppo_advantages_and_weights(
        acfg,
        ep.slot,
        ep.seat,
        ep.legal_count,
        ep.round_id,
        ep.step_flags,
        ep.prev_dec,
        ep.d_traj_head,
        arch.at<u8>(o_rk),
        ep.old_logp,
        ep.old_value,
        nullptr,
        arch.at<float>(o_tgt),
        arch.at<float>(o_adv),
        arch.at<float>(o_aw),
        arch.at<float>(o_cw),
        arch.at<float>(o_tcw),
        arch.at<double>(o_scr),
        nullptr
    );
    EXPECT_GT(astats.actor_total, 0U);
    EXPECT_TRUE(std::isfinite(astats.critic_ev));

    hydra3::kernels::ArchiveGatherSrc gather{};
    gather.tokens_packed = ep.tokens_packed;
    gather.desc_i8 = ep.desc_i8;
    gather.offsets = ep.offsets;
    gather.legal_count = ep.legal_count;
    gather.chosen_idx = ep.chosen_idx;
    gather.target = arch.at<float>(o_tgt);
    gather.old_logp = ep.old_logp;
    gather.old_value = ep.old_value;
    gather.adv = arch.at<float>(o_adv);
    gather.actor_weight = arch.at<float>(o_aw);
    gather.critic_weight = arch.at<float>(o_cw);

    std::vector<u32> h_perm(static_cast<std::size_t>(n_dec));
    std::iota(h_perm.begin(), h_perm.end(), 0U);
    const auto p_before = download(cand.fp32_base(), cand.critic_param_offset());

    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, 32, 512, false);
    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.critic_only = true;
    const auto ep_st = mb_trainer.run_epoch_bf16(
        cand,
        optim,
        trainer,
        gather,
        h_perm.data(),
        n_dec,
        ppo_cfg,
        hydra3::OptimizerConfig{},
        nullptr,
        h_lc.data(),
        true
    );
    EXPECT_EQ(ep_st.nonfinite_skips, 0U);
    EXPECT_EQ(ep_st.trainable_decisions, 0U);
    EXPECT_TRUE(std::isfinite(ep_st.value_loss));
    const auto p_after = download(cand.fp32_base(), cand.critic_param_offset());
    EXPECT_EQ(p_after, p_before);
}

}  // namespace
