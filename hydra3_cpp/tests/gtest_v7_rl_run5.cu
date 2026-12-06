#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/kernels/v7_rl.cuh"
#include "hydra3/slot_layout.hpp"

namespace {

using hydra3::GpuArena;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;

template <typename T>
GpuArena make_dev(const std::vector<T>& h) {
    GpuArena a(h.size() * sizeof(T));
    if (!h.empty()) {
        hydra3::cuda_check(cudaMemcpy(a.raw(), h.data(), a.bytes(), cudaMemcpyHostToDevice), "h2d");
    }
    return a;
}

template <typename T>
std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        hydra3::cuda_check(cudaMemcpy(out.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    }
    return out;
}

TEST(V7RlRun5Test, DualClipZeroesAdvNegHighRatio) {
    constexpr int kB = 3, kCand = 9;
    const std::vector<u8> h_lc{3U, 3U, 3U}, h_ch{0U, 0U, 1U};
    const std::vector<u32> h_off{0U, 3U, 6U};
    const std::vector<float> h_log(kCand, 0.0f);
    const std::vector<float> h_tgt{0.0f, 0.0f, 0.0f};
    const std::vector<float> h_adv{-1.5f, -1.5f, 1.0f};
    const float base_lp = -std::log(3.0f);
    const std::vector<float> h_olp{
        base_lp - std::log(10.0f),
        base_lp - std::log(2.0f),
        base_lp - std::log(1.05f),
    };
    GpuArena d_log = make_dev(h_log), d_off = make_dev(h_off), d_lc = make_dev(h_lc);
    GpuArena d_ch = make_dev(h_ch), d_tgt = make_dev(h_tgt), d_adv = make_dev(h_adv);
    GpuArena d_olp = make_dev(h_olp), d_dl(kCand * sizeof(float)), d_dv(kB * 4U * sizeof(float));
    GpuArena d_met(hydra3::slot_idx(hydra3::LossMetricSlot::Count) * sizeof(float)), d_act(4U);
    d_met.zero_async(nullptr);
    d_act.zero_async(nullptr);

    hydra3::kernels::launch_ppo_or_bc_loss_bwd(
        d_log.at<float>(0U),
        nullptr,
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_ch.at<u8>(0U),
        d_tgt.at<float>(0U),
        d_olp.at<float>(0U),
        nullptr,
        d_dl.at<float>(0U),
        d_dv.at<float>(0U),
        d_met.at<float>(0U),
        d_act.at<u32>(0U),
        kB,
        kCand,
        false,
        0.2f,
        0.0f,
        0.0f,
        nullptr,
        4,
        12.0f,
        d_adv.at<float>(0U)
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "dualclip sync");

    const auto dl = download(d_dl.at<float>(0U), kCand);
    const auto met = download(d_met.at<float>(0U), hydra3::slot_idx(hydra3::LossMetricSlot::Count));
    for (int i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(dl[static_cast<std::size_t>(i)], 0.0f);
    }
    EXPECT_NEAR(dl[3], 2.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(dl[4], -1.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(dl[5], -1.0f / 3.0f, 1e-5f);
    EXPECT_NEAR(dl[6], 0.35f / 3.0f, 1e-5f);
    EXPECT_NEAR(dl[7], -0.70f / 3.0f, 1e-5f);
    EXPECT_NEAR(dl[8], 0.35f / 3.0f, 1e-5f);
    const float raw_policy_sum = 4.5f + 3.0f - 1.05f;
    EXPECT_NEAR(
        met[hydra3::slot_idx(hydra3::LossMetricSlot::TotalLoss)],
        raw_policy_sum / 3.0f,
        1e-5f
    );
    EXPECT_NEAR(met[hydra3::slot_idx(hydra3::LossMetricSlot::PolicyLoss)], raw_policy_sum, 1e-5f);
}

TEST(V7RlRun5Test, PerRegimeSpAndLeagueAdvNorm) {
    constexpr int kGames = 8, kSp = 4, kSteps = 3, kTraj = kGames * 4;
    constexpr int kDec = (kSp * 4 + (kGames - kSp)) * kSteps;
    std::vector<u16> h_slot;
    std::vector<u8> h_seat, h_lc, h_rid, h_sf;
    std::vector<i32> h_prev, h_thead(kTraj, -1);
    std::vector<float> h_olp, h_oval, h_alp;
    std::vector<u8> h_ranks(kTraj, 4U);

    for (int g = 0; g < kGames; ++g) {
        for (int s = 0; s < 4; ++s) {
            const int tid = g * 4 + s;
            if (g < kSp) {
                h_ranks[static_cast<std::size_t>(tid)] = static_cast<u8>(((s + g) % 4) + 1);
            } else {
                const bool focal = (s == (g % 4));
                h_ranks[static_cast<std::size_t>(tid)] =
                    focal ? 4U : static_cast<u8>(((s + 1) % 3) + 1);
                if (!focal) {
                    continue;
                }
            }
            i32 prev = -1;
            for (int t = 0; t < kSteps; ++t) {
                const i32 d = static_cast<i32>(h_slot.size());
                h_slot.push_back(static_cast<u16>(g));
                h_seat.push_back(static_cast<u8>(s));
                h_lc.push_back(4U);
                h_rid.push_back(static_cast<u8>(t));
                h_sf.push_back(0U);
                h_prev.push_back(prev);
                const float sign = ((t + g + s) % 2 == 0) ? 1.0f : -1.0f;
                const float v_mag = 0.25f + 0.1f * static_cast<float>(t);
                h_olp.push_back(-1.2f);
                h_alp.push_back(-1.2f);
                h_oval.push_back(
                    (g < kSp) ? (sign * v_mag) : (0.15f + 0.2f * static_cast<float>(t))
                );
                prev = d;
            }
            h_thead[static_cast<std::size_t>(tid)] = prev;
        }
    }
    ASSERT_EQ(static_cast<int>(h_slot.size()), kDec);

    auto util = [](u8 rk) {
        return (rk == 1U ? 6.0 : (rk == 2U ? 3.0 : (rk == 4U ? -12.0 : 0.0))) / 6.0;
    };
    double sp_bias_ref = 0.0, lg_bias_ref = 0.0;
    int sp_n = 0, lg_n = 0;
    for (std::size_t d = 0U; d < h_slot.size(); ++d) {
        const std::size_t tid = static_cast<std::size_t>(h_slot[d]) * 4U + h_seat[d];
        const double b = static_cast<double>(h_oval[d]) - util(h_ranks[tid]);
        if (h_slot[d] < kSp) {
            sp_bias_ref += b;
            ++sp_n;
        } else {
            lg_bias_ref += b;
            ++lg_n;
        }
    }
    sp_bias_ref /= sp_n;
    lg_bias_ref /= lg_n;

    GpuArena d_slot = make_dev(h_slot), d_seat = make_dev(h_seat), d_lc = make_dev(h_lc);
    GpuArena d_rid = make_dev(h_rid), d_sf = make_dev(h_sf), d_prev = make_dev(h_prev);
    GpuArena d_thead = make_dev(h_thead), d_ranks = make_dev(h_ranks);
    GpuArena d_olp = make_dev(h_olp), d_oval = make_dev(h_oval), d_alp = make_dev(h_alp);
    GpuArena d_tgt(kDec * sizeof(float)), d_adv(kDec * sizeof(float)), d_aw(kDec * sizeof(float));
    GpuArena d_cw(kDec * sizeof(float)), d_tcw(kTraj * sizeof(float));
    GpuArena d_scr(hydra3::kernels::kAdvScratchDoubles * sizeof(double));

    hydra3::kernels::PpoAdvConfig cfg{};
    cfg.games = kGames;
    cfg.sp_games = kSp;
    cfg.num_dec = kDec;
    cfg.critic_classes = 4;
    cfg.crn_group = 1;
    cfg.ppo_lambda = 12.0f;
    cfg.gamma = 1.0f;
    cfg.gae_lambda = 0.985f;
    cfg.adv_norm = true;

    const auto stats = hydra3::kernels::launch_prepare_ppo_advantages_and_weights(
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

    EXPECT_TRUE(stats.has_regime_stats);
    EXPECT_LT(stats.lg_adv_mean, stats.sp_adv_mean - 0.5);
    EXPECT_NEAR(stats.sp_critic_bias, sp_bias_ref, 1e-5);
    EXPECT_NEAR(stats.lg_critic_bias, lg_bias_ref, 1e-5);

    const auto got_adv = download(d_adv.at<float>(0U), kDec);
    std::array<double, 2> sum{}, sum2{};
    std::array<int, 2> cnt{};
    for (int d = 0; d < kDec; ++d) {
        const std::size_t reg = (h_slot[static_cast<std::size_t>(d)] < kSp) ? 0U : 1U;
        const double v = static_cast<double>(got_adv[static_cast<std::size_t>(d)]);
        sum[reg] += v;
        sum2[reg] += v * v;
        ++cnt[reg];
    }
    for (std::size_t r = 0U; r < 2U; ++r) {
        const double m = sum[r] / cnt[r];
        const double s = std::sqrt(std::max(0.0, sum2[r] / cnt[r] - m * m));
        EXPECT_NEAR(m, 0.0, 1e-4) << "regime=" << r;
        EXPECT_NEAR(s, 1.0, 1e-3) << "regime=" << r;
    }
}

}  // namespace
