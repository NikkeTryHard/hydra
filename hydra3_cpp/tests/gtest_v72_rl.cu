#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <thread>
#include <tuple>
#include <vector>

#include "../cuda/v72/runtime/v72_terminal_critic.cuh"
#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "v72_test_tmp.hpp"

namespace {

using U32 = std::uint32_t;

double cpu_reg_loss(
    const std::vector<double>& logits,
    const std::vector<double>& ema_lp,
    const std::vector<double>& bc_lp,
    double kl_ema_b,
    double kl_bc_b,
    double ent_w
) {
    double mx = logits[0];
    for (double x : logits) {
        mx = std::max(mx, x);
    }
    double se = 0.0;
    for (double x : logits) {
        se += std::exp(x - mx);
    }
    const double lz = mx + std::log(se);
    double loss = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double lp = logits[i] - lz;
        const double p = std::exp(lp);
        loss += kl_ema_b * p * (lp - ema_lp[i]);
        loss += kl_bc_b * p * (lp - bc_lp[i]);
        loss += ent_w * p * lp;
    }
    return loss;
}

TEST(V72Rl, DualAnchorRevKlAndWinMaskedEntropyExactGradcheck) {
    constexpr int B = 4;
    const std::vector<std::uint8_t> lc = {6U, 10U, 5U, 1U};
    const std::vector<U32> offs = {0U, 6U, 16U, 21U};
    constexpr int TC = 22;
    // Decision 0: cat=0 discard; Decision 1: cat=1 win_legal (bit7=1 -> ent_w=0!); Decision 2: cat=2 meld; Decision 3: lc=1
    const std::vector<std::uint8_t> cat_win = {0U, 0x81U, 2U, 3U};

    std::mt19937 rng(7242);
    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<float> logits(TC), ema_lp(TC), bc_lp(TC);
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        const std::size_t off = static_cast<std::size_t>(offs[g]);
        const std::size_t n = static_cast<std::size_t>(lc[g]);
        double se_e = 0.0, se_b = 0.0;
        std::vector<double> re(n), rb(n);
        for (std::size_t a = 0U; a < n; ++a) {
            logits[off + a] = nd(rng);
            re[a] = nd(rng);
            rb[a] = nd(rng);
            se_e += std::exp(re[a]);
            se_b += std::exp(rb[a]);
        }
        for (std::size_t a = 0U; a < n; ++a) {
            ema_lp[off + a] = static_cast<float>(re[a] - std::log(se_e));
            bc_lp[off + a] = static_cast<float>(rb[a] - std::log(se_b));
        }
    }

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr;
    float *d_l = nullptr, *d_ema = nullptr, *d_bc = nullptr, *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ema, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_bc, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6 * sizeof(float)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_off, offs.data(), B * sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, cat_win.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_l, logits.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ema, ema_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_bc, bc_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_dl, 0, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6 * sizeof(float)), cudaSuccess);

    hydra3::v72::RlRegV72Config cfg{};
    cfg.batch = B;
    cfg.kl_ema_beta = 0.25F;
    cfg.kl_bc_beta = 0.10F;
    cfg.ent_alpha0 = 0.05F;
    cfg.ent_alpha1 = 0.04F;
    cfg.ent_alpha2 = 0.08F;
    cfg.ent_alpha3 = 0.02F;
    cfg.loss_scale = 0.5F;
    hydra3::v72::launch_v72_rl_reg_loss_bwd(
        cfg,
        {d_off, d_lc, d_cw, d_l, d_ema, d_ema, d_bc, d_dl, d_m6},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_dl(TC);
    ASSERT_EQ(
        cudaMemcpy(h_dl.data(), d_dl, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    const double eps = 1.0e-5;
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        const std::size_t off = static_cast<std::size_t>(offs[g]);
        const std::size_t n = static_cast<std::size_t>(lc[g]);
        if (n <= 1U) {
            EXPECT_FLOAT_EQ(h_dl[off], 0.0F);
            continue;
        }
        const bool win = (cat_win[g] & 0x80U) != 0U;
        const int cat = static_cast<int>(cat_win[g] & 3U);
        const double ew =
            win ? 0.0 : (cat == 0 ? 0.05 : (cat == 1 ? 0.04 : (cat == 2 ? 0.08 : 0.02)));
        std::vector<double> ld(n), ed(n), bd(n);
        for (std::size_t a = 0U; a < n; ++a) {
            ld[a] = logits[off + a];
            ed[a] = ema_lp[off + a];
            bd[a] = bc_lp[off + a];
        }
        for (std::size_t a = 0U; a < n; ++a) {
            const double orig = ld[a];
            ld[a] = orig + eps;
            const double fp = cpu_reg_loss(ld, ed, bd, 0.25, 0.10, ew);
            ld[a] = orig - eps;
            const double fm = cpu_reg_loss(ld, ed, bd, 0.25, 0.10, ew);
            ld[a] = orig;
            const double fd = ((fp - fm) / (2.0 * eps)) * 0.5;
            EXPECT_NEAR(static_cast<double>(h_dl[off + a]), fd, 1.5e-5);
        }
    }

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_l);
    (void)cudaFree(d_ema);
    (void)cudaFree(d_bc);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);
}

TEST(V72Rl, CautiousAdamWAnchorWeightDecayAndNonfiniteSkip) {
    constexpr std::size_t N = 16U;
    std::vector<float> w(N, 1.0F);
    std::vector<float> anc(N, 0.5F);
    std::vector<float> g(N, 0.0F);  // zero grad -> only anchor WD pulls w toward anc!
    std::vector<float> m(N, 0.0F), v(N, 0.0F);
    float *dw = nullptr, *danc = nullptr, *dg = nullptr, *dm = nullptr, *dv = nullptr;
    __nv_bfloat16* dbf = nullptr;
    U32* dnf = nullptr;
    ASSERT_EQ(cudaMalloc(&dw, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dbf, N * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&danc, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dg, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dm, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dv, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dnf, sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dw, w.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(danc, anc.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dg, g.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(dm, 0, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(dv, 0, N * 4U), cudaSuccess);
    U32 nf0 = 0U;
    ASSERT_EQ(cudaMemcpy(dnf, &nf0, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);

    hydra3::v72::RlAdamWAnchorConfig cfg{};
    cfg.numel = N;
    cfg.lr = 0.1F;
    cfg.anchor_wd = 0.5F;
    cfg.max_grad_norm = 0.0F;
    hydra3::v72::launch_v72_rl_cautious_adamw_anchor(
        cfg,
        {dw, dbf, danc, dm, dv, dg, nullptr, dnf},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w.data(), dw, N * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Expected: 1.0 - 0.1 * 0.5 * (1.0 - 0.5) = 0.975
    for (float val : w) {
        EXPECT_NEAR(val, 0.975F, 1.0e-6F);
    }

    // Nonfinite skip check
    U32 nf1 = 1U;
    ASSERT_EQ(cudaMemcpy(dnf, &nf1, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    hydra3::v72::launch_v72_rl_cautious_adamw_anchor(
        cfg,
        {dw, dbf, danc, dm, dv, dg, nullptr, dnf},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w.data(), dw, N * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    for (float val : w) {
        EXPECT_NEAR(val, 0.975F, 1.0e-6F);
    }

    (void)cudaFree(dw);
    (void)cudaFree(dbf);
    (void)cudaFree(danc);
    (void)cudaFree(dg);
    (void)cudaFree(dm);
    (void)cudaFree(dv);
    (void)cudaFree(dnf);
}

TEST(V72Rl, EndToEndStage2aPpoSmokeZeroEp0InitKlAndCheckpoints) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_smoke");
    cfg.arch = "fast12m";
    cfg.gens = 3;
    cfg.games = 32;
    cfg.horizon = 8;
    cfg.ppo_epochs = 2;
    cfg.critic_epochs = 2;
    cfg.minibatch_steps = 4;
    cfg.alpha_q_start = 0.0F;
    cfg.alpha_q_end = 0.50F;
    cfg.alpha_q_warmup_gens = 2;
    cfg.log_every = 1;
    cfg.save_every = 3;
    cfg.seed = 72999ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 3);
    EXPECT_EQ(sum.total_decisions, 3ULL * 32ULL * 8ULL);
    // Gate 0E / Gate 2A hard invariant: exact zero KL before first optimizer update
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_kl_ema));
    EXPECT_TRUE(std::isfinite(sum.last_kl_bc));
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/privq.ema.safetensors"));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, CritiqueB1B2SemiMdpPassiveDealInAndTruncationBootstrap) {
    // Lane 0: boot seat0=[1,0,0,0] (u=+1.0), seat2=[0,0,0,1] (u=-8.5/6)
    // Lane 1: boot seat0=[0,0,1,0] (u=0.0) -> proves passive deal-in (-0.8) makes seat0 return NEGATIVE!
    constexpr int T = 4;
    constexpr int B = 2;
    const std::vector<std::uint8_t> actor_seat = {
        0U,
        0U,  // t=0: seat 0 acts
        1U,
        1U,  // t=1: seat 1 acts and deals in (seat 0 passively loses -0.8 / -8000 pts, kyoku ends!)
        0U,
        0U,  // t=2: seat 0 acts in kyoku 2 (truncated before end!)
        2U,
        2U,  // t=3: seat 2 acts in kyoku 2
    };
    const std::vector<std::uint8_t> valid(static_cast<std::size_t>(T * B), 1U);
    const std::vector<std::uint8_t> term_done(static_cast<std::size_t>(T * B), 0U);
    const std::vector<std::uint8_t> kyoku_done = {
        0U,
        0U,
        1U,
        1U,  // kyoku 1 completes at t=1!
        0U,
        0U,
        0U,
        0U,
    };
    std::vector<float> rewards4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<float> ds4_pts(static_cast<std::size_t>(T * B * 4), 0.0F);
    for (int g = 0; g < B; ++g) {
        const std::size_t base =
            (1U * static_cast<std::size_t>(B) + static_cast<std::size_t>(g)) * 4U;
        rewards4[base + 0U] = -0.8F;
        rewards4[base + 1U] = -0.4F;
        rewards4[base + 2U] = 1.2F;
        ds4_pts[base + 0U] = -8000.0F;
        ds4_pts[base + 1U] = -4000.0F;
        ds4_pts[base + 2U] = 12000.0F;
        // Kyoku 2 (truncated) has riichi stick -1000 for seat 0 at t=2; MUST be masked out!
        const std::size_t b2 =
            (2U * static_cast<std::size_t>(B) + static_cast<std::size_t>(g)) * 4U;
        ds4_pts[b2 + 0U] = -1000.0F;
    }
    const std::vector<float> v_exp = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.2F,
        0.2F,
        0.1F,
        0.1F,
    };
    std::vector<float> boot_rank4(static_cast<std::size_t>(B * 16), 0.25F);
    // Lane 0: seat 0 = 1st (+1.0), seat 1 = 2nd (+0.5), seat 2 = 4th (-8.5/6), seat 3 = 3rd (0.0)
    boot_rank4[0] = 1.0F;
    boot_rank4[1] = 0.0F;
    boot_rank4[2] = 0.0F;
    boot_rank4[3] = 0.0F;
    boot_rank4[4] = 0.0F;
    boot_rank4[5] = 1.0F;
    boot_rank4[6] = 0.0F;
    boot_rank4[7] = 0.0F;
    boot_rank4[8] = 0.0F;
    boot_rank4[9] = 0.0F;
    boot_rank4[10] = 0.0F;
    boot_rank4[11] = 1.0F;
    boot_rank4[12] = 0.0F;
    boot_rank4[13] = 0.0F;
    boot_rank4[14] = 1.0F;
    boot_rank4[15] = 0.0F;
    // Lane 1: seat 0 = 3rd (0.0)
    boot_rank4[16] = 0.0F;
    boot_rank4[17] = 0.0F;
    boot_rank4[18] = 1.0F;
    boot_rank4[19] = 0.0F;

    std::uint8_t *d_act = nullptr, *d_val = nullptr, *d_td = nullptr, *d_kd = nullptr;
    float *d_r4 = nullptr, *d_ds4 = nullptr, *d_ve = nullptr, *d_boot = nullptr;
    float *d_adv = nullptr, *d_ret = nullptr, *d_rk4 = nullptr, *d_hlg = nullptr, *d_hlgm = nullptr;
    ASSERT_EQ(cudaMalloc(&d_act, actor_seat.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_val, valid.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_td, term_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_kd, kyoku_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_r4, rewards4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ds4, ds4_pts.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve, v_exp.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_boot, boot_rank4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4, static_cast<std::size_t>(T * B * 16) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(d_act, actor_seat.data(), actor_seat.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_val, valid.data(), valid.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_td, term_done.data(), term_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_kd, kyoku_done.data(), kyoku_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_r4, rewards4.data(), rewards4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ds4, ds4_pts.data(), ds4_pts.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ve, v_exp.data(), v_exp.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_boot, boot_rank4.data(), boot_rank4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );

    hydra3::v72::RlSeatGaeV72Config gcfg{};
    gcfg.horizon = T;
    gcfg.games = B;
    gcfg.gamma = 1.0F;
    gcfg.gae_lambda = 1.0F;
    gcfg.uma_lambda = 8.5F;
    hydra3::v72::RlSeatGaeV72Views gv{};
    gv.actor_seat_tb = d_act;
    gv.valid_tb = d_val;
    gv.rewards4_tb = d_r4;
    gv.ds4_pts_tb = d_ds4;
    gv.term_done_tb = d_td;
    gv.kyoku_done_tb = d_kd;
    gv.v_exp_tb = d_ve;
    gv.boot_rank4_abs_b = d_boot;
    gv.adv_out_tb = d_adv;
    gv.ret_out_tb = d_ret;
    gv.rank4_soft_out_tb = d_rk4;
    gv.hlgauss_pts_out_tb = d_hlg;
    gv.hlgauss_mask_out_tb = d_hlgm;
    hydra3::v72::launch_v72_gae_4seat_semimdp(gcfg, gv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_ret(T * B), h_hlg(T * B), h_hlgm(T * B), h_rk4(T * B * 16);
    ASSERT_EQ(
        cudaMemcpy(h_ret.data(), d_ret, h_ret.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlg.data(), d_hlg, h_hlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlgm.data(), d_hlgm, h_hlgm.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_rk4.data(), d_rk4, h_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    // Lane 0: seat 0 at t=0 gets passive -0.8 + bootstrap +1.0 = +0.2; seat 0 at t=2 gets +1.0!
    EXPECT_NEAR(h_ret[0 * B + 0], 0.2F, 1.0e-5F);
    EXPECT_NEAR(h_ret[2 * B + 0], 1.0F, 1.0e-5F);
    // Lane 0: seat 1 at t=1 gets -0.4 + bootstrap(+0.5) = +0.1!
    EXPECT_NEAR(h_ret[1 * B + 0], 0.1F, 1.0e-5F);
    // Lane 0: seat 2 at t=3 gets bootstrap (-8.5 / 6 = -1.416667)!
    EXPECT_NEAR(h_ret[3 * B + 0], -8.5F / 6.0F, 1.0e-5F);
    // Lane 1: seat 0 at t=0 with neutral bootstrap (0.0) gets EXACT passive deal-in -0.8 (strictly negative!)
    EXPECT_NEAR(h_ret[0 * B + 1], -0.8F, 1.0e-5F);

    // HL-Gauss masking: completed kyoku 1 (t=0,1) has mask=1 and exact -8000/-4000 pts; truncated kyoku 2 (t=2,3) has mask=0!
    EXPECT_FLOAT_EQ(h_hlgm[0 * B + 0], 1.0F);
    EXPECT_FLOAT_EQ(h_hlg[0 * B + 0], -8000.0F);
    EXPECT_FLOAT_EQ(h_hlgm[1 * B + 0], 1.0F);
    EXPECT_FLOAT_EQ(h_hlg[1 * B + 0], -4000.0F);
    EXPECT_FLOAT_EQ(h_hlgm[2 * B + 0], 0.0F);
    EXPECT_FLOAT_EQ(h_hlgm[3 * B + 0], 0.0F);

    // Relative-rotated soft rank4 target at t=3 (actor=seat 2, lane 0): rel 0 is seat 2 (4th -> [0,0,0,1])!
    const std::size_t off_t3_g0 = static_cast<std::size_t>((3 * B + 0) * 16);
    EXPECT_FLOAT_EQ(h_rk4[off_t3_g0 + 3U], 1.0F);
    // rel 2 is seat (2+2)&3 = seat 0 (1st -> [1,0,0,0])!
    EXPECT_FLOAT_EQ(h_rk4[off_t3_g0 + 8U + 0U], 1.0F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_td);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_r4);
    (void)cudaFree(d_ds4);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_boot);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);
    (void)cudaFree(d_rk4);
    (void)cudaFree(d_hlg);
    (void)cudaFree(d_hlgm);
}

TEST(V72Rl, CritiqueB5PrivilegedReverseKlCounterexample4013Vs5853) {
    // Exact reproduction of Critique Sec. 5 & Lean Theorem CF1:
    //   80% world w1: Q = (+1, 0), 20% world w2: Q = (-6, 0), uniform pi_old = (0.5, 0.5), tau = 1.0.
    //   True belief-pooled Reverse-KL minimizer: p*(0) = sigmoid(-0.4) = 0.40131234 (z0 = -0.4)!
    //   Old buggy Forward-KL mixture:           p_fwd(0) = 0.8*0.73106 + 0.2*0.00247 = 0.58534 (z0 = +0.34476)!
    constexpr int B = 10;
    constexpr int A = 2;
    constexpr int TC = B * A;
    std::vector<U32> offs(B);
    std::vector<std::uint8_t> lc(B, static_cast<std::uint8_t>(A));
    std::vector<float> old_lp(TC, -std::log(2.0F));
    std::vector<float> q_priv(TC, 0.0F);
    std::vector<float> crit(B, 1.0F);
    const std::vector<float> stats3 = {0.0F, 0.0F, static_cast<float>(B)};
    for (int g = 0; g < B; ++g) {
        offs[static_cast<std::size_t>(g)] = static_cast<U32>(g * A);
        q_priv[static_cast<std::size_t>(g * A)] = (g < 8) ? 1.0F : -6.0F;
        q_priv[static_cast<std::size_t>(g * A + 1)] = 0.0F;
    }

    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_l = nullptr, *d_old = nullptr, *d_q = nullptr, *d_cr = nullptr, *d_st = nullptr,
          *d_dl = nullptr;
    U32* d_cnt = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_old, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cr, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, 3U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cnt, sizeof(U32)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_off, offs.data(), B * sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_old, old_lp.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, q_priv.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cr, crit.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, stats3.data(), 3U * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    auto eval_sum_grad0 = [&](float z0) -> float {
        std::vector<float> logits(TC, 0.0F);
        for (int g = 0; g < B; ++g) {
            logits[static_cast<std::size_t>(g * A)] = z0;
        }
        EXPECT_EQ(cudaMemcpy(d_l, logits.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_dl, 0, TC * 4U), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_cnt, 0, sizeof(U32)), cudaSuccess);
        hydra3::v72::RlStage2BRevKlConfig scfg{};
        scfg.games = B;
        scfg.z_cut = -10.0F;  // select all 10 states
        scfg.inv_tau = 1.0F;
        scfg.weight_scale = 1.0F / static_cast<float>(B);
        scfg.fallback_stride = 1;
        hydra3::v72::RlStage2BRevKlViews sv{};
        sv.offsets = d_off;
        sv.legal_count = d_lc;
        sv.logits = d_l;
        sv.old_logp = d_old;
        sv.q_priv = d_q;
        sv.crit = d_cr;
        sv.stats3 = d_st;
        sv.d_logits_io = d_dl;
        sv.sd_count_out = d_cnt;
        hydra3::v72::launch_v72_stage2b_revkl_bwd(scfg, sv, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> h_dl(TC);
        EXPECT_EQ(cudaMemcpy(h_dl.data(), d_dl, TC * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        float sum0 = 0.0F;
        for (int g = 0; g < B; ++g) {
            sum0 += h_dl[static_cast<std::size_t>(g * A)];
        }
        return sum0;
    };

    // 1. Stationary point is EXACTLY z0 = -0.4 (p*(0) = 40.1312%)!
    const float g_rev = eval_sum_grad0(-0.4F);
    EXPECT_NEAR(g_rev, 0.0F, 1.0e-5F);

    // 2. At Forward-KL mixture p = 58.534% (z0 = +0.34476), gradient is strictly POSITIVE
    //    (gradient descent pushes z0 DOWN from +0.34476 toward -0.4 -> 40.13%!)
    const double p_fwd = 0.8 / (1.0 + std::exp(-1.0)) + 0.2 / (1.0 + std::exp(6.0));
    const float z_fwd = static_cast<float>(std::log(p_fwd / (1.0 - p_fwd)));
    const float g_fwd = eval_sum_grad0(z_fwd);
    EXPECT_GT(g_fwd, 0.15F);
    std::printf(
        "[Critique B5 Reverse-KL vs Forward-KL] grad(p*=40.13%%)=%.2e | "
        "grad(p_fwd=58.53%%)=%+.4f\n",
        g_rev,
        g_fwd
    );

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_l);
    (void)cudaFree(d_old);
    (void)cudaFree(d_q);
    (void)cudaFree(d_cr);
    (void)cudaFree(d_st);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_cnt);
}

TEST(V72Rl, FrontierArenaPlackettLuceQBoostSparseContrastAndForkSmoke) {
    // 1. Arena Plackett-Luce decision reversal vs Tenhou lambda=8.5:
    //    Push adds +2% 1st and +1.5% 4th (at expense of 3rd):
    //      Tenhou(8.5): +0.02*(1.0) + 0.015*(-8.5/6) = -0.00125 (FOLD)
    //      Arena PL:    +0.02*(1.0) + 0.015*(-1.2)   = +0.00200 (PUSH!)
    const auto pv_ten = hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::TenhouUma, 8.5F);
    const auto pv_ar =
        hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::ArenaPlackettLuce, 8.5F);
    const double ev_ten = 0.02 * pv_ten.u[0] + 0.015 * pv_ten.u[3];
    const double ev_ar = 0.02 * pv_ar.u[0] + 0.015 * pv_ar.u[3];
    EXPECT_LT(ev_ten, 0.0);
    EXPECT_GT(ev_ar, 0.0);

    // 2. Theorem F2 Exact Unbiasedness of Sparse 1-Alt Counterfactual Contrast on GPU:
    //    3 actions, intentionally wrong critic C, nonuniform proposal q(b | A=0) = {q1=0.7, q2=0.3}.
    //    Exact expectation over b in {1, 2} of (critic_grad + sparse_contrast_bwd) == dense true grad!
    const float logits_h[3] = {0.4F, -0.2F, 0.1F};
    const float q_true[3] = {0.80F, -0.35F, 0.55F};
    const float c_wrong[3] = {0.10F, 0.40F, -0.20F};
    const float q_prob[2] = {0.70F, 0.30F};
    const std::uint8_t alts[2] = {1U, 2U};

    float pi[3];
    {
        const float mx = std::max({logits_h[0], logits_h[1], logits_h[2]});
        float sm = 0.0F;
        for (int k = 0; k < 3; ++k) {
            pi[k] = std::exp(logits_h[k] - mx);
            sm += pi[k];
        }
        for (int k = 0; k < 3; ++k) {
            pi[k] /= sm;
        }
    }
    double mean_q = 0.0;
    double mean_c = 0.0;
    for (int k = 0; k < 3; ++k) {
        mean_q += pi[k] * q_true[k];
        mean_c += pi[k] * c_wrong[k];
    }

    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_fv = nullptr, *d_alt = nullptr;
    float *d_l = nullptr, *d_qp = nullptr, *d_ga = nullptr, *d_gb = nullptr;
    float *d_ca = nullptr, *d_cb = nullptr, *d_dl = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fv, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_alt, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, 12U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qp, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ga, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gb, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ca, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cb, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, 12U), cudaSuccess);

    const std::uint32_t h_off = 0U;
    const std::uint8_t h_lc = 3U;
    const std::uint8_t h_fv = 1U;
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fv, &h_fv, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, logits_h, 12U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ga, &q_true[0], 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ca, &c_wrong[0], 4U, cudaMemcpyHostToDevice), cudaSuccess);

    double exp_grad[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < 2; ++m) {
        const std::uint8_t ak = alts[m];
        const float qm = q_prob[m];
        ASSERT_EQ(cudaMemcpy(d_alt, &ak, 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_qp, &qm, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_gb, &q_true[ak], 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cb, &c_wrong[ak], 4U, cudaMemcpyHostToDevice), cudaSuccess);
        float base_g[3];
        for (int k = 0; k < 3; ++k) {
            base_g[k] = static_cast<float>(-pi[k] * (c_wrong[k] - mean_c));
        }
        ASSERT_EQ(cudaMemcpy(d_dl, base_g, 12U, cudaMemcpyHostToDevice), cudaSuccess);
        hydra3::v72::launch_v72_sparse_contrast_bwd(
            {1, 0, 1.0F, 1.0F, 0.0F},  // clip_residual = 0.0 => exact unbiased
            {d_off, d_lc, d_l, d_fv, d_alt, d_qp, d_ga, d_gb, d_ca, d_cb, d_dl},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float out_g[3]{};
        ASSERT_EQ(cudaMemcpy(out_g, d_dl, 12U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int k = 0; k < 3; ++k) {
            exp_grad[k] += static_cast<double>(qm) * static_cast<double>(out_g[k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        const double true_g =
            -static_cast<double>(pi[k]) * (static_cast<double>(q_true[k]) - mean_q);
        EXPECT_NEAR(exp_grad[k], true_g, 1.0e-5) << "action " << k;
    }
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_fv);
    (void)cudaFree(d_alt);
    (void)cudaFree(d_l);
    (void)cudaFree(d_qp);
    (void)cudaFree(d_ga);
    (void)cudaFree(d_gb);
    (void)cudaFree(d_ca);
    (void)cudaFree(d_cb);
    (void)cudaFree(d_dl);

    // 3. End-to-end Stage 2A PPO with Arena mode + DistQRank4 + Q-Boost + Clean Shaping + Forks!
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_frontier_rl_smoke");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.alpha_q_start = 0.25F;
    cfg.alpha_q_end = 0.50F;
    cfg.alpha_q_warmup_gens = 1;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.fork_audit_prob = 0.15F;
    cfg.fork_horizon = 4;
    cfg.fork_apply_dr_contrast = true;
    cfg.bc_transfer_to_ema = true;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72540ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_GT(sum.fork_pairs_run, 0ULL);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_fork_gap_slope));
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, SemiMdpActRank4BootstrapPopulatesAllFourSeatsAndPreservesTerminal) {
    constexpr int T = 8;
    constexpr int B = 3;
    std::vector<std::uint8_t> h_act(T * B, 0U);
    std::vector<std::uint8_t> h_val(T * B, 1U);
    std::vector<float> h_rew4(T * B * 4, 0.0F);
    std::vector<std::uint8_t> h_td(T * B, 0U);
    std::vector<std::uint8_t> h_kd(T * B, 0U);
    std::vector<std::uint8_t> h_trk(T * B * 4, 0U);
    std::vector<float> h_ve(T * B, 0.0F);
    std::vector<float> h_boot(B * 16, 0.25F);
    std::vector<float> h_vrk4(T * B * 4, 0.25F);

    const float sharp[4][4] = {
        {0.80F, 0.12F, 0.05F, 0.03F},
        {0.10F, 0.65F, 0.15F, 0.10F},
        {0.07F, 0.15F, 0.60F, 0.18F},
        {0.03F, 0.08F, 0.20F, 0.69F},
    };
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const int s = t & 3;
            h_act[static_cast<std::size_t>(t * B + g)] = static_cast<std::uint8_t>(s);
            for (int r = 0; r < 4; ++r) {
                h_vrk4[static_cast<std::size_t>((t * B + g) * 4 + r)] = sharp[s][r];
            }
        }
    }
    // Lane 0: non-terminal truncated horizon (no kyoku end) -> t=0..3 get all 4 seats sharp!
    // Lane 1: terminates at t=4 with ranks {3, 2, 1, 0} -> t=0..4 must keep exact one-hot!
    h_td[4 * B + 1] = 1U;
    h_kd[4 * B + 1] = 1U;
    h_trk[(4 * B + 1) * 4 + 0] = 3U;
    h_trk[(4 * B + 1) * 4 + 1] = 2U;
    h_trk[(4 * B + 1) * 4 + 2] = 1U;
    h_trk[(4 * B + 1) * 4 + 3] = 0U;
    // Lane 2: kyoku ends on final step t=7 -> pre-kyoku v_rk4_act must NOT overwrite post-kyoku boot!
    h_kd[7 * B + 2] = 1U;
    for (std::size_t s = 0U; s < 4U; ++s) {
        h_boot[(2U * 4U + s) * 4U + 0U] = 0.50F;
        h_boot[(2U * 4U + s) * 4U + 1U] = 0.20F;
        h_boot[(2U * 4U + s) * 4U + 2U] = 0.20F;
        h_boot[(2U * 4U + s) * 4U + 3U] = 0.10F;
    }

    auto mk = [](const auto& v) {
        using T_el = typename std::decay_t<decltype(v)>::value_type;
        T_el* p = nullptr;
        EXPECT_EQ(cudaMalloc(&p, v.size() * sizeof(T_el)), cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(p, v.data(), v.size() * sizeof(T_el), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        return p;
    };
    auto* d_act = mk(h_act);
    auto* d_val = mk(h_val);
    auto* d_rew4 = mk(h_rew4);
    auto* d_td = mk(h_td);
    auto* d_kd = mk(h_kd);
    auto* d_trk = mk(h_trk);
    auto* d_ve = mk(h_ve);
    auto* d_boot = mk(h_boot);
    auto* d_vrk4 = mk(h_vrk4);
    float *d_adv = nullptr, *d_ret = nullptr, *d_rk4_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_adv, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_out, T * B * 16U * sizeof(float)), cudaSuccess);

    hydra3::v72::launch_v72_gae_4seat_semimdp(
        {T, B, 0.995F, 0.95F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
        {d_act,
         d_val,
         d_rew4,
         nullptr,
         d_td,
         d_kd,
         d_trk,
         d_ve,
         d_boot,
         nullptr,
         d_adv,
         d_ret,
         d_rk4_out,
         nullptr,
         nullptr,
         nullptr,
         d_vrk4},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> h_rk4_out(T * B * 16U);
    ASSERT_EQ(
        cudaMemcpy(
            h_rk4_out.data(),
            d_rk4_out,
            h_rk4_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    // Lane 0: non-terminal truncated horizon -> MUST preserve post-horizon h_boot (0.25 uniform),
    //         NEVER clobbered by earlier in-horizon v_rk4_act[t_last] (which caused zero TD error)!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        for (std::size_t r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(h_rk4_out[(0U * B + 0U) * 16U + rel * 4U + r], 0.25F, 1.0e-6F);
        }
    }
    // Lane 1, t=0 (act=0): exact terminal one-hot ranks {3, 2, 1, 0}!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        const std::size_t expected_r = 3U - rel;
        for (std::size_t r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(
                h_rk4_out[(0U * B + 1U) * 16U + rel * 4U + r],
                (r == expected_r) ? 1.0F : 0.0F,
                1.0e-6F
            );
        }
    }
    // Lane 2, t=0: post-kyoku boot [0.50, 0.20, 0.20, 0.10] preserved untouched!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        EXPECT_NEAR(h_rk4_out[(0U * B + 2U) * 16U + rel * 4U + 0U], 0.50F, 1.0e-6F);
    }

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_rew4);
    (void)cudaFree(d_td);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_trk);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_boot);
    (void)cudaFree(d_vrk4);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);
    (void)cudaFree(d_rk4_out);
}

TEST(V72Rl, UnshackledBcDecayToZeroNashPgRefResetAndMixedSelfLeague) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_unshackled");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 2;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_ema_beta = 0.04F;
    cfg.kl_bc_beta = 0.01F;
    cfg.bc_transfer_max = 1.0F;
    cfg.kl_bc_decay_gens = 2;
    cfg.ema_beta = 0.94F;
    cfg.ref_reset_every = 2;
    cfg.ent_scale = 2.0F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.league_ckpts = {"__self__", "__synthetic__"};
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72541ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_NEAR(sum.last_eff_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, PureZeroRlFromScratchSkipsBcAnchorAndEmitsRichTelemetry) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_pure_zero");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.actor_lr = 2.0e-4F;
    cfg.critic_lr = 2.0e-4F;
    cfg.lr_warmup_gens = 2;
    cfg.lr_min_ratio = 0.1F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_ema_beta = 0.04F;
    cfg.kl_bc_beta = 0.0F;
    cfg.ent_scale = 3.0F;
    cfg.ent_scale_end = 1.0F;
    cfg.ema_beta = 0.94F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.fork_audit_prob = 0.10F;
    cfg.fork_horizon = 4;
    cfg.fork_apply_dr_contrast = true;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72542ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_FALSE(sum.bc_anchor_allocated);
    EXPECT_EQ(sum.nonfinite_steps, 0ULL);
    EXPECT_NEAR(sum.last_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_NEAR(sum.last_eff_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_clip_frac));
    EXPECT_TRUE(std::isfinite(sum.last_actor_grad_norm));
    EXPECT_TRUE(std::isfinite(sum.last_critic_grad_norm));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/metrics.jsonl"));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, MidEvalHandshakeSavesSnapshotAndResumesCleanly) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_mid_eval");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 2;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.eval_every = 1;
    cfg.seed = 72549ULL;

    std::filesystem::remove_all(cfg.out_dir);
    bool saw_req = false;
    bool saw_ckpt = false;
    std::atomic<bool> stop_watcher{false};
    std::thread watcher([&]() {
        const std::filesystem::path eval_dir = std::filesystem::path(cfg.out_dir) / "evals";
        const std::filesystem::path req_path = eval_dir / ".eval_req_gen0001";
        const std::filesystem::path done_path = eval_dir / ".eval_done_gen0001";
        const std::filesystem::path ckpt_path =
            std::filesystem::path(cfg.out_dir) / "actor.ema.gen0001.safetensors";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
        while (!stop_watcher.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            if (std::filesystem::exists(req_path)) {
                saw_req = true;
                saw_ckpt = std::filesystem::exists(ckpt_path) &&
                    (std::filesystem::file_size(ckpt_path) > 1024U);
                std::ofstream f(done_path, std::ios::trunc);
                f << "ok\n";
                f.flush();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    stop_watcher.store(true, std::memory_order_release);
    watcher.join();
    EXPECT_TRUE(saw_req);
    EXPECT_TRUE(saw_ckpt);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_EQ(sum.nonfinite_steps, 0ULL);
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, UndiscountedEpisodicGammaOneEliminatesBellmanDrift) {
    // Prove analytically & on GPU that a constant-value undiscounted martingale
    // (V(s_t) = +0.8 in 1st place, V(s_t) = -1.0 in 4th place, terminal utility = V)
    // yields EXACT zero advantage under gamma=1.0F while gamma=0.995F injects
    // spurious negative bias in 1st place and positive bias in 4th place.
    constexpr int T = 16;
    constexpr int B = 2;  // lane 0 = 1st-place lead (+0.8), lane 1 = 4th-place behind (-1.0)
    std::vector<std::uint8_t> h_seat(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_valid(static_cast<std::size_t>(T * B), 1U);
    std::vector<float> h_rew4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<float> h_ds4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<std::uint8_t> h_term(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_kyoku(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_rk4(static_cast<std::size_t>(T * B * 4), 0U);
    std::vector<float> h_vexp(static_cast<std::size_t>(T * B), 0.0F);
    // Lane 0: P(1st)=0.8, P(3rd)=0.2 => E[U_arena] = 0.8*(+1.0) = +0.8
    // Lane 1: P(4th)=5/6, P(3rd)=1/6 => E[U_arena] = (5/6)*(-1.2) = -1.0
    std::vector<float> h_boot(static_cast<std::size_t>(B * 4 * 4), 0.0F);
    h_boot[0] = 0.8F;
    h_boot[2] = 0.2F;
    h_boot[16 + 2] = 1.0F / 6.0F;
    h_boot[16 + 3] = 5.0F / 6.0F;
    for (int t = 0; t < T; ++t) {
        h_vexp[static_cast<std::size_t>(t * B + 0)] = 0.8F;
        h_vexp[static_cast<std::size_t>(t * B + 1)] = -1.0F;
    }

    auto run_with_gamma = [&](float gamma_val, std::vector<float>& h_adv) {
        std::uint8_t *d_seat = nullptr, *d_valid = nullptr, *d_term = nullptr, *d_ky = nullptr,
                     *d_rk4 = nullptr;
        float *d_rew4 = nullptr, *d_ds4 = nullptr, *d_vexp = nullptr, *d_boot = nullptr,
              *d_adv = nullptr, *d_ret = nullptr, *d_rk4s = nullptr, *d_hlg = nullptr,
              *d_hlgm = nullptr;
        ASSERT_EQ(cudaMalloc(&d_seat, h_seat.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_valid, h_valid.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_term, h_term.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ky, h_kyoku.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rk4, h_rk4.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rew4, h_rew4.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ds4, h_ds4.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vexp, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_boot, h_boot.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_adv, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ret, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_rk4s, static_cast<std::size_t>(T * B * 16) * sizeof(float)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_hlg, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_hlgm, h_vexp.size() * sizeof(float)), cudaSuccess);

        ASSERT_EQ(
            cudaMemcpy(d_seat, h_seat.data(), h_seat.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_valid, h_valid.data(), h_valid.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_term, h_term.data(), h_term.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_ky, h_kyoku.data(), h_kyoku.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_rk4, h_rk4.data(), h_rk4.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_rew4,
                h_rew4.data(),
                h_rew4.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_ds4, h_ds4.data(), h_ds4.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_vexp,
                h_vexp.data(),
                h_vexp.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_boot,
                h_boot.data(),
                h_boot.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );

        hydra3::v72::launch_v72_gae_4seat_semimdp(
            {T, B, gamma_val, 0.95F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
            {d_seat,
             d_valid,
             d_rew4,
             d_ds4,
             d_term,
             d_ky,
             d_rk4,
             d_vexp,
             d_boot,
             nullptr,
             d_adv,
             d_ret,
             d_rk4s,
             d_hlg,
             d_hlgm,
             nullptr,
             nullptr},
            nullptr
        );
        h_adv.assign(h_vexp.size(), 0.0F);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_adv.data(), d_adv, h_adv.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        cudaFree(d_seat);
        cudaFree(d_valid);
        cudaFree(d_term);
        cudaFree(d_ky);
        cudaFree(d_rk4);
        cudaFree(d_rew4);
        cudaFree(d_ds4);
        cudaFree(d_vexp);
        cudaFree(d_boot);
        cudaFree(d_adv);
        cudaFree(d_ret);
        cudaFree(d_rk4s);
        cudaFree(d_hlg);
        cudaFree(d_hlgm);
    };

    std::vector<float> adv_g1;
    std::vector<float> adv_g995;
    run_with_gamma(1.0F, adv_g1);
    run_with_gamma(0.995F, adv_g995);
    for (int t = 0; t < T; ++t) {
        EXPECT_NEAR(adv_g1[static_cast<std::size_t>(t * B + 0)], 0.0F, 1.0e-5F);
        EXPECT_NEAR(adv_g1[static_cast<std::size_t>(t * B + 1)], 0.0F, 1.0e-5F);
    }
    // At gamma=0.995F, leading seat gets spurious negative bias and trailing seat gets positive bias!
    EXPECT_LT(adv_g995[0], -0.03F);
    EXPECT_GT(adv_g995[1], +0.03F);
}

TEST(V72Rl, Batch2VrpoKlOldKlUnifGradSemimdpBootRank4AndMuonSmoke) {
    // 1. Exact finite-difference verification of kl_old_beta & kl_unif_beta softmax gradients!
    //    L(z) = kl_old * sum_a p_a (log p_a - log q_a) + kl_unif * sum_a p_a (log p_a + log A)
    constexpr int A = 3;
    const float logits_h[A] = {0.7F, -0.3F, 0.2F};
    const float old_logits[A] = {-0.2F, 0.5F, 0.1F};
    float old_lp_h[A];
    {
        const float mx = std::max({old_logits[0], old_logits[1], old_logits[2]});
        float sm = 0.0F;
        for (int a = 0; a < A; ++a) {
            sm += std::exp(old_logits[a] - mx);
        }
        const float lse = mx + std::log(sm);
        for (int a = 0; a < A; ++a) {
            old_lp_h[a] = old_logits[a] - lse;
        }
    }
    const float kl_old_b = 0.25F;
    const float kl_unif_b = 0.10F;
    auto eval_reg_loss = [&](const float z[A]) -> double {
        double mx = std::max({z[0], z[1], z[2]});
        double sm = 0.0;
        for (int a = 0; a < A; ++a) {
            sm += std::exp(static_cast<double>(z[a]) - mx);
        }
        const double lse = mx + std::log(sm);
        double kl_old = 0.0;
        double kl_unif = 0.0;
        for (int a = 0; a < A; ++a) {
            const double lp = static_cast<double>(z[a]) - lse;
            const double p = std::exp(lp);
            kl_old += p * (lp - static_cast<double>(old_lp_h[a]));
            kl_unif += p * (lp + std::log(static_cast<double>(A)));
        }
        return static_cast<double>(kl_old_b) * kl_old + static_cast<double>(kl_unif_b) * kl_unif;
    };

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr;
    float *d_l = nullptr, *d_olp = nullptr, *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6U * 4U), cudaSuccess);

    const U32 h_off = 0U;
    const std::uint8_t h_lc = static_cast<std::uint8_t>(A);
    const std::uint8_t h_cw = 0U;  // cat 0, non-win state
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, &h_cw, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, logits_h, A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, old_lp_h, A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_dl, 0, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6U * 4U), cudaSuccess);

    hydra3::v72::RlRegV72Config rcfg{};
    rcfg.batch = 1;
    rcfg.kl_ema_beta = 0.0F;
    rcfg.kl_bc_beta = 0.0F;
    rcfg.kl_old_beta = kl_old_b;
    rcfg.kl_unif_beta = kl_unif_b;
    rcfg.ent_alpha0 = 0.0F;
    rcfg.ent_alpha1 = 0.0F;
    rcfg.ent_alpha2 = 0.0F;
    rcfg.ent_alpha3 = 0.0F;
    rcfg.loss_scale = 1.0F;
    hydra3::v72::launch_v72_rl_reg_loss_bwd(
        rcfg,
        {d_off, d_lc, d_cw, d_l, d_olp, nullptr, nullptr, d_dl, d_m6},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    float h_dl[A]{};
    ASSERT_EQ(cudaMemcpy(h_dl, d_dl, A * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    constexpr float eps = 1.0e-3F;
    for (int a = 0; a < A; ++a) {
        float zp[A] = {logits_h[0], logits_h[1], logits_h[2]};
        float zm[A] = {logits_h[0], logits_h[1], logits_h[2]};
        zp[a] += eps;
        zm[a] -= eps;
        const double fd =
            (eval_reg_loss(zp) - eval_reg_loss(zm)) / (2.0 * static_cast<double>(eps));
        EXPECT_NEAR(static_cast<double>(h_dl[a]), fd, 2.0e-4) << "a=" << a;
    }
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_l);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);

    // 2. Truncation rank4_soft target MUST preserve post-horizon boot_rank4_abs (not overwritten by v_rk4_act!)
    {
        constexpr int T = 2;
        constexpr int B = 1;
        const std::uint8_t h_seat[T] = {0U, 0U};
        const std::uint8_t h_valid[T] = {1U, 1U};
        const std::uint8_t h_zero[T] = {0U, 0U};
        const std::uint8_t h_trk4[T * 4] = {};
        const float h_rew4[T * 4] = {};
        const float h_ds4[T * 4] = {};
        const float h_vexp[T] = {0.1F, 0.1F};
        // Post-horizon bootstrap for seat 0 = [0.7, 0.2, 0.05, 0.05]
        float h_boot[16] = {};
        h_boot[0] = 0.70F;
        h_boot[1] = 0.20F;
        h_boot[2] = 0.05F;
        h_boot[3] = 0.05F;
        for (int p = 1; p < 4; ++p) {
            h_boot[p * 4 + p] = 1.0F;
        }
        // Distinct in-horizon v_rk4_act = [0.1, 0.1, 0.1, 0.7]: MUST NOT overwrite h_boot!
        const float h_vrk4[T * 4] = {0.1F, 0.1F, 0.1F, 0.7F, 0.1F, 0.1F, 0.1F, 0.7F};

        std::uint8_t *d_s = nullptr, *d_v = nullptr, *d_z = nullptr, *d_tr = nullptr;
        float *d_r4 = nullptr, *d_d4 = nullptr, *d_ve = nullptr, *d_bt = nullptr;
        float *d_vr = nullptr, *d_ad = nullptr, *d_rt = nullptr, *d_rk = nullptr;
        ASSERT_EQ(cudaMalloc(&d_s, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_v, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_z, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_tr, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_r4, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_d4, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ve, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_bt, 16U * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vr, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ad, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rt, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rk, T * 16U * 4U), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_s, h_seat, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_v, h_valid, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_z, h_zero, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_tr, h_trk4, T * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_r4, h_rew4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_d4, h_ds4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ve, h_vexp, T * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_bt, h_boot, 16U * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_vr, h_vrk4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);

        hydra3::v72::launch_v72_gae_4seat_semimdp(
            {T, B, 1.0F, 0.98F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
            {d_s,
             d_v,
             d_r4,
             d_d4,
             d_z,
             d_z,
             d_tr,
             d_ve,
             d_bt,
             nullptr,
             d_ad,
             d_rt,
             d_rk,
             nullptr,
             nullptr,
             nullptr,
             d_vr},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float out_rk[T * 16]{};
        ASSERT_EQ(cudaMemcpy(out_rk, d_rk, T * 16U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        // Step t=0 and t=1 MUST both carry post-horizon boot [0.70, 0.20, 0.05, 0.05], NOT 0.1/0.7!
        EXPECT_NEAR(out_rk[0], 0.70F, 1.0e-5F);
        EXPECT_NEAR(out_rk[3], 0.05F, 1.0e-5F);
        EXPECT_NEAR(out_rk[16], 0.70F, 1.0e-5F);
        EXPECT_NEAR(out_rk[19], 0.05F, 1.0e-5F);
        (void)cudaFree(d_s);
        (void)cudaFree(d_v);
        (void)cudaFree(d_z);
        (void)cudaFree(d_tr);
        (void)cudaFree(d_r4);
        (void)cudaFree(d_d4);
        (void)cudaFree(d_ve);
        (void)cudaFree(d_bt);
        (void)cudaFree(d_vr);
        (void)cudaFree(d_ad);
        (void)cudaFree(d_rt);
        (void)cudaFree(d_rk);
    }

    // 3. 2-gen Polar-Express Muon + VRPO RL smoke test (0 nonfinite, ep0_init_kl < 1e-5!)
    {
        hydra3::v72::V72RlConfig cfg{};
        cfg.init_actor_ckpt = "__synthetic__";
        cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_vrpo_muon_smoke");
        std::filesystem::remove_all(cfg.out_dir);
        cfg.arch = "fast12m";
        cfg.critic_arch = "fast12m";
        cfg.games = 16;
        cfg.horizon = 8;
        cfg.gens = 2;
        cfg.ppo_epochs = 1;
        cfg.critic_epochs = 1;
        cfg.minibatch_steps = 4;
        cfg.from_scratch = true;
        cfg.use_muon = true;
        cfg.muon_lr_ratio = 3.0F;
        cfg.muon_wd = 0.01F;
        cfg.clip_lo = 0.04F;
        cfg.clip_hi = 0.06F;
        cfg.kl_old_beta = 0.15F;
        cfg.kl_unif_beta = 0.03F;
        cfg.kl_unif_end = 0.01F;
        cfg.kl_ema_beta = 0.02F;
        cfg.kl_bc_beta = 0.0F;
        cfg.actor_anchor_wd = 0.0F;
        cfg.dist_q_rank4 = true;
        cfg.q_mse_weight = 1.50F;
        cfg.q_rk4_weight = 0.25F;
        cfg.gamma = 1.0F;
        cfg.gae_lambda = 0.98F;
        cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
        cfg.dr_control_variate = true;
        cfg.seed = 72899ULL;
        const auto s = hydra3::v72::run_v72_stage2a_ppo(cfg);
        EXPECT_EQ(s.gens_done, 2);
        EXPECT_EQ(s.nonfinite_steps, 0ULL);
        EXPECT_TRUE(std::isfinite(s.last_q_mse));
        EXPECT_TRUE(std::isfinite(s.last_entropy));
        std::filesystem::remove_all(cfg.out_dir);
    }
}

TEST(V72Rl, RolloutAccumAndCriticReplayRingWithMuonAndSelfLeagueSmoke) {
    hydra3::v72::V72RlConfig bad{};
    bad.init_actor_ckpt = "__synthetic__";
    bad.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    bad.arch = "fast12m";
    bad.critic_arch = "fast12m";
    bad.rollout_accum = 2;
    bad.ppo_epochs = 2;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo(bad), std::invalid_argument);

    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_accum_replay");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.gens = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.rollout_accum = 2;
    cfg.critic_replay_gens = 3;
    cfg.critic_replay_passes = 2;
    cfg.from_scratch = true;
    cfg.use_muon = true;
    cfg.muon_lr_ratio = 3.0F;
    cfg.clip_lo = 0.04F;
    cfg.clip_hi = 0.06F;
    cfg.kl_old_beta = 0.15F;
    cfg.kl_unif_beta = 0.015F;
    cfg.kl_ema_beta = 0.02F;
    cfg.kl_bc_beta = 0.0F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.dist_q_rank4 = true;
    cfg.gamma = 1.0F;
    cfg.gae_lambda = 0.98F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dr_control_variate = true;
    cfg.league_ckpts = {"__self__", "__self__", "__self__", "__synthetic__"};
    cfg.seed = 72911ULL;
    const auto s = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 4);
    EXPECT_EQ(s.league_models_loaded, 1);
    EXPECT_EQ(s.nonfinite_steps, 0ULL);
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-5F);
    EXPECT_TRUE(std::isfinite(s.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}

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

TEST(V72Rl, CounterfactualForkCoverageExceeds32RandomizedMultiStepAndUnifStratSplit) {
    using namespace hydra3::v72;
    // 1. Direct kernel test of v72_fork_select_wave_kernel: verifies disjoint without-replacement
    //    selection AND that strategic slots prioritize riichi/dama + Oorasu lanes over calm lanes.
    constexpr int B = 128;
    constexpr int F = 48;
    constexpr int n_unif = 12;
    constexpr int n_strat = 36;
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    std::vector<std::uint8_t> h_lc(B, 8U);
    std::vector<std::uint8_t> h_cw(B, 0U);
    for (int g = 0; g < B; ++g) {
        h_meta[static_cast<std::size_t>(g)].current_player = 0;
        h_meta[static_cast<std::size_t>(g)].done = 0U;
        h_meta[static_cast<std::size_t>(g)].round = (g < 32) ? 7 : 0;  // South-4 Oorasu on [0..31]
        h_meta[static_cast<std::size_t>(g)].riichi_mask = (g < 32) ? 0x2U : 0U;
        h_cw[static_cast<std::size_t>(g)] = (g < 32) ? 1U : 0U;  // Riichi vs dama on [0..31]
    }
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_unif = nullptr;
    float* d_keys = nullptr;
    int *d_lane = nullptr, *d_t = nullptr;
    ASSERT_EQ(cudaMalloc(&d_meta, B * sizeof(mahcu::LaneRolloutMeta)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lane, F * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_t, F * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_unif, F), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);

    launch_v72_fork_select_wave(
        {d_meta,
         d_lc,
         d_cw,
         d_keys,
         d_lane,
         d_t,
         d_unif,
         B,
         5,
         0,
         n_unif,
         n_strat,
         98765ULL,
         1ULL,
         make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 1)},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<int> h_lane(F, -1), h_t(F, -1);
    std::vector<std::uint8_t> h_unif(F, 0U);
    ASSERT_EQ(
        cudaMemcpy(h_lane.data(), d_lane, F * sizeof(int), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_t.data(), d_t, F * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_unif.data(), d_unif, F, cudaMemcpyDeviceToHost), cudaSuccess);
    (void)cudaFree(d_meta);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_lane);
    (void)cudaFree(d_t);
    (void)cudaFree(d_unif);

    std::vector<bool> seen(B, false);
    int hot_in_strat = 0;
    for (int i = 0; i < F; ++i) {
        const int gl = h_lane[static_cast<std::size_t>(i)];
        ASSERT_GE(gl, 0);
        ASSERT_LT(gl, B);
        EXPECT_FALSE(seen[static_cast<std::size_t>(gl)]) << "duplicate fork lane " << gl;
        seen[static_cast<std::size_t>(gl)] = true;
        EXPECT_EQ(h_t[static_cast<std::size_t>(i)], 5);
        EXPECT_EQ(h_unif[static_cast<std::size_t>(i)], (i < n_unif) ? 1U : 0U);
        if (i >= n_unif && gl < 32) {
            ++hot_in_strat;
        }
    }
    // With weight 18 vs 1 on [0..31] (32 hot lanes out of 128), strategic slots MUST strongly
    // concentrate on hot riichi/Oorasu lanes (expected ~26/36 vs ~9/36 uniform).
    EXPECT_GE(hot_in_strat, 18);

    // 2. End-to-end trainer smoke proving fork count exceeds legacy 32 cap and logs valid_forks/Mdec!
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_fork64_smoke");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.games = 128;
    cfg.horizon = 8;
    cfg.minibatch_steps = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.gens = 1;
    cfg.dist_q_rank4 = true;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.fork_audit_prob = 0.08F;  // 0.08 * 1024 = 82 -> capped at min(B/2=64, fork_max_count=64)
    cfg.fork_max_count = 64;
    cfg.fork_horizon = 4;
    cfg.fork_pair_weight = 1.0F;
    cfg.save_every = 100;
    cfg.log_every = 1;
    cfg.seed = 72913ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    std::filesystem::remove_all(cfg.out_dir);
    EXPECT_GT(s.fork_pairs_run, 32ULL);
    EXPECT_LE(s.fork_pairs_run, 64ULL);
    EXPECT_GT(s.last_valid_forks_per_mdec, 30000.0F);
}

TEST(V72Rl, FrontierRegretHeadAndTerminalVerifiedCriticExactMathAndSmoke) {
    using namespace hydra3::v72;
    // 1. Exact FD gradient check on simultaneous Q_abs (dist-q-rank4) + D_regret (scorer.w_out)
    //    proving zero extra params, zero interference, and exact d_sc_mid_act accumulation!
    {
        auto qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        qcfg.enable_event_gru = false;
        V72ModelParams pq;
        pq.allocate_and_init(qcfg, 72931ULL, false);
        const int B = 4;
        const int LC = 3;
        const int TC = B * LC;
        V72ModelWorkspace ws;
        ws.allocate(qcfg, B, TC, false);

        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(B) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
        );
        for (std::size_t i = 0; i < h_tok.size(); ++i) {
            h_tok[i] = __bfloat16_as_ushort(
                __float2bfloat16(0.25F * std::sin(static_cast<float>(i) * 0.017F))
            );
        }
        std::vector<std::int8_t> h_desc(static_cast<std::size_t>(TC) * 16U, 0);
        for (int c = 0; c < TC; ++c) {
            h_desc[static_cast<std::size_t>(c) * 16U] = static_cast<std::int8_t>(c % 34);
            h_desc[static_cast<std::size_t>(c) * 16U + 1U] = 1;
            h_desc[static_cast<std::size_t>(c) * 16U + 2U] = static_cast<std::int8_t>(c % 34);
        }
        std::vector<std::uint32_t> h_off = {0U, 3U, 6U, 9U};
        std::vector<std::uint8_t> h_lc = {3U, 3U, 3U, 3U};
        std::vector<float> h_qt(TC, 0.25F), h_qm(TC, 0.0F), h_rg(TC, 0.0F);
        for (int b = 0; b < B; ++b) {
            h_qm[static_cast<std::size_t>(b * LC)] = 1.0F;
            h_rg[static_cast<std::size_t>(b * LC)] = -0.35F;
            h_rg[static_cast<std::size_t>(b * LC + 1)] = +0.50F;
            h_rg[static_cast<std::size_t>(b * LC + 2)] = -0.15F;
        }

        std::uint16_t* d_tok = nullptr;
        std::int8_t* d_desc = nullptr;
        std::uint32_t* d_off = nullptr;
        std::uint8_t* d_lc = nullptr;
        float *d_qt = nullptr, *d_qm = nullptr, *d_rg = nullptr, *d_l7 = nullptr;
        ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_qt, h_qt.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_qm, h_qm.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rg, h_rg.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_l7, 7U * 4U), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_off, h_off.data(), h_off.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_qt, h_qt.data(), h_qt.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qm, h_qm.data(), h_qm.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_rg, h_rg.data(), h_rg.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );

        const auto pv = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok);
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        fin.emit_regret_head = true;
        fin.q_payoff = pv;

        auto eval_scalar_obj = [&]() -> double {
            V72ForwardOutput fout{};
            v72_model_forward(pq, ws, fin, fout, false, nullptr);
            EXPECT_NE(fout.regret_logits, nullptr);
            std::vector<float> h_q(TC), h_d(TC);
            EXPECT_EQ(
                cudaMemcpy(h_q.data(), fout.action_logits, TC * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            EXPECT_EQ(
                cudaMemcpy(h_d.data(), fout.regret_logits, TC * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            double obj = 0.0;
            for (int i = 0; i < TC; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                if (h_qm[iu] > 0.5F) {
                    const double diff = static_cast<double>(h_q[iu] - h_qt[iu]);
                    obj += 0.5 * (1.0 / static_cast<double>(B)) * diff * diff;
                }
                obj += static_cast<double>(h_rg[iu]) * static_cast<double>(h_d[iu]);
            }
            return obj;
        };

        pq.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_l7, 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(pq, ws, fin, fout, true, nullptr);
        ASSERT_NE(fout.regret_logits, nullptr);
        V72LossTargets tgt{};
        tgt.q_targets = d_qt;
        tgt.q_mask = d_qm;
        tgt.q_weight = 1.0F;
        tgt.regret_grad_in = d_rg;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        v72_model_backward_and_loss(pq, ws, fin, tgt, d_l7, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Verify analytical b_scorer_out grad against exact sum(h_rg) AND FD on w_scorer_out[0]!
        float g_b_out = 0.0F;
        float g_w_out0 = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&g_b_out, pq.grad.b_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(&g_w_out0, pq.grad.w_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double expected_gb = 0.0;
        for (float v : h_rg) {
            expected_gb += static_cast<double>(v);
        }
        EXPECT_NEAR(g_b_out, static_cast<float>(expected_gb), 1.0e-3F);

        float orig_w0 = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig_w0, pq.f32.w_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float eps = 2.0e-2F;
        const float wp = orig_w0 + eps;
        const float wm = orig_w0 - eps;
        ASSERT_EQ(cudaMemcpy(pq.f32.w_scorer_out, &wp, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        pq.sync_bf16_from_f32(nullptr);
        const double lp = eval_scalar_obj();
        ASSERT_EQ(cudaMemcpy(pq.f32.w_scorer_out, &wm, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        pq.sync_bf16_from_f32(nullptr);
        const double lm = eval_scalar_obj();
        ASSERT_EQ(
            cudaMemcpy(pq.f32.w_scorer_out, &orig_w0, 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        pq.sync_bf16_from_f32(nullptr);
        const double fd_w0 = (lp - lm) / (2.0 * static_cast<double>(eps));
        EXPECT_NEAR(
            g_w_out0,
            static_cast<float>(fd_w0),
            0.05F * std::max(1.0F, std::fabs(g_w_out0))
        );

        (void)cudaFree(d_tok);
        (void)cudaFree(d_desc);
        (void)cudaFree(d_off);
        (void)cudaFree(d_lc);
        (void)cudaFree(d_qt);
        (void)cudaFree(d_qm);
        (void)cudaFree(d_rg);
        (void)cudaFree(d_l7);
    }

    // 2. Exact Zero-Mean Gauge Anchor + Huber Paired Regret Kernel Verification
    {
        const int B = 2;
        const int TC = 4;
        std::vector<std::uint32_t> h_off = {0U, 2U};
        std::vector<std::uint8_t> h_lc = {2U, 2U};
        std::vector<std::uint8_t> h_ch = {0U, 1U};
        std::vector<float> h_lp =
            {std::log(0.75F), std::log(0.25F), std::log(0.5F), std::log(0.5F)};
        std::vector<float> h_reg = {1.0F, 3.0F, -2.0F, 2.0F};
        std::vector<std::uint8_t> h_fv = {1U};
        std::vector<std::uint8_t> h_fa = {1U};
        std::vector<float> h_ga = {0.2F};
        std::vector<float> h_gb = {0.5F};
        std::vector<int> h_sl = {0};
        std::vector<int> h_st = {3};

        std::uint32_t* d_off = nullptr;
        std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_fv = nullptr, *d_fa = nullptr;
        float *d_lp = nullptr, *d_reg = nullptr, *d_grad = nullptr, *d_ga = nullptr,
              *d_gb = nullptr, *d_m2 = nullptr;
        int *d_sl = nullptr, *d_st = nullptr;
        ASSERT_EQ(cudaMalloc(&d_off, 8U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lc, 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ch, 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_fv, 1U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_fa, 1U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lp, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_reg, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_grad, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ga, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_gb, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_m2, 8U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_sl, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_st, 4U), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), 8U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), 2U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), 2U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fv, h_fv.data(), 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fa, h_fa.data(), 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_lp, h_lp.data(), 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_reg, h_reg.data(), 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ga, h_ga.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_gb, h_gb.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_sl, h_sl.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_st, h_st.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_m2, 0, 8U), cudaSuccess);

        launch_v72_regret_gauge_grad({d_off, d_lc, d_lp, d_reg, d_grad, B, 0.20F}, nullptr);
        // State 0: mean_d = 0.75*1 + 0.25*3 = 1.5 -> gauge_g = (0.20/2)*1.5*{0.75, 0.25} = {0.1125, 0.0375}
        // State 1: mean_d = 0.5*(-2) + 0.5*2 = 0.0 -> gauge_g = {0, 0}
        // Fork 0 at state 0 (ch=0, alt=1): pred_gap=2.0, true_gap=0.3 -> err=+1.7, huber(1.0)=+1.0 -> +1.0 on idx 1, -1.0 on idx 0!
        launch_v72_fork_scatter_regret_pair(
            {d_off,
             d_lc,
             d_ch,
             d_fv,
             d_fa,
             d_ga,
             d_gb,
             d_reg,
             d_grad,
             d_m2,
             d_sl,
             d_st,
             1,
             3,
             -1,
             B,
             1.0F,
             1.0F},
            nullptr
        );
        std::vector<float> h_out(TC, 0.0F);
        float h_m2[2]{};
        ASSERT_EQ(cudaMemcpy(h_out.data(), d_grad, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(h_m2, d_m2, 8U, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_NEAR(h_out[0], 0.1125F - 1.0F, 1.0e-5F);
        EXPECT_NEAR(h_out[1], 0.0375F + 1.0F, 1.0e-5F);
        EXPECT_NEAR(h_out[2], 0.0F, 1.0e-6F);
        EXPECT_NEAR(h_out[3], 0.0F, 1.0e-6F);
        EXPECT_NEAR(h_m2[0], 1.7F * 1.7F, 1.0e-4F);
        EXPECT_NEAR(h_m2[1], 1.0F, 1.0e-6F);

        (void)cudaFree(d_off);
        (void)cudaFree(d_lc);
        (void)cudaFree(d_ch);
        (void)cudaFree(d_fv);
        (void)cudaFree(d_fa);
        (void)cudaFree(d_lp);
        (void)cudaFree(d_reg);
        (void)cudaFree(d_grad);
        (void)cudaFree(d_ga);
        (void)cudaFree(d_gb);
        (void)cudaFree(d_m2);
        (void)cudaFree(d_sl);
        (void)cudaFree(d_st);
    }

    // 3. Joint End-to-End G1-DR + G1-TV Smoke Run (1-GPU)
    {
        V72RlConfig cfg{};
        cfg.from_scratch = true;
        cfg.init_actor_ckpt = "__scratch__";
        cfg.arch = "fast12m";
        cfg.critic_arch = "fast12m";
        cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_g1_dr_tv_smoke");
        std::filesystem::remove_all(cfg.out_dir);
        cfg.games = 64;
        cfg.horizon = 16;
        cfg.minibatch_steps = 8;
        cfg.ppo_epochs = 1;
        cfg.critic_epochs = 1;
        cfg.gens = 2;
        cfg.dist_q_rank4 = true;
        cfg.dr_control_variate = true;
        cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
        cfg.fork_audit_prob = 0.05F;
        cfg.fork_max_count = 16;
        cfg.fork_horizon = 4;
        cfg.regret_head = true;
        cfg.regret_use_for_dr = true;
        cfg.regret_dr_blend = 0.5F;
        cfg.tv_critic_slots = 4;
        cfg.tv_critic_cap = 256;
        cfg.tv_critic_passes = 1;
        cfg.save_every = 100;
        cfg.log_every = 1;
        cfg.seed = 72933ULL;
        const V72RlSummary s = run_v72_stage2a_ppo(cfg);
        std::filesystem::remove_all(cfg.out_dir);
        EXPECT_EQ(s.gens_done, 2);
        EXPECT_EQ(s.nonfinite_steps, 0ULL);
        EXPECT_LT(s.max_ep0_init_kl, 1.0e-5F);
        EXPECT_GT(s.fork_pairs_run, 0ULL);
        EXPECT_TRUE(std::isfinite(s.last_regret_pair_mse));
        EXPECT_TRUE(std::isfinite(s.last_regret_sign_acc));
    }
}

TEST(V72Rl, TerminalVerifiedRingExactCaptureCommitAndGather) {
    using namespace hydra3::v72;
    // Direct deterministic proof of Lock-Free Flat-Pool + Split-Ring Bernoulli G1-TV:
    //   - Held-out lane 0 ((g&7)==0 / g==0 for B=4) routes STRICTLY to calib_ring (0% leak to train!)
    //   - Training lanes 1 & 2 route to train_ring with exact actor-relative rank4, Arena PL u,
    //     and per-lane lambda; freed pending pool slots return to free_stack (d_pend_overflow==0)!
    const int B = 4;
    const int pend_cap = 16;
    const int cap = 16;
    const int calib_cap = 8;
    const int batch_tv = 4;

    std::vector<std::uint16_t> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats),
        0U
    );
    for (int g = 0; g < B; ++g) {
        h_tok
            [static_cast<std::size_t>(g) *
             static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)] =
                static_cast<std::uint16_t>(100 + g);
    }
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(B) * 2U * 16U, 0);
    for (int g = 0; g < B; ++g) {
        h_desc[(static_cast<std::size_t>(g) * 2U + 1U) * 16U] = static_cast<std::int8_t>(20 + g);
    }
    std::vector<std::uint32_t> h_off = {0U, 2U, 4U, 6U};
    std::vector<std::uint8_t> h_lc = {2U, 2U, 2U, 2U};
    std::vector<std::uint8_t> h_ch = {1U, 1U, 1U, 1U};
    std::vector<std::uint8_t> h_cw = {1U, 1U, 1U, 1U};
    std::vector<float> h_lp = {-0.1F, -2.0F, -0.1F, -2.0F, -0.1F, -2.0F, -0.1F, -2.0F};
    std::vector<float> h_qp = {-0.5F, +0.5F, -0.5F, +0.5F, -0.5F, +0.5F, -0.5F, +0.5F};
    std::vector<float> h_lam = {7.4F, 8.5F, 10.0F, 12.0F};
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    for (int g = 0; g < B; ++g) {
        h_meta[static_cast<std::size_t>(g)].current_player = static_cast<std::int8_t>(g & 3);
        h_meta[static_cast<std::size_t>(g)].done = 0U;
    }
    // Lanes 0 (held-out calib), 1 (train), 2 (train) finish; lane 3 stays pending!
    std::vector<std::uint8_t> h_done = {1U, 1U, 1U, 0U};
    // Exact abs-seat final ranks:
    //   Lane 0 (actor_seat=0): abs ranks {1, 0, 2, 3} -> hero 0 is 2nd (rank 1 -> Arena PL u=+0.6)
    //   Lane 1 (actor_seat=1): abs ranks {3, 0, 2, 1} -> hero 1 is 1st (rank 0 -> u=+1.0), rel {0,2,1,3}
    //   Lane 2 (actor_seat=2): abs ranks {0, 1, 3, 2} -> hero 2 is 4th (rank 3 -> u=-1.2), rel {3,2,0,1}
    std::vector<std::uint8_t> h_rk_abs = {1, 0, 2, 3, 3, 0, 2, 1, 0, 1, 3, 2, 0, 1, 2, 3};

    std::uint16_t *d_tok = nullptr, *d_ptok = nullptr, *d_rtok = nullptr, *d_ctok = nullptr,
                  *d_otok = nullptr;
    std::int8_t *d_desc = nullptr, *d_pdesc = nullptr, *d_rdesc = nullptr, *d_cdesc = nullptr,
                *d_odesc = nullptr;
    std::uint32_t *d_off = nullptr, *d_cur = nullptr, *d_ccur = nullptr, *d_gv = nullptr,
                  *d_ovf = nullptr, *d_ooff = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cw = nullptr, *d_pseat = nullptr,
                 *d_done = nullptr, *d_rkabs = nullptr, *d_rrk = nullptr, *d_crk = nullptr,
                 *d_olc = nullptr, *d_ork = nullptr;
    float *d_lp = nullptr, *d_qp = nullptr, *d_lam = nullptr, *d_plam = nullptr, *d_rlam = nullptr,
          *d_clam = nullptr, *d_olam = nullptr, *d_ru = nullptr, *d_cu = nullptr, *d_oqt = nullptr,
          *d_oqm = nullptr, *d_oqrk4 = nullptr;
    int *d_phead = nullptr, *d_pnext = nullptr, *d_fstack = nullptr, *d_ftop = nullptr;
    mahcu::LaneRolloutMeta* d_meta = nullptr;

    auto mal = [](auto*& p, std::size_t n) {
        ASSERT_EQ(cudaMalloc(&p, n * sizeof(*p)), cudaSuccess);
        ASSERT_EQ(cudaMemset(p, 0, n * sizeof(*p)), cudaSuccess);
    };
    mal(d_tok, h_tok.size());
    mal(d_ptok,
        static_cast<std::size_t>(pend_cap) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_rtok,
        static_cast<std::size_t>(cap) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_ctok,
        static_cast<std::size_t>(calib_cap) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_otok,
        static_cast<std::size_t>(batch_tv) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_desc, h_desc.size());
    mal(d_pdesc, static_cast<std::size_t>(pend_cap) * 16U);
    mal(d_rdesc, static_cast<std::size_t>(cap) * 16U);
    mal(d_cdesc, static_cast<std::size_t>(calib_cap) * 16U);
    mal(d_odesc, static_cast<std::size_t>(batch_tv) * 16U);
    mal(d_off, B);
    mal(d_cur, 1U);
    mal(d_ccur, 1U);
    mal(d_gv, 1U);
    mal(d_ovf, 1U);
    mal(d_ooff, batch_tv);
    mal(d_lc, B);
    mal(d_ch, B);
    mal(d_cw, B);
    mal(d_pseat, pend_cap);
    mal(d_done, B);
    mal(d_rkabs, B * 4U);
    mal(d_rrk, static_cast<std::size_t>(cap) * 4U);
    mal(d_crk, static_cast<std::size_t>(calib_cap) * 4U);
    mal(d_olc, batch_tv);
    mal(d_ork, batch_tv * 4U);
    mal(d_lp, h_lp.size());
    mal(d_qp, h_qp.size());
    mal(d_lam, B);
    mal(d_plam, pend_cap);
    mal(d_rlam, cap);
    mal(d_clam, calib_cap);
    mal(d_olam, batch_tv);
    mal(d_ru, cap);
    mal(d_cu, calib_cap);
    mal(d_oqt, batch_tv);
    mal(d_oqm, batch_tv);
    mal(d_oqrk4, batch_tv * 4U);
    mal(d_phead, B);
    mal(d_pnext, pend_cap);
    mal(d_fstack, pend_cap);
    mal(d_ftop, 1U);
    mal(d_meta, B);

    std::vector<int> init_head(B, -1);
    std::vector<int> init_next(pend_cap, -1);
    std::vector<int> init_stack(pend_cap, 0);
    std::iota(init_stack.begin(), init_stack.end(), 0);
    ASSERT_EQ(
        cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lp, h_lp.data(), h_lp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lam, h_lam.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_done, h_done.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rkabs, h_rk_abs.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_phead, init_head.data(), B * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_pnext, init_next.data(), pend_cap * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_fstack, init_stack.data(), pend_cap * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_ftop, &pend_cap, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);

    // Step 1: Deterministic p=1.0 Bernoulli capture twice per lane -> 2 slots per lane (8 total)!
    for (std::uint64_t step = 1ULL; step <= 2ULL; ++step) {
        RlTvCaptureArgs ca{};
        ca.tok_priv_b = d_tok;
        ca.desc_compact_c = d_desc;
        ca.offsets_b = d_off;
        ca.lc_b = d_lc;
        ca.chosen_idx_b = d_ch;
        ca.cat_win_b = d_cw;
        ca.beh_logp_c = d_lp;
        ca.q_priv_c = d_qp;
        ca.meta_pre_b = d_meta;
        ca.lane_lambda_b = d_lam;
        ca.pend_tok_priv = d_ptok;
        ca.pend_desc16 = d_pdesc;
        ca.pend_seat = d_pseat;
        ca.pend_lambda = d_plam;
        ca.pend_head = d_phead;
        ca.pend_next = d_pnext;
        ca.free_stack = d_fstack;
        ca.d_free_top = d_ftop;
        ca.d_pend_overflow = d_ovf;
        ca.games = B;
        ca.pend_cap = pend_cap;
        ca.c_tv = 1.0F;
        ca.p_calib = 1.0F;
        ca.default_lambda = 8.5F;
        ca.rng_seed = 72941ULL;
        ca.rng_step = step;
        ca.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
        launch_v72_tv_capture_step(ca, nullptr);
    }

    // Step 2: Commit completed lanes 0 (calib: 2 entries) and 1,2 (train: 4 entries)!
    RlTvCommitArgs com{};
    com.term_done_b = d_done;
    com.term_rank4_abs_b = d_rkabs;
    com.pend_tok_priv = d_ptok;
    com.pend_desc16 = d_pdesc;
    com.pend_seat = d_pseat;
    com.pend_lambda = d_plam;
    com.pend_head = d_phead;
    com.pend_next = d_pnext;
    com.free_stack = d_fstack;
    com.d_free_top = d_ftop;
    com.ring_tok_priv = d_rtok;
    com.ring_desc16 = d_rdesc;
    com.ring_rank4_rel = d_rrk;
    com.ring_hero_u = d_ru;
    com.ring_lambda = d_rlam;
    com.ring_write_cursor = d_cur;
    com.calib_tok_priv = d_ctok;
    com.calib_desc16 = d_cdesc;
    com.calib_rank4_rel = d_crk;
    com.calib_hero_u = d_cu;
    com.calib_lambda = d_clam;
    com.calib_write_cursor = d_ccur;
    com.gen_verified_cnt = d_gv;
    com.games = B;
    com.pend_cap = pend_cap;
    com.ring_cap = cap;
    com.calib_cap = calib_cap;
    com.uma_lambda = 8.5F;
    com.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    com.has_multi_lambda = false;
    launch_v72_tv_commit_completed(com, nullptr);

    std::uint32_t h_cur = 0U, h_ccur = 0U, h_gv = 0U, h_ovf = 0U;
    int h_ftop = 0;
    std::vector<int> h_phead_post(B, -1);
    ASSERT_EQ(cudaMemcpy(&h_cur, d_cur, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ccur, d_ccur, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_gv, d_gv, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ovf, d_ovf, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ftop, d_ftop, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_phead_post.data(), d_phead, B * sizeof(int), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    EXPECT_EQ(h_cur, 4U);  // lanes 1 & 2 (2 each) ONLY
    EXPECT_EQ(h_ccur, 2U);  // held-out lane 0 (2 entries) ONLY -> 0.00% leakage!
    EXPECT_EQ(h_gv, 6U);
    EXPECT_EQ(h_ovf, 0U);
    EXPECT_EQ(h_ftop, pend_cap - 2);  // 6 freed back, 2 still pending on lane 3!
    EXPECT_EQ(h_phead_post[0], -1);
    EXPECT_EQ(h_phead_post[1], -1);
    EXPECT_EQ(h_phead_post[2], -1);
    EXPECT_GE(h_phead_post[3], 0);

    // Step 3: Direct O(1) gather from train_ring and verify exact ground-truth one-hot rank4 & PL u!
    RlTvGatherArgs ga{};
    ga.ring_tok_priv = d_rtok;
    ga.ring_desc16 = d_rdesc;
    ga.ring_rank4_rel = d_rrk;
    ga.ring_hero_u = d_ru;
    ga.ring_lambda = d_rlam;
    ga.out_tok_priv = d_otok;
    ga.out_desc16 = d_odesc;
    ga.out_offsets = d_ooff;
    ga.out_lc = d_olc;
    ga.out_rank4_hard = d_ork;
    ga.out_q_tgt = d_oqt;
    ga.out_q_mask = d_oqm;
    ga.out_q_rk4_soft = d_oqrk4;
    ga.out_lambda = d_olam;
    ga.batch_tv = batch_tv;
    ga.filled_verified = static_cast<int>(h_cur);
    ga.ring_cap = cap;
    ga.default_lambda = 8.5F;
    ga.rng_seed = 72941ULL;
    ga.rng_step = 3ULL;
    ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, 0, 0);
    launch_v72_tv_gather_minibatch(ga, nullptr);

    std::vector<std::uint16_t> h_otok(
        static_cast<std::size_t>(batch_tv) *
        static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    );
    std::vector<std::int8_t> h_odesc(static_cast<std::size_t>(batch_tv) * 16U);
    std::vector<std::uint32_t> h_ooff(batch_tv);
    std::vector<std::uint8_t> h_olc(batch_tv), h_ork(batch_tv * 4U);
    std::vector<float> h_oqt(batch_tv), h_oqm(batch_tv), h_oqrk4(batch_tv * 4U);
    ASSERT_EQ(
        cudaMemcpy(h_otok.data(), d_otok, h_otok.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_odesc.data(), d_odesc, h_odesc.size(), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_ooff.data(), d_ooff, batch_tv * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_olc.data(), d_olc, batch_tv, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_ork.data(), d_ork, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_oqt.data(), d_oqt, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_oqm.data(), d_oqm, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_oqrk4.data(), d_oqrk4, batch_tv * 16U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    for (int i = 0; i < batch_tv; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        EXPECT_EQ(h_ooff[iu], static_cast<std::uint32_t>(i));
        EXPECT_EQ(h_olc[iu], 1U);
        EXPECT_FLOAT_EQ(h_oqm[iu], 1.0F);
        const std::uint16_t tag =
            h_otok[iu * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)];
        ASSERT_TRUE(tag == 101U || tag == 102U);  // NEVER held-out lane 0 (100)!
        if (tag == 101U) {
            EXPECT_EQ(h_odesc[iu * 16U], 21);
            EXPECT_NEAR(h_oqt[iu], 1.0F, 1.0e-6F);
            EXPECT_EQ(h_ork[iu * 4U + 0U], 0U);
            EXPECT_EQ(h_ork[iu * 4U + 1U], 2U);
            EXPECT_EQ(h_ork[iu * 4U + 2U], 1U);
            EXPECT_EQ(h_ork[iu * 4U + 3U], 3U);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 0U], 1.0F);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 3U], 0.0F);
        } else {
            EXPECT_EQ(h_odesc[iu * 16U], 22);
            EXPECT_NEAR(h_oqt[iu], -1.2F, 1.0e-6F);
            EXPECT_EQ(h_ork[iu * 4U + 0U], 3U);
            EXPECT_EQ(h_ork[iu * 4U + 1U], 2U);
            EXPECT_EQ(h_ork[iu * 4U + 2U], 0U);
            EXPECT_EQ(h_ork[iu * 4U + 3U], 1U);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 3U], 1.0F);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 0U], 0.0F);
        }
    }

    // Step 4: Verify calib_ring holds ONLY held-out lane 0 (tag 100, Arena PL 2nd = +0.6)!
    ga.ring_tok_priv = d_ctok;
    ga.ring_desc16 = d_cdesc;
    ga.ring_rank4_rel = d_crk;
    ga.ring_hero_u = d_cu;
    ga.ring_lambda = d_clam;
    ga.batch_tv = 2;
    ga.filled_verified = static_cast<int>(h_ccur);
    ga.ring_cap = calib_cap;
    launch_v72_tv_gather_minibatch(ga, nullptr);
    ASSERT_EQ(
        cudaMemcpy(
            h_otok.data(),
            d_otok,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_oqt.data(), d_oqt, 2U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(h_otok[0], 100U);
    EXPECT_NEAR(h_oqt[0], 0.6F, 1.0e-6F);

    (void)cudaFree(d_tok);
    (void)cudaFree(d_ptok);
    (void)cudaFree(d_rtok);
    (void)cudaFree(d_ctok);
    (void)cudaFree(d_otok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_pdesc);
    (void)cudaFree(d_rdesc);
    (void)cudaFree(d_cdesc);
    (void)cudaFree(d_odesc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_cur);
    (void)cudaFree(d_ccur);
    (void)cudaFree(d_gv);
    (void)cudaFree(d_ovf);
    (void)cudaFree(d_ooff);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_pseat);
    (void)cudaFree(d_done);
    (void)cudaFree(d_rkabs);
    (void)cudaFree(d_rrk);
    (void)cudaFree(d_crk);
    (void)cudaFree(d_olc);
    (void)cudaFree(d_ork);
    (void)cudaFree(d_lp);
    (void)cudaFree(d_qp);
    (void)cudaFree(d_lam);
    (void)cudaFree(d_plam);
    (void)cudaFree(d_rlam);
    (void)cudaFree(d_clam);
    (void)cudaFree(d_olam);
    (void)cudaFree(d_ru);
    (void)cudaFree(d_cu);
    (void)cudaFree(d_oqt);
    (void)cudaFree(d_oqm);
    (void)cudaFree(d_oqrk4);
    (void)cudaFree(d_phead);
    (void)cudaFree(d_pnext);
    (void)cudaFree(d_fstack);
    (void)cudaFree(d_ftop);
    (void)cudaFree(d_meta);
}

TEST(V72Rl, PhiloxOpenFloatNeverHitsOneOrZero) {
    using namespace hydra3::v72;
    const std::uint32_t edge_bits[] = {
        0U,
        1U,
        511U,
        512U,
        0x7FFFFFFFU,
        0x80000000U,
        0xFFFFFE00U,
        0xFFFFFFFEU,
        0xFFFFFFFFU,
    };
    for (std::uint32_t b : edge_bits) {
        const float u = philox_u01_open(b);
        EXPECT_GT(u, 0.0F) << "bits=" << b;
        EXPECT_LT(u, 1.0F) << "bits=" << b;
        const float gumbel = -std::log(-std::log(u));
        EXPECT_TRUE(std::isfinite(gumbel)) << "bits=" << b << " u=" << u;
    }
    // Verify extreme upper edge is strictly < 1.0f with exact 23-bit midpoint spacing (1 - 2^-24).
    EXPECT_LT(philox_u01_open(0xFFFFFFFFU), 1.0F);
    EXPECT_GT(philox_u01_open(0xFFFFFFFFU), 0.9999999F);
}

TEST(V72Rl, LogSoftmaxSampleTemperatureConsistency) {
    using namespace hydra3::v72;
    constexpr int B = 2;
    constexpr int TC = 6;
    const std::vector<std::uint32_t> h_off = {0U, 3U};
    const std::vector<std::uint8_t> h_lc = {3U, 3U};
    const std::vector<float> h_logits = {1.5F, -0.5F, 0.25F, -2.0F, 0.0F, 2.0F};
    std::vector<std::int8_t> h_desc(TC * 16U, 0);
    for (int i = 0; i < TC; ++i) {
        h_desc[static_cast<std::size_t>(i) * 16U] = static_cast<std::int8_t>(i);
    }

    float *d_l = nullptr, *d_lp = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr;
    std::int32_t* d_aid = nullptr;
    ASSERT_EQ(cudaMalloc(&d_l, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lp, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(std::uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_aid, B * sizeof(std::int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, h_logits.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);

    for (float inv_t : {0.5F, 2.0F}) {
        RlSampleV72Config scfg{};
        scfg.batch = B;
        scfg.inv_temp = inv_t;
        scfg.rng_seed = 72999ULL;
        scfg.rng_step = 1ULL;
        scfg.rng_stream_id = make_v72_rng_stream(V72RngDomain::ActorRollout, 0, 0);
        launch_v72_logsoftmax_sample(
            scfg,
            {d_l, d_desc, d_off, d_lc, d_lp, d_ch, d_aid, nullptr, nullptr},
            nullptr
        );
        std::vector<float> h_lp(TC, 0.0F);
        ASSERT_EQ(cudaMemcpy(h_lp.data(), d_lp, TC * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int g = 0; g < B; ++g) {
            const int off = static_cast<int>(h_off[static_cast<std::size_t>(g)]);
            const int n = static_cast<int>(h_lc[static_cast<std::size_t>(g)]);
            double mx = -1.0e30;
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                mx = std::max(mx, static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t));
            }
            double se = 0.0;
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                se +=
                    std::exp(static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t) - mx);
            }
            const double lz = mx + std::log(se);
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                const double ref_lp =
                    static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t) - lz;
                EXPECT_NEAR(static_cast<double>(h_lp[idx]), ref_lp, 1.0e-5);
            }
        }
    }

    (void)cudaFree(d_l);
    (void)cudaFree(d_lp);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_aid);
}

TEST(V72Rl, ForkPairsShareWallAcrossKyokuTransition) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig src_cfg{};
    src_cfg.fused_riichi = true;
    src_cfg.crn_round_wall_key = false;
    mahcu::CudaBatch src(tbl.view, src_cfg, 4, 72880ULL, false);
    src.reset();

    // Clone 2 source lanes into 2 paired branches (0 <-> 2 and 1 <-> 3) inside fork_batch with
    // crn_round_wall_key = true and a fresh pair_seed_base. Advance ALL 4 lanes with identical
    // first-legal actions until BOTH pairs cross at least one kyoku boundary (round or honba changes).
    // Assert branches A and B remain BIT-IDENTICAL across the kyoku boundary (deck + hands!),
    // while pair 0 and pair 1 receive distinct next-kyoku walls!
    mahcu::EngineConfig fcfg{};
    fcfg.fused_riichi = true;
    fcfg.crn_round_wall_key = true;
    mahcu::CudaBatch forks(tbl.view, fcfg, 4, 72881ULL, false);
    forks.reset();

    const int h_src[2] = {0, 1};
    int* d_src = nullptr;
    ASSERT_EQ(cudaMalloc(&d_src, sizeof(h_src)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_src, h_src, sizeof(h_src), cudaMemcpyHostToDevice), cudaSuccess);
    forks.copy_indexed_pairs_from_async(src, d_src, 2, 0, 2, nullptr, 0x72F04C5EED1234ULL);
    (void)cudaFree(d_src);

    std::vector<mahcu::State> init_st(4);
    forks.download_states(init_st.data());
    const int init_r0 = init_st[0].round.round;
    const int init_h0 = init_st[0].round.honba;
    const int init_r1 = init_st[1].round.round;
    const int init_h1 = init_st[1].round.honba;

    bool crossed0 = false;
    bool crossed1 = false;
    std::vector<mahcu::State> cur(4);
    mahcu::i32 acts[4] = {};
    for (int step = 0; step < 600 && !(crossed0 && crossed1); ++step) {
        forks.download_states(cur.data());
        for (int lane = 0; lane < 4; ++lane) {
            const int cp = cur[static_cast<std::size_t>(lane)].current_player;
            int chosen = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (cur[static_cast<std::size_t>(lane)].players.legal_action_mask[cp][a] != 0U) {
                    chosen = a;
                    break;
                }
            }
            acts[lane] = chosen;
        }
        // Guarantee identical actions for branches A and B in each pair!
        acts[2] = acts[0];
        acts[3] = acts[1];
        forks.step(acts);
        forks.download_states(cur.data());
        if (!crossed0 && (cur[0].round.round != init_r0 || cur[0].round.honba != init_h0)) {
            crossed0 = true;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                EXPECT_EQ(cur[0].round.deck[i], cur[2].round.deck[i]) << "pair 0 deck idx " << i;
            }
            for (int p = 0; p < 4; ++p) {
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    EXPECT_EQ(cur[0].players.hand[p][f], cur[2].players.hand[p][f]);
                }
            }
        }
        if (!crossed1 && (cur[1].round.round != init_r1 || cur[1].round.honba != init_h1)) {
            crossed1 = true;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                EXPECT_EQ(cur[1].round.deck[i], cur[3].round.deck[i]) << "pair 1 deck idx " << i;
            }
            for (int p = 0; p < 4; ++p) {
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    EXPECT_EQ(cur[1].players.hand[p][f], cur[3].players.hand[p][f]);
                }
            }
        }
    }
    EXPECT_TRUE(crossed0);
    EXPECT_TRUE(crossed1);
    int diff_deck = 0;
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
        if (cur[0].round.deck[i] != cur[1].round.deck[i]) {
            ++diff_deck;
        }
    }
    EXPECT_GT(diff_deck, 40);
}

TEST(V72Rl, CriticWarmupOwnLrClockAndSplitMetrics) {
    using namespace hydra3::v72;
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_r25_critic_warmup_clock");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.games = 64;
    cfg.horizon = 16;
    cfg.minibatch_steps = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.gens = 5;
    cfg.critic_warmup_gens = 4;
    cfg.lr_warmup_gens = 20;  // old bug pinned critic_lr at 1/20 = 5% during all 4 warmup gens!
    cfg.actor_lr = 1.0e-4F;
    cfg.critic_lr = 1.0e-4F;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.fork_audit_prob = 0.05F;
    cfg.fork_max_count = 16;
    cfg.fork_horizon = 4;
    cfg.regret_head = true;
    cfg.regret_use_for_dr = false;  // auxiliary-only mode!
    cfg.regret_dr_blend = 0.0F;
    cfg.tv_critic_slots = 4;
    cfg.tv_critic_cap = 256;
    cfg.tv_critic_passes = 1;
    cfg.save_every = 100;
    cfg.log_every = 1;
    cfg.seed = 72955ULL;

    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 5);
    EXPECT_EQ(s.nonfinite_steps, 0ULL);
    EXPECT_TRUE(std::isfinite(s.last_q_mse_pure));
    EXPECT_TRUE(std::isfinite(s.last_q_act_rk4_ce));
    EXPECT_GE(s.last_q_mse_pure, 0.0F);
    EXPECT_GT(s.last_q_act_rk4_ce, 0.0F);
    EXPECT_GT(s.last_regret_pool_n, 0);
    EXPECT_TRUE(std::isfinite(s.last_regret_pred_rms));
    EXPECT_TRUE(std::isfinite(s.last_regret_pool_slope));
    EXPECT_TRUE(std::isfinite(s.last_regret_pool_corr));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_q_mse));
    EXPECT_TRUE(std::isfinite(s.last_tv_unif_rk4_ce));

    // Read metrics.jsonl and prove critic_lr ramped smoothly to full 1e-4 during gens 1..4!
    std::ifstream mf(std::filesystem::path(cfg.out_dir) / "metrics.jsonl");
    ASSERT_TRUE(mf.is_open());
    std::vector<double> clrs;
    std::string line;
    while (std::getline(mf, line)) {
        const auto pos = line.find("\"critic_lr\":");
        ASSERT_NE(pos, std::string::npos) << line;
        clrs.push_back(std::stod(line.substr(pos + 12U)));
        EXPECT_NE(line.find("\"q_mse\":"), std::string::npos);
        EXPECT_NE(line.find("\"q_loss_total\":"), std::string::npos);
        EXPECT_NE(line.find("\"q_act_rk4_ce\":"), std::string::npos);
        EXPECT_NE(line.find("\"regret_pool_n\":"), std::string::npos);
        EXPECT_NE(line.find("\"tv_unif_n\":"), std::string::npos);
    }
    mf.close();
    std::filesystem::remove_all(cfg.out_dir);
    ASSERT_EQ(clrs.size(), 5U);
    EXPECT_NEAR(clrs[0], 2.5e-5, 1.0e-7);  // gen 1 of 4: 1/4 * 1e-4
    EXPECT_NEAR(clrs[1], 5.0e-5, 1.0e-7);  // gen 2 of 4: 2/4 * 1e-4
    EXPECT_NEAR(clrs[2], 7.5e-5, 1.0e-7);  // gen 3 of 4: 3/4 * 1e-4
    EXPECT_NEAR(clrs[3], 1.0e-4, 1.0e-7);  // gen 4 of 4: full 1.0x critic_lr (not 5e-6!)
    EXPECT_GT(clrs[4], 8.0e-5);  // gen 5: smooth cosine continuation, no post-warmup cliff!
}

TEST(V72Rl, PrivQFactorizationAZeroLeakageCpuAndGpu) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 2, 72971ULL, false);
    batch.reset();
    // Advance a few plies so deck/hands/rivers are mid-kyoku.
    std::vector<mahcu::State> sts(2);
    mahcu::i32 acts[2] = {};
    for (int step = 0; step < 12; ++step) {
        batch.download_states(sts.data());
        for (int g = 0; g < 2; ++g) {
            const int cp = sts[static_cast<std::size_t>(g)].current_player;
            acts[g] = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (sts[static_cast<std::size_t>(g)].players.legal_action_mask[cp][a] != 0U) {
                    acts[g] = a;
                    break;
                }
            }
        }
        batch.step(acts);
    }
    batch.download_states(sts.data());
    mahcu::State st0 = sts[0];
    mahcu::State st_mut = st0;

    // 1. Mutate face-down ura_dora_indicators[0] to a different face.
    st_mut.round.ura_dora_indicators[0] =
        static_cast<mahcu::i8>((static_cast<int>(st0.round.ura_dora_indicators[0]) + 5) % 34);
    // 2. Swap a live-wall tile (ld) with an unseen dead-wall tile (ura slot 8, distinct from
    //    revealed omote dora indicator 9 and drawn rinshan 10..13).
    const int ld = static_cast<int>(st0.round.last_deck_ix);
    const int nd = static_cast<int>(st0.round.next_deck_ix);
    ASSERT_LT(ld, nd);
    int swap_live_ix = ld;
    for (int ix = ld; ix <= nd; ++ix) {
        if (st0.round.deck[ix] != st0.round.deck[8]) {
            swap_live_ix = ix;
            break;
        }
    }
    ASSERT_NE(st0.round.deck[swap_live_ix], st0.round.deck[8]);
    std::swap(st_mut.round.deck[swap_live_ix], st_mut.round.deck[8]);

    // CPU check: Factorization-A MUST have 0.000000 diff; legacy MUST differ!
    std::vector<mahcu::u16> cpu_fa0(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_fa1(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_leg0(mahcu::kPrivTokenFloatsV72, 0U);
    std::vector<mahcu::u16> cpu_leg1(mahcu::kPrivTokenFloatsV72, 0U);
    mahcu::V72EncodeMeta meta_fa{};
    meta_fa.privq_factorization_a = true;
    mahcu::V72EncodeMeta meta_leg{};
    meta_leg.privq_factorization_a = false;
    mahcu::encode_priv_tokens_v72(tbl.view, st0, ecfg.rules, meta_fa, cpu_fa0.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st_mut, ecfg.rules, meta_fa, cpu_fa1.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st0, ecfg.rules, meta_leg, cpu_leg0.data());
    mahcu::encode_priv_tokens_v72(tbl.view, st_mut, ecfg.rules, meta_leg, cpu_leg1.data());

    int leg_diffs = 0;
    for (std::size_t i = 0U; i < cpu_fa0.size(); ++i) {
        EXPECT_EQ(cpu_fa0[i], cpu_fa1[i]) << "Factorization-A CPU leaked at idx=" << i;
        if (cpu_leg0[i] != cpu_leg1[i]) {
            ++leg_diffs;
        }
    }
    EXPECT_GT(leg_diffs, 0);
    // Verify ura cols (tile priv col +7 & opp priv col +6) are exact zero in Factorization-A!
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        EXPECT_EQ(
            cpu_fa0[static_cast<std::size_t>(
                f * mahcu::kPrivTokenWidthV72 + mahcu::kTokenWidthV72 + 7
            )],
            0U
        );
    }
    for (int o = 0; o < 3; ++o) {
        EXPECT_EQ(
            cpu_fa0[static_cast<std::size_t>(
                (35 + o) * mahcu::kPrivTokenWidthV72 + mahcu::kTokenWidthV72 + 6
            )],
            0U
        );
    }

    // GPU check: launch_packet_v72_priv_state with privq_factorization_a=true matches CPU bit-for-bit
    // and produces 0.000000 diff between st0 and st_mut!
    std::vector<mahcu::u16> pub_h(2U * mahcu::kTokenFloatsV72, 0U);
    mahcu::encode_actor_tokens_v72(
        tbl.view,
        st0,
        ecfg.rules,
        meta_fa,
        false,
        pub_h.data(),
        nullptr
    );
    mahcu::encode_actor_tokens_v72(
        tbl.view,
        st_mut,
        ecfg.rules,
        meta_fa,
        false,
        pub_h.data() + mahcu::kTokenFloatsV72,
        nullptr
    );
    mahcu::State two_st[2] = {st0, st_mut};
    mahcu::State* d_st = nullptr;
    mahcu::u16* d_pub = nullptr;
    mahcu::u16* d_priv = nullptr;
    ASSERT_EQ(cudaMalloc(&d_st, sizeof(two_st)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pub, pub_h.size() * sizeof(mahcu::u16)), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_priv, 2U * mahcu::kPrivTokenFloatsV72 * sizeof(mahcu::u16)),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_st, two_st, sizeof(two_st), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_pub, pub_h.data(), pub_h.size() * sizeof(mahcu::u16), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    mahcu::cuda_detail::PacketV72Config pcfg{};
    pcfg.games = 2;
    pcfg.rules = ecfg.rules;
    pcfg.meta = meta_fa;
    pcfg.privq_factorization_a = true;
    mahcu::cuda_detail::PacketV72PrivViews pv{};
    pv.tok_v72_bf16 = d_pub;
    pv.out_priv72_bf16 = d_priv;
    mahcu::Tables dev_tbl{};
    batch.get_fast_device_handles(nullptr, &dev_tbl);
    mahcu::cuda_detail::launch_packet_v72_priv_state(d_st, dev_tbl, pcfg, pv, nullptr);
    std::vector<mahcu::u16> gpu_fa(2U * mahcu::kPrivTokenFloatsV72, 0U);
    ASSERT_EQ(
        cudaMemcpy(
            gpu_fa.data(),
            d_priv,
            gpu_fa.size() * sizeof(mahcu::u16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int i = 0; i < mahcu::kPrivTokenFloatsV72; ++i) {
        const auto u = static_cast<std::size_t>(i);
        EXPECT_EQ(gpu_fa[u], gpu_fa[u + mahcu::kPrivTokenFloatsV72])
            << "Factorization-A GPU leaked at idx=" << i;
        EXPECT_EQ(gpu_fa[u], cpu_fa0[u]) << "Factorization-A GPU/CPU mismatch at idx=" << i;
    }
    (void)cudaFree(d_st);
    (void)cudaFree(d_pub);
    (void)cudaFree(d_priv);
}

TEST(V72Rl, AllActionsLiveVpiKubaBaselineAndAdaptiveCstarMath) {
    using namespace hydra3::v72;
    constexpr int K = 3;
    // Sharp policy pi_old = {0.85, 0.10, 0.05}, shifted off-policy logits for live_vpi check
    const double p_old[K] = {0.85, 0.10, 0.05};
    const float h_old_lp[K] = {
        static_cast<float>(std::log(p_old[0])),
        static_cast<float>(std::log(p_old[1])),
        static_cast<float>(std::log(p_old[2])),
    };
    const float h_logits_off[K] = {1.2F, 0.4F, -0.8F};
    const float h_q[K] = {0.9F, -0.3F, -1.5F};
    const double v_exp_old = p_old[0] * h_q[0] + p_old[1] * h_q[1] + p_old[2] * h_q[2];

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cat = nullptr;
    float *d_l = nullptr, *d_olp = nullptr, *d_q = nullptr, *d_adv = nullptr, *d_dl = nullptr;
    float* d_cs = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cat, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cs, 8U * sizeof(float)), cudaSuccess);
    const U32 z0 = 0U;
    const std::uint8_t lc3 = 3U;
    const std::uint8_t cat2 = 2U;
    ASSERT_EQ(cudaMemcpy(d_off, &z0, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &lc3, 1, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cat, &cat2, 1, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, h_old_lp, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, h_q, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

    // 1. Exact zero-bias check of DR CV term with live_vpi=true AND kuba_baseline=true off-policy!
    //    Set adv_td = 0 and verify E_{a ~ pi_old}[g_DR(a) - g_DAPO_only(a)] == 0!
    ASSERT_EQ(
        cudaMemcpy(d_l, h_logits_off, K * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    const float zf = 0.0F;
    ASSERT_EQ(cudaMemcpy(d_adv, &zf, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    for (int mode = 0; mode < 3; ++mode) {
        double exp_diff[K] = {0.0, 0.0, 0.0};
        for (int ch = 0; ch < K; ++ch) {
            const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
            ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
            AllActionsQPrivConfig cfg_dr{};
            cfg_dr.batch = 1;
            cfg_dr.alpha_q = 1.0F;
            cfg_dr.dr_control_variate = true;
            cfg_dr.live_vpi = (mode == 0 || mode == 2);
            cfg_dr.kuba_baseline = (mode == 1 || mode == 2);
            launch_v72_all_actions_qpriv_loss(
                cfg_dr,
                {d_off,
                 d_lc,
                 d_ch,
                 d_l,
                 d_olp,
                 d_q,
                 d_adv,
                 d_dl,
                 nullptr,
                 nullptr,
                 nullptr,
                 d_cat,
                 nullptr},
                nullptr
            );
            float g_dr[K]{};
            ASSERT_EQ(
                cudaMemcpy(g_dr, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );

            AllActionsQPrivConfig cfg_base = cfg_dr;
            cfg_base.alpha_q = 0.0F;
            launch_v72_all_actions_qpriv_loss(
                cfg_base,
                {d_off,
                 d_lc,
                 d_ch,
                 d_l,
                 d_olp,
                 d_q,
                 d_adv,
                 d_dl,
                 nullptr,
                 nullptr,
                 nullptr,
                 d_cat,
                 nullptr},
                nullptr
            );
            float g_base[K]{};
            ASSERT_EQ(
                cudaMemcpy(g_base, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (int a = 0; a < K; ++a) {
                exp_diff[a] += p_old[ch] * static_cast<double>(g_dr[a] - g_base[a]);
            }
        }
        for (int a = 0; a < K; ++a) {
            EXPECT_NEAR(exp_diff[a], 0.0, 1.0e-5) << "mode=" << mode << " a=" << a;
        }
    }

    // 2. Kuba baseline strict variance reduction check on-policy (alpha_q=0, adv_td = Q(ch) - v_exp)
    ASSERT_EQ(cudaMemcpy(d_l, h_old_lp, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    double var_std = 0.0;
    double var_kuba = 0.0;
    double mean_std[K] = {}, mean_kuba[K] = {};
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = static_cast<float>(h_q[ch] - v_exp_old);
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        AllActionsQPrivConfig c0{};
        c0.batch = 1;
        c0.alpha_q = 0.0F;
        c0.dr_control_variate = false;
        c0.is_on_policy_ep0 = true;
        launch_v72_all_actions_qpriv_loss(
            c0,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             nullptr},
            nullptr
        );
        float g0[K]{};
        ASSERT_EQ(cudaMemcpy(g0, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        c0.kuba_baseline = true;
        launch_v72_all_actions_qpriv_loss(
            c0,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             nullptr},
            nullptr
        );
        float gk[K]{};
        ASSERT_EQ(cudaMemcpy(gk, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            mean_std[a] += p_old[ch] * g0[a];
            mean_kuba[a] += p_old[ch] * gk[a];
            var_std += p_old[ch] * static_cast<double>(g0[a]) * g0[a];
            var_kuba += p_old[ch] * static_cast<double>(gk[a]) * gk[a];
        }
    }
    for (int a = 0; a < K; ++a) {
        EXPECT_NEAR(mean_kuba[a], mean_std[a], 1.0e-5) << "Kuba bias on a=" << a;
    }
    EXPECT_LT(var_kuba, var_std * 0.90);

    // 3. Adaptive c* exact Cov/Var recovery: adv_td = 0.5 * (Q(ch) - v_exp_old) => c* == 0.50!
    double num_tot = 0.0;
    double den_tot = 0.0;
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = 0.5F * static_cast<float>(h_q[ch] - v_exp_old);
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_cs, 0, 8U * sizeof(float)), cudaSuccess);
        AllActionsQPrivConfig cc{};
        cc.batch = 1;
        cc.alpha_q = 1.0F;
        cc.dr_control_variate = true;
        cc.adaptive_cstar = true;
        cc.cstar_cat[2] = 0.75F;
        launch_v72_all_actions_qpriv_loss(
            cc,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             d_cs},
            nullptr
        );
        float h_cs[8]{};
        ASSERT_EQ(cudaMemcpy(h_cs, d_cs, 8U * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        num_tot += p_old[ch] * static_cast<double>(h_cs[2]);
        den_tot += p_old[ch] * static_cast<double>(h_cs[6]);
    }
    ASSERT_GT(den_tot, 1.0e-6);
    EXPECT_NEAR(num_tot / den_tot, 0.5, 1.0e-4);

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_cat);
    (void)cudaFree(d_l);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_q);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_cs);
}

TEST(V72Rl, QBoost4SeatAllPlyAndCompatCkptAndFixQmseJacobian) {
    using namespace hydra3::v72;
    // Part A: 2-ply 4-seat Q-Boosting zero-variance cancellation across opponent move branches.
    // T=2, B=2 (lane 0: opp takes branch +1, lane 1: opp takes branch -1).
    constexpr int T = 2;
    constexpr int B = 2;
    const std::uint8_t h_act[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_val[T * B] = {1U, 1U, 1U, 1U};
    const std::uint8_t h_term[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_kdone[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_trk[T * B * 4] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0};
    // Terminal reward for seat 0 at t=1 is +1.0 in lane 0, -1.0 in lane 1 (zero mean opp noise!)
    const float h_rew4[T * B * 4] = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
        -1.0F,
        0.0F,
        0.0F,
        0.0F,
    };
    const float h_vexp[T * B] = {0.0F, 0.0F, 0.0F, 0.0F};
    const float h_qch[T * B] = {0.0F, 0.0F, 0.0F, 0.0F};
    // At t=1, act=1 => rel=3 is abs seat (1+3)&3 = 0! Exact opp Q predicts +1.0 / -1.0 (mean 0).
    const float h_ve4[T * B * 4] = {
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.0F,
        0,
        0,
        0,
        0.0F,
    };
    const float h_qc4[T * B * 4] = {
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1.0F,
        0,
        0,
        0,
        -1.0F,
    };

    std::uint8_t *d_act = nullptr, *d_val = nullptr, *d_term = nullptr, *d_kd = nullptr,
                 *d_trk = nullptr;
    float *d_r4 = nullptr, *d_ve = nullptr, *d_qc = nullptr, *d_ve4 = nullptr, *d_qc4 = nullptr,
          *d_adv = nullptr, *d_ret = nullptr;
    ASSERT_EQ(cudaMalloc(&d_act, sizeof(h_act)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_val, sizeof(h_val)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_term, sizeof(h_term)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_kd, sizeof(h_kdone)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_trk, sizeof(h_trk)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_r4, sizeof(h_rew4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve, sizeof(h_vexp)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qc, sizeof(h_qch)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve4, sizeof(h_ve4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qc4, sizeof(h_qc4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_act, h_act, sizeof(h_act), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_val, h_val, sizeof(h_val), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_term, h_term, sizeof(h_term), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_kd, h_kdone, sizeof(h_kdone), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_trk, h_trk, sizeof(h_trk), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_r4, h_rew4, sizeof(h_rew4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ve, h_vexp, sizeof(h_vexp), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qc, h_qch, sizeof(h_qch), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ve4, h_ve4, sizeof(h_ve4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qc4, h_qc4, sizeof(h_qc4), cudaMemcpyHostToDevice), cudaSuccess);

    launch_v72_gae_4seat_semimdp(
        {T, B, 1.0F, 1.0F, 8.5F, V72UtilityMode::ArenaPlackettLuce, true, true, 1.0F},
        {d_act, d_val, d_r4,    nullptr, d_term,  d_kd, d_trk,   d_ve,    nullptr, nullptr,
         d_adv, d_ret, nullptr, nullptr, nullptr, d_qc, nullptr, nullptr, d_ve4,   d_qc4},
        nullptr
    );
    float h_adv_out[T * B]{};
    ASSERT_EQ(cudaMemcpy(h_adv_out, d_adv, sizeof(h_adv_out), cudaMemcpyDeviceToHost), cudaSuccess);
    // Both lanes cancel opponent coin-flip variance completely: adv[0, 0] == adv[0, 1] == 0.0!
    EXPECT_NEAR(h_adv_out[0], 0.0F, 1.0e-5F);
    EXPECT_NEAR(h_adv_out[1], 0.0F, 1.0e-5F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_term);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_trk);
    (void)cudaFree(d_r4);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_qc);
    (void)cudaFree(d_ve4);
    (void)cudaFree(d_qc4);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);

    // Part B: Backwards-compatible load of older [4, W] PrivQ ckpt into qboost_4seat=true model
    // + forward/backward check with fix_qmse_jacobian=true!
    V72ModelConfig qcfg = v72_make_priv_qcritic_for(v72_fast_12m_config());
    qcfg.enable_dist_q_rank4 = true;
    V72ModelParams leg_q;
    leg_q.allocate_and_init(qcfg, 72801ULL, false, false);
    const std::string ckpt_path =
        hydra3::v72::test_util::tmp_path("hydra3_vr_qboost4_compat.safetensors");
    leg_q.save_safetensors(ckpt_path, false);

    V72ModelParams qb4_q;
    qb4_q.allocate_and_init(qcfg, 72802ULL, false, true);
    ASSERT_NO_THROW(qb4_q.load_safetensors(ckpt_path, false));
    std::filesystem::remove(ckpt_path);
    ASSERT_NE(qb4_q.f32.w_q_rank4_opp, nullptr);
    ASSERT_NE(qb4_q.f32.b_q_rank4_opp, nullptr);
    std::vector<float> h_wopp(static_cast<std::size_t>(12 * qcfg.width), 1.0F);
    ASSERT_EQ(
        cudaMemcpy(
            h_wopp.data(),
            qb4_q.f32.w_q_rank4_opp,
            h_wopp.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (float v : h_wopp) {
        EXPECT_EQ(v, 0.0F);
    }

    // Verify fix_qmse_jacobian produces strictly larger gradient on saturated rank4 logits!
    V72ModelWorkspace ws_q;
    ws_q.allocate(qcfg, 2, 8, false, true);
    const float sat_b[4] = {12.0F, 0.0F, 0.0F, 0.0F};  // p0 ~ 0.99998 (saturated softmax!)
    ASSERT_EQ(
        cudaMemcpy(qb4_q.f32.b_q_rank4, sat_b, sizeof(sat_b), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    qb4_q.sync_bf16_from_f32(nullptr);
    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_offs = nullptr;
    std::uint8_t* d_lcs = nullptr;
    float *d_qt = nullptr, *d_qm = nullptr, *d_qopp_t = nullptr;
    ASSERT_EQ(
        cudaMalloc(
            &d_tok,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * sizeof(__nv_bfloat16)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_desc, 4U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_offs, 2U * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lcs, 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qt, 4U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qm, 4U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qopp_t, 4U * 12U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(
            d_tok,
            0,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * sizeof(__nv_bfloat16)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_desc, 0, 4U * 16U), cudaSuccess);
    const U32 offs2[2] = {0U, 2U};
    const std::uint8_t lc2[2] = {2U, 2U};
    const float qt4[4] = {-1.0F, -1.0F, -1.0F, -1.0F};
    const float qm4[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    std::vector<float> qopp_t(4U * 12U, 0.25F);
    ASSERT_EQ(cudaMemcpy(d_offs, offs2, sizeof(offs2), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lcs, lc2, sizeof(lc2), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qt, qt4, sizeof(qt4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qm, qm4, sizeof(qm4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_qopp_t, qopp_t.data(), qopp_t.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    V72ForwardInput fin{};
    fin.batch = 2;
    fin.total_cands = 4;
    fin.tokens_bf16 = d_tok;
    fin.desc_i8 = d_desc;
    fin.offsets = d_offs;
    fin.legal_count = d_lcs;
    fin.skip_value_head = true;
    fin.skip_belief_heads = true;
    V72ForwardOutput fout{};
    v72_model_forward(qb4_q, ws_q, fin, fout, true, nullptr);
    ASSERT_NE(fout.q_rank4_opp_logits, nullptr);
    ASSERT_NE(fout.action_q4_rel, nullptr);

    auto measure_b_grad_l2 = [&](bool fix_jac) -> float {
        qb4_q.zero_grad(nullptr);
        V72LossTargets lt{};
        lt.q_targets = d_qt;
        lt.q_mask = d_qm;
        lt.q_weight = 1.0F;
        lt.q_rank4_opp_soft_targets = d_qopp_t;
        lt.q_rank4_opp_mask = d_qm;
        lt.q_rank4_weight = 0.25F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.fix_qmse_jacobian = fix_jac;
        v72_model_backward_and_loss(qb4_q, ws_q, fin, lt, nullptr, nullptr);
        float gb[4]{};
        EXPECT_EQ(
            cudaMemcpy(gb, qb4_q.grad.b_q_rank4, sizeof(gb), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        return std::sqrt(gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2] + gb[3] * gb[3]);
    };
    const float gn_vanish = measure_b_grad_l2(false);
    const float gn_fixed = measure_b_grad_l2(true);
    EXPECT_LT(gn_vanish, 1.0e-3F);
    EXPECT_GT(gn_fixed, 0.1F);

    (void)cudaFree(d_tok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_lcs);
    (void)cudaFree(d_qt);
    (void)cudaFree(d_qm);
    (void)cudaFree(d_qopp_t);
}

TEST(V72Rl, UnifiedTruncationHeadAndGradSnrBenchSmoke) {
    using namespace hydra3::v72;
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 8;
    cfg.horizon = 4;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.alpha_q_end = 1.0F;
    cfg.privq_factorization_a = true;
    cfg.live_vpi = true;
    cfg.unify_trunc_head = true;
    cfg.qboost_4seat = true;
    cfg.adaptive_dr_cstar = true;
    cfg.kuba_baseline = true;
    cfg.fix_qmse_jacobian = true;
    cfg.bench_grad_snr = 2;
    cfg.seed = 72988ULL;

    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_EQ(s.total_decisions, 2ULL * 8ULL * 4ULL);
    EXPECT_TRUE(std::isfinite(s.bench_snr_rho));
    EXPECT_TRUE(std::isfinite(s.bench_snr_b));
    EXPECT_TRUE(std::isfinite(s.bench_snr_per_sec));
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}

TEST(V72Rl, AivatInRlZeroMeanAndActorOnlyTargets) {
    using namespace hydra3::v72;
    using Sz = std::size_t;

    // Part A: Actor-only GAE isolation (PrivQ targets bit-identical) + lagged ridge recovery.
    constexpr int T = 16;
    constexpr int B = 64;
    constexpr Sz tb = static_cast<Sz>(T) * static_cast<Sz>(B);
    std::mt19937 rng(72038U);
    std::normal_distribution<float> nd(0.0F, 1.0F);

    std::vector<std::uint8_t> h_act(tb, 0U);
    std::vector<std::uint8_t> h_valid(tb, 1U);
    std::vector<std::uint8_t> h_term(tb, 0U);
    std::vector<std::uint8_t> h_kyoku(tb, 0U);
    std::vector<std::uint8_t> h_trk4(tb * 4U, 0U);
    std::vector<float> h_rew4(tb * 4U, 0.0F);
    std::vector<float> h_ds4(tb * 4U, 0.0F);
    std::vector<float> h_vexp(tb, 0.0F);
    std::vector<float> h_qch(tb, 0.0F);
    std::vector<float> h_boot_rk4(static_cast<Sz>(B) * 16U, 0.25F);
    std::vector<float> h_dch(tb * 4U * static_cast<Sz>(kV72AivatChannels), 0.0F);
    std::vector<float> h_cv4(tb * 4U, 0.0F);

    constexpr float w_true = 0.5F;
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const Sz idx = static_cast<Sz>(t) * static_cast<Sz>(B) + static_cast<Sz>(g);
            h_act[idx] = static_cast<std::uint8_t>((t + g) & 3);
            h_term[idx] = (t == 7 && (g & 1) == 0) ? 1U : 0U;
            h_kyoku[idx] = (t == 7 || t == 15) ? 1U : 0U;
            h_vexp[idx] = 0.1F * nd(rng);
            h_qch[idx] = h_vexp[idx] + 0.05F * nd(rng);
            for (int p = 0; p < 4; ++p) {
                h_trk4[idx * 4U + static_cast<Sz>(p)] = static_cast<std::uint8_t>((p + g) & 3);
                h_ds4[idx * 4U + static_cast<Sz>(p)] = 100.0F * nd(rng);
                const float x7 = nd(rng);
                const float x18 = nd(rng);
                const float x19 = nd(rng);
                const Sz base =
                    (idx * 4U + static_cast<Sz>(p)) * static_cast<Sz>(kV72AivatChannels);
                h_dch[base + 7U] = x7;
                h_dch[base + 18U] = x18;
                h_dch[base + 19U] = x19;
                // Reward contains luck = -w_true * (x7 + x18 + x19) + tiny independent noise
                // so adding cv = +w_true * (x7 + x18 + x19) cancels chance variance cleanly!
                h_rew4[idx * 4U + static_cast<Sz>(p)] =
                    -w_true * (x7 + x18 + x19) + 0.05F * nd(rng);
                h_cv4[idx * 4U + static_cast<Sz>(p)] = w_true * (x7 + x18 + x19);
            }
        }
    }

    auto dev_alloc_copy = [](const auto& hv) {
        using Elem = typename std::decay_t<decltype(hv)>::value_type;
        Elem* p = nullptr;
        EXPECT_EQ(cudaMalloc(&p, hv.size() * sizeof(Elem)), cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(p, hv.data(), hv.size() * sizeof(Elem), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        return p;
    };
    auto* d_act = dev_alloc_copy(h_act);
    auto* d_valid = dev_alloc_copy(h_valid);
    auto* d_term = dev_alloc_copy(h_term);
    auto* d_kyoku = dev_alloc_copy(h_kyoku);
    auto* d_trk4 = dev_alloc_copy(h_trk4);
    auto* d_rew4 = dev_alloc_copy(h_rew4);
    auto* d_ds4 = dev_alloc_copy(h_ds4);
    auto* d_vexp = dev_alloc_copy(h_vexp);
    auto* d_qch = dev_alloc_copy(h_qch);
    auto* d_boot_rk4 = dev_alloc_copy(h_boot_rk4);
    auto* d_dch = dev_alloc_copy(h_dch);
    auto* d_cv4 = dev_alloc_copy(h_cv4);

    float *d_adv_base = nullptr, *d_ret_base = nullptr, *d_rk4_base = nullptr;
    float *d_hlg_base = nullptr, *d_hlgm_base = nullptr;
    float *d_adv_cv = nullptr, *d_ret_cv = nullptr, *d_rk4_cv = nullptr;
    float *d_hlg_cv = nullptr, *d_hlgm_cv = nullptr;
    float* d_w_cur = nullptr;
    double* d_gram = nullptr;
    ASSERT_EQ(cudaMalloc(&d_adv_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_base, tb * 16U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm_base, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_cv, tb * 16U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm_cv, tb * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_w_cur, static_cast<Sz>(kV72AivatChannels) * sizeof(float)),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_gram, static_cast<Sz>(kV72AivatGramDoubles) * sizeof(double)),
        cudaSuccess
    );
    float h_w_cur[kV72AivatChannels]{};
    h_w_cur[7] = w_true;
    h_w_cur[18] = w_true;
    h_w_cur[19] = w_true;
    ASSERT_EQ(cudaMemcpy(d_w_cur, h_w_cur, sizeof(h_w_cur), cudaMemcpyHostToDevice), cudaSuccess);

    const RlSeatGaeV72Config gcfg{T, B, 1.0F, 0.95F, 8.5F, V72UtilityMode::TenhouUma, true, false};
    launch_v72_gae_4seat_semimdp(
        gcfg,
        {d_act,      d_valid, d_rew4,     d_ds4,      d_term,     d_kyoku,    d_trk4,      d_vexp,
         d_boot_rk4, nullptr, d_adv_base, d_ret_base, d_rk4_base, d_hlg_base, d_hlgm_base, d_qch,
         nullptr,    nullptr, nullptr,    nullptr,    nullptr,    nullptr},
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        gcfg,
        {d_act,      d_valid, d_rew4,   d_ds4,    d_term,   d_kyoku,  d_trk4,    d_vexp,
         d_boot_rk4, nullptr, d_adv_cv, d_ret_cv, d_rk4_cv, d_hlg_cv, d_hlgm_cv, d_qch,
         nullptr,    nullptr, nullptr,  nullptr,  d_cv4,    nullptr},
        nullptr
    );
    ASSERT_EQ(
        cudaMemset(d_gram, 0, static_cast<Sz>(kV72AivatGramDoubles) * sizeof(double)),
        cudaSuccess
    );
    launch_v72_aivat_rl_accum_gram(
        {d_act, d_valid, d_term, nullptr, d_dch, d_adv_cv, d_w_cur, d_gram, T, B, 1.0F, 0.95F},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> adv_b(tb), ret_b(tb), rk4_b(tb * 16U), hlg_b(tb), hlgm_b(tb);
    std::vector<float> adv_c(tb), ret_c(tb), rk4_c(tb * 16U), hlg_c(tb), hlgm_c(tb);
    double h_gram[kV72AivatGramDoubles]{};
    ASSERT_EQ(
        cudaMemcpy(adv_b.data(), d_adv_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(ret_b.data(), d_ret_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk4_b.data(), d_rk4_base, tb * 16U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlg_b.data(), d_hlg_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlgm_b.data(), d_hlgm_base, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(adv_c.data(), d_adv_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(ret_c.data(), d_ret_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk4_c.data(), d_rk4_cv, tb * 16U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlg_c.data(), d_hlg_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hlgm_c.data(), d_hlgm_cv, tb * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_gram, d_gram, sizeof(h_gram), cudaMemcpyDeviceToHost), cudaSuccess);

    // Verify PrivQ targets are 100% BIT-IDENTICAL while actor advantage variance shrinks sharply!
    double var_b = 0.0;
    double var_c = 0.0;
    for (Sz i = 0; i < tb; ++i) {
        EXPECT_EQ(ret_c[i], ret_b[i]);
        EXPECT_EQ(hlg_c[i], hlg_b[i]);
        EXPECT_EQ(hlgm_c[i], hlgm_b[i]);
        var_b += static_cast<double>(adv_b[i]) * static_cast<double>(adv_b[i]);
        var_c += static_cast<double>(adv_c[i]) * static_cast<double>(adv_c[i]);
    }
    for (Sz i = 0; i < tb * 16U; ++i) {
        EXPECT_EQ(rk4_c[i], rk4_b[i]);
    }
    EXPECT_LT(var_c, 0.25 * var_b);

    float w_fit[kV72AivatChannels]{};
    const float w_l2 = v72_solve_aivat_ridge_20(h_gram, w_fit, 1.0F);
    EXPECT_GT(w_l2, 0.5F);
    EXPECT_NEAR(w_fit[7], w_true, 0.06F);
    EXPECT_NEAR(w_fit[18], w_true, 0.06F);
    EXPECT_NEAR(w_fit[19], w_true, 0.06F);
    EXPECT_FLOAT_EQ(w_fit[0], 0.0F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_valid);
    (void)cudaFree(d_term);
    (void)cudaFree(d_kyoku);
    (void)cudaFree(d_trk4);
    (void)cudaFree(d_rew4);
    (void)cudaFree(d_ds4);
    (void)cudaFree(d_vexp);
    (void)cudaFree(d_qch);
    (void)cudaFree(d_boot_rk4);
    (void)cudaFree(d_dch);
    (void)cudaFree(d_cv4);
    (void)cudaFree(d_adv_base);
    (void)cudaFree(d_ret_base);
    (void)cudaFree(d_rk4_base);
    (void)cudaFree(d_hlg_base);
    (void)cudaFree(d_hlgm_base);
    (void)cudaFree(d_adv_cv);
    (void)cudaFree(d_ret_cv);
    (void)cudaFree(d_rk4_cv);
    (void)cudaFree(d_hlg_cv);
    (void)cudaFree(d_hlgm_cv);
    (void)cudaFree(d_w_cur);
    (void)cudaFree(d_gram);

    // Part B: Live 4-seat MahCu Tier-0++ AIVAT reset-sync & zero-mean check across simulated turns.
    {
        mahcu::TableSet tbl{};
        std::string err;
        ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        constexpr int MB = 256;
        constexpr int kSteps = 96;
        mahcu::CudaBatch batch(tbl.view, ecfg, MB, 720381ULL, false);
        batch.reset_with_epoch_async(720381ULL, nullptr);

        mahcu::AivatLaneState* d_av = nullptr;
        float* d_step_ch = nullptr;
        std::int32_t* d_actions = nullptr;
        ASSERT_EQ(
            cudaMalloc(&d_av, static_cast<Sz>(4 * MB) * sizeof(mahcu::AivatLaneState)),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(&d_step_ch, static_cast<Sz>(4 * MB * kV72AivatChannels) * sizeof(float)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_actions, static_cast<Sz>(MB) * sizeof(std::int32_t)), cudaSuccess);

        // Sync immediately after reset: post-step observe BEFORE any action MUST emit exact 0.0!
        mahcu::aivat_rl_sync_reset_lanes_async(batch, d_av, nullptr, nullptr);
        for (int s = 0; s < 4; ++s) {
            batch.aivat_observe_post_step_async(d_av + static_cast<Sz>(s * MB), nullptr);
        }
        mahcu::aivat_rl_extract_step_delta_async(
            {d_av, nullptr, d_step_ch, nullptr, nullptr, MB},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> h_step_ch(static_cast<Sz>(4 * MB * kV72AivatChannels), 0.0F);
        ASSERT_EQ(
            cudaMemcpy(
                h_step_ch.data(),
                d_step_ch,
                h_step_ch.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (float v : h_step_ch) {
            EXPECT_FLOAT_EQ(v, 0.0F);
        }

        // Roll 96 ticks across 256 independent games with a deterministic varied legal policy
        // (exercising draws, discards, melds, kans, riichi, and real inter-kyoku deals). Evaluate
        // exact independent-game cluster standard errors (both all-4-seats combined and seat-0
        // individually), because opponent-draw channels replicate each draw across all 3
        // non-acting seats (+1.0 within-tick seat correlation, which naive IID SE underestimates
        // by sqrt(3) and collapses to sqrt(k_draws) when a rare shanten tier fires in only 1 game).
        std::vector<mahcu::u8> h_masks(static_cast<Sz>(MB * mahcu::kMaxActions), 0U);
        std::vector<std::int32_t> h_acts(static_cast<Sz>(MB), 0);
        std::vector<mahcu::u8> h_term_b(static_cast<Sz>(MB), 0U);
        std::uint8_t* d_term_b = nullptr;
        ASSERT_EQ(cudaMalloc(&d_term_b, static_cast<Sz>(MB)), cudaSuccess);
        std::vector<std::vector<double>> game_sum_all(
            static_cast<Sz>(kV72AivatChannels),
            std::vector<double>(static_cast<Sz>(MB), 0.0)
        );
        std::vector<std::vector<double>> game_sum_s0(
            static_cast<Sz>(kV72AivatChannels),
            std::vector<double>(static_cast<Sz>(MB), 0.0)
        );
        std::vector<double> ch_abs_sum(static_cast<Sz>(kV72AivatChannels), 0.0);
        std::mt19937_64 pol_rng(720381ULL ^ 0x5A5A5A5AULL);
        int deal_events = 0;
        for (int step = 0; step < kSteps; ++step) {
            batch.download_legal_masks(h_masks.data());
            for (int g = 0; g < MB; ++g) {
                const mahcu::u8* mk = h_masks.data() + static_cast<Sz>(g * mahcu::kMaxActions);
                int chosen = mahcu::kActionDummy;
                if (mk[mahcu::kActionTsumo] != 0U) {
                    chosen = mahcu::kActionTsumo;
                } else if (mk[mahcu::kActionRon] != 0U) {
                    chosen = mahcu::kActionRon;
                } else if (mk[mahcu::kActionRiichi] != 0U) {
                    chosen = mahcu::kActionRiichi;
                } else {
                    int legal[mahcu::kMaxActions];
                    int n_leg = 0;
                    for (int a = 0; a < mahcu::kMaxActions; ++a) {
                        if (mk[a] != 0U && a != mahcu::kActionKyuushu) {
                            legal[n_leg++] = a;
                        }
                    }
                    if (n_leg == 0) {
                        for (int a = 0; a < mahcu::kMaxActions; ++a) {
                            if (mk[a] != 0U) {
                                legal[n_leg++] = a;
                            }
                        }
                    }
                    chosen = (n_leg > 0)
                        ? legal[static_cast<int>(pol_rng() % static_cast<std::uint64_t>(n_leg))]
                        : mahcu::kActionDummy;
                }
                h_acts[static_cast<Sz>(g)] = chosen;
            }
            ASSERT_EQ(
                cudaMemcpy(
                    d_actions,
                    h_acts.data(),
                    h_acts.size() * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            for (int s = 0; s < 4; ++s) {
                auto* av_s = d_av + static_cast<Sz>(s * MB);
                batch.aivat_pre_action_ura_async(d_actions, av_s, nullptr);
            }
            batch.step_cohort_async(d_actions, nullptr, false);
            for (int s = 0; s < 4; ++s) {
                batch.aivat_observe_post_step_async(d_av + static_cast<Sz>(s * MB), nullptr);
            }
            mahcu::aivat_rl_extract_step_delta_async(
                {d_av, nullptr, d_step_ch, nullptr, nullptr, MB},
                nullptr
            );
            batch.download_terminated(h_term_b.data());
            ASSERT_EQ(
                cudaMemcpy(d_term_b, h_term_b.data(), static_cast<Sz>(MB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            batch.reset_done_lanes_async(
                static_cast<std::uint64_t>(720381ULL) + static_cast<std::uint64_t>(step + 1),
                nullptr
            );
            mahcu::aivat_rl_sync_reset_lanes_async(batch, d_av, d_term_b, nullptr);
            ASSERT_EQ(
                cudaMemcpy(
                    h_step_ch.data(),
                    d_step_ch,
                    h_step_ch.size() * sizeof(float),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int g = 0; g < MB; ++g) {
                bool any_deal = false;
                for (int s = 0; s < 4; ++s) {
                    const Sz base = static_cast<Sz>((g * 4 + s) * kV72AivatChannels);
                    if (h_step_ch[base + 18U] != 0.0F || h_step_ch[base + 19U] != 0.0F) {
                        any_deal = true;
                    }
                    for (int c = 0; c < kV72AivatChannels; ++c) {
                        const double v = static_cast<double>(h_step_ch[base + static_cast<Sz>(c)]);
                        ASSERT_TRUE(std::isfinite(v));
                        game_sum_all[static_cast<Sz>(c)][static_cast<Sz>(g)] += v;
                        if (s == 0) {
                            game_sum_s0[static_cast<Sz>(c)][static_cast<Sz>(g)] += v;
                        }
                        ch_abs_sum[static_cast<Sz>(c)] += std::fabs(v);
                    }
                }
                if (any_deal) {
                    ++deal_events;
                }
            }
        }
        EXPECT_GT(deal_events, 0);
        int active_channels = 0;
        double active_var_sum = 0.0;
        const double n_games_d = static_cast<double>(MB);
        auto check_cluster_zero_mean =
            [&](const std::vector<double>& g_vals, int c, const char* tag) {
                double sum = 0.0;
                for (double x : g_vals) {
                    sum += x;
                }
                const double mu = sum / n_games_d;
                double ss = 0.0;
                for (double x : g_vals) {
                    const double d = x - mu;
                    ss += d * d;
                }
                const double var = ss / static_cast<double>(MB - 1);
                if (var > 1.0e-12) {
                    const double se = std::sqrt(var / n_games_d);
                    EXPECT_LT(std::fabs(mu), 4.5 * se + 1.0e-5)
                        << "channel " << c << " (" << tag << ")";
                }
                return var;
            };
        for (int c = 0; c < kV72AivatChannels; ++c) {
            if (ch_abs_sum[static_cast<Sz>(c)] > 0.0) {
                ++active_channels;
            }
            active_var_sum += check_cluster_zero_mean(game_sum_all[static_cast<Sz>(c)], c, "all4");
            (void)check_cluster_zero_mean(game_sum_s0[static_cast<Sz>(c)], c, "seat0");
        }
        EXPECT_GE(active_channels, 8);
        EXPECT_GT(active_var_sum, 1.0e-3);

        (void)cudaFree(d_av);
        (void)cudaFree(d_step_ch);
        (void)cudaFree(d_actions);
        (void)cudaFree(d_term_b);
    }

    // Part C: End-to-end ppo-v72 smoke with aivat_in_rl=true.
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = test_util::tmp_path("v72_vr2_aivat_smoke");
    cfg.gens = 2;
    cfg.games = 8;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.aivat_in_rl = true;
    cfg.seed = 72991ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_TRUE(std::isfinite(s.last_aivat_w_l2));
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}

TEST(V72Rl, ImagDealInterKyokuCvExactDistributionAndZeroBias) {
    using namespace hydra3::v72;
    using Sz = std::size_t;

    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    // Part A: Capture real non-terminal kyoku boundaries & verify bit-exact metadata preservation
    // and exact opening-deal invariants after imag_deal_reshuffle_async!
    {
        constexpr int SB = 128;
        constexpr int kCap = 512;
        mahcu::CudaBatch src_batch(tbl.view, ecfg, SB, 720401ULL, false);
        mahcu::CudaBatch imag_batch(tbl.view, ecfg, kCap, 720402ULL, false);
        src_batch.reset_with_epoch_async(720401ULL, nullptr);
        imag_batch.reset_with_epoch_async(720402ULL, nullptr);

        std::int32_t* d_acts = nullptr;
        std::uint8_t *d_valid = nullptr, *d_kd = nullptr, *d_td = nullptr, *d_dealer = nullptr;
        int *d_kd_t = nullptr, *d_kd_g = nullptr;
        U32* d_kd_cnt = nullptr;
        mahcu::LaneRolloutMeta *d_mpre = nullptr, *d_mpost = nullptr;
        ASSERT_EQ(cudaMalloc(&d_acts, static_cast<Sz>(SB) * sizeof(std::int32_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_valid, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_td, static_cast<Sz>(SB)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_dealer, static_cast<Sz>(kCap)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_t, static_cast<Sz>(kCap) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_g, static_cast<Sz>(kCap) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_kd_cnt, sizeof(U32)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_mpre, static_cast<Sz>(SB) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(&d_mpost, static_cast<Sz>(SB) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_kd_cnt, 0, sizeof(U32)), cudaSuccess);

        std::vector<mahcu::u8> h_masks(static_cast<Sz>(SB * mahcu::kMaxActions), 0U);
        std::vector<std::int32_t> h_acts(static_cast<Sz>(SB), 0);
        std::vector<mahcu::LaneRolloutMeta> h_pre(static_cast<Sz>(SB));
        std::vector<mahcu::LaneRolloutMeta> h_post(static_cast<Sz>(SB));
        std::vector<std::uint8_t> h_v(static_cast<Sz>(SB), 0U);
        std::vector<std::uint8_t> h_k(static_cast<Sz>(SB), 0U);
        std::vector<std::uint8_t> h_t(static_cast<Sz>(SB), 0U);
        U32 h_cnt = 0U;

        for (int step = 0; step < 160 && h_cnt < 96U; ++step) {
            src_batch.extract_lane_rollout_meta_async(d_mpre, SB, nullptr);
            src_batch.download_legal_masks(h_masks.data());
            for (int g = 0; g < SB; ++g) {
                const mahcu::u8* mk = h_masks.data() + static_cast<Sz>(g * mahcu::kMaxActions);
                int chosen = mahcu::kActionDummy;
                if (mk[mahcu::kActionTsumo] != 0U) {
                    chosen = mahcu::kActionTsumo;
                } else if (mk[mahcu::kActionRon] != 0U) {
                    chosen = mahcu::kActionRon;
                } else if (mk[mahcu::kActionTsumogiri] != 0U) {
                    chosen = mahcu::kActionTsumogiri;
                } else if (mk[mahcu::kActionPass] != 0U) {
                    chosen = mahcu::kActionPass;
                } else {
                    for (int a = 0; a < mahcu::kMaxActions; ++a) {
                        if (mk[a] != 0U) {
                            chosen = a;
                            break;
                        }
                    }
                }
                h_acts[static_cast<Sz>(g)] = chosen;
            }
            ASSERT_EQ(
                cudaMemcpy(
                    d_acts,
                    h_acts.data(),
                    h_acts.size() * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            src_batch.step_cohort_async(d_acts, nullptr, false);
            src_batch.extract_lane_rollout_meta_async(d_mpost, SB, nullptr);
            ASSERT_EQ(
                cudaMemcpy(
                    h_pre.data(),
                    d_mpre,
                    h_pre.size() * sizeof(mahcu::LaneRolloutMeta),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(
                    h_post.data(),
                    d_mpost,
                    h_post.size() * sizeof(mahcu::LaneRolloutMeta),
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int g = 0; g < SB; ++g) {
                const auto& mp = h_pre[static_cast<Sz>(g)];
                const auto& mn = h_post[static_cast<Sz>(g)];
                const bool valid = (mp.done == 0U);
                const bool term = valid && (mn.done != 0U);
                const bool kyoku = valid &&
                    (term || mn.round != mp.round || mn.honba != mp.honba ||
                     mn.live_wall > mp.live_wall);
                h_v[static_cast<Sz>(g)] = valid ? 1U : 0U;
                h_k[static_cast<Sz>(g)] = kyoku ? 1U : 0U;
                h_t[static_cast<Sz>(g)] = term ? 1U : 0U;
            }
            ASSERT_EQ(
                cudaMemcpy(d_valid, h_v.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(d_kd, h_k.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(d_td, h_t.data(), static_cast<Sz>(SB), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            mahcu::imag_deal_capture_step_async(
                src_batch,
                imag_batch,
                {d_valid, d_kd, d_td, d_kd_t, d_kd_g, d_dealer, d_kd_cnt, step, kCap},
                nullptr
            );
            src_batch.reset_done_lanes_async(
                static_cast<std::uint64_t>(720401ULL) + static_cast<std::uint64_t>(step + 1),
                nullptr
            );
            ASSERT_EQ(
                cudaMemcpy(&h_cnt, d_kd_cnt, sizeof(U32), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        const int n_kd = std::min<int>(static_cast<int>(h_cnt), kCap);
        ASSERT_GE(n_kd, 32);

        std::vector<mahcu::State> st_real(static_cast<Sz>(n_kd));
        std::vector<mahcu::State> st_imag(static_cast<Sz>(n_kd));
        mahcu::imag_deal_download_states(imag_batch, ecfg, st_real.data(), n_kd, nullptr);
        mahcu::imag_deal_reshuffle_async(
            imag_batch,
            {n_kd,
             987654321ULL,
             1ULL,
             1U,
             ecfg.rules.enable_ura_dora,
             ecfg.rules.enable_special_abortive_draw},
            nullptr
        );
        mahcu::imag_deal_download_states(imag_batch, ecfg, st_imag.data(), n_kd, nullptr);

        int decks_changed = 0;
        for (int k = 0; k < n_kd; ++k) {
            const mahcu::State& sr = st_real[static_cast<Sz>(k)];
            const mahcu::State& si = st_imag[static_cast<Sz>(k)];
            // Bit-identical pre-deal match metadata preservation!
            EXPECT_EQ(si.current_player, sr.current_player);
            EXPECT_EQ(si.round.dealer, sr.round.dealer);
            EXPECT_EQ(si.round.round, sr.round.round);
            EXPECT_EQ(si.round.round_limit, sr.round.round_limit);
            EXPECT_EQ(si.round.honba, sr.round.honba);
            EXPECT_EQ(si.round.kyotaku, sr.round.kyotaku);
            EXPECT_EQ(si.round.dummy_count, sr.round.dummy_count);
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                EXPECT_EQ(si.round.score[p], sr.round.score[p]);
                EXPECT_EQ(si.round.order_points[p], sr.round.order_points[p]);
                EXPECT_EQ(si.round.init_wind[p], sr.round.init_wind[p]);
                EXPECT_EQ(si.round.seat_wind[p], sr.round.seat_wind[p]);
            }
            // Exact MahCu opening-deal invariants!
            EXPECT_FALSE(si.terminated);
            EXPECT_EQ(si.round.round_step, 0);
            EXPECT_EQ(si.round.next_deck_ix, mahcu::kFirstDrawIndex - 1);
            EXPECT_EQ(si.round.last_deck_ix, mahcu::kDeadWallTiles);
            EXPECT_EQ(si.round.n_kan_doras, 0);
            EXPECT_EQ(si.round.target, -1);
            EXPECT_EQ(si.round.last_player, -1);
            EXPECT_EQ(si.round.dora_indicators[0], si.round.deck[mahcu::kFirstDoraIndicatorIndex]);
            EXPECT_EQ(
                si.round.ura_dora_indicators[0],
                si.round.deck[mahcu::kFirstDoraIndicatorIndex - 1]
            );
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                EXPECT_EQ(si.round.dora_indicators[d], -1);
                EXPECT_EQ(si.round.ura_dora_indicators[d], -1);
            }
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                EXPECT_EQ(si.players.discard_counts[p], 0);
                EXPECT_EQ(si.players.meld_counts[p], 0);
                int tiles = 0;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    tiles += static_cast<int>(si.players.hand[p][f]);
                }
                EXPECT_EQ(tiles, (p == si.round.dealer) ? 14 : 13);
            }
            int type_cnt[mahcu::kTileTypes]{};
            int red_cnt[3]{};
            bool deck_diff = false;
            for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
                const int face = static_cast<int>(si.round.deck[i]);
                ASSERT_GE(face, 0);
                ASSERT_LT(face, mahcu::kTileTypesWithRed);
                if (face >= mahcu::kTileTypes) {
                    ++red_cnt[face - mahcu::kTileTypes];
                }
                ++type_cnt[mahcu::to_tile_type(face)];
                if (si.round.deck[i] != sr.round.deck[i]) {
                    deck_diff = true;
                }
            }
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                EXPECT_EQ(type_cnt[f], 4);
            }
            EXPECT_EQ(red_cnt[0], 1);
            EXPECT_EQ(red_cnt[1], 1);
            EXPECT_EQ(red_cnt[2], 1);
            if (deck_diff) {
                ++decks_changed;
            }
        }
        EXPECT_EQ(decks_changed, n_kd);

        (void)cudaFree(d_acts);
        (void)cudaFree(d_valid);
        (void)cudaFree(d_kd);
        (void)cudaFree(d_td);
        (void)cudaFree(d_dealer);
        (void)cudaFree(d_kd_t);
        (void)cudaFree(d_kd_g);
        (void)cudaFree(d_kd_cnt);
        (void)cudaFree(d_mpre);
        (void)cudaFree(d_mpost);
    }

    // Part B: Exact Zero-Bias Proof on Random Untrained PrivQ ValueHead (|mean(deal_cv)| < 3.5 SE
    // across N=512 independent opening deals -> 2,048 seat-deals, even with random weights!).
    {
        constexpr int NZ = 512;
        constexpr int kImagM = 4;
        mahcu::CudaBatch z_batch(tbl.view, ecfg, NZ, 720501ULL, false);
        z_batch.reset_with_epoch_async(720501ULL, nullptr);

        V72ModelConfig qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams privq;
        privq.allocate_and_init(qcfg, 720509ULL, false);
        V72ModelWorkspace ws_q;
        ws_q.allocate(qcfg, NZ, 64, true, false);

        std::uint16_t *d_tok71 = nullptr, *d_tok_pub = nullptr, *d_tok_priv = nullptr;
        std::int8_t* d_desc = nullptr;
        float *d_vr = nullptr, *d_vs = nullptr, *d_cv4 = nullptr;
        int *d_zt = nullptr, *d_zg = nullptr;
        std::uint8_t* d_zd = nullptr;
        mahcu::LaneRolloutMeta* d_zm = nullptr;
        ASSERT_EQ(
            cudaMalloc(&d_tok71, static_cast<Sz>(NZ) * 39U * 64U * sizeof(std::uint16_t)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_desc, static_cast<Sz>(NZ) * 125U * 16U), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(
                &d_tok_pub,
                static_cast<Sz>(NZ) * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) *
                    sizeof(std::uint16_t)
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMalloc(
                &d_tok_priv,
                static_cast<Sz>(NZ) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) *
                    sizeof(std::uint16_t)
            ),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_vr, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vs, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_cv4, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zt, static_cast<Sz>(NZ) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zg, static_cast<Sz>(NZ) * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_zd, static_cast<Sz>(NZ)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_zm, static_cast<Sz>(NZ) * sizeof(mahcu::LaneRolloutMeta)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_vs, 0, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_cv4, 0, static_cast<Sz>(NZ) * 4U * sizeof(float)), cudaSuccess);

        std::vector<int> h_zt(static_cast<Sz>(NZ), 0);
        std::vector<int> h_zg(static_cast<Sz>(NZ), 0);
        for (int i = 0; i < NZ; ++i) {
            h_zg[static_cast<Sz>(i)] = i;
        }
        ASSERT_EQ(
            cudaMemcpy(
                d_zt,
                h_zt.data(),
                static_cast<Sz>(NZ) * sizeof(int),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_zg,
                h_zg.data(),
                static_cast<Sz>(NZ) * sizeof(int),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        z_batch.extract_lane_rollout_meta_async(d_zm, NZ, nullptr);
        launch_v72_extract_cur_player(d_zm, d_zd, NZ, nullptr);

        mahcu::PacketV72DenseViews zpv{};
        zpv.tok_v71_bf16 = d_tok71;
        zpv.desc_i8 = d_desc;
        zpv.tok_v72_pub_bf16 = d_tok_pub;
        zpv.tok_v72_priv_bf16 = d_tok_priv;
        const V72PayoffVec pvec = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);

        auto eval_z = [&](bool is_real) {
            z_batch.encode_packet_v72_dense_async(zpv, nullptr);
            V72ForwardInput fin{};
            fin.batch = NZ;
            fin.total_cands = 0;
            fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok_priv);
            fin.skip_value_head = false;
            fin.skip_belief_heads = true;
            fin.q_payoff = pvec;
            V72ForwardOutput fout{};
            v72_model_forward(privq, ws_q, fin, fout, false, nullptr);
            launch_v72_imag_deal_accum_val(
                {fout.rank4_logits,
                 d_zd,
                 d_zg,
                 nullptr,
                 d_vr,
                 d_vs,
                 0,
                 NZ,
                 8.5F,
                 V72UtilityMode::TenhouUma,
                 is_real},
                nullptr
            );
        };
        eval_z(true);
        for (int m = 1; m <= kImagM; ++m) {
            mahcu::imag_deal_reshuffle_async(
                z_batch,
                {NZ,
                 720599ULL,
                 7ULL,
                 static_cast<U32>(m),
                 ecfg.rules.enable_ura_dora,
                 ecfg.rules.enable_special_abortive_draw},
                nullptr
            );
            eval_z(false);
        }
        launch_v72_imag_deal_scatter_cv({d_zt, d_zg, d_vr, d_vs, d_cv4, NZ, NZ, kImagM}, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_zcv(static_cast<Sz>(NZ * 4), 0.0F);
        ASSERT_EQ(
            cudaMemcpy(h_zcv.data(), d_cv4, h_zcv.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double sum_cv = 0.0;
        double sq_cv = 0.0;
        for (float v : h_zcv) {
            ASSERT_TRUE(std::isfinite(v));
            sum_cv += static_cast<double>(v);
            sq_cv += static_cast<double>(v) * static_cast<double>(v);
        }
        const double n_tot = static_cast<double>(h_zcv.size());
        const double mean_cv = sum_cv / n_tot;
        const double var_cv = std::max(0.0, sq_cv / n_tot - mean_cv * mean_cv);
        const double se_cv = std::sqrt(var_cv / n_tot);
        EXPECT_GT(std::sqrt(var_cv), 1.0e-5);
        EXPECT_LT(std::fabs(mean_cv), 3.5 * se_cv + 1.0e-5);

        (void)cudaFree(d_tok71);
        (void)cudaFree(d_desc);
        (void)cudaFree(d_tok_pub);
        (void)cudaFree(d_tok_priv);
        (void)cudaFree(d_vr);
        (void)cudaFree(d_vs);
        (void)cudaFree(d_cv4);
        (void)cudaFree(d_zt);
        (void)cudaFree(d_zg);
        (void)cudaFree(d_zd);
        (void)cudaFree(d_zm);
    }

    // Part C: Combined VR-2 (aivat_in_rl + imag_deal_m=4) Grad-SNR bench smoke!
    // Use horizon=48 (2 warmup + 2 eval waves => 192 total ticks/game across 16 games) so
    // multiple real inter-kyoku transitions reliably occur on every GPU architecture and exercise
    // run_imag_deal_cv_pass end-to-end.
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 16;
    cfg.horizon = 48;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.alpha_q_end = 1.0F;
    cfg.aivat_in_rl = true;
    cfg.imag_deal_m = 4;
    cfg.bench_grad_snr = 2;
    cfg.seed = 72995ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_EQ(s.total_decisions, 2ULL * 16ULL * 48ULL);
    EXPECT_TRUE(std::isfinite(s.bench_snr_rho));
    EXPECT_TRUE(std::isfinite(s.bench_snr_b));
    EXPECT_TRUE(std::isfinite(s.last_aivat_w_l2));
    EXPECT_GT(s.last_imag_deal_n, 0);
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}

TEST(V72Rl, G1CCautiousAdamWPhiMaskWdExclusionAndNonfiniteSkip) {
    using namespace hydra3::v72;
    // 1. Verify 128-element warp phi = 1 / max(mean(mask), 0.25), pad exclusion, WD mask
    //    (both byte wd_mask and packed 4-bit live_mask4_opt/wd_mask4_opt), and d_nonfinite skip.
    constexpr int kN = 128;
    std::vector<float> h_w(kN, 2.0F);
    std::vector<float> h_m(kN, 0.0F);
    std::vector<float> h_v(kN, 0.0F);
    std::vector<float> h_g(kN, 0.0F);
    std::vector<std::uint8_t> h_wd(kN, kRlAdamWdApply);
    // 32 lanes active (m*g > 0), 32 lanes opposite sign (m*g < 0), 32 lanes exempt WD, 32 lanes pad.
    // Valid lanes = 96; active = 32 -> mean_mask = 32/96 = 1/3 -> phi = 3.0!
    for (std::size_t i = 0U; i < 32U; ++i) {
        h_m[i] = 1.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;
        h_wd[i] = kRlAdamWdApply;
    }
    for (std::size_t i = 32U; i < 64U; ++i) {
        h_m[i] = -10.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;  // m_after < 0 while g > 0 => masked out!
        h_wd[i] = kRlAdamWdApply;
    }
    for (std::size_t i = 64U; i < 96U; ++i) {
        h_m[i] = 0.0F;
        h_v[i] = 0.0F;
        h_g[i] = 0.0F;  // dead / exempt row -> zero WD!
        h_wd[i] = kRlAdamWdExempt;
    }
    for (std::size_t i = 96U; i < 128U; ++i) {
        h_m[i] = 1.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;
        h_wd[i] = kRlAdamPadMask;  // pad hole: untouched & excluded from phi denominator!
    }

    float *d_w = nullptr, *d_m = nullptr, *d_v = nullptr, *d_g = nullptr;
    std::uint8_t *d_wd = nullptr, *d_lm4 = nullptr, *d_wm4 = nullptr;
    std::uint32_t* d_nf = nullptr;
    ASSERT_EQ(cudaMalloc(&d_w, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_v, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_g, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wd, kN), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lm4, kN / 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wm4, kN / 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_nf, sizeof(std::uint32_t)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_v, h_v.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_g, h_g.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wd, h_wd.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);
    std::uint32_t nf = 0U;
    ASSERT_EQ(cudaMemcpy(d_nf, &nf, 4U, cudaMemcpyHostToDevice), cudaSuccess);

    RlAdamWAnchorConfig cfg{};
    cfg.numel = kN;
    cfg.lr = 0.01F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.95F;
    cfg.eps = 1.0e-8F;
    cfg.anchor_wd = 0.1F;
    cfg.max_grad_norm = 0.0F;
    cfg.bc1_inv = 1.0F;
    cfg.bc2_inv = 1.0F;
    cfg.cautious_mask = true;
    cfg.cautious_wd = true;

    RlAdamWAnchorViews vw{};
    vw.param_f32 = d_w;
    vw.m_f32 = d_m;
    vw.v_f32 = d_v;
    vw.grad_f32 = d_g;
    vw.d_nonfinite = d_nf;
    vw.wd_mask = d_wd;
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);

    std::vector<float> out_w(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_w.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Active lane 0: u = 1.0 / (1.0 + 1e-8) ~ 1.0, phi = 96/32 = 3.0, cautious_wd = 0.1 * 2.0 = 0.2
    // => w_new = 2.0 - 0.01 * (3.0 + 0.2) = 1.968!
    EXPECT_NEAR(out_w[0], 1.968F, 1.0e-4F);
    // Masked lane 32: u_eff = 0, cautious_wd (u_eff*w > 0 is false) => w unchanged!
    EXPECT_FLOAT_EQ(out_w[32], 2.0F);
    // Exempt/dead lane 64: zero grad + WD exempt => w unchanged!
    EXPECT_FLOAT_EQ(out_w[64], 2.0F);
    // Pad lane 96: untouched!
    EXPECT_FLOAT_EQ(out_w[96], 2.0F);

    // 2. Verify packed 4-bit live_mask4_opt / wd_mask4_opt matches byte wd_mask bit-for-bit!
    std::vector<std::uint8_t> h_lm4(kN / 4, 0U), h_wm4(kN / 4, 0U);
    for (std::size_t i = 0U; i < static_cast<std::size_t>(kN); ++i) {
        const auto bit = static_cast<std::uint8_t>(1U << (i & 3U));
        if ((h_wd[i] & kRlAdamPadMask) == 0U) {
            h_lm4[i >> 2U] |= bit;
            if ((h_wd[i] & kRlAdamWdApply) != 0U) {
                h_wm4[i >> 2U] |= bit;
            }
        }
    }
    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_v, h_v.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lm4, h_lm4.data(), kN / 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wm4, h_wm4.data(), kN / 4, cudaMemcpyHostToDevice), cudaSuccess);
    vw.wd_mask = nullptr;
    vw.live_mask4_opt = d_lm4;
    vw.wd_mask4_opt = d_wm4;
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);
    std::vector<float> out_w4(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_w4.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    for (int i = 0; i < kN; ++i) {
        EXPECT_FLOAT_EQ(out_w4[i], out_w[i]) << "i=" << i;
    }

    // 3. Verify d_nonfinite != 0 skips BOTH weights AND moments!
    nf = 1U;
    ASSERT_EQ(cudaMemcpy(d_nf, &nf, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);
    std::vector<float> out_nf_w(kN, 0.0F), out_nf_m(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_nf_w.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_nf_m.data(), d_m, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_FLOAT_EQ(out_nf_w[0], h_w[0]);
    EXPECT_FLOAT_EQ(out_nf_m[0], h_m[0]);

    // 4. Verify v72_build_adam_wd_mask exempts norms/biases/attnres.q/loop_emb on real V72ModelParams!
    V72ModelParams mdl;
    mdl.allocate_and_init(v72_actor_config_from_name("fast12m"), 72111ULL, false);
    const std::vector<std::uint8_t> mask = v72_build_adam_wd_mask(mdl);
    ASSERT_EQ(mask.size(), mdl.total_numel);
    bool saw_apply = false, saw_exempt = false;
    for (const auto& sl : mdl.slices) {
        if (sl.numel == 0U) {
            continue;
        }
        if (sl.name.find("gamma") != std::string::npos || sl.name.rfind("attnres.q.", 0U) == 0U ||
            sl.name == "critic.pma_seeds") {
            EXPECT_EQ(mask[sl.offset], kRlAdamWdExempt) << sl.name;
            saw_exempt = true;
        }
        if (sl.name.find("w_qgkv") != std::string::npos || sl.name == "scorer.w_out") {
            EXPECT_EQ(mask[sl.offset], kRlAdamWdApply) << sl.name;
            saw_apply = true;
        }
    }
    EXPECT_TRUE(saw_apply);
    EXPECT_TRUE(saw_exempt);

    (void)cudaFree(d_w);
    (void)cudaFree(d_m);
    (void)cudaFree(d_v);
    (void)cudaFree(d_g);
    (void)cudaFree(d_wd);
    (void)cudaFree(d_lm4);
    (void)cudaFree(d_wm4);
    (void)cudaFree(d_nf);
}

TEST(V72Rl, HeldOutTvIsolationAndForkRegretScaling) {
    using namespace hydra3::v72;
    // 1. Verify 1/8 held-out lanes ((g&7)==0) get zero Online TD & Replay targets
    constexpr int T = 2;
    constexpr int B = 16;
    std::vector<float> h_rk4(T * B * 16, 0.25F);
    std::vector<float> h_hlg(T * B, 1.0F);
    float *d_rk4 = nullptr, *d_hlg = nullptr;
    ASSERT_EQ(cudaMalloc(&d_rk4, h_rk4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg, h_hlg.size() * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_rk4, h_rk4.data(), h_rk4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_hlg, h_hlg.data(), h_hlg.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    launch_v72_mask_tv_heldout_critic_targets(T, B, d_rk4, d_hlg, nullptr);
    ASSERT_EQ(
        cudaMemcpy(h_rk4.data(), d_rk4, h_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlg.data(), d_hlg, h_hlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const bool ho = ((g & 7) == 0);
            EXPECT_FLOAT_EQ(h_hlg[t * B + g], ho ? 0.0F : 1.0F);
            EXPECT_FLOAT_EQ(h_rk4[(t * B + g) * 16], ho ? 0.0F : 0.25F);
        }
    }

    // 2. Verify hero_mask in fork_select_wave restricts forks strictly to hero turns
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    std::vector<std::uint8_t> h_lc(B, 3U), h_cw(B, 0U), h_hm(B, 0U);
    h_hm[3] = 1U;
    h_hm[11] = 1U;
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_hm = nullptr, *d_fu = nullptr;
    float* d_keys = nullptr;
    int *d_sl = nullptr, *d_st = nullptr;
    ASSERT_EQ(cudaMalloc(&d_meta, B * sizeof(mahcu::LaneRolloutMeta)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hm, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_sl, 4 * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, 4 * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fu, 4), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_hm, h_hm.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    RlForkSelectWaveArgs fwa{};
    fwa.meta_pre = d_meta;
    fwa.lc = d_lc;
    fwa.cat_win = d_cw;
    fwa.scratch_keys_b = d_keys;
    fwa.fork_src_lane = d_sl;
    fwa.fork_src_t = d_st;
    fwa.fork_is_unif = d_fu;
    fwa.games = B;
    fwa.cur_t = 0;
    fwa.n_unif = 2;
    fwa.n_strat = 2;
    fwa.rng_seed = 777ULL;
    fwa.rng_step = 1ULL;
    fwa.hero_mask = d_hm;
    launch_v72_fork_select_wave(fwa, nullptr);
    int h_sl[4]{};
    ASSERT_EQ(cudaMemcpy(h_sl, d_sl, sizeof(h_sl), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(h_sl[0] == 3 || h_sl[0] == 11);
    EXPECT_TRUE(h_sl[1] == 3 || h_sl[1] == 11);
    EXPECT_NE(h_sl[0], h_sl[1]);
    EXPECT_EQ(h_sl[2], -1);
    EXPECT_EQ(h_sl[3], -1);

    // 3. Verify 16x fork & regret pair gradient scaling with num_mb_critic AND held-out masking!
    std::vector<std::uint32_t> h_off(B);
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        h_off[g] = static_cast<std::uint32_t>(g * 2U);
    }
    std::vector<std::uint8_t> h_lc2(B, 2U), h_ch(B, 0U), h_fv = {1U, 1U}, h_fa = {1U, 1U};
    std::vector<int> h_fsl = {0, 1}, h_fst = {0, 0};  // lane 0 = held-out, lane 1 = train!
    std::vector<float> h_ga = {0.0F, 0.0F}, h_gb = {1.0F, 1.0F}, h_pred(B * 2, 0.0F);
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc2 = nullptr, *d_ch = nullptr, *d_fv = nullptr, *d_fa = nullptr;
    int *d_fsl = nullptr, *d_fst = nullptr;
    float *d_ga = nullptr, *d_gb = nullptr, *d_pred = nullptr, *d_rgrad = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc2, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fv, 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fa, 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fsl, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fst, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ga, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gb, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pred, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rgrad, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc2, h_lc2.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fv, h_fv.data(), 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fa, h_fa.data(), 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fsl, h_fsl.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fst, h_fst.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ga, h_ga.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gb, h_gb.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_pred, 0, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_rgrad, 0, B * 2 * 4U), cudaSuccess);

    RlForkRegretPairArgs rpa{};
    rpa.offsets = d_off;
    rpa.lc = d_lc2;
    rpa.chosen_idx = d_ch;
    rpa.fork_valid = d_fv;
    rpa.fork_alt_idx = d_fa;
    rpa.fork_g_a = d_ga;
    rpa.fork_g_b = d_gb;
    rpa.regret_pred = d_pred;
    rpa.regret_grad_io = d_rgrad;
    rpa.fork_src_lane = d_fsl;
    rpa.fork_src_t = d_fst;
    rpa.num_forks = 2;
    rpa.cur_t0 = 0;
    rpa.games = B;
    rpa.regret_weight = 1.0F;
    rpa.huber_delta = 2.0F;
    rpa.num_mb_critic = 16;
    rpa.mask_tv_heldout = true;
    launch_v72_fork_scatter_regret_pair(rpa, nullptr);
    std::vector<float> h_rg(B * 2, 0.0F);
    ASSERT_EQ(cudaMemcpy(h_rg.data(), d_rgrad, B * 2 * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Held-out lane 0 skipped (0.0); train lane 1 scaled by num_mb_critic/num_forks = 16/2 = 8.0!
    EXPECT_FLOAT_EQ(h_rg[0], 0.0F);
    EXPECT_FLOAT_EQ(h_rg[1], 0.0F);
    EXPECT_NEAR(h_rg[2], +8.0F, 1.0e-5F);
    EXPECT_NEAR(h_rg[3], -8.0F, 1.0e-5F);

    (void)cudaFree(d_rk4);
    (void)cudaFree(d_hlg);
    (void)cudaFree(d_meta);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_hm);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_sl);
    (void)cudaFree(d_st);
    (void)cudaFree(d_fu);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc2);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_fv);
    (void)cudaFree(d_fa);
    (void)cudaFree(d_fsl);
    (void)cudaFree(d_fst);
    (void)cudaFree(d_ga);
    (void)cudaFree(d_gb);
    (void)cudaFree(d_pred);
    (void)cudaFree(d_rgrad);
}

TEST(V72Rl, ForwardKlEmagnetAndDualClipMatchedDrExactMath) {
    using namespace hydra3::v72;
    // 1. Exact finite-difference gradcheck for Forward-KL EMAgnet: L = beta * KL(p_ema || p)
    constexpr int K = 5;
    const double z_cur[K] = {0.4, -0.7, 1.1, -0.2, 0.05};
    const double z_ema[K] = {-0.3, 0.8, 0.2, -0.5, 0.9};
    auto logsoftmax_host = [](const double z[K], double lp[K], double p[K]) {
        double mx = z[0];
        for (int a = 1; a < K; ++a)
            mx = std::max(mx, z[a]);
        double se = 0.0;
        for (int a = 0; a < K; ++a)
            se += std::exp(z[a] - mx);
        const double lz = mx + std::log(se);
        for (int a = 0; a < K; ++a) {
            lp[a] = z[a] - lz;
            p[a] = std::exp(lp[a]);
        }
    };
    double lp_ema[K]{}, p_ema[K]{};
    logsoftmax_host(z_ema, lp_ema, p_ema);
    auto eval_fwd_kl = [&](const double z[K], double beta) {
        double lp[K]{}, p[K]{};
        logsoftmax_host(z, lp, p);
        double kl = 0.0;
        for (int a = 0; a < K; ++a)
            kl += p_ema[a] * (lp_ema[a] - lp[a]);
        return beta * kl;
    };

    float h_z[K]{}, h_ema_lp[K]{}, h_dl[K]{}, h_m6[6]{};
    for (int a = 0; a < K; ++a) {
        h_z[a] = static_cast<float>(z_cur[a]);
        h_ema_lp[a] = static_cast<float>(lp_ema[a]);
    }
    std::uint32_t h_off = 0U;
    std::uint8_t h_lc = K, h_cw = 0x80U;  // win_legal=1 so entropy=0 -> isolates Forward-KL!
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_ch = nullptr;
    float *d_z = nullptr, *d_olp = nullptr, *d_elp = nullptr, *d_q = nullptr, *d_adv = nullptr,
          *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_z, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_elp, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, &h_cw, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_z, h_z, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_elp, h_ema_lp, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_dl, 0, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6U * 4U), cudaSuccess);

    RlRegV72Config rcfg{};
    rcfg.batch = 1;
    rcfg.kl_ema_beta = 0.25F;
    rcfg.kl_bc_beta = 0.0F;
    rcfg.kl_ema_forward = true;
    rcfg.loss_scale = 1.0F;
    launch_v72_rl_reg_loss_bwd(
        rcfg,
        {d_off, d_lc, d_cw, d_z, nullptr, d_elp, nullptr, d_dl, d_m6, nullptr},
        nullptr
    );
    ASSERT_EQ(cudaMemcpy(h_dl, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_m6, d_m6, 6U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(h_m6[0], eval_fwd_kl(z_cur, 1.0), 1.0e-5);
    for (int a = 0; a < K; ++a) {
        double zp[K], zm[K];
        for (int j = 0; j < K; ++j) {
            zp[j] = z_cur[j];
            zm[j] = z_cur[j];
        }
        const double eps = 1.0e-4;
        zp[a] += eps;
        zm[a] -= eps;
        const double fd = (eval_fwd_kl(zp, 0.25) - eval_fwd_kl(zm, 0.25)) / (2.0 * eps);
        EXPECT_NEAR(h_dl[a], fd, 2.0e-4) << "a=" << a;
    }

    // 2. Exact zero-bias check of dual_clip-matched DR at extreme ratio (~4.5 > dual_clip=2.0!)
    //    AND kuba_baseline unconditionally disabled when dr_control_variate == true!
    const double z_old[K] = {-1.8, 0.4, 0.2, -0.3, 0.1};
    const double z_pol[K] =
        {+0.2, 0.1, -0.2, 0.0, -0.1};  // action 0 has ratio ~ 4.5 > dual_clip=2.0!
    double lp_old[K]{}, p_old[K]{};
    logsoftmax_host(z_old, lp_old, p_old);
    float h_olp[K]{}, h_zpol[K]{}, h_q[K] = {-0.9F, +0.4F, -0.2F, +0.8F, -0.3F};
    for (int a = 0; a < K; ++a) {
        h_olp[a] = static_cast<float>(lp_old[a]);
        h_zpol[a] = static_cast<float>(z_pol[a]);
    }
    ASSERT_EQ(cudaMemcpy(d_z, h_zpol, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, h_olp, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, h_q, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    double exp_diff[K]{};
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = (ch == 0) ? -1.5F : 0.6F;  // triggers dual_clip when ch==0 & ratio>2!
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, 4U, cudaMemcpyHostToDevice), cudaSuccess);

        AllActionsQPrivConfig c_dr{};
        c_dr.batch = 1;
        c_dr.alpha_q = 0.8F;
        c_dr.dual_clip = 2.0F;
        c_dr.dr_control_variate = true;
        c_dr.kuba_baseline = true;  // must be ignored under DR (R-02)!
        c_dr.adv_scale = 2.0F;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_dr[K]{};
        ASSERT_EQ(cudaMemcpy(g_dr, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);

        // Verify kuba_baseline=false produces BIT-IDENTICAL gradient under DR (R-02 proof!)
        c_dr.kuba_baseline = false;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_dr_nokuba[K]{};
        ASSERT_EQ(cudaMemcpy(g_dr_nokuba, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            EXPECT_FLOAT_EQ(g_dr[a], g_dr_nokuba[a]);
        }

        // Compare against alpha_q=0 baseline (pure PPO with dual_clip & same adv_scale)
        c_dr.alpha_q = 0.0F;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_base[K]{};
        ASSERT_EQ(cudaMemcpy(g_base, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            exp_diff[a] += p_old[ch] * static_cast<double>(g_dr[a] - g_base[a]);
        }
    }
    for (int a = 0; a < K; ++a) {
        EXPECT_NEAR(exp_diff[a], 0.0, 1.0e-5) << "dual_clip DR bias on a=" << a;
    }

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_z);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_elp);
    (void)cudaFree(d_q);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);
}

TEST(V72Rl, Vr2CorrelationCholeskyScoreWeightAndPartialEncode) {
    using namespace hydra3::v72;
    // 1. Scale-invariant 21x21 Correlation-Cholesky ridge recovers 40,000x variance-ratio channels
    //    AND |w| > 1.0 (e.g., TenhouUma 1.35) accurately without isotropic shrinkage collapse!
    constexpr int D = kV72Vr2RidgeDim;
    double gram[kV72Vr2GramDoubles]{};
    const double n_samples = 4000.0;
    // Channel 0: std = 1.0, w_true = +0.80
    // Channel 1: std = 0.005 (variance 40,000x smaller!), w_true = +1.35
    // Channel 20 (imag_deal): std = 0.4, w_true = -1.25 (corr 0.3 with ch 0)
    const double v0 = n_samples * 1.0;
    const double v1 = n_samples * (0.005 * 0.005);
    const double v20 = n_samples * (0.4 * 0.4);
    const double c0_20 = 0.3 * std::sqrt(v0 * v20);
    gram[0 * D + 0] = v0;
    gram[1 * D + 1] = v1;
    gram[20 * D + 20] = v20;
    gram[0 * D + 20] = c0_20;
    gram[20 * D + 0] = c0_20;
    const double wt0 = 0.80, wt1 = 1.35, wt20 = -1.25;
    gram[D * D + 0] = v0 * wt0 + c0_20 * wt20;
    gram[D * D + 1] = v1 * wt1;
    gram[D * D + 20] = c0_20 * wt0 + v20 * wt20;
    gram[D * D + D] = n_samples;

    float w_out[D]{};
    const float w_l2 = v72_solve_vr2_ridge_corr(gram, D, w_out, 4.0F, 0.002);
    EXPECT_GT(w_l2, 1.5F);
    EXPECT_NEAR(w_out[0], wt0, 0.01F);
    EXPECT_NEAR(w_out[1], wt1, 0.01F);  // old isotropic ridge gave ~0.006 instead of 1.35!
    EXPECT_NEAR(w_out[20], wt20, 0.01F);
    EXPECT_FLOAT_EQ(w_out[5], 0.0F);  // inactive channel stays exact 0.0!

    // 2. Verify VR2-2 score_wt_out (1 - sum p^2) + ES-02 slot_rng_keys_opt invariance!
    const int B = 3;
    std::vector<float> h_logits = {0.0F, 0.0F, 0.0F, 20.0F, -20.0F};
    std::vector<std::uint32_t> h_off = {0U, 1U, 3U};
    std::vector<std::uint8_t> h_lc = {1U, 2U, 2U};  // g=0 forced(0.0), g=1 unif(0.5), g=2 peak(~0)
    std::vector<std::uint64_t> h_keys_a = {111ULL, 222ULL, 333ULL};
    std::vector<std::uint32_t> h_steps_a = {7U, 8U, 9U};
    float *d_lg = nullptr, *d_sw = nullptr;
    std::uint32_t *d_off = nullptr, *d_st = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr;
    std::uint64_t* d_keys = nullptr;
    ASSERT_EQ(cudaMalloc(&d_lg, h_logits.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_sw, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * 8U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, B * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_lg, h_logits.data(), h_logits.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_keys, h_keys_a.data(), B * 8U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, h_steps_a.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    RlSampleV72Views sv{};
    sv.logits = d_lg;
    sv.offsets = d_off;
    sv.legal_count = d_lc;
    sv.chosen_idx_out = d_ch;
    sv.score_wt_out = d_sw;
    sv.slot_rng_keys_opt = d_keys;
    sv.slot_rng_steps_opt = d_st;
    launch_v72_logsoftmax_sample({B, 1.0F, 0ULL, 0ULL, 1U}, sv, nullptr);
    float h_sw[B]{};
    std::uint8_t h_ch_a[B]{};
    ASSERT_EQ(cudaMemcpy(h_sw, d_sw, B * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_ch_a, d_ch, B, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_FLOAT_EQ(h_sw[0], 0.0F);
    EXPECT_NEAR(h_sw[1], 0.5F, 1.0e-5F);
    EXPECT_LT(h_sw[2], 1.0e-5F);

    // Move lane 1's key/step to lane 0 (same logits/lc=2) -> must pick identical action!
    std::vector<float> h_logits_p = {0.0F, 0.0F, 0.0F, 20.0F, -20.0F};
    std::vector<std::uint32_t> h_off_p = {0U, 2U, 3U};
    std::vector<std::uint8_t> h_lc_p = {2U, 1U, 2U};
    std::vector<std::uint64_t> h_keys_p = {222ULL, 111ULL, 333ULL};
    std::vector<std::uint32_t> h_steps_p = {8U, 7U, 9U};
    ASSERT_EQ(
        cudaMemcpy(d_lg, h_logits_p.data(), h_logits_p.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off_p.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc_p.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_keys, h_keys_p.data(), B * 8U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, h_steps_p.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    launch_v72_logsoftmax_sample({B, 1.0F, 0ULL, 0ULL, 1U}, sv, nullptr);
    std::uint8_t h_ch_p[B]{};
    ASSERT_EQ(cudaMemcpy(h_ch_p, d_ch, B, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(h_ch_p[0], h_ch_a[1]);

    // 3. Verify partial-lane encode_packet_v72_dense_async(..., active_games_opt) bit-exact!
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kFullB = 16;
    constexpr int kActB = 5;
    mahcu::CudaBatch batch(tbl.view, ecfg, kFullB, 72555ULL, false);
    batch.reset_with_epoch_async(72555ULL, nullptr);
    std::uint16_t *d_t71 = nullptr, *d_pub_f = nullptr, *d_priv_f = nullptr, *d_pub_p = nullptr,
                  *d_priv_p = nullptr;
    std::int8_t* d_dd = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, kFullB * 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dd, kFullB * 125U * 16U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(
            &d_pub_f,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_priv_f,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_pub_p,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_priv_p,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U
        ),
        cudaSuccess
    );
    mahcu::PacketV72DenseViews vf{d_t71, d_dd, d_pub_f, nullptr, nullptr, d_priv_f};
    mahcu::PacketV72DenseViews vp{d_t71, d_dd, d_pub_p, nullptr, nullptr, d_priv_p};
    batch.encode_packet_v72_dense_async(vf, nullptr);
    batch.encode_packet_v72_dense_async(vp, nullptr, kActB);
    std::vector<std::uint16_t> hp_f(
        kActB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    ),
        hp_p(kActB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    ASSERT_EQ(
        cudaMemcpy(hp_f.data(), d_priv_f, hp_f.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hp_p.data(), d_priv_p, hp_p.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    EXPECT_EQ(hp_f, hp_p);

    (void)cudaFree(d_lg);
    (void)cudaFree(d_sw);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_st);
    (void)cudaFree(d_t71);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_pub_f);
    (void)cudaFree(d_priv_f);
    (void)cudaFree(d_pub_p);
    (void)cudaFree(d_priv_p);
}

TEST(V72Rl, DecoupledAdamWdLoss7TelemetryStartGenResumeAndBalancedLeague) {
    using namespace hydra3::v72;
    // 1. Verify balanced league table exact 25%/25%/25%/25% distribution!
    const std::vector<std::uint8_t> h_osm =
        v72_build_league_seat_table(64, 3, {0U, 1U, 2U}, true, 0.25F, 72001ULL);
    int table_hist[4]{};
    for (int g = 0; g < 64; ++g) {
        int n_opp = 0;
        for (int s = 0; s < 4; ++s) {
            if (h_osm[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s)] != 255U) {
                ++n_opp;
            }
        }
        ASSERT_GE(n_opp, 0);
        ASSERT_LE(n_opp, 3);
        ++table_hist[n_opp];
    }
    EXPECT_EQ(table_hist[0], 16);
    EXPECT_EQ(table_hist[1], 16);
    EXPECT_EQ(table_hist[2], 16);
    EXPECT_EQ(table_hist[3], 16);

    // 2. End-to-end 2-gen run + --start-gen 3 resume verifying live loss7, decoupled adam_wd,
    //    eval_ema_beta, critic_lr_exp, decay_clip, kl_ema_forward, TV overflow==0, & privq.ema save!
    const std::string out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_p0_e2e");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.out_dir = out_dir;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.gens = 2;
    cfg.start_gen = 1;
    cfg.games = 16;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.actor_anchor_wd = 0.0F;
    cfg.adam_wd = 0.02F;
    cfg.critic_lr_exp = 0.5F;
    cfg.lr_min_ratio = 0.2F;
    cfg.decay_clip = true;
    cfg.kl_ema_forward = true;
    cfg.eval_ema_beta = 0.99F;
    cfg.ema_beta = 0.90F;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.adaptive_dr_cstar = true;
    cfg.tv_critic_slots = 2;
    cfg.tv_critic_cap = 256;
    cfg.aivat_in_rl = true;
    cfg.imag_deal_m = 2;
    cfg.save_every = 1;
    cfg.seed = 72881ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_EQ(s1.nonfinite_steps, 0ULL);
    EXPECT_EQ(s1.tv_pend_overflow, 0ULL);
    EXPECT_GT(s1.last_actor_loss_b1, 0.0F);
    EXPECT_FLOAT_EQ(s1.last_actor_loss_rk4, 0.0F);
    EXPECT_GT(s1.last_actor_grad_norm_a, 0.0F);
    EXPECT_GT(s1.last_actor_grad_norm_b, 0.0F);
    EXPECT_GT(s1.last_critic_grad_norm_a, 0.0F);
    EXPECT_GT(s1.last_critic_grad_norm_b, 0.0F);
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias));
    EXPECT_GT(s1.last_actor_ema_rel_diff, 0.0F);
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.eval_ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.ema.safetensors"));

    // Seamless resume at --start-gen 3 --gens 3 loading actor.ema + privq.ema!
    V72RlConfig cfg2 = cfg;
    cfg2.from_scratch = false;
    cfg2.init_actor_ckpt = out_dir + "/actor.ema.safetensors";
    cfg2.init_privq_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.nonfinite_steps, 0ULL);
    EXPECT_LT(s2.max_ep0_init_kl, 1.0e-4F);

    std::ifstream mf(out_dir + "/metrics.jsonl");
    ASSERT_TRUE(mf.is_open());
    std::string line, last_line;
    int n_lines = 0;
    while (std::getline(mf, line)) {
        if (!line.empty()) {
            last_line = line;
            ++n_lines;
        }
    }
    EXPECT_EQ(n_lines, 3);
    EXPECT_NE(last_line.find("\"gen\":3"), std::string::npos);
    EXPECT_NE(last_line.find("\"actor/loss_b1\":"), std::string::npos);
    EXPECT_NE(last_line.find("\"tv_pend_overflow\":0"), std::string::npos);
    mf.close();
    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, V72Def7DistQRank4MaskedSlotNanSafety) {
    using namespace hydra3::v72;
    V72ModelConfig qcfg = v72_make_priv_qcritic_for(v72_fast_12m_config());
    qcfg.enable_dist_q_rank4 = true;
    qcfg.enable_event_gru = false;
    V72ModelParams privq;
    privq.allocate_and_init(qcfg, 72707ULL, false, true);

    constexpr int B = 4;
    const std::vector<std::uint8_t> h_lc = {3U, 4U, 2U, 3U};
    const std::vector<U32> h_off = {0U, 3U, 7U, 9U};
    constexpr int TC = 12;

    V72ModelWorkspace ws;
    ws.allocate(qcfg, B, TC, false, true);

    std::mt19937 rng(72709U);
    std::normal_distribution<float> nd(0.0F, 0.3F);
    std::vector<__nv_bfloat16> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PrivWireFloats)
    );
    for (auto& x : h_tok) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<std::int8_t> h_desc(
        static_cast<std::size_t>(TC) * 16U,
        static_cast<std::int8_t>(-1)
    );
    for (int b = 0; b < B; ++b) {
        const U32 off = h_off[static_cast<std::size_t>(b)];
        const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
        for (int k = 0; k < lc; ++k) {
            std::int8_t* row =
                h_desc.data() + static_cast<std::size_t>(off + static_cast<U32>(k)) * 16U;
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % 13);
            row[2] = static_cast<std::int8_t>(k % 4);
            row[3] = static_cast<std::int8_t>((b * 3 + k) % 34);
            row[4] = static_cast<std::int8_t>(k & 1);
            row[7] = static_cast<std::int8_t>((k * 2) % 34);
            row[11] = 0;
        }
    }

    std::vector<float> h_mask(static_cast<std::size_t>(TC), 0.0F);
    std::vector<float> h_qt_clean(static_cast<std::size_t>(TC), 0.0F);
    std::vector<float> h_qrk4_clean(static_cast<std::size_t>(TC) * 4U, 0.0F);
    std::vector<float> h_qopp_clean(static_cast<std::size_t>(TC) * 12U, 0.0F);
    for (int b = 0; b < B; ++b) {
        const std::size_t c = static_cast<std::size_t>(h_off[static_cast<std::size_t>(b)]);
        h_mask[c] = 1.0F;
        h_qt_clean[c] = 0.25F * static_cast<float>(b - 1);
        h_qrk4_clean[c * 4U + 0U] = 0.40F;
        h_qrk4_clean[c * 4U + 1U] = 0.30F;
        h_qrk4_clean[c * 4U + 2U] = 0.20F;
        h_qrk4_clean[c * 4U + 3U] = 0.10F;
        for (int opp = 0; opp < 3; ++opp) {
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 0U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 1U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 2U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 3U] = 0.25F;
        }
    }

    // Poison all masked (mask == 0.0F) target slots with NaN and +Inf to prove V72-DEF-7 safety!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    std::vector<float> h_qt_poison = h_qt_clean;
    std::vector<float> h_qrk4_poison = h_qrk4_clean;
    std::vector<float> h_qopp_poison = h_qopp_clean;
    for (std::size_t c = 0U; c < static_cast<std::size_t>(TC); ++c) {
        if (h_mask[c] > 0.0F) {
            continue;
        }
        h_qt_poison[c] = ((c & 1U) != 0U) ? qnan : pinf;
        for (std::size_t k = 0U; k < 4U; ++k) {
            h_qrk4_poison[c * 4U + k] = ((k & 1U) != 0U) ? pinf : qnan;
        }
        for (std::size_t k = 0U; k < 12U; ++k) {
            h_qopp_poison[c * 12U + k] = ((k & 1U) != 0U) ? qnan : pinf;
        }
    }

    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_mask = nullptr, *d_qt = nullptr, *d_qrk4 = nullptr, *d_qopp = nullptr;
    float* d_loss7 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_mask, h_mask.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qt, h_qt_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qrk4, h_qrk4_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qopp, h_qopp_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_loss7, 7U * sizeof(float)), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(
            d_tok,
            h_tok.data(),
            h_tok.size() * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    auto run_bwd = [&](const std::vector<float>& qt,
                       const std::vector<float>& qrk4,
                       const std::vector<float>& qopp,
                       std::vector<float>& loss_out,
                       std::vector<float>& grad_out) {
        ASSERT_EQ(
            cudaMemcpy(d_qt, qt.data(), qt.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qrk4, qrk4.data(), qrk4.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qopp, qopp.data(), qopp.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_loss7, 0, 7U * sizeof(float)), cudaSuccess);
        privq.zero_grad(nullptr);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = d_tok;
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        V72ForwardOutput fout{};
        v72_model_forward(privq, ws, fin, fout, true, nullptr);

        V72LossTargets tgt{};
        tgt.q_targets = d_qt;
        tgt.q_mask = d_mask;
        tgt.q_weight = 1.5F;
        tgt.q_rank4_soft_targets = d_qrk4;
        tgt.q_rank4_mask = d_mask;
        tgt.q_rank4_weight = 0.25F;
        tgt.q_rank4_opp_soft_targets = d_qopp;
        tgt.q_rank4_opp_mask = d_mask;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        v72_model_backward_and_loss(privq, ws, fin, tgt, d_loss7, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        loss_out.assign(7U, 0.0F);
        grad_out.assign(privq.total_numel, 0.0F);
        ASSERT_EQ(
            cudaMemcpy(loss_out.data(), d_loss7, 7U * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                grad_out.data(),
                privq.grad_f32,
                privq.total_numel * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
    };

    std::vector<float> loss_clean, grad_clean, loss_poison, grad_poison;
    run_bwd(h_qt_clean, h_qrk4_clean, h_qopp_clean, loss_clean, grad_clean);
    run_bwd(h_qt_poison, h_qrk4_poison, h_qopp_poison, loss_poison, grad_poison);

    EXPECT_GT(loss_clean[1], 0.0F);
    for (std::size_t i = 0U; i < 7U; ++i) {
        EXPECT_TRUE(std::isfinite(loss_poison[i])) << "loss slot " << i;
        EXPECT_NEAR(loss_poison[i], loss_clean[i], 1.0e-5F) << "loss slot " << i;
    }
    float max_diff = 0.0F;
    for (std::size_t i = 0U; i < privq.total_numel; ++i) {
        ASSERT_TRUE(std::isfinite(grad_poison[i])) << "nonfinite grad at " << i;
        max_diff = std::max(max_diff, std::fabs(grad_poison[i] - grad_clean[i]));
    }
    EXPECT_LE(max_diff, 1.0e-5F);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_mask));
    static_cast<void>(cudaFree(d_qt));
    static_cast<void>(cudaFree(d_qrk4));
    static_cast<void>(cudaFree(d_qopp));
    static_cast<void>(cudaFree(d_loss7));
}

TEST(V72Rl, CkptMetadataInitEmaOptStateResumeAndTelemetryKeys) {
    using namespace hydra3::v72;
    // 1. Direct helper check for build_v72_ckpt_metadata required keys
    V72CkptMetaInfo mi{};
    mi.arch = "fast12m";
    mi.utility_mode = "arena";
    mi.gen = 7;
    mi.total_decisions = 12345ULL;
    mi.wire_cols = kV72PrivWireWidth;
    mi.is_ema = true;
    mi.privq_factorization_a = true;
    const auto meta_map = build_v72_ckpt_metadata(mi);
    EXPECT_EQ(meta_map.at("backend"), "cuda");
    EXPECT_EQ(meta_map.at("arch"), "fast12m");
    EXPECT_FALSE(meta_map.at("git_sha").empty());
    EXPECT_EQ(meta_map.at("is_ema"), "true");
    EXPECT_EQ(meta_map.at("gen"), "7");
    EXPECT_EQ(meta_map.at("total_decisions"), "12345");
    EXPECT_EQ(meta_map.at("utility_mode"), "arena");
    EXPECT_EQ(meta_map.at("privq_factorization_a"), "true");
    EXPECT_EQ(meta_map.at("wire_cols"), "144");
    EXPECT_EQ(meta_map.at("wire_version"), "6");
    EXPECT_EQ(meta_map.at("wire_features_v2"), "true");

    V72CkptMetaInfo mi_edm2 = mi;
    mi_edm2.ema_kind = "edm2_0075";
    mi_edm2.edm2_sigma_rel = 0.075F;
    const auto edm2_meta_map = build_v72_ckpt_metadata(mi_edm2);
    EXPECT_EQ(edm2_meta_map.at("ema_kind"), "edm2_0075");
    EXPECT_NEAR(std::stof(edm2_meta_map.at("edm2_sigma_rel")), 0.075F, 1.0e-5F);

    // 2. 2-gen run verifying __metadata__, opt_state.bin, eval_ema, and new telemetry keys
    const std::string out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_wp34_resume");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);

    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.out_dir = out_dir;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.gens = 2;
    cfg.start_gen = 1;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.ema_beta = 0.90F;
    cfg.eval_ema_beta = 0.98F;
    cfg.dist_q_rank4 = true;
    cfg.privq_factorization_a = true;
    cfg.save_every = 2;
    cfg.log_every = 1;
    cfg.seed = 72911ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_FALSE(s1.preempted);
    EXPECT_GT(s1.last_event_gru_norm, 0.0F);
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_east));
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_south));
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev_s4));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_east));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_south));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias_s4));
    EXPECT_TRUE(std::isfinite(s1.last_ent_disc));
    EXPECT_TRUE(std::isfinite(s1.last_ent_riichi));
    EXPECT_TRUE(std::isfinite(s1.last_ent_meld));
    EXPECT_TRUE(std::isfinite(s1.last_ent_other));

    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.eval_ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/opt_state.bin"));

    auto read_st_hdr = [](const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        EXPECT_TRUE(ifs.is_open()) << path;
        std::uint64_t hlen = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hlen), 8);
        std::string hdr(static_cast<std::size_t>(hlen), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
        ifs.close();
        return hdr;
    };
    const std::string act_lat_hdr = read_st_hdr(out_dir + "/actor.latest.safetensors");
    const std::string act_ema_hdr = read_st_hdr(out_dir + "/actor.ema.safetensors");
    const std::string prq_ema_hdr = read_st_hdr(out_dir + "/privq.ema.safetensors");
    EXPECT_NE(act_lat_hdr.find("\"__metadata__\":"), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"backend\":\"cuda\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"arch\":\"fast12m\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"is_ema\":\"false\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"gen\":\"2\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"utility_mode\":\"tenhou\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"privq_factorization_a\":\"true\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_cols\":\"128\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_version\":\"6\""), std::string::npos);
    EXPECT_NE(act_lat_hdr.find("\"wire_features_v2\":\"true\""), std::string::npos);
    EXPECT_NE(act_ema_hdr.find("\"is_ema\":\"true\""), std::string::npos);
    EXPECT_NE(act_ema_hdr.find("\"wire_cols\":\"128\""), std::string::npos);
    EXPECT_NE(prq_ema_hdr.find("\"is_ema\":\"true\""), std::string::npos);
    EXPECT_NE(prq_ema_hdr.find("\"wire_cols\":\"144\""), std::string::npos);

    {
        std::ifstream mf(out_dir + "/metrics.jsonl");
        ASSERT_TRUE(mf.is_open());
        std::string line, last_line;
        while (std::getline(mf, line)) {
            if (!line.empty()) {
                last_line = line;
            }
        }
        mf.close();
        EXPECT_NE(last_line.find("\"critic_ev_east\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_ev_south\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_ev_s4\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_east\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_south\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"critic_bias_s4\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_disc\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_riichi\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_meld\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"ent_other\":"), std::string::npos);
        EXPECT_NE(last_line.find("\"event_gru_norm\":"), std::string::npos);
    }

    // 3. Separate --init-actor-ema + --init-privq-ema + --resume-opt-state round-trip
    const std::string alt_ema_path = out_dir + "/alt_actor_ema.safetensors";
    {
        V72ModelParams alt_actor;
        alt_actor.allocate_and_init(v72_actor_config_from_name("fast12m"), 99999ULL, false);
        alt_actor.save_safetensors(alt_ema_path, false, &meta_map);
    }
    V72RlConfig cfg2 = cfg;
    cfg2.from_scratch = false;
    cfg2.init_actor_ckpt = out_dir + "/actor.latest.safetensors";
    cfg2.init_actor_ema_ckpt = alt_ema_path;
    cfg2.init_privq_ckpt = out_dir + "/privq.latest.safetensors";
    cfg2.init_privq_ema_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.resume_opt_state_path = out_dir + "/opt_state.bin";
    cfg2.kl_ema_beta = 0.04F;
    cfg2.kl_bc_beta = 0.0F;
    cfg2.actor_anchor_wd = 0.0F;
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.total_decisions, s1.total_decisions + 16ULL * 6ULL);
    EXPECT_GT(s2.actor_opt_steps, s1.actor_opt_steps);
    EXPECT_GT(s2.critic_opt_steps, s1.critic_opt_steps);
    // Distinct alt_actor_ema produces non-trivial KL against actor.latest (not zero clone!)
    EXPECT_GT(s2.last_kl_ema, 1.0e-4F);

    // 4. Fail fast when opt_state.bin optimizer mode mismatches runtime config
    V72RlConfig bad_opt = cfg2;
    bad_opt.use_muon = true;
    EXPECT_THROW(static_cast<void>(run_v72_stage2a_ppo(bad_opt)), std::runtime_error);

    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, CountHeroPerTickAndCriticMuonWdDefaults) {
    using namespace hydra3::v72;
    const V72RlConfig def_cfg{};
    EXPECT_FLOAT_EQ(def_cfg.critic_muon_wd, 0.03F);

    constexpr int kT = 4;
    constexpr int kB = 300;
    std::vector<std::uint8_t> h_mask(static_cast<std::size_t>(kT * kB), 0U);
    std::uint32_t exp_cnt[kT] = {0U, 0U, 0U, 0U};
    for (int t = 0; t < kT; ++t) {
        for (int g = 0; g < kB; ++g) {
            const bool is_h = (t == 0) ? false
                : (t == 1)             ? true
                : (t == 2)             ? ((g % 3) == 0)
                                       : ((g & 3) == 1);
            if (is_h) {
                h_mask[static_cast<std::size_t>(t * kB + g)] = 1U;
                ++exp_cnt[t];
            }
        }
    }
    std::uint8_t* d_mask = nullptr;
    std::uint32_t* d_cnt = nullptr;
    ASSERT_EQ(cudaMalloc(&d_mask, h_mask.size()), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_cnt, static_cast<std::size_t>(kT) * sizeof(std::uint32_t)),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    launch_v72_count_hero_per_tick(d_mask, kT, kB, d_cnt, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::uint32_t got_cnt[kT] = {99U, 99U, 99U, 99U};
    ASSERT_EQ(
        cudaMemcpy(
            got_cnt,
            d_cnt,
            static_cast<std::size_t>(kT) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int t = 0; t < kT; ++t) {
        EXPECT_EQ(got_cnt[t], exp_cnt[t]) << "t=" << t;
    }
    static_cast<void>(cudaFree(d_mask));
    static_cast<void>(cudaFree(d_cnt));
}

TEST(V72Rl, FiveMWireV7M4cL2InitEdm2S3cDirected24SingleGpuParitySmoke) {
    using namespace hydra3::v72;
    const std::string out_dir = test_util::tmp_path("test_v72_rl_5m_v7_parity");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);

    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.arch = "5m";
    cfg.critic_arch = "auto";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.shuffle_mb_ticks = true;
    cfg.wire_version = 7;
    cfg.max_events = 96;
    cfg.directed_graph_bias = true;
    cfg.enable_s3_equiv = true;
    cfg.enable_cand_direct = true;
    cfg.cand_target_weight = 0.04F;
    cfg.actor_rank4_weight = 0.05F;
    cfg.actor_hlgauss_weight = 0.03F;
    cfg.reading_target_weight = 0.10F;
    cfg.reading_target_end = 0.02F;
    cfg.b2_pos_weight = 4.0F;
    cfg.use_muon = true;
    cfg.ns_mode = "pion";
    cfg.muon_lr_ratio = 4.5F;
    cfg.v73_new_layer_lr_mult = 4.5F;
    cfg.event_gru_dw_lr_mult = 5.0F;
    cfg.critic_muon_wd = 0.0F;
    cfg.critic_l2_init_wd = 0.015F;
    cfg.actor_l2_init_wd = 0.005F;
    cfg.q_huber_delta = 1.0F;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.gamma = 1.0F;
    cfg.dr_control_variate = true;
    cfg.live_vpi = true;
    cfg.unify_trunc_head = true;
    cfg.adaptive_dr_cstar = true;
    cfg.fix_qmse_jacobian = true;
    cfg.qboost_4seat = true;
    cfg.adv_fixed_scale = 0.33F;
    cfg.adv_clip = 8.0F;
    cfg.clip_lo = 0.035F;
    cfg.clip_hi = 0.060F;
    cfg.clip_power = 0.30F;
    cfg.kl_ema_beta = 0.015F;
    cfg.kl_ema_end = 0.005F;
    cfg.kl_ema_power = 0.25F;
    cfg.kl_bc_beta = 0.0F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_unif_fwd_w[0] = 5.0e-4F;
    cfg.kl_unif_fwd_w[1] = 2.0e-3F;
    cfg.kl_unif_fwd_w[2] = 6.0e-3F;
    cfg.kl_unif_fwd_w[3] = 5.0e-4F;
    cfg.kl_unif_power = 0.35F;
    cfg.kl_unif_fwd_scale_end = 0.10F;
    cfg.kl_riichi_dama_beta = 0.009F;
    cfg.kl_riichi_dama_one_sided = true;
    cfg.wsd_stable_frac = 0.90F;
    cfg.lr_warmup_gens = 1;
    cfg.lr_min_ratio = 0.10F;
    cfg.enable_edm2_ema = true;
    cfg.edm2_sigma0 = 0.03F;
    cfg.edm2_sigma1 = 0.075F;
    cfg.fork_audit_prob = 0.08F;
    cfg.fork_max_count = 4;
    cfg.fork_horizon = 4;
    cfg.fork_pair_weight = 0.25F;
    cfg.log_every = 1;
    cfg.save_every = 2;
    cfg.seed = 73811ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_EQ(s1.total_decisions, 16ULL * 8ULL * 2ULL);
    EXPECT_EQ(s1.nonfinite_steps, 0ULL);
    EXPECT_LT(s1.max_ep0_init_kl, 1.0e-5F);
    EXPECT_GT(s1.fork_pairs_run, 0ULL);
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.edm2_003.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.edm2_0075.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.init.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.init.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/checkpoint_meta.json"));

    V72RlConfig cfg2 = cfg;
    cfg2.init_actor_ckpt = out_dir + "/actor.latest.safetensors";
    cfg2.init_actor_ema_ckpt = out_dir + "/actor.ema.safetensors";
    cfg2.init_actor_edm2_0_ckpt = out_dir + "/actor.edm2_003.safetensors";
    cfg2.init_actor_edm2_1_ckpt = out_dir + "/actor.edm2_0075.safetensors";
    cfg2.init_actor_init_ckpt = out_dir + "/actor.init.safetensors";
    cfg2.init_privq_ckpt = out_dir + "/privq.latest.safetensors";
    cfg2.init_privq_ema_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.init_privq_init_ckpt = out_dir + "/privq.init.safetensors";
    cfg2.resume_opt_state_path = out_dir + "/opt_state.bin";
    cfg2.edm2_start_step = 2;
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    cfg2.save_every = 1;

    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.total_decisions, s1.total_decisions + 16ULL * 8ULL);
    EXPECT_EQ(s2.nonfinite_steps, 0ULL);
    EXPECT_LT(s2.max_ep0_init_kl, 1.0e-5F);
    EXPECT_GT(s2.actor_opt_steps, s1.actor_opt_steps);
    EXPECT_GT(s2.critic_opt_steps, s1.critic_opt_steps);

    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, TvUniformTrainCaptureAndSlotsCap) {
    using namespace hydra3::v72;
    // 1. Verify V72TerminalCriticRing::allocate respects slots_per_game and tv_batch_override.
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        detail::V72TerminalCriticRing ring;
        ring.allocate(128, 8, 128, 2048, false, false, stream, 6, 0, 512);
        EXPECT_TRUE(ring.enabled());
        EXPECT_EQ(ring.S, 128);
        EXPECT_GE(ring.train_pend_cap, 128 * 128);
        EXPECT_EQ(ring.pend_cap, ring.train_pend_cap + ring.calib_pend_cap);
        EXPECT_EQ(ring.batch_tv, 512);

        ring.allocate(128, 8, 32, 2048, false, false, stream, 6, 0, 0);
        EXPECT_EQ(ring.batch_tv, 128);

        ring.allocate(128, 8, 32, 2048, false, false, stream, 6, 0, 4096);
        EXPECT_EQ(ring.batch_tv, 2048);
        ring.release();
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    // 2. Verify uniform_train=true captures train lanes at ~c_tv independent of w_t skew.
    constexpr int B = 64;
    constexpr int kLc = 2;
    constexpr int kCands = B * kLc;
    constexpr int kPendCap = 8192;
    constexpr int kSteps = 60;
    constexpr float kCTv = 0.10F;

    std::vector<std::uint16_t> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PrivWireFloats),
        0U
    );
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(kCands) * 16U, 0);
    std::vector<U32> h_off(static_cast<std::size_t>(B), 0U);
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(B), static_cast<std::uint8_t>(kLc));
    std::vector<std::uint8_t> h_ch(static_cast<std::size_t>(B), 0U);
    std::vector<std::uint8_t> h_cw(static_cast<std::size_t>(B), 0U);
    std::vector<float> h_lp(static_cast<std::size_t>(kCands), -std::log(2.0F));
    std::vector<float> h_qp(static_cast<std::size_t>(kCands), 0.0F);
    std::vector<mahcu::LaneRolloutMeta> h_meta(static_cast<std::size_t>(B));

    for (int g = 0; g < B; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        h_off[gu] = static_cast<U32>(g * kLc);
        h_meta[gu].done = 0U;
        h_meta[gu].current_player = static_cast<std::uint8_t>(g & 3);
        h_meta[gu].riichi_mask = 0U;
        h_meta[gu].open_meld_mask = 0U;
        if (g < B / 2) {
            // Low-w_t half: discard in E1 -> w_t = 1.0
            h_cw[gu] = 0U;
            h_meta[gu].round = 0;
        } else {
            // High-w_t half: riichi choice in S3 -> w_t = min(1 + 7 + 5, 8) = 8.0
            h_cw[gu] = 1U;
            h_meta[gu].round = 6;
        }
    }

    auto mal = [](auto*& p, std::size_t n) {
        ASSERT_EQ(cudaMalloc(&p, n * sizeof(*p)), cudaSuccess);
        ASSERT_EQ(cudaMemset(p, 0, n * sizeof(*p)), cudaSuccess);
    };
    std::uint16_t *d_tok = nullptr, *d_ptok = nullptr;
    std::int8_t *d_desc = nullptr, *d_pdesc = nullptr;
    U32 *d_off = nullptr, *d_ovf = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cw = nullptr, *d_pseat = nullptr;
    float *d_lp = nullptr, *d_qp = nullptr, *d_plam = nullptr;
    int *d_phead = nullptr, *d_pnext = nullptr, *d_fstack = nullptr, *d_ftop = nullptr;
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    mal(d_tok, h_tok.size());
    mal(d_ptok, static_cast<std::size_t>(kPendCap) * static_cast<std::size_t>(kV72PrivWireFloats));
    mal(d_desc, h_desc.size());
    mal(d_pdesc, static_cast<std::size_t>(kPendCap) * 16U);
    mal(d_off, B);
    mal(d_ovf, 1U);
    mal(d_lc, B);
    mal(d_ch, B);
    mal(d_cw, B);
    mal(d_pseat, kPendCap);
    mal(d_lp, h_lp.size());
    mal(d_qp, h_qp.size());
    mal(d_plam, kPendCap);
    mal(d_phead, B);
    mal(d_pnext, kPendCap);
    mal(d_fstack, kPendCap);
    mal(d_ftop, 1U);
    mal(d_meta, B);

    ASSERT_EQ(
        cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lp, h_lp.data(), h_lp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );

    auto run_capture_counts = [&](bool uniform_train, int& low_cnt, int& high_cnt) {
        std::vector<int> init_head(B, -1);
        std::vector<int> init_next(kPendCap, -1);
        std::vector<int> init_stack(kPendCap, 0);
        std::iota(init_stack.begin(), init_stack.end(), 0);
        const int top_init = kPendCap;
        ASSERT_EQ(
            cudaMemcpy(d_phead, init_head.data(), B * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_pnext, init_next.data(), kPendCap * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_fstack, init_stack.data(), kPendCap * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_ftop, &top_init, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_ovf, 0, sizeof(U32)), cudaSuccess);

        for (int step = 1; step <= kSteps; ++step) {
            RlTvCaptureArgs ca{};
            ca.tok_priv_b = d_tok;
            ca.desc_compact_c = d_desc;
            ca.offsets_b = d_off;
            ca.lc_b = d_lc;
            ca.chosen_idx_b = d_ch;
            ca.cat_win_b = d_cw;
            ca.beh_logp_c = d_lp;
            ca.q_priv_c = d_qp;
            ca.meta_pre_b = d_meta;
            ca.pend_tok_priv = d_ptok;
            ca.pend_desc16 = d_pdesc;
            ca.pend_seat = d_pseat;
            ca.pend_lambda = d_plam;
            ca.pend_head = d_phead;
            ca.pend_next = d_pnext;
            ca.free_stack = d_fstack;
            ca.d_free_top = d_ftop;
            ca.d_pend_overflow = d_ovf;
            ca.games = B;
            ca.pend_cap = kPendCap;
            ca.c_tv = kCTv;
            ca.p_calib = kCTv;
            ca.default_lambda = 8.5F;
            ca.rng_seed = 72991ULL;
            ca.rng_step = static_cast<std::uint64_t>(step);
            ca.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
            ca.uniform_train = uniform_train;
            launch_v72_tv_capture_step(ca, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        U32 h_ovf = 0U;
        std::vector<int> h_head(B, -1);
        std::vector<int> h_next(kPendCap, -1);
        ASSERT_EQ(cudaMemcpy(&h_ovf, d_ovf, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_head.data(), d_phead, B * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(h_next.data(), d_pnext, kPendCap * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(h_ovf, 0U);
        low_cnt = 0;
        high_cnt = 0;
        for (int g = 0; g < B; ++g) {
            if ((g & 7) == 0) {
                continue;  // held-out calibration lane
            }
            int c = 0;
            for (int cur = h_head[static_cast<std::size_t>(g)]; cur >= 0 && cur < kPendCap;
                 cur = h_next[static_cast<std::size_t>(cur)]) {
                ++c;
            }
            if (g < B / 2) {
                low_cnt += c;
            } else {
                high_cnt += c;
            }
        }
    };

    int low_skew = 0, high_skew = 0;
    run_capture_counts(false, low_skew, high_skew);
    EXPECT_GT(low_skew, 0);
    EXPECT_GT(high_skew, 3 * low_skew);

    int low_unif = 0, high_unif = 0;
    run_capture_counts(true, low_unif, high_unif);
    constexpr double kTrialsPerHalf = 28.0 * static_cast<double>(kSteps);
    const double r_low = static_cast<double>(low_unif) / kTrialsPerHalf;
    const double r_high = static_cast<double>(high_unif) / kTrialsPerHalf;
    EXPECT_NEAR(r_low, static_cast<double>(kCTv), 0.03);
    EXPECT_NEAR(r_high, static_cast<double>(kCTv), 0.03);
    EXPECT_NEAR(r_high / std::max(r_low, 1.0e-6), 1.0, 0.30);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_ptok));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_pdesc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_ovf));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_ch));
    static_cast<void>(cudaFree(d_cw));
    static_cast<void>(cudaFree(d_pseat));
    static_cast<void>(cudaFree(d_lp));
    static_cast<void>(cudaFree(d_qp));
    static_cast<void>(cudaFree(d_plam));
    static_cast<void>(cudaFree(d_phead));
    static_cast<void>(cudaFree(d_pnext));
    static_cast<void>(cudaFree(d_fstack));
    static_cast<void>(cudaFree(d_ftop));
    static_cast<void>(cudaFree(d_meta));
}

TEST(V72Rl, PureVHeadStateValueFromRk4) {
    using namespace hydra3::v72;
    constexpr int B = 16;
    std::vector<float> h_prk4(static_cast<std::size_t>(B) * 4U, 0.0F);
    std::vector<float> h_lam(static_cast<std::size_t>(B), 8.5F);
    static constexpr float kLams[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
    for (int i = 0; i < B; ++i) {
        const float a = 0.1F + 0.05F * static_cast<float>((i * 3) % 7);
        const float b = 0.15F + 0.04F * static_cast<float>((i * 5 + 1) % 6);
        const float c = 0.20F + 0.03F * static_cast<float>((i * 2 + 2) % 5);
        const float d = 0.12F + 0.06F * static_cast<float>((i + 3) % 4);
        const float s = a + b + c + d;
        const auto iu = static_cast<std::size_t>(i);
        h_prk4[iu * 4U + 0U] = a / s;
        h_prk4[iu * 4U + 1U] = b / s;
        h_prk4[iu * 4U + 2U] = c / s;
        h_prk4[iu * 4U + 3U] = d / s;
        h_lam[iu] = kLams[i % 5];
    }

    float *d_prk4 = nullptr, *d_lam = nullptr, *d_vout = nullptr;
    ASSERT_EQ(cudaMalloc(&d_prk4, h_prk4.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lam, h_lam.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_vout, static_cast<std::size_t>(B) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_prk4, h_prk4.data(), h_prk4.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_lam, h_lam.data(), h_lam.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    std::vector<float> h_vout(static_cast<std::size_t>(B), 0.0F);
    auto check_mode = [&](V72UtilityMode mode, bool use_lane_lam) {
        launch_v72_compute_v_state_from_rk4(
            B,
            d_prk4,
            use_lane_lam ? d_lam : nullptr,
            mode,
            8.5F,
            d_vout,
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(
                h_vout.data(),
                d_vout,
                static_cast<std::size_t>(B) * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int i = 0; i < B; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const V72PayoffVec pv = use_lane_lam
                ? V72PayoffVec{{1.0F, 0.5F, 0.0F, -(h_lam[iu] / 6.0F)}}
                : v72_payoff_vec(mode, 8.5F);
            const float expected = h_prk4[iu * 4U + 0U] * pv.u[0] + h_prk4[iu * 4U + 1U] * pv.u[1] +
                h_prk4[iu * 4U + 2U] * pv.u[2] + h_prk4[iu * 4U + 3U] * pv.u[3];
            EXPECT_NEAR(h_vout[iu], expected, 1.0e-6F) << "i=" << i;
        }
    };

    check_mode(V72UtilityMode::ArenaPlackettLuce, false);
    check_mode(V72UtilityMode::TenhouUma, false);
    check_mode(V72UtilityMode::TenhouUma, true);

    static_cast<void>(cudaFree(d_prk4));
    static_cast<void>(cudaFree(d_lam));
    static_cast<void>(cudaFree(d_vout));
}

TEST(V72Rl, CandTargetStopGradBlocksScorerGrad) {
    using namespace hydra3::v72;
    V72ModelConfig acfg = v72_actor_4m_config();
    acfg.enable_event_gru = false;
    acfg.enable_cand_target = true;

    V72ModelParams actor;
    actor.allocate_and_init(acfg, 74101ULL, false);
    ASSERT_NE(actor.f32.w_cand_target, nullptr);
    ASSERT_NE(actor.grad.w_cand_target, nullptr);
    ASSERT_NE(actor.grad.w_scorer_mid, nullptr);
    ASSERT_NE(actor.grad.w_tile_prim, nullptr);

    // Seed non-zero weights on w_cand_target so stop_grad=false yields non-zero scorer grads.
    const std::size_t w_sz = static_cast<std::size_t>(acfg.width);
    const std::size_t ct_numel = static_cast<std::size_t>(kV73CandTargetDim) * w_sz;
    std::vector<float> h_wct(ct_numel, 0.0F);
    for (std::size_t i = 0U; i < ct_numel; ++i) {
        h_wct[i] = ((i & 1U) == 0U) ? 0.25F : -0.20F;
    }
    ASSERT_EQ(
        cudaMemcpy(
            actor.f32.w_cand_target,
            h_wct.data(),
            ct_numel * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    actor.sync_bf16_from_f32(nullptr);

    constexpr int B = 4;
    constexpr int kLc = 3;
    constexpr int TC = B * kLc;
    V72ModelWorkspace ws;
    ws.allocate(acfg, B, TC, false);

    std::mt19937 rng(74102U);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    std::vector<__nv_bfloat16> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PublicWireFloats)
    );
    std::vector<__nv_bfloat16> h_ext(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72SeqLen * kV73TokExtCols)
    );
    std::vector<__nv_bfloat16> h_cf(
        static_cast<std::size_t>(TC) * static_cast<std::size_t>(kV73CandFeatCols)
    );
    for (auto& x : h_tok) {
        x = __float2bfloat16(nd(rng));
    }
    for (auto& x : h_ext) {
        x = __float2bfloat16(nd(rng));
    }
    for (auto& x : h_cf) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<U32> h_off(B, 0U);
    std::vector<std::uint8_t> h_lc(B, static_cast<std::uint8_t>(kLc));
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(TC) * 16U, -1);
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<U32>(b * kLc);
        for (int k = 0; k < kLc; ++k) {
            std::int8_t* row = h_desc.data() + static_cast<std::size_t>(b * kLc + k) * 16U;
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % 13);
            row[2] = static_cast<std::int8_t>(k % 4);
            row[3] = static_cast<std::int8_t>((b * 5 + k) % 34);
            row[4] = static_cast<std::int8_t>(k & 1);
            row[7] = static_cast<std::int8_t>((k * 3) % 34);
            row[11] = 0;
        }
    }
    std::vector<float> h_ct_tgt(
        static_cast<std::size_t>(TC) * static_cast<std::size_t>(kV73CandTargetDim),
        0.0F
    );
    for (int c = 0; c < TC; ++c) {
        const auto cu = static_cast<std::size_t>(c);
        h_ct_tgt[cu * 4U + 0U] = ((c & 1) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 2U] = ((c % 4) == 1) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 3U] = 0.5F * static_cast<float>((c % 5) - 2);
    }
    std::vector<float> h_ct_mask(static_cast<std::size_t>(TC), 1.0F);

    __nv_bfloat16 *d_tok = nullptr, *d_ext = nullptr, *d_cf = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_ct_tgt = nullptr, *d_ct_mask = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ext, h_ext.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cf, h_cf.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ct_tgt, h_ct_tgt.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ct_mask, h_ct_mask.size() * sizeof(float)), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(
            d_tok,
            h_tok.data(),
            h_tok.size() * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_ext,
            h_ext.data(),
            h_ext.size() * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_cf, h_cf.data(), h_cf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_ct_tgt,
            h_ct_tgt.data(),
            h_ct_tgt.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_ct_mask,
            h_ct_mask.data(),
            h_ct_mask.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );

    auto l2_norm_dev = [](const float* d_ptr, std::size_t n) -> float {
        std::vector<float> h(n, 0.0F);
        EXPECT_EQ(
            cudaMemcpy(h.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double s = 0.0;
        for (float v : h) {
            EXPECT_TRUE(std::isfinite(v));
            s += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(s));
    };

    auto run_pass = [&](bool stop_grad, float& ct_norm, float& mid_norm, float& prim_norm) {
        actor.zero_grad(nullptr);
        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = d_tok;
        fin.tok_ext_bf16 = d_ext;
        fin.cand_feat_bf16 = d_cf;
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        fin.skip_value_head = true;
        fin.skip_belief_heads = true;
        V72ForwardOutput fout{};
        v72_model_forward(actor, ws, fin, fout, true, nullptr);

        V72LossTargets tgt{};
        tgt.cand_target_targets = d_ct_tgt;
        tgt.cand_target_mask = d_ct_mask;
        tgt.cand_target_weight = 1.0F;
        tgt.cand_target_stop_grad = stop_grad;
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        v72_model_backward_and_loss(actor, ws, fin, tgt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ct_norm = l2_norm_dev(actor.grad.w_cand_target, ct_numel);
        mid_norm = l2_norm_dev(actor.grad.w_scorer_mid, w_sz * w_sz);
        prim_norm = l2_norm_dev(actor.grad.w_tile_prim, w_sz * w_sz);
    };

    float ct_no_sg = 0.0F, mid_no_sg = 0.0F, prim_no_sg = 0.0F;
    run_pass(false, ct_no_sg, mid_no_sg, prim_no_sg);
    EXPECT_GT(ct_no_sg, 1.0e-6F);
    EXPECT_GT(mid_no_sg, 1.0e-6F);
    EXPECT_GT(prim_no_sg, 1.0e-6F);

    float ct_sg = 0.0F, mid_sg = 0.0F, prim_sg = 0.0F;
    run_pass(true, ct_sg, mid_sg, prim_sg);
    EXPECT_GT(ct_sg, 1.0e-6F);
    EXPECT_NEAR(ct_sg, ct_no_sg, 1.0e-5F);
    EXPECT_FLOAT_EQ(mid_sg, 0.0F);
    EXPECT_FLOAT_EQ(prim_sg, 0.0F);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_ext));
    static_cast<void>(cudaFree(d_cf));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_ct_tgt));
    static_cast<void>(cudaFree(d_ct_mask));
}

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

    auto read_u32 = [](const U32* p) {
        U32 v = 0U;
        EXPECT_EQ(cudaMemcpy(&v, p, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
        return v;
    };
    auto read_i32 = [](const int* p) {
        int v = 0;
        EXPECT_EQ(cudaMemcpy(&v, p, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
        return v;
    };

    const U32 w_leg = read_u32(ring_leg.d_write_cursor);
    const U32 w_bat = read_u32(ring_bat.d_write_cursor);
    const U32 c_leg = read_u32(ring_leg.d_calib_cursor);
    const U32 c_bat = read_u32(ring_bat.d_calib_cursor);
    EXPECT_GT(w_leg, 20U);
    EXPECT_GT(c_leg, 4U);
    EXPECT_EQ(w_bat, w_leg);
    EXPECT_EQ(c_bat, c_leg);
    EXPECT_EQ(read_u32(ring_bat.d_gen_verified), read_u32(ring_leg.d_gen_verified));
    EXPECT_EQ(read_u32(ring_leg.d_pend_overflow), 0U);
    EXPECT_EQ(read_u32(ring_bat.d_pend_overflow), 0U);
    EXPECT_EQ(read_i32(ring_bat.d_train_free_top), read_i32(ring_leg.d_train_free_top));
    EXPECT_EQ(read_i32(ring_bat.d_calib_free_top), read_i32(ring_leg.d_calib_free_top));

    struct RingRow {
        std::uint16_t key0 = 0U;
        std::uint16_t key1 = 0U;
        std::vector<std::uint16_t> tok;
        std::vector<std::uint16_t> ext;
        std::vector<U32> ev;
        std::int32_t evl = 0;
        std::vector<std::int8_t> desc;
        std::vector<std::uint16_t> cf;
        std::vector<std::uint8_t> rk4;
        float hero_u = 0.0F;
        float lam = 0.0F;
    };

    auto dump_ring = [&](const V72TerminalCriticRing& r, bool is_calib, U32 count) {
        const std::size_t n = std::min<std::size_t>(
            static_cast<std::size_t>(count),
            static_cast<std::size_t>(is_calib ? r.calib_cap : r.cap)
        );
        std::vector<std::uint16_t> tok(n * static_cast<std::size_t>(kPrivF));
        std::vector<std::uint16_t> ext(n * static_cast<std::size_t>(kExtF));
        std::vector<U32> ev(n * static_cast<std::size_t>(kMaxEv));
        std::vector<std::int32_t> evl(n);
        std::vector<std::int8_t> desc(n * 16U);
        std::vector<std::uint16_t> cf(n * static_cast<std::size_t>(kCfF));
        std::vector<std::uint8_t> rk4(n * 4U);
        std::vector<float> hu(n), lm(n);
        EXPECT_EQ(
            cudaMemcpy(
                tok.data(),
                is_calib ? r.calib_tok_priv : r.ring_tok_priv,
                tok.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                ext.data(),
                is_calib ? r.calib_tok_ext : r.ring_tok_ext,
                ext.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                ev.data(),
                is_calib ? r.calib_events : r.ring_events,
                ev.size() * sizeof(U32),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                evl.data(),
                is_calib ? r.calib_event_lens : r.ring_event_lens,
                evl.size() * sizeof(std::int32_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                desc.data(),
                is_calib ? r.calib_desc16 : r.ring_desc16,
                desc.size(),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                cf.data(),
                is_calib ? r.calib_cand_feat16 : r.ring_cand_feat16,
                cf.size() * sizeof(std::uint16_t),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                rk4.data(),
                is_calib ? r.calib_rank4_rel : r.ring_rank4_rel,
                rk4.size(),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                hu.data(),
                is_calib ? r.calib_hero_u : r.ring_hero_u,
                hu.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(
                lm.data(),
                is_calib ? r.calib_lambda : r.ring_lambda,
                lm.size() * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        std::vector<RingRow> rows(n);
        for (std::size_t i = 0U; i < n; ++i) {
            rows[i].tok.assign(
                tok.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kPrivF)),
                tok.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kPrivF))
            );
            rows[i].key0 = rows[i].tok[0];
            rows[i].key1 = rows[i].tok[1];
            rows[i].ext.assign(
                ext.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kExtF)),
                ext.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kExtF))
            );
            rows[i].ev.assign(
                ev.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kMaxEv)),
                ev.begin() +
                    static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kMaxEv))
            );
            rows[i].evl = evl[i];
            rows[i].desc.assign(
                desc.begin() + static_cast<std::ptrdiff_t>(i * 16U),
                desc.begin() + static_cast<std::ptrdiff_t>((i + 1U) * 16U)
            );
            rows[i].cf.assign(
                cf.begin() + static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(kCfF)),
                cf.begin() + static_cast<std::ptrdiff_t>((i + 1U) * static_cast<std::size_t>(kCfF))
            );
            rows[i].rk4.assign(
                rk4.begin() + static_cast<std::ptrdiff_t>(i * 4U),
                rk4.begin() + static_cast<std::ptrdiff_t>((i + 1U) * 4U)
            );
            rows[i].hero_u = hu[i];
            rows[i].lam = lm[i];
        }
        std::sort(rows.begin(), rows.end(), [](const RingRow& a, const RingRow& b) {
            return std::tie(a.key0, a.key1) < std::tie(b.key0, b.key1);
        });
        return rows;
    };

    auto check_rows = [](const std::vector<RingRow>& leg, const std::vector<RingRow>& bat) {
        ASSERT_EQ(bat.size(), leg.size());
        for (std::size_t i = 0U; i < leg.size(); ++i) {
            EXPECT_EQ(bat[i].tok, leg[i].tok) << "tok mismatch row " << i;
            EXPECT_EQ(bat[i].ext, leg[i].ext) << "ext mismatch row " << i;
            EXPECT_EQ(bat[i].ev, leg[i].ev) << "ev mismatch row " << i;
            EXPECT_EQ(bat[i].evl, leg[i].evl) << "evl mismatch row " << i;
            EXPECT_EQ(bat[i].desc, leg[i].desc) << "desc mismatch row " << i;
            EXPECT_EQ(bat[i].cf, leg[i].cf) << "cf mismatch row " << i;
            EXPECT_EQ(bat[i].rk4, leg[i].rk4) << "rk4 mismatch row " << i;
            EXPECT_FLOAT_EQ(bat[i].hero_u, leg[i].hero_u) << "hero_u mismatch row " << i;
            EXPECT_FLOAT_EQ(bat[i].lam, leg[i].lam) << "lam mismatch row " << i;
        }
    };

    // Only compare full multiset if ring did not wrap (< cap); guaranteed for kRingCap=128 here.
    ASSERT_LE(w_leg, static_cast<U32>(ring_leg.cap));
    ASSERT_LE(c_leg, static_cast<U32>(ring_leg.calib_cap));
    check_rows(dump_ring(ring_leg, false, w_leg), dump_ring(ring_bat, false, w_bat));
    check_rows(dump_ring(ring_leg, true, c_leg), dump_ring(ring_bat, true, c_bat));

    // Also verify surviving per-lane pending lists match bit-for-bit after Gen 2!
    // Copy only live linked-list nodes (avoid reading unallocated pend slots under initcheck).
    auto dump_lane_pend_keys = [&](const V72TerminalCriticRing& r) {
        std::vector<int> head(static_cast<std::size_t>(kB), -1);
        std::vector<int> next(static_cast<std::size_t>(r.pend_cap), -1);
        EXPECT_EQ(
            cudaMemcpy(head.data(), r.pend_head, head.size() * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(next.data(), r.pend_next, next.size() * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        std::vector<std::vector<std::tuple<std::uint16_t, std::uint16_t, std::uint8_t>>> out(
            static_cast<std::size_t>(kB)
        );
        for (int g = 0; g < kB; ++g) {
            auto& v = out[static_cast<std::size_t>(g)];
            int guard = 0;
            for (int cur = head[static_cast<std::size_t>(g)];
                 cur >= 0 && cur < r.pend_cap && guard < r.pend_cap;
                 cur = next[static_cast<std::size_t>(cur)], ++guard) {
                std::uint16_t keys2[2]{0U, 0U};
                std::uint8_t seat_v = 0U;
                const std::size_t off =
                    static_cast<std::size_t>(cur) * static_cast<std::size_t>(kPrivF);
                EXPECT_EQ(
                    cudaMemcpy(
                        keys2,
                        r.pend_tok_priv + off,
                        2U * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                EXPECT_EQ(
                    cudaMemcpy(
                        &seat_v,
                        r.pend_seat + static_cast<std::size_t>(cur),
                        sizeof(std::uint8_t),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                v.emplace_back(keys2[0], keys2[1], seat_v);
            }
            std::sort(v.begin(), v.end());
        }
        return out;
    };
    EXPECT_EQ(dump_lane_pend_keys(ring_bat), dump_lane_pend_keys(ring_leg));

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

TEST(V72Rl, LeagueSlicePackAndActiveStartBitExact) {
    using namespace hydra3::v72;

    // 1. Verify trailing-slice table geometry for 80/10/10 (205 non-self -> slice [768, 1024))
    //    and 75/12.5/12.5 (256 non-self -> slice [768, 1024)), plus small B=16 -> slice_start=0.
    const auto osm80 = v72_build_league_seat_table(1024, 1, {0U}, true, 0.10F, 74123ULL, 0.80F);
    EXPECT_EQ(v72_league_active_slice_start(osm80, 1024), 768);
    int n_self = 0, n_3v1 = 0, n_2v2 = 0, n_1v3 = 0;
    for (int g = 0; g < 1024; ++g) {
        int opp_s = 0;
        for (int s = 0; s < 4; ++s) {
            const std::uint8_t m =
                osm80[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s)];
            if (g < 768) {
                EXPECT_EQ(m, 255U) << "lane " << g << " seat " << s << " must be pure __self__";
            }
            if (m != 255U) {
                ++opp_s;
            }
        }
        if (opp_s == 0) {
            ++n_self;
        } else if (opp_s == 1) {
            ++n_3v1;
        } else if (opp_s == 2) {
            ++n_2v2;
        } else if (opp_s == 3) {
            ++n_1v3;
        }
    }
    EXPECT_EQ(n_self, 819);
    EXPECT_EQ(n_3v1, 103);
    EXPECT_EQ(n_2v2, 0);
    EXPECT_EQ(n_1v3, 102);

    const auto osm75 = v72_build_league_seat_table(1024, 1, {0U}, true, 0.125F, 74124ULL, 0.75F);
    EXPECT_EQ(v72_league_active_slice_start(osm75, 1024), 768);
    const auto osm16 = v72_build_league_seat_table(16, 1, {0U}, true, 0.10F, 74125ULL, 0.80F);
    EXPECT_EQ(v72_league_active_slice_start(osm16, 16), 0);

    // 2. Verify GPU candidate packer bit-exactness with non-monotonic permuted input offsets
    //    (matching early_compact_desc_evlen_kernel's atomicAdd order), including lc == 0 lanes.
    constexpr int kB = 1024;
    constexpr int kSliceStart = 768;
    constexpr int kSliceLen = 256;
    constexpr int kCfCols = kV73CandFeatCols;

    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(kB), 0U);
    std::vector<int> perm(static_cast<std::size_t>(kB), 0);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(74901U);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<U32> h_off(static_cast<std::size_t>(kB), 0U);
    U32 cur_off = 0U;
    U32 expected_tc_opp = 0U;
    for (int idx = 0; idx < kB; ++idx) {
        const int g = perm[static_cast<std::size_t>(idx)];
        const std::uint8_t lc =
            ((g % 19) == 0) ? 0U : static_cast<std::uint8_t>(1 + ((g * 7) % 14));
        h_lc[static_cast<std::size_t>(g)] = lc;
        h_off[static_cast<std::size_t>(g)] = cur_off;
        cur_off += static_cast<U32>(lc);
        if (g >= kSliceStart) {
            expected_tc_opp += static_cast<U32>(lc);
        }
    }
    const U32 total_cands = cur_off;
    const U32 opp_cap_cands = expected_tc_opp + 64U;

    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(total_cands) * 16U, 0);
    std::vector<std::uint16_t> h_cf(
        static_cast<std::size_t>(total_cands) * static_cast<std::size_t>(kCfCols),
        0U
    );
    for (U32 c = 0U; c < total_cands; ++c) {
        const U32 tag = c * 2654435761U;
        for (int k = 0; k < 16; ++k) {
            h_desc[static_cast<std::size_t>(c) * 16U + static_cast<std::size_t>(k)] =
                static_cast<std::int8_t>(((tag >> (k & 15)) + static_cast<U32>(k * 5)) & 0x7FU);
        }
        for (int k = 0; k < kCfCols; ++k) {
            h_cf
                [static_cast<std::size_t>(c) * static_cast<std::size_t>(kCfCols) +
                 static_cast<std::size_t>(k)] =
                    static_cast<std::uint16_t>((tag + static_cast<U32>(k * 17)) & 0x7FFFU);
        }
    }

    std::int8_t *d_desc_in = nullptr, *d_desc_out = nullptr;
    std::uint16_t *d_cf_in = nullptr, *d_cf_out = nullptr;
    U32 *d_off_in = nullptr, *d_off_out = nullptr, *d_tc_opp = nullptr;
    std::uint8_t* d_lc_in = nullptr;
    ASSERT_EQ(cudaMalloc(&d_desc_in, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cf_in, h_cf.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off_in, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc_in, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc_out, static_cast<std::size_t>(opp_cap_cands) * 16U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(
            &d_cf_out,
            static_cast<std::size_t>(opp_cap_cands) * static_cast<std::size_t>(kCfCols) *
                sizeof(std::uint16_t)
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_off_out, static_cast<std::size_t>(kSliceLen) * sizeof(U32)),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_tc_opp, sizeof(U32)), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(d_desc_in, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_cf_in,
            h_cf.data(),
            h_cf.size() * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off_in, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc_in, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    RlLeagueSlicePackArgs pa{};
    pa.desc_compact_in = d_desc_in;
    pa.cand_feat_in = d_cf_in;
    pa.offsets_in = d_off_in;
    pa.lc_in = d_lc_in;
    pa.opp_desc_out = d_desc_out;
    pa.opp_cand_feat_out = d_cf_out;
    pa.opp_offsets_out = d_off_out;
    pa.d_tc_opp_out = d_tc_opp;
    pa.slice_start = kSliceStart;
    pa.slice_len = kSliceLen;
    pa.opp_cap_cands = opp_cap_cands;
    launch_v72_league_slice_pack_cands(pa, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    U32 h_tc_opp = 0U;
    std::vector<U32> h_off_out(static_cast<std::size_t>(kSliceLen), 0U);
    ASSERT_EQ(cudaMemcpy(&h_tc_opp, d_tc_opp, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(h_tc_opp, expected_tc_opp);
    ASSERT_EQ(
        cudaMemcpy(
            h_off_out.data(),
            d_off_out,
            h_off_out.size() * sizeof(U32),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    std::vector<std::int8_t> h_desc_out(static_cast<std::size_t>(h_tc_opp) * 16U, 0);
    std::vector<std::uint16_t> h_cf_out(
        static_cast<std::size_t>(h_tc_opp) * static_cast<std::size_t>(kCfCols),
        0U
    );
    ASSERT_EQ(
        cudaMemcpy(h_desc_out.data(), d_desc_out, h_desc_out.size(), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_cf_out.data(),
            d_cf_out,
            h_cf_out.size() * sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    std::vector<std::uint8_t> covered(static_cast<std::size_t>(h_tc_opp), 0U);
    for (int sg = 0; sg < kSliceLen; ++sg) {
        const int g = kSliceStart + sg;
        const U32 lc = static_cast<U32>(h_lc[static_cast<std::size_t>(g)]);
        const U32 s0 = h_off[static_cast<std::size_t>(g)];
        const U32 d0 = h_off_out[static_cast<std::size_t>(sg)];
        for (U32 a = 0U; a < lc; ++a) {
            ASSERT_LT(d0 + a, h_tc_opp);
            EXPECT_EQ(covered[static_cast<std::size_t>(d0 + a)], 0U);
            covered[static_cast<std::size_t>(d0 + a)] = 1U;
            for (int k = 0; k < 16; ++k) {
                EXPECT_EQ(
                    h_desc_out
                        [static_cast<std::size_t>(d0 + a) * 16U + static_cast<std::size_t>(k)],
                    h_desc[static_cast<std::size_t>(s0 + a) * 16U + static_cast<std::size_t>(k)]
                );
            }
            for (int k = 0; k < kCfCols; ++k) {
                EXPECT_EQ(
                    h_cf_out
                        [static_cast<std::size_t>(d0 + a) * static_cast<std::size_t>(kCfCols) +
                         static_cast<std::size_t>(k)],
                    h_cf
                        [static_cast<std::size_t>(s0 + a) * static_cast<std::size_t>(kCfCols) +
                         static_cast<std::size_t>(k)]
                );
            }
        }
    }
    for (std::uint8_t v : covered) {
        EXPECT_EQ(v, 1U);
    }

    static_cast<void>(cudaFree(d_desc_in));
    static_cast<void>(cudaFree(d_cf_in));
    static_cast<void>(cudaFree(d_off_in));
    static_cast<void>(cudaFree(d_lc_in));
    static_cast<void>(cudaFree(d_desc_out));
    static_cast<void>(cudaFree(d_cf_out));
    static_cast<void>(cudaFree(d_off_out));
    static_cast<void>(cudaFree(d_tc_opp));
}

}  // namespace
