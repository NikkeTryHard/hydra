#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, WaveH6HopperKernelsParity) {
    // 1. AttnRes Fwd + Bwd with alpha_src_major=true and rstd_bank=nullptr vs standard layout
    {
        constexpr int kR = 73;
        constexpr int kW = 512;
        constexpr int kQ = 5;
        constexpr float kEps = 1.0e-6F;
        const Sz n_rw = static_cast<Sz>(kR) * kW;
        const auto h_vb = to_bf16(rand_f32(static_cast<Sz>(kQ) * n_rw, 1601U, -1.0F, 1.0F));
        const auto h_q = rand_f32(static_cast<Sz>(kQ) * kW, 1602U, -0.5F, 0.5F);
        const auto h_g = rand_f32(kW, 1603U, 0.5F, 1.5F);
        const auto h_dy = to_bf16(rand_f32(static_cast<Sz>(kQ) * n_rw, 1604U, -0.5F, 0.5F));
        const auto h_mda = rand_f32(static_cast<Sz>(kQ) * kR, 1605U, -0.3F, 0.3F);
        const auto h_px = to_bf16(rand_f32(n_rw, 1606U, -1.0F, 1.0F));
        const auto h_pg = rand_f32(kW, 1607U, 0.5F, 1.5F);
        const auto h_prs = rand_f32(kR, 1608U, 0.5F, 1.5F);

        DevBuf<__nv_bfloat16> d_vb(static_cast<Sz>(kQ) * n_rw), d_dy(static_cast<Sz>(kQ) * n_rw),
            d_px(n_rw);
        DevBuf<float> d_q(static_cast<Sz>(kQ) * kW), d_g(kW), d_mda(static_cast<Sz>(kQ) * kR),
            d_pg(kW), d_prs(kR);
        d_vb.upload(h_vb);
        d_q.upload(h_q);
        d_g.upload(h_g);
        d_dy.upload(h_dy);
        d_mda.upload(h_mda);
        d_px.upload(h_px);
        d_pg.upload(h_pg);
        d_prs.upload(h_prs);

        const Sz n_ab = static_cast<Sz>(kQ) * kR * kQ;
        DevBuf<float> d_ab_ref(n_ab), d_rb_ref(n_ab), d_ab_sm(n_ab);
        DevBuf<__nv_bfloat16> d_x_ref(n_rw), d_ln_ref(n_rw), d_x_sm(n_rw), d_ln_sm(n_rw);
        DevBuf<float> d_lrs_ref(kR), d_lrs_sm(kR);
        d_ab_ref.zero();
        d_rb_ref.zero();
        d_ab_sm.zero();
        for (int s = 0; s < kQ; ++s) {
            const vk::SublayerAttnResConfig fc{kR, kW, s + 1, kQ, kEps};
            const Sz off_q = static_cast<Sz>(s) * kW;
            const Sz off_a = static_cast<Sz>(s) * kR * kQ;
            vk::AttnResRmsNormBf16G4FwdViews vr{
                d_vb.ptr,
                d_q.ptr + off_q,
                d_g.ptr,
                nullptr,
                nullptr,
                d_ln_ref.ptr,
                d_lrs_ref.ptr,
                d_ab_ref.ptr + off_a,
                d_rb_ref.ptr + off_a,
                d_x_ref.ptr,
                false
            };
            vk::AttnResRmsNormBf16G4FwdViews vs{
                d_vb.ptr,
                d_q.ptr + off_q,
                d_g.ptr,
                nullptr,
                nullptr,
                d_ln_sm.ptr,
                d_lrs_sm.ptr,
                d_ab_sm.ptr + off_a,
                nullptr,
                d_x_sm.ptr,
                true
            };
            EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fc, vr, 0, nullptr));
            EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fc, vs, 0, nullptr));
        }

        DevBuf<__nv_bfloat16> d_dx_ref(n_rw), d_dx_sm(n_rw);
        DevBuf<__nv_bfloat16> d_cf_ref(static_cast<Sz>(kQ) * kR), d_cf_sm(static_cast<Sz>(kQ) * kR);
        DevBuf<float> d_dg_ref(kW), d_dg_sm(kW);
        d_dg_ref.zero();
        d_dg_sm.zero();
        d_cf_ref.zero();
        d_cf_sm.zero();
        const vk::SublayerAttnResConfig bc{kR, kW, kQ, kQ, kEps};
        for (int sk = 0; sk < kQ; ++sk) {
            vk::AttnResPullPostNormBf16G4BwdViews br{
                d_vb.ptr,
                d_q.ptr,
                d_dy.ptr,
                d_ab_ref.ptr,
                d_rb_ref.ptr,
                d_mda.ptr,
                nullptr,
                sk,
                kQ,
                nullptr,
                d_pg.ptr,
                d_prs.ptr,
                nullptr,
                d_dx_ref.ptr,
                d_dg_ref.ptr,
                d_px.ptr,
                d_cf_ref.ptr,
                false
            };
            vk::AttnResPullPostNormBf16G4BwdViews bs{
                d_vb.ptr,
                d_q.ptr,
                d_dy.ptr,
                d_ab_sm.ptr,
                nullptr,
                d_mda.ptr,
                nullptr,
                sk,
                kQ,
                nullptr,
                d_pg.ptr,
                d_prs.ptr,
                nullptr,
                d_dx_sm.ptr,
                d_dg_sm.ptr,
                d_px.ptr,
                d_cf_sm.ptr,
                true
            };
            EXPECT_TRUE(
                vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(bc, br, kQ, 0, nullptr)
            );
            EXPECT_TRUE(
                vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(bc, bs, kQ, 0, nullptr)
            );
        }
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 attnres sync");
        EXPECT_LE(
            max_abs_diff(from_bf16(d_ln_ref.download()), from_bf16(d_ln_sm.download())),
            1e-4F
        );
        EXPECT_LE(
            max_abs_diff(from_bf16(d_dx_ref.download()), from_bf16(d_dx_sm.download())),
            1e-4F
        );
        EXPECT_LE(
            max_abs_diff(from_bf16(d_cf_ref.download()), from_bf16(d_cf_sm.download())),
            1e-4F
        );
        EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_sm.download()), 1e-3F);
    }

    // 2. Mixed-dtype RMSNorm Bwd (<true,false> and <false,false>) + FP32 GELU Bwd vs G4
    {
        constexpr int kR = 131;
        constexpr int kW = 512;
        const Sz n = static_cast<Sz>(kR) * kW;
        const auto h_x = rand_f32(n, 1611U, -1.5F, 1.5F);
        const auto h_xb = to_bf16(h_x);
        const auto h_dy = rand_f32(n, 1612U, -0.5F, 0.5F);
        const auto h_g = rand_f32(kW, 1613U, 0.5F, 1.5F);
        const auto h_b = rand_f32(kW, 1614U, -0.2F, 0.2F);
        std::vector<float> h_rs(kR, 1.0F);
        for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float v = h_x[r * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(v) * v;
            }
            h_rs[r] = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
        }
        DevBuf<float> d_x(n), d_dy(n), d_g(kW), d_b(kW), d_rs(kR);
        DevBuf<__nv_bfloat16> d_xb(n);
        d_x.upload(h_x);
        d_xb.upload(h_xb);
        d_dy.upload(h_dy);
        d_g.upload(h_g);
        d_b.upload(h_b);
        d_rs.upload(h_rs);

        DevBuf<float> d_dx_r(n), d_dx_h(n), d_dg_r(kW), d_dg_h(kW), d_db_r(kW), d_db_h(kW);
        DevBuf<__nv_bfloat16> d_dxb_r(n), d_dxb_h(n);
        d_dg_r.zero();
        d_dg_h.zero();
        d_db_r.zero();
        d_db_h.zero();

        const vk::RmsNormConfig rc{kR, kW, 1.0e-6F, false};
        vk::launch_v71_rmsnorm_bwd_bf16_g4(
            rc,
            {d_x.ptr,
             d_g.ptr,
             d_rs.ptr,
             d_dy.ptr,
             d_dx_r.ptr,
             d_dxb_r.ptr,
             d_dg_r.ptr,
             nullptr,
             nullptr,
             nullptr},
            nullptr
        );
        EXPECT_TRUE(
            vk::try_launch_v71_rmsnorm_bwd_bf16_h100(
                rc,
                {d_x.ptr,
                 d_g.ptr,
                 d_rs.ptr,
                 d_dy.ptr,
                 d_dx_h.ptr,
                 d_dxb_h.ptr,
                 d_dg_h.ptr,
                 nullptr,
                 nullptr,
                 nullptr},
                nullptr
            )
        );
        DevBuf<float> d_gdx_r(n), d_gdx_h(n);
        DevBuf<__nv_bfloat16> d_gdxb_r(n), d_gdxb_h(n);
        const vk::GeluErffConfig gc{kR, kW, true};
        vk::launch_v71_gelu_erff_bwd_bf16_g4(
            gc,
            {d_x.ptr,
             d_b.ptr,
             d_gdx_r.ptr,
             d_gdxb_r.ptr,
             nullptr,
             d_dy.ptr,
             d_db_r.ptr,
             nullptr,
             nullptr,
             nullptr},
            nullptr
        );
        EXPECT_TRUE(
            vk::try_launch_v71_gelu_erff_bwd_bf16_h100(
                gc,
                {d_x.ptr,
                 d_b.ptr,
                 d_gdx_h.ptr,
                 d_gdxb_h.ptr,
                 nullptr,
                 d_dy.ptr,
                 d_db_h.ptr,
                 nullptr,
                 nullptr,
                 nullptr},
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 rms/gelu sync");
        EXPECT_LE(max_abs_diff(d_dx_r.download(), d_dx_h.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(d_dg_r.download(), d_dg_h.download()), 1e-3F);
        EXPECT_LE(max_abs_diff(d_gdx_r.download(), d_gdx_h.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(d_db_r.download(), d_db_h.download()), 1e-3F);
    }

    // 3. Cautious-AdamW meta_spans bit-exact parity vs per-element masks
    {
        constexpr Sz kN = 16387U;
        const auto h_p = rand_f32(kN, 1621U, -1.0F, 1.0F);
        const auto h_g = rand_f32(kN, 1622U, -0.5F, 0.5F);
        const auto h_m = rand_f32(kN, 1623U, -0.1F, 0.1F);
        const auto h_v = rand_f32(kN, 1624U, 0.01F, 0.2F);
        std::vector<std::uint8_t> h_wd(kN), h_grp(kN);
        std::vector<vk::AdamWMetaSpan> h_spans{
            {4096U, 1U, 0U, 0U},
            {9000U, 2U, 1U, 0U},
            {13001U, 0U, 2U, 0U},
            {static_cast<std::uint32_t>(kN), 1U, 2U, 0U},
        };
        std::uint32_t cur = 0U;
        for (const auto& sp : h_spans) {
            for (std::uint32_t i = cur; i < sp.end_elem; ++i) {
                h_wd[i] = sp.wd_mode;
                h_grp[i] = sp.lr_group;
            }
            cur = sp.end_elem;
        }
        DevBuf<float> d_p1(kN), d_p2(kN), d_g(kN), d_m1(kN), d_m2(kN), d_v1(kN), d_v2(kN),
            d_nsq(1U);
        DevBuf<__nv_bfloat16> d_pb1(kN), d_pb2(kN);
        DevBuf<std::uint8_t> d_wd(kN), d_grp(kN);
        DevBuf<std::uint32_t> d_nf(1U);
        DevBuf<vk::AdamWMetaSpan> d_sp(h_spans.size());
        d_p1.upload(h_p);
        d_p2.upload(h_p);
        d_g.upload(h_g);
        d_m1.upload(h_m);
        d_m2.upload(h_m);
        d_v1.upload(h_v);
        d_v2.upload(h_v);
        d_wd.upload(h_wd);
        d_grp.upload(h_grp);
        d_sp.upload(h_spans);
        d_nsq.upload({1.5F});
        d_nf.zero();

        vk::CautiousAdamWConfig ac{};
        ac.total_numel = kN;
        ac.step = 7U;
        ac.lr_enc = 3e-4F;
        ac.lr_scorer = 3e-4F;
        ac.lr_critic = 1e-4F;
        ac.weight_decay = 0.04F;
        ac.weight_decay_critic = 0.08F;
        ac.norm_wd = 0.01F;
        ac.cautious = true;
        ac.cautious_wd = false;
        ac.fair_cast_sr = true;
        const float bc1_inv = 1.0F / (1.0F - std::pow(ac.beta1, 7.0F));
        const float bc2_inv = 1.0F / (1.0F - std::pow(ac.beta2, 7.0F));

        vk::CautiousAdamWViews v_mask{
            d_p1.ptr,
            d_pb1.ptr,
            d_g.ptr,
            d_m1.ptr,
            d_v1.ptr,
            nullptr,
            d_wd.ptr,
            d_grp.ptr,
            d_nsq.ptr,
            d_nf.ptr,
            nullptr,
            0
        };
        vk::CautiousAdamWViews v_span{
            d_p2.ptr,
            d_pb2.ptr,
            d_g.ptr,
            d_m2.ptr,
            d_v2.ptr,
            nullptr,
            nullptr,
            nullptr,
            d_nsq.ptr,
            d_nf.ptr,
            d_sp.ptr,
            static_cast<int>(h_spans.size())
        };
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(ac, v_mask, bc1_inv, bc2_inv, nullptr)
        );
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(ac, v_span, bc1_inv, bc2_inv, nullptr)
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 adamw sync");
        EXPECT_EQ(d_p1.download(), d_p2.download());
        EXPECT_EQ(d_m1.download(), d_m2.download());
        EXPECT_EQ(d_v1.download(), d_v2.download());
    }

    // 4. Belief Bilinear Fwd + Scorer SoftCap Bwd + Fused Stem/Scorer Norm vs exact CPU refs
    {
        constexpr int kB = 6;
        constexpr int kR = 128;
        const auto h_b1t = rand_f32(static_cast<Sz>(kB) * 34U * kR, 1631U, -0.5F, 0.5F);
        const auto h_b1s = rand_f32(static_cast<Sz>(kB) * 4U * kR, 1632U, -0.5F, 0.5F);
        const auto h_b1b = rand_f32(4U, 1633U, -0.2F, 0.2F);
        const auto h_b2t = rand_f32(static_cast<Sz>(kB) * 34U * kR, 1634U, -0.5F, 0.5F);
        const auto h_b2s = rand_f32(static_cast<Sz>(kB) * 3U * kR, 1635U, -0.5F, 0.5F);
        const auto h_b2b = rand_f32(1U, 1636U, -0.2F, 0.2F);
        DevBuf<float> d_b1t(h_b1t.size()), d_b1s(h_b1s.size()), d_b1b(4U), d_b2t(h_b2t.size()),
            d_b2s(h_b2s.size()), d_b2b(1U);
        DevBuf<float> d_b1o(static_cast<Sz>(kB) * 34U * 4U), d_b2o(static_cast<Sz>(kB) * 3U * 34U);
        d_b1t.upload(h_b1t);
        d_b1s.upload(h_b1s);
        d_b1b.upload(h_b1b);
        d_b2t.upload(h_b2t);
        d_b2s.upload(h_b2s);
        d_b2b.upload(h_b2b);
        d_b1o.zero();
        d_b2o.zero();
        EXPECT_TRUE(
            vk::try_launch_v71_belief_bilinear_fwd_h100(
                {kB, kR},
                {d_b1t.ptr,
                 d_b1s.ptr,
                 d_b1b.ptr,
                 d_b2t.ptr,
                 d_b2s.ptr,
                 d_b2b.ptr,
                 d_b1o.ptr,
                 d_b2o.ptr},
                nullptr
            )
        );

        constexpr int kCap = 64;
        constexpr int kTot = 49;
        constexpr int kW = 512;
        constexpr float kSoftCap = 18.0F;
        const auto h_h1 = rand_f32(static_cast<Sz>(kCap) * kW, 1641U, -1.0F, 1.0F);
        const auto h_w3 = rand_f32(kW, 1642U, -0.5F, 0.5F);
        const auto h_dl = rand_f32(kCap, 1643U, -0.5F, 0.5F);
        std::vector<float> h_h1rs(kCap, 0.0F), h_z(kCap, 0.0F);
        for (Sz i = 0U; i < static_cast<Sz>(kTot); ++i) {
            double sq = 0.0, dot = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x = h_h1[i * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(x) * x;
                dot += static_cast<double>(x) * h_w3[c];
            }
            h_h1rs[i] = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            h_z[i] = static_cast<float>(dot) * h_h1rs[i];
        }
        DevBuf<float> d_h1(h_h1.size()), d_w3(kW), d_h1rs(kCap), d_z(kCap), d_dl(kCap);
        DevBuf<float> d_dh1(h_h1.size()), d_dw3(kW);
        d_h1.upload(h_h1);
        d_w3.upload(h_w3);
        d_h1rs.upload(h_h1rs);
        d_z.upload(h_z);
        d_dl.upload(h_dl);
        d_dh1.upload(std::vector<float>(h_h1.size(), 9.0F));
        d_dw3.zero();
        EXPECT_TRUE(
            vk::try_launch_v71_scorer_dot_softcap_bwd_h100(
                {kTot, kCap, kW, kSoftCap, 1.0e-6F},
                {d_h1.ptr, d_w3.ptr, d_h1rs.ptr, d_z.ptr, d_dl.ptr, d_dh1.ptr, d_dw3.ptr},
                nullptr
            )
        );

        // Stem fused roles + RMSNorm and Scorer fused add + RMSNorm
        constexpr int kT = 39;
        const Sz n_st = static_cast<Sz>(kB) * kT * kW;
        const auto h_st = rand_f32(n_st, 1651U, -1.0F, 1.0F);
        const auto h_rl = rand_f32(static_cast<Sz>(kT) * kW, 1652U, -0.3F, 0.3F);
        const auto h_sg = rand_f32(kW, 1653U, 0.5F, 1.5F);
        DevBuf<float> d_st(n_st), d_rl(h_rl.size()), d_sg(kW), d_srs(static_cast<Sz>(kB) * kT);
        DevBuf<__nv_bfloat16> d_v0(n_st);
        d_st.upload(h_st);
        d_rl.upload(h_rl);
        d_sg.upload(h_sg);
        EXPECT_TRUE(
            vk::try_launch_v71_stem_roles_rmsnorm_fwd_h100(
                {d_st.ptr, d_rl.ptr, d_sg.ptr, d_v0.ptr, d_srs.ptr, kB, kT, kW, 1.0e-6F},
                nullptr
            )
        );
        const auto h_sc_dst = rand_f32(static_cast<Sz>(kCap) * kW, 1654U, -1.0F, 1.0F);
        const auto h_sc_add = rand_f32(static_cast<Sz>(kCap) * kW, 1655U, -1.0F, 1.0F);
        DevBuf<float> d_sd(h_sc_dst.size()), d_sa(h_sc_add.size()), d_syf(h_sc_dst.size()),
            d_scrs(kCap);
        DevBuf<__nv_bfloat16> d_syb(h_sc_dst.size());
        d_sd.upload(h_sc_dst);
        d_sa.upload(h_sc_add);
        EXPECT_TRUE(
            vk::try_launch_v71_scorer_add_rmsnorm_fwd_h100(
                {d_sd.ptr, d_sa.ptr, d_sg.ptr, d_syf.ptr, d_syb.ptr, d_scrs.ptr, kCap, kW, 1.0e-6F},
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6 tail sync");

        const float inv_sr = 1.0F / std::sqrt(static_cast<float>(kR));
        const auto out_b1 = d_b1o.download();
        const auto out_b2 = d_b2o.download();
        for (Sz b = 0U; b < static_cast<Sz>(kB); ++b) {
            for (Sz t = 0U; t < 34U; ++t) {
                for (Sz s = 0U; s < 4U; ++s) {
                    float acc = 0.0F;
                    for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
                        acc += h_b1t[(b * 34U + t) * static_cast<Sz>(kR) + r] *
                            h_b1s[(b * 4U + s) * static_cast<Sz>(kR) + r];
                    }
                    EXPECT_NEAR(out_b1[(b * 34U + t) * 4U + s], acc * inv_sr + h_b1b[s], 1e-4F);
                }
                for (Sz s = 0U; s < 3U; ++s) {
                    float acc = 0.0F;
                    for (Sz r = 0U; r < static_cast<Sz>(kR); ++r) {
                        acc += h_b2t[(b * 34U + t) * static_cast<Sz>(kR) + r] *
                            h_b2s[(b * 3U + s) * static_cast<Sz>(kR) + r];
                    }
                    EXPECT_NEAR(out_b2[(b * 3U + s) * 34U + t], acc * inv_sr + h_b2b[0], 1e-4F);
                }
            }
        }
        const auto out_dh1 = d_dh1.download();
        const auto out_dw3 = d_dw3.download();
        std::vector<float> ref_dw3(static_cast<Sz>(kW), 0.0F);
        for (Sz i = 0U; i < static_cast<Sz>(kCap); ++i) {
            if (i >= static_cast<Sz>(kTot)) {
                for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                    EXPECT_FLOAT_EQ(out_dh1[i * static_cast<Sz>(kW) + c], 0.0F);
                }
                continue;
            }
            const float th = std::tanh(h_z[i] / kSoftCap);
            const float dz = h_dl[i] * (1.0F - th * th);
            const float rs = h_h1rs[i];
            const float coeff = (h_z[i] * rs * rs) / static_cast<float>(kW);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x = h_h1[i * static_cast<Sz>(kW) + c];
                const float ref_dx = dz * (h_w3[c] * rs - x * coeff);
                EXPECT_NEAR(out_dh1[i * static_cast<Sz>(kW) + c], ref_dx, 2e-4F);
                ref_dw3[c] += dz * x * rs;
            }
        }
        EXPECT_LE(max_abs_diff(ref_dw3, out_dw3), 5e-4F);

        const auto out_st = d_st.download();
        const auto out_v0 = from_bf16(d_v0.download());
        for (Sz r = 0U; r < static_cast<Sz>(kB * kT); ++r) {
            const Sz t = r % static_cast<Sz>(kT);
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_st[r * static_cast<Sz>(kW) + c] + h_rl[t * static_cast<Sz>(kW) + c];
                EXPECT_NEAR(out_st[r * static_cast<Sz>(kW) + c], x, 1e-6F);
                sq += static_cast<double>(x) * x;
            }
            const float rs = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float y = out_st[r * static_cast<Sz>(kW) + c] * rs * h_sg[c];
                EXPECT_NEAR(out_v0[r * static_cast<Sz>(kW) + c], y, 2e-2F);
            }
        }
        const auto out_syf = d_syf.download();
        for (Sz r = 0U; r < static_cast<Sz>(kCap); ++r) {
            double sq = 0.0;
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_sc_dst[r * static_cast<Sz>(kW) + c] + h_sc_add[r * static_cast<Sz>(kW) + c];
                sq += static_cast<double>(x) * x;
            }
            const float rs = 1.0F / std::sqrt(static_cast<float>(sq / kW) + 1.0e-6F);
            for (Sz c = 0U; c < static_cast<Sz>(kW); ++c) {
                const float x =
                    h_sc_dst[r * static_cast<Sz>(kW) + c] + h_sc_add[r * static_cast<Sz>(kW) + c];
                EXPECT_NEAR(out_syf[r * static_cast<Sz>(kW) + c], x * rs * h_sg[c], 1e-4F);
            }
        }
    }
}

}  // namespace
