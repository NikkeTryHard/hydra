
#include "blocks_test_support.hpp"

TEST(V72Blocks, Gh200W256AndF512ParityAndStemExt) {
    using namespace hydra3::v72;
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    auto mk_f = [&](std::size_t n, float bias = 0.0F) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = bias + nd(rng);
        }
        return v;
    };

    // 1. SwiGLU F=512 (2-row/CTA zero-dead-warp specialization) fwd + bwd vs FP64.
    constexpr int kRowsSwi = 39;
    constexpr int kF = 512;
    auto bgu = to_bf16(mk_f(static_cast<std::size_t>(kRowsSwi) * 2U * kF));
    auto bdo = to_bf16(mk_f(static_cast<std::size_t>(kRowsSwi) * kF));
    const auto qgu = from_bf16(bgu);
    const auto qdo = from_bf16(bdo);
    DevBuf<__nv_bfloat16> d_gu(bgu.size()), d_o(bdo.size()), d_do(bdo.size()), d_dgu(bgu.size());
    d_gu.copy_from(bgu);
    d_do.copy_from(bdo);
    launch_v72_swiglu_fwd({kRowsSwi, kF}, {d_gu.ptr, d_o.ptr, nullptr, nullptr}, nullptr);
    launch_v72_swiglu_bwd({kRowsSwi, kF}, {d_gu.ptr, nullptr, d_do.ptr, d_dgu.ptr}, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_o = from_bf16(d_o.copy_to());
    const auto got_dgu = from_bf16(d_dgu.copy_to());
    double max_o = 0.0;
    double max_dgu = 0.0;
    for (int r = 0; r < kRowsSwi; ++r) {
        for (int c = 0; c < kF; ++c) {
            const std::size_t gi =
                static_cast<std::size_t>(r) * 2U * kF + static_cast<std::size_t>(c);
            const std::size_t oi = static_cast<std::size_t>(r) * kF + static_cast<std::size_t>(c);
            const double gv = qgu[gi];
            const double uv = qgu[gi + kF];
            const double dy = qdo[oi];
            const double sg = 1.0 / (1.0 + std::exp(-gv));
            const double silu = gv * sg;
            const double dsilu = sg * (1.0 + gv * (1.0 - sg));
            max_o = std::max(max_o, std::fabs(silu * uv - got_o[oi]));
            max_dgu = std::max(max_dgu, std::fabs(dy * uv * dsilu - got_dgu[gi]));
            max_dgu = std::max(max_dgu, std::fabs(dy * silu - got_dgu[gi + kF]));
        }
    }
    EXPECT_LT(max_o, 2.0e-2);
    EXPECT_LT(max_dgu, 3.0e-2);

    // 2. GH200 W=256 Stem Fuse-Add (+ ext_proj) + RMSNorm forward vs FP64.
    constexpr int kB = 2;
    constexpr int kS = 39;
    constexpr int kW = 256;
    constexpr std::size_t kStemRows = static_cast<std::size_t>(kB) * kS;
    auto b_sp = to_bf16(mk_f(kStemRows * kW));
    auto b_ev = to_bf16(mk_f(kStemRows * kW));
    auto b_ext = to_bf16(mk_f(kStemRows * kW));
    auto b_rl = to_bf16(mk_f(static_cast<std::size_t>(kS) * kW));
    auto b_gm = to_bf16(mk_f(kW, 1.0F));
    DevBuf<__nv_bfloat16> d_sp(b_sp.size()), d_ev(b_ev.size()), d_ext(b_ext.size()),
        d_rl(b_rl.size()), d_gm(kW), d_pre(b_sp.size()), d_y(b_sp.size());
    DevBuf<float> d_rs(kStemRows);
    d_sp.copy_from(b_sp);
    d_ev.copy_from(b_ev);
    d_ext.copy_from(b_ext);
    d_rl.copy_from(b_rl);
    d_gm.copy_from(b_gm);
    gh200::StemFuseRmsNormFwdGh200Views sfv{};
    sfv.spatial_proj = d_sp.ptr;
    sfv.event_proj = d_ev.ptr;
    sfv.role_emb = d_rl.ptr;
    sfv.gamma = d_gm.ptr;
    sfv.stem_pre_out_opt = d_pre.ptr;
    sfv.y_out = d_y.ptr;
    sfv.rstd_out = d_rs.ptr;
    sfv.ext_proj = d_ext.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_stem_fuse_rmsnorm_fwd_gh200({kB, kS, kW, 1.0e-6F}, sfv, nullptr)
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto qsp = from_bf16(b_sp);
    const auto qev = from_bf16(b_ev);
    const auto qext = from_bf16(b_ext);
    const auto qrl = from_bf16(b_rl);
    const auto qgm = from_bf16(b_gm);
    const auto got_pre = from_bf16(d_pre.copy_to());
    const auto got_y = from_bf16(d_y.copy_to());
    double max_pre = 0.0;
    double max_sy = 0.0;
    for (std::size_t r = 0U; r < kStemRows; ++r) {
        const std::size_t tok = r % kS;
        double ss = 0.0;
        double p[kW];
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t kwu = static_cast<std::size_t>(kW);
            p[c] = static_cast<double>(qsp[r * kwu + cu]) + static_cast<double>(qev[r * kwu + cu]) +
                static_cast<double>(qext[r * kwu + cu]) + static_cast<double>(qrl[tok * kwu + cu]);
            max_pre =
                std::max(max_pre, std::fabs(p[c] - static_cast<double>(got_pre[r * kwu + cu])));
            ss += p[c] * p[c];
        }
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(kW) + 1.0e-6);
        for (int c = 0; c < kW; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t kwu = static_cast<std::size_t>(kW);
            max_sy = std::max(
                max_sy,
                std::fabs(
                    p[c] * rstd * static_cast<double>(qgm[cu]) -
                    static_cast<double>(got_y[r * kwu + cu])
                )
            );
        }
    }
    EXPECT_LT(max_pre, 2.0e-2);
    EXPECT_LT(max_sy, 2.5e-2);

    // 3. GH200 W=256 BlockAttnRes + RMSNorm fused fwd/bwd + standalone RMSNorm bwd vs reference.
    constexpr int kR = 41;
    constexpr int kNs = 4;
    std::vector<std::unique_ptr<DevBuf<__nv_bfloat16>>> d_src, d_dsrc_ref, d_dsrc_gh;
    gh200::BlockAttnResRmsNormFwdGh200Views afv{};
    gh200::BlockAttnResRmsNormBwdGh200Views abv{};
    BlockAttnResV72FwdViews rfv{};
    BlockAttnResV72BwdBf16Views rbv{};
    for (int s = 0; s < kNs; ++s) {
        auto bs = to_bf16(mk_f(static_cast<std::size_t>(kR) * kW));
        d_src.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        d_src.back()->copy_from(bs);
        d_dsrc_ref.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        d_dsrc_gh.push_back(std::make_unique<DevBuf<__nv_bfloat16>>(bs.size()));
        afv.sources_bf16[s] = d_src.back()->ptr;
        abv.sources_bf16[s] = d_src.back()->ptr;
        abv.d_sources_bf16_io[s] = d_dsrc_gh.back()->ptr;
        rfv.sources_bf16[s] = d_src.back()->ptr;
        rbv.sources_bf16[s] = d_src.back()->ptr;
        rbv.d_sources_bf16_io[s] = d_dsrc_ref.back()->ptr;
    }
    auto bq = to_bf16(mk_f(kW));
    auto bdy = to_bf16(mk_f(static_cast<std::size_t>(kR) * kW));
    DevBuf<__nv_bfloat16> d_q(kW), d_dy(bdy.size()), d_ar(bdy.size()), d_ln_ref(bdy.size()),
        d_ln_gh(bdy.size()), d_dar(bdy.size());
    DevBuf<float> d_al_ref(static_cast<std::size_t>(kR) * kNs),
        d_rs_ref(static_cast<std::size_t>(kR) * kNs), d_lnrs_ref(kR), d_dq_ref(kW), d_dg_ref(kW);
    DevBuf<float> d_al_gh(static_cast<std::size_t>(kR) * kNs),
        d_rs_gh(static_cast<std::size_t>(kR) * kNs), d_lnrs_gh(kR), d_dq_gh(kW), d_dg_gh(kW);
    d_q.copy_from(bq);
    d_dy.copy_from(bdy);

    rfv.query_bf16 = d_q.ptr;
    rfv.out_bf16 = d_ar.ptr;
    rfv.alpha_out = d_al_ref.ptr;
    rfv.rstd_out = d_rs_ref.ptr;
    launch_v72_block_attnres_fwd({kR, kW, kNs, 1.0e-6F}, rfv, nullptr);
    launch_v72_rmsnorm_fwd(
        {kR, kW, 1.0e-6F},
        {d_ar.ptr, d_gm.ptr, d_ln_ref.ptr, d_lnrs_ref.ptr},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_rmsnorm_bwd_gh200(
            {kR, kW, 1.0e-6F},
            {d_dy.ptr, d_ar.ptr, d_gm.ptr, d_lnrs_ref.ptr, d_dar.ptr, d_dg_ref.ptr},
            nullptr
        )
    );
    rbv.query_bf16 = d_q.ptr;
    rbv.d_out_bf16 = d_dar.ptr;
    rbv.alpha = d_al_ref.ptr;
    rbv.rstd = d_rs_ref.ptr;
    rbv.d_query_f32_io = d_dq_ref.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
            {kR, kW, kNs, 1.0e-6F},
            rbv,
            {nullptr, true},
            nullptr
        )
    );

    afv.query_bf16 = d_q.ptr;
    afv.rms_gamma_bf16 = d_gm.ptr;
    afv.alpha_out = d_al_gh.ptr;
    afv.rstd_out = d_rs_gh.ptr;
    afv.ln_out_bf16 = d_ln_gh.ptr;
    afv.ln_rstd_out = d_lnrs_gh.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200({kR, kW, kNs, 1.0e-6F}, afv, nullptr)
    );
    abv.query_bf16 = d_q.ptr;
    abv.rms_gamma_bf16 = d_gm.ptr;
    abv.d_ln_out_bf16 = d_dy.ptr;
    abv.alpha = d_al_gh.ptr;
    abv.rstd_src = d_rs_gh.ptr;
    abv.ln_rstd = d_lnrs_gh.ptr;
    abv.d_query_f32_io = d_dq_gh.ptr;
    abv.d_rms_gamma_f32_io = d_dg_gh.ptr;
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
            {kR, kW, kNs, 1.0e-6F},
            abv,
            {nullptr, true},
            nullptr
        )
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_LT(rel_l2_f32(from_bf16(d_ln_gh.copy_to()), from_bf16(d_ln_ref.copy_to())), 1.0e-2);
    EXPECT_LT(rel_l2_f32(d_dg_gh.copy_to(), d_dg_ref.copy_to()), 1.0e-2);
    EXPECT_LT(rel_l2_f32(d_dq_gh.copy_to(), d_dq_ref.copy_to()), 1.0e-2);
    for (int s = 0; s < kNs; ++s) {
        EXPECT_LT(
            rel_l2_f32(from_bf16(d_dsrc_gh[s]->copy_to()), from_bf16(d_dsrc_ref[s]->copy_to())),
            1.5e-2
        );
    }
}

TEST(V72Blocks, Directed24EdgeGraphAttentionAll24EdgesParity) {
    using namespace hydra3::v72;
    constexpr int kB = 4;
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;  // 256
    constexpr int kEdges = 24;
    constexpr float kEps = 1.0e-6F;

    std::mt19937 rng(20261221);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    auto mk = [&](std::size_t n, float bias = 0.0F) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = bias + nd(rng);
        }
        return to_bf16(v);
    };

    const auto h_qgkv = mk(static_cast<std::size_t>(kB) * kS * 4U * kW);
    const auto h_gq = mk(kW, 1.0F);
    const auto h_gk = mk(kW, 1.0F);
    const auto h_bg = mk(static_cast<std::size_t>(kH) * kEdges);
    const auto h_do = mk(static_cast<std::size_t>(kB) * kS * kW);

    DevBuf<__nv_bfloat16> d_qgkv(h_qgkv.size()), d_gq(kW), d_gk(kW), d_bg(h_bg.size()),
        d_do(h_do.size());
    d_qgkv.copy_from(h_qgkv);
    d_gq.copy_from(h_gq);
    d_gk.copy_from(h_gk);
    d_bg.copy_from(h_bg);
    d_do.copy_from(h_do);

    // Path A: non-GH200 fallback (v8_smolgen num_edges=24 + qk_rmsnorm + attn_g1_graph_tc).
    const std::size_t bw = static_cast<std::size_t>(kB) * kS * kW;
    const std::size_t bhs2 = static_cast<std::size_t>(kB) * kH * kS * kS;
    DevBuf<__nv_bfloat16> d_qn(bw), d_kn(bw), d_bsh(bhs2), d_raw(bw), d_out_ref(bw);
    DevBuf<__nv_bfloat16> d_dqn(bw), d_dkn(bw), d_dqgkv_ref(h_qgkv.size());
    DevBuf<float> d_rq(static_cast<std::size_t>(kB) * kS * kH),
        d_rk(static_cast<std::size_t>(kB) * kS * kH),
        d_lse_ref(static_cast<std::size_t>(kB) * kH * kS), d_dbsh(bhs2);
    DevBuf<float> d_dgq_ref(kW), d_dgk_ref(kW), d_dbg_ref(static_cast<std::size_t>(kH) * kEdges);

    launch_v72_qk_rmsnorm_fwd(
        {kB * kS, kH, kD, kEps},
        {d_qgkv.ptr, d_gq.ptr, d_gk.ptr, d_qn.ptr, d_kn.ptr, d_rq.ptr, d_rk.ptr},
        nullptr
    );
    hydra3::kernels::v8::SmolgenBiasConfig scfg{kB, kH, kS, 0, kEdges};
    hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(
        scfg,
        {nullptr, nullptr, d_bg.ptr, d_bsh.ptr},
        nullptr
    );
    launch_v72_attn_g1_graph_fwd(
        {kB, kS, kH, kD},
        {d_qn.ptr, d_kn.ptr, d_qgkv.ptr, d_bsh.ptr, d_raw.ptr, d_out_ref.ptr, d_lse_ref.ptr},
        nullptr
    );
    launch_v72_attn_g1_graph_bwd(
        {kB, kS, kH, kD},
        {d_qn.ptr,
         d_kn.ptr,
         d_qgkv.ptr,
         d_bsh.ptr,
         d_raw.ptr,
         d_lse_ref.ptr,
         d_do.ptr,
         d_dqn.ptr,
         d_dkn.ptr,
         d_dqgkv_ref.ptr,
         d_dbsh.ptr},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(
        scfg,
        {d_dbsh.ptr, nullptr, nullptr, nullptr, nullptr, d_dbg_ref.ptr},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        {kB * kS, kH, kD, kEps},
        {d_dqn.ptr,
         d_dkn.ptr,
         d_qgkv.ptr,
         d_gq.ptr,
         d_gk.ptr,
         d_rq.ptr,
         d_rk.ptr,
         d_dqgkv_ref.ptr,
         d_dgq_ref.ptr,
         d_dgk_ref.ptr},
        nullptr
    );

    // Path B: GH200 fused QK + direct 24-edge DF1b fwd & bwd.
    DevBuf<__nv_bfloat16> d_out_gh(bw), d_dqgkv_gh(h_qgkv.size());
    DevBuf<float> d_lse_gh(static_cast<std::size_t>(kB) * kH * kS),
        d_rq_gh(static_cast<std::size_t>(kB) * kS * kH),
        d_rk_gh(static_cast<std::size_t>(kB) * kS * kH), d_dgq_gh(kW), d_dgk_gh(kW),
        d_dbg_gh(static_cast<std::size_t>(kH) * kEdges);
    gh200::AttnG1FusedQkGraphConfig gcfg{kB, kS, kH, kD, kEps, kEdges};
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
            gcfg,
            {d_qgkv.ptr,
             d_gq.ptr,
             d_gk.ptr,
             d_bg.ptr,
             nullptr,
             d_out_gh.ptr,
             d_lse_gh.ptr,
             d_rq_gh.ptr,
             d_rk_gh.ptr},
            nullptr
        )
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
            gcfg,
            {d_qgkv.ptr,
             d_gq.ptr,
             d_gk.ptr,
             d_bg.ptr,
             nullptr,
             d_lse_gh.ptr,
             d_rq_gh.ptr,
             d_rk_gh.ptr,
             d_do.ptr,
             d_dqgkv_gh.ptr,
             d_dgq_gh.ptr,
             d_dgk_gh.ptr,
             d_dbg_gh.ptr},
            nullptr
        )
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_LT(rel_l2_f32(from_bf16(d_out_gh.copy_to()), from_bf16(d_out_ref.copy_to())), 2.0e-2);
    EXPECT_LT(
        rel_l2_f32(from_bf16(d_dqgkv_gh.copy_to()), from_bf16(d_dqgkv_ref.copy_to())),
        2.5e-2
    );
    EXPECT_LT(rel_l2_f32(d_dgq_gh.copy_to(), d_dgq_ref.copy_to()), 2.5e-2);
    EXPECT_LT(rel_l2_f32(d_dgk_gh.copy_to(), d_dgk_ref.copy_to()), 2.5e-2);

    const auto dbg_ref = d_dbg_ref.copy_to();
    const auto dbg_gh = d_dbg_gh.copy_to();
    EXPECT_LT(rel_l2_f32(dbg_gh, dbg_ref), 2.5e-2);
    for (int h = 0; h < kH; ++h) {
        for (int e = 0; e < kEdges; ++e) {
            const std::size_t idx = static_cast<std::size_t>(h * kEdges + e);
            EXPECT_TRUE(std::isfinite(dbg_ref[idx])) << "ref h=" << h << " e=" << e;
            EXPECT_TRUE(std::isfinite(dbg_gh[idx])) << "gh h=" << h << " e=" << e;
            EXPECT_GT(std::fabs(dbg_ref[idx]), 1.0e-6F) << "ref zero grad h=" << h << " e=" << e;
            EXPECT_GT(std::fabs(dbg_gh[idx]), 1.0e-6F) << "gh zero grad h=" << h << " e=" << e;
        }
    }
}
