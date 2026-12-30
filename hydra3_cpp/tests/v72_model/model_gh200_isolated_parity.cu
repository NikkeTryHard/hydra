
#include "model_test_support.hpp"

TEST(V72Model, Gh200IsolatedKernelParityWithCommon) {
    EXPECT_EQ(gh200::v72_gh200_cublas_ws_bytes(), std::size_t{128U} << 20U);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(512, 1024), 512);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(2048, 1024), 1024);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(2048, 2048), 1024);
    EXPECT_EQ(gh200::v72_gh200_infer_chunk_batch(2048, 1024), 1024);

    // 1. BlockAttnRes + RMSNorm Fwd & Bwd + Persistent RMSNorm Bwd parity vs common/ (W=384 half-warp!)
    constexpr int kB = 12;  // Tests full 8-item tiles + partial 4-item tail!
    constexpr int kS = 39;
    constexpr int kH = 6;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;  // 384
    constexpr int kR = kB * kS;
    constexpr int kNs = 3;
    std::mt19937 rng(72090U);
    std::uniform_real_distribution<float> dist(-0.7F, 0.7F);
    auto mk_bf16 = [&](Sz n) {
        std::vector<Bf16> v(n);
        for (Sz i = 0U; i < n; ++i) {
            v[i] = __float2bfloat16(dist(rng));
        }
        return v;
    };
    auto max_abs_bf16 = [](const std::vector<Bf16>& a, const std::vector<Bf16>& b) {
        float m = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            m = std::max(m, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        return m;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return m;
    };

    DevArr<Bf16> d_s0(kR * kW), d_s1(kR * kW), d_s2(kR * kW);
    DevArr<Bf16> d_q(kW), d_g(kW), d_dy(kR * kW);
    d_s0.upload(mk_bf16(kR * kW));
    d_s1.upload(mk_bf16(kR * kW));
    d_s2.upload(mk_bf16(kR * kW));
    d_q.upload(mk_bf16(kW));
    d_g.upload(mk_bf16(kW));
    d_dy.upload(mk_bf16(kR * kW));

    DevArr<Bf16> ref_ar(kR * kW), ref_ln(kR * kW), gh_ar(kR * kW), gh_ln(kR * kW);
    DevArr<float> ref_a(kR * kNs), ref_r(kR * kNs), ref_lr(kR);
    DevArr<float> gh_a(kR * kNs), gh_r(kR * kNs), gh_lr(kR);

    BlockAttnResV72FwdViews rfv{};
    rfv.sources_bf16[0] = d_s0.get();
    rfv.sources_bf16[1] = d_s1.get();
    rfv.sources_bf16[2] = d_s2.get();
    rfv.query_bf16 = d_q.get();
    rfv.out_bf16 = ref_ar.get();
    rfv.alpha_out = ref_a.get();
    rfv.rstd_out = ref_r.get();
    launch_v72_block_attnres_fwd({kR, kW, kNs, 1.0e-5F}, rfv, nullptr);
    launch_v72_rmsnorm_fwd(
        {kR, kW, 1.0e-5F},
        {ref_ar.get(), d_g.get(), ref_ln.get(), ref_lr.get()},
        nullptr
    );

    gh200::BlockAttnResRmsNormFwdGh200Views gfv{};
    gfv.sources_bf16[0] = d_s0.get();
    gfv.sources_bf16[1] = d_s1.get();
    gfv.sources_bf16[2] = d_s2.get();
    gfv.query_bf16 = d_q.get();
    gfv.rms_gamma_bf16 = d_g.get();
    gfv.ar_out_opt = gh_ar.get();
    gfv.alpha_out = gh_a.get();
    gfv.rstd_out = gh_r.get();
    gfv.ln_out_bf16 = gh_ln.get();
    gfv.ln_rstd_out = gh_lr.get();
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200({kR, kW, kNs, 1.0e-5F}, gfv, nullptr)
    );

    DevArr<Bf16> ref_dx(kR * kW), gh_dx(kR * kW);
    DevArr<float> ref_dg(kW), gh_dg(kW);
    launch_v72_rmsnorm_bwd(
        {kR, kW, 1.0e-5F},
        {d_dy.get(), ref_ar.get(), d_g.get(), ref_lr.get(), ref_dx.get(), ref_dg.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_rmsnorm_bwd_gh200(
            {kR, kW, 1.0e-5F},
            {d_dy.get(), gh_ar.get(), d_g.get(), gh_lr.get(), gh_dx.get(), gh_dg.get()},
            nullptr
        )
    );

    // BlockAttnRes Bwd BF16 parity (W=384 half-warp!)
    DevArr<Bf16> ref_ds0(kR * kW), ref_ds1(kR * kW), ref_ds2(kR * kW);
    DevArr<Bf16> gh_ds0(kR * kW), gh_ds1(kR * kW), gh_ds2(kR * kW);
    DevArr<float> ref_dq_ar(kW), gh_dq_ar(kW);
    BlockAttnResV72BwdBf16Views rbv{};
    rbv.sources_bf16[0] = d_s0.get();
    rbv.sources_bf16[1] = d_s1.get();
    rbv.sources_bf16[2] = d_s2.get();
    rbv.d_sources_bf16_io[0] = ref_ds0.get();
    rbv.d_sources_bf16_io[1] = ref_ds1.get();
    rbv.d_sources_bf16_io[2] = ref_ds2.get();
    rbv.query_bf16 = d_q.get();
    rbv.d_out_bf16 = ref_dx.get();
    rbv.alpha = ref_a.get();
    rbv.rstd = ref_r.get();
    rbv.d_query_f32_io = ref_dq_ar.get();
    launch_v72_block_attnres_bwd_bf16({kR, kW, kNs, 1.0e-5F}, rbv, nullptr);

    BlockAttnResV72BwdBf16Views gbv = rbv;
    gbv.d_sources_bf16_io[0] = gh_ds0.get();
    gbv.d_sources_bf16_io[1] = gh_ds1.get();
    gbv.d_sources_bf16_io[2] = gh_ds2.get();
    gbv.d_query_f32_io = gh_dq_ar.get();
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
            {kR, kW, kNs, 1.0e-5F},
            gbv,
            {nullptr, true},
            nullptr
        )
    );

    // 2. Fused QK-RMSNorm + Direct-Graph G1 Attention Fwd & DF1b Bwd parity vs common/
    DevArr<Bf16> d_qgkv(kR * 4 * kW), d_gq(kW), d_gk(kW), d_bg(kH * 16), d_dog(kR * kW);
    d_qgkv.upload(mk_bf16(kR * 4 * kW));
    d_gq.upload(mk_bf16(kW));
    d_gk.upload(mk_bf16(kW));
    d_bg.upload(mk_bf16(kH * 16));
    d_dog.upload(mk_bf16(kR * kW));

    DevArr<Bf16> ref_qn(kR * kW), ref_kn(kR * kW), ref_araw(kR * kW), ref_og(kR * kW);
    DevArr<Bf16> ref_bsh(kB * kH * kS * kS), gh_og(kR * kW);
    DevArr<float> ref_rsq(kR * kH), ref_rsk(kR * kH), ref_lse(kB * kH * kS);
    DevArr<float> gh_rsq(kR * kH), gh_rsk(kR * kH), gh_lse(kB * kH * kS);
    launch_v72_qk_rmsnorm_fwd(
        {kR, kH, kD, 1.0e-5F},
        {d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         ref_qn.get(),
         ref_kn.get(),
         ref_rsq.get(),
         ref_rsk.get()},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(
        {kB, kH, kS, 0},
        {nullptr, nullptr, d_bg.get(), ref_bsh.get()},
        nullptr
    );
    launch_v72_attn_g1_graph_fwd(
        {kB, kS, kH, kD},
        {ref_qn.get(),
         ref_kn.get(),
         d_qgkv.get(),
         ref_bsh.get(),
         ref_araw.get(),
         ref_og.get(),
         ref_lse.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
            {kB, kS, kH, kD, 1.0e-5F},
            {d_qgkv.get(),
             d_gq.get(),
             d_gk.get(),
             d_bg.get(),
             nullptr,
             gh_og.get(),
             gh_lse.get(),
             gh_rsq.get(),
             gh_rsk.get()},
            nullptr
        )
    );

    DevArr<Bf16> ref_dqn(kR * kW), ref_dkn(kR * kW), ref_dqgkv(kR * 4 * kW), gh_dqgkv(kR * 4 * kW);
    DevArr<float> ref_dbsh(kB * kH * kS * kS), ref_dbg(kH * 16), gh_dbg(kH * 16);
    DevArr<float> ref_dgq(kW), ref_dgk(kW), gh_dgq(kW), gh_dgk(kW);
    launch_v72_attn_g1_graph_bwd(
        {kB, kS, kH, kD},
        {ref_qn.get(),
         ref_kn.get(),
         d_qgkv.get(),
         ref_bsh.get(),
         ref_araw.get(),
         ref_lse.get(),
         d_dog.get(),
         ref_dqn.get(),
         ref_dkn.get(),
         ref_dqgkv.get(),
         ref_dbsh.get()},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(
        {kB, kH, kS, 0},
        {ref_dbsh.get(), nullptr, nullptr, nullptr, nullptr, ref_dbg.get()},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        {kR, kH, kD, 1.0e-5F},
        {ref_dqn.get(),
         ref_dkn.get(),
         d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         ref_rsq.get(),
         ref_rsk.get(),
         ref_dqgkv.get(),
         ref_dgq.get(),
         ref_dgk.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
            {kB, kS, kH, kD, 1.0e-5F},
            {d_qgkv.get(),
             d_gq.get(),
             d_gk.get(),
             d_bg.get(),
             nullptr,
             gh_lse.get(),
             gh_rsq.get(),
             gh_rsk.get(),
             d_dog.get(),
             gh_dqgkv.get(),
             gh_dgq.get(),
             gh_dgk.get(),
             gh_dbg.get()},
            nullptr
        )
    );

    // 3. PMA-4 Fwd & Bwd parity vs common/
    DevArr<Bf16> d_seeds(4 * kW), ref_pma(kB * 4 * kW), gh_pma(kB * 4 * kW), d_dpma(kB * 4 * kW);
    DevArr<float> ref_pw(kB * 4 * kS), gh_pw(kB * 4 * kS);
    DevArr<float> ref_denc(kR * kW), gh_denc(kR * kW), ref_dseeds(4 * kW), gh_dseeds(4 * kW);
    d_seeds.upload(mk_bf16(4 * kW));
    d_dpma.upload(mk_bf16(kB * 4 * kW));
    launch_v72_pma4_pool_fwd(
        {kB, kS, kW, 4},
        {ref_ln.get(), d_seeds.get(), ref_pma.get(), ref_pw.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_pma4_pool_fwd_gh200(
            {kB, kS, kW, 4},
            {ref_ln.get(), d_seeds.get(), gh_pma.get(), gh_pw.get()},
            nullptr
        )
    );
    launch_v72_pma4_pool_bwd(
        {kB, kS, kW, 4},
        {ref_ln.get(), d_seeds.get(), ref_pw.get(), d_dpma.get(), ref_denc.get(), ref_dseeds.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_pma4_pool_bwd_gh200(
            {kB, kS, kW, 4},
            {ref_ln.get(),
             d_seeds.get(),
             gh_pw.get(),
             d_dpma.get(),
             gh_denc.get(),
             gh_dseeds.get()},
            nullptr
        )
    );

    // 4. Vectorized EditScorer Bwd parity vs common/
    constexpr int kLc = 5;
    constexpr int kTc = kB * kLc;
    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kLc));
    for (int i = 0; i < kB; ++i) {
        h_off[static_cast<Sz>(i)] = static_cast<std::uint32_t>(i * kLc);
    }
    std::vector<std::int8_t> h_desc(kTc * kV72ActionDescWidth, -1);
    for (int c = 0; c < kTc; ++c) {
        auto* row = &h_desc[static_cast<Sz>(c) * kV72ActionDescWidth];
        row[1] = static_cast<std::int8_t>(c % kV72ActionKindCount);
        row[2] = static_cast<std::int8_t>(c % kV72SeatTokens);
        row[3] = static_cast<std::int8_t>((c * 7) % kV72TileFaces);
        row[4] = static_cast<std::int8_t>(c & 1);
        row[5] = static_cast<std::int8_t>((c >> 1) & 1);
        row[6] = 0;
        row[7] = static_cast<std::int8_t>((c * 3) % kV72TileFaces);
        row[11] = static_cast<std::int8_t>(c & 1);
        row[15] = 1;
    }
    DevArr<std::uint32_t> d_off(kB);
    DevArr<std::uint8_t> d_lc(kB);
    DevArr<std::int8_t> d_desc(kTc * kV72ActionDescWidth);
    DevArr<Bf16> d_hpre(kTc * kW), d_dhact(kTc * kW);
    d_off.upload(h_off);
    d_lc.upload(h_lc);
    d_desc.upload(h_desc);
    d_hpre.upload(mk_bf16(kTc * kW));
    d_dhact.upload(mk_bf16(kTc * kW));
    DevArr<float> ref_dtp(kB * 34 * kW), gh_dtp(kB * 34 * kW);
    DevArr<float> ref_dte(kB * 34 * kW), gh_dte(kB * 34 * kW);
    DevArr<float> ref_dsp(kB * 4 * kW), gh_dsp(kB * 4 * kW);
    DevArr<float> ref_dgp(kB * kW), gh_dgp(kB * kW);
    DevArr<float> ref_dkind(13 * kW), gh_dkind(13 * kW);
    DevArr<float> ref_dscal(14 * kW), gh_dscal(14 * kW);
    DevArr<float> ref_dnp(kW), gh_dnp(kW), ref_dns(kW), gh_dns(kW);
    DevArr<float> ref_dec(4 * kW), gh_dec(4 * kW), ref_der(kW), gh_der(kW);
    DevArr<float> ref_dbs(kW), gh_dbs(kW);
    EditScorerV72BwdViews ref_ebv{};
    ref_ebv.desc_i8 = d_desc.get();
    ref_ebv.offsets = d_off.get();
    ref_ebv.legal_count = d_lc.get();
    ref_ebv.h_pre = d_hpre.get();
    ref_ebv.d_h_act = d_dhact.get();
    ref_ebv.d_tile_prim_f32_io = ref_dtp.get();
    ref_ebv.d_tile_edit_f32_io = ref_dte.get();
    ref_ebv.d_seat_proj_f32_io = ref_dsp.get();
    ref_ebv.d_glob_proj_f32_io = ref_dgp.get();
    ref_ebv.d_kind_emb_f32_io = ref_dkind.get();
    ref_ebv.d_scal_emb_f32_io = ref_dscal.get();
    ref_ebv.d_null_prim_f32_io = ref_dnp.get();
    ref_ebv.d_null_seat_f32_io = ref_dns.get();
    ref_ebv.d_edit_cnt_emb_f32_io = ref_dec.get();
    ref_ebv.d_edit_red_emb_f32_io = ref_der.get();
    ref_ebv.d_b_scorer_f32_io = ref_dbs.get();
    launch_v72_edit_scorer_bwd({kB, kW}, ref_ebv, nullptr);

    EditScorerV72BwdViews gh_ebv{};
    gh_ebv.desc_i8 = d_desc.get();
    gh_ebv.offsets = d_off.get();
    gh_ebv.legal_count = d_lc.get();
    gh_ebv.h_pre = d_hpre.get();
    gh_ebv.d_h_act = d_dhact.get();
    gh_ebv.d_tile_prim_f32_io = gh_dtp.get();
    gh_ebv.d_tile_edit_f32_io = gh_dte.get();
    gh_ebv.d_seat_proj_f32_io = gh_dsp.get();
    gh_ebv.d_glob_proj_f32_io = gh_dgp.get();
    gh_ebv.d_kind_emb_f32_io = gh_dkind.get();
    gh_ebv.d_scal_emb_f32_io = gh_dscal.get();
    gh_ebv.d_null_prim_f32_io = gh_dnp.get();
    gh_ebv.d_null_seat_f32_io = gh_dns.get();
    gh_ebv.d_edit_cnt_emb_f32_io = gh_dec.get();
    gh_ebv.d_edit_red_emb_f32_io = gh_der.get();
    gh_ebv.d_b_scorer_f32_io = gh_dbs.get();
    ASSERT_TRUE(gh200::try_launch_v72_edit_scorer_bwd_gh200({kB, kW}, gh_ebv, nullptr));

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_LT(max_abs_bf16(ref_ln.download(), gh_ln.download()), 2.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_dx.download(), gh_dx.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dg.download(), gh_dg.download()), 5.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_ds0.download(), gh_ds0.download()), 2.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_ds2.download(), gh_ds2.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dq_ar.download(), gh_dq_ar.download()), 5.0e-2F);

    EXPECT_LT(max_abs_bf16(ref_og.download(), gh_og.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_lse.download(), gh_lse.download()), 3.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_dqgkv.download(), gh_dqgkv.download()), 4.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgq.download(), gh_dgq.download()), 1.0e-1F);
    EXPECT_LT(max_abs_f32(ref_dgk.download(), gh_dgk.download()), 1.0e-1F);
    EXPECT_LT(max_abs_f32(ref_dbg.download(), gh_dbg.download()), 1.5e-1F);

    EXPECT_LT(max_abs_bf16(ref_pma.download(), gh_pma.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_denc.download(), gh_denc.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dseeds.download(), gh_dseeds.download()), 8.0e-2F);

    EXPECT_LT(max_abs_f32(ref_dtp.download(), gh_dtp.download()), 1.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dgp.download(), gh_dgp.download()), 1.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dkind.download(), gh_dkind.download()), 2.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dbs.download(), gh_dbs.download()), 2.0e-3F);

    // 5. Event-GRU N=8 Transposed m16n8k16 Fwd & Bwd parity vs common/ (kB=12: full 8 + tail 4!)
    constexpr int kEvT = 18;
    constexpr int kEvD = 128;
    auto mk_f32 = [&](Sz n, float s = 0.25F) {
        std::vector<float> v(n);
        for (Sz i = 0U; i < n; ++i) {
            v[i] = dist(rng) * s;
        }
        return v;
    };
    std::vector<std::uint32_t> h_ev(kB * kEvT, 0U);
    std::vector<std::int32_t> h_evl(kB, 0);
    for (int bi = 0; bi < kB; ++bi) {
        const int len = 5 + (bi % (kEvT - 5));
        h_evl[static_cast<Sz>(bi)] = len;
        for (int ti = 0; ti < len; ++ti) {
            const std::uint32_t rs = static_cast<std::uint32_t>((bi + ti) & 3);
            const std::uint32_t kd = static_cast<std::uint32_t>(1 + ((bi * 3 + ti) % 8));
            const std::uint32_t t37 = static_cast<std::uint32_t>((bi * 7 + ti * 5) % 37);
            const std::uint32_t pr = static_cast<std::uint32_t>(ti & 1);
            const std::uint32_t tb = static_cast<std::uint32_t>(ti & 7);
            const std::uint32_t cg = static_cast<std::uint32_t>(ti & 3);
            h_ev[static_cast<Sz>(bi) * kEvT + static_cast<Sz>(ti)] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U) | (cg << 16U);
        }
    }
    DevArr<std::uint32_t> d_ev(kB * kEvT);
    DevArr<std::int32_t> d_evl(kB);
    d_ev.upload(h_ev);
    d_evl.upload(h_evl);
    DevArr<float> d_emb(kEventEmbTotalRows * kEvD), d_dw1w(5 * kEvD), d_dw1b(kEvD);
    DevArr<float> d_dw2w(5 * kEvD), d_dw2b(kEvD), d_gwx(kEvD * 3 * kEvD), d_gwh(kEvD * 3 * kEvD);
    DevArr<float> d_gbx(3 * kEvD), d_gbh(3 * kEvD), d_dout_ev(kB * kS * 2 * kEvD);
    d_emb.upload(mk_f32(kEventEmbTotalRows * kEvD));
    d_dw1w.upload(mk_f32(5 * kEvD));
    d_dw1b.upload(mk_f32(kEvD));
    d_dw2w.upload(mk_f32(5 * kEvD));
    d_dw2b.upload(mk_f32(kEvD));
    d_gwx.upload(mk_f32(kEvD * 3 * kEvD));
    d_gwh.upload(mk_f32(kEvD * 3 * kEvD));
    d_gbx.upload(mk_f32(3 * kEvD));
    d_gbh.upload(mk_f32(3 * kEvD));
    d_dout_ev.upload(mk_f32(kB * kS * 2 * kEvD));

    const EventGruConfig ecfg{kB, kEvT, kEvD, 5, false, kEvT};
    const EventGruWeights ew{
        d_emb.get(),
        d_dw1w.get(),
        d_dw1b.get(),
        d_dw2w.get(),
        d_dw2b.get(),
        d_gwx.get(),
        d_gwh.get(),
        d_gbx.get(),
        d_gbh.get()
    };
    const Sz ews_n = v72_event_gru_workspace_floats(ecfg, true);
    DevArr<float> d_ews_ref(ews_n), d_ews_gh(ews_n);
    DevArr<float> ref_ev_out(kB * kS * 2 * kEvD), gh_ev_out(kB * kS * 2 * kEvD);
    DevArr<float> ref_cx0(kEvT * kB * kEvD), ref_cc1(kEvT * kB * kEvD), ref_cc2(kEvT * kB * kEvD);
    DevArr<float> ref_ch(kEvT * kB * kEvD), ref_cg(kEvT * kB * 3 * kEvD);
    DevArr<float> gh_cx0(kEvT * kB * kEvD), gh_cc1(kEvT * kB * kEvD), gh_cc2(kEvT * kB * kEvD);
    DevArr<float> gh_ch(kEvT * kB * kEvD), gh_cg(kEvT * kB * 3 * kEvD);

    cublasHandle_t blas = nullptr;
    ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
    launch_v72_event_gru_fwd(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         ref_ev_out.get(),
         ref_cx0.get(),
         ref_cc1.get(),
         ref_cc2.get(),
         ref_ch.get(),
         ref_cg.get()},
        bind_event_gru_workspace(d_ews_ref.get(), ecfg, true),
        nullptr
    );
    gh200::launch_v72_event_gru_fwd_gh200(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         gh_ev_out.get(),
         gh_cx0.get(),
         gh_cc1.get(),
         gh_cc2.get(),
         gh_ch.get(),
         gh_cg.get()},
        bind_event_gru_workspace(d_ews_gh.get(), ecfg, true),
        nullptr
    );

    DevArr<float> ref_demb(kEventEmbTotalRows * kEvD), gh_demb(kEventEmbTotalRows * kEvD);
    DevArr<float> ref_ddw1w(5 * kEvD), gh_ddw1w(5 * kEvD), ref_ddw1b(kEvD), gh_ddw1b(kEvD);
    DevArr<float> ref_ddw2w(5 * kEvD), gh_ddw2w(5 * kEvD), ref_ddw2b(kEvD), gh_ddw2b(kEvD);
    DevArr<float> ref_dgwx(kEvD * 3 * kEvD), gh_dgwx(kEvD * 3 * kEvD);
    DevArr<float> ref_dgwh(kEvD * 3 * kEvD), gh_dgwh(kEvD * 3 * kEvD);
    DevArr<float> ref_dgbx(3 * kEvD), gh_dgbx(3 * kEvD), ref_dgbh(3 * kEvD), gh_dgbh(3 * kEvD);
    launch_v72_event_gru_bwd(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         d_dout_ev.get(),
         ref_cx0.get(),
         ref_cc1.get(),
         ref_cc2.get(),
         ref_ch.get(),
         ref_cg.get(),
         ref_demb.get(),
         ref_ddw1w.get(),
         ref_ddw1b.get(),
         ref_ddw2w.get(),
         ref_ddw2b.get(),
         ref_dgwx.get(),
         ref_dgwh.get(),
         ref_dgbx.get(),
         ref_dgbh.get()},
        bind_event_gru_workspace(d_ews_ref.get(), ecfg, true),
        nullptr
    );
    gh200::launch_v72_event_gru_bwd_gh200(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         d_dout_ev.get(),
         gh_cx0.get(),
         gh_cc1.get(),
         gh_cc2.get(),
         gh_ch.get(),
         gh_cg.get(),
         gh_demb.get(),
         gh_ddw1w.get(),
         gh_ddw1b.get(),
         gh_ddw2w.get(),
         gh_ddw2b.get(),
         gh_dgwx.get(),
         gh_dgwh.get(),
         gh_dgbx.get(),
         gh_dgbh.get()},
        bind_event_gru_workspace(d_ews_gh.get(), ecfg, true),
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    (void)cublasDestroy(blas);

    EXPECT_LT(max_abs_f32(ref_ev_out.download(), gh_ev_out.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_demb.download(), gh_demb.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgwh.download(), gh_dgwh.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgwx.download(), gh_dgwx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbx.download(), gh_dgbx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbh.download(), gh_dgbh.download()), 8.0e-2F);
}
