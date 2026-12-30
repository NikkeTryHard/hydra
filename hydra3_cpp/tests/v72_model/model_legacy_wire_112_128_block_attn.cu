
#include "model_test_support.hpp"

TEST(V72Model, LegacyWire112And128ZeroInitBackwardCompatBitExact) {
    constexpr int B = 4;

    // 1. Legacy v5 [W, 112] Public Actor -> v6 [W, 128] Public Actor zero-init compatibility.
    {
        V72ModelConfig leg_cfg = v72_actor_14m_config();
        leg_cfg.wire_width = 112;
        V72ModelConfig new_cfg = v72_actor_14m_config();
        ASSERT_EQ(new_cfg.wire_width, 128);

        V72ModelParams m_leg, m_new;
        m_leg.allocate_and_init(leg_cfg, 73101ULL, true);
        m_new.allocate_and_init(new_cfg, 93101ULL, true);

        const std::string leg_path =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_actor_w112.safetensors");
        m_leg.save_safetensors(leg_path, false);
        ASSERT_NO_THROW(m_new.load_safetensors(leg_path, false));

        const int W = new_cfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 112U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 128U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                m_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                m_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 112; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 112U + static_cast<Sz>(c)]
                );
            }
            for (int c = 112; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb112 = SyntheticBatch::make(B, 112, 73102U);
        std::vector<Bf16> tok128_zero(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok128_pert(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 112; ++c) {
                const Bf16 v = sb112.tokens[static_cast<Sz>(r) * 112U + static_cast<Sz>(c)];
                tok128_zero[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
            }
            for (int c = 112; c < 128; ++c) {
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.5F : -3.25F);
            }
        }

        DevArr<Bf16> d_t112(sb112.tokens.size()), d_t128_z(tok128_zero.size()),
            d_t128_p(tok128_pert.size());
        DevArr<std::int8_t> d_desc(sb112.desc.size());
        DevArr<std::uint32_t> d_off(sb112.offsets.size()), d_ev(sb112.events.size());
        DevArr<std::uint8_t> d_lc(sb112.lcs.size());
        DevArr<std::int32_t> d_evl(sb112.ev_lens.size());
        d_t112.upload(sb112.tokens);
        d_t128_z.upload(tok128_zero);
        d_t128_p.upload(tok128_pert);
        d_desc.upload(sb112.desc);
        d_off.upload(sb112.offsets);
        d_lc.upload(sb112.lcs);
        d_ev.upload(sb112.events);
        d_evl.upload(sb112.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_cfg, B, sb112.TC, true);
        ws_new.allocate(new_cfg, B, sb112.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb112.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb112.T_ev;
        fin.event_stride = sb112.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t112.get();
        v72_model_forward(m_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_lg(static_cast<Sz>(sb112.TC)), leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_lg.data(),
                out_leg.action_logits,
                leg_lg.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_z.get();
        v72_model_forward(m_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_lg(static_cast<Sz>(sb112.TC)), z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_lg.data(), out_z.action_logits, z_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_p.get();
        v72_model_forward(m_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_lg(static_cast<Sz>(sb112.TC)), p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_lg.data(), out_p.action_logits, p_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_lg = 0.0F;
        float max_pert_rk = 0.0F;
        float max_leg_lg = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_lg.size(); ++i) {
            max_pert_lg = std::max(max_pert_lg, std::fabs(z_lg[i] - p_lg[i]));
            max_leg_lg = std::max(max_leg_lg, std::fabs(leg_lg[i] - p_lg[i]));
        }
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);
        std::filesystem::remove(leg_path);
    }

    // 2. Legacy v5 [W, 128] PrivQCritic -> v6 [W, 144] PrivQCritic zero-init compatibility
    //    (shifts old priv cols 112..127 -> 128..143 while new public cols 112..127 stay 0.0F).
    {
        V72ModelConfig leg_qcfg = v72_priv_qcritic_14m_config();
        leg_qcfg.wire_width = 128;
        leg_qcfg.enable_dist_q_rank4 = true;
        V72ModelConfig new_qcfg = v72_priv_qcritic_14m_config();
        new_qcfg.enable_dist_q_rank4 = true;
        ASSERT_EQ(new_qcfg.wire_width, 144);

        V72ModelParams q_leg, q_new;
        q_leg.allocate_and_init(leg_qcfg, 73105ULL, true);
        q_new.allocate_and_init(new_qcfg, 93105ULL, true);

        const std::string leg_qpath =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_privq_w128.safetensors");
        q_leg.save_safetensors(leg_qpath, false);
        ASSERT_NO_THROW(q_new.load_safetensors(leg_qpath, false));

        const int W = new_qcfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 128U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 144U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                q_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                q_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 112; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)]
                );
            }
            for (int c = 112; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
            for (int c = 0; c < 16; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)],
                    h_leg_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(112 + c)]
                );
            }
        }

        const auto sb128 = SyntheticBatch::make(B, 128, 73106U);
        std::vector<Bf16> tok144_zero(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok144_pert(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 112; ++c) {
                const Bf16 v = sb128.tokens[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
            }
            for (int c = 0; c < 16; ++c) {
                const Bf16 v = sb128.tokens[static_cast<Sz>(r) * 128U + static_cast<Sz>(112 + c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
            }
            for (int c = 112; c < 128; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.25F : -3.75F);
            }
        }

        DevArr<Bf16> d_t128(sb128.tokens.size()), d_t144_z(tok144_zero.size()),
            d_t144_p(tok144_pert.size());
        DevArr<std::int8_t> d_desc(sb128.desc.size());
        DevArr<std::uint32_t> d_off(sb128.offsets.size()), d_ev(sb128.events.size());
        DevArr<std::uint8_t> d_lc(sb128.lcs.size());
        DevArr<std::int32_t> d_evl(sb128.ev_lens.size());
        d_t128.upload(sb128.tokens);
        d_t144_z.upload(tok144_zero);
        d_t144_p.upload(tok144_pert);
        d_desc.upload(sb128.desc);
        d_off.upload(sb128.offsets);
        d_lc.upload(sb128.lcs);
        d_ev.upload(sb128.events);
        d_evl.upload(sb128.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_qcfg, B, sb128.TC, true);
        ws_new.allocate(new_qcfg, B, sb128.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb128.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb128.T_ev;
        fin.event_stride = sb128.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t128.get();
        v72_model_forward(q_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_z.get();
        v72_model_forward(q_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_p.get();
        v72_model_forward(q_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_rk = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);

        // Safety check: a v6 [W, 128] Actor checkpoint must NOT silently load as v5 [W, 128] PrivQ!
        V72ModelParams act_v6;
        act_v6.allocate_and_init(v72_actor_14m_config(), 73109ULL, false);
        const std::string act_v6_path =
            hydra3::v72::test_util::tmp_path("test_v72_actor_v6_reject_privq.safetensors");
        act_v6.save_safetensors(act_v6_path, false);
        V72ModelParams q_plain;
        q_plain.allocate_and_init(v72_priv_qcritic_14m_config(), 73110ULL, false);
        EXPECT_THROW(q_plain.load_safetensors(act_v6_path, false), std::runtime_error);
        std::filesystem::remove(act_v6_path);
        std::filesystem::remove(leg_qpath);
    }
}

TEST(V72Model, Gh200BlockAttnResRmsNormBwdParity) {
    // Direct parity coverage for fused zero-ar_out BlockAttnRes + RMSNorm backward across
    // ns=1..4 with and without loop_emb / last_skip_src_opt.
    constexpr int kR = 4 * 39;
    constexpr int kW = 384;
    constexpr float kEps = 1.0e-5F;
    std::mt19937 rng(72993U);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    auto mk_bf16 = [&](Sz n) {
        std::vector<Bf16> v(n);
        for (auto& x : v) {
            x = __float2bfloat16(nd(rng));
        }
        return v;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        float mx = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return mx;
    };
    auto max_abs_bf16 = [](const std::vector<Bf16>& a, const std::vector<Bf16>& b) {
        float mx = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        return mx;
    };

    for (int ns = 1; ns <= 4; ++ns) {
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> d_src;
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> ref_ds;
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> gh_ds;
        for (int s = 0; s < ns; ++s) {
            d_src[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
            d_src[static_cast<Sz>(s)]->upload(mk_bf16(static_cast<Sz>(kR * kW)));
            ref_ds[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
            gh_ds[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
        }
        DevArr<Bf16> d_q(kW), d_g(kW), d_dy(kR * kW), d_skip(kR * kW);
        d_q.upload(mk_bf16(kW));
        d_g.upload(mk_bf16(kW));
        d_dy.upload(mk_bf16(kR * kW));
        d_skip.upload(mk_bf16(kR * kW));

        DevArr<Bf16> ref_ar(kR * kW), ref_ln(kR * kW), ref_dx(kR * kW);
        DevArr<float> ref_a(static_cast<Sz>(kR * ns)), ref_r(static_cast<Sz>(kR * ns));
        DevArr<float> ref_lr(kR), ref_dg(kW), ref_dq(kW);
        DevArr<float> gh_dg(kW), gh_dq(kW);

        BlockAttnResV72FwdViews rfv{};
        for (int s = 0; s < ns; ++s) {
            rfv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
        }
        rfv.query_bf16 = d_q.get();
        rfv.out_bf16 = ref_ar.get();
        rfv.alpha_out = ref_a.get();
        rfv.rstd_out = ref_r.get();
        launch_v72_block_attnres_fwd({kR, kW, ns, kEps}, rfv, nullptr);
        launch_v72_rmsnorm_fwd(
            {kR, kW, kEps},
            {ref_ar.get(), d_g.get(), ref_ln.get(), ref_lr.get()},
            nullptr
        );

        // Seed last source's reference grad with d_skip so reference matches last_skip_src_opt.
        const auto h_skip = d_skip.download();
        ref_ds[static_cast<Sz>(ns - 1)]->upload(h_skip);
        launch_v72_rmsnorm_bwd(
            {kR, kW, kEps},
            {d_dy.get(), ref_ar.get(), d_g.get(), ref_lr.get(), ref_dx.get(), ref_dg.get()},
            nullptr
        );
        BlockAttnResV72BwdBf16Views rbv{};
        for (int s = 0; s < ns; ++s) {
            rbv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
            rbv.d_sources_bf16_io[s] = ref_ds[static_cast<Sz>(s)]->get();
        }
        rbv.query_bf16 = d_q.get();
        rbv.d_out_bf16 = ref_dx.get();
        rbv.alpha = ref_a.get();
        rbv.rstd = ref_r.get();
        rbv.d_query_f32_io = ref_dq.get();
        launch_v72_block_attnres_bwd_bf16({kR, kW, ns, kEps}, rbv, nullptr);

        gh200::BlockAttnResRmsNormBwdGh200Views gbv{};
        for (int s = 0; s < ns; ++s) {
            gbv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
            gbv.d_sources_bf16_io[s] = gh_ds[static_cast<Sz>(s)]->get();
        }
        gbv.query_bf16 = d_q.get();
        gbv.rms_gamma_bf16 = d_g.get();
        gbv.d_ln_out_bf16 = d_dy.get();
        gbv.alpha = ref_a.get();
        gbv.rstd_src = ref_r.get();
        gbv.ln_rstd = ref_lr.get();
        gbv.d_query_f32_io = gh_dq.get();
        gbv.d_rms_gamma_f32_io = gh_dg.get();
        ASSERT_TRUE(
            gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
                {kR, kW, ns, kEps},
                gbv,
                {d_skip.get(), false},
                nullptr
            )
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        for (int s = 0; s < ns; ++s) {
            EXPECT_LT(
                max_abs_bf16(
                    ref_ds[static_cast<Sz>(s)]->download(),
                    gh_ds[static_cast<Sz>(s)]->download()
                ),
                8.0e-2F
            ) << "ns="
              << ns << " src=" << s;
        }
        EXPECT_LT(max_abs_f32(ref_dg.download(), gh_dg.download()), 8.0e-2F) << "ns=" << ns;
        if (ns > 1) {
            EXPECT_LT(max_abs_f32(ref_dq.download(), gh_dq.download()), 8.0e-2F) << "ns=" << ns;
        }
    }
}
