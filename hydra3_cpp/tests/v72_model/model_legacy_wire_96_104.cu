
#include "model_test_support.hpp"

TEST(V72Model, LegacyWire96And104ZeroInitBackwardCompatBitExact) {
    constexpr int B = 4;

    // 1. Legacy v4 [W, 96] Public Actor -> [W, 128] Public Actor zero-init backward compatibility.
    {
        V72ModelConfig leg_cfg = v72_actor_14m_config();
        leg_cfg.wire_width = 96;
        V72ModelConfig new_cfg = v72_actor_14m_config();
        ASSERT_EQ(new_cfg.wire_width, 128);

        V72ModelParams m_leg, m_new;
        m_leg.allocate_and_init(leg_cfg, 72991ULL, true);
        m_new.allocate_and_init(new_cfg, 99991ULL, true);

        const std::string leg_path =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_actor_w96.safetensors");
        m_leg.save_safetensors(leg_path, false);
        ASSERT_NO_THROW(m_new.load_safetensors(leg_path, false));

        // Verify stem.w layout: cols 0..95 verbatim, cols 96..127 exact 0.0F!
        const int W = new_cfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 96U);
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
            for (int c = 0; c < 96; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 96U + static_cast<Sz>(c)]
                );
            }
            for (int c = 96; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb96 = SyntheticBatch::make(B, 96, 72992U);
        std::vector<Bf16> tok128_zero(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok128_pert(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 96; ++c) {
                const Bf16 v = sb96.tokens[static_cast<Sz>(r) * 96U + static_cast<Sz>(c)];
                tok128_zero[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
            }
            for (int c = 96; c < 128; ++c) {
                const float pv = ((r + c) & 1) ? 3.75F : -2.5F;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = __float2bfloat16(pv);
            }
        }

        DevArr<Bf16> d_t96(sb96.tokens.size()), d_t128_z(tok128_zero.size()),
            d_t128_p(tok128_pert.size());
        DevArr<std::int8_t> d_desc(sb96.desc.size());
        DevArr<std::uint32_t> d_off(sb96.offsets.size()), d_ev(sb96.events.size());
        DevArr<std::uint8_t> d_lc(sb96.lcs.size());
        DevArr<std::int32_t> d_evl(sb96.ev_lens.size());
        d_t96.upload(sb96.tokens);
        d_t128_z.upload(tok128_zero);
        d_t128_p.upload(tok128_pert);
        d_desc.upload(sb96.desc);
        d_off.upload(sb96.offsets);
        d_lc.upload(sb96.lcs);
        d_ev.upload(sb96.events);
        d_evl.upload(sb96.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_cfg, B, sb96.TC, true);
        ws_new.allocate(new_cfg, B, sb96.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb96.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb96.T_ev;
        fin.event_stride = sb96.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t96.get();
        v72_model_forward(m_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_lg(static_cast<Sz>(sb96.TC)), leg_rk(static_cast<Sz>(B) * 16U);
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
        std::vector<float> z_lg(static_cast<Sz>(sb96.TC)), z_rk(static_cast<Sz>(B) * 16U);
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
        std::vector<float> p_lg(static_cast<Sz>(sb96.TC)), p_rk(static_cast<Sz>(B) * 16U);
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

    // 2. Legacy v4 [W, 104] PrivQCritic -> [W, 144] PrivQCritic zero-init backward compatibility.
    {
        V72ModelConfig leg_qcfg = v72_priv_qcritic_14m_config();
        leg_qcfg.wire_width = 104;
        leg_qcfg.enable_dist_q_rank4 = true;
        V72ModelConfig new_qcfg = v72_priv_qcritic_14m_config();
        new_qcfg.enable_dist_q_rank4 = true;
        ASSERT_EQ(new_qcfg.wire_width, 144);

        V72ModelParams q_leg, q_new;
        q_leg.allocate_and_init(leg_qcfg, 72995ULL, true);
        q_new.allocate_and_init(new_qcfg, 99995ULL, true);

        const std::string leg_qpath =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_privq_w104.safetensors");
        q_leg.save_safetensors(leg_qpath, false);
        ASSERT_NO_THROW(q_new.load_safetensors(leg_qpath, false));

        // Verify stem.w layout: 0..95 -> 0..95, 96..103 -> 128..135, 96..127 & 136..143 == 0.0F!
        const int W = new_qcfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 104U);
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
            for (int c = 0; c < 96; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 104U + static_cast<Sz>(c)]
                );
            }
            for (int c = 96; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
            for (int c = 0; c < 8; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)],
                    h_leg_stem[static_cast<Sz>(r) * 104U + static_cast<Sz>(96 + c)]
                );
            }
            for (int c = 136; c < 144; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb104 = SyntheticBatch::make(B, 104, 72996U);
        std::vector<Bf16> tok144_zero(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok144_pert(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 96; ++c) {
                const Bf16 v = sb104.tokens[static_cast<Sz>(r) * 104U + static_cast<Sz>(c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
            }
            for (int c = 0; c < 8; ++c) {
                const Bf16 v = sb104.tokens[static_cast<Sz>(r) * 104U + static_cast<Sz>(96 + c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
            }
            for (int c = 96; c < 128; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.0F : -3.25F);
            }
            for (int c = 136; c < 144; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? -2.75F : 3.5F);
            }
        }

        DevArr<Bf16> d_t104(sb104.tokens.size()), d_t144_z(tok144_zero.size()),
            d_t144_p(tok144_pert.size());
        DevArr<std::int8_t> d_desc(sb104.desc.size());
        DevArr<std::uint32_t> d_off(sb104.offsets.size()), d_ev(sb104.events.size());
        DevArr<std::uint8_t> d_lc(sb104.lcs.size());
        DevArr<std::int32_t> d_evl(sb104.ev_lens.size());
        d_t104.upload(sb104.tokens);
        d_t144_z.upload(tok144_zero);
        d_t144_p.upload(tok144_pert);
        d_desc.upload(sb104.desc);
        d_off.upload(sb104.offsets);
        d_lc.upload(sb104.lcs);
        d_ev.upload(sb104.events);
        d_evl.upload(sb104.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_qcfg, B, sb104.TC, true);
        ws_new.allocate(new_qcfg, B, sb104.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb104.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb104.T_ev;
        fin.event_stride = sb104.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t104.get();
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
        std::filesystem::remove(leg_qpath);
    }
}
