
#include "model_test_support.hpp"

TEST(V72Model, P0B1Norm90FdGradcheckEventGruInitAdamWMaskNonfiniteAndAtomicCkpt) {
    const auto cfg = v72_actor_config_from_name("14m");
    V72ModelParams m;
    m.allocate_and_init(cfg, 72910ULL, true);

    auto download_slice = [&](const std::string& name, const float* base) -> std::vector<float> {
        for (const auto& sl : m.slices) {
            if (sl.name == name) {
                std::vector<float> h(sl.numel);
                EXPECT_EQ(
                    cudaMemcpy(
                        h.data(),
                        base + sl.offset,
                        sl.numel * sizeof(float),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                return h;
            }
        }
        ADD_FAILURE() << "missing slice " << name;
        return {};
    };
    auto vec_std = [](const std::vector<float>& v) -> double {
        double mean = 0.0;
        for (float x : v) {
            mean += static_cast<double>(x);
        }
        mean /= static_cast<double>(v.size());
        double var = 0.0;
        for (float x : v) {
            const double d = static_cast<double>(x) - mean;
            var += d * d;
        }
        return std::sqrt(var / static_cast<double>(v.size()));
    };

    // 1. Event-GRU scratch init: Causal-Dirac dw1/dw2 (k=0..3 ~ N(0, 0.08), newest tap k=4 ~
    //    +sqrt(2) + N(0, 0.08)) and gru_wx/wh ~ 1/sqrt(128) ≈ 0.0884.
    auto check_dw_causal_dirac = [&](const std::string& name) {
        const auto w = download_slice(name, m.master_f32);
        const Sz k_taps = static_cast<Sz>(cfg.event_conv_k);
        const Sz d_e = static_cast<Sz>(cfg.event_dim);
        ASSERT_EQ(w.size(), k_taps * d_e) << name;
        const Sz hist_n = (k_taps - 1U) * d_e;
        std::vector<float> hist(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(hist_n));
        std::vector<float> tap_last(w.begin() + static_cast<std::ptrdiff_t>(hist_n), w.end());
        double hist_mean = 0.0;
        for (float x : hist) {
            hist_mean += static_cast<double>(x);
        }
        hist_mean /= static_cast<double>(hist.size());
        double tap_mean = 0.0;
        for (float x : tap_last) {
            tap_mean += static_cast<double>(x);
        }
        tap_mean /= static_cast<double>(tap_last.size());
        EXPECT_NEAR(hist_mean, 0.0, 0.03) << name;
        EXPECT_GT(vec_std(hist), 0.055) << name;
        EXPECT_LT(vec_std(hist), 0.105) << name;
        EXPECT_NEAR(tap_mean, std::sqrt(2.0), 0.05) << name;
        EXPECT_GT(vec_std(tap_last), 0.055) << name;
        EXPECT_LT(vec_std(tap_last), 0.105) << name;
    };
    check_dw_causal_dirac("event_gru.dw1_w");
    check_dw_causal_dirac("event_gru.dw2_w");
    const double wx_std = vec_std(download_slice("event_gru.gru_wx", m.master_f32));
    const double wh_std = vec_std(download_slice("event_gru.gru_wh", m.master_f32));
    EXPECT_GT(wx_std, 0.080);
    EXPECT_LT(wx_std, 0.097);
    EXPECT_GT(wh_std, 0.080);
    EXPECT_LT(wh_std, 0.097);

    // 2. B1_CD1 / 90.0F normalization + exact central-FD gradcheck on belief.b1_bias + healthy EG std.
    const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72911U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(m);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_loss(7U);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = sb.T_ev;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.distill_weight = 0.0F;
    tgt.rank4_weight = 0.0F;
    tgt.hlgauss_weight = 0.0F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 1.0F;
    tgt.b2_wait_weight = 0.0F;
    tgt.b2_danger_weight = 0.0F;

    m.zero_grad(nullptr);
    ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
    V72ForwardOutput fout{};
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Verify healthy Event-GRU activation std at scratch init (was ~0.002 before fix!)
    std::vector<float> h_eg_out(static_cast<Sz>(sb.B) * 39U * 2U * static_cast<Sz>(cfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(
            h_eg_out.data(),
            ws.eg_tokens_2d_f32,
            h_eg_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    const double eg_out_std = vec_std(h_eg_out);
    EXPECT_GT(eg_out_std, 0.02);
    EXPECT_LT(eg_out_std, 2.0);

    // Verify B1 loss slot 4 is normalized (/ 90.0F -> O(0.5-1.5), NOT ~47-100!) and matches exact FD.
    const auto ls0 = d_loss.download();
    EXPECT_GT(ls0[4], 0.05F);
    EXPECT_LT(ls0[4], 3.0F);
    const auto g_b1_bias = download_slice("belief.b1_bias", m.grad_f32);
    auto eval_b1_loss = [&]() -> double {
        EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return static_cast<double>(d_loss.download()[4]);
    };
    const float fd_eps = 5.0e-2F;
    for (Sz idx : {0U, 5U, 38U, 75U, 112U, 146U}) {
        float orig = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig, m.f32.b1_bias + idx, sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float plus = orig + fd_eps;
        const float minus = orig - fd_eps;
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &plus, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double lp = eval_b1_loss();
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &minus, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double lm = eval_b1_loss();
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &orig, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double fd = (lp - lm) / (2.0 * static_cast<double>(fd_eps));
        const double an = static_cast<double>(g_b1_bias[idx]);
        // At fd_eps = 5e-2 on an O(1) FP32 loss, 1-ULP loss rounding induces ~2e-6 FD floor
        // (e.g. GH200 gh149: fd=9.53e-6 vs an=7.39e-6); use 2e-3 denom floor for small grads.
        const double denom = std::max(2.0e-3, std::max(std::fabs(fd), std::fabs(an)));
        EXPECT_LT(std::fabs(fd - an) / denom, 2.0e-2)
            << "b1_bias[" << idx << "] fd=" << fd << " an=" << an;
    }

    // 3. Region-B AdamW: nonfinite MUST skip m/v/w/bf16 completely, and elem_flags excludes pad & norm/bias WD.
    V72OptConfig ocfg{};
    ocfg.lr_muon = 1.0e-3F;
    ocfg.lr_adamw = 1.0e-3F;
    ocfg.adam_wd = 0.05F;
    ocfg.step_idx = 1;
    // Run one finite step so adam_m / adam_v are non-zero.
    m.zero_grad(nullptr);
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
    v72_model_optimizer_step(m, opt, ws, ocfg, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> pre_w(m.adamw_numel), pre_m(m.adamw_numel), pre_v(m.adamw_numel);
    ASSERT_EQ(
        cudaMemcpy(
            pre_w.data(),
            m.master_f32 + m.muon_numel,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            pre_m.data(),
            opt.adam_m_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            pre_v.data(),
            opt.adam_v_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    // Inject NaN into a gradient element and step -> Region-B w, m, v MUST stay bit-exact!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    ASSERT_EQ(
        cudaMemcpy(m.grad_f32 + m.muon_numel, &qnan, sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ocfg.step_idx = 2;
    v72_model_optimizer_step(m, opt, ws, ocfg, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> post_w(m.adamw_numel), post_m(m.adamw_numel), post_v(m.adamw_numel);
    ASSERT_EQ(
        cudaMemcpy(
            post_w.data(),
            m.master_f32 + m.muon_numel,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            post_m.data(),
            opt.adam_m_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            post_v.data(),
            opt.adam_v_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    EXPECT_EQ(pre_w, post_w);
    EXPECT_EQ(pre_m, post_m);
    EXPECT_EQ(pre_v, post_v);

    // Direct masked Cautious-AdamW phi + zero-WD unit check: 1 warp (128 floats = 32 float4s),
    // only 8 real elements (4 with allow_wd=1, 4 with allow_wd=0) + 120 padding elements!
    {
        constexpr Sz kN = 128U;
        std::vector<float> hw(kN, 0.0F), hm(kN, 0.0F), hv(kN, 0.0F), hg(kN, 0.0F);
        std::vector<std::uint8_t> h_live(kN / 4U, 0U), h_wd(kN / 4U, 0U);
        for (Sz i = 0U; i < 8U; ++i) {
            hw[i] = 2.0F;
            hg[i] = 1.0F;
        }
        h_live[0] = 0x0FU;  // lanes 0..3: live=1, wd=1
        h_wd[0] = 0x0FU;
        h_live[1] = 0x0FU;  // lanes 4..7: live=1, wd=0 (RMSNorm gamma / bias)
        h_wd[1] = 0x00U;
        DevArr<float> dw(kN), dm(kN), dv(kN), dg(kN);
        DevArr<std::uint8_t> d_live(kN / 4U), d_wd(kN / 4U);
        DevArr<std::uint32_t> dnf(1U);
        dw.upload(hw);
        dm.upload(hm);
        dv.upload(hv);
        dg.upload(hg);
        d_live.upload(h_live);
        d_wd.upload(h_wd);

        hydra3::kernels::v8::CautiousAdamWConfig ac{};
        ac.padded_numel = kN;
        ac.lr = 0.1F;
        ac.beta1 = 0.9F;
        ac.beta2 = 0.95F;
        ac.eps = 0.0F;
        ac.weight_decay = 0.5F;
        ac.max_grad_norm = 0.0F;
        ac.cautious_wd = true;
        ac.cautious_mask = true;
        hydra3::kernels::v8::CautiousAdamWViews av{};
        av.param_f32 = dw.get();
        av.m_f32 = dm.get();
        av.v_f32 = dv.get();
        av.grad_f32 = dg.get();
        av.bc1_inv = 1.0F / (1.0F - ac.beta1);
        av.bc2_inv = 1.0F / (1.0F - ac.beta2);
        av.nonfinite_dev_opt = dnf.get();
        av.live_mask4_opt = d_live.get();
        av.wd_mask4_opt = d_wd.get();
        hydra3::kernels::v8::launch_v8_cautious_adamw_vec4(ac, av, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_w = dw.download();
        // All 8 valid elements agree -> phi MUST be 1.0 (NOT 4.0 from 120 pad floats!):
        //   allow_wd=1: 2.0 - 0.1*1.0 - 0.1*0.5*2.0 = 1.8
        //   allow_wd=0: 2.0 - 0.1*1.0 - 0.0         = 1.9
        for (Sz i = 0U; i < 4U; ++i) {
            EXPECT_NEAR(got_w[i], 1.8F, 1.0e-5F);
        }
        for (Sz i = 4U; i < 8U; ++i) {
            EXPECT_NEAR(got_w[i], 1.9F, 1.0e-5F);
        }
        for (Sz i = 8U; i < kN; ++i) {
            EXPECT_EQ(got_w[i], 0.0F);
        }

        // Verify V72ModelParams exposes exact Region-B live/wd masks (1D norms/biases/attnres.q/pma_seeds -> wd=0).
        ASSERT_NE(m.adam_live_lane_mask4, nullptr);
        ASSERT_NE(m.adam_wd_lane_mask4, nullptr);
        const Sz an4 = m.adamw_numel / 4U;
        std::vector<std::uint8_t> mlive(an4), mwd(an4);
        ASSERT_EQ(
            cudaMemcpy(mlive.data(), m.adam_live_lane_mask4, an4, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(mwd.data(), m.adam_wd_lane_mask4, an4, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        auto check_mask = [&](const std::string& name, bool exp_wd) {
            for (const auto& sl : m.slices) {
                if (sl.name == name) {
                    const Sz rel = sl.offset - m.muon_numel;
                    const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
                    EXPECT_NE(mlive[rel >> 2U] & bit, 0U) << name;
                    EXPECT_EQ((mwd[rel >> 2U] & bit) != 0U, exp_wd) << name;
                    return;
                }
            }
            ADD_FAILURE() << "missing slice " << name;
        };
        check_mask("stem.w", true);
        check_mask("stem.gamma", false);
        check_mask("final_norm.gamma", false);
        check_mask("attnres.q.0", false);
        check_mask("critic.pma_seeds", false);
        check_mask("critic.alpha_sb1", false);
        check_mask("scorer.b_out", false);
        check_mask("belief.b1_bias", false);
        check_mask("belief.w_b1_seat", true);

        // Verify Region-B AdamW applies 5.0x LR multiplier exclusively to event_gru.dw1_w & dw2_w.
        V72ModelParams m_dw;
        m_dw.allocate_and_init(cfg, 72919ULL, false);
        V72OptState opt_dw;
        opt_dw.allocate(m_dw);
        ASSERT_EQ(cudaMemset(m_dw.master_f32, 0, m_dw.total_numel * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(m_dw.grad_f32, 0, m_dw.total_numel * sizeof(float)), cudaSuccess);
        auto slice_off = [&](const std::string& name) -> Sz {
            for (const auto& sl : m_dw.slices) {
                if (sl.name == name) {
                    return sl.offset;
                }
            }
            ADD_FAILURE() << "missing slice " << name;
            return 0U;
        };
        const Sz off_dw1w = slice_off("event_gru.dw1_w");
        const Sz off_dw2w = slice_off("event_gru.dw2_w");
        const Sz off_dw1b = slice_off("event_gru.dw1_b");
        const Sz off_dw2b = slice_off("event_gru.dw2_b");
        const Sz off_gru_wx = slice_off("event_gru.gru_wx");
        const Sz off_stem_w = slice_off("stem.w");
        const float init_val = 2.0F;
        const float grad_val = 1.0F;
        for (Sz off : {off_dw1w, off_dw2w, off_dw1b, off_dw2b, off_gru_wx, off_stem_w}) {
            ASSERT_EQ(
                cudaMemcpy(m_dw.master_f32 + off, &init_val, sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(m_dw.grad_f32 + off, &grad_val, sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
        V72OptConfig oc_dw{};
        oc_dw.lr_muon = 1.0e-3F;
        oc_dw.lr_adamw = 1.0e-3F;
        oc_dw.adam_wd = 0.1F;
        oc_dw.max_grad_norm = 0.0F;
        oc_dw.cautious_wd = false;
        oc_dw.cautious_mask = false;
        oc_dw.step_idx = 1;
        v72_model_optimizer_step(m_dw, opt_dw, ws, oc_dw, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto read_f32 = [&](Sz off) -> float {
            float v = 0.0F;
            EXPECT_EQ(
                cudaMemcpy(&v, m_dw.master_f32 + off, sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            return v;
        };
        // dw1_w & dw2_w: lr=5e-3, wd=0.1 => 2.0 - 5e-3*1.0 - 5e-3*0.1*2.0 = 1.994.
        EXPECT_NEAR(read_f32(off_dw1w), 1.994F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_dw2w), 1.994F, 1.0e-5F);
        // stem.w & gru_wx: lr=1e-3, wd=0.1 => 2.0 - 1e-3*1.0 - 1e-3*0.1*2.0 = 1.9988.
        EXPECT_NEAR(read_f32(off_stem_w), 1.9988F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_gru_wx), 1.9988F, 1.0e-5F);
        // dw1_b & dw2_b: lr=1e-3, wd=0.0 => 2.0 - 1e-3*1.0 = 1.999.
        EXPECT_NEAR(read_f32(off_dw1b), 1.999F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_dw2b), 1.999F, 1.0e-5F);
    }

    // 4. Atomic checkpointing + __metadata__ + exact shape & dtype validation!
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_p0_meta.safetensors");
    const std::string tmp_ckpt = ckpt + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const std::map<std::string, std::string> meta = {
        {"git_sha", "deadbeef"},
        {"arch", "14m"},
        {"note", "quoted \"meta\"\nline2"},
    };
    m.save_safetensors(ckpt, false, &meta);
    EXPECT_FALSE(std::filesystem::exists(tmp_ckpt));
    EXPECT_TRUE(std::filesystem::exists(ckpt));

    // Verify header contains __metadata__ and reloads cleanly into fresh model.
    std::ifstream ifs(ckpt, std::ios::binary);
    ASSERT_TRUE(ifs.good());
    std::uint64_t hlen = 0ULL;
    ifs.read(reinterpret_cast<char*>(&hlen), 8);
    std::string hstr(static_cast<Sz>(hlen), '\0');
    ifs.read(hstr.data(), static_cast<std::streamsize>(hlen));
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();
    EXPECT_NE(hstr.find("\"__metadata__\":"), std::string::npos);
    EXPECT_NE(hstr.find("\"git_sha\":\"deadbeef\""), std::string::npos);
    EXPECT_NE(hstr.find("\"wire_version\":\"6\""), std::string::npos);
    EXPECT_NE(hstr.find("\"wire_features_v2\":\"true\""), std::string::npos);

    V72ModelParams m_re;
    m_re.allocate_and_init(cfg, 12345ULL, false);
    EXPECT_NO_THROW(m_re.load_safetensors(ckpt, false));

    // Helper to rewrite header with modified JSON string (same tensor payload bytes).
    auto write_tampered = [&](const std::string& dst, std::string mod_hdr) {
        while ((mod_hdr.size() % 8U) != 0U) {
            mod_hdr.push_back(' ');
        }
        const std::uint64_t nh = static_cast<std::uint64_t>(mod_hdr.size());
        std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(&nh), 8);
        ofs.write(mod_hdr.data(), static_cast<std::streamsize>(mod_hdr.size()));
        ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
    };

    // Transposed shape [128, 384] instead of [384, 128] on stem.w (IDENTICAL byte size!) -> MUST throw!
    const std::string bad_shape_ckpt =
        hydra3::v72::test_util::tmp_path("test_v72_p0_bad_shape.safetensors");
    {
        std::string sh_hdr = hstr;
        const std::string old_s = "\"stem.w\":{\"dtype\":\"F32\",\"shape\":[384,128]";
        const std::string new_s = "\"stem.w\":{\"dtype\":\"F32\",\"shape\":[128,384]";
        const Sz p = sh_hdr.find(old_s);
        ASSERT_NE(p, std::string::npos);
        sh_hdr.replace(p, old_s.size(), new_s);
        write_tampered(bad_shape_ckpt, sh_hdr);
        EXPECT_THROW(m_re.load_safetensors(bad_shape_ckpt, false), std::runtime_error);
    }

    // Wrong dtype "BF16" instead of "F32" on stem.w -> MUST throw!
    const std::string bad_dtype_ckpt =
        hydra3::v72::test_util::tmp_path("test_v72_p0_bad_dtype.safetensors");
    {
        std::string dt_hdr = hstr;
        const Sz p = dt_hdr.find("\"stem.w\":{\"dtype\":\"F32\"");
        ASSERT_NE(p, std::string::npos);
        dt_hdr.replace(p, 23U, "\"stem.w\":{\"dtype\":\"BF16\"");
        write_tampered(bad_dtype_ckpt, dt_hdr);
        EXPECT_THROW(m_re.load_safetensors(bad_dtype_ckpt, false), std::runtime_error);
    }

    std::filesystem::remove(ckpt);
    std::filesystem::remove(bad_shape_ckpt);
    std::filesystem::remove(bad_dtype_ckpt);
}
