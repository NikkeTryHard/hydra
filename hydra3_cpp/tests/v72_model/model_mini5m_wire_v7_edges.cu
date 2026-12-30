
#include "model_test_support.hpp"

TEST(V72Model, Mini5mWireV7Directed24EdgeAndS3C) {
    // 1. Verify all 7.3-Mini presets match exact v72_estimate_param_count() across slices.
    for (const char* preset : {"4m", "5m", "5m_clean", "6m"}) {
        V72ModelConfig c = v72_actor_config_from_name(preset);
        c.directed_graph_bias = true;
        c.enable_s3_equiv = true;
        c.enable_cand_direct = true;
        c.enable_cand_target = true;
        c.enable_reading_heads = true;
        V72ModelParams m;
        m.allocate_and_init(c, 73501ULL, true);
        Sz sum_numel = 0U;
        for (const auto& sl : m.slices) {
            sum_numel += sl.numel;
        }
        EXPECT_EQ(sum_numel, v72_estimate_param_count(c)) << "preset=" << preset;
        EXPECT_EQ(c.width, 256);
        EXPECT_EQ(c.wire_version, 7);
        EXPECT_EQ(c.effective_max_events(), kV73MaxEvents);
        EXPECT_EQ(c.graph_edge_types(), kV73GraphEdgeTypesDirected);
    }

    // 2. Full 5m Actor with wire v7, 96-event GRU, 24-edge directed b_graph, S3-C, M4b, M4c, Reading.
    V72ModelConfig cfg = v72_actor_config_from_name("5m");
    cfg.directed_graph_bias = true;
    cfg.enable_s3_equiv = true;
    cfg.enable_cand_direct = true;
    cfg.enable_cand_target = true;
    cfg.enable_reading_heads = true;

    V72ModelParams model;
    model.allocate_and_init(cfg, 73502ULL, true);

    auto find_slice = [&](const std::string& name) -> const V72TensorSlice* {
        for (const auto& sl : model.slices) {
            if (sl.name == name) {
                return &sl;
            }
        }
        return nullptr;
    };
    auto slice_l2 = [&](const std::string& name, const float* base) -> double {
        const auto* sl = find_slice(name);
        if (sl == nullptr) {
            ADD_FAILURE() << "missing slice " << name;
            return -1.0;
        }
        std::vector<float> h(sl->numel);
        EXPECT_EQ(
            cudaMemcpy(
                h.data(),
                base + sl->offset,
                sl->numel * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        double ss = 0.0;
        for (float v : h) {
            EXPECT_TRUE(std::isfinite(v)) << name;
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        return std::sqrt(ss);
    };

    // Exact TPU safetensors key names & shapes + zero-init invariant on all new v7.3/7.4 keys.
    ASSERT_NE(find_slice("scorer.w_hero_seat"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_hero_seat")->shape, (std::vector<Sz>{256U, 256U}));
    ASSERT_NE(find_slice("stem.w_ext"), nullptr);
    EXPECT_EQ(find_slice("stem.w_ext")->shape, (std::vector<Sz>{256U, 16U}));
    ASSERT_NE(find_slice("layers.0.b_graph"), nullptr);
    EXPECT_EQ(find_slice("layers.0.b_graph")->shape, (std::vector<Sz>{4U, 24U}));
    ASSERT_NE(find_slice("scorer.chi_geom_emb"), nullptr);
    EXPECT_EQ(find_slice("scorer.chi_geom_emb")->shape, (std::vector<Sz>{3U, 256U}));
    ASSERT_NE(find_slice("scorer.w_cand_feat"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_cand_feat")->shape, (std::vector<Sz>{256U, 16U}));
    ASSERT_NE(find_slice("scorer.w_cand_direct"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_cand_direct")->shape, (std::vector<Sz>{13U, 16U}));
    ASSERT_NE(find_slice("cand_target.w"), nullptr);
    EXPECT_EQ(find_slice("cand_target.w")->shape, (std::vector<Sz>{4U, 256U}));
    ASSERT_NE(find_slice("cand_target.b"), nullptr);
    EXPECT_EQ(find_slice("cand_target.b")->shape, (std::vector<Sz>{4U}));
    ASSERT_NE(find_slice("reading.w_opp_seat"), nullptr);
    EXPECT_EQ(find_slice("reading.w_opp_seat")->shape, (std::vector<Sz>{8U, 256U}));
    ASSERT_NE(find_slice("reading.b_opp_seat"), nullptr);
    EXPECT_EQ(find_slice("reading.b_opp_seat")->shape, (std::vector<Sz>{8U}));
    ASSERT_NE(find_slice("reading.w_tile_dpts"), nullptr);
    EXPECT_EQ(find_slice("reading.w_tile_dpts")->shape, (std::vector<Sz>{3U, 256U}));
    ASSERT_NE(find_slice("reading.b_tile_dpts"), nullptr);
    EXPECT_EQ(find_slice("reading.b_tile_dpts")->shape, (std::vector<Sz>{3U}));

    for (const char* zkey :
         {"scorer.w_hero_seat",
          "stem.w_ext",
          "scorer.chi_geom_emb",
          "scorer.w_cand_feat",
          "scorer.w_cand_direct",
          "cand_target.w",
          "cand_target.b",
          "reading.w_opp_seat",
          "reading.b_opp_seat",
          "reading.w_tile_dpts",
          "reading.b_tile_dpts"}) {
        EXPECT_EQ(slice_l2(zkey, model.master_f32), 0.0) << zkey;
    }

    // Build wire v7 synthetic batch with 96 events, tok_ext, cand_feat, and Chi-L/M/R descriptors.
    auto sb = SyntheticBatch::make(4, cfg.wire_width, 73503U);
    for (int c = 0; c < sb.TC; ++c) {
        if ((c % 3) == 0) {
            auto* row = &sb.desc[static_cast<Sz>(c) * 16U];
            row[1] = 4;  // Chi
            const int mode = (c / 3) % 3;
            const int pri = 4;  // 5m
            row[3] = static_cast<std::int8_t>(pri);
            if (mode == 0) {
                row[7] = static_cast<std::int8_t>(pri + 1);
                row[8] = static_cast<std::int8_t>(pri + 2);
            } else if (mode == 1) {
                row[7] = static_cast<std::int8_t>(pri - 1);
                row[8] = static_cast<std::int8_t>(pri + 1);
            } else {
                row[7] = static_cast<std::int8_t>(pri - 2);
                row[8] = static_cast<std::int8_t>(pri - 1);
            }
            row[9] = -1;
            row[10] = -1;
        }
    }
    std::mt19937 rng(73504U);
    std::normal_distribution<float> nd(0.0F, 0.4F);
    std::vector<Bf16> h_tok_ext(static_cast<Sz>(sb.B) * 39U * 16U);
    for (auto& x : h_tok_ext) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<Bf16> h_cand_feat(static_cast<Sz>(sb.TC) * 16U);
    for (auto& x : h_cand_feat) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<std::uint32_t> h_ev96(static_cast<Sz>(sb.B) * 96U, 0U);
    std::vector<std::int32_t> h_evl96(static_cast<Sz>(sb.B), 84);
    for (int b = 0; b < sb.B; ++b) {
        for (int t = 0; t < 84; ++t) {
            const std::uint32_t seat = static_cast<std::uint32_t>((b + t) & 3);
            const std::uint32_t kind = static_cast<std::uint32_t>(1 + (t % 8));
            const std::uint32_t tile = static_cast<std::uint32_t>((b * 5 + t * 3) % 37);
            h_ev96[static_cast<Sz>(b) * 96U + static_cast<Sz>(t)] =
                seat | (kind << 2U) | (tile << 6U);
        }
    }
    std::vector<float> h_ct_tgt(static_cast<Sz>(sb.TC) * 4U, 0.0F);
    std::vector<float> h_ct_mask(static_cast<Sz>(sb.TC), 1.0F);
    for (int c = 0; c < sb.TC; ++c) {
        h_ct_tgt[static_cast<Sz>(c) * 4U + 0U] = (c & 1) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 2U] = ((c % 4) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 3U] = static_cast<float>((c % 5) - 2) * 0.7F;
    }
    std::vector<float> h_rd_opp(static_cast<Sz>(sb.B) * 3U * 8U, 0.0F);
    for (int r = 0; r < sb.B * 3; ++r) {
        auto* row = &h_rd_opp[static_cast<Sz>(r) * 8U];
        row[0] = (r & 1) ? 1.0F : 0.0F;
        row[1 + (r % 4)] = 1.0F;
        row[5] = ((r % 3) == 0) ? 1.0F : 0.0F;
        row[6] = 0.35F;
        row[7] = 0.20F;
    }
    std::vector<float> h_rd_tile(static_cast<Sz>(sb.B) * 34U * 3U, 0.0F);
    for (int r = 0; r < sb.B * 34; ++r) {
        auto* row = &h_rd_tile[static_cast<Sz>(r) * 3U];
        row[0] = ((r % 5) == 0) ? 0.6F : 0.05F;
        row[1] = ((r % 7) == 0) ? 1.0F : 0.0F;
        row[2] = ((r % 11) == 0) ? 1.0F : 0.0F;
    }

    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(model);

    DevArr<Bf16> d_tok(sb.tokens.size()), d_ext(h_tok_ext.size()), d_cf(h_cand_feat.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(h_ev96.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
    DevArr<std::int32_t> d_evl(h_evl96.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_hlg(sb.hlgauss.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size());
    DevArr<float> d_ct(h_ct_tgt.size()), d_ctm(h_ct_mask.size());
    DevArr<float> d_ropp(h_rd_opp.size()), d_rtile(h_rd_tile.size()), d_loss(7U);

    d_tok.upload(sb.tokens);
    d_ext.upload(h_tok_ext);
    d_cf.upload(h_cand_feat);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(h_ev96);
    d_evl.upload(h_evl96);
    d_tlog.upload(sb.teacher_logits);
    d_rk.upload(sb.rank4);
    d_hlg.upload(sb.hlgauss);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);
    d_b2w.upload(sb.b2_wait);
    d_b2d.upload(sb.b2_danger);
    d_ct.upload(h_ct_tgt);
    d_ctm.upload(h_ct_mask);
    d_ropp.upload(h_rd_opp);
    d_rtile.upload(h_rd_tile);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = 96;
    fin.event_stride = 96;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_targets = d_hlg.get();
    tgt.hlgauss_weight = 0.25F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 0.2F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 0.1F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 0.1F;
    tgt.b2_pos_weight = 4.0F;
    tgt.cand_target_targets = d_ct.get();
    tgt.cand_target_mask = d_ctm.get();
    tgt.cand_target_weight = 0.25F;
    tgt.read_opp_targets = d_ropp.get();
    tgt.read_tile_targets = d_rtile.get();
    tgt.read_target_weight = 0.25F;

    for (int step = 1; step <= 3; ++step) {
        model.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(model, ws, fin, fout, true, nullptr);
        ASSERT_NE(fout.cand_target_logits, nullptr);
        ASSERT_NE(fout.read_opp_logits, nullptr);
        ASSERT_NE(fout.read_tile_logits, nullptr);
        v72_model_backward_and_loss(model, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        if (step == 1) {
            for (const char* gkey :
                 {"stem.w_ext",
                  "layers.0.b_graph",
                  "scorer.w_hero_seat",
                  "scorer.chi_geom_emb",
                  "scorer.w_cand_feat",
                  "scorer.w_cand_direct",
                  "cand_target.w",
                  "cand_target.b",
                  "reading.w_opp_seat",
                  "reading.b_opp_seat",
                  "reading.w_tile_dpts",
                  "reading.b_tile_dpts"}) {
                EXPECT_GT(slice_l2(gkey, model.grad_f32), 1.0e-6) << gkey;
            }
            // Verify directed 24-edge upper edges (16..23) receive non-zero gradients!
            const auto* bg_sl = find_slice("layers.0.b_graph");
            ASSERT_NE(bg_sl, nullptr);
            std::vector<float> h_dbg(bg_sl->numel);
            ASSERT_EQ(
                cudaMemcpy(
                    h_dbg.data(),
                    model.grad_f32 + bg_sl->offset,
                    bg_sl->numel * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            double upper_ss = 0.0;
            for (int h = 0; h < cfg.heads; ++h) {
                for (int e = 16; e < 24; ++e) {
                    const double v = static_cast<double>(h_dbg[static_cast<Sz>(h * 24 + e)]);
                    upper_ss += v * v;
                }
            }
            EXPECT_GT(std::sqrt(upper_ss), 1.0e-6);
        }

        V72OptConfig oc{};
        oc.lr_muon = 1.0e-3F;
        oc.lr_adamw = 1.0e-3F;
        oc.v73_new_layer_lr_mult = 4.5F;
        oc.step_idx = step;
        v72_model_optimizer_step(model, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ls = d_loss.download();
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(std::isfinite(ls[static_cast<Sz>(i)]));
        }
    }

    // 3. Verify S3-C exact 3-suit symmetry on master_f32 AND weight_bf16 after optimizer updates!
    auto check_s3_tied = [&]() {
        const auto check_rows3xN = [&](const std::string& name, int row_off, int br, int cols) {
            const auto* sl = find_slice(name);
            ASSERT_NE(sl, nullptr);
            std::vector<float> hf(sl->numel);
            std::vector<Bf16> hb(sl->numel);
            ASSERT_EQ(
                cudaMemcpy(
                    hf.data(),
                    model.master_f32 + sl->offset,
                    sl->numel * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(
                    hb.data(),
                    model.weight_bf16 + sl->offset,
                    sl->numel * 2U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int r = 0; r < br; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const Sz i0 = static_cast<Sz>((row_off + r) * cols + c);
                    const Sz i1 = static_cast<Sz>((row_off + br + r) * cols + c);
                    const Sz i2 = static_cast<Sz>((row_off + 2 * br + r) * cols + c);
                    EXPECT_FLOAT_EQ(hf[i0], hf[i1]) << name;
                    EXPECT_FLOAT_EQ(hf[i0], hf[i2]) << name;
                    EXPECT_FLOAT_EQ(__bfloat162float(hb[i0]), __bfloat162float(hb[i1])) << name;
                    EXPECT_FLOAT_EQ(__bfloat162float(hb[i0]), __bfloat162float(hb[i2])) << name;
                }
            }
        };
        check_rows3xN("stem.pos_emb", 0, 9, cfg.width);
        check_rows3xN("event_gru.emb_table", 14, 9, cfg.event_dim);
        check_rows3xN("event_gru.emb_table", 48, 1, cfg.event_dim);
        check_rows3xN("belief.w_b1_red5", 0, kV72BeliefRank, cfg.width);
        const auto* b1b = find_slice("belief.b1_bias");
        ASSERT_NE(b1b, nullptr);
        std::vector<float> hf(b1b->numel);
        ASSERT_EQ(
            cudaMemcpy(
                hf.data(),
                model.master_f32 + b1b->offset,
                b1b->numel * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int z = 0; z < 4; ++z) {
            for (int r = 0; r < 9; ++r) {
                EXPECT_FLOAT_EQ(
                    hf[static_cast<Sz>(z * 37 + r)],
                    hf[static_cast<Sz>(z * 37 + 9 + r)]
                );
                EXPECT_FLOAT_EQ(
                    hf[static_cast<Sz>(z * 37 + r)],
                    hf[static_cast<Sz>(z * 37 + 18 + r)]
                );
            }
            EXPECT_FLOAT_EQ(hf[static_cast<Sz>(z * 37 + 34)], hf[static_cast<Sz>(z * 37 + 35)]);
            EXPECT_FLOAT_EQ(hf[static_cast<Sz>(z * 37 + 34)], hf[static_cast<Sz>(z * 37 + 36)]);
        }
    };
    check_s3_tied();

    // Perturb suit 0 of stem.pos_emb & re-project explicitly via v72_project_s3_equiv().
    const float pert = 1.25F;
    ASSERT_EQ(
        cudaMemcpy(model.f32.pos_emb, &pert, sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    v72_project_s3_equiv(model, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    check_s3_tied();

    // 4. Safetensors v7 roundtrip (verifies wire_version="7" and bit-exact logits).
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_5m_v7.safetensors");
    model.save_safetensors(ckpt, false);
    model.sync_bf16_from_f32(nullptr);
    V72ModelParams re;
    re.allocate_and_init(cfg, 99123ULL, false);
    ASSERT_NO_THROW(re.load_safetensors(ckpt, false));
    V72ForwardOutput oa{}, ob{};
    v72_model_forward(model, ws, fin, oa, false, nullptr);
    std::vector<float> la(static_cast<Sz>(sb.TC)), lb(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(la.data(), oa.action_logits, la.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_forward(re, ws, fin, ob, false, nullptr);
    ASSERT_EQ(
        cudaMemcpy(lb.data(), ob.action_logits, lb.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (Sz i = 0U; i < la.size(); ++i) {
        EXPECT_FLOAT_EQ(la[i], lb[i]);
    }
    std::filesystem::remove(ckpt);
}
