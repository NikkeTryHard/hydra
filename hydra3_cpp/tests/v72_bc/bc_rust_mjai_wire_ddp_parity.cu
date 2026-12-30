#include "bc_test_support.hpp"

#ifdef HYDRA3_HAS_BC_RUST

constexpr const char* kRealisticMjaiGame = R"json({"type":"start_game"}
{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyoutaku":0,"oya":0,"scores":[25000,25000,25000,25000],"dora_marker":"4m","tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","5mr","5m","E","S"],["E","E","4m","6m","8m","4p","6p","8p","4s","6s","8s","N","C"],["1m","3m","7m","1p","3p","7p","1s","3s","7s","S","N","P","F"],["2m","4m","9m","2p","4p","9p","2s","4s","9s","W","N","P","F"]]}
{"type":"tsumo","actor":0,"pai":"W"}
{"type":"dahai","actor":0,"pai":"E","tsumogiri":false}
{"type":"pon","actor":1,"target":0,"pai":"E","consumed":["E","E"]}
{"type":"dahai","actor":1,"pai":"C","tsumogiri":false}
{"type":"tsumo","actor":2,"pai":"C"}
{"type":"dahai","actor":2,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":3,"pai":"C"}
{"type":"dahai","actor":3,"pai":"C","tsumogiri":true}
{"type":"tsumo","actor":0,"pai":"S"}
{"type":"reach","actor":0}
{"type":"dahai","actor":0,"pai":"W","tsumogiri":false}
{"type":"reach_accepted","actor":0}
{"type":"tsumo","actor":1,"pai":"P"}
{"type":"dahai","actor":1,"pai":"P","tsumogiri":true}
{"type":"tsumo","actor":2,"pai":"F"}
{"type":"dahai","actor":2,"pai":"S","tsumogiri":false}
{"type":"hora","actor":0,"target":2,"pai":"S","scores":[36000,25000,14000,25000]}
{"type":"end_kyoku"}
{"type":"end_game"}
)json";

double extract_json_number(const std::string& line, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const Sz pos = line.find(pat);
    if (pos == std::string::npos) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const char* beg = line.c_str() + pos + pat.size();
    char* end = nullptr;
    const double val = std::strtod(beg, &end);
    if (end == beg) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return val;
}

TEST(V72Bc, RustMjaiToWireV7EndToEndParity) {
    mahcu::TableSet tables_owner{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tables_owner, err)) << err;

    const std::string mjai(kRealisticMjaiGame);
    H3BcReplayV72Result rep{};
    ASSERT_EQ(
        h3_bc_replay_v72_bytes(
            reinterpret_cast<const std::uint8_t*>(mjai.data()),
            mjai.size(),
            &rep
        ),
        0
    ) << h3_bc_last_error();

    struct ReplayGuard {
        H3BcReplayV72Result* r;

        ~ReplayGuard() {
            h3_bc_replay_v72_free(r);
        }
    } rguard{&rep};

    ASSERT_GT(rep.decisions_len, 0U);
    const int N = static_cast<int>(rep.decisions_len);
    const Sz nu = static_cast<Sz>(N);
    const U32 cap_cands = static_cast<U32>(N) * 64U;

    std::vector<mahcu::State> h_states(nu);
    std::vector<std::uint8_t> h_aid(nu);
    std::vector<std::uint8_t> h_seat(nu);
    std::vector<std::uint8_t> h_ranks_abs(nu * 4U);
    for (int i = 0; i < N; ++i) {
        const H3BcV72RawDecision& raw = rep.decisions[i];
        v72_bc_raw_to_mahcu_state(raw, h_states[static_cast<Sz>(i)], &tables_owner.view);
        h_aid[static_cast<Sz>(i)] = raw.chosen_action_id;
        h_seat[static_cast<Sz>(i)] = raw.pub.seat;
        for (int p = 0; p < 4; ++p) {
            h_ranks_abs[static_cast<Sz>(i) * 4U + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    }

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables_owner.view, ecfg, N, 742026ULL, false);

    DevBuf<std::uint16_t> d_tok71(nu * static_cast<Sz>(mahcu::kTokenFloatsV71));
    DevBuf<std::int8_t> d_desc_dense(nu * 125U * 16U);
    DevBuf<std::int8_t> d_desc_comp(static_cast<Sz>(cap_cands) * 16U);
    DevBuf<U32> d_off(nu);
    DevBuf<std::uint8_t> d_lc(nu);
    DevBuf<U32> d_tc2(2U);
    DevBuf<std::uint16_t> d_tok72_pub(nu * static_cast<Sz>(kV72PublicWireFloats));
    DevBuf<std::uint16_t> d_tok72_priv(nu * static_cast<Sz>(kV72PrivWireFloats));
    DevBuf<std::uint16_t> d_tok_ext(nu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
    DevBuf<std::uint16_t> d_cand_feat(
        static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols)
    );
    DevBuf<U32> d_ev(nu * static_cast<Sz>(kV73MaxEvents));
    DevBuf<std::int32_t> d_ev_lens(nu);
    DevBuf<float> d_b1(nu * 148U);
    DevBuf<float> d_b1_rows(nu * 4U);
    DevBuf<float> d_b1_cols(nu * 37U);
    DevBuf<U64> d_b2_wait(nu * 3U);
    DevBuf<U64> d_b2_danger(nu * 3U);

    batch.upload_states_async(h_states.data(), N, nullptr);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_tok71.p;
    pv.desc_i8 = d_desc_dense.p;
    pv.tok_v72_pub_bf16 = d_tok72_pub.p;
    pv.events_u32 = d_ev.p;
    pv.event_lens = d_ev_lens.p;
    pv.tok_v72_priv_bf16 = d_tok72_priv.p;
    pv.b1_cd1_4x37 = d_b1.p;
    pv.b1_row_sums_4 = d_b1_rows.p;
    pv.b1_col_sums_37 = d_b1_cols.p;
    pv.b2_wait_u64 = d_b2_wait.p;
    pv.b2_danger_u64 = d_b2_danger.p;
    pv.tok_ext_bf16 = d_tok_ext.p;
    pv.cand_feat_bf16 = d_cand_feat.p;
    pv.max_events = kV73MaxEvents;
    pv.compact_desc_i8 = d_desc_comp.p;
    pv.compact_offsets = d_off.p;
    pv.compact_lc = d_lc.p;
    pv.d_tc2_out = d_tc2.p;
    pv.compact_cap_cands = cap_cands;
    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a(true);
        batch.encode_packet_v72_dense_async(pv, nullptr);
    }

    DevBuf<std::uint8_t> d_aid(h_aid);
    DevBuf<std::uint8_t> d_seat(h_seat);
    DevBuf<std::uint8_t> d_ranks_abs(h_ranks_abs);
    DevBuf<std::uint8_t> d_chosen_idx(nu);
    DevBuf<std::uint8_t> d_rank4_rel(nu * 4U);
    DevBuf<U32> d_mm(1U);

    bc_test::launch_match_chosen(
        {d_desc_comp.p,
         d_off.p,
         d_lc.p,
         d_aid.p,
         d_ranks_abs.p,
         d_seat.p,
         nullptr,
         d_chosen_idx.p,
         d_rank4_rel.p,
         nullptr,
         d_mm.p,
         N},
        nullptr
    );
    ck(cudaDeviceSynchronize(), "e2e parity sync");

    const auto got_tc2 = d_tc2.dl();
    const auto got_lc = d_lc.dl();
    const auto got_ch = d_chosen_idx.dl();
    const auto got_mm = d_mm.dl();
    const U32 tc = got_tc2[0];
    ASSERT_GT(tc, 0U);
    ASSERT_LE(tc, cap_cands);

    // Zero action mismatches across the full game!
    EXPECT_EQ(got_mm[0], 0U);
    for (int i = 0; i < N; ++i) {
        EXPECT_LT(got_ch[static_cast<Sz>(i)], got_lc[static_cast<Sz>(i)]) << "decision i=" << i;
    }

    // Zero NaNs/Infs across public wire, priv wire, v7.3 tok_ext, and compact cand_feat.
    auto check_bf16_finite = [](const std::vector<std::uint16_t>& buf, Sz count, const char* tag) {
        for (Sz i = 0U; i < count; ++i) {
            const U32 u32 = static_cast<U32>(buf[i]) << 16U;
            float f = 0.0F;
            std::memcpy(&f, &u32, sizeof(f));
            ASSERT_TRUE(std::isfinite(f)) << tag << " non-finite at idx=" << i;
        }
    };
    check_bf16_finite(d_tok72_pub.dl(), d_tok72_pub.n, "tok72_pub");
    check_bf16_finite(d_tok72_priv.dl(), d_tok72_priv.n, "tok72_priv");
    check_bf16_finite(d_tok_ext.dl(), d_tok_ext.n, "tok_ext");
    check_bf16_finite(d_cand_feat.dl(), static_cast<Sz>(tc) * 16U, "cand_feat");

    // Exact unseen-tile conservation sum(b1_cd1) == |U| for every decision.
    const auto h_b1 = d_b1.dl();
    const auto h_b1_rows = d_b1_rows.dl();
    const auto h_b1_cols = d_b1_cols.dl();
    for (int i = 0; i < N; ++i) {
        const Sz iu = static_cast<Sz>(i);
        const H3BcV72RawDecision& raw = rep.decisions[i];
        const int actor = static_cast<int>(raw.pub.seat) & 3;

        double b1_total = 0.0;
        for (int z = 0; z < 4; ++z) {
            double rsum = 0.0;
            for (int f = 0; f < 37; ++f) {
                const float v = h_b1[iu * 148U + static_cast<Sz>(z) * 37U + static_cast<Sz>(f)];
                ASSERT_TRUE(std::isfinite(v));
                ASSERT_GE(v, 0.0F);
                rsum += static_cast<double>(v);
            }
            EXPECT_NEAR(rsum, static_cast<double>(h_b1_rows[iu * 4U + static_cast<Sz>(z)]), 1.0e-5)
                << "i=" << i << " row=" << z;
            b1_total += rsum;
        }
        double csum_tot = 0.0;
        for (int f = 0; f < 37; ++f) {
            double csum = 0.0;
            for (int z = 0; z < 4; ++z) {
                csum += static_cast<double>(
                    h_b1[iu * 148U + static_cast<Sz>(z) * 37U + static_cast<Sz>(f)]
                );
            }
            EXPECT_NEAR(csum, static_cast<double>(h_b1_cols[iu * 37U + static_cast<Sz>(f)]), 1.0e-5)
                << "i=" << i << " col=" << f;
            csum_tot += csum;
        }
        EXPECT_NEAR(b1_total, csum_tot, 1.0e-5) << "i=" << i;

        int opp_tiles_sum = 0;
        for (int z = 0; z < 3; ++z) {
            const int opp = (actor + 1 + z) & 3;
            int hcnt = 0;
            for (int t = 0; t < 37; ++t) {
                hcnt += static_cast<int>(raw.all_hands_with_red[opp][t]);
            }
            EXPECT_NEAR(
                static_cast<double>(h_b1_rows[iu * 4U + static_cast<Sz>(z)]),
                static_cast<double>(hcnt),
                1.0e-5
            ) << "i="
              << i << " opp_z=" << z;
            opp_tiles_sum += hcnt;
        }
        const int expected_unseen = opp_tiles_sum + static_cast<int>(raw.pub.live_wall) +
            (14 - static_cast<int>(raw.pub.dora_len));
        EXPECT_NEAR(b1_total, static_cast<double>(expected_unseen), 1.0e-4)
            << "unseen conservation failed at decision i=" << i;
    }
}

TEST(V72Bc, BcV72DdpLockstepAndCkptRoundtrip) {
    namespace fs = std::filesystem;
    const std::string root_tmp = hydra3::v72::test_util::tmp_path("test_v72_bc_ddp");
    const std::string train_dir = root_tmp + "/train";
    const std::string val_dir = root_tmp + "/val";
    const std::string out_dir = root_tmp + "/out";

    std::error_code rm_ec;
    fs::remove_all(root_tmp, rm_ec);
    fs::create_directories(train_dir);
    fs::create_directories(val_dir);
    fs::create_directories(out_dir);

    for (int g = 0; g < 8; ++g) {
        std::ofstream ofs(train_dir + "/game_" + std::to_string(g) + ".jsonl");
        ofs << kRealisticMjaiGame;
    }
    for (int g = 0; g < 2; ++g) {
        std::ofstream ofs(val_dir + "/val_game_" + std::to_string(g) + ".jsonl");
        ofs << kRealisticMjaiGame;
    }

    V72ModelConfig tiny_actor = v72_actor_5m_config();
    tiny_actor.width = 64;
    tiny_actor.depth = 2;
    tiny_actor.heads = 1;
    tiny_actor.head_dim = 64;
    tiny_actor.swiglu_ff = 128;

    V72BcConfig cfg{};
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = out_dir;
    cfg.dirs = {train_dir};
    cfg.val_dirs = {val_dir};
    cfg.tenhou_00a9_only = false;
    cfg.actor_cfg = tiny_actor;
    cfg.train_privq = true;
    cfg.qboost_4seat = true;
    cfg.critic_subsample_kyoku = false;
    cfg.gpus = 2;
    cfg.test_same_gpu = true;
    cfg.batch_size = 16;
    cfg.grad_accum = 1;
    cfg.chunk_decisions = 128;
    cfg.reservoir_decisions = 0;
    cfg.num_workers = 2;
    cfg.epochs = 2;
    cfg.max_steps = 2;
    cfg.val_max_decisions = 32;
    cfg.log_every = 1;
    cfg.val_every = 2;
    cfg.save_every = 2;
    cfg.seed = 742026ULL;
    cfg.actor_lr = 1.0e-3F;
    cfg.critic_lr = 1.0e-3F;
    cfg.warmup_frac = 0.0F;
    cfg.label_smoothing = 0.0F;

    const V72BcSummary sum = run_v72_bc_ddp(cfg);
    EXPECT_EQ(sum.steps_done, 2ULL);
    EXPECT_EQ(sum.decisions_seen, 64ULL);
    EXPECT_EQ(sum.action_mismatches, 0ULL);
    EXPECT_TRUE(std::isfinite(sum.last_train_ce));
    EXPECT_GT(sum.last_train_ce, 0.0);
    EXPECT_TRUE(std::isfinite(sum.last_train_q_ce));
    EXPECT_GT(sum.last_train_q_ce, 0.0);
    EXPECT_TRUE(std::isfinite(sum.best_val_ce));
    EXPECT_GT(sum.best_val_ce, 0.0);

    // Verify finite decreasing loss across steps 1 -> 2 in metrics.jsonl.
    {
        std::ifstream mfs(out_dir + "/metrics.jsonl");
        ASSERT_TRUE(mfs.good());
        std::vector<double> step_ces;
        for (std::string line; std::getline(mfs, line);) {
            if (!line.empty()) {
                step_ces.push_back(extract_json_number(line, "train_ce"));
            }
        }
        ASSERT_EQ(step_ces.size(), 2U);
        EXPECT_TRUE(std::isfinite(step_ces[0]));
        EXPECT_TRUE(std::isfinite(step_ces[1]));
        EXPECT_LT(step_ces[1], step_ces[0]) << "expected train_ce to decrease from step 1 ("
                                            << step_ces[0] << ") to step 2 (" << step_ces[1] << ")";
    }

    // Verify multi-rank DDP lockstep parity.
    EXPECT_LE(bc_test::last_ddp_max_abs_diff(), 1.0e-5)
        << "DDP rank weight divergence detected: max_abs_diff=" << bc_test::last_ddp_max_abs_diff();

    // Verify checkpoints exist and load cleanly via V72ModelParams::load_safetensors.
    ASSERT_TRUE(fs::exists(out_dir + "/actor.ema.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/actor.latest.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/actor.best.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.ema.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.latest.safetensors"));
    ASSERT_TRUE(fs::exists(out_dir + "/privq.best.safetensors"));

    V72ModelConfig load_acfg = tiny_actor;
    load_acfg.enable_cand_target = (cfg.cand_target_weight > 0.0F);
    V72ModelParams reloaded_actor;
    reloaded_actor.allocate_and_init(load_acfg, 999ULL, false, false);
    ASSERT_NO_THROW(reloaded_actor.load_safetensors(sum.final_actor_ckpt, false));

    V72ModelConfig load_qcfg = v72_make_priv_qcritic_for(load_acfg);
    load_qcfg.privq_factorization_a = true;
    load_qcfg.enable_dist_q_rank4 = true;
    V72ModelParams reloaded_privq;
    reloaded_privq.allocate_and_init(load_qcfg, 999ULL, false, true);
    ASSERT_NO_THROW(reloaded_privq.load_safetensors(sum.final_privq_ckpt, false));

    auto verify_finite_nonzero = [](const V72ModelParams& mdl, const char* tag) {
        std::vector<float> h(mdl.total_numel);
        ck(cudaMemcpy(h.data(), mdl.master_f32, h.size() * sizeof(float), cudaMemcpyDeviceToHost),
           tag);
        double sq = 0.0;
        for (Sz i = 0U; i < h.size(); ++i) {
            ASSERT_TRUE(std::isfinite(h[i])) << tag << " non-finite param at " << i;
            sq += static_cast<double>(h[i]) * static_cast<double>(h[i]);
        }
        EXPECT_GT(sq, 0.0) << tag << " loaded all-zero weights";
    };
    verify_finite_nonzero(reloaded_actor, "reloaded_actor");
    verify_finite_nonzero(reloaded_privq, "reloaded_privq");

    fs::remove_all(root_tmp, rm_ec);
}

#endif  // HYDRA3_HAS_BC_RUST
