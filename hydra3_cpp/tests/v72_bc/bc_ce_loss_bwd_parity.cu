#include "bc_test_support.hpp"

static double eval_ref_smooth_loss(
    const std::vector<float>& logits,
    const std::vector<std::int8_t>& desc,
    const std::vector<U32>& offsets,
    const std::vector<std::uint8_t>& lc,
    const std::vector<std::uint8_t>& chosen,
    const std::vector<std::uint8_t>& forced,
    const std::vector<float>& aw,
    double label_smoothing,
    double grad_scale
) {
    const Sz B = lc.size();
    double tot_aw = 0.0;
    for (Sz b = 0U; b < B; ++b) {
        const int cnt = static_cast<int>(lc[b]);
        const int ch = static_cast<int>(chosen[b]);
        if (cnt > 1 && forced[b] == 0U && ch < cnt && aw[b] > 0.0F) {
            tot_aw += static_cast<double>(aw[b]);
        }
    }
    if (tot_aw <= 0.0) {
        return 0.0;
    }
    double loss = 0.0;
    for (Sz b = 0U; b < B; ++b) {
        const int cnt = static_cast<int>(lc[b]);
        const int ch = static_cast<int>(chosen[b]);
        if (!(cnt > 1 && forced[b] == 0U && ch < cnt && aw[b] > 0.0F)) {
            continue;
        }
        const U32 off = offsets[b];
        bool has_win = false;
        double mx = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            mx = std::max(mx, static_cast<double>(logits[idx]));
            const int kd = static_cast<int>(desc[idx * 16U + 1U]);
            if (kd == 9 || kd == 10) {
                has_win = true;
            }
        }
        double se = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            se += std::exp(static_cast<double>(logits[idx]) - mx);
        }
        const double lse = mx + std::log(se);
        const double eps = (label_smoothing > 0.0 && cnt > 2 && !has_win) ? label_smoothing : 0.0;
        const double eu = eps / static_cast<double>(cnt);
        double row_ce = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const Sz idx = static_cast<Sz>(off) + static_cast<Sz>(k);
            const double qk = ((k == ch) ? (1.0 - eps) : 0.0) + eu;
            row_ce += qk * (lse - static_cast<double>(logits[idx]));
        }
        loss += (static_cast<double>(aw[b]) / tot_aw) * grad_scale * row_ce;
    }
    return loss;
}

TEST(V72Bc, BcCeLossBwdFiniteDiffAndWinMask) {
    // 8 lanes testing:
    //  0: normal discard lc=6 (smoothing eps=0.05 active)
    //  1: legal Ron (kind=9) present at non-chosen k=3 -> forces eps=0
    //  2: legal Tsumo (kind=10) present at chosen k=1 -> forces eps=0
    //  3: lc=2 -> forces eps=0
    //  4: lc=1 -> masked (exact 0.0F grad)
    //  5: forced=1 -> masked (exact 0.0F grad)
    //  6: chosen=255 (>= lc) -> masked (exact 0.0F grad)
    //  7: actor_weight=0.0F -> masked (exact 0.0F grad)
    const std::vector<std::uint8_t> h_lc{6U, 5U, 4U, 2U, 1U, 4U, 4U, 4U};
    const std::vector<std::uint8_t> h_ch{2U, 0U, 1U, 1U, 0U, 2U, 255U, 1U};
    const std::vector<std::uint8_t> h_forced{0U, 0U, 0U, 0U, 0U, 1U, 0U, 0U};
    const std::vector<float> h_aw{1.5F, 2.0F, 0.75F, 1.25F, 1.0F, 1.0F, 1.0F, 0.0F};
    const int B = static_cast<int>(h_lc.size());

    std::vector<U32> h_off(static_cast<Sz>(B), 0U);
    U32 total_cands = 0U;
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<Sz>(b)] = total_cands;
        total_cands += static_cast<U32>(h_lc[static_cast<Sz>(b)]);
    }

    std::vector<float> h_logits(total_cands, 0.0F);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(total_cands) * 16U, -1);
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            h_logits[idx] = 0.37F * static_cast<float>((b * 5 + k * 3) % 11 - 5);
            h_desc[static_cast<Sz>(idx) * 16U + 0U] = static_cast<std::int8_t>(10 + k);
            h_desc[static_cast<Sz>(idx) * 16U + 1U] = static_cast<std::int8_t>(1);
        }
    }
    // Lane 1 has Ron (kind=9) at non-chosen k=3; Lane 2 has Tsumo (kind=10) at chosen k=1.
    h_desc[(static_cast<Sz>(h_off[1]) + 3U) * 16U + 1U] = 9;
    h_desc[(static_cast<Sz>(h_off[2]) + 1U) * 16U + 1U] = 10;

    constexpr float kLs = 0.05F;
    constexpr float kGradScale = 0.5F;

    DevBuf<float> d_logits(h_logits);
    DevBuf<std::int8_t> d_desc(h_desc);
    DevBuf<U32> d_off(h_off);
    DevBuf<std::uint8_t> d_lc(h_lc);
    DevBuf<std::uint8_t> d_ch(h_ch);
    DevBuf<std::uint8_t> d_forced(h_forced);
    DevBuf<float> d_aw(h_aw);
    DevBuf<float> d_dlogits(total_cands);
    DevBuf<float> d_stats7(7U);

    // Pre-fill d_logits with sentinel to verify masked lanes are explicitly overwritten with 0.0F.
    const std::vector<float> sentinel(total_cands, 123.456F);
    d_dlogits.upload(sentinel);

    bc_test::CeLossTestArgs args{};
    args.logits = d_logits.p;
    args.desc_compact = d_desc.p;
    args.offsets = d_off.p;
    args.lc = d_lc.p;
    args.chosen_idx = d_ch.p;
    args.forced = d_forced.p;
    args.actor_weight = d_aw.p;
    args.d_logits_out = d_dlogits.p;
    args.stats_out7 = d_stats7.p;
    args.batch = B;
    args.cand_cap = static_cast<int>(total_cands);
    args.label_smoothing = kLs;
    args.grad_scale = kGradScale;
    bc_test::launch_ce_loss_bwd(args, nullptr);
    ck(cudaDeviceSynchronize(), "ce sync");

    const auto got_grad = d_dlogits.dl();
    const auto got_stats = d_stats7.dl();

    // Active weights sum = 1.5 + 2.0 + 0.75 + 1.25 = 5.5; active count = 4.
    EXPECT_NEAR(static_cast<double>(got_stats[4]), 5.5, 1.0e-5);
    EXPECT_NEAR(static_cast<double>(got_stats[5]), 4.0, 1.0e-5);
    const double ref_loss = eval_ref_smooth_loss(
        h_logits,
        h_desc,
        h_off,
        h_lc,
        h_ch,
        h_forced,
        h_aw,
        static_cast<double>(kLs),
        static_cast<double>(kGradScale)
    );
    const double gpu_smooth_loss =
        (static_cast<double>(got_stats[6]) / static_cast<double>(got_stats[4])) *
        static_cast<double>(kGradScale);
    EXPECT_NEAR(gpu_smooth_loss, ref_loss, 1.0e-5);

    // Verify exact 0.0F gradient on every masked lane (4, 5, 6, 7).
    for (int b = 4; b < B; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            EXPECT_EQ(got_grad[idx], 0.0F) << "masked lane b=" << b << " k=" << k;
        }
    }

    // Verify central finite-difference gradient < 1e-4 for every single candidate across all lanes.
    constexpr double kEpsFd = 1.0e-3;
    std::vector<float> z_pert = h_logits;
    for (U32 idx = 0U; idx < total_cands; ++idx) {
        z_pert[idx] = static_cast<float>(static_cast<double>(h_logits[idx]) + kEpsFd);
        const double lp = eval_ref_smooth_loss(
            z_pert,
            h_desc,
            h_off,
            h_lc,
            h_ch,
            h_forced,
            h_aw,
            static_cast<double>(kLs),
            static_cast<double>(kGradScale)
        );
        z_pert[idx] = static_cast<float>(static_cast<double>(h_logits[idx]) - kEpsFd);
        const double lm = eval_ref_smooth_loss(
            z_pert,
            h_desc,
            h_off,
            h_lc,
            h_ch,
            h_forced,
            h_aw,
            static_cast<double>(kLs),
            static_cast<double>(kGradScale)
        );
        z_pert[idx] = h_logits[idx];
        const double fd = (lp - lm) / (2.0 * kEpsFd);
        EXPECT_NEAR(static_cast<double>(got_grad[idx]), fd, 1.0e-4) << "cand idx=" << idx;
    }

    // Confirm win-masked lanes (1, 2) and lc==2 lane (3) match eps=0.0F identically,
    // while non-win lc=6 lane (0) genuinely differs from eps=0.0F.
    d_stats7.zero();
    DevBuf<float> d_dlogits_no_ls(total_cands);
    args.d_logits_out = d_dlogits_no_ls.p;
    args.label_smoothing = 0.0F;
    bc_test::launch_ce_loss_bwd(args, nullptr);
    ck(cudaDeviceSynchronize(), "ce no_ls sync");
    const auto grad_no_ls = d_dlogits_no_ls.dl();

    double lane0_diff = 0.0;
    for (int k = 0; k < static_cast<int>(h_lc[0]); ++k) {
        const U32 idx = h_off[0] + static_cast<U32>(k);
        lane0_diff = std::max(
            lane0_diff,
            std::fabs(static_cast<double>(got_grad[idx]) - static_cast<double>(grad_no_ls[idx]))
        );
    }
    EXPECT_GT(lane0_diff, 1.0e-3);

    for (int b = 1; b <= 3; ++b) {
        for (int k = 0; k < static_cast<int>(h_lc[static_cast<Sz>(b)]); ++k) {
            const U32 idx = h_off[static_cast<Sz>(b)] + static_cast<U32>(k);
            EXPECT_NEAR(
                static_cast<double>(got_grad[idx]),
                static_cast<double>(grad_no_ls[idx]),
                1.0e-7
            ) << "win/lc<=2 lane b="
              << b << " k=" << k;
        }
    }

    // Also verify match_chosen + scatter_q_targets kernels on actor-relative rank rotation & payoff.
    const std::vector<std::uint8_t> h_aid{12U, 10U, 99U, 255U, 10U, 12U, 11U, 11U};
    const std::vector<std::uint8_t> h_seat{1U, 2U, 3U, 0U, 0U, 1U, 2U, 3U};
    const std::vector<std::uint8_t> h_ckeep{1U, 1U, 1U, 0U, 0U, 1U, 1U, 1U};
    std::vector<std::uint8_t> h_ranks_abs(static_cast<Sz>(B) * 4U, 0U);
    for (int b = 0; b < B; ++b) {
        h_ranks_abs[static_cast<Sz>(b) * 4U + 0U] = 3U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 1U] = 0U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 2U] = 2U;
        h_ranks_abs[static_cast<Sz>(b) * 4U + 3U] = 1U;
    }
    const std::vector<float> h_kpts{8000.0F, -3900.0F, 1000.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    DevBuf<std::uint8_t> d_aid(h_aid);
    DevBuf<std::uint8_t> d_seat(h_seat);
    DevBuf<std::uint8_t> d_ckeep(h_ckeep);
    DevBuf<std::uint8_t> d_ranks_abs(h_ranks_abs);
    DevBuf<std::uint8_t> d_ch_out(static_cast<Sz>(B));
    DevBuf<std::uint8_t> d_rk_rel(static_cast<Sz>(B) * 4U);
    DevBuf<float> d_hlg_m(static_cast<Sz>(B));
    DevBuf<U32> d_mm(1U);

    bc_test::launch_match_chosen(
        {d_desc.p,
         d_off.p,
         d_lc.p,
         d_aid.p,
         d_ranks_abs.p,
         d_seat.p,
         d_ckeep.p,
         d_ch_out.p,
         d_rk_rel.p,
         d_hlg_m.p,
         d_mm.p,
         B},
        nullptr
    );

    DevBuf<float> d_kpts(h_kpts);
    DevBuf<float> d_qrk4(static_cast<Sz>(total_cands) * 4U);
    DevBuf<float> d_qrk4_m(total_cands);
    DevBuf<float> d_qt(total_cands);
    DevBuf<float> d_qm(total_cands);
    DevBuf<float> d_qopp(static_cast<Sz>(total_cands) * 12U);
    DevBuf<float> d_qopp_m(total_cands);
    DevBuf<float> d_ct(static_cast<Sz>(total_cands) * 4U);
    DevBuf<float> d_ct_m(total_cands);

    const V72PayoffVec pl = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    bc_test::launch_scatter_q_targets(
        {d_off.p,
         d_lc.p,
         d_ch_out.p,
         d_ckeep.p,
         d_rk_rel.p,
         d_kpts.p,
         d_qrk4.p,
         d_qrk4_m.p,
         d_qt.p,
         d_qm.p,
         d_qopp.p,
         d_qopp_m.p,
         d_ct.p,
         d_ct_m.p,
         pl,
         B},
        nullptr
    );
    ck(cudaDeviceSynchronize(), "match+scatter sync");

    const auto got_ch = d_ch_out.dl();
    const auto got_rk = d_rk_rel.dl();
    const auto got_mm = d_mm.dl();
    const auto got_qt = d_qt.dl();
    const auto got_qm = d_qm.dl();
    const auto got_qrk4 = d_qrk4.dl();
    const auto got_ct = d_ct.dl();
    const auto got_ct_m = d_ct_m.dl();

    // Lane 0: aid=12 -> k=2; Lane 1: aid=10 -> k=0; Lane 2: aid=99 -> mismatch (255);
    // Lane 3: aid=255 (padded) -> 255 without mismatch increment -> mismatch_count == 1!
    EXPECT_EQ(got_ch[0], 2U);
    EXPECT_EQ(got_ch[1], 0U);
    EXPECT_EQ(got_ch[2], 255U);
    EXPECT_EQ(got_ch[3], 255U);
    EXPECT_EQ(got_mm[0], 1U);

    // Lane 0 actor_seat=1 -> rel ranks = abs[(1+r)&3] = {0, 2, 1, 3}; hero_rk=0 -> pl.u[0]=1.0F.
    EXPECT_EQ(got_rk[0], 0U);
    EXPECT_EQ(got_rk[1], 2U);
    EXPECT_EQ(got_rk[2], 1U);
    EXPECT_EQ(got_rk[3], 3U);
    // Lane 3 padded -> rel ranks = 255.
    EXPECT_EQ(got_rk[3U * 4U + 0U], 255U);

    const U32 c0 = h_off[0] + 2U;
    EXPECT_FLOAT_EQ(got_qm[c0], 1.0F);
    EXPECT_FLOAT_EQ(got_qt[c0], pl.u[0]);
    EXPECT_FLOAT_EQ(got_qrk4[static_cast<Sz>(c0) * 4U + 0U], 1.0F);
    EXPECT_FLOAT_EQ(got_qrk4[static_cast<Sz>(c0) * 4U + 1U], 0.0F);
    EXPECT_FLOAT_EQ(got_ct_m[c0], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 0U], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 1U], 1.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 2U], 0.0F);
    EXPECT_FLOAT_EQ(got_ct[static_cast<Sz>(c0) * 4U + 3U], 1.0F);
}
