#include "tests/v8_rank_cube_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_rank_cube_host {

double test_stage0_settlement_and_moments() {
    constexpr int kG = 14, kK = 96, kM = 4, k0 = 32, k1 = 32, kTot = k0 + k1;
    const auto gu = static_cast<std::size_t>(kG), ku = static_cast<std::size_t>(kK),
               mu = static_cast<std::size_t>(kM), totu = static_cast<std::size_t>(kTot);
    std::vector<std::uint8_t> w_raw(gu * ku * kRankCubeWorldBytes, 0U);
    std::vector<std::uint8_t> wv_raw(gu * ku, 1U);
    std::vector<double> lw(gu * ku, 0.0);
    std::vector<std::uint32_t> phys(gu * ku * kRankCubePhysU32Stride, 0U);
    std::vector<std::uint16_t> tok_h(gu * kRankCubeTokStride, 0U);
    std::vector<std::int32_t> sl_faces(gu * mu, -1);
    std::vector<std::uint8_t> hnd(gu, 0U);
    std::vector<std::uint64_t> ruids(gu, 0ULL);

    std::uint64_t rng = 0x148F0001CAFEBABEULL;
    for (int g = 0; g < kG; ++g) {
        ruids[static_cast<std::size_t>(g)] = 1000ULL + static_cast<std::uint64_t>(g) * 17ULL;
        const float sc[4] = {
            22000.0f + 1200.0f * static_cast<float>(g % 5),
            29000.0f - 900.0f * static_cast<float>(g % 4),
            25000.0f + 700.0f * static_cast<float>(g % 3),
            24000.0f - 1000.0f * static_cast<float>(g % 5)
        };
        const bool dl[3] = {(g % 4 == 1), (g % 4 == 2), (g % 4 == 3)};
        set_tok_root(tok_h, g, sc, dl, 0.15f + 0.06f * static_cast<float>(g), g % 5, (g + 1) % 4);
        // Include high faces 32/33, invalid -1/34, and mixed roots.
        const std::int32_t fset[4] = {
            (g == 9) ? -1 : (g % 7),
            (g == 8) ? 32 : (10 + (g % 7)),
            (g == 8) ? 33 : (20 + (g % 7)),
            (g == 6) ? -1 : ((g == 7) ? 34 : 33)
        };
        for (int c = 0; c < kM; ++c) {
            sl_faces[static_cast<std::size_t>(g) * mu + static_cast<std::size_t>(c)] = fset[c];
        }
        hnd[static_cast<std::size_t>(g)] = (g == 4 || g == 6) ? 1U : 0U;

        const bool dense = (g % 3 == 1);
        const bool all_inv_wv = (g == 10);
        const bool all_inv_nan = (g == 11);
        const bool partial_unif = (g == 12);
        const bool extreme_lw = (g == 13);
        for (int w = 0; w < kK; ++w) {
            const std::size_t idx = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(w);
            w_raw[idx * kRankCubeWorldBytes] = static_cast<std::uint8_t>(w);
            w_raw[idx * kRankCubeWorldBytes + 1U] = static_cast<std::uint8_t>(g);
            if (all_inv_wv) {
                wv_raw[idx] = 0U;
                lw[idx] = 0.0;
            } else if (all_inv_nan) {
                lw[idx] = (w & 1) ? std::numeric_limits<double>::quiet_NaN()
                                  : -std::numeric_limits<double>::infinity();
            } else if (partial_unif) {
                wv_raw[idx] = (w < 60) ? 1U : 0U;
                lw[idx] = 1.25;
            } else if (extreme_lw) {
                lw[idx] = (w < 4) ? 1.0e308 : -1.0e30;
            } else {
                if (g == 5 && w >= kK - 12) {
                    wv_raw[idx] = 0U;
                }
                lw[idx] = -std::log(std::max(u01(rng), 1.0e-6)) * 0.75;
            }

            // Force specific single/double/triple-ron + ceil-100 dealer/non-dealer cases.
            if (g == 1 && w < 6) {
                const std::uint32_t bps[6] = {24U, 48U, 64U, 200U, 300U, 800U};
                const std::uint64_t bm0 = std::uint64_t{1} << static_cast<unsigned>(fset[0]);
                const std::uint64_t bm1 = std::uint64_t{1} << static_cast<unsigned>(fset[1]);
                const std::uint64_t bm2 = std::uint64_t{1} << static_cast<unsigned>(fset[2]);
                // w=0: o=0 single; w=1: o=1 single; w=2: o=2 single;
                // w=3: o=0 & o=2 double; w=4: o=1 & o=2 double; w=5: triple ron.
                if (w == 0 || w == 3 || w == 5) {
                    set_phys_opp(phys, g, w, 0, kK, bm0 | bm1, bps[w]);
                }
                if (w == 1 || w == 4 || w == 5) {
                    set_phys_opp(phys, g, w, 1, kK, bm0 | bm2, bps[(w + 1) % 6]);
                }
                if (w == 2 || w == 3 || w == 4 || w == 5) {
                    set_phys_opp(phys, g, w, 2, kK, bm0 | bm1 | bm2, bps[(w + 2) % 6]);
                }
                continue;
            }
            const double p_hit = dense ? 0.65 : 0.025;
            for (int o = 0; o < 3; ++o) {
                std::uint64_t mask = 0ULL;
                for (int c = 0; c < kM; ++c) {
                    if (fset[c] >= 0 && fset[c] < 34 && u01(rng) < p_hit) {
                        mask |= (std::uint64_t{1} << static_cast<unsigned>(fset[c]));
                    }
                }
                if (mask != 0ULL) {
                    const std::uint32_t bp10 = 24U + static_cast<std::uint32_t>(u01(rng) * 300.0);
                    set_phys_opp(phys, g, w, o, kK, mask, bp10);
                }
            }
        }
    }

    const RankCubeStage0Inputs in{
        w_raw.data(),
        wv_raw.data(),
        lw.data(),
        phys.data(),
        tok_h.data(),
        sl_faces.data(),
        hnd.data(),
        ruids.data(),
        kG,
        kK,
        kM
    };
    RankCubeStage0Config cfg{};
    cfg.temp = 0.85;
    cfg.tol = 1.0e-12;
    cfg.k0 = k0;
    cfg.k1 = k1;
    cfg.prefix_k = 16;
    cfg.seed = 0x148F2026ULL ^ 0x43554245ULL;
    cfg.rank_cap_mode = true;

    double worst_ctrl_err = 0.0;
    for (bool s0_only : {true, false}) {
        cfg.stage0_only = s0_only;
        std::vector<std::uint8_t> wo(gu * totu * kRankCubeWorldBytes, 0xAAU);
        std::vector<std::uint8_t> wvo(gu * totu, 0xAAU);
        std::vector<double> wto(gu * totu, -1.0);
        std::vector<double> pno(gu * ku, -1.0);
        std::vector<double> ctrlo(gu * ku * mu, -9.0);
        std::vector<double> ef(gu, -1.0), es0(gu, -1.0), eh0(gu, -1.0);
        std::vector<std::int32_t> ixo(gu * totu, -1);
        RankCubeStage0Outputs out{
            wo.data(),
            wvo.data(),
            wto.data(),
            pno.data(),
            ctrlo.data(),
            ef.data(),
            es0.data(),
            eh0.data(),
            ixo.data()
        };
        rank_cube_action_diff_stage0_batch(in, cfg, out, 1);

        // 1T == 4T bit-for-bit determinism.
        std::vector<std::uint8_t> wo4(wo.size(), 0U), wvo4(wvo.size(), 0U);
        std::vector<double> wto4(wto.size(), 0.0), pno4(pno.size(), 0.0), ctrlo4(ctrlo.size(), 0.0),
            ef4(gu, 0.0), es04(gu, 0.0), eh04(gu, 0.0);
        std::vector<std::int32_t> ixo4(ixo.size(), -1);
        RankCubeStage0Outputs out4{
            wo4.data(),
            wvo4.data(),
            wto4.data(),
            pno4.data(),
            ctrlo4.data(),
            ef4.data(),
            es04.data(),
            eh04.data(),
            ixo4.data()
        };
        rank_cube_action_diff_stage0_batch(in, cfg, out4, 4);
        req(wo == wo4 && wvo == wvo4 && wto == wto4 && pno == pno4 && ctrlo == ctrlo4 &&
                ef == ef4 && es0 == es04 && eh0 == eh04 && ixo == ixo4,
            "Stage0 1T == 4T determinism");

        for (int g = 0; g < kG; ++g) {
            const auto gb = static_cast<std::size_t>(g);
            // Verify ctrl_all_out vs independent scalar reference on EVERY (g, w, c).
            for (int w = 0; w < kK; ++w) {
                const auto wb = static_cast<std::size_t>(w);
                const std::uint32_t* pw = phys.data() + (gb * ku + wb) * kRankCubePhysU32Stride;
                const std::uint16_t* tg = tok_h.data() + gb * kRankCubeTokStride;
                for (int c = 0; c < kM; ++c) {
                    const auto cb = static_cast<std::size_t>(c);
                    const double ref_c =
                        ref_settlement_ctrl_entry(pw, tg, sl_faces[gb * mu + cb], cfg.payoff);
                    const double got_c = ctrlo[(gb * ku + wb) * mu + cb];
                    worst_ctrl_err = std::max(worst_ctrl_err, std::abs(got_c - ref_c));
                    req(std::abs(got_c - ref_c) <= 1.0e-13, "Stage0 ctrl_all <= 1e-13");
                }
            }
            if (g == 10 || g == 11) {
                req(ef[gb] == 0.0 && es0[gb] == 0.0 && eh0[gb] == 0.0, "all-invalid ess==0");
                for (std::size_t j = 0; j < totu; ++j) {
                    req(wvo[gb * totu + j] == 0U && wto[gb * totu + j] == 0.0, "all-invalid wt==0");
                }
                for (std::size_t b_i = 0; b_i < totu * kRankCubeWorldBytes; ++b_i) {
                    req(wo[gb * totu * kRankCubeWorldBytes + b_i] == 0U, "all-invalid worlds==0");
                }
                continue;
            }
            if (g == 12) {
                req(std::abs(ef[gb] - 1.0) <= 1.0e-12, "partial-invalid uniform ess_frac == 1.0");
            }
            double wsum_all = 0.0, wsum_s0 = 0.0, wsum_s1 = 0.0;
            for (int j = 0; j < kTot; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const double wj = wto[gb * totu + ju];
                req(std::isfinite(wj) && wj >= 0.0, "Stage0 finite weight");
                wsum_all += wj;
                if (j < k0) {
                    wsum_s0 += wj;
                } else {
                    wsum_s1 += wj;
                }
                const int ix = ixo[gb * totu + ju];
                req(ix >= 0 && ix < kK, "Stage0 idx bounds");
                req(wo[(gb * totu + ju) * kRankCubeWorldBytes] == static_cast<std::uint8_t>(ix) &&
                        wo[(gb * totu + ju) * kRankCubeWorldBytes + 1U] ==
                            static_cast<std::uint8_t>(g),
                    "Stage0 world payload gather");
            }
            req(std::abs(wsum_all - 1.0) <= 1.0e-13 && std::abs(wsum_s0 - 0.5) <= 1.0e-13 &&
                    std::abs(wsum_s1 - 0.5) <= 1.0e-13,
                "Stage0 mass conservation");
            if (s0_only) {
                for (int j = 0; j < k0; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    req(ixo[gb * totu + ju] == ixo[gb * totu + static_cast<std::size_t>(k0) + ju] &&
                            wto[gb * totu + ju] ==
                                wto[gb * totu + static_cast<std::size_t>(k0) + ju],
                        "stage0_only k0==k1 copies Stage0 to Stage1");
                }
            }
            const auto [ref_es, ref_eh] =
                ref_ess_slot_hid(ixo.data() + gb * totu, wto.data() + gb * totu, k0);
            req(std::abs(es0[gb] - ref_es) <= 1.0e-12 && std::abs(eh0[gb] - ref_eh) <= 1.0e-12 &&
                    eh0[gb] <= es0[gb] + 1.0e-12,
                "Stage0 ESS slot/hid exact");

            // Check moment conservation on Stage-0 and full packed weights for every phi_diff col.
            auto check_diff_col = [&](auto col_fn) {
                double om = 0.0, cm0 = 0.0, cm_all = 0.0;
                for (int w = 0; w < kK; ++w) {
                    om += pno[gb * ku + static_cast<std::size_t>(w)] * col_fn(w);
                }
                for (int j = 0; j < kTot; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    const int ix = ixo[gb * totu + ju];
                    const double fv = col_fn(ix);
                    cm_all += wto[gb * totu + ju] * fv;
                    if (j < k0) {
                        cm0 += 2.0 * wto[gb * totu + ju] * fv;
                    }
                }
                req(std::abs(cm0 - om) <= 1.0e-11 && std::abs(cm_all - om) <= 1.0e-11,
                    "Stage0 moment conservation <= 1e-11");
            };
            for (int c = 1; c < kM; ++c) {
                check_diff_col([&](int w) {
                    const auto wb = static_cast<std::size_t>(w);
                    return ctrlo[(gb * ku + wb) * mu + static_cast<std::size_t>(c)] -
                        ctrlo[(gb * ku + wb) * mu];
                });
            }
            if (g == 4) {
                // Root 4 has has_non_discard=1 with all 4 faces valid (no -1 pad) -> 0 - C_0!
                check_diff_col([&](int w) {
                    return -ctrlo[(gb * ku + static_cast<std::size_t>(w)) * mu];
                });
            }
        }

        // Verify 0-ULP parity vs standalone compress_rank_cube_batch on root 4 (mixed) & root 1.
        for (int g_chk : {1, 4}) {
            const auto gb = static_cast<std::size_t>(g_chk);
            const bool need_z = (g_chk == 4);
            const int d_chk = (kM - 1) + (need_z ? 1 : 0);
            std::vector<double> phi_chk(ku * static_cast<std::size_t>(d_chk), 0.0);
            for (int w = 0; w < kK; ++w) {
                const auto wb = static_cast<std::size_t>(w);
                const double c0 = ctrlo[(gb * ku + wb) * mu];
                for (int c = 1; c < kM; ++c) {
                    phi_chk
                        [wb * static_cast<std::size_t>(d_chk) + static_cast<std::size_t>(c - 1)] =
                            ctrlo[(gb * ku + wb) * mu + static_cast<std::size_t>(c)] - c0;
                }
                if (need_z) {
                    phi_chk
                        [wb * static_cast<std::size_t>(d_chk) + static_cast<std::size_t>(kM - 1)] =
                            -c0;
                }
            }
            const std::uint64_t rs0 = derive_joint_root_seed_u64(cfg.seed, ruids[gb]);
            std::vector<std::int32_t> ref_i(static_cast<std::size_t>(k0), -1);
            std::vector<double> ref_w(static_cast<std::size_t>(k0), -1.0);
            compress_rank_cube_batch(
                &pno[gb * ku],
                phi_chk.data(),
                &wv_raw[gb * ku],
                nullptr,
                1,
                kK,
                d_chk,
                k0,
                cfg.rank_cap_mode,
                cfg.prefix_k,
                cfg.tol,
                cfg.seed,
                1,
                ref_i.data(),
                ref_w.data(),
                nullptr,
                nullptr,
                &rs0
            );
            for (int j = 0; j < k0; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                req(ixo[gb * totu + ju] == ref_i[ju] &&
                        std::abs(wto[gb * totu + ju] - 0.5 * ref_w[ju]) <= 1.0e-15,
                    "Stage0 0-ULP parity vs compress_rank_cube_batch");
            }
        }
    }

    // M_sl=1 unpadded mixed root preserves -C_0, and stage0_only with k0!=k1 zeroes Stage-1.
    {
        std::vector<std::int32_t> sl1(1, sl_faces[mu]);
        std::uint8_t hnd1 = 1U;
        RankCubeStage0Inputs in1 = in;
        in1.G = 1;
        in1.M_sl = 1;
        in1.w_raw = w_raw.data() + ku * kRankCubeWorldBytes;
        in1.wv_raw = wv_raw.data() + ku;
        in1.lw_final = lw.data() + ku;
        in1.phys_u32 = phys.data() + ku * kRankCubePhysU32Stride;
        in1.tok_h = tok_h.data() + kRankCubeTokStride;
        in1.sl_faces = sl1.data();
        in1.has_non_discard = &hnd1;
        in1.root_uids = nullptr;
        RankCubeStage0Config cfg1 = cfg;
        cfg1.k0 = 24;
        cfg1.k1 = 32;
        cfg1.stage0_only = true;
        std::vector<std::uint8_t> wo1(56U * kRankCubeWorldBytes, 7U), wvo1(56U, 7U);
        std::vector<double> wto1(56U, 7.0), pno1(ku, 0.0), c1(ku, 0.0);
        std::vector<std::int32_t> ix1(56U, 7);
        RankCubeStage0Outputs o1{
            wo1.data(),
            wvo1.data(),
            wto1.data(),
            pno1.data(),
            c1.data(),
            nullptr,
            nullptr,
            nullptr,
            ix1.data()
        };
        rank_cube_action_diff_stage0_batch(in1, cfg1, o1, 1);
        double om = 0.0, cm0 = 0.0, s0 = 0.0;
        for (int w = 0; w < kK; ++w) {
            om += pno1[static_cast<std::size_t>(w)] * (-c1[static_cast<std::size_t>(w)]);
        }
        for (int j = 0; j < 24; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            s0 += wto1[ju];
            cm0 += 2.0 * wto1[ju] * (-c1[static_cast<std::size_t>(ix1[ju])]);
        }
        req(std::abs(s0 - 0.5) <= 1.0e-13 && std::abs(cm0 - om) <= 1.0e-11, "M_sl=1 mixed -C_0");
        for (int j = 24; j < 56; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            req(wvo1[ju] == 0U && wto1[ju] == 0.0 && ix1[ju] == 0, "stage0_only k0!=k1 zero s1");
        }
    }
    return worst_ctrl_err;
}

}  // namespace hydra3_tpu_tests::v8_rank_cube_host
