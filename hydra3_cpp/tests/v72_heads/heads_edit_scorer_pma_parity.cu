#include "heads_test_support.hpp"

TEST(V72Heads, EditScorerAndPma4ExactFp64Parity) {
    std::mt19937 rng(72103);
    constexpr Sz B = 6U;
    constexpr Sz W = 640U;

    std::vector<std::uint32_t> offs(B);
    std::vector<std::uint8_t> lcs(B);
    std::vector<std::int8_t> desc;
    for (Sz b = 0U; b < B; ++b) {
        offs[b] = static_cast<std::uint32_t>(desc.size() / static_cast<Sz>(kV72ActionDescWidth));
        const Sz lc = 4U + (b % 3U);
        lcs[b] = static_cast<std::uint8_t>(lc);
        for (Sz k = 0U; k < lc; ++k) {
            std::int8_t row[16];
            for (Sz j = 0U; j < 16U; ++j) {
                row[j] = -1;
            }
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % static_cast<Sz>(kV72ActionKindCount));
            row[2] = (k == 0U) ? -1 : static_cast<std::int8_t>(k % 4U);
            row[3] = (k == 3U) ? -1 : static_cast<std::int8_t>((b * 5U + k * 3U) % 34U);
            row[4] = static_cast<std::int8_t>(k & 1U);
            row[5] = static_cast<std::int8_t>((k >> 1U) & 1U);
            row[6] = static_cast<std::int8_t>(k == 2U ? 1 : 0);
            if (k == 1U) {
                row[7] = 4;
                row[8] = 5;
                row[11] = 1;
                row[12] = 0;
            } else if (k == 2U) {
                row[7] = 13;
                row[8] = 13;
                row[11] = 1;
                row[12] = 0;
            }
            row[15] = static_cast<std::int8_t>(k == 1U ? 1 : 0);
            desc.insert(desc.end(), row, row + 16);
        }
    }
    const Sz tc = desc.size() / 16U;

    const auto tp = rand_bf16(B * 34U * W, rng, 0.3F);
    const auto te = rand_bf16(B * 34U * W, rng, 0.3F);
    const auto sp = rand_bf16(B * 4U * W, rng, 0.3F);
    const auto gp = rand_bf16(B * W, rng, 0.3F);
    const auto ke = rand_bf16(13U * W, rng, 0.3F);
    const auto se = rand_bf16(14U * W, rng, 0.3F);
    const auto np = rand_bf16(W, rng, 0.3F);
    const auto ns = rand_bf16(W, rng, 0.3F);
    const auto ec = rand_bf16(4U * W, rng, 0.3F);
    const auto er = rand_bf16(W, rng, 0.3F);
    const auto bs = rand_bf16(W, rng, 0.3F);
    const auto dha = rand_bf16(tc * W, rng, 0.4F);

    DevBuf<std::int8_t> d_desc(desc.size());
    DevBuf<std::uint32_t> d_offs(B);
    DevBuf<std::uint8_t> d_lcs(B);
    DevBuf<Bf16> d_tp(tp.size()), d_te(te.size()), d_sp(sp.size()), d_gp(gp.size());
    DevBuf<Bf16> d_ke(ke.size()), d_se(se.size()), d_np(W), d_ns(W), d_ec(4U * W), d_er(W), d_bs(W);
    DevBuf<Bf16> d_hpre(tc * W), d_hact(tc * W), d_dha(tc * W);
    DevBuf<float> d_dtp(tp.size()), d_dte(te.size()), d_dsp(sp.size()), d_dgp(gp.size());
    DevBuf<float> d_dke(ke.size()), d_dse(se.size()), d_dnp(W), d_dns(W), d_dec(4U * W), d_der(W),
        d_dbs(W);

    d_desc.upload(desc);
    d_offs.upload(offs);
    d_lcs.upload(lcs);
    d_tp.upload(tp);
    d_te.upload(te);
    d_sp.upload(sp);
    d_gp.upload(gp);
    d_ke.upload(ke);
    d_se.upload(se);
    d_np.upload(np);
    d_ns.upload(ns);
    d_ec.upload(ec);
    d_er.upload(er);
    d_bs.upload(bs);
    d_dha.upload(dha);

    EditScorerV72Config ecfg{static_cast<int>(B), static_cast<int>(W)};
    EditScorerV72FwdViews efv{};
    efv.desc_i8 = d_desc.get();
    efv.offsets = d_offs.get();
    efv.legal_count = d_lcs.get();
    efv.tile_prim = d_tp.get();
    efv.tile_edit = d_te.get();
    efv.seat_proj = d_sp.get();
    efv.glob_proj = d_gp.get();
    efv.kind_emb = d_ke.get();
    efv.scal_emb = d_se.get();
    efv.null_prim = d_np.get();
    efv.null_seat = d_ns.get();
    efv.edit_cnt_emb = d_ec.get();
    efv.edit_red_emb = d_er.get();
    efv.b_scorer = d_bs.get();
    efv.h_pre_out = d_hpre.get();
    efv.h_act_out = d_hact.get();
    launch_v72_edit_scorer_fwd(ecfg, efv, nullptr);

    EditScorerV72BwdViews ebv{};
    ebv.desc_i8 = d_desc.get();
    ebv.offsets = d_offs.get();
    ebv.legal_count = d_lcs.get();
    ebv.h_pre = d_hpre.get();
    ebv.d_h_act = d_dha.get();
    ebv.d_tile_prim_f32_io = d_dtp.get();
    ebv.d_tile_edit_f32_io = d_dte.get();
    ebv.d_seat_proj_f32_io = d_dsp.get();
    ebv.d_glob_proj_f32_io = d_dgp.get();
    ebv.d_kind_emb_f32_io = d_dke.get();
    ebv.d_scal_emb_f32_io = d_dse.get();
    ebv.d_null_prim_f32_io = d_dnp.get();
    ebv.d_null_seat_f32_io = d_dns.get();
    ebv.d_edit_cnt_emb_f32_io = d_dec.get();
    ebv.d_edit_red_emb_f32_io = d_der.get();
    ebv.d_b_scorer_f32_io = d_dbs.get();
    launch_v72_edit_scorer_bwd(ecfg, ebv, nullptr);

    const auto enc = rand_bf16(B * 39U * W, rng, 0.4F);
    const auto seeds = rand_bf16(4U * W, rng, 0.4F);
    const auto dpool = rand_bf16(B * 4U * W, rng, 0.4F);
    DevBuf<Bf16> d_enc(enc.size()), d_seeds(seeds.size()), d_pool(B * 4U * W),
        d_dpool(dpool.size());
    DevBuf<float> d_aw(B * 4U * 39U), d_denc(enc.size()), d_dseeds(seeds.size());
    d_enc.upload(enc);
    d_seeds.upload(seeds);
    d_dpool.upload(dpool);
    Pma4V72Config pcfg{static_cast<int>(B), 39, static_cast<int>(W), 4};
    launch_v72_pma4_pool_fwd(pcfg, {d_enc.get(), d_seeds.get(), d_pool.get(), d_aw.get()}, nullptr);
    launch_v72_pma4_pool_bwd(
        pcfg,
        {d_enc.get(), d_seeds.get(), d_aw.get(), d_dpool.get(), d_denc.get(), d_dseeds.get()},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto tp_d = to_f64(tp), te_d = to_f64(te), sp_d = to_f64(sp), gp_d = to_f64(gp);
    const auto ke_d = to_f64(ke), se_d = to_f64(se), np_d = to_f64(np), ns_d = to_f64(ns);
    const auto ec_d = to_f64(ec), er_d = to_f64(er), bs_d = to_f64(bs), dha_d = to_f64(dha);
    std::vector<double> ref_hact(tc * W, 0.0), ref_dte(te.size(), 0.0), ref_dgp(gp.size(), 0.0);
    for (Sz b = 0U; b < B; ++b) {
        for (Sz k = 0U; k < static_cast<Sz>(lcs[b]); ++k) {
            const Sz crow = static_cast<Sz>(offs[b]) + k;
            const std::int8_t* row = desc.data() + crow * 16U;
            const Sz kind = static_cast<Sz>(row[1]);
            const int src_i = static_cast<int>(row[2]);
            const int pri_i = static_cast<int>(row[3]);
            const bool src_ok = (src_i >= 0 && src_i < 4);
            const bool pri_ok = (pri_i >= 0 && pri_i < 34);
            std::uint32_t sm = ((pri_ok && row[4] > 0) ? 1U : 0U) | ((row[5] > 0) ? 2U : 0U) |
                ((row[6] > 0) ? 4U : 0U) | ((row[15] > 0) ? 8U : 0U) | (src_ok ? 16U : 0U) |
                (pri_ok ? 32U : 0U);
            int rem[4], rred[4];
            for (Sz j = 0U; j < 4U; ++j) {
                rem[j] =
                    (row[7U + j] >= 0 && row[7U + j] < 34) ? static_cast<int>(row[7U + j]) : -1;
                rred[j] = (rem[j] >= 0 && row[11U + j] > 0) ? 1 : 0;
                if (rem[j] >= 0) {
                    sm |= (1U << (6U + static_cast<unsigned int>(j)));
                    if (rred[j] != 0) {
                        sm |= (1U << (10U + static_cast<unsigned int>(j)));
                    }
                }
            }
            for (Sz c = 0U; c < W; ++c) {
                double acc = gp_d[b * W + c] + bs_d[c] + ke_d[kind * W + c] +
                    (pri_ok ? tp_d[(b * 34U + static_cast<Sz>(pri_i)) * W + c] : np_d[c]) +
                    (src_ok ? sp_d[(b * 4U + static_cast<Sz>(src_i)) * W + c] : ns_d[c]);
                for (unsigned int bit = 0U; bit < 14U; ++bit) {
                    if (((sm >> bit) & 1U) != 0U) {
                        acc += se_d[static_cast<Sz>(bit) * W + c];
                    }
                }
                for (Sz i = 0U; i < 4U; ++i) {
                    if (rem[i] < 0) {
                        continue;
                    }
                    bool seen = false;
                    for (Sz j = 0U; j < i; ++j) {
                        if (rem[j] == rem[i]) {
                            seen = true;
                        }
                    }
                    if (seen) {
                        continue;
                    }
                    Sz cnt = 0U;
                    int hr = 0;
                    for (Sz j = i; j < 4U; ++j) {
                        if (rem[j] == rem[i]) {
                            ++cnt;
                            hr |= rred[j];
                        }
                    }
                    acc += te_d[(b * 34U + static_cast<Sz>(rem[i])) * W + c] +
                        ec_d[(cnt - 1U) * W + c] + ((hr != 0) ? er_d[c] : 0.0);
                }
                const double sig = 1.0 / (1.0 + std::exp(-acc));
                ref_hact[crow * W + c] = acc * sig;
                const double dp = dha_d[crow * W + c] * sig * (1.0 + acc * (1.0 - sig));
                ref_dgp[b * W + c] += dp;
                for (Sz i = 0U; i < 4U; ++i) {
                    if (rem[i] < 0) {
                        continue;
                    }
                    bool seen = false;
                    for (Sz j = 0U; j < i; ++j) {
                        if (rem[j] == rem[i]) {
                            seen = true;
                        }
                    }
                    if (seen) {
                        continue;
                    }
                    ref_dte[(b * 34U + static_cast<Sz>(rem[i])) * W + c] += dp;
                }
            }
        }
    }
    EXPECT_LT(rel_l2(to_f64(d_hact.download()), ref_hact), 8.0e-3);
    const auto got_dgp = d_dgp.download();
    const auto got_dte = d_dte.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_dgp.begin(), got_dgp.end()), ref_dgp), 8.0e-3);
    EXPECT_LT(rel_l2(std::vector<double>(got_dte.begin(), got_dte.end()), ref_dte), 8.0e-3);

    const auto enc_d = to_f64(enc), seeds_d = to_f64(seeds), dpool_d = to_f64(dpool);
    std::vector<double> ref_pool(B * 4U * W, 0.0), ref_denc(enc.size(), 0.0),
        ref_dseeds(4U * W, 0.0);
    const double inv_sw = 1.0 / std::sqrt(static_cast<double>(W));
    for (Sz b = 0U; b < B; ++b) {
        for (Sz s = 0U; s < 4U; ++s) {
            double z[39]{}, a[39]{}, da[39]{};
            double mx = -1e30;
            for (Sz t = 0U; t < 39U; ++t) {
                double dot = 0.0;
                for (Sz c = 0U; c < W; ++c) {
                    dot += seeds_d[s * W + c] * enc_d[(b * 39U + t) * W + c];
                }
                z[t] = dot * inv_sw;
                mx = std::max(mx, z[t]);
            }
            double sm = 0.0;
            for (Sz t = 0U; t < 39U; ++t) {
                a[t] = std::exp(z[t] - mx);
                sm += a[t];
            }
            for (Sz t = 0U; t < 39U; ++t) {
                a[t] /= sm;
            }
            for (Sz c = 0U; c < W; ++c) {
                double acc = 0.0;
                for (Sz t = 0U; t < 39U; ++t) {
                    acc += a[t] * enc_d[(b * 39U + t) * W + c];
                }
                ref_pool[(b * 4U + s) * W + c] = acc;
            }
            double m = 0.0;
            for (Sz t = 0U; t < 39U; ++t) {
                double d = 0.0;
                for (Sz c = 0U; c < W; ++c) {
                    d += dpool_d[(b * 4U + s) * W + c] * enc_d[(b * 39U + t) * W + c];
                }
                da[t] = d;
                m += a[t] * d;
            }
            for (Sz t = 0U; t < 39U; ++t) {
                const double dz = a[t] * (da[t] - m) * inv_sw;
                for (Sz c = 0U; c < W; ++c) {
                    ref_dseeds[s * W + c] += dz * enc_d[(b * 39U + t) * W + c];
                    ref_denc[(b * 39U + t) * W + c] +=
                        a[t] * dpool_d[(b * 4U + s) * W + c] + dz * seeds_d[s * W + c];
                }
            }
        }
    }
    EXPECT_LT(rel_l2(to_f64(d_pool.download()), ref_pool), 6.0e-3);
    const auto got_denc = d_denc.download();
    const auto got_dseeds = d_dseeds.download();
    EXPECT_LT(rel_l2(std::vector<double>(got_denc.begin(), got_denc.end()), ref_denc), 6.0e-3);
    EXPECT_LT(
        rel_l2(std::vector<double>(got_dseeds.begin(), got_dseeds.end()), ref_dseeds),
        6.0e-3
    );
}
