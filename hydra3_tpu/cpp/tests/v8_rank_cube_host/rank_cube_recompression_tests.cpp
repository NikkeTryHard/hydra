#include "tests/v8_rank_cube_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_rank_cube_host {

void test_stage2_recompression() {
    constexpr int kG = 10, kK = 96, kM = 4, k0 = 32, k1 = 32, kTot = k0 + k1;
    const auto gu = static_cast<std::size_t>(kG), ku = static_cast<std::size_t>(kK),
               mu = static_cast<std::size_t>(kM), totu = static_cast<std::size_t>(kTot);
    std::vector<std::uint8_t> w_raw(gu * ku * kRankCubeWorldBytes, 0U);
    std::vector<std::uint8_t> wv_raw(gu * ku, 1U);
    std::vector<double> p_norm(gu * ku, 0.0), ctrl_all(gu * ku * mu, 0.0);
    std::uint64_t rng = 0x52414E4B32000148ULL;
    for (int g = 0; g < kG; ++g) {
        double ps = 0.0;
        for (int k = 0; k < kK; ++k) {
            const auto gk = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k);
            w_raw[gk * kRankCubeWorldBytes] = static_cast<std::uint8_t>(k);
            w_raw[gk * kRankCubeWorldBytes + 1U] = static_cast<std::uint8_t>(g + 10);
            if (g == 8) {
                wv_raw[gk] = 0U;
                p_norm[gk] = 0.0;
            } else {
                p_norm[gk] = 1.0 / std::pow(static_cast<double>(k + 1), 1.3);
                ps += p_norm[gk];
            }
            for (int c = 0; c < kM; ++c) {
                ctrl_all[gk * mu + static_cast<std::size_t>(c)] =
                    (u01(rng) < 0.25) ? (u01(rng) * -0.8) : 0.0;
            }
        }
        if (ps > 0.0) {
            for (int k = 0; k < kK; ++k) {
                p_norm[static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)] /= ps;
            }
        }
    }

    // Initialize [kG, k0 + k1] with recognizable Stage-0 prefix and Stage-1 sentinels.
    std::vector<std::uint8_t> worlds(gu * totu * kRankCubeWorldBytes, 0x5AU);
    std::vector<std::uint8_t> wv(gu * totu, 1U);
    std::vector<double> weights(gu * totu, 0.5 / static_cast<double>(k0));
    for (std::size_t g = 0; g < gu; ++g) {
        for (std::size_t j = 0; j < static_cast<std::size_t>(k0); ++j) {
            worlds[(g * totu + j) * kRankCubeWorldBytes] = static_cast<std::uint8_t>(200U + g);
            weights[g * totu + j] = 0.5 / static_cast<double>(k0);
        }
    }
    const auto worlds_orig = worlds;
    const auto wv_orig = wv;
    const auto weights_orig = weights;

    // Select 6 roots (including all-invalid local root 8, non-discard -1 cols, and global remap).
    const std::vector<std::int32_t> g_roots = {1, 3, 5, 7, 8, 9};
    const std::vector<std::int32_t> l_roots = {0, 2, 4, 6, 8, 9};
    const std::vector<std::int32_t> surv_cols = {0, 1, 2, 3, -1, 1, 0, -1, 0, 1, -1, -1};
    std::vector<std::uint64_t> rseeds(g_roots.size());
    for (std::size_t i = 0; i < g_roots.size(); ++i) {
        rseeds[i] =
            derive_joint_root_seed_u64(0x99887766ULL, static_cast<std::uint64_t>(l_roots[i]));
    }
    const RankCubeStage2RecompInput in2{
        w_raw.data(),
        wv_raw.data(),
        p_norm.data(),
        ctrl_all.data(),
        g_roots.data(),
        l_roots.data(),
        surv_cols.data(),
        rseeds.data(),
        static_cast<std::int32_t>(g_roots.size()),
        kK,
        kM,
        k0,
        k1,
        kG,
        kG,
        0x99887766ULL,
        nullptr
    };

    std::vector<double> es1(g_roots.size(), -1.0), eh1(g_roots.size(), -1.0);
    std::vector<std::int32_t> ix1(g_roots.size() * static_cast<std::size_t>(k1), -1);
    rank_cube_recompress_stage2_batch(
        in2,
        worlds.data(),
        wv.data(),
        weights.data(),
        1.0e-12,
        1,
        es1.data(),
        eh1.data(),
        ix1.data()
    );

    // 1T == 4T determinism & per-root chunk invariance.
    auto worlds4 = worlds_orig;
    auto wv4 = wv_orig;
    auto weights4 = weights_orig;
    std::vector<double> es1_4(g_roots.size(), -1.0), eh1_4(g_roots.size(), -1.0);
    std::vector<std::int32_t> ix1_4(ix1.size(), -1);
    rank_cube_recompress_stage2_batch(
        in2,
        worlds4.data(),
        wv4.data(),
        weights4.data(),
        1.0e-12,
        4,
        es1_4.data(),
        eh1_4.data(),
        ix1_4.data()
    );
    req(worlds == worlds4 && wv == wv4 && weights == weights4 && es1 == es1_4 && eh1 == eh1_4 &&
            ix1 == ix1_4,
        "Stage2 1T == 4T determinism");

    // Prefix [0..k0) untouched on EVERY global root, and unselected roots untouched across all.
    for (int g = 0; g < kG; ++g) {
        const auto gb = static_cast<std::size_t>(g);
        const bool selected = std::find(g_roots.begin(), g_roots.end(), g) != g_roots.end();
        const int check_lim = selected ? k0 : kTot;
        for (int j = 0; j < check_lim; ++j) {
            const auto slot = gb * totu + static_cast<std::size_t>(j);
            req(wv[slot] == wv_orig[slot] && weights[slot] == weights_orig[slot],
                "Stage2 prefix/unselected untouched");
            req(std::memcmp(
                    &worlds[slot * kRankCubeWorldBytes],
                    &worlds_orig[slot * kRankCubeWorldBytes],
                    kRankCubeWorldBytes
                ) == 0,
                "Stage2 worlds prefix/unselected untouched");
        }
    }

    // Moment preservation + Lean #113 cap + ESS on Stage-2 slots [k0..k0+k1).
    for (std::size_t i = 0; i < g_roots.size(); ++i) {
        const auto gi = static_cast<std::size_t>(g_roots[i]);
        const auto li = static_cast<std::size_t>(l_roots[i]);
        const int c0 = surv_cols[i * 2U];
        const int c1 = surv_cols[i * 2U + 1U];
        if (li == 8U) {
            req(es1[i] == 0.0 && eh1[i] == 0.0, "Stage2 zero-mass ess==0");
            for (int j = 0; j < k1; ++j) {
                const auto slot = gi * totu + static_cast<std::size_t>(k0 + j);
                req(wv[slot] == 0U && weights[slot] == 0.0 &&
                        worlds[slot * kRankCubeWorldBytes] == 0U,
                    "Stage2 zero-mass zeros [k0..k0+k1)");
            }
            continue;
        }
        double om = 0.0, cm = 0.0, ws1 = 0.0, wmax = 0.0;
        auto pair_val = [&](int k) {
            double v = 0.0;
            const auto base = (li * ku + static_cast<std::size_t>(k)) * mu;
            if (c0 >= 0 && c0 < kM) {
                v += ctrl_all[base + static_cast<std::size_t>(c0)];
            }
            if (c1 >= 0 && c1 < kM) {
                v -= ctrl_all[base + static_cast<std::size_t>(c1)];
            }
            return v;
        };
        for (int k = 0; k < kK; ++k) {
            om += p_norm[li * ku + static_cast<std::size_t>(k)] * pair_val(k);
        }
        for (int j = 0; j < k1; ++j) {
            const auto slot = gi * totu + static_cast<std::size_t>(k0 + j);
            const int ix = ix1[i * static_cast<std::size_t>(k1) + static_cast<std::size_t>(j)];
            const double w_u = 2.0 * weights[slot];
            ws1 += w_u;
            wmax = std::max(wmax, w_u);
            cm += w_u * pair_val(ix);
            req(worlds[slot * kRankCubeWorldBytes] == static_cast<std::uint8_t>(ix) &&
                    worlds[slot * kRankCubeWorldBytes + 1U] == static_cast<std::uint8_t>(li + 10U),
                "Stage2 world gather");
        }
        req(std::abs(ws1 - 1.0) <= 1.0e-13 && std::abs(cm - om) <= 1.0e-11,
            "Stage2 mass & moment <= 1e-11");
        req(wmax <= 1.0 / static_cast<double>(k1 - 1) + 1.0e-12 &&
                es1[i] >= static_cast<double>(k1 - 1) - 1.0e-9,
            "Stage2 Lean#113 rank<=2 cap");
    }

    // Negative & out-of-bounds guards must leave sentinel buffers untouched.
    const auto w_guard = worlds;
    const auto wv_guard = wv;
    const auto wt_guard = weights;
    const std::int32_t bad_g[3] = {-1, kG, 2};
    const std::int32_t bad_l[3] = {0, 0, -2};
    const std::int32_t bad_sc[6] = {0, 1, 0, 1, 0, 1};
    RankCubeStage2RecompInput in_bad = in2;
    in_bad.global_roots = bad_g;
    in_bad.local_roots = bad_l;
    in_bad.surv_cols = bad_sc;
    in_bad.n_sel = 3;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.n_sel = -4;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.n_sel = 1;
    in_bad.k0 = -1;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.k0 = k0;
    in_bad.k1 = 0;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.k1 = k1;
    in_bad.K_prop = -5;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    req(worlds == w_guard && wv == wv_guard && weights == wt_guard, "Stage2 negative bounds guard");
}

}  // namespace hydra3_tpu_tests::v8_rank_cube_host
