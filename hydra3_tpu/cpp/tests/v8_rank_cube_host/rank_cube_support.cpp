#include "tests/v8_rank_cube_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_rank_cube_host {

void req(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

double u01(std::uint64_t& st) noexcept {
    return static_cast<double>(detail::splitmix64(st) >> 11U) * (1.0 / 9007199254740992.0);
}

// flags: bit0=rank_cap, bit1=valid_mask, bit2=rare_mask.
void invoke(const BatchData& b, int kt, int flg, std::uint64_t s, int t, RunOut& o, double tol) {
    compress_rank_cube_batch(
        b.p.empty() ? nullptr : b.p.data(),
        b.D ? b.phi.data() : nullptr,
        (flg & 2) ? b.valid.data() : nullptr,
        (flg & 4) ? b.rare.data() : nullptr,
        b.G,
        b.K,
        b.D,
        kt,
        (flg & 1) != 0,
        16,
        tol,
        s,
        t,
        o.idx.empty() ? nullptr : o.idx.data(),
        o.w.empty() ? nullptr : o.w.data(),
        o.err.empty() ? nullptr : o.err.data(),
        o.rank.empty() ? nullptr : o.rank.data()
    );
}

RunOut run_b(const BatchData& b, int kt, int flg, std::uint64_t s, int t, double tol) {
    const auto gu = static_cast<std::size_t>(b.G), gk = gu * static_cast<std::size_t>(kt);
    RunOut o{
        std::vector<std::int32_t>(gk, -1),
        std::vector<std::int32_t>(gu, -1),
        std::vector<double>(gk, -1.0),
        std::vector<double>(gu, -1.0)
    };
    invoke(b, kt, flg, s, t, o, tol);
    return o;
}

BatchData make_batch(int G, int K, int D, std::uint64_t seed) {
    const auto gu = static_cast<std::size_t>(G), ku = static_cast<std::size_t>(K),
               du = static_cast<std::size_t>(D);
    BatchData b{
        std::vector<double>(gu * ku),
        std::vector<double>(gu * ku * du),
        std::vector<std::uint8_t>(gu * ku, 1U),
        std::vector<std::uint8_t>(gu * ku),
        G,
        K,
        D
    };
    std::uint64_t rng = seed;
    for (int g = 0; g < G; ++g) {
        const bool q = (g % 16 == 0), z = (g % 3 == 0), sm = (g % 5 == 0), col = (g % 4 == 1);
        for (int k = 0; k < K; ++k) {
            const auto gk = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k);
            if (sm && k >= K - 24) {
                b.valid[gk] = 0U;
                b.p[gk] = std::numeric_limits<double>::quiet_NaN();
                std::fill_n(&b.phi[gk * du], du, std::numeric_limits<double>::infinity());
                continue;
            }
            b.p[gk] = z ? (1.0 / std::pow(k + 1.0, 1.65)) : (-std::log(std::max(u01(rng), 1e-12)));
            const bool rare = (k >= 4 && u01(rng) < (z ? 0.14 : 0.09));
            b.rare[gk] = rare ? 1U : 0U;
            for (int d = 0; d < D; ++d) {
                double v = 0.25 * d;
                if (!q) {
                    v = (d == 0)   ? (rare ? 1.0 : 0.0)
                        : (d < 4)  ? ((u01(rng) < 0.04 + 0.05 * d) ? 1.0 : 0.0)
                        : (d == 4) ? ((u01(rng) - 0.5) * 60000.0)
                        : (d == 5 && col)
                        ? (2.5 * b.phi[gk * du] - 0.75 * b.phi[gk * du + 1U] + 3.0)
                        : (d == 6 && col) ? b.phi[gk * du + 4U]
                                          : (u01(rng) * 2.0 - 1.0);
                }
                b.phi[gk * du + static_cast<std::size_t>(d)] = v;
            }
        }
    }
    return b;
}

std::uint16_t f32_to_bf16_u16(float x) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t round_bias = 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>((u + round_bias) >> 16U);
}

double bf16_val_f64(std::uint16_t bits) noexcept {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U));
}

void set_tok_root(
    std::vector<std::uint16_t>& tok_h,
    int g,
    const float scores[4],
    const bool opp_dealer[3],
    float round_prog,
    int honba,
    int kyotaku
) {
    const std::size_t base = static_cast<std::size_t>(g) * kRankCubeTokStride;
    for (int s = 0; s < 4; ++s) {
        tok_h[base + static_cast<std::size_t>(34 + s) * kRankCubeTokCols + 12U] =
            f32_to_bf16_u16(scores[s] / 100000.0f);
    }
    for (int o = 0; o < 3; ++o) {
        tok_h[base + static_cast<std::size_t>(35 + o) * kRankCubeTokCols + 4U] =
            f32_to_bf16_u16(opp_dealer[o] ? 1.0f : 0.0f);
    }
    tok_h[base + 38U * kRankCubeTokCols + 7U] = f32_to_bf16_u16(round_prog);
    tok_h[base + 38U * kRankCubeTokCols + 12U] = f32_to_bf16_u16(static_cast<float>(honba) / 8.0f);
    tok_h[base + 38U * kRankCubeTokCols + 13U] =
        f32_to_bf16_u16(static_cast<float>(kyotaku) / 4.0f);
}

void set_phys_opp(
    std::vector<std::uint32_t>& phys,
    int g,
    int w,
    int o,
    int K_prop,
    std::uint64_t ron_mask,
    std::uint32_t bp_div10
) {
    const std::size_t off = (static_cast<std::size_t>(g) * static_cast<std::size_t>(K_prop) +
                             static_cast<std::size_t>(w)) *
            kRankCubePhysU32Stride +
        static_cast<std::size_t>(o) * 4U;
    phys[off + 1U] = static_cast<std::uint32_t>(ron_mask & 0xFFFFFFFFULL);
    phys[off + 2U] = static_cast<std::uint32_t>(((ron_mask >> 32U) & 3ULL) << 2U);
    phys[off + 3U] = (bp_div10 & 0x3FFU) << 14U;
}

double ref_soft_utility(const double s[4], double rp, const double pay[4]) noexcept {
    const double prog = std::clamp(rp, 0.0, 1.0);
    const double sigma = 1500.0 + 4500.0 * (1.0 - prog);
    double p[3];
    double q[3];
    for (int j = 0; j < 3; ++j) {
        const double diff = (s[j + 1] - s[0]) / sigma;
        const double z = std::exp(-std::abs(diff));
        p[j] = ((diff >= 0.0) ? 1.0 : z) / (1.0 + z);
        q[j] = 1.0 - p[j];
    }
    const double r0 = q[0] * q[1] * q[2];
    const double r1 = p[0] * q[1] * q[2] + q[0] * p[1] * q[2] + q[0] * q[1] * p[2];
    const double r2 = p[0] * p[1] * q[2] + p[0] * q[1] * p[2] + q[0] * p[1] * p[2];
    const double r3 = p[0] * p[1] * p[2];
    return pay[0] * r0 + pay[1] * r1 + pay[2] * r2 + pay[3] * r3;
}

double ref_settlement_ctrl_entry(
    const std::uint32_t* pw,
    const std::uint16_t* tok_g,
    std::int32_t face,
    const double pay[4]
) noexcept {
    if (face < 0 || face >= 34) {
        return 0.0;
    }
    double sc[4];
    for (int s = 0; s < 4; ++s) {
        sc[s] = bf16_val_f64(tok_g[static_cast<std::size_t>(34 + s) * kRankCubeTokCols + 12U]) *
            100000.0;
    }
    std::int64_t mult[3];
    for (int o = 0; o < 3; ++o) {
        const double is_d =
            bf16_val_f64(tok_g[static_cast<std::size_t>(35 + o) * kRankCubeTokCols + 4U]);
        mult[o] = (is_d > 0.5) ? 6LL : 4LL;
    }
    const double honba =
        std::nearbyint(std::max(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 12U]) * 8.0, 0.0));
    const double kyotaku =
        std::nearbyint(std::max(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 13U]) * 4.0, 0.0));
    const double rp = std::clamp(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 7U]), 0.0, 1.0);
    const std::uint64_t bm = std::uint64_t{1} << static_cast<unsigned>(face);
    bool hit[3];
    double pts[3];
    for (int o = 0; o < 3; ++o) {
        const std::uint64_t lr = static_cast<std::uint64_t>(pw[o * 4 + 1]) |
            (static_cast<std::uint64_t>((pw[o * 4 + 2] >> 2U) & 3U) << 32U);
        hit[o] = (lr & bm) != 0ULL;
        const std::int64_t bp = static_cast<std::int64_t>((pw[o * 4 + 3] >> 14U) & 0x3FFU) * 10LL;
        pts[o] = static_cast<double>(((bp * mult[o] + 99LL) / 100LL) * 100LL);
    }
    if (!(hit[0] || hit[1] || hit[2])) {
        return 0.0;
    }
    double sc_post[4] = {sc[0], sc[1], sc[2], sc[3]};
    double hero_pay = honba * 300.0;
    bool gave_bonus = false;
    for (int o = 0; o < 3; ++o) {
        if (hit[o]) {
            hero_pay += pts[o];
            sc_post[o + 1] += pts[o];
            if (!gave_bonus) {
                sc_post[o + 1] += honba * 300.0 + kyotaku * 1000.0;
                gave_bonus = true;
            }
        }
    }
    sc_post[0] -= hero_pay;
    return ref_soft_utility(sc_post, rp, pay) - ref_soft_utility(sc, rp, pay);
}

std::pair<double, double> ref_ess_slot_hid(const std::int32_t* idx, const double* w, int k_len) {
    double ws = 0.0;
    for (int j = 0; j < k_len; ++j) {
        if (std::isfinite(w[j]) && w[j] > 0.0) {
            ws += w[j];
        }
    }
    if (!(ws > 0.0)) {
        return {0.0, 0.0};
    }
    double s_sq = 0.0;
    std::vector<std::pair<std::int32_t, double>> pairs;
    for (int j = 0; j < k_len; ++j) {
        const double wn = (std::isfinite(w[j]) && w[j] > 0.0) ? (w[j] / ws) : 0.0;
        s_sq += wn * wn;
        if (wn > 0.0) {
            pairs.emplace_back(idx[j], wn);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    double h_sq = 0.0;
    for (std::size_t a = 0; a < pairs.size();) {
        double gw = 0.0;
        std::size_t b = a;
        while (b < pairs.size() && pairs[b].first == pairs[a].first) {
            gw += pairs[b++].second;
        }
        h_sq += gw * gw;
        a = b;
    }
    return {1.0 / std::max(s_sq, 1.0e-300), 1.0 / std::max(h_sq, 1.0e-300)};
}

}  // namespace hydra3_tpu_tests::v8_rank_cube_host
