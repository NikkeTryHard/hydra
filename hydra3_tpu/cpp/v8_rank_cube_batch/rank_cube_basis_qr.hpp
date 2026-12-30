#pragma once

namespace hydra3::tpu::v8 {
namespace detail {

inline constexpr int kChunkNb = 24, kMaxWinCols = kMaxRankCubeRows + kChunkNb, kWinStride = 64;
inline constexpr double kZeroSnap = 1.0e-15, kBoxSnap = 1.0e-15, kConstEps = 1.0e-14;

inline std::uint64_t splitmix64(std::uint64_t& x) noexcept {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

struct Xoshiro256PP {
    std::uint64_t s[4]{};

    explicit Xoshiro256PP(std::uint64_t root_seed) noexcept {
        std::uint64_t x = root_seed;
        x = splitmix64(x);
        for (std::uint64_t& si : s) {
            si = splitmix64(x);
        }
    }

    Xoshiro256PP(std::uint64_t seed, std::int32_t g) noexcept
        : Xoshiro256PP(
              seed ^
              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) *
               std::uint64_t{0x9E3779B97F4A7C15ULL})
          ) {}

    inline double next_u01() noexcept {
        const std::uint64_t sm = s[0] + s[3], res = ((sm << 23U) | (sm >> 41U)) + s[0];
        const std::uint64_t t = s[1] << 17U;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = (s[3] << 45U) | (s[3] >> 19U);
        return static_cast<double>(res >> 11U) * (1.0 / 9007199254740992.0);
    }
};

struct alignas(64) RootWorkspace {
    double M[kMaxRankCubeRows][kMaxRankCubeWorlds];
    double A[kMaxRankCubeRows][kWinStride], T[kMaxRankCubeRows][kWinStride];
    double p_full[kMaxRankCubeWorlds], p_act[kMaxRankCubeWorlds], u_work[kMaxRankCubeWorlds],
        u_raw[kMaxRankCubeWorlds], surv_w[kMaxRankCubeTarget], col_n2[kWinStride],
        w_ref[kWinStride], rv[kWinStride], v_ref[kMaxRankCubeRows], t_j[kMaxRankCubeRows],
        u_B[kMaxRankCubeRows];
    int act_idx[kMaxRankCubeWorlds], m_cnt[kMaxRankCubeWorlds], cur_b[kMaxRankCubeWorlds],
        rest[kMaxRankCubeWorlds], frac_loc[kMaxRankCubeWorlds], ones_loc[kMaxRankCubeTarget],
        surv_idx[kMaxRankCubeTarget], ord_loc[kWinStride], win_loc[kWinStride], ones_cnt;
};

// Row 0 = 1/sqrt(n); rows 1..r-1 via column-pivoted 2-pass MGS (DGKS).
inline int build_basis(
    RootWorkspace& ws,
    const double* HYDRA3_RC_RESTRICT phi,
    int n,
    int D,
    int max_r,
    double tol
) noexcept {
    std::fill_n(ws.M[0], n, 1.0 / std::sqrt(static_cast<double>(n)));
    int nc = 0, r = 1;
    double orig_n[kMaxRankCubeRows]{}, rem_n2[kMaxRankCubeRows]{}, d0 = 0.0;
    const auto du = static_cast<std::size_t>(D);
    for (int d = 0; n > 1 && max_r > 1 && d < D; ++d) {
        double *HYDRA3_RC_RESTRICT dst = ws.M[1 + nc], lo = std::numeric_limits<double>::infinity(),
                                   hi = -lo;
        bool ok = true;
        const auto d_u = static_cast<std::size_t>(d);
        for (int i = 0; i < n; ++i) {
            const double v = phi[static_cast<std::size_t>(ws.act_idx[i]) * du + d_u];
            dst[i] = v;
            ok = ok && std::isfinite(v);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const double mid = 0.5 * lo + 0.5 * hi, half_span = 0.5 * hi - 0.5 * lo;
        if (!ok || !std::isfinite(mid) || !std::isfinite(half_span) ||
            !(half_span > 0.5 * kConstEps)) {
            continue;
        }
        const bool huge_hs = half_span > 1.0e300;
        const double inv_hs = huge_hs ? 0.0 : (1.0 / half_span);
        double mean_s = 0.0, n2 = 0.0;
        for (int i = 0; i < n; ++i) {
            const double dv = dst[i] - mid;
            dst[i] = huge_hs ? (dv / half_span) : (dv * inv_hs);
            mean_s += dst[i];
        }
        mean_s /= static_cast<double>(n);
        for (int i = 0; i < n; ++i) {
            dst[i] -= mean_s;
            n2 += dst[i] * dst[i];
        }
        if (std::isfinite(n2) && n2 > tol * tol) {
            orig_n[1 + nc] = std::sqrt(n2);
            rem_n2[1 + nc++] = n2;
        }
    }
    auto orth = [n](double* HYDRA3_RC_RESTRICT y, const double* HYDRA3_RC_RESTRICT q) noexcept {
        double p = 0.0, n2 = 0.0;
        for (int i = 0; i < n; ++i) {
            p += y[i] * q[i];
        }
        for (int i = 0; i < n; ++i) {
            y[i] -= p * q[i];
            n2 += y[i] * y[i];
        }
        return n2;
    };
    for (const int rc = std::min({1 + nc, max_r, n}); r < rc; ++r) {
        const int best = static_cast<int>(std::max_element(rem_n2 + r, rem_n2 + nc + 1) - rem_n2);
        if (!(rem_n2[best] > 0.0)) {
            break;
        }
        if (best != r) {
            std::swap_ranges(ws.M[r], ws.M[r] + n, ws.M[best]);
            std::swap(orig_n[r], orig_n[best]);
            std::swap(rem_n2[r], rem_n2[best]);
        }
        double *HYDRA3_RC_RESTRICT q = ws.M[r], q2 = 0.0;
        for (int a = 0; a < r; ++a) {
            q2 = orth(q, ws.M[a]);
        }
        const double nrm = std::sqrt(std::max(0.0, q2));
        d0 = (r == 1) ? nrm : d0;
        if (!(nrm > std::max(tol, 1.0e-12 * std::max(d0, orig_n[r])))) {
            break;
        }
        for (int i = 0; i < n; ++i) {
            q[i] /= nrm;
        }
        for (int c = r + 1; c <= nc; ++c) {
            rem_n2[c] = orth(ws.M[c], q);
        }
    }
    return r;
}

// Column-pivoted row-major Householder QR on M[0..rg-1][locs[0..m-1]] + R_B^{-1} R_N.
inline int build_tableau_qr(RootWorkspace& ws, const int* locs, int m, int rg) noexcept {
    double *HYDRA3_RC_RESTRICT cn2 = ws.col_n2, *HYDRA3_RC_RESTRICT wref = ws.w_ref, d0 = 0.0;
    std::copy_n(locs, m, ws.ord_loc);
    std::fill_n(cn2, m, 0.0);
    for (int i = 0; i < rg; ++i) {
        const double* HYDRA3_RC_RESTRICT mi = ws.M[i];
        double* HYDRA3_RC_RESTRICT ai = ws.A[i];
        for (int j = 0; j < m; ++j) {
            ai[j] = mi[locs[j]];
            cn2[j] += ai[j] * ai[j];
        }
    }
    int rl = 0;
    for (int k = 0; k < std::min(rg, m); ++k) {
        if (const int piv = static_cast<int>(std::max_element(cn2 + k, cn2 + m) - cn2); piv != k) {
            std::swap(ws.ord_loc[k], ws.ord_loc[piv]);
            std::swap(cn2[k], cn2[piv]);
            for (int i = 0; i < rg; ++i) {
                std::swap(ws.A[i][k], ws.A[i][piv]);
            }
        }
        const double cn = std::sqrt(std::max(0.0, cn2[k]));
        d0 = (k == 0) ? cn : d0;
        if (!(cn > std::max(1.0e-14 * d0, 1.0e-300))) {
            break;
        }
        const double x0 = ws.A[k][k], rkk = (x0 >= 0.0) ? -cn : cn, inv_v0 = 1.0 / (x0 - rkk);
        double *HYDRA3_RC_RESTRICT ak = ws.A[k], v_sq = 1.0;
        for (int i = k + 1; i < rg; ++i) {
            ws.v_ref[i] = ws.A[i][k] * inv_v0;
            v_sq += ws.v_ref[i] * ws.v_ref[i];
        }
        ak[k] = rkk;
        std::copy(ak + k + 1, ak + m, wref + k + 1);
        for (int i = k + 1; i < rg; ++i) {
            const double vi = ws.v_ref[i], *HYDRA3_RC_RESTRICT ai = ws.A[i];
            for (int j = k + 1; j < m; ++j) {
                wref[j] += vi * ai[j];
            }
        }
        for (int j = k + 1; j < m; ++j) {
            wref[j] *= (2.0 / v_sq);
            ak[j] -= wref[j];
            cn2[j] = 0.0;
        }
        for (int i = k + 1; i < rg; ++i) {
            const double vi = ws.v_ref[i];
            double* HYDRA3_RC_RESTRICT ai = ws.A[i];
            for (int j = k + 1; j < m; ++j) {
                ai[j] -= vi * wref[j];
                cn2[j] += ai[j] * ai[j];
            }
        }
        ++rl;
    }
    for (int nb = m - rl, i = rl - 1; nb > 0 && i >= 0; --i) {
        double* HYDRA3_RC_RESTRICT ti = ws.T[i];
        std::copy_n(ws.A[i] + rl, nb, ti);
        for (int l = i + 1; l < rl; ++l) {
            const double ril = ws.A[i][l], *HYDRA3_RC_RESTRICT tl = ws.T[l];
            for (int j = 0; j < nb; ++j) {
                ti[j] -= ril * tl[j];
            }
        }
        for (int j = 0; j < nb; ++j) {
            ti[j] /= ws.A[i][i];
        }
    }
    return rl;
}

// Unified chunked Householder-QR tableau flight (kBoxMode: [0,1] Tille Cube vs simplex cone).
template <bool kBoxMode>
inline int run_flight(RootWorkspace& ws, int n_in, int rg, int lim, Xoshiro256PP& rng) noexcept {
    constexpr double kSnap = kBoxMode ? kBoxSnap : kZeroSnap;
    auto filter = [&](const int* src, int n, int* dst, bool allow_snap) noexcept {
        int out_n = 0;
        const double drop_eps = allow_snap ? kSnap : 0.0;
        for (int i = 0; i < n; ++i) {
            const int l = src[i];
            const double u =
                kBoxMode ? std::clamp(ws.u_work[l], 0.0, 1.0) : std::max(0.0, ws.u_work[l]);
            ws.u_work[l] = (u <= drop_eps) ? 0.0 : u;
            if (kBoxMode && allow_snap && u >= 1.0 - kBoxSnap && ws.ones_cnt < lim) {
                ws.ones_loc[ws.ones_cnt++] = l;
                ws.u_work[l] = 0.0;
            } else if (ws.u_work[l] > 0.0) {
                dst[out_n++] = l;
            }
        }
        return out_n;
    };
    const int act_n = filter(ws.frac_loc, n_in, ws.rest, false);
    if (act_n <= rg || (kBoxMode ? (ws.ones_cnt >= lim) : (act_n <= lim))) {
        std::copy_n(ws.rest, act_n, ws.frac_loc);
        return act_n;
    }
    const int b_seed = std::min(rg, act_n), rest_n = act_n - b_seed;
    auto key_b = [&](int i) noexcept {
        return kBoxMode ? std::min(ws.u_work[i], 1.0 - ws.u_work[i]) : ws.u_work[i];
    };
    std::sort(ws.rest, ws.rest + act_n, [&](int a, int b) noexcept {
        return (key_b(a) != key_b(b)) ? (key_b(a) > key_b(b)) : (a < b);
    });
    std::copy_n(ws.rest, b_seed, ws.cur_b);
    int cur_b_n = b_seed, cursor = 0;
    while (cursor < rest_n &&
           (kBoxMode ? (ws.ones_cnt < lim) : (cur_b_n + rest_n - cursor > lim))) {
        const int max_add = kMaxWinCols - cur_b_n;
        if (max_add <= 0) {
            break;
        }
        const int take = std::min({kChunkNb, rest_n - cursor, max_add});
        int m = cur_b_n, rl = 0, nb = 0, n_ref = 0, fresh_tried = 0;
        bool fresh_qr = true;
        std::copy_n(ws.cur_b, cur_b_n, ws.win_loc);
        for (int t = 0; t < take; ++t) {
            ws.win_loc[m++] = ws.rest[b_seed + cursor + take - 1 - t];
        }
        cursor += take;
        const int n_after = rest_n - cursor, max_ref = 2 * m + 16;
        auto swap_nb_cols = [&](int c0, int c1) noexcept {
            if (c0 == c1) {
                return;
            }
            std::swap(ws.ord_loc[rl + c0], ws.ord_loc[rl + c1]);
            for (int i = 0; i < rl; ++i) {
                std::swap(ws.T[i][c0], ws.T[i][c1]);
            }
        };
        auto rebuild = [&](bool do_ref) noexcept {
            int cnt = m;
            if (do_ref) {
                ++n_ref;
                for (int i = 0; i < rl; ++i) {
                    ws.u_work[ws.ord_loc[i]] = ws.u_B[i];
                }
                cnt = filter(ws.ord_loc, rl + nb, ws.win_loc, true);
            }
            rl = (cnt > 0) ? build_tableau_qr(ws, ws.win_loc, cnt, rg) : 0;
            nb = cnt - rl;
            for (int i = 0; i < rl; ++i) {
                ws.u_B[i] = ws.u_work[ws.ord_loc[i]];
            }
            fresh_qr = true;
            fresh_tried = 0;
        };
        rebuild(false);
        while (nb > 0 && (kBoxMode ? (ws.ones_cnt < lim) : (rl + nb + n_after > lim))) {
            const int j = nb - 1;
            auto extract_col = [&](double& t_sum, double& t_max) noexcept {
                t_sum = 0.0;
                t_max = 0.0;
                bool ok = true;
                for (int i = 0; i < rl; ++i) {
                    ws.t_j[i] = ws.T[i][j];
                    ok = ok && std::isfinite(ws.t_j[i]);
                    t_sum += ws.t_j[i];
                    t_max = std::max(t_max, std::abs(ws.t_j[i]));
                }
                return ok;
            };
            double t_sum = 0.0, t_max = 0.0;
            bool fin = extract_col(t_sum, t_max);
            if (fresh_qr && (!fin || t_max > 1.0e5) && nb > 1 && fresh_tried == 0) {
                int best_c = j;
                double best_m = fin ? t_max : std::numeric_limits<double>::infinity();
                for (int c = 0; c < j; ++c) {
                    double cm = 0.0;
                    bool cok = true;
                    for (int i = 0; i < rl; ++i) {
                        const double v = ws.T[i][c];
                        cok = cok && std::isfinite(v);
                        cm = std::max(cm, std::abs(v));
                    }
                    if (cok && cm < best_m) {
                        best_m = cm;
                        best_c = c;
                    }
                }
                if (best_c != j) {
                    swap_nb_cols(best_c, j);
                    fin = extract_col(t_sum, t_max);
                }
            }
            const int lj = ws.ord_loc[rl + j];
            const double uj = ws.u_work[lj], sc_ref = std::max(1.0, t_max);
            double alpha = kBoxMode ? (1.0 - uj) : std::numeric_limits<double>::infinity(),
                   beta = uj;
            bool a_one = kBoxMode, b_one = false;
            int i_a = -1, i_b = -1;
            for (int i = 0; fin && i < rl; ++i) {
                const double ti = ws.t_j[i], at = std::abs(ti);
                if (at <= 1.0e-250) {
                    ws.t_j[i] = 0.0;
                    continue;
                }
                const bool pos = ti > 0.0;
                const double ub = ws.u_B[i], ra = (pos ? ub : (1.0 - ub)) / at,
                             rb = (pos ? (1.0 - ub) : ub) / at;
                if ((pos || kBoxMode) && ra < alpha) {
                    alpha = ra;
                    i_a = i;
                    a_one = !pos;
                }
                if ((!pos || kBoxMode) && rb < beta) {
                    beta = rb;
                    i_b = i;
                    b_one = pos;
                }
            }
            const bool growth_bad = (!fresh_qr) && (t_max > 1.0e5);
            const bool step_bad = !fin || std::abs(t_sum - 1.0) > 1.0e-6 * sc_ref ||
                !std::isfinite(alpha) || !std::isfinite(beta);
            if (growth_bad || step_bad) {
                if (!fresh_qr) {
                    if (n_ref >= max_ref) {
                        break;
                    }
                    rebuild(true);
                    continue;
                }
                ++fresh_tried;
                if (fresh_tried >= nb) {
                    break;
                }
                swap_nb_cols(nb - 1 - fresh_tried, j);
                continue;
            }
            const double denom = alpha + beta;
            const bool plus = (denom > 0.0) && (rng.next_u01() * denom < beta);
            const double step = plus ? -alpha : beta;
            for (int i = 0; i < rl; ++i) {
                const double v = ws.u_B[i] + step * ws.t_j[i];
                ws.u_B[i] = kBoxMode ? std::clamp(v, 0.0, 1.0) : std::max(0.0, v);
            }
            const int lb = plus ? i_a : i_b, lloc = (lb < 0) ? lj : ws.ord_loc[lb];
            if (kBoxMode && (plus ? a_one : b_one)) {
                ws.ones_loc[ws.ones_cnt++] = lloc;
            }
            ws.u_work[lloc] = 0.0;
            --nb;
            fresh_tried = 0;
            if (lb < 0) {
                continue;
            }
            ws.u_B[lb] = plus ? (kBoxMode ? std::min(1.0, uj + alpha) : (uj + alpha))
                              : std::max(0.0, uj - beta);
            ws.ord_loc[lb] = lj;
            if (nb == 0 || (kBoxMode ? (ws.ones_cnt >= lim) : (rl + nb + n_after <= lim))) {
                break;
            }
            const double piv = ws.t_j[lb];
            if (std::abs(piv) < 1.0e-4 * sc_ref) {
                if (n_ref >= max_ref) {
                    break;
                }
                rebuild(true);
            } else {
                const double inv_p = 1.0 / piv;
                double *HYDRA3_RC_RESTRICT tlb = ws.T[lb], *HYDRA3_RC_RESTRICT rv = ws.rv;
                for (int k = 0; k < nb; ++k) {
                    rv[k] = tlb[k] = tlb[k] * inv_p;
                }
                for (int i = 0; i < rl; ++i) {
                    if (const double c = ws.t_j[i]; i != lb && c != 0.0) {
                        double* HYDRA3_RC_RESTRICT ti = ws.T[i];
                        for (int k = 0; k < nb; ++k) {
                            ti[k] -= c * rv[k];
                        }
                    }
                }
                fresh_qr = false;
            }
        }
        for (int i = 0; i < rl; ++i) {
            ws.u_work[ws.ord_loc[i]] = ws.u_B[i];
        }
        cur_b_n = filter(ws.ord_loc, rl + nb, ws.cur_b, true);
    }
    int out_n = filter(ws.cur_b, cur_b_n, ws.frac_loc, true);
    for (int c = cursor; c < rest_n; ++c) {
        if (ws.u_work[ws.rest[b_seed + c]] > 0.0) {
            ws.frac_loc[out_n++] = ws.rest[b_seed + c];
        }
    }
    return out_n;
}
}  // namespace detail
}  // namespace hydra3::tpu::v8
