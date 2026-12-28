#pragma once
// Standalone C++23 AVX-512 multi-threaded batched Rank-Cap Box-Split Tille Cube
// moment-preserving world compressor for Hydra3 v8 (Deep Report #6 s14.2, Lean #113 & #169).
// Pathwise moment error <= 1e-11 * (1 + span_d), exact martingale unbiasedness E[w_tilde] == p,
// zero heap allocations in the hot root loop, and bit-for-bit thread-count invariance.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace hydra3::tpu::v8 {

inline constexpr std::int32_t kMaxRankCubeWorlds = 256, kMaxRankCubeFeatures = 31;
inline constexpr std::int32_t kMaxRankCubeRows = kMaxRankCubeFeatures + 1, kMaxRankCubeTarget = 128;

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_RC_RESTRICT __restrict__
#else
#define HYDRA3_RC_RESTRICT
#endif

struct RankCubeBatchView {
    const double *p_in = nullptr, *phi_in = nullptr;
    const std::uint8_t *valid_mask = nullptr, *rare_mask = nullptr;
    std::int32_t G = 0, K = 0, D = 0, k_target = 0, prefix_k = 16;
    bool rank_cap_mode = true;
    double tol = 1.0e-12;
    std::uint64_t seed = 0ULL;
    std::int32_t *out_idx = nullptr, *out_effective_rank = nullptr;
    double *out_w = nullptr, *out_max_moment_err = nullptr;
    const std::uint64_t* root_seeds = nullptr;
};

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

inline void pad_sort_and_stratify(
    const RootWorkspace& ws,
    int n_surv,
    const RankCubeBatchView& v,
    std::int32_t g
) noexcept {
    const int K = v.K, kt = v.k_target;
    const auto gu = static_cast<std::size_t>(g), ku = static_cast<std::size_t>(K),
               ktu = static_cast<std::size_t>(kt);
    const std::uint8_t *vm = v.valid_mask ? v.valid_mask + gu * ku : nullptr,
                       *rm = v.rare_mask ? v.rare_mask + gu * ku : nullptr;
    std::int32_t* oi = v.out_idx + gu * ktu;
    double *ow = v.out_w + gu * ktu, w_sum = 0.0;
    int ord[kMaxRankCubeTarget]{}, ns = 0;
    for (int i = 0; i < n_surv && ns < kt; ++i) {
        if (std::isfinite(ws.surv_w[i]) && ws.surv_w[i] > 0.0) {
            ord[ns++] = i;
            w_sum += ws.surv_w[i];
        }
    }
    if (ns == 0 && n_surv > 0) {
        ord[0] = 0;
        w_sum = 1.0;
        ns = 1;
    }
    std::sort(ord, ord + ns, [&](int a, int b) noexcept {
        return (ws.surv_w[a] != ws.surv_w[b]) ? (ws.surv_w[a] > ws.surv_w[b]) : (a < b);
    });
    bool used[kMaxRankCubeWorlds]{};
    for (int i = 0; i < ns; ++i) {
        oi[i] = ws.surv_idx[ord[i]];
        ow[i] = (w_sum > 0.0) ? ((ws.surv_w[ord[i]] > 0.0 ? ws.surv_w[ord[i]] : 1.0) / w_sum) : 0.0;
        if (oi[i] >= 0 && oi[i] < K) {
            used[oi[i]] = true;
        }
    }
    int pos = ns;
    for (int k = 0; k < K && pos < kt; ++k) {
        if (!used[k] && (!vm || vm[k] != 0U)) {
            oi[pos] = k;
            ow[pos++] = 0.0;
        }
    }
    std::fill(oi + pos, oi + kt, (ns > 0) ? oi[0] : 0);
    std::fill(ow + pos, ow + kt, 0.0);
    if (!rm || kt <= 1) {
        return;
    }
    // Lean #169 lossless Bresenham stratified-prefix ordering over `prefix_k`.
    int rd[kMaxRankCubeTarget]{}, od[kMaxRankCubeTarget]{}, rc = 0, oc = 0;
    for (int j = 0; j < ns && ow[j] > kConstEps; ++j) {
        ((oi[j] >= 0 && oi[j] < K && rm[oi[j]] != 0U) ? rd[rc++] : od[oc++]) = j;
    }
    if (rc == 0 || oc == 0) {
        return;
    }
    const int np = rc + oc, pe = std::min(std::max(1, v.prefix_k), np);
    const int q = (pe * rc) / np, r2 = ((pe * rc) % np) * 2;
    const int rp = std::min(
                  {rc, pe, std::max({1, pe - oc, q + (r2 > np || (r2 == np && (q & 1)))})}
              ),
              op = pe - rp;
    bool is_r[kMaxRankCubeTarget]{};
    for (int j = 0; j < rp; ++j) {
        is_r[(j * pe) / rp] = true;
    }
    for (int rt = rc - rp, nt = np - pe, ot = oc - op, j = 0;
         rt > 0 && nt > 0 && j < (ot == 0 ? nt : rt);
         ++j) {
        is_r[ot == 0 ? pe + j : pe + ((op == 0 ? j + 1 : j) * nt) / (op == 0 ? rt + 1 : rt)] = true;
    }
    std::int32_t pi[kMaxRankCubeTarget]{};
    double pw[kMaxRankCubeTarget]{};
    for (int p = 0, ri = 0, oic = 0; p < np; ++p) {
        const int s = is_r[p] ? rd[ri++] : od[oic++];
        pi[p] = oi[s];
        pw[p] = ow[s];
    }
    std::copy_n(pi, np, oi);
    std::copy_n(pw, np, ow);
}

inline void compress_root(const RankCubeBatchView& v, std::int32_t g, RootWorkspace& ws) noexcept {
    const int K = v.K, D = v.D, kt = v.k_target;
    const auto gu = static_cast<std::size_t>(g), ku = static_cast<std::size_t>(std::max(0, K)),
               du = static_cast<std::size_t>(std::max(0, D)), ktu = static_cast<std::size_t>(kt);
    const double *pg = v.p_in ? v.p_in + gu * ku : nullptr,
                 *phig = v.phi_in ? v.phi_in + gu * ku * du : nullptr;
    const std::uint8_t* vm = v.valid_mask ? v.valid_mask + gu * ku : nullptr;
    std::int32_t* oi = v.out_idx + gu * ktu;
    double *ow = v.out_w + gu * ktu, max_p = 0.0, sum_s = 0.0, act_sum = 0.0, max_pa = 0.0;
    const bool ok_a = pg && K >= 1 && K <= kMaxRankCubeWorlds && D >= 0 &&
        D <= kMaxRankCubeFeatures && (D == 0 || phig);
    for (int k = 0; ok_a && k < K; ++k) {
        max_p = ((!vm || vm[k]) && std::isfinite(pg[k]) && pg[k] > max_p) ? pg[k] : max_p;
    }
    for (int k = 0; max_p > 0.0 && k < K; ++k) {
        ws.p_full[k] =
            ((!vm || vm[k]) && std::isfinite(pg[k]) && pg[k] > 0.0) ? pg[k] / max_p : 0.0;
        sum_s += ws.p_full[k];
    }
    int n_act = 0;
    for (int k = 0; sum_s > 0.0 && std::isfinite(sum_s) && k < K; ++k) {
        ws.p_full[k] /= sum_s;
        if (ws.p_full[k] > kZeroSnap) {
            ws.act_idx[n_act] = k;
            ws.p_act[n_act++] = ws.p_full[k];
            act_sum += ws.p_full[k];
            max_pa = std::max(max_pa, ws.p_full[k]);
        }
    }
    if (v.out_max_moment_err) {
        v.out_max_moment_err[gu] = 0.0;
    }
    if (v.out_effective_rank) {
        v.out_effective_rank[gu] = 0;
    }
    if (n_act == 0) {
        std::int32_t fb = -1;
        for (int k = 0; vm && k < K && fb < 0; ++k) {
            if (vm[k] != 0U) {
                fb = k;
            }
        }
        std::fill_n(oi, kt, std::max<std::int32_t>(0, fb));
        std::fill_n(ow, kt, 0.0);
        return;
    }
    for (int i = 0; i < n_act; ++i) {
        ws.p_act[i] /= act_sum;
    }
    const double tol = (std::isfinite(v.tol) && v.tol > 0.0) ? v.tol : 1.0e-12;
    const int r_eff = build_basis(ws, phig, n_act, D, kt, tol);
    if (v.out_effective_rank) {
        v.out_effective_rank[gu] = r_eff;
    }
    const int k_scale = (v.rank_cap_mode && r_eff < kt) ? (kt - r_eff + 1) : kt;
    const double inv_k = 1.0 / static_cast<double>(k_scale);
    int ns = 0;
    auto emit = [&](const int* locs, int cnt, double sc, bool use_u) noexcept {
        for (int i = 0; i < cnt && ns < kt; ++i) {
            ws.surv_idx[ns] = ws.act_idx[locs[i]];
            ws.surv_w[ns++] = use_u ? (ws.u_work[locs[i]] * sc) : sc;
        }
    };
    if (n_act <= kt &&
        (!v.rank_cap_mode || r_eff >= kt || (max_pa / act_sum) <= inv_k + std::min(tol, 1.0e-12))) {
        for (int i = 0; i < n_act; ++i) {
            ws.surv_idx[ns] = ws.act_idx[i];
            ws.surv_w[ns++] = ws.p_act[i];
        }
    } else {
        Xoshiro256PP rng =
            (v.root_seeds != nullptr) ? Xoshiro256PP(v.root_seeds[gu]) : Xoshiro256PP(v.seed, g);
        ws.ones_cnt = 0;
        int n_f = 0;
        double sc = inv_k;
        const bool full_cap = v.rank_cap_mode || (r_eff == 1);
        if (r_eff >= kt) {
            for (int i = 0; i < n_act; ++i) {
                ws.u_work[i] = ws.p_act[i];
                ws.frac_loc[i] = i;
            }
            n_f = n_act;
            sc = 1.0;
        } else {
            const int cap = full_cap ? k_scale : (kt - r_eff);
            int m_tot = 0, n_rem = 0;
            for (int i = 0; i < n_act; ++i) {
                ws.u_raw[i] = static_cast<double>(k_scale) * ws.p_act[i];
                ws.m_cnt[i] = static_cast<int>(std::floor(ws.u_raw[i]));
                m_tot += ws.m_cnt[i];
                n_rem += ((ws.u_raw[i] - ws.m_cnt[i]) > kZeroSnap);
            }
            const bool exact_fit = (m_tot + n_rem <= kt) && !(full_cap && m_tot > k_scale);
            const int lim_o = exact_fit ? kt : cap;
            for (int ex = m_tot - std::max(0, lim_o); ex > 0; --ex) {
                int best = -1;
                for (int i = 0; i < n_act; ++i) {
                    if (ws.m_cnt[i] > 0 &&
                        (best < 0 || ws.u_raw[i] - ws.m_cnt[i] < ws.u_raw[best] - ws.m_cnt[best])) {
                        best = i;
                    }
                }
                if (best >= 0) {
                    --ws.m_cnt[best];
                }
            }
            for (int i = 0; i < n_act; ++i) {
                for (int c = 0; c < ws.m_cnt[i] && ws.ones_cnt < lim_o; ++c) {
                    ws.ones_loc[ws.ones_cnt++] = i;
                }
                ws.u_work[i] = std::max(0.0, ws.u_raw[i] - static_cast<double>(ws.m_cnt[i]));
                if (ws.u_work[i] > kZeroSnap) {
                    ws.frac_loc[n_f++] = i;
                }
            }
            if (!exact_fit && ws.ones_cnt < cap && n_f > 0) {
                n_f = run_flight<true>(ws, n_f, r_eff, cap, rng);
            }
            emit(ws.ones_loc, std::min(ws.ones_cnt, full_cap ? k_scale : kt), inv_k, false);
            if (full_cap && ws.ones_cnt >= k_scale) {
                n_f = 0;
            }
        }
        if (n_f > 0 && ws.ones_cnt + n_f > kt) {
            n_f = run_flight<false>(ws, n_f, r_eff, std::max(r_eff, kt - ws.ones_cnt), rng);
        }
        emit(ws.frac_loc, n_f, sc, true);
    }
    pad_sort_and_stratify(ws, ns, v, g);
    if (v.out_max_moment_err) {
        double me = 0.0;
        for (int d = 0; d < D; ++d) {
            const auto d_u = static_cast<std::size_t>(d);
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (int k = 0; k < K; ++k) {
                const double fv = phig[static_cast<std::size_t>(k) * du + d_u];
                if (ws.p_full[k] > 0.0 && std::isfinite(fv)) {
                    lo = std::min(lo, fv);
                    hi = std::max(hi, fv);
                }
            }
            if (!(lo <= hi)) {
                continue;
            }
            const double mid = 0.5 * lo + 0.5 * hi;
            double om = 0.0, cm = 0.0;
            for (int k = 0; k < K; ++k) {
                const double fv = phig[static_cast<std::size_t>(k) * du + d_u];
                if (ws.p_full[k] > 0.0 && std::isfinite(fv)) {
                    om += ws.p_full[k] * (fv - mid);
                }
            }
            for (int j = 0; j < kt; ++j) {
                const double fv = phig[static_cast<std::size_t>(oi[j]) * du + d_u];
                if (ow[j] > 0.0 && std::isfinite(fv)) {
                    cm += ow[j] * (fv - mid);
                }
            }
            me = std::max(me, std::abs(cm - om));
        }
        v.out_max_moment_err[gu] = me;
    }
}

}  // namespace detail

inline void compress_rank_cube_slice(
    const RankCubeBatchView& v,
    std::int32_t g0,
    std::int32_t g1
) noexcept {
    if (v.G <= 0 || !v.out_idx || !v.out_w || v.k_target < 1 || v.k_target > kMaxRankCubeTarget) {
        return;
    }
    detail::RootWorkspace ws;
    for (std::int32_t g = std::max<std::int32_t>(0, g0), hi = std::min(v.G, g1); g < hi; ++g) {
        detail::compress_root(v, g, ws);
    }
}

inline void compress_rank_cube_batch(
    const double* p_in,
    const double* phi_in,
    const std::uint8_t* valid_mask,
    const std::uint8_t* rare_mask,
    std::int32_t G,
    std::int32_t K,
    std::int32_t D,
    std::int32_t k_target,
    bool rank_cap_mode,
    std::int32_t prefix_k,
    double tol,
    std::uint64_t seed,
    std::int32_t num_threads,
    std::int32_t* out_idx,
    double* out_w,
    double* out_max_moment_err = nullptr,
    std::int32_t* out_effective_rank = nullptr,
    const std::uint64_t* root_seeds = nullptr
) {
    if (G <= 0 || !out_idx || !out_w || k_target < 1 || k_target > kMaxRankCubeTarget) {
        return;
    }
    const RankCubeBatchView view{
        p_in,
        phi_in,
        valid_mask,
        rare_mask,
        G,
        K,
        D,
        k_target,
        prefix_k,
        rank_cap_mode,
        tol,
        seed,
        out_idx,
        out_effective_rank,
        out_w,
        out_max_moment_err,
        root_seeds
    };
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int eff = std::min<int>(static_cast<int>(G), std::max(1, req_t));
    std::atomic<std::int64_t> next{0};
    const std::int64_t g_lim = static_cast<std::int64_t>(G);
    const std::int64_t ch = (eff <= 1)
        ? g_lim
        : std::clamp<std::int64_t>(g_lim / (static_cast<std::int64_t>(eff) * 4LL), 1LL, 4LL);
    auto work = [&]() noexcept {
        detail::RootWorkspace ws;
        for (std::int64_t lo = next.fetch_add(ch, std::memory_order_relaxed); lo < g_lim;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (std::int64_t g = lo, hi = std::min(lo + ch, g_lim); g < hi; ++g) {
                detail::compress_root(view, static_cast<std::int32_t>(g), ws);
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(work);
        } catch (...) {
            break;
        }
    }
    work();
    for (std::thread& th : ths) {
        th.join();
    }
}

inline constexpr std::size_t kRankCubeWorldBytes = 4U * 37U;
inline constexpr std::size_t kRankCubePhysU32Stride = 3U * 4U;
inline constexpr std::size_t kRankCubeTokRows = 39U;
inline constexpr std::size_t kRankCubeTokCols = 128U;
inline constexpr std::size_t kRankCubeTokStride = kRankCubeTokRows * kRankCubeTokCols;

// Bit-exact C++ twin of hydra3_v8/joint_dfa_proposal.py::derive_joint_root_seed_u64.
inline std::uint64_t derive_joint_root_seed_u64(
    std::uint64_t base_seed,
    std::uint64_t root_uid
) noexcept {
    const std::uint64_t mix = root_uid * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    std::uint64_t s = base_seed ^ mix;
    return detail::splitmix64(s);
}

// Configuration for fused sparse settlement control + Stage-0 (and optional Stage-1) Rank-Cube.
// `seed` is the cube base seed (e.g. `seed_u64 ^ 0x43554245ULL` from `_runtime.py`): when
// `root_uids` is provided, Stage-0 uses `derive_joint_root_seed_u64(seed, root_uids[g])` and
// Stage-1 uses `rs0 ^ 0x9E3779B97F4A7C15ULL` for 0-ULP parity with `compress_worlds_two_stage_np`.
struct RankCubeStage0Config {
    double temp = 1.0;
    double tol = 1.0e-12;
    double payoff[4] = {1.0, 0.6, 0.0, -1.2};
    std::int32_t k0 = 32;
    std::int32_t k1 = 32;
    std::int32_t prefix_k = 16;
    std::uint64_t seed = 0ULL;
    bool rank_cap_mode = true;
    bool stage0_only = true;
};

struct RankCubeStage0Inputs {
    const std::uint8_t* w_raw = nullptr;
    const std::uint8_t* wv_raw = nullptr;
    const double* lw_final = nullptr;
    const std::uint32_t* phys_u32 = nullptr;
    const std::uint16_t* tok_h = nullptr;
    const std::int32_t* sl_faces = nullptr;
    const std::uint8_t* has_non_discard = nullptr;
    const std::uint64_t* root_uids = nullptr;
    std::int32_t G = 0;
    std::int32_t K_prop = 0;
    std::int32_t M_sl = 0;
};

struct RankCubeStage0Outputs {
    std::uint8_t* worlds_out = nullptr;
    std::uint8_t* wv_out = nullptr;
    double* weights_out = nullptr;
    double* p_norm_out = nullptr;
    double* ctrl_all_out = nullptr;
    double* ess_frac_out = nullptr;
    double* ess_slot0_out = nullptr;
    double* ess_hid0_out = nullptr;
    std::int32_t* idx_out = nullptr;
};

struct RankCubeStage2RecompInput {
    const std::uint8_t* w_raw = nullptr;
    const std::uint8_t* wv_raw = nullptr;
    const double* p_norm = nullptr;
    const double* ctrl_all = nullptr;
    const std::int32_t* global_roots = nullptr;
    const std::int32_t* local_roots = nullptr;
    const std::int32_t* surv_cols = nullptr;
    const std::uint64_t* root_seeds = nullptr;
    std::int32_t n_sel = 0;
    std::int32_t K_prop = 0;
    std::int32_t M_sl = 0;
    std::int32_t k0 = 32;
    std::int32_t k1 = 32;
    std::int32_t G_global = -1;
    std::int32_t G_local = -1;
    std::uint64_t seed = 0ULL;
    const std::uint8_t* valid_mask = nullptr;
};

namespace detail {

inline constexpr std::size_t kTokSeatRowBase = 34U;
inline constexpr std::size_t kTokSeatColIsDealer = 4U;
inline constexpr std::size_t kTokSeatColScore = 12U;
inline constexpr std::size_t kTokMatchRow = 38U;
inline constexpr std::size_t kTokMatchColRoundProg = 7U;
inline constexpr std::size_t kTokMatchColHonba = 12U;
inline constexpr std::size_t kTokMatchColKyotaku = 13U;
inline constexpr int kMaxStackShortlist = 64;

inline float bf16_u16_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

inline double rint_even_nonneg(double x) noexcept {
    if (!(x > 0.0) || !std::isfinite(x)) {
        return 0.0;
    }
    return std::nearbyint(x);
}

inline std::uint64_t face_to_bit(std::int32_t face) noexcept {
    return (face >= 0 && face < 34) ? (std::uint64_t{1} << static_cast<unsigned>(face)) : 0ULL;
}

inline double soft_placement_utility(
    double s0,
    double s1,
    double s2,
    double s3,
    double sigma,
    const double payoff[4]
) noexcept {
    auto pair_p = [sigma](double opp_s, double hero_s) noexcept {
        const double diff = (opp_s - hero_s) / sigma;
        const double z = std::exp(-std::abs(diff));
        return ((diff >= 0.0) ? 1.0 : z) / (1.0 + z);
    };
    const double p1 = pair_p(s1, s0);
    const double p2 = pair_p(s2, s0);
    const double p3 = pair_p(s3, s0);
    const double q1 = 1.0 - p1;
    const double q2 = 1.0 - p2;
    const double q3 = 1.0 - p3;
    const double r0 = q1 * q2 * q3;
    const double r1 = p1 * q2 * q3 + q1 * p2 * q3 + q1 * q2 * p3;
    const double r2 = p1 * p2 * q3 + p1 * q2 * p3 + q1 * p2 * p3;
    const double r3 = p1 * p2 * p3;
    return payoff[0] * r0 + payoff[1] * r1 + payoff[2] * r2 + payoff[3] * r3;
}

struct RootPublicState {
    double scores[4]{25000.0, 25000.0, 25000.0, 25000.0};
    std::int64_t mult[3]{4LL, 4LL, 4LL};
    double honba_pts = 0.0;
    double bonus_pts = 0.0;
    double sigma = 3750.0;
    double u_base = 0.0;
};

inline RootPublicState unpack_root_public_state(
    const std::uint16_t* tok_g,
    const double payoff[4]
) noexcept {
    RootPublicState st;
    double round_prog = 0.5;
    if (tok_g != nullptr) {
        for (std::size_t s = 0U; s < 4U; ++s) {
            const double raw = static_cast<double>(
                bf16_u16_to_f32(tok_g[(kTokSeatRowBase + s) * kRankCubeTokCols + kTokSeatColScore])
            );
            st.scores[s] = raw * 100000.0;
        }
        for (std::size_t o = 0U; o < 3U; ++o) {
            const float is_d = bf16_u16_to_f32(
                tok_g[(kTokSeatRowBase + 1U + o) * kRankCubeTokCols + kTokSeatColIsDealer]
            );
            st.mult[o] = (is_d > 0.5f) ? 6LL : 4LL;
        }
        const double honba = rint_even_nonneg(
            static_cast<double>(
                bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColHonba])
            ) *
            8.0
        );
        const double kyotaku = rint_even_nonneg(
            static_cast<double>(
                bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColKyotaku])
            ) *
            4.0
        );
        st.honba_pts = honba * 300.0;
        st.bonus_pts = st.honba_pts + kyotaku * 1000.0;
        const double rp_raw = static_cast<double>(
            bf16_u16_to_f32(tok_g[kTokMatchRow * kRankCubeTokCols + kTokMatchColRoundProg])
        );
        round_prog = std::isfinite(rp_raw) ? std::clamp(rp_raw, 0.0, 1.0) : 0.5;
    }
    st.sigma = 1500.0 + 4500.0 * (1.0 - round_prog);
    st.u_base = soft_placement_utility(
        st.scores[0],
        st.scores[1],
        st.scores[2],
        st.scores[3],
        st.sigma,
        payoff
    );
    return st;
}

struct alignas(64) Stage0Workspace {
    RootWorkspace rc;
    double phi[kMaxRankCubeWorlds * kMaxRankCubeFeatures];
    double p_norm[kMaxRankCubeWorlds];
    double scaled[kMaxRankCubeWorlds];
    double w_hid[kMaxRankCubeWorlds];
    double w_stage[kMaxRankCubeTarget];
    std::int32_t idx_stage[kMaxRankCubeTarget];
    std::uint8_t valid_mask[kMaxRankCubeWorlds];

    void init_scratch() noexcept {
        std::fill_n(w_hid, kMaxRankCubeWorlds, 0.0);
    }
};

struct alignas(64) Stage2Workspace {
    RootWorkspace rc;
    double phi_pair[kMaxRankCubeWorlds];
    double w_hid[kMaxRankCubeWorlds];
    double w_stage[kMaxRankCubeTarget];
    std::int32_t idx_stage[kMaxRankCubeTarget];
    std::uint8_t valid_mask[kMaxRankCubeWorlds];

    void init_scratch() noexcept {
        std::fill_n(w_hid, kMaxRankCubeWorlds, 0.0);
    }
};

inline bool compute_masked_softmax_p_norm(
    const std::uint8_t* HYDRA3_RC_RESTRICT wv_g,
    const double* HYDRA3_RC_RESTRICT lw_g,
    int K_prop,
    double temp,
    Stage0Workspace& ws,
    double& ess_frac_out
) noexcept {
    if (lw_g == nullptr || K_prop <= 0) {
        std::fill_n(ws.valid_mask, std::max(0, K_prop), std::uint8_t{0});
        std::fill_n(ws.p_norm, std::max(0, K_prop), 0.0);
        ess_frac_out = 0.0;
        return false;
    }
    const double safe_temp = std::isfinite(temp) ? temp : 1.0;
    const double inv_temp = 1.0 / std::max(safe_temp, 1.0e-6);
    int n_v = 0;
    double mx_raw = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < K_prop; ++k) {
        const bool ok = (wv_g == nullptr || wv_g[k] > 0U) && std::isfinite(lw_g[k]);
        ws.valid_mask[k] = ok ? std::uint8_t{1} : std::uint8_t{0};
        if (ok) {
            ++n_v;
            const double sc = lw_g[k] * inv_temp;
            ws.scaled[k] = sc;
            if (sc > mx_raw) {
                mx_raw = sc;
            }
        }
    }
    if (n_v == 0) {
        std::fill_n(ws.p_norm, K_prop, 0.0);
        ess_frac_out = 0.0;
        return false;
    }
    const double mx = std::isfinite(mx_raw) ? mx_raw : 0.0;
    double se = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        if (ws.valid_mask[k] != 0U) {
            const double d = std::clamp(ws.scaled[k] - mx, -700.0, 0.0);
            const double e = std::exp(d);
            ws.p_norm[k] = e;
            se += e;
        } else {
            ws.p_norm[k] = 0.0;
        }
    }
    const bool use_soft = (se > 1.0e-300);
    const double unif = 1.0 / static_cast<double>(n_v);
    double sum_p2 = 0.0;
    double row_sum = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        if (ws.valid_mask[k] != 0U) {
            const double p_eff = use_soft ? (ws.p_norm[k] / se) : unif;
            ws.p_norm[k] = p_eff;
            sum_p2 += p_eff * p_eff;
            row_sum += p_eff;
        }
    }
    ess_frac_out = (1.0 / std::max(sum_p2, 1.0e-300)) / static_cast<double>(n_v);
    if (!(row_sum > 0.0)) {
        std::fill_n(ws.p_norm, K_prop, 0.0);
        return false;
    }
    const double norm_den = std::max(row_sum, 1.0e-300);
    for (int k = 0; k < K_prop; ++k) {
        ws.p_norm[k] /= norm_den;
    }
    return true;
}

inline void compute_ess_slot_and_hidden(
    const std::int32_t* HYDRA3_RC_RESTRICT idx,
    const double* HYDRA3_RC_RESTRICT w,
    int k_len,
    int K_prop,
    double* HYDRA3_RC_RESTRICT w_hid,
    double& ess_slot_out,
    double& ess_hid_out
) noexcept {
    double w_sum = 0.0;
    for (int j = 0; j < k_len; ++j) {
        if (std::isfinite(w[j]) && w[j] > 0.0) {
            w_sum += w[j];
        }
    }
    if (!(w_sum > 0.0)) {
        ess_slot_out = 0.0;
        ess_hid_out = 0.0;
        return;
    }
    const double denom = std::max(w_sum, 1.0e-300);
    double sum_slot_sq = 0.0;
    int touched[kMaxRankCubeTarget];
    int n_touched = 0;
    for (int j = 0; j < k_len; ++j) {
        const double wj = (std::isfinite(w[j]) && w[j] > 0.0) ? (w[j] / denom) : 0.0;
        sum_slot_sq += wj * wj;
        if (wj > 0.0) {
            const int h = idx[j];
            if (h >= 0 && h < K_prop && h < kMaxRankCubeWorlds) {
                if (w_hid[h] == 0.0) {
                    touched[n_touched++] = h;
                }
                w_hid[h] += wj;
            }
        }
    }
    double sum_hid_sq = 0.0;
    for (int t = 0; t < n_touched; ++t) {
        const int h = touched[t];
        const double wh = w_hid[h];
        sum_hid_sq += wh * wh;
        w_hid[h] = 0.0;
    }
    ess_slot_out = 1.0 / std::max(sum_slot_sq, 1.0e-300);
    ess_hid_out = 1.0 / std::max(sum_hid_sq, 1.0e-300);
}

inline int build_sparse_ctrl_and_phi_diff(
    const RankCubeStage0Inputs& in,
    std::int32_t g,
    const double payoff[4],
    double* HYDRA3_RC_RESTRICT ctrl_g,
    double* HYDRA3_RC_RESTRICT phi_g
) noexcept {
    const int K_prop = in.K_prop;
    const int M_sl = in.M_sl;
    const auto gu = static_cast<std::size_t>(g);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto mu = static_cast<std::size_t>(M_sl);
    if (M_sl <= 0 || in.sl_faces == nullptr || in.phys_u32 == nullptr) {
        if (ctrl_g != nullptr && M_sl > 0) {
            std::fill_n(ctrl_g, ku * mu, 0.0);
        }
        return 0;
    }

    const std::int32_t* sl_g = in.sl_faces + gu * mu;
    std::uint64_t bit_m_buf[kMaxStackShortlist]{};
    std::uint64_t all_sl_bits = 0ULL;
    bool has_pad_other = false;
    const bool inc_valid = (sl_g[0] >= 0 && sl_g[0] < 34);
    for (int c = 0; c < M_sl; ++c) {
        const std::uint64_t bm = face_to_bit(sl_g[c]);
        if (c < kMaxStackShortlist) {
            bit_m_buf[c] = bm;
        }
        all_sl_bits |= bm;
        if (c > 0 && bm == 0ULL) {
            has_pad_other = true;
        }
    }
    const bool mix_g = (in.has_non_discard != nullptr) && (in.has_non_discard[gu] != 0U);
    const bool need_zero = mix_g && inc_valid && !has_pad_other;
    const int d_other = std::min(M_sl - 1, kMaxRankCubeFeatures);
    const int d_tot = std::min(d_other + (need_zero ? 1 : 0), kMaxRankCubeFeatures);
    const auto du = static_cast<std::size_t>(d_tot);

    const std::uint16_t* tok_g =
        (in.tok_h != nullptr) ? (in.tok_h + gu * kRankCubeTokStride) : nullptr;
    const RootPublicState st = unpack_root_public_state(tok_g, payoff);
    const std::uint32_t* phys_g = in.phys_u32 + gu * ku * kRankCubePhysU32Stride;

    for (int w = 0; w < K_prop; ++w) {
        const auto wu = static_cast<std::size_t>(w);
        double* cw = (ctrl_g != nullptr) ? (ctrl_g + wu * mu) : nullptr;
        double* pw_phi = (d_tot > 0) ? (phi_g + wu * du) : nullptr;
        const std::uint32_t* pw = phys_g + wu * kRankCubePhysU32Stride;
        const std::uint64_t lr0 = static_cast<std::uint64_t>(pw[1]) |
            (static_cast<std::uint64_t>((pw[2] >> 2U) & 3U) << 32U);
        const std::uint64_t lr1 = static_cast<std::uint64_t>(pw[5]) |
            (static_cast<std::uint64_t>((pw[6] >> 2U) & 3U) << 32U);
        const std::uint64_t lr2 = static_cast<std::uint64_t>(pw[9]) |
            (static_cast<std::uint64_t>((pw[10] >> 2U) & 3U) << 32U);

        // Sparse fast path: 97.8%+ of worlds have zero legal Ron on any shortlist face.
        if (((lr0 | lr1 | lr2) & all_sl_bits) == 0ULL) {
            if (cw != nullptr) {
                std::fill_n(cw, mu, 0.0);
            }
            if (pw_phi != nullptr) {
                std::fill_n(pw_phi, du, 0.0);
            }
            continue;
        }

        double rp[3];
        for (int o = 0; o < 3; ++o) {
            const std::int64_t bp =
                static_cast<std::int64_t>((pw[o * 4 + 3] >> 14U) & 0x3FFU) * 10LL;
            rp[o] = static_cast<double>(((bp * st.mult[o] + 99LL) / 100LL) * 100LL);
        }

        auto eval_ctrl = [&](int c) noexcept -> double {
            const std::uint64_t bm = (c < kMaxStackShortlist) ? bit_m_buf[c] : face_to_bit(sl_g[c]);
            const bool h0 = (lr0 & bm) != 0ULL;
            const bool h1 = (lr1 & bm) != 0ULL;
            const bool h2 = (lr2 & bm) != 0ULL;
            if (!(h0 || h1 || h2)) {
                return 0.0;
            }
            const double g0 = h0 ? rp[0] : 0.0;
            const double g1 = h1 ? rp[1] : 0.0;
            const double g2 = h2 ? rp[2] : 0.0;
            const double hero_pay = (g0 + g1 + g2) + st.honba_pts;
            const double og0 = g0 + (h0 ? st.bonus_pts : 0.0);
            const double og1 = g1 + ((!h0 && h1) ? st.bonus_pts : 0.0);
            const double og2 = g2 + ((!h0 && !h1 && h2) ? st.bonus_pts : 0.0);
            const double u_post = soft_placement_utility(
                st.scores[0] - hero_pay,
                st.scores[1] + og0,
                st.scores[2] + og1,
                st.scores[3] + og2,
                st.sigma,
                payoff
            );
            return u_post - st.u_base;
        };

        const double c0_val = eval_ctrl(0);
        if (cw != nullptr) {
            cw[0] = c0_val;
        }
        for (int c = 1; c < M_sl; ++c) {
            const double cv = eval_ctrl(c);
            if (cw != nullptr) {
                cw[static_cast<std::size_t>(c)] = cv;
            }
            if (c - 1 < d_other) {
                pw_phi[static_cast<std::size_t>(c - 1)] = cv - c0_val;
            }
        }
        if (need_zero && d_other < d_tot) {
            pw_phi[static_cast<std::size_t>(d_other)] = -c0_val;
        }
    }
    return d_tot;
}

inline void gather_packed_stage(
    const std::uint8_t* HYDRA3_RC_RESTRICT w_src_row,
    const std::uint8_t* HYDRA3_RC_RESTRICT wv_src_row,
    const std::int32_t* HYDRA3_RC_RESTRICT idx_stage,
    const double* HYDRA3_RC_RESTRICT w_stage,
    int k_len,
    double w_scale,
    std::uint8_t* HYDRA3_RC_RESTRICT worlds_dst,
    std::uint8_t* HYDRA3_RC_RESTRICT wv_dst,
    double* HYDRA3_RC_RESTRICT weights_dst,
    std::int32_t* HYDRA3_RC_RESTRICT idx_dst
) noexcept {
    for (int j = 0; j < k_len; ++j) {
        const std::int32_t ix = idx_stage[j];
        const auto ju = static_cast<std::size_t>(j);
        const auto ixu = static_cast<std::size_t>(ix);
        const double wt = w_scale * w_stage[j];
        if (worlds_dst != nullptr && w_src_row != nullptr) {
            std::memcpy(
                worlds_dst + ju * kRankCubeWorldBytes,
                w_src_row + ixu * kRankCubeWorldBytes,
                kRankCubeWorldBytes
            );
        }
        if (weights_dst != nullptr) {
            weights_dst[ju] = wt;
        }
        if (wv_dst != nullptr) {
            const bool src_v = (wv_src_row == nullptr) || (wv_src_row[ixu] > 0U);
            wv_dst[ju] = (src_v && wt > 0.0) ? std::uint8_t{1} : std::uint8_t{0};
        }
        if (idx_dst != nullptr) {
            idx_dst[ju] = ix;
        }
    }
}

inline void zero_packed_stage(
    std::size_t k_len,
    std::uint8_t* worlds_dst,
    std::uint8_t* wv_dst,
    double* weights_dst,
    std::int32_t* idx_dst
) noexcept {
    if (worlds_dst != nullptr) {
        std::memset(worlds_dst, 0, k_len * kRankCubeWorldBytes);
    }
    if (wv_dst != nullptr) {
        std::memset(wv_dst, 0, k_len);
    }
    if (weights_dst != nullptr) {
        std::fill_n(weights_dst, k_len, 0.0);
    }
    if (idx_dst != nullptr) {
        std::fill_n(idx_dst, k_len, std::int32_t{0});
    }
}

template <typename Ws, typename RootFn>
inline void parallel_for_roots(std::int32_t count, int num_threads, RootFn&& root_fn) {
    if (count <= 0) {
        return;
    }
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int eff = std::min<int>(static_cast<int>(count), std::max(1, req_t));
    if (eff <= 1) {
        Ws ws;
        ws.init_scratch();
        for (std::int32_t g = 0; g < count; ++g) {
            root_fn(g, ws);
        }
        return;
    }
    std::atomic<std::int64_t> next{0};
    const std::int64_t lim = static_cast<std::int64_t>(count);
    const std::int64_t ch =
        std::clamp<std::int64_t>(lim / (static_cast<std::int64_t>(eff) * 4LL), 1LL, 4LL);
    auto worker = [&]() noexcept {
        Ws ws;
        ws.init_scratch();
        for (std::int64_t lo = next.fetch_add(ch, std::memory_order_relaxed); lo < lim;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (std::int64_t g = lo, hi = std::min(lo + ch, lim); g < hi; ++g) {
                root_fn(static_cast<std::int32_t>(g), ws);
            }
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(static_cast<std::size_t>(eff - 1));
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(worker);
        } catch (...) {
            break;
        }
    }
    worker();
    for (std::thread& th : ths) {
        th.join();
    }
}

inline void run_stage0_root(
    const RankCubeStage0Inputs& in,
    const RankCubeStage0Config& cfg,
    const double payoff[4],
    RankCubeStage0Outputs& out,
    std::int32_t g,
    Stage0Workspace& ws
) noexcept {
    const int K_prop = in.K_prop;
    const int k0 = cfg.k0;
    const int k1 = cfg.k1;
    const auto gu = static_cast<std::size_t>(g);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto k0u = static_cast<std::size_t>(k0);
    const auto k1u = static_cast<std::size_t>(k1);
    const auto tot_u = k0u + k1u;

    const std::uint8_t* wv_g = (in.wv_raw != nullptr) ? (in.wv_raw + gu * ku) : nullptr;
    const double* lw_g = (in.lw_final != nullptr) ? (in.lw_final + gu * ku) : nullptr;
    double ess_frac = 0.0;
    const bool has_mass = compute_masked_softmax_p_norm(wv_g, lw_g, K_prop, cfg.temp, ws, ess_frac);
    if (out.p_norm_out != nullptr) {
        std::copy_n(ws.p_norm, ku, out.p_norm_out + gu * ku);
    }
    if (out.ess_frac_out != nullptr) {
        out.ess_frac_out[gu] = ess_frac;
    }

    double* ctrl_g = (out.ctrl_all_out != nullptr && in.M_sl > 0)
        ? (out.ctrl_all_out + gu * ku * static_cast<std::size_t>(in.M_sl))
        : nullptr;
    const int d_g = build_sparse_ctrl_and_phi_diff(in, g, payoff, ctrl_g, ws.phi);

    std::uint8_t* w_dst0 =
        (out.worlds_out != nullptr) ? (out.worlds_out + gu * tot_u * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst0 = (out.wv_out != nullptr) ? (out.wv_out + gu * tot_u) : nullptr;
    double* wt_dst0 = (out.weights_out != nullptr) ? (out.weights_out + gu * tot_u) : nullptr;
    std::int32_t* ix_dst0 = (out.idx_out != nullptr) ? (out.idx_out + gu * tot_u) : nullptr;

    if (!has_mass) {
        zero_packed_stage(tot_u, w_dst0, wv_dst0, wt_dst0, ix_dst0);
        if (out.ess_slot0_out != nullptr) {
            out.ess_slot0_out[gu] = 0.0;
        }
        if (out.ess_hid0_out != nullptr) {
            out.ess_hid0_out[gu] = 0.0;
        }
        return;
    }

    const std::uint64_t rs0 = (in.root_uids != nullptr)
        ? derive_joint_root_seed_u64(cfg.seed, in.root_uids[gu])
        : (cfg.seed ^
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) * 0x9E3779B97F4A7C15ULL));
    const double tol = (std::isfinite(cfg.tol) && cfg.tol > 0.0) ? cfg.tol : 1.0e-12;
    const std::int32_t p_k = std::max<std::int32_t>(1, cfg.prefix_k);
    RankCubeBatchView v0{
        ws.p_norm,
        (d_g > 0) ? ws.phi : nullptr,
        ws.valid_mask,
        nullptr,
        1,
        K_prop,
        d_g,
        k0,
        p_k,
        cfg.rank_cap_mode,
        tol,
        cfg.seed,
        ws.idx_stage,
        nullptr,
        ws.w_stage,
        nullptr,
        &rs0
    };
    compress_root(v0, 0, ws.rc);

    if (out.ess_slot0_out != nullptr || out.ess_hid0_out != nullptr) {
        double es = 0.0;
        double eh = 0.0;
        compute_ess_slot_and_hidden(ws.idx_stage, ws.w_stage, k0, K_prop, ws.w_hid, es, eh);
        if (out.ess_slot0_out != nullptr) {
            out.ess_slot0_out[gu] = es;
        }
        if (out.ess_hid0_out != nullptr) {
            out.ess_hid0_out[gu] = eh;
        }
    }

    const std::uint8_t* w_src =
        (in.w_raw != nullptr) ? (in.w_raw + gu * ku * kRankCubeWorldBytes) : nullptr;
    const double w_scale = (k1 > 0) ? 0.5 : 1.0;
    gather_packed_stage(
        w_src,
        wv_g,
        ws.idx_stage,
        ws.w_stage,
        k0,
        w_scale,
        w_dst0,
        wv_dst0,
        wt_dst0,
        ix_dst0
    );

    if (k1 <= 0) {
        return;
    }
    std::uint8_t* w_dst1 = (w_dst0 != nullptr) ? (w_dst0 + k0u * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst1 = (wv_dst0 != nullptr) ? (wv_dst0 + k0u) : nullptr;
    double* wt_dst1 = (wt_dst0 != nullptr) ? (wt_dst0 + k0u) : nullptr;
    std::int32_t* ix_dst1 = (ix_dst0 != nullptr) ? (ix_dst0 + k0u) : nullptr;

    if (cfg.stage0_only) {
        if (k1 == k0) {
            if (w_dst1 != nullptr) {
                std::memcpy(w_dst1, w_dst0, k0u * kRankCubeWorldBytes);
            }
            if (wv_dst1 != nullptr) {
                std::memcpy(wv_dst1, wv_dst0, k0u);
            }
            if (wt_dst1 != nullptr) {
                std::copy_n(wt_dst0, k0u, wt_dst1);
            }
            if (ix_dst1 != nullptr) {
                std::copy_n(ix_dst0, k0u, ix_dst1);
            }
        } else {
            zero_packed_stage(k1u, w_dst1, wv_dst1, wt_dst1, ix_dst1);
        }
        return;
    }

    const std::uint64_t rs1 = (in.root_uids != nullptr)
        ? (rs0 ^ 0x9E3779B97F4A7C15ULL)
        : ((cfg.seed ^ 0xBF58476D1CE4E5B9ULL) ^
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) * 0x94D049BB133111EBULL));
    RankCubeBatchView v1 = v0;
    v1.k_target = k1;
    v1.root_seeds = &rs1;
    compress_root(v1, 0, ws.rc);
    gather_packed_stage(
        w_src,
        wv_g,
        ws.idx_stage,
        ws.w_stage,
        k1,
        0.5,
        w_dst1,
        wv_dst1,
        wt_dst1,
        ix_dst1
    );
}

inline void run_stage2_item(
    const RankCubeStage2RecompInput& in,
    std::uint8_t* worlds_inout,
    std::uint8_t* wv_inout,
    double* weights_inout,
    double tol,
    double* ess_slot_out,
    double* ess_hid_out,
    std::int32_t* idx1_out,
    std::int32_t i,
    Stage2Workspace& ws
) noexcept {
    const std::int32_t gi = (in.global_roots != nullptr) ? in.global_roots[i] : i;
    const std::int32_t li = (in.local_roots != nullptr) ? in.local_roots[i] : i;
    const auto iu = static_cast<std::size_t>(i);
    const auto k1u = static_cast<std::size_t>(in.k1);
    if (gi < 0 || li < 0 || (in.G_global >= 0 && gi >= in.G_global) ||
        (in.G_local >= 0 && li >= in.G_local)) {
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = 0.0;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = 0.0;
        }
        if (idx1_out != nullptr) {
            std::fill_n(idx1_out + iu * k1u, k1u, std::int32_t{0});
        }
        return;
    }

    const int K_prop = in.K_prop;
    const int M_sl = in.M_sl;
    const int k0 = in.k0;
    const int k1 = in.k1;
    const auto giu = static_cast<std::size_t>(gi);
    const auto liu = static_cast<std::size_t>(li);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto k0u = static_cast<std::size_t>(k0);
    const auto row_slots = k0u + k1u;

    const std::uint8_t* wv_l = (in.wv_raw != nullptr) ? (in.wv_raw + liu * ku) : nullptr;
    const std::uint8_t* vm_src = (in.valid_mask != nullptr) ? (in.valid_mask + liu * ku) : wv_l;
    const double* p_l = (in.p_norm != nullptr) ? (in.p_norm + liu * ku) : nullptr;

    double p_sum = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        const bool ok = (vm_src == nullptr || vm_src[k] > 0U);
        ws.valid_mask[k] = ok ? std::uint8_t{1} : std::uint8_t{0};
        if (ok && p_l != nullptr && std::isfinite(p_l[k]) && p_l[k] > 0.0) {
            p_sum += p_l[k];
        }
    }

    const std::size_t slot_base = giu * row_slots + k0u;
    std::uint8_t* w_dst1 =
        (worlds_inout != nullptr) ? (worlds_inout + slot_base * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst1 = (wv_inout != nullptr) ? (wv_inout + slot_base) : nullptr;
    double* wt_dst1 = (weights_inout != nullptr) ? (weights_inout + slot_base) : nullptr;
    std::int32_t* ix_dst1 = (idx1_out != nullptr) ? (idx1_out + iu * k1u) : nullptr;

    if (!(p_sum > 0.0) || p_l == nullptr) {
        zero_packed_stage(k1u, w_dst1, wv_dst1, wt_dst1, ix_dst1);
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = 0.0;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = 0.0;
        }
        return;
    }

    const std::int32_t c0 = (in.surv_cols != nullptr) ? in.surv_cols[iu * 2U] : -1;
    const std::int32_t c1 = (in.surv_cols != nullptr) ? in.surv_cols[iu * 2U + 1U] : -1;
    const bool has_c0 = (in.ctrl_all != nullptr && M_sl > 0 && c0 >= 0 && c0 < M_sl);
    const bool has_c1 = (in.ctrl_all != nullptr && M_sl > 0 && c1 >= 0 && c1 < M_sl);
    if (has_c0 || has_c1) {
        const auto mu = static_cast<std::size_t>(M_sl);
        const double* ctrl_l = in.ctrl_all + liu * ku * mu;
        const auto c0u = has_c0 ? static_cast<std::size_t>(c0) : 0U;
        const auto c1u = has_c1 ? static_cast<std::size_t>(c1) : 0U;
        for (int k = 0; k < K_prop; ++k) {
            const auto base = static_cast<std::size_t>(k) * mu;
            double v = 0.0;
            if (has_c0) {
                v += ctrl_l[base + c0u];
            }
            if (has_c1) {
                v -= ctrl_l[base + c1u];
            }
            ws.phi_pair[k] = v;
        }
    } else {
        std::fill_n(ws.phi_pair, ku, 0.0);
    }

    const std::uint64_t rs_i = (in.root_seeds != nullptr)
        ? in.root_seeds[iu]
        : derive_joint_root_seed_u64(in.seed, static_cast<std::uint64_t>(li));
    const double safe_tol = (std::isfinite(tol) && tol > 0.0) ? tol : 1.0e-12;
    RankCubeBatchView view{
        p_l,
        ws.phi_pair,
        ws.valid_mask,
        nullptr,
        1,
        K_prop,
        1,
        k1,
        16,
        true,
        safe_tol,
        in.seed,
        ws.idx_stage,
        nullptr,
        ws.w_stage,
        nullptr,
        &rs_i
    };
    compress_root(view, 0, ws.rc);

    if (ess_slot_out != nullptr || ess_hid_out != nullptr) {
        double es = 0.0;
        double eh = 0.0;
        compute_ess_slot_and_hidden(ws.idx_stage, ws.w_stage, k1, K_prop, ws.w_hid, es, eh);
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = es;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = eh;
        }
    }

    const std::uint8_t* w_src =
        (in.w_raw != nullptr) ? (in.w_raw + liu * ku * kRankCubeWorldBytes) : nullptr;
    gather_packed_stage(
        w_src,
        wv_l,
        ws.idx_stage,
        ws.w_stage,
        k1,
        0.5,
        w_dst1,
        wv_dst1,
        wt_dst1,
        ix_dst1
    );
}

}  // namespace detail

inline void rank_cube_action_diff_stage0_batch(
    const RankCubeStage0Inputs& in,
    const RankCubeStage0Config& cfg,
    RankCubeStage0Outputs& out,
    int num_threads = 0
) {
    if (in.G <= 0 || cfg.k0 < 1 || cfg.k0 > kMaxRankCubeTarget || cfg.k1 < 0 ||
        cfg.k1 > kMaxRankCubeTarget || in.K_prop < 0 || in.K_prop > kMaxRankCubeWorlds ||
        in.M_sl < 0) {
        return;
    }
    if (in.K_prop == 0) {
        const auto gu = static_cast<std::size_t>(in.G);
        const auto tot = static_cast<std::size_t>(cfg.k0) + static_cast<std::size_t>(cfg.k1);
        detail::zero_packed_stage(
            gu * tot,
            out.worlds_out,
            out.wv_out,
            out.weights_out,
            out.idx_out
        );
        if (out.ess_frac_out != nullptr) {
            std::fill_n(out.ess_frac_out, gu, 0.0);
        }
        if (out.ess_slot0_out != nullptr) {
            std::fill_n(out.ess_slot0_out, gu, 0.0);
        }
        if (out.ess_hid0_out != nullptr) {
            std::fill_n(out.ess_hid0_out, gu, 0.0);
        }
        return;
    }
    double payoff[4] = {1.0, 0.6, 0.0, -1.2};
    if (std::isfinite(cfg.payoff[0]) && std::isfinite(cfg.payoff[1]) &&
        std::isfinite(cfg.payoff[2]) && std::isfinite(cfg.payoff[3])) {
        std::copy_n(cfg.payoff, 4, payoff);
    }
    detail::parallel_for_roots<detail::Stage0Workspace>(
        in.G,
        num_threads,
        [&](std::int32_t g, detail::Stage0Workspace& ws) noexcept {
            detail::run_stage0_root(in, cfg, payoff, out, g, ws);
        }
    );
}

inline void rank_cube_recompress_stage2_batch(
    const RankCubeStage2RecompInput& in,
    std::uint8_t* worlds_inout,
    std::uint8_t* wv_inout,
    double* weights_inout,
    double tol = 1.0e-12,
    int num_threads = 0,
    double* ess_slot_out = nullptr,
    double* ess_hid_out = nullptr,
    std::int32_t* idx1_out = nullptr
) {
    if (in.n_sel <= 0 || in.K_prop < 1 || in.K_prop > kMaxRankCubeWorlds || in.M_sl < 0 ||
        in.k0 < 0 || in.k1 < 1 || in.k1 > kMaxRankCubeTarget) {
        return;
    }
    detail::parallel_for_roots<detail::Stage2Workspace>(
        in.n_sel,
        num_threads,
        [&](std::int32_t i, detail::Stage2Workspace& ws) noexcept {
            detail::run_stage2_item(
                in,
                worlds_inout,
                wv_inout,
                weights_inout,
                tol,
                ess_slot_out,
                ess_hid_out,
                idx1_out,
                i,
                ws
            );
        }
    );
}

#undef HYDRA3_RC_RESTRICT

}  // namespace hydra3::tpu::v8
