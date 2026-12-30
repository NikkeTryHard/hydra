#pragma once

namespace hydra3::tpu::v8 {
namespace detail {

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
}  // namespace hydra3::tpu::v8
