#pragma once

namespace hydra3::tpu::v8 {
namespace sel_detail {

template <typename RootFn>
inline void parallel_for_select(int G, int M_max, int K_tot, int num_threads, RootFn&& root_fn) {
    if (G <= 0) {
        return;
    }
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int eff = std::min(
        G,
        std::max(1, (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap))
    );
    if (eff <= 1) {
        SelectWorkspace ws;
        ws.reserve_for(M_max, K_tot);
        for (int g = 0; g < G; ++g) {
            root_fn(g, ws);
        }
        return;
    }
    std::atomic<int> next{0};
    const int ch = std::clamp(G / (eff * 4), 1, 8);
    auto worker = [&]() noexcept {
        SelectWorkspace ws;
        ws.reserve_for(M_max, K_tot);
        for (int lo = next.fetch_add(ch, std::memory_order_relaxed); lo < G;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (int g = lo, hi = std::min(lo + ch, G); g < hi; ++g) {
                root_fn(g, ws);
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

inline void run_halving_root(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    int g,
    std::int32_t* surv_out,
    std::int32_t* surv_out_cnt,
    SelectWorkspace& ws
) noexcept {
    const auto gu = static_cast<std::size_t>(g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    std::int32_t* dst = surv_out + gu * mu;
    std::fill_n(dst, mu, std::int32_t{-1});
    const int m_s = extract_valid_survivors(in, g, ws.surv.data()), keep = std::max(1, cfg.keep_k);
    const int ku = (in.k_used != nullptr) ? std::clamp(in.k_used[gu], 0, in.K_tot) : in.K_tot;
    if (m_s <= 0) {
        if (surv_out_cnt != nullptr) {
            surv_out_cnt[gu] = 0;
        }
        return;
    }
    const std::int32_t* sv = ws.surv.data();
    const bool has_zero = std::find(sv, sv + m_s, std::int32_t{0}) != (sv + m_s);
    if (m_s <= keep || ku <= 0) {
        const int take = std::min(m_s, keep);
        std::copy_n(sv, take, dst);
        if (cfg.pin_incumbent && has_zero &&
            std::find(dst, dst + take, std::int32_t{0}) == (dst + take)) {
            dst[take - 1] = 0;
        }
        std::sort(dst, dst + take);
        if (surv_out_cnt != nullptr) {
            surv_out_cnt[gu] = take;
        }
        return;
    }
    const double* wg = in.weights + gu * ktu;
    double *pw = ws.p_w.data(), w_sum = 0.0;
    for (int k = 0; k < ku; ++k) {
        pw[k] = (std::isfinite(wg[k]) && wg[k] > 0.0) ? wg[k] : 0.0;
        w_sum += pw[k];
    }
    for (int k = 0; k < ku; ++k) {
        pw[k] = (w_sum > 0.0) ? (pw[k] / w_sum) : (1.0 / static_cast<double>(ku));
    }
    RootCtx c{g, m_s, ku, 0, 0, false, 0.0, 0.0, -1.0, 0.0};
    const double tau = (std::isfinite(cfg.tau) && cfg.tau >= 0.0) ? cfg.tau : 0.0;
    apply_prior_kl_floor(in.log_pi + gu * mu, sv, m_s, cfg.prior_kl_floor, ws.lp_eff.data());
    double j_unused = 0.0;
    compute_q_bar_scores_and_jensen(in, c, tau, false, ws, j_unused);
    const double mp_leak = (std::isfinite(cfg.mp_pikl_leak_weight) && cfg.mp_pikl_leak_weight > 0.0)
        ? cfg.mp_pikl_leak_weight
        : 0.0;
    const double mg_tau = (std::isfinite(cfg.margin_gate_tau_m) && cfg.margin_gate_tau_m >= 0.0)
        ? cfg.margin_gate_tau_m
        : -1.0;
    bool use_adm = false;
    if (in.q_opps_acc != nullptr && (mp_leak > 0.0 || mg_tau >= 0.0)) {
        compute_q_opps_weighted(in, c, ws);
        const int inc = has_zero ? static_cast<int>(std::find(sv, sv + m_s, 0) - sv) : 0;
        use_adm = (mg_tau >= 0.0);
        for (int j = 0; j < m_s; ++j) {
            const double lk = opp_leak_at(ws.q_opps_s.data(), mu, j, inc, use_adm);
            if (use_adm) {
                ws.adm[static_cast<std::size_t>(j)] = (lk <= mg_tau) ? 1U : 0U;
            } else {
                ws.scores[static_cast<std::size_t>(j)] -= mp_leak * lk;
            }
        }
    }
    int* ord = ws.order.data();
    const double* sc = ws.scores.data();
    const std::uint8_t* adm = ws.adm.data();
    for (int j = 0; j < m_s; ++j) {
        ord[j] = j;
    }
    std::sort(ord, ord + m_s, [&](int a, int b) noexcept {
        if (use_adm && adm[a] != adm[b]) {
            return adm[a] > adm[b];
        }
        const bool na = std::isnan(sc[a]);
        const bool nb = std::isnan(sc[b]);
        if (na != nb) {
            return !na;
        }
        if (!na && sc[a] != sc[b]) {
            return sc[a] > sc[b];
        }
        return a < b;
    });
    for (int t = 0; t < keep; ++t) {
        dst[t] = sv[ord[t]];
    }
    if (cfg.pin_incumbent && has_zero &&
        std::find(dst, dst + keep, std::int32_t{0}) == (dst + keep)) {
        dst[keep - 1] = 0;
    }
    std::sort(dst, dst + keep);
    if (surv_out_cnt != nullptr) {
        surv_out_cnt[gu] = keep;
    }
}

inline AntiGridlockPick apply_mp_pikl_final(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    const RootCtx& c,
    SelectWorkspace& ws
) noexcept {
    const auto mu = static_cast<std::size_t>(in.M_max);
    const double *pp = ws.pi_prior.data(), *qb = ws.q_bar.data();
    double *pw = ws.pi_work.data(), *qt = ws.q_tilde.data(), *lk = ws.leak.data(),
           *dt = ws.d_tmp.data();
    double q_max = -std::numeric_limits<double>::infinity(),
           q_min = std::numeric_limits<double>::infinity();
    for (int j = 0; j < c.m_s; ++j) {
        lk[j] = c.have_opps ? opp_leak_at(ws.q_opps_s.data(), mu, j, c.inc_pos, false) : 0.0;
        qt[j] = qb[j] - ((c.mp_leak > 0.0 && lk[j] > 0.0) ? (c.mp_leak * lk[j]) : 0.0);
        q_max = std::max(q_max, qt[j]);
        q_min = std::min(q_min, qt[j]);
    }
    double kl_tilt = 0.0;
    bool has_kl = false;
    if (q_max == q_min) {
        std::copy_n(pp, c.m_s, pw);
        has_kl = true;
    } else if (q_max - qt[c.inc_pos] > 0.0) {
        kl_tilt = eval_pikl_tilt(pp, qt, c.m_s, c.mp_tau, pw, dt);
        has_kl = true;
    } else {
        for (int j = 0; j < c.m_s; ++j) {
            dt[j] = std::log(pp[j]) + std::max((qt[j] - q_max) / c.mp_tau, -700.0);
        }
        softmax_strict_pos(dt, c.m_s, pw);
    }
    if (c.eps > 0.0) {
        double tot = 0.0;
        for (int j = 0; j < c.m_s; ++j) {
            pw[j] = (1.0 - c.eps) * pw[j] + c.eps * pp[j];
            tot += pw[j];
        }
        if (tot != 1.0 && tot > 0.0) {
            for (int j = 0; j < c.m_s; ++j) {
                pw[j] /= tot;
            }
        }
        has_kl = false;
    }
    const double kl_out = has_kl ? kl_tilt : kl_direct(pw, pp, c.m_s);
    const int det = argmax_f64(pw, c.m_s);
    const int cm = (!cfg.mp_pikl_deterministic && in.root_seeds != nullptr)
        ? sample_categorical_seed(pw, c.m_s, in.root_seeds[c.g])
        : det;
    return {cm, kl_out, lk[cm], 0U, static_cast<std::uint8_t>(cm != det ? 1U : 0U)};
}

inline AntiGridlockPick apply_margin_gate_final(
    const SearchSelectBatchView& in,
    const RootCtx& c,
    SelectWorkspace& ws
) noexcept {
    const auto mu = static_cast<std::size_t>(in.M_max);
    const double* sc = ws.scores.data();
    double *mh = ws.leak.data(), best_sc = -std::numeric_limits<double>::infinity();
    int a_cert = c.inc_pos;
    for (int j = 0; j < c.m_s; ++j) {
        mh[j] = c.have_opps ? opp_leak_at(ws.q_opps_s.data(), mu, j, c.inc_pos, true) : 0.0;
        if (mh[j] <= c.mg_tau && sc[j] > best_sc) {
            best_sc = sc[j];
            a_cert = j;
        }
    }
    a_cert = (sc[a_cert] <= sc[c.inc_pos]) ? c.inc_pos : a_cert;
    const std::uint8_t blk = (mh[c.best_m] > c.mg_tau) ? 1U : 0U;
    const int cm = (c.eps > 0.0) ? mix_ggse_and_pick(in, c, a_cert, ws) : a_cert;
    return {cm, 0.0, mh[cm], blk, static_cast<std::uint8_t>(cm != a_cert ? 1U : 0U)};
}

inline void write_final_row(
    SearchFinalSelectOut& out,
    std::size_t gu,
    std::int32_t pos,
    double ess_r,
    double jensen,
    double se,
    const AntiGridlockPick& ag
) noexcept {
    auto put = [gu](auto* p, auto v) noexcept {
        if (p != nullptr) {
            p[gu] = v;
        }
    };
    put(out.chosen_cand_pos, pos);
    put(out.ess_ratio, ess_r);
    put(out.jensen_gap, jensen);
    put(out.crn_se, se);
    put(out.kl_div, ag.kl_div);
    put(out.chosen_leakage, ag.chosen_leakage);
    put(out.margin_blocked, ag.margin_blocked);
    put(out.stoch_flipped, ag.stoch_flipped);
}

inline void run_final_root(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    int g,
    SearchFinalSelectOut& out,
    SelectWorkspace& ws
) noexcept {
    const auto gu = static_cast<std::size_t>(g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    const int m_s = extract_valid_survivors(in, g, ws.surv.data());
    const int ku = (in.k_used != nullptr) ? std::clamp(in.k_used[gu], 0, in.K_tot) : in.K_tot;
    if (m_s <= 0 || ku <= 0) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    const double* wg = in.weights + gu * ktu;
    double *pw = ws.p_w.data(), w_sum = 0.0, sum_p2 = 0.0;
    for (int k = 0; k < ku; ++k) {
        if (!std::isfinite(wg[k]) || wg[k] < 0.0) {
            write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
            return;
        }
        w_sum += wg[k];
    }
    if (!(w_sum > 0.0)) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    for (int k = 0; k < ku; ++k) {
        pw[k] = wg[k] / w_sum;
        sum_p2 += pw[k] * pw[k];
    }
    const double ess_r = std::min(1.0, (1.0 / std::max(sum_p2, 1.0e-30)) / static_cast<double>(ku));
    const double tau = (std::isfinite(cfg.tau) && cfg.tau >= 0.0) ? cfg.tau : 0.0;
    const double mp_tau =
        (std::isfinite(cfg.mp_pikl_tau) && cfg.mp_pikl_tau > 0.0) ? cfg.mp_pikl_tau : 0.0;
    const double mp_leak =
        (mp_tau > 0.0 && std::isfinite(cfg.mp_pikl_leak_weight) && cfg.mp_pikl_leak_weight > 0.0)
        ? cfg.mp_pikl_leak_weight
        : 0.0;
    const double mg_tau =
        (mp_tau == 0.0 && std::isfinite(cfg.margin_gate_tau_m) && cfg.margin_gate_tau_m >= 0.0)
        ? cfg.margin_gate_tau_m
        : -1.0;
    const double eps = std::isfinite(cfg.ggse_eps) ? std::clamp(cfg.ggse_eps, 0.0, 1.0) : 0.0;
    RootCtx c{
        g,
        m_s,
        ku,
        0,
        0,
        (in.q_opps_acc != nullptr) && (mp_leak > 0.0 || mg_tau >= 0.0),
        mp_tau,
        mp_leak,
        mg_tau,
        eps
    };
    apply_prior_kl_floor(
        in.log_pi + gu * mu,
        ws.surv.data(),
        m_s,
        cfg.prior_kl_floor,
        ws.lp_eff.data()
    );
    double jensen = 0.0;
    compute_q_bar_scores_and_jensen(in, c, tau, true, ws, jensen);
    for (int j = 0; j < m_s; ++j) {
        const auto ju = static_cast<std::size_t>(j);
        if (!std::isfinite(ws.lp_eff[ju]) || !std::isfinite(ws.q_bar[ju]) ||
            !std::isfinite(ws.scores[ju])) {
            write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
            return;
        }
    }
    if (!std::isfinite(jensen)) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    c.best_m = argmax_f64(ws.scores.data(), m_s);
    AntiGridlockPick ag{c.best_m, 0.0, 0.0, 0U, 0U};
    if (mp_tau > 0.0 || mg_tau >= 0.0 || eps > 0.0) {
        softmax_strict_pos(ws.lp_eff.data(), m_s, ws.pi_prior.data());
        const std::int32_t* sv = ws.surv.data();
        const auto* it0 = std::find(sv, sv + m_s, std::int32_t{0});
        c.inc_pos =
            (it0 != sv + m_s) ? static_cast<int>(it0 - sv) : argmax_f64(ws.pi_prior.data(), m_s);
        if (c.have_opps) {
            compute_q_opps_weighted(in, c, ws);
            for (std::size_t o = 0U; o < 3U; ++o) {
                for (int j = 0; j < m_s; ++j) {
                    if (!std::isfinite(ws.q_opps_s[o * mu + static_cast<std::size_t>(j)])) {
                        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
                        return;
                    }
                }
            }
        }
        if (mp_tau > 0.0) {
            ag = apply_mp_pikl_final(in, cfg, c, ws);
        } else if (mg_tau >= 0.0) {
            ag = apply_margin_gate_final(in, c, ws);
        } else {
            const int cm = mix_ggse_and_pick(in, c, c.best_m, ws);
            ag = {cm, 0.0, 0.0, 0U, static_cast<std::uint8_t>(cm != c.best_m ? 1U : 0U)};
        }
    }
    const std::int32_t pos = ws.surv[static_cast<std::size_t>(ag.chosen_m)];
    const double se =
        (out.crn_se != nullptr) ? compute_paired_crn_se_vs_prior(in, g, pos, ku, ws) : 0.0;
    write_final_row(out, gu, pos, ess_r, jensen, se, ag);
}
}  // namespace sel_detail
}  // namespace hydra3::tpu::v8
