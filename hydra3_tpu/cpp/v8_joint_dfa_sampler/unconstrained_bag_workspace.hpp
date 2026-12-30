#pragma once

namespace hydra3::v8_joint_dfa {

// Exact unconstrained multinomial/bag forward-backward DP over rc_o in [0..13] tiles with
// binomial copy multiplicities C(r_f, k) * exp(k * theta_f), fast shifted-double path, and
// overflow-proof log-space fallback.
class UnconstrainedBagWorkspace {
public:
    void capture_root_cache(BagRootDpCache& cache) const noexcept {
        cache.valid = false;
        if (!prepared_ || use_log_space_ || rc_o_ <= 0) {
            return;
        }
        cache.rc_o = rc_o_;
        cache.include_copy_mult = include_copy_mult_;
        cache.log_scale = log_scale_;
        std::memcpy(cache.root_avail, avail_clamped_, sizeof(cache.root_avail));
        std::memcpy(cache.root_orig_cap, orig_cap_, sizeof(cache.root_orig_cap));
        std::memcpy(cache.theta, theta_, sizeof(cache.theta));
        std::memcpy(cache.root_bh_pow, bh_pow_, sizeof(cache.root_bh_pow));
        std::memcpy(cache.root_w_hat, w_hat_, sizeof(cache.root_w_hat));
        std::memcpy(cache.root_log_w, log_w_, sizeof(cache.root_log_w));
        std::memcpy(cache.root_dp, dp_, sizeof(cache.root_dp));
        cache.valid = true;
    }

    bool prepare_from_root_cache(
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        bool include_copy_multiplicity,
        const BagRootDpCache& cache
    ) noexcept {
        if (!cache.valid || avail34 == nullptr || cache.rc_o != rc_o ||
            cache.include_copy_mult != include_copy_multiplicity ||
            std::memcmp(theta.data(), cache.theta, sizeof(double) * kTileFaces) != 0) {
            return prepare(rc_o, avail34, theta, include_copy_multiplicity);
        }
        prepared_ = false;
        use_log_space_ = false;
        rc_o_ = rc_o;
        include_copy_mult_ = include_copy_multiplicity;
        log_scale_ = cache.log_scale;
        z_hat_ = 0.0;
        log_z_total_ = detail::kNegInf;

        int usable_tiles = 0;
        int first_diff = kTileFaces;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            if (a > cache.root_avail[t]) {
                return prepare(rc_o, avail34, theta, include_copy_multiplicity);
            }
            avail_clamped_[t] = a;
            theta_[t] = cache.theta[t];
            const u8 rcap = cache.root_orig_cap[t];
            if (a == cache.root_avail[t] || rcap == 0U) {
                orig_cap_[t] = rcap;
                usable_tiles += static_cast<int>(rcap);
                std::memcpy(w_hat_[t], cache.root_w_hat[t], sizeof(double) * 5U);
                std::memcpy(log_w_[t], cache.root_log_w[t], sizeof(double) * 5U);
            } else {
                if (first_diff == kTileFaces) {
                    first_diff = t;
                }
                orig_cap_[t] = a;
                usable_tiles += static_cast<int>(a);
                w_hat_[t][0] = 1.0;
                log_w_[t][0] = 0.0;
                for (int c = 1; c <= 4; ++c) {
                    if (c <= static_cast<int>(a)) {
                        const double mult =
                            include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                        const double w = cache.root_bh_pow[t][c] * mult;
                        if (!std::isfinite(w) || w <= 0.0) {
                            return prepare(rc_o, avail34, theta, include_copy_multiplicity);
                        }
                        w_hat_[t][c] = w;
                        log_w_[t][c] = static_cast<double>(c) * theta_[t] +
                            (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                    } else {
                        w_hat_[t][c] = 0.0;
                        log_w_[t][c] = detail::kNegInf;
                    }
                }
            }
        }
        if (usable_tiles < rc_o_) {
            return false;
        }

        const int copy_rows = (first_diff < kTileFaces) ? (first_diff + 1) : (kTileFaces + 1);
        std::memcpy(dp_, cache.root_dp, static_cast<std::size_t>(copy_rows) * sizeof(dp_[0]));
        if (first_diff < kTileFaces) {
            std::memset(
                dp_ + first_diff + 1,
                0,
                static_cast<std::size_t>(kTileFaces - first_diff) * sizeof(dp_[0])
            );
            for (int f = first_diff; f < kTileFaces; ++f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                for (int t = 0; t <= rc_o_; ++t) {
                    const double ft = dp_[f][t];
                    if (ft == 0.0) {
                        continue;
                    }
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    for (int c = 0; c <= cmax; ++c) {
                        dp_[f + 1][t + c] += ft * w_hat_[f][c];
                    }
                }
            }
        }
        z_hat_ = dp_[kTileFaces][rc_o_];
        if (std::isfinite(z_hat_) && z_hat_ >= 1.0e-100 && z_hat_ <= 1.0e+100) {
            const double lz = std::log(z_hat_) + static_cast<double>(rc_o_) * log_scale_;
            if (std::isfinite(lz)) {
                log_z_total_ = lz;
                prepared_ = true;
                return true;
            }
        }
        return prepare(rc_o, avail34, theta, include_copy_multiplicity);
    }

    bool prepare(
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        bool include_copy_multiplicity = true
    ) noexcept {
        prepared_ = false;
        use_log_space_ = false;
        rc_o_ = 0;
        include_copy_mult_ = include_copy_multiplicity;
        log_scale_ = 0.0;
        z_hat_ = 0.0;
        log_z_total_ = detail::kNegInf;

        if (avail34 == nullptr || rc_o < 0 || rc_o > kMaxConcealed) {
            return false;
        }
        if (!detail::is_valid_theta_array(theta)) {
            return false;
        }
        rc_o_ = rc_o;

        int usable_tiles = 0;
        double min_th = detail::kPosInf;
        double max_th = detail::kNegInf;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = a;
            const double th = theta[static_cast<std::size_t>(t)];
            theta_[t] = th;
            if (a > 0U && std::isfinite(th)) {
                orig_cap_[t] = a;
                usable_tiles += static_cast<int>(a);
                min_th = (th < min_th) ? th : min_th;
                max_th = (th > max_th) ? th : max_th;
            } else {
                orig_cap_[t] = 0U;
            }
        }
        if (rc_o_ == 0) {
            log_z_total_ = 0.0;
            z_hat_ = 1.0;
            prepared_ = true;
            return true;
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_th)) {
            return false;
        }

        for (int t = 0; t < kTileFaces; ++t) {
            log_w_[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap_[t])) {
                    log_w_[t][c] = static_cast<double>(c) * theta_[t] +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w_[t][c] = detail::kNegInf;
                }
            }
        }

        const bool same_th = (min_th == max_th);
        if (same_th) {
            log_scale_ = max_th;
        } else if (std::fabs(max_th) <= 100.0 && std::fabs(min_th) <= 100.0) {
            log_scale_ = 0.0;
        } else {
            const double half_span = 0.5 * (max_th - min_th);
            log_scale_ = max_th - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool fast_ok = build_fast_weights(same_th);
        if (fast_ok) {
            run_fast_forward();
            if (std::isfinite(z_hat_) && z_hat_ >= 1.0e-100 && z_hat_ <= 1.0e+100) {
                const double lz = std::log(z_hat_) + static_cast<double>(rc_o_) * log_scale_;
                if (!std::isfinite(lz)) {
                    return false;
                }
                log_z_total_ = lz;
                prepared_ = true;
                return true;
            }
        }

        use_log_space_ = true;
        run_log_forward();
        if (std::isfinite(log_dp_[kTileFaces][rc_o_])) {
            log_z_total_ = log_dp_[kTileFaces][rc_o_];
            prepared_ = true;
            return true;
        }
        return false;
    }

    bool has_valid_hand() const noexcept {
        return prepared_ && std::isfinite(log_z_total_);
    }

    double log_z_total() const noexcept {
        return prepared_ ? log_z_total_ : detail::kNegInf;
    }

    bool sample(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb = nullptr) const noexcept {
        if (!prepared_ || out_h34 == nullptr) {
            return false;
        }
        std::memset(out_h34, 0, kTileFaces);
        if (rc_o_ == 0) {
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb = 0.0;
            }
            return true;
        }
        double log_q = 0.0;
        int cur_t = rc_o_;
        if (!use_log_space_) {
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cmax = (static_cast<int>(orig_cap_[f]) < cur_t)
                    ? static_cast<int>(orig_cap_[f])
                    : cur_t;
                double w[5] = {};
                double tot = 0.0;
                for (int c = 0; c <= cmax; ++c) {
                    w[c] = dp_[f][cur_t - c] * w_hat_[f][c];
                    tot += w[c];
                }
                const int chosen = hydra3::v8_dfa::detail::sample_discrete(w, cmax + 1, tot, rng);
                out_h34[f] = static_cast<u8>(chosen);
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(w[chosen]) - std::log(tot);
                }
                cur_t -= chosen;
            }
        } else {
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cmax = (static_cast<int>(orig_cap_[f]) < cur_t)
                    ? static_cast<int>(orig_cap_[f])
                    : cur_t;
                double lw[5];
                double max_lw = detail::kNegInf;
                for (int c = 0; c <= cmax; ++c) {
                    const double a = log_dp_[f][cur_t - c];
                    const double b = log_w_[f][c];
                    lw[c] =
                        (a > detail::kNegInf && b > detail::kNegInf) ? (a + b) : detail::kNegInf;
                    if (lw[c] > max_lw) {
                        max_lw = lw[c];
                    }
                }
                double w[5] = {};
                double tot = 0.0;
                for (int c = 0; c <= cmax; ++c) {
                    if (lw[c] > detail::kNegInf) {
                        w[c] = std::exp(lw[c] - max_lw);
                        tot += w[c];
                    }
                }
                const int chosen = hydra3::v8_dfa::detail::sample_discrete(w, cmax + 1, tot, rng);
                out_h34[f] = static_cast<u8>(chosen);
                if (out_log_q_fb != nullptr) {
                    log_q += lw[chosen] - (max_lw + std::log(tot));
                }
                cur_t -= chosen;
            }
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q(const u8 h34[kTileFaces]) const noexcept {
        if (!prepared_ || h34 == nullptr) {
            return detail::kNegInf;
        }
        int tot = 0;
        double lw = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > orig_cap_[t]) {
                return detail::kNegInf;
            }
            tot += static_cast<int>(c);
            if (c > 0U) {
                lw += log_w_[t][c];
            }
        }
        if (tot != rc_o_) {
            return detail::kNegInf;
        }
        return lw - log_z_total_;
    }

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (!prepared_ || out_e_cnt == nullptr) {
            return false;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            out_e_cnt[t] = 0.0;
        }
        if (rc_o_ == 0) {
            return true;
        }
        if (!use_log_space_) {
            double b_cur[kMaxConcealed + 1] = {};
            double b_prev[kMaxConcealed + 1] = {};
            b_cur[rc_o_] = 1.0 / z_hat_;
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                double e_face = 0.0;
                for (int t = 0; t <= rc_o_; ++t) {
                    const double ft = dp_[f][t];
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    double bt = b_cur[t];
                    double sum_e = 0.0;
                    for (int c = 1; c <= cmax; ++c) {
                        const double wb = w_hat_[f][c] * b_cur[t + c];
                        bt += wb;
                        sum_e += static_cast<double>(c) * wb;
                    }
                    b_prev[t] = bt;
                    if (ft > 0.0 && sum_e > 0.0) {
                        e_face += ft * sum_e;
                    }
                }
                out_e_cnt[f] = e_face;
                std::memcpy(b_cur, b_prev, sizeof(b_cur));
            }
        } else {
            double lb_cur[kMaxConcealed + 1];
            double lb_prev[kMaxConcealed + 1] = {};
            for (int t = 0; t <= kMaxConcealed; ++t) {
                lb_cur[t] = detail::kNegInf;
            }
            lb_cur[rc_o_] = -log_z_total_;
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                double e_face = 0.0;
                for (int t = 0; t <= rc_o_; ++t) {
                    const double lft = log_dp_[f][t];
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    double lbt = lb_cur[t];
                    for (int c = 1; c <= cmax; ++c) {
                        if (log_w_[f][c] > detail::kNegInf && lb_cur[t + c] > detail::kNegInf) {
                            const double lwb = log_w_[f][c] + lb_cur[t + c];
                            lbt = detail::logaddexp(lbt, lwb);
                            if (lft > detail::kNegInf) {
                                e_face += static_cast<double>(c) * std::exp(lft + lwb);
                            }
                        }
                    }
                    lb_prev[t] = lbt;
                }
                out_e_cnt[f] = e_face;
                std::memcpy(lb_cur, lb_prev, sizeof(lb_cur));
            }
        }
        return true;
    }

private:
    bool prepared_ = false;
    bool use_log_space_ = false;
    int rc_o_ = 0;
    bool include_copy_mult_ = true;
    double log_scale_ = 0.0;
    double z_hat_ = 0.0;
    double log_z_total_ = detail::kNegInf;

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    double theta_[kTileFaces] = {};
    double bh_pow_[kTileFaces][5] = {};
    double w_hat_[kTileFaces][5] = {};
    double log_w_[kTileFaces][5] = {};
    double dp_[kTileFaces + 1][kMaxConcealed + 1] = {};
    double log_dp_[kTileFaces + 1][kMaxConcealed + 1] = {};

    bool build_fast_weights(bool same_th) noexcept {
        for (int t = 0; t < kTileFaces; ++t) {
            bh_pow_[t][0] = 1.0;
            w_hat_[t][0] = 1.0;
            for (int c = 1; c <= 4; ++c) {
                bh_pow_[t][c] = 0.0;
                w_hat_[t][c] = 0.0;
            }
            const u8 cap = orig_cap_[t];
            if (cap == 0U) {
                continue;
            }
            const double bh = same_th ? 1.0 : std::exp(theta_[t] - log_scale_);
            if (!std::isfinite(bh) || bh <= 0.0) {
                return false;
            }
            const u8 a = avail_clamped_[t];
            double p = bh;
            for (u8 c = 1U; c <= cap; ++c) {
                bh_pow_[t][c] = p;
                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w) || w <= 0.0) {
                    return false;
                }
                w_hat_[t][c] = w;
                if (c < cap) {
                    p *= bh;
                }
            }
        }
        return true;
    }

    void run_fast_forward() noexcept {
        std::memset(dp_, 0, sizeof(dp_));
        dp_[0][0] = 1.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const int cap = static_cast<int>(orig_cap_[f]);
            for (int t = 0; t <= rc_o_; ++t) {
                const double ft = dp_[f][t];
                if (ft == 0.0) {
                    continue;
                }
                const int rem = rc_o_ - t;
                const int cmax = (cap < rem) ? cap : rem;
                for (int c = 0; c <= cmax; ++c) {
                    dp_[f + 1][t + c] += ft * w_hat_[f][c];
                }
            }
        }
        z_hat_ = dp_[kTileFaces][rc_o_];
    }

    void run_log_forward() noexcept {
        for (int f = 0; f <= kTileFaces; ++f) {
            for (int t = 0; t <= rc_o_; ++t) {
                log_dp_[f][t] = detail::kNegInf;
            }
        }
        log_dp_[0][0] = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const int cap = static_cast<int>(orig_cap_[f]);
            for (int t = 0; t <= rc_o_; ++t) {
                const double lft = log_dp_[f][t];
                if (lft == detail::kNegInf) {
                    continue;
                }
                const int rem = rc_o_ - t;
                const int cmax = (cap < rem) ? cap : rem;
                for (int c = 0; c <= cmax; ++c) {
                    if (log_w_[f][c] > detail::kNegInf) {
                        log_dp_[f + 1][t + c] =
                            detail::logaddexp(log_dp_[f + 1][t + c], lft + log_w_[f][c]);
                    }
                }
            }
        }
    }
};

// Universal 10-symbol (g in {0,1}, c in {0..4}) layered DFA table supporting all 2^34
// genbutsu masks with zero per-query automaton rebuild.
}  // namespace hydra3::v8_joint_dfa
