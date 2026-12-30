#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

inline u64 mix_u64(u64 h, u64 v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    return h;
}

inline u64 mix_double(u64 h, double x) noexcept {
    return mix_u64(h, std::bit_cast<u64>(x));
}

inline double compute_bag_max_sum_deletion_bound_linear(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double w_dk[kTileFaces][5][5],
    const double inv_p_pow[kTileFaces][5],
    int k_del
) {
    const int rc_o = seat.rc_o;
    const std::size_t cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t sz = static_cast<std::size_t>(rc_o + 1) * cols;
    std::vector<double> b_prev(sz, 0.0);
    std::vector<double> b_curr(sz, 0.0);
    b_prev[0] = 1.0;

    int prev_l = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < k_del) ? (prev_l + cf) : k_del;
        const bool th_ok = theta_ok[f];

        for (int t = 0; t <= rc_o; ++t) {
            double* const row = b_curr.data() + static_cast<std::size_t>(t) * cols;
            std::memset(row, 0, static_cast<std::size_t>(curr_l + 1) * sizeof(double));
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const int dmax = (cf < (k_del - ep)) ? cf : (k_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = th_ok ? (cf - d) : 0;
                const double inv_pd = inv_p_pow[f][d];
                for (int t = 0; t <= rc_o; ++t) {
                    double s =
                        b_prev[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ep)];
                    const int khi = (kmax_d < t) ? kmax_d : t;
                    for (int k = 1; k <= khi; ++k) {
                        s += b_prev
                                 [static_cast<std::size_t>(t - k) * cols +
                                  static_cast<std::size_t>(ep)] *
                            w_dk[f][d][k];
                    }
                    const double cand = inv_pd * s;
                    double& dst =
                        b_curr[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ell)];
                    if (cand > dst) {
                        dst = cand;
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
    }
    return b_prev[static_cast<std::size_t>(rc_o) * cols + static_cast<std::size_t>(k_del)];
}

inline double compute_bag_max_sum_deletion_bound_log(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double log_w_dk[kTileFaces][5][5],
    const double neg_lp[kTileFaces],
    int k_del
) {
    const int rc_o = seat.rc_o;
    const std::size_t cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t sz = static_cast<std::size_t>(rc_o + 1) * cols;
    std::vector<double> b_prev(sz, kNegInf);
    std::vector<double> b_curr(sz, kNegInf);
    b_prev[0] = 0.0;

    int prev_l = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < k_del) ? (prev_l + cf) : k_del;
        const bool th_ok = theta_ok[f];

        for (int t = 0; t <= rc_o; ++t) {
            double* const row = b_curr.data() + static_cast<std::size_t>(t) * cols;
            for (int ell = 0; ell <= curr_l; ++ell) {
                row[ell] = kNegInf;
            }
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const int dmax = (cf < (k_del - ep)) ? cf : (k_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = th_ok ? (cf - d) : 0;
                const double d_nlp = static_cast<double>(d) * neg_lp[f];
                for (int t = 0; t <= rc_o; ++t) {
                    double s =
                        b_prev[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ep)];
                    const int khi = (kmax_d < t) ? kmax_d : t;
                    for (int k = 1; k <= khi; ++k) {
                        const double prev_v = b_prev
                            [static_cast<std::size_t>(t - k) * cols + static_cast<std::size_t>(ep)];
                        const double lw = log_w_dk[f][d][k];
                        if (prev_v > kNegInf && lw > kNegInf) {
                            s = logaddexp(s, prev_v + lw);
                        }
                    }
                    if (s > kNegInf) {
                        const double cand = d_nlp + s;
                        double& dst = b_curr
                            [static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ell)];
                        if (cand > dst) {
                            dst = cand;
                        }
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
    }
    return b_prev[static_cast<std::size_t>(rc_o) * cols + static_cast<std::size_t>(k_del)];
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa
