#pragma once

namespace hydra3::v8_joint_dfa {

// Certified Max-Sum Deletion-Budget Envelope (Report #5 section 12, Theorem 95):
// Computes a mathematically certified upper bound
//   log_U >= max_{0 <= d <= supply, sum_f d_f == k_del} [ log Z_seat(supply - d) - sum_f d_f * log_p[f] ]
// for unconstrained bag seats, base 4-block tenpai+Kokushi DFA seats, marked genbutsu DFA seats,
// and additive Bag+Tenpai mixture seats.
// Uses shifted linear-space DP on the fast path and exact log-space fallback on extreme potentials.
inline double compute_max_sum_deletion_bound(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const std::array<double, kTileFaces>& log_p,
    int k_del
) {
    if (seat.use_tenpai_mixture) {
        if (!detail::is_valid_bias(seat.mix_b1)) {
            return detail::kNegInf;
        }
        SeatSpec bag_only = seat;
        bag_only.use_tenpai_mixture = false;
        bag_only.tenpai_required = false;
        if (seat.mix_shared_theta) {
            const double lu_bag = compute_max_sum_deletion_bound(bag_only, supply, log_p, k_del);
            if (!std::isfinite(lu_bag)) {
                return detail::kNegInf;
            }
            if (!(seat.mix_b1 > 0.0) || !hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
                return lu_bag;
            }
            SeatSpec tenpai_only = seat;
            tenpai_only.use_tenpai_mixture = false;
            tenpai_only.tenpai_required = true;
            const double lu_t = compute_max_sum_deletion_bound(tenpai_only, supply, log_p, k_del);
            if (!std::isfinite(lu_t)) {
                return lu_bag;
            }
            return detail::logaddexp(lu_bag, detail::log_expm1_pos(seat.mix_b1) + lu_t);
        }
        if (!detail::is_valid_bias(seat.mix_b0)) {
            return detail::kNegInf;
        }
        double lu0 = detail::kNegInf;
        if (std::isfinite(seat.mix_b0)) {
            const double b0 = compute_max_sum_deletion_bound(bag_only, supply, log_p, k_del);
            if (std::isfinite(b0)) {
                lu0 = seat.mix_b0 + b0;
            }
        }
        double lu1 = detail::kNegInf;
        if (std::isfinite(seat.mix_b1) && hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
            SeatSpec tenpai_only = seat;
            tenpai_only.use_tenpai_mixture = false;
            tenpai_only.tenpai_required = true;
            tenpai_only.theta = seat.theta_tenpai;
            const double b1 = compute_max_sum_deletion_bound(tenpai_only, supply, log_p, k_del);
            if (std::isfinite(b1)) {
                lu1 = seat.mix_b1 + b1;
            }
        }
        return detail::logaddexp(lu0, lu1);
    }
    if (!detail::is_valid_supply(supply) || !detail::is_valid_theta_array(seat.theta)) {
        return detail::kNegInf;
    }
    if (seat.rc_o < 0 || seat.rc_o > kMaxConcealed || k_del < 0) {
        return detail::kNegInf;
    }
    if (seat.tenpai_required && !hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
        return detail::kNegInf;
    }

    int total_supply = 0;
    int usable_tiles = 0;
    bool theta_ok[kTileFaces] = {};
    double neg_lp[kTileFaces] = {};
    double th_min = detail::kPosInf;
    double th_max = detail::kNegInf;
    double nlp_min = detail::kPosInf;
    double nlp_max = detail::kNegInf;

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = supply[fi];
        total_supply += static_cast<int>(cf);
        if (cf > 0U) {
            if (!std::isfinite(log_p[fi])) {
                return detail::kNegInf;
            }
            const double nlp = -log_p[fi];
            neg_lp[f] = nlp;
            if (nlp < nlp_min) {
                nlp_min = nlp;
            }
            if (nlp > nlp_max) {
                nlp_max = nlp;
            }
            const double th = seat.theta[fi];
            if (std::isfinite(th)) {
                theta_ok[f] = true;
                usable_tiles += static_cast<int>(cf);
                if (th < th_min) {
                    th_min = th;
                }
                if (th > th_max) {
                    th_max = th;
                }
            }
        }
    }

    if (k_del + seat.rc_o > total_supply) {
        return detail::kNegInf;
    }
    if (seat.rc_o == 0) {
        if (k_del == 0) {
            return 0.0;
        }
        double copies[kTileFaces * 4];
        int n_copies = 0;
        for (int f = 0; f < kTileFaces; ++f) {
            const u8 cf = supply[static_cast<std::size_t>(f)];
            for (u8 c = 0U; c < cf; ++c) {
                copies[n_copies++] = neg_lp[f];
            }
        }
        std::sort(copies, copies + n_copies, std::greater<double>());
        double sum = 0.0;
        for (int i = 0; i < k_del; ++i) {
            sum += copies[i];
        }
        return sum;
    }
    if (usable_tiles < seat.rc_o || !std::isfinite(th_max)) {
        return detail::kNegInf;
    }

    const double theta_shift = 0.5 * (th_min + th_max);
    const double nlp_shift = (k_del > 0) ? (0.5 * (nlp_min + nlp_max)) : 0.0;
    const double half_th = 0.5 * (th_max - th_min);
    const double half_nlp = (k_del > 0) ? (0.5 * (nlp_max - nlp_min)) : 0.0;
    const double worst_log_mag =
        static_cast<double>(seat.rc_o) * half_th + static_cast<double>(k_del) * half_nlp + 45.0;

    const bool use_base_dfa = seat.tenpai_required && (seat.genbutsu_mask == 0ULL) &&
        (seat.rc_o != 13 || (seat.allow_chiitoi && seat.allow_kokushi));

    int blk_sup[4] = {};
    int blk_lmax[4] = {};
    for (int m = 0; m < 3; ++m) {
        int s = 0;
        for (int r = 0; r < kSuitRanks; ++r) {
            s += static_cast<int>(supply[static_cast<std::size_t>(m * 9 + r)]);
        }
        blk_sup[m] = s;
        blk_lmax[m] = (k_del < s) ? k_del : s;
    }
    {
        int s = 0;
        for (int h = 0; h < kHonorFaces; ++h) {
            s += static_cast<int>(supply[static_cast<std::size_t>(27 + h)]);
        }
        blk_sup[3] = s;
        blk_lmax[3] = (k_del < s) ? k_del : s;
    }

    if (worst_log_mag < 520.0) {
        double w_dk[kTileFaces][5][5] = {};
        double inv_p_pow[kTileFaces][5] = {};
        double neg_lp_shifted[kTileFaces] = {};
        bool fast_weights_ok = true;

        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const int cf = static_cast<int>(supply[fi]);
            const double nlp_s = (cf > 0) ? (neg_lp[f] - nlp_shift) : 0.0;
            neg_lp_shifted[f] = nlp_s;
            inv_p_pow[f][0] = 1.0;
            if (cf > 0) {
                const double ip1 = std::exp(nlp_s);
                if (!std::isfinite(ip1) || ip1 <= 0.0) {
                    fast_weights_ok = false;
                    break;
                }
                double ip = ip1;
                for (int d = 1; d <= cf; ++d) {
                    inv_p_pow[f][d] = ip;
                    if (!std::isfinite(ip) || ip <= 0.0) {
                        fast_weights_ok = false;
                        break;
                    }
                    if (d < cf) {
                        ip *= ip1;
                    }
                }
                if (!fast_weights_ok) {
                    break;
                }
            }

            double b_pow[5] = {1.0, 0.0, 0.0, 0.0, 0.0};
            if (theta_ok[f]) {
                const double b1 = std::exp(seat.theta[fi] - theta_shift);
                if (!std::isfinite(b1) || b1 <= 0.0) {
                    fast_weights_ok = false;
                    break;
                }
                double bp = b1;
                for (int k = 1; k <= cf; ++k) {
                    b_pow[k] = bp;
                    if (!std::isfinite(bp) || bp <= 0.0) {
                        fast_weights_ok = false;
                        break;
                    }
                    if (k < cf) {
                        bp *= b1;
                    }
                }
                if (!fast_weights_ok) {
                    break;
                }
            }
            for (int d = 0; d <= cf; ++d) {
                const int rem = cf - d;
                w_dk[f][d][0] = 1.0;
                if (theta_ok[f]) {
                    for (int k = 1; k <= rem; ++k) {
                        w_dk[f][d][k] = hydra3::v8_dfa::detail::kBinom[rem][k] * b_pow[k];
                    }
                }
            }
        }

        if (fast_weights_ok) {
            double u_hat = 0.0;
            if (!seat.tenpai_required) {
                u_hat = detail::compute_bag_max_sum_deletion_bound_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    k_del
                );
            } else if (use_base_dfa) {
                const auto& dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
                std::vector<double> blk_term[4];
                for (int m = 0; m < 3; ++m) {
                    detail::compute_base_block_max_sum_linear(
                        dfa.suit(),
                        supply.data() + m * 9,
                        theta_ok + m * 9,
                        w_dk + m * 9,
                        inv_p_pow + m * 9,
                        seat.rc_o,
                        blk_lmax[m],
                        blk_term[m]
                    );
                }
                detail::compute_base_block_max_sum_linear(
                    dfa.honor(),
                    supply.data() + 27,
                    theta_ok + 27,
                    w_dk + 27,
                    inv_p_pow + 27,
                    seat.rc_o,
                    blk_lmax[3],
                    blk_term[3]
                );
                const double u_sc = detail::combine_4block_max_sum_base_linear(
                    dfa,
                    blk_term,
                    blk_lmax,
                    blk_sup,
                    seat.rc_o,
                    k_del
                );
                const double u_kk = detail::compute_kokushi_max_sum_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    neg_lp_shifted,
                    k_del
                );
                u_hat = u_sc + u_kk;
            } else {
                const auto& mdfa = MarkedGenbutsuAutomaton::global();
                std::vector<double> blk_term[4];
                for (int m = 0; m < 3; ++m) {
                    const u16 gm = static_cast<u16>(
                        (seat.genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU
                    );
                    detail::compute_marked_block_max_sum_linear(
                        mdfa.suit(),
                        supply.data() + m * 9,
                        theta_ok + m * 9,
                        w_dk + m * 9,
                        inv_p_pow + m * 9,
                        gm,
                        seat.rc_o,
                        blk_lmax[m],
                        blk_term[m]
                    );
                }
                const u16 hgm = static_cast<u16>((seat.genbutsu_mask >> 27U) & 0x7FU);
                detail::compute_marked_block_max_sum_linear(
                    mdfa.honor(),
                    supply.data() + 27,
                    theta_ok + 27,
                    w_dk + 27,
                    inv_p_pow + 27,
                    hgm,
                    seat.rc_o,
                    blk_lmax[3],
                    blk_term[3]
                );
                const double u_sc = detail::combine_4block_max_sum_marked_linear(
                    mdfa,
                    blk_term,
                    blk_lmax,
                    blk_sup,
                    seat.rc_o,
                    seat.allow_chiitoi,
                    k_del
                );
                const double u_kk = detail::compute_kokushi_max_sum_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    neg_lp_shifted,
                    k_del
                );
                u_hat = u_sc + u_kk;
            }

            if (std::isfinite(u_hat) && u_hat >= 1.0e-200 && u_hat <= 1.0e+200) {
                return std::log(u_hat) + static_cast<double>(seat.rc_o) * theta_shift +
                    static_cast<double>(k_del) * nlp_shift;
            }
            if (u_hat == 0.0 && worst_log_mag < 250.0) {
                return detail::kNegInf;
            }
        }
    }

    // Overflow/underflow-proof exact log-space fallback.
    double log_w_dk[kTileFaces][5][5];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int cf = static_cast<int>(supply[fi]);
        for (int d = 0; d <= 4; ++d) {
            log_w_dk[f][d][0] = 0.0;
            for (int k = 1; k <= 4; ++k) {
                if (d <= cf && theta_ok[f] && k <= (cf - d)) {
                    log_w_dk[f][d][k] = static_cast<double>(k) * seat.theta[fi] +
                        hydra3::v8_dfa::detail::kLogBinom[cf - d][k];
                } else {
                    log_w_dk[f][d][k] = detail::kNegInf;
                }
            }
        }
    }

    if (!seat.tenpai_required) {
        return detail::compute_bag_max_sum_deletion_bound_log(
            seat,
            supply,
            theta_ok,
            log_w_dk,
            neg_lp,
            k_del
        );
    }
    if (use_base_dfa) {
        const auto& dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        std::vector<double> blk_term[4];
        for (int m = 0; m < 3; ++m) {
            detail::compute_base_block_max_sum_log(
                dfa.suit(),
                supply.data() + m * 9,
                theta_ok + m * 9,
                log_w_dk + m * 9,
                neg_lp + m * 9,
                seat.rc_o,
                blk_lmax[m],
                blk_term[m]
            );
        }
        detail::compute_base_block_max_sum_log(
            dfa.honor(),
            supply.data() + 27,
            theta_ok + 27,
            log_w_dk + 27,
            neg_lp + 27,
            seat.rc_o,
            blk_lmax[3],
            blk_term[3]
        );
        const double lu_sc = detail::combine_4block_max_sum_base_log(
            dfa,
            blk_term,
            blk_lmax,
            blk_sup,
            seat.rc_o,
            k_del
        );
        const double lu_kk =
            detail::compute_kokushi_max_sum_log(seat, supply, theta_ok, log_w_dk, neg_lp, k_del);
        return detail::logaddexp(lu_sc, lu_kk);
    }

    const auto& mdfa = MarkedGenbutsuAutomaton::global();
    std::vector<double> blk_term[4];
    for (int m = 0; m < 3; ++m) {
        const u16 gm =
            static_cast<u16>((seat.genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);
        detail::compute_marked_block_max_sum_log(
            mdfa.suit(),
            supply.data() + m * 9,
            theta_ok + m * 9,
            log_w_dk + m * 9,
            neg_lp + m * 9,
            gm,
            seat.rc_o,
            blk_lmax[m],
            blk_term[m]
        );
    }
    const u16 hgm = static_cast<u16>((seat.genbutsu_mask >> 27U) & 0x7FU);
    detail::compute_marked_block_max_sum_log(
        mdfa.honor(),
        supply.data() + 27,
        theta_ok + 27,
        log_w_dk + 27,
        neg_lp + 27,
        hgm,
        seat.rc_o,
        blk_lmax[3],
        blk_term[3]
    );
    const double lu_sc = detail::combine_4block_max_sum_marked_log(
        mdfa,
        blk_term,
        blk_lmax,
        blk_sup,
        seat.rc_o,
        seat.allow_chiitoi,
        k_del
    );
    const double lu_kk =
        detail::compute_kokushi_max_sum_log(seat, supply, theta_ok, log_w_dk, neg_lp, k_del);
    return detail::logaddexp(lu_sc, lu_kk);
}

// Root-level Scarcity-Price Tilted Sequential Plan (Report #5 sections 10-12, Thms 92 & 94).
// Prepared ONCE per search root in reverse seat order (s2 -> s1 -> s0); caches the prepared
// first-seat tilted workspace (seat0_ws) and optional certified max-sum rejection envelopes.
struct ScarcityPlan {
    std::array<u8, kOpponents> order = {0U, 1U, 2U};
    std::array<u8, kTileFaces> supply{};
    double delta = 0.05;

    std::array<double, kTileFaces> mu_1{};
    std::array<double, kTileFaces> mu_2{};
    std::array<double, kTileFaces> p1{};
    std::array<double, kTileFaces> p2{};
    std::array<double, kTileFaces> log_p1{};
    std::array<double, kTileFaces> log_p2{};

    SeatSpec seat0_tilted{};
    SeatSpec seat1_tilted{};
    SeatSpec seat2_orig{};
    SeatModelWorkspace seat0_ws{};

    double log_A0_c = detail::kNegInf;
    double log_A1_c = detail::kNegInf;
    double log_Z2_c = detail::kNegInf;

    double log_U1 = detail::kNegInf;
    double log_U2 = detail::kNegInf;
    bool envelope_valid = false;

    u64 plan_tag = 0ULL;
    bool valid = false;
};
}  // namespace hydra3::v8_joint_dfa
