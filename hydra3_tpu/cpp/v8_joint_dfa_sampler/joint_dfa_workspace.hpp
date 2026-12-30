#pragma once

namespace hydra3::v8_joint_dfa {

class JointDfaWorkspace {
public:
    SeatModelWorkspace& seat(int idx) noexcept {
        assert(idx >= 0 && idx < kOpponents);
        return seats_[static_cast<std::size_t>(idx)];
    }

    const SeatModelWorkspace& seat(int idx) const noexcept {
        assert(idx >= 0 && idx < kOpponents);
        return seats_[static_cast<std::size_t>(idx)];
    }

private:
    std::array<SeatModelWorkspace, kOpponents> seats_{};
};

// Exact unnormalized joint log-target:
//   log gamma(H) = sum_f log(c_f! / (w_f! * h0_f! * h1_f! * h2_f!)) + sum_i log a_i(h_i)
// Returns -inf if conservation or any seat predicate/potential fails.
inline double eval_joint_log_target(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands
) noexcept {
    if (!detail::is_valid_supply(spec.supply)) {
        return detail::kNegInf;
    }
    double log_pot = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        const double lp = seat_log_potential(
            spec.seats[static_cast<std::size_t>(i)],
            hands[static_cast<std::size_t>(i)].data()
        );
        if (!std::isfinite(lp)) {
            return detail::kNegInf;
        }
        log_pot += lp;
    }
    double log_mult = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = hands[0][fi];
        const u8 h1 = hands[1][fi];
        const u8 h2 = hands[2][fi];
        const int used = static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2);
        if (used > static_cast<int>(c)) {
            return detail::kNegInf;
        }
        const u8 w = static_cast<u8>(static_cast<int>(c) - used);
        log_mult += detail::kLogFact[c] - detail::kLogFact[w] - detail::kLogFact[h0] -
            detail::kLogFact[h1] - detail::kLogFact[h2];
    }
    return log_mult + log_pot;
}

// Evaluates exact sequential proposal probability log_q_seq and exact partition-ratio weights
// (log_Z0_c, log_Z1_r1, log_Z2_r2, log_R, log_weight) for a given conserved 3-seat world H
// under the specified seat order (Theorems 71 & 73).
inline bool eval_3seat_sequential_stats(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    JointWorldSample& out,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = JointWorldSample{};
    out.seat_order = order;
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order)) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);

    std::array<u8, kTileFaces> r0 = spec.supply;
    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    std::array<u8, kTileFaces> w{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h0 = hands[static_cast<std::size_t>(s0)][fi];
        const u8 h1 = hands[static_cast<std::size_t>(s1)][fi];
        const u8 h2 = hands[static_cast<std::size_t>(s2)][fi];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(r0[fi])) {
            return false;
        }
        r1[fi] = static_cast<u8>(r0[fi] - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        w[fi] = static_cast<u8>(r2[fi] - h2);
    }

    if (!ws.seat(0).prepare(spec.seats[static_cast<std::size_t>(s0)], r0.data(), true)) {
        return false;
    }
    const double lq0 = ws.seat(0).eval_log_q(hands[static_cast<std::size_t>(s0)].data());
    if (!std::isfinite(lq0)) {
        return false;
    }
    const double lz0 = ws.seat(0).log_z_total();

    if (!ws.seat(1).prepare(spec.seats[static_cast<std::size_t>(s1)], r1.data(), true)) {
        return false;
    }
    const double lq1 = ws.seat(1).eval_log_q(hands[static_cast<std::size_t>(s1)].data());
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double lz1 = ws.seat(1).log_z_total();

    if (!ws.seat(2).prepare(spec.seats[static_cast<std::size_t>(s2)], r2.data(), true)) {
        return false;
    }
    const double lq2 = ws.seat(2).eval_log_q(hands[static_cast<std::size_t>(s2)].data());
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double lz2 = ws.seat(2).log_z_total();

    out.hands = hands;
    out.wall = w;
    out.log_Z0_c = lz0;
    out.log_Z1_r1 = lz1;
    out.log_Z2_r2 = lz2;
    out.log_R = lz1 + lz2;
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = lz0 + out.log_R;
    out.valid = true;
    out.seq_stats_valid = true;
    return true;
}

// Exact Sequential 3-Seat DFA Sampler (Theorems 71 & 73):
// Samples h_s0 ~ q_s0(. | c), h_s1 ~ q_s1(. | c - h_s0), h_s2 ~ q_s2(. | c - h_s0 - h_s1)
// with include_copy_multiplicity = true, returning exact scalar partition-ratio
// log_R = log_Z1_r1 + log_Z2_r2 and exact importance log-weight log_Z0_c + log_R.
inline bool sample_3seat_sequential(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& out,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = JointWorldSample{};
    out.seat_order = order;
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order)) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);

    if (!ws.seat(0).prepare(spec.seats[static_cast<std::size_t>(s0)], spec.supply.data(), true)) {
        return false;
    }
    double lq0 = 0.0;
    if (!ws.seat(0).sample(rng, out.hands[static_cast<std::size_t>(s0)].data(), &lq0)) {
        return false;
    }
    const double lz0 = ws.seat(0).log_z_total();

    std::array<u8, kTileFaces> r1{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        r1[fi] = static_cast<u8>(spec.supply[fi] - out.hands[static_cast<std::size_t>(s0)][fi]);
    }
    if (!ws.seat(1).prepare(spec.seats[static_cast<std::size_t>(s1)], r1.data(), true)) {
        return false;
    }
    double lq1 = 0.0;
    if (!ws.seat(1).sample(rng, out.hands[static_cast<std::size_t>(s1)].data(), &lq1)) {
        return false;
    }
    const double lz1 = ws.seat(1).log_z_total();

    std::array<u8, kTileFaces> r2{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        r2[fi] = static_cast<u8>(r1[fi] - out.hands[static_cast<std::size_t>(s1)][fi]);
    }
    if (!ws.seat(2).prepare(spec.seats[static_cast<std::size_t>(s2)], r2.data(), true)) {
        return false;
    }
    double lq2 = 0.0;
    if (!ws.seat(2).sample(rng, out.hands[static_cast<std::size_t>(s2)].data(), &lq2)) {
        return false;
    }
    const double lz2 = ws.seat(2).log_z_total();

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.wall[fi] = static_cast<u8>(r2[fi] - out.hands[static_cast<std::size_t>(s2)][fi]);
    }
    out.log_Z0_c = lz0;
    out.log_Z1_r1 = lz1;
    out.log_Z2_r2 = lz2;
    out.log_R = lz1 + lz2;
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = lz0 + out.log_R;
    out.valid = true;
    out.seq_stats_valid = true;
    return true;
}

// Exact valid upper bound log e_{rc_o}(top remaining_copies physical tiles of supply) >= log Z_i(r)
// for every reservoir r <= supply with sum(r) == remaining_copies (Report #4 section 3).
// Guaranteed mathematically >= log Z_i(r) for both tenpai and unconstrained seats.
inline double compute_esym_top_copies_log_bound(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    int remaining_copies
) noexcept {
    if (seat.use_tenpai_mixture) {
        if (!detail::is_valid_bias(seat.mix_b1)) {
            return detail::kNegInf;
        }
        SeatSpec bag_only = seat;
        bag_only.use_tenpai_mixture = false;
        bag_only.tenpai_required = false;
        if (seat.mix_shared_theta) {
            const double b_bag =
                compute_esym_top_copies_log_bound(bag_only, supply, remaining_copies);
            if (!std::isfinite(b_bag)) {
                return detail::kNegInf;
            }
            return (seat.mix_b1 > 0.0) ? (b_bag + seat.mix_b1) : b_bag;
        }
        if (!detail::is_valid_bias(seat.mix_b0)) {
            return detail::kNegInf;
        }
        double lu0 = detail::kNegInf;
        if (std::isfinite(seat.mix_b0)) {
            const double b0 = compute_esym_top_copies_log_bound(bag_only, supply, remaining_copies);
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
            const double b1 =
                compute_esym_top_copies_log_bound(tenpai_only, supply, remaining_copies);
            if (std::isfinite(b1)) {
                lu1 = seat.mix_b1 + b1;
            }
        }
        return detail::logaddexp(lu0, lu1);
    }
    if (seat.rc_o == 0) {
        return 0.0;
    }
    if (seat.rc_o < 0 || seat.rc_o > kMaxConcealed || remaining_copies < seat.rc_o) {
        return detail::kNegInf;
    }
    if (!detail::is_valid_supply(supply) || !detail::is_valid_theta_array(seat.theta)) {
        return detail::kNegInf;
    }
    double copies[kTileFaces * 4];
    int n_copies = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = supply[fi];
        const double th = seat.theta[fi];
        if (c > 0U && std::isfinite(th)) {
            for (u8 k = 0U; k < c; ++k) {
                copies[n_copies++] = th;
            }
        }
    }
    const int pool = (n_copies < remaining_copies) ? n_copies : remaining_copies;
    if (pool < seat.rc_o) {
        return detail::kNegInf;
    }
    std::sort(copies, copies + n_copies, std::greater<double>());

    double log_dp[kMaxConcealed + 1];
    log_dp[0] = 0.0;
    for (int m = 1; m <= seat.rc_o; ++m) {
        log_dp[m] = detail::kNegInf;
    }
    for (int j = 0; j < pool; ++j) {
        const double th = copies[j];
        const int mmax = ((j + 1) < seat.rc_o) ? (j + 1) : seat.rc_o;
        for (int m = mmax; m >= 1; --m) {
            if (log_dp[m - 1] > detail::kNegInf) {
                log_dp[m] = detail::logaddexp(log_dp[m], log_dp[m - 1] + th);
            }
        }
    }
    return log_dp[seat.rc_o];
}
}  // namespace hydra3::v8_joint_dfa
