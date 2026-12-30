#pragma once

namespace hydra3::v8_joint_dfa {

// Exact Global Rejection Sampler (Theorem 73(b)-(c)):
// Draws exact independent samples from P_joint(H) using upper bounds log_U1 >= log Z1(r1)
// and log_U2 >= log Z2(r2). Pre-prepares seat 0 on full supply once and applies exact
// early rejection after seat 1 when log(u) > log_Z1_r1 - log_U1.
inline bool sample_3seat_exact_rejection(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    RejectionSampleResult& out,
    u64 max_attempts = 1000000ULL,
    bool use_tight_bound = true,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = RejectionSampleResult{};
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order) ||
        max_attempts == 0ULL) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);
    const auto u0 = static_cast<std::size_t>(s0);
    const auto u1 = static_cast<std::size_t>(s1);
    const auto u2 = static_cast<std::size_t>(s2);

    int total_supply = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        total_supply += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const int rem1 = total_supply - spec.seats[u0].rc_o;
    const int rem2 = rem1 - spec.seats[u1].rc_o;
    if (rem2 < spec.seats[u2].rc_o) {
        return false;
    }

    if (!ws.seat(1).prepare(spec.seats[u1], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    if (!ws.seat(2).prepare(spec.seats[u2], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z2_c = ws.seat(2).log_z_total();

    double log_U1 = log_Z1_c;
    double log_U2 = log_Z2_c;
    if (use_tight_bound) {
        const double b1 = compute_esym_top_copies_log_bound(spec.seats[u1], spec.supply, rem1);
        const double b2 = compute_esym_top_copies_log_bound(spec.seats[u2], spec.supply, rem2);
        if (b1 < log_U1) {
            log_U1 = b1;
        }
        if (b2 < log_U2) {
            log_U2 = b2;
        }
    }
    if (!std::isfinite(log_U1) || !std::isfinite(log_U2)) {
        return false;
    }
    out.log_U1 = log_U1;
    out.log_U2 = log_U2;

    if (!ws.seat(0).prepare(spec.seats[u0], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z0_c = ws.seat(0).log_z_total();

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    for (u64 att = 0ULL; att < max_attempts; ++att) {
        ++out.attempts;
        JointWorldSample cand{};
        cand.seat_order = order;

        double lq0 = 0.0;
        if (!ws.seat(0).sample(rng, cand.hands[u0].data(), &lq0)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - cand.hands[u0][fi]);
        }
        if (!ws.seat(1).prepare(spec.seats[u1], r1.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_Z1_r1 = ws.seat(1).log_z_total();
        const double log_a1 = log_Z1_r1 - log_U1;
        assert(log_a1 <= 1.0e-9);

        const double u_acc = hydra3::v8_dfa::detail::uniform_unit(rng);
        const double log_u = (u_acc > 0.0) ? std::log(u_acc) : detail::kNegInf;
        if (log_u > log_a1 + 1.0e-11) {
            continue;
        }

        double lq1 = 0.0;
        if (!ws.seat(1).sample(rng, cand.hands[u1].data(), &lq1)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r2[fi] = static_cast<u8>(r1[fi] - cand.hands[u1][fi]);
        }
        if (!ws.seat(2).prepare(spec.seats[u2], r2.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_Z2_r2 = ws.seat(2).log_z_total();
        const double log_a2 = log_Z2_r2 - log_U2;
        assert(log_a2 <= 1.0e-9);
        const double log_acc = log_a1 + log_a2;
        if (log_u > log_acc) {
            continue;
        }

        double lq2 = 0.0;
        if (!ws.seat(2).sample(rng, cand.hands[u2].data(), &lq2)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            cand.wall[fi] = static_cast<u8>(r2[fi] - cand.hands[u2][fi]);
        }
        cand.log_Z0_c = log_Z0_c;
        cand.log_Z1_r1 = log_Z1_r1;
        cand.log_Z2_r2 = log_Z2_r2;
        cand.log_R = log_Z1_r1 + log_Z2_r2;
        cand.log_q_seq = lq0 + lq1 + lq2;
        cand.log_weight = log_Z0_c + cand.log_R;
        cand.valid = true;
        cand.seq_stats_valid = true;

        out.sample = cand;
        out.accepted = true;
        return true;
    }
    return false;
}

// Exact Independent Metropolis-Hastings step (Theorem 73(d)):
// Proposes fresh sequential H' under `order` and accepts with probability
// min(1, exp(log_R(H') - log_R(H))). Zero envelope bound required.
// Automatically refreshes current.log_R if current came from Gibbs or another seat order.
inline bool indep_mh_3seat_step(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& current,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    if (!current.valid || !detail::is_valid_order(order)) {
        return false;
    }
    if (!current.seq_stats_valid || current.seat_order != order) {
        JointWorldSample refreshed{};
        if (!eval_3seat_sequential_stats(spec, current.hands, ws, refreshed, order)) {
            return false;
        }
        current = refreshed;
    }

    JointWorldSample prop{};
    if (!sample_3seat_sequential(spec, ws, rng, prop, order)) {
        return false;
    }

    const double log_alpha = prop.log_R - current.log_R;
    if (log_alpha >= 0.0) {
        current = prop;
        return true;
    }
    const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
    if (u == 0.0 || std::log(u) < log_alpha) {
        current = prop;
        return true;
    }
    return false;
}

// Exact Blocked Hand-vs-Wall Gibbs update for one opponent seat (Theorem 72):
// Merges seat `seat_idx` with wall r_f = h_{i,f} + w_f, redraws exact conditional
// h_i' ~ P(h_i | H_{-i}, I) with include_copy_multiplicity = true, and sets w_f = r_f - h'_{i,f}.
inline bool gibbs_update_seat_hand_vs_wall(
    const JointTableSpec& spec,
    int seat_idx,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state
) {
    if (!state.valid || seat_idx < 0 || seat_idx >= kOpponents) {
        return false;
    }
    const auto si = static_cast<std::size_t>(seat_idx);
    std::array<u8, kTileFaces> reservoir{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int r = static_cast<int>(state.hands[si][fi]) + static_cast<int>(state.wall[fi]);
        if (r > 4) {
            return false;
        }
        reservoir[fi] = static_cast<u8>(r);
    }

    if (!ws.seat(seat_idx).prepare(spec.seats[si], reservoir.data(), true)) {
        return false;
    }
    std::array<u8, kTileFaces> h_new{};
    if (!ws.seat(seat_idx).sample(rng, h_new.data(), nullptr)) {
        return false;
    }
    state.hands[si] = h_new;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state.wall[fi] = static_cast<u8>(reservoir[fi] - h_new[fi]);
    }
    state.seq_stats_valid = false;
    state.log_q_seq = detail::kNegInf;
    if (state.tilted_plan_tag != 0ULL) {
        if (state.seat_order[0] == static_cast<u8>(seat_idx)) {
            state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 3U);
        } else if (state.seat_order[1] == static_cast<u8>(seat_idx)) {
            state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 2U);
        }
    }
    return true;
}

// Exact 3-Seat Blocked Hand-vs-Wall Gibbs sweep (Theorem 72):
// Updates all 3 opponent seats against the residual wall in fixed or uniformly random order.
inline bool gibbs_sweep_hand_vs_wall(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool randomize_order = false
) {
    if (!state.valid) {
        return false;
    }
    std::array<int, kOpponents> perm = {0, 1, 2};
    if (randomize_order) {
        static constexpr int kPerms[6][3] = {
            {0, 1, 2},
            {0, 2, 1},
            {1, 0, 2},
            {1, 2, 0},
            {2, 0, 1},
            {2, 1, 0},
        };
        const u64 idx = hydra3::v8_dfa::detail::splitmix64_next(rng) % 6ULL;
        perm[0] = kPerms[idx][0];
        perm[1] = kPerms[idx][1];
        perm[2] = kPerms[idx][2];
    }
    bool any_ok = true;
    for (int k = 0; k < kOpponents; ++k) {
        if (!gibbs_update_seat_hand_vs_wall(
                spec,
                perm[static_cast<std::size_t>(k)],
                ws,
                rng,
                state
            )) {
            any_ok = false;
        }
    }
    return any_ok;
}

// Exact Maximum Pseudolikelihood (L_PL) loss & analytical gradient (Report #4 section 5):
// Given a conserved ground-truth table (h_0, h_1, h_2, w = c - sum_i h_i), merges each seat i
// with w and computes exact nll_pl = -sum_i log P_theta(h_i | H_{-i}, I) and exact gradient
// grad_theta[i][f] = E_{q_i}[H_{i,f} | H_{-i}] - h_{i,f}.
inline bool eval_3seat_pseudolikelihood_grad(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    PseudolikelihoodResult& out
) {
    out = PseudolikelihoodResult{};
    if (!detail::is_valid_supply(spec.supply)) {
        return false;
    }

    std::array<u8, kTileFaces> wall{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int used = static_cast<int>(hands[0][fi]) + static_cast<int>(hands[1][fi]) +
            static_cast<int>(hands[2][fi]);
        if (used > static_cast<int>(spec.supply[fi])) {
            return false;
        }
        wall[fi] = static_cast<u8>(static_cast<int>(spec.supply[fi]) - used);
    }

    double total_nll = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        std::array<u8, kTileFaces> reservoir{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            reservoir[fi] = static_cast<u8>(hands[si][fi] + wall[fi]);
        }
        if (!ws.seat(i).prepare(spec.seats[si], reservoir.data(), true)) {
            return false;
        }
        const double log_p = ws.seat(i).eval_log_q(hands[si].data());
        if (!std::isfinite(log_p)) {
            return false;
        }
        if (!ws.seat(i).compute_face_marginals(out.expected_counts[si].data())) {
            return false;
        }
        out.seat_nll[si] = -log_p;
        total_nll += -log_p;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            out.grad_theta[si][fi] =
                out.expected_counts[si][fi] - static_cast<double>(hands[si][fi]);
        }
    }
    out.nll_pl = total_nll;
    out.valid = true;
    return true;
}
}  // namespace hydra3::v8_joint_dfa
