#pragma once

namespace hydra3::v8_joint_dfa {

// Exact Scarcity-Tilted Rejection Sampler with Certified Max-Sum Deletion-Budget Envelope
// (Report #5 section 12.3, Theorems 94 & 95):
// Applies early rejection a_1 = exp(log_A1_r1 - log_phi1(h0) - log_U1) BEFORE sampling seat 1
// or preparing seat 2, then a_2 = exp(log_Z2_r2 - log_phi2(h0+h1) - log_U2) BEFORE sampling seat 2.
inline bool sample_3seat_scarcity_exact_rejection(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    RejectionSampleResult& out,
    u64 max_attempts = 1000000ULL
) {
    out = RejectionSampleResult{};
    if (!plan.valid || plan.supply != spec.supply || max_attempts == 0ULL) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    double log_u1 = plan.log_U1;
    double log_u2 = plan.log_U2;
    if (!plan.envelope_valid) {
        const int k_del1 = spec.seats[u0].rc_o;
        const int k_del2 = k_del1 + spec.seats[u1].rc_o;
        log_u1 =
            compute_max_sum_deletion_bound(plan.seat1_tilted, plan.supply, plan.log_p1, k_del1);
        log_u2 = compute_max_sum_deletion_bound(plan.seat2_orig, plan.supply, plan.log_p2, k_del2);
    }
    if (!std::isfinite(log_u1) || !std::isfinite(log_u2)) {
        return false;
    }
    out.log_U1 = log_u1;
    out.log_U2 = log_u2;

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    for (u64 att = 0ULL; att < max_attempts; ++att) {
        ++out.attempts;
        JointWorldSample cand{};
        cand.seat_order = plan.order;

        double lq0 = 0.0;
        if (!plan.seat0_ws.sample(rng, cand.hands[u0].data(), &lq0)) {
            ++out.dead_ends;
            continue;
        }
        double log_phi1_h0 = 0.0;
        double log_phi2_h0 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h0 = cand.hands[u0][fi];
            r1[fi] = static_cast<u8>(plan.supply[fi] - h0);
            if (h0 > 0U) {
                log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
                log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
            }
        }

        if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_a1_r1 = ws.seat(1).log_z_total();
        const double log_r1 = log_a1_r1 - log_phi1_h0;
        const double log_acc1 = log_r1 - log_u1;
        assert(log_acc1 <= 1.0e-9);

        const double draw1 = hydra3::v8_dfa::detail::uniform_unit(rng);
        if (draw1 > 0.0 && std::log(draw1) > log_acc1) {
            continue;
        }

        double lq1 = 0.0;
        if (!ws.seat(1).sample(rng, cand.hands[u1].data(), &lq1)) {
            ++out.dead_ends;
            continue;
        }
        double log_phi2_h01 = log_phi2_h0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h1 = cand.hands[u1][fi];
            r2[fi] = static_cast<u8>(r1[fi] - h1);
            if (h1 > 0U) {
                log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
            }
        }

        if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_z2_r2 = ws.seat(2).log_z_total();
        const double log_r2 = log_z2_r2 - log_phi2_h01;
        const double log_acc2 = log_r2 - log_u2;
        assert(log_acc2 <= 1.0e-9);

        const double draw2 = hydra3::v8_dfa::detail::uniform_unit(rng);
        if (draw2 > 0.0 && std::log(draw2) > log_acc2) {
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

        cand.log_Z0_c = plan.log_A0_c;
        cand.log_Z1_r1 = log_a1_r1;
        cand.log_Z2_r2 = log_z2_r2;
        cand.log_R = log_r1 + log_r2;
        cand.log_q_seq = lq0 + lq1 + lq2;
        cand.log_weight = plan.log_A0_c + cand.log_R;
        cand.valid = true;
        cand.seq_stats_valid = false;
        cand.tilted_plan_tag = plan.plan_tag;
        cand.tilted_dirty_mask = 0U;

        out.sample = cand;
        out.accepted = true;
        return true;
    }
    return false;
}

// One-Shot Predicate-Filtered Gibbs Seat Step (Report #5 section 14.3, Theorem 96(a)):
// Draws ONE candidate from the fast 22.09 KiB base DFA (genbutsu_mask = 0) and checks
// fast_exact_non_furiten_tenpai in ~40 ns; replaces seat_idx iff valid, else retains current
// seat_idx (exact detailed balance and stationary invariance with ZERO rejection loop and
// ZERO 264 KiB marked-DFA preparation).
inline bool oneshot_filtered_gibbs_seat_step(
    const JointTableSpec& spec,
    int seat_idx,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool* out_accepted = nullptr
) {
    if (out_accepted != nullptr) {
        *out_accepted = false;
    }
    if (!state.valid || seat_idx < 0 || seat_idx >= kOpponents) {
        return false;
    }
    const auto si = static_cast<std::size_t>(seat_idx);
    const SeatSpec& sspec = spec.seats[si];

    std::array<u8, kTileFaces> reservoir{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int r = static_cast<int>(state.hands[si][fi]) + static_cast<int>(state.wall[fi]);
        if (r > 4) {
            return false;
        }
        reservoir[fi] = static_cast<u8>(r);
    }

    if (sspec.use_tenpai_mixture || !sspec.tenpai_required) {
        if (!ws.seat(seat_idx).prepare(sspec, reservoir.data(), true)) {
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
        if (out_accepted != nullptr) {
            *out_accepted = true;
        }
        return true;
    }

    SeatSpec base_spec = sspec;
    base_spec.genbutsu_mask = 0ULL;
    base_spec.allow_chiitoi = true;
    base_spec.allow_kokushi = true;
    if (!ws.seat(seat_idx).prepare(base_spec, reservoir.data(), true)) {
        return false;
    }

    std::array<u8, kTileFaces> h_cand{};
    if (!ws.seat(seat_idx).sample(rng, h_cand.data(), nullptr)) {
        return false;
    }

    const bool needs_filter = (sspec.genbutsu_mask != 0ULL) ||
        (sspec.rc_o == 13 && (!sspec.allow_chiitoi || !sspec.allow_kokushi));
    const bool ok = !needs_filter ||
        fast_exact_non_furiten_tenpai(
            h_cand.data(),
            sspec.rc_o,
            sspec.genbutsu_mask,
            sspec.allow_chiitoi,
            sspec.allow_kokushi
        );
    if (ok) {
        state.hands[si] = h_cand;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state.wall[fi] = static_cast<u8>(reservoir[fi] - h_cand[fi]);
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
        if (out_accepted != nullptr) {
            *out_accepted = true;
        }
    }
    return true;
}

inline bool oneshot_filtered_gibbs_sweep(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool randomize_order = false,
    int* out_accepted_count = nullptr
) {
    if (out_accepted_count != nullptr) {
        *out_accepted_count = 0;
    }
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
    int acc_cnt = 0;
    for (int k = 0; k < kOpponents; ++k) {
        bool acc = false;
        if (!oneshot_filtered_gibbs_seat_step(
                spec,
                perm[static_cast<std::size_t>(k)],
                ws,
                rng,
                state,
                &acc
            )) {
            any_ok = false;
        } else if (acc) {
            ++acc_cnt;
        }
    }
    if (out_accepted_count != nullptr) {
        *out_accepted_count = acc_cnt;
    }
    return any_ok;
}
}  // namespace hydra3::v8_joint_dfa
