#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

inline u64 hash_scarcity_plan(const ScarcityPlan& plan) noexcept {
    auto mix_seat_meta = [](u64 h, const SeatSpec& s) noexcept -> u64 {
        const u64 flags = (s.tenpai_required ? 1ULL : 0ULL) | (s.allow_chiitoi ? 2ULL : 0ULL) |
            (s.allow_kokushi ? 4ULL : 0ULL) | (s.use_tenpai_mixture ? 8ULL : 0ULL) |
            (s.mix_shared_theta ? 16ULL : 0ULL);
        h = mix_u64(h, static_cast<u64>(s.rc_o));
        h = mix_u64(h, flags);
        h = mix_u64(h, s.genbutsu_mask);
        if (s.use_tenpai_mixture) {
            h = mix_double(h, s.mix_b0);
            h = mix_double(h, s.mix_b1);
        }
        return h;
    };
    u64 h = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < kOpponents; ++i) {
        h = mix_u64(h, static_cast<u64>(plan.order[static_cast<std::size_t>(i)]));
    }
    h = mix_double(h, plan.delta);
    h = mix_double(h, plan.log_A0_c);
    h = mix_double(h, plan.log_A1_c);
    h = mix_double(h, plan.log_Z2_c);
    h = mix_seat_meta(h, plan.seat0_tilted);
    h = mix_seat_meta(h, plan.seat1_tilted);
    h = mix_seat_meta(h, plan.seat2_orig);
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        h = mix_u64(h, static_cast<u64>(plan.supply[fi]));
        h = mix_double(h, plan.log_p1[fi]);
        h = mix_double(h, plan.log_p2[fi]);
        h = mix_double(h, plan.seat0_tilted.theta[fi]);
        h = mix_double(h, plan.seat1_tilted.theta[fi]);
        h = mix_double(h, plan.seat2_orig.theta[fi]);
        if (plan.seat0_tilted.use_tenpai_mixture && !plan.seat0_tilted.mix_shared_theta) {
            h = mix_double(h, plan.seat0_tilted.theta_tenpai[fi]);
        }
        if (plan.seat1_tilted.use_tenpai_mixture && !plan.seat1_tilted.mix_shared_theta) {
            h = mix_double(h, plan.seat1_tilted.theta_tenpai[fi]);
        }
        if (plan.seat2_orig.use_tenpai_mixture && !plan.seat2_orig.mix_shared_theta) {
            h = mix_double(h, plan.seat2_orig.theta_tenpai[fi]);
        }
    }
    return h | 1ULL;
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa

namespace hydra3::v8_joint_dfa {

inline bool prepare_scarcity_envelope(const JointTableSpec& spec, ScarcityPlan& plan) {
    plan.envelope_valid = false;
    plan.log_U1 = detail::kNegInf;
    plan.log_U2 = detail::kNegInf;
    if (!plan.valid || plan.supply != spec.supply) {
        return false;
    }
    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const int k_del1 = spec.seats[u0].rc_o;
    const int k_del2 = k_del1 + spec.seats[u1].rc_o;

    const double lu1 =
        compute_max_sum_deletion_bound(plan.seat1_tilted, plan.supply, plan.log_p1, k_del1);
    const double lu2 =
        compute_max_sum_deletion_bound(plan.seat2_orig, plan.supply, plan.log_p2, k_del2);
    if (!std::isfinite(lu1) || !std::isfinite(lu2)) {
        return false;
    }
    plan.log_U1 = lu1;
    plan.log_U2 = lu2;
    plan.envelope_valid = true;
    return true;
}

// Prepares exact reverse-order scarcity prices (p2, p1) via exact face marginals (Theorem 92)
// and caches the prepared tilted seat-0 workspace ONCE per root (Report #5 section 11).
// Supports standard bag/tenpai seats and Primitive A2 additive Bag+Tenpai mixture seats.
inline bool prepare_scarcity_plan_with_automata(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    ScarcityPlan& plan,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U},
    double delta = 0.05,
    bool compute_envelope = false
) {
    plan = ScarcityPlan{};
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order) ||
        !std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(order[0]);
    const auto u1 = static_cast<std::size_t>(order[1]);
    const auto u2 = static_cast<std::size_t>(order[2]);

    // Step 1: Prepare seat s2 on full supply c, extract exact face marginals mu_2, set p2.
    if (!ws.seat(2).prepare_with_automata(
            fast_dfa,
            marked_aut,
            spec.seats[u2],
            spec.supply.data(),
            true
        )) {
        return false;
    }
    if (!ws.seat(2).compute_face_marginals(plan.mu_2.data())) {
        return false;
    }
    plan.log_Z2_c = ws.seat(2).log_z_total();
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = spec.supply[fi];
        if (cf == 0U) {
            plan.p2[fi] = 1.0;
            plan.log_p2[fi] = 0.0;
        } else {
            const double raw = 1.0 - plan.mu_2[fi] / static_cast<double>(cf);
            if (!std::isfinite(raw)) {
                return false;
            }
            const double clamped = (raw < delta) ? delta : ((raw > 1.0) ? 1.0 : raw);
            plan.p2[fi] = clamped;
            plan.log_p2[fi] = std::log(clamped);
        }
    }

    // Step 2: Tilt seat s1 by log_p2 (both theta and theta_tenpai for two-branch mixture),
    // prepare on full supply c, extract mu_1, set p1.
    plan.seat1_tilted = spec.seats[u1];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (std::isfinite(plan.seat1_tilted.theta[fi])) {
            plan.seat1_tilted.theta[fi] += plan.log_p2[fi];
        }
        if (plan.seat1_tilted.use_tenpai_mixture && !plan.seat1_tilted.mix_shared_theta &&
            std::isfinite(plan.seat1_tilted.theta_tenpai[fi])) {
            plan.seat1_tilted.theta_tenpai[fi] += plan.log_p2[fi];
        }
    }
    if (!ws.seat(1).prepare_with_automata(
            fast_dfa,
            marked_aut,
            plan.seat1_tilted,
            spec.supply.data(),
            true
        )) {
        return false;
    }
    if (!ws.seat(1).compute_face_marginals(plan.mu_1.data())) {
        return false;
    }
    plan.log_A1_c = ws.seat(1).log_z_total();
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = spec.supply[fi];
        if (cf == 0U) {
            plan.p1[fi] = 1.0;
            plan.log_p1[fi] = 0.0;
        } else {
            const double raw = 1.0 - plan.mu_1[fi] / static_cast<double>(cf);
            if (!std::isfinite(raw)) {
                return false;
            }
            const double clamped = (raw < delta) ? delta : ((raw > 1.0) ? 1.0 : raw);
            plan.p1[fi] = clamped;
            plan.log_p1[fi] = std::log(clamped);
        }
    }

    // Step 3: Tilt seat s0 by log_p1 + log_p2 and cache its prepared workspace ONCE per root.
    plan.seat0_tilted = spec.seats[u0];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const double tilt = plan.log_p1[fi] + plan.log_p2[fi];
        if (std::isfinite(plan.seat0_tilted.theta[fi])) {
            plan.seat0_tilted.theta[fi] += tilt;
        }
        if (plan.seat0_tilted.use_tenpai_mixture && !plan.seat0_tilted.mix_shared_theta &&
            std::isfinite(plan.seat0_tilted.theta_tenpai[fi])) {
            plan.seat0_tilted.theta_tenpai[fi] += tilt;
        }
    }
    if (!plan.seat0_ws.prepare_with_automata(
            fast_dfa,
            marked_aut,
            plan.seat0_tilted,
            spec.supply.data(),
            true
        )) {
        return false;
    }
    plan.log_A0_c = plan.seat0_ws.log_z_total();
    plan.seat2_orig = spec.seats[u2];
    plan.order = order;
    plan.supply = spec.supply;
    plan.delta = delta;
    plan.plan_tag = detail::hash_scarcity_plan(plan);
    plan.valid = true;

    if (compute_envelope) {
        return prepare_scarcity_envelope(spec, plan);
    }
    return true;
}

inline bool prepare_scarcity_plan(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    ScarcityPlan& plan,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U},
    double delta = 0.05,
    bool compute_envelope = false
) {
    return prepare_scarcity_plan_with_automata(
        UnifiedTenpaiDfa::global(),
        MarkedGenbutsuAutomaton::global(),
        spec,
        ws,
        plan,
        order,
        delta,
        compute_envelope
    );
}

// Evaluates exact scarcity-tilted proposal probability log_q_seq and exact tilted ratio
//   log_R = (log_A1_r1 - sum h0*log_p1) + (log_Z2_r2 - sum (h0+h1)*log_p2)
// satisfying gamma(H) / q_tilted(H) == exp(plan.log_A0_c + log_R) identically (Theorem 94).
inline bool eval_3seat_scarcity_stats(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    JointWorldSample& out
) {
    out = JointWorldSample{};
    if (!plan.valid || !detail::is_valid_supply(spec.supply) || plan.supply != spec.supply) {
        return false;
    }
    out.seat_order = plan.order;

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    std::array<u8, kTileFaces> w{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h01 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = hands[u0][fi];
        const u8 h1 = hands[u1][fi];
        const u8 h2 = hands[u2][fi];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(c)) {
            return false;
        }
        r1[fi] = static_cast<u8>(c - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        w[fi] = static_cast<u8>(r2[fi] - h2);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
        }
        if (h0 > 0U || h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h0 + h1) * plan.log_p2[fi];
        }
    }

    const double lq0 = plan.seat0_ws.eval_log_q(hands[u0].data());
    if (!std::isfinite(lq0)) {
        return false;
    }

    if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
        return false;
    }
    const double lq1 = ws.seat(1).eval_log_q(hands[u1].data());
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.seat(1).log_z_total();

    if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
        return false;
    }
    const double lq2 = ws.seat(2).eval_log_q(hands[u2].data());
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.seat(2).log_z_total();

    out.hands = hands;
    out.wall = w;
    out.log_Z0_c = plan.log_A0_c;
    out.log_Z1_r1 = log_a1_r1;
    out.log_Z2_r2 = log_z2_r2;
    out.log_R = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = plan.log_A0_c + out.log_R;
    out.valid = true;
    out.seq_stats_valid = false;
    out.tilted_plan_tag = plan.plan_tag;
    out.tilted_dirty_mask = 0U;
    return true;
}

// Scarcity-Tilted Sequential 3-Seat Sampler (Report #5 section 11, Theorem 94):
// Draws h0 from cached plan.seat0_ws (~0.75 us), prepares tilted seat 1 on r1 = c - h0,
// prepares untitled seat 2 on r2 = r1 - h1, and returns exact scalar tilted correction log_R.
inline bool sample_3seat_scarcity_tilted(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& out
) {
    out = JointWorldSample{};
    if (!plan.valid || plan.supply != spec.supply) {
        return false;
    }
    out.seat_order = plan.order;

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    double lq0 = 0.0;
    if (!plan.seat0_ws.sample(rng, out.hands[u0].data(), &lq0)) {
        return false;
    }

    std::array<u8, kTileFaces> r1{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h0 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h0 = out.hands[u0][fi];
        r1[fi] = static_cast<u8>(plan.supply[fi] - h0);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
        }
    }

    if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
        return false;
    }
    double lq1 = 0.0;
    if (!ws.seat(1).sample(rng, out.hands[u1].data(), &lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.seat(1).log_z_total();

    std::array<u8, kTileFaces> r2{};
    double log_phi2_h01 = log_phi2_h0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h1 = out.hands[u1][fi];
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        if (h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
        }
    }

    if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
        return false;
    }
    double lq2 = 0.0;
    if (!ws.seat(2).sample(rng, out.hands[u2].data(), &lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.seat(2).log_z_total();

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.wall[fi] = static_cast<u8>(r2[fi] - out.hands[u2][fi]);
    }

    out.log_Z0_c = plan.log_A0_c;
    out.log_Z1_r1 = log_a1_r1;
    out.log_Z2_r2 = log_z2_r2;
    out.log_R = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = plan.log_A0_c + out.log_R;
    out.valid = true;
    out.seq_stats_valid = false;
    out.tilted_plan_tag = plan.plan_tag;
    out.tilted_dirty_mask = 0U;
    return true;
}

// Scarcity-Tilted Exact Independent Metropolis-Hastings Step (Report #5 section 14.2):
// Proposes H' from the cached scarcity-tilted sequential proposal and accepts with exact
// probability min(1, exp(prop.log_R - current.log_R)). Dead-end proposals count as
// self-transitions (return false, retaining current). Auto-refreshes current if needed.
inline bool indep_mh_3seat_scarcity_step(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& current
) {
    if (!current.valid || !plan.valid || plan.supply != spec.supply) {
        return false;
    }
    if (current.tilted_plan_tag != plan.plan_tag || current.seat_order != plan.order ||
        (current.tilted_dirty_mask & 1U) != 0U) {
        JointWorldSample refreshed{};
        if (!eval_3seat_scarcity_stats(spec, plan, current.hands, ws, refreshed)) {
            return false;
        }
        current = refreshed;
    } else if ((current.tilted_dirty_mask & 2U) != 0U) {
        // Only seat order[1] changed since last log_R evaluation: r1 and log_Z1_r1 are
        // unchanged, so only seat order[2] on r2 = c - h[u0] - h[u1] needs re-preparation.
        const auto u0 = static_cast<std::size_t>(plan.order[0]);
        const auto u1 = static_cast<std::size_t>(plan.order[1]);
        std::array<u8, kTileFaces> r2{};
        double log_phi1_h0 = 0.0;
        double log_phi2_h01 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h0 = current.hands[u0][fi];
            const u8 h1 = current.hands[u1][fi];
            const int used01 = static_cast<int>(h0) + static_cast<int>(h1);
            if (used01 > static_cast<int>(plan.supply[fi])) {
                return false;
            }
            r2[fi] = static_cast<u8>(static_cast<int>(plan.supply[fi]) - used01);
            if (h0 > 0U) {
                log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            }
            if (used01 > 0) {
                log_phi2_h01 += static_cast<double>(used01) * plan.log_p2[fi];
            }
        }
        if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
            return false;
        }
        const double log_z2_r2 = ws.seat(2).log_z_total();
        current.log_Z2_r2 = log_z2_r2;
        current.log_R = (current.log_Z1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
        current.log_weight = plan.log_A0_c + current.log_R;
        current.tilted_dirty_mask = 0U;
    }

    JointWorldSample prop{};
    if (!sample_3seat_scarcity_tilted(spec, plan, ws, rng, prop)) {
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
}  // namespace hydra3::v8_joint_dfa
