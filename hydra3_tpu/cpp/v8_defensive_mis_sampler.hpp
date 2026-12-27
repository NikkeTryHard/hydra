#pragma once
// Defensive Multiple Importance Sampling (MIS) 3-Seat Joint Sampler for Hydra3 v8
// (Deep Report #6, Primitive A5, section 11.1-11.3, Theorem 111).
//
// Allocates deterministic branch slots across three overlapping proposals sharing
// a common seat order (target seat first) and identical sequential suffix:
//   - Branch 0 (ordinary): scarcity-tilted sequential 3-seat DFA / Bag+Tenpai mixture r_0.
//   - Branch 1 (marked Ron): forced shortlist-wait event E on seat0_tilted, exact r_1 = r_0 * 1_E / p_E.
//   - Branch 2 (marked High-Dora): forced shortlist-wait + dora>=3 event V on seat0_tilted
//     with joint 37-tile red-5 ownership, exact r_2 = r_0 * 1_V / p_V.
//
// Enforces:
//   - Exact balance heuristic r_mix / r_0 = lam_0 + lam_1 * 1_E / p_E + lam_2 * 1_V / p_V
//     evaluated on every valid world regardless of origin branch.
//   - Zero-retry dead-end slots (Report #6 section 11.3): suffix prepare failures emit
//     valid=false, log_w_mis=-inf with zero retries so the unnormalized integral identity
//     E[(1/K) sum_j w_mis(H_j) F(H_j)] = sum_H gamma(H) F(H) holds identically.
//   - Exact 37-tile exchangeable red-5 suffix conservation across all 4 zones (3 seats + wall).

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "v8_joint_dfa_sampler.hpp"
#include "v8_marked_wait_dora_dfa.hpp"

namespace hydra3::v8_joint_dfa {

struct DefensiveMisConfig {
    int target_seat = 0;  // in {0, 1, 2}, chosen strictly from public info
    u64 req_wait_mask = 0ULL;  // shortlist discard faces A (34-bit)
    std::array<u8, kTileFaces> dora_mult34{};
    u8 d_meld = 0;  // target_seat exposed meld dora
    u8 red_unseen_mask3 = 0;  // 3-bit mask of unseen 0m/0p/0s in table supply
    int k_ordinary = 128;
    int k_marked_ron = 32;
    int k_marked_hv = 32;
    double scarcity_delta = 0.25;
};

struct DefensiveMisSample {
    u8 hands34[3][kTileFaces]{};
    u8 wall34[kTileFaces]{};
    u8 hands37[3][37]{};
    u8 wall37[37]{};
    u8 branch_id = 0;  // 0=ordinary, 1=marked_ron, 2=marked_hv
    bool valid = false;
    bool in_e = false;
    bool in_v = false;
    double log_w_mis = -std::numeric_limits<double>::infinity();
    double log_w_base = -std::numeric_limits<double>::infinity();
    double ratio_rmix_over_r0 = 1.0;
};

struct DefensiveMisWorkspace {
    JointDfaWorkspace joint_ws;
    ScarcityPlan scarcity_plan;
    MarkedWaitPartitionWorkspace wait_ws0;  // for bag/main theta of seat0_tilted
    MarkedWaitPartitionWorkspace wait_ws1;  // for theta_tenpai if 2-branch mixture
    MarkedDoraWorkspace dora_ws0;  // for bag/main theta of seat0_tilted
    MarkedDoraWorkspace dora_ws1;  // for theta_tenpai if 2-branch mixture
};

struct DefensiveMisBatchSummary {
    int k_eff[3]{0, 0, 0};
    double lam[3]{0.0, 0.0, 0.0};
    double p_e = 0.0;
    double p_v = 0.0;
    double log_a0_c = 0.0;
    u64 eff_g_mask = 0ULL;
    u64 req_eff = 0ULL;
    u8 eff_red_mask3 = 0U;
    int valid_count = 0;
    int dead_end_count = 0;
    bool ok = false;
};

struct DefensiveMisWorldEval {
    double log_w_base = 0.0;
    double log_w_mis = 0.0;
    double ratio_rmix_over_r0 = 1.0;
    bool in_e = false;
    bool in_v = false;
    bool valid = false;
};

// Exact total dora count for a 37-tile concealed hand (0..33 plain counts, 34..36 red-5 flags):
// counts d_meld + sum_f dora_mult34[f] * (h37[f] + red_cnt(f)) + red-5 bonus (+1 per unseen red-5).
inline int dora_count_37(
    const u8 h37[37],
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3
) noexcept {
    int total = static_cast<int>(d_meld);
    for (int f = 0; f < kTileFaces; ++f) {
        int cnt = static_cast<int>(h37[f]);
        if (f == 4 || f == 13 || f == 22) {
            const int suit = f / 9;
            const int red = static_cast<int>(h37[34 + suit]);
            cnt += red;
            if (((red_unseen_mask3 >> static_cast<unsigned>(suit)) & 1U) != 0U) {
                total += red;
            }
        }
        total += static_cast<int>(dora_mult34[static_cast<std::size_t>(f)]) * cnt;
    }
    return total;
}

inline bool sample_3seat_defensive_mis_batch(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    DefensiveMisWorkspace& ws,
    u64& rng,
    std::vector<DefensiveMisSample>& out_samples,
    DefensiveMisBatchSummary& out_summary
) {
    out_summary = DefensiveMisBatchSummary{};
    out_samples.clear();

    if (cfg.target_seat < 0 || cfg.target_seat >= kOpponents) {
        return false;
    }
    if (cfg.k_ordinary < 1 || cfg.k_marked_ron < 0 || cfg.k_marked_hv < 0) {
        return false;
    }
    const std::int64_t k_tot64 = static_cast<std::int64_t>(cfg.k_ordinary) +
        static_cast<std::int64_t>(cfg.k_marked_ron) + static_cast<std::int64_t>(cfg.k_marked_hv);
    if (k_tot64 <= 0 || k_tot64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int k_tot = static_cast<int>(k_tot64);
    if (!detail::is_valid_supply(spec.supply) || !std::isfinite(cfg.scarcity_delta) ||
        cfg.scarcity_delta <= 0.0 || cfg.scarcity_delta > 1.0) {
        return false;
    }

    // 1. Seat order: order[0] = target_seat; remaining two ordered by descending
    //    (tenpai_required || use_tenpai_mixture) then rc_o.
    int rem[2] = {0, 0};
    int ri = 0;
    for (int s = 0; s < kOpponents; ++s) {
        if (s != cfg.target_seat) {
            rem[ri++] = s;
        }
    }
    auto seat_priority = [&](int s) noexcept -> std::pair<int, int> {
        const SeatSpec& ss = spec.seats[static_cast<std::size_t>(s)];
        const int has_tenpai = (ss.tenpai_required || ss.use_tenpai_mixture) ? 1 : 0;
        return {has_tenpai, ss.rc_o};
    };
    if (seat_priority(rem[1]) > seat_priority(rem[0])) {
        std::swap(rem[0], rem[1]);
    }
    const std::array<u8, kOpponents> order = {
        static_cast<u8>(cfg.target_seat),
        static_cast<u8>(rem[0]),
        static_cast<u8>(rem[1]),
    };

    // 2. Prepare scarcity-tilted base proposal r_0 on (spec, order, scarcity_delta).
    if (!prepare_scarcity_plan_with_automata(
            fast_dfa,
            marked_aut,
            spec,
            ws.joint_ws,
            ws.scarcity_plan,
            order,
            cfg.scarcity_delta,
            false
        )) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(order[0]);
    const auto u1 = static_cast<std::size_t>(order[1]);
    const auto u2 = static_cast<std::size_t>(order[2]);
    const SeatSpec& s0_tilted = ws.scarcity_plan.seat0_tilted;
    const double log_a0_c = ws.scarcity_plan.log_A0_c;
    if (!std::isfinite(log_a0_c)) {
        return false;
    }

    // Mask red_unseen_mask3 to suits that actually have >= 1 copy in supply.
    u8 eff_red_mask3 = 0U;
    for (int m = 0; m < 3; ++m) {
        const int f = 4 + m * 9;
        if (((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
            spec.supply[static_cast<std::size_t>(f)] > 0U) {
            eff_red_mask3 = static_cast<u8>(eff_red_mask3 | (1U << static_cast<unsigned>(m)));
        }
    }

    constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
    const u64 g_mask = s0_tilted.genbutsu_mask & kMask34;
    const u64 req_eff = (cfg.req_wait_mask & kMask34) & ~g_mask;

    // Prepare forced-wait (event E) and forced high-dora (event V) partitions strictly on
    // ws.scarcity_plan.seat0_tilted so p_E = Z_E(theta0_tilted) / A0(c) and
    // p_V = Z_V(theta0_tilted) / A0(c) match r_0 identically across all 4 seat0 types.
    const bool is_two_branch_mix = s0_tilted.use_tenpai_mixture && !s0_tilted.mix_shared_theta;
    const bool is_shared_mix = s0_tilted.use_tenpai_mixture && s0_tilted.mix_shared_theta;

    double log_z_e = detail::kNegInf;
    double log_z_v = detail::kNegInf;
    double q_e1 = 0.0;
    double q_v1 = 0.0;

    if (req_eff != 0ULL && hydra3::v8_dfa::detail::is_valid_rc_o(s0_tilted.rc_o)) {
        if (is_two_branch_mix) {
            bool w0_ok = false;
            bool w1_ok = false;
            bool d0_ok = false;
            bool d1_ok = false;
            if (std::isfinite(s0_tilted.mix_b0)) {
                w0_ok = ws.wait_ws0.prepare_forced_wait(
                            marked_aut,
                            s0_tilted.rc_o,
                            spec.supply.data(),
                            s0_tilted.theta,
                            g_mask,
                            req_eff,
                            s0_tilted.allow_chiitoi,
                            s0_tilted.allow_kokushi,
                            true
                        ) &&
                    ws.wait_ws0.has_forced_hand() && std::isfinite(ws.wait_ws0.log_z_forced());
                d0_ok = ws.dora_ws0.prepare_forced_wait_hv(
                            marked_aut,
                            s0_tilted.rc_o,
                            spec.supply.data(),
                            s0_tilted.theta,
                            g_mask,
                            req_eff,
                            cfg.dora_mult34.data(),
                            cfg.d_meld,
                            eff_red_mask3,
                            s0_tilted.allow_chiitoi,
                            s0_tilted.allow_kokushi,
                            true,
                            0.0
                        ) &&
                    ws.dora_ws0.has_forced_hv_hand() &&
                    std::isfinite(ws.dora_ws0.log_z_forced_hv());
            }
            if (std::isfinite(s0_tilted.mix_b1)) {
                w1_ok = ws.wait_ws1.prepare_forced_wait(
                            marked_aut,
                            s0_tilted.rc_o,
                            spec.supply.data(),
                            s0_tilted.theta_tenpai,
                            g_mask,
                            req_eff,
                            s0_tilted.allow_chiitoi,
                            s0_tilted.allow_kokushi,
                            true
                        ) &&
                    ws.wait_ws1.has_forced_hand() && std::isfinite(ws.wait_ws1.log_z_forced());
                d1_ok = ws.dora_ws1.prepare_forced_wait_hv(
                            marked_aut,
                            s0_tilted.rc_o,
                            spec.supply.data(),
                            s0_tilted.theta_tenpai,
                            g_mask,
                            req_eff,
                            cfg.dora_mult34.data(),
                            cfg.d_meld,
                            eff_red_mask3,
                            s0_tilted.allow_chiitoi,
                            s0_tilted.allow_kokushi,
                            true,
                            0.0
                        ) &&
                    ws.dora_ws1.has_forced_hv_hand() &&
                    std::isfinite(ws.dora_ws1.log_z_forced_hv());
            }
            const double lze0 =
                w0_ok ? (s0_tilted.mix_b0 + ws.wait_ws0.log_z_forced()) : detail::kNegInf;
            const double lze1 =
                w1_ok ? (s0_tilted.mix_b1 + ws.wait_ws1.log_z_forced()) : detail::kNegInf;
            log_z_e = detail::logaddexp(lze0, lze1);
            if (w1_ok && std::isfinite(log_z_e)) {
                q_e1 = w0_ok ? std::exp(lze1 - log_z_e) : 1.0;
            }

            const double lzv0 =
                d0_ok ? (s0_tilted.mix_b0 + ws.dora_ws0.log_z_forced_hv()) : detail::kNegInf;
            const double lzv1 =
                d1_ok ? (s0_tilted.mix_b1 + ws.dora_ws1.log_z_forced_hv()) : detail::kNegInf;
            log_z_v = detail::logaddexp(lzv0, lzv1);
            if (d1_ok && std::isfinite(log_z_v)) {
                q_v1 = d0_ok ? std::exp(lzv1 - log_z_v) : 1.0;
            }
        } else if (!is_shared_mix || std::isfinite(s0_tilted.mix_b1)) {
            const bool w0_ok = ws.wait_ws0.prepare_forced_wait(
                                   marked_aut,
                                   s0_tilted.rc_o,
                                   spec.supply.data(),
                                   s0_tilted.theta,
                                   g_mask,
                                   req_eff,
                                   s0_tilted.allow_chiitoi,
                                   s0_tilted.allow_kokushi,
                                   true
                               ) &&
                ws.wait_ws0.has_forced_hand() && std::isfinite(ws.wait_ws0.log_z_forced());
            const bool d0_ok = ws.dora_ws0.prepare_forced_wait_hv(
                                   marked_aut,
                                   s0_tilted.rc_o,
                                   spec.supply.data(),
                                   s0_tilted.theta,
                                   g_mask,
                                   req_eff,
                                   cfg.dora_mult34.data(),
                                   cfg.d_meld,
                                   eff_red_mask3,
                                   s0_tilted.allow_chiitoi,
                                   s0_tilted.allow_kokushi,
                                   true,
                                   0.0
                               ) &&
                ws.dora_ws0.has_forced_hv_hand() && std::isfinite(ws.dora_ws0.log_z_forced_hv());
            const double bias = is_shared_mix ? s0_tilted.mix_b1 : 0.0;
            if (w0_ok) {
                log_z_e = bias + ws.wait_ws0.log_z_forced();
            }
            if (d0_ok) {
                log_z_v = bias + ws.dora_ws0.log_z_forced_hv();
            }
        }
    }

    double p_e = 0.0;
    if (std::isfinite(log_z_e)) {
        p_e = std::exp(log_z_e - log_a0_c);
        if (!std::isfinite(p_e) || p_e < 0.0) {
            p_e = 0.0;
        } else if (p_e > 1.0) {
            p_e = 1.0;
        }
    }
    double p_v = 0.0;
    if (std::isfinite(log_z_v)) {
        p_v = std::exp(log_z_v - log_a0_c);
        if (!std::isfinite(p_v) || p_v < 0.0) {
            p_v = 0.0;
        } else if (p_v > p_e) {
            p_v = p_e;
        }
    }

    // 3. Auto-collapse rare/empty targeted branches into lower branches.
    constexpr double kCollapseThresh = 1.0e-11;
    int k0 = cfg.k_ordinary;
    int k1 = cfg.k_marked_ron;
    int k2 = cfg.k_marked_hv;
    if (!(p_e > kCollapseThresh)) {
        k0 += k1 + k2;
        k1 = 0;
        k2 = 0;
    } else if (!(p_v > kCollapseThresh)) {
        k1 += k2;
        k2 = 0;
    }

    out_summary.k_eff[0] = k0;
    out_summary.k_eff[1] = k1;
    out_summary.k_eff[2] = k2;
    const double inv_k = 1.0 / static_cast<double>(k_tot);
    out_summary.lam[0] = static_cast<double>(k0) * inv_k;
    out_summary.lam[1] = static_cast<double>(k1) * inv_k;
    out_summary.lam[2] = static_cast<double>(k2) * inv_k;
    out_summary.p_e = p_e;
    out_summary.p_v = p_v;
    out_summary.log_a0_c = log_a0_c;
    out_summary.eff_g_mask = g_mask;
    out_summary.req_eff = req_eff;
    out_summary.eff_red_mask3 = eff_red_mask3;

    out_samples.assign(static_cast<std::size_t>(k_tot), DefensiveMisSample{});

    // 4. Deterministic-quota slot sampling with strict ZERO-RETRY dead-end semantics.
    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    for (int slot = 0; slot < k_tot; ++slot) {
        u8 branch_id = 0U;
        if (slot >= k0 + k1) {
            branch_id = 2U;
        } else if (slot >= k0) {
            branch_id = 1U;
        }

        DefensiveMisSample& samp = out_samples[static_cast<std::size_t>(slot)];
        samp.branch_id = branch_id;
        samp.valid = false;
        samp.log_w_mis = detail::kNegInf;
        samp.log_w_base = detail::kNegInf;

        u8* const h0 = samp.hands34[u0];
        u8 red0_mask3 = 0U;
        bool ok0 = false;
        if (branch_id == 0U) {
            ok0 = ws.scarcity_plan.seat0_ws.sample(rng, h0, nullptr);
        } else if (branch_id == 1U) {
            if (is_two_branch_mix) {
                const bool pick1 = (q_e1 >= 1.0) ||
                    (q_e1 > 0.0 && hydra3::v8_dfa::detail::uniform_unit(rng) < q_e1);
                ok0 = pick1 ? ws.wait_ws1.sample_forced(marked_aut, rng, h0, nullptr)
                            : ws.wait_ws0.sample_forced(marked_aut, rng, h0, nullptr);
            } else {
                ok0 = ws.wait_ws0.sample_forced(marked_aut, rng, h0, nullptr);
            }
        } else {
            if (is_two_branch_mix) {
                const bool pick1 = (q_v1 >= 1.0) ||
                    (q_v1 > 0.0 && hydra3::v8_dfa::detail::uniform_unit(rng) < q_v1);
                ok0 = pick1
                    ? ws.dora_ws1.sample_forced_hv(marked_aut, rng, h0, red0_mask3, nullptr)
                    : ws.dora_ws0.sample_forced_hv(marked_aut, rng, h0, red0_mask3, nullptr);
            } else {
                ok0 = ws.dora_ws0.sample_forced_hv(marked_aut, rng, h0, red0_mask3, nullptr);
            }
        }
        if (!ok0) {
            ++out_summary.dead_end_count;
            continue;
        }

        double log_phi1_h0 = 0.0;
        double log_phi2_h0 = 0.0;
        bool supply_ok = true;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 c0 = h0[f];
            if (c0 > spec.supply[fi]) {
                supply_ok = false;
                break;
            }
            r1[fi] = static_cast<u8>(spec.supply[fi] - c0);
            if (c0 > 0U) {
                log_phi1_h0 += static_cast<double>(c0) * ws.scarcity_plan.log_p1[fi];
                log_phi2_h0 += static_cast<double>(c0) * ws.scarcity_plan.log_p2[fi];
            }
        }
        if (!supply_ok) {
            ++out_summary.dead_end_count;
            continue;
        }

        // Single sequential suffix pass for order[1] and order[2]: never retry dead ends.
        if (!ws.joint_ws.seat(1).prepare_with_automata(
                fast_dfa,
                marked_aut,
                ws.scarcity_plan.seat1_tilted,
                r1.data(),
                true
            ) ||
            !ws.joint_ws.seat(1).sample(rng, samp.hands34[u1], nullptr)) {
            ++out_summary.dead_end_count;
            continue;
        }
        const double log_a1_r1 = ws.joint_ws.seat(1).log_z_total();

        double log_phi2_h01 = log_phi2_h0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 c1 = samp.hands34[u1][f];
            r2[fi] = static_cast<u8>(r1[fi] - c1);
            if (c1 > 0U) {
                log_phi2_h01 += static_cast<double>(c1) * ws.scarcity_plan.log_p2[fi];
            }
        }

        if (!ws.joint_ws.seat(2).prepare_with_automata(
                fast_dfa,
                marked_aut,
                ws.scarcity_plan.seat2_orig,
                r2.data(),
                true
            ) ||
            !ws.joint_ws.seat(2).sample(rng, samp.hands34[u2], nullptr)) {
            ++out_summary.dead_end_count;
            continue;
        }
        const double log_z2_r2 = ws.joint_ws.seat(2).log_z_total();

        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            samp.wall34[f] = static_cast<u8>(r2[fi] - samp.hands34[u2][f]);
        }

        // 5. Exact 37-tile exchangeable red-5 suffix allocation.
        for (int s = 0; s < kOpponents; ++s) {
            std::memcpy(samp.hands37[s], samp.hands34[s], kTileFaces);
            samp.hands37[s][34] = 0U;
            samp.hands37[s][35] = 0U;
            samp.hands37[s][36] = 0U;
        }
        std::memcpy(samp.wall37, samp.wall34, kTileFaces);
        samp.wall37[34] = 0U;
        samp.wall37[35] = 0U;
        samp.wall37[36] = 0U;

        for (int m = 0; m < 3; ++m) {
            if (((eff_red_mask3 >> static_cast<unsigned>(m)) & 1U) == 0U) {
                continue;
            }
            const int f = 4 + m * 9;
            if (branch_id == 2U) {
                const bool s0_has_red = ((red0_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U;
                if (s0_has_red && samp.hands37[u0][f] > 0U) {
                    samp.hands37[u0][f] = static_cast<u8>(samp.hands37[u0][f] - 1U);
                    samp.hands37[u0][34 + m] = 1U;
                } else {
                    const int n1 = static_cast<int>(samp.hands34[u1][f]);
                    const int n2 = static_cast<int>(samp.hands34[u2][f]);
                    const int nw = static_cast<int>(samp.wall34[f]);
                    const int rem_tot = n1 + n2 + nw;
                    if (rem_tot > 0) {
                        const int pick = static_cast<int>(
                            hydra3::v8_dfa::detail::splitmix64_next(rng) % static_cast<u64>(rem_tot)
                        );
                        if (pick < n1) {
                            samp.hands37[u1][f] = static_cast<u8>(samp.hands37[u1][f] - 1U);
                            samp.hands37[u1][34 + m] = 1U;
                        } else if (pick < n1 + n2) {
                            samp.hands37[u2][f] = static_cast<u8>(samp.hands37[u2][f] - 1U);
                            samp.hands37[u2][34 + m] = 1U;
                        } else {
                            samp.wall37[f] = static_cast<u8>(samp.wall37[f] - 1U);
                            samp.wall37[34 + m] = 1U;
                        }
                    } else if (samp.hands37[u0][f] > 0U) {
                        samp.hands37[u0][f] = static_cast<u8>(samp.hands37[u0][f] - 1U);
                        samp.hands37[u0][34 + m] = 1U;
                    }
                }
            } else {
                const int n0 = static_cast<int>(samp.hands34[u0][f]);
                const int n1 = static_cast<int>(samp.hands34[u1][f]);
                const int n2 = static_cast<int>(samp.hands34[u2][f]);
                const int nw = static_cast<int>(samp.wall34[f]);
                const int tot = n0 + n1 + n2 + nw;
                assert(tot > 0);
                const int pick = static_cast<int>(
                    hydra3::v8_dfa::detail::splitmix64_next(rng) % static_cast<u64>(tot)
                );
                if (pick < n0) {
                    samp.hands37[u0][f] = static_cast<u8>(samp.hands37[u0][f] - 1U);
                    samp.hands37[u0][34 + m] = 1U;
                } else if (pick < n0 + n1) {
                    samp.hands37[u1][f] = static_cast<u8>(samp.hands37[u1][f] - 1U);
                    samp.hands37[u1][34 + m] = 1U;
                } else if (pick < n0 + n1 + n2) {
                    samp.hands37[u2][f] = static_cast<u8>(samp.hands37[u2][f] - 1U);
                    samp.hands37[u2][34 + m] = 1U;
                } else {
                    samp.wall37[f] = static_cast<u8>(samp.wall37[f] - 1U);
                    samp.wall37[34 + m] = 1U;
                }
            }
        }

        // 6. Exact balance heuristic weight evaluated on every valid world regardless of branch.
        const bool in_e = (req_eff != 0ULL) &&
            HalfSuitGenbutsuWitness::global().accepts(
                h0,
                s0_tilted.rc_o,
                g_mask,
                s0_tilted.allow_chiitoi,
                s0_tilted.allow_kokushi
            ) &&
            !HalfSuitGenbutsuWitness::global().accepts(
                h0,
                s0_tilted.rc_o,
                g_mask | req_eff,
                s0_tilted.allow_chiitoi,
                s0_tilted.allow_kokushi
            );
        const bool in_v = in_e &&
            (dora_count_37(samp.hands37[u0], cfg.dora_mult34, cfg.d_meld, eff_red_mask3) >= 3);

        const double log_r_suffix = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
        const double log_w_base = log_a0_c + log_r_suffix;
        const double ratio = out_summary.lam[0] +
            ((in_e && out_summary.lam[1] > 0.0) ? (out_summary.lam[1] / p_e) : 0.0) +
            ((in_v && out_summary.lam[2] > 0.0) ? (out_summary.lam[2] / p_v) : 0.0);
        if (!(ratio > 0.0) || !std::isfinite(ratio) || !std::isfinite(log_w_base)) {
            ++out_summary.dead_end_count;
            continue;
        }

        samp.in_e = in_e;
        samp.in_v = in_v;
        samp.log_w_base = log_w_base;
        samp.ratio_rmix_over_r0 = ratio;
        samp.log_w_mis = log_w_base - std::log(ratio);
        samp.valid = true;
        ++out_summary.valid_count;
    }

    out_summary.ok = true;
    return true;
}

// Evaluates exact Defensive MIS weights (log_w_base = log(gamma(H*)/r_0(H*)) and
// log_w_mis = log_w_base - log(lam_0 + lam_1 * 1_E/p_E + lam_2 * 1_V/p_V)) on an arbitrary
// 3-seat physical hand h_opp34[3][34] (plus optional red_cnt[3][3] for 0m/0p/0s) under the
// EXACT post-relaxation ScarcityPlan and DefensiveMisBatchSummary prepared in `ws`.
// Leaves `out.valid = false`, `out.log_w_base = 0.0`, `out.log_w_mis = 0.0` if infeasible.
inline bool eval_3seat_defensive_mis_world(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const DefensiveMisBatchSummary& summary,
    const u8 h_opp34[kOpponents][kTileFaces],
    const u8 red_cnt[kOpponents][3],
    DefensiveMisWorkspace& ws,
    DefensiveMisWorldEval& out
) {
    out = DefensiveMisWorldEval{};
    const ScarcityPlan& plan = ws.scarcity_plan;
    if (!summary.ok || !plan.valid || h_opp34 == nullptr || !detail::is_valid_supply(spec.supply) ||
        plan.supply != spec.supply || !std::isfinite(summary.log_a0_c)) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h0 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = h_opp34[u0][f];
        const u8 h1 = h_opp34[u1][f];
        const u8 h2 = h_opp34[u2][f];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(c)) {
            return false;
        }
        r1[fi] = static_cast<u8>(c - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
        }
    }
    double log_phi2_h01 = log_phi2_h0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h1 = h_opp34[u1][f];
        if (h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
        }
    }

    u8 h37_u0[37]{};
    std::memcpy(h37_u0, h_opp34[u0], kTileFaces);
    if (red_cnt != nullptr) {
        for (int s = 0; s < kOpponents; ++s) {
            for (int m = 0; m < 3; ++m) {
                const int f = 4 + m * 9;
                if (red_cnt[s][m] > h_opp34[s][f]) {
                    return false;
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            const int f = 4 + m * 9;
            const u8 rc = red_cnt[u0][m];
            h37_u0[f] = static_cast<u8>(h37_u0[f] - rc);
            h37_u0[34 + m] = rc;
        }
    }

    const double lq0 = plan.seat0_ws.eval_log_q(h_opp34[u0]);
    if (!std::isfinite(lq0)) {
        return false;
    }
    if (!ws.joint_ws.seat(1)
             .prepare_with_automata(fast_dfa, marked_aut, plan.seat1_tilted, r1.data(), true)) {
        return false;
    }
    const double lq1 = ws.joint_ws.seat(1).eval_log_q(h_opp34[u1]);
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.joint_ws.seat(1).log_z_total();

    if (!ws.joint_ws.seat(2)
             .prepare_with_automata(fast_dfa, marked_aut, plan.seat2_orig, r2.data(), true)) {
        return false;
    }
    const double lq2 = ws.joint_ws.seat(2).eval_log_q(h_opp34[u2]);
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.joint_ws.seat(2).log_z_total();

    const SeatSpec& s0_tilted = plan.seat0_tilted;
    const u64 g_mask = summary.eff_g_mask;
    const u64 req_eff = summary.req_eff;
    const bool in_e = (req_eff != 0ULL) &&
        HalfSuitGenbutsuWitness::global().accepts(
            h_opp34[u0],
            s0_tilted.rc_o,
            g_mask,
            s0_tilted.allow_chiitoi,
            s0_tilted.allow_kokushi
        ) &&
        !HalfSuitGenbutsuWitness::global().accepts(
            h_opp34[u0],
            s0_tilted.rc_o,
            g_mask | req_eff,
            s0_tilted.allow_chiitoi,
            s0_tilted.allow_kokushi
        );
    const bool in_v =
        in_e && (dora_count_37(h37_u0, cfg.dora_mult34, cfg.d_meld, summary.eff_red_mask3) >= 3);

    const double log_r_suffix = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    const double log_w_base = summary.log_a0_c + log_r_suffix;
    const double ratio = summary.lam[0] +
        ((in_e && summary.lam[1] > 0.0 && summary.p_e > 0.0) ? (summary.lam[1] / summary.p_e)
                                                             : 0.0) +
        ((in_v && summary.lam[2] > 0.0 && summary.p_v > 0.0) ? (summary.lam[2] / summary.p_v)
                                                             : 0.0);
    if (!(ratio > 0.0) || !std::isfinite(ratio) || !std::isfinite(log_w_base)) {
        return false;
    }
    const double log_w_mis = log_w_base - std::log(ratio);
    if (!std::isfinite(log_w_mis)) {
        return false;
    }

    out.log_w_base = log_w_base;
    out.log_w_mis = log_w_mis;
    out.ratio_rmix_over_r0 = ratio;
    out.in_e = in_e;
    out.in_v = in_v;
    out.valid = true;
    return true;
}

}  // namespace hydra3::v8_joint_dfa
