#pragma once

#include "sample_work.hpp"

namespace hydra3::v8_joint_dfa {

HYDRA3_TPU_ALWAYS_INLINE bool SampleSeatDefensiveMisWork::stage1() {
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
    k_tot = static_cast<int>(k_tot64);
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

    u0 = static_cast<std::size_t>(order[0]);
    u1 = static_cast<std::size_t>(order[1]);
    u2 = static_cast<std::size_t>(order[2]);

    log_a0_c = ws.scarcity_plan.log_A0_c;
    if (!std::isfinite(log_a0_c)) {
        return false;
    }

    // Capture root-level suit/honor/bag DP caches for seat(1) and seat(2) directly from the
    // full-supply root prepares already completed inside prepare_scarcity_plan_with_automata.
    ws.joint_ws.seat(1).capture_root_cache(
        fast_dfa,
        marked_aut,
        ws.scarcity_plan.seat1_tilted,
        spec.supply.data(),
        true,
        ws.seat1_root_cache
    );
    ws.joint_ws.seat(2).capture_root_cache(
        fast_dfa,
        marked_aut,
        ws.scarcity_plan.seat2_orig,
        spec.supply.data(),
        true,
        ws.seat2_root_cache
    );

    // Mask red_unseen_mask3 to suits that actually have >= 1 copy in supply.

    for (int m = 0; m < 3; ++m) {
        const int f = 4 + m * 9;
        if (((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
            spec.supply[static_cast<std::size_t>(f)] > 0U) {
            eff_red_mask3 = static_cast<u8>(eff_red_mask3 | (1U << static_cast<unsigned>(m)));
        }
    }

    constexpr u64 kMask34 = (1ULL << 34U) - 1ULL;
    g_mask = s0_tilted.genbutsu_mask & kMask34;
    req_eff = (cfg.req_wait_mask & kMask34) & ~g_mask;

    // Prepare forced-wait (event E) and forced high-dora (event V) partitions strictly on
    // ws.scarcity_plan.seat0_tilted so p_E = Z_E(theta0_tilted) / A0(c) and
    // p_V = Z_V(theta0_tilted) / A0(c) match r_0 identically across all 4 seat0 types.
    is_two_branch_mix = s0_tilted.use_tenpai_mixture && !s0_tilted.mix_shared_theta;
    const bool is_shared_mix = s0_tilted.use_tenpai_mixture && s0_tilted.mix_shared_theta;

    double log_z_e = detail::kNegInf;
    double log_z_v = detail::kNegInf;

    const bool need_forced_prep = req_eff != 0ULL &&
        hydra3::v8_dfa::detail::is_valid_rc_o(s0_tilted.rc_o) &&
        ((is_two_branch_mix &&
          (std::isfinite(s0_tilted.mix_b0) || std::isfinite(s0_tilted.mix_b1))) ||
         (!is_two_branch_mix && (!is_shared_mix || std::isfinite(s0_tilted.mix_b1))));

    if (need_forced_prep) {
        // Build structural TargetPairDags ONCE per root and share across wait_ws0, dora_ws0,
        // wait_ws1, and dora_ws1; also derive wait_ws forward buffers from dora_ws's d=0..3
        // sum whenever dora_ws ran unrescaled at delta_red == 0.
        ws.shared_pair_dags.build(marked_aut, s0_tilted.rc_o, spec.supply.data(), g_mask, req_eff);
        const bool dora_possible = detail_v8_mwd::max_possible_dora(
                                       s0_tilted.rc_o,
                                       spec.supply.data(),
                                       cfg.dora_mult34,
                                       cfg.d_meld,
                                       eff_red_mask3
                                   ) >= 3;

        auto prep_branch = [&](const std::array<double, kTileFaces>& th,
                               MarkedWaitPartitionWorkspace& wait_ws,
                               MarkedDoraWorkspace& dora_ws,
                               bool& out_w_ok,
                               bool& out_d_ok) {
            out_w_ok = false;
            out_d_ok = false;
            detail_v8_mwd::DoraScalarForwardExport dora_exp{};
            if (dora_possible) {
                const bool d_prep = dora_ws.prepare_forced_wait_hv_for_mis(
                    marked_aut,
                    fast_dfa,
                    ws.shared_pair_dags,
                    s0_tilted.rc_o,
                    spec.supply.data(),
                    th,
                    g_mask,
                    req_eff,
                    cfg.dora_mult34.data(),
                    cfg.d_meld,
                    eff_red_mask3,
                    s0_tilted.allow_chiitoi,
                    s0_tilted.allow_kokushi,
                    true,
                    0.0
                );
                out_d_ok = d_prep && dora_ws.has_forced_hv_hand() &&
                    std::isfinite(dora_ws.log_z_forced_hv());
                if (d_prep) {
                    dora_exp = dora_ws.export_scalar_forward();
                }
            }
            const bool w_prep = wait_ws.prepare_forced_wait_for_mis(
                marked_aut,
                fast_dfa,
                ws.shared_pair_dags,
                dora_exp.valid ? &dora_exp : nullptr,
                s0_tilted.rc_o,
                spec.supply.data(),
                th,
                g_mask,
                req_eff,
                s0_tilted.allow_chiitoi,
                s0_tilted.allow_kokushi,
                true
            );
            out_w_ok = w_prep && wait_ws.has_forced_hand() && std::isfinite(wait_ws.log_z_forced());
        };

        if (is_two_branch_mix) {
            bool w0_ok = false;
            bool w1_ok = false;
            bool d0_ok = false;
            bool d1_ok = false;
            if (std::isfinite(s0_tilted.mix_b0)) {
                prep_branch(s0_tilted.theta, ws.wait_ws0, ws.dora_ws0, w0_ok, d0_ok);
            }
            if (std::isfinite(s0_tilted.mix_b1)) {
                prep_branch(s0_tilted.theta_tenpai, ws.wait_ws1, ws.dora_ws1, w1_ok, d1_ok);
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
        } else {
            bool w0_ok = false;
            bool d0_ok = false;
            prep_branch(s0_tilted.theta, ws.wait_ws0, ws.dora_ws0, w0_ok, d0_ok);
            const double bias = is_shared_mix ? s0_tilted.mix_b1 : 0.0;
            if (w0_ok) {
                log_z_e = bias + ws.wait_ws0.log_z_forced();
            }
            if (d0_ok) {
                log_z_v = bias + ws.dora_ws0.log_z_forced_hv();
            }
        }
    }

    if (std::isfinite(log_z_e)) {
        p_e = std::exp(log_z_e - log_a0_c);
        if (!std::isfinite(p_e) || p_e < 0.0) {
            p_e = 0.0;
        } else if (p_e > 1.0) {
            p_e = 1.0;
        }
    }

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
    k0 = cfg.k_ordinary;
    k1 = cfg.k_marked_ron;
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

    // Precompute the 3 exact balance-heuristic ratios and logs once per root (in_v implies in_e).
    return true;
}

}  // namespace hydra3::v8_joint_dfa
