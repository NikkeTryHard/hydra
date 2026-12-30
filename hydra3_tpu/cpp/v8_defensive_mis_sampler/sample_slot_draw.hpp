#pragma once

#include "sample_work.hpp"

namespace hydra3::v8_joint_dfa {

HYDRA3_TPU_ALWAYS_INLINE bool SampleSeatDefensiveMisWork::stage2() {
    const double r00 = out_summary.lam[0];
    const double r10 = r00 + ((out_summary.lam[1] > 0.0) ? (out_summary.lam[1] / p_e) : 0.0);
    const double r11 = r10 + ((out_summary.lam[2] > 0.0) ? (out_summary.lam[2] / p_v) : 0.0);
    const double log_r00 = (r00 > 0.0 && std::isfinite(r00)) ? std::log(r00) : detail::kNegInf;
    const double log_r10 = (r10 > 0.0 && std::isfinite(r10)) ? std::log(r10) : detail::kNegInf;
    const double log_r11 = (r11 > 0.0 && std::isfinite(r11)) ? std::log(r11) : detail::kNegInf;
    const bool s0_always_in_g = !s0_tilted.use_tenpai_mixture && s0_tilted.tenpai_required;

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
        // Reuses root-level prefix/full-suit DP caches whenever residual supply faces match root.
        if (!ws.joint_ws.seat(1).prepare_with_root_cache(
                fast_dfa,
                marked_aut,
                ws.scarcity_plan.seat1_tilted,
                r1.data(),
                true,
                ws.seat1_root_cache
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

        if (!ws.joint_ws.seat(2).prepare_with_root_cache(
                fast_dfa,
                marked_aut,
                ws.scarcity_plan.seat2_orig,
                r2.data(),
                true,
                ws.seat2_root_cache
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
        bool in_e = false;
        bool in_v = false;
        if (branch_id == 2U) {
            in_e = true;
            in_v = true;
            assert(
                req_eff != 0ULL &&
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
                ) &&
                dora_count_37(samp.hands37[u0], cfg.dora_mult34, cfg.d_meld, eff_red_mask3) >= 3
            );
        } else if (branch_id == 1U) {
            in_e = true;
            assert(
                req_eff != 0ULL &&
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
                )
            );
            in_v =
                (dora_count_37(samp.hands37[u0], cfg.dora_mult34, cfg.d_meld, eff_red_mask3) >= 3);
        } else if (req_eff != 0ULL) {
            if (s0_always_in_g) {
                assert(
                    HalfSuitGenbutsuWitness::global().accepts(
                        h0,
                        s0_tilted.rc_o,
                        g_mask,
                        s0_tilted.allow_chiitoi,
                        s0_tilted.allow_kokushi
                    )
                );
                in_e = !HalfSuitGenbutsuWitness::global().accepts(
                    h0,
                    s0_tilted.rc_o,
                    g_mask | req_eff,
                    s0_tilted.allow_chiitoi,
                    s0_tilted.allow_kokushi
                );
            } else {
                in_e = HalfSuitGenbutsuWitness::global().accepts(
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
            }
            in_v = in_e &&
                (dora_count_37(samp.hands37[u0], cfg.dora_mult34, cfg.d_meld, eff_red_mask3) >= 3);
        }

        const double log_r_suffix = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
        const double log_w_base = log_a0_c + log_r_suffix;
        const double ratio = in_v ? r11 : (in_e ? r10 : r00);
        const double log_ratio = in_v ? log_r11 : (in_e ? log_r10 : log_r00);
        if (!(ratio > 0.0) || !std::isfinite(ratio) || !std::isfinite(log_ratio) ||
            !std::isfinite(log_w_base)) {
            ++out_summary.dead_end_count;
            continue;
        }

        samp.in_e = in_e;
        samp.in_v = in_v;
        samp.log_w_base = log_w_base;
        samp.ratio_rmix_over_r0 = ratio;
        samp.log_w_mis = log_w_base - log_ratio;
        samp.valid = true;
        ++out_summary.valid_count;
    }

    out_summary.ok = true;
    return true;
}

}  // namespace hydra3::v8_joint_dfa
