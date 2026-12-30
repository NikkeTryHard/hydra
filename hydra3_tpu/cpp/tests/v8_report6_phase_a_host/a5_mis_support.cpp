#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool check_mis_sample_conserved_37(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    const DefensiveMisSample& s,
    bool& out_exact_in_e,
    bool& out_exact_in_v
) noexcept {
    // 1. Check 34-face conservation & seat hand sizes + predicates.
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int tot = static_cast<int>(s.hands34[0][f]) + static_cast<int>(s.hands34[1][f]) +
            static_cast<int>(s.hands34[2][f]) + static_cast<int>(s.wall34[f]);
        if (tot != static_cast<int>(spec.supply[fi])) {
            return false;
        }
    }
    for (int i = 0; i < kOpponents; ++i) {
        const SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        int sum = 0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (s.hands34[i][f] > 4U) {
                return false;
            }
            sum += static_cast<int>(s.hands34[i][f]);
        }
        if (sum != sp.rc_o) {
            return false;
        }
        if (!sp.use_tenpai_mixture && sp.tenpai_required) {
            if (!witness.accepts(
                    s.hands34[i],
                    sp.rc_o,
                    sp.genbutsu_mask,
                    sp.allow_chiitoi,
                    sp.allow_kokushi
                )) {
                return false;
            }
        }
    }

    // 2. Check 37-tile consistency with 34-face counts & exact unseen red-5 conservation.
    for (int i = 0; i < kOpponents; ++i) {
        for (int f = 0; f < kTileFaces; ++f) {
            int red_idx = -1;
            if (f == 4) {
                red_idx = 34;
            } else if (f == 13) {
                red_idx = 35;
            } else if (f == 22) {
                red_idx = 36;
            }
            const u8 folded =
                static_cast<u8>(s.hands37[i][f] + ((red_idx >= 0) ? s.hands37[i][red_idx] : 0U));
            if (folded != s.hands34[i][f]) {
                return false;
            }
        }
    }
    for (int f = 0; f < kTileFaces; ++f) {
        int red_idx = -1;
        if (f == 4) {
            red_idx = 34;
        } else if (f == 13) {
            red_idx = 35;
        } else if (f == 22) {
            red_idx = 36;
        }
        const u8 folded = static_cast<u8>(s.wall37[f] + ((red_idx >= 0) ? s.wall37[red_idx] : 0U));
        if (folded != s.wall34[f]) {
            return false;
        }
    }
    for (int m = 0; m < 3; ++m) {
        const int f5 = kRedFace34[m];
        const int r37 = 34 + m;
        const int exp_red = ((((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U) &&
                             (spec.supply[static_cast<std::size_t>(f5)] > 0U))
            ? 1
            : 0;
        const int got_red = static_cast<int>(s.hands37[0][r37]) +
            static_cast<int>(s.hands37[1][r37]) + static_cast<int>(s.hands37[2][r37]) +
            static_cast<int>(s.wall37[r37]);
        if (got_red != exp_red) {
            return false;
        }
        const int exp_black = static_cast<int>(spec.supply[static_cast<std::size_t>(f5)]) - exp_red;
        const int got_black = static_cast<int>(s.hands37[0][f5]) +
            static_cast<int>(s.hands37[1][f5]) + static_cast<int>(s.hands37[2][f5]) +
            static_cast<int>(s.wall37[f5]);
        if (got_black != exp_black) {
            return false;
        }
    }

    // 3. Recompute exact event indicators in_e and in_v for target_seat.
    const int ts = cfg.target_seat;
    const SeatSpec& tsp = spec.seats[static_cast<std::size_t>(ts)];
    out_exact_in_e = witness.accepts(
                         s.hands34[ts],
                         tsp.rc_o,
                         tsp.genbutsu_mask,
                         tsp.allow_chiitoi,
                         tsp.allow_kokushi
                     ) &&
        !witness.accepts(
            s.hands34[ts],
            tsp.rc_o,
            tsp.genbutsu_mask | cfg.req_wait_mask,
            tsp.allow_chiitoi,
            tsp.allow_kokushi
        );
    const u8 ts_rm = static_cast<u8>(
        (s.hands37[ts][34] != 0U ? 1U : 0U) | (s.hands37[ts][35] != 0U ? 2U : 0U) |
        (s.hands37[ts][36] != 0U ? 4U : 0U)
    );
    const int d_ts = hand_dora_37(s.hands34[ts], cfg.dora_mult34.data(), cfg.d_meld, ts_rm);
    out_exact_in_v = out_exact_in_e && (d_ts >= 3);
    return true;
}

void enumerate_3seat_37_integrals(
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const HalfSuitGenbutsuWitness& witness,
    double& out_i_tot,
    double& out_i_e,
    double& out_i_v,
    u64& out_worlds34
) {
    out_i_tot = 0.0;
    out_i_e = 0.0;
    out_i_v = 0.0;
    out_worlds34 = 0ULL;

    struct SeatCand {
        std::array<u8, kTileFaces> h{};
        double log_a = 0.0;
    };

    auto enum_seat_cands = [&](int si, const u8 sup[kTileFaces]) {
        std::vector<SeatCand> out;
        const SeatSpec& sp = spec.seats[static_cast<std::size_t>(si)];
        for_each_hand_on_supply(sup, sp.rc_o, [&](const std::array<u8, kTileFaces>& h) {
            const double la = seat_mixture_log_a(witness, sp, h.data());
            if (std::isfinite(la)) {
                out.push_back(SeatCand{h, la});
            }
        });
        return out;
    };

    const auto c0 = enum_seat_cands(0, spec.supply.data());
    const int ts = cfg.target_seat;
    const SeatSpec& tsp = spec.seats[static_cast<std::size_t>(ts)];

    for (const SeatCand& s0 : c0) {
        std::array<u8, kTileFaces> r1{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - s0.h[fi]);
        }
        const auto c1 = enum_seat_cands(1, r1.data());
        for (const SeatCand& s1 : c1) {
            std::array<u8, kTileFaces> r2{};
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                r2[fi] = static_cast<u8>(r1[fi] - s1.h[fi]);
            }
            const auto c2 = enum_seat_cands(2, r2.data());
            for (const SeatCand& s2 : c2) {
                std::array<u8, kTileFaces> w{};
                double log_mult = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    const u8 cf = spec.supply[fi];
                    w[fi] = static_cast<u8>(r2[fi] - s2.h[fi]);
                    log_mult += detail::kLogFact[cf] - detail::kLogFact[w[fi]] -
                        detail::kLogFact[s0.h[fi]] - detail::kLogFact[s1.h[fi]] -
                        detail::kLogFact[s2.h[fi]];
                }
                const double gamma34 = std::exp(log_mult + s0.log_a + s1.log_a + s2.log_a);
                ++out_worlds34;
                out_i_tot += gamma34;

                const std::array<u8, kTileFaces>& h_ts =
                    (ts == 0) ? s0.h : ((ts == 1) ? s1.h : s2.h);
                const bool in_e = witness.accepts(
                                      h_ts.data(),
                                      tsp.rc_o,
                                      tsp.genbutsu_mask,
                                      tsp.allow_chiitoi,
                                      tsp.allow_kokushi
                                  ) &&
                    !witness.accepts(
                        h_ts.data(),
                        tsp.rc_o,
                        tsp.genbutsu_mask | cfg.req_wait_mask,
                        tsp.allow_chiitoi,
                        tsp.allow_kokushi
                    );
                if (!in_e) {
                    continue;
                }
                out_i_e += gamma34;

                // Exact exchangeable red-5 probability for target_seat across all 3 suits.
                for (u8 rm = 0U; rm < 8U; ++rm) {
                    if ((rm & ~cfg.red_unseen_mask3) != 0U) {
                        continue;
                    }
                    double p_rm = 1.0;
                    for (int m = 0; m < 3; ++m) {
                        const int f5 = kRedFace34[m];
                        const u8 cf5 = spec.supply[static_cast<std::size_t>(f5)];
                        if (((cfg.red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) == 0U ||
                            cf5 == 0U) {
                            continue;
                        }
                        const double p_ts =
                            static_cast<double>(h_ts[static_cast<std::size_t>(f5)]) /
                            static_cast<double>(cf5);
                        const bool has_r = ((rm >> static_cast<unsigned>(m)) & 1U) != 0U;
                        p_rm *= has_r ? p_ts : (1.0 - p_ts);
                    }
                    if (p_rm <= 0.0) {
                        continue;
                    }
                    if (hand_dora_37(h_ts.data(), cfg.dora_mult34.data(), cfg.d_meld, rm) >= 3) {
                        out_i_v += gamma34 * p_rm;
                    }
                }
            }
        }
    }
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
