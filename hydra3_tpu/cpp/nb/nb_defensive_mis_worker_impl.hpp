#pragma once

#include "nb_defensive_mis_worker.hpp"

namespace hydra3::tpu_nb {

inline void DefensiveMisWorldsBatchWorker::run_root(
    int g,
    ThreadLocalDefensiveMisState& tls,
    const hydra3::v8_dfa::UnifiedTenpaiAutomaton& fast_dfa,
    const hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton& marked_aut,
    std::int64_t& loc_dead_ends,
    std::int64_t& loc_fallback,
    std::int64_t& loc_raw_riichi_invalid
) const {
    using hydra3::tpu_host::belief_detail::BeliefGameMeta;
    using hydra3::tpu_host::belief_detail::build_belief_game_meta;
    using hydra3::tpu_host::belief_detail::compute_non_riichi_tenpai_prob;
    using hydra3::tpu_host::belief_detail::hoist_belief_game_meta_caches;
    using hydra3::tpu_host::belief_detail::red_slot;
    using hydra3::v8_joint_dfa::DefensiveMisBatchSummary;
    using hydra3::v8_joint_dfa::DefensiveMisConfig;
    using hydra3::v8_joint_dfa::DefensiveMisSample;
    using hydra3::v8_joint_dfa::Joint3SeatSpec;

    const auto gu = static_cast<std::size_t>(g);
    const auto ku = static_cast<std::size_t>(K);
    const std::size_t gk0 = gu * ku;
    const double kNegInf = -std::numeric_limits<double>::infinity();

    out_p_e[gu] = 0.0;
    out_p_v[gu] = 0.0;
    out_eff_g_mask[gu] = 0ULL;
    out_lam[gu * 3U + 0U] = 0.0;
    out_lam[gu * 3U + 1U] = 0.0;
    out_lam[gu * 3U + 2U] = 0.0;
    if (w_true_ptr != nullptr) {
        out_w_true_log_w_base[gu] = 0.0;
        out_w_true_log_w_mis[gu] = 0.0;
        out_w_true_valid[gu] = 0U;
        out_w_true_in_e[gu] = 0U;
        out_w_true_in_v[gu] = 0U;
    }
    for (int k = 0; k < K; ++k) {
        const std::size_t gk = gk0 + static_cast<std::size_t>(k);
        out_valid[gk] = 0U;
        out_log_w_mis[gk] = kNegInf;
        out_log_w_base[gk] = kNegInf;
        out_branch_id[gk] = 0U;
        out_in_e[gk] = 0U;
        out_in_v[gk] = 0U;
    }

    const mahcu::State& root = roots[gu];
    const float* b1_g = (b1_ptr != nullptr) ? (b1_ptr + gu * 148U) : nullptr;
    const float* b2_g = (b2_ptr != nullptr) ? (b2_ptr + gu * 102U) : nullptr;
    const std::uint8_t* gb_g = (gb_ptr != nullptr) ? (gb_ptr + gu * 102U) : nullptr;

    BeliefGameMeta meta{};
    build_belief_game_meta(root, *rules, gb_g, nullptr, meta);
    hoist_belief_game_meta_caches(meta, b1_g, b2_g, b2_logit_bias, b2_is_nwm);

    std::array<std::uint8_t, kJointDfaFaces> supply34{};
    for (int f = 0; f < kJointDfaFaces; ++f) {
        const int rf = red_slot(f);
        const int cnt = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
        supply34[static_cast<std::size_t>(f)] = static_cast<std::uint8_t>(std::clamp(cnt, 0, 4));
    }

    // Public omote dora multipliers, exposed meld dora per opponent, and unseen red-5 mask.
    const int n_dora = mahcu::revealed_omote_dora_count(
        static_cast<int>(root.round.n_kan_doras),
        rules->enable_kan_dora
    );
    std::array<std::uint8_t, kJointDfaFaces> dora_mult34{};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(root.round.dora_indicators[d]);
        if (di >= 0 && di < mahcu::kTileTypesWithRed) {
            const int df = mahcu::dora_of_indicator(mahcu::to_tile_type(di));
            ++dora_mult34[static_cast<std::size_t>(df)];
        }
    }
    const int hero = static_cast<int>(root.current_player) & 3;
    const bool use_red = rules->use_red_fives;
    std::uint8_t opp_d_meld[kJointDfaOpps] = {};
    for (int s = 0; s < kJointDfaOpps; ++s) {
        const int op = (hero + 1 + s) & 3;
        const int op_mc =
            std::min<int>(static_cast<int>(root.players.meld_counts[op]), mahcu::kMaxMelds);
        int meld_dora = 0;
        for (int m = 0; m < op_mc; ++m) {
            const mahcu::u16 mw = root.players.melds[op][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int tf = mahcu::meld_target_type(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int lo =
                    mahcu::clamp_int(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                meld_dora += static_cast<int>(dora_mult34[static_cast<std::size_t>(lo)]) +
                    static_cast<int>(dora_mult34[static_cast<std::size_t>(lo + 1)]) +
                    static_cast<int>(dora_mult34[static_cast<std::size_t>(lo + 2)]);
            } else if (tf >= 0 && tf < mahcu::kTileTypes) {
                const int mult = mahcu::meld_is_kan(mw) ? 4 : 3;
                meld_dora += mult * static_cast<int>(dora_mult34[static_cast<std::size_t>(tf)]);
            }
            if (use_red && mahcu::meld_contains_red(mw)) {
                ++meld_dora;
            }
        }
        opp_d_meld[s] = static_cast<std::uint8_t>(std::clamp(meld_dora, 0, 255));
    }

    std::uint8_t red_unseen_mask3 = 0U;
    if (use_red) {
        for (int m = 0; m < 3; ++m) {
            if (meta.unseen_37[34 + m] > 0) {
                red_unseen_mask3 =
                    static_cast<std::uint8_t>(red_unseen_mask3 | (1U << static_cast<unsigned>(m)));
            }
        }
    }

    const std::uint64_t req_wait_mask =
        (req_masks_ptr != nullptr) ? (req_masks_ptr[gu] & kJointDfaMask34) : 0ULL;

    int rc_o[kJointDfaOpps] = {};
    bool is_rii[kJointDfaOpps] = {};
    double p_ten[kJointDfaOpps] = {};
    for (int s = 0; s < kJointDfaOpps; ++s) {
        int rc = meta.zone_sz[s];
        if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc)) {
            rc = 13 - 3 * std::clamp(meta.opp_melds[s], 0, 4);
        }
        rc_o[s] = rc;
        is_rii[s] = (((meta.riichi_mask >> s) & 1) != 0);
        if (is_rii[s]) {
            p_ten[s] = 1.0;
        } else if (b2_is_nwm) {
            p_ten[s] = std::clamp(static_cast<double>(meta.p_b2_tenpai[s]), 0.0, 1.0);
        } else {
            const float pt = compute_non_riichi_tenpai_prob(
                meta.opp_melds[s],
                meta.opp_disc_cnt[s],
                meta.p_b2_tenpai[s],
                false
            );
            p_ten[s] = std::clamp(static_cast<double>(pt), 0.0, 1.0);
        }
    }

    // Public-only target_seat selection (tie-break lowest seat index).
    int target_seat = 0;
    double best_score = kNegInf;
    for (int s = 0; s < kJointDfaOpps; ++s) {
        double score_s = p_ten[s];
        if (is_rii[s]) {
            score_s += 0.5;
        }
        if (b2_g != nullptr && req_wait_mask != 0ULL) {
            const float* b2_row = b2_g + static_cast<std::size_t>(s) * 34U;
            double sum_a = 0.0;
            std::uint64_t bits = req_wait_mask;
            while (bits != 0ULL) {
                const int f = std::countr_zero(bits);
                bits &= bits - 1ULL;
                const float v = b2_row[f];
                if (std::isfinite(v) && v > 0.0F) {
                    sum_a += static_cast<double>(v);
                }
            }
            score_s += 0.25 * sum_a;
        }
        if (score_s > best_score) {
            best_score = score_s;
            target_seat = s;
        }
    }
    out_target_seat[gu] = static_cast<std::int32_t>(target_seat);

    // Gauge-invariant 34-face B1 log-odds matching sample_joint_dfa_worlds_batch.
    double base_theta[kJointDfaOpps][kJointDfaFaces] = {};
    if (b1_g != nullptr) {
        auto safe_b1 = [](float v) noexcept -> double {
            return std::isfinite(v) ? static_cast<double>(v) : 0.0;
        };
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (supply34[static_cast<std::size_t>(f)] == 0U) {
                continue;
            }
            const int rf = red_slot(f);
            const double cb = static_cast<double>(meta.unseen_37[f]);
            const double cr = (rf >= 0) ? static_cast<double>(meta.unseen_37[rf]) : 0.0;
            const double tot = cb + cr;
            double p34[4] = {};
            for (int z = 0; z < 4; ++z) {
                const float* b1_z = b1_g + static_cast<std::size_t>(z) * 37U;
                double pf = safe_b1(b1_z[f]);
                if (rf >= 0) {
                    pf = (tot > 0.0) ? ((cb * safe_b1(b1_z[f]) + cr * safe_b1(b1_z[rf])) / tot)
                                     : 0.25;
                }
                p34[z] = std::clamp(pf, 1.0e-6, 1.0);
            }
            for (int s = 0; s < kJointDfaOpps; ++s) {
                base_theta[s][f] = std::clamp(std::log(p34[s] / p34[3]), -12.0, 12.0);
            }
        }
    }

    std::array<double, kJointDfaFaces> theta_bag[kJointDfaOpps]{};
    std::array<double, kJointDfaFaces> theta_ten[kJointDfaOpps]{};
    for (int s = 0; s < kJointDfaOpps; ++s) {
        for (int f = 0; f < kJointDfaFaces; ++f) {
            const auto fu = static_cast<std::size_t>(f);
            theta_bag[s][fu] = alpha_bag * base_theta[s][f] + beta_bag[fu];
            theta_ten[s][fu] = alpha_tenpai * base_theta[s][f] + beta_tenpai[fu];
        }
    }

    Joint3SeatSpec spec{};
    spec.supply = supply34;
    for (int s = 0; s < kJointDfaOpps; ++s) {
        const auto su = static_cast<std::size_t>(s);
        auto& seat = spec.seats[su];
        seat.rc_o = rc_o[s];
        seat.allow_chiitoi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
        seat.allow_kokushi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
        seat.mix_shared_theta = false;
        seat.mix_b0 = 0.0;
        seat.mix_b1 = 0.0;

        const std::uint64_t nr_gb = non_riichi_genbutsu ? (meta.genb[s] & kJointDfaMask34) : 0ULL;
        if (is_rii[s]) {
            seat.tenpai_required = true;
            seat.use_tenpai_mixture = false;
            seat.theta = theta_ten[s];
            seat.genbutsu_mask = meta.genb[s] & kJointDfaMask34;
        } else if (use_a2_mixture && p_ten[s] > 1.0e-4) {
            // Clamp non-Riichi p_ten strictly below 1 so the A2 bag+tenpai mixture keeps full
            // support over both bag and tenpai hands under one unified partition function.
            const double p_eff = std::min(p_ten[s], 1.0 - 1.0e-4);
            seat.tenpai_required = false;
            seat.use_tenpai_mixture = true;
            seat.mix_shared_theta = false;
            seat.theta = theta_bag[s];
            seat.theta_tenpai = theta_ten[s];
            seat.genbutsu_mask = nr_gb;

            // Calibrate (mix_b0, mix_b1) so conditional tenpai branch mass matches p_eff.
            auto& calib_ws = tls.mis_ws.joint_ws.seat(0);
            bool prep_ok =
                calib_ws.prepare_with_automata(fast_dfa, marked_aut, seat, supply34.data(), true);
            if ((!prep_ok || !calib_ws.mix_tenpai_valid()) && seat.genbutsu_mask != 0ULL) {
                seat.genbutsu_mask = 0ULL;
                ++loc_fallback;
                prep_ok =
                    calib_ws
                        .prepare_with_automata(fast_dfa, marked_aut, seat, supply34.data(), true);
            }
            if (prep_ok && calib_ws.mix_bag_valid() && calib_ws.mix_tenpai_valid()) {
                const double log_z_bag = calib_ws.mix_log_z_bag();
                const double log_z_ten = calib_ws.mix_log_z_tenpai();
                if (std::isfinite(log_z_bag) && std::isfinite(log_z_ten)) {
                    seat.mix_b0 = 0.0;
                    seat.mix_b1 = std::clamp(
                        std::log(p_eff / (1.0 - p_eff)) + (log_z_bag - log_z_ten),
                        -40.0,
                        40.0
                    );
                } else {
                    seat.use_tenpai_mixture = false;
                    seat.tenpai_required = false;
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                }
            } else {
                seat.use_tenpai_mixture = false;
                seat.tenpai_required = false;
                seat.genbutsu_mask = 0ULL;
                ++loc_fallback;
            }
        } else if (!use_a2_mixture && p_ten[s] >= 1.0 - 1.0e-4) {
            seat.tenpai_required = true;
            seat.use_tenpai_mixture = false;
            seat.theta = theta_ten[s];
            seat.genbutsu_mask = nr_gb;
        } else {
            seat.tenpai_required = false;
            seat.use_tenpai_mixture = false;
            seat.theta = theta_bag[s];
            seat.genbutsu_mask = 0ULL;
        }
    }

    DefensiveMisConfig cfg{};
    cfg.target_seat = target_seat;
    cfg.req_wait_mask = req_wait_mask;
    cfg.dora_mult34 = dora_mult34;
    cfg.d_meld = opp_d_meld[target_seat];
    cfg.red_unseen_mask3 = red_unseen_mask3;
    cfg.k_ordinary = k_ordinary;
    cfg.k_marked_ron = k_marked_ron;
    cfg.k_marked_hv = k_marked_hv;
    cfg.scarcity_delta = scarcity_delta;

    DefensiveMisBatchSummary summary{};
    auto try_sample = [&]() -> bool {
        std::uint64_t rng =
            (root_seeds_ptr != nullptr) ? root_seeds_ptr[gu] : derive_joint_root_seed(seed, g);
        return hydra3::v8_joint_dfa::sample_3seat_defensive_mis_batch(
                   fast_dfa,
                   marked_aut,
                   spec,
                   cfg,
                   tls.mis_ws,
                   rng,
                   tls.samples,
                   summary
               ) &&
            summary.ok;
    };

    bool riichi_dropped = false;
    bool ok = try_sample();
    if (!ok) {
        bool relaxed_any = false;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (!spec.seats[su].tenpai_required || spec.seats[su].genbutsu_mask == 0ULL) {
                continue;
            }
            if (!tls.mis_ws.joint_ws.seat(0).prepare_with_automata(
                    fast_dfa,
                    marked_aut,
                    spec.seats[su],
                    spec.supply.data(),
                    true
                )) {
                spec.seats[su].genbutsu_mask = 0ULL;
                ++loc_fallback;
                relaxed_any = true;
            }
        }
        if (relaxed_any) {
            ok = try_sample();
        }
        for (int pass = 0; !ok && pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            relaxed_any = false;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (!spec.seats[su].tenpai_required || is_rii[s] != target_rii) {
                    continue;
                }
                if (!tls.mis_ws.joint_ws.seat(0).prepare_with_automata(
                        fast_dfa,
                        marked_aut,
                        spec.seats[su],
                        spec.supply.data(),
                        true
                    )) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    spec.seats[su].theta = theta_bag[s];
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    relaxed_any = true;
                }
            }
            if (relaxed_any) {
                ok = try_sample();
            }
        }
        while (!ok && relax_one_step_mis(spec, is_rii, theta_bag, loc_fallback, riichi_dropped)) {
            ok = try_sample();
        }
    }
    if (riichi_dropped) {
        ++loc_raw_riichi_invalid;
    }
    if (!ok) {
        loc_dead_ends += static_cast<std::int64_t>(K);
        return;
    }

    out_p_e[gu] = summary.p_e;
    out_p_v[gu] = summary.p_v;
    out_eff_g_mask[gu] = summary.eff_g_mask;
    out_lam[gu * 3U + 0U] = summary.lam[0];
    out_lam[gu * 3U + 1U] = summary.lam[1];
    out_lam[gu * 3U + 2U] = summary.lam[2];
    loc_dead_ends += static_cast<std::int64_t>(summary.dead_end_count);

    const int n_out = std::min(K, static_cast<int>(tls.samples.size()));
    for (int k = 0; k < n_out; ++k) {
        const DefensiveMisSample& samp = tls.samples[static_cast<std::size_t>(k)];
        const std::size_t gk = gk0 + static_cast<std::size_t>(k);
        out_branch_id[gk] = samp.branch_id;
        if (!samp.valid) {
            continue;
        }
        std::uint8_t* dst = out_worlds + gk * 148U;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            std::memcpy(dst + static_cast<std::size_t>(s) * 37U, samp.hands37[s], 37U);
        }
        std::memcpy(dst + 3U * 37U, samp.wall37, 37U);
        out_valid[gk] = 1U;
        out_log_w_mis[gk] = samp.log_w_mis;
        out_log_w_base[gk] = samp.log_w_base;
        out_in_e[gk] = samp.in_e ? 1U : 0U;
        out_in_v[gk] = samp.in_v ? 1U : 0U;
    }

    if (w_true_ptr != nullptr) {
        std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> h_true_hands{};
        std::uint8_t red_cnt[kJointDfaOpps][3] = {};
        const bool has_red = (w_true_width == 37U);
        if (extract_w_true_34_and_red(
                w_true_ptr + gu * w_true_stride,
                w_true_width,
                meta.unseen_37,
                h_true_hands,
                has_red ? red_cnt : nullptr
            )) {
            std::uint8_t h_opp34[kJointDfaOpps][kJointDfaFaces] = {};
            for (int s = 0; s < kJointDfaOpps; ++s) {
                std::memcpy(
                    h_opp34[s],
                    h_true_hands[static_cast<std::size_t>(s)].data(),
                    static_cast<std::size_t>(kJointDfaFaces)
                );
            }
            hydra3::v8_joint_dfa::DefensiveMisWorldEval eval_res{};
            if (hydra3::v8_joint_dfa::eval_3seat_defensive_mis_world(
                    fast_dfa,
                    marked_aut,
                    spec,
                    cfg,
                    summary,
                    h_opp34,
                    has_red ? red_cnt : nullptr,
                    tls.mis_ws,
                    eval_res
                ) &&
                eval_res.valid) {
                out_w_true_log_w_base[gu] = eval_res.log_w_base;
                out_w_true_log_w_mis[gu] = eval_res.log_w_mis;
                out_w_true_valid[gu] = 1U;
                out_w_true_in_e[gu] = eval_res.in_e ? 1U : 0U;
                out_w_true_in_v[gu] = eval_res.in_v ? 1U : 0U;
            }
        }
    }
}

}  // namespace hydra3::tpu_nb
