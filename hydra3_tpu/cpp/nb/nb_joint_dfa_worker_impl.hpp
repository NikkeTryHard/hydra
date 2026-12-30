#pragma once

#include "nb_joint_dfa_worker.hpp"

namespace hydra3::tpu_nb {

inline void JointDfaWorldsBatchWorker::sample_besag_clifford_worlds(
    int g,
    std::uint64_t root_seed,
    const hydra3::v8_joint_dfa::JointTableSpec& spec,
    const hydra3::v8_joint_dfa::JointWorldSample& anchor,
    const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
    const double (&red5_mult)[3][4],
    ThreadLocalJointDfaState& tls,
    double& out_acc_rate
) const {
    using hydra3::v8_joint_dfa::JointWorldSample;
    const std::uint64_t bound = static_cast<std::uint64_t>(K) + 1ULL;
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() -
        (std::numeric_limits<std::uint64_t>::max() % bound);
    std::uint64_t j_rng = derive_joint_chain_seed(root_seed, 2);
    std::uint64_t r = hydra3::v8_dfa::detail::splitmix64_next(j_rng);
    while (r >= limit) {
        r = hydra3::v8_dfa::detail::splitmix64_next(j_rng);
    }
    const int j_split = static_cast<int>(r % bound);

    std::uint64_t mh_accepted = 0ULL;

    std::uint64_t rng_bwd = derive_joint_chain_seed(root_seed, 0);
    JointWorldSample cur_bwd = anchor;
    for (int s = 0; s < j_split; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                spec,
                tls.plan,
                tls.ws,
                rng_bwd,
                cur_bwd
            )) {
            ++mh_accepted;
        }
        write_lifted_world(
            g,
            s,
            cur_bwd,
            0.0,
            meta,
            red5_mult,
            derive_joint_lift_seed(root_seed, s)
        );
    }

    std::uint64_t rng_fwd = derive_joint_chain_seed(root_seed, 1);
    JointWorldSample cur_fwd = anchor;
    for (int s = j_split; s < K; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                spec,
                tls.plan,
                tls.ws,
                rng_fwd,
                cur_fwd
            )) {
            ++mh_accepted;
        }
        write_lifted_world(
            g,
            s,
            cur_fwd,
            0.0,
            meta,
            red5_mult,
            derive_joint_lift_seed(root_seed, s)
        );
    }

    out_acc_rate = (K > 0) ? (static_cast<double>(mh_accepted) / static_cast<double>(K)) : 0.0;
}

inline void JointDfaWorldsBatchWorker::run_root(
    int g,
    ThreadLocalJointDfaState& tls,
    std::int64_t& loc_fallback,
    std::int64_t& loc_active_modes,
    std::int64_t& loc_raw_riichi_invalid
) const {
    using hydra3::tpu_host::belief_detail::BeliefGameMeta;
    using hydra3::tpu_host::belief_detail::build_belief_game_meta;
    using hydra3::tpu_host::belief_detail::compute_non_riichi_tenpai_prob;
    using hydra3::tpu_host::belief_detail::hoist_belief_game_meta_caches;
    using hydra3::tpu_host::belief_detail::red_slot;
    using hydra3::v8_joint_dfa::JointTableSpec;

    const auto gu = static_cast<std::size_t>(g);
    const float* b1_g = (b1_ptr != nullptr) ? (b1_ptr + gu * 148U) : nullptr;
    const float* b2_g = (b2_ptr != nullptr) ? (b2_ptr + gu * 102U) : nullptr;
    const std::uint8_t* gb_g = (gb_ptr != nullptr) ? (gb_ptr + gu * 102U) : nullptr;

    BeliefGameMeta meta{};
    build_belief_game_meta(roots[gu], *rules, gb_g, nullptr, meta);
    hoist_belief_game_meta_caches(meta, b1_g, b2_g, b2_logit_bias, b2_is_nwm);

    std::array<std::uint8_t, kJointDfaFaces> supply34{};
    for (int f = 0; f < kJointDfaFaces; ++f) {
        const int rf = red_slot(f);
        const int cnt = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
        supply34[static_cast<std::size_t>(f)] = static_cast<std::uint8_t>(std::clamp(cnt, 0, 4));
    }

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

    double base_theta[kJointDfaOpps][kJointDfaFaces] = {};
    double red5_mult[3][4] = {{1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0}};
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
        static constexpr int kRed5Faces[3] = {4, 13, 22};
        for (int r = 0; r < 3; ++r) {
            const int f = kRed5Faces[r];
            for (int z = 0; z < 4; ++z) {
                const float* b1_z = b1_g + static_cast<std::size_t>(z) * 37U;
                const double p_red = std::max(safe_b1(b1_z[34 + r]), 0.0);
                const double p_blk = std::max(safe_b1(b1_z[f]), 1.0e-6);
                red5_mult[r][z] = std::clamp(p_red / p_blk, 0.05, 20.0);
            }
        }
    }

    bool w_true_parse_ok = false;
    std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> h_true_hands{};
    if (w_true_ptr != nullptr) {
        out_w_true_log_w_base[gu] = 0.0;
        out_w_true_valid[gu] = 0U;
        w_true_parse_ok = extract_w_true_34_and_red(
            w_true_ptr + gu * w_true_stride,
            w_true_width,
            meta.unseen_37,
            h_true_hands,
            nullptr
        );
    }

    if (batch_mode == JointDfaBatchMode::kBesagCliffordImh) {
        ++loc_active_modes;
        JointTableSpec spec = build_unified_a2_spec(
            supply34,
            rc_o,
            is_rii,
            p_ten,
            base_theta,
            meta,
            tls,
            loc_fallback
        );
        const std::uint64_t root_seed = derive_joint_root_seed(seed, g);
        bool riichi_dropped = false;
        const bool ok =
            prepare_with_relaxation(spec, is_rii, base_theta, tls, loc_fallback, riichi_dropped);
        if (riichi_dropped) {
            loc_raw_riichi_invalid += static_cast<std::int64_t>(K);
        }
        if (!ok) {
            const std::size_t gk0 = gu * static_cast<std::size_t>(K);
            for (int k = 0; k < K; ++k) {
                const std::size_t gk = gk0 + static_cast<std::size_t>(k);
                out_valid[gk] = 0U;
                out_log_weight[gk] = 0.0;
            }
            if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                out_w_true_valid[gu] = 0U;
                out_w_true_log_w_base[gu] = 0.0;
            }
            out_accept_rate[gu] = 0.0;
            ++loc_fallback;
            return;
        }

        // Evaluate H* on the strictly public spec & plan; NEVER relax spec conditionally on H*.
        hydra3::v8_joint_dfa::JointWorldSample anchor{};
        bool eval_ok = false;
        if (w_true_parse_ok) {
            eval_ok = hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                spec,
                tls.plan,
                h_true_hands,
                tls.ws,
                anchor
            );
        }
        if (eval_ok && anchor.valid && std::isfinite(anchor.log_R) &&
            std::isfinite(anchor.log_weight)) {
            if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                out_w_true_valid[gu] = 1U;
                out_w_true_log_w_base[gu] = anchor.log_weight;
            }
            double bc_acc = 0.0;
            sample_besag_clifford_worlds(g, root_seed, spec, anchor, meta, red5_mult, tls, bc_acc);
            out_accept_rate[gu] = bc_acc;
        } else {
            if (out_w_true_valid != nullptr && out_w_true_log_w_base != nullptr) {
                out_w_true_valid[gu] = 0U;
                out_w_true_log_w_base[gu] = 0.0;
            }
            ++loc_fallback;
            double fb_acc = 0.0;
            (void)sample_mode_worlds(g, 0, K, root_seed, spec, meta, red5_mult, tls, fb_acc);
            out_accept_rate[gu] = fb_acc;
        }
        return;
    }

    if (batch_mode == JointDfaBatchMode::kSeq) {
        ++loc_active_modes;
        JointTableSpec spec = build_unified_a2_spec(
            supply34,
            rc_o,
            is_rii,
            p_ten,
            base_theta,
            meta,
            tls,
            loc_fallback
        );
        const std::uint64_t mode_seed = derive_joint_mode_seed(seed, g, 0);
        bool riichi_dropped = false;
        bool ok =
            prepare_with_relaxation(spec, is_rii, base_theta, tls, loc_fallback, riichi_dropped);
        if (!ok) {
            const std::size_t gk0 = gu * static_cast<std::size_t>(K);
            const double kNegInf = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < K; ++k) {
                const std::size_t gk = gk0 + static_cast<std::size_t>(k);
                out_valid[gk] = 0U;
                out_log_weight[gk] = kNegInf;
            }
        }
        double mode_acc = 0.0;
        int n_valid_mode = 0;
        while (ok) {
            n_valid_mode =
                sample_mode_worlds(g, 0, K, mode_seed, spec, meta, red5_mult, tls, mode_acc);
            if (n_valid_mode > 0) {
                break;
            }
            if (!relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
                break;
            }
            ok = prepare_with_relaxation(
                spec,
                is_rii,
                base_theta,
                tls,
                loc_fallback,
                riichi_dropped
            );
        }
        if (w_true_ptr != nullptr && w_true_parse_ok && ok && n_valid_mode > 0) {
            hydra3::v8_joint_dfa::JointWorldSample w_true_st{};
            if (hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                    spec,
                    tls.plan,
                    h_true_hands,
                    tls.ws,
                    w_true_st
                ) &&
                w_true_st.valid && std::isfinite(w_true_st.log_weight)) {
                out_w_true_log_w_base[gu] = w_true_st.log_weight;
                out_w_true_valid[gu] = 1U;
            }
        }
        if (riichi_dropped) {
            loc_raw_riichi_invalid += static_cast<std::int64_t>(K);
        }
        out_accept_rate[gu] = mode_acc;
        return;
    }

    int k_mode[8] = {};
    allocate_mode_counts(p_ten, meta.riichi_mask, K, k_mode);

    bool best_w_true_valid = false;
    int best_w_true_tenpai_pop = -1;
    int best_w_true_k_m = -1;
    int best_w_true_gb_pop = -1;
    double best_w_true_log_w_base = 0.0;

    double acc_weighted_sum = 0.0;
    int acc_weight_total = 0;
    int slot_base = 0;
    for (int m = 0; m < 8; ++m) {
        const int k_m = k_mode[m];
        if (k_m <= 0) {
            continue;
        }
        ++loc_active_modes;

        JointTableSpec spec{};
        spec.supply = supply34;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const bool tenpai = (((m >> s) & 1) != 0);
            spec.seats[su].rc_o = rc_o[s];
            spec.seats[su].tenpai_required = tenpai;
            spec.seats[su].allow_chiitoi = true;
            spec.seats[su].allow_kokushi = true;
            spec.seats[su].genbutsu_mask = (tenpai && (is_rii[s] || non_riichi_genbutsu))
                ? (meta.genb[s] & kJointDfaMask34)
                : 0ULL;
            set_seat_theta(spec.seats[su], base_theta[s]);
        }

        const std::uint64_t mode_seed = derive_joint_mode_seed(seed, g, m);
        bool riichi_dropped = false;
        bool ok =
            prepare_with_relaxation(spec, is_rii, base_theta, tls, loc_fallback, riichi_dropped);
        double mode_acc = 0.0;
        int n_valid_mode = 0;
        while (ok) {
            n_valid_mode = sample_mode_worlds(
                g,
                slot_base,
                k_m,
                mode_seed,
                spec,
                meta,
                red5_mult,
                tls,
                mode_acc
            );
            if (n_valid_mode > 0) {
                break;
            }
            if (!relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
                break;
            }
            ok = prepare_with_relaxation(
                spec,
                is_rii,
                base_theta,
                tls,
                loc_fallback,
                riichi_dropped
            );
        }
        if (w_true_parse_ok && ok && n_valid_mode > 0) {
            hydra3::v8_joint_dfa::JointWorldSample w_true_st{};
            if (hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(
                    spec,
                    tls.plan,
                    h_true_hands,
                    tls.ws,
                    w_true_st
                ) &&
                w_true_st.valid && std::isfinite(w_true_st.log_weight)) {
                int ten_pop = 0;
                int gb_pop = 0;
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    const auto su = static_cast<std::size_t>(s);
                    if (spec.seats[su].tenpai_required) {
                        ++ten_pop;
                    }
                    gb_pop += std::popcount(spec.seats[su].genbutsu_mask & kJointDfaMask34);
                }
                const bool better = !best_w_true_valid || (ten_pop > best_w_true_tenpai_pop) ||
                    (ten_pop == best_w_true_tenpai_pop &&
                     (k_m > best_w_true_k_m ||
                      (k_m == best_w_true_k_m && gb_pop > best_w_true_gb_pop)));
                if (better) {
                    best_w_true_valid = true;
                    best_w_true_tenpai_pop = ten_pop;
                    best_w_true_k_m = k_m;
                    best_w_true_gb_pop = gb_pop;
                    best_w_true_log_w_base = w_true_st.log_weight;
                }
            }
        }
        if (riichi_dropped) {
            loc_raw_riichi_invalid += static_cast<std::int64_t>(k_m);
        }
        acc_weighted_sum += static_cast<double>(k_m) * mode_acc;
        acc_weight_total += k_m;
        slot_base += k_m;
    }
    if (w_true_ptr != nullptr && best_w_true_valid) {
        out_w_true_log_w_base[gu] = best_w_true_log_w_base;
        out_w_true_valid[gu] = 1U;
    }
    out_accept_rate[gu] =
        (acc_weight_total > 0) ? (acc_weighted_sum / static_cast<double>(acc_weight_total)) : 0.0;
}

}  // namespace hydra3::tpu_nb
