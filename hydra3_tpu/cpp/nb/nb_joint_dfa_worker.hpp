#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_dfa_common.hpp"
#include "nb_parse_wtrue.hpp"
#include "v8_joint_dfa_sampler.hpp"

namespace hydra3::tpu_nb {

struct JointDfaWorldsBatchWorker {
    const mahcu::State* roots = nullptr;
    const mahcu::RuleConfig* rules = nullptr;
    const float* b1_ptr = nullptr;
    const float* b2_ptr = nullptr;
    const std::uint8_t* gb_ptr = nullptr;
    const std::uint8_t* w_true_ptr = nullptr;
    std::size_t w_true_width = 0U;
    std::size_t w_true_stride = 0U;
    std::uint8_t* out_worlds = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_log_weight = nullptr;
    double* out_accept_rate = nullptr;
    double* out_w_true_log_w_base = nullptr;
    std::uint8_t* out_w_true_valid = nullptr;
    std::atomic<std::int64_t>* fallback_total = nullptr;
    std::atomic<std::int64_t>* active_modes_total = nullptr;
    std::atomic<std::int64_t>* raw_riichi_invalid_total = nullptr;
    int K = 0;
    std::uint64_t seed = 0ULL;
    float b2_logit_bias = 0.0F;
    bool b2_is_nwm = false;
    double alpha_bag = 0.9785;
    double alpha_tenpai = 0.4271;
    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    JointDfaBatchMode batch_mode = JointDfaBatchMode::kImh;
    int burn_in = 8;
    int n_chains = 16;
    double delta = 0.25;
    bool non_riichi_genbutsu = true;

    void set_seat_theta(
        hydra3::v8_joint_dfa::SeatSpec& seat,
        const double (&base_theta_s)[kJointDfaFaces]
    ) const noexcept {
        const double alpha = seat.tenpai_required ? alpha_tenpai : alpha_bag;
        const auto& beta = seat.tenpai_required ? beta_tenpai : beta_bag;
        for (int f = 0; f < kJointDfaFaces; ++f) {
            const auto fu = static_cast<std::size_t>(f);
            seat.theta[fu] = alpha * base_theta_s[f] + beta[fu];
        }
    }

    hydra3::v8_joint_dfa::JointTableSpec build_unified_a2_spec(
        const std::array<std::uint8_t, kJointDfaFaces>& supply34,
        const int (&rc_o)[kJointDfaOpps],
        const bool (&is_rii)[kJointDfaOpps],
        const double (&p_ten)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback
    ) const {
        hydra3::v8_joint_dfa::JointTableSpec spec{};
        spec.supply = supply34;

        std::array<double, kJointDfaFaces> theta_bag[kJointDfaOpps]{};
        std::array<double, kJointDfaFaces> theta_ten[kJointDfaOpps]{};
        for (int s = 0; s < kJointDfaOpps; ++s) {
            for (int f = 0; f < kJointDfaFaces; ++f) {
                const auto fu = static_cast<std::size_t>(f);
                theta_bag[s][fu] = alpha_bag * base_theta[s][f] + beta_bag[fu];
                theta_ten[s][fu] = alpha_tenpai * base_theta[s][f] + beta_tenpai[fu];
            }
        }

        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            auto& seat = spec.seats[su];
            seat.rc_o = rc_o[s];
            seat.allow_chiitoi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.allow_kokushi = (rc_o[s] == hydra3::v8_joint_dfa::kMaxConcealed);
            seat.mix_shared_theta = false;
            seat.mix_b0 = 0.0;
            seat.mix_b1 = 0.0;

            if (is_rii[s]) {
                seat.tenpai_required = true;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_ten[s];
                seat.genbutsu_mask = meta.genb[s] & kJointDfaMask34;
            } else if (!(p_ten[s] > 1.0e-4)) {
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = false;
                seat.theta = theta_bag[s];
                seat.genbutsu_mask = 0ULL;
            } else {
                // Clamp non-Riichi p_ten strictly below 1 so the A2 bag+tenpai mixture keeps full
                // support over both bag and tenpai hands under one unified partition function.
                const double p_eff = std::min(p_ten[s], 1.0 - 1.0e-4);
                const std::uint64_t nr_gb =
                    non_riichi_genbutsu ? (meta.genb[s] & kJointDfaMask34) : 0ULL;
                seat.tenpai_required = false;
                seat.use_tenpai_mixture = true;
                seat.mix_shared_theta = false;
                seat.theta = theta_bag[s];
                seat.theta_tenpai = theta_ten[s];
                seat.genbutsu_mask = nr_gb;

                auto& calib_ws = tls.ws.seat(0);
                bool calib_ok = calib_ws.prepare(seat, supply34.data(), true);
                if ((!calib_ok || !calib_ws.mix_tenpai_valid()) && seat.genbutsu_mask != 0ULL) {
                    seat.genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    calib_ok = calib_ws.prepare(seat, supply34.data(), true);
                }
                if (calib_ok && calib_ws.mix_bag_valid() && calib_ws.mix_tenpai_valid()) {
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
            }
        }
        return spec;
    }

    bool prepare_plan(
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        ThreadLocalJointDfaState& tls
    ) const {
        const auto order = choose_scarcity_seat_order(spec);
        return hydra3::v8_joint_dfa::prepare_scarcity_plan(
            spec,
            tls.ws,
            tls.plan,
            order,
            delta,
            false
        );
    }

    bool relax_one_step_joint(
        hydra3::v8_joint_dfa::JointTableSpec& spec,
        const bool (&is_rii)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        std::int64_t& loc_fallback,
        bool& riichi_dropped
    ) const noexcept {
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii &&
                    spec.seats[su].genbutsu_mask != 0ULL) {
                    spec.seats[su].genbutsu_mask = 0ULL;
                    ++loc_fallback;
                    return true;
                }
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (spec.seats[su].tenpai_required && is_rii[s] == target_rii) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    set_seat_theta(spec.seats[su], base_theta[s]);
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    return true;
                }
            }
        }
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (spec.seats[su].use_tenpai_mixture) {
                spec.seats[su].use_tenpai_mixture = false;
                spec.seats[su].tenpai_required = false;
                spec.seats[su].genbutsu_mask = 0ULL;
                set_seat_theta(spec.seats[su], base_theta[s]);
                ++loc_fallback;
                return true;
            }
        }
        return false;
    }

    bool prepare_with_relaxation(
        hydra3::v8_joint_dfa::JointTableSpec& spec,
        const bool (&is_rii)[kJointDfaOpps],
        const double (&base_theta)[kJointDfaOpps][kJointDfaFaces],
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback,
        bool& riichi_dropped
    ) const {
        if (prepare_plan(spec, tls)) {
            return true;
        }
        bool relaxed_any = false;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (!spec.seats[su].tenpai_required || spec.seats[su].genbutsu_mask == 0ULL) {
                continue;
            }
            if (!tls.ws.seat(0).prepare(spec.seats[su], spec.supply.data(), true)) {
                spec.seats[su].genbutsu_mask = 0ULL;
                ++loc_fallback;
                relaxed_any = true;
            }
        }
        if (relaxed_any && prepare_plan(spec, tls)) {
            return true;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const bool target_rii = (pass == 1);
            relaxed_any = false;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                if (!spec.seats[su].tenpai_required || is_rii[s] != target_rii) {
                    continue;
                }
                if (!tls.ws.seat(0).prepare(spec.seats[su], spec.supply.data(), true)) {
                    spec.seats[su].tenpai_required = false;
                    spec.seats[su].use_tenpai_mixture = false;
                    spec.seats[su].genbutsu_mask = 0ULL;
                    set_seat_theta(spec.seats[su], base_theta[s]);
                    ++loc_fallback;
                    if (target_rii) {
                        riichi_dropped = true;
                    }
                    relaxed_any = true;
                }
            }
            if (relaxed_any && prepare_plan(spec, tls)) {
                return true;
            }
        }
        while (relax_one_step_joint(spec, is_rii, base_theta, loc_fallback, riichi_dropped)) {
            if (prepare_plan(spec, tls)) {
                return true;
            }
        }
        return false;
    }

    void write_lifted_world(
        int g,
        int world_k,
        const hydra3::v8_joint_dfa::JointWorldSample& sample,
        double log_w,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        std::uint64_t lift_rng
    ) const noexcept {
        static constexpr int kRed5Faces[3] = {4, 13, 22};
        const std::size_t gk = static_cast<std::size_t>(g) * static_cast<std::size_t>(K) +
            static_cast<std::size_t>(world_k);
        std::uint8_t* dst = out_worlds + gk * 148U;

        for (int s = 0; s < kJointDfaOpps; ++s) {
            std::uint8_t* row = dst + static_cast<std::size_t>(s) * 37U;
            std::memcpy(
                row,
                sample.hands[static_cast<std::size_t>(s)].data(),
                static_cast<std::size_t>(kJointDfaFaces)
            );
            row[34] = 0U;
            row[35] = 0U;
            row[36] = 0U;
        }
        std::uint8_t* wall_row = dst + 3U * 37U;
        std::memcpy(wall_row, sample.wall.data(), static_cast<std::size_t>(kJointDfaFaces));
        wall_row[34] = 0U;
        wall_row[35] = 0U;
        wall_row[36] = 0U;

        for (int r = 0; r < 3; ++r) {
            const int f = kRed5Faces[r];
            const int red_idx = 34 + r;
            const int n_red = meta.unseen_37[red_idx];
            for (int copy = 0; copy < n_red; ++copy) {
                double w[4] = {};
                double w_sum = 0.0;
                int fallback_z = -1;
                for (int z = 0; z < 4; ++z) {
                    const std::uint8_t nz = dst[static_cast<std::size_t>(z * 37 + f)];
                    if (nz > 0U) {
                        if (fallback_z < 0) {
                            fallback_z = z;
                        }
                        w[z] = static_cast<double>(nz) * red5_mult[r][z];
                        w_sum += w[z];
                    }
                }
                if (fallback_z < 0) {
                    break;
                }
                int chosen_z = fallback_z;
                if (w_sum > 0.0) {
                    const double u = hydra3::v8_dfa::detail::uniform_unit(lift_rng) * w_sum;
                    double acc = 0.0;
                    for (int z = 0; z < 4; ++z) {
                        if (w[z] <= 0.0) {
                            continue;
                        }
                        acc += w[z];
                        chosen_z = z;
                        if (u < acc) {
                            break;
                        }
                    }
                }
                --dst[static_cast<std::size_t>(chosen_z * 37 + f)];
                ++dst[static_cast<std::size_t>(chosen_z * 37 + red_idx)];
            }
        }
        out_log_weight[gk] = log_w;
        out_valid[gk] = 1U;
    }

    int sample_mode_worlds(
        int g,
        int slot_base,
        int k_m,
        std::uint64_t mode_seed,
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        ThreadLocalJointDfaState& tls,
        double& out_mode_acc
    ) const {
        using hydra3::v8_joint_dfa::JointWorldSample;
        const bool is_seq = (batch_mode == JointDfaBatchMode::kSeq);
        const std::size_t gk0 = static_cast<std::size_t>(g) * static_cast<std::size_t>(K);
        const double init_lw = is_seq ? -std::numeric_limits<double>::infinity() : 0.0;
        for (int j = 0; j < k_m; ++j) {
            const std::size_t gk = gk0 + static_cast<std::size_t>(slot_base + j);
            out_valid[gk] = 0U;
            out_log_weight[gk] = init_lw;
        }
        out_mode_acc = 0.0;

        if (is_seq) {
            std::uint64_t rng = mode_seed;
            int n_ok = 0;
            for (int j = 0; j < k_m; ++j) {
                JointWorldSample sample{};
                if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                        spec,
                        tls.plan,
                        tls.ws,
                        rng,
                        sample
                    ) &&
                    sample.valid) {
                    write_lifted_world(
                        g,
                        slot_base + j,
                        sample,
                        sample.log_weight,
                        meta,
                        red5_mult,
                        derive_joint_lift_seed(mode_seed, j)
                    );
                    ++n_ok;
                }
            }
            out_mode_acc = static_cast<double>(n_ok) / static_cast<double>(k_m);
            return n_ok;
        }

        const int eff_chains = std::min(n_chains, k_m);
        const int base_per_chain = k_m / eff_chains;
        const int extra = k_m % eff_chains;
        constexpr int kMaxInitAttempts = 256;

        std::uint64_t mh_steps = 0ULL;
        std::uint64_t mh_accepted = 0ULL;
        int n_valid = 0;
        int local_slot = 0;
        for (int c = 0; c < eff_chains; ++c) {
            const int count_c = base_per_chain + ((c < extra) ? 1 : 0);
            std::uint64_t rng = derive_joint_chain_seed(mode_seed, c);

            JointWorldSample cur{};
            for (int att = 0; att < kMaxInitAttempts && !cur.valid; ++att) {
                hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
            }
            if (!cur.valid) {
                if (c == 0) {
                    return 0;
                }
                local_slot += count_c;
                continue;
            }

            for (int b = 0; b < burn_in; ++b) {
                hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
            }

            for (int j = 0; j < count_c; ++j) {
                const bool acc = hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    cur
                );
                ++mh_steps;
                if (acc) {
                    ++mh_accepted;
                }
                write_lifted_world(
                    g,
                    slot_base + local_slot + j,
                    cur,
                    0.0,
                    meta,
                    red5_mult,
                    derive_joint_lift_seed(mode_seed, local_slot + j)
                );
                ++n_valid;
            }
            local_slot += count_c;
        }
        out_mode_acc = (mh_steps > 0ULL)
            ? (static_cast<double>(mh_accepted) / static_cast<double>(mh_steps))
            : 0.0;
        return n_valid;
    }

    // Report #6 section 9.3 / Lean Theorems #107/#108: zero-burn-in Besag-Clifford reversible-path
    // IMH anchored at the true unobserved world H*. Draws J uniformly in {0..K} via rejection,
    // runs J reversible IMH steps backward and K-J steps forward from anchor with independent RNG
    // streams, yielding exact conditional uniformity with zero burn-in and log_weight = 0.0.
    void sample_besag_clifford_worlds(
        int g,
        std::uint64_t root_seed,
        const hydra3::v8_joint_dfa::JointTableSpec& spec,
        const hydra3::v8_joint_dfa::JointWorldSample& anchor,
        const hydra3::tpu_host::belief_detail::BeliefGameMeta& meta,
        const double (&red5_mult)[3][4],
        ThreadLocalJointDfaState& tls,
        double& out_acc_rate
    ) const;

    void run_root(
        int g,
        ThreadLocalJointDfaState& tls,
        std::int64_t& loc_fallback,
        std::int64_t& loc_active_modes,
        std::int64_t& loc_raw_riichi_invalid
    ) const;

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        std::int64_t loc_fallback = 0;
        std::int64_t loc_active_modes = 0;
        std::int64_t loc_raw_riichi_invalid = 0;
        for (int g = lo; g < hi; ++g) {
            run_root(g, tls, loc_fallback, loc_active_modes, loc_raw_riichi_invalid);
        }
        fallback_total->fetch_add(loc_fallback, std::memory_order_relaxed);
        active_modes_total->fetch_add(loc_active_modes, std::memory_order_relaxed);
        raw_riichi_invalid_total->fetch_add(loc_raw_riichi_invalid, std::memory_order_relaxed);
    }
};

}  // namespace hydra3::tpu_nb
