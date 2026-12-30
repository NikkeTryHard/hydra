#pragma once

#include "nb_common.hpp"
#include "nb_dfa_common.hpp"

namespace hydra3::tpu_nb {

enum class ScarcitySampleMode {
    kImh,
    kRej,
    kImhGibbs,
    kSeq,
};

inline ScarcitySampleMode parse_scarcity_mode(const std::string& mode) {
    if (mode == "scarcity_imh") {
        return ScarcitySampleMode::kImh;
    }
    if (mode == "scarcity_rej") {
        return ScarcitySampleMode::kRej;
    }
    if (mode == "scarcity_imh_gibbs") {
        return ScarcitySampleMode::kImhGibbs;
    }
    if (mode == "scarcity_seq") {
        return ScarcitySampleMode::kSeq;
    }
    throw std::invalid_argument(
        "scarcity_sample_3seat_batch: unsupported mode '" + mode +
        "' (expected one of: scarcity_imh, scarcity_rej, scarcity_imh_gibbs, scarcity_seq)"
    );
}

inline void warm_scarcity_dfa_globals(
    int g_count,
    const std::int32_t* rc_o_ptr,
    const std::uint8_t* tenpai_ptr,
    const std::uint64_t* genbutsu_ptr,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool need_half_suit
) {
    bool need_base = false;
    bool need_marked = false;
    for (int g = 0; g < g_count; ++g) {
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t gs =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kJointDfaOpps) +
                static_cast<std::size_t>(s);
            if (tenpai_ptr[gs] == 0U) {
                continue;
            }
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
            const bool marked = (gm != 0ULL) ||
                (rc_o_ptr[gs] == hydra3::v8_joint_dfa::kMaxConcealed &&
                 (!allow_chiitoi || !allow_kokushi));
            if (marked) {
                need_marked = true;
            } else {
                need_base = true;
            }
        }
    }
    if (need_base || need_half_suit) {
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
    }
    if (need_marked) {
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
    }
    if (need_half_suit) {
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
    }
}

inline void warm_pl_dfa_globals(
    int g_count,
    const std::uint8_t* tenpai_ptr,
    const std::uint64_t* genbutsu_ptr,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    bool need_base = false;
    bool need_marked = false;
    for (int g = 0; g < g_count; ++g) {
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t gs =
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kJointDfaOpps) +
                static_cast<std::size_t>(s);
            if (tenpai_ptr[gs] == 0U) {
                continue;
            }
            const std::uint64_t gm =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
            if (gm != 0ULL || !allow_chiitoi || !allow_kokushi) {
                need_marked = true;
            } else {
                need_base = true;
            }
        }
    }
    if (need_base) {
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
    }
    if (need_marked) {
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
    }
}

struct ScarcityBatchWorker {
    const std::uint8_t* supply_ptr = nullptr;
    const std::int32_t* rc_o_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint8_t* tenpai_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    std::uint8_t* out_hands = nullptr;
    std::uint8_t* out_wall = nullptr;
    double* out_log_weight = nullptr;
    std::uint8_t* out_valid = nullptr;
    double* out_accept_rate = nullptr;
    int n_worlds = 0;
    std::uint64_t seed = 0ULL;
    ScarcitySampleMode mode = ScarcitySampleMode::kImh;
    int burn_in = 8;
    int n_chains = 16;
    double delta = 0.05;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;

    void write_world(
        int g,
        int k,
        const hydra3::v8_joint_dfa::JointWorldSample& sample,
        double log_w
    ) const noexcept {
        const std::size_t gk = static_cast<std::size_t>(g) * static_cast<std::size_t>(n_worlds) +
            static_cast<std::size_t>(k);
        std::uint8_t* h_dst =
            out_hands + gk * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            std::memcpy(
                h_dst + static_cast<std::size_t>(s * kJointDfaFaces),
                sample.hands[static_cast<std::size_t>(s)].data(),
                static_cast<std::size_t>(kJointDfaFaces)
            );
        }
        std::memcpy(
            out_wall + gk * static_cast<std::size_t>(kJointDfaFaces),
            sample.wall.data(),
            static_cast<std::size_t>(kJointDfaFaces)
        );
        out_log_weight[gk] = log_w;
        out_valid[gk] = 1U;
    }

    void run_root(int g, ThreadLocalJointDfaState& tls) const {
        using hydra3::v8_joint_dfa::JointTableSpec;
        using hydra3::v8_joint_dfa::JointWorldSample;
        using hydra3::v8_joint_dfa::RejectionSampleResult;
        const std::size_t gu = static_cast<std::size_t>(g);
        const std::size_t ku = static_cast<std::size_t>(n_worlds);
        const std::size_t gk0 = gu * ku;

        if (mode == ScarcitySampleMode::kSeq) {
            for (int k = 0; k < n_worlds; ++k) {
                out_log_weight[gk0 + static_cast<std::size_t>(k)] =
                    -std::numeric_limits<double>::infinity();
            }
        }

        JointTableSpec spec{};
        std::memcpy(
            spec.supply.data(),
            supply_ptr + gu * static_cast<std::size_t>(kJointDfaFaces),
            static_cast<std::size_t>(kJointDfaFaces)
        );
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t gs = gu * static_cast<std::size_t>(kJointDfaOpps) + su;
            spec.seats[su].rc_o = rc_o_ptr[gs];
            std::memcpy(
                spec.seats[su].theta.data(),
                theta_ptr + gs * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            spec.seats[su].tenpai_required = (tenpai_ptr[gs] != 0U);
            spec.seats[su].allow_chiitoi = allow_chiitoi;
            spec.seats[su].allow_kokushi = allow_kokushi;
            spec.seats[su].genbutsu_mask =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
        }

        const std::array<std::uint8_t, kJointDfaOpps> order = choose_scarcity_seat_order(spec);
        const bool need_env = (mode == ScarcitySampleMode::kRej);
        if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(
                spec,
                tls.ws,
                tls.plan,
                order,
                delta,
                need_env
            )) {
            out_accept_rate[gu] = 0.0;
            return;
        }

        const std::uint64_t root_seed = derive_joint_root_seed(seed, g);

        if (mode == ScarcitySampleMode::kSeq) {
            std::uint64_t rng = root_seed;
            int n_ok = 0;
            for (int k = 0; k < n_worlds; ++k) {
                JointWorldSample sample{};
                if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(
                        spec,
                        tls.plan,
                        tls.ws,
                        rng,
                        sample
                    ) &&
                    sample.valid) {
                    write_world(g, k, sample, sample.log_weight);
                    ++n_ok;
                }
            }
            out_accept_rate[gu] = static_cast<double>(n_ok) / static_cast<double>(n_worlds);
            return;
        }

        if (mode == ScarcitySampleMode::kRej) {
            std::uint64_t rng = root_seed;
            std::uint64_t tot_att = 0ULL;
            int n_acc = 0;
            constexpr std::uint64_t kMaxRejAttempts = 100000ULL;
            for (int k = 0; k < n_worlds; ++k) {
                RejectionSampleResult rr{};
                const bool ok = hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                    spec,
                    tls.plan,
                    tls.ws,
                    rng,
                    rr,
                    kMaxRejAttempts
                );
                tot_att += rr.attempts;
                if (ok && rr.accepted && rr.sample.valid) {
                    write_world(g, k, rr.sample, 0.0);
                    ++n_acc;
                } else if (rr.attempts > 0ULL && rr.dead_ends == rr.attempts) {
                    break;
                }
            }
            out_accept_rate[gu] = (tot_att > 0ULL)
                ? (static_cast<double>(n_acc) / static_cast<double>(tot_att))
                : 0.0;
            return;
        }

        const bool with_gibbs = (mode == ScarcitySampleMode::kImhGibbs);
        const int eff_chains = std::min(n_chains, n_worlds);
        const int base_per_chain = n_worlds / eff_chains;
        const int extra = n_worlds % eff_chains;
        constexpr int kMaxInitAttempts = 256;

        std::uint64_t mh_steps = 0ULL;
        std::uint64_t mh_accepted = 0ULL;
        int slot_base = 0;
        for (int c = 0; c < eff_chains; ++c) {
            const int count_c = base_per_chain + ((c < extra) ? 1 : 0);
            std::uint64_t rng = derive_joint_chain_seed(root_seed, c);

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
                slot_base += count_c;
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
                if (with_gibbs) {
                    hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                        spec,
                        b % kJointDfaOpps,
                        tls.ws,
                        rng,
                        cur,
                        nullptr
                    );
                }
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
                if (with_gibbs) {
                    hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                        spec,
                        (burn_in + j) % kJointDfaOpps,
                        tls.ws,
                        rng,
                        cur,
                        nullptr
                    );
                }
                write_world(g, slot_base + j, cur, 0.0);
            }
            slot_base += count_c;
        }
        out_accept_rate[gu] = (mh_steps > 0ULL)
            ? (static_cast<double>(mh_accepted) / static_cast<double>(mh_steps))
            : 0.0;
    }

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        for (int g = lo; g < hi; ++g) {
            run_root(g, tls);
        }
    }
};

struct PseudolikelihoodBatchWorker {
    const std::uint8_t* hands_ptr = nullptr;
    const std::uint8_t* wall_ptr = nullptr;
    const double* theta_ptr = nullptr;
    const std::uint8_t* tenpai_ptr = nullptr;
    const std::uint64_t* genbutsu_ptr = nullptr;
    double* out_nll_pl = nullptr;
    double* out_seat_nll = nullptr;
    double* out_grad_theta = nullptr;
    std::uint8_t* out_valid = nullptr;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;

    void run_table(int g, hydra3::v8_joint_dfa::JointDfaWorkspace& ws) const {
        using hydra3::v8_joint_dfa::JointTableSpec;
        using hydra3::v8_joint_dfa::PseudolikelihoodResult;
        const std::size_t gu = static_cast<std::size_t>(g);
        const double kInf = std::numeric_limits<double>::infinity();

        out_nll_pl[gu] = kInf;
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const std::size_t idx =
                gu * static_cast<std::size_t>(kJointDfaOpps) + static_cast<std::size_t>(s);
            out_seat_nll[idx] = kInf;
        }
        out_valid[gu] = 0U;

        std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps> hands{};
        JointTableSpec spec{};

        const std::uint8_t* h_base =
            hands_ptr + gu * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        const std::uint8_t* w_base = wall_ptr + gu * static_cast<std::size_t>(kJointDfaFaces);

        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const std::size_t gs = gu * static_cast<std::size_t>(kJointDfaOpps) + su;
            int rc_sum = 0;
            for (int f = 0; f < kJointDfaFaces; ++f) {
                const auto fu = static_cast<std::size_t>(f);
                const std::uint8_t c = h_base[static_cast<std::size_t>(s * kJointDfaFaces + f)];
                if (c > 4U) {
                    return;
                }
                hands[su][fu] = c;
                rc_sum += static_cast<int>(c);
            }
            spec.seats[su].rc_o = rc_sum;
            std::memcpy(
                spec.seats[su].theta.data(),
                theta_ptr + gs * static_cast<std::size_t>(kJointDfaFaces),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
            spec.seats[su].tenpai_required = (tenpai_ptr[gs] != 0U);
            spec.seats[su].allow_chiitoi = allow_chiitoi;
            spec.seats[su].allow_kokushi = allow_kokushi;
            spec.seats[su].genbutsu_mask =
                (genbutsu_ptr != nullptr) ? (genbutsu_ptr[gs] & kJointDfaMask34) : 0ULL;
        }

        for (int f = 0; f < kJointDfaFaces; ++f) {
            const auto fu = static_cast<std::size_t>(f);
            const int tot = static_cast<int>(hands[0][fu]) + static_cast<int>(hands[1][fu]) +
                static_cast<int>(hands[2][fu]) + static_cast<int>(w_base[f]);
            if (tot > 4) {
                return;
            }
            spec.supply[fu] = static_cast<std::uint8_t>(tot);
        }

        PseudolikelihoodResult pl{};
        if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, pl) ||
            !pl.valid) {
            return;
        }

        out_nll_pl[gu] = pl.nll_pl;
        double* grad_base =
            out_grad_theta + gu * static_cast<std::size_t>(kJointDfaOpps * kJointDfaFaces);
        for (int s = 0; s < kJointDfaOpps; ++s) {
            const auto su = static_cast<std::size_t>(s);
            out_seat_nll[gu * static_cast<std::size_t>(kJointDfaOpps) + su] = pl.seat_nll[su];
            std::memcpy(
                grad_base + static_cast<std::size_t>(s * kJointDfaFaces),
                pl.grad_theta[su].data(),
                static_cast<std::size_t>(kJointDfaFaces) * sizeof(double)
            );
        }
        out_valid[gu] = 1U;
    }

    void operator()(int lo, int hi) const {
        ThreadLocalJointDfaState& tls = get_tls_joint_dfa_state();
        for (int g = lo; g < hi; ++g) {
            run_table(g, tls.ws);
        }
    }
};

}  // namespace hydra3::tpu_nb
