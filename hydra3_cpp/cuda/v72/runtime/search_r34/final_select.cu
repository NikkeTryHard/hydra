#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

V72SearchR34Result SearchR34Run::finalize_selection() {
    // 7. Final God-Equation policy STRICTLY over surviving halving candidates `surv`!
    //    Eliminated / unrolled actions NEVER resurrect with stale Rung-3 scores!
    std::vector<std::uint8_t> in_surv(static_cast<Sz>(A), 0U);
    for (int idx : surv) {
        in_surv[static_cast<Sz>(idx)] = 1U;
    }
    float mx_s = -1.0e30F;
    int best_i = surv[0];
    for (int idx : surv) {
        const float sc =
            use_tau ? (log_pi[static_cast<Sz>(idx)] + res.q_r4[idx] * inv_eff_tau) : res.q_r4[idx];
        if (sc > mx_s) {
            mx_s = sc;
            best_i = idx;
        }
    }
    const int pre_guard_best_i = best_i;
    float sm_s = 0.0F;
    for (int i = 0; i < A; ++i) {
        res.base.q_bar[i] = res.q_r4[i];
        if (in_surv[static_cast<Sz>(i)] == 0U) {
            res.base.sigma_star[i] = 0.0F;
            continue;
        }
        const float sc = use_tau ? (log_pi[static_cast<Sz>(i)] + res.q_r4[i] * inv_eff_tau)
                                 : (res.q_r4[i] * 100.0F);
        const float m_use = use_tau ? mx_s : (mx_s * 100.0F);
        res.base.sigma_star[i] = std::exp(std::max(-60.0F, sc - m_use));
        sm_s += res.base.sigma_star[i];
    }
    for (int idx : surv) {
        res.base.sigma_star[idx] /= std::max(sm_s, 1.0e-30F);
    }
    // 7b. Optional Independent Confirmation Batch + Paired Student-t LCB
    //     Eliminates post-selection bias whenever best_i != prior_best (Frontier §1.3)!
    const int hi_kc = std::min(max_worlds_, max_roll_lanes_ / 2);
    if (cfg.confirm_worlds > 0 && best_i != prior_best && hi_kc >= 2) {
        const int Kc = std::clamp(cfg.confirm_worlds, std::min(4, hi_kc), hi_kc);
        V72SearchConfig cbc{
            base_mode,
            Kc,
            cfg.tau,
            cfg.beta,
            cfg.world_temp,
            cfg.rng_seed ^ static_cast<U64>(0xC0AF123456789ABULL),
            payoff_vec
        };
        // Confirmation sampling only consumes last_worlds_dev() / last_world_valid_dev() /
        // riichi_invalid_worlds; sample_worlds_only skips world injection, descriptor tiling,
        // PrivQCritic forward, and GodEq reduction completely.
        V72SearchStateInput c_st = st_in;
        c_st.legal_count = 1;
        c_st.eq_logits_opt = nullptr;
        const int confirm_riichi_invalid =
            base_.sample_worlds_only(actor, bnet_opt, c_st, cbc, stream);
        int Kc_eff = (confirm_riichi_invalid >= Kc) ? 0 : Kc;
        const int* d_cperm = nullptr;
        std::vector<int> c_valid;
        if (Kc_eff > 0 && confirm_riichi_invalid > 0 && base_.last_world_valid_dev() != nullptr) {
            ck(cudaMemcpyAsync(
                   h_world_valid_pin_,
                   base_.last_world_valid_dev(),
                   static_cast<Sz>(Kc) * sizeof(std::uint8_t),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 confirm wvalid d2h");
            ck(cudaStreamSynchronize(stream), "r4 confirm wvalid sync");
            c_valid.reserve(static_cast<Sz>(Kc));
            for (int k = 0; k < Kc; ++k) {
                if (h_world_valid_pin_[k] != 0U) {
                    c_valid.push_back(k);
                }
            }
            if (c_valid.empty()) {
                Kc_eff = 0;
            } else if (static_cast<int>(c_valid.size()) < Kc) {
                Kc_eff = static_cast<int>(c_valid.size());
                ck(cudaMemcpyAsync(
                       d_world_perm_,
                       c_valid.data(),
                       static_cast<Sz>(Kc_eff) * sizeof(int),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "r4 confirm wperm h2d");
                d_cperm = d_world_perm_;
            }
        }
        if (Kc_eff < 2) {
            // Abort confirmation rollout cleanly when < 2 valid confirmation worlds survive hard
            // declared-Riichi tenpai validation (avoids invalid Riichi rollouts and 1-world zero-SE
            // SPARTA confirmation overrides).
            res.confirm_eb_lower = 0.0F;
            res.confirm_worlds_run = 0;
            if (cfg.use_sparta_guard) {
                best_i = prior_best;
            }
        } else {
            v72_r3_unpack_bnet_worlds_kernel<<<
                static_cast<unsigned int>(Kc_eff),
                128U,
                0U,
                stream>>>(
                {base_.last_worlds_dev(),
                 d_cperm,
                 d_opp_hands_,
                 d_opp_aka_,
                 d_wall_bag_,
                 d_wall_aka_,
                 d_world_seeds_,
                 Kc_eff,
                 cfg.rng_seed ^ static_cast<U64>(0xBEEF72009911ULL)}
            );
            batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, Kc_eff, stream);
            mahcu::BeliefWorldInjectViews civ = iv;
            civ.num_worlds = Kc_eff;
            batch_worlds_->inject_belief_worlds_async(civ, stream);

            const std::vector<int> pair_cands = {best_i, prior_best};
            run_rollout_wave(
                pair_cands,
                0,
                Kc_eff,
                res.best_continuation_policy,
                c_valid.empty() ? nullptr : c_valid.data()
            );
            const double prior_delta = use_tau
                ? (static_cast<double>(eff_tb) *
                   (static_cast<double>(log_pi[static_cast<Sz>(best_i)]) -
                    static_cast<double>(log_pi[static_cast<Sz>(prior_best)])))
                : 0.0;
            std::vector<double> c_diffs(static_cast<Sz>(Kc_eff), 0.0);
            double c_mean = 0.0;
            for (int k = 0; k < Kc_eff; ++k) {
                double u_best = static_cast<double>(h_leaf_util_pin_[k]);
                double u_prior = static_cast<double>(h_leaf_util_pin_[Kc_eff + k]);
                if (is_oorasu && !cfg.ataraxos_core) {
                    u_best = 0.5 * u_best + 0.5 * static_cast<double>(res.q_r3[best_i]);
                    u_prior = 0.5 * u_prior + 0.5 * static_cast<double>(res.q_r3[prior_best]);
                }
                c_diffs[static_cast<Sz>(k)] = prior_delta + (u_best - u_prior);
                c_mean += c_diffs[static_cast<Sz>(k)];
            }
            c_mean /= static_cast<double>(Kc_eff);
            double c_ss = 0.0;
            for (int k = 0; k < Kc_eff; ++k) {
                const double df = c_diffs[static_cast<Sz>(k)] - c_mean;
                c_ss += df * df;
            }
            const double c_se = std::sqrt(
                c_ss / (static_cast<double>(Kc_eff) * static_cast<double>(std::max(1, Kc_eff - 1)))
            );
            // Paired one-sided Student-t confirmation LCB on independent fresh worlds Kc_eff
            // (Cornish-Fisher expansion of t_{1-alpha, df} matching one-sided normal quantile
            // z_base).
            const double z_base = std::max(1.645, static_cast<double>(cfg.sparta_z));
            const double df = static_cast<double>(std::max(1, Kc_eff - 1));
            const double z2 = z_base * z_base;
            const double z3 = z2 * z_base;
            const double z5 = z3 * z2;
            const double t_crit = z_base + (z3 + z_base) / (4.0 * df) +
                (5.0 * z5 + 16.0 * z3 + 3.0 * z_base) / (96.0 * df * df);
            const double confirm_lcb = c_mean - t_crit * c_se;
            res.confirm_eb_lower = static_cast<float>(confirm_lcb);
            res.confirm_worlds_run = Kc_eff;
            if (cfg.use_sparta_guard && confirm_lcb <= 0.0) {
                best_i = prior_best;
            }
        }
    } else if (
        cfg.use_sparta_guard && best_i != prior_best && res.sparta_z_vs_prior < cfg.sparta_z
    ) {
        best_i = prior_best;
    }
    res.base.best_idx = best_i;
    res.base.best_mahcu_action = cand_mahcu_all[best_i];
    res.base.v_god =
        use_tau ? (eff_tb * (mx_s + std::log(std::max(sm_s, 1.0e-30F)))) : res.q_r4[best_i];
    if (cert_bottom_idx >= 0) {
        res.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
    }
    fill_override_diag(
        res,
        pre_guard_best_i,
        worlds_valid_reported,
        K,
        D,
        eff_tau,
        true,
        true,
        static_cast<float>(last_prior_se),
        last_prior_z_raw
    );
    return res;
}

}  // namespace hydra3::v72
