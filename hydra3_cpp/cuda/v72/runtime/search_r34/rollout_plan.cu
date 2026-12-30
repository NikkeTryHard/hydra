#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::prepare_rollout_plan() {
    // 6. Rung-4: Depth-Sweep Paired-CRN Rollouts (Clean Ataraxos-Core flat wave OR Sequential
    //    Gumbel Halving) + 4-Seat PrivQCritic Leaf + Optional Kyoku-End Latch + Control Variate!
    eff_beta = (is_oorasu && cfg.oorasu_tau == 0.0F) ? 0.0F : std::max(0.0F, cfg.beta);
    eff_tb = eff_tau + eff_beta;
    use_tau = (eff_tb > 1.0e-5F);
    w_pi_r4 = use_tau ? (eff_tau / eff_tb) : 0.0F;
    w_eq_r4 = use_tau ? (eff_beta / eff_tb) : 0.0F;
    inv_eff_tau = use_tau ? (1.0F / eff_tb) : 0.0F;

    // Normalize actor log-prior & optional eq anchor once so shortlist, halving, paired-z, and
    // final selection share the exact same Dual-KL God-Equation objective.
    prior_best = (cert_bottom_idx == 0 && A >= 2) ? 1 : 0;
    mp = res.base.actor_logits[0];
    best_unmasked_l = -1.0e30F;
    me = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[0] : res.base.actor_logits[0];
    for (int i = 0; i < A; ++i) {
        mp = std::max(mp, res.base.actor_logits[i]);
        const float ev_l = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                               : res.base.actor_logits[i];
        me = std::max(me, ev_l);
        if (i != cert_bottom_idx && res.base.actor_logits[i] > best_unmasked_l) {
            best_unmasked_l = res.base.actor_logits[i];
            prior_best = i;
        }
    }
    sp = 0.0F;
    se_eq = 0.0F;
    for (int i = 0; i < A; ++i) {
        sp += std::exp(res.base.actor_logits[i] - mp);
        const float ev_l = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                               : res.base.actor_logits[i];
        se_eq += std::exp(ev_l - me);
    }
    lzp = mp + std::log(std::max(sp, 1.0e-30F));
    lze = me + std::log(std::max(se_eq, 1.0e-30F));
    log_pi.assign(static_cast<Sz>(A), 0.0F);
    for (int i = 0; i < A; ++i) {
        const float lp = res.base.actor_logits[i] - lzp;
        const float le = ((cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[i]
                                                              : res.base.actor_logits[i]) -
            lze;
        log_pi[static_cast<Sz>(i)] = use_tau ? (w_pi_r4 * lp + w_eq_r4 * le) : lp;
    }

    // Pull cheap 1-ply Q_priv(w_k, a) [K, A] for Sec 10 unbiased control variate (valid worlds only)!
    use_cv = cfg.use_control_variate && (base_.last_q_kxa_dev() != nullptr) && (K_eff >= 2);
    q_cheap_mean.assign(static_cast<Sz>(A), 0.0);
    if (use_cv) {
        if (!q_kxa_downloaded) {
            ck(cudaMemcpyAsync(
                   h_q_kxa_pin_,
                   base_.last_q_kxa_dev(),
                   static_cast<Sz>(K) * static_cast<Sz>(A) * sizeof(float),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 qkxa d2h");
            ck(cudaStreamSynchronize(stream), "r4 qkxa sync");
            q_kxa_downloaded = true;
        }
        for (int a = 0; a < A; ++a) {
            double acc = 0.0;
            for (int j = 0; j < K_eff; ++j) {
                const int orig_w = valid_worlds[static_cast<Sz>(j)];
                acc += static_cast<double>(
                    h_q_kxa_pin_[static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a)]
                );
            }
            q_cheap_mean[static_cast<Sz>(a)] = acc / static_cast<double>(K_eff);
        }
    }

    // Select shortlist of M_0 surviving actions (excluding certified-4th-place Tsumo if active!).
    surv.clear();
    surv.reserve(static_cast<Sz>(A));
    for (int i = 0; i < A; ++i) {
        if (i != cert_bottom_idx) {
            surv.push_back(i);
        }
    }
    if (surv.empty()) {
        surv.push_back(0);
    }
    std::vector<double> rank_score(static_cast<Sz>(A), 0.0);
    if (cfg.ataraxos_core) {
        for (int i : surv) {
            const float q_rank = is_oorasu ? res.q_r3[i] : stg.q_in[i];
            rank_score[static_cast<Sz>(i)] = use_tau
                ? static_cast<double>(log_pi[static_cast<Sz>(i)] + q_rank * inv_eff_tau)
                : static_cast<double>(q_rank);
        }
        std::sort(surv.begin(), surv.end(), [&](int x, int y) {
            const double sx = rank_score[static_cast<Sz>(x)];
            const double sy = rank_score[static_cast<Sz>(y)];
            if (sx != sy) {
                return sx > sy;
            }
            if (log_pi[static_cast<Sz>(x)] != log_pi[static_cast<Sz>(y)]) {
                return log_pi[static_cast<Sz>(x)] > log_pi[static_cast<Sz>(y)];
            }
            return x < y;
        });
    } else {
        std::mt19937_64 g_rng(cfg.rng_seed ^ 0xA24BAED4963EE407ULL);
        std::uniform_real_distribution<double> u01(1.0e-7, 1.0 - 1.0e-7);
        for (int i : surv) {
            const double gumbel = -std::log(-std::log(u01(g_rng)));
            const double base_sc = use_tau
                ? static_cast<double>(log_pi[static_cast<Sz>(i)] + res.q_r3[i] * inv_eff_tau)
                : static_cast<double>(res.q_r3[i]);
            rank_score[static_cast<Sz>(i)] = base_sc + 0.05 * gumbel;
        }
        std::sort(surv.begin(), surv.end(), [&](int x, int y) {
            return rank_score[static_cast<Sz>(x)] > rank_score[static_cast<Sz>(y)];
        });
    }
    const int avail_a = static_cast<int>(surv.size());
    m0 = std::min<int>({avail_a, std::max(2, cfg.init_shortlist), 16, max_roll_lanes_});
    surv.resize(static_cast<Sz>(m0));
    std::vector<int> must_keep = {prior_best};
    if (cfg.ataraxos_core && is_oorasu) {
        for (int i = 0; i < A; ++i) {
            if (i == cert_bottom_idx) {
                continue;
            }
            const int ma = cand_mahcu_all[i];
            if ((ma == mahcu::kActionRon || ma == mahcu::kActionTsumo ||
                 ma == mahcu::kActionPass) &&
                std::find(must_keep.begin(), must_keep.end(), i) == must_keep.end()) {
                must_keep.push_back(i);
            }
        }
    }
    for (int req_idx : must_keep) {
        if (std::find(surv.begin(), surv.end(), req_idx) != surv.end()) {
            continue;
        }
        for (int pos = m0 - 1; pos >= 0; --pos) {
            if (std::find(must_keep.begin(), must_keep.end(), surv[static_cast<Sz>(pos)]) ==
                must_keep.end()) {
                surv[static_cast<Sz>(pos)] = req_idx;
                break;
            }
        }
    }

    for (int i = 0; i < A; ++i) {
        res.q_r4[i] = res.q_r3[i];
    }
    D = std::max(1, cfg.rollout_depth);
    inv_ft = (cfg.fast_rollout_temp > 1.0e-4F) ? (1.0F / cfg.fast_rollout_temp) : 0.0F;

    // Precompute world permutation over valid worlds [0..K_eff-1].
    // Optional Two-Phase Stratified Lethal-Tail Screening (Frontier Theorem F6) reuses
    // preallocated `d_world_perm_` (zero per-move cudaMalloc/cudaFree!).
    use_strat = (cfg.screen_worlds > 0) && use_cv && (K_eff >= 8);
    strat_of.assign(static_cast<Sz>(K_eff), 0);
    world_perm_compact.resize(static_cast<Sz>(K_eff));
    std::iota(world_perm_compact.begin(), world_perm_compact.end(), 0);
    world_perm_orig = valid_worlds;
    strat_n1 = 0;
    if (use_strat) {
        std::vector<std::pair<double, int>> swing(static_cast<Sz>(K_eff));
        for (int j = 0; j < K_eff; ++j) {
            const int orig_w = valid_worlds[static_cast<Sz>(j)];
            const double c_pri = static_cast<double>(
                h_q_kxa_pin_
                    [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(prior_best)]
            );
            double mx_d = 0.0;
            for (int idx : surv) {
                const double c_a = static_cast<double>(
                    h_q_kxa_pin_
                        [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(idx)]
                );
                mx_d = std::max(mx_d, std::fabs(c_a - c_pri));
            }
            swing[static_cast<Sz>(j)] = {mx_d, j};
        }
        std::sort(swing.begin(), swing.end(), [](const auto& x, const auto& y) {
            return x.first > y.first;
        });
        strat_n1 = std::clamp(K_eff / 4, 2, K_eff - 2);
        auto stratum_std = [&](int beg, int end) -> double {
            const int cnt = std::max(1, end - beg);
            double mu = 0.0;
            for (int i = beg; i < end; ++i) {
                mu += swing[static_cast<Sz>(i)].first;
            }
            mu /= static_cast<double>(cnt);
            double ss = 0.0;
            for (int i = beg; i < end; ++i) {
                const double d = swing[static_cast<Sz>(i)].first - mu;
                ss += d * d;
            }
            return std::sqrt(ss / static_cast<double>(std::max(1, cnt - 1))) + 1.0e-4;
        };
        const double s1 = stratum_std(0, strat_n1);
        const double s0 = stratum_std(strat_n1, K_eff);
        const double w1 = static_cast<double>(strat_n1) * s1;
        const double w0 = static_cast<double>(K_eff - strat_n1) * s0;
        const double frac1 = w1 / std::max(w1 + w0, 1.0e-12);
        for (int i = 0; i < K_eff; ++i) {
            strat_of[static_cast<Sz>(swing[static_cast<Sz>(i)].second)] = (i < strat_n1) ? 1 : 0;
        }
        std::mt19937_64 strat_rng(cfg.rng_seed ^ 0x94D049BB133111EBULL);
        std::shuffle(
            swing.begin(),
            swing.begin() + static_cast<std::ptrdiff_t>(strat_n1),
            strat_rng
        );
        std::shuffle(swing.begin() + static_cast<std::ptrdiff_t>(strat_n1), swing.end(), strat_rng);
        int p1 = 0;
        int p0 = strat_n1;
        double acc_target = 0.0;
        int taken1 = 0;
        for (int i = 0; i < K_eff; ++i) {
            acc_target += frac1;
            const bool want1 =
                (p1 < strat_n1) && ((p0 >= K_eff) || (static_cast<double>(taken1) < acc_target));
            const int cj =
                want1 ? swing[static_cast<Sz>(p1++)].second : swing[static_cast<Sz>(p0++)].second;
            if (want1) {
                ++taken1;
            }
            world_perm_compact[static_cast<Sz>(i)] = cj;
            world_perm_orig[static_cast<Sz>(i)] = valid_worlds[static_cast<Sz>(cj)];
        }
        ck(cudaMemcpyAsync(
               d_world_perm_,
               world_perm_orig.data(),
               static_cast<Sz>(K_eff) * sizeof(int),
               cudaMemcpyHostToDevice,
               stream
           ),
           "r4 perm h2d");
        v72_r3_unpack_bnet_worlds_kernel<<<static_cast<unsigned int>(K_eff), 128U, 0U, stream>>>(
            {base_.last_worlds_dev(),
             d_world_perm_,
             d_opp_hands_,
             d_opp_aka_,
             d_wall_bag_,
             d_wall_aka_,
             d_world_seeds_,
             K_eff,
             cfg.rng_seed ^ 0x517CC1B727220A95ULL}
        );
        batch_worlds_->tile_worlds_from_async(*batch_root1_, 1, K_eff, stream);
        batch_worlds_->inject_belief_worlds_async(iv, stream);
        ck(cudaStreamSynchronize(stream), "r4 perm sync");
        res.stratified_used = true;
    }

    use_kyoku_latch = cfg.rollout_to_kyoku_end;
    root_round_i = static_cast<int>(stg.oorasu.round_num);
    root_honba_i = static_cast<int>(stg.oorasu.honba);
}

}  // namespace hydra3::v72
