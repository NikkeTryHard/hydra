#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {
namespace {

using rung1_detail::kDescKindRiichi;
using rung1_detail::RootEvalOut;

int pool_and_select_stage2(
    const RootEvalOut& re,
    const std::vector<float>& magnet_logp,
    const std::vector<int>& top_cands,
    const std::vector<std::vector<float>>& round_utils,
    const std::vector<std::vector<float>>& round_w,
    int max_k,
    int n_opp_groups,
    int eff_se_groups,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto n_done = static_cast<int>(round_utils.size());
    const auto m_sz = top_cands.size();
    const auto k_sz = static_cast<std::size_t>(max_k);
    if (n_done == 1) {
        return rung1_detail::select_god_equation_sparta(
            re.raw_logits,
            magnet_logp,
            top_cands,
            round_utils[0],
            max_k,
            round_w[0],
            n_opp_groups,
            max_k,
            eff_se_groups,
            cfg,
            stats
        );
    }
    const int total_k = n_done * max_k;
    const auto tk_sz = static_cast<std::size_t>(total_k);
    std::vector<float> pooled_u(m_sz * tk_sz, 0.0F);
    std::vector<float> pooled_w(tk_sz, 0.0F);
    const float inv_r = 1.0F / static_cast<float>(n_done);
    for (int r = 0; r < n_done; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const std::size_t k_off = ur * k_sz;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            pooled_w[k_off + k] = round_w[ur][k] * inv_r;
        }
        for (std::size_t a = 0U; a < m_sz; ++a) {
            for (std::size_t k = 0U; k < k_sz; ++k) {
                pooled_u[a * tk_sz + k_off + k] = round_utils[ur][a * k_sz + k];
            }
        }
    }
    return rung1_detail::select_god_equation_sparta(
        re.raw_logits,
        magnet_logp,
        top_cands,
        pooled_u,
        total_k,
        pooled_w,
        n_opp_groups,
        max_k,
        eff_se_groups,
        cfg,
        stats
    );
}

int apply_stage2_post_vetoes(
    int picked,
    const RootEvalOut& re,
    const std::vector<int>& top_cands,
    const std::vector<std::vector<float>>& round_utils,
    const std::vector<std::vector<float>>& round_w,
    int max_k,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto n_done = static_cast<int>(round_utils.size());
    const auto m = static_cast<int>(top_cands.size());
    const auto k_sz = static_cast<std::size_t>(max_k);
    if (n_done >= 2 && cfg.obscuro_purify && picked != top_cands[0]) {
        int picked_idx = 0;
        for (int a = 1; a < m; ++a) {
            if (top_cands[static_cast<std::size_t>(a)] == picked) {
                picked_idx = a;
                break;
            }
        }
        const int half = n_done / 2;
        double first_dq = 0.0;
        double second_dq = 0.0;
        for (int r = 0; r < n_done; ++r) {
            const auto ur = static_cast<std::size_t>(r);
            double rdq = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                rdq += static_cast<double>(round_w[ur][k]) *
                    (static_cast<double>(
                         round_utils[ur][static_cast<std::size_t>(picked_idx) * k_sz + k]
                     ) -
                     static_cast<double>(round_utils[ur][k]));
            }
            if (r < half) {
                first_dq += rdq;
            } else {
                second_dq += rdq;
            }
        }
        if (first_dq <= 0.0 || second_dq <= 0.0) {
            --stats.sparta_overrides;
            ++stats.sparta_vetoes;
            return top_cands[0];
        }
    }
    if (cfg.no_riichi_upgrade && picked != top_cands[0] &&
        re.cand_kind[static_cast<std::size_t>(top_cands[0])] != kDescKindRiichi &&
        re.cand_kind[static_cast<std::size_t>(picked)] == kDescKindRiichi) {
        --stats.sparta_overrides;
        ++stats.sparta_vetoes;
        return top_cands[0];
    }
    return picked;
}

[[nodiscard]] double olss_abs_slice_score(
    const std::vector<std::vector<float>>& plan_rounds,
    const std::vector<std::vector<float>>& round_w,
    int r_begin,
    int r_end,
    std::size_t cand_a,
    std::size_t k_sz,
    int n_opp_groups,
    float risk_beta
) {
    double sum_u = 0.0;
    double sum_w = 0.0;
    const auto ng_sz = static_cast<std::size_t>(std::max(1, n_opp_groups));
    std::vector<double> g_sum(ng_sz, 0.0);
    std::vector<double> g_wt(ng_sz, 0.0);
    for (int r = r_begin; r < r_end; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        const float* u_ptr = plan_rounds[ur].data() + cand_a * k_sz;
        const float* w_ptr = round_w[ur].data();
        for (std::size_t k = 0U; k < k_sz; ++k) {
            const auto w = static_cast<double>(w_ptr[k]);
            const auto u = static_cast<double>(u_ptr[k]);
            sum_u += w * u;
            sum_w += w;
            if (n_opp_groups > 1 && risk_beta > 0.0F) {
                const auto g = static_cast<std::size_t>(
                    std::clamp(static_cast<int>((k * ng_sz) / k_sz), 0, n_opp_groups - 1)
                );
                g_sum[g] += w * u;
                g_wt[g] += w;
            }
        }
    }
    const double mean_u = (sum_w > 1.0e-12) ? (sum_u / sum_w) : 0.0;
    if (n_opp_groups <= 1 || risk_beta <= 0.0F) {
        return mean_u;
    }
    double worst_sf = 0.0;
    for (std::size_t g = 0U; g < ng_sz; ++g) {
        if (g_wt[g] > 1.0e-9) {
            worst_sf = std::max(worst_sf, mean_u - g_sum[g] / g_wt[g]);
        }
    }
    return mean_u - static_cast<double>(risk_beta) * worst_sf;
}

void crossfit_abd_hero_matrix(
    const std::vector<std::vector<std::vector<float>>>& plan_utils,
    const std::vector<std::vector<float>>& round_w,
    int m,
    int k_worlds,
    int n_opp_groups,
    float risk_beta,
    std::vector<std::vector<float>>& out_round_utils
) {
    const auto n_plans = static_cast<int>(plan_utils.size());
    const auto n_done = static_cast<int>(round_w.size());
    const auto m_sz = static_cast<std::size_t>(m);
    const auto k_sz = static_cast<std::size_t>(k_worlds);
    out_round_utils.assign(static_cast<std::size_t>(n_done), std::vector<float>(m_sz * k_sz));
    if (n_plans <= 1 || n_done < 2) {
        out_round_utils = plan_utils[0];
        return;
    }
    // Lean 4 Theorem 6c (Cross-Fitted Out-of-Sample ABD Selection):
    // Half A picks best Hero continuation p_A*(a) to score Half B; Half B picks p_B*(a) for Half A.
    const int half = n_done / 2;
    std::vector<int> best_a(m_sz, 0);
    std::vector<int> best_b(m_sz, 0);
    for (std::size_t a = 0U; a < m_sz; ++a) {
        double sc_a = -std::numeric_limits<double>::infinity();
        double sc_b = -std::numeric_limits<double>::infinity();
        for (int p = 0; p < n_plans; ++p) {
            const auto up = static_cast<std::size_t>(p);
            const double va = olss_abs_slice_score(
                plan_utils[up],
                round_w,
                0,
                half,
                a,
                k_sz,
                n_opp_groups,
                risk_beta
            );
            const double vb = olss_abs_slice_score(
                plan_utils[up],
                round_w,
                half,
                n_done,
                a,
                k_sz,
                n_opp_groups,
                risk_beta
            );
            if (va > sc_a) {
                sc_a = va;
                best_a[a] = p;
            }
            if (vb > sc_b) {
                sc_b = vb;
                best_b[a] = p;
            }
        }
    }
    for (int r = 0; r < n_done; ++r) {
        const auto ur = static_cast<std::size_t>(r);
        for (std::size_t a = 0U; a < m_sz; ++a) {
            const auto pick_p = static_cast<std::size_t>((r < half) ? best_b[a] : best_a[a]);
            std::copy_n(
                plan_utils[pick_p][ur].data() + a * k_sz,
                k_sz,
                out_round_utils[ur].data() + a * k_sz
            );
        }
    }
}

}  // namespace

namespace rung1_detail {

PairedStats compute_paired_stats(
    const std::vector<float>& raw_logits,
    const std::vector<float>& magnet_logp,
    float magnet_alpha,
    const std::vector<int>& top_cands,
    const std::vector<float>& lane_util,
    int cur_k,
    const std::vector<float>& world_weights,
    int n_opp_groups,
    int group_stride,
    int crn_groups,
    float risk_beta,
    float tau_search
) {
    const auto m = static_cast<int>(top_cands.size());
    const auto k_sz = static_cast<std::size_t>(cur_k);
    std::vector<float> log_prior = log_softmax_vec(raw_logits);
    const float ma = std::clamp(magnet_alpha, 0.0F, 1.0F);
    if (ma > 0.0F) {
        if (magnet_logp.size() == log_prior.size()) {
            for (std::size_t i = 0U; i < log_prior.size(); ++i) {
                log_prior[i] = (1.0F - ma) * log_prior[i] + ma * magnet_logp[i];
            }
        } else {
            const float log_u =
                -std::log(static_cast<float>(std::max<std::size_t>(1U, log_prior.size())));
            for (float& lp : log_prior) {
                lp = (1.0F - ma) * lp + ma * log_u;
            }
        }
    }
    const float tau = std::max(tau_search, 1.0e-3F);
    PairedStats out{};
    out.dq_mean.assign(static_cast<std::size_t>(m), 0.0F);
    out.dq_min.assign(static_cast<std::size_t>(m), 0.0F);
    out.dq_se.assign(static_cast<std::size_t>(m), 0.0F);
    out.z_god.assign(static_cast<std::size_t>(m), -std::numeric_limits<float>::infinity());

    const bool use_w = (world_weights.size() == k_sz);
    double sum_w2 = 0.0;
    if (use_w) {
        for (float w : world_weights) {
            sum_w2 += static_cast<double>(w) * static_cast<double>(w);
        }
    }
    const double ess = (use_w && sum_w2 > 0.0) ? (1.0 / sum_w2) : static_cast<double>(cur_k);
    const std::size_t stride_u =
        static_cast<std::size_t>(std::max(1, (group_stride > 0) ? group_stride : cur_k));

    out.z_god[0] = log_prior[static_cast<std::size_t>(top_cands[0])];
    for (int a = 1; a < m; ++a) {
        const auto ua = static_cast<std::size_t>(a);
        double mean_d = 0.0;
        for (std::size_t k = 0U; k < k_sz; ++k) {
            const double w =
                use_w ? static_cast<double>(world_weights[k]) : (1.0 / static_cast<double>(k_sz));
            mean_d += w *
                (static_cast<double>(lane_util[ua * k_sz + k]) - static_cast<double>(lane_util[k]));
        }
        double se = 0.0;
        if (crn_groups > 1 && std::cmp_greater_equal(stride_u, crn_groups)) {
            // Lean 4 Theorem 7: exact cluster-robust per-unique-world variance across
            // correlated opponent groups (never over-inflated by naive sqrt(G)).
            const std::size_t base_k =
                std::max<std::size_t>(1U, stride_u / static_cast<std::size_t>(crn_groups));
            const std::size_t n_rounds =
                std::max<std::size_t>(1U, (k_sz + stride_u - 1U) / stride_u);
            const std::size_t n_clusters = n_rounds * base_k;
            std::vector<double> c_wt(n_clusters, 0.0);
            std::vector<double> c_sum(n_clusters, 0.0);
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const std::size_t r = k / stride_u;
                const std::size_t b = (k % stride_u) % base_k;
                const std::size_t cid = r * base_k + b;
                const double w = use_w ? static_cast<double>(world_weights[k])
                                       : (1.0 / static_cast<double>(k_sz));
                c_wt[cid] += w;
                c_sum[cid] += w *
                    (static_cast<double>(lane_util[ua * k_sz + k]) -
                     static_cast<double>(lane_util[k]));
            }
            double c_w2 = 0.0;
            double c_var = 0.0;
            for (std::size_t cid = 0U; cid < n_clusters; ++cid) {
                if (c_wt[cid] > 1.0e-12) {
                    c_w2 += c_wt[cid] * c_wt[cid];
                    const double dc = c_sum[cid] / c_wt[cid] - mean_d;
                    c_var += c_wt[cid] * dc * dc;
                }
            }
            const double ess_c = (c_w2 > 0.0) ? (1.0 / c_w2) : 1.0;
            se = (ess_c > 1.0) ? std::sqrt(c_var / std::max(ess_c - 1.0, 1.0)) : 0.0;
        } else {
            double var_w = 0.0;
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const double w = use_w ? static_cast<double>(world_weights[k])
                                       : (1.0 / static_cast<double>(k_sz));
                const double d = static_cast<double>(lane_util[ua * k_sz + k]) -
                    static_cast<double>(lane_util[k]) - mean_d;
                var_w += w * d * d;
            }
            se = (ess > 1.0) ? std::sqrt(var_w / std::max(ess - 1.0, 1.0)) : 0.0;
        }
        double eff_mean = mean_d;
        double min_g_dq = mean_d;
        if (n_opp_groups > 1 && cur_k >= n_opp_groups) {
            std::vector<double> g_sum(static_cast<std::size_t>(n_opp_groups), 0.0);
            std::vector<double> g_wt(static_cast<std::size_t>(n_opp_groups), 0.0);
            for (std::size_t k = 0U; k < k_sz; ++k) {
                const std::size_t lk = k % stride_u;
                const int g = std::clamp(
                    static_cast<int>((lk * static_cast<std::size_t>(n_opp_groups)) / stride_u),
                    0,
                    n_opp_groups - 1
                );
                const double w = use_w ? static_cast<double>(world_weights[k])
                                       : (1.0 / static_cast<double>(k_sz));
                g_sum[static_cast<std::size_t>(g)] += w *
                    (static_cast<double>(lane_util[ua * k_sz + k]) -
                     static_cast<double>(lane_util[k]));
                g_wt[static_cast<std::size_t>(g)] += w;
            }
            double worst_shortfall = 0.0;
            min_g_dq = std::numeric_limits<double>::infinity();
            for (int g = 0; g < n_opp_groups; ++g) {
                const auto ug = static_cast<std::size_t>(g);
                if (g_wt[ug] > 1.0e-9) {
                    const double gd = g_sum[ug] / g_wt[ug];
                    min_g_dq = std::min(min_g_dq, gd);
                    worst_shortfall = std::max(worst_shortfall, mean_d - gd);
                }
            }
            if (!std::isfinite(min_g_dq)) {
                min_g_dq = mean_d;
            }
            if (risk_beta > 0.0F) {
                eff_mean -= static_cast<double>(risk_beta) * worst_shortfall;
            }
        }
        out.dq_mean[ua] = static_cast<float>(eff_mean);
        out.dq_min[ua] = static_cast<float>(min_g_dq);
        out.dq_se[ua] = static_cast<float>(se);
        out.z_god[ua] = log_prior[static_cast<std::size_t>(top_cands[ua])] + out.dq_mean[ua] / tau;
    }
    return out;
}

int select_god_equation_sparta(
    const std::vector<float>& raw_logits,
    const std::vector<float>& magnet_logp,
    const std::vector<int>& top_cands,
    const std::vector<float>& lane_util,
    int cur_k,
    const std::vector<float>& world_weights,
    int n_opp_groups,
    int group_stride,
    int crn_groups,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto m = static_cast<int>(top_cands.size());
    const PairedStats ps = compute_paired_stats(
        raw_logits,
        magnet_logp,
        cfg.magnet_alpha,
        top_cands,
        lane_util,
        cur_k,
        world_weights,
        n_opp_groups,
        group_stride,
        crn_groups,
        cfg.risk_beta,
        cfg.tau_search
    );
    int best_a = 0;
    for (int a = 1; a < m; ++a) {
        if (ps.z_god[static_cast<std::size_t>(a)] > ps.z_god[static_cast<std::size_t>(best_a)]) {
            best_a = a;
        }
    }
    if (best_a != 0) {
        const auto ub = static_cast<std::size_t>(best_a);
        const float req = std::max(cfg.sparta_margin_pt, cfg.sparta_z * ps.dq_se[ub]);
        const bool minimax_ok = (cfg.minimax_opp_tol < 0.0F) || (n_opp_groups <= 1) ||
            (ps.dq_min[ub] >= -cfg.minimax_opp_tol);
        if (ps.dq_mean[ub] > req && minimax_ok) {
            ++stats.sparta_overrides;
            return top_cands[ub];
        }
        ++stats.sparta_vetoes;
    }
    return top_cands[0];
}

}  // namespace rung1_detail

int V71Rung1SearchRunner::Impl::run_stage2_anytime(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    const std::vector<float>& magnet_logp,
    const std::vector<int>& top_cands,
    int live_wall,
    std::uint64_t base_seed,
    bool want_vrpo,
    bool r0_ponder_preloaded,
    std::chrono::steady_clock::time_point t_start,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto m = static_cast<int>(top_cands.size());
    const auto k_sz = static_cast<std::size_t>(max_k);
    const auto lc_sz = static_cast<std::size_t>(re.lc);
    const int max_rounds = want_vrpo ? 1 : std::max(1, cfg.anytime_rounds);
    const int n_opp_groups = effective_opp_groups(cfg);
    const int eff_s2_turns =
        (cfg.stage2_hero_turns > 0) ? cfg.stage2_hero_turns : cfg.search_hero_turns;
    bool has_rii_cand = false;
    bool has_non_rii_cand = false;
    for (int ck : top_cands) {
        const bool is_r = (re.cand_kind[static_cast<std::size_t>(ck)] == kDescKindRiichi);
        has_rii_cand = has_rii_cand || is_r;
        has_non_rii_cand = has_non_rii_cand || !is_r;
    }
    const bool rii_settle = cfg.riichi_exact_settle && has_rii_cand && has_non_rii_cand;
    const int run_s2_turns =
        rii_settle ? std::max(cfg.stage2_hero_turns, 12) : cfg.stage2_hero_turns;
    const int run_s2_plies = rii_settle ? std::max(cfg.stage2_max_plies, 48) : cfg.stage2_max_plies;
    const int n_hero_plans = (!want_vrpo && eff_s2_turns >= 2 && max_rounds >= 2 && !rii_settle)
        ? effective_hero_plans(cfg)
        : 1;

    std::vector<std::vector<std::vector<float>>> plan_utils(static_cast<std::size_t>(n_hero_plans));
    for (auto& pu : plan_utils) {
        pu.reserve(static_cast<std::size_t>(max_rounds));
    }
    std::vector<std::vector<float>> round_w;
    round_w.reserve(static_cast<std::size_t>(max_rounds));

    for (int r = 0; r < max_rounds; ++r) {
        const std::uint64_t r_seed =
            base_seed ^ (static_cast<std::uint64_t>(r) * std::uint64_t{0xBF58476D1CE4E5B9});
        if (r > 0) {
            if (cfg.crn_opp_groups && n_opp_groups > 1) {
                sample_crn_grouped_worlds(root, hero, re, r_seed, max_k, n_opp_groups);
            } else {
                static_cast<void>(sample_inject_and_dealin(root, hero, re, r_seed, max_k, stats));
            }
        } else if (!r0_ponder_preloaded && cfg.crn_opp_groups && n_opp_groups > 1) {
            sample_crn_grouped_worlds(root, hero, re, r_seed, max_k, n_opp_groups);
        }
        std::vector<float> sw(k_sz, 1.0F / static_cast<float>(max_k));
        if (r == 0 && r0_ponder_preloaded) {
            // Worlds already converged via deep opponent-turn MCMC pondering.
        } else if (cfg.mcmc_steps > 0) {
            refine_worlds_mcmc(root, hero, re, r_seed, max_k, cfg, stats);
        } else {
            sw = compute_sir_riichi_weights(root, hero, max_k, cfg, stats);
        }
        for (int hp = 0; hp < n_hero_plans; ++hp) {
            std::vector<float> lu = run_1orbit_priv_rollout(
                root,
                hero,
                re,
                top_cands,
                max_k,
                live_wall,
                r_seed,
                run_s2_turns,
                run_s2_plies,
                /*use_multi_opp=*/n_opp_groups > 1,
                hp,
                cfg
            );
            if (want_vrpo && hp == 0) {
                const float wq = std::clamp(cfg.vrpo_q_weight, 0.0F, 1.0F);
                const float wr = 1.0F - wq;
                for (int a = 0; a < m; ++a) {
                    const auto ua = static_cast<std::size_t>(a);
                    const auto orig_k = static_cast<std::size_t>(top_cands[ua]);
                    for (std::size_t k = 0U; k < k_sz; ++k) {
                        lu[ua * k_sz + k] =
                            wr * lu[ua * k_sz + k] + wq * h_vrpo_q[k * lc_sz + orig_k];
                    }
                }
            }
            plan_utils[static_cast<std::size_t>(hp)].push_back(std::move(lu));
        }
        round_w.push_back(std::move(sw));
        if (cfg.budget_ms > 0.0F) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_start
            )
                                  .count();
            if (ms >= static_cast<double>(cfg.budget_ms)) {
                break;
            }
        }
    }

    std::vector<std::vector<float>> round_utils;
    if (n_hero_plans > 1) {
        crossfit_abd_hero_matrix(
            plan_utils,
            round_w,
            m,
            max_k,
            n_opp_groups,
            cfg.risk_beta,
            round_utils
        );
    } else {
        round_utils = std::move(plan_utils[0]);
    }

    const int eff_se_groups = (cfg.crn_opp_groups && n_opp_groups > 1) ? n_opp_groups : 1;
    const int picked = pool_and_select_stage2(
        re,
        magnet_logp,
        top_cands,
        round_utils,
        round_w,
        max_k,
        n_opp_groups,
        eff_se_groups,
        cfg,
        stats
    );
    return apply_stage2_post_vetoes(picked, re, top_cands, round_utils, round_w, max_k, cfg, stats);
}

}  // namespace hydra3::v71
