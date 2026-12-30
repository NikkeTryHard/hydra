#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

void v72_bayes_auto_temper_gpu(
    const float* d_log_lik,
    int k_pool,
    float ess_floor_ratio,
    float* d_weights_out,
    float* d_meta2_out,
    cudaStream_t stream
) {
    v72_r34_bayes_temper_kernel<<<1U, 32U, 0U, stream>>>(
        {d_log_lik, d_weights_out, d_meta2_out, k_pool, ess_floor_ratio}
    );
}

void v72_r4_compact_desc_run(const V72R4CompactDescParams& p, cudaStream_t stream) {
    if (p.lanes <= 0) {
        return;
    }
    v72_r4_compact_desc_kernel<<<static_cast<unsigned int>((p.lanes + 3) / 4), 128U, 0U, stream>>>(
        {p.dense_desc,
         p.ev_lens,
         p.latch_done,
         p.roll_done,
         p.compact_desc,
         p.offsets_out,
         p.lc_out,
         p.d_tc2,
         p.lanes,
         p.cap_cands}
    );
}

float v72_tenhou_rank_util(int rank, float uma_lambda) noexcept {
    return rank_util_hd(rank, uma_lambda);
}

float v72_rank_util(int rank, V72UtilityMode mode, float uma_lambda) noexcept {
    return rank_util_payoff(rank, v72_payoff_vec(mode, uma_lambda));
}

void v72_exact_uradora_hit_dist(
    const int unseen_face34[34],
    const int hero_hand_face34[34],
    int num_ura_slots,
    double out_probs[21]
) noexcept {
    for (int h = 0; h < 21; ++h) {
        out_probs[h] = 0.0;
    }
    const int d = std::clamp(num_ura_slots, 0, 5);
    int total_m = 0;
    for (int f = 0; f < 34; ++f) {
        total_m += std::max(0, unseen_face34[f]);
    }
    if (d <= 0 || total_m < d) {
        out_probs[0] = 1.0;
        return;
    }
    // Exact O(34 * d * 4d) subset-counting DP over 34 indicator faces without replacement.
    // dp[t][h] = sum of product_{f} binom(unseen[f], k_f) over subsets of size t giving h ura hits.
    static constexpr double kBinom[5][5] = {
        {1.0, 0.0, 0.0, 0.0, 0.0},
        {1.0, 1.0, 0.0, 0.0, 0.0},
        {1.0, 2.0, 1.0, 0.0, 0.0},
        {1.0, 3.0, 3.0, 1.0, 0.0},
        {1.0, 4.0, 6.0, 4.0, 1.0},
    };
    double dp[6][21]{};
    dp[0][0] = 1.0;
    int max_t = 0;
    int max_h = 0;
    for (int f = 0; f < 34; ++f) {
        const int u = std::clamp(unseen_face34[f], 0, 4);
        if (u <= 0) {
            continue;
        }
        const int dora_f = mahcu::dora_of_indicator(f);
        const int c = std::clamp(hero_hand_face34[dora_f], 0, 4);
        const int next_max_t = std::min(d, max_t + u);
        const int next_max_h = std::min(20, max_h + std::min(u, d) * c);
        for (int t = max_t; t >= 0; --t) {
            const int lim_k = std::min(u, d - t);
            for (int h = max_h; h >= 0; --h) {
                const double base = dp[t][h];
                if (base == 0.0) {
                    continue;
                }
                for (int k = 1; k <= lim_k; ++k) {
                    const int nh = std::min(20, h + k * c);
                    dp[t + k][nh] += base * kBinom[u][k];
                }
            }
        }
        max_t = next_max_t;
        max_h = next_max_h;
    }
    double tot_ways = 0.0;
    for (int h = 0; h < 21; ++h) {
        tot_ways += dp[d][h];
    }
    if (tot_ways <= 0.0) {
        out_probs[0] = 1.0;
        return;
    }
    const double inv = 1.0 / tot_ways;
    for (int h = 0; h < 21; ++h) {
        out_probs[h] = dp[d][h] * inv;
    }
}

double v72_maurer_pontil_eb_lower(
    const double* diffs,
    int n,
    double range_r,
    double delta
) noexcept {
    if (diffs == nullptr || n < 2 || range_r <= 0.0) {
        return -1.0e9;
    }
    const double nd = static_cast<double>(n);
    double mean = 0.0;
    for (int i = 0; i < n; ++i) {
        mean += diffs[i];
    }
    mean /= nd;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = diffs[i] - mean;
        ss += d * d;
    }
    const double v_hat = ss / (nd - 1.0);
    const double log_term = std::log(2.0 / std::clamp(delta, 1.0e-9, 0.5));
    const double rad =
        std::sqrt(2.0 * v_hat * log_term / nd) + (7.0 * range_r * log_term) / (3.0 * (nd - 1.0));
    return mean - rad;
}

double v72_stratified_residual_mean(
    const double* c_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g,
    int n_sampled
) noexcept {
    if (c_all == nullptr || n_total <= 0) {
        return 0.0;
    }
    double mean_c = 0.0;
    for (int i = 0; i < n_total; ++i) {
        mean_c += c_all[i];
    }
    mean_c /= static_cast<double>(n_total);
    if (stratum_of == nullptr || sampled_idx == nullptr || sampled_g == nullptr || n_sampled <= 0 ||
        num_strata <= 0) {
        return mean_c;
    }
    std::vector<int> nh(static_cast<Sz>(num_strata), 0);
    std::vector<int> mh(static_cast<Sz>(num_strata), 0);
    std::vector<double> sum_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata) {
            ++nh[static_cast<Sz>(h)];
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata) {
            ++mh[static_cast<Sz>(h)];
            sum_res[static_cast<Sz>(h)] += (sampled_g[j] - c_all[idx]);
        }
    }
    double corr = 0.0;
    for (int h = 0; h < num_strata; ++h) {
        const Sz hu = static_cast<Sz>(h);
        if (nh[hu] > 0 && mh[hu] > 0) {
            corr += (static_cast<double>(nh[hu]) / static_cast<double>(n_total)) *
                (sum_res[hu] / static_cast<double>(mh[hu]));
        }
    }
    return mean_c + corr;
}

double v72_stratified_paired_se(
    const double* c_diff_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g_diff,
    int n_sampled
) noexcept {
    if (c_diff_all == nullptr || stratum_of == nullptr || sampled_idx == nullptr ||
        sampled_g_diff == nullptr || n_total <= 1 || n_sampled <= 1 || num_strata <= 0) {
        return 0.0;
    }
    std::vector<int> nh(static_cast<Sz>(num_strata), 0);
    std::vector<int> mh(static_cast<Sz>(num_strata), 0);
    std::vector<double> sum_c_pop(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> sum_g(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> sum_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata) {
            ++nh[static_cast<Sz>(h)];
            sum_c_pop[static_cast<Sz>(h)] += c_diff_all[i];
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata) {
            ++mh[static_cast<Sz>(h)];
            sum_g[static_cast<Sz>(h)] += sampled_g_diff[j];
            sum_res[static_cast<Sz>(h)] += (sampled_g_diff[j] - c_diff_all[idx]);
        }
    }
    std::vector<double> ss_c_pop(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> ss_g(static_cast<Sz>(num_strata), 0.0);
    std::vector<double> ss_res(static_cast<Sz>(num_strata), 0.0);
    for (int i = 0; i < n_total; ++i) {
        const int h = stratum_of[i];
        if (h >= 0 && h < num_strata && nh[static_cast<Sz>(h)] > 0) {
            const double d = c_diff_all[i] -
                sum_c_pop[static_cast<Sz>(h)] / static_cast<double>(nh[static_cast<Sz>(h)]);
            ss_c_pop[static_cast<Sz>(h)] += d * d;
        }
    }
    for (int j = 0; j < n_sampled; ++j) {
        const int idx = sampled_idx[j];
        if (idx < 0 || idx >= n_total) {
            continue;
        }
        const int h = stratum_of[idx];
        if (h >= 0 && h < num_strata && mh[static_cast<Sz>(h)] > 0) {
            const Sz hu = static_cast<Sz>(h);
            const double dg = sampled_g_diff[j] - sum_g[hu] / static_cast<double>(mh[hu]);
            const double dr =
                (sampled_g_diff[j] - c_diff_all[idx]) - sum_res[hu] / static_cast<double>(mh[hu]);
            ss_g[hu] += dg * dg;
            ss_res[hu] += dr * dr;
        }
    }
    double var_tot = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n_total);
    for (int h = 0; h < num_strata; ++h) {
        const Sz hu = static_cast<Sz>(h);
        if (nh[hu] <= 0) {
            continue;
        }
        const double wh = static_cast<double>(nh[hu]) * inv_n;
        const double nh_d = static_cast<double>(nh[hu]);
        const double mh_d = static_cast<double>(mh[hu]);
        const double s2_c_pop =
            (nh[hu] >= 2) ? (ss_c_pop[hu] / static_cast<double>(nh[hu] - 1)) : 0.0;
        if (mh[hu] >= 2) {
            const double s2_g = ss_g[hu] / static_cast<double>(mh[hu] - 1);
            const double s2_res = ss_res[hu] / static_cast<double>(mh[hu] - 1);
            const double fpc = std::max(0.0, 1.0 - mh_d / nh_d);
            // Exact Law of Total Variance: superpopulation variance of K worlds + finite-stratum
            // subsampling residual variance (collapses cleanly to s2_g/nh at mh==nh and to
            // standard Neyman s2_g/mh when c==0!).
            var_tot += wh * wh * (s2_g / nh_d + fpc * s2_res / mh_d);
        } else {
            var_tot += wh * wh * (s2_c_pop / nh_d);
        }
    }
    return std::sqrt(std::max(0.0, var_tot));
}

}  // namespace hydra3::v72
