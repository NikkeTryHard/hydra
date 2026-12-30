#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_r34_bayes_init_ll_kernel(BayesInitLlArgs a) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.k_pool) {
        return;
    }
    const bool invalid = (a.world_valid_opt != nullptr && a.world_valid_opt[k] == 0U);
    if (invalid) {
        a.ll_out[k] = -INFINITY;
        return;
    }
    const float d0 = (a.prior_delta_opt != nullptr && isfinite(a.prior_delta_opt[k]))
        ? a.prior_delta_opt[k]
        : 0.0F;
    a.ll_out[k] = d0;
}

__global__ void __launch_bounds__(256, 4) v72_r34_bayes_accum_ll_kernel(BayesAccumLlArgs a) {
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= a.rows) {
        return;
    }
    const int widx = a.world_idx[r];
    if (!isfinite(a.ll_io[widx])) {
        return;
    }
    const int n = static_cast<int>(a.lc[r]);
    if (n <= 0) {
        return;
    }
    const U32 off = a.offs[r];
    const float* lg = a.logits + off;
    const std::int8_t* dc = a.desc_c + static_cast<Sz>(off) * 16U;
    const int tgt = a.target_act[r];

    float mx = lg[0];
    int tgt_pos = -1;
    for (int i = 0; i < n; ++i) {
        mx = fmaxf(mx, lg[i]);
        if (static_cast<int>(dc[static_cast<Sz>(i) * 16U]) == tgt) {
            tgt_pos = i;
        }
    }
    float sm = 0.0F;
    for (int i = 0; i < n; ++i) {
        sm += __expf(fmaxf(-60.0F, lg[i] - mx));
    }
    const float p_raw =
        (tgt_pos >= 0) ? (__expf(fmaxf(-60.0F, lg[tgt_pos] - mx)) / fmaxf(sm, 1.0e-30F)) : 0.0F;
    const float eps = fminf(fmaxf(a.eps_opp, 1.0e-6F), 0.999F);
    const float p_smooth = (1.0F - eps) * p_raw + eps / static_cast<float>(n);
    const float ll_ev = logf(fmaxf(p_smooth, 1.0e-12F));
    atomicAdd(&a.ll_io[widx], ll_ev);
}

__global__ void __launch_bounds__(32, 1) v72_r34_bayes_temper_kernel(BayesTemperArgs a) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int K = a.k_pool;
    if (K <= 0) {
        if (lane == 0 && a.meta2_out != nullptr) {
            a.meta2_out[0] = 0.0F;
            a.meta2_out[1] = 1.0F;
        }
        return;
    }
    float lmax = -INFINITY;
    int valid_lane = 0;
    for (int k = lane; k < K; k += 32) {
        const float v = a.ll[k];
        if (isfinite(v)) {
            lmax = fmaxf(lmax, v);
            ++valid_lane;
        }
    }
    lmax = warp_reduce_max_r34(lmax);
    const int k_valid = warp_reduce_sum_i32_r34(valid_lane);
    if (k_valid <= 0 || !isfinite(lmax)) {
        for (int k = lane; k < K; k += 32) {
            a.weights_out[k] = 0.0F;
        }
        if (lane == 0 && a.meta2_out != nullptr) {
            a.meta2_out[0] = 0.0F;
            a.meta2_out[1] = 0.0F;
        }
        return;
    }

    const float inv_kv = 1.0F / static_cast<float>(k_valid);
    const float floor_r = fminf(fmaxf(a.ess_floor, 1.0e-4F), 1.0F);

    auto eval_ess_ratio = [&](float beta, float& se_out) -> float {
        float se = 0.0F;
        float se2 = 0.0F;
        for (int k = lane; k < K; k += 32) {
            const float v = a.ll[k];
            if (!isfinite(v)) {
                continue;
            }
            const float e = expf(fmaxf(-80.0F, beta * (v - lmax)));
            se += e;
            se2 += e * e;
        }
        se = warp_reduce_sum_r34(se);
        se2 = warp_reduce_sum_r34(se2);
        se_out = se;
        const float ess = (se2 > 1.0e-30F) ? ((se * se) / se2) : static_cast<float>(k_valid);
        return ess * inv_kv;
    };

    float se_star = static_cast<float>(k_valid);
    float beta_star = 1.0F;
    float ess_r = eval_ess_ratio(1.0F, se_star);
    if (ess_r < floor_r) {
        float lo = 0.0F;
        float hi = 1.0F;
#pragma unroll
        for (int it = 0; it < 12; ++it) {
            const float mid = 0.5F * (lo + hi);
            float tmp_se = 0.0F;
            const float mid_r = eval_ess_ratio(mid, tmp_se);
            if (mid_r >= floor_r) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        beta_star = lo;
        ess_r = eval_ess_ratio(beta_star, se_star);
    }

    const float inv_se = 1.0F / fmaxf(se_star, 1.0e-30F);
    for (int k = lane; k < K; k += 32) {
        const float v = a.ll[k];
        a.weights_out[k] =
            isfinite(v) ? (expf(fmaxf(-80.0F, beta_star * (v - lmax))) * inv_se) : 0.0F;
    }
    if (lane == 0 && a.meta2_out != nullptr) {
        a.meta2_out[0] = beta_star;
        a.meta2_out[1] = ess_r;
    }
}

}  // namespace hydra3::v72
