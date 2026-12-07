#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/rl.hpp"

namespace hydra3::v71::kernels {

namespace {

using u32 = std::uint32_t;
using sz = std::size_t;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kAdvThreads = 256;
constexpr int kCrnThreads = 128;
constexpr int kCrnMaxRounds = 16;
constexpr int kCrnMaxGroup = 32;
constexpr int kDrWarps = kAdvThreads / 32;
constexpr unsigned int kMaxReduceCtas = 128U;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, s);
    }
    return v;
}

__device__ __forceinline__ float placement_u(float p0, float p1, float p3, float ppo_lambda) {
    return 90.0F * p0 + 45.0F * p1 - 15.0F * ppo_lambda * p3;
}

__device__ __forceinline__ int clamp_round_id(const std::uint8_t* round_id, std::int32_t d) {
    if (round_id == nullptr) {
        return 0;
    }
    const int r = static_cast<int>(round_id[d]);
    return (r < kCrnMaxRounds) ? r : (kCrnMaxRounds - 1);
}

__device__ __forceinline__ bool is_active_actor_dec(const V71RlAdvViews& v, std::int32_t d) {
    return (v.legal_count[d] > 1U) &&
        (v.actor_weight_out == nullptr || v.actor_weight_out[d] > 0.0F);
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_semi_mdp_gae_grp_kernel(
    V71RlAdvConfig cfg,
    V71RlAdvViews v
) {
    const int tid = static_cast<int>(blockIdx.x) * kAdvThreads + static_cast<int>(threadIdx.x);
    const int num_traj = cfg.num_games * 4;
    if (tid >= num_traj) {
        return;
    }

    std::int32_t d = v.traj_head[tid];
    if (d < 0 || d >= cfg.num_decs) {
        return;
    }

    const std::uint8_t raw_rank = v.ranks4[tid];
    const int r = (raw_rank >= 1U && raw_rank <= 4U) ? static_cast<int>(raw_rank - 1U) : 3;
    const float g0 = (r == 0) ? 1.0F : 0.0F;
    const float g1 = (r == 1) ? 1.0F : 0.0F;
    const float g2 = (r == 2) ? 1.0F : 0.0F;
    const float g3 = (r == 3) ? 1.0F : 0.0F;

    float t0 = g0;
    float t1 = g1;
    float t2 = g2;
    float t3 = g3;
    float next_u = placement_u(t0, t1, t3, cfg.ppo_lambda);
    float gae = 0.0F;
    int next_round = -1;

    const float blend = fminf(fmaxf(cfg.grp_blend, 0.0F), 1.0F);
    const float inv_blend = 1.0F - blend;
    const float gae_disc = cfg.gamma * cfg.gae_lambda;

    int steps = 0;
    while (d >= 0 && d < cfg.num_decs && steps < cfg.num_decs) {
        const int cur_round = (v.round_id != nullptr) ? static_cast<int>(v.round_id[d]) : 0;
        if (next_round >= 0 && cur_round != next_round) {
            bool valid_grp = false;
            if (v.kyoku_term_p4 != nullptr && blend > 0.0F) {
                const sz kb = static_cast<sz>(d) * 4U;
                const float k0 = v.kyoku_term_p4[kb];
                const float k1 = v.kyoku_term_p4[kb + 1U];
                const float k2 = v.kyoku_term_p4[kb + 2U];
                const float k3 = v.kyoku_term_p4[kb + 3U];
                if (isfinite(k0) && isfinite(k1) && isfinite(k2) && isfinite(k3) &&
                    (k0 + k1 + k2 + k3) > 0.5F) {
                    t0 = inv_blend * g0 + blend * k0;
                    t1 = inv_blend * g1 + blend * k1;
                    t2 = inv_blend * g2 + blend * k2;
                    t3 = inv_blend * g3 + blend * k3;
                    gae = 0.0F;
                    next_u = placement_u(t0, t1, t3, cfg.ppo_lambda);
                    valid_grp = true;
                }
            }
            if (!valid_grp) {
                t0 = g0;
                t1 = g1;
                t2 = g2;
                t3 = g3;
            }
        }

        if (v.ret_v4_out != nullptr) {
            const sz rb = static_cast<sz>(d) * 4U;
            v.ret_v4_out[rb] = t0;
            v.ret_v4_out[rb + 1U] = t1;
            v.ret_v4_out[rb + 2U] = t2;
            v.ret_v4_out[rb + 3U] = t3;
        }
        if (v.critic_weight_out != nullptr) {
            v.critic_weight_out[d] = 1.0F;
        }

        if (v.legal_count[d] <= 1U) {
            // Exact Semi-MDP skipping: forced decisions do not advance discount or next_u.
            v.adv_out[d] = 0.0F;
            if (v.actor_weight_out != nullptr) {
                v.actor_weight_out[d] = 0.0F;
            }
        } else {
            float cur_u = 0.0F;
            if (v.old_value4 != nullptr) {
                const sz vb = static_cast<sz>(d) * 4U;
                cur_u = placement_u(
                    v.old_value4[vb],
                    v.old_value4[vb + 1U],
                    v.old_value4[vb + 3U],
                    cfg.ppo_lambda
                );
            }
            const float delta = cfg.gamma * next_u - cur_u;
            gae = delta + gae_disc * gae;
            v.adv_out[d] = gae;
            if (v.actor_weight_out != nullptr) {
                v.actor_weight_out[d] = 1.0F;
            }
            next_u = cur_u;
        }

        next_round = cur_round;
        d = v.prev_dec[d];
        ++steps;
    }
}

__global__ void __launch_bounds__(kCrnThreads, 4) v71_kyoku_crn_loo_shrink_kernel(
    V71RlAdvConfig cfg,
    V71RlAdvViews v
) {
    __shared__ float s_sum[kCrnMaxRounds][kCrnMaxGroup];
    __shared__ int s_cnt[kCrnMaxRounds][kCrnMaxGroup];
    __shared__ float s_loo[kCrnMaxRounds][kCrnMaxGroup];
    __shared__ float s_alpha;

    const int g_step = (cfg.crn_group < kCrnMaxGroup) ? cfg.crn_group : kCrnMaxGroup;
    const int bid = static_cast<int>(blockIdx.x);
    const int group_id = bid >> 2;
    const int seat = bid & 3;
    const int base_game = group_id * g_step;
    const int rem = cfg.num_games - base_game;
    const int g_size = (rem < g_step) ? rem : g_step;
    if (g_size < 2) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kCrnMaxRounds * kCrnMaxGroup; i += kCrnThreads) {
        const int r = i >> 5;
        const int m = i & 31;
        s_sum[r][m] = 0.0F;
        s_cnt[r][m] = 0;
        s_loo[r][m] = 0.0F;
    }
    if (tid == 0) {
        s_alpha = 0.0F;
    }
    __syncthreads();

    // Pass 1: accumulate per-(round, group member) advantage sums and active counts.
    if (tid < g_size) {
        const int traj = (base_game + tid) * 4 + seat;
        std::int32_t d = v.traj_head[traj];
        int steps = 0;
        while (d >= 0 && d < cfg.num_decs && steps < cfg.num_decs) {
            if (is_active_actor_dec(v, d)) {
                const int r = clamp_round_id(v.round_id, d);
                s_sum[r][tid] += v.adv_out[d];
                s_cnt[r][tid] += 1;
            }
            d = v.prev_dec[d];
            ++steps;
        }
    }
    __syncthreads();

    // Pass 2: compute exact leave-one-out means and symmetric linear-MMSE shrinkage alpha*.
    if (tid < 32) {
        float loc_num = 0.0F;
        float loc_den = 0.0F;
        if (tid < kCrnMaxRounds) {
            const int r = tid;
            int n_act = 0;
            float tot_bar = 0.0F;
            for (int m = 0; m < g_size; ++m) {
                const int c = s_cnt[r][m];
                if (c > 0) {
                    const float bar = s_sum[r][m] / static_cast<float>(c);
                    s_sum[r][m] = bar;
                    tot_bar += bar;
                    ++n_act;
                }
            }
            if (n_act >= 2) {
                const float inv_nm1 = 1.0F / static_cast<float>(n_act - 1);
                for (int m = 0; m < g_size; ++m) {
                    if (s_cnt[r][m] > 0) {
                        const float bar = s_sum[r][m];
                        const float mu_loo = (tot_bar - bar) * inv_nm1;
                        s_loo[r][m] = mu_loo;
                        loc_num += bar * mu_loo;
                        loc_den += mu_loo * mu_loo;
                    }
                }
            }
        }
        const float num = wsum(loc_num);
        const float den = wsum(loc_den);
        if (tid == 0) {
            s_alpha = (den > 1.0e-8F) ? fminf(fmaxf(num / den, 0.0F), 1.0F) : 0.0F;
        }
    }
    __syncthreads();

    // Pass 3: subtract alpha* * mu_loo[r][m] from every active decision of member m.
    const float alpha = s_alpha;
    if (alpha > 0.0F && tid < g_size) {
        const int traj = (base_game + tid) * 4 + seat;
        std::int32_t d = v.traj_head[traj];
        int steps = 0;
        while (d >= 0 && d < cfg.num_decs && steps < cfg.num_decs) {
            if (is_active_actor_dec(v, d)) {
                const int r = clamp_round_id(v.round_id, d);
                v.adv_out[d] -= alpha * s_loo[r][tid];
            }
            d = v.prev_dec[d];
            ++steps;
        }
    }
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_dr_grpo_reduce_sp_kernel(
    V71RlAdvConfig cfg,
    V71RlAdvViews v
) {
    __shared__ float s_sq[kDrWarps];
    __shared__ float s_cnt[kDrWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = static_cast<int>(gridDim.x) * kAdvThreads;

    float loc_sq = 0.0F;
    float loc_cnt = 0.0F;
    for (int d = static_cast<int>(blockIdx.x) * kAdvThreads + tid; d < cfg.num_decs; d += stride) {
        const bool is_league =
            (v.step_flags != nullptr) && ((v.step_flags[d] & kStepFlagIsLeague) != 0U);
        if (!is_league && is_active_actor_dec(v, d)) {
            const float a = v.adv_out[d];
            loc_sq += a * a;
            loc_cnt += 1.0F;
        }
    }
    loc_sq = wsum(loc_sq);
    loc_cnt = wsum(loc_cnt);
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_cnt[warp] = loc_cnt;
    }
    __syncthreads();

    if (warp == 0 && lane < 2) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kDrWarps; ++w) {
            tot += (lane == 0) ? s_sq[w] : s_cnt[w];
        }
        if (tot != 0.0F) {
            atomicAdd(&v.sigma_sp_buf[lane], tot);
        }
    }
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_dr_grpo_reduce_fallback_kernel(
    V71RlAdvConfig cfg,
    V71RlAdvViews v
) {
    __shared__ int s_need_fallback;
    __shared__ float s_sq[kDrWarps];
    __shared__ float s_cnt[kDrWarps];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        s_need_fallback = (v.sigma_sp_buf[1] <= 0.0F) ? 1 : 0;
    }
    __syncthreads();
    if (s_need_fallback == 0) {
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    float loc_sq = 0.0F;
    float loc_cnt = 0.0F;
    for (int d = tid; d < cfg.num_decs; d += kAdvThreads) {
        if (is_active_actor_dec(v, d)) {
            const float a = v.adv_out[d];
            loc_sq += a * a;
            loc_cnt += 1.0F;
        }
    }
    loc_sq = wsum(loc_sq);
    loc_cnt = wsum(loc_cnt);
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_cnt[warp] = loc_cnt;
    }
    __syncthreads();

    if (warp == 0 && lane < 2) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kDrWarps; ++w) {
            tot += (lane == 0) ? s_sq[w] : s_cnt[w];
        }
        v.sigma_sp_buf[lane] = tot;
    }
}

__global__ void __launch_bounds__(kAdvThreads, 4) v71_dr_grpo_norm_kernel(
    V71RlAdvConfig cfg,
    V71RlAdvViews v
) {
    const float sum_sq = fmaxf(v.sigma_sp_buf[0], 0.0F);
    const float cnt = v.sigma_sp_buf[1];
    const float rms = (cnt > 0.0F) ? sqrtf(sum_sq / cnt) : 0.0F;
    const float floor_v = fmaxf(cfg.sigma_floor, 1.0e-8F);
    const float inv_sigma = 1.0F / fmaxf(rms, floor_v);

    const int stride = static_cast<int>(gridDim.x) * kAdvThreads;
    for (int d = static_cast<int>(blockIdx.x) * kAdvThreads + static_cast<int>(threadIdx.x);
         d < cfg.num_decs;
         d += stride) {
        v.adv_out[d] = (v.legal_count[d] > 1U) ? (v.adv_out[d] * inv_sigma) : 0.0F;
    }
}

}  // namespace

void launch_v71_semi_mdp_gae_grp(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream
) {
    if (cfg.num_games <= 0 || cfg.num_decs <= 0 || views.traj_head == nullptr ||
        views.prev_dec == nullptr || views.legal_count == nullptr || views.ranks4 == nullptr ||
        views.adv_out == nullptr) {
        return;
    }
    const auto nd = static_cast<sz>(cfg.num_decs);
    (void)cudaMemsetAsync(views.adv_out, 0, nd * sizeof(float), stream);
    if (views.actor_weight_out != nullptr) {
        (void)cudaMemsetAsync(views.actor_weight_out, 0, nd * sizeof(float), stream);
    }
    if (views.critic_weight_out != nullptr) {
        (void)cudaMemsetAsync(views.critic_weight_out, 0, nd * sizeof(float), stream);
    }
    if (views.ret_v4_out != nullptr) {
        (void)cudaMemsetAsync(views.ret_v4_out, 0, nd * 4U * sizeof(float), stream);
    }

    const int num_traj = cfg.num_games * 4;
    const auto grid = static_cast<unsigned int>((num_traj + kAdvThreads - 1) / kAdvThreads);
    v71_semi_mdp_gae_grp_kernel<<<grid, kAdvThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_kyoku_crn_loo_shrink(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream
) {
    if (cfg.crn_group < 2 || cfg.num_games < 2 || cfg.num_decs <= 0 || views.traj_head == nullptr ||
        views.prev_dec == nullptr || views.legal_count == nullptr || views.adv_out == nullptr) {
        return;
    }
    const int g_step = std::min(cfg.crn_group, kCrnMaxGroup);
    const int num_groups = (cfg.num_games + g_step - 1) / g_step;
    const auto grid = static_cast<unsigned int>(num_groups * 4);
    v71_kyoku_crn_loo_shrink_kernel<<<grid, kCrnThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_dr_grpo_norm(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream
) {
    if (cfg.num_decs <= 0 || views.adv_out == nullptr || views.legal_count == nullptr ||
        views.sigma_sp_buf == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(views.sigma_sp_buf, 0, 2U * sizeof(float), stream);

    const auto need = static_cast<unsigned int>((cfg.num_decs + kAdvThreads - 1) / kAdvThreads);
    const unsigned int red_grid = (need < kMaxReduceCtas) ? need : kMaxReduceCtas;
    v71_dr_grpo_reduce_sp_kernel<<<red_grid, kAdvThreads, 0U, stream>>>(cfg, views);
    v71_dr_grpo_reduce_fallback_kernel<<<1U, kAdvThreads, 0U, stream>>>(cfg, views);

    const unsigned int norm_grid = (need < 512U) ? need : 512U;
    v71_dr_grpo_norm_kernel<<<norm_grid, kAdvThreads, 0U, stream>>>(cfg, views);
}

}  // namespace hydra3::v71::kernels
