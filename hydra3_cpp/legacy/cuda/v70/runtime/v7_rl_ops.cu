#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "hydra3/config.hpp"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/kernels/v7_rl.cuh"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kWarpThreads = 128;
constexpr int kWarpsPerBlock = kWarpThreads / 32;
constexpr int kHistBins = 128;

// Offsets inside the caller's double[kAdvScratchDoubles] scratch buffer:
//   [0..10]  double accumulators (sum_u, sum_u2, sum_err2, count_all, sum_adv, sum_adv2,
//                                 sum_kl, count_actor, sum_traj_w, count_active_traj, sum_kl_abs)
//   [16..80] 130 x u32 log-histogram bins (+ 128: count_hl, 129: count_non_hl)
//   [82]     u32 pair {min_w_bits, max_w_bits}
//   [83]     u64 kept actor decision counter
constexpr std::size_t kHistDoubleOff = 16U;
constexpr std::size_t kMinMaxDoubleOff = 82U;
constexpr std::size_t kKeptDoubleOff = 83U;
constexpr std::size_t kRegimeDoubleOff = 84U;

__device__ __forceinline__ float utility_from_rank(
    std::uint8_t rank,
    int critic_classes,
    float ppo_lambda
) {
    if (critic_classes != 4) {
        return 2.5f - static_cast<float>(rank);
    }
    const int cls = (rank < 1U) ? 0 : ((rank > 4U) ? 3 : static_cast<int>(rank) - 1);
    const float raw = (cls == 0) ? 6.0f : ((cls == 1) ? 3.0f : ((cls == 3) ? -ppo_lambda : 0.0f));
    return raw * (1.0f / 6.0f);
}

template <typename T>
__device__ __forceinline__ T block_sum_256(T val) {
    __shared__ T sm[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(kFullMask, val, off);
    }
    if (lane == 0) {
        sm[warp] = val;
    }
    __syncthreads();
    T tot = (warp == 0 && lane < 8) ? sm[lane] : static_cast<T>(0);
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_down_sync(kFullMask, tot, off);
        }
    }
    return tot;
}

__device__ __forceinline__ int adv_log_bin(float a) {
    if (a < 1e-4f) {
        return 0;
    }
    const float clamped = fminf(fmaxf(a, 1e-4f), 99.99f);
    const float scaled = (log10f(clamped) + 4.0f) * (static_cast<float>(kHistBins - 2) / 6.0f);
    const int b = 1 + static_cast<int>(floorf(scaled));
    return (b < 1) ? 1 : ((b >= kHistBins) ? (kHistBins - 1) : b);
}

__global__ void fill_terminal_targets_f32_kernel(
    const std::uint16_t* __restrict__ d_slot,
    const std::uint8_t* __restrict__ d_seat,
    const std::uint8_t* __restrict__ d_ranks4,
    float* __restrict__ d_target,
    int num_dec
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_dec) {
        return;
    }
    const std::uint32_t idx =
        static_cast<std::uint32_t>(d_slot[i]) * 4U + static_cast<std::uint32_t>(d_seat[i]);
    d_target[i] = 2.5f - static_cast<float>(d_ranks4[idx]);
}

__global__ void __launch_bounds__(256) compute_gae_and_stats_kernel(
    const std::int32_t* __restrict__ d_prev_dec,
    const std::int32_t* __restrict__ d_traj_head,
    const std::uint8_t* __restrict__ d_ranks4,
    const std::uint8_t* __restrict__ d_legal_count,
    const float* __restrict__ d_old_logp,
    const float* __restrict__ d_old_value,
    const float* __restrict__ d_anchor_logp,
    float* __restrict__ d_target,
    float* __restrict__ d_adv,
    double* __restrict__ d_stats,
    int num_traj,
    int critic_classes,
    float ppo_lambda,
    float gamma,
    float gae_lambda,
    float kl_coef
) {
    double s_u = 0.0;
    double s_u2 = 0.0;
    double s_err2 = 0.0;
    double s_cnt_all = 0.0;
    double s_adv = 0.0;
    double s_adv2 = 0.0;
    double s_kl = 0.0;
    double s_kl_abs = 0.0;
    double s_cnt_act = 0.0;

    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid < num_traj) {
        std::int32_t d = d_traj_head[tid];
        if (d >= 0) {
            const std::uint8_t rank = d_ranks4[tid];
            const float target = 2.5f - static_cast<float>(rank);
            const float u_real = utility_from_rank(rank, critic_classes, ppo_lambda);
            float gae = 0.0f;
            float v_next = 0.0f;
            bool has_next = false;

            while (d >= 0) {
                const bool is_actor = (d_legal_count[d] > 1U);
                const float v_cur = (d_old_value != nullptr) ? d_old_value[d] : 0.0f;
                float raw_kl = 0.0f;
                if (is_actor && d_anchor_logp != nullptr && d_old_logp != nullptr) {
                    raw_kl = fminf(fmaxf(d_old_logp[d] - d_anchor_logp[d], -10.0f), 10.0f);
                }
                const float r =
                    (has_next ? 0.0f : u_real) - ((kl_coef > 0.0f) ? (kl_coef * raw_kl) : 0.0f);
                const float delta = r + gamma * v_next - v_cur;
                gae = delta + gamma * gae_lambda * gae;

                d_target[d] = target;
                d_adv[d] = gae;

                const double du = static_cast<double>(u_real);
                const double derr = static_cast<double>(u_real - v_cur);
                s_u += du;
                s_u2 += du * du;
                s_err2 += derr * derr;
                s_cnt_all += 1.0;

                if (is_actor) {
                    const double da = static_cast<double>(gae);
                    s_adv += da;
                    s_adv2 += da * da;
                    s_kl += static_cast<double>(raw_kl);
                    s_kl_abs += static_cast<double>(fabsf(raw_kl));
                    s_cnt_act += 1.0;
                }

                v_next = v_cur;
                has_next = true;
                d = d_prev_dec[d];
            }
        }
    }

    __shared__ double sm_red[8][9];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_u += __shfl_down_sync(kFullMask, s_u, off);
        s_u2 += __shfl_down_sync(kFullMask, s_u2, off);
        s_err2 += __shfl_down_sync(kFullMask, s_err2, off);
        s_cnt_all += __shfl_down_sync(kFullMask, s_cnt_all, off);
        s_adv += __shfl_down_sync(kFullMask, s_adv, off);
        s_adv2 += __shfl_down_sync(kFullMask, s_adv2, off);
        s_kl += __shfl_down_sync(kFullMask, s_kl, off);
        s_cnt_act += __shfl_down_sync(kFullMask, s_cnt_act, off);
        s_kl_abs += __shfl_down_sync(kFullMask, s_kl_abs, off);
    }
    if (lane == 0) {
        sm_red[warp][0] = s_u;
        sm_red[warp][1] = s_u2;
        sm_red[warp][2] = s_err2;
        sm_red[warp][3] = s_cnt_all;
        sm_red[warp][4] = s_adv;
        sm_red[warp][5] = s_adv2;
        sm_red[warp][6] = s_kl;
        sm_red[warp][7] = s_cnt_act;
        sm_red[warp][8] = s_kl_abs;
    }
    __syncthreads();
    if (warp == 0 && lane < 9) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += sm_red[w][lane];
        }
        if (tot != 0.0) {
            atomicAdd(&d_stats[(lane == 8) ? 10 : lane], tot);
        }
    }
}

__global__ void __launch_bounds__(256) compute_easyppo_crn_weights_kernel(
    const std::int32_t* __restrict__ d_traj_head,
    const std::uint8_t* __restrict__ d_ranks4,
    float* __restrict__ d_traj_critic_w,
    double* __restrict__ d_stats,
    int num_traj,
    int critic_classes,
    float ppo_lambda
) {
    double s_w = 0.0;
    double s_cnt = 0.0;
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid == 0) {
        auto* mm = reinterpret_cast<std::uint32_t*>(d_stats + kMinMaxDoubleOff);
        mm[0] = 0x7F7FFFFFU;  // FLT_MAX bits
        mm[1] = 0U;  // 0.0f bits
    }
    if (tid < num_traj) {
        if (d_traj_head[tid] >= 0) {
            const int game = tid >> 2;
            const int s = tid & 3;
            const int b = game >> 2;
            const int base_game = b << 2;
            const bool one_v_three = (d_traj_head[(base_game + ((s + 1) & 3)) * 4 + s] < 0);
            const float u0 = utility_from_rank(
                d_ranks4[(base_game + 0) * 4 + (one_v_three ? 0 : s)],
                critic_classes,
                ppo_lambda
            );
            const float u1 = utility_from_rank(
                d_ranks4[(base_game + 1) * 4 + (one_v_three ? 1 : s)],
                critic_classes,
                ppo_lambda
            );
            const float u2 = utility_from_rank(
                d_ranks4[(base_game + 2) * 4 + (one_v_three ? 2 : s)],
                critic_classes,
                ppo_lambda
            );
            const float u3 = utility_from_rank(
                d_ranks4[(base_game + 3) * 4 + (one_v_three ? 3 : s)],
                critic_classes,
                ppo_lambda
            );
            const float mu = 0.25f * (u0 + u1 + u2 + u3);
            const float d0 = u0 - mu;
            const float d1 = u1 - mu;
            const float d2 = u2 - mu;
            const float d3 = u3 - mu;
            const float var = 0.25f * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
            const float sigma = sqrtf(fmaxf(var, 0.0f));
            const float w_raw = 1.0f / fmaxf(sigma, 0.25f);
            d_traj_critic_w[tid] = w_raw;
            s_w = static_cast<double>(w_raw);
            s_cnt = 1.0;
        } else {
            d_traj_critic_w[tid] = 0.0f;
        }
    }

    const double tw = block_sum_256(s_w);
    const double tc = block_sum_256(s_cnt);
    if (threadIdx.x == 0U) {
        if (tw != 0.0) {
            atomicAdd(&d_stats[8], tw);
        }
        if (tc != 0.0) {
            atomicAdd(&d_stats[9], tc);
        }
    }
}

__global__ void __launch_bounds__(256) normalize_easyppo_crn_weights_kernel(
    const std::int32_t* __restrict__ d_traj_head,
    const double* __restrict__ d_stats,
    float* __restrict__ d_traj_critic_w,
    std::uint32_t* __restrict__ d_minmax_bits,
    int num_traj
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid >= num_traj || d_traj_head[tid] < 0) {
        return;
    }
    const double tot_w = d_stats[8];
    const double tot_c = d_stats[9];
    const float inv_mean = (tot_c > 0.0 && tot_w > 0.0) ? static_cast<float>(tot_c / tot_w) : 1.0f;
    const float w = fminf(4.0f, fmaxf(0.25f, d_traj_critic_w[tid] * inv_mean));
    d_traj_critic_w[tid] = w;
    const std::uint32_t w_bits = __float_as_uint(w);
    atomicMin(&d_minmax_bits[0], w_bits);
    atomicMax(&d_minmax_bits[1], w_bits);
}

__global__ void __launch_bounds__(256) build_abs_adv_hist_kernel(
    const std::uint8_t* __restrict__ d_legal_count,
    const std::uint8_t* __restrict__ d_round_id,
    const std::uint8_t* __restrict__ d_step_flags,
    const float* __restrict__ d_adv,
    std::uint32_t* __restrict__ d_hist_and_counts,
    int num_dec
) {
    std::uint32_t hl_local = 0U;
    std::uint32_t non_hl_local = 0U;
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d < num_dec && d_legal_count[d] > 1U) {
        const bool high_lev = (d_step_flags != nullptr && (d_step_flags[d] & 2U) != 0U) ||
            (d_round_id != nullptr && d_round_id[d] >= 7U);
        if (high_lev) {
            hl_local = 1U;
        } else {
            non_hl_local = 1U;
            const int b = adv_log_bin(fabsf(d_adv[d]));
            atomicAdd(&d_hist_and_counts[b], 1U);
        }
    }

    const std::uint32_t th = block_sum_256(hl_local);
    const std::uint32_t tn = block_sum_256(non_hl_local);
    if (threadIdx.x == 0U) {
        if (th != 0U) {
            atomicAdd(&d_hist_and_counts[kHistBins + 0], th);
        }
        if (tn != 0U) {
            atomicAdd(&d_hist_and_counts[kHistBins + 1], tn);
        }
    }
}

__global__ void __launch_bounds__(256) finalize_adv_and_weights_kernel(
    const std::uint16_t* __restrict__ d_slot,
    const std::uint8_t* __restrict__ d_seat,
    const std::uint8_t* __restrict__ d_legal_count,
    const std::uint8_t* __restrict__ d_round_id,
    const std::uint8_t* __restrict__ d_step_flags,
    const float* __restrict__ d_traj_critic_w,
    float* __restrict__ d_adv,
    float* __restrict__ d_actor_weight,
    float* __restrict__ d_critic_weight,
    std::uint64_t* __restrict__ d_kept_count,
    int num_dec,
    bool adv_norm,
    float adv_mean,
    float adv_std,
    bool filter_actor,
    float abs_adv_tau
) {
    std::uint32_t kept_local = 0U;
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d < num_dec) {
        const float adv_raw = d_adv[d];
        if (adv_norm) {
            d_adv[d] = (adv_raw - adv_mean) / (adv_std + 1e-6f);
        }
        if (d_critic_weight != nullptr) {
            const std::uint32_t tid =
                static_cast<std::uint32_t>(d_slot[d]) * 4U + static_cast<std::uint32_t>(d_seat[d]);
            d_critic_weight[d] = (d_traj_critic_w != nullptr) ? d_traj_critic_w[tid] : 1.0f;
        }
        if (d_actor_weight != nullptr) {
            if (d_legal_count[d] <= 1U) {
                d_actor_weight[d] = 0.0f;
            } else if (!filter_actor) {
                d_actor_weight[d] = 1.0f;
                kept_local = 1U;
            } else {
                const bool high_lev = (d_step_flags != nullptr && (d_step_flags[d] & 2U) != 0U) ||
                    (d_round_id != nullptr && d_round_id[d] >= 7U);
                const bool keep = high_lev || (fabsf(adv_raw) >= abs_adv_tau);
                d_actor_weight[d] = keep ? 1.0f : 0.0f;
                kept_local = keep ? 1U : 0U;
            }
        }
    }

    const std::uint32_t tk = block_sum_256(kept_local);
    if (threadIdx.x == 0U && tk != 0U && d_kept_count != nullptr) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(d_kept_count),
            static_cast<unsigned long long>(tk)
        );
    }
}

__global__ void __launch_bounds__(kWarpThreads) compute_anchor_logp_kernel(
    const float* __restrict__ logits_f32,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const std::uint32_t* __restrict__ scatter_idx,
    float* __restrict__ out_logp,
    const std::uint32_t* __restrict__ dst_arch_offsets,
    __half* __restrict__ out_cand_logp,
    int batch
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (b >= batch) {
        return;
    }
    const std::uint32_t out_i =
        (scatter_idx != nullptr) ? scatter_idx[b] : static_cast<std::uint32_t>(b);
    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 1) {
        if (lane == 0) {
            out_logp[out_i] = 0.0f;
        }
        return;
    }
    const std::uint32_t off = offsets[b];
    const int chosen = static_cast<int>(chosen_idx[b]);
    float mx = -INFINITY;
    float z_chosen = 0.0f;
    for (int k = lane; k < lc; k += 32) {
        const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
        mx = fmaxf(mx, z);
        if (k == chosen) {
            z_chosen = z;
        }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, s));
    }
    float sum_exp = 0.0f;
    for (int k = lane; k < lc; k += 32) {
        const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
        sum_exp += expf(z - mx);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sum_exp += __shfl_xor_sync(kFullMask, sum_exp, s);
    }
    const float lse = mx + logf(sum_exp);
    const float zc = __shfl_sync(kFullMask, z_chosen, chosen & 31);
    if (lane == 0) {
        out_logp[out_i] = zc - lse;
    }
    if (out_cand_logp != nullptr && dst_arch_offsets != nullptr) {
        const std::uint32_t dst_off = dst_arch_offsets[out_i];
        for (int k = lane; k < lc; k += 32) {
            out_cand_logp[dst_off + static_cast<std::uint32_t>(k)] =
                __float2half_rn(logits_f32[off + static_cast<std::uint32_t>(k)] - lse);
        }
    }
}

__global__ void __launch_bounds__(kWarpThreads) bc_eval_metrics_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ value_f32,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const float* __restrict__ target,
    int batch,
    int critic_classes,
    double* __restrict__ d_metrics7
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;

    __shared__ double sm_m[kWarpsPerBlock][7];
    if (b >= batch && lane < 7) {
        sm_m[warp][lane] = 0.0;
    }

    if (b < batch) {
        const int lc = static_cast<int>(legal_count[b]);
        const bool is_actor = (lc > 1);
        double ce = 0.0;
        double top1 = 0.0;
        double ent = 0.0;

        if (is_actor) {
            const std::uint32_t off = offsets[b];
            const int chosen = static_cast<int>(chosen_idx[b]);
            float mx = -INFINITY;
            int local_arg = lc;
            float z_chosen = 0.0f;
            for (int k = lane; k < lc; k += 32) {
                const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
                if (z > mx || (z == mx && k < local_arg)) {
                    mx = z;
                    local_arg = k;
                }
                if (k == chosen) {
                    z_chosen = z;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float omx = __shfl_xor_sync(kFullMask, mx, s);
                const int oarg = __shfl_xor_sync(kFullMask, local_arg, s);
                if (omx > mx || (omx == mx && oarg < local_arg)) {
                    mx = omx;
                    local_arg = oarg;
                }
            }
            float sum_exp = 0.0f;
            for (int k = lane; k < lc; k += 32) {
                sum_exp += expf(logits_f32[off + static_cast<std::uint32_t>(k)] - mx);
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                sum_exp += __shfl_xor_sync(kFullMask, sum_exp, s);
            }
            const float lse = mx + logf(sum_exp);
            const float inv_s = 1.0f / sum_exp;
            float ent_p = 0.0f;
            for (int k = lane; k < lc; k += 32) {
                const float lp = logits_f32[off + static_cast<std::uint32_t>(k)] - lse;
                ent_p -= (expf(logits_f32[off + static_cast<std::uint32_t>(k)] - mx) * inv_s) * lp;
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                ent_p += __shfl_xor_sync(kFullMask, ent_p, s);
            }
            const float zc = __shfl_sync(kFullMask, z_chosen, chosen & 31);
            ce = static_cast<double>(lse - zc);
            top1 = (local_arg == chosen) ? 1.0 : 0.0;
            ent = static_cast<double>(ent_p);
        }

        double v_loss = 0.0;
        double v_brier = 0.0;
        if (lane == 0 && value_f32 != nullptr && target != nullptr) {
            const float t = target[b];
            if (critic_classes == 4) {
                const int raw_cls = static_cast<int>(lroundf(1.5f - t));
                const int cls = (raw_cls < 0) ? 0 : ((raw_cls > 3) ? 3 : raw_cls);
                const std::size_t vb = static_cast<std::size_t>(b) * 4U;
                const float z0 = value_f32[vb + 0U];
                const float z1 = value_f32[vb + 1U];
                const float z2 = value_f32[vb + 2U];
                const float z3 = value_f32[vb + 3U];
                const float m = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                const float e0 = expf(z0 - m);
                const float e1 = expf(z1 - m);
                const float e2 = expf(z2 - m);
                const float e3 = expf(z3 - m);
                const float se = e0 + e1 + e2 + e3;
                const float inv_se = 1.0f / se;
                const float zc = (cls == 0) ? z0 : ((cls == 1) ? z1 : ((cls == 2) ? z2 : z3));
                v_loss = static_cast<double>((m + logf(se)) - zc);
                const float p0 = e0 * inv_se - ((cls == 0) ? 1.0f : 0.0f);
                const float p1 = e1 * inv_se - ((cls == 1) ? 1.0f : 0.0f);
                const float p2 = e2 * inv_se - ((cls == 2) ? 1.0f : 0.0f);
                const float p3 = e3 * inv_se - ((cls == 3) ? 1.0f : 0.0f);
                v_brier = static_cast<double>(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
            } else {
                const float diff = value_f32[b] - t;
                v_loss = 0.5 * static_cast<double>(diff) * static_cast<double>(diff);
                v_brier = static_cast<double>(diff) * static_cast<double>(diff);
            }
        }

        if (lane == 0) {
            sm_m[warp][0] = is_actor ? ce : 0.0;
            sm_m[warp][1] = is_actor ? top1 : 0.0;
            sm_m[warp][2] = is_actor ? ent : 0.0;
            sm_m[warp][3] = v_loss;
            sm_m[warp][4] = v_brier;
            sm_m[warp][5] = is_actor ? 1.0 : 0.0;
            sm_m[warp][6] = 1.0;
        }
    }
    __syncthreads();
    if (threadIdx.x < 7U && d_metrics7 != nullptr) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            tot += sm_m[w][threadIdx.x];
        }
        if (tot != 0.0) {
            atomicAdd(&d_metrics7[threadIdx.x], tot);
        }
    }
}

void cuda_check_v7_rl(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void copy_scratch_sync(
    void* dst,
    const void* src,
    std::size_t bytes,
    cudaStream_t stream,
    const char* tag
) {
    cuda_check_v7_rl(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream), tag);
    cuda_check_v7_rl(cudaStreamSynchronize(stream), tag);
}

}  // namespace

void launch_fill_terminal_targets_f32(
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    const std::uint8_t* d_ranks4,
    float* d_target,
    int num_dec,
    cudaStream_t stream
) {
    if (num_dec <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    fill_terminal_targets_f32_kernel<<<
        static_cast<unsigned int>((num_dec + 255) / 256),
        kThreads,
        0,
        stream>>>(d_slot, d_seat, d_ranks4, d_target, num_dec);
}

PpoAdvStats launch_prepare_ppo_advantages_and_weights(
    const PpoAdvConfig& cfg,
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    const std::uint8_t* d_legal_count,
    const std::uint8_t* d_round_id,
    const std::uint8_t* d_step_flags,
    const std::int32_t* d_prev_dec,
    const std::int32_t* d_traj_head,
    const std::uint8_t* d_ranks4,
    const float* d_old_logp,
    const float* d_old_value,
    const float* d_anchor_logp,
    float* d_target,
    float* d_adv,
    float* d_actor_weight,
    float* d_critic_weight,
    float* d_traj_critic_w,
    double* d_stats_scratch,
    cudaStream_t stream,
    double* h_pinned_scratch
) {
    PpoAdvStats stats{};
    if (cfg.games <= 0 || cfg.num_dec <= 0) {
        return stats;
    }
    const int num_traj = cfg.games * 4;
    auto* d_hist = reinterpret_cast<std::uint32_t*>(d_stats_scratch + kHistDoubleOff);
    auto* d_minmax = reinterpret_cast<std::uint32_t*>(d_stats_scratch + kMinMaxDoubleOff);
    auto* d_kept = reinterpret_cast<std::uint64_t*>(d_stats_scratch + kKeptDoubleOff);

    cuda_check_v7_rl(
        cudaMemsetAsync(d_stats_scratch, 0, kAdvScratchDoubles * sizeof(double), stream),
        "v7_rl zero scratch"
    );

    const unsigned int traj_blocks = static_cast<unsigned int>((num_traj + 255) / 256);
    compute_gae_and_stats_kernel<<<traj_blocks, 256U, 0, stream>>>(
        d_prev_dec,
        d_traj_head,
        d_ranks4,
        d_legal_count,
        d_old_logp,
        d_old_value,
        d_anchor_logp,
        d_target,
        d_adv,
        d_stats_scratch,
        num_traj,
        cfg.critic_classes,
        cfg.ppo_lambda,
        cfg.gamma,
        cfg.gae_lambda,
        cfg.kl_coef
    );

    const bool use_easyppo = cfg.easyppo_norm && (cfg.crn_group == 4) && ((cfg.games % 4) == 0) &&
        (d_traj_critic_w != nullptr);
    if (use_easyppo) {
        compute_easyppo_crn_weights_kernel<<<traj_blocks, 256U, 0, stream>>>(
            d_traj_head,
            d_ranks4,
            d_traj_critic_w,
            d_stats_scratch,
            num_traj,
            cfg.critic_classes,
            cfg.ppo_lambda
        );
        normalize_easyppo_crn_weights_kernel<<<traj_blocks, 256U, 0, stream>>>(
            d_traj_head,
            d_stats_scratch,
            d_traj_critic_w,
            d_minmax,
            num_traj
        );
    }

    const bool filter_actor = (cfg.actor_keep_frac < 0.999f) && (d_actor_weight != nullptr);
    const unsigned int dec_blocks = static_cast<unsigned int>((cfg.num_dec + 255) / 256);
    if (filter_actor) {
        build_abs_adv_hist_kernel<<<dec_blocks, 256U, 0, stream>>>(
            d_legal_count,
            d_round_id,
            d_step_flags,
            d_adv,
            d_hist,
            cfg.num_dec
        );
    }

    const bool split_regime = (cfg.sp_games > 0) && (cfg.sp_games < cfg.games);
    double* const r_out = d_stats_scratch + kRegimeDoubleOff;
    const RegimeAdvPtrs rptrs{d_slot, d_seat, d_legal_count, d_ranks4, d_old_value, d_adv, r_out};
    if (split_regime) {
        launch_collect_regime_adv_stats(cfg, rptrs, stream);
    }
    std::array<double, kAdvScratchDoubles> h_stack{};
    double* h_buf = (h_pinned_scratch != nullptr) ? h_pinned_scratch : h_stack.data();
    const std::size_t base_n = (use_easyppo || filter_actor) ? (kMinMaxDoubleOff + 1U) : 11U;
    const std::size_t copy_doubles = split_regime ? (kRegimeDoubleOff + 10U) : base_n;
    copy_scratch_sync(h_buf, d_stats_scratch, copy_doubles * sizeof(double), stream, "v7_rl stats");

    const double* h_stats = h_buf;
    std::array<std::uint32_t, kHistBins + 2> h_hist{};
    std::array<float, 2> h_mm{1.0f, 1.0f};
    if (filter_actor) {
        std::memcpy(h_hist.data(), h_buf + kHistDoubleOff, sizeof(h_hist));
    }
    if (use_easyppo) {
        std::memcpy(h_mm.data(), h_buf + kMinMaxDoubleOff, sizeof(h_mm));
    }

    const double cnt_all = h_stats[3];
    if (cnt_all > 0.0) {
        const double mean_u = h_stats[0] / cnt_all;
        const double var_u = std::max(0.0, (h_stats[1] / cnt_all) - mean_u * mean_u);
        const double mse_u = h_stats[2] / cnt_all;
        stats.critic_ev = 1.0 - mse_u / std::max(var_u, 1e-8);
    }
    const double cnt_act = h_stats[7];
    stats.actor_total = static_cast<std::uint64_t>(std::llround(cnt_act));
    if (cnt_act > 0.0) {
        stats.adv_mean = h_stats[4] / cnt_act;
        const double var_a =
            std::max(0.0, (h_stats[5] / cnt_act) - stats.adv_mean * stats.adv_mean);
        stats.adv_std = std::sqrt(var_a);
        stats.mean_kl_anchor = h_stats[6] / cnt_act;
        stats.mean_kl_anchor_abs = h_stats[10] / cnt_act;
    }
    if (use_easyppo && h_mm[1] >= h_mm[0]) {
        stats.critic_weight_min = static_cast<double>(h_mm[0]);
        stats.critic_weight_max = static_cast<double>(h_mm[1]);
    }

    if (split_regime) {
        populate_regime_adv_stats(h_buf + kRegimeDoubleOff, stats);
    }

    float abs_adv_tau = 0.0f;
    if (filter_actor) {
        const std::uint32_t n_hl = h_hist[kHistBins + 0];
        const std::uint32_t n_non_hl = h_hist[kHistBins + 1];
        const std::uint32_t n_tot = n_hl + n_non_hl;
        const auto want_tot = static_cast<std::int64_t>(
            std::ceil(static_cast<double>(cfg.actor_keep_frac) * static_cast<double>(n_tot))
        );
        const std::int64_t want_non_hl = want_tot - static_cast<std::int64_t>(n_hl);
        if (want_non_hl <= 0) {
            abs_adv_tau = 1e30f;
        } else if (want_non_hl >= static_cast<std::int64_t>(n_non_hl)) {
            abs_adv_tau = 0.0f;
        } else {
            std::int64_t cum = 0;
            int hit_bin = 0;
            for (int b = kHistBins - 1; b >= 0; --b) {
                cum += static_cast<std::int64_t>(h_hist[static_cast<std::size_t>(b)]);
                if (cum >= want_non_hl) {
                    hit_bin = b;
                    break;
                }
            }
            if (hit_bin > 0) {
                const double log_lo = -4.0 +
                    static_cast<double>(hit_bin - 1) * (6.0 / static_cast<double>(kHistBins - 2));
                abs_adv_tau = static_cast<float>(std::pow(10.0, log_lo));
            }
        }
    }

    finalize_adv_and_weights_kernel<<<dec_blocks, 256U, 0, stream>>>(
        d_slot,
        d_seat,
        d_legal_count,
        d_round_id,
        d_step_flags,
        use_easyppo ? d_traj_critic_w : nullptr,
        d_adv,
        d_actor_weight,
        d_critic_weight,
        d_kept,
        cfg.num_dec,
        cfg.adv_norm && !split_regime,
        static_cast<float>(stats.adv_mean),
        static_cast<float>(stats.adv_std),
        filter_actor,
        abs_adv_tau
    );
    if (cfg.adv_norm && split_regime) {
        launch_apply_regime_adv_norm(rptrs, cfg, stats, h_buf + kRegimeDoubleOff, stream);
    }
    copy_scratch_sync(h_buf + kKeptDoubleOff, d_kept, sizeof(std::uint64_t), stream, "v7_rl kept");
    std::uint64_t h_kept = 0U;
    std::memcpy(&h_kept, h_buf + kKeptDoubleOff, sizeof(h_kept));
    stats.actor_kept = h_kept;
    stats.actor_kept_frac = (stats.actor_total > 0U)
        ? (static_cast<double>(h_kept) / static_cast<double>(stats.actor_total))
        : 1.0;
    return stats;
}

void launch_compute_anchor_logp(
    const float* logits_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    float* out_logp,
    int batch,
    cudaStream_t stream,
    const std::uint32_t* scatter_idx,
    const std::uint32_t* dst_arch_offsets,
    __half* out_cand_logp
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(batch) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    compute_anchor_logp_kernel<<<blocks, kWarpThreads, 0, stream>>>(
        logits_f32,
        offsets,
        legal_count,
        chosen_idx,
        scatter_idx,
        out_logp,
        dst_arch_offsets,
        out_cand_logp,
        batch
    );
}

void launch_bc_eval_metrics(
    const float* logits_f32,
    const float* value_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    int batch,
    int critic_classes,
    double* d_metrics7,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(batch) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    bc_eval_metrics_kernel<<<blocks, kWarpThreads, 0, stream>>>(
        logits_f32,
        value_f32,
        offsets,
        legal_count,
        chosen_idx,
        target,
        batch,
        critic_classes,
        d_metrics7
    );
}

}  // namespace hydra3::kernels
