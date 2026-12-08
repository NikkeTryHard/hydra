#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kBeliefThreads = 256;
constexpr int kBeliefWarps = kBeliefThreads / 32;
constexpr int kBeliefTiles = 34;
constexpr int kBeliefSeatsB1 = 4;
constexpr int kBeliefOpps = 3;
constexpr int kBeliefB1Pairs = kBeliefTiles * kBeliefSeatsB1;  // 136
constexpr int kBeliefB2bPairs = kBeliefOpps * kBeliefTiles;  // 102
constexpr int kMaxRankSmem = 128;
constexpr unsigned int kLossMaxCtas = 64U;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_stable(float z) {
    if (z >= 0.0F) {
        return 1.0F / (1.0F + expf(-z));
    }
    const float ez = expf(z);
    return ez / (1.0F + ez);
}

__device__ __forceinline__ float bce_with_logits_stable(float z, float y) {
    return fmaxf(z, 0.0F) - z * y + log1pf(expf(-fabsf(z)));
}

}  // namespace

// Strictly separate bilinear projections for B1 ([B, 34, 4]) and B2b ([B, 3, 34]).
// 1 CTA (256 threads) per batch row: tids 0..135 compute B1, tids 136..237 compute B2b.
__global__ void __launch_bounds__(kBeliefThreads, 4) v71_belief_bilinear_fwd_kernel(
    BeliefV71Config cfg,
    BeliefV71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch || cfg.rank <= 0) {
        return;
    }

    __shared__ float s_b1_seat[kBeliefSeatsB1][kMaxRankSmem];
    __shared__ float s_b2b_seat[kBeliefOpps][kMaxRankSmem];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t r_sz = static_cast<std::size_t>(cfg.rank);
    const int cache_r = (cfg.rank < kMaxRankSmem) ? cfg.rank : kMaxRankSmem;
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));

    const bool do_b1 = (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool do_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);

    const std::size_t b1_seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefSeatsB1) * r_sz;
    const std::size_t b2b_seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefOpps) * r_sz;

    if (do_b1) {
        for (int idx = tid; idx < kBeliefSeatsB1 * cache_r; idx += kBeliefThreads) {
            const int s = idx / cache_r;
            const int r = idx - s * cache_r;
            s_b1_seat[s][r] = v.b1_seat
                                  [b1_seat_base + static_cast<std::size_t>(s) * r_sz +
                                   static_cast<std::size_t>(r)];
        }
    }
    if (do_b2b) {
        for (int idx = tid; idx < kBeliefOpps * cache_r; idx += kBeliefThreads) {
            const int o = idx / cache_r;
            const int r = idx - o * cache_r;
            s_b2b_seat[o][r] = v.b2b_seat
                                   [b2b_seat_base + static_cast<std::size_t>(o) * r_sz +
                                    static_cast<std::size_t>(r)];
        }
    }
    __syncthreads();

    if (tid < kBeliefB1Pairs) {
        if (do_b1) {
            const int t = tid / kBeliefSeatsB1;
            const int s = tid - t * kBeliefSeatsB1;
            const std::size_t tile_off =
                (static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefTiles) +
                 static_cast<std::size_t>(t)) *
                r_sz;
            const std::size_t seat_off = b1_seat_base + static_cast<std::size_t>(s) * r_sz;
            float dot = 0.0F;
            for (int r = 0; r < cache_r; ++r) {
                dot += v.b1_tile[tile_off + static_cast<std::size_t>(r)] * s_b1_seat[s][r];
            }
            for (int r = cache_r; r < cfg.rank; ++r) {
                dot += v.b1_tile[tile_off + static_cast<std::size_t>(r)] *
                    v.b1_seat[seat_off + static_cast<std::size_t>(r)];
            }
            const float bias = (v.b1_bias != nullptr) ? v.b1_bias[s] : 0.0F;
            const std::size_t out_idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB1Pairs) +
                static_cast<std::size_t>(tid);
            v.b1_logits_out[out_idx] = dot * inv_sqrt_r + bias;
        }
    } else if (tid < kBeliefB1Pairs + kBeliefB2bPairs) {
        if (do_b2b) {
            const int idx = tid - kBeliefB1Pairs;
            const int o = idx / kBeliefTiles;
            const int t = idx - o * kBeliefTiles;
            const std::size_t tile_off =
                (static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefTiles) +
                 static_cast<std::size_t>(t)) *
                r_sz;
            const std::size_t seat_off = b2b_seat_base + static_cast<std::size_t>(o) * r_sz;
            float dot = 0.0F;
            for (int r = 0; r < cache_r; ++r) {
                dot += v.b2b_tile[tile_off + static_cast<std::size_t>(r)] * s_b2b_seat[o][r];
            }
            for (int r = cache_r; r < cfg.rank; ++r) {
                dot += v.b2b_tile[tile_off + static_cast<std::size_t>(r)] *
                    v.b2b_seat[seat_off + static_cast<std::size_t>(r)];
            }
            const float bias = (v.b2b_bias != nullptr) ? v.b2b_bias[0] : 0.0F;
            const std::size_t out_idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB2bPairs) +
                static_cast<std::size_t>(idx);
            v.b2b_logits_out[out_idx] = dot * inv_sqrt_r + bias;
        }
    }
}

// Separate backward for B1 and B2b bilinear projections.
__global__ void __launch_bounds__(kBeliefThreads, 4) v71_belief_bilinear_bwd_kernel(
    BeliefV71Config cfg,
    BeliefV71BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch || cfg.rank <= 0) {
        return;
    }

    __shared__ float s_db1[kBeliefTiles][kBeliefSeatsB1];
    __shared__ float s_db2b[kBeliefOpps][kBeliefTiles];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t r_sz = static_cast<std::size_t>(cfg.rank);
    const float inv_sqrt_r = rsqrtf(static_cast<float>(cfg.rank));

    if (tid < kBeliefB1Pairs) {
        const int t = tid / kBeliefSeatsB1;
        const int s = tid - t * kBeliefSeatsB1;
        const std::size_t idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB1Pairs) +
            static_cast<std::size_t>(tid);
        s_db1[t][s] = (v.db1_logits != nullptr) ? (v.db1_logits[idx] * inv_sqrt_r) : 0.0F;
    } else if (tid < kBeliefB1Pairs + kBeliefB2bPairs) {
        const int loc = tid - kBeliefB1Pairs;
        const int o = loc / kBeliefTiles;
        const int t = loc - o * kBeliefTiles;
        const std::size_t idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB2bPairs) +
            static_cast<std::size_t>(loc);
        s_db2b[o][t] = (v.db2b_logits != nullptr) ? (v.db2b_logits[idx] * inv_sqrt_r) : 0.0F;
    }
    __syncthreads();

    // Accumulate exact unscaled bias gradients across batch.
    if (tid < kBeliefSeatsB1 && v.db1_bias != nullptr && v.db1_logits != nullptr) {
        const std::size_t base =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB1Pairs);
        float sum_b = 0.0F;
        for (int t = 0; t < kBeliefTiles; ++t) {
            sum_b += v.db1_logits[base + static_cast<std::size_t>(t * kBeliefSeatsB1 + tid)];
        }
        if (sum_b != 0.0F) {
            atomicAdd(&v.db1_bias[tid], sum_b);
        }
    } else if (tid == kBeliefSeatsB1 && v.db2b_bias != nullptr && v.db2b_logits != nullptr) {
        const std::size_t base =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB2bPairs);
        float sum_b = 0.0F;
        for (int idx = 0; idx < kBeliefB2bPairs; ++idx) {
            sum_b += v.db2b_logits[base + static_cast<std::size_t>(idx)];
        }
        if (sum_b != 0.0F) {
            atomicAdd(&v.db2b_bias[0], sum_b);
        }
    }

    const std::size_t tile_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefTiles) * r_sz;
    const std::size_t b1_seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefSeatsB1) * r_sz;
    const std::size_t b2b_seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefOpps) * r_sz;

    if (v.db1_tile != nullptr && v.b1_seat != nullptr) {
        for (int idx = tid; idx < kBeliefTiles * cfg.rank; idx += kBeliefThreads) {
            const int t = idx / cfg.rank;
            const int r = idx - t * cfg.rank;
            float acc = 0.0F;
#pragma unroll
            for (int s = 0; s < kBeliefSeatsB1; ++s) {
                acc += s_db1[t][s] *
                    v.b1_seat
                        [b1_seat_base + static_cast<std::size_t>(s) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            v.db1_tile[tile_base + static_cast<std::size_t>(idx)] = acc;
        }
    }

    if (v.db1_seat != nullptr && v.b1_tile != nullptr) {
        for (int idx = tid; idx < kBeliefSeatsB1 * cfg.rank; idx += kBeliefThreads) {
            const int s = idx / cfg.rank;
            const int r = idx - s * cfg.rank;
            float acc = 0.0F;
            for (int t = 0; t < kBeliefTiles; ++t) {
                acc += s_db1[t][s] *
                    v.b1_tile
                        [tile_base + static_cast<std::size_t>(t) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            v.db1_seat[b1_seat_base + static_cast<std::size_t>(idx)] = acc;
        }
    }

    if (v.db2b_tile != nullptr && v.b2b_seat != nullptr) {
        for (int idx = tid; idx < kBeliefTiles * cfg.rank; idx += kBeliefThreads) {
            const int t = idx / cfg.rank;
            const int r = idx - t * cfg.rank;
            float acc = 0.0F;
#pragma unroll
            for (int o = 0; o < kBeliefOpps; ++o) {
                acc += s_db2b[o][t] *
                    v.b2b_seat
                        [b2b_seat_base + static_cast<std::size_t>(o) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            v.db2b_tile[tile_base + static_cast<std::size_t>(idx)] = acc;
        }
    }

    if (v.db2b_seat != nullptr && v.b2b_tile != nullptr) {
        for (int idx = tid; idx < kBeliefOpps * cfg.rank; idx += kBeliefThreads) {
            const int o = idx / cfg.rank;
            const int r = idx - o * cfg.rank;
            float acc = 0.0F;
            for (int t = 0; t < kBeliefTiles; ++t) {
                acc += s_db2b[o][t] *
                    v.b2b_tile
                        [tile_base + static_cast<std::size_t>(t) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            v.db2b_seat[b2b_seat_base + static_cast<std::size_t>(idx)] = acc;
        }
    }
}

// Strictly MEAN-reduced B1 (4-class CE), B2a (tenpai BCE), B2b (tenpai-conditioned wait BCE).
__global__ void __launch_bounds__(kBeliefThreads, 4) v71_belief_loss_bwd_kernel(
    BeliefV71Config cfg,
    BeliefV71LossViews v
) {
    __shared__ float s_red[kBeliefWarps][3];
    __shared__ float s_inv[3];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Pass 1: exact global active weight denominators for B1, B2a, B2b.
    float loc_d0 = 0.0F;
    float loc_d1 = 0.0F;
    float loc_d2 = 0.0F;
    for (int i = tid; i < cfg.batch; i += kBeliefThreads) {
        const float rw = (v.row_weights != nullptr) ? fmaxf(v.row_weights[i], 0.0F) : 1.0F;
        if (rw <= 0.0F) {
            continue;
        }
        if (v.b1_logits != nullptr && v.b1_target != nullptr) {
            const std::size_t b1_off =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(kBeliefTiles);
            int valid_b1 = 0;
            for (int t = 0; t < kBeliefTiles; ++t) {
                if (v.b1_target[b1_off + static_cast<std::size_t>(t)] < 4U) {
                    ++valid_b1;
                }
            }
            loc_d0 += rw * static_cast<float>(valid_b1);
        }
        if (v.b2a_target != nullptr) {
            const std::size_t b2a_off =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(kBeliefOpps);
#pragma unroll
            for (int o = 0; o < kBeliefOpps; ++o) {
                const std::uint8_t tg = v.b2a_target[b2a_off + static_cast<std::size_t>(o)];
                if (v.b2a_logits != nullptr && tg <= 1U) {
                    loc_d1 += rw;
                }
                if (v.b2b_logits != nullptr && v.b2b_wait_mask != nullptr && tg == 1U) {
                    loc_d2 += rw * static_cast<float>(kBeliefTiles);
                }
            }
        }
    }

    loc_d0 = warp_sum_f32(loc_d0);
    loc_d1 = warp_sum_f32(loc_d1);
    loc_d2 = warp_sum_f32(loc_d2);
    if (lane == 0) {
        s_red[warp][0] = loc_d0;
        s_red[warp][1] = loc_d1;
        s_red[warp][2] = loc_d2;
    }
    __syncthreads();

    if (warp == 0 && lane < 3) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kBeliefWarps; ++w) {
            tot += s_red[w][lane];
        }
        s_inv[lane] = (tot > 0.0F) ? (1.0F / tot) : 0.0F;
    }
    __syncthreads();

    const float inv_b1 = s_inv[0];
    const float inv_b2a = s_inv[1];
    const float inv_b2b = s_inv[2];

    // Pass 2: compute exact losses and gradients across CTA-assigned rows.
    float loss_b1 = 0.0F;
    float loss_b2a = 0.0F;
    float loss_b2b = 0.0F;

    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += static_cast<int>(gridDim.x)) {
        const float rw = (v.row_weights != nullptr) ? fmaxf(v.row_weights[b], 0.0F) : 1.0F;

        if (tid < kBeliefTiles) {
            const int t = tid;
            const std::size_t t_idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefTiles) +
                static_cast<std::size_t>(t);
            const std::size_t l_off = t_idx * static_cast<std::size_t>(kBeliefSeatsB1);
            const bool valid =
                (v.b1_logits != nullptr && v.b1_target != nullptr && rw > 0.0F &&
                 v.b1_target[t_idx] < 4U);
            if (valid) {
                const int tgt = static_cast<int>(v.b1_target[t_idx]);
                const float z0 = v.b1_logits[l_off + 0U];
                const float z1 = v.b1_logits[l_off + 1U];
                const float z2 = v.b1_logits[l_off + 2U];
                const float z3 = v.b1_logits[l_off + 3U];
                const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                const float e0 = expf(z0 - mx);
                const float e1 = expf(z1 - mx);
                const float e2 = expf(z2 - mx);
                const float e3 = expf(z3 - mx);
                const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
                const float inv_se = 1.0F / se;
                const float z_tgt = (tgt == 0) ? z0 : ((tgt == 1) ? z1 : ((tgt == 2) ? z2 : z3));
                loss_b1 += rw * inv_b1 * (mx + logf(se) - z_tgt);
                if (v.db1_logits != nullptr) {
                    const float sc = cfg.w_b1 * rw * inv_b1;
                    v.db1_logits[l_off + 0U] = sc * (e0 * inv_se - ((tgt == 0) ? 1.0F : 0.0F));
                    v.db1_logits[l_off + 1U] = sc * (e1 * inv_se - ((tgt == 1) ? 1.0F : 0.0F));
                    v.db1_logits[l_off + 2U] = sc * (e2 * inv_se - ((tgt == 2) ? 1.0F : 0.0F));
                    v.db1_logits[l_off + 3U] = sc * (e3 * inv_se - ((tgt == 3) ? 1.0F : 0.0F));
                }
            } else if (v.db1_logits != nullptr) {
                v.db1_logits[l_off + 0U] = 0.0F;
                v.db1_logits[l_off + 1U] = 0.0F;
                v.db1_logits[l_off + 2U] = 0.0F;
                v.db1_logits[l_off + 3U] = 0.0F;
            }
        } else if (tid < kBeliefTiles + kBeliefOpps) {
            const int o = tid - kBeliefTiles;
            const std::size_t idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefOpps) +
                static_cast<std::size_t>(o);
            const bool valid =
                (v.b2a_logits != nullptr && v.b2a_target != nullptr && rw > 0.0F &&
                 v.b2a_target[idx] <= 1U);
            if (valid) {
                const float y = static_cast<float>(v.b2a_target[idx]);
                const float z = v.b2a_logits[idx];
                loss_b2a += rw * inv_b2a * bce_with_logits_stable(z, y);
                if (v.db2a_logits != nullptr) {
                    v.db2a_logits[idx] = cfg.w_b2a * rw * inv_b2a * (sigmoid_stable(z) - y);
                }
            } else if (v.db2a_logits != nullptr) {
                v.db2a_logits[idx] = 0.0F;
            }
        } else if (tid < kBeliefTiles + kBeliefOpps + kBeliefB2bPairs) {
            const int loc = tid - (kBeliefTiles + kBeliefOpps);
            const int o = loc / kBeliefTiles;
            const int t = loc - o * kBeliefTiles;
            const std::size_t opp_idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefOpps) +
                static_cast<std::size_t>(o);
            const std::size_t log_idx =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kBeliefB2bPairs) +
                static_cast<std::size_t>(loc);
            const bool valid =
                (v.b2b_logits != nullptr && v.b2a_target != nullptr && v.b2b_wait_mask != nullptr &&
                 rw > 0.0F && v.b2a_target[opp_idx] == 1U);
            if (valid) {
                const float y =
                    (((v.b2b_wait_mask[opp_idx] >> static_cast<unsigned int>(t)) & 1ULL) != 0ULL)
                    ? 1.0F
                    : 0.0F;
                const float z = v.b2b_logits[log_idx];
                loss_b2b += rw * inv_b2b * bce_with_logits_stable(z, y);
                if (v.db2b_logits != nullptr) {
                    v.db2b_logits[log_idx] = cfg.w_b2b * rw * inv_b2b * (sigmoid_stable(z) - y);
                }
            } else if (v.db2b_logits != nullptr) {
                v.db2b_logits[log_idx] = 0.0F;
            }
        }
    }

    if (v.d_losses_out != nullptr) {
        loss_b1 = warp_sum_f32(loss_b1);
        loss_b2a = warp_sum_f32(loss_b2a);
        loss_b2b = warp_sum_f32(loss_b2b);
        if (lane == 0) {
            s_red[warp][0] = loss_b1;
            s_red[warp][1] = loss_b2a;
            s_red[warp][2] = loss_b2b;
        }
        __syncthreads();
        if (warp == 0 && lane < 3) {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < kBeliefWarps; ++w) {
                tot += s_red[w][lane];
            }
            if (tot != 0.0F) {
                atomicAdd(&v.d_losses_out[lane], tot);
            }
        }
    }
}

void launch_v71_belief_bilinear_fwd(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.rank <= 0) {
        return;
    }
    const bool has_b1 =
        (v.b1_tile != nullptr && v.b1_seat != nullptr && v.b1_logits_out != nullptr);
    const bool has_b2b =
        (v.b2b_tile != nullptr && v.b2b_seat != nullptr && v.b2b_logits_out != nullptr);
    if (!has_b1 && !has_b2b) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_belief_bilinear_fwd_h100(cfg, v, s)) {
        return;
    }
    v71_belief_bilinear_fwd_kernel<<<static_cast<unsigned int>(cfg.batch), kBeliefThreads, 0, s>>>(
        cfg,
        v
    );
}

void launch_v71_belief_bilinear_bwd(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.rank <= 0) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_belief_bilinear_bwd_h100(cfg, v, s)) {
        return;
    }
    v71_belief_bilinear_bwd_kernel<<<static_cast<unsigned int>(cfg.batch), kBeliefThreads, 0, s>>>(
        cfg,
        v
    );
}

void launch_v71_belief_loss_bwd(
    const BeliefV71Config& cfg,
    const BeliefV71LossViews& v,
    cudaStream_t s
) {
    if (v.d_losses_out != nullptr) {
        (void)cudaMemsetAsync(v.d_losses_out, 0, 3U * sizeof(float), s);
    }
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(cfg.batch) < kLossMaxCtas)
        ? static_cast<unsigned int>(cfg.batch)
        : kLossMaxCtas;
    v71_belief_loss_bwd_kernel<<<blocks, kBeliefThreads, 0, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
