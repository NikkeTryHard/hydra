#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_opt_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kBeliefBlockThreads = 256;
constexpr int kDeltaNetBlockThreads = 128;
constexpr int kMaxBilinearRankSmem = 128;
constexpr float kFuritenMaskedLogit = -20.0f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

}  // namespace

// Tier-A bilinear belief heads (B1-B4 + sanitized B2_pub):
//   - B1: unified [4 x 37] unseen-tile conservation logits (NEVER zeros furiten ownership!).
//   - B2a: [3 x 34] structural tenpai wait logits.
//   - B2b: [3 x 34] public furiten_by_discard-masked legal Ron danger logits.
//   - B3: [6] normalized Fine-Gray CIF probabilities.
//   - B4: [3] non-negative expected opponent-held hidden dora counts.
__global__ void __launch_bounds__(kBeliefBlockThreads, 4) v8_belief_b1_b4_fwd_kernel(
    const float* __restrict__ seat_proj,
    const float* __restrict__ tile_proj,
    const float* __restrict__ b1_bias,
    const float* __restrict__ b2_weights,
    const float* __restrict__ b3_logits_in,
    const float* __restrict__ b4_logits_in,
    const std::uint8_t* __restrict__ public_mask_opt,
    float* __restrict__ b1_logits_4x37_out,
    float* __restrict__ b2a_wait_out,
    float* __restrict__ b2b_danger_out,
    float* __restrict__ b3_cif_out,
    float* __restrict__ b4_dora_out,
    int batch,
    int rank
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch || rank <= 0) {
        return;
    }

    __shared__ float s_seat[detail::kBeliefZones][kMaxBilinearRankSmem];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t r_sz = static_cast<std::size_t>(rank);
    const std::size_t seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(detail::kBeliefZones) * r_sz;
    const std::size_t tile_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(detail::kBeliefFaces37) * r_sz;
    const int cache_rank = (rank < kMaxBilinearRankSmem) ? rank : kMaxBilinearRankSmem;

    for (int idx = tid; idx < detail::kBeliefZones * cache_rank; idx += kBeliefBlockThreads) {
        const int z = idx / cache_rank;
        const int r = idx - z * cache_rank;
        s_seat[z][r] =
            seat_proj[seat_base + static_cast<std::size_t>(z) * r_sz + static_cast<std::size_t>(r)];
    }
    __syncthreads();

    const float inv_sqrt_r = rsqrtf(static_cast<float>(rank));
    const int total_pairs = detail::kBeliefZones * detail::kBeliefFaces37;  // 148
    if (tid < total_pairs) {
        const int z = tid / detail::kBeliefFaces37;
        const int f = tid - z * detail::kBeliefFaces37;
        const std::size_t t_off = tile_base + static_cast<std::size_t>(f) * r_sz;
        const std::size_t s_off = seat_base + static_cast<std::size_t>(z) * r_sz;

        float dot = 0.0f;
        for (int r = 0; r < cache_rank; ++r) {
            dot += s_seat[z][r] * tile_proj[t_off + static_cast<std::size_t>(r)];
        }
        for (int r = cache_rank; r < rank; ++r) {
            dot += seat_proj[s_off + static_cast<std::size_t>(r)] *
                tile_proj[t_off + static_cast<std::size_t>(r)];
        }
        const float scaled = dot * inv_sqrt_r;
        const std::size_t out_b1_idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(total_pairs) +
            static_cast<std::size_t>(tid);
        if (b1_logits_4x37_out != nullptr) {
            const float bias = (b1_bias != nullptr) ? b1_bias[tid] : 0.0f;
            b1_logits_4x37_out[out_b1_idx] = scaled + bias;
        }
        if (z < detail::kBeliefOpponents && f < detail::kBeliefTileFaces34) {
            const std::size_t b2_idx = static_cast<std::size_t>(b) *
                    static_cast<std::size_t>(
                                           detail::kBeliefOpponents * detail::kBeliefTileFaces34
                    ) +
                static_cast<std::size_t>(z * detail::kBeliefTileFaces34 + f);
            const float wa = (b2_weights != nullptr) ? b2_weights[z * 2 + 0] : 1.0f;
            const float wb = (b2_weights != nullptr) ? b2_weights[z * 2 + 1] : 1.0f;
            if (b2a_wait_out != nullptr) {
                b2a_wait_out[b2_idx] = wa * scaled;
            }
            if (b2b_danger_out != nullptr) {
                const bool pub_furiten =
                    (public_mask_opt != nullptr) && (public_mask_opt[b2_idx] != 0U);
                b2b_danger_out[b2_idx] = pub_furiten ? kFuritenMaskedLogit : (wb * scaled);
            }
        }
    } else if (tid == total_pairs) {
        if (b3_logits_in != nullptr && b3_cif_out != nullptr) {
            const std::size_t off6 = static_cast<std::size_t>(b) * 6U;
            float mx = b3_logits_in[off6];
#pragma unroll
            for (int c = 1; c < 6; ++c) {
                mx = fmaxf(mx, b3_logits_in[off6 + static_cast<std::size_t>(c)]);
            }
            float sum_e = 0.0f;
            float ex[6]{};
#pragma unroll
            for (int c = 0; c < 6; ++c) {
                ex[c] = expf(b3_logits_in[off6 + static_cast<std::size_t>(c)] - mx);
                sum_e += ex[c];
            }
            const float inv_se = 1.0f / fmaxf(sum_e, 1.0e-30f);
#pragma unroll
            for (int c = 0; c < 6; ++c) {
                b3_cif_out[off6 + static_cast<std::size_t>(c)] = ex[c] * inv_se;
            }
        }
        if (b4_logits_in != nullptr && b4_dora_out != nullptr) {
            const std::size_t off3 = static_cast<std::size_t>(b) * 3U;
#pragma unroll
            for (int o = 0; o < 3; ++o) {
                const float x = b4_logits_in[off3 + static_cast<std::size_t>(o)];
                // Numerically stable softplus ensuring non-negative hidden dora expectation.
                const float sp = (x > 20.0f) ? x : log1pf(expf(fmaxf(x, -20.0f)));
                b4_dora_out[off3 + static_cast<std::size_t>(o)] = sp;
            }
        }
    }
}

__global__ void __launch_bounds__(kBeliefBlockThreads, 4) v8_belief_b1_b4_bwd_kernel(
    const float* __restrict__ d_b1_logits_4x37,
    const float* __restrict__ d_b2a_wait,
    const float* __restrict__ d_b2b_danger,
    const float* __restrict__ seat_proj,
    const float* __restrict__ tile_proj,
    const float* __restrict__ b2_weights,
    const std::uint8_t* __restrict__ public_mask_opt,
    float* __restrict__ d_seat_proj_out,
    float* __restrict__ d_tile_proj_out,
    float* __restrict__ d_b1_bias_f32,
    float* __restrict__ d_b2_weights_out,
    int batch,
    int rank
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch || rank <= 0) {
        return;
    }

    __shared__ float s_grad[detail::kBeliefZones][detail::kBeliefFaces37];
    __shared__ float s_db2[detail::kBeliefOpponents][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int total_pairs = detail::kBeliefZones * detail::kBeliefFaces37;
    const float inv_sqrt_r = rsqrtf(static_cast<float>(rank));
    const std::size_t r_sz = static_cast<std::size_t>(rank);
    const std::size_t seat_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(detail::kBeliefZones) * r_sz;
    const std::size_t tile_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(detail::kBeliefFaces37) * r_sz;

    if (d_b2_weights_out != nullptr) {
        if (tid < detail::kBeliefOpponents * 2) {
            s_db2[tid >> 1][tid & 1] = 0.0f;
        }
        __syncthreads();
    }

    if (tid < total_pairs) {
        const int z = tid / detail::kBeliefFaces37;
        const int f = tid - z * detail::kBeliefFaces37;
        const std::size_t b1_idx =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(total_pairs) +
            static_cast<std::size_t>(tid);
        const float gb1 = (d_b1_logits_4x37 != nullptr) ? d_b1_logits_4x37[b1_idx] : 0.0f;
        float gtot = gb1;
        if (z < detail::kBeliefOpponents && f < detail::kBeliefTileFaces34) {
            const std::size_t b2_idx = static_cast<std::size_t>(b) *
                    static_cast<std::size_t>(
                                           detail::kBeliefOpponents * detail::kBeliefTileFaces34
                    ) +
                static_cast<std::size_t>(z * detail::kBeliefTileFaces34 + f);
            const float wa = (b2_weights != nullptr) ? b2_weights[z * 2 + 0] : 1.0f;
            const float wb = (b2_weights != nullptr) ? b2_weights[z * 2 + 1] : 1.0f;
            const bool pub_furiten =
                (public_mask_opt != nullptr) && (public_mask_opt[b2_idx] != 0U);
            const float ga = (d_b2a_wait != nullptr) ? d_b2a_wait[b2_idx] : 0.0f;
            const float gb = (d_b2b_danger != nullptr) ? d_b2b_danger[b2_idx] : 0.0f;
            gtot += detail::belief_b2_grad_term(ga, gb, wa, wb, pub_furiten);
            if (d_b2_weights_out != nullptr && (ga != 0.0f || (!pub_furiten && gb != 0.0f))) {
                const std::size_t s_off = seat_base + static_cast<std::size_t>(z) * r_sz;
                const std::size_t t_off = tile_base + static_cast<std::size_t>(f) * r_sz;
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    dot += seat_proj[s_off + static_cast<std::size_t>(r)] *
                        tile_proj[t_off + static_cast<std::size_t>(r)];
                }
                const float scaled = dot * inv_sqrt_r;
                if (ga != 0.0f) {
                    atomicAdd(&s_db2[z][0], ga * scaled);
                }
                if (!pub_furiten && gb != 0.0f) {
                    atomicAdd(&s_db2[z][1], gb * scaled);
                }
            }
        }
        s_grad[z][f] = gtot * inv_sqrt_r;
        if (d_b1_bias_f32 != nullptr && gb1 != 0.0f) {
            atomicAdd(&d_b1_bias_f32[tid], gb1);
        }
    }
    __syncthreads();

    if (d_b2_weights_out != nullptr && tid < detail::kBeliefOpponents * 2) {
        const float db2 = s_db2[tid >> 1][tid & 1];
        if (db2 != 0.0f) {
            atomicAdd(&d_b2_weights_out[tid], db2);
        }
    }

    if (d_seat_proj_out != nullptr) {
        for (int idx = tid; idx < detail::kBeliefZones * rank; idx += kBeliefBlockThreads) {
            const int z = idx / rank;
            const int r = idx - z * rank;
            float acc = 0.0f;
            for (int f = 0; f < detail::kBeliefFaces37; ++f) {
                acc += s_grad[z][f] *
                    tile_proj
                        [tile_base + static_cast<std::size_t>(f) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            d_seat_proj_out
                [seat_base + static_cast<std::size_t>(z) * r_sz + static_cast<std::size_t>(r)] =
                    acc;
        }
    }

    if (d_tile_proj_out != nullptr) {
        for (int idx = tid; idx < detail::kBeliefFaces37 * rank; idx += kBeliefBlockThreads) {
            const int f = idx / rank;
            const int r = idx - f * rank;
            float acc = 0.0f;
#pragma unroll
            for (int z = 0; z < detail::kBeliefZones; ++z) {
                acc += s_grad[z][f] *
                    seat_proj
                        [seat_base + static_cast<std::size_t>(z) * r_sz +
                         static_cast<std::size_t>(r)];
            }
            d_tile_proj_out
                [tile_base + static_cast<std::size_t>(f) * r_sz + static_cast<std::size_t>(r)] =
                    acc;
        }
    }
}

// Frozen 16x16 MIRAS-Yaad Huber-clipped + LaCT L2-sphere-capped Event-Gated DeltaNet.
// 3 opponents x 16x16 FP32 = 3 KB/table (48 MiB @ 16k arenas, zero self-seat waste).
// 1 CTA (128 threads = 4 warps) per table: warps 0..2 each own 1 opponent's 16x16 matrix.
__global__ void __launch_bounds__(kDeltaNetBlockThreads, 8) v8_deltanet_m2_16x16_step_kernel(
    const float* __restrict__ key_3x16,
    const float* __restrict__ val_3x16,
    const float* __restrict__ gate_3,
    const float* __restrict__ decay_3,
    float* __restrict__ state_3x16x16_io,
    float* __restrict__ out_3x16,
    int tables,
    float huber_delta,
    float sphere_cap
) {
    const int table = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (table >= tables || warp >= detail::kDeltaNetOpponents) {
        return;
    }

    __shared__ float s_k[detail::kDeltaNetOpponents][detail::kDeltaNetDim];

    const std::size_t opp_idx =
        static_cast<std::size_t>(table) * 3U + static_cast<std::size_t>(warp);
    const std::size_t kv_base = opp_idx * 16U;
    const std::size_t st_base = opp_idx * 256U;

    const float k_raw = (lane < 16) ? key_3x16[kv_base + static_cast<std::size_t>(lane)] : 0.0f;
    const float k_sq = warp_sum(k_raw * k_raw);
    const float inv_kn = rsqrtf(fmaxf(k_sq, 1.0e-12f));
    if (lane < 16) {
        s_k[warp][lane] = k_raw * inv_kn;
    }
    __syncwarp(kFullMask);

    // Each lane owns 8 contiguous columns of one row: row r = lane >> 1, c0 = (lane & 1) * 8.
    const int row = lane >> 1;
    const int c0 = (lane & 1) * 8;
    const std::size_t row_off =
        st_base + static_cast<std::size_t>(row) * 16U + static_cast<std::size_t>(c0);

    float s0 = state_3x16x16_io[row_off + 0U];
    float s1 = state_3x16x16_io[row_off + 1U];
    float s2 = state_3x16x16_io[row_off + 2U];
    float s3 = state_3x16x16_io[row_off + 3U];
    float s4 = state_3x16x16_io[row_off + 4U];
    float s5 = state_3x16x16_io[row_off + 5U];
    float s6 = state_3x16x16_io[row_off + 6U];
    float s7 = state_3x16x16_io[row_off + 7U];

    const float k0 = s_k[warp][c0 + 0];
    const float k1 = s_k[warp][c0 + 1];
    const float k2 = s_k[warp][c0 + 2];
    const float k3 = s_k[warp][c0 + 3];
    const float k4 = s_k[warp][c0 + 4];
    const float k5 = s_k[warp][c0 + 5];
    const float k6 = s_k[warp][c0 + 6];
    const float k7 = s_k[warp][c0 + 7];

    const float pred_half =
        s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3 + s4 * k4 + s5 * k5 + s6 * k6 + s7 * k7;
    const float pred = pred_half + __shfl_xor_sync(kFullMask, pred_half, 1);

    const float val_r = val_3x16[kv_base + static_cast<std::size_t>(row)];
    const float err = val_r - pred;
    const float err_sq_lane = ((lane & 1) == 0) ? (err * err) : 0.0f;
    const float err_norm = sqrtf(warp_sum(err_sq_lane));
    const float h_scale =
        (err_norm > huber_delta && err_norm > 0.0f) ? (huber_delta / err_norm) : 1.0f;
    const float v_clip = pred + h_scale * err;

    const float alpha = fminf(fmaxf(decay_3[opp_idx], 0.0f), 1.0f);
    const float beta = fminf(fmaxf(gate_3[opp_idx], 0.0f), 1.0f);
    const float rhs_coef = beta * (v_clip - alpha * pred);

    s0 = alpha * s0 + rhs_coef * k0;
    s1 = alpha * s1 + rhs_coef * k1;
    s2 = alpha * s2 + rhs_coef * k2;
    s3 = alpha * s3 + rhs_coef * k3;
    s4 = alpha * s4 + rhs_coef * k4;
    s5 = alpha * s5 + rhs_coef * k5;
    s6 = alpha * s6 + rhs_coef * k6;
    s7 = alpha * s7 + rhs_coef * k7;

    const float lane_frob_sq =
        s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3 + s4 * s4 + s5 * s5 + s6 * s6 + s7 * s7;
    const float frob = sqrtf(warp_sum(lane_frob_sq));
    const float cap_scale = (sphere_cap > 0.0f && frob > sphere_cap) ? (sphere_cap / frob) : 1.0f;

    s0 *= cap_scale;
    s1 *= cap_scale;
    s2 *= cap_scale;
    s3 *= cap_scale;
    s4 *= cap_scale;
    s5 *= cap_scale;
    s6 *= cap_scale;
    s7 *= cap_scale;

    state_3x16x16_io[row_off + 0U] = s0;
    state_3x16x16_io[row_off + 1U] = s1;
    state_3x16x16_io[row_off + 2U] = s2;
    state_3x16x16_io[row_off + 3U] = s3;
    state_3x16x16_io[row_off + 4U] = s4;
    state_3x16x16_io[row_off + 5U] = s5;
    state_3x16x16_io[row_off + 6U] = s6;
    state_3x16x16_io[row_off + 7U] = s7;

    if (out_3x16 != nullptr) {
        const float out_half =
            s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3 + s4 * k4 + s5 * k5 + s6 * k6 + s7 * k7;
        const float out_r = out_half + __shfl_xor_sync(kFullMask, out_half, 1);
        if ((lane & 1) == 0) {
            out_3x16[kv_base + static_cast<std::size_t>(row)] = out_r;
        }
    }
}

void launch_v8_belief_b1_b4_fwd(
    const BeliefHeadsConfig& cfg,
    const BeliefHeadsFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.bilinear_rank <= 0 || v.seat_proj == nullptr ||
        v.tile_proj == nullptr) {
        return;
    }
    v8_belief_b1_b4_fwd_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kBeliefBlockThreads,
        0,
        stream>>>(
        v.seat_proj,
        v.tile_proj,
        v.b1_bias,
        v.b2_weights,
        v.b3_logits_in,
        v.b4_logits_in,
        v.public_mask_opt,
        v.b1_logits_4x37_out,
        v.b2a_wait_out,
        v.b2b_danger_out,
        v.b3_cif_out,
        v.b4_dora_out,
        cfg.batch,
        cfg.bilinear_rank
    );
}

void launch_v8_belief_b1_b4_bwd(
    const BeliefHeadsConfig& cfg,
    const BeliefHeadsBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.bilinear_rank <= 0 || v.seat_proj == nullptr ||
        v.tile_proj == nullptr) {
        return;
    }
    v8_belief_b1_b4_bwd_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kBeliefBlockThreads,
        0,
        stream>>>(
        v.d_b1_logits_4x37,
        v.d_b2a_wait,
        v.d_b2b_danger,
        v.seat_proj,
        v.tile_proj,
        v.b2_weights,
        v.public_mask_opt,
        v.d_seat_proj_out,
        v.d_tile_proj_out,
        v.d_b1_bias_f32,
        v.d_b2_weights_out,
        cfg.batch,
        cfg.bilinear_rank
    );
}

void launch_v8_deltanet_m2_16x16_step(
    const DeltaNetM2Config& cfg,
    const DeltaNetM2Views& v,
    cudaStream_t stream
) {
    if (cfg.tables <= 0 || cfg.state_dim != detail::kDeltaNetDim || v.key_3x16 == nullptr ||
        v.val_3x16 == nullptr || v.gate_3 == nullptr || v.decay_3 == nullptr ||
        v.state_3x16x16_io == nullptr) {
        return;
    }
    v8_deltanet_m2_16x16_step_kernel<<<
        static_cast<unsigned int>(cfg.tables),
        kDeltaNetBlockThreads,
        0,
        stream>>>(
        v.key_3x16,
        v.val_3x16,
        v.gate_3,
        v.decay_3,
        v.state_3x16x16_io,
        v.out_3x16,
        cfg.tables,
        cfg.huber_delta,
        cfg.sphere_cap
    );
}

}  // namespace hydra3::kernels::v8
