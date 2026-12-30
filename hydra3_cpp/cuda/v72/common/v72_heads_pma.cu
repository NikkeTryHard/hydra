#include <cmath>
#include <stdexcept>

#include "v72_heads_detail.cuh"

namespace hydra3::v72 {
using namespace heads_detail;

__global__ void __launch_bounds__(128, 6) v72_pma4_pool_fwd_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_attn[kV72PmaSeeds][kMaxSeq];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
    for (int t = 0; t < cfg.seq_len; ++t) {
        const uint4 xv = (tid < vecs)
            ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
            : uint4{};
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const float part =
                warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(qv[s], xv) : 0.0F);
            if (lane == 0) {
                s_wred[warp][s] = part;
            }
        }
        __syncthreads();
        if (tid < cfg.seeds) {
            s_attn[tid][t] =
                (s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid]) * inv_sqrt_w;
        }
        __syncthreads();
    }

    if (tid < cfg.seeds) {
        float mx = s_attn[tid][0];
        for (int t = 1; t < cfg.seq_len; ++t) {
            mx = fmaxf(mx, s_attn[tid][t]);
        }
        float sm = 0.0F;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float e = expf(s_attn[tid][t] - mx);
            s_attn[tid][t] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(tid)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float a = s_attn[tid][t] * inv_sm;
            s_attn[tid][t] = a;
            if (v.attn_w_out != nullptr) {
                v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
            }
        }
    }
    __syncthreads();

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float o[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            for (int t = 0; t < cfg.seq_len; ++t) {
                const float a = s_attn[s][t];
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);
                o[0] += a * x0.x;
                o[1] += a * x0.y;
                o[2] += a * x1.x;
                o[3] += a * x1.y;
                o[4] += a * x2.x;
                o[5] += a * x2.y;
                o[6] += a * x3.x;
                o[7] += a * x3.y;
            }
            const Sz out_idx = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            *reinterpret_cast<uint4*>(v.pooled_out + out_idx * w + tid * 8) = make_uint4(
                f2_to_u32(o[0], o[1]),
                f2_to_u32(o[2], o[3]),
                f2_to_u32(o[4], o[5]),
                f2_to_u32(o[6], o[7])
            );
        }
    }
}

__global__ void __launch_bounds__(128, 5) v72_pma4_pool_bwd_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_da[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dz[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dseeds[kV72PmaSeeds][1024];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    if (tid < vecs) {
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_dseeds[s][tid * 8 + i] = 0.0F;
            }
        }
    }
    __syncthreads();

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        uint4 dpv[kV72PmaSeeds];
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz bs = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            dpv[s] = (tid < vecs && s < cfg.seeds)
                ? *reinterpret_cast<const uint4*>(v.d_pooled + bs * w + tid * 8)
                : uint4{};
        }

        const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        const Sz a_base =
            static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) * static_cast<Sz>(cfg.seq_len);

        for (int t = 0; t < cfg.seq_len; ++t) {
            const uint4 xv = (tid < vecs)
                ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
                : uint4{};
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const float part =
                    warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(dpv[s], xv) : 0.0F);
                if (lane == 0) {
                    s_wred[warp][s] = part;
                }
            }
            __syncthreads();
            if (tid < cfg.seeds) {
                s_da[tid][t] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
            }
            __syncthreads();
        }

        if (tid < cfg.seeds) {
            const Sz aoff = a_base + static_cast<Sz>(tid) * static_cast<Sz>(cfg.seq_len);
            float m = 0.0F;
            for (int t = 0; t < cfg.seq_len; ++t) {
                m += v.attn_w[aoff + static_cast<Sz>(t)] * s_da[tid][t];
            }
            for (int t = 0; t < cfg.seq_len; ++t) {
                s_dz[tid][t] =
                    v.attn_w[aoff + static_cast<Sz>(t)] * (s_da[tid][t] - m) * inv_sqrt_w;
            }
        }
        __syncthreads();

        if (tid < vecs) {
            float* denc_b = v.d_encoded_f32_io +
                static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w + tid * 8;
            for (int t = 0; t < cfg.seq_len; ++t) {
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);

                float dx[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    if (s < cfg.seeds) {
                        const float a =
                            v.attn_w
                                [a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len) +
                                 static_cast<Sz>(t)];
                        const float dz = s_dz[s][t];
                        const float2 d0 = u32_to_f2(dpv[s].x);
                        const float2 d1 = u32_to_f2(dpv[s].y);
                        const float2 d2 = u32_to_f2(dpv[s].z);
                        const float2 d3 = u32_to_f2(dpv[s].w);
                        const float2 q0 = u32_to_f2(qv[s].x);
                        const float2 q1 = u32_to_f2(qv[s].y);
                        const float2 q2 = u32_to_f2(qv[s].z);
                        const float2 q3 = u32_to_f2(qv[s].w);
                        dx[0] += a * d0.x + dz * q0.x;
                        dx[1] += a * d0.y + dz * q0.y;
                        dx[2] += a * d1.x + dz * q1.x;
                        dx[3] += a * d1.y + dz * q1.y;
                        dx[4] += a * d2.x + dz * q2.x;
                        dx[5] += a * d2.y + dz * q2.y;
                        dx[6] += a * d3.x + dz * q3.x;
                        dx[7] += a * d3.y + dz * q3.y;

                        s_dseeds[s][tid * 8 + 0] += dz * x0.x;
                        s_dseeds[s][tid * 8 + 1] += dz * x0.y;
                        s_dseeds[s][tid * 8 + 2] += dz * x1.x;
                        s_dseeds[s][tid * 8 + 3] += dz * x1.y;
                        s_dseeds[s][tid * 8 + 4] += dz * x2.x;
                        s_dseeds[s][tid * 8 + 5] += dz * x2.y;
                        s_dseeds[s][tid * 8 + 6] += dz * x3.x;
                        s_dseeds[s][tid * 8 + 7] += dz * x3.y;
                    }
                }
                non_atomic_add_f8(denc_b + static_cast<Sz>(t) * w, dx);
            }
        }
        __syncthreads();
    }

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float dq[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dq[i] = s_dseeds[s][tid * 8 + i];
            }
            atomic_add_f8(v.d_seeds_f32_io + static_cast<Sz>(s) * w + tid * 8, dq);
        }
    }
}

// 4. Token Slice Extract & Scatter-Add

__global__ void __launch_bounds__(
    256,
    4
) v72_extract_slices_kernel(int batch, int width, SliceExtractV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);
    const uint4 val = *reinterpret_cast<const uint4*>(v.encoded + tok_idx * w + col);
    if (t < 34) {
        *reinterpret_cast<uint4*>(v.tiles_out + (b * 34U + static_cast<Sz>(t)) * w + col) = val;
    } else if (t < 38) {
        *reinterpret_cast<uint4*>(v.seats_out + (b * 4U + static_cast<Sz>(t - 34)) * w + col) = val;
    } else {
        *reinterpret_cast<uint4*>(v.glob_out + b * w + col) = val;
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_scatter_add_slices_kernel(int batch, int width, SliceScatterV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34 && v.d_tiles != nullptr) {
        src = v.d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t >= 34 && t < 38 && v.d_seats != nullptr) {
        src = v.d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else if (t == 38 && v.d_glob != nullptr) {
        src = v.d_glob + b * w + col;
    }
    if (src == nullptr) {
        return;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    float f[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    add_u4_to_f8(f, u);
    non_atomic_add_f8(v.d_encoded_f32_io + tok_idx * w + col, f);
}

}  // namespace hydra3::v72
