#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/v72_attnres_qk.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kHeadDim = 64;
constexpr int kQkBwdRowSplits = 64;
constexpr int kArWarps = 4;
constexpr int kArThreads = kArWarps * 32;
constexpr int kMaxChunksPerLane = 4;  // 4 * 32 * 8 = 1024 max width

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float subwarp8_sum(float v) noexcept {
    const U32 mask = 0xFFU << (static_cast<unsigned int>(threadIdx.x) & 24U);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sum_sq_u4(uint4 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    const float2 f2 = u32_to_f2(u.z);
    const float2 f3 = u32_to_f2(u.w);
    return f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y +
        f3.x * f3.x + f3.y * f3.y;
}

__device__ __forceinline__ float dot_u4(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

__device__ __forceinline__ uint4 scale_mul_u4(uint4 x, uint4 g, float s) noexcept {
    const float2 x0 = u32_to_f2(x.x);
    const float2 x1 = u32_to_f2(x.y);
    const float2 x2 = u32_to_f2(x.z);
    const float2 x3 = u32_to_f2(x.w);
    const float2 g0 = u32_to_f2(g.x);
    const float2 g1 = u32_to_f2(g.y);
    const float2 g2 = u32_to_f2(g.z);
    const float2 g3 = u32_to_f2(g.w);
    return make_uint4(
        f2_to_u32(x0.x * s * g0.x, x0.y * s * g0.y),
        f2_to_u32(x1.x * s * g1.x, x1.y * s * g1.y),
        f2_to_u32(x2.x * s * g2.x, x2.y * s * g2.y),
        f2_to_u32(x3.x * s * g3.x, x3.y * s * g3.y)
    );
}

// -----------------------------------------------------------------------------
// 1. QK-RMSNorm Forward & Backward (HD=64, arbitrary H such as 10 or 6)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 8) v72_qk_rmsnorm_fwd_kernel(
    QkRmsNormV72Config cfg,
    QkRmsNormV72FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int slice_in_cta = tid >> 3;  // 0..15 (16 heads per CTA)
    const int sub = tid & 7;  // 0..7 (8 bf16 per lane -> 64 dims)
    const Sz slice_idx = static_cast<Sz>(blockIdx.x) * 16U + static_cast<Sz>(slice_in_cta);
    const Sz total_slices = static_cast<Sz>(cfg.rows) * static_cast<Sz>(2 * cfg.heads);
    if (slice_idx >= total_slices) {
        return;
    }

    const Sz two_h = static_cast<Sz>(2 * cfg.heads);
    const Sz row = slice_idx / two_h;
    const int slot = static_cast<int>(slice_idx - row * two_h);
    const bool is_k = (slot >= cfg.heads);
    const int h = is_k ? (slot - cfg.heads) : slot;
    const Sz w = static_cast<Sz>(cfg.heads) * static_cast<Sz>(kHeadDim);
    const Sz col = static_cast<Sz>(h * kHeadDim + sub * 8);

    const Sz src_off = row * (4U * w) + (is_k ? (2U * w) : 0U) + col;
    const uint4 xv = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + src_off);
    const Bf16* gptr = is_k ? v.gamma_k_bf16 : v.gamma_q_bf16;
    const uint4 gv = *reinterpret_cast<const uint4*>(gptr + col);

    const float ss = subwarp8_sum(sum_sq_u4(xv));
    const float rstd = rsqrtf(ss * (1.0F / 64.0F) + cfg.eps);

    Bf16* dst = is_k ? v.k_norm_bf16_out : v.q_norm_bf16_out;
    *reinterpret_cast<uint4*>(dst + row * w + col) = scale_mul_u4(xv, gv, rstd);
    if (sub == 0) {
        float* rdst = is_k ? v.rstd_k_out : v.rstd_q_out;
        if (rdst != nullptr) {
            rdst[row * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)] = rstd;
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_qk_rmsnorm_bwd_kernel(
    QkRmsNormV72Config cfg,
    QkRmsNormV72BwdViews v
) {
    // grid.x = 2 * heads (0..H-1 = Q, H..2H-1 = K), grid.y = kQkBwdRowSplits
    const int slot = static_cast<int>(blockIdx.x);
    const bool is_k = (slot >= cfg.heads);
    const int h = is_k ? (slot - cfg.heads) : slot;
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row_lane = tid >> 3;  // 0..15 rows processed in parallel per iter
    const int sub = tid & 7;  // 0..7 uint4 chunk within HD=64

    const Sz w = static_cast<Sz>(cfg.heads) * static_cast<Sz>(kHeadDim);
    const Sz col = static_cast<Sz>(h * kHeadDim + sub * 8);
    const Sz qgkv_slot_off = is_k ? (2U * w) : 0U;

    const Bf16* dy_base = is_k ? v.dk_norm_bf16 : v.dq_norm_bf16;
    const Bf16* gptr = is_k ? v.gamma_k_bf16 : v.gamma_q_bf16;
    const float* rstd_base = is_k ? v.rstd_k : v.rstd_q;

    const uint4 gv = *reinterpret_cast<const uint4*>(gptr + col);
    const float2 g0 = u32_to_f2(gv.x);
    const float2 g1 = u32_to_f2(gv.y);
    const float2 g2 = u32_to_f2(gv.z);
    const float2 g3 = u32_to_f2(gv.w);

    float dg[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    const int rows_per_split = (cfg.rows + kQkBwdRowSplits - 1) / kQkBwdRowSplits;
    const int r_beg = split * rows_per_split;
    const int r_end = (r_beg + rows_per_split < cfg.rows) ? (r_beg + rows_per_split) : cfg.rows;

    for (int r = r_beg + row_lane; r < r_end; r += 16) {
        const Sz rs = static_cast<Sz>(r);
        const uint4 xv =
            *reinterpret_cast<const uint4*>(v.qgkv_bf16 + rs * (4U * w) + qgkv_slot_off + col);
        const uint4 dyv = *reinterpret_cast<const uint4*>(dy_base + rs * w + col);
        const float rstd = rstd_base[rs * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)];

        const float2 x0 = u32_to_f2(xv.x);
        const float2 x1 = u32_to_f2(xv.y);
        const float2 x2 = u32_to_f2(xv.z);
        const float2 x3 = u32_to_f2(xv.w);
        const float2 d0 = u32_to_f2(dyv.x);
        const float2 d1 = u32_to_f2(dyv.y);
        const float2 d2 = u32_to_f2(dyv.z);
        const float2 d3 = u32_to_f2(dyv.w);

        const float p0x = d0.x * g0.x;
        const float p0y = d0.y * g0.y;
        const float p1x = d1.x * g1.x;
        const float p1y = d1.y * g1.y;
        const float p2x = d2.x * g2.x;
        const float p2y = d2.y * g2.y;
        const float p3x = d3.x * g3.x;
        const float p3y = d3.y * g3.y;

        dg[0] += d0.x * x0.x * rstd;
        dg[1] += d0.y * x0.y * rstd;
        dg[2] += d1.x * x1.x * rstd;
        dg[3] += d1.y * x1.y * rstd;
        dg[4] += d2.x * x2.x * rstd;
        dg[5] += d2.y * x2.y * rstd;
        dg[6] += d3.x * x3.x * rstd;
        dg[7] += d3.y * x3.y * rstd;

        const float dot = subwarp8_sum(
            p0x * x0.x + p0y * x0.y + p1x * x1.x + p1y * x1.y + p2x * x2.x + p2y * x2.y +
            p3x * x3.x + p3y * x3.y
        );
        const float c = dot * rstd * rstd * (1.0F / 64.0F);
        const uint4 dxv = make_uint4(
            f2_to_u32(rstd * (p0x - x0.x * c), rstd * (p0y - x0.y * c)),
            f2_to_u32(rstd * (p1x - x1.x * c), rstd * (p1y - x1.y * c)),
            f2_to_u32(rstd * (p2x - x2.x * c), rstd * (p2y - x2.y * c)),
            f2_to_u32(rstd * (p3x - x3.x * c), rstd * (p3y - x3.y * c))
        );
        *reinterpret_cast<uint4*>(v.dqgkv_bf16_io + rs * (4U * w) + qgkv_slot_off + col) = dxv;
    }

    __shared__ float s_dg[16][64];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_dg[row_lane][sub * 8 + k] = dg[k];
    }
    __syncthreads();

    float* dg_out = is_k ? v.dgamma_k_f32_io : v.dgamma_q_f32_io;
    if (dg_out != nullptr && tid < kHeadDim) {
        float acc = 0.0F;
#pragma unroll
        for (int rl = 0; rl < 16; ++rl) {
            acc += s_dg[rl][tid];
        }
        atomicAdd(dg_out + static_cast<Sz>(h * kHeadDim + tid), acc);
    }
}

// -----------------------------------------------------------------------------
// 2. Block AttnRes Forward & Backward (arbitrary W multiple of 8, <= 1024)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_fwd_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72FwdViews v
) {
    __shared__ const Bf16* s_src[kV72MaxAttnResSources];
    __shared__ float s_logit[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_alpha[kArWarps][kV72MaxAttnResSources];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kV72MaxAttnResSources; ++s) {
            s_src[s] = v.sources_bf16[s];
        }
    }
    __syncthreads();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kArWarps + warp;
    if (row >= cfg.rows) {
        return;
    }

    const int vecs = cfg.width >> 3;  // e.g. 80 for W=640, 48 for W=384
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.num_sources);

    // Cache query vector in registers (<= 4 uint4s per lane).
    uint4 qw[kMaxChunksPerLane];
#pragma unroll
    for (int c = 0; c < kMaxChunksPerLane; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    for (int s = 0; s < cfg.num_sources; ++s) {
        const Bf16* sp = s_src[s] + r_off;
        float ss = 0.0F;
        float dq = 0.0F;
#pragma unroll
        for (int c = 0; c < kMaxChunksPerLane; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                ss += sum_sq_u4(xv);
                dq += dot_u4(xv, qw[c]);
            }
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        const float rstd = rsqrtf(ss * inv_w + cfg.eps);
        if (lane == 0) {
            s_logit[warp][s] = dq * rstd;
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
            }
        }
    }
    __syncwarp();

    if (lane == 0) {
        float mx = s_logit[warp][0];
        for (int s = 1; s < cfg.num_sources; ++s) {
            mx = fmaxf(mx, s_logit[warp][s]);
        }
        float sm = 0.0F;
        for (int s = 0; s < cfg.num_sources; ++s) {
            const float e = expf(s_logit[warp][s] - mx);
            s_alpha[warp][s] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        for (int s = 0; s < cfg.num_sources; ++s) {
            const float a = s_alpha[warp][s] * inv_sm;
            s_alpha[warp][s] = a;
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = a;
            }
        }
    }
    __syncwarp();

    Bf16* dst = v.out_bf16 + r_off;
#pragma unroll
    for (int c = 0; c < kMaxChunksPerLane; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            float o0 = 0.0F;
            float o1 = 0.0F;
            float o2 = 0.0F;
            float o3 = 0.0F;
            float o4 = 0.0F;
            float o5 = 0.0F;
            float o6 = 0.0F;
            float o7 = 0.0F;
            for (int s = 0; s < cfg.num_sources; ++s) {
                const float a = s_alpha[warp][s];
                const uint4 xv = *reinterpret_cast<const uint4*>(s_src[s] + r_off + idx * 8);
                const float2 f0 = u32_to_f2(xv.x);
                const float2 f1 = u32_to_f2(xv.y);
                const float2 f2 = u32_to_f2(xv.z);
                const float2 f3 = u32_to_f2(xv.w);
                o0 += a * f0.x;
                o1 += a * f0.y;
                o2 += a * f1.x;
                o3 += a * f1.y;
                o4 += a * f2.x;
                o5 += a * f2.y;
                o6 += a * f3.x;
                o7 += a * f3.y;
            }
            *reinterpret_cast<uint4*>(dst + idx * 8) = make_uint4(
                f2_to_u32(o0, o1),
                f2_to_u32(o2, o3),
                f2_to_u32(o4, o5),
                f2_to_u32(o6, o7)
            );
        }
    }
}

__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_bwd_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdViews v
) {
    __shared__ const Bf16* s_src[kV72MaxAttnResSources];
    __shared__ float* s_dsrc[kV72MaxAttnResSources];
    __shared__ float s_dalpha[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_qdot[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_dz_r[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_c[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_dq[kArWarps][1024];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kV72MaxAttnResSources; ++s) {
            s_src[s] = v.sources_bf16[s];
            s_dsrc[s] = v.d_sources_f32_io[s];
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j = lane; j < cfg.width; j += 32) {
        s_dq[warp][j] = 0.0F;
    }
    __syncthreads();

    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int total_warps = num_ctas * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    uint4 qw[kMaxChunksPerLane];
#pragma unroll
    for (int c = 0; c < kMaxChunksPerLane; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.num_sources);
        const Bf16* dhp = v.d_out_bf16 + r_off;

        uint4 dh_reg[kMaxChunksPerLane];
#pragma unroll
        for (int c = 0; c < kMaxChunksPerLane; ++c) {
            const int idx = lane + c * 32;
            dh_reg[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(dhp + idx * 8) : uint4{};
        }

        for (int s = 0; s < cfg.num_sources; ++s) {
            const Bf16* sp = s_src[s] + r_off;
            float da = 0.0F;
            float qd = 0.0F;
#pragma unroll
            for (int c = 0; c < kMaxChunksPerLane; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qw[c], xv);
                }
            }
            da = warp_sum(da);
            qd = warp_sum(qd);
            if (lane == 0) {
                s_dalpha[warp][s] = da;
                s_qdot[warp][s] = qd;
            }
        }
        __syncwarp();

        if (lane == 0) {
            float m = 0.0F;
            for (int s = 0; s < cfg.num_sources; ++s) {
                m += v.alpha[s_off + static_cast<Sz>(s)] * s_dalpha[warp][s];
            }
            for (int s = 0; s < cfg.num_sources; ++s) {
                const float a = v.alpha[s_off + static_cast<Sz>(s)];
                const float r = v.rstd[s_off + static_cast<Sz>(s)];
                const float dz = a * (s_dalpha[warp][s] - m);
                const float dz_r = dz * r;
                s_dz_r[warp][s] = dz_r;
                s_c[warp][s] = dz_r * r * r * s_qdot[warp][s] * inv_w;
            }
        }
        __syncwarp();

        for (int s = 0; s < cfg.num_sources; ++s) {
            const float a = v.alpha[s_off + static_cast<Sz>(s)];
            const float dz_r = s_dz_r[warp][s];
            const float cs = s_c[warp][s];
            const Bf16* sp = s_src[s] + r_off;
            float* dvp = s_dsrc[s] + r_off;
#pragma unroll
            for (int c = 0; c < kMaxChunksPerLane; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const int col = idx * 8;
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + col);
                    const float2 x0 = u32_to_f2(xv.x);
                    const float2 x1 = u32_to_f2(xv.y);
                    const float2 x2 = u32_to_f2(xv.z);
                    const float2 x3 = u32_to_f2(xv.w);
                    const float2 d0 = u32_to_f2(dh_reg[c].x);
                    const float2 d1 = u32_to_f2(dh_reg[c].y);
                    const float2 d2 = u32_to_f2(dh_reg[c].z);
                    const float2 d3 = u32_to_f2(dh_reg[c].w);
                    const float2 q0 = u32_to_f2(qw[c].x);
                    const float2 q1 = u32_to_f2(qw[c].y);
                    const float2 q2 = u32_to_f2(qw[c].z);
                    const float2 q3 = u32_to_f2(qw[c].w);

                    float4 lo = *reinterpret_cast<const float4*>(dvp + col);
                    float4 hi = *reinterpret_cast<const float4*>(dvp + col + 4);
                    lo.x += a * d0.x + dz_r * q0.x - cs * x0.x;
                    lo.y += a * d0.y + dz_r * q0.y - cs * x0.y;
                    lo.z += a * d1.x + dz_r * q1.x - cs * x1.x;
                    lo.w += a * d1.y + dz_r * q1.y - cs * x1.y;
                    hi.x += a * d2.x + dz_r * q2.x - cs * x2.x;
                    hi.y += a * d2.y + dz_r * q2.y - cs * x2.y;
                    hi.z += a * d3.x + dz_r * q3.x - cs * x3.x;
                    hi.w += a * d3.y + dz_r * q3.y - cs * x3.y;
                    *reinterpret_cast<float4*>(dvp + col) = lo;
                    *reinterpret_cast<float4*>(dvp + col + 4) = hi;

                    s_dq[warp][col + 0] += dz_r * x0.x;
                    s_dq[warp][col + 1] += dz_r * x0.y;
                    s_dq[warp][col + 2] += dz_r * x1.x;
                    s_dq[warp][col + 3] += dz_r * x1.y;
                    s_dq[warp][col + 4] += dz_r * x2.x;
                    s_dq[warp][col + 5] += dz_r * x2.y;
                    s_dq[warp][col + 6] += dz_r * x3.x;
                    s_dq[warp][col + 7] += dz_r * x3.y;
                }
            }
        }
    }

    __syncthreads();
    if (v.d_query_f32_io != nullptr) {
        for (int j = tid; j < cfg.width; j += kArThreads) {
            float acc = 0.0F;
#pragma unroll
            for (int w = 0; w < kArWarps; ++w) {
                acc += s_dq[w][j];
            }
            atomicAdd(v.d_query_f32_io + j, acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Vectorized BF16/FP32 Elementwise Utilities
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_add_kernel(const Bf16* a, const Bf16* b, Bf16* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + idx);
        const uint4 bv = *reinterpret_cast<const uint4*>(b + idx);
        const float2 a0 = u32_to_f2(av.x);
        const float2 a1 = u32_to_f2(av.y);
        const float2 a2 = u32_to_f2(av.z);
        const float2 a3 = u32_to_f2(av.w);
        const float2 b0 = u32_to_f2(bv.x);
        const float2 b1 = u32_to_f2(bv.y);
        const float2 b2 = u32_to_f2(bv.z);
        const float2 b3 = u32_to_f2(bv.w);
        *reinterpret_cast<uint4*>(dst + idx) = make_uint4(
            f2_to_u32(a0.x + b0.x, a0.y + b0.y),
            f2_to_u32(a1.x + b1.x, a1.y + b1.y),
            f2_to_u32(a2.x + b2.x, a2.y + b2.y),
            f2_to_u32(a3.x + b3.x, a3.y + b3.y)
        );
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_f32_to_bf16_kernel(const float* src, Bf16* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const float4 lo = *reinterpret_cast<const float4*>(src + idx);
        const float4 hi = *reinterpret_cast<const float4*>(src + idx + 4U);
        *reinterpret_cast<uint4*>(dst + idx) = make_uint4(
            f2_to_u32(lo.x, lo.y),
            f2_to_u32(lo.z, lo.w),
            f2_to_u32(hi.x, hi.y),
            f2_to_u32(hi.z, hi.w)
        );
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] = __float2bfloat16(src[i]);
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_add_into_f32_kernel(const Bf16* src, float* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 sv = *reinterpret_cast<const uint4*>(src + idx);
        const float2 s0 = u32_to_f2(sv.x);
        const float2 s1 = u32_to_f2(sv.y);
        const float2 s2 = u32_to_f2(sv.z);
        const float2 s3 = u32_to_f2(sv.w);
        float4 lo = *reinterpret_cast<const float4*>(dst + idx);
        float4 hi = *reinterpret_cast<const float4*>(dst + idx + 4U);
        lo.x += s0.x;
        lo.y += s0.y;
        lo.z += s1.x;
        lo.w += s1.y;
        hi.x += s2.x;
        hi.y += s2.y;
        hi.z += s3.x;
        hi.w += s3.y;
        *reinterpret_cast<float4*>(dst + idx) = lo;
        *reinterpret_cast<float4*>(dst + idx + 4U) = hi;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] += __bfloat162float(src[i]);
        }
    }
}

}  // namespace

void launch_v72_qk_rmsnorm_fwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.heads <= 0 || cfg.head_dim != kHeadDim || v.qgkv_bf16 == nullptr ||
        v.gamma_q_bf16 == nullptr || v.gamma_k_bf16 == nullptr || v.q_norm_bf16_out == nullptr ||
        v.k_norm_bf16_out == nullptr) {
        throw std::invalid_argument("launch_v72_qk_rmsnorm_fwd: invalid args");
    }
    const Sz total = static_cast<Sz>(cfg.rows) * static_cast<Sz>(2 * cfg.heads);
    const unsigned int blocks = static_cast<unsigned int>((total + 15U) / 16U);
    v72_qk_rmsnorm_fwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_qk_rmsnorm_bwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.heads <= 0 || cfg.head_dim != kHeadDim || v.dq_norm_bf16 == nullptr ||
        v.dk_norm_bf16 == nullptr || v.qgkv_bf16 == nullptr || v.gamma_q_bf16 == nullptr ||
        v.gamma_k_bf16 == nullptr || v.rstd_q == nullptr || v.rstd_k == nullptr ||
        v.dqgkv_bf16_io == nullptr) {
        throw std::invalid_argument("launch_v72_qk_rmsnorm_bwd: invalid args");
    }
    const dim3 grid(
        static_cast<unsigned int>(2 * cfg.heads),
        static_cast<unsigned int>(kQkBwdRowSplits)
    );
    v72_qk_rmsnorm_bwd_kernel<<<grid, 128U, 0U, stream>>>(cfg, v);
}

void launch_v72_block_attnres_fwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.out_bf16 == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_fwd: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_fwd: null source");
        }
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    v72_block_attnres_fwd_kernel<<<blocks, static_cast<unsigned int>(kArThreads), 0U, stream>>>(
        cfg,
        v
    );
}

void launch_v72_block_attnres_bwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.d_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_bwd: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_f32_io[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_bwd: null source/grad");
        }
    }
    const unsigned int max_blocks = 512U;
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_block_attnres_bwd_kernel<<<blocks, static_cast<unsigned int>(kArThreads), 0U, stream>>>(
        cfg,
        v
    );
}

__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_bwd_bf16_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v
) {
    __shared__ const Bf16* s_src[kV72MaxAttnResSources];
    __shared__ Bf16* s_dsrc[kV72MaxAttnResSources];
    __shared__ float s_dalpha[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_qdot[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_dz_r[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_c[kArWarps][kV72MaxAttnResSources];
    __shared__ float s_dq[kArWarps][1024];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kV72MaxAttnResSources; ++s) {
            s_src[s] = v.sources_bf16[s];
            s_dsrc[s] = v.d_sources_bf16_io[s];
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j = lane; j < cfg.width; j += 32) {
        s_dq[warp][j] = 0.0F;
    }
    __syncthreads();

    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int num_ctas = static_cast<int>(gridDim.x);
    const int total_warps = num_ctas * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    uint4 qw[kMaxChunksPerLane];
#pragma unroll
    for (int c = 0; c < kMaxChunksPerLane; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.num_sources);
        const Bf16* dhp = v.d_out_bf16 + r_off;

        uint4 dh_reg[kMaxChunksPerLane];
#pragma unroll
        for (int c = 0; c < kMaxChunksPerLane; ++c) {
            const int idx = lane + c * 32;
            dh_reg[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(dhp + idx * 8) : uint4{};
        }

        for (int s = 0; s < cfg.num_sources; ++s) {
            const Bf16* sp = s_src[s] + r_off;
            float da = 0.0F;
            float qd = 0.0F;
#pragma unroll
            for (int c = 0; c < kMaxChunksPerLane; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qw[c], xv);
                }
            }
            da = warp_sum(da);
            qd = warp_sum(qd);
            if (lane == 0) {
                s_dalpha[warp][s] = da;
                s_qdot[warp][s] = qd;
            }
        }
        __syncwarp();

        if (lane == 0) {
            float m = 0.0F;
            for (int s = 0; s < cfg.num_sources; ++s) {
                m += v.alpha[s_off + static_cast<Sz>(s)] * s_dalpha[warp][s];
            }
            for (int s = 0; s < cfg.num_sources; ++s) {
                const float a = v.alpha[s_off + static_cast<Sz>(s)];
                const float r = v.rstd[s_off + static_cast<Sz>(s)];
                const float dz = a * (s_dalpha[warp][s] - m);
                const float dz_r = dz * r;
                s_dz_r[warp][s] = dz_r;
                s_c[warp][s] = dz_r * r * r * s_qdot[warp][s] * inv_w;
            }
        }
        __syncwarp();

        for (int s = 0; s < cfg.num_sources; ++s) {
            const float a = v.alpha[s_off + static_cast<Sz>(s)];
            const float dz_r = s_dz_r[warp][s];
            const float cs = s_c[warp][s];
            const Bf16* sp = s_src[s] + r_off;
            Bf16* dvp = s_dsrc[s] + r_off;
#pragma unroll
            for (int c = 0; c < kMaxChunksPerLane; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const int col = idx * 8;
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + col);
                    const uint4 cur = *reinterpret_cast<const uint4*>(dvp + col);
                    const float2 x0 = u32_to_f2(xv.x);
                    const float2 x1 = u32_to_f2(xv.y);
                    const float2 x2 = u32_to_f2(xv.z);
                    const float2 x3 = u32_to_f2(xv.w);
                    const float2 d0 = u32_to_f2(dh_reg[c].x);
                    const float2 d1 = u32_to_f2(dh_reg[c].y);
                    const float2 d2 = u32_to_f2(dh_reg[c].z);
                    const float2 d3 = u32_to_f2(dh_reg[c].w);
                    const float2 q0 = u32_to_f2(qw[c].x);
                    const float2 q1 = u32_to_f2(qw[c].y);
                    const float2 q2 = u32_to_f2(qw[c].z);
                    const float2 q3 = u32_to_f2(qw[c].w);
                    const float2 c0 = u32_to_f2(cur.x);
                    const float2 c1 = u32_to_f2(cur.y);
                    const float2 c2 = u32_to_f2(cur.z);
                    const float2 c3 = u32_to_f2(cur.w);

                    *reinterpret_cast<uint4*>(dvp + col) = make_uint4(
                        f2_to_u32(
                            c0.x + a * d0.x + dz_r * q0.x - cs * x0.x,
                            c0.y + a * d0.y + dz_r * q0.y - cs * x0.y
                        ),
                        f2_to_u32(
                            c1.x + a * d1.x + dz_r * q1.x - cs * x1.x,
                            c1.y + a * d1.y + dz_r * q1.y - cs * x1.y
                        ),
                        f2_to_u32(
                            c2.x + a * d2.x + dz_r * q2.x - cs * x2.x,
                            c2.y + a * d2.y + dz_r * q2.y - cs * x2.y
                        ),
                        f2_to_u32(
                            c3.x + a * d3.x + dz_r * q3.x - cs * x3.x,
                            c3.y + a * d3.y + dz_r * q3.y - cs * x3.y
                        )
                    );

                    s_dq[warp][col + 0] += dz_r * x0.x;
                    s_dq[warp][col + 1] += dz_r * x0.y;
                    s_dq[warp][col + 2] += dz_r * x1.x;
                    s_dq[warp][col + 3] += dz_r * x1.y;
                    s_dq[warp][col + 4] += dz_r * x2.x;
                    s_dq[warp][col + 5] += dz_r * x2.y;
                    s_dq[warp][col + 6] += dz_r * x3.x;
                    s_dq[warp][col + 7] += dz_r * x3.y;
                }
            }
        }
    }

    __syncthreads();
    if (v.d_query_f32_io != nullptr) {
        for (int j = tid; j < cfg.width; j += kArThreads) {
            float acc = 0.0F;
#pragma unroll
            for (int w = 0; w < kArWarps; ++w) {
                acc += s_dq[w][j];
            }
            atomicAdd(v.d_query_f32_io + j, acc);
        }
    }
}

void launch_v72_block_attnres_bwd_bf16(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.d_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_bwd_bf16: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_bwd_bf16: null source/grad");
        }
    }
    const unsigned int max_blocks = 512U;
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_block_attnres_bwd_bf16_kernel<<<
        blocks,
        static_cast<unsigned int>(kArThreads),
        0U,
        stream>>>(cfg, v);
}

void launch_v72_bf16_add(
    const Bf16* a_bf16,
    const Bf16* b_bf16,
    Bf16* dst_bf16,
    Sz numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_bf16_add_kernel<<<blocks, 256U, 0U, stream>>>(a_bf16, b_bf16, dst_bf16, numel);
}

void launch_v72_f32_to_bf16(const float* src_f32, Bf16* dst_bf16, Sz numel, cudaStream_t stream) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_f32_to_bf16_kernel<<<blocks, 256U, 0U, stream>>>(src_f32, dst_bf16, numel);
}

void launch_v72_bf16_add_into_f32(
    const Bf16* src_bf16,
    float* dst_f32,
    Sz numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_bf16_add_into_f32_kernel<<<blocks, 256U, 0U, stream>>>(src_bf16, dst_f32, numel);
}

}  // namespace hydra3::v72
