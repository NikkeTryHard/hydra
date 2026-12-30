#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "v72_attnres_qk_detail.cuh"

namespace hydra3::v72 {
using namespace attnres_qk_detail;

// 2. Block AttnRes Forward & Backward (arbitrary W multiple of 8, <= 1024)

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

}  // namespace hydra3::v72
