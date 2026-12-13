#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/sm120_opt.hpp"

namespace hydra3::v72::sm120 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kArWarps = 4;
constexpr int kArThreads = kArWarps * 32;
constexpr int kSm120MaxChunks = 2;  // 2 * 32 * 8 = 512 max width (exact fit for 14m/18m/21m)
constexpr int kSm120MaxSources = 4;  // exact fit for D<=6 (14m/21m/14m_rec ns<=4)

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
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
    return fmaf(
        f0.x,
        f0.x,
        fmaf(
            f0.y,
            f0.y,
            fmaf(
                f1.x,
                f1.x,
                fmaf(f1.y, f1.y, fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y))))
            )
        )
    );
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
    return fmaf(
        a0.x,
        b0.x,
        fmaf(
            a0.y,
            b0.y,
            fmaf(
                a1.x,
                b1.x,
                fmaf(a1.y, b1.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y))))
            )
        )
    );
}

// -----------------------------------------------------------------------------
// 1. Fused 1-Pass Register-Cached BlockAttnRes + Optional LoopEmb + RMSNorm Fwd
//    Eliminates 2nd DRAM read of all sources + eliminates intermediate ar_out
//    DRAM round-trip before RMSNorm (10 DRAM passes -> 4 infer / 5 train!).
// -----------------------------------------------------------------------------
template <int kNumSrc>
__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_rmsnorm_fwd_sm120_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdSm120Views v
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ uint4 s_x[kArWarps][kNumSrc][64];  // 4..16 KB -> 0 spills, 1 DRAM read!
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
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

    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    uint4 qw[kSm120MaxChunks];
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    // Load all kNumSrc sources ONCE into SMEM s_x and compute AttnRes logits!
    float logits[kNumSrc];
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const Bf16* sp = s_src[s] + r_off;
        float ss = 0.0F;
        float dq = 0.0F;
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                s_x[warp][s][idx] = xv;
                ss += sum_sq_u4(xv);
                dq += dot_u4(xv, qw[c]);
            }
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        const float rstd = rsqrtf(ss * inv_w + cfg.eps);
        logits[s] = dq * rstd;
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
        }
    }

    float mx = logits[0];
#pragma unroll
    for (int s = 1; s < kNumSrc; ++s) {
        mx = fmaxf(mx, logits[s]);
    }
    float alpha[kNumSrc];
    float sm = 0.0F;
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const float e = __expf(logits[s] - mx);
        alpha[s] = e;
        sm += e;
    }
    const float inv_sm = 1.0F / sm;
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        alpha[s] *= inv_sm;
        if (lane == 0 && v.alpha_out != nullptr) {
            v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
        }
    }

    uint4 h_bf16[kSm120MaxChunks];
    float ss_h = 0.0F;
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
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
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float a = alpha[s];
                const uint4 xv = s_x[warp][s][idx];
                const float2 f0 = u32_to_f2(xv.x);
                const float2 f1 = u32_to_f2(xv.y);
                const float2 f2 = u32_to_f2(xv.z);
                const float2 f3 = u32_to_f2(xv.w);
                o0 = fmaf(a, f0.x, o0);
                o1 = fmaf(a, f0.y, o1);
                o2 = fmaf(a, f1.x, o2);
                o3 = fmaf(a, f1.y, o3);
                o4 = fmaf(a, f2.x, o4);
                o5 = fmaf(a, f2.y, o5);
                o6 = fmaf(a, f3.x, o6);
                o7 = fmaf(a, f3.y, o7);
            }
            if (v.loop_emb_opt != nullptr) {
                const uint4 lv = *reinterpret_cast<const uint4*>(v.loop_emb_opt + idx * 8);
                const float2 l0 = u32_to_f2(lv.x);
                const float2 l1 = u32_to_f2(lv.y);
                const float2 l2 = u32_to_f2(lv.z);
                const float2 l3 = u32_to_f2(lv.w);
                const uint4 pre = make_uint4(
                    f2_to_u32(o0, o1),
                    f2_to_u32(o2, o3),
                    f2_to_u32(o4, o5),
                    f2_to_u32(o6, o7)
                );
                const float2 p0 = u32_to_f2(pre.x);
                const float2 p1 = u32_to_f2(pre.y);
                const float2 p2 = u32_to_f2(pre.z);
                const float2 p3 = u32_to_f2(pre.w);
                h_bf16[c] = make_uint4(
                    f2_to_u32(p0.x + l0.x, p0.y + l0.y),
                    f2_to_u32(p1.x + l1.x, p1.y + l1.y),
                    f2_to_u32(p2.x + l2.x, p2.y + l2.y),
                    f2_to_u32(p3.x + l3.x, p3.y + l3.y)
                );
            } else {
                h_bf16[c] = make_uint4(
                    f2_to_u32(o0, o1),
                    f2_to_u32(o2, o3),
                    f2_to_u32(o4, o5),
                    f2_to_u32(o6, o7)
                );
            }
            if (v.ar_out_opt != nullptr) {
                *reinterpret_cast<uint4*>(v.ar_out_opt + r_off + idx * 8) = h_bf16[c];
            }
            ss_h += sum_sq_u4(h_bf16[c]);
        } else {
            h_bf16[c] = uint4{};
        }
    }

    ss_h = warp_sum(ss_h);
    const float ln_rstd = rsqrtf(ss_h * inv_w + cfg.eps);
    if (lane == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            const uint4 gm = *reinterpret_cast<const uint4*>(v.rms_gamma_bf16 + idx * 8);
            const float2 x0 = u32_to_f2(h_bf16[c].x);
            const float2 x1 = u32_to_f2(h_bf16[c].y);
            const float2 x2 = u32_to_f2(h_bf16[c].z);
            const float2 x3 = u32_to_f2(h_bf16[c].w);
            const float2 g0 = u32_to_f2(gm.x);
            const float2 g1 = u32_to_f2(gm.y);
            const float2 g2 = u32_to_f2(gm.z);
            const float2 g3 = u32_to_f2(gm.w);
            *reinterpret_cast<uint4*>(ln_dst + idx * 8) = make_uint4(
                f2_to_u32(x0.x * ln_rstd * g0.x, x0.y * ln_rstd * g0.y),
                f2_to_u32(x1.x * ln_rstd * g1.x, x1.y * ln_rstd * g1.y),
                f2_to_u32(x2.x * ln_rstd * g2.x, x2.y * ln_rstd * g2.y),
                f2_to_u32(x3.x * ln_rstd * g3.x, x3.y * ln_rstd * g3.y)
            );
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Bank-Conflict-Free 1-Pass SMEM-Cached BlockAttnRes BF16 Backward
//    Deletes 16 KB s_dq[4][1024] (8-way bank conflicts!) + deletes 2nd DRAM read
//    of all source tensors via bank-conflict-free uint4 s_x[4][kNumSrc][64]!
// -----------------------------------------------------------------------------
template <int kNumSrc>
__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_bwd_bf16_sm120_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdSm120Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];

    union BwdSmem {
        uint4 s_x[kArWarps][kNumSrc][64];  // 4..16 KB during row loop
        float s_red[kArWarps][8][64];  // 8 KB during final 1-barrier reduction (zero extra SMEM!)
    };

    __shared__ BwdSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
            s_dsrc[s] = v.d_sources_bf16_io[s];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    uint4 qw[kSm120MaxChunks];
    float dq_acc[kSm120MaxChunks][8];
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dq_acc[c][k] = 0.0F;
        }
    }

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
        const Bf16* dhp = v.d_out_bf16 + r_off;

        uint4 dh_reg[kSm120MaxChunks];
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
            dh_reg[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(dhp + idx * 8) : uint4{};
        }

        float dalpha[kNumSrc];
        float qdot[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const Bf16* sp = s_src[s] + r_off;
            float da = 0.0F;
            float qd = 0.0F;
#pragma unroll
            for (int c = 0; c < kSm120MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                    smem.s_x[warp][s][idx] = xv;
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qw[c], xv);
                }
            }
            dalpha[s] = warp_sum(da);
            qdot[s] = warp_sum(qd);
        }

        float m = 0.0F;
        float a_reg[kNumSrc];
        float r_reg[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            a_reg[s] = v.alpha[s_off + static_cast<Sz>(s)];
            r_reg[s] = v.rstd[s_off + static_cast<Sz>(s)];
            m = fmaf(a_reg[s], dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = a_reg[s];
            const float r = r_reg[s];
            const float dz_r = a * (dalpha[s] - m) * r;
            const float cs = dz_r * r * r * qdot[s] * inv_w;
            Bf16* dvp = s_dsrc[s] + r_off;
            const bool use_skip =
                (!opts.overwrite_all && (s == kNumSrc - 1) && opts.last_skip_src_opt != nullptr);
            const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;
#pragma unroll
            for (int c = 0; c < kSm120MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const int col = idx * 8;
                    const uint4 xv = smem.s_x[warp][s][idx];
                    const uint4 cur = opts.overwrite_all
                        ? uint4{}
                        : *reinterpret_cast<const uint4*>(cur_base + col);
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

                    dq_acc[c][0] = fmaf(dz_r, x0.x, dq_acc[c][0]);
                    dq_acc[c][1] = fmaf(dz_r, x0.y, dq_acc[c][1]);
                    dq_acc[c][2] = fmaf(dz_r, x1.x, dq_acc[c][2]);
                    dq_acc[c][3] = fmaf(dz_r, x1.y, dq_acc[c][3]);
                    dq_acc[c][4] = fmaf(dz_r, x2.x, dq_acc[c][4]);
                    dq_acc[c][5] = fmaf(dz_r, x2.y, dq_acc[c][5]);
                    dq_acc[c][6] = fmaf(dz_r, x3.x, dq_acc[c][6]);
                    dq_acc[c][7] = fmaf(dz_r, x3.y, dq_acc[c][7]);
                }
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        __syncthreads();  // Ensure all warps finish reading smem.s_x before aliasing smem.s_red!
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                smem.s_red[warp][k][idx] = dq_acc[c][k];
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot = smem.s_red[0][k][idx] + smem.s_red[1][k][idx] +
                smem.s_red[2][k][idx] + smem.s_red[3][k][idx];
            atomicAdd(v.d_query_f32_io + j, tot);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Zero-SMEM-Atomic Persistent Register-Accumulating RMSNorm Backward (W<=512)
//    Eliminates 8-warp SMEM atomicAdd serialization (sh=10.08 -> ~0.3!) +
//    single-barrier bank-conflict-free epilogue reduction!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kArThreads, 6) v72_rmsnorm_bwd_sm120_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ float s_red[kArWarps][8][64];  // 8 KB, zero bank conflicts, 1 barrier!
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    uint4 gm[kSm120MaxChunks];
    float dg_acc[kSm120MaxChunks][8];
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
        const int idx = lane + c * 32;
        gm[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.gamma + idx * 8) : uint4{};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dg_acc[c][k] = 0.0F;
        }
    }

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        auto* dx8 = reinterpret_cast<uint4*>(v.d_x_out + off);
        const float rstd = v.rstd[row];

        uint4 dy_reg[kSm120MaxChunks];
        uint4 x_reg[kSm120MaxChunks];
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                dy_reg[c] = dy8[idx];
                x_reg[c] = x8[idx];
                const float2 d0 = u32_to_f2(dy_reg[c].x);
                const float2 d1 = u32_to_f2(dy_reg[c].y);
                const float2 d2 = u32_to_f2(dy_reg[c].z);
                const float2 d3 = u32_to_f2(dy_reg[c].w);
                const float2 x0 = u32_to_f2(x_reg[c].x);
                const float2 x1 = u32_to_f2(x_reg[c].y);
                const float2 x2 = u32_to_f2(x_reg[c].z);
                const float2 x3 = u32_to_f2(x_reg[c].w);
                const float2 g0 = u32_to_f2(gm[c].x);
                const float2 g1 = u32_to_f2(gm[c].y);
                const float2 g2 = u32_to_f2(gm[c].z);
                const float2 g3 = u32_to_f2(gm[c].w);
                dot = fmaf(d0.x * g0.x, x0.x, fmaf(d0.y * g0.y, x0.y, dot));
                dot = fmaf(d1.x * g1.x, x1.x, fmaf(d1.y * g1.y, x1.y, dot));
                dot = fmaf(d2.x * g2.x, x2.x, fmaf(d2.y * g2.y, x2.y, dot));
                dot = fmaf(d3.x * g3.x, x3.x, fmaf(d3.y * g3.y, x3.y, dot));
            } else {
                dy_reg[c] = uint4{};
                x_reg[c] = uint4{};
            }
        }
        dot = warp_sum(dot);
        const float coeff = dot * (rstd * rstd * rstd) * inv_w;

#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const float2 d0 = u32_to_f2(dy_reg[c].x);
                const float2 d1 = u32_to_f2(dy_reg[c].y);
                const float2 d2 = u32_to_f2(dy_reg[c].z);
                const float2 d3 = u32_to_f2(dy_reg[c].w);
                const float2 x0 = u32_to_f2(x_reg[c].x);
                const float2 x1 = u32_to_f2(x_reg[c].y);
                const float2 x2 = u32_to_f2(x_reg[c].z);
                const float2 x3 = u32_to_f2(x_reg[c].w);
                const float2 g0 = u32_to_f2(gm[c].x);
                const float2 g1 = u32_to_f2(gm[c].y);
                const float2 g2 = u32_to_f2(gm[c].z);
                const float2 g3 = u32_to_f2(gm[c].w);

                dg_acc[c][0] = fmaf(d0.x * x0.x, rstd, dg_acc[c][0]);
                dg_acc[c][1] = fmaf(d0.y * x0.y, rstd, dg_acc[c][1]);
                dg_acc[c][2] = fmaf(d1.x * x1.x, rstd, dg_acc[c][2]);
                dg_acc[c][3] = fmaf(d1.y * x1.y, rstd, dg_acc[c][3]);
                dg_acc[c][4] = fmaf(d2.x * x2.x, rstd, dg_acc[c][4]);
                dg_acc[c][5] = fmaf(d2.y * x2.y, rstd, dg_acc[c][5]);
                dg_acc[c][6] = fmaf(d3.x * x3.x, rstd, dg_acc[c][6]);
                dg_acc[c][7] = fmaf(d3.y * x3.y, rstd, dg_acc[c][7]);

                dx8[idx] = make_uint4(
                    f2_to_u32(d0.x * g0.x * rstd - x0.x * coeff, d0.y * g0.y * rstd - x0.y * coeff),
                    f2_to_u32(d1.x * g1.x * rstd - x1.x * coeff, d1.y * g1.y * rstd - x1.y * coeff),
                    f2_to_u32(d2.x * g2.x * rstd - x2.x * coeff, d2.y * g2.y * rstd - x2.y * coeff),
                    f2_to_u32(d3.x * g3.x * rstd - x3.x * coeff, d3.y * g3.y * rstd - x3.y * coeff)
                );
            }
        }
    }

    if (v.d_gamma_f32_acc != nullptr) {
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_red[warp][k][idx] = dg_acc[c][k];
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot =
                s_red[0][k][idx] + s_red[1][k][idx] + s_red[2][k][idx] + s_red[3][k][idx];
            atomicAdd(v.d_gamma_f32_acc + j, tot);
        }
    }
}

}  // namespace

bool try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdSm120Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kSm120MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.ln_out_bf16 == nullptr) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    switch (cfg.num_sources) {
        case 1:
            v72_block_attnres_rmsnorm_fwd_sm120_kernel<1>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 2:
            v72_block_attnres_rmsnorm_fwd_sm120_kernel<2>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 3:
            v72_block_attnres_rmsnorm_fwd_sm120_kernel<3>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 4:
            v72_block_attnres_rmsnorm_fwd_sm120_kernel<4>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        default:
            return false;
    }
}

bool try_launch_v72_block_attnres_bwd_bf16_sm120(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdSm120Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kSm120MaxSources || v.query_bf16 == nullptr ||
        v.d_out_bf16 == nullptr || v.alpha == nullptr || v.rstd == nullptr) {
        return false;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = 384U;  // 8 blocks/SM on 48-SM RTX 5070
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    switch (cfg.num_sources) {
        case 1:
            v72_block_attnres_bwd_bf16_sm120_kernel<1>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 2:
            v72_block_attnres_bwd_bf16_sm120_kernel<2>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 3:
            v72_block_attnres_bwd_bf16_sm120_kernel<3>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 4:
            v72_block_attnres_bwd_bf16_sm120_kernel<4>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        default:
            return false;
    }
}

bool try_launch_v72_rmsnorm_bwd_sm120(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        v.d_y == nullptr || v.x_in == nullptr || v.gamma == nullptr || v.rstd == nullptr ||
        v.d_x_out == nullptr) {
        return false;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = 384U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_rmsnorm_bwd_sm120_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v72::sm120
