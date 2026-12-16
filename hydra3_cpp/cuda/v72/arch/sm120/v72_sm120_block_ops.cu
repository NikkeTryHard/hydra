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

__device__ __forceinline__ U32 rms_scale_pair(U32 xu, U32 gu, float rstd) noexcept {
    const float2 fx = u32_to_f2(xu);
    const float2 fg = u32_to_f2(gu);
    return f2_to_u32(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
}

__device__ __forceinline__ U32 attnres_bwd_pair(
    U32 xu,
    U32 du,
    U32 qu,
    U32 cu,
    float a,
    float dz_r,
    float cs,
    float& dq0,
    float& dq1
) noexcept {
    const float2 xf = u32_to_f2(xu);
    const float2 df = u32_to_f2(du);
    const float2 qf = u32_to_f2(qu);
    const float2 cf = u32_to_f2(cu);
    dq0 = fmaf(dz_r, xf.x, dq0);
    dq1 = fmaf(dz_r, xf.y, dq1);
    const float o0 = fmaf(-cs, xf.x, fmaf(dz_r, qf.x, fmaf(a, df.x, cf.x)));
    const float o1 = fmaf(-cs, xf.y, fmaf(dz_r, qf.y, fmaf(a, df.y, cf.y)));
    return f2_to_u32(o0, o1);
}

__device__ __forceinline__ float rms_bwd_dot_pair(U32 du, U32 xu, U32 gu) noexcept {
    const float2 df = u32_to_f2(du);
    const float2 xf = u32_to_f2(xu);
    const float2 gf = u32_to_f2(gu);
    return fmaf(df.x * gf.x, xf.x, df.y * gf.y * xf.y);
}

__device__ __forceinline__ U32
rms_bwd_out_pair(U32 du, U32 xu, U32 gu, float rstd, float coeff, float& dg0, float& dg1) noexcept {
    const float2 df = u32_to_f2(du);
    const float2 xf = u32_to_f2(xu);
    const float2 gf = u32_to_f2(gu);
    dg0 = fmaf(df.x * xf.x, rstd, dg0);
    dg1 = fmaf(df.y * xf.y, rstd, dg1);
    return f2_to_u32(
        fmaf(-xf.x, coeff, df.x * gf.x * rstd),
        fmaf(-xf.y, coeff, df.y * gf.y * rstd)
    );
}

// 1. Fused 1-Pass Register-Cached BlockAttnRes + Optional LoopEmb + RMSNorm Fwd
//    Templated on kSmemCols (48 for W<=384 -> -25% SMEM -> higher occupancy!).
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_rmsnorm_fwd_sm120_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdSm120Views v
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ uint4 s_x[kArWarps][kNumSrc][kSmemCols];  // 3..12 KB (W<=384) -> 0 spills!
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
    const float inv_sm = __frcp_rn(sm);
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
                auto add_l = [](U32 pre_u, U32 lu) -> U32 {
                    const float2 pf = u32_to_f2(pre_u);
                    const float2 lf = u32_to_f2(lu);
                    return f2_to_u32(pf.x + lf.x, pf.y + lf.y);
                };
                h_bf16[c] = make_uint4(
                    add_l(f2_to_u32(o0, o1), lv.x),
                    add_l(f2_to_u32(o2, o3), lv.y),
                    add_l(f2_to_u32(o4, o5), lv.z),
                    add_l(f2_to_u32(o6, o7), lv.w)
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
            *reinterpret_cast<uint4*>(ln_dst + idx * 8) = make_uint4(
                rms_scale_pair(h_bf16[c].x, gm.x, ln_rstd),
                rms_scale_pair(h_bf16[c].y, gm.y, ln_rstd),
                rms_scale_pair(h_bf16[c].z, gm.z, ln_rstd),
                rms_scale_pair(h_bf16[c].w, gm.w, ln_rstd)
            );
        }
    }
}

// 2. Low-Register Bank-Conflict-Free 1-Pass SMEM-Cached BlockAttnRes BF16 Bwd
//    Pair-by-pair unpack cuts registers 96 -> ~56 (~1.8x occupancy) + kSmemCols=48
//    for W<=384 cuts SMEM 16 KB -> 12 KB with STACK: 0!
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_bwd_bf16_sm120_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdSm120Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];

    union BwdSmem {
        uint4 s_x[kArWarps][kNumSrc][kSmemCols];  // 3..12 KB (W<=384) during row loop
        float s_red[kArWarps][8][kSmemCols];  // 6..8 KB during final 1-barrier reduction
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

    float dq_acc[kSm120MaxChunks][8];
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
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
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8));
                    smem.s_x[warp][s][idx] = xv;
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qv, xv);
                }
            }
            dalpha[s] = warp_sum(da);
            qdot[s] = warp_sum(qd);
        }

        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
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
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + col));
                    const uint4 cur = opts.overwrite_all
                        ? uint4{}
                        : *reinterpret_cast<const uint4*>(cur_base + col);
                    *reinterpret_cast<uint4*>(dvp + col) = make_uint4(
                        attnres_bwd_pair(
                            xv.x,
                            dh_reg[c].x,
                            qv.x,
                            cur.x,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][0],
                            dq_acc[c][1]
                        ),
                        attnres_bwd_pair(
                            xv.y,
                            dh_reg[c].y,
                            qv.y,
                            cur.y,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][2],
                            dq_acc[c][3]
                        ),
                        attnres_bwd_pair(
                            xv.z,
                            dh_reg[c].z,
                            qv.z,
                            cur.z,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][4],
                            dq_acc[c][5]
                        ),
                        attnres_bwd_pair(
                            xv.w,
                            dh_reg[c].w,
                            qv.w,
                            cur.w,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][6],
                            dq_acc[c][7]
                        )
                    );
                }
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        __syncthreads();  // Ensure all warps finish reading smem.s_x before aliasing smem.s_red!
#pragma unroll
        for (int c = 0; c < kSm120MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < kSmemCols) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    smem.s_red[warp][k][idx] = dq_acc[c][k];
                }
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

// 3. Zero-SMEM-Atomic Low-Register Persistent RMSNorm Backward (W<=512)
//    Pair-by-pair unpack + L1 __ldg gamma cuts registers 80 -> ~66 (7 blocks/SM) with STACK: 0!
__global__ void __launch_bounds__(kArThreads, 7) v72_rmsnorm_bwd_sm120_kernel(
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

    float dg_acc[kSm120MaxChunks][8];
#pragma unroll
    for (int c = 0; c < kSm120MaxChunks; ++c) {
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
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dot += rms_bwd_dot_pair(dy_reg[c].x, x_reg[c].x, gv.x);
                dot += rms_bwd_dot_pair(dy_reg[c].y, x_reg[c].y, gv.y);
                dot += rms_bwd_dot_pair(dy_reg[c].z, x_reg[c].z, gv.z);
                dot += rms_bwd_dot_pair(dy_reg[c].w, x_reg[c].w, gv.w);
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
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dx8[idx] = make_uint4(
                    rms_bwd_out_pair(
                        dy_reg[c].x,
                        x_reg[c].x,
                        gv.x,
                        rstd,
                        coeff,
                        dg_acc[c][0],
                        dg_acc[c][1]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].y,
                        x_reg[c].y,
                        gv.y,
                        rstd,
                        coeff,
                        dg_acc[c][2],
                        dg_acc[c][3]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].z,
                        x_reg[c].z,
                        gv.z,
                        rstd,
                        coeff,
                        dg_acc[c][4],
                        dg_acc[c][5]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].w,
                        x_reg[c].w,
                        gv.w,
                        rstd,
                        coeff,
                        dg_acc[c][6],
                        dg_acc[c][7]
                    )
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

bool al16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & std::uintptr_t{15U}) == 0U;
}

}  // namespace

bool try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdSm120Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kSm120MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.ln_out_bf16 == nullptr || !al16(v.query_bf16) ||
        !al16(v.rms_gamma_bf16) || !al16(v.ln_out_bf16) || !al16(v.loop_emb_opt) ||
        !al16(v.ar_out_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || !al16(v.sources_bf16[s])) {
            return false;
        }
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const bool w384 = (cfg.width <= 384);
    switch (cfg.num_sources) {
        case 1:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        case 2:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        case 3:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        case 4:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_sm120_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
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
        v.d_out_bf16 == nullptr || v.alpha == nullptr || v.rstd == nullptr || !al16(v.query_bf16) ||
        !al16(v.d_out_bf16) || (!opts.overwrite_all && !al16(opts.last_skip_src_opt))) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !al16(v.sources_bf16[s]) || !al16(v.d_sources_bf16_io[s])) {
            return false;
        }
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = 288U;  // Exact 1 full wave (6 blocks/SM * 48 SMs on RTX 5070)
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    const bool w384 = (cfg.width <= 384);
    switch (cfg.num_sources) {
        case 1:
            if (w384) {
                v72_block_attnres_bwd_bf16_sm120_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_sm120_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        case 2:
            if (w384) {
                v72_block_attnres_bwd_bf16_sm120_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_sm120_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        case 3:
            if (w384) {
                v72_block_attnres_bwd_bf16_sm120_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_sm120_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        case 4:
            if (w384) {
                v72_block_attnres_bwd_bf16_sm120_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_sm120_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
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
        v.d_x_out == nullptr || !al16(v.d_y) || !al16(v.x_in) || !al16(v.gamma) ||
        !al16(v.d_x_out)) {
        return false;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = 336U;  // Exact 1 full wave (7 blocks/SM * 48 SMs on RTX 5070)
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_rmsnorm_bwd_sm120_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v72::sm120
