#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/v71/g4_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace hydra3::kernels::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr int kS = 39;
constexpr int kD = 64;
constexpr float kScale = 0.125F;  // exact 1 / sqrt(64)
constexpr int kWarps = 3;
constexpr int kThreads = kWarps * 32;
constexpr int kPad = kWarps * 16;
constexpr int kNTiles = (kS + 7) / 8;  // 5 tiles covering cols 0..39 (col 39 masked)
constexpr int kKSteps = kD / 16;  // 4
constexpr int kPSteps = kPad / 16;  // 3
constexpr int kOTiles = kD / 8;  // 8 (also bf16x8 uint4 chunks per row)

using FragA = U32[kKSteps][4];
using FragP = U32[kPSteps][4];

struct HeadLayout {
    int h;
    Sz w, no, go, vo, lo;
};

union Bf16Alias {
    Bf16 mat[kPad * kD];
    Bf16 pmat[kPad * kPad];
};

struct alignas(128) AttnFwdSmem {
    Bf16 sk[kPad * kD];
    Bf16 sv[kPad * kD];
    float s_health[kWarps][4];
};

struct alignas(128) AttnBwdSmem {
    Bf16 sq[kPad * kD];
    Bf16 sdo[kPad * kD];
    Bf16Alias u_k_ds;
    Bf16Alias u_v_p;
    float s_d[kPad];
};

__device__ __forceinline__ HeadLayout make_head_layout(int heads) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const Sz w = static_cast<Sz>(heads) * static_cast<Sz>(kD);
    const Sz qs = 4U * w;
    const Sz ho = static_cast<Sz>(h) * static_cast<Sz>(kD);
    const Sz bt = static_cast<Sz>(b) * static_cast<Sz>(kS);
    return {h, w, bt * w + ho, bt * qs + w + ho, bt * qs + 3U * w + ho, static_cast<Sz>(bh) * kS};
}

__device__ __forceinline__ int swiz_d(int r, int c) {
    return c ^ (r & 7);
}

__device__ __forceinline__ float sigmoid_f32(float z) {
    return 1.0F / (1.0F + expf(-z));
}

__device__ __forceinline__ float warp_sum_f32(float x) {
    x += __shfl_xor_sync(kFullMask, x, 16);
    x += __shfl_xor_sync(kFullMask, x, 8);
    x += __shfl_xor_sync(kFullMask, x, 4);
    x += __shfl_xor_sync(kFullMask, x, 2);
    return x + __shfl_xor_sync(kFullMask, x, 1);
}

__device__ __forceinline__ uint4 load_x8_bf16(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        return *reinterpret_cast<const uint4*>(bp + off);
    }
    const float4 a = *reinterpret_cast<const float4*>(fp + off);
    const float4 b = *reinterpret_cast<const float4*>(fp + off + 4);
    return {
        pack_bf16x2(a.x, a.y),
        pack_bf16x2(a.z, a.w),
        pack_bf16x2(b.x, b.y),
        pack_bf16x2(b.z, b.w)
    };
}

__device__ __forceinline__ float2 load_f32x2(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bp + off));
    }
    return *reinterpret_cast<const float2*>(fp + off);
}

__device__ __forceinline__ void store_f32x2_opt(float* f, Bf16* b, Sz off, float x, float y) {
    if (f != nullptr) {
        *reinterpret_cast<float2*>(f + off) = make_float2(x, y);
    }
    if (b != nullptr) {
        *reinterpret_cast<__nv_bfloat162*>(b + off) = __floats2bfloat162_rn(x, y);
    }
}

__device__ __forceinline__ void load_mat_smem(
    Bf16* dst,
    const float* fsrc,
    const Bf16* bsrc,
    Sz base,
    Sz stride
) {
    auto* dv = reinterpret_cast<uint4*>(dst);
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    for (int i = static_cast<int>(threadIdx.x); i < kPad * kOTiles; i += kThreads) {
        const int r = i >> 3;
        const int c = i & 7;
        const Sz off = base + static_cast<Sz>(r) * stride + static_cast<Sz>(c * 8);
        dv[r * kOTiles + swiz_d(r, c)] = (r < kS) ? load_x8_bf16(fsrc, bsrc, off) : zero4;
    }
}

__device__ __forceinline__ void load_a_frags(FragA& a, const Bf16* sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int co = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const Bf16* p = sm + r * kD + swiz_d(r, kk * 2 + co) * 8;
        ldmatrix_x4(a[kk][0], a[kk][1], a[kk][2], a[kk][3], p);
    }
}

__device__ __forceinline__ void load_tr_p(FragP& a, const Bf16* sp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int tr_r = ((ln & 16) >> 1) + (ln & 7);
    const int tr_t = (tid >> 5) * 2 + ((ln & 8) >> 3);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        const Bf16* p = sp + sr * kPad + (tr_t ^ ((sr >> 2) & 1)) * 8;
        ldmatrix_x4_trans(a[kk][0], a[kk][1], a[kk][2], a[kk][3], p);
    }
}

__device__ __forceinline__ void store_p(Bf16* sp, const FragP& a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int to = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
        stmatrix_x4(p, a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
    }
}

__device__ __forceinline__ void gemm_nt(float* d, const FragA& a, const Bf16* sb, int t) {
    const int ln = static_cast<int>(threadIdx.x) & 31;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
    const int kr = t * 8 + (ln & 7);
    const int co = (ln >> 3) & 1;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        U32 b[2];
        ldmatrix_x2(b[0], b[1], sb + kr * kD + swiz_d(kr, kk * 2 + co) * 8);
        const U32* ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak[0], ak[1], ak[2], ak[3], b[0], b[1]);
    }
}

__device__ __forceinline__ void gemm_pv(float* d, const FragP& a, const Bf16* sb, int tj) {
    const int lr = static_cast<int>(threadIdx.x) & 15;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        U32 b[2];
        const int br = kk * 16 + lr;
        ldmatrix_x2_trans(b[0], b[1], sb + br * kD + swiz_d(br, tj) * 8);
        const U32* ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak[0], ak[1], ak[2], ak[3], b[0], b[1]);
    }
}

__device__ __forceinline__ void mma_store(
    const Bf16* sb,
    const FragP& a,
    float* fdst,
    Bf16* bdst,
    Sz base,
    Sz st
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, a, sb, tj);
        const Sz col = static_cast<Sz>(tj * 8 + gc * 2);
        if (r0 < kS) {
            store_f32x2_opt(fdst, bdst, base + static_cast<Sz>(r0) * st + col, o[0], o[1]);
        }
        if (r1 < kS) {
            store_f32x2_opt(fdst, bdst, base + static_cast<Sz>(r1) * st + col, o[2], o[3]);
        }
    }
}

// Universal SM 80/90/100/120 BF16 Tensor Core G1 FlashAttention forward for (T=39, HD=64).
// Exact FP32 softmax/accum/G1 gate, optional fused BF16 cast output, and exact G1 health stats.
__global__ __launch_bounds__(
    kThreads,
    4
) void v71_attn_g1_fwd_bf16_tc_g4_kernel(AttnG1Config cfg, AttnG1TcG4FwdViews v, float scale) {
    __shared__ AttnFwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, q_base_r = warp * 16, r0 = q_base_r + (lane >> 2), r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;

    // 1. Load K and V (BF16 direct or FP32 -> BF16) into swizzled SMEM; load Q into A-fragments.
    load_mat_smem(smem.sk, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.sv, v.qgkv, v.qgkv_bf16, hl.vo, qs);

    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    FragA qa;
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const Sz q_base = hl.no + static_cast<Sz>((half * 4 + g_col) * 8);
        uint4 q0 = (r0 < kS)
            ? load_x8_bf16(v.q_norm, v.q_norm_bf16, q_base + static_cast<Sz>(r0) * hl.w)
            : zero4;
        uint4 q1 = (r1 < kS)
            ? load_x8_bf16(v.q_norm, v.q_norm_bf16, q_base + static_cast<Sz>(r1) * hl.w)
            : zero4;
        transpose_4x4_u32_quad(g_col, q0.x, q0.y, q0.z, q0.w);
        transpose_4x4_u32_quad(g_col, q1.x, q1.y, q1.z, q1.w);
        const int k0 = half * 2;
        qa[k0][0] = q0.x;
        qa[k0][1] = q1.x;
        qa[k0][2] = q0.y;
        qa[k0][3] = q1.y;
        qa[k0 + 1][0] = q0.z;
        qa[k0 + 1][1] = q1.z;
        qa[k0 + 1][2] = q0.w;
        qa[k0 + 1][3] = q1.w;
    }
    __syncthreads();

    // 2. Compute S = Q @ K^T and exact FP32 softmax across each 4-lane quad.
    float s[kNTiles][4];
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(s[t], qa, smem.sk, t);
        const int c0 = t * 8 + g_col * 2;
        s[t][0] = (c0 < kS) ? (s[t][0] * scale) : -INFINITY;
        s[t][1] = (c0 + 1 < kS) ? (s[t][1] * scale) : -INFINITY;
        s[t][2] = (c0 < kS) ? (s[t][2] * scale) : -INFINITY;
        s[t][3] = (c0 + 1 < kS) ? (s[t][3] * scale) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0F;
    float sum1 = 0.0F;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = expf(s[t][0] - mx0);
        s[t][1] = expf(s[t][1] - mx0);
        s[t][2] = expf(s[t][2] - mx1);
        s[t][3] = expf(s[t][3] - mx1);
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 += __shfl_xor_sync(kFullMask, sum0, 1);
    sum0 += __shfl_xor_sync(kFullMask, sum0, 2);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 1);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 2);

    if (v.lse_out != nullptr && g_col == 0) {
        if (r0 < kS) {
            v.lse_out[hl.lo + static_cast<Sz>(r0)] = mx0 + logf(sum0);
        }
        if (r1 < kS) {
            v.lse_out[hl.lo + static_cast<Sz>(r1)] = mx1 + logf(sum1);
        }
    }

    // 3. Pack normalized P into m16n8k16 A-fragments in registers.
    const float inv0 = 1.0F / sum0;
    const float inv1 = 1.0F / sum1;
    FragP pa;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        pa[kk][0] = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk][1] = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        pa[kk][2] = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
        pa[kk][3] = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
    }

    const bool write_bf16 = (v.out_gated_bf16 != nullptr);
    if (write_bf16) {
        __syncthreads();  // Reuse dead smem.sk for coalesced 16B BF16 output staging.
    }

    // 4. Compute O = P @ V, apply exact FP32 G1 gate, write FP32 outputs, stage optional BF16.
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);
    float hs[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    auto apply_row = [&](int r, float o0, float o1, Sz col) -> U32 {
        if (r >= kS) {
            return 0U;
        }
        const Sz rs = static_cast<Sz>(r);
        const Sz n_off = hl.no + rs * hl.w + col;
        store_f32x2_opt(v.attn_raw_out, v.attn_raw_bf16_out, n_off, o0, o1);
        const float2 gz = load_f32x2(v.qgkv, v.qgkv_bf16, hl.go + rs * qs + col);
        const float g0 = sigmoid_f32(gz.x);
        const float g1 = sigmoid_f32(gz.y);
        const float2 y = make_float2(o0 * g0, o1 * g1);
        if (v.out_gated != nullptr) {
            *reinterpret_cast<float2*>(v.out_gated + n_off) = y;
        }
        if (do_health) {
            hs[0] += g0 + g1;
            hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
            hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
            hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
        }
        return write_bf16 ? pack_bf16x2(y.x, y.y) : 0U;
    };
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, pa, smem.sv, tj);
        const Sz col = static_cast<Sz>(tj * 8 + g_col * 2);
        const U32 bf0 = apply_row(r0, o[0], o[1], col);
        const U32 bf1 = apply_row(r1, o[2], o[3], col);
        if (write_bf16) {
            *reinterpret_cast<U32*>(smem.sk + r0 * kD + swiz_d(r0, tj) * 8 + g_col * 2) = bf0;
            *reinterpret_cast<U32*>(smem.sk + r1 * kD + swiz_d(r1, tj) * 8 + g_col * 2) = bf1;
        }
    }

    if (write_bf16) {
        __syncwarp();
        Bf16* dst = v.out_gated_bf16 + hl.no;
#pragma unroll
        for (int idx = lane; idx < 16 * kOTiles; idx += 32) {
            const int r = q_base_r + (idx >> 3);
            const int c = idx & 7;
            if (r < kS) {
                const Sz dst_off = static_cast<Sz>(r) * hl.w + static_cast<Sz>(c * 8);
                *reinterpret_cast<uint4*>(dst + dst_off) =
                    *reinterpret_cast<const uint4*>(smem.sk + r * kD + swiz_d(r, c) * 8);
            }
        }
    }

    if (do_health) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            hs[m] = warp_sum_f32(hs[m]);
            if (lane == 0) {
                smem.s_health[warp][m] = hs[m];
            }
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = smem.s_health[0][tid] + smem.s_health[1][tid] + smem.s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + hl.h * 4 + tid, tot);
            }
        }
    }
}

// Universal SM 80/90/100/120 BF16 Tensor Core G1 FlashAttention backward for (T=39, HD=64).
// Single-pass dG/dO_raw/D_i prologue + 3-barrier 2-phase Tensor Core dQ, dV, dK with exact FP32 D_i.
__global__ __launch_bounds__(
    kThreads,
    4
) void v71_attn_g1_bwd_bf16_tc_g4_kernel(AttnG1Config cfg, AttnG1TcG4BwdViews v, float scale) {
    __shared__ AttnBwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;

    // 1. Load Q, K, V (BF16 direct or FP32 -> BF16) into XOR-swizzled SMEM.
    load_mat_smem(smem.sq, v.q_norm, v.q_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.u_k_ds.mat, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.u_v_p.mat, v.qgkv, v.qgkv_bf16, hl.vo, qs);

    // 2. Single-pass exact FP32 dG write (FP32 and/or BF16), D_i = dot(dO_raw, attn_raw), and sdo.
    const Sz lane_col = static_cast<Sz>(lane * 2);
    for (int r = warp; r < kPad; r += kWarps) {
        auto* sdo_pair =
            reinterpret_cast<U32*>(smem.sdo + r * kD + swiz_d(r, lane >> 2) * 8 + g_col * 2);
        float d_row = 0.0F;
        if (r < kS) {
            const Sz rs = static_cast<Sz>(r);
            const Sz n_off = hl.no + rs * hl.w + lane_col;
            const Sz g_off = hl.go + rs * qs + lane_col;
            const float2 dout = load_f32x2(v.d_out_gated, v.d_out_gated_bf16, n_off);
            const float2 raw = load_f32x2(v.attn_raw, v.attn_raw_bf16, n_off);
            const float2 gz = load_f32x2(v.qgkv, v.qgkv_bf16, g_off);
            const float s0 = sigmoid_f32(gz.x);
            const float s1 = sigmoid_f32(gz.y);
            const float2 dr = make_float2(dout.x * s0, dout.y * s1);
            const float2 p = make_float2(dr.x * raw.x, dr.y * raw.y);
            const float2 dg = make_float2(p.x * (1.0F - s0), p.y * (1.0F - s1));
            store_f32x2_opt(v.dqgkv, v.dqgkv_gv_bf16_out, g_off, dg.x, dg.y);
            *sdo_pair = pack_bf16x2(dr.x, dr.y);
            d_row = warp_sum_f32(p.x + p.y);
        } else {
            *sdo_pair = 0U;
        }
        if (lane == 0) {
            smem.s_d[r] = d_row;
        }
    }
    __syncthreads();  // Barrier 1: sq, sk, sv, sdo, s_d ready.

    // 3. Phase 1: Recompute S = Q @ K^T -> P = expf(S * scale - lse).
    FragA fa;
    load_a_frags(fa, smem.sq);
    const float lse0 = (r0 < kS) ? v.lse[hl.lo + static_cast<Sz>(r0)] : 0.0F;
    const float lse1 = (r1 < kS) ? v.lse[hl.lo + static_cast<Sz>(r1)] : 0.0F;

    float p_reg[kNTiles][4];
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(p_reg[t], fa, smem.u_k_ds.mat, t);
        const int c0 = t * 8 + g_col * 2;
        p_reg[t][0] = (r0 < kS && c0 < kS) ? expf(p_reg[t][0] * scale - lse0) : 0.0F;
        p_reg[t][1] = (r0 < kS && c0 + 1 < kS) ? expf(p_reg[t][1] * scale - lse0) : 0.0F;
        p_reg[t][2] = (r1 < kS && c0 < kS) ? expf(p_reg[t][2] * scale - lse1) : 0.0F;
        p_reg[t][3] = (r1 < kS && c0 + 1 < kS) ? expf(p_reg[t][3] * scale - lse1) : 0.0F;
    }

    // 4. Compute dP = dO_raw @ V^T tile-by-tile and pack P and dS = P*(dP - D_i)*scale.
    load_a_frags(fa, smem.sdo);
    const float d_i0 = smem.s_d[r0];
    const float d_i1 = smem.s_d[r1];
    FragP pa;
    FragP dsa;
    auto pack_tile = [&](int t, U32& p0, U32& p1, U32& ds0, U32& ds1) {
        float dp[4];
        gemm_nt(dp, fa, smem.u_v_p.mat, t);
        const float* pt = p_reg[t];
        p0 = pack_bf16x2(pt[0], pt[1]);
        p1 = pack_bf16x2(pt[2], pt[3]);
        ds0 = pack_bf16x2(pt[0] * (dp[0] - d_i0) * scale, pt[1] * (dp[1] - d_i0) * scale);
        ds1 = pack_bf16x2(pt[2] * (dp[2] - d_i1) * scale, pt[3] * (dp[3] - d_i1) * scale);
    };
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        pack_tile(kk * 2, pa[kk][0], pa[kk][1], dsa[kk][0], dsa[kk][1]);
        if (kk * 2 + 1 < kNTiles) {
            pack_tile(kk * 2 + 1, pa[kk][2], pa[kk][3], dsa[kk][2], dsa[kk][3]);
        } else {
            pa[kk][2] = pa[kk][3] = dsa[kk][2] = dsa[kk][3] = 0U;
        }
    }

    // 5. Compute dQ = dS @ K directly from dsa registers.
    if (v.dq_norm != nullptr) {
        mma_store(smem.u_k_ds.mat, dsa, v.dq_norm, nullptr, hl.no, hl.w);
    }
    __syncthreads();  // Barrier 2: sk and sv reads done; alias buffers with sds and sp.

    // 6. Stage P and dS into SMEM for Phase 2 transposed loads.
    const bool want_dv = (v.dqgkv != nullptr) || (v.dqgkv_gv_bf16_out != nullptr);
    if (want_dv) {
        store_p(smem.u_v_p.pmat, pa);
    }
    if (v.dk_norm != nullptr) {
        store_p(smem.u_k_ds.pmat, dsa);
    }
    __syncthreads();  // Barrier 3: sp and sds ready for Phase 2.

    // 7. Phase 2: warp owns key/value rows r0, r1 -> compute dV = P^T @ dO_raw and dK = dS^T @ Q.
    FragP a_tr;
    if (want_dv) {
        load_tr_p(a_tr, smem.u_v_p.pmat);
        mma_store(smem.sdo, a_tr, v.dqgkv, v.dqgkv_gv_bf16_out, hl.vo, qs);
    }
    if (v.dk_norm != nullptr) {
        load_tr_p(a_tr, smem.u_k_ds.pmat);
        mma_store(smem.sq, a_tr, v.dk_norm, nullptr, hl.no, hl.w);
    }
}

constexpr bool has_view(const void* a, const void* b) noexcept {
    return (a != nullptr) || (b != nullptr);
}

}  // namespace

void launch_v71_attn_g1_fwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD) {
        if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr ||
            v.out_gated == nullptr ||
            (v.attn_raw_bf16_out != nullptr && v.attn_raw_out == nullptr)) {
            throw std::invalid_argument(
                "v71_attn_g1_fwd_tc_g4: non-TC fallback requires non-null FP32 views"
            );
        }
        const AttnG1FwdViews
            fv{v.q_norm, v.k_norm, v.qgkv, v.out_gated, v.lse_out, v.attn_raw_out, v.g1_head_stats};
        launch_v71_attn_g1_fwd(cfg, fv, s);
        const Sz n = static_cast<Sz>(cfg.batch) * static_cast<Sz>(cfg.seq_len) *
            static_cast<Sz>(cfg.heads) * static_cast<Sz>(cfg.head_dim);
        if (v.out_gated_bf16 != nullptr) {
            launch_v71_cast_f32_to_bf16(v.out_gated, v.out_gated_bf16, n, false, 0ULL, 0U, s);
        }
        if (v.attn_raw_bf16_out != nullptr) {
            launch_v71_cast_f32_to_bf16(v.attn_raw_out, v.attn_raw_bf16_out, n, false, 0ULL, 0U, s);
        }
        return;
    }
    if (cfg.heads <= 0 || !has_view(v.q_norm, v.q_norm_bf16) ||
        !has_view(v.k_norm, v.k_norm_bf16) || !has_view(v.qgkv, v.qgkv_bf16) ||
        !has_view(v.out_gated, v.out_gated_bf16)) {
        throw std::invalid_argument("v71_attn_g1_fwd_tc_g4: invalid heads or null required view");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_fwd_bf16_tc_g4_kernel<<<blocks, kThreads, 0, s>>>(cfg, v, kScale);
}

void launch_v71_attn_g1_bwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD) {
        if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr ||
            v.attn_raw == nullptr || v.lse == nullptr || v.d_out_gated == nullptr ||
            v.dqgkv_gv_bf16_out != nullptr) {
            throw std::invalid_argument(
                "v71_attn_g1_bwd_tc_g4: non-TC fallback requires non-null FP32 views"
            );
        }
        AttnG1BwdViews bv{v.q_norm, v.k_norm, v.qgkv, v.attn_raw, v.lse, v.d_out_gated};
        bv.dq_norm = v.dq_norm;
        bv.dk_norm = v.dk_norm;
        bv.dqgkv = v.dqgkv;
        launch_v71_attn_g1_bwd(cfg, bv, s);
        return;
    }
    if (cfg.heads <= 0 || !has_view(v.q_norm, v.q_norm_bf16) ||
        !has_view(v.k_norm, v.k_norm_bf16) || !has_view(v.qgkv, v.qgkv_bf16) ||
        !has_view(v.attn_raw, v.attn_raw_bf16) || v.lse == nullptr ||
        !has_view(v.d_out_gated, v.d_out_gated_bf16) || !has_view(v.dqgkv, v.dqgkv_gv_bf16_out)) {
        throw std::invalid_argument("v71_attn_g1_bwd_tc_g4: invalid heads or null required view");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_bwd_bf16_tc_g4_kernel<<<blocks, kThreads, 0, s>>>(cfg, v, kScale);
}

}  // namespace hydra3::v71::kernels
