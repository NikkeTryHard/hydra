#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/gh200_evt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "v72_gemm_detail.cuh"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

__device__ __forceinline__ std::uint32_t bias_silu_pair(
    std::uint32_t px,
    std::uint32_t pb,
    std::uint32_t pr,
    bool has_res,
    std::uint32_t& pre_out
) noexcept {
    const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&px));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb));
    float v0 = x.x + b.x;
    float v1 = x.y + b.y;
    if (has_res) {
        const float2 r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pr));
        v0 += r.x;
        v1 += r.y;
    }
    const __nv_bfloat162 pre = __floats2bfloat162_rn(v0, v1);
    pre_out = *reinterpret_cast<const std::uint32_t*>(&pre);
    const float a0 = v0 * __frcp_rn(1.0F + __expf(-v0));
    const float a1 = v1 * __frcp_rn(1.0F + __expf(-v1));
    const __nv_bfloat162 act = __floats2bfloat162_rn(a0, a1);
    return *reinterpret_cast<const std::uint32_t*>(&act);
}

// Zero-dead-warp W == 256 SiLU + bias (+ optional residual): 4 warps/CTA = 4 rows/CTA,
// 32 lanes x 8 BF16 (uint4) = 256 exact -> 100% active lanes, 0% dead warps, STACK: 0.
__global__ void __launch_bounds__(128, 8) v72_add_bias_silu_bf16_w256_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias) + lane);
    const bool has_res = (res_opt != nullptr);
    const bool want_pre = (pre_out != nullptr);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < rows; r += row_stride) {
        const Sz off = static_cast<Sz>(r) * 256U;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + off) + lane);
        const uint4 rv =
            has_res ? __ldg(reinterpret_cast<const uint4*>(res_opt + off) + lane) : uint4{};
        uint4 pv{};
        const uint4 av = make_uint4(
            bias_silu_pair(xv.x, bv.x, rv.x, has_res, pv.x),
            bias_silu_pair(xv.y, bv.y, rv.y, has_res, pv.y),
            bias_silu_pair(xv.z, bv.z, rv.z, has_res, pv.z),
            bias_silu_pair(xv.w, bv.w, rv.w, has_res, pv.w)
        );
        if (want_pre) {
            reinterpret_cast<uint4*>(pre_out + off)[lane] = pv;
        }
        reinterpret_cast<uint4*>(act_out + off)[lane] = av;
    }
}

__global__ void __launch_bounds__(128, 8) v72_add_bias_silu_bf16_vec8_kernel(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols
) {
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int cols8 = cols >> 3;
    if (c8 >= cols8) {
        return;
    }
    const uint4 bv = reinterpret_cast<const uint4*>(bias)[c8];
    const bool has_res = (res_opt != nullptr);
    const bool want_pre = (pre_out != nullptr);
    const Sz cs = static_cast<Sz>(cols);
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 xv = reinterpret_cast<const uint4*>(x + off)[c8];
        const uint4 rv = has_res ? reinterpret_cast<const uint4*>(res_opt + off)[c8] : uint4{};
        uint4 pv{};
        const uint4 av = make_uint4(
            bias_silu_pair(xv.x, bv.x, rv.x, has_res, pv.x),
            bias_silu_pair(xv.y, bv.y, rv.y, has_res, pv.y),
            bias_silu_pair(xv.z, bv.z, rv.z, has_res, pv.z),
            bias_silu_pair(xv.w, bv.w, rv.w, has_res, pv.w)
        );
        if (want_pre) {
            reinterpret_cast<uint4*>(pre_out + off)[c8] = pv;
        }
        reinterpret_cast<uint4*>(act_out + off)[c8] = av;
    }
}

void launch_add_bias_silu_bf16(
    const Bf16* x,
    const Bf16* bias,
    const Bf16* res_opt,
    Bf16* pre_out,
    Bf16* act_out,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (cols == 256) {
        const unsigned int raw_blk = static_cast<unsigned int>((rows + 3) / 4);
        const unsigned int blocks = (raw_blk < 65535U) ? raw_blk : 65535U;
        v72_add_bias_silu_bf16_w256_kernel<<<blocks, 128U, 0U, stream>>>(
            x,
            bias,
            res_opt,
            pre_out,
            act_out,
            rows
        );
        return;
    }
    const int cols8 = cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const unsigned int gy = static_cast<unsigned int>((rows < 65535) ? rows : 65535);
    v72_add_bias_silu_bf16_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(
        x,
        bias,
        res_opt,
        pre_out,
        act_out,
        rows,
        cols
    );
}

// Extracts hero seat [B, W] from seats [B, 4, W] (slot 0) via coalesced 128-bit uint4 copies.
__global__ void __launch_bounds__(
    256,
    4
) v72_extract_hero_seat_bf16_kernel(const Bf16* seats, Bf16* hero_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - b * static_cast<Sz>(w8));
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(hero_out + b * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + b * 4U * wu) + c8);
}

// Extracts 3 opponent seats [B, 3, W] from seats [B, 4, W] (slots 1..3) via 128-bit uint4 copies.
__global__ void __launch_bounds__(
    256,
    4
) v72_extract_opp_seats_bf16_kernel(const Bf16* seats, Bf16* opp_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - row * static_cast<Sz>(w8));
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(opp_out + row * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + (b * 4U + 1U + opp) * wu) + c8);
}

struct CandDirectFwdArgs {
    const float* w_cand_direct_f32 = nullptr;  // [13, 16] FP32
    const Bf16* cand_feat_bf16 = nullptr;  // [TC, 16]
    const std::int8_t* desc_i8 = nullptr;  // [TC, 16]
    float* logits_raw_io = nullptr;  // [TC]
    float* logits_out = nullptr;  // [TC]
    int total_cands = 0;
    float softcap = 18.0F;
};

// M4b CandDirect: adds FP32 uncapped w_cand_direct[kind, :] . cand_feat into logits_raw
// BEFORE softcap (exact parity with model.py:_cand_direct_delta, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_cand_direct_add_softcap_fwd_kernel(
    CandDirectFwdArgs a
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= a.total_cands) {
        return;
    }
    const int kr = static_cast<int>(a.desc_i8[static_cast<Sz>(c) * kV72ActionDescWidth + 1U]);
    const int kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    const float* wrow = a.w_cand_direct_f32 + static_cast<Sz>(kind) * kV73CandFeatCols;
    const Bf16* cf = a.cand_feat_bf16 + static_cast<Sz>(c) * kV73CandFeatCols;
    float delta = 0.0F;
#pragma unroll
    for (int j = 0; j < kV73CandFeatCols; ++j) {
        delta = fmaf(__ldg(wrow + j), __bfloat162float(cf[j]), delta);
    }
    const float raw = a.logits_raw_io[c] + delta;
    a.logits_raw_io[c] = raw;
    a.logits_out[c] = (a.softcap > 0.0F) ? (a.softcap * tanhf(raw / a.softcap)) : raw;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_relu_bf16_fwd_kernel(const Bf16* __restrict__ x, Bf16* __restrict__ out, Sz numel) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (idx >= numel) {
        return;
    }
    const float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16((v > 0.0F) ? v : 0.0F);
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_bias_f32_kernel(float* y, const float* bias, int rows, int cols) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    if (idx >= total) {
        return;
    }
    y[idx] += bias[idx % static_cast<Sz>(cols)];
}

__global__ void __launch_bounds__(256, 4) v72_add_loop_emb_bf16_kernel(
    const Bf16* src,
    const Bf16* loop_emb,
    Bf16* dst,
    int rows,
    int width
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % static_cast<Sz>(width));
    dst[idx] = __float2bfloat16(__bfloat162float(src[idx]) + __bfloat162float(loop_emb[c]));
}

__device__ __forceinline__ V72PayoffVec
dev_payoff_vec(V72UtilityMode mode, float uma_lambda) noexcept {
    if (mode == V72UtilityMode::ArenaPlackettLuce) {
        return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
    }
    if (mode == V72UtilityMode::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
}

struct DistQRepricePerLaneArgs {
    const float* q_rk4_logits = nullptr;
    float* q_out = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const float* lane_lambda = nullptr;
    int batch = 0;
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
};

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_per_lane_kernel(
    DistQRepricePerLaneArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + warp;
    if (b >= a.batch) {
        return;
    }
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const int off = static_cast<int>(a.offsets[b]);
    const V72PayoffVec pv = dev_payoff_vec(a.u_mode, a.lane_lambda[b]);
    for (int k = lane; k < lc; k += 32) {
        const int c = off + k;
        const float* z = a.q_rk4_logits + static_cast<Sz>(c) * 4U;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        a.q_out[c] = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
    }
}

struct DistQRepriceAll4PerLaneArgs {
    const float* q_act = nullptr;
    const float* q_opp_rk4_logits = nullptr;
    float* q4_rel_out = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const float* lane_lambda = nullptr;
    int batch = 0;
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
};

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_all4_per_lane_kernel(
    DistQRepriceAll4PerLaneArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + warp;
    if (b >= a.batch) {
        return;
    }
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const int off = static_cast<int>(a.offsets[b]);
    const V72PayoffVec pv = dev_payoff_vec(a.u_mode, a.lane_lambda[b]);
    for (int k = lane; k < lc; k += 32) {
        const int c = off + k;
        float* dst = a.q4_rel_out + static_cast<Sz>(c) * 4U;
        dst[0] = a.q_act[c];
        const float* zbase = a.q_opp_rk4_logits + static_cast<Sz>(c) * 12U;
#pragma unroll
        for (int opp = 0; opp < 3; ++opp) {
            const float* z = zbase + opp * 4;
            const float z0 = z[0];
            const float z1 = z[1];
            const float z2 = z[2];
            const float z3 = z[3];
            const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
            const float e0 = expf(z0 - mx);
            const float e1 = expf(z1 - mx);
            const float e2 = expf(z2 - mx);
            const float e3 = expf(z3 - mx);
            const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
            dst[1 + opp] = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
        }
    }
}

// Reprices per-action 4-rank logits [TC, 4] via softmax(z) . payoff.u -> Q_u [TC] (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_kernel(
    const float* q_rk4_logits,
    float* q_out,
    int total_cands,
    V72PayoffVec payoff
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= total_cands) {
        return;
    }
    const float* z = q_rk4_logits + static_cast<Sz>(c) * 4U;
    const float z0 = z[0];
    const float z1 = z[1];
    const float z2 = z[2];
    const float z3 = z[3];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    q_out[c] = (e0 * payoff.u[0] + e1 * payoff.u[1] + e2 * payoff.u[2] + e3 * payoff.u[3]) * inv;
}

// VR-1C: combines acting-seat Q [TC] and 3-opp rank4 logits [TC, 12] -> [TC, 4] repriced Q_rel.
__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_all4_kernel(
    const float* q_act,
    const float* q_opp_rk4_logits,
    float* q4_rel_out,
    int total_cands,
    V72PayoffVec payoff
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= total_cands) {
        return;
    }
    float* dst = q4_rel_out + static_cast<Sz>(c) * 4U;
    dst[0] = q_act[c];
    const float* zbase = q_opp_rk4_logits + static_cast<Sz>(c) * 12U;
#pragma unroll
    for (int opp = 0; opp < 3; ++opp) {
        const float* z = zbase + opp * 4;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        dst[1 + opp] =
            (e0 * payoff.u[0] + e1 * payoff.u[1] + e2 * payoff.u[2] + e3 * payoff.u[3]) * inv;
    }
}

__device__ __forceinline__ float b1_dot4(float4 a, float4 b) noexcept {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Builds B1_CD1 [B, 4, 37] logits from seat_p [B, 4, R_b] (opp1, opp2, opp3, glob)
// and tile_p [B, 37, R_b] (34 standard tiles + 3 red5 slots from tiles 4, 13, 22).
// 1 CTA (4 warps = 128 threads) per game: cooperatively caches seat_p[4][128] (2 KiB SMEM) once
// with coalesced float4 loads, holds each lane's 4 seat slices in registers, and streams tile_p
// once with 2-tile unrolled float4 loads across all 37 tiles.
__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_fwd_kernel(
    const float* __restrict__ seat_p,  // [B, 4, 128]
    const float* __restrict__ tile_p,  // [B, 37, 128]
    const float* __restrict__ b1_bias,  // [4, 37]
    float* __restrict__ logits_out,  // [B, 4, 37]
    int batch
) {
    static_assert(
        kV72BeliefRank == 128,
        "v72_b1_bilinear_fwd_kernel requires kV72BeliefRank == 128"
    );
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kR = kV72BeliefRank;
    constexpr int kR4 = kR / 4;
    const float scale = rsqrtf(static_cast<float>(kR));

    const float4* sp4 = reinterpret_cast<const float4*>(seat_p + static_cast<Sz>(b) * 4U * kR);
    const float4* tp4 = reinterpret_cast<const float4*>(tile_p + static_cast<Sz>(b) * 37U * kR);
    float* out = logits_out + static_cast<Sz>(b) * 148U;

    __shared__ float4 s_sp[4][kR4];
    s_sp[warp][lane] = __ldg(sp4 + warp * kR4 + lane);
    __syncthreads();

    const float4 sp0 = s_sp[0][lane];
    const float4 sp1 = s_sp[1][lane];
    const float4 sp2 = s_sp[2][lane];
    const float4 sp3 = s_sp[3][lane];

#pragma unroll 1
    for (int base = 0; base < 32; base += 8) {
        const int f_a = base + warp;
        const int f_b = base + 4 + warp;
        const float4 t_a = __ldg(tp4 + f_a * kR4 + lane);
        const float4 t_b = __ldg(tp4 + f_b * kR4 + lane);
        float a0 = b1_dot4(sp0, t_a);
        float a1 = b1_dot4(sp1, t_a);
        float a2 = b1_dot4(sp2, t_a);
        float a3 = b1_dot4(sp3, t_a);
        float b0 = b1_dot4(sp0, t_b);
        float b1 = b1_dot4(sp1, t_b);
        float b2 = b1_dot4(sp2, t_b);
        float b3 = b1_dot4(sp3, t_b);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFU, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFU, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFU, a2, off);
            a3 += __shfl_down_sync(0xFFFFFFFFU, a3, off);
            b0 += __shfl_down_sync(0xFFFFFFFFU, b0, off);
            b1 += __shfl_down_sync(0xFFFFFFFFU, b1, off);
            b2 += __shfl_down_sync(0xFFFFFFFFU, b2, off);
            b3 += __shfl_down_sync(0xFFFFFFFFU, b3, off);
        }
        if (lane == 0) {
            out[0 * 37 + f_a] = a0 * scale + __ldg(b1_bias + 0 * 37 + f_a);
            out[1 * 37 + f_a] = a1 * scale + __ldg(b1_bias + 1 * 37 + f_a);
            out[2 * 37 + f_a] = a2 * scale + __ldg(b1_bias + 2 * 37 + f_a);
            out[3 * 37 + f_a] = a3 * scale + __ldg(b1_bias + 3 * 37 + f_a);
            out[0 * 37 + f_b] = b0 * scale + __ldg(b1_bias + 0 * 37 + f_b);
            out[1 * 37 + f_b] = b1 * scale + __ldg(b1_bias + 1 * 37 + f_b);
            out[2 * 37 + f_b] = b2 * scale + __ldg(b1_bias + 2 * 37 + f_b);
            out[3 * 37 + f_b] = b3 * scale + __ldg(b1_bias + 3 * 37 + f_b);
        }
    }

    for (int f = 32 + warp; f < 37; f += 4) {
        const float4 t = __ldg(tp4 + f * kR4 + lane);
        float a0 = b1_dot4(sp0, t);
        float a1 = b1_dot4(sp1, t);
        float a2 = b1_dot4(sp2, t);
        float a3 = b1_dot4(sp3, t);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFU, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFU, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFU, a2, off);
            a3 += __shfl_down_sync(0xFFFFFFFFU, a3, off);
        }
        if (lane == 0) {
            out[0 * 37 + f] = a0 * scale + __ldg(b1_bias + 0 * 37 + f);
            out[1 * 37 + f] = a1 * scale + __ldg(b1_bias + 1 * 37 + f);
            out[2 * 37 + f] = a2 * scale + __ldg(b1_bias + 2 * 37 + f);
            out[3 * 37 + f] = a3 * scale + __ldg(b1_bias + 3 * 37 + f);
        }
    }
}

// Extracts B1 inputs: 4 zone tokens [B, 4, W] and 3 red5 tiles [3, B, W] (contiguous per red5!).
__global__ void __launch_bounds__(256, 4) v72_b1_gather_tokens_kernel(
    const Bf16* encoded,  // [B, 39, W]
    Bf16* zones_out,  // [B, 4, W]
    Bf16* red5_out,  // [3, B, W]
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        const int tok = 35 + slot;  // 35=opp1, 36=opp2, 37=opp3, 38=glob(WallBag)
        zones_out[(b * 4U + static_cast<Sz>(slot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(tok)) * w + col];
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        red5_out[(rslot * bu + b) * w + col] = encoded[(b * 39U + red_face) * w + col];
    }
}

// Packs [B, 34, 128] + [3, B, 128] -> [B, 37, 128]
__global__ void __launch_bounds__(256, 4) v72_b1_pack_tiles37_kernel(
    const float* t34,  // [B, 34, 128]
    const float* t3,  // [3, B, 128]
    float* out37,  // [B, 37, 128]
    int batch
) {
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 37U * kV72BeliefRank;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / kV72BeliefRank;
    const Sz c = idx - row * kV72BeliefRank;
    const Sz b = row / 37U;
    const Sz f = row - b * 37U;
    if (f < 34U) {
        out37[idx] = t34[(b * 34U + f) * kV72BeliefRank + c];
    } else {
        out37[idx] = t3[((f - 34U) * bu + b) * kV72BeliefRank + c];
    }
}

// GH200-isolated zero-division L2-hot slice extract for W == 256 (+ optional hero seat into
// d_tmp_w0), run per subchunk right after Final Norm while ws.encoded slice is hot in 50 MB L2.
struct ExtractSlicesW256Args {
    const Bf16* encoded = nullptr;
    Bf16* tiles_out = nullptr;
    Bf16* seats_out = nullptr;
    Bf16* glob_out = nullptr;
    Bf16* hero_out_opt = nullptr;
    int b0 = 0;
    int bc = 0;
};

__global__ void __launch_bounds__(256, 4) v72_extract_slices_w256_gh200_kernel(
    ExtractSlicesW256Args a
) {
    const int b_local = static_cast<int>(blockIdx.x);
    if (b_local >= a.bc) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y) * 8 + (tid >> 5);
    if (t >= kV72SeqLen) {
        return;
    }
    const int lane = tid & 31;
    const Sz b = static_cast<Sz>(a.b0 + b_local);
    const uint4 val = __ldg(
        reinterpret_cast<const uint4*>(a.encoded + (b * 39U + static_cast<Sz>(t)) * 256U) + lane
    );
    if (t < 34) {
        reinterpret_cast<uint4*>(a.tiles_out + (b * 34U + static_cast<Sz>(t)) * 256U)[lane] = val;
    } else if (t < 38) {
        reinterpret_cast<uint4*>(a.seats_out + (b * 4U + static_cast<Sz>(t - 34)) * 256U)[lane] =
            val;
        if (t == 34 && a.hero_out_opt != nullptr) {
            reinterpret_cast<uint4*>(a.hero_out_opt + b * 256U)[lane] = val;
        }
    } else {
        reinterpret_cast<uint4*>(a.glob_out + b * 256U)[lane] = val;
    }
}

// GH200-isolated vectorized 128-bit uint4 (8 BF16) B1 token gather (W % 8 == 0, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_b1_gather_tokens_vec8_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int w8 = width >> 3;
    const int tid = static_cast<int>(threadIdx.x);
    const Sz bu = static_cast<Sz>(batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz wu = static_cast<Sz>(width);
    for (int i = tid; i < 7 * w8; i += 256) {
        const int slot = i / w8;
        const int c8 = i - slot * w8;
        if (slot < 4) {
            const Sz tok = 35U + static_cast<Sz>(slot);
            reinterpret_cast<uint4*>(zones_out + (bs * 4U + static_cast<Sz>(slot)) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + tok) * wu) + c8);
        } else {
            const Sz rslot = static_cast<Sz>(slot - 4);
            const Sz red_face = 4U + 9U * rslot;
            reinterpret_cast<uint4*>(red5_out + (rslot * bu + bs) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + red_face) * wu) + c8);
        }
    }
}

// GH200-isolated zero-division 128-bit float4 B1 tile pack [B,34,128]+[3,B,128]->[B,37,128].
__global__ void __launch_bounds__(256, 4) v72_b1_pack_tiles37_vec4_kernel(
    const float* __restrict__ t34,
    const float* __restrict__ t3,
    float* __restrict__ out37,
    int batch
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int f = static_cast<int>(blockIdx.y) * 8 + (tid >> 5);
    if (f >= 37) {
        return;
    }
    const int lane = tid & 31;
    const Sz bu = static_cast<Sz>(batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz fu = static_cast<Sz>(f);
    const float4* src = (f < 34)
        ? reinterpret_cast<const float4*>(t34 + (bs * 34U + fu) * kV72BeliefRank)
        : reinterpret_cast<const float4*>(t3 + ((fu - 34U) * bu + bs) * kV72BeliefRank);
    reinterpret_cast<float4*>(out37 + (bs * 37U + fu) * kV72BeliefRank)[lane] = __ldg(src + lane);
}

// Transpose [B, 34, 3] -> [B, 3, 34] + bias [3]
__global__ void __launch_bounds__(256, 4) v72_b2_transpose_bias_kernel(
    const float* in_b34_3,
    const float* bias3,
    float* out_b3_34,
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz b = idx / 102U;
    const Sz rem = idx - b * 102U;
    const Sz opp = rem / 34U;
    const Sz f = rem - opp * 34U;
    out_b3_34[idx] = in_b34_3[(b * 34U + f) * 3U + opp] + bias3[opp];
}

[[nodiscard]] bool al16_fwd(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

__device__ __forceinline__ float dot_f2x4_u4_fwd(
    float2 x0,
    float2 x1,
    float2 x2,
    float2 x3,
    uint4 wu
) noexcept {
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    return fmaf(
        x0.x,
        w0.x,
        fmaf(
            x0.y,
            w0.y,
            fmaf(
                x1.x,
                w1.x,
                fmaf(x1.y, w1.y, fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, x3.y * w3.y))))
            )
        )
    );
}

struct SmallOutProjFwdArgs {
    const Bf16* x = nullptr;
    const Bf16* w = nullptr;
    const float* bias = nullptr;
    float* y_out = nullptr;
    float* softcap_out_opt = nullptr;
    float softcap = 0.0F;
    int rows = 0;
    int width = 0;
};

// Vectorized 128-bit BF16 small-N output projection (N in {1, 4, 12}) + fused bias (+ optional
// softcap for N=1): replaces Turing cutlass_75_align1 cuBLASLt fallbacks with 100% coalesced
// uint4 loads and SMEM-resident weights (0 safetensors shape changes, STACK: 0).
template <int kN>
__global__ void __launch_bounds__(128, 4) v72_small_out_proj_fwd_kernel(SmallOutProjFwdArgs a) {
    extern __shared__ uint4 s_w_u4[];
    __shared__ float s_bias[kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int w_u4 = a.width >> 3;
    const int total_w_u4 = kN * w_u4;
    const auto* w_g = reinterpret_cast<const uint4*>(a.w);
    for (int i = tid; i < total_w_u4; i += 128) {
        s_w_u4[i] = __ldg(w_g + i);
    }
    if (tid < kN) {
        s_bias[tid] = (a.bias != nullptr) ? __ldg(a.bias + tid) : 0.0F;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const Sz wu = static_cast<Sz>(a.width);

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < a.rows; r += row_stride) {
        float acc[kN]{};
        const auto* x_row = reinterpret_cast<const uint4*>(a.x + static_cast<Sz>(r) * wu);
        for (int c = lane; c < w_u4; c += 32) {
            const uint4 xv = __ldg(x_row + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
            }
        }
#pragma unroll
        for (int n = 0; n < kN; ++n) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
            }
        }
        if (lane == 0) {
            if constexpr (kN == 1) {
                const float raw = acc[0] + s_bias[0];
                a.y_out[r] = raw;
                if (a.softcap_out_opt != nullptr) {
                    a.softcap_out_opt[r] =
                        (a.softcap > 0.0F) ? (a.softcap * tanhf(raw / a.softcap)) : raw;
                }
            } else {
                float* dst = a.y_out + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
                for (int n = 0; n < kN; ++n) {
                    dst[n] = acc[n] + s_bias[n];
                }
            }
        }
    }
}

template <int kN>
[[nodiscard]] bool try_launch_small_out_proj_fwd(
    const SmallOutProjFwdArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.rows <= 0) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.x == nullptr || a.w == nullptr ||
        a.y_out == nullptr || !al16_fwd(a.x) || !al16_fwd(a.w)) {
        return false;
    }
    const unsigned int raw_blk = static_cast<unsigned int>((a.rows + 3) / 4);
    const unsigned int blocks = (raw_blk < 1024U) ? raw_blk : 1024U;
    const Sz smem_bytes = static_cast<Sz>(kN) * static_cast<Sz>(a.width) * sizeof(Bf16);
    v72_small_out_proj_fwd_kernel<kN><<<blocks, 128U, smem_bytes, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_small_out_proj_fwd");
    return true;
}

struct B2FusedFwdArgs {
    const Bf16* tiles = nullptr;
    const Bf16* w_wait = nullptr;
    const float* b_wait = nullptr;
    const Bf16* w_danger = nullptr;
    const float* b_danger = nullptr;
    float* wait_out = nullptr;
    float* danger_out = nullptr;
    const Bf16* w_read_tile = nullptr;
    const float* b_read_tile = nullptr;
    float* read_tile_out = nullptr;
    int batch = 0;
    int width = 0;
};

// Single-pass fused B2a wait + B2b danger (+ optional ReadingTarget tile) forward + bias +
// transpose: shares 1 ws.tiles HBM pass across all 6..9 outputs and kills align1 GEMMs (STACK: 0).
__global__ void __launch_bounds__(128, 4) v72_b2_fused_fwd_kernel(B2FusedFwdArgs a) {
    extern __shared__ uint4 s_w_u4[];
    __shared__ float s_bias[9];

    const int tid = static_cast<int>(threadIdx.x);
    const int w_u4 = a.width >> 3;
    const int half_u4 = 3 * w_u4;
    const bool has_rt =
        (a.w_read_tile != nullptr && a.b_read_tile != nullptr && a.read_tile_out != nullptr);
    const auto* ww_g = reinterpret_cast<const uint4*>(a.w_wait);
    const auto* wd_g = reinterpret_cast<const uint4*>(a.w_danger);
    for (int i = tid; i < half_u4; i += 128) {
        s_w_u4[i] = __ldg(ww_g + i);
        s_w_u4[half_u4 + i] = __ldg(wd_g + i);
    }
    if (has_rt) {
        const auto* wr_g = reinterpret_cast<const uint4*>(a.w_read_tile);
        for (int i = tid; i < half_u4; i += 128) {
            s_w_u4[2 * half_u4 + i] = __ldg(wr_g + i);
        }
    }
    if (tid < 3) {
        s_bias[tid] = __ldg(a.b_wait + tid);
        s_bias[3 + tid] = __ldg(a.b_danger + tid);
        if (has_rt) {
            s_bias[6 + tid] = __ldg(a.b_read_tile + tid);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = a.batch * 34;
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const Sz wu = static_cast<Sz>(a.width);

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < total_rows; r += row_stride) {
        float acc[9]{};
        const auto* x_row = reinterpret_cast<const uint4*>(a.tiles + static_cast<Sz>(r) * wu);
        for (int c = lane; c < w_u4; c += 32) {
            const uint4 xv = __ldg(x_row + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
#pragma unroll
            for (int n = 0; n < 6; ++n) {
                acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
            }
            if (has_rt) {
#pragma unroll
                for (int n = 6; n < 9; ++n) {
                    acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 6; ++n) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
            }
        }
        if (has_rt) {
#pragma unroll
            for (int n = 6; n < 9; ++n) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
                }
            }
        }
        if (lane == 0) {
            const Sz b = static_cast<Sz>(r / 34);
            const Sz f = static_cast<Sz>(r) - b * 34U;
#pragma unroll
            for (int opp = 0; opp < 3; ++opp) {
                const Sz dst_idx = (b * 3U + static_cast<Sz>(opp)) * 34U + f;
                a.wait_out[dst_idx] = acc[opp] + s_bias[opp];
                a.danger_out[dst_idx] = acc[3 + opp] + s_bias[3 + opp];
            }
            if (has_rt) {
                float* rt_dst = a.read_tile_out + static_cast<Sz>(r) * 3U;
                rt_dst[0] = acc[6] + s_bias[6];
                rt_dst[1] = acc[7] + s_bias[7];
                rt_dst[2] = acc[8] + s_bias[8];
            }
        }
    }
}

[[nodiscard]] bool try_launch_b2_fused_fwd(const B2FusedFwdArgs& a, cudaStream_t stream) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0) {
        return true;
    }
    const bool has_rt =
        (a.w_read_tile != nullptr && a.b_read_tile != nullptr && a.read_tile_out != nullptr);
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.tiles == nullptr ||
        a.w_wait == nullptr || a.b_wait == nullptr || a.w_danger == nullptr ||
        a.b_danger == nullptr || a.wait_out == nullptr || a.danger_out == nullptr ||
        !al16_fwd(a.tiles) || !al16_fwd(a.w_wait) || !al16_fwd(a.w_danger) ||
        (has_rt && !al16_fwd(a.w_read_tile))) {
        return false;
    }
    const int total_rows = a.batch * 34;
    const unsigned int raw_blk = static_cast<unsigned int>((total_rows + 3) / 4);
    const unsigned int blocks = (raw_blk < 1024U) ? raw_blk : 1024U;
    const Sz smem_bytes = (has_rt ? 9U : 6U) * static_cast<Sz>(a.width) * sizeof(Bf16);
    v72_b2_fused_fwd_kernel<<<blocks, 128U, smem_bytes, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_b2_fused_fwd");
    return true;
}

EventGruWeights make_eg_weights(const V72ModelParams& p) noexcept {
    EventGruWeights eg{};
    eg.emb_table = p.f32.eg_emb_table;
    eg.dw1_w = p.f32.eg_dw1_w;
    eg.dw1_b = p.f32.eg_dw1_b;
    eg.dw2_w = p.f32.eg_dw2_w;
    eg.dw2_b = p.f32.eg_dw2_b;
    eg.gru_wx = p.f32.eg_gru_wx;
    eg.gru_wh = p.f32.eg_gru_wh;
    eg.gru_bx = p.f32.eg_gru_bx;
    eg.gru_bh = p.f32.eg_gru_bh;
    return eg;
}

// Gap #4: Coarse 2048-aligned candidate bucketing on GH200 (keeps small search/eval batches compact
// while collapsing dynamic TC~10k..25k training shapes into a handful of aligned buckets).
[[nodiscard]] int gh200_bucket_tc(int tc, int max_cands) noexcept {
    const int step = (tc > 2048) ? 2048 : ((tc > 512) ? 256 : 64);
    const int pad = ((tc + step - 1) / step) * step;
    if (pad <= max_cands) {
        return pad;
    }
    const int pad64 = ((tc + 63) / 64) * 64;
    return (pad64 <= max_cands) ? pad64 : max_cands;
}

[[nodiscard]] bool gh200_backbone_graph_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_BACKBONE_GRAPH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] std::uint32_t float_bits_u32(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

struct ScopedFwdGraphCapture {
    cudaStream_t s = nullptr;
    bool active = false;

    explicit ScopedFwdGraphCapture(cudaStream_t stream) noexcept : s(stream) {}

    ~ScopedFwdGraphCapture() {
        if (active && s != nullptr) {
            cudaGraph_t dummy = nullptr;
            (void)cudaStreamEndCapture(s, &dummy);
            if (dummy != nullptr) {
                (void)cudaGraphDestroy(dummy);
            }
            (void)cudaGetLastError();
        }
    }

    ScopedFwdGraphCapture(const ScopedFwdGraphCapture&) = delete;
    ScopedFwdGraphCapture& operator=(const ScopedFwdGraphCapture&) = delete;
};

}  // namespace

void v72_model_forward(
    const V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    V72ForwardOutput& out,
    bool train_mode,
    cudaStream_t stream
) {
    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool use_gh200 = gh200::v72_use_gh200_opt();
    const bool save_bwd = train_mode && !ws.inference_only;
    const auto& cfg = params.cfg;
    const int B = in.batch;
    const int TC = in.total_cands;
    if (B <= 0 || B > ws.max_batch || TC < 0 || TC > ws.max_cands || in.tokens_bf16 == nullptr) {
        throw std::invalid_argument("v72_model_forward: invalid batch/cands/tokens");
    }
    detail::ck_blas(cublasSetStream(ws.cublas, stream), "v72_model_forward setStream");
    if (stream != ws.active_stream && ws.cublas_ws != nullptr && ws.cublas_ws_bytes > 0U) {
        (void)cublasSetWorkspace(ws.cublas, ws.cublas_ws, ws.cublas_ws_bytes);
    }
    ws.active_stream = stream;
    ws.last_fwd_used_gh200_df1b = false;
    ws.last_fwd_used_gh200_eg_bf16 = false;
    ws.last_fwd_used_gh200_zero_ar = false;
    if (use_gh200) {
        ws.gh200_exec.ensure_bound(
            ws.arena,
            ws.arena_bytes,
            ws.cublas_ws,
            reinterpret_cast<std::uintptr_t>(ws.cublas_lt)
        );
    }

    const int S = kV72SeqLen;
    const int R = B * S;
    const int W = cfg.width;
    const Sz wu = static_cast<Sz>(W);
    const int H = cfg.heads;
    const Sz hu = static_cast<Sz>(H);
    const int F = cfg.swiglu_ff;
    const Sz fu = static_cast<Sz>(F);

    // 1. Optional Event-GRU at full batch B (keeps recurrence SMs saturated; output [B*39, W] is
    //    contiguous by batch so downstream backbone chunks read direct slices with zero copy).
    const Bf16* eg_proj_base = nullptr;
    if (cfg.enable_event_gru && in.events_u32 != nullptr && in.event_lens != nullptr &&
        in.event_seq_len > 0) {
        const int max_ev = cfg.effective_max_events();
        if (in.event_seq_len > max_ev) {
            throw std::invalid_argument(
                "v72_model_forward: event_seq_len exceeds cfg.effective_max_events()"
            );
        }
        EventGruConfig
            ecfg{B, in.event_seq_len, cfg.event_dim, cfg.event_conv_k, false, in.event_stride};
        const EventGruWorkspace eg_ws =
            bind_event_gru_workspace(ws.eg_ws_buf, ecfg, !ws.inference_only);
        EventGruFwdViews efv{};
        efv.events_u32 = in.events_u32;
        efv.event_lens = in.event_lens;
        efv.out_tokens_2d = ws.eg_tokens_2d_f32;
        efv.cache_x0 = save_bwd ? ws.eg_cache_x0 : nullptr;
        efv.cache_c1 = save_bwd ? ws.eg_cache_c1 : nullptr;
        efv.cache_c2 = save_bwd ? ws.eg_cache_c2 : nullptr;
        efv.cache_h = save_bwd ? ws.eg_cache_h : nullptr;
        efv.cache_gates = save_bwd ? ws.eg_cache_gates : nullptr;
        if (use_sm120) {
            sm120::launch_v72_event_gru_fwd_sm120(
                ws.cublas,
                ecfg,
                make_eg_weights(params),
                efv,
                eg_ws,
                stream
            );
        } else if (use_gh200) {
            gh200::launch_v72_event_gru_fwd_gh200(
                ws.cublas,
                ecfg,
                make_eg_weights(params),
                efv,
                eg_ws,
                stream
            );
            ws.last_fwd_used_gh200_eg_bf16 = true;
        } else {
            launch_v72_event_gru_fwd(ws.cublas, ecfg, make_eg_weights(params), efv, eg_ws, stream);
        }
        if (!(use_gh200 &&
              gh200::try_launch_v72_f32_to_bf16_gh200(
                  ws.eg_tokens_2d_f32,
                  ws.eg_tokens_2d_bf16,
                  static_cast<Sz>(R) * static_cast<Sz>(2 * cfg.event_dim),
                  stream
              ))) {
            launch_v72_f32_to_bf16(
                ws.eg_tokens_2d_f32,
                ws.eg_tokens_2d_bf16,
                static_cast<Sz>(R) * static_cast<Sz>(2 * cfg.event_dim),
                stream
            );
        }
        detail::gemm_fwd_bf16(
            ws,
            R,
            W,
            2 * cfg.event_dim,
            ws.eg_tokens_2d_bf16,
            params.bf16.eg_w_out_proj,
            ws.eg_proj_bf16
        );
        eg_proj_base = ws.eg_proj_bf16;
    }

    // 2-4. Stem + Transformer Backbone + Final Norm.
    // On sm_120, process contiguous L2-resident batch chunks so ffn_gu/ffn_act/qgkv stay inside
    // RTX 5070's 48 MB L2 cache; on GH200, cap at 1024 (train) / 256 (infer) to stay within 50 MB
    // L2 while saturating all 132 Hopper SMs; on other GPUs, chunk_b == B.
    const int chunk_b = use_sm120
        ? sm120::v72_sm120_backbone_chunk_batch(B, F)
        : (use_gh200 ? (save_bwd ? gh200::v72_gh200_backbone_chunk_batch(B, F)
                                 : gh200::v72_gh200_infer_chunk_batch(B, F))
                     : B);
    const int eff_d = cfg.effective_depth();
    const int sub_fin = 2 * eff_d;
    int cur_dev = 0;
    if (use_gh200 && cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cur_dev = 0;
    }
    const bool allow_gh200_graph = use_gh200 && gh200_backbone_graph_enabled() &&
        stream != nullptr && params.weight_bf16 != nullptr && ws.arena != nullptr;
    const int min_wo_reps = cfg.enable_attn_res ? std::max(1, eff_d / 2) : std::max(1, eff_d);
    const int min_graph_warmup = (12 + min_wo_reps - 1) / min_wo_reps;
    const bool has_ext =
        (cfg.is_v73_wire() && in.tok_ext_bf16 != nullptr && params.bf16.w_stem_ext != nullptr);
    const bool run_scorer =
        (TC > 0 && in.desc_i8 != nullptr && in.offsets != nullptr && in.legal_count != nullptr);
    const bool run_belief = (!cfg.is_priv_qcritic && !in.skip_belief_heads);
    const bool has_hero =
        (cfg.is_v73_wire() && params.bf16.w_hero_seat != nullptr && ws.hero_seat_proj != nullptr);
    // GH200 W==256 multi-subchunk single-graph path: captures all B/chunk_b subchunks inside 1
    // single CUDA Graph (1 cudaGraphLaunch per batch) while each B_chunk=256 subchunk stays 100%
    // L2-resident (<50 MB L2). sm_120, W=384, and W=512 stay strictly on the original loop.
    const bool gh200_multi_subchunk = (use_gh200 && W == 256);
    const bool extract_in_graph = gh200_multi_subchunk && (run_scorer || run_belief);
    const bool extract_hero_in_graph = extract_in_graph && run_scorer && has_hero;

    auto run_one_subchunk = [&](int b0,
                                int bc,
                                const Bf16* stem_sp_c,
                                const Bf16* ext_proj_c,
                                bool& chunk_used_df1b,
                                bool& chunk_used_zero_ar) {
        const int rc = bc * S;
        const Sz rw_elems = static_cast<Sz>(rc) * wu;
        const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
        // When !save_bwd (rollout/eval inference), reuse slot 0 / offset 0 across all layers &
        // chunks to keep the transient activation footprint 6x smaller and L2-hot on all GPUs!
        const Sz ar0 = save_bwd ? r0 : 0U;
        const Bf16* eg_proj_c = (eg_proj_base != nullptr) ? (eg_proj_base + r0 * wu) : nullptr;
        Bf16* stem_pre_c = ws.stem_pre + ar0 * wu;
        float* stem_rstd_c = save_bwd ? (ws.stem_rstd + r0) : nullptr;

        if (!(use_gh200 &&
              gh200::try_launch_v72_stem_fuse_rmsnorm_fwd_gh200(
                  {bc, S, W, cfg.rms_eps},
                  {stem_sp_c,
                   eg_proj_c,
                   params.bf16.pos_emb,
                   params.bf16.gamma_stem,
                   save_bwd ? stem_pre_c : nullptr,
                   ws.res_hist[0] + ar0 * wu,
                   stem_rstd_c,
                   ext_proj_c},
                  stream
              ))) {
            launch_v72_stem_fuse_add(
                {bc, S, W},
                {stem_sp_c, eg_proj_c, params.bf16.pos_emb, stem_pre_c},
                stream
            );
            if (ext_proj_c != nullptr) {
                launch_v72_bf16_add(stem_pre_c, ext_proj_c, stem_pre_c, rw_elems, stream);
            }
            launch_v72_rmsnorm_fwd(
                {rc, W, cfg.rms_eps},
                {stem_pre_c, params.bf16.gamma_stem, ws.res_hist[0] + ar0 * wu, stem_rstd_c},
                stream
            );
        }

        // Transformer Backbone (eff_d layers; supports weight-tied recurrent core + AttnRes)
        for (int l = 0; l < eff_d; ++l) {
            const int ls = save_bwd ? l : 0;
            const int pl = cfg.phys_layer_for_exec(l);
            const auto& lp = params.bf16.layers[pl];
            const int sub_a = 2 * l;
            const int sub_f = 2 * l + 1;

            Bf16* ln_attn_c = ws.ln_attn_out[ls] + ar0 * wu;
            float* ln_attn_rstd_c = save_bwd ? (ws.ln_attn_rstd[ls] + r0) : nullptr;
            Bf16* qgkv_c = ws.qgkv[ls] + ar0 * 4U * wu;
            Bf16* q_norm_c = ws.q_norm[ls] + ar0 * wu;
            Bf16* k_norm_c = ws.k_norm[ls] + ar0 * wu;
            Bf16* attn_raw_c = save_bwd ? (ws.attn_raw[ls] + r0 * wu) : nullptr;
            Bf16* attn_gated_c = ws.attn_gated[ls] + ar0 * wu;
            float* attn_lse_c = save_bwd ? (ws.attn_lse[ls] + r0 * hu) : nullptr;
            Bf16* ln_ffn_c = ws.ln_ffn_out[ls] + ar0 * wu;
            float* ln_ffn_rstd_c = save_bwd ? (ws.ln_ffn_rstd[ls] + r0) : nullptr;
            Bf16* ffn_gu_c = ws.ffn_gu[ls] + ar0 * 2U * fu;
            Bf16* ffn_act_c = ws.ffn_act[ls] + ar0 * fu;

            // Attention Sub-layer
            const int lp_pass = cfg.loop_pass_for_exec(l);
            const Bf16* loop_emb_ptr =
                (lp_pass >= 1 && ((l - cfg.rec_core_start) % cfg.rec_core_len) == 0)
                ? params.bf16.loop_emb[lp_pass]
                : nullptr;
            bool fused_attn_ar = false;
            if (use_sm120 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                sm120::BlockAttnResRmsNormFwdSm120Views fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                }
                fv.query_bf16 = params.bf16.attnres_q[sub_a];
                fv.loop_emb_opt = loop_emb_ptr;
                fv.rms_gamma_bf16 = lp.gamma_pre_attn;
                fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_a] + r0 * wu) : nullptr;
                fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
                fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
                fv.ln_out_bf16 = ln_attn_c;
                fv.ln_rstd_out = ln_attn_rstd_c;
                fused_attn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
                    {rc, W, ns, cfg.rms_eps},
                    fv,
                    stream
                );
            } else if (use_gh200 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                gh200::BlockAttnResRmsNormFwdGh200Views fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                }
                const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
                fv.query_bf16 = params.bf16.attnres_q[sub_a];
                fv.loop_emb_opt = loop_emb_ptr;
                fv.rms_gamma_bf16 = lp.gamma_pre_attn;
                fv.ar_out_opt =
                    (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_a] + r0 * wu) : nullptr;
                fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
                fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
                fv.ln_out_bf16 = ln_attn_c;
                fv.ln_rstd_out = ln_attn_rstd_c;
                fused_attn_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
                    {rc, W, ns, cfg.rms_eps},
                    fv,
                    stream
                );
                if (fused_attn_ar && gh200_zero_ar) {
                    chunk_used_zero_ar = true;
                }
            }
            if (!fused_attn_ar) {
                const Bf16* attn_in = ws.res_hist[sub_a] + ar0 * wu;
                if (cfg.enable_attn_res) {
                    int slots[kV72MaxAttnResSources]{};
                    const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                    const Sz nsu = static_cast<Sz>(ns);
                    BlockAttnResV72FwdViews fv{};
                    for (int k = 0; k < ns; ++k) {
                        fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                    }
                    fv.query_bf16 = params.bf16.attnres_q[sub_a];
                    fv.out_bf16 = (save_bwd ? ws.ar_out[sub_a] : ws.ar_out[0]) + ar0 * wu;
                    fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
                    fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
                    launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
                    attn_in = fv.out_bf16;
                }
                if (loop_emb_ptr != nullptr) {
                    // Always write x_sub + loop_emb into ar_out (never mutating res_hist[sub_a]
                    // in-place when !enable_attn_res) so loop_emb feeds only RMSNorm -> Attention
                    // and backward d_tmp_w1 matches exact FD gradient!
                    Bf16* loop_dst = (save_bwd ? ws.ar_out[sub_a] : ws.ar_out[0]) + ar0 * wu;
                    const unsigned int blk_le = static_cast<unsigned int>((rw_elems + 255U) / 256U);
                    v72_add_loop_emb_bf16_kernel<<<blk_le, 256U, 0U, stream>>>(
                        attn_in,
                        loop_emb_ptr,
                        loop_dst,
                        rc,
                        W
                    );
                    attn_in = loop_dst;
                }
                launch_v72_rmsnorm_fwd(
                    {rc, W, cfg.rms_eps},
                    {attn_in, lp.gamma_pre_attn, ln_attn_c, ln_attn_rstd_c},
                    stream
                );
            }
            detail::gemm_fwd_bf16(ws, rc, 4 * W, W, ln_attn_c, lp.w_qgkv, qgkv_c);
            const bool fused_qk_gh200 =
                use_gh200 &&
                gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
                    {bc, S, H, cfg.head_dim, cfg.rms_eps, cfg.graph_edge_types()},
                    {qgkv_c,
                     lp.gamma_q,
                     lp.gamma_k,
                     (cfg.enable_graph_bias && lp.b_graph != nullptr) ? lp.b_graph : nullptr,
                     nullptr,  // DF1b zero-HBM attn_raw recompute in GH200 bwd!
                     attn_gated_c,
                     attn_lse_c,
                     save_bwd ? (ws.rstd_q[ls] + r0 * hu) : nullptr,
                     save_bwd ? (ws.rstd_k[ls] + r0 * hu) : nullptr},
                    stream
                );
            if (fused_qk_gh200) {
                chunk_used_df1b = true;
            }
            if (!fused_qk_gh200) {
                launch_v72_qk_rmsnorm_fwd(
                    {rc, H, cfg.head_dim, cfg.rms_eps},
                    {qgkv_c,
                     lp.gamma_q,
                     lp.gamma_k,
                     q_norm_c,
                     k_norm_c,
                     save_bwd ? (ws.rstd_q[ls] + r0 * hu) : nullptr,
                     save_bwd ? (ws.rstd_k[ls] + r0 * hu) : nullptr},
                    stream
                );

                if (use_sm120 && !cfg.directed_graph_bias) {
                    sm120::launch_v72_attn_g1_direct_graph_fwd_sm120(
                        {bc, S, H, cfg.head_dim},
                        {q_norm_c,
                         k_norm_c,
                         qgkv_c,
                         (cfg.enable_graph_bias && lp.b_graph != nullptr) ? lp.b_graph : nullptr,
                         attn_raw_c,
                         attn_gated_c,
                         attn_lse_c},
                        stream
                    );
                } else {
                    const Bf16* bias_ptr = nullptr;
                    if (cfg.enable_graph_bias && lp.b_graph != nullptr) {
                        hydra3::kernels::v8::SmolgenBiasConfig
                            bcfg{bc, H, S, 0, cfg.graph_edge_types()};
                        hydra3::kernels::v8::SmolgenBiasFwdViews bfv{
                            nullptr,
                            nullptr,
                            lp.b_graph,
                            ws.b_shared[ls]
                        };
                        hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(bcfg, bfv, stream);
                        bias_ptr = ws.b_shared[ls];
                    }

                    launch_v72_attn_g1_graph_fwd(
                        {bc, S, H, cfg.head_dim},
                        {q_norm_c,
                         k_norm_c,
                         qgkv_c,
                         bias_ptr,
                         save_bwd ? attn_raw_c : ws.attn_raw[0],
                         attn_gated_c,
                         save_bwd ? attn_lse_c : ws.attn_lse[0]},
                        stream
                    );
                }
            }

            // Output projection W_o -> res_hist[sub_a + 1] (fresh block start vs accumulate)
            if (cfg.enable_attn_res && detail::is_attnres_block_start(sub_a)) {
                detail::gemm_fwd_bf16(
                    ws,
                    rc,
                    W,
                    W,
                    attn_gated_c,
                    lp.w_o,
                    ws.res_hist[sub_a + 1] + ar0 * wu
                );
            } else if (use_sm120) {
                detail::gemm_fwd_bf16_add_res_sm120(
                    ws,
                    rc,
                    W,
                    W,
                    attn_gated_c,
                    lp.w_o,
                    ws.res_hist[sub_a] + ar0 * wu,
                    ws.res_hist[sub_a + 1] + ar0 * wu
                );
            } else if (use_gh200) {
                detail::gemm_fwd_bf16_add_res_gh200(
                    ws,
                    rc,
                    W,
                    W,
                    attn_gated_c,
                    lp.w_o,
                    ws.res_hist[sub_a] + ar0 * wu,
                    ws.res_hist[sub_a + 1] + ar0 * wu
                );
            } else {
                detail::gemm_fwd_bf16(ws, rc, W, W, attn_gated_c, lp.w_o, ws.d_tmp_w0);
                launch_v72_bf16_add(
                    ws.res_hist[sub_a] + ar0 * wu,
                    ws.d_tmp_w0,
                    ws.res_hist[sub_a + 1] + ar0 * wu,
                    rw_elems,
                    stream
                );
            }

            // FFN Sub-layer (SwiGLU)
            bool fused_ffn_ar = false;
            if (use_sm120 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                sm120::BlockAttnResRmsNormFwdSm120Views fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                }
                fv.query_bf16 = params.bf16.attnres_q[sub_f];
                fv.rms_gamma_bf16 = lp.gamma_pre_ffn;
                fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_f] + r0 * wu) : nullptr;
                fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
                fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
                fv.ln_out_bf16 = ln_ffn_c;
                fv.ln_rstd_out = ln_ffn_rstd_c;
                fused_ffn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
                    {rc, W, ns, cfg.rms_eps},
                    fv,
                    stream
                );
            } else if (use_gh200 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                gh200::BlockAttnResRmsNormFwdGh200Views fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                }
                const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
                fv.query_bf16 = params.bf16.attnres_q[sub_f];
                fv.rms_gamma_bf16 = lp.gamma_pre_ffn;
                fv.ar_out_opt =
                    (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_f] + r0 * wu) : nullptr;
                fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
                fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
                fv.ln_out_bf16 = ln_ffn_c;
                fv.ln_rstd_out = ln_ffn_rstd_c;
                fused_ffn_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
                    {rc, W, ns, cfg.rms_eps},
                    fv,
                    stream
                );
                if (fused_ffn_ar && gh200_zero_ar) {
                    chunk_used_zero_ar = true;
                }
            }
            if (!fused_ffn_ar) {
                const Bf16* ffn_in = ws.res_hist[sub_f] + ar0 * wu;
                if (cfg.enable_attn_res) {
                    int slots[kV72MaxAttnResSources]{};
                    const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                    const Sz nsu = static_cast<Sz>(ns);
                    BlockAttnResV72FwdViews fv{};
                    for (int k = 0; k < ns; ++k) {
                        fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                    }
                    fv.query_bf16 = params.bf16.attnres_q[sub_f];
                    fv.out_bf16 = (save_bwd ? ws.ar_out[sub_f] : ws.ar_out[0]) + ar0 * wu;
                    fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
                    fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
                    launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
                    ffn_in = fv.out_bf16;
                }

                launch_v72_rmsnorm_fwd(
                    {rc, W, cfg.rms_eps},
                    {ffn_in, lp.gamma_pre_ffn, ln_ffn_c, ln_ffn_rstd_c},
                    stream
                );
            }
            if (!(use_gh200 &&
                  gh200::try_launch_v72_gateup_swiglu_fwd_evt_gh200(
                      {rc, F, W},
                      {ln_ffn_c,
                       lp.w_gate_up,
                       save_bwd ? ffn_gu_c : nullptr,
                       ffn_act_c,
                       save_bwd ? nullptr : ffn_gu_c},
                      stream
                  ))) {
                detail::gemm_fwd_bf16(ws, rc, 2 * F, W, ln_ffn_c, lp.w_gate_up, ffn_gu_c);
                launch_v72_swiglu_fwd({rc, F}, {ffn_gu_c, ffn_act_c, nullptr, nullptr}, stream);
            }
            if (use_sm120) {
                detail::gemm_fwd_bf16_add_res_sm120(
                    ws,
                    rc,
                    W,
                    F,
                    ffn_act_c,
                    lp.w_down,
                    ws.res_hist[sub_f] + ar0 * wu,
                    ws.res_hist[sub_f + 1] + ar0 * wu
                );
            } else if (use_gh200) {
                detail::gemm_fwd_bf16_add_res_gh200(
                    ws,
                    rc,
                    W,
                    F,
                    ffn_act_c,
                    lp.w_down,
                    ws.res_hist[sub_f] + ar0 * wu,
                    ws.res_hist[sub_f + 1] + ar0 * wu
                );
            } else {
                detail::gemm_fwd_bf16(ws, rc, W, F, ffn_act_c, lp.w_down, ws.d_tmp_w0);
                launch_v72_bf16_add(
                    ws.res_hist[sub_f] + ar0 * wu,
                    ws.d_tmp_w0,
                    ws.res_hist[sub_f + 1] + ar0 * wu,
                    rw_elems,
                    stream
                );
            }
        }

        // Final Block AttnRes Pull + Final RMSNorm -> encoded[b0..b0+bc, 39, W]
        Bf16* enc_c = ws.encoded + r0 * wu;
        float* final_rstd_c = save_bwd ? (ws.final_rstd + r0) : nullptr;
        bool fused_fin_ar = false;
        if (use_sm120 && cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            sm120::BlockAttnResRmsNormFwdSm120Views fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_fin];
            fv.rms_gamma_bf16 = params.bf16.gamma_final;
            fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_fin] + r0 * wu) : nullptr;
            fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
            fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
            fv.ln_out_bf16 = enc_c;
            fv.ln_rstd_out = final_rstd_c;
            fused_fin_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
                {rc, W, ns, cfg.rms_eps},
                fv,
                stream
            );
        } else if (use_gh200 && cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            gh200::BlockAttnResRmsNormFwdGh200Views fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
            }
            const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
            fv.query_bf16 = params.bf16.attnres_q[sub_fin];
            fv.rms_gamma_bf16 = params.bf16.gamma_final;
            fv.ar_out_opt = (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_fin] + r0 * wu) : nullptr;
            fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
            fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
            fv.ln_out_bf16 = enc_c;
            fv.ln_rstd_out = final_rstd_c;
            fused_fin_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
                {rc, W, ns, cfg.rms_eps},
                fv,
                stream
            );
            if (fused_fin_ar && gh200_zero_ar) {
                chunk_used_zero_ar = true;
            }
        }
        if (!fused_fin_ar) {
            const Bf16* fin_in = ws.res_hist[sub_fin] + ar0 * wu;
            if (cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                BlockAttnResV72FwdViews fv{};
                for (int k = 0; k < ns; ++k) {
                    fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
                }
                fv.query_bf16 = params.bf16.attnres_q[sub_fin];
                fv.out_bf16 = (save_bwd ? ws.ar_out[sub_fin] : ws.ar_out[0]) + ar0 * wu;
                fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
                fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
                launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
                fin_in = fv.out_bf16;
            }
            launch_v72_rmsnorm_fwd(
                {rc, W, cfg.rms_eps},
                {fin_in, params.bf16.gamma_final, enc_c, final_rstd_c},
                stream
            );
        }
    };

    auto run_or_capture_gh200_fwd_graph = [&](const V72Gh200ChunkGraphKey& gkey,
                                              int warmup_target,
                                              auto&& body_fn) {
        bool executed = false;
        bool used_df1b = false;
        bool used_zero_ar = false;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (allow_gh200_graph && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            V72Gh200ChunkGraphEntry* entry = nullptr;
            for (auto& g : ws.gh200_exec.graphs) {
                if (g.key == gkey) {
                    entry = &g;
                    break;
                }
            }
            if (entry == nullptr && ws.gh200_exec.graphs.size() < V72Gh200ExecState::kMaxGraphs) {
                V72Gh200ChunkGraphEntry new_ent{};
                new_ent.key = gkey;
                ws.gh200_exec.graphs.push_back(new_ent);
                entry = &ws.gh200_exec.graphs.back();
            }
            if (entry != nullptr) {
                if (entry->exec != nullptr) {
                    detail::ck_cuda(
                        cudaGraphLaunch(entry->exec, stream),
                        "v72 gh200 fwd chunk graph launch"
                    );
                    used_df1b = entry->used_df1b;
                    used_zero_ar = entry->used_zero_ar;
                    executed = true;
                } else if (!entry->capture_failed) {
                    if (entry->warmup_hits < warmup_target) {
                        ++entry->warmup_hits;
                    } else {
                        ScopedFwdGraphCapture cap_guard(stream);
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) ==
                            cudaSuccess) {
                            cap_guard.active = true;
                            bool rec_df1b = false;
                            bool rec_zero_ar = false;
                            body_fn(rec_df1b, rec_zero_ar);
                            cudaGraph_t graph = nullptr;
                            const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                            cap_guard.active = false;
                            if (end_err == cudaSuccess && graph != nullptr) {
                                cudaGraphExec_t exec = nullptr;
                                const cudaError_t inst_err =
                                    cudaGraphInstantiate(&exec, graph, 0ULL);
                                (void)cudaGraphDestroy(graph);
                                if (inst_err == cudaSuccess && exec != nullptr) {
                                    entry->exec = exec;
                                    entry->used_df1b = rec_df1b;
                                    entry->used_zero_ar = rec_zero_ar;
                                    detail::ck_cuda(
                                        cudaGraphLaunch(entry->exec, stream),
                                        "v72 gh200 fwd chunk graph first launch"
                                    );
                                    used_df1b = rec_df1b;
                                    used_zero_ar = rec_zero_ar;
                                    executed = true;
                                } else {
                                    (void)cudaGetLastError();
                                    entry->capture_failed = true;
                                }
                            } else {
                                if (graph != nullptr) {
                                    (void)cudaGraphDestroy(graph);
                                }
                                (void)cudaGetLastError();
                                entry->capture_failed = true;
                            }
                        } else {
                            (void)cudaGetLastError();
                            entry->capture_failed = true;
                        }
                    }
                }
            }
        }
        if (!executed) {
            body_fn(used_df1b, used_zero_ar);
        }
        if (used_df1b) {
            ws.last_fwd_used_gh200_df1b = true;
        }
        if (used_zero_ar) {
            ws.last_fwd_used_gh200_zero_ar = true;
        }
    };

    auto make_fwd_graph_key = [&](int kb0, int kbc, int kchunk_b, std::uint16_t extra_flags) {
        V72Gh200ChunkGraphKey gkey{};
        gkey.arena = ws.arena;
        gkey.arena_bytes = ws.arena_bytes;
        gkey.cublas_ws = ws.cublas_ws;
        gkey.cublas_ws_bytes = ws.cublas_ws_bytes;
        gkey.weight_bf16 = params.weight_bf16;
        gkey.cublas_lt_handle = reinterpret_cast<std::uintptr_t>(ws.cublas_lt);
        gkey.dev = cur_dev;
        gkey.b0 = kb0;
        gkey.bc = kbc;
        gkey.chunk_b = kchunk_b;
        gkey.max_batch = ws.max_batch;
        gkey.wire_width = cfg.wire_width;
        gkey.width = W;
        gkey.depth = cfg.depth;
        gkey.eff_depth = eff_d;
        gkey.heads = H;
        gkey.swiglu_ff = F;
        gkey.event_dim = cfg.event_dim;
        gkey.rec_core_start = cfg.rec_core_start;
        gkey.rec_core_len = cfg.rec_core_len;
        gkey.rec_loops = cfg.rec_loops;
        gkey.rms_eps_bits = float_bits_u32(cfg.rms_eps);
        gkey.flags = static_cast<std::uint16_t>(
            (save_bwd ? (1U << 1U) : 0U) | ((eg_proj_base != nullptr) ? (1U << 2U) : 0U) |
            (cfg.enable_attn_res ? (1U << 3U) : 0U) | (cfg.enable_graph_bias ? (1U << 4U) : 0U) |
            (ws.inference_only ? (1U << 7U) : 0U) | (has_ext ? (1U << 10U) : 0U) | extra_flags
        );
        gkey.is_priv_qcritic = cfg.is_priv_qcritic;
        gkey.enable_event_gru = cfg.enable_event_gru;
        gkey.wire_version = cfg.wire_version;
        gkey.directed_graph_bias = cfg.directed_graph_bias;
        return gkey;
    };

    if (gh200_multi_subchunk) {
        // Full-batch stem projection runs once outside the multi-subchunk graph so varying
        // rollout/minibatch in.tokens_bf16 pointers reuse 1 single cached graph (100% hit rate).
        detail::gemm_fwd_bf16(
            ws,
            R,
            W,
            cfg.wire_width,
            in.tokens_bf16,
            params.bf16.w_stem,
            ws.stem_spatial
        );
        if (has_ext) {
            detail::gemm_fwd_bf16(
                ws,
                R,
                W,
                cfg.tok_ext_cols(),
                in.tok_ext_bf16,
                params.bf16.w_stem_ext,
                ws.stem_norm
            );
        }
        auto run_all_subchunks = [&](bool& any_df1b, bool& any_zero_ar) {
            for (int b0 = 0; b0 < B; b0 += chunk_b) {
                const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
                const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
                run_one_subchunk(
                    b0,
                    bc,
                    ws.stem_spatial + r0 * wu,
                    has_ext ? (ws.stem_norm + r0 * wu) : nullptr,
                    any_df1b,
                    any_zero_ar
                );
                if (extract_in_graph) {
                    v72_extract_slices_w256_gh200_kernel<<<
                        dim3(static_cast<unsigned int>(bc), 5U),
                        256U,
                        0U,
                        stream>>>(
                        {ws.encoded,
                         ws.tiles,
                         ws.seats,
                         ws.glob,
                         extract_hero_in_graph ? ws.d_tmp_w0 : nullptr,
                         b0,
                         bc}
                    );
                    detail::ck_cuda(cudaGetLastError(), "v72_extract_slices_w256_gh200");
                }
            }
        };
        if (B >= 256) {
            const int full_reps =
                ((B % chunk_b) == 0) ? (min_wo_reps * std::max(1, B / chunk_b)) : min_wo_reps;
            const int min_multi_warmup = (12 + full_reps - 1) / full_reps;
            const std::uint16_t multi_flags = static_cast<std::uint16_t>(
                (1U << 11U) | (extract_in_graph ? (1U << 12U) : 0U) |
                (extract_hero_in_graph ? (1U << 13U) : 0U)
            );
            run_or_capture_gh200_fwd_graph(
                make_fwd_graph_key(0, B, chunk_b, multi_flags),
                min_multi_warmup,
                run_all_subchunks
            );
        } else {
            bool used_df1b = false;
            bool used_zero_ar = false;
            run_all_subchunks(used_df1b, used_zero_ar);
            if (used_df1b) {
                ws.last_fwd_used_gh200_df1b = true;
            }
            if (used_zero_ar) {
                ws.last_fwd_used_gh200_zero_ar = true;
            }
        }
    } else {
        for (int b0 = 0; b0 < B; b0 += chunk_b) {
            const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
            const int rc = bc * S;
            const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
            const Bf16* tok_c = in.tokens_bf16 + r0 * static_cast<Sz>(cfg.wire_width);
            // Stem linear [bc*39, wire_width] @ w_stem[W, wire_width]^T -> stem_spatial [bc*39, W].
            // Runs outside the GH200 backbone chunk graph so varying rollout/minibatch
            // in.tokens_bf16 pointers reuse the same cached backbone chunk graphs.
            detail::gemm_fwd_bf16(
                ws,
                rc,
                W,
                cfg.wire_width,
                tok_c,
                params.bf16.w_stem,
                ws.stem_spatial
            );
            const Bf16* ext_proj_c = nullptr;
            if (has_ext) {
                const Bf16* tok_ext_c = in.tok_ext_bf16 + r0 * static_cast<Sz>(cfg.tok_ext_cols());
                detail::gemm_fwd_bf16(
                    ws,
                    rc,
                    W,
                    cfg.tok_ext_cols(),
                    tok_ext_c,
                    params.bf16.w_stem_ext,
                    ws.d_tmp_w0
                );
                ext_proj_c = ws.d_tmp_w0;
            }
            auto run_chunk_body = [&](bool& chunk_used_df1b, bool& chunk_used_zero_ar) {
                run_one_subchunk(
                    b0,
                    bc,
                    ws.stem_spatial,
                    ext_proj_c,
                    chunk_used_df1b,
                    chunk_used_zero_ar
                );
            };
            if (bc >= 256) {
                run_or_capture_gh200_fwd_graph(
                    make_fwd_graph_key(b0, bc, 0, 0U),
                    min_graph_warmup,
                    run_chunk_body
                );
            } else {
                bool chunk_used_df1b = false;
                bool chunk_used_zero_ar = false;
                run_chunk_body(chunk_used_df1b, chunk_used_zero_ar);
                if (chunk_used_df1b) {
                    ws.last_fwd_used_gh200_df1b = true;
                }
                if (chunk_used_zero_ar) {
                    ws.last_fwd_used_gh200_zero_ar = true;
                }
            }
        }
    }
    out.encoded_bf16 = ws.encoded;

    // 5. Extract tile/seat/global slices for Heads (skipped when already extracted L2-hot in graph)
    if ((run_scorer || run_belief) && !extract_in_graph) {
        launch_v72_extract_slices(B, W, {ws.encoded, ws.tiles, ws.seats, ws.glob}, stream);
    }

    // 6. Cleaned Edit Scorer Head (Actor policy logits OR PrivQCritic Q-values)
    out.cand_target_logits = nullptr;
    if (run_scorer) {
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_prim, ws.tile_prim);
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_edit, ws.tile_edit);
        detail::gemm_fwd_bf16(ws, B * 4, W, W, ws.seats, params.bf16.w_seat, ws.seat_proj);
        detail::gemm_fwd_bf16(ws, B, W, W, ws.glob, params.bf16.w_glob, ws.glob_proj);

        if (has_hero) {
            if (!extract_hero_in_graph) {
                const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
                const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
                v72_extract_hero_seat_bf16_kernel<<<blk_hs, 256U, 0U, stream>>>(
                    ws.seats,
                    ws.d_tmp_w0,
                    B,
                    W
                );
            }
            detail::gemm_fwd_bf16(
                ws,
                B,
                W,
                W,
                ws.d_tmp_w0,
                params.bf16.w_hero_seat,
                ws.hero_seat_proj
            );
        }

        EditScorerV72FwdViews efv{};
        efv.desc_i8 = in.desc_i8;
        efv.offsets = in.offsets;
        efv.legal_count = in.legal_count;
        efv.tile_prim = ws.tile_prim;
        efv.tile_edit = ws.tile_edit;
        efv.seat_proj = ws.seat_proj;
        efv.glob_proj = ws.glob_proj;
        efv.hero_seat_proj = has_hero ? ws.hero_seat_proj : nullptr;
        efv.kind_emb = params.bf16.kind_emb;
        efv.scal_emb = params.bf16.scal_emb;
        efv.null_prim = params.bf16.null_prim;
        efv.null_seat = params.bf16.null_seat;
        efv.edit_cnt_emb = params.bf16.edit_cnt_emb;
        efv.edit_red_emb = params.bf16.edit_red_emb;
        efv.chi_geom_emb = cfg.is_v73_wire() ? params.bf16.chi_geom_emb : nullptr;
        efv.w_cand_feat =
            (cfg.is_v73_wire() && in.cand_feat_bf16 != nullptr) ? params.bf16.w_cand_feat : nullptr;
        efv.cand_feat_bf16 =
            (cfg.is_v73_wire() && params.bf16.w_cand_feat != nullptr) ? in.cand_feat_bf16 : nullptr;
        efv.b_scorer = params.bf16.b_scorer;
        efv.h_pre_out = (save_bwd || !(use_gh200 && W == 256)) ? ws.sc_hpre : nullptr;
        efv.h_act_out = ws.sc_hact;

        if (!(use_gh200 && gh200::try_launch_v72_edit_scorer_fwd_gh200({B, W}, efv, stream))) {
            efv.h_pre_out = ws.sc_hpre;
            launch_v72_edit_scorer_fwd({B, W}, efv, stream);
        }
        // Gap #4: coarse 2048-aligned bucketing on GH200 eliminates cuBLASLt autotune storms
        // while keeping ragged TC aligned for Hopper WGMMA GEMMs (zeroed tail guarantees exact dW).
        const int tc_gemm = use_gh200 ? gh200_bucket_tc(TC, ws.max_cands) : TC;
        if (use_gh200 && tc_gemm > TC) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.sc_hact + static_cast<Sz>(TC) * wu,
                    0,
                    static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                    stream
                ),
                "v72 gh200 zero sc_hact pad"
            );
        }
        // Deep 2nd scorer layer (residual + SiLU)
        detail::gemm_fwd_bf16(
            ws,
            tc_gemm,
            W,
            W,
            ws.sc_hact,
            params.bf16.w_scorer_mid,
            ws.d_sc_mid_pre
        );
        launch_add_bias_silu_bf16(
            ws.d_sc_mid_pre,
            params.bf16.b_scorer_mid,
            ws.sc_hact,
            (save_bwd || !(use_gh200 && W == 256)) ? ws.sc_mid_pre : nullptr,
            ws.sc_mid_act,
            TC,
            W,
            stream
        );
        const bool can_fast_small_proj =
            ((W & 7) == 0 && W > 0 && W <= 1024 && al16_fwd(ws.sc_mid_act) &&
             (params.bf16.w_q_rank4 == nullptr || al16_fwd(params.bf16.w_q_rank4)) &&
             (params.bf16.w_q_rank4_opp == nullptr || al16_fwd(params.bf16.w_q_rank4_opp)) &&
             (params.bf16.w_scorer_out == nullptr || al16_fwd(params.bf16.w_scorer_out)) &&
             (params.bf16.w_cand_target == nullptr || al16_fwd(params.bf16.w_cand_target)));
        if (use_gh200 && tc_gemm > TC && !can_fast_small_proj) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.sc_mid_act + static_cast<Sz>(TC) * wu,
                    0,
                    static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                    stream
                ),
                "v72 gh200 zero sc_mid_act pad"
            );
        }
        if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr) {
            if (!try_launch_small_out_proj_fwd<4>(
                    {ws.sc_mid_act,
                     params.bf16.w_q_rank4,
                     params.f32.b_q_rank4,
                     ws.q_rank4_logits,
                     nullptr,
                     0.0F,
                     TC,
                     W},
                    stream
                )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    tc_gemm,
                    4,
                    W,
                    ws.sc_mid_act,
                    params.bf16.w_q_rank4,
                    ws.q_rank4_logits
                );
                v72_add_bias_f32_kernel<<<
                    static_cast<unsigned int>((TC * 4 + 255) / 256),
                    256U,
                    0U,
                    stream>>>(ws.q_rank4_logits, params.f32.b_q_rank4, TC, 4);
            }
            if (in.q_lane_lambda_opt != nullptr) {
                const unsigned int blk_pl = static_cast<unsigned int>((B + 7) / 8);
                v72_dist_q_rank4_reprice_per_lane_kernel<<<blk_pl, 256U, 0U, stream>>>(
                    {ws.q_rank4_logits,
                     ws.logits_out,
                     in.offsets,
                     in.legal_count,
                     in.q_lane_lambda_opt,
                     B,
                     in.q_utility_mode}
                );
            } else {
                v72_dist_q_rank4_reprice_kernel<<<
                    static_cast<unsigned int>((TC + 255) / 256),
                    256U,
                    0U,
                    stream>>>(ws.q_rank4_logits, ws.logits_out, TC, in.q_payoff);
            }
            out.action_logits = ws.logits_out;
            out.q_rank4_logits = ws.q_rank4_logits;
            if (params.enable_qboost_4seat && params.bf16.w_q_rank4_opp != nullptr &&
                ws.q_rank4_opp_logits != nullptr && ws.action_q4_rel != nullptr) {
                if (!try_launch_small_out_proj_fwd<12>(
                        {ws.sc_mid_act,
                         params.bf16.w_q_rank4_opp,
                         params.f32.b_q_rank4_opp,
                         ws.q_rank4_opp_logits,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        12,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_q_rank4_opp,
                        ws.q_rank4_opp_logits
                    );
                    v72_add_bias_f32_kernel<<<
                        static_cast<unsigned int>((TC * 12 + 255) / 256),
                        256U,
                        0U,
                        stream>>>(ws.q_rank4_opp_logits, params.f32.b_q_rank4_opp, TC, 12);
                }
                if (in.q_lane_lambda_opt != nullptr) {
                    const unsigned int blk_pl = static_cast<unsigned int>((B + 7) / 8);
                    v72_dist_q_rank4_reprice_all4_per_lane_kernel<<<blk_pl, 256U, 0U, stream>>>(
                        {ws.logits_out,
                         ws.q_rank4_opp_logits,
                         ws.action_q4_rel,
                         in.offsets,
                         in.legal_count,
                         in.q_lane_lambda_opt,
                         B,
                         in.q_utility_mode}
                    );
                } else {
                    v72_dist_q_rank4_reprice_all4_kernel<<<
                        static_cast<unsigned int>((TC + 255) / 256),
                        256U,
                        0U,
                        stream>>>(
                        ws.logits_out,
                        ws.q_rank4_opp_logits,
                        ws.action_q4_rel,
                        TC,
                        in.q_payoff
                    );
                }
                out.q_rank4_opp_logits = ws.q_rank4_opp_logits;
                out.action_q4_rel = ws.action_q4_rel;
            } else {
                out.q_rank4_opp_logits = nullptr;
                out.action_q4_rel = nullptr;
            }
            if (in.emit_regret_head && params.bf16.w_scorer_out != nullptr) {
                // Dedicated Decision-Regret head D(w, a) reuses pre-allocated scorer.w_out/b_out
                // + ws.logits_raw with zero extra params and 100% safetensors compatibility!
                if (!try_launch_small_out_proj_fwd<1>(
                        {ws.sc_mid_act,
                         params.bf16.w_scorer_out,
                         params.f32.b_scorer_out,
                         ws.logits_raw,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_scorer_out,
                        ws.logits_raw
                    );
                    const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
                    v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                        ws.logits_raw,
                        params.f32.b_scorer_out,
                        TC,
                        1
                    );
                }
                out.regret_logits = ws.logits_raw;
            } else {
                out.regret_logits = nullptr;
            }
            out.actor_q_pub_rank4_logits = nullptr;
        } else {
            // Output dot -> raw_logits [TC] + b_scorer_out (+ optional M4b CandDirect) -> softcap
            const float cap = cfg.is_priv_qcritic ? 0.0F : cfg.logit_softcap;
            const bool has_cand_direct =
                (!cfg.is_priv_qcritic && cfg.is_v73_wire() && cfg.enable_cand_direct &&
                 params.f32.w_cand_direct != nullptr && in.cand_feat_bf16 != nullptr);
            if (has_cand_direct) {
                if (!try_launch_small_out_proj_fwd<1>(
                        {ws.sc_mid_act,
                         params.bf16.w_scorer_out,
                         params.f32.b_scorer_out,
                         ws.logits_raw,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_scorer_out,
                        ws.logits_raw
                    );
                    const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
                    v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                        ws.logits_raw,
                        params.f32.b_scorer_out,
                        TC,
                        1
                    );
                }
                const unsigned int blk_cd = static_cast<unsigned int>((TC + 255) / 256);
                v72_cand_direct_add_softcap_fwd_kernel<<<blk_cd, 256U, 0U, stream>>>(
                    {params.f32.w_cand_direct,
                     in.cand_feat_bf16,
                     in.desc_i8,
                     ws.logits_raw,
                     ws.logits_out,
                     TC,
                     cap}
                );
            } else if (!try_launch_small_out_proj_fwd<1>(
                           {ws.sc_mid_act,
                            params.bf16.w_scorer_out,
                            params.f32.b_scorer_out,
                            ws.logits_raw,
                            ws.logits_out,
                            cap,
                            TC,
                            W},
                           stream
                       )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    tc_gemm,
                    1,
                    W,
                    ws.sc_mid_act,
                    params.bf16.w_scorer_out,
                    ws.logits_raw
                );
                const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
                v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                    ws.logits_raw,
                    params.f32.b_scorer_out,
                    TC,
                    1
                );
                launch_v72_softcap_fwd({TC, cap}, ws.logits_raw, ws.logits_out, stream);
            }
            // Optional M4c CandTarget head: sc_mid_act @ w_cand_target^T + b_cand_target -> [TC, 4]
            if (!cfg.is_priv_qcritic && cfg.enable_cand_target &&
                params.bf16.w_cand_target != nullptr && ws.cand_target_logits != nullptr) {
                if (!try_launch_small_out_proj_fwd<4>(
                        {ws.sc_mid_act,
                         params.bf16.w_cand_target,
                         params.f32.b_cand_target,
                         ws.cand_target_logits,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        kV73CandTargetDim,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_cand_target,
                        ws.cand_target_logits
                    );
                    v72_add_bias_f32_kernel<<<
                        static_cast<unsigned int>((TC * kV73CandTargetDim + 255) / 256),
                        256U,
                        0U,
                        stream>>>(
                        ws.cand_target_logits,
                        params.f32.b_cand_target,
                        TC,
                        kV73CandTargetDim
                    );
                }
                out.cand_target_logits = ws.cand_target_logits;
            }
            // Optional ABC-1b Actor Q_pub_rank4 aux head: sc_mid_act @ w_q_pub_rank4^T + b -> [TC, 4]
            // Skipped during rollout/eval via in.skip_q_pub_head (exact 0.0 ms inference cost!).
            if (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4 && !in.skip_q_pub_head &&
                params.bf16.w_q_pub_rank4 != nullptr && ws.actor_q_pub_rank4_logits != nullptr) {
                if (!try_launch_small_out_proj_fwd<4>(
                        {ws.sc_mid_act,
                         params.bf16.w_q_pub_rank4,
                         params.f32.b_q_pub_rank4,
                         ws.actor_q_pub_rank4_logits,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_q_pub_rank4,
                        ws.actor_q_pub_rank4_logits
                    );
                    v72_add_bias_f32_kernel<<<
                        static_cast<unsigned int>((TC * 4 + 255) / 256),
                        256U,
                        0U,
                        stream>>>(ws.actor_q_pub_rank4_logits, params.f32.b_q_pub_rank4, TC, 4);
                }
                out.actor_q_pub_rank4_logits = ws.actor_q_pub_rank4_logits;
            } else {
                out.actor_q_pub_rank4_logits = nullptr;
            }
            out.action_logits = ws.logits_out;
            out.q_rank4_logits = nullptr;
            out.q_rank4_opp_logits = nullptr;
            out.action_q4_rel = nullptr;
            out.regret_logits = nullptr;
        }
    } else {
        out.action_logits = nullptr;
        out.actor_q_pub_rank4_logits = nullptr;
        out.q_rank4_logits = nullptr;
        out.q_rank4_opp_logits = nullptr;
        out.action_q4_rel = nullptr;
        out.regret_logits = nullptr;
    }

    // 7. PMA-4 + 2-Block SimBaV2 4-Seat Critic (+ HL-Gauss 21-bin head)
    if (!in.skip_value_head) {
        if (!(use_sm120 &&
              sm120::try_launch_v72_pma4_pool_fwd_sm120(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                  stream
              )) &&
            !(use_gh200 &&
              gh200::try_launch_v72_pma4_pool_fwd_gh200(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                  stream
              ))) {
            launch_v72_pma4_pool_fwd(
                {B, S, W, cfg.pma_seeds},
                {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                stream
            );
        }
        detail::gemm_fwd_bf16(ws, B, W, 4 * W, ws.pma_pooled, params.bf16.w_critic_in, ws.d_cr_h0);
        launch_add_bias_silu_bf16(
            ws.d_cr_h0,
            params.bf16.b_critic_in,
            nullptr,
            nullptr,
            ws.cr_h0,
            B,
            W,
            stream
        );
        // SimBaV2 Hyper-MLP (arXiv:2502.15280): ReLU(w_sb1 @ h0) -> w_sb2 -> pre-LERP L2Norm -> LERP -> L2Norm.
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h0, params.bf16.w_sb1, ws.cr_sb1_res);
        const Sz cr_numel = static_cast<Sz>(B) * wu;
        const unsigned int blk_sb_relu = static_cast<unsigned int>((cr_numel + 255U) / 256U);
        v72_relu_bf16_fwd_kernel<<<blk_sb_relu, 256U, 0U, stream>>>(
            ws.cr_sb1_res,
            ws.cr_h1,
            cr_numel
        );
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h1, params.bf16.w_sb2, ws.cr_sb2_res);
        hydra3::kernels::v8::launch_v8_simbav2_block_fwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.cr_h0, ws.cr_sb2_res, params.f32.alpha_sb1, ws.cr_h2, ws.cr_sb1_rstd},
            stream
        );
        detail::gemm_fwd_bf16_to_f32(ws, B, 16, W, ws.cr_h2, params.bf16.w_rank4, ws.rank4_logits);
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * 16 + 255) / 256),
            256U,
            0U,
            stream>>>(ws.rank4_logits, params.f32.b_rank4, B, 16);
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B,
            cfg.hl_gauss_bins,
            W,
            ws.cr_h2,
            params.bf16.w_hlgauss,
            ws.hlgauss_logits
        );
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * cfg.hl_gauss_bins + 255) / 256),
            256U,
            0U,
            stream>>>(ws.hlgauss_logits, params.f32.b_hlgauss, B, cfg.hl_gauss_bins);
        out.rank4_logits = ws.rank4_logits;
        out.hlgauss_logits = ws.hlgauss_logits;
    } else {
        out.rank4_logits = nullptr;
        out.hlgauss_logits = nullptr;
    }

    // 8. Belief Heads (Actor only: B1_CD1 + B2a wait + B2b danger)
    if (run_belief) {
        // Reuse d_seats_bf16 [B, 4, W] for zones (opp1,opp2,opp3,glob) & d_glob_bf16.. for red5 [B,3,W]
        // (Actually d_tiles_bf16 has B*34*W >= B*7*W, so place zones at d_tiles_bf16 and red5 at +B*4*W!)
        Bf16* b1_zones_tok = ws.d_tiles_bf16;
        Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * static_cast<Sz>(W);
        if (use_gh200 && (W & 7) == 0 && al16_fwd(ws.encoded) && al16_fwd(b1_zones_tok) &&
            al16_fwd(b1_red5_tok)) {
            v72_b1_gather_tokens_vec8_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );
        } else {
            const unsigned int blk_g = static_cast<unsigned int>(
                (static_cast<Sz>(B) * 7U * static_cast<Sz>(W) + 255U) / 256U
            );
            v72_b1_gather_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );
        }
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 4,
            kV72BeliefRank,
            W,
            b1_zones_tok,
            params.bf16.w_b1_seat,
            ws.b1_seat_p
        );
        // Temporary [B*34, 128] and [B*3, 128] in d_tile_prim_f32 (sized >= max(B*34*W, B*37*128))
        float* b1_t34 = ws.d_tile_prim_f32;
        float* b1_t3 = ws.d_tile_prim_f32 + static_cast<Sz>(B) * 34U * kV72BeliefRank;
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 34,
            kV72BeliefRank,
            W,
            ws.tiles,
            params.bf16.w_b1_tile,
            b1_t34
        );
        // Red5: contiguous [3, B, W] layout -> 3 standard TensorCore GEMMs (replaces slow n=1 WMMA!)
        for (int r = 0; r < 3; ++r) {
            detail::gemm_fwd_bf16_to_f32(
                ws,
                B,
                kV72BeliefRank,
                W,
                b1_red5_tok + static_cast<Sz>(r) * static_cast<Sz>(B) * wu,
                params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                b1_t3 + static_cast<Sz>(r) * static_cast<Sz>(B) * kV72BeliefRank
            );
        }
        if (use_gh200 && al16_fwd(b1_t34) && al16_fwd(b1_t3) && al16_fwd(ws.b1_tile_p)) {
            v72_b1_pack_tiles37_vec4_kernel<<<
                dim3(static_cast<unsigned int>(B), 5U),
                256U,
                0U,
                stream>>>(b1_t34, b1_t3, ws.b1_tile_p, B);
        } else {
            const unsigned int blk_p = static_cast<unsigned int>(
                (static_cast<Sz>(B) * 37U * kV72BeliefRank + 255U) / 256U
            );
            v72_b1_pack_tiles37_kernel<<<blk_p, 256U, 0U, stream>>>(b1_t34, b1_t3, ws.b1_tile_p, B);
        }
        v72_b1_bilinear_fwd_kernel<<<static_cast<unsigned int>(B), 128U, 0U, stream>>>(
            ws.b1_seat_p,
            ws.b1_tile_p,
            params.f32.b1_bias,
            ws.b1_logits,
            B
        );
        if (in.cd1_row_sums_4 != nullptr && in.cd1_col_sums_37 != nullptr) {
            hydra3::kernels::v8::launch_v8_cd1_bregman_dykstra_4x37_fwd(
                {B, 20, 1.0e-5F, 1.0e-12F},
                {ws.b1_logits, in.cd1_row_sums_4, in.cd1_col_sums_37, nullptr, ws.b1_probs},
                stream
            );
            out.b1_probs = ws.b1_probs;
        } else {
            out.b1_probs = nullptr;
        }
        out.b1_logits = ws.b1_logits;

        const bool want_reading =
            (cfg.enable_reading_heads && params.bf16.w_read_opp != nullptr &&
             params.bf16.w_read_tile != nullptr && ws.read_opp_logits != nullptr &&
             ws.read_tile_logits != nullptr);

        // B2a wait & B2b danger (+ fused ReadingTarget tile on GH200): 1 pass over ws.tiles!
        const bool b2_fused_ok = try_launch_b2_fused_fwd(
            {ws.tiles,
             params.bf16.w_b2_wait,
             params.f32.b_b2_wait,
             params.bf16.w_b2_danger,
             params.f32.b_b2_danger,
             ws.b2_wait_logits,
             ws.b2_danger_logits,
             want_reading ? params.bf16.w_read_tile : nullptr,
             want_reading ? params.f32.b_read_tile : nullptr,
             want_reading ? ws.read_tile_logits : nullptr,
             B,
             W},
            stream
        );
        if (!b2_fused_ok) {
            float* tmp_b2 = ws.d_tile_prim_f32;
            detail::gemm_fwd_bf16_to_f32(ws, B * 34, 3, W, ws.tiles, params.bf16.w_b2_wait, tmp_b2);
            const unsigned int blk_b2 = static_cast<unsigned int>((B * 102 + 255) / 256);
            v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
                tmp_b2,
                params.f32.b_b2_wait,
                ws.b2_wait_logits,
                B
            );
            detail::gemm_fwd_bf16_to_f32(
                ws,
                B * 34,
                3,
                W,
                ws.tiles,
                params.bf16.w_b2_danger,
                tmp_b2
            );
            v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
                tmp_b2,
                params.f32.b_b2_danger,
                ws.b2_danger_logits,
                B
            );
        }
        out.b2_wait_logits = ws.b2_wait_logits;
        out.b2_danger_logits = ws.b2_danger_logits;

        // Optional Actor ReadingTarget aux heads: opp seats [B, 3, 8] + tiles [B, 34, 3]
        if (want_reading) {
            Bf16* opp_seats_buf = ws.d_tiles_bf16;
            const Sz tot_opp_v8 = static_cast<Sz>(B) * 3U * static_cast<Sz>(W >> 3);
            const unsigned int blk_opp = static_cast<unsigned int>((tot_opp_v8 + 255U) / 256U);
            v72_extract_opp_seats_bf16_kernel<<<blk_opp, 256U, 0U, stream>>>(
                ws.seats,
                opp_seats_buf,
                B,
                W
            );
            if (!try_launch_small_out_proj_fwd<8>(
                    {opp_seats_buf,
                     params.bf16.w_read_opp,
                     params.f32.b_read_opp,
                     ws.read_opp_logits,
                     nullptr,
                     0.0F,
                     B * 3,
                     W},
                    stream
                )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    B * 3,
                    kV73ReadingOppDim,
                    W,
                    opp_seats_buf,
                    params.bf16.w_read_opp,
                    ws.read_opp_logits
                );
                v72_add_bias_f32_kernel<<<
                    static_cast<unsigned int>((B * 3 * kV73ReadingOppDim + 255) / 256),
                    256U,
                    0U,
                    stream>>>(ws.read_opp_logits, params.f32.b_read_opp, B * 3, kV73ReadingOppDim);
            }
            if (!b2_fused_ok &&
                !try_launch_small_out_proj_fwd<3>(
                    {ws.tiles,
                     params.bf16.w_read_tile,
                     params.f32.b_read_tile,
                     ws.read_tile_logits,
                     nullptr,
                     0.0F,
                     B * 34,
                     W},
                    stream
                )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    B * 34,
                    kV73ReadingTileDim,
                    W,
                    ws.tiles,
                    params.bf16.w_read_tile,
                    ws.read_tile_logits
                );
                v72_add_bias_f32_kernel<<<
                    static_cast<unsigned int>((B * 34 * kV73ReadingTileDim + 255) / 256),
                    256U,
                    0U,
                    stream>>>(
                    ws.read_tile_logits,
                    params.f32.b_read_tile,
                    B * 34,
                    kV73ReadingTileDim
                );
            }
            out.read_opp_logits = ws.read_opp_logits;
            out.read_tile_logits = ws.read_tile_logits;
        } else {
            out.read_opp_logits = nullptr;
            out.read_tile_logits = nullptr;
        }
    } else {
        out.b1_probs = out.b1_logits = out.b2_wait_logits = out.b2_danger_logits = nullptr;
        out.read_opp_logits = out.read_tile_logits = nullptr;
    }
}

}  // namespace hydra3::v72
