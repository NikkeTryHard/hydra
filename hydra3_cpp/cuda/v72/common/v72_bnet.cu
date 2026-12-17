#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr Sz kAlign = 32U;
constexpr U32 kFullMask = 0xFFFFFFFFU;
// Max unseen wall + unseen dead wall slots is 83 (initial 69 live + 14 dead - 1 omote dora).
constexpr float kBNetInvMaxRem = 1.0F / 84.0F;

constexpr Sz align_up(Sz n, Sz a) noexcept {
    return (n + a - 1U) / a * a;
}

void ck_c(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

void ck_b(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + ": cublas err " + std::to_string(static_cast<int>(st))
        );
    }
}

// 12 Suit-Rank Blocks partitioning all 37 tile faces:
//   0..8: {3 faces each across m,p,s}, 9: {27,28,29,30} winds, 10: {31,32,33} dragons, 11: {34,35,36} red5
__device__ __host__ __forceinline__ int bnet_block_start(int blk) noexcept {
    return (blk <= 9) ? (blk * 3) : ((blk == 10) ? 31 : 34);
}

__device__ __host__ __forceinline__ int bnet_block_len(int blk) noexcept {
    return (blk == 9) ? 4 : 3;
}

__device__ __host__ __forceinline__ int bnet_face37_to_tok34(int f) noexcept {
    return (f < 34) ? f : ((f == 34) ? 4 : ((f == 35) ? 13 : 22));
}

__device__ __host__ __forceinline__ int bnet_face37_block(int f) noexcept {
    if (f < 27) {
        return f / 3;
    }
    if (f < 31) {
        return 9;
    }
    if (f < 34) {
        return 10;
    }
    return 11;
}

__device__ __host__ __forceinline__ int bnet_face37_slot(int f) noexcept {
    return f - bnet_block_start(bnet_face37_block(f));
}

__device__ __forceinline__ U64 bnet_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// Mean-pool enc_final [B, 39, W_enc] -> [B, W_enc] with optional conditioning dropout.
struct EncPoolArgs {
    const Bf16* enc_final = nullptr;
    Bf16* out_mean = nullptr;
    int batch = 0;
    int w_enc = 0;
    float drop_p = 0.0F;
    U64 seed = 0ULL;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_pool_enc_kernel(EncPoolArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.batch) * static_cast<Sz>(a.w_enc);
    if (idx >= total) {
        return;
    }
    const Sz b = idx / static_cast<Sz>(a.w_enc);
    const Sz c = idx - b * static_cast<Sz>(a.w_enc);
    float acc = 0.0F;
    for (int t = 0; t < 39; ++t) {
        acc += __bfloat162float(
            a.enc_final[(b * 39U + static_cast<Sz>(t)) * static_cast<Sz>(a.w_enc) + c]
        );
    }
    float v = acc * (1.0F / 39.0F);
    if (a.drop_p > 0.0F) {
        const U64 h = bnet_sm64(a.seed ^ idx);
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F);
        v = (u < a.drop_p) ? 0.0F : (v / (1.0F - a.drop_p));
    }
    a.out_mean[idx] = __float2bfloat16(v);
}

// Gather unpooled zone tokens (35..38: Opp1, Opp2, Opp3, Wall) and tile tokens (0..33)
// from detached enc_final [B, 39, W_enc] with matching conditioning dropout (STACK: 0).
struct BNetSfGatherArgs {
    const Bf16* enc_final = nullptr;  // [B, 39, W_enc]
    Bf16* sf_zones = nullptr;  // [B, 4, W_enc]
    Bf16* sf_tiles = nullptr;  // [B, 34, W_enc]
    int batch = 0;
    int w_enc = 0;
    float drop_p = 0.0F;
    U64 seed = 0ULL;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_sf_gather_kernel(BNetSfGatherArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz w = static_cast<Sz>(a.w_enc);
    const Sz total = static_cast<Sz>(a.batch) * 38U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz c = idx - row * w;
    const Sz b = row / 38U;
    const int k = static_cast<int>(row - b * 38U);  // 0..33 tiles, 34..37 zones (enc 35..38)
    const int src_tok = (k < 34) ? k : (35 + (k - 34));
    float v = __bfloat162float(a.enc_final[(b * 39U + static_cast<Sz>(src_tok)) * w + c]);
    if (a.drop_p > 0.0F) {
        const U64 h = bnet_sm64(a.seed ^ 0x5F123456789ABCDEULL ^ idx);
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F);
        v = (u < a.drop_p) ? 0.0F : (v / (1.0F - a.drop_p));
    }
    if (k < 34) {
        a.sf_tiles[(b * 34U + static_cast<Sz>(k)) * w + c] = __float2bfloat16(v);
    } else {
        a.sf_zones[(b * 4U + static_cast<Sz>(k - 34)) * w + c] = __float2bfloat16(v);
    }
}

// Compute explicit Seat x Tile-Face rank-16 residual logit [B, 4, 37] (STACK: 0).
struct BNetSfFwdArgs {
    const float* seat_p = nullptr;  // [B, 4, 16]
    const float* tile_p = nullptr;  // [B, 34, 16]
    const float* bred = nullptr;  // [8] (4 zones x {std, red5})
    float* res_4x37 = nullptr;  // [B, 4, 37]
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_sf_bilinear_fwd_kernel(BNetSfFwdArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= a.batch * 148) {
        return;
    }
    const int b = idx / 148;
    const int rem = idx - b * 148;
    const int z = rem / 37;
    const int f = rem - z * 37;
    const int t34 = bnet_face37_to_tok34(f);
    const float* sp = a.seat_p + (static_cast<Sz>(b) * 4U + static_cast<Sz>(z)) * kBNetSfRank;
    const float* tp = a.tile_p + (static_cast<Sz>(b) * 34U + static_cast<Sz>(t34)) * kBNetSfRank;
    float dot = 0.0F;
#pragma unroll
    for (int r = 0; r < kBNetSfRank; ++r) {
        dot += sp[r] * tp[r];
    }
    const int is_red = (f >= 34) ? 1 : 0;
    a.res_4x37[idx] = dot * 0.25F + a.bred[z * 2 + is_red];
}

// Backward through Seat x Tile-Face rank-16 residual from d_block_logits [B*12, 16] (STACK: 0).
struct BNetSfBwdArgs {
    const float* d_block_logits = nullptr;  // [B*12, 16]
    const float* seat_p = nullptr;  // [B, 4, 16]
    const float* tile_p = nullptr;  // [B, 34, 16]
    float* d_seat_p = nullptr;  // [B, 4, 16]
    float* d_tile_p = nullptr;  // [B, 34, 16]
    float* d_bred_io = nullptr;  // [8]
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_sf_bilinear_bwd_kernel(BNetSfBwdArgs a) {
    constexpr int kPerB = (4 + 34) * kBNetSfRank;  // 608 threads per batch item
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= a.batch * kPerB) {
        return;
    }
    const int b = idx / kPerB;
    const int local = idx - b * kPerB;
    const float* dl_b = a.d_block_logits + static_cast<Sz>(b) * 192U;  // 12 * 16
    if (local < 4 * kBNetSfRank) {
        const int z = local / kBNetSfRank;
        const int r = local - z * kBNetSfRank;
        float acc = 0.0F;
        float g_std = 0.0F;
        float g_red = 0.0F;
        const float* tp_b = a.tile_p + static_cast<Sz>(b) * 34U * kBNetSfRank;
        for (int f = 0; f < 37; ++f) {
            const int s = bnet_face37_block(f);
            const int i = bnet_face37_slot(f);
            const float g = dl_b[s * 16 + i * 4 + z];
            const int t34 = bnet_face37_to_tok34(f);
            acc += g * tp_b[static_cast<Sz>(t34) * kBNetSfRank + static_cast<Sz>(r)];
            if (r == 0) {
                if (f < 34) {
                    g_std += g;
                } else {
                    g_red += g;
                }
            }
        }
        a.d_seat_p[(static_cast<Sz>(b) * 4U + static_cast<Sz>(z)) * kBNetSfRank + r] = acc * 0.25F;
        if (r == 0 && a.d_bred_io != nullptr) {
            atomicAdd(a.d_bred_io + z * 2 + 0, g_std);
            atomicAdd(a.d_bred_io + z * 2 + 1, g_red);
        }
    } else {
        const int t_off = local - 4 * kBNetSfRank;
        const int t = t_off / kBNetSfRank;
        const int r = t_off - t * kBNetSfRank;
        const int s0 = bnet_face37_block(t);
        const int i0 = bnet_face37_slot(t);
        const int red_f = (t == 4) ? 34 : ((t == 13) ? 35 : ((t == 22) ? 36 : -1));
        const float* sp_b = a.seat_p + static_cast<Sz>(b) * 4U * kBNetSfRank;
        float acc = 0.0F;
        for (int z = 0; z < 4; ++z) {
            float g = dl_b[s0 * 16 + i0 * 4 + z];
            if (red_f >= 0) {
                const int sr = bnet_face37_block(red_f);
                const int ir = bnet_face37_slot(red_f);
                g += dl_b[sr * 16 + ir * 4 + z];
            }
            acc += g * sp_b[static_cast<Sz>(z) * kBNetSfRank + static_cast<Sz>(r)];
        }
        a.d_tile_p[(static_cast<Sz>(b) * 34U + static_cast<Sz>(t)) * kBNetSfRank + r] = acc * 0.25F;
    }
}

// Build teacher-forced causal prefix features [B, 12, 152] (block s sees ONLY blocks < s!).
struct BuildPrefixArgs {
    const float* tgt_4x37 = nullptr;
    const float* row_sums_4 = nullptr;
    Bf16* ctx_out = nullptr;  // [B*12, 152]
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_build_prefix_kernel(BuildPrefixArgs a) {
    const int bs = static_cast<int>(blockIdx.x);
    if (bs >= a.batch * kBNetBlocks) {
        return;
    }
    const int b = bs / kBNetBlocks;
    const int s = bs - b * kBNetBlocks;
    const int f_lim = bnet_block_start(s);
    const float* tgt = a.tgt_4x37 + static_cast<Sz>(b) * 148U;
    const float* rs = a.row_sums_4 + static_cast<Sz>(b) * 4U;
    Bf16* dst = a.ctx_out + static_cast<Sz>(bs) * 152U;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 148) {
        const int f = tid % 37;
        const float val = (f < f_lim) ? (tgt[tid] * 0.25F) : 0.0F;
        dst[tid] = __float2bfloat16(val);
    } else if (tid < 152) {
        const int z = tid - 148;
        float used = 0.0F;
        for (int f = 0; f < f_lim; ++f) {
            used += tgt[z * 37 + f];
        }
        const float rem = fmaxf(0.0F, rs[z] - used);
        dst[tid] = __float2bfloat16(rem * kBNetInvMaxRem);
    }
}

// Combine cond [B, D] + ctx_proj [B*12, D] + blk_pos [12, D] -> x0 [B*12, D]
struct CombineTokArgs {
    const Bf16* cond = nullptr;  // [B or 1, D]
    const Bf16* ctx_proj = nullptr;  // [B*seq, D]
    const Bf16* blk_pos = nullptr;  // [12, D]
    Bf16* dst = nullptr;  // [B*seq, D]
    int batch = 0;
    int seq = 0;
    int blk_offset = 0;  // 0 for train (seq=12), s for single-step sampling (seq=1)
    int width = 0;
    bool broadcast_cond = false;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_combine_tok_kernel(CombineTokArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.batch) * static_cast<Sz>(a.seq) * static_cast<Sz>(a.width);
    if (idx >= total) {
        return;
    }
    const Sz w = static_cast<Sz>(a.width);
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / static_cast<Sz>(a.seq);
    const int s = static_cast<int>(row - b * static_cast<Sz>(a.seq)) + a.blk_offset;
    const Sz cb = a.broadcast_cond ? 0U : b;
    const float v = __bfloat162float(a.cond[cb * w + col]) + __bfloat162float(a.ctx_proj[idx]) +
        __bfloat162float(a.blk_pos[static_cast<Sz>(s) * w + col]);
    a.dst[idx] = __float2bfloat16(v);
}

// Causal 12-token multi-head self-attention forward (1 warp per (b, h, q_pos), HD=64, STACK: 0).
struct BNetAttnArgs {
    const Bf16* qkv = nullptr;  // [B, 12, 3D]
    Bf16* out = nullptr;  // [B, 12, D]
    float* probs = nullptr;  // [B, H, 12, 12]
    int batch = 0;
    int width = 0;
    int heads = 0;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_causal_attn_fwd_kernel(BNetAttnArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int bhq = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = a.batch * a.heads * kBNetBlocks;
    if (bhq >= total) {
        return;
    }
    const int q = bhq % kBNetBlocks;
    const int bh = bhq / kBNetBlocks;
    const int h = bh % a.heads;
    const int b = bh / a.heads;
    const int hd = 64;
    const Sz w = static_cast<Sz>(a.width);
    const Sz stride_t = 3U * w;
    const Bf16* base_b = a.qkv + static_cast<Sz>(b) * kBNetBlocks * stride_t;
    const Bf16* qp = base_b + static_cast<Sz>(q) * stride_t + static_cast<Sz>(h * hd);

    const float q0 = __bfloat162float(qp[lane]);
    const float q1 = __bfloat162float(qp[lane + 32]);
    const float scale = 0.125F;  // 1 / sqrt(64)

    float sc_val = -1.0e30F;
    float mx = -1.0e30F;
    for (int k = 0; k <= q; ++k) {
        const Bf16* kp = base_b + static_cast<Sz>(k) * stride_t + w + static_cast<Sz>(h * hd);
        float dot = q0 * __bfloat162float(kp[lane]) + q1 * __bfloat162float(kp[lane + 32]);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            dot += __shfl_xor_sync(kFullMask, dot, s);
        }
        const float sc = dot * scale;
        mx = fmaxf(mx, sc);
        if (lane == k) {
            sc_val = sc;
        }
    }
    const float e = (lane <= q) ? expf(sc_val - mx) : 0.0F;
    float se = e;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        se += __shfl_xor_sync(kFullMask, se, s);
    }
    const float prob_lane = (lane <= q) ? (e / fmaxf(se, 1.0e-30F)) : 0.0F;
    if (a.probs != nullptr && lane < kBNetBlocks) {
        a.probs
            [(static_cast<Sz>(bh) * kBNetBlocks + static_cast<Sz>(q)) * kBNetBlocks +
             static_cast<Sz>(lane)] = prob_lane;
    }

    float o0 = 0.0F;
    float o1 = 0.0F;
    for (int k = 0; k <= q; ++k) {
        const float pk = __shfl_sync(kFullMask, prob_lane, k);
        const Bf16* vp = base_b + static_cast<Sz>(k) * stride_t + 2U * w + static_cast<Sz>(h * hd);
        o0 += pk * __bfloat162float(vp[lane]);
        o1 += pk * __bfloat162float(vp[lane + 32]);
    }
    Bf16* op = a.out + (static_cast<Sz>(b) * kBNetBlocks + static_cast<Sz>(q)) * w +
        static_cast<Sz>(h * hd);
    op[lane] = __float2bfloat16(o0);
    op[lane + 32] = __float2bfloat16(o1);
}

// Causal 12-token multi-head self-attention backward (1 warp per (b, h, q_pos), STACK: 0).
// Uses exact FlashAttention-2 D_q = dot(dO[q], O[q]) identity -> O(S^2) instead of O(S^3)!
struct BNetAttnBwdArgs {
    const Bf16* qkv = nullptr;
    const Bf16* attn_out = nullptr;  // [B, 12, D] saved forward O
    const float* probs = nullptr;  // [B, H, 12, 12]
    const Bf16* d_out = nullptr;  // [B, 12, D]
    Bf16* d_qkv = nullptr;  // [B, 12, 3D]
    int batch = 0;
    int width = 0;
    int heads = 0;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_causal_attn_bwd_kernel(BNetAttnBwdArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int bht = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = a.batch * a.heads * kBNetBlocks;
    if (bht >= total) {
        return;
    }
    const int t = bht % kBNetBlocks;
    const int bh = bht / kBNetBlocks;
    const int h = bh % a.heads;
    const int b = bh / a.heads;
    const Sz w2 = static_cast<Sz>(a.width >> 1);
    const Sz stride_t2 = 3U * w2;
    const Sz h2 = static_cast<Sz>(h * 32);
    const auto* base_b2 = reinterpret_cast<const __nv_bfloat162*>(a.qkv) +
        static_cast<Sz>(b) * kBNetBlocks * stride_t2;
    const auto* out_b2 =
        reinterpret_cast<const __nv_bfloat162*>(a.attn_out) + static_cast<Sz>(b) * kBNetBlocks * w2;
    const auto* dout_b2 =
        reinterpret_cast<const __nv_bfloat162*>(a.d_out) + static_cast<Sz>(b) * kBNetBlocks * w2;
    const float* prob_bh = a.probs + static_cast<Sz>(bh) * kBNetBlocks * kBNetBlocks;
    const float scale = 0.125F;

    // 1. dQ[t]: sum_{k <= t} dS[t, k] * K[k]
    const float2 dot_f = __bfloat1622float2(dout_b2[static_cast<Sz>(t) * w2 + h2 + lane]);
    const float2 ot_f = __bfloat1622float2(out_b2[static_cast<Sz>(t) * w2 + h2 + lane]);
    float dot_pd = dot_f.x * ot_f.x + dot_f.y * ot_f.y;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        dot_pd += __shfl_xor_sync(kFullMask, dot_pd, s);
    }

    float dp_lane = 0.0F;
    for (int k = 0; k <= t; ++k) {
        const float2 vk =
            __bfloat1622float2(base_b2[static_cast<Sz>(k) * stride_t2 + 2U * w2 + h2 + lane]);
        float d = dot_f.x * vk.x + dot_f.y * vk.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            d += __shfl_xor_sync(kFullMask, d, s);
        }
        if (lane == k) {
            dp_lane = d;
        }
    }
    const float p_lane = (lane <= t) ? prob_bh[t * kBNetBlocks + lane] : 0.0F;
    const float ds_lane = (lane <= t) ? (p_lane * (dp_lane - dot_pd) * scale) : 0.0F;

    float dq0 = 0.0F;
    float dq1 = 0.0F;
    for (int k = 0; k <= t; ++k) {
        const float dsk = __shfl_sync(kFullMask, ds_lane, k);
        const float2 kk =
            __bfloat1622float2(base_b2[static_cast<Sz>(k) * stride_t2 + w2 + h2 + lane]);
        dq0 = fmaf(dsk, kk.x, dq0);
        dq1 = fmaf(dsk, kk.y, dq1);
    }

    // 2. dK[t] & dV[t]: O(S) using D_q = dot(dO[q], O[q])!
    const float2 vt =
        __bfloat1622float2(base_b2[static_cast<Sz>(t) * stride_t2 + 2U * w2 + h2 + lane]);
    float dk0 = 0.0F;
    float dk1 = 0.0F;
    float dv0 = 0.0F;
    float dv1 = 0.0F;
    for (int q = t; q < kBNetBlocks; ++q) {
        const float2 doq = __bfloat1622float2(dout_b2[static_cast<Sz>(q) * w2 + h2 + lane]);
        const float2 oq = __bfloat1622float2(out_b2[static_cast<Sz>(q) * w2 + h2 + lane]);
        const float pqt = prob_bh[q * kBNetBlocks + t];
        dv0 = fmaf(pqt, doq.x, dv0);
        dv1 = fmaf(pqt, doq.y, dv1);

        float dqt = doq.x * vt.x + doq.y * vt.y;
        float row_dot = doq.x * oq.x + doq.y * oq.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            dqt += __shfl_xor_sync(kFullMask, dqt, s);
            row_dot += __shfl_xor_sync(kFullMask, row_dot, s);
        }
        const float dsqt = pqt * (dqt - row_dot) * scale;
        const float2 qq = __bfloat1622float2(base_b2[static_cast<Sz>(q) * stride_t2 + h2 + lane]);
        dk0 = fmaf(dsqt, qq.x, dk0);
        dk1 = fmaf(dsqt, qq.y, dk1);
    }

    auto* dst_t2 = reinterpret_cast<__nv_bfloat162*>(a.d_qkv) +
        (static_cast<Sz>(b) * kBNetBlocks + static_cast<Sz>(t)) * stride_t2;
    dst_t2[h2 + lane] = __floats2bfloat162_rn(dq0, dq1);
    dst_t2[w2 + h2 + lane] = __floats2bfloat162_rn(dk0, dk1);
    dst_t2[2U * w2 + h2 + lane] = __floats2bfloat162_rn(dv0, dv1);
}

// Single-step KV-cached causal attention for sampling block `step_s` (vectorized bfloat162, 128B/warp).
struct BNetStepAttnArgs {
    const Bf16* step_qkv = nullptr;  // [K, 3D]
    Bf16* kv_k = nullptr;  // [K, 12, D]
    Bf16* kv_v = nullptr;  // [K, 12, D]
    Bf16* out = nullptr;  // [K, D]
    int num_worlds = 0;
    int width = 0;
    int heads = 0;
    int step_s = 0;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_step_attn_kernel(BNetStepAttnArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int kh = static_cast<int>(blockIdx.x) * 4 + warp;
    if (kh >= a.num_worlds * a.heads) {
        return;
    }
    const int h = kh % a.heads;
    const int kw = kh / a.heads;
    const Sz w2 = static_cast<Sz>(a.width >> 1);
    const Sz h2 = static_cast<Sz>(h * 32);
    const auto* src2 =
        reinterpret_cast<const __nv_bfloat162*>(a.step_qkv) + static_cast<Sz>(kw) * 3U * w2;
    const float2 qf = __bfloat1622float2(src2[h2 + lane]);

    // Store current step K & V into KV cache (128B coalesced warp write)
    auto* kc2 = reinterpret_cast<__nv_bfloat162*>(a.kv_k) + static_cast<Sz>(kw) * kBNetBlocks * w2;
    auto* vc2 = reinterpret_cast<__nv_bfloat162*>(a.kv_v) + static_cast<Sz>(kw) * kBNetBlocks * w2;
    const __nv_bfloat162 k_cur = src2[w2 + h2 + lane];
    const __nv_bfloat162 v_cur = src2[2U * w2 + h2 + lane];
    kc2[static_cast<Sz>(a.step_s) * w2 + h2 + lane] = k_cur;
    vc2[static_cast<Sz>(a.step_s) * w2 + h2 + lane] = v_cur;

    float sc_val = -1.0e30F;
    float mx = -1.0e30F;
    for (int t = 0; t <= a.step_s; ++t) {
        const float2 kf = (t == a.step_s)
            ? __bfloat1622float2(k_cur)
            : __bfloat1622float2(kc2[static_cast<Sz>(t) * w2 + h2 + lane]);
        float dot = qf.x * kf.x + qf.y * kf.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            dot += __shfl_xor_sync(kFullMask, dot, s);
        }
        const float sc = dot * 0.125F;
        mx = fmaxf(mx, sc);
        if (lane == t) {
            sc_val = sc;
        }
    }
    const float e = (lane <= a.step_s) ? __expf(sc_val - mx) : 0.0F;
    float se = e;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        se += __shfl_xor_sync(kFullMask, se, s);
    }
    const float prob = (lane <= a.step_s) ? (e / fmaxf(se, 1.0e-30F)) : 0.0F;

    float o0 = 0.0F;
    float o1 = 0.0F;
    for (int t = 0; t <= a.step_s; ++t) {
        const float pt = __shfl_sync(kFullMask, prob, t);
        const float2 vf = (t == a.step_s)
            ? __bfloat1622float2(v_cur)
            : __bfloat1622float2(vc2[static_cast<Sz>(t) * w2 + h2 + lane]);
        o0 = fmaf(pt, vf.x, o0);
        o1 = fmaf(pt, vf.y, o1);
    }
    auto* op2 = reinterpret_cast<__nv_bfloat162*>(a.out) + static_cast<Sz>(kw) * w2;
    op2[h2 + lane] = __floats2bfloat162_rn(o0, o1);
}

// Fused CombineTok + Layer-0 RMSNorm for sampling (1 warp/row, uint4 vectorized, STACK: 0).
struct BNetCombineRmsArgs {
    const Bf16* cond = nullptr;  // [1 or K, D]
    const Bf16* ctx_proj = nullptr;  // [K, D]
    const Bf16* blk_pos_s = nullptr;  // [D]
    const Bf16* gamma = nullptr;  // [D]
    Bf16* tok_out = nullptr;  // [K, D]
    Bf16* norm_out = nullptr;  // [K, D]
    int rows = 0;
    int width = 0;
    float eps = 1.0e-6F;
    bool broadcast_cond = true;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_combine_rmsnorm_fwd_kernel(
    BNetCombineRmsArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= a.rows) {
        return;
    }
    const int n8 = a.width >> 3;
    const Sz cb = a.broadcast_cond ? 0U : static_cast<Sz>(row);
    const auto* c8 = reinterpret_cast<const uint4*>(a.cond + cb * static_cast<Sz>(a.width));
    const auto* p8 = reinterpret_cast<const uint4*>(
        a.ctx_proj + static_cast<Sz>(row) * static_cast<Sz>(a.width)
    );
    const auto* b8 = reinterpret_cast<const uint4*>(a.blk_pos_s);
    const auto* g8 = reinterpret_cast<const uint4*>(a.gamma);
    auto* t8 =
        reinterpret_cast<uint4*>(a.tok_out + static_cast<Sz>(row) * static_cast<Sz>(a.width));
    auto* y8 =
        reinterpret_cast<uint4*>(a.norm_out + static_cast<Sz>(row) * static_cast<Sz>(a.width));

    float ss = 0.0F;
    auto combine_u4 = [&](int idx) -> uint4 {
        const uint4 uc = c8[idx];
        const uint4 up = p8[idx];
        const uint4 ub = b8[idx];
        auto add_pair = [&](U32 pc, U32 pp, U32 pb) -> U32 {
            const float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pc));
            const float2 fp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pp));
            const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb));
            const float v0 = fc.x + fp.x + fb.x;
            const float v1 = fc.y + fp.y + fb.y;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            const __nv_bfloat162 o = __floats2bfloat162_rn(v0, v1);
            return *reinterpret_cast<const U32*>(&o);
        };
        const uint4 out = make_uint4(
            add_pair(uc.x, up.x, ub.x),
            add_pair(uc.y, up.y, ub.y),
            add_pair(uc.z, up.z, ub.z),
            add_pair(uc.w, up.w, ub.w)
        );
        t8[idx] = out;
        return out;
    };

    uint4 r0 = make_uint4(0U, 0U, 0U, 0U);
    uint4 r1 = make_uint4(0U, 0U, 0U, 0U);
    if (n8 <= 64) {
        if (lane < n8) {
            r0 = combine_u4(lane);
        }
        if (lane + 32 < n8) {
            r1 = combine_u4(lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            (void)combine_u4(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(kFullMask, ss, off);
    }
    const float rstd = rsqrtf(ss / static_cast<float>(a.width) + a.eps);
    auto norm_u4 = [&](uint4 ut, int idx) {
        const uint4 ug = g8[idx];
        auto scale_pair = [&](U32 pt, U32 pg) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const __nv_bfloat162 o = __floats2bfloat162_rn(ft.x * rstd * fg.x, ft.y * rstd * fg.y);
            return *reinterpret_cast<const U32*>(&o);
        };
        y8[idx] = make_uint4(
            scale_pair(ut.x, ug.x),
            scale_pair(ut.y, ug.y),
            scale_pair(ut.z, ug.z),
            scale_pair(ut.w, ug.w)
        );
    };
    if (n8 <= 64) {
        if (lane < n8) {
            norm_u4(r0, lane);
        }
        if (lane + 32 < n8) {
            norm_u4(r1, lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            norm_u4(t8[i], i);
        }
    }
}

// Fused Residual-Add + RMSNorm for sampling (1 warp/row, 4 warps/CTA, register-cached, STACK: 0).
struct BNetAddRmsArgs {
    Bf16* tok_io = nullptr;  // [K, D] updated in-place: tok += delta
    const Bf16* delta = nullptr;  // [K, D]
    const Bf16* gamma = nullptr;  // [D]
    Bf16* norm_out = nullptr;  // [K, D]
    int rows = 0;
    int width = 0;
    float eps = 1.0e-6F;
};

__global__ void __launch_bounds__(128, 6) v72_bnet_add_rmsnorm_fwd_kernel(BNetAddRmsArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= a.rows) {
        return;
    }
    const int n8 = a.width >> 3;
    const Sz off = static_cast<Sz>(row) * static_cast<Sz>(a.width);
    auto* t8 = reinterpret_cast<uint4*>(a.tok_io + off);
    const auto* d8 = reinterpret_cast<const uint4*>(a.delta + off);
    const auto* g8 = reinterpret_cast<const uint4*>(a.gamma);
    auto* y8 = reinterpret_cast<uint4*>(a.norm_out + off);

    float ss = 0.0F;
    auto add_u4 = [&](int idx) -> uint4 {
        const uint4 ut = t8[idx];
        const uint4 ud = d8[idx];
        auto add_pair = [&](U32 pt, U32 pd) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pd));
            const float v0 = ft.x + fd.x;
            const float v1 = ft.y + fd.y;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            const __nv_bfloat162 o = __floats2bfloat162_rn(v0, v1);
            return *reinterpret_cast<const U32*>(&o);
        };
        const uint4 out = make_uint4(
            add_pair(ut.x, ud.x),
            add_pair(ut.y, ud.y),
            add_pair(ut.z, ud.z),
            add_pair(ut.w, ud.w)
        );
        t8[idx] = out;
        return out;
    };

    uint4 r0 = make_uint4(0U, 0U, 0U, 0U);
    uint4 r1 = make_uint4(0U, 0U, 0U, 0U);
    if (n8 <= 64) {
        if (lane < n8) {
            r0 = add_u4(lane);
        }
        if (lane + 32 < n8) {
            r1 = add_u4(lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            (void)add_u4(i);
        }
    }
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        ss += __shfl_xor_sync(kFullMask, ss, off_s);
    }
    const float rstd = rsqrtf(ss / static_cast<float>(a.width) + a.eps);
    auto norm_u4 = [&](uint4 ut, int idx) {
        const uint4 ug = g8[idx];
        auto scale_pair = [&](U32 pt, U32 pg) -> U32 {
            const float2 ft = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pt));
            const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
            const __nv_bfloat162 o = __floats2bfloat162_rn(ft.x * rstd * fg.x, ft.y * rstd * fg.y);
            return *reinterpret_cast<const U32*>(&o);
        };
        y8[idx] = make_uint4(
            scale_pair(ut.x, ug.x),
            scale_pair(ut.y, ug.y),
            scale_pair(ut.z, ug.z),
            scale_pair(ut.w, ug.w)
        );
    };
    if (n8 <= 64) {
        if (lane < n8) {
            norm_u4(r0, lane);
        }
        if (lane + 32 < n8) {
            norm_u4(r1, lane + 32);
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            norm_u4(t8[i], i);
        }
    }
}

__global__ void __launch_bounds__(
    32,
    1
) v72_bnet_set_sample_params_kernel(U64* d_seed, float* d_inv_temp, U64 seed, float inv_temp) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_seed = seed;
        *d_inv_temp = inv_temp;
    }
}

// Capacity-weighted sequential cross-entropy loss & grad across all 12 blocks [B*12, 16]
// vs target_counts [B, 4, 37], matching the deployed sequential sampler's exact likelihood
// p_z(f) proportional to rem[z] * exp(l_z) (ZERO double-counting of remaining zone capacities!).
struct BNetLossArgs {
    const float* block_logits = nullptr;  // [B*12, 16]
    const float* bias_out = nullptr;  // [16]
    const float* sf_res_4x37 = nullptr;  // optional [B, 4, 37] Seat x Face residual
    const float* tgt_4x37 = nullptr;  // [B, 4, 37]
    const float* row_sums_4 = nullptr;  // [B, 4]
    float* d_block_logits = nullptr;  // [B*12, 16]
    float* d_bias_out_io = nullptr;  // [16]
    float* loss_out2 = nullptr;  // [2] {nll_sum, total_tiles}
    int batch = 0;
};

__global__ void __launch_bounds__(256, 4) v72_bnet_loss_bwd_kernel(BNetLossArgs a) {
    const int bs = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (bs >= a.batch * kBNetBlocks) {
        return;
    }
    const int b = bs / kBNetBlocks;
    const int s = bs - b * kBNetBlocks;
    const int f0 = bnet_block_start(s);
    const int fl = bnet_block_len(s);
    const float* lg = a.block_logits + static_cast<Sz>(bs) * 16U;
    float* dl = a.d_block_logits + static_cast<Sz>(bs) * 16U;
    const float* tgt = a.tgt_4x37 + static_cast<Sz>(b) * 148U;
    const float* rs =
        (a.row_sums_4 != nullptr) ? (a.row_sums_4 + static_cast<Sz>(b) * 4U) : nullptr;
    const float n_unseen = (rs != nullptr) ? fmaxf(rs[0] + rs[1] + rs[2] + rs[3], 1.0F) : 90.0F;
    const float inv_norm = 1.0F / (static_cast<float>(a.batch) * n_unseen);

    // Reconstruct exact remaining zone capacities entering block `s`.
    float rem0 = 1.0F;
    float rem1 = 1.0F;
    float rem2 = 1.0F;
    float rem3 = 1.0F;
    if (rs != nullptr) {
        float u0 = 0.0F;
        float u1 = 0.0F;
        float u2 = 0.0F;
        float u3 = 0.0F;
        for (int f = 0; f < f0; ++f) {
            u0 += tgt[0 * 37 + f];
            u1 += tgt[1 * 37 + f];
            u2 += tgt[2 * 37 + f];
            u3 += tgt[3 * 37 + f];
        }
        rem0 = fmaxf(0.0F, rs[0] - u0);
        rem1 = fmaxf(0.0F, rs[1] - u1);
        rem2 = fmaxf(0.0F, rs[2] - u2);
        rem3 = fmaxf(0.0F, rs[3] - u3);
    }

    float nll = 0.0F;
    float tiles = 0.0F;
    for (int i = 0; i < 4; ++i) {
        if (i >= fl) {
            for (int z = 0; z < 4; ++z) {
                dl[i * 4 + z] = 0.0F;
            }
            continue;
        }
        const int f = f0 + i;
        const float t0 = tgt[0 * 37 + f];
        const float t1 = tgt[1 * 37 + f];
        const float t2 = tgt[2 * 37 + f];
        const float t3 = tgt[3 * 37 + f];
        const float col_sum = t0 + t1 + t2 + t3;
        if (col_sum <= 0.0F) {
            dl[i * 4 + 0] = dl[i * 4 + 1] = dl[i * 4 + 2] = dl[i * 4 + 3] = 0.0F;
            continue;
        }
        const bool a0 = (rs == nullptr) || (rem0 > 0.5F);
        const bool a1 = (rs == nullptr) || (rem1 > 0.5F);
        const bool a2 = (rs == nullptr) || (rem2 > 0.5F);
        const bool a3 = (rs == nullptr) || (rem3 > 0.5F);
        const float* sfr =
            (a.sf_res_4x37 != nullptr) ? (a.sf_res_4x37 + static_cast<Sz>(b) * 148U) : nullptr;
        const float l0 = lg[i * 4 + 0] + a.bias_out[i * 4 + 0] +
            (sfr != nullptr ? sfr[0 * 37 + f] : 0.0F) + (rs != nullptr && a0 ? logf(rem0) : 0.0F);
        const float l1 = lg[i * 4 + 1] + a.bias_out[i * 4 + 1] +
            (sfr != nullptr ? sfr[1 * 37 + f] : 0.0F) + (rs != nullptr && a1 ? logf(rem1) : 0.0F);
        const float l2 = lg[i * 4 + 2] + a.bias_out[i * 4 + 2] +
            (sfr != nullptr ? sfr[2 * 37 + f] : 0.0F) + (rs != nullptr && a2 ? logf(rem2) : 0.0F);
        const float l3 = lg[i * 4 + 3] + a.bias_out[i * 4 + 3] +
            (sfr != nullptr ? sfr[3 * 37 + f] : 0.0F) + (rs != nullptr && a3 ? logf(rem3) : 0.0F);
        float mx = -1.0e30F;
        if (a0)
            mx = fmaxf(mx, l0);
        if (a1)
            mx = fmaxf(mx, l1);
        if (a2)
            mx = fmaxf(mx, l2);
        if (a3)
            mx = fmaxf(mx, l3);
        const float e0 = a0 ? expf(l0 - mx) : 0.0F;
        const float e1 = a1 ? expf(l1 - mx) : 0.0F;
        const float e2 = a2 ? expf(l2 - mx) : 0.0F;
        const float e3 = a3 ? expf(l3 - mx) : 0.0F;
        const float sm = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        const float inv_sm = 1.0F / sm;
        const float lz = mx + logf(sm);
        if (t0 > 0.0F && a0)
            nll += -t0 * (l0 - lz);
        if (t1 > 0.0F && a1)
            nll += -t1 * (l1 - lz);
        if (t2 > 0.0F && a2)
            nll += -t2 * (l2 - lz);
        if (t3 > 0.0F && a3)
            nll += -t3 * (l3 - lz);
        tiles += col_sum;
        const float g0 = a0 ? ((col_sum * e0 * inv_sm - t0) * inv_norm) : 0.0F;
        const float g1 = a1 ? ((col_sum * e1 * inv_sm - t1) * inv_norm) : 0.0F;
        const float g2 = a2 ? ((col_sum * e2 * inv_sm - t2) * inv_norm) : 0.0F;
        const float g3 = a3 ? ((col_sum * e3 * inv_sm - t3) * inv_norm) : 0.0F;
        dl[i * 4 + 0] = g0;
        dl[i * 4 + 1] = g1;
        dl[i * 4 + 2] = g2;
        dl[i * 4 + 3] = g3;
        atomicAdd(a.d_bias_out_io + i * 4 + 0, g0);
        atomicAdd(a.d_bias_out_io + i * 4 + 1, g1);
        atomicAdd(a.d_bias_out_io + i * 4 + 2, g2);
        atomicAdd(a.d_bias_out_io + i * 4 + 3, g3);
        if (rs != nullptr) {
            rem0 = fmaxf(0.0F, rem0 - t0);
            rem1 = fmaxf(0.0F, rem1 - t1);
            rem2 = fmaxf(0.0F, rem2 - t2);
            rem3 = fmaxf(0.0F, rem3 - t3);
        }
    }
    if (a.loss_out2 != nullptr && tiles > 0.0F) {
        atomicAdd(&a.loss_out2[0], nll);
        atomicAdd(&a.loss_out2[1], tiles);
    }
}

// Conservation-Exact Sampling Kernel for block `step_s` (1 thread per world, STACK: 0).
// Enforces mathematically:
//   - sum_z world[z, f] == col_sum[f] (exact TileConserved + aka5 caps + SameInfoset)
//   - sum_f world[z, f] == row_sum[z] (exact hand_size for Opp1, Opp2, Opp3, WallBag)
//   - respects optional `forbid_4x37` whenever a non-forbidden zone has remaining capacity > 0.
struct BNetSampleStepArgs {
    const float* step_logits16 = nullptr;  // [K, 16]
    const float* bias_out = nullptr;  // [16]
    const float* sf_res_4x37 = nullptr;  // optional [1 or K, 4, 37] Seat x Face residual
    const float* col_sums_37 = nullptr;  // [1 or K, 37]
    const std::uint8_t* forbid_4x37_opt = nullptr;  // [1 or K, 4, 37]
    Bf16* step_ctx_bf16 = nullptr;  // [K, 152] updated directly in-place (zero pack kernel!)
    float* sample_rem_row = nullptr;  // [K, 4]
    std::uint8_t* worlds_out = nullptr;  // [K, 4, 37]
    const float* d_inv_temp = nullptr;  // [1] dynamic 1/T (CUDA Graph invariant)
    const U64* d_rng_seed = nullptr;  // [1] dynamic RNG seed (CUDA Graph invariant)
    int num_worlds = 0;
    int step_s = 0;
    bool broadcast_state = true;
};

__global__ void __launch_bounds__(32, 4) v72_bnet_sample_block_kernel(BNetSampleStepArgs a) {
    const int kw = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    const Sz sb = a.broadcast_state ? 0U : static_cast<Sz>(kw);
    const float* cs = a.col_sums_37 + sb * 37U;
    const std::uint8_t* fb =
        (a.forbid_4x37_opt != nullptr) ? (a.forbid_4x37_opt + sb * 148U) : nullptr;
    const float* lg = a.step_logits16 + static_cast<Sz>(kw) * 16U;
    Bf16* ctx = a.step_ctx_bf16 + static_cast<Sz>(kw) * 152U;
    float* rem = a.sample_rem_row + static_cast<Sz>(kw) * 4U;
    std::uint8_t* wout = a.worlds_out + static_cast<Sz>(kw) * 148U;

    const int f0 = bnet_block_start(a.step_s);
    const int fl = bnet_block_len(a.step_s);
    const float inv_temp = *a.d_inv_temp;
    float r0 = rem[0];
    float r1 = rem[1];
    float r2 = rem[2];
    float r3 = rem[3];
    U64 st = bnet_sm64(
        bnet_sm64(*a.d_rng_seed) ^ bnet_sm64(static_cast<U64>(kw) * 0x9E3779B97F4A7C15ULL) ^
        bnet_sm64(static_cast<U64>(a.step_s) * 0xD6E8FEB86659FD93ULL)
    );

    const float* sfr = (a.sf_res_4x37 != nullptr) ? (a.sf_res_4x37 + sb * 148U) : nullptr;
    for (int i = 0; i < fl; ++i) {
        const int f = f0 + i;
        const int copies = static_cast<int>(cs[f] + 0.5F);
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        const float l0 =
            (lg[i * 4 + 0] + a.bias_out[i * 4 + 0] + (sfr != nullptr ? sfr[0 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l1 =
            (lg[i * 4 + 1] + a.bias_out[i * 4 + 1] + (sfr != nullptr ? sfr[1 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l2 =
            (lg[i * 4 + 2] + a.bias_out[i * 4 + 2] + (sfr != nullptr ? sfr[2 * 37 + f] : 0.0F)) *
            inv_temp;
        const float l3 =
            (lg[i * 4 + 3] + a.bias_out[i * 4 + 3] + (sfr != nullptr ? sfr[3 * 37 + f] : 0.0F)) *
            inv_temp;
        const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = __expf(l0 - mx);
        const float e1 = __expf(l1 - mx);
        const float e2 = __expf(l2 - mx);
        const float e3 = __expf(l3 - mx);
        const bool ok0 = (fb == nullptr || fb[0 * 37 + f] == 0U);
        const bool ok1 = (fb == nullptr || fb[1 * 37 + f] == 0U);
        const bool ok2 = (fb == nullptr || fb[2 * 37 + f] == 0U);
        const bool ok3 = (fb == nullptr || fb[3 * 37 + f] == 0U);

        // When hard forbid mask is active, precompute remaining non-forbidden supply across
        // strictly later faces (f+1..36) for all 14 non-empty proper subsets S of {0,1,2,3}.
        // By Hall's Marriage / Gale-Ryser theorem, a feasible conservation-exact assignment of
        // remaining tiles exists iff sum_{z in S} rem_cap[z] <= supply(S) for all 14 subsets S.
        // Stored as 14 scalar registers (zero local arrays -> STACK: 0 guaranteed).
        int fut1 = 0, fut2 = 0, fut3 = 0, fut4 = 0, fut5 = 0, fut6 = 0, fut7 = 0;
        int fut8 = 0, fut9 = 0, fut10 = 0, fut11 = 0, fut12 = 0, fut13 = 0, fut14 = 0;
        if (fb != nullptr && copies > 0) {
            for (int ff = f + 1; ff < 37; ++ff) {
                const int cf = static_cast<int>(cs[ff] + 0.5F);
                if (cf <= 0) {
                    continue;
                }
                const int am = ((fb[0 * 37 + ff] == 0U) ? 1 : 0) |
                    ((fb[1 * 37 + ff] == 0U) ? 2 : 0) | ((fb[2 * 37 + ff] == 0U) ? 4 : 0) |
                    ((fb[3 * 37 + ff] == 0U) ? 8 : 0);
                if ((am & 1) != 0)
                    fut1 += cf;
                if ((am & 2) != 0)
                    fut2 += cf;
                if ((am & 3) != 0)
                    fut3 += cf;
                if ((am & 4) != 0)
                    fut4 += cf;
                if ((am & 5) != 0)
                    fut5 += cf;
                if ((am & 6) != 0)
                    fut6 += cf;
                if ((am & 7) != 0)
                    fut7 += cf;
                if ((am & 8) != 0)
                    fut8 += cf;
                if ((am & 9) != 0)
                    fut9 += cf;
                if ((am & 10) != 0)
                    fut10 += cf;
                if ((am & 11) != 0)
                    fut11 += cf;
                if ((am & 12) != 0)
                    fut12 += cf;
                if ((am & 13) != 0)
                    fut13 += cf;
                if ((am & 14) != 0)
                    fut14 += cf;
            }
        }

        const int cur_am = (ok0 ? 1 : 0) | (ok1 ? 2 : 0) | (ok2 ? 4 : 0) | (ok3 ? 8 : 0);
        for (int cp = 0; cp < copies; ++cp) {
            const int rem_cp = copies - 1 - cp;
            float w0 = (r0 > 0.5F && ok0) ? (r0 * e0) : 0.0F;
            float w1 = (r1 > 0.5F && ok1) ? (r1 * e1) : 0.0F;
            float w2 = (r2 > 0.5F && ok2) ? (r2 * e2) : 0.0F;
            float w3 = (r3 > 0.5F && ok3) ? (r3 * e3) : 0.0F;
            // Exact 14-subset Hall marriage lookahead (necessary and sufficient for 4 zones):
            // any tight subset S with cap(S) > sup(S) forces this copy into S.
            if (fb != nullptr) {
                const int rc0 = static_cast<int>(r0 + 0.5F);
                const int rc1 = static_cast<int>(r1 + 0.5F);
                const int rc2 = static_cast<int>(r2 + 0.5F);
                const int rc3 = static_cast<int>(r3 + 0.5F);
                int hall_m = cur_am &
                    ((rc0 > 0 ? 1 : 0) | (rc1 > 0 ? 2 : 0) | (rc2 > 0 ? 4 : 0) | (rc3 > 0 ? 8 : 0));
                auto tight = [&](int sm, int cap_s, int fut_s) {
                    const int sup_s = fut_s + (((cur_am & sm) != 0) ? rem_cp : 0);
                    if (cap_s > sup_s) {
                        hall_m &= sm;
                    }
                };
                tight(1, rc0, fut1);
                tight(2, rc1, fut2);
                tight(3, rc0 + rc1, fut3);
                tight(4, rc2, fut4);
                tight(5, rc0 + rc2, fut5);
                tight(6, rc1 + rc2, fut6);
                tight(7, rc0 + rc1 + rc2, fut7);
                tight(8, rc3, fut8);
                tight(9, rc0 + rc3, fut9);
                tight(10, rc1 + rc3, fut10);
                tight(11, rc0 + rc1 + rc3, fut11);
                tight(12, rc2 + rc3, fut12);
                tight(13, rc0 + rc2 + rc3, fut13);
                tight(14, rc1 + rc2 + rc3, fut14);
                if (hall_m != 0) {
                    if ((hall_m & 1) == 0)
                        w0 = 0.0F;
                    if ((hall_m & 2) == 0)
                        w1 = 0.0F;
                    if ((hall_m & 4) == 0)
                        w2 = 0.0F;
                    if ((hall_m & 8) == 0)
                        w3 = 0.0F;
                }
            }
            float tot = w0 + w1 + w2 + w3;
            bool relaxed = false;
            if (tot <= 0.0F) {
                // Only if mathematically infeasible under the forbid mask: fallback to capacity.
                relaxed = true;
                w0 = (r0 > 0.5F) ? (r0 * e0) : 0.0F;
                w1 = (r1 > 0.5F) ? (r1 * e1) : 0.0F;
                w2 = (r2 > 0.5F) ? (r2 * e2) : 0.0F;
                w3 = (r3 > 0.5F) ? (r3 * e3) : 0.0F;
                tot = w0 + w1 + w2 + w3;
            }
            st = bnet_sm64(st);
            const float u = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F) * tot;
            int picked = 3;
            if (u < w0) {
                picked = 0;
            } else if (u < w0 + w1) {
                picked = 1;
            } else if (u < w0 + w1 + w2) {
                picked = 2;
            } else if (w3 > 0.0F) {
                picked = 3;
            } else if (w2 > 0.0F) {
                picked = 2;
            } else if (w1 > 0.0F) {
                picked = 1;
            } else if (w0 > 0.0F) {
                picked = 0;
            } else if (r3 > 0.5F && (ok3 || relaxed)) {
                picked = 3;
            } else if (r2 > 0.5F && (ok2 || relaxed)) {
                picked = 2;
            } else if (r1 > 0.5F && (ok1 || relaxed)) {
                picked = 1;
            } else {
                picked = 0;
            }
            if (picked == 0) {
                ++c0;
                r0 -= 1.0F;
            } else if (picked == 1) {
                ++c1;
                r1 -= 1.0F;
            } else if (picked == 2) {
                ++c2;
                r2 -= 1.0F;
            } else {
                ++c3;
                r3 -= 1.0F;
            }
        }
        wout[0 * 37 + f] = static_cast<std::uint8_t>(c0);
        wout[1 * 37 + f] = static_cast<std::uint8_t>(c1);
        wout[2 * 37 + f] = static_cast<std::uint8_t>(c2);
        wout[3 * 37 + f] = static_cast<std::uint8_t>(c3);
        if (a.step_s + 1 < kBNetBlocks) {
            ctx[0 * 37 + f] = __float2bfloat16(static_cast<float>(c0) * 0.25F);
            ctx[1 * 37 + f] = __float2bfloat16(static_cast<float>(c1) * 0.25F);
            ctx[2 * 37 + f] = __float2bfloat16(static_cast<float>(c2) * 0.25F);
            ctx[3 * 37 + f] = __float2bfloat16(static_cast<float>(c3) * 0.25F);
        }
    }
    if (a.step_s + 1 < kBNetBlocks) {
        rem[0] = r0;
        rem[1] = r1;
        rem[2] = r2;
        rem[3] = r3;
        ctx[148] = __float2bfloat16(r0 * kBNetInvMaxRem);
        ctx[149] = __float2bfloat16(r1 * kBNetInvMaxRem);
        ctx[150] = __float2bfloat16(r2 * kBNetInvMaxRem);
        ctx[151] = __float2bfloat16(r3 * kBNetInvMaxRem);
    }
}

__global__ void __launch_bounds__(256, 4) v72_bnet_init_sample_ctx_kernel(
    const float* row_sums_4,
    float* sample_rem_row,
    Bf16* step_ctx_bf16,
    int num_worlds,
    bool broadcast_state
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(num_worlds) * 152U;
    if (idx >= total) {
        return;
    }
    const Sz kw = idx / 152U;
    const Sz c = idx - kw * 152U;
    if (c < 148U) {
        step_ctx_bf16[idx] = __float2bfloat16(0.0F);
    } else {
        const Sz z = c - 148U;
        const Sz sb = broadcast_state ? 0U : kw;
        const float r = row_sums_4[sb * 4U + z];
        sample_rem_row[kw * 4U + z] = r;
        step_ctx_bf16[idx] = __float2bfloat16(r * kBNetInvMaxRem);
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bnet_blk_pos_bwd_kernel(const Bf16* d_x0, float* d_blk_pos_io, int batch, int width) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(kBNetBlocks) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const Sz w = static_cast<Sz>(width);
    const Sz s = idx / w;
    const Sz c = idx - s * w;
    float acc = 0.0F;
    for (int b = 0; b < batch; ++b) {
        acc += __bfloat162float(d_x0[(static_cast<Sz>(b) * kBNetBlocks + s) * w + c]);
    }
    d_blk_pos_io[idx] += acc;
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bnet_sum_blocks_bwd_kernel(const Bf16* d_x0, Bf16* d_cond_out, int batch, int width) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(width);
    if (idx >= total) {
        return;
    }
    const Sz w = static_cast<Sz>(width);
    const Sz b = idx / w;
    const Sz c = idx - b * w;
    float acc = 0.0F;
    for (int s = 0; s < kBNetBlocks; ++s) {
        acc += __bfloat162float(d_x0[(b * kBNetBlocks + static_cast<Sz>(s)) * w + c]);
    }
    d_cond_out[idx] = __float2bfloat16(acc);
}

// Compact cuBLAS BF16 GEMM helpers (row-major: Y[M,N] = X[M,K] @ W[N,K]^T)
void gemm_fwd(cublasHandle_t h, int M, int N, int K, const Bf16* X, const Bf16* W, Bf16* Y) {
    const float alpha = 1.0F, beta = 0.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            X,
            CUDA_R_16BF,
            K,
            &beta,
            Y,
            CUDA_R_16BF,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_fwd"
    );
}

void gemm_fwd_f32(cublasHandle_t h, int M, int N, int K, const Bf16* X, const Bf16* W, float* Y) {
    const float alpha = 1.0F, beta = 0.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            X,
            CUDA_R_16BF,
            K,
            &beta,
            Y,
            CUDA_R_32F,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_fwd_f32"
    );
}

void gemm_dx(
    cublasHandle_t h,
    int M,
    int N,
    int K,
    const Bf16* dY,
    const Bf16* W,
    Bf16* dX,
    float beta = 0.0F
) {
    const float alpha = 1.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            K,
            M,
            N,
            &alpha,
            W,
            CUDA_R_16BF,
            K,
            dY,
            CUDA_R_16BF,
            N,
            &beta,
            dX,
            CUDA_R_16BF,
            K,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_dx"
    );
}

void gemm_dw_accum(
    cublasHandle_t h,
    int M,
    int N,
    int K,
    const Bf16* dY,
    const Bf16* X,
    float* dW
) {
    const float alpha = 1.0F, beta = 1.0F;
    ck_b(
        cublasGemmEx(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            K,
            N,
            M,
            &alpha,
            X,
            CUDA_R_16BF,
            K,
            dY,
            CUDA_R_16BF,
            N,
            &beta,
            dW,
            CUDA_R_32F,
            K,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "bnet gemm_dw"
    );
}

constexpr int kBNetMaxDepth = 6;

struct BNetCublasStreamGuard {
    cublasHandle_t handle = nullptr;
    cudaStream_t restore_stream = nullptr;
    bool armed = false;

    BNetCublasStreamGuard(
        cublasHandle_t h,
        cudaStream_t cap_stream,
        cudaStream_t orig_stream,
        const char* msg
    )
        : handle(h), restore_stream(orig_stream) {
        ck_b(cublasSetStream(handle, cap_stream), msg);
        armed = true;
    }

    BNetCublasStreamGuard(const BNetCublasStreamGuard&) = delete;
    BNetCublasStreamGuard& operator=(const BNetCublasStreamGuard&) = delete;

    void restore(const char* msg) {
        if (armed) {
            armed = false;
            ck_b(cublasSetStream(handle, restore_stream), msg);
        }
    }

    ~BNetCublasStreamGuard() {
        if (armed) {
            (void)cublasSetStream(handle, restore_stream);
        }
    }
};

struct BNetGraphGuard {
    cudaGraph_t graph = nullptr;

    BNetGraphGuard() = default;
    BNetGraphGuard(const BNetGraphGuard&) = delete;
    BNetGraphGuard& operator=(const BNetGraphGuard&) = delete;

    ~BNetGraphGuard() {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }
};

struct BNetCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    BNetCaptureGuard(cudaStream_t s, const char* msg) : stream(s) {
        ck_c(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), msg);
        active = true;
    }

    BNetCaptureGuard(const BNetCaptureGuard&) = delete;
    BNetCaptureGuard& operator=(const BNetCaptureGuard&) = delete;

    cudaGraph_t end(const char* msg) {
        cudaGraph_t g = nullptr;
        active = false;
        ck_c(cudaStreamEndCapture(stream, &g), msg);
        return g;
    }

    ~BNetCaptureGuard() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(stream, &abandoned) == cudaSuccess && abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
    }
};

void validate_bnet_config(const BNetV72Config& c) {
    if (c.depth < 1 || c.depth > kBNetMaxDepth) {
        throw std::invalid_argument(
            "BNetV72Config depth must be in [1, 6], got " + std::to_string(c.depth)
        );
    }
}

}  // namespace

void BNetV72Params::allocate_and_init(const BNetV72Config& c, U64 seed) {
    validate_bnet_config(c);
    free_all();
    cfg = c;
    const Sz D = static_cast<Sz>(c.width);
    const Sz F = static_cast<Sz>(c.swiglu_ff);
    Sz cur = 0U;
    auto add = [&](Sz n) {
        cur = align_up(cur, kAlign);
        const Sz off = cur;
        cur += n;
        return off;
    };
    o_enc_proj = add(D * static_cast<Sz>(c.enc_width));
    o_ctx_proj = add(D * 152U);
    o_blk_pos = add(static_cast<Sz>(kBNetBlocks) * D);
    for (int l = 0; l < c.depth; ++l) {
        o_ln1_g[l] = add(D);
        o_wqkv[l] = add(3U * D * D);
        o_wo[l] = add(D * D);
        o_ln2_g[l] = add(D);
        o_wup[l] = add(2U * F * D);
        o_wdown[l] = add(D * F);
    }
    o_lnf_g = add(D);
    o_wout = add(16U * D);
    o_bout = add(16U);
    o_sf_ws = add(static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width));
    o_sf_wt = add(static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width));
    o_sf_bred = add(8U);
    total_numel = align_up(cur, kAlign);

    ck_c(cudaMalloc(&master_f32, total_numel * 4U), "bnet f32");
    ck_c(cudaMalloc(&weight_bf16, total_numel * 2U), "bnet bf16");
    ck_c(cudaMalloc(&grad_f32, total_numel * 4U), "bnet grad");
    ck_c(cudaMalloc(&adam_m, total_numel * 4U), "bnet m");
    ck_c(cudaMalloc(&adam_v, total_numel * 4U), "bnet v");
    ck_c(cudaMalloc(&d_gnorm_sq4, 4U * 4U), "bnet gn");
    ck_c(cudaMalloc(&d_nonfinite, 4U), "bnet nf");
    ck_c(cudaMemset(grad_f32, 0, total_numel * 4U), "bnet zgrad");
    ck_c(cudaMemset(adam_m, 0, total_numel * 4U), "bnet zm");
    ck_c(cudaMemset(adam_v, 0, total_numel * 4U), "bnet zv");

    std::vector<float> h(total_numel, 0.0F);
    std::mt19937_64 rng(seed);
    auto fill_n = [&](Sz off, Sz n, float sd) {
        std::normal_distribution<float> nd(0.0F, sd);
        for (Sz i = 0U; i < n; ++i) {
            h[off + i] = nd(rng);
        }
    };
    const float rs = 1.0F / std::sqrt(2.0F * static_cast<float>(c.depth));
    fill_n(
        o_enc_proj,
        D * static_cast<Sz>(c.enc_width),
        1.0F / std::sqrt(static_cast<float>(c.enc_width))
    );
    fill_n(o_ctx_proj, D * 152U, 1.0F / std::sqrt(152.0F));
    fill_n(o_blk_pos, static_cast<Sz>(kBNetBlocks) * D, 0.02F);
    for (int l = 0; l < c.depth; ++l) {
        std::fill_n(h.data() + o_ln1_g[l], D, 1.0F);
        std::fill_n(h.data() + o_ln2_g[l], D, 1.0F);
        fill_n(o_wqkv[l], 3U * D * D, 1.0F / std::sqrt(static_cast<float>(D)));
        fill_n(o_wo[l], D * D, rs / std::sqrt(static_cast<float>(D)));
        fill_n(o_wup[l], 2U * F * D, 1.0F / std::sqrt(static_cast<float>(D)));
        fill_n(o_wdown[l], D * F, rs / std::sqrt(static_cast<float>(F)));
    }
    std::fill_n(h.data() + o_lnf_g, D, 1.0F);
    fill_n(o_wout, 16U * D, 1.0F / std::sqrt(static_cast<float>(D)));
    if (c.enable_seat_face_res) {
        const float sf_sd = 0.5F / std::sqrt(static_cast<float>(c.enc_width));
        fill_n(o_sf_ws, static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width), sf_sd);
        fill_n(o_sf_wt, static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(c.enc_width), sf_sd);
    }

    ck_c(cudaMemcpy(master_f32, h.data(), total_numel * 4U, cudaMemcpyHostToDevice), "bnet h2d");
    sync_bf16(nullptr);
    ck_c(cudaDeviceSynchronize(), "bnet init sync");
}

void BNetV72Params::free_all() noexcept {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(master_f32);
    fr(weight_bf16);
    fr(grad_f32);
    fr(adam_m);
    fr(adam_v);
    fr(d_gnorm_sq4);
    fr(d_nonfinite);
    total_numel = 0U;
}

void BNetV72Params::zero_grad(cudaStream_t stream) {
    ck_c(cudaMemsetAsync(grad_f32, 0, total_numel * 4U, stream), "bnet zero_grad");
}

void BNetV72Params::sync_bf16(cudaStream_t stream) {
    launch_v72_f32_to_bf16(master_f32, weight_bf16, total_numel, stream);
}

namespace {

struct BNetSlice {
    std::string name;
    Sz offset = 0U;
    Sz numel = 0U;
    bool optional = false;
};

std::vector<BNetSlice> bnet_slices(const BNetV72Params& p) {
    const Sz D = static_cast<Sz>(p.cfg.width);
    const Sz F = static_cast<Sz>(p.cfg.swiglu_ff);
    std::vector<BNetSlice> out;
    out.push_back({"bnet.enc_proj", p.o_enc_proj, D * static_cast<Sz>(p.cfg.enc_width), false});
    out.push_back({"bnet.ctx_proj", p.o_ctx_proj, D * 152U, false});
    out.push_back({"bnet.blk_pos", p.o_blk_pos, static_cast<Sz>(kBNetBlocks) * D, false});
    for (int l = 0; l < p.cfg.depth; ++l) {
        const std::string pre = "bnet.l" + std::to_string(l) + ".";
        out.push_back({pre + "ln1_g", p.o_ln1_g[l], D, false});
        out.push_back({pre + "wqkv", p.o_wqkv[l], 3U * D * D, false});
        out.push_back({pre + "wo", p.o_wo[l], D * D, false});
        out.push_back({pre + "ln2_g", p.o_ln2_g[l], D, false});
        out.push_back({pre + "wup", p.o_wup[l], 2U * F * D, false});
        out.push_back({pre + "wdown", p.o_wdown[l], D * F, false});
    }
    out.push_back({"bnet.lnf_g", p.o_lnf_g, D, false});
    out.push_back({"bnet.wout", p.o_wout, 16U * D, false});
    out.push_back({"bnet.bout", p.o_bout, 16U, false});
    out.push_back(
        {"bnet.sf_ws",
         p.o_sf_ws,
         static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(p.cfg.enc_width),
         true}
    );
    out.push_back(
        {"bnet.sf_wt",
         p.o_sf_wt,
         static_cast<Sz>(kBNetSfRank) * static_cast<Sz>(p.cfg.enc_width),
         true}
    );
    out.push_back({"bnet.sf_bred", p.o_sf_bred, 8U, true});
    return out;
}

struct BNetPosixFdGuard {
    int fd = -1;

    explicit BNetPosixFdGuard(int f) noexcept : fd(f) {}

    ~BNetPosixFdGuard() noexcept {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
        }
    }

    BNetPosixFdGuard(const BNetPosixFdGuard&) = delete;
    BNetPosixFdGuard& operator=(const BNetPosixFdGuard&) = delete;
};

void bnet_posix_write_all(int fd, const void* data, Sz bytes, const std::string& path) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    Sz written = 0U;
    while (written < bytes) {
        const ssize_t n = ::write(fd, p + written, bytes - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "bnet save_safetensors: write failed on " + path + ": " + std::strerror(errno)
            );
        }
        if (n == 0) {
            throw std::runtime_error("bnet save_safetensors: short write on " + path);
        }
        written += static_cast<Sz>(n);
    }
}

}  // namespace

void BNetV72Params::save_safetensors(const std::string& path) const {
    std::vector<float> h(total_numel);
    ck_c(
        cudaMemcpy(h.data(), master_f32, total_numel * sizeof(float), cudaMemcpyDeviceToHost),
        "bnet save d2h"
    );
    const auto sl = bnet_slices(*this);
    for (const auto& s : sl) {
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "bnet save_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k)
                );
            }
        }
    }
    std::ostringstream hdr;
    hdr << "{";
    Sz bo = 0U;
    for (Sz i = 0U; i < sl.size(); ++i) {
        const Sz nb = sl[i].numel * sizeof(float);
        if (i > 0U) {
            hdr << ",";
        }
        hdr << "\"" << sl[i].name << "\":{\"dtype\":\"F32\",\"shape\":[" << sl[i].numel
            << "],\"data_offsets\":[" << bo << "," << (bo + nb) << "]}";
        bo += nb;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() % 8U) != 0U) {
        hs.push_back(' ');
    }
    const U64 hlen = static_cast<U64>(hs.size());
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    BNetPosixFdGuard guard(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (guard.fd < 0) {
        throw std::runtime_error(
            "bnet save_safetensors: open failed: " + tmp_path + ": " + std::strerror(errno)
        );
    }
    try {
        bnet_posix_write_all(guard.fd, &hlen, 8U, tmp_path);
        bnet_posix_write_all(guard.fd, hs.data(), hs.size(), tmp_path);
        for (const auto& s : sl) {
            bnet_posix_write_all(guard.fd, h.data() + s.offset, s.numel * sizeof(float), tmp_path);
        }
        if (::fsync(guard.fd) != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: fsync failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        const int close_rc = ::close(guard.fd);
        guard.fd = -1;
        if (close_rc != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: close failed on " + tmp_path + ": " + std::strerror(errno)
            );
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            throw std::runtime_error(
                "bnet save_safetensors: atomic rename failed " + tmp_path + " -> " + path + ": " +
                std::strerror(errno)
            );
        }
    } catch (...) {
        if (guard.fd >= 0) {
            static_cast<void>(::close(guard.fd));
            guard.fd = -1;
        }
        static_cast<void>(::unlink(tmp_path.c_str()));
        throw;
    }
}

void BNetV72Params::load_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("bnet load_safetensors: cannot open: " + path);
    }
    U64 hlen = 0ULL;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in.good() || hlen == 0ULL || hlen > (16ULL << 20U)) {
        throw std::runtime_error("bnet load_safetensors: bad header len");
    }
    std::string hs(static_cast<Sz>(hlen), '\0');
    in.read(hs.data(), static_cast<std::streamsize>(hlen));
    if (!in.good()) {
        throw std::runtime_error("bnet load_safetensors: truncated header in " + path);
    }
    const std::streamoff base = static_cast<std::streamoff>(8ULL + hlen);
    in.seekg(0, std::ios::end);
    const std::streamoff file_end = in.tellg();
    const Sz payload_bytes = (file_end >= base) ? static_cast<Sz>(file_end - base) : 0U;

    std::vector<float> h(total_numel, 0.0F);
    for (const auto& s : bnet_slices(*this)) {
        const std::string key = "\"" + s.name + "\":";
        const Sz pos = hs.find(key);
        if (pos == std::string::npos) {
            if (s.optional) {
                continue;
            }
            throw std::runtime_error("bnet load_safetensors: missing " + s.name);
        }
        const Sz op = hs.find("\"data_offsets\":[", pos);
        if (op == std::string::npos) {
            throw std::runtime_error("bnet load_safetensors: malformed " + s.name);
        }
        const Sz lb = op + 16U;
        const Sz cm = hs.find(',', lb);
        if (cm == std::string::npos || cm <= lb) {
            throw std::runtime_error("bnet load_safetensors: malformed offsets on " + s.name);
        }
        const Sz rb = hs.find(']', cm);
        if (rb == std::string::npos || rb <= cm + 1U) {
            throw std::runtime_error("bnet load_safetensors: malformed offsets on " + s.name);
        }
        const Sz b0 = std::stoull(hs.substr(lb, cm - lb));
        const Sz b1 = std::stoull(hs.substr(cm + 1U, rb - cm - 1U));
        if (b1 < b0 || (b1 - b0) != s.numel * sizeof(float) || b1 > payload_bytes) {
            throw std::runtime_error("bnet load_safetensors: size mismatch on " + s.name);
        }
        in.seekg(base + static_cast<std::streamoff>(b0), std::ios::beg);
        in.read(
            reinterpret_cast<char*>(h.data() + s.offset),
            static_cast<std::streamsize>(s.numel * sizeof(float))
        );
        if (!in.good()) {
            throw std::runtime_error("bnet load_safetensors: truncated data on " + s.name);
        }
        for (Sz k = 0U; k < s.numel; ++k) {
            if (!std::isfinite(h[s.offset + k])) {
                throw std::runtime_error(
                    "bnet load_safetensors: non-finite value in tensor " + s.name + " at index " +
                    std::to_string(k) + " in " + path
                );
            }
        }
    }
    ck_c(
        cudaMemcpy(master_f32, h.data(), total_numel * sizeof(float), cudaMemcpyHostToDevice),
        "bnet load h2d"
    );
    sync_bf16(nullptr);
    ck_c(cudaDeviceSynchronize(), "bnet load sync");
}

void BNetV72Workspace::allocate(const BNetV72Config& c, int max_b) {
    validate_bnet_config(c);
    free_all();
    cfg = c;
    max_batch = max_b;
    ck_b(cublasCreate(&cublas), "bnet cublasCreate");
    const Sz B = static_cast<Sz>(max_b);
    const Sz R = B * static_cast<Sz>(kBNetBlocks);
    const Sz D = static_cast<Sz>(c.width);
    const Sz F = static_cast<Sz>(c.swiglu_ff);
    const Sz H = static_cast<Sz>(c.heads);

    Sz bytes = 0U;
    auto res = [&](Sz elems, Sz esz) {
        bytes = align_up(bytes, 128U);
        const Sz off = bytes;
        bytes += elems * esz;
        return off;
    };
    const Sz o_em = res(B * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_cd = res(B * D, 2U);
    const Sz o_ci = res(R * 152U, 2U);
    Sz o_xb[7]{}, o_l1[6]{}, o_l1r[6]{}, o_qkv[6]{}, o_ao[6]{}, o_ap[6]{};
    Sz o_xm[6]{}, o_l2[6]{}, o_l2r[6]{}, o_gu[6]{}, o_fa[6]{};
    Sz o_kvk[6]{}, o_kvv[6]{};
    for (int l = 0; l <= c.depth; ++l) {
        o_xb[l] = res(R * D, 2U);
    }
    for (int l = 0; l < c.depth; ++l) {
        o_l1[l] = res(R * D, 2U);
        o_l1r[l] = res(R, 4U);
        o_qkv[l] = res(R * 3U * D, 2U);
        o_ao[l] = res(R * D, 2U);
        o_ap[l] = res(B * H * 12U * 12U, 4U);
        o_xm[l] = res(R * D, 2U);
        o_l2[l] = res(R * D, 2U);
        o_l2r[l] = res(R, 4U);
        o_gu[l] = res(R * 2U * F, 2U);
        o_fa[l] = res(R * F, 2U);
        o_kvk[l] = res(R * D, 2U);
        o_kvv[l] = res(R * D, 2U);
    }
    const Sz o_xf = res(R * D, 2U);
    const Sz o_lfr = res(R, 4U);
    const Sz o_bl = res(R * 16U, 4U);
    const Sz o_l37 = res(B * 148U, 4U);
    const Sz o_sfz = res(B * 4U * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_sft = res(B * 34U * static_cast<Sz>(c.enc_width), 2U);
    const Sz o_sfsp = res(B * 4U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sftp = res(B * 34U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sfr = res(B * 148U, 4U);
    const Sz o_dsfsp = res(B * 4U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_dsftp = res(B * 34U * static_cast<Sz>(kBNetSfRank), 4U);
    const Sz o_sp = res(B * 148U, 4U);
    const Sz o_sr = res(B * 4U, 4U);
    const Sz o_sseed = res(1U, 8U);
    const Sz o_stemp = res(1U, 4U);
    const Sz o_sc = res(B * 152U, 2U);
    const Sz o_st = res(B * D, 2U);
    const Sz o_sl = res(B * 16U, 4U);
    const Sz o_dbl = res(R * 16U, 4U);
    const Sz o_dxc = res(R * D, 2U);
    // d_tmp_d is aliased for [B, 34, kBNetSfRank] BF16 during seat-face backward (V72-9).
    const Sz o_dtd =
        res(B * std::max<Sz>(static_cast<Sz>(kBNetBlocks) * D, 34U * static_cast<Sz>(kBNetSfRank)),
            2U);
    const Sz o_dqkv = res(R * 3U * D, 2U);
    const Sz o_dgu = res(R * 2U * F, 2U);
    const Sz o_dfa = res(R * F, 2U);
    const Sz o_dl2 = res(2U, 4U);

    arena_bytes = align_up(bytes, 256U);
    ck_c(cudaMalloc(&arena, arena_bytes), "bnet arena");
    ck_c(cudaMemset(arena, 0, arena_bytes), "bnet zero arena");
    auto* base = static_cast<std::uint8_t*>(arena);
    auto pb = [&](Sz o) {
        return reinterpret_cast<Bf16*>(base + o);
    };
    auto pf = [&](Sz o) {
        return reinterpret_cast<float*>(base + o);
    };

    enc_mean_bf16 = pb(o_em);
    cond_bf16 = pb(o_cd);
    ctx_in_bf16 = pb(o_ci);
    for (int l = 0; l <= c.depth; ++l) {
        x_blk[l] = pb(o_xb[l]);
    }
    for (int l = 0; l < c.depth; ++l) {
        ln1_out[l] = pb(o_l1[l]);
        ln1_rstd[l] = pf(o_l1r[l]);
        qkv[l] = pb(o_qkv[l]);
        attn_out[l] = pb(o_ao[l]);
        attn_probs[l] = pf(o_ap[l]);
        x_mid[l] = pb(o_xm[l]);
        ln2_out[l] = pb(o_l2[l]);
        ln2_rstd[l] = pf(o_l2r[l]);
        ffn_gu[l] = pb(o_gu[l]);
        ffn_act[l] = pb(o_fa[l]);
        kv_cache_k[l] = pb(o_kvk[l]);
        kv_cache_v[l] = pb(o_kvv[l]);
    }
    x_final = pb(o_xf);
    lnf_rstd = pf(o_lfr);
    block_logits = pf(o_bl);
    logits_4x37 = pf(o_l37);
    sf_zones_bf16 = pb(o_sfz);
    sf_tiles_bf16 = pb(o_sft);
    sf_seat_p = pf(o_sfsp);
    sf_tile_p = pf(o_sftp);
    sf_res_4x37 = pf(o_sfr);
    d_sf_seat_p = pf(o_dsfsp);
    d_sf_tile_p = pf(o_dsftp);
    sample_prefix = pf(o_sp);
    sample_rem_row = pf(o_sr);
    d_sample_seed = reinterpret_cast<U64*>(base + o_sseed);
    d_sample_inv_temp = pf(o_stemp);
    step_ctx_bf16 = pb(o_sc);
    step_tok_bf16 = pb(o_st);
    step_logits16 = pf(o_sl);
    d_block_logits = pf(o_dbl);
    d_x_cur = pb(o_dxc);
    d_tmp_d = pb(o_dtd);
    d_qkv = pb(o_dqkv);
    d_ffn_gu = pb(o_dgu);
    d_ffn_act = pb(o_dfa);
    d_loss_out = pf(o_dl2);
    ck_c(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "bnet cap stream");
}

void BNetV72Workspace::free_all() noexcept {
    if (sample_graph_exec != nullptr) {
        (void)cudaGraphExecDestroy(sample_graph_exec);
        sample_graph_exec = nullptr;
    }
    if (capture_stream != nullptr) {
        (void)cudaStreamDestroy(capture_stream);
        capture_stream = nullptr;
    }
    cg_params_ptr = nullptr;
    cg_enc_ptr = nullptr;
    cg_rows_ptr = nullptr;
    cg_cols_ptr = nullptr;
    cg_forbid_ptr = nullptr;
    cg_worlds_ptr = nullptr;
    cg_num_worlds = 0;
    cg_broadcast = false;
    if (arena != nullptr) {
        (void)cudaFree(arena);
        arena = nullptr;
    }
    if (cublas != nullptr) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
    arena_bytes = 0U;
}

float v72_bnet_train_step(
    BNetV72Params& p,
    BNetV72Workspace& ws,
    const BNetTrainBatch& batch,
    bool sync_return_nll,
    cudaStream_t stream
) {
    const int B = batch.batch;
    const int R = B * kBNetBlocks;
    const int D = p.cfg.width;
    const int F = p.cfg.swiglu_ff;
    const int H = p.cfg.heads;
    const Sz RD = static_cast<Sz>(R) * static_cast<Sz>(D);
    ck_b(cublasSetStream(ws.cublas, stream), "bnet setStream");
    p.zero_grad(stream);
    ck_c(cudaMemsetAsync(ws.d_loss_out, 0, 2U * 4U, stream), "bnet zl");

    // 1. Conditioning pool + dropout & causal prefix [B*12, 152]
    const Sz ne = static_cast<Sz>(B) * static_cast<Sz>(p.cfg.enc_width);
    v72_bnet_pool_enc_kernel<<<static_cast<unsigned int>((ne + 255U) / 256U), 256U, 0U, stream>>>(
        {batch.enc_final_bf16,
         ws.enc_mean_bf16,
         B,
         p.cfg.enc_width,
         p.cfg.cond_dropout,
         batch.dropout_seed}
    );
    gemm_fwd(
        ws.cublas,
        B,
        D,
        p.cfg.enc_width,
        ws.enc_mean_bf16,
        p.weight_bf16 + p.o_enc_proj,
        ws.cond_bf16
    );
    v72_bnet_build_prefix_kernel<<<static_cast<unsigned int>(R), 256U, 0U, stream>>>(
        {batch.target_counts_4x37, batch.row_sums_4, ws.ctx_in_bf16, B}
    );
    gemm_fwd(ws.cublas, R, D, 152, ws.ctx_in_bf16, p.weight_bf16 + p.o_ctx_proj, ws.d_tmp_d);
    v72_bnet_combine_tok_kernel<<<
        static_cast<unsigned int>((RD + 255U) / 256U),
        256U,
        0U,
        stream>>>(
        {ws.cond_bf16,
         ws.d_tmp_d,
         p.weight_bf16 + p.o_blk_pos,
         ws.x_blk[0],
         B,
         kBNetBlocks,
         0,
         D,
         false}
    );

    // 2. Causal Suit-Block Transformer forward
    for (int l = 0; l < p.cfg.depth; ++l) {
        launch_v72_rmsnorm_fwd(
            {R, D, p.cfg.rms_eps},
            {ws.x_blk[l], p.weight_bf16 + p.o_ln1_g[l], ws.ln1_out[l], ws.ln1_rstd[l]},
            stream
        );
        gemm_fwd(ws.cublas, R, 3 * D, D, ws.ln1_out[l], p.weight_bf16 + p.o_wqkv[l], ws.qkv[l]);
        const unsigned int ab = static_cast<unsigned int>((B * H * kBNetBlocks + 3) / 4);
        v72_bnet_causal_attn_fwd_kernel<<<ab, 128U, 0U, stream>>>(
            {ws.qkv[l], ws.attn_out[l], ws.attn_probs[l], B, D, H}
        );
        gemm_fwd(ws.cublas, R, D, D, ws.attn_out[l], p.weight_bf16 + p.o_wo[l], ws.d_tmp_d);
        launch_v72_bf16_add(ws.x_blk[l], ws.d_tmp_d, ws.x_mid[l], RD, stream);

        launch_v72_rmsnorm_fwd(
            {R, D, p.cfg.rms_eps},
            {ws.x_mid[l], p.weight_bf16 + p.o_ln2_g[l], ws.ln2_out[l], ws.ln2_rstd[l]},
            stream
        );
        gemm_fwd(ws.cublas, R, 2 * F, D, ws.ln2_out[l], p.weight_bf16 + p.o_wup[l], ws.ffn_gu[l]);
        launch_v72_swiglu_fwd({R, F}, {ws.ffn_gu[l], ws.ffn_act[l], nullptr, nullptr}, stream);
        gemm_fwd(ws.cublas, R, D, F, ws.ffn_act[l], p.weight_bf16 + p.o_wdown[l], ws.d_tmp_d);
        launch_v72_bf16_add(ws.x_mid[l], ws.d_tmp_d, ws.x_blk[l + 1], RD, stream);
    }

    launch_v72_rmsnorm_fwd(
        {R, D, p.cfg.rms_eps},
        {ws.x_blk[p.cfg.depth], p.weight_bf16 + p.o_lnf_g, ws.x_final, ws.lnf_rstd},
        stream
    );
    gemm_fwd_f32(ws.cublas, R, 16, D, ws.x_final, p.weight_bf16 + p.o_wout, ws.block_logits);

    // 2b. Optional Seat x Tile-Face rank-16 bilinear residual logit [B, 4, 37]
    const float* sf_res_ptr = nullptr;
    if (p.cfg.enable_seat_face_res) {
        const Sz n_sf = static_cast<Sz>(B) * 38U * static_cast<Sz>(p.cfg.enc_width);
        v72_bnet_sf_gather_kernel<<<
            static_cast<unsigned int>((n_sf + 255U) / 256U),
            256U,
            0U,
            stream>>>(
            {batch.enc_final_bf16,
             ws.sf_zones_bf16,
             ws.sf_tiles_bf16,
             B,
             p.cfg.enc_width,
             p.cfg.cond_dropout,
             batch.dropout_seed}
        );
        gemm_fwd_f32(
            ws.cublas,
            B * 4,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.sf_zones_bf16,
            p.weight_bf16 + p.o_sf_ws,
            ws.sf_seat_p
        );
        gemm_fwd_f32(
            ws.cublas,
            B * 34,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.sf_tiles_bf16,
            p.weight_bf16 + p.o_sf_wt,
            ws.sf_tile_p
        );
        const unsigned int blk_sff = static_cast<unsigned int>((B * 148 + 255) / 256);
        v72_bnet_sf_bilinear_fwd_kernel<<<blk_sff, 256U, 0U, stream>>>(
            {ws.sf_seat_p, ws.sf_tile_p, p.master_f32 + p.o_sf_bred, ws.sf_res_4x37, B}
        );
        sf_res_ptr = ws.sf_res_4x37;
    }

    // 3. Capacity-weighted sequential CE loss & backward
    v72_bnet_loss_bwd_kernel<<<static_cast<unsigned int>((R + 255) / 256), 256U, 0U, stream>>>(
        {ws.block_logits,
         p.master_f32 + p.o_bout,
         sf_res_ptr,
         batch.target_counts_4x37,
         batch.row_sums_4,
         ws.d_block_logits,
         p.grad_f32 + p.o_bout,
         ws.d_loss_out,
         B}
    );
    if (p.cfg.enable_seat_face_res) {
        const unsigned int blk_sfb = static_cast<unsigned int>((B * 38 * kBNetSfRank + 255) / 256);
        v72_bnet_sf_bilinear_bwd_kernel<<<blk_sfb, 256U, 0U, stream>>>(
            {ws.d_block_logits,
             ws.sf_seat_p,
             ws.sf_tile_p,
             ws.d_sf_seat_p,
             ws.d_sf_tile_p,
             p.grad_f32 + p.o_sf_bred,
             B}
        );
        launch_v72_f32_to_bf16(
            ws.d_sf_seat_p,
            ws.d_tmp_d,
            static_cast<Sz>(B) * 4U * static_cast<Sz>(kBNetSfRank),
            stream
        );
        gemm_dw_accum(
            ws.cublas,
            B * 4,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.d_tmp_d,
            ws.sf_zones_bf16,
            p.grad_f32 + p.o_sf_ws
        );
        launch_v72_f32_to_bf16(
            ws.d_sf_tile_p,
            ws.d_tmp_d,
            static_cast<Sz>(B) * 34U * static_cast<Sz>(kBNetSfRank),
            stream
        );
        gemm_dw_accum(
            ws.cublas,
            B * 34,
            kBNetSfRank,
            p.cfg.enc_width,
            ws.d_tmp_d,
            ws.sf_tiles_bf16,
            p.grad_f32 + p.o_sf_wt
        );
    }
    Bf16* dbl_b = ws.d_tmp_d;  // R*D >= R*16
    launch_v72_f32_to_bf16(ws.d_block_logits, dbl_b, static_cast<Sz>(R) * 16U, stream);
    gemm_dw_accum(ws.cublas, R, 16, D, dbl_b, ws.x_final, p.grad_f32 + p.o_wout);
    gemm_dx(ws.cublas, R, 16, D, dbl_b, p.weight_bf16 + p.o_wout, ws.d_x_cur);

    launch_v72_rmsnorm_bwd(
        {R, D, p.cfg.rms_eps},
        {ws.d_x_cur,
         ws.x_blk[p.cfg.depth],
         p.weight_bf16 + p.o_lnf_g,
         ws.lnf_rstd,
         ws.d_x_cur,
         p.grad_f32 + p.o_lnf_g},
        stream
    );

    for (int l = p.cfg.depth - 1; l >= 0; --l) {
        // FFN backward
        gemm_dw_accum(ws.cublas, R, D, F, ws.d_x_cur, ws.ffn_act[l], p.grad_f32 + p.o_wdown[l]);
        gemm_dx(ws.cublas, R, D, F, ws.d_x_cur, p.weight_bf16 + p.o_wdown[l], ws.d_ffn_act);
        launch_v72_swiglu_bwd({R, F}, {ws.ffn_gu[l], nullptr, ws.d_ffn_act, ws.d_ffn_gu}, stream);
        gemm_dw_accum(ws.cublas, R, 2 * F, D, ws.d_ffn_gu, ws.ln2_out[l], p.grad_f32 + p.o_wup[l]);
        gemm_dx(ws.cublas, R, 2 * F, D, ws.d_ffn_gu, p.weight_bf16 + p.o_wup[l], ws.d_tmp_d);
        launch_v72_rmsnorm_bwd(
            {R, D, p.cfg.rms_eps},
            {ws.d_tmp_d,
             ws.x_mid[l],
             p.weight_bf16 + p.o_ln2_g[l],
             ws.ln2_rstd[l],
             ws.d_tmp_d,
             p.grad_f32 + p.o_ln2_g[l]},
            stream
        );
        launch_v72_bf16_add(ws.d_x_cur, ws.d_tmp_d, ws.d_x_cur, RD, stream);

        // Attention backward
        gemm_dw_accum(ws.cublas, R, D, D, ws.d_x_cur, ws.attn_out[l], p.grad_f32 + p.o_wo[l]);
        gemm_dx(ws.cublas, R, D, D, ws.d_x_cur, p.weight_bf16 + p.o_wo[l], ws.d_tmp_d);
        const unsigned int ab = static_cast<unsigned int>((B * H * kBNetBlocks + 3) / 4);
        v72_bnet_causal_attn_bwd_kernel<<<ab, 128U, 0U, stream>>>(
            {ws.qkv[l], ws.attn_out[l], ws.attn_probs[l], ws.d_tmp_d, ws.d_qkv, B, D, H}
        );
        gemm_dw_accum(ws.cublas, R, 3 * D, D, ws.d_qkv, ws.ln1_out[l], p.grad_f32 + p.o_wqkv[l]);
        gemm_dx(ws.cublas, R, 3 * D, D, ws.d_qkv, p.weight_bf16 + p.o_wqkv[l], ws.d_tmp_d);
        launch_v72_rmsnorm_bwd(
            {R, D, p.cfg.rms_eps},
            {ws.d_tmp_d,
             ws.x_blk[l],
             p.weight_bf16 + p.o_ln1_g[l],
             ws.ln1_rstd[l],
             ws.d_tmp_d,
             p.grad_f32 + p.o_ln1_g[l]},
            stream
        );
        launch_v72_bf16_add(ws.d_x_cur, ws.d_tmp_d, ws.d_x_cur, RD, stream);
    }

    // Stem projections backward (blk_pos, ctx_proj, enc_proj)
    const Sz bpos_n = static_cast<Sz>(kBNetBlocks) * static_cast<Sz>(D);
    v72_bnet_blk_pos_bwd_kernel<<<
        static_cast<unsigned int>((bpos_n + 255U) / 256U),
        256U,
        0U,
        stream>>>(ws.d_x_cur, p.grad_f32 + p.o_blk_pos, B, D);
    gemm_dw_accum(ws.cublas, R, D, 152, ws.d_x_cur, ws.ctx_in_bf16, p.grad_f32 + p.o_ctx_proj);
    const Sz bd = static_cast<Sz>(B) * static_cast<Sz>(D);
    v72_bnet_sum_blocks_bwd_kernel<<<
        static_cast<unsigned int>((bd + 255U) / 256U),
        256U,
        0U,
        stream>>>(ws.d_x_cur, ws.d_tmp_d, B, D);
    gemm_dw_accum(
        ws.cublas,
        B,
        D,
        p.cfg.enc_width,
        ws.d_tmp_d,
        ws.enc_mean_bf16,
        p.grad_f32 + p.o_enc_proj
    );

    // 4. Cautious-AdamW step
    hydra3::kernels::v8::launch_v8_component_gradnorm3(
        p.grad_f32,
        0U,
        p.total_numel,
        p.total_numel,
        p.total_numel,
        p.d_gnorm_sq4,
        p.d_nonfinite,
        stream
    );
    const int st = std::max(1, batch.step_idx);
    RlAdamWAnchorConfig ac{};
    ac.numel = p.total_numel;
    ac.lr = batch.lr;
    ac.anchor_wd = batch.weight_decay;
    ac.max_grad_norm = 1.0F;
    ac.bc1_inv = 1.0F / (1.0F - std::pow(0.9F, static_cast<float>(st)));
    ac.bc2_inv = 1.0F / (1.0F - std::pow(0.95F, static_cast<float>(st)));
    launch_v72_rl_cautious_adamw_anchor(
        ac,
        {p.master_f32,
         p.weight_bf16,
         nullptr,
         p.adam_m,
         p.adam_v,
         p.grad_f32,
         p.d_gnorm_sq4,
         p.d_nonfinite},
        stream
    );

    if (!sync_return_nll) {
        return 0.0F;
    }
    float h2[2]{};
    ck_c(cudaMemcpyAsync(h2, ws.d_loss_out, 8U, cudaMemcpyDeviceToHost, stream), "bnet d2h l");
    ck_c(cudaStreamSynchronize(stream), "bnet sync l");
    return (h2[1] > 0.0F) ? (h2[0] / h2[1]) : 0.0F;
}

void v72_bnet_sample_worlds(
    const BNetV72Params& p,
    BNetV72Workspace& ws,
    const BNetSampleInput& in,
    cudaStream_t stream
) {
    const int K = in.num_worlds;
    if (K <= 0) {
        return;
    }
    const float inv_temp = (in.temperature > 1.0e-4F) ? (1.0F / in.temperature) : 1.0F;
    v72_bnet_set_sample_params_kernel<<<1U, 32U, 0U, stream>>>(
        ws.d_sample_seed,
        ws.d_sample_inv_temp,
        in.rng_seed,
        inv_temp
    );

    const bool cache_hit = (ws.sample_graph_exec != nullptr) &&
        (ws.cg_params_ptr == p.weight_bf16) && (ws.cg_enc_ptr == in.enc_final_bf16) &&
        (ws.cg_rows_ptr == in.row_sums_4) && (ws.cg_cols_ptr == in.col_sums_37) &&
        (ws.cg_forbid_ptr == in.forbid_4x37_opt) && (ws.cg_worlds_ptr == in.worlds_out_4x37) &&
        (ws.cg_num_worlds == K) && (ws.cg_broadcast == in.broadcast_single_state);

    if (!cache_hit) {
        if (ws.sample_graph_exec != nullptr) {
            (void)cudaGraphExecDestroy(ws.sample_graph_exec);
            ws.sample_graph_exec = nullptr;
        }
        const int D = p.cfg.width;
        const int F = p.cfg.swiglu_ff;
        const int H = p.cfg.heads;
        const int b_cond = in.broadcast_single_state ? 1 : K;
        const Sz ne = static_cast<Sz>(b_cond) * static_cast<Sz>(p.cfg.enc_width);
        const unsigned int blk_k32 = static_cast<unsigned int>((K + 31) / 32);
        const unsigned int blk_ctx =
            static_cast<unsigned int>((static_cast<Sz>(K) * 152U + 255U) / 256U);
        const unsigned int blk_rms = static_cast<unsigned int>((K + 3) / 4);
        const unsigned int blk_kh = static_cast<unsigned int>((K * H + 3) / 4);

        cudaStream_t cs = ws.capture_stream;
        BNetCublasStreamGuard cublas_guard(ws.cublas, cs, stream, "bnet cap cublas stream");
        BNetGraphGuard graph_guard;
        {
            BNetCaptureGuard cap_guard(cs, "bnet begin cap");

            // 1. Project detached enc_final ONCE (B_cond = 1 if broadcast, else K) & init step_ctx
            v72_bnet_pool_enc_kernel<<<
                static_cast<unsigned int>((ne + 255U) / 256U),
                256U,
                0U,
                cs>>>({in.enc_final_bf16, ws.enc_mean_bf16, b_cond, p.cfg.enc_width, 0.0F, 0ULL});
            gemm_fwd(
                ws.cublas,
                b_cond,
                D,
                p.cfg.enc_width,
                ws.enc_mean_bf16,
                p.weight_bf16 + p.o_enc_proj,
                ws.cond_bf16
            );
            v72_bnet_init_sample_ctx_kernel<<<blk_ctx, 256U, 0U, cs>>>(
                in.row_sums_4,
                ws.sample_rem_row,
                ws.step_ctx_bf16,
                K,
                in.broadcast_single_state
            );
            const float* sf_res_sample = nullptr;
            if (p.cfg.enable_seat_face_res) {
                const Sz n_sf = static_cast<Sz>(b_cond) * 38U * static_cast<Sz>(p.cfg.enc_width);
                v72_bnet_sf_gather_kernel<<<
                    static_cast<unsigned int>((n_sf + 255U) / 256U),
                    256U,
                    0U,
                    cs>>>(
                    {in.enc_final_bf16,
                     ws.sf_zones_bf16,
                     ws.sf_tiles_bf16,
                     b_cond,
                     p.cfg.enc_width,
                     0.0F,
                     0ULL}
                );
                gemm_fwd_f32(
                    ws.cublas,
                    b_cond * 4,
                    kBNetSfRank,
                    p.cfg.enc_width,
                    ws.sf_zones_bf16,
                    p.weight_bf16 + p.o_sf_ws,
                    ws.sf_seat_p
                );
                gemm_fwd_f32(
                    ws.cublas,
                    b_cond * 34,
                    kBNetSfRank,
                    p.cfg.enc_width,
                    ws.sf_tiles_bf16,
                    p.weight_bf16 + p.o_sf_wt,
                    ws.sf_tile_p
                );
                const unsigned int blk_sff = static_cast<unsigned int>((b_cond * 148 + 255) / 256);
                v72_bnet_sf_bilinear_fwd_kernel<<<blk_sff, 256U, 0U, cs>>>(
                    {ws.sf_seat_p, ws.sf_tile_p, p.master_f32 + p.o_sf_bred, ws.sf_res_4x37, b_cond}
                );
                sf_res_sample = ws.sf_res_4x37;
            }

            // 2. 12 KV-cached Autoregressive Suit-Block Steps with fused Add+RMSNorm epilogues
            for (int s = 0; s < kBNetBlocks; ++s) {
                gemm_fwd(
                    ws.cublas,
                    K,
                    D,
                    152,
                    ws.step_ctx_bf16,
                    p.weight_bf16 + p.o_ctx_proj,
                    ws.d_tmp_d
                );
                // Fused combine_tok + layer-0 pre-attn RMSNorm (4 warps/CTA -> full 48-SM occupancy)
                v72_bnet_combine_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                    {ws.cond_bf16,
                     ws.d_tmp_d,
                     p.weight_bf16 + p.o_blk_pos + static_cast<Sz>(s) * static_cast<Sz>(D),
                     p.weight_bf16 + p.o_ln1_g[0],
                     ws.step_tok_bf16,
                     ws.ln1_out[0],
                     K,
                     D,
                     p.cfg.rms_eps,
                     in.broadcast_single_state}
                );

                for (int l = 0; l < p.cfg.depth; ++l) {
                    gemm_fwd(
                        ws.cublas,
                        K,
                        3 * D,
                        D,
                        ws.ln1_out[l],
                        p.weight_bf16 + p.o_wqkv[l],
                        ws.qkv[l]
                    );
                    v72_bnet_step_attn_kernel<<<blk_kh, 128U, 0U, cs>>>(
                        {ws.qkv[l], ws.kv_cache_k[l], ws.kv_cache_v[l], ws.attn_out[l], K, D, H, s}
                    );
                    gemm_fwd(
                        ws.cublas,
                        K,
                        D,
                        D,
                        ws.attn_out[l],
                        p.weight_bf16 + p.o_wo[l],
                        ws.d_tmp_d
                    );
                    // Fused residual-add + pre-FFN RMSNorm
                    v72_bnet_add_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                        {ws.step_tok_bf16,
                         ws.d_tmp_d,
                         p.weight_bf16 + p.o_ln2_g[l],
                         ws.ln2_out[l],
                         K,
                         D,
                         p.cfg.rms_eps}
                    );

                    gemm_fwd(
                        ws.cublas,
                        K,
                        2 * F,
                        D,
                        ws.ln2_out[l],
                        p.weight_bf16 + p.o_wup[l],
                        ws.ffn_gu[l]
                    );
                    launch_v72_swiglu_fwd(
                        {K, F},
                        {ws.ffn_gu[l], ws.ffn_act[l], nullptr, nullptr},
                        cs
                    );
                    gemm_fwd(
                        ws.cublas,
                        K,
                        D,
                        F,
                        ws.ffn_act[l],
                        p.weight_bf16 + p.o_wdown[l],
                        ws.d_tmp_d
                    );
                    // Fused residual-add + next-layer pre-attn RMSNorm (or final RMSNorm on last layer!)
                    const Bf16* next_gamma = (l + 1 < p.cfg.depth)
                        ? (p.weight_bf16 + p.o_ln1_g[l + 1])
                        : (p.weight_bf16 + p.o_lnf_g);
                    Bf16* next_norm = (l + 1 < p.cfg.depth) ? ws.ln1_out[l + 1] : ws.x_final;
                    v72_bnet_add_rmsnorm_fwd_kernel<<<blk_rms, 128U, 0U, cs>>>(
                        {ws.step_tok_bf16, ws.d_tmp_d, next_gamma, next_norm, K, D, p.cfg.rms_eps}
                    );
                }

                gemm_fwd_f32(
                    ws.cublas,
                    K,
                    16,
                    D,
                    ws.x_final,
                    p.weight_bf16 + p.o_wout,
                    ws.step_logits16
                );
                v72_bnet_sample_block_kernel<<<blk_k32, 32U, 0U, cs>>>(
                    {ws.step_logits16,
                     p.master_f32 + p.o_bout,
                     sf_res_sample,
                     in.col_sums_37,
                     in.forbid_4x37_opt,
                     ws.step_ctx_bf16,
                     ws.sample_rem_row,
                     in.worlds_out_4x37,
                     ws.d_sample_inv_temp,
                     ws.d_sample_seed,
                     K,
                     s,
                     in.broadcast_single_state}
                );
            }

            graph_guard.graph = cap_guard.end("bnet end cap");
        }
        ck_c(
            cudaGraphInstantiate(&ws.sample_graph_exec, graph_guard.graph, 0ULL),
            "bnet graph inst"
        );
        cublas_guard.restore("bnet restore cublas stream");

        ws.cg_params_ptr = p.weight_bf16;
        ws.cg_enc_ptr = in.enc_final_bf16;
        ws.cg_rows_ptr = in.row_sums_4;
        ws.cg_cols_ptr = in.col_sums_37;
        ws.cg_forbid_ptr = in.forbid_4x37_opt;
        ws.cg_worlds_ptr = in.worlds_out_4x37;
        ws.cg_num_worlds = K;
        ws.cg_broadcast = in.broadcast_single_state;
    }

    ck_c(cudaGraphLaunch(ws.sample_graph_exec, stream), "bnet graph launch");
}

}  // namespace hydra3::v72
