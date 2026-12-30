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
#include "v72_bnet_detail.cuh"

namespace hydra3::v72 {
using namespace bnet_detail;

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

}  // namespace hydra3::v72
