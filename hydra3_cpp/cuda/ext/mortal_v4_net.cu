// 100% GPU CUDA/cuBLAS Mortal v4 (`0308`, b54c256) Neural Backbone + Dueling DQN.
// Zero CPU inference, zero stack spills (STACK: 0), supports pedantic FP32, TF32, and BF16 TC.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ext/mortal_v4_common.cuh"
#include "hydra3/io_safetensors.hpp"

namespace hydra3::ext::mortal_detail {

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

void ck_bl(cublasStatus_t s, const char* msg) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": cuBLAS status " + std::to_string(s));
    }
}

// Exact algebraic identity: tanh(ln(1 + e^x)) == 1 - 2 / (e^x * (e^x + 2) + 2)
// Replaces slow IEEE expf + log1pf + tanhf (~110 cycles) with 1 __expf + 3 FMAs (~8 cycles)!
__device__ __forceinline__ float mish_f32(float x) noexcept {
    if (x > 10.0F) {
        return x;
    }
    const float e = __expf(x);
    const float d = fmaf(e, e + 2.0F, 2.0F);
    return x * (1.0F - 2.0F * __frcp_rn(d));
}

struct StemIm2ColArgs {
    const float* obs_nchw;  // [B, 1012, 34]
    float* col_f32;  // [B * 34, 3036] (when !use_bf16)
    Bf16* col_bf16;  // [B * 34, 3036] (when use_bf16)
    const int* d_real_b;  // optional device scalar real batch (< B for padded CUDA Graph buckets)
    int B;
};

__global__ void __launch_bounds__(32, 1) mortal_set_real_b_kernel(int* dst, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst = val;
    }
}

// Grid: (B * 34), Block: 256 -> writes 3*1012 = 3036 coalesced outputs per (b, l)!
__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_kernel(StemIm2ColArgs a) {
    const int bl = static_cast<int>(blockIdx.x);
    if (bl >= a.B * kLen) {
        return;
    }
    const int b = bl / kLen;
    const int l = bl - b * kLen;
    const int real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const Sz row_off = static_cast<Sz>(bl) * static_cast<Sz>(3 * kInCh);
    if (b >= real_b) {
        for (int c = static_cast<int>(threadIdx.x); c < kInCh; c += 256) {
            if (a.col_bf16 != nullptr) {
                const Bf16 z = __float2bfloat16(0.0F);
                a.col_bf16[row_off + static_cast<Sz>(c)] = z;
                a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = z;
                a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = z;
            } else {
                a.col_f32[row_off + static_cast<Sz>(c)] = 0.0F;
                a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = 0.0F;
                a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = 0.0F;
            }
        }
        return;
    }
    const float* base_obs = a.obs_nchw + static_cast<Sz>(b) * static_cast<Sz>(kInCh * kLen);

    for (int c = static_cast<int>(threadIdx.x); c < kInCh; c += 256) {
        const float* ch_ptr = base_obs + static_cast<Sz>(c) * static_cast<Sz>(kLen);
        const float v0 = (l > 0) ? ch_ptr[l - 1] : 0.0F;
        const float v1 = ch_ptr[l];
        const float v2 = (l + 1 < kLen) ? ch_ptr[l + 1] : 0.0F;
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row_off + static_cast<Sz>(c)] = __float2bfloat16(v0);
            a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = __float2bfloat16(v1);
            a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = __float2bfloat16(v2);
        } else {
            a.col_f32[row_off + static_cast<Sz>(c)] = v0;
            a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = v1;
            a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = v2;
        }
    }
}

// Hopper sm_90a 100%-coalesced 1-read-per-element tiled stem im2col (eliminates 32x strided
// NCHW reads + 3x redundant loads via 4.5 KB bank-conflict-free SMEM transpose, STACK: 0!).
// Grid: (B * 32) channel tiles of 32 ch each (32 * 32 = 1024 >= 1012), Block: 256 (8 warps).
__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_tiled_kernel(StemIm2ColArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 5;
    if (b >= a.B) {
        return;
    }
    const int c0 = (blk & 31) << 5;
    const int c_rem = kInCh - c0;
    const int n_ch = (c_rem < 32) ? c_rem : 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;

    if (b >= real_b) {
        if (lane < n_ch) {
            const int c = c0 + lane;
            const Bf16 z = __float2bfloat16(0.0F);
            for (int l = warp; l < kLen; l += 8) {
                const Sz row_off =
                    (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kInCh);
                if (a.col_bf16 != nullptr) {
                    a.col_bf16[row_off + static_cast<Sz>(c)] = z;
                    a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = z;
                    a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = z;
                } else {
                    a.col_f32[row_off + static_cast<Sz>(c)] = 0.0F;
                    a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = 0.0F;
                    a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = 0.0F;
                }
            }
        }
        return;
    }

    __shared__ float s_tile[kLen][33];  // 4,488 B, stride-33 bank-conflict-free transpose
    const float* base =
        a.obs_nchw + (static_cast<Sz>(b) * static_cast<Sz>(kInCh) + static_cast<Sz>(c0)) * kLen;
    const int total_in = n_ch * kLen;
    for (int idx = tid; idx < total_in; idx += 256) {
        const int c_loc = idx / kLen;
        const int l = idx - c_loc * kLen;
        s_tile[l][c_loc] = base[idx];
    }
    __syncthreads();

    if (lane < n_ch) {
        const int c = c0 + lane;
        for (int l = warp; l < kLen; l += 8) {
            const float v0 = (l > 0) ? s_tile[l - 1][lane] : 0.0F;
            const float v1 = s_tile[l][lane];
            const float v2 = (l + 1 < kLen) ? s_tile[l + 1][lane] : 0.0F;
            const Sz row_off =
                (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kInCh);
            if (a.col_bf16 != nullptr) {
                a.col_bf16[row_off + static_cast<Sz>(c)] = __float2bfloat16(v0);
                a.col_bf16[row_off + static_cast<Sz>(kInCh + c)] = __float2bfloat16(v1);
                a.col_bf16[row_off + static_cast<Sz>(2 * kInCh + c)] = __float2bfloat16(v2);
            } else {
                a.col_f32[row_off + static_cast<Sz>(c)] = v0;
                a.col_f32[row_off + static_cast<Sz>(kInCh + c)] = v1;
                a.col_f32[row_off + static_cast<Sz>(2 * kInCh + c)] = v2;
            }
        }
    }
}

struct BnMishIm2ColArgs {
    const float* x_f32;  // optional [B, 34, 256]
    const Bf16* x_bf16;  // optional [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    float* col_f32;  // [B * 34, 768]
    Bf16* col_bf16;  // [B * 34, 768]
    int B;
};

// Roofline-optimal 1-read-per-element fused BN + Mish + 3-tap im2col!
// Grid: (B * 2), Block: 256 (c = threadIdx.x; each block handles 17 consecutive tile positions).
__global__ void __launch_bounds__(256, 4) mortal_bn_mish_im2col_kernel(BnMishIm2ColArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 1;
    const int half = blk & 1;
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const int l_begin = half * 17;
    const int l_end = l_begin + 17;
    const float sc = a.scale[c];
    const float sh = a.shift[c];
    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;

    auto eval_at = [&](int l) -> float {
        if (l < 0 || l >= kLen) {
            return 0.0F;
        }
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float xv = (xb_bf16 != nullptr) ? __bfloat162float(xb_bf16[idx]) : xb_f32[idx];
        return mish_f32(fmaf(xv, sc, sh));
    };

    float vp = eval_at(l_begin - 1);
    float vc = eval_at(l_begin);
    for (int l = l_begin; l < l_end; ++l) {
        const float vn = eval_at(l + 1);
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (a.col_bf16 != nullptr) {
            a.col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            a.col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            a.col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            a.col_f32[row + static_cast<Sz>(c)] = vp;
            a.col_f32[row + static_cast<Sz>(kC + c)] = vc;
            a.col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

struct BnMishIm2ColHopperArgs {
    const float* x_f32;  // optional [B, 34, 256]
    const Bf16* x_bf16;  // optional [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    Bf16* col_bf16;  // [B * 34, 768]
    int B;
    int chunks_per_b;
};

__device__ __forceinline__ uint4 pack_bf16x8(const float v[8]) noexcept {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    return make_uint4(
        *reinterpret_cast<const std::uint32_t*>(&b0),
        *reinterpret_cast<const std::uint32_t*>(&b1),
        *reinterpret_cast<const std::uint32_t*>(&b2),
        *reinterpret_cast<const std::uint32_t*>(&b3)
    );
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float out[8]) noexcept {
    __nv_bfloat162 b0, b1, b2, b3;
    *reinterpret_cast<std::uint32_t*>(&b0) = u.x;
    *reinterpret_cast<std::uint32_t*>(&b1) = u.y;
    *reinterpret_cast<std::uint32_t*>(&b2) = u.z;
    *reinterpret_cast<std::uint32_t*>(&b3) = u.w;
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

// Hopper sm_90a 128-bit vectorized uint4/float4 BN+Mish+3-tap im2col (32 lanes = 256 ch exact!).
// Scales grid = B * chunks_per_b (34 at B<=16 -> 136 CTAs on 132 SMs for Pass-2!), STACK: 0.
__global__ void __launch_bounds__(32, 16) mortal_bn_mish_im2col_hopper_kernel(
    BnMishIm2ColHopperArgs a
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk / a.chunks_per_b;
    const int ch = blk - b * a.chunks_per_b;
    if (b >= a.B) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int step = (kLen + a.chunks_per_b - 1) / a.chunks_per_b;
    const int l_begin = ch * step;
    if (l_begin >= kLen) {
        return;
    }
    const int l_end = (l_begin + step < kLen) ? (l_begin + step) : kLen;

    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2);
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2 + 1);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2);
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2 + 1);
    const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
    const float sh[8] = {sh0.x, sh0.y, sh0.z, sh0.w, sh1.x, sh1.y, sh1.z, sh1.w};

    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;
    auto* col_u4 = reinterpret_cast<uint4*>(a.col_bf16);

    auto eval_vec8 = [&](int l) -> uint4 {
        if (l < 0 || l >= kLen) {
            return make_uint4(0U, 0U, 0U, 0U);
        }
        float xv[8];
        if (xb_bf16 != nullptr) {
            const uint4 u =
                __ldg(reinterpret_cast<const uint4*>(xb_bf16 + static_cast<Sz>(l) * kC) + lane);
            unpack_bf16x8(u, xv);
        } else {
            const auto* f4 =
                reinterpret_cast<const float4*>(xb_f32 + static_cast<Sz>(l) * kC) + lane * 2;
            const float4 a0 = __ldg(f4);
            const float4 a1 = __ldg(f4 + 1);
            xv[0] = a0.x;
            xv[1] = a0.y;
            xv[2] = a0.z;
            xv[3] = a0.w;
            xv[4] = a1.x;
            xv[5] = a1.y;
            xv[6] = a1.z;
            xv[7] = a1.w;
        }
        float yv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = mish_f32(fmaf(xv[i], sc[i], sh[i]));
        }
        return pack_bf16x8(yv);
    };

    uint4 vp = eval_vec8(l_begin - 1);
    uint4 vc = eval_vec8(l_begin);
    for (int l = l_begin; l < l_end; ++l) {
        const uint4 vn = eval_vec8(l + 1);
        const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
        col_u4[row_u4 + static_cast<Sz>(lane)] = vp;
        col_u4[row_u4 + 32U + static_cast<Sz>(lane)] = vc;
        col_u4[row_u4 + 64U + static_cast<Sz>(lane)] = vn;
        vp = vc;
        vc = vn;
    }
}

struct CaResAddFusedArgs {
    float* x_nlc;  // [B, 34, 256] FP32 residual stream (updated in-place!)
    const void* h_ptr;  // Bf16* when h_is_bf16 else float* [B, 34, 256]
    const float* fc0_w;  // [16, 256]
    const float* fc0_b;  // [16]
    const float* fc1_w;  // [256, 16]
    const float* fc1_b;  // [256]
    const float* next_bn_s;  // [256] (next block bn0_s or head_bn_s)
    const float* next_bn_b;  // [256] (next block bn0_b or head_bn_b)
    void* next_col;  // Bf16* when h_is_bf16 else float* [B * 34, 768]
    int B;
    bool h_is_bf16;
};

// Hopper sm_90a 8-warp-parallel, 128-bit uint4/float4 fused CA + ResAdd + NextBN+Mish+im2col!
// Uses exact sequential l=0..33 SMEM reduction per channel (0 FP32 drift vs mortal_ca_resadd_kernel,
// 20.6 KB SMEM -> high occupancy on sm_90a & sm_120, STACK: 0!).
__global__ void __launch_bounds__(256, 4) mortal_ca_resadd_hopper_kernel(CaResAddFusedArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    auto* xb_f4 = reinterpret_cast<float4*>(a.x_nlc + base);
    const auto* hb_u4 = reinterpret_cast<const uint4*>(static_cast<const Bf16*>(a.h_ptr) + base);
    auto* col_u4 = reinterpret_cast<uint4*>(static_cast<Bf16*>(a.next_col));

    alignas(16) __shared__ uint4 s_h[kLen][32];  // 17,408 B (reused for post-BN-Mish BF16!)
    alignas(16) __shared__ float s_avg[kC];  // 1,024 B
    alignas(16) __shared__ float s_mx[kC];  // 1,024 B
    __shared__ float s_h1_avg[kCaHidden];
    __shared__ float s_h1_mx[kCaHidden];
    alignas(16) __shared__ float s_gate[kC];  // 1,024 B

    for (int l = warp; l < kLen; l += 8) {
        s_h[l][lane] = __ldg(hb_u4 + static_cast<Sz>(l) * 32U + static_cast<Sz>(lane));
    }
    __syncthreads();

    // Exact sequential l=0..33 reduction per channel c = tid from SMEM (bit-exact with baseline!)
    {
        const auto* s_hb = reinterpret_cast<const Bf16*>(s_h);
        float sum = 0.0F;
        float mx = -1.0e30F;
        for (int l = 0; l < kLen; ++l) {
            const float v = __bfloat162float(s_hb[l * kC + tid]);
            sum += v;
            mx = fmaxf(mx, v);
        }
        s_avg[tid] = sum * (1.0F / static_cast<float>(kLen));
        s_mx[tid] = mx;
    }
    __syncthreads();

    // 16 groups of 16 threads compute fc0 (256 -> 16) + Mish via half-warp shuffle
    const int k = tid >> 4;
    const int sub = tid & 15;
    float da = 0.0F;
    float dm = 0.0F;
    const float* w0k = a.fc0_w + static_cast<Sz>(k) * kC;
#pragma unroll
    for (int j = sub; j < kC; j += 16) {
        const float w = __ldg(w0k + j);
        da = fmaf(w, s_avg[j], da);
        dm = fmaf(w, s_mx[j], dm);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
        dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
    }
    if (sub == 0) {
        const float b0 = __ldg(a.fc0_b + k);
        s_h1_avg[k] = mish_f32(da + b0);
        s_h1_mx[k] = mish_f32(dm + b0);
    }
    __syncthreads();

    // Thread tid computes fc1 (16 -> 256) + sigmoid gate
    {
        const float* w1c = a.fc1_w + static_cast<Sz>(tid) * kCaHidden;
        float za = __ldg(a.fc1_b + tid);
        float zm = za;
#pragma unroll
        for (int i = 0; i < kCaHidden; ++i) {
            const float w = __ldg(w1c + i);
            za = fmaf(w, s_h1_avg[i], za);
            zm = fmaf(w, s_h1_mx[i], zm);
        }
        s_gate[tid] = 1.0F / (1.0F + __expf(-(za + zm)));
    }
    __syncthreads();

    // 8 warps update x_nlc (float4) + compute next BN+Mish into s_h (reused SMEM!)
    const float4 g0 = reinterpret_cast<const float4*>(s_gate)[lane * 2];
    const float4 g1 = reinterpret_cast<const float4*>(s_gate)[lane * 2 + 1];
    const float4 ns0 = __ldg(reinterpret_cast<const float4*>(a.next_bn_s) + lane * 2);
    const float4 ns1 = __ldg(reinterpret_cast<const float4*>(a.next_bn_s) + lane * 2 + 1);
    const float4 nb0 = __ldg(reinterpret_cast<const float4*>(a.next_bn_b) + lane * 2);
    const float4 nb1 = __ldg(reinterpret_cast<const float4*>(a.next_bn_b) + lane * 2 + 1);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const float nsv[8] = {ns0.x, ns0.y, ns0.z, ns0.w, ns1.x, ns1.y, ns1.z, ns1.w};
    const float nbv[8] = {nb0.x, nb0.y, nb0.z, nb0.w, nb1.x, nb1.y, nb1.z, nb1.w};

    for (int l = warp; l < kLen; l += 8) {
        float hv[8];
        unpack_bf16x8(s_h[l][lane], hv);
        const Sz x_idx = (static_cast<Sz>(l) * 32U + static_cast<Sz>(lane)) * 2U;
        const float4 x0 = xb_f4[x_idx];
        const float4 x1 = xb_f4[x_idx + 1U];
        float nx[8] = {
            fmaf(hv[0], gv[0], x0.x),
            fmaf(hv[1], gv[1], x0.y),
            fmaf(hv[2], gv[2], x0.z),
            fmaf(hv[3], gv[3], x0.w),
            fmaf(hv[4], gv[4], x1.x),
            fmaf(hv[5], gv[5], x1.y),
            fmaf(hv[6], gv[6], x1.z),
            fmaf(hv[7], gv[7], x1.w)
        };
        xb_f4[x_idx] = make_float4(nx[0], nx[1], nx[2], nx[3]);
        xb_f4[x_idx + 1U] = make_float4(nx[4], nx[5], nx[6], nx[7]);
        float yv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = mish_f32(fmaf(nx[i], nsv[i], nbv[i]));
        }
        s_h[l][lane] = pack_bf16x8(yv);
    }
    __syncthreads();

    // 8 warps emit 128-bit coalesced 3-tap im2col directly from SMEM s_h!
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int l = warp; l < kLen; l += 8) {
        const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
        col_u4[row_u4 + static_cast<Sz>(lane)] = (l > 0) ? s_h[l - 1][lane] : z4;
        col_u4[row_u4 + 32U + static_cast<Sz>(lane)] = s_h[l][lane];
        col_u4[row_u4 + 64U + static_cast<Sz>(lane)] = (l + 1 < kLen) ? s_h[l + 1][lane] : z4;
    }
}

// Fused ChannelAttention + ResAdd + NEXT block's BN0+Mish+3-tap-im2col!
// In BF16 mode caches h[34][256] in 17 KB SMEM (single DRAM read of h, single read/write of x,
// eliminates 54 out of 109 bn_mish_im2col launches, STACK: 0!).
__global__ void __launch_bounds__(256, 4) mortal_ca_resadd_kernel(CaResAddFusedArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B) {
        return;
    }
    const int c = static_cast<int>(threadIdx.x);
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    float* xb = a.x_nlc + base;
    const Bf16* hb_bf16 = a.h_is_bf16 ? (static_cast<const Bf16*>(a.h_ptr) + base) : nullptr;
    const float* hb_f32 = a.h_is_bf16 ? nullptr : (static_cast<const float*>(a.h_ptr) + base);

    __shared__ Bf16 s_h[kLen][kC];  // 17 KB SMEM cache for BF16 h_nlc
    __shared__ float s_avg[kC];
    __shared__ float s_mx[kC];
    __shared__ float s_h1_avg[kCaHidden];
    __shared__ float s_h1_mx[kCaHidden];

    float sum = 0.0F;
    float mx = -1.0e30F;
    for (int l = 0; l < kLen; ++l) {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        float v = 0.0F;
        if (a.h_is_bf16) {
            const Bf16 bv = hb_bf16[idx];
            s_h[l][c] = bv;
            v = __bfloat162float(bv);
        } else {
            v = hb_f32[idx];
        }
        sum += v;
        mx = fmaxf(mx, v);
    }

    s_avg[c] = sum * (1.0F / static_cast<float>(kLen));
    s_mx[c] = mx;
    __syncthreads();

    // 16 groups of 16 threads compute fc0 (256 -> 16) + Mish via half-warp shuffle!
    const int k = c >> 4;
    const int sub = c & 15;
    float da = 0.0F;
    float dm = 0.0F;
    const float* w0k = a.fc0_w + static_cast<Sz>(k) * kC;
#pragma unroll
    for (int j = sub; j < kC; j += 16) {
        const float w = w0k[j];
        da = fmaf(w, s_avg[j], da);
        dm = fmaf(w, s_mx[j], dm);
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
        dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
    }
    if (sub == 0) {
        const float b0 = a.fc0_b[k];
        s_h1_avg[k] = mish_f32(da + b0);
        s_h1_mx[k] = mish_f32(dm + b0);
    }
    __syncthreads();

    // Thread c computes fc1 (16 -> 256), sigmoid gate, updates x_nlc, AND fuses next bn+mish+im2col!
    const float* w1c = a.fc1_w + static_cast<Sz>(c) * kCaHidden;
    float za = a.fc1_b[c];
    float zm = za;
#pragma unroll
    for (int i = 0; i < kCaHidden; ++i) {
        const float w = w1c[i];
        za = fmaf(w, s_h1_avg[i], za);
        zm = fmaf(w, s_h1_mx[i], zm);
    }
    const float gate = 1.0F / (1.0F + __expf(-(za + zm)));
    const float next_sc = a.next_bn_s[c];
    const float next_sh = a.next_bn_b[c];
    Bf16* col_bf16 = a.h_is_bf16 ? static_cast<Bf16*>(a.next_col) : nullptr;
    float* col_f32 = a.h_is_bf16 ? nullptr : static_cast<float*>(a.next_col);

    auto step_x_mish = [&](int l) -> float {
        const Sz idx = static_cast<Sz>(l) * kC + static_cast<Sz>(c);
        const float hv = a.h_is_bf16 ? __bfloat162float(s_h[l][c]) : hb_f32[idx];
        const float nx = fmaf(hv, gate, xb[idx]);
        xb[idx] = nx;
        return mish_f32(fmaf(nx, next_sc, next_sh));
    };

    float vp = 0.0F;
    float vc = step_x_mish(0);
    for (int l = 0; l < kLen; ++l) {
        const float vn = (l + 1 < kLen) ? step_x_mish(l + 1) : 0.0F;
        const Sz row = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * static_cast<Sz>(3 * kC);
        if (col_bf16 != nullptr) {
            col_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(vp);
            col_bf16[row + static_cast<Sz>(kC + c)] = __float2bfloat16(vc);
            col_bf16[row + static_cast<Sz>(2 * kC + c)] = __float2bfloat16(vn);
        } else {
            col_f32[row + static_cast<Sz>(c)] = vp;
            col_f32[row + static_cast<Sz>(kC + c)] = vc;
            col_f32[row + static_cast<Sz>(2 * kC + c)] = vn;
        }
        vp = vc;
        vc = vn;
    }
}

struct BiasMishArgs {
    float* x_f32;
    Bf16* out_bf16_opt;
    const float* bias;
    int rows;
    int cols;
};

__global__ void __launch_bounds__(256, 4) mortal_bias_mish_kernel(BiasMishArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    if (idx >= total) {
        return;
    }
    const int col = static_cast<int>(idx % static_cast<Sz>(a.cols));
    const float v = mish_f32(a.x_f32[idx] + a.bias[col]);
    a.x_f32[idx] = v;
    if (a.out_bf16_opt != nullptr) {
        a.out_bf16_opt[idx] = __float2bfloat16(v);
    }
}

struct DuelingDqnArgs {
    const float* raw47;  // [B, 47]
    const float* bias47;  // [47]
    const std::uint8_t* mask46;  // [B, 46]
    float* q46_out;  // [B, 46]
    std::int32_t* act_out;  // optional [B]
    const int* d_real_b;  // optional real batch (< B for padded CUDA Graph buckets)
    int B;
};

// 1 block (64 threads, 1st 46 active) per game -> exact Dueling DQN q = v + a - mean_legal(a)!
__global__ void __launch_bounds__(64, 8) mortal_dueling_dqn_kernel(DuelingDqnArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    const int real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    if (b >= real_b) {
        return;
    }
    const int t = static_cast<int>(threadIdx.x);
    const float* r = a.raw47 + static_cast<Sz>(b) * kDqnOut;
    const std::uint8_t* m = a.mask46 + static_cast<Sz>(b) * kActSpace;
    float* qout = (a.q46_out != nullptr) ? (a.q46_out + static_cast<Sz>(b) * kActSpace) : nullptr;

    __shared__ float s_adv[64];
    __shared__ int s_leg[64];
    __shared__ float s_v;
    if (t == 0) {
        s_v = r[0] + a.bias47[0];
    }
    if (t < kActSpace) {
        const int leg = (m[t] != 0U) ? 1 : 0;
        s_leg[t] = leg;
        s_adv[t] = (leg != 0) ? (r[t + 1] + a.bias47[t + 1]) : 0.0F;
    } else {
        s_leg[t] = 0;
        s_adv[t] = 0.0F;
    }
    __syncthreads();

    __shared__ float s_mean;
    if (t == 0) {
        float sum = 0.0F;
        int cnt = 0;
        int best_a = 45;
        float best_adv = -1.0e30F;
        for (int k = 0; k < kActSpace; ++k) {
            if (s_leg[k] != 0) {
                const float ak = s_adv[k];
                sum += ak;
                ++cnt;
                if (ak > best_adv) {
                    best_adv = ak;
                    best_a = k;
                }
            }
        }
        s_mean = (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0F;
        if (a.act_out != nullptr) {
            a.act_out[b] = best_a;
        }
    }
    __syncthreads();

    if (qout != nullptr && t < kActSpace) {
        qout[t] = (s_leg[t] != 0) ? (s_v + s_adv[t] - s_mean) : -1.0e30F;
    }
}

struct CastF32ToBf16Args {
    const float* src;
    Bf16* dst;
    Sz n;
};

__global__ void __launch_bounds__(256, 4) mortal_cast_f32_bf16_kernel(CastF32ToBf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n) {
        a.dst[i] = __float2bfloat16(a.src[i]);
    }
}

}  // namespace

struct MortalNetWeights {
    float* stem_w_f32 = nullptr;
    Bf16* stem_w_bf16 = nullptr;

    struct BlockW {
        float* bn0_s = nullptr;
        float* bn0_b = nullptr;
        float* conv0_w_f32 = nullptr;
        Bf16* conv0_w_bf16 = nullptr;
        float* bn1_s = nullptr;
        float* bn1_b = nullptr;
        float* conv1_w_f32 = nullptr;
        Bf16* conv1_w_bf16 = nullptr;
        float* ca_fc0_w = nullptr;
        float* ca_fc0_b = nullptr;
        float* ca_fc1_w = nullptr;
        float* ca_fc1_b = nullptr;
    };

    BlockW blocks[kBlocks]{};

    float* head_bn_s = nullptr;
    float* head_bn_b = nullptr;
    float* head_conv_w_f32 = nullptr;
    Bf16* head_conv_w_bf16 = nullptr;
    float* head_conv_b = nullptr;
    float* head_fc_w_f32 = nullptr;
    Bf16* head_fc_w_bf16 = nullptr;
    float* head_fc_b = nullptr;
    float* dqn_w_f32 = nullptr;
    float* dqn_b = nullptr;

    std::vector<void*> allocs;

    ~MortalNetWeights() {
        for (void* p : allocs) {
            if (p != nullptr) {
                (void)cudaFree(p);
            }
        }
    }

    float* upload_f32(const SafeTensorsFile& st, const std::string& name, Sz expected_n) {
        const auto sp = st.view<float>(name, StDtype::F32);
        if (sp.size() != expected_n) {
            throw std::runtime_error(
                "mortal_v4_net: tensor size mismatch for " + name + ": got " +
                std::to_string(sp.size()) + " expected " + std::to_string(expected_n)
            );
        }
        float* d = nullptr;
        ck(cudaMalloc(&d, expected_n * sizeof(float)), "mortal malloc f32");
        allocs.push_back(d);
        ck(cudaMemcpy(d, sp.data(), expected_n * sizeof(float), cudaMemcpyHostToDevice),
           "mortal h2d f32");
        return d;
    }

    Bf16* make_bf16(const float* d_f32, Sz n) {
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "mortal malloc bf16");
        allocs.push_back(d);
        const unsigned int blks = static_cast<unsigned int>((n + 255U) / 256U);
        mortal_cast_f32_bf16_kernel<<<blks, 256U>>>({d_f32, d, n});
        ck(cudaGetLastError(), "mortal cast bf16");
        return d;
    }

    float* alloc_synth_f32(Sz expected_n, float fill_val = 0.0F) {
        float* d = nullptr;
        ck(cudaMalloc(&d, expected_n * sizeof(float)), "mortal synth malloc f32");
        allocs.push_back(d);
        if (fill_val == 0.0F) {
            ck(cudaMemset(d, 0, expected_n * sizeof(float)), "mortal synth zero f32");
        } else {
            std::vector<float> h(expected_n, fill_val);
            ck(cudaMemcpy(d, h.data(), expected_n * sizeof(float), cudaMemcpyHostToDevice),
               "mortal synth h2d f32");
        }
        return d;
    }

    void load_synthetic(bool need_bf16) {
        stem_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * 3U * kInCh, 0.0F);
        if (need_bf16) {
            stem_w_bf16 = make_bf16(stem_w_f32, static_cast<Sz>(kC) * 3U * kInCh);
        }
        for (int b = 0; b < kBlocks; ++b) {
            auto& bw = blocks[b];
            bw.bn0_s = alloc_synth_f32(kC, 1.0F);
            bw.bn0_b = alloc_synth_f32(kC, 0.0F);
            bw.conv0_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * 3U * kC, 0.0F);
            if (need_bf16) {
                bw.conv0_w_bf16 = make_bf16(bw.conv0_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.bn1_s = alloc_synth_f32(kC, 1.0F);
            bw.bn1_b = alloc_synth_f32(kC, 0.0F);
            bw.conv1_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * 3U * kC, 0.0F);
            if (need_bf16) {
                bw.conv1_w_bf16 = make_bf16(bw.conv1_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.ca_fc0_w = alloc_synth_f32(static_cast<Sz>(kCaHidden) * kC, 0.0F);
            bw.ca_fc0_b = alloc_synth_f32(kCaHidden, 0.0F);
            bw.ca_fc1_w = alloc_synth_f32(static_cast<Sz>(kC) * kCaHidden, 0.0F);
            bw.ca_fc1_b = alloc_synth_f32(kC, 0.0F);
        }
        head_bn_s = alloc_synth_f32(kC, 1.0F);
        head_bn_b = alloc_synth_f32(kC, 0.0F);
        head_conv_w_f32 = alloc_synth_f32(static_cast<Sz>(kHeadCh) * 3U * kC, 0.0F);
        if (need_bf16) {
            head_conv_w_bf16 = make_bf16(head_conv_w_f32, static_cast<Sz>(kHeadCh) * 3U * kC);
        }
        head_conv_b = alloc_synth_f32(kHeadCh, 0.0F);
        head_fc_w_f32 = alloc_synth_f32(static_cast<Sz>(kFcDim) * kFlatDim, 0.0F);
        if (need_bf16) {
            head_fc_w_bf16 = make_bf16(head_fc_w_f32, static_cast<Sz>(kFcDim) * kFlatDim);
        }
        head_fc_b = alloc_synth_f32(kFcDim, 0.0F);
        dqn_w_f32 = alloc_synth_f32(static_cast<Sz>(kDqnOut) * kFcDim, 0.0F);
        // Bias Riichi (action 37 -> bias[38]) slightly high so synthetic sanitizer tests exercise
        // Pass-2 Riichi selection whenever a tenpai hand appears!
        std::vector<float> h_dqn_b(kDqnOut, 0.0F);
        h_dqn_b[38] = 0.5F;
        ck(cudaMalloc(&dqn_b, static_cast<Sz>(kDqnOut) * sizeof(float)), "mortal synth dqn_b");
        allocs.push_back(dqn_b);
        ck(cudaMemcpy(
               dqn_b,
               h_dqn_b.data(),
               static_cast<Sz>(kDqnOut) * sizeof(float),
               cudaMemcpyHostToDevice
           ),
           "mortal synth h2d dqn_b");
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "mortal synth bf16 sync");
        }
    }

    void load(const std::string& path, bool need_bf16) {
        if (path == "__synthetic__") {
            load_synthetic(need_bf16);
            return;
        }
        SafeTensorsFile st(path);
        stem_w_f32 = upload_f32(st, "stem.weight", static_cast<Sz>(kC) * 3U * kInCh);
        if (need_bf16) {
            stem_w_bf16 = make_bf16(stem_w_f32, static_cast<Sz>(kC) * 3U * kInCh);
        }
        for (int b = 0; b < kBlocks; ++b) {
            const std::string p = "b" + std::to_string(b) + ".";
            auto& bw = blocks[b];
            bw.bn0_s = upload_f32(st, p + "bn0.scale", kC);
            bw.bn0_b = upload_f32(st, p + "bn0.shift", kC);
            bw.conv0_w_f32 = upload_f32(st, p + "conv0.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv0_w_bf16 = make_bf16(bw.conv0_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.bn1_s = upload_f32(st, p + "bn1.scale", kC);
            bw.bn1_b = upload_f32(st, p + "bn1.shift", kC);
            bw.conv1_w_f32 = upload_f32(st, p + "conv1.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv1_w_bf16 = make_bf16(bw.conv1_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.ca_fc0_w = upload_f32(st, p + "ca.fc0.weight", static_cast<Sz>(kCaHidden) * kC);
            bw.ca_fc0_b = upload_f32(st, p + "ca.fc0.bias", kCaHidden);
            bw.ca_fc1_w = upload_f32(st, p + "ca.fc1.weight", static_cast<Sz>(kC) * kCaHidden);
            bw.ca_fc1_b = upload_f32(st, p + "ca.fc1.bias", kC);
        }
        head_bn_s = upload_f32(st, "head.bn.scale", kC);
        head_bn_b = upload_f32(st, "head.bn.shift", kC);
        head_conv_w_f32 = upload_f32(st, "head.conv.weight", static_cast<Sz>(kHeadCh) * 3U * kC);
        if (need_bf16) {
            head_conv_w_bf16 = make_bf16(head_conv_w_f32, static_cast<Sz>(kHeadCh) * 3U * kC);
        }
        head_conv_b = upload_f32(st, "head.conv.bias", kHeadCh);
        head_fc_w_f32 = upload_f32(st, "head.fc.weight", static_cast<Sz>(kFcDim) * kFlatDim);
        if (need_bf16) {
            head_fc_w_bf16 = make_bf16(head_fc_w_f32, static_cast<Sz>(kFcDim) * kFlatDim);
        }
        head_fc_b = upload_f32(st, "head.fc.bias", kFcDim);
        dqn_w_f32 = upload_f32(st, "dqn.weight", static_cast<Sz>(kDqnOut) * kFcDim);
        dqn_b = upload_f32(st, "dqn.bias", kDqnOut);
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "mortal weight bf16 sync");
        }
    }
};

struct LtShapeKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int out_bf16 = 0;

    bool operator==(const LtShapeKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && out_bf16 == o.out_bf16;
    }
};

struct LtShapeKeyHash {
    Sz operator()(const LtShapeKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = static_cast<Sz>(x.m) * kMix;
        h ^= static_cast<Sz>(x.n) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.k) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.out_bf16) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

struct LtPlanEntry {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
};

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;

    ScopedCudaEvent() {
        ck(cudaEventCreate(&ev), "m lt event create");
    }

    ~ScopedCudaEvent() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct MortalDeviceSig {
    std::size_t lt_ver = 0U;
    int cc_maj = 0;
    int cc_min = 0;
    int sm_count = 0;
};

MortalDeviceSig query_mortal_dev_sig() noexcept {
    MortalDeviceSig s{};
    s.lt_ver = cublasLtGetVersion();
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (cudaDeviceGetAttribute(&s.cc_maj, cudaDevAttrComputeCapabilityMajor, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (cudaDeviceGetAttribute(&s.cc_min, cudaDevAttrComputeCapabilityMinor, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (cudaDeviceGetAttribute(&s.sm_count, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    return s;
}

struct MortalLtDiskCache {
    std::mutex mu;
    bool loaded = false;
    std::string path;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> algos;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> canonical_mk_algos;
};

MortalLtDiskCache& mortal_lt_disk_cache() {
    static auto* c = new MortalLtDiskCache();
    return *c;
}

std::string mortal_lt_cache_key(const MortalDeviceSig& sig, const LtShapeKey& k) {
    char buf[160];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "mortal_v2 %zu %d %d %d %d %d %d %d",
        sig.lt_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        k.m,
        k.n,
        k.k,
        k.out_bf16
    );
    return std::string(buf);
}

std::string mortal_lt_canonical_mk_key(const MortalDeviceSig& sig, const LtShapeKey& k) {
    char buf[160];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "mortal_mk_v2 %zu %d %d %d %d %d %d",
        sig.lt_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        k.m,
        k.k,
        k.out_bf16
    );
    return std::string(buf);
}

void mortal_lt_load_disk_locked(MortalLtDiskCache& c) {
    if (c.loaded) {
        return;
    }
    c.loaded = true;
    const char* env_p = std::getenv("HYDRA_GH200_LT_CACHE");
    if (env_p == nullptr || env_p[0] == '\0') {
        return;
    }
    c.path = env_p;
    std::ifstream ifs(c.path);
    if (!ifs.is_open()) {
        return;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        std::string ver;
        MortalDeviceSig sig{};
        LtShapeKey k{};
        if (!(iss >> ver >> sig.lt_ver >> sig.cc_maj >> sig.cc_min >> sig.sm_count >> k.m >> k.n >>
              k.k >> k.out_bf16) ||
            ver != "mortal_v2") {
            continue;
        }
        cublasLtMatmulAlgo_t algo{};
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            unsigned long long w = 0ULL;
            if (!(iss >> std::hex >> w)) {
                ok = false;
                break;
            }
            algo.data[i] = static_cast<std::uint64_t>(w);
        }
        if (ok) {
            c.algos[mortal_lt_cache_key(sig, k)] = algo;
            if (k.n >= 32 * kLen || (k.m != kC && k.n >= 32)) {
                c.canonical_mk_algos.emplace(mortal_lt_canonical_mk_key(sig, k), algo);
            }
        }
    }
}

void mortal_lt_persist_disk_locked(
    MortalLtDiskCache& c,
    const MortalDeviceSig& sig,
    const LtShapeKey& k,
    const cublasLtMatmulAlgo_t& algo
) {
    mortal_lt_load_disk_locked(c);
    const std::string key = mortal_lt_cache_key(sig, k);
    c.algos[key] = algo;
    c.canonical_mk_algos.emplace(mortal_lt_canonical_mk_key(sig, k), algo);
    if (c.path.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(c.path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(c.path, std::ios::app);
    if (!ofs.is_open()) {
        return;
    }
    char hex_buf[256];
    (void)std::snprintf(
        hex_buf,
        sizeof(hex_buf),
        "%s %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
        key.c_str(),
        static_cast<unsigned long long>(algo.data[0]),
        static_cast<unsigned long long>(algo.data[1]),
        static_cast<unsigned long long>(algo.data[2]),
        static_cast<unsigned long long>(algo.data[3]),
        static_cast<unsigned long long>(algo.data[4]),
        static_cast<unsigned long long>(algo.data[5]),
        static_cast<unsigned long long>(algo.data[6]),
        static_cast<unsigned long long>(algo.data[7])
    );
    ofs << hex_buf;
    ofs.flush();
}

struct HopperGraphKey {
    const float* obs = nullptr;
    const std::uint8_t* mask = nullptr;
    float* q46 = nullptr;
    std::int32_t* act = nullptr;
    int b_pad = 0;

    bool operator==(const HopperGraphKey& o) const noexcept {
        return obs == o.obs && mask == o.mask && q46 == o.q46 && act == o.act && b_pad == o.b_pad;
    }
};

struct HopperGraphKeyHash {
    Sz operator()(const HopperGraphKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = reinterpret_cast<Sz>(x.obs) * kMix;
        h ^= reinterpret_cast<Sz>(x.mask) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.q46) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.act) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.b_pad) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

struct MortalNetWorkspace {
    static constexpr int kNumBuckets = 14;
    static constexpr int kBuckets[kNumBuckets] =
        {16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    // Hopper GH200 (132 SMs, 50 MB L2): 256 -> N=256*34=8,704 (68x128 TMA WGMMA aligned,
    // 136 128x128 tiles = 1.03 waves across 132 SMs, 256/132 = 1.94 ca_resadd waves), AND
    // x_nlc (8.9 MB) + h_nlc_bf16 (4.5 MB) + col_bf16 (13.4 MB) = 26.7 MB << 50 MB L2!
    static constexpr int kHopperMaxChunk = 256;
    static constexpr int kNumHopperBuckets = 7;
    static constexpr int kHopperBuckets[kNumHopperBuckets] = {4, 8, 16, 32, 64, 128, 256};

    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* cublas_ws = nullptr;
    Sz cublas_ws_bytes = 0U;
    int max_b = 0;
    int chunk_cap = 0;
    bool is_hopper = false;
    MortalPrecision prec = MortalPrecision::Bf16;

    float* x_nlc = nullptr;  // [chunk_cap, 34, 256] FP32 residual stream
    float* h_nlc = nullptr;  // [chunk_cap, 34, 256] FP32 (when !Bf16)
    Bf16* h_nlc_bf16 = nullptr;  // [chunk_cap, 34, 256] BF16 (2x less DRAM & TMA/WGMMA!)
    float* col_f32 = nullptr;  // [chunk_cap * 34, 3036] (reused for 768!)
    Bf16* col_bf16 = nullptr;  // [chunk_cap * 34, 3036]
    float* head_conv_out = nullptr;  // [chunk_cap, 34, 32]
    Bf16* head_conv_bf16 = nullptr;  // [chunk_cap, 1088]
    float* phi = nullptr;  // [chunk_cap, 1024]
    float* raw47 = nullptr;  // [chunk_cap, 47]
    int* d_real_b = nullptr;  // [1] real batch count for padded Hopper CUDA Graphs

    // Non-Hopper (RTX 5070 etc.) bucketed CUDA Graph cache (unchanged path!)
    const float* g_obs = nullptr;
    const std::uint8_t* g_mask = nullptr;
    float* g_q46 = nullptr;
    std::int32_t* g_act = nullptr;
    cudaGraphExec_t graph_exec[kNumBuckets]{};

    // Hopper-isolated caches: autotuned cublasLt WGMMA plans + multi-chunk/Pass-2 CUDA Graphs
    std::unordered_map<LtShapeKey, LtPlanEntry, LtShapeKeyHash> lt_plans;
    std::unordered_map<HopperGraphKey, cudaGraphExec_t, HopperGraphKeyHash> hopper_graphs;

    void allocate(int max_batch, MortalPrecision p) {
        max_b = max_batch;
        prec = p;
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
                (void)cudaGetLastError();
                cc_major = 0;
            }
        } else {
            (void)cudaGetLastError();
        }
        is_hopper = (cc_major == 9);
        chunk_cap = is_hopper ? std::min(max_b, kHopperMaxChunk) : max_b;

        ck_bl(cublasCreate(&cublas), "mortal cublasCreate");
        // Hopper requires >=32 MiB cuBLAS workspace to unlock all sm_90a WGMMA / Stream-K kernels;
        // non-Hopper GPUs keep their exact 16 MiB workspace untouched.
        cublas_ws_bytes = is_hopper ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
        ck(cudaMalloc(&cublas_ws, cublas_ws_bytes), "mortal cublas ws");
        ck_bl(cublasSetWorkspace(cublas, cublas_ws, cublas_ws_bytes), "mortal setWorkspace");
        if (is_hopper) {
            ck_bl(cublasLtCreate(&cublas_lt), "mortal cublasLtCreate");
            ck(cudaMalloc(&d_real_b, sizeof(int)), "mortal d_real_b");
            ck(cudaMemset(d_real_b, 0, sizeof(int)), "mortal zero d_real_b");
        }
        const Sz b = static_cast<Sz>(chunk_cap);
        auto mal = [](auto*& ptr, Sz n) {
            ck(cudaMalloc(&ptr, n * sizeof(*ptr)), "mortal ws");
        };
        mal(x_nlc, b * kLen * kC);
        if (prec == MortalPrecision::Bf16) {
            mal(h_nlc_bf16, b * kLen * kC);
            mal(col_bf16, b * kLen * 3U * kInCh);
            mal(head_conv_bf16, b * kFlatDim);
        } else {
            mal(h_nlc, b * kLen * kC);
            mal(col_f32, b * kLen * 3U * kInCh);
        }
        mal(head_conv_out, b * kFlatDim);
        mal(phi, b * kFcDim);
        mal(raw47, b * kDqnOut);
    }

    ~MortalNetWorkspace() {
        for (int i = 0; i < kNumBuckets; ++i) {
            if (graph_exec[i] != nullptr) {
                (void)cudaGraphExecDestroy(graph_exec[i]);
                graph_exec[i] = nullptr;
            }
        }
        for (auto& kv : hopper_graphs) {
            if (kv.second != nullptr) {
                (void)cudaGraphExecDestroy(kv.second);
            }
        }
        hopper_graphs.clear();
        for (auto& kv : lt_plans) {
            if (kv.second.c_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.c_desc);
            }
            if (kv.second.b_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.b_desc);
            }
            if (kv.second.a_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.a_desc);
            }
            if (kv.second.op_desc != nullptr) {
                (void)cublasLtMatmulDescDestroy(kv.second.op_desc);
            }
        }
        lt_plans.clear();
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(d_real_b);
        fr(x_nlc);
        fr(h_nlc);
        fr(h_nlc_bf16);
        fr(col_f32);
        fr(col_bf16);
        fr(head_conv_out);
        fr(head_conv_bf16);
        fr(phi);
        fr(raw47);
        if (cublas_lt != nullptr) {
            (void)cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
        }
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
        fr(cublas_ws);
    }

    bool try_gemm_lt_bf16(
        int m_out,
        int n_rows,
        int k_in,
        const Bf16* w_bf16,
        const Bf16* a_bf16,
        void* c_out,
        bool out_bf16,
        cudaStream_t stream
    ) {
        if (!is_hopper || cublas_lt == nullptr || prec != MortalPrecision::Bf16) {
            return false;
        }
        const LtShapeKey key{m_out, n_rows, k_in, out_bf16 ? 1 : 0};
        auto it = lt_plans.find(key);
        if (it == lt_plans.end()) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (stream != nullptr) {
                (void)cudaStreamIsCapturing(stream, &cap_st);
            }
            if (cap_st != cudaStreamCaptureStatusNone) {
                return false;
            }
            LtPlanEntry p{};
            const cudaDataType_t c_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
            const cublasOperation_t op_a = CUBLAS_OP_T;
            const cublasOperation_t op_b = CUBLAS_OP_N;
            ck_bl(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "m lt op");
            ck_bl(
                cublasLtMatmulDescSetAttribute(
                    p.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &op_a,
                    sizeof(op_a)
                ),
                "m lt ta"
            );
            ck_bl(
                cublasLtMatmulDescSetAttribute(
                    p.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &op_b,
                    sizeof(op_b)
                ),
                "m lt tb"
            );
            const auto m_u64 = static_cast<std::uint64_t>(m_out);
            const auto n_u64 = static_cast<std::uint64_t>(n_rows);
            const auto k_u64 = static_cast<std::uint64_t>(k_in);
            const auto m_i64 = static_cast<std::int64_t>(m_out);
            const auto k_i64 = static_cast<std::int64_t>(k_in);
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, k_u64, m_u64, k_i64),
                "m lt layout a"
            );
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, k_u64, n_u64, k_i64),
                "m lt layout b"
            );
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.c_desc, c_dt, m_u64, n_u64, m_i64),
                "m lt layout c"
            );
            // Deterministic Hopper cublasLt algo selection (Fix 0.2 + ES-01 + ES-08):
            // 1. Enforce CUBLASLT_REDUCTION_SCHEME_NONE (zero split-K non-associativity!).
            // 2. Prefer exact cached (m,n,k) OR canonical (m,k) WGMMA algo across kHopperBuckets
            //    so every bucket uses the identical K-tile & accumulator order (wave == cont!).
            // 3. When HYDRA_GH200_LT_CACHE is set, autotune once with 5-iter median + RAII events
            //    and persist under mortal_v2 (with cc_maj/cc_min/sm_count); else rank-0 heuristic.
            const MortalDeviceSig sig = query_mortal_dev_sig();
            auto algo_is_valid_nosplitk = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
                std::int32_t splitk = 1;
                std::size_t sz_out = 0U;
                if (cublasLtMatmulAlgoConfigGetAttribute(
                        &cand,
                        CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                        &splitk,
                        sizeof(splitk),
                        &sz_out
                    ) == CUBLAS_STATUS_SUCCESS &&
                    splitk > 1) {
                    return false;
                }
                cublasLtMatmulHeuristicResult_t chk{};
                return cublasLtMatmulAlgoCheck(
                           cublas_lt,
                           p.op_desc,
                           p.a_desc,
                           p.b_desc,
                           p.c_desc,
                           p.c_desc,
                           &cand,
                           &chk
                       ) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= cublas_ws_bytes;
            };
            auto& dcache = mortal_lt_disk_cache();
            bool has_disk_cache_env = false;
            {
                std::lock_guard<std::mutex> lk(dcache.mu);
                mortal_lt_load_disk_locked(dcache);
                has_disk_cache_env = !dcache.path.empty();
                // First try canonical (m, k, out_bf16) algo so ALL n_rows buckets share 1 K-tile!
                const auto cmit =
                    dcache.canonical_mk_algos.find(mortal_lt_canonical_mk_key(sig, key));
                if (cmit != dcache.canonical_mk_algos.end() &&
                    algo_is_valid_nosplitk(cmit->second)) {
                    p.algo = cmit->second;
                    p.has_algo = true;
                }
                if (!p.has_algo) {
                    const auto dit = dcache.algos.find(mortal_lt_cache_key(sig, key));
                    if (dit != dcache.algos.end() && algo_is_valid_nosplitk(dit->second)) {
                        p.algo = dit->second;
                        p.has_algo = true;
                    }
                }
            }
            if (!p.has_algo) {
                cublasLtMatmulPreference_t pref = nullptr;
                ck_bl(cublasLtMatmulPreferenceCreate(&pref), "m lt pref");
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &cublas_ws_bytes,
                        sizeof(cublas_ws_bytes)
                    ),
                    "m lt pref ws"
                );
                const std::uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref,
                        CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                        &red_mask,
                        sizeof(red_mask)
                    ),
                    "m lt pref red"
                );
                constexpr int kMaxCand = 16;
                cublasLtMatmulHeuristicResult_t heur[kMaxCand]{};
                int n_found = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    cublas_lt,
                    p.op_desc,
                    p.a_desc,
                    p.b_desc,
                    p.c_desc,
                    p.c_desc,
                    pref,
                    kMaxCand,
                    heur,
                    &n_found
                );
                (void)cublasLtMatmulPreferenceDestroy(pref);
                if (hst == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                    const float alpha = 1.0F;
                    const float beta = 0.0F;
                    if (!has_disk_cache_env || n_found == 1) {
                        for (int i = 0; i < n_found; ++i) {
                            if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
                                heur[i].workspaceSize <= cublas_ws_bytes &&
                                algo_is_valid_nosplitk(heur[i].algo)) {
                                p.algo = heur[i].algo;
                                p.has_algo = true;
                                break;
                            }
                        }
                    } else {
                        ScopedCudaEvent ev0{};
                        ScopedCudaEvent ev1{};
                        float best_ms = 1.0e30F;
                        for (int i = 0; i < n_found; ++i) {
                            if (heur[i].state != CUBLAS_STATUS_SUCCESS ||
                                heur[i].workspaceSize > cublas_ws_bytes ||
                                !algo_is_valid_nosplitk(heur[i].algo)) {
                                continue;
                            }
                            const cublasStatus_t wst = cublasLtMatmul(
                                cublas_lt,
                                p.op_desc,
                                &alpha,
                                w_bf16,
                                p.a_desc,
                                a_bf16,
                                p.b_desc,
                                &beta,
                                c_out,
                                p.c_desc,
                                c_out,
                                p.c_desc,
                                &heur[i].algo,
                                cublas_ws,
                                cublas_ws_bytes,
                                stream
                            );
                            if (wst != CUBLAS_STATUS_SUCCESS) {
                                continue;
                            }
                            constexpr int kReps = 5;
                            float samples[kReps]{};
                            bool ok = true;
                            for (int rep = 0; rep < kReps; ++rep) {
                                ck(cudaEventRecord(ev0.ev, stream), "m lt rec0");
                                if (cublasLtMatmul(
                                        cublas_lt,
                                        p.op_desc,
                                        &alpha,
                                        w_bf16,
                                        p.a_desc,
                                        a_bf16,
                                        p.b_desc,
                                        &beta,
                                        c_out,
                                        p.c_desc,
                                        c_out,
                                        p.c_desc,
                                        &heur[i].algo,
                                        cublas_ws,
                                        cublas_ws_bytes,
                                        stream
                                    ) != CUBLAS_STATUS_SUCCESS) {
                                    ok = false;
                                    break;
                                }
                                ck(cudaEventRecord(ev1.ev, stream), "m lt rec1");
                                ck(cudaEventSynchronize(ev1.ev), "m lt sync");
                                ck(cudaEventElapsedTime(&samples[rep], ev0.ev, ev1.ev),
                                   "m lt elapsed");
                            }
                            if (!ok) {
                                continue;
                            }
                            std::sort(samples, samples + kReps);
                            const float med_ms = samples[kReps / 2];
                            if (med_ms < best_ms) {
                                best_ms = med_ms;
                                p.algo = heur[i].algo;
                                p.has_algo = true;
                            }
                        }
                    }
                    if (p.has_algo) {
                        std::lock_guard<std::mutex> lk(dcache.mu);
                        mortal_lt_persist_disk_locked(dcache, sig, key, p.algo);
                    }
                }
            }
            it = lt_plans.emplace(key, p).first;
        }
        const LtPlanEntry& pl = it->second;
        if (!pl.has_algo) {
            return false;
        }
        const float alpha = 1.0F;
        const float beta = 0.0F;
        ck_bl(
            cublasLtMatmul(
                cublas_lt,
                pl.op_desc,
                &alpha,
                w_bf16,
                pl.a_desc,
                a_bf16,
                pl.b_desc,
                &beta,
                c_out,
                pl.c_desc,
                c_out,
                pl.c_desc,
                &pl.algo,
                cublas_ws,
                cublas_ws_bytes,
                stream
            ),
            "mortal lt gemm"
        );
        return true;
    }

    void gemm_tn_bf16_out(
        int m_out,
        int n_rows,
        int k_in,
        const Bf16* w_bf16,
        const Bf16* a_bf16,
        Bf16* c_bf16,
        cudaStream_t stream
    ) {
        if (try_gemm_lt_bf16(m_out, n_rows, k_in, w_bf16, a_bf16, c_bf16, true, stream)) {
            return;
        }
        const float alpha = 1.0F;
        const float beta = 0.0F;
        ck_bl(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                m_out,
                n_rows,
                k_in,
                &alpha,
                w_bf16,
                CUDA_R_16BF,
                k_in,
                a_bf16,
                CUDA_R_16BF,
                k_in,
                &beta,
                c_bf16,
                CUDA_R_16BF,
                m_out,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ),
            "mortal gemm bf16->bf16"
        );
    }

    void gemm_tn(
        int m_out,
        int n_rows,
        int k_in,
        const float* w_f32,
        const Bf16* w_bf16,
        const float* a_f32,
        const Bf16* a_bf16,
        float* c_f32,
        cudaStream_t stream
    ) {
        const float alpha = 1.0F;
        const float beta = 0.0F;
        if (prec == MortalPrecision::Bf16 && w_bf16 != nullptr && a_bf16 != nullptr) {
            if (try_gemm_lt_bf16(m_out, n_rows, k_in, w_bf16, a_bf16, c_f32, false, stream)) {
                return;
            }
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w_bf16,
                    CUDA_R_16BF,
                    k_in,
                    a_bf16,
                    CUDA_R_16BF,
                    k_in,
                    &beta,
                    c_f32,
                    CUDA_R_32F,
                    m_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "mortal gemm bf16"
            );
        } else {
            const cublasComputeType_t ct = (prec == MortalPrecision::Tf32)
                ? CUBLAS_COMPUTE_32F_FAST_TF32
                : CUBLAS_COMPUTE_32F_PEDANTIC;
            ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w_f32,
                    CUDA_R_32F,
                    k_in,
                    a_f32,
                    CUDA_R_32F,
                    k_in,
                    &beta,
                    c_f32,
                    CUDA_R_32F,
                    m_out,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "mortal gemm f32"
            );
        }
    }
};

void run_mortal_net_forward_eager(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    const int* d_real_b,
    cudaStream_t stream
) {
    ck_bl(cublasSetStream(ws.cublas, stream), "mortal setStream");
    const int n_tok = B * kLen;
    const bool is_bf16 = (ws.prec == MortalPrecision::Bf16);
    void* const next_col =
        is_bf16 ? static_cast<void*>(ws.col_bf16) : static_cast<void*>(ws.col_f32);
    const void* const h_ptr =
        is_bf16 ? static_cast<const void*>(ws.h_nlc_bf16) : static_cast<const void*>(ws.h_nlc);

    // 1. Stem: Conv1d(1012 -> 256, k=3, pad=1, bias=False) -> FP32 x_nlc
    if (ws.is_hopper) {
        mortal_stem_im2col_tiled_kernel<<<static_cast<unsigned int>(B * 32), 256U, 0U, stream>>>(
            {d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B}
        );
    } else {
        mortal_stem_im2col_kernel<<<static_cast<unsigned int>(n_tok), 256U, 0U, stream>>>(
            {d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B}
        );
    }
    ws.gemm_tn(
        kC,
        n_tok,
        3 * kInCh,
        w.stem_w_f32,
        w.stem_w_bf16,
        ws.col_f32,
        ws.col_bf16,
        ws.x_nlc,
        stream
    );

    const int hopper_bn_chunks = (B <= 16) ? 34 : ((B <= 64) ? 9 : 4);
    auto launch_bn_mish = [&](const float* xf, const Bf16* xb, const float* sc, const float* sh) {
        if (ws.is_hopper && is_bf16) {
            mortal_bn_mish_im2col_hopper_kernel<<<
                static_cast<unsigned int>(B * hopper_bn_chunks),
                32U,
                0U,
                stream>>>({xf, xb, sc, sh, ws.col_bf16, B, hopper_bn_chunks});
        } else {
            mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
                {xf, xb, sc, sh, ws.col_f32, ws.col_bf16, B}
            );
        }
    };

    // Prime block 0's BN0 + Mish + im2col once; blocks 0..53 fuse CA+ResAdd with NEXT BN0+Mish+im2col!
    launch_bn_mish(ws.x_nlc, nullptr, w.blocks[0].bn0_s, w.blocks[0].bn0_b);

    // 2. 54 Pre-Activation Residual Blocks (Conv0 -> BN1+Mish+im2col -> Conv1 -> Fused CA+ResAdd+NextBN0!)
    for (int b = 0; b < kBlocks; ++b) {
        const auto& bw = w.blocks[b];
        if (is_bf16) {
            ws.gemm_tn_bf16_out(
                kC,
                n_tok,
                3 * kC,
                bw.conv0_w_bf16,
                ws.col_bf16,
                ws.h_nlc_bf16,
                stream
            );
            launch_bn_mish(nullptr, ws.h_nlc_bf16, bw.bn1_s, bw.bn1_b);
            ws.gemm_tn_bf16_out(
                kC,
                n_tok,
                3 * kC,
                bw.conv1_w_bf16,
                ws.col_bf16,
                ws.h_nlc_bf16,
                stream
            );
        } else {
            ws.gemm_tn(
                kC,
                n_tok,
                3 * kC,
                bw.conv0_w_f32,
                nullptr,
                ws.col_f32,
                nullptr,
                ws.h_nlc,
                stream
            );
            mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
                {ws.h_nlc, nullptr, bw.bn1_s, bw.bn1_b, ws.col_f32, nullptr, B}
            );
            ws.gemm_tn(
                kC,
                n_tok,
                3 * kC,
                bw.conv1_w_f32,
                nullptr,
                ws.col_f32,
                nullptr,
                ws.h_nlc,
                stream
            );
        }
        const float* const n_s = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_s : w.head_bn_s;
        const float* const n_b = (b + 1 < kBlocks) ? w.blocks[b + 1].bn0_b : w.head_bn_b;
        const CaResAddFusedArgs ca_args{
            ws.x_nlc,
            h_ptr,
            bw.ca_fc0_w,
            bw.ca_fc0_b,
            bw.ca_fc1_w,
            bw.ca_fc1_b,
            n_s,
            n_b,
            next_col,
            B,
            is_bf16
        };
        if (ws.is_hopper && is_bf16) {
            mortal_ca_resadd_hopper_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
                ca_args
            );
        } else {
            mortal_ca_resadd_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(ca_args);
        }
    }

    // 3. ResNet Head (head_bn + Mish + im2col already produced by block 53's fused CA kernel!)
    ws.gemm_tn(
        kHeadCh,
        n_tok,
        3 * kC,
        w.head_conv_w_f32,
        w.head_conv_w_bf16,
        ws.col_f32,
        ws.col_bf16,
        ws.head_conv_out,
        stream
    );
    {
        const Sz tot = static_cast<Sz>(B) * kFlatDim;
        const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
        mortal_bias_mish_kernel<<<blks, 256U, 0U, stream>>>(
            {ws.head_conv_out, ws.head_conv_bf16, w.head_conv_b, n_tok, kHeadCh}
        );
    }
    ws.gemm_tn(
        kFcDim,
        B,
        kFlatDim,
        w.head_fc_w_f32,
        w.head_fc_w_bf16,
        ws.head_conv_out,
        ws.head_conv_bf16,
        ws.phi,
        stream
    );
    {
        const Sz tot = static_cast<Sz>(B) * kFcDim;
        const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
        mortal_bias_mish_kernel<<<blks, 256U, 0U, stream>>>(
            {ws.phi, nullptr, w.head_fc_b, B, kFcDim}
        );
    }

    // 4. Dueling DQN Head (always FP32 for exact Q-value precision!)
    ws.gemm_tn(kDqnOut, B, kFcDim, w.dqn_w_f32, nullptr, ws.phi, nullptr, ws.raw47, stream);
    mortal_dueling_dqn_kernel<<<static_cast<unsigned int>(B), 64U, 0U, stream>>>(
        {ws.raw47, w.dqn_b, d_mask46, d_q46_out, d_act_out, d_real_b, B}
    );
}

void run_mortal_hopper_chunk(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int cur_b,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    if (stream != nullptr) {
        int b_pad = -1;
        for (int i = 0; i < MortalNetWorkspace::kNumHopperBuckets; ++i) {
            if (cur_b <= MortalNetWorkspace::kHopperBuckets[i]) {
                if (MortalNetWorkspace::kHopperBuckets[i] <= ws.chunk_cap) {
                    b_pad = MortalNetWorkspace::kHopperBuckets[i];
                }
                break;
            }
        }
        if (b_pad > 0) {
            const HopperGraphKey key{d_obs_nchw, d_mask46, d_q46_out, d_act_out, b_pad};
            auto it = ws.hopper_graphs.find(key);
            if (it != ws.hopper_graphs.end() || ws.hopper_graphs.size() < 256U) {
                mortal_set_real_b_kernel<<<1U, 32U, 0U, stream>>>(ws.d_real_b, cur_b);
                if (it == ws.hopper_graphs.end()) {
                    // Warm up eagerly once to autotune cublasLt plans for b_pad before capture!
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    cudaGraph_t graph = nullptr;
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                       "mortal hopper graph begin");
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        ws.d_real_b,
                        stream
                    );
                    ck(cudaStreamEndCapture(stream, &graph), "mortal hopper graph end");
                    cudaGraphExec_t exec = nullptr;
                    ck(cudaGraphInstantiate(&exec, graph, 0ULL), "mortal hopper graph instantiate");
                    (void)cudaGraphDestroy(graph);
                    ws.hopper_graphs.emplace(key, exec);
                    // Eager warm-up already wrote outputs for this call; skip redundant launch!
                    return;
                }
                ck(cudaGraphLaunch(it->second, stream), "mortal hopper graph launch");
                return;
            }
        }
    }
    run_mortal_net_forward_eager(
        w,
        ws,
        d_obs_nchw,
        d_mask46,
        cur_b,
        d_q46_out,
        d_act_out,
        nullptr,
        stream
    );
}

void run_mortal_net_forward(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
) {
    if (B <= 0) {
        return;
    }
    if (B > ws.max_b) {
        throw std::invalid_argument("run_mortal_net_forward: B exceeds max_batch");
    }
    // Hopper sm_90a isolated path: L2-resident <=396-lane chunks + autotuned cublasLt WGMMA +
    // cached CUDA Graphs for BOTH Pass-1 slices and Pass-2 Riichi/Kan batches!
    if (ws.is_hopper) {
        for (int off = 0; off < B; off += ws.chunk_cap) {
            const int cur_b = std::min(ws.chunk_cap, B - off);
            const float* obs_s = d_obs_nchw + static_cast<Sz>(off) * static_cast<Sz>(kInCh * kLen);
            const std::uint8_t* mask_s = d_mask46 + static_cast<Sz>(off) * kActSpace;
            float* q46_s =
                (d_q46_out != nullptr) ? (d_q46_out + static_cast<Sz>(off) * kActSpace) : nullptr;
            std::int32_t* act_s = (d_act_out != nullptr) ? (d_act_out + off) : nullptr;
            run_mortal_hopper_chunk(w, ws, obs_s, mask_s, cur_b, q46_s, act_s, stream);
        }
        return;
    }
    // Non-Hopper (RTX 5070 etc.): exact bucketed CUDA Graph path on fixed Pass-1 buffers!
    if (stream != nullptr) {
        int b_idx = -1;
        for (int i = 0; i < MortalNetWorkspace::kNumBuckets; ++i) {
            if (B <= MortalNetWorkspace::kBuckets[i]) {
                if (MortalNetWorkspace::kBuckets[i] <= ws.max_b) {
                    b_idx = i;
                }
                break;
            }
        }
        if (b_idx >= 0) {
            if (ws.g_obs == nullptr) {
                ws.g_obs = d_obs_nchw;
                ws.g_mask = d_mask46;
                ws.g_q46 = d_q46_out;
                ws.g_act = d_act_out;
            }
            if (d_obs_nchw == ws.g_obs && d_mask46 == ws.g_mask && d_q46_out == ws.g_q46 &&
                d_act_out == ws.g_act) {
                if (ws.graph_exec[b_idx] == nullptr) {
                    const int b_pad = MortalNetWorkspace::kBuckets[b_idx];
                    // One eager warm-up ensures cuBLAS kernels/heuristics are initialized before capture.
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        nullptr,
                        stream
                    );
                    cudaGraph_t graph = nullptr;
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                       "mortal graph begin");
                    run_mortal_net_forward_eager(
                        w,
                        ws,
                        d_obs_nchw,
                        d_mask46,
                        b_pad,
                        d_q46_out,
                        d_act_out,
                        nullptr,
                        stream
                    );
                    ck(cudaStreamEndCapture(stream, &graph), "mortal graph end");
                    ck(cudaGraphInstantiate(&ws.graph_exec[b_idx], graph, 0ULL),
                       "mortal graph instantiate");
                    (void)cudaGraphDestroy(graph);
                    // Eager warm-up already wrote outputs for this call; skip redundant launch!
                    return;
                }
                ck(cudaGraphLaunch(ws.graph_exec[b_idx], stream), "mortal graph launch");
                return;
            }
        }
    }
    run_mortal_net_forward_eager(
        w,
        ws,
        d_obs_nchw,
        d_mask46,
        B,
        d_q46_out,
        d_act_out,
        nullptr,
        stream
    );
}

MortalNetWeights* create_mortal_weights(const std::string& path, bool need_bf16) {
    auto* w = new MortalNetWeights();
    try {
        w->load(path, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_mortal_weights(MortalNetWeights* w) {
    delete w;
}

MortalNetWorkspace* create_mortal_workspace(int max_batch, MortalPrecision prec) {
    auto* ws = new MortalNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_mortal_workspace(MortalNetWorkspace* ws) {
    delete ws;
}

}  // namespace hydra3::ext::mortal_detail
