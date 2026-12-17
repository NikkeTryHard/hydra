// 100% GPU CUDA/cuBLAS Mortal v4 (`0308`, b54c256) Neural Backbone + Dueling DQN.
// Zero CPU inference, zero stack spills (STACK: 0), supports pedantic FP32, TF32, and BF16 TC.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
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

constexpr int kStemKRaw = 3 * kInCh;  // 3036
constexpr int kHopperStemKPad = 3040;  // +4 zero BF16s (3040 % 16 == 0, 16B TMA/WGMMA aligned)
constexpr int kHopperMaxChunkBf16 = 384;  // 38.25 MiB (40.1 MB) active WS < 50 MB GH200 L2
constexpr int kHopperMaxChunkF32 = 512;  // Full 128x128/256x64 FP32 FFMA occupancy on 132 SMs
constexpr int kHopperCaBf16RowU4 = 36;  // 32 + 4 uint4 pad (+16 banks/row -> 0 bank conflicts)
constexpr int kHopperCaBf16RowBf16x2 = kHopperCaBf16RowU4 * 4;  // 144 bfloat162/row

bool query_is_hopper_device() noexcept {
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
    return cc_major == 9;
}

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
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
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

struct StemIm2ColTiledArgs {
    const float* obs_nchw;  // [B, 1012, 34]
    float* col_f32;  // [B * 34, 3036] (when !use_bf16)
    Bf16* col_bf16;  // [B * 34, k_stride] (3040 on Hopper BF16)
    const int* d_real_b;  // optional device scalar real batch (< B for padded CUDA Graph buckets)
    int B;
    int k_stride;  // 3040 for Hopper BF16 (16B TMA aligned), 3036 for FP32/TF32
};

// Hopper sm_90a 100%-coalesced 1-read-per-element tiled stem im2col (eliminates 32x strided
// NCHW reads + 3x redundant loads via 4.5 KB bank-conflict-free SMEM transpose, STACK: 0!).
// In BF16 mode (k_stride=3040), tile 31 lanes 20..23 zero-pad columns [3036..3039] in the same
// warp transaction so cuBLASLt unlocks native sm_90a TMA/WGMMA (zero math change!).
// Grid: (B * 32) channel tiles of 32 ch each (32 * 32 = 1024 >= 1012), Block: 256 (8 warps).
__global__ void __launch_bounds__(256, 4) mortal_stem_im2col_tiled_kernel(StemIm2ColTiledArgs a) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk >> 5;
    if (b >= a.B) {
        return;
    }
    const int tile = blk & 31;
    const int c0 = tile << 5;
    const int c_rem = kInCh - c0;
    const int n_ch = (c_rem < 32) ? c_rem : 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
    const Sz k_stride_sz = static_cast<Sz>(a.k_stride);
    const int pad_k = a.k_stride - kStemKRaw;
    const bool write_pad =
        (a.col_bf16 != nullptr) && (tile == 31) && (lane >= n_ch) && (lane < n_ch + pad_k);

    if (b >= real_b) {
        const Bf16 z = __float2bfloat16(0.0F);
        if (lane < n_ch) {
            const int c = c0 + lane;
            for (int l = warp; l < kLen; l += 8) {
                const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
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
        } else if (write_pad) {
            const Sz pad_col = static_cast<Sz>(kStemKRaw + (lane - n_ch));
            for (int l = warp; l < kLen; l += 8) {
                const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
                a.col_bf16[row_off + pad_col] = z;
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
            const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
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
    } else if (write_pad) {
        const Bf16 z = __float2bfloat16(0.0F);
        const Sz pad_col = static_cast<Sz>(kStemKRaw + (lane - n_ch));
        for (int l = warp; l < kLen; l += 8) {
            const Sz row_off = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * k_stride_sz;
            a.col_bf16[row_off + pad_col] = z;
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

__device__ __forceinline__ float4 unpack_bf16x4(std::uint32_t lo, std::uint32_t hi) noexcept {
    __nv_bfloat162 b0;
    __nv_bfloat162 b1;
    *reinterpret_cast<std::uint32_t*>(&b0) = lo;
    *reinterpret_cast<std::uint32_t*>(&b1) = hi;
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 pack_bf16x4(float v0, float v1, float v2, float v3) noexcept {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    return make_uint2(
        *reinterpret_cast<const std::uint32_t*>(&b0),
        *reinterpret_cast<const std::uint32_t*>(&b1)
    );
}

// Hopper sm_90a 4-warp (128-thread/CTA) 128-bit vectorized uint4/float4 BN+Mish+3-tap im2col.
// Eliminates 1-warp/CTA occupancy stall (12.5% -> 50%+) and redundant halo Mish evals via tiny
// bank-conflict-free dynamic uint4 SMEM tile (<= 9.7 KB/CTA), keeping STACK: 0!
__global__ void __launch_bounds__(128, 8) mortal_bn_mish_im2col_hopper_kernel(
    BnMishIm2ColHopperArgs a
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk / a.chunks_per_b;
    const int ch = blk - b * a.chunks_per_b;
    if (b >= a.B) {
        return;
    }
    const int step = (kLen + a.chunks_per_b - 1) / a.chunks_per_b;
    const int l_begin = ch * step;
    if (l_begin >= kLen) {
        return;
    }
    const int l_end = (l_begin + step < kLen) ? (l_begin + step) : kLen;
    const int l_lo = (l_begin > 0) ? (l_begin - 1) : 0;
    const int l_hi = (l_end < kLen) ? (l_end + 1) : kLen;
    const int n_eval = l_hi - l_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2);
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(a.scale) + lane * 2 + 1);
    const float4 sh0 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2);
    const float4 sh1 = __ldg(reinterpret_cast<const float4*>(a.shift) + lane * 2 + 1);

    const Sz b_off = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    const float* xb_f32 = (a.x_f32 != nullptr) ? (a.x_f32 + b_off) : nullptr;
    const Bf16* xb_bf16 = (a.x_bf16 != nullptr) ? (a.x_bf16 + b_off) : nullptr;
    auto* col_u4 = reinterpret_cast<uint4*>(a.col_bf16);

    extern __shared__ uint4 s_bn_mish_y[];  // [n_eval][32], 16B aligned, bank-conflict-free!

    for (int r = warp; r < n_eval; r += 4) {
        const int l = l_lo + r;
        float4 x0{};
        float4 x1{};
        if (xb_bf16 != nullptr) {
            const uint4 u =
                __ldg(reinterpret_cast<const uint4*>(xb_bf16 + static_cast<Sz>(l) * kC) + lane);
            x0 = unpack_bf16x4(u.x, u.y);
            x1 = unpack_bf16x4(u.z, u.w);
        } else {
            const auto* f4 =
                reinterpret_cast<const float4*>(xb_f32 + static_cast<Sz>(l) * kC) + lane * 2;
            x0 = __ldg(f4);
            x1 = __ldg(f4 + 1);
        }
        const uint2 y0 = pack_bf16x4(
            mish_f32(fmaf(x0.x, sc0.x, sh0.x)),
            mish_f32(fmaf(x0.y, sc0.y, sh0.y)),
            mish_f32(fmaf(x0.z, sc0.z, sh0.z)),
            mish_f32(fmaf(x0.w, sc0.w, sh0.w))
        );
        const uint2 y1 = pack_bf16x4(
            mish_f32(fmaf(x1.x, sc1.x, sh1.x)),
            mish_f32(fmaf(x1.y, sc1.y, sh1.y)),
            mish_f32(fmaf(x1.z, sc1.z, sh1.z)),
            mish_f32(fmaf(x1.w, sc1.w, sh1.w))
        );
        s_bn_mish_y[r * 32 + lane] = make_uint4(y0.x, y0.y, y1.x, y1.y);
    }
    __syncthreads();

    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    if (l_end - l_begin == 1) {
        if (warp < 3) {
            const int l = l_begin;
            const int tap_l = l + (warp - 1);
            const uint4 val =
                (tap_l >= 0 && tap_l < kLen) ? s_bn_mish_y[(tap_l - l_lo) * 32 + lane] : z4;
            const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
            col_u4[row_u4 + static_cast<Sz>(warp) * 32U + static_cast<Sz>(lane)] = val;
        }
    } else {
        for (int l = l_begin + warp; l < l_end; l += 4) {
            const int r = l - l_lo;
            const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
            col_u4[row_u4 + static_cast<Sz>(lane)] =
                (l > 0) ? s_bn_mish_y[(r - 1) * 32 + lane] : z4;
            col_u4[row_u4 + 32U + static_cast<Sz>(lane)] = s_bn_mish_y[r * 32 + lane];
            col_u4[row_u4 + 64U + static_cast<Sz>(lane)] =
                (l + 1 < kLen) ? s_bn_mish_y[(r + 1) * 32 + lane] : z4;
        }
    }
}

struct BnMishIm2ColHopperF32Args {
    const float* x_f32;  // [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    float* col_f32;  // [B * 34, 768]
    int B;
    int chunks_per_b;
};

// Hopper sm_90a 4-warp (128-thread/CTA) 128-bit vectorized float4 BN+Mish+3-tap im2col for strict
// IEEE FP32 / TF32. Two 64-thread groups process 2 rows in parallel across all 64 float4 channel
// quads (256 ch) with 100% coalesced 128-bit loads/stores and bank-conflict-free SMEM, STACK: 0!
__global__ void __launch_bounds__(128, 8) mortal_bn_mish_im2col_hopper_f32_kernel(
    BnMishIm2ColHopperF32Args a
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int b = blk / a.chunks_per_b;
    const int ch = blk - b * a.chunks_per_b;
    if (b >= a.B) {
        return;
    }
    const int step = (kLen + a.chunks_per_b - 1) / a.chunks_per_b;
    const int l_begin = ch * step;
    if (l_begin >= kLen) {
        return;
    }
    const int l_end = (l_begin + step < kLen) ? (l_begin + step) : kLen;
    const int l_lo = (l_begin > 0) ? (l_begin - 1) : 0;
    const int l_hi = (l_end < kLen) ? (l_end + 1) : kLen;
    const int n_eval = l_hi - l_lo;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_grp = tid >> 6;  // 0 or 1 (2 rows in parallel per CTA)
    const int f4_col = tid & 63;  // 0..63 (256 channels / 4)

    const float4 sc = __ldg(reinterpret_cast<const float4*>(a.scale) + f4_col);
    const float4 sh = __ldg(reinterpret_cast<const float4*>(a.shift) + f4_col);

    const Sz b_off_f4 = static_cast<Sz>(b) * static_cast<Sz>(kLen * 64);
    const auto* xb_f4 = reinterpret_cast<const float4*>(a.x_f32) + b_off_f4;
    auto* col_f4 = reinterpret_cast<float4*>(a.col_f32);

    extern __shared__ float4 s_bn_mish_f4[];  // [n_eval][64], 16B aligned, bank-conflict-free!

    for (int r = row_grp; r < n_eval; r += 2) {
        const int l = l_lo + r;
        const float4 xv = __ldg(xb_f4 + static_cast<Sz>(l) * 64U + static_cast<Sz>(f4_col));
        s_bn_mish_f4[r * 64 + f4_col] = make_float4(
            mish_f32(fmaf(xv.x, sc.x, sh.x)),
            mish_f32(fmaf(xv.y, sc.y, sh.y)),
            mish_f32(fmaf(xv.z, sc.z, sh.z)),
            mish_f32(fmaf(xv.w, sc.w, sh.w))
        );
    }
    __syncthreads();

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int l = l_begin + row_grp; l < l_end; l += 2) {
        const int r = l - l_lo;
        const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
        col_f4[row_f4 + static_cast<Sz>(f4_col)] =
            (l > 0) ? s_bn_mish_f4[(r - 1) * 64 + f4_col] : z4;
        col_f4[row_f4 + 64U + static_cast<Sz>(f4_col)] = s_bn_mish_f4[r * 64 + f4_col];
        col_f4[row_f4 + 128U + static_cast<Sz>(f4_col)] =
            (l + 1 < kLen) ? s_bn_mish_f4[(r + 1) * 64 + f4_col] : z4;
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

struct CaResAddHopperArgs {
    float* x_nlc;  // [B, 34, 256] FP32 residual stream (updated in-place!)
    const Bf16* h_bf16;  // [B, 34, 256] BF16
    const float* fc0_w;  // [16, 256]
    const float* fc0_b;  // [16]
    const float* fc1_w;  // [256, 16]
    const float* fc1_b;  // [256]
    const float* next_bn_s;  // [256] (next block bn0_s or head_bn_s)
    const float* next_bn_b;  // [256] (next block bn0_b or head_bn_b)
    Bf16* next_col;  // [B * 34, 768] BF16
    int B;
    int c_splits;  // power of 2 in {1, 2, 4, 8}; partitions C=256 across blockIdx.y
};

// Hopper sm_90a 17-warp (544-thread/CTA), 128-bit uint4/float4 fused CA + ResAdd + NextBN+Mish+im2col!
// - 17 warps cover kLen=34 in 2 exact full passes (c_splits==1) or 1 exact pass (c_splits==2) with
//   ZERO warp-tail idle iterations (eliminates 34 % 16 == 2 14/16-warp stall in Pass-3!).
// - Splits C=256 across grid.y (c_splits in {1,2,4,8}) for B<=64 so Pass-2 batches saturate SMs.
// - Zero SMEM bank conflicts across all phases: s_h padded to 36 uint4/row (+16 banks/row),
//   32-bit bfloat162 4-quarter reduction (zero LDS.U16, 2x fewer SMEM loads), and split
//   s_gate_lo/s_gate_hi (eliminates 2-way gate_f4 stride-2 conflicts!).
// - 100% coalesced float4 fc0 (16 full warps) & fc1 (4-lane shuffle) kills strided L1/L2 stalls.
// - Register-scoped two-half (4+4 ch) Step 5 keeps peak live regs <= 56 (STACK: 0 at 2 CTAs/SM!).
__global__ void __launch_bounds__(544, 2) mortal_ca_resadd_hopper_kernel(CaResAddHopperArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    if (b >= a.B || sp >= a.c_splits) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    auto* xb_f4 = reinterpret_cast<float4*>(a.x_nlc + base);
    const auto* hb_u4 = reinterpret_cast<const uint4*>(a.h_bf16 + base);
    auto* col_u4 = reinterpret_cast<uint4*>(a.next_col);

    alignas(16) __shared__ uint4 s_h[kLen][kHopperCaBf16RowU4];  // 19,584 B (reused for im2col!)
    alignas(16) __shared__ float s_avg[kC];  // 1,024 B
    alignas(16) __shared__ float s_mx[kC];  // 1,024 B
    alignas(16) __shared__ float s_psum[3][kC];  // 3,072 B (quarters 1..3 partial sums)
    alignas(16) __shared__ float s_pmx[3][kC];  // 3,072 B (quarters 1..3 partial maxes)
    alignas(16) __shared__ float s_h1_avg[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_h1_mx[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_gate_lo[132];  // 528 B (+4 pad shifts s_gate_hi by +4 banks)
    alignas(16) __shared__ float s_gate_hi[128];  // 512 B

    // 17 warps x 2 exact full passes cover all 34 rows with zero idle warps!
    s_h[warp][lane] = __ldg(hb_u4 + static_cast<Sz>(warp) * 32U + static_cast<Sz>(lane));
    s_h[warp + 17][lane] = __ldg(hb_u4 + static_cast<Sz>(warp + 17) * 32U + static_cast<Sz>(lane));
    __syncthreads();

    // 4-quarter x 32-bit bfloat162 vectorized FP32 reduction across l=0..33 (0 bank conflicts!)
    {
        float psum_a = 0.0F;
        float psum_b = 0.0F;
        float pmx_a = -1.0e30F;
        float pmx_b = -1.0e30F;
        const int pair = tid & 127;
        const int q = tid >> 7;
        if (tid < 512) {
            const auto* s_h2 = reinterpret_cast<const __nv_bfloat162*>(s_h);
            const int l0 = (q == 0) ? 0 : ((q == 1) ? 9 : ((q == 2) ? 17 : 26));
            float sa0 = 0.0F;
            float sa1 = 0.0F;
            float sb0 = 0.0F;
            float sb1 = 0.0F;
            float ma0 = -1.0e30F;
            float ma1 = -1.0e30F;
            float mb0 = -1.0e30F;
            float mb1 = -1.0e30F;
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float2 f0 =
                    __bfloat1622float2(s_h2[(l0 + j) * kHopperCaBf16RowBf16x2 + pair]);
                const float2 f1 =
                    __bfloat1622float2(s_h2[(l0 + j + 1) * kHopperCaBf16RowBf16x2 + pair]);
                sa0 += f0.x;
                sb0 += f0.y;
                sa1 += f1.x;
                sb1 += f1.y;
                ma0 = fmaxf(ma0, f0.x);
                mb0 = fmaxf(mb0, f0.y);
                ma1 = fmaxf(ma1, f1.x);
                mb1 = fmaxf(mb1, f1.y);
            }
            psum_a = sa0 + sa1;
            psum_b = sb0 + sb1;
            pmx_a = fmaxf(ma0, ma1);
            pmx_b = fmaxf(mb0, mb1);
            if ((q & 1) == 0) {
                const float2 f8 =
                    __bfloat1622float2(s_h2[(l0 + 8) * kHopperCaBf16RowBf16x2 + pair]);
                psum_a += f8.x;
                psum_b += f8.y;
                pmx_a = fmaxf(pmx_a, f8.x);
                pmx_b = fmaxf(pmx_b, f8.y);
            }
            if (q > 0) {
                reinterpret_cast<float2*>(s_psum[q - 1])[pair] = make_float2(psum_a, psum_b);
                reinterpret_cast<float2*>(s_pmx[q - 1])[pair] = make_float2(pmx_a, pmx_b);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float2 p1 = reinterpret_cast<const float2*>(s_psum[0])[pair];
            const float2 p2 = reinterpret_cast<const float2*>(s_psum[1])[pair];
            const float2 p3 = reinterpret_cast<const float2*>(s_psum[2])[pair];
            const float inv_len = 1.0F / static_cast<float>(kLen);
            reinterpret_cast<float2*>(s_avg)[pair] = make_float2(
                ((psum_a + p1.x) + (p2.x + p3.x)) * inv_len,
                ((psum_b + p1.y) + (p2.y + p3.y)) * inv_len
            );
            const float2 m1 = reinterpret_cast<const float2*>(s_pmx[0])[pair];
            const float2 m2 = reinterpret_cast<const float2*>(s_pmx[1])[pair];
            const float2 m3 = reinterpret_cast<const float2*>(s_pmx[2])[pair];
            reinterpret_cast<float2*>(s_mx)[pair] = make_float2(
                fmaxf(fmaxf(pmx_a, m1.x), fmaxf(m2.x, m3.x)),
                fmaxf(fmaxf(pmx_b, m1.y), fmaxf(m2.y, m3.y))
            );
        }
    }
    __syncthreads();

    // 16 full warps compute fc0 (256 -> 16) + Mish via 100% coalesced float4 + warp shuffle
    if (warp < 16) {
        const auto* w0k4 = reinterpret_cast<const float4*>(a.fc0_w + static_cast<Sz>(warp) * kC);
        const auto* avg4 = reinterpret_cast<const float4*>(s_avg);
        const auto* mx4 = reinterpret_cast<const float4*>(s_mx);
        const float4 w0 = __ldg(w0k4 + lane);
        const float4 w1 = __ldg(w0k4 + 32 + lane);
        const float4 a0 = avg4[lane];
        const float4 a1 = avg4[32 + lane];
        const float4 mx0 = mx4[lane];
        const float4 mx1 = mx4[32 + lane];
        float da = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w0.z, a0.z, w0.w * a0.w)));
        da = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, fmaf(w1.z, a1.z, fmaf(w1.w, a1.w, da))));
        float dm = fmaf(w0.x, mx0.x, fmaf(w0.y, mx0.y, fmaf(w0.z, mx0.z, w0.w * mx0.w)));
        dm = fmaf(w1.x, mx1.x, fmaf(w1.y, mx1.y, fmaf(w1.z, mx1.z, fmaf(w1.w, mx1.w, dm))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
            dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
        }
        if (lane == 0) {
            const float b0 = __ldg(a.fc0_b + warp);
            s_h1_avg[warp] = mish_f32(da + b0);
            s_h1_mx[warp] = mish_f32(dm + b0);
        }
    }
    __syncthreads();

    // 100% coalesced float4 fc1 (16 -> c_per_sp) + sigmoid gate into bank-conflict-free split halves
    if (tid < 512) {
        const int c_per_sp = kC / a.c_splits;
        const int c_off = sp * c_per_sp;
        const int n_f4 = c_per_sp * 4;
        const auto* w1_f4 =
            reinterpret_cast<const float4*>(a.fc1_w + static_cast<Sz>(c_off) * kCaHidden);
        const auto* h1a4 = reinterpret_cast<const float4*>(s_h1_avg);
        const auto* h1m4 = reinterpret_cast<const float4*>(s_h1_mx);
        for (int idx = tid; idx < n_f4; idx += 512) {
            const int loc_c = idx >> 2;
            const int q = idx & 3;
            const float4 w = __ldg(w1_f4 + idx);
            const float4 ha = h1a4[q];
            const float4 hm = h1m4[q];
            float za = fmaf(w.x, ha.x, fmaf(w.y, ha.y, fmaf(w.z, ha.z, w.w * ha.w)));
            float zm = fmaf(w.x, hm.x, fmaf(w.y, hm.y, fmaf(w.z, hm.z, w.w * hm.w)));
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 2);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 2);
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 1);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 1);
            if (q == 0) {
                const int c_glob = c_off + loc_c;
                const float b1 = __ldg(a.fc1_b + c_glob);
                const float gval = 1.0F / (1.0F + __expf(-((za + b1) + (zm + b1))));
                const int g_idx = ((c_glob >> 3) << 2) | (c_glob & 3);
                if ((c_glob & 4) == 0) {
                    s_gate_lo[g_idx] = gval;
                } else {
                    s_gate_hi[g_idx] = gval;
                }
            }
        }
    }
    __syncthreads();

    // Update x_nlc (float4) + compute next BN+Mish into s_h (reused SMEM!) for this CTA's slice.
    // c_splits==1: l_step=17 (2 exact passes, zero idle warps); c_splits==2: l_step=34 (1 exact pass).
    // Half-scoped loads keep peak live registers <= 56 so 2 CTAs/SM run with STACK: 0!
    const int u4_per_sp = 32 / a.c_splits;
    const int u4_off = sp * u4_per_sp;
    const int u_loc = tid & (u4_per_sp - 1);
    const int u_glob = u4_off + u_loc;
    const int l_start = tid / u4_per_sp;
    const int l_step = 544 / u4_per_sp;

    if (l_start < kLen) {
        const auto* gate_lo_f4 = reinterpret_cast<const float4*>(s_gate_lo);
        const auto* gate_hi_f4 = reinterpret_cast<const float4*>(s_gate_hi);
        const auto* ns_f4 = reinterpret_cast<const float4*>(a.next_bn_s) + u_glob * 2;
        const auto* nb_f4 = reinterpret_cast<const float4*>(a.next_bn_b) + u_glob * 2;

        for (int l = l_start; l < kLen; l += l_step) {
            const uint4 hu = s_h[l][u_glob];
            const Sz x_idx = (static_cast<Sz>(l) * 32U + static_cast<Sz>(u_glob)) * 2U;
            uint2 y0{};
            {
                const float4 g0 = gate_lo_f4[u_glob];
                const float4 ns0 = __ldg(ns_f4);
                const float4 nb0 = __ldg(nb_f4);
                const float4 x0 = xb_f4[x_idx];
                const float4 h0 = unpack_bf16x4(hu.x, hu.y);
                const float n0 = fmaf(h0.x, g0.x, x0.x);
                const float n1 = fmaf(h0.y, g0.y, x0.y);
                const float n2 = fmaf(h0.z, g0.z, x0.z);
                const float n3 = fmaf(h0.w, g0.w, x0.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                y0 = pack_bf16x4(
                    mish_f32(fmaf(n0, ns0.x, nb0.x)),
                    mish_f32(fmaf(n1, ns0.y, nb0.y)),
                    mish_f32(fmaf(n2, ns0.z, nb0.z)),
                    mish_f32(fmaf(n3, ns0.w, nb0.w))
                );
            }
            uint2 y1{};
            {
                const float4 g1 = gate_hi_f4[u_glob];
                const float4 ns1 = __ldg(ns_f4 + 1);
                const float4 nb1 = __ldg(nb_f4 + 1);
                const float4 x1 = xb_f4[x_idx + 1U];
                const float4 h1 = unpack_bf16x4(hu.z, hu.w);
                const float n4 = fmaf(h1.x, g1.x, x1.x);
                const float n5 = fmaf(h1.y, g1.y, x1.y);
                const float n6 = fmaf(h1.z, g1.z, x1.z);
                const float n7 = fmaf(h1.w, g1.w, x1.w);
                xb_f4[x_idx + 1U] = make_float4(n4, n5, n6, n7);
                y1 = pack_bf16x4(
                    mish_f32(fmaf(n4, ns1.x, nb1.x)),
                    mish_f32(fmaf(n5, ns1.y, nb1.y)),
                    mish_f32(fmaf(n6, ns1.z, nb1.z)),
                    mish_f32(fmaf(n7, ns1.w, nb1.w))
                );
            }
            s_h[l][u_glob] = make_uint4(y0.x, y0.y, y1.x, y1.y);
        }
    }
    __syncthreads();

    // Emit 128-bit coalesced 3-tap im2col for this CTA's channel slice directly from SMEM s_h!
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int l = l_start; l < kLen; l += l_step) {
        const Sz row_u4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 96U;
        col_u4[row_u4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
        col_u4[row_u4 + 32U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
        col_u4[row_u4 + 64U + static_cast<Sz>(u_glob)] = (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
    }
}

struct CaResAddHopperF32Args {
    float* x_nlc;  // [B, 34, 256] FP32 residual stream (updated in-place!)
    const float* h_f32;  // [B, 34, 256] FP32
    const float* fc0_w;  // [16, 256]
    const float* fc0_b;  // [16]
    const float* fc1_w;  // [256, 16]
    const float* fc1_b;  // [256]
    const float* next_bn_s;  // [256]
    const float* next_bn_b;  // [256]
    float* next_col;  // [B * 34, 768] FP32
    int B;
    int c_splits;  // power of 2 in {1, 2, 4, 8}; partitions C=256 across blockIdx.y
};

// Hopper sm_90a 17-warp (544-thread/CTA) 128-bit float4 fused CA + ResAdd + NextBN+Mish+im2col
// for strict IEEE FP32 / TF32. Caches h_nlc[34][256] in 34 KiB SMEM (single DRAM read of h, reused
// in-place for post-BN-Mish 3-tap im2col), 0 bank conflicts across all phases/splits, STACK: 0!
__global__ void __launch_bounds__(544, 2) mortal_ca_resadd_hopper_f32_kernel(
    CaResAddHopperF32Args a
) {
    const int b = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    if (b >= a.B || sp >= a.c_splits) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Sz base = static_cast<Sz>(b) * static_cast<Sz>(kLen * kC);
    auto* xb_f4 = reinterpret_cast<float4*>(a.x_nlc + base);
    const auto* hb_f4 = reinterpret_cast<const float4*>(a.h_f32 + base);
    auto* col_f4 = reinterpret_cast<float4*>(a.next_col);

    alignas(16) __shared__ float4 s_h[kLen][64];  // 34,816 B (single read of h, reused for im2col!)
    alignas(16) __shared__ float s_avg[kC];  // 1,024 B
    alignas(16) __shared__ float s_mx[kC];  // 1,024 B
    alignas(16) __shared__ float s_h1_avg[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_h1_mx[kCaHidden];  // 64 B
    alignas(16) __shared__ float s_gate[kC];  // 1,024 B

    // 17 warps x 4 exact 128-bit passes cover all 34 x 64 = 2,176 float4s with zero idle warps!
    s_h[warp][lane] = __ldg(hb_f4 + static_cast<Sz>(warp) * 64U + static_cast<Sz>(lane));
    s_h[warp][lane + 32] = __ldg(hb_f4 + static_cast<Sz>(warp) * 64U + static_cast<Sz>(lane + 32));
    s_h[warp + 17][lane] = __ldg(hb_f4 + static_cast<Sz>(warp + 17) * 64U + static_cast<Sz>(lane));
    s_h[warp + 17][lane + 32] =
        __ldg(hb_f4 + static_cast<Sz>(warp + 17) * 64U + static_cast<Sz>(lane + 32));
    __syncthreads();

    // 2 halves/channel x 4-way ILP unrolled FP32 reduction across l=0..33 (32-bit LDS, 0 conflicts)
    {
        float psum = 0.0F;
        float pmx = -1.0e30F;
        const int c = tid & 255;
        const int half = tid >> 8;
        if (tid < 512) {
            const auto* s_hf = reinterpret_cast<const float*>(s_h);
            const int l0 = half * 17;
            float s0 = 0.0F;
            float s1 = 0.0F;
            float s2 = 0.0F;
            float s3 = 0.0F;
            float m0 = -1.0e30F;
            float m1 = -1.0e30F;
            float m2 = -1.0e30F;
            float m3 = -1.0e30F;
#pragma unroll
            for (int j = 0; j < 16; j += 4) {
                const float v0 = s_hf[(l0 + j + 0) * kC + c];
                const float v1 = s_hf[(l0 + j + 1) * kC + c];
                const float v2 = s_hf[(l0 + j + 2) * kC + c];
                const float v3 = s_hf[(l0 + j + 3) * kC + c];
                s0 += v0;
                s1 += v1;
                s2 += v2;
                s3 += v3;
                m0 = fmaxf(m0, v0);
                m1 = fmaxf(m1, v1);
                m2 = fmaxf(m2, v2);
                m3 = fmaxf(m3, v3);
            }
            const float v16 = s_hf[(l0 + 16) * kC + c];
            psum = ((s0 + s1) + (s2 + s3)) + v16;
            pmx = fmaxf(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), v16);
            if (half == 1) {
                s_avg[c] = psum;
                s_mx[c] = pmx;
            }
        }
        __syncthreads();
        if (tid < 256) {
            s_avg[c] = (psum + s_avg[c]) * (1.0F / static_cast<float>(kLen));
            s_mx[c] = fmaxf(pmx, s_mx[c]);
        }
    }
    __syncthreads();

    // 16 full warps compute fc0 (256 -> 16) + Mish via 100% coalesced float4 + warp shuffle
    if (warp < 16) {
        const auto* w0k4 = reinterpret_cast<const float4*>(a.fc0_w + static_cast<Sz>(warp) * kC);
        const auto* avg4 = reinterpret_cast<const float4*>(s_avg);
        const auto* mx4 = reinterpret_cast<const float4*>(s_mx);
        const float4 w0 = __ldg(w0k4 + lane);
        const float4 w1 = __ldg(w0k4 + 32 + lane);
        const float4 a0 = avg4[lane];
        const float4 a1 = avg4[32 + lane];
        const float4 mx0 = mx4[lane];
        const float4 mx1 = mx4[32 + lane];
        float da = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w0.z, a0.z, w0.w * a0.w)));
        da = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, fmaf(w1.z, a1.z, fmaf(w1.w, a1.w, da))));
        float dm = fmaf(w0.x, mx0.x, fmaf(w0.y, mx0.y, fmaf(w0.z, mx0.z, w0.w * mx0.w)));
        dm = fmaf(w1.x, mx1.x, fmaf(w1.y, mx1.y, fmaf(w1.z, mx1.z, fmaf(w1.w, mx1.w, dm))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            da += __shfl_xor_sync(0xFFFFFFFFU, da, off);
            dm += __shfl_xor_sync(0xFFFFFFFFU, dm, off);
        }
        if (lane == 0) {
            const float b0 = __ldg(a.fc0_b + warp);
            s_h1_avg[warp] = mish_f32(da + b0);
            s_h1_mx[warp] = mish_f32(dm + b0);
        }
    }
    __syncthreads();

    // 100% coalesced float4 fc1 (16 -> c_per_sp) + sigmoid gate for this CTA's channel slice
    if (tid < 512) {
        const int c_per_sp = kC / a.c_splits;
        const int c_off = sp * c_per_sp;
        const int n_f4 = c_per_sp * 4;
        const auto* w1_f4 =
            reinterpret_cast<const float4*>(a.fc1_w + static_cast<Sz>(c_off) * kCaHidden);
        const auto* h1a4 = reinterpret_cast<const float4*>(s_h1_avg);
        const auto* h1m4 = reinterpret_cast<const float4*>(s_h1_mx);
        for (int idx = tid; idx < n_f4; idx += 512) {
            const int loc_c = idx >> 2;
            const int q = idx & 3;
            const float4 w = __ldg(w1_f4 + idx);
            const float4 ha = h1a4[q];
            const float4 hm = h1m4[q];
            float za = fmaf(w.x, ha.x, fmaf(w.y, ha.y, fmaf(w.z, ha.z, w.w * ha.w)));
            float zm = fmaf(w.x, hm.x, fmaf(w.y, hm.y, fmaf(w.z, hm.z, w.w * hm.w)));
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 2);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 2);
            za += __shfl_xor_sync(0xFFFFFFFFU, za, 1);
            zm += __shfl_xor_sync(0xFFFFFFFFU, zm, 1);
            if (q == 0) {
                const int c_glob = c_off + loc_c;
                const float b1 = __ldg(a.fc1_b + c_glob);
                s_gate[c_glob] = 1.0F / (1.0F + __expf(-((za + b1) + (zm + b1))));
            }
        }
    }
    __syncthreads();

    // Update x_nlc (float4) + compute next BN+Mish into s_h (reused SMEM!) + emit 3-tap im2col!
    const auto* gate_f4 = reinterpret_cast<const float4*>(s_gate);
    const auto* ns_f4 = reinterpret_cast<const float4*>(a.next_bn_s);
    const auto* nb_f4 = reinterpret_cast<const float4*>(a.next_bn_b);
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    if (a.c_splits == 1) {
        for (int half_c = 0; half_c < 2; ++half_c) {
            const int u_glob = half_c * 32 + lane;
            const float4 g = gate_f4[u_glob];
            const float4 ns = __ldg(ns_f4 + u_glob);
            const float4 nb = __ldg(nb_f4 + u_glob);
            for (int row_p = 0; row_p < 2; ++row_p) {
                const int l = warp + row_p * 17;
                const float4 hv = s_h[l][u_glob];
                const Sz x_idx = static_cast<Sz>(l) * 64U + static_cast<Sz>(u_glob);
                const float4 xv = xb_f4[x_idx];
                const float n0 = fmaf(hv.x, g.x, xv.x);
                const float n1 = fmaf(hv.y, g.y, xv.y);
                const float n2 = fmaf(hv.z, g.z, xv.z);
                const float n3 = fmaf(hv.w, g.w, xv.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                s_h[l][u_glob] = make_float4(
                    mish_f32(fmaf(n0, ns.x, nb.x)),
                    mish_f32(fmaf(n1, ns.y, nb.y)),
                    mish_f32(fmaf(n2, ns.z, nb.z)),
                    mish_f32(fmaf(n3, ns.w, nb.w))
                );
            }
        }
        __syncthreads();
        for (int row_p = 0; row_p < 2; ++row_p) {
            const int l = warp + row_p * 17;
            const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
            for (int half_c = 0; half_c < 2; ++half_c) {
                const int u_glob = half_c * 32 + lane;
                col_f4[row_f4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
                col_f4[row_f4 + 64U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
                col_f4[row_f4 + 128U + static_cast<Sz>(u_glob)] =
                    (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
            }
        }
    } else {
        const int f4_per_sp = 64 / a.c_splits;
        const int f4_off = sp * f4_per_sp;
        const int u_loc = tid & (f4_per_sp - 1);
        const int u_glob = f4_off + u_loc;
        const int l_start = tid / f4_per_sp;
        const int l_step = 544 / f4_per_sp;
        if (l_start < kLen) {
            const float4 g = gate_f4[u_glob];
            const float4 ns = __ldg(ns_f4 + u_glob);
            const float4 nb = __ldg(nb_f4 + u_glob);
            for (int l = l_start; l < kLen; l += l_step) {
                const float4 hv = s_h[l][u_glob];
                const Sz x_idx = static_cast<Sz>(l) * 64U + static_cast<Sz>(u_glob);
                const float4 xv = xb_f4[x_idx];
                const float n0 = fmaf(hv.x, g.x, xv.x);
                const float n1 = fmaf(hv.y, g.y, xv.y);
                const float n2 = fmaf(hv.z, g.z, xv.z);
                const float n3 = fmaf(hv.w, g.w, xv.w);
                xb_f4[x_idx] = make_float4(n0, n1, n2, n3);
                s_h[l][u_glob] = make_float4(
                    mish_f32(fmaf(n0, ns.x, nb.x)),
                    mish_f32(fmaf(n1, ns.y, nb.y)),
                    mish_f32(fmaf(n2, ns.z, nb.z)),
                    mish_f32(fmaf(n3, ns.w, nb.w))
                );
            }
        }
        __syncthreads();
        for (int l = l_start; l < kLen; l += l_step) {
            const Sz row_f4 = (static_cast<Sz>(b) * kLen + static_cast<Sz>(l)) * 192U;
            col_f4[row_f4 + static_cast<Sz>(u_glob)] = (l > 0) ? s_h[l - 1][u_glob] : z4;
            col_f4[row_f4 + 64U + static_cast<Sz>(u_glob)] = s_h[l][u_glob];
            col_f4[row_f4 + 128U + static_cast<Sz>(u_glob)] =
                (l + 1 < kLen) ? s_h[l + 1][u_glob] : z4;
        }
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
    const int raw_real_b = (a.d_real_b != nullptr) ? *a.d_real_b : a.B;
    const int real_b = (raw_real_b < a.B) ? raw_real_b : a.B;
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

struct CastF32ToBf16PaddedRowsArgs {
    const float* src;  // [rows, src_cols]
    Bf16* dst;  // [rows, dst_cols]
    int rows;
    int src_cols;
    int dst_cols;
};

__global__ void __launch_bounds__(256, 4) mortal_cast_f32_bf16_padded_rows_kernel(
    CastF32ToBf16PaddedRowsArgs a
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz dst_c = static_cast<Sz>(a.dst_cols);
    const Sz total = static_cast<Sz>(a.rows) * dst_c;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / dst_c;
    const Sz col = idx - row * dst_c;
    if (col < static_cast<Sz>(a.src_cols)) {
        a.dst[idx] = __float2bfloat16(a.src[row * static_cast<Sz>(a.src_cols) + col]);
    } else {
        a.dst[idx] = __float2bfloat16(0.0F);
    }
}

}  // namespace

struct MortalNetWeights {
    float* stem_w_f32 = nullptr;
    Bf16* stem_w_bf16 = nullptr;
    int stem_k_bf16 = kStemKRaw;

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

    MortalNetWeights() = default;
    MortalNetWeights(const MortalNetWeights&) = delete;
    MortalNetWeights& operator=(const MortalNetWeights&) = delete;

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

    Bf16* make_bf16_padded_rows(const float* d_f32, int rows, int src_cols, int dst_cols) {
        const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(dst_cols);
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "mortal malloc bf16 pad");
        allocs.push_back(d);
        const unsigned int blks = static_cast<unsigned int>((n + 255U) / 256U);
        mortal_cast_f32_bf16_padded_rows_kernel<<<blks, 256U>>>(
            {d_f32, d, rows, src_cols, dst_cols}
        );
        ck(cudaGetLastError(), "mortal cast bf16 pad");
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
        const bool is_hopper = query_is_hopper_device();
        stem_k_bf16 = is_hopper ? kHopperStemKPad : kStemKRaw;
        stem_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw), 0.0F);
        if (need_bf16) {
            if (is_hopper) {
                stem_w_bf16 = make_bf16_padded_rows(stem_w_f32, kC, kStemKRaw, kHopperStemKPad);
            } else {
                stem_w_bf16 =
                    make_bf16(stem_w_f32, static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
            }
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
        const bool is_hopper = query_is_hopper_device();
        stem_k_bf16 = is_hopper ? kHopperStemKPad : kStemKRaw;
        SafeTensorsFile st(path);
        stem_w_f32 =
            upload_f32(st, "stem.weight", static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
        if (need_bf16) {
            if (is_hopper) {
                stem_w_bf16 = make_bf16_padded_rows(stem_w_f32, kC, kStemKRaw, kHopperStemKPad);
            } else {
                stem_w_bf16 =
                    make_bf16(stem_w_f32, static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
            }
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
    std::unordered_map<std::string, int> canonical_mk_best_n;
};

MortalLtDiskCache& mortal_lt_disk_cache() {
    static auto* c = new MortalLtDiskCache();
    return *c;
}

bool mortal_lt_autotune_disabled() noexcept {
    const char* const env_dis = std::getenv("HYDRA3_DISABLE_LT_AUTOTUNE");
    if (env_dis != nullptr && env_dis[0] == '1') {
        return true;
    }
    const char* const env_fast = std::getenv("HYDRA3_CUBLAS_FAST_PROBE");
    return env_fast != nullptr && env_fast[0] == '1';
}

int mortal_lt_max_canonical_n(const LtShapeKey& k) noexcept {
    if (k.m == kDqnOut && k.k == kFcDim) {
        return 65535;
    }
    const int max_chunk = (k.out_bf16 <= 1) ? kHopperMaxChunkBf16 : kHopperMaxChunkF32;
    return (k.m == kFcDim && k.k == kFlatDim) ? max_chunk : (max_chunk * kLen);
}

int mortal_lt_batch_tier(const LtShapeKey& k) noexcept {
    // Step-4 Dueling DQN FP32 head uses ONE canonical tier across all batch sizes so changing B
    // never switches K-tile / reduction order.
    if (k.m == kDqnOut && k.k == kFcDim) {
        return 0;
    }
    // Tier 0: tiny-batch / Pass-2 (B <= 32) -> small-N / tall-M Hopper tile.
    // Tier 1: large-batch / Pass-1 (B >= 64, up to 384 BF16 / 256 FP32) -> L2-resident Hopper tile.
    // HeadFC uses n == B (m == kFcDim, k == kFlatDim); Stem/Conv0-1/HeadConv use n == B * kLen.
    const int n_small_max = (k.m == kFcDim && k.k == kFlatDim) ? 32 : (32 * kLen);
    return (k.n <= n_small_max) ? 0 : 1;
}

struct ScopedPosixFlock {
    int fd = -1;

    ScopedPosixFlock(const std::string& lock_path, int operation, bool create_if_missing) noexcept {
        const int flags = create_if_missing ? (O_CREAT | O_RDWR) : O_RDONLY;
        fd = ::open(lock_path.c_str(), flags, 0666);
        if (fd < 0) {
            return;
        }
        int rc = 0;
        do {
            rc = ::flock(fd, operation);
        } while (rc != 0 && errno == EINTR);
        if (rc != 0) {
            (void)::close(fd);
            fd = -1;
        }
    }

    ~ScopedPosixFlock() noexcept {
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            (void)::close(fd);
        }
    }

    ScopedPosixFlock(const ScopedPosixFlock&) = delete;
    ScopedPosixFlock& operator=(const ScopedPosixFlock&) = delete;
};

std::string mortal_lt_cache_key(const MortalDeviceSig& sig, const LtShapeKey& k) {
    char buf[160];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "mortal_v3 %zu %d %d %d %d %d %d %d",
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
        "mortal_mk_v3 %zu %d %d %d %d %d %d %d",
        sig.lt_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        k.m,
        k.k,
        k.out_bf16,
        mortal_lt_batch_tier(k)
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
    const ScopedPosixFlock read_lock(c.path + ".lock", LOCK_SH, false);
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
            ver != "mortal_v3") {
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
            // Ignore stale B > max_chunk (e.g. legacy B=512/1024) entries for canonical Tier-1
            // selection so 50 MB L2-resident chunks tune fresh; within a tier, prefer largest n.
            if (k.n <= mortal_lt_max_canonical_n(k)) {
                const std::string mk_key = mortal_lt_canonical_mk_key(sig, k);
                const auto nit = c.canonical_mk_best_n.find(mk_key);
                if (nit == c.canonical_mk_best_n.end() || k.n >= nit->second) {
                    c.canonical_mk_algos[mk_key] = algo;
                    c.canonical_mk_best_n[mk_key] = k.n;
                }
            }
        }
    }
}

void mortal_lt_persist_disk_locked(
    MortalLtDiskCache& c,
    const MortalDeviceSig& sig,
    const LtShapeKey& k,
    const cublasLtMatmulAlgo_t& algo,
    bool write_disk
) {
    mortal_lt_load_disk_locked(c);
    const std::string key = mortal_lt_cache_key(sig, k);
    c.algos[key] = algo;
    if (k.n <= mortal_lt_max_canonical_n(k)) {
        const std::string mk_key = mortal_lt_canonical_mk_key(sig, k);
        const auto nit = c.canonical_mk_best_n.find(mk_key);
        if (nit == c.canonical_mk_best_n.end() || k.n >= nit->second) {
            c.canonical_mk_algos[mk_key] = algo;
            c.canonical_mk_best_n[mk_key] = k.n;
        }
    }
    if (!write_disk || c.path.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(c.path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    const ScopedPosixFlock write_lock(c.path + ".lock", LOCK_EX, true);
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
    const void* w_id = nullptr;
    const float* obs = nullptr;
    const std::uint8_t* mask = nullptr;
    float* q46 = nullptr;
    std::int32_t* act = nullptr;
    int b_pad = 0;

    bool operator==(const HopperGraphKey& o) const noexcept {
        return w_id == o.w_id && obs == o.obs && mask == o.mask && q46 == o.q46 && act == o.act &&
            b_pad == o.b_pad;
    }
};

struct HopperGraphKeyHash {
    Sz operator()(const HopperGraphKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = reinterpret_cast<Sz>(x.w_id) * kMix;
        h ^= reinterpret_cast<Sz>(x.obs) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.mask) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.q46) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.act) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.b_pad) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

namespace {

struct LtPlanGuard {
    LtPlanEntry plan{};
    bool armed = true;

    LtPlanGuard() = default;
    LtPlanGuard(const LtPlanGuard&) = delete;
    LtPlanGuard& operator=(const LtPlanGuard&) = delete;

    ~LtPlanGuard() {
        if (!armed) {
            return;
        }
        if (plan.c_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.c_desc);
        }
        if (plan.b_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.b_desc);
        }
        if (plan.a_desc != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(plan.a_desc);
        }
        if (plan.op_desc != nullptr) {
            (void)cublasLtMatmulDescDestroy(plan.op_desc);
        }
    }

    void release() noexcept {
        armed = false;
    }
};

struct LtPrefGuard {
    cublasLtMatmulPreference_t pref = nullptr;

    LtPrefGuard() = default;
    LtPrefGuard(const LtPrefGuard&) = delete;
    LtPrefGuard& operator=(const LtPrefGuard&) = delete;

    ~LtPrefGuard() {
        if (pref != nullptr) {
            (void)cublasLtMatmulPreferenceDestroy(pref);
        }
    }
};

struct CudaGraphGuard {
    cudaGraph_t graph = nullptr;

    CudaGraphGuard() = default;
    CudaGraphGuard(const CudaGraphGuard&) = delete;
    CudaGraphGuard& operator=(const CudaGraphGuard&) = delete;

    ~CudaGraphGuard() {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
    }
};

struct CudaGraphExecGuard {
    cudaGraphExec_t exec = nullptr;

    CudaGraphExecGuard() = default;
    CudaGraphExecGuard(const CudaGraphExecGuard&) = delete;
    CudaGraphExecGuard& operator=(const CudaGraphExecGuard&) = delete;

    ~CudaGraphExecGuard() {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
    }

    cudaGraphExec_t release() noexcept {
        cudaGraphExec_t out = exec;
        exec = nullptr;
        return out;
    }
};

struct CudaStreamCaptureGuard {
    cudaStream_t stream = nullptr;
    bool active = false;

    CudaStreamCaptureGuard(cudaStream_t s, const char* msg) : stream(s) {
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), msg);
        active = true;
    }

    CudaStreamCaptureGuard(const CudaStreamCaptureGuard&) = delete;
    CudaStreamCaptureGuard& operator=(const CudaStreamCaptureGuard&) = delete;

    cudaGraph_t end(const char* msg) {
        cudaGraph_t g = nullptr;
        active = false;
        ck(cudaStreamEndCapture(stream, &g), msg);
        return g;
    }

    ~CudaStreamCaptureGuard() {
        if (active) {
            cudaGraph_t abandoned = nullptr;
            if (cudaStreamEndCapture(stream, &abandoned) == cudaSuccess && abandoned != nullptr) {
                (void)cudaGraphDestroy(abandoned);
            }
        }
    }
};

}  // namespace

struct MortalNetWorkspace {
    static constexpr int kNumBuckets = 14;
    static constexpr int kBuckets[kNumBuckets] =
        {16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    // Hopper GH200 (132 SMs, 96 GB HBM3, 50 MB L2):
    //   - BF16 chunk_cap=384: x_nlc (13.4 MB) + h_nlc_bf16 (6.7 MB) + col_bf16 (20.1 MB) = 40.1 MB
    //     active activations (< 50 MB L2 with ~10 MB headroom for weights/prefetch).
    //   - FP32/TF32 chunk_cap=256: x_nlc (8.9 MB) + h_nlc (8.9 MB) + col_f32 (26.7 MB) = 44.6 MB
    //     active activations (< 50 MB L2, avoiding the 89.1 MB L2 blowout at B=512).
    static constexpr int kNumHopperBuckets = 10;
    static constexpr int kHopperBuckets[kNumHopperBuckets] =
        {4, 8, 16, 32, 64, 128, 192, 256, 384, 512};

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
    Bf16* col_bf16 =
        nullptr;  // [chunk_cap * 34, 3040] on Hopper BF16 (3036 non-Hopper); reused for 768!
    float* head_conv_out = nullptr;  // [chunk_cap, 34, 32]
    Bf16* head_conv_bf16 = nullptr;  // [chunk_cap, 1088]
    float* phi = nullptr;  // [chunk_cap, 1024]
    float* raw47 = nullptr;  // [chunk_cap, 47]
    int* d_real_b = nullptr;  // [1] real batch count for padded Hopper CUDA Graphs

    // Non-Hopper (RTX 5070 etc.) bucketed CUDA Graph cache
    const void* g_w_id = nullptr;
    const float* g_obs = nullptr;
    const std::uint8_t* g_mask = nullptr;
    float* g_q46 = nullptr;
    std::int32_t* g_act = nullptr;
    cudaGraphExec_t graph_exec[kNumBuckets]{};

    // Hopper-isolated caches: autotuned cublasLt WGMMA plans + multi-chunk/Pass-2 CUDA Graphs
    std::unordered_map<LtShapeKey, LtPlanEntry, LtShapeKeyHash> lt_plans;
    std::unordered_map<HopperGraphKey, cudaGraphExec_t, HopperGraphKeyHash> hopper_graphs;

    MortalNetWorkspace() = default;
    MortalNetWorkspace(const MortalNetWorkspace&) = delete;
    MortalNetWorkspace& operator=(const MortalNetWorkspace&) = delete;

    void allocate(int max_batch, MortalPrecision p) {
        if (max_batch <= 0 || max_batch > 65535) {
            throw std::invalid_argument(
                "MortalNetWorkspace: max_batch must be in [1, 65535], got " +
                std::to_string(max_batch)
            );
        }
        max_b = max_batch;
        prec = p;
        is_hopper = query_is_hopper_device();
        const int hopper_max_chunk =
            (prec == MortalPrecision::Bf16) ? kHopperMaxChunkBf16 : kHopperMaxChunkF32;
        chunk_cap = is_hopper ? std::min(max_b, hopper_max_chunk) : max_b;

        ck_bl(cublasCreate(&cublas), "mortal cublasCreate");
        // Hopper requires >=32 MiB cuBLAS workspace to unlock all sm_90a WGMMA / Stream-K kernels;
        // non-Hopper GPUs keep their exact 16 MiB workspace untouched.
        cublas_ws_bytes = is_hopper ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
        ck(cudaMalloc(&cublas_ws, cublas_ws_bytes), "mortal cublas ws");
        ck(cudaMemset(cublas_ws, 0, cublas_ws_bytes), "mortal cublas ws zero");
        ck_bl(cublasSetWorkspace(cublas, cublas_ws, cublas_ws_bytes), "mortal setWorkspace");
        // Create cublasLt unconditionally so Step-4 FP32 Dueling DQN head uses canonical no-splitK
        // CUBLASLT_REDUCTION_SCHEME_NONE on every GPU (BF16 WGMMA plans stay strictly Hopper-only).
        ck_bl(cublasLtCreate(&cublas_lt), "mortal cublasLtCreate");
        // Allocate d_real_b unconditionally so padded CUDA Graph buckets never read/write OOB
        // on either Hopper or non-Hopper GPUs when B < b_pad.
        ck(cudaMalloc(&d_real_b, sizeof(int)), "mortal d_real_b");
        ck(cudaMemset(d_real_b, 0, sizeof(int)), "mortal zero d_real_b");
        const Sz b = static_cast<Sz>(chunk_cap);
        // Zero-initialize workspace activation buffers once at allocation so Hopper TMA WGMMA
        // stores (cublasLtMatmul -> x_nlc/h_nlc_bf16/head_conv_out/phi) and padded CUDA Graph
        // bucket tails pass compute-sanitizer --tool initcheck with 0 errors and zero step tax.
        auto mal_zero = [](auto*& ptr, Sz n) {
            const Sz bytes = n * sizeof(*ptr);
            ck(cudaMalloc(&ptr, bytes), "mortal ws");
            ck(cudaMemset(ptr, 0, bytes), "mortal ws zero");
        };
        mal_zero(x_nlc, b * kLen * kC);
        if (prec == MortalPrecision::Bf16) {
            const Sz stem_col_k = static_cast<Sz>(is_hopper ? kHopperStemKPad : kStemKRaw);
            mal_zero(h_nlc_bf16, b * kLen * kC);
            mal_zero(col_bf16, b * kLen * stem_col_k);
            mal_zero(head_conv_bf16, b * kFlatDim);
        } else {
            mal_zero(h_nlc, b * kLen * kC);
            mal_zero(col_f32, b * kLen * static_cast<Sz>(kStemKRaw));
        }
        mal_zero(head_conv_out, b * kFlatDim);
        mal_zero(phi, b * kFcDim);
        mal_zero(raw47, b * kDqnOut);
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
            LtPlanGuard plan_guard{};
            LtPlanEntry& p = plan_guard.plan;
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
            // Deterministic Hopper cublasLt algo selection (Fix 0.2 + ES-01 + ES-08 + Pass-3 Gap #3):
            // 1. Enforce CUBLASLT_REDUCTION_SCHEME_NONE (zero split-K non-associativity & zero
            //    splitKreduce_kernel launch tax on small batches!).
            // 2. Maintain TWO canonical (m, k, out_bf16, tier) algo sets: tier 0 (B <= 32 Pass-2 /
            //    tail small-N WGMMA tile) and tier 1 (B >= 64..384 L2-resident wide WGMMA tile).
            // 3. Autotune once per tier on Hopper (unless HYDRA3_DISABLE_LT_AUTOTUNE/FAST_PROBE=1)
            //    with 5-iter median + RAII events and persist under mortal_v3 when cache env is set.
            const MortalDeviceSig sig = query_mortal_dev_sig();
            auto algo_is_valid_nosplitk = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
                std::size_t sz_out = 0U;
                std::int32_t splitk = 1;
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
                std::uint32_t red = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
                if (cublasLtMatmulAlgoConfigGetAttribute(
                        &cand,
                        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                        &red,
                        sizeof(red),
                        &sz_out
                    ) == CUBLAS_STATUS_SUCCESS &&
                    red != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE)) {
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
                LtPrefGuard pref_guard{};
                ck_bl(cublasLtMatmulPreferenceCreate(&pref_guard.pref), "m lt pref");
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &cublas_ws_bytes,
                        sizeof(cublas_ws_bytes)
                    ),
                    "m lt pref ws"
                );
                const std::uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                        &red_mask,
                        sizeof(red_mask)
                    ),
                    "m lt pref red"
                );
                constexpr int kMaxCand = 32;
                cublasLtMatmulHeuristicResult_t heur[kMaxCand]{};
                int n_found = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    cublas_lt,
                    p.op_desc,
                    p.a_desc,
                    p.b_desc,
                    p.c_desc,
                    p.c_desc,
                    pref_guard.pref,
                    kMaxCand,
                    heur,
                    &n_found
                );
                if (hst == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                    const float alpha = 1.0F;
                    const float beta = 0.0F;
                    const bool skip_tune = mortal_lt_autotune_disabled();
                    bool tuned_for_disk = false;
                    if (skip_tune || n_found == 1) {
                        for (int i = 0; i < n_found; ++i) {
                            if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
                                heur[i].workspaceSize <= cublas_ws_bytes &&
                                algo_is_valid_nosplitk(heur[i].algo)) {
                                p.algo = heur[i].algo;
                                p.has_algo = true;
                                tuned_for_disk = has_disk_cache_env && !skip_tune;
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
                                tuned_for_disk = has_disk_cache_env;
                            }
                        }
                    }
                    if (p.has_algo) {
                        std::lock_guard<std::mutex> lk(dcache.mu);
                        mortal_lt_persist_disk_locked(dcache, sig, key, p.algo, tuned_for_disk);
                    }
                }
            }
            it = lt_plans.emplace(key, p).first;
            plan_guard.release();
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

    bool try_gemm_lt_f32_nosplitk(
        int m_out,
        int n_rows,
        int k_in,
        const float* w_f32,
        const float* a_f32,
        float* c_f32,
        bool use_tf32,
        bool allow_splitk,
        cudaStream_t stream
    ) {
        if (cublas_lt == nullptr) {
            return false;
        }
        // Encode mode in LtShapeKey::out_bf16 so disk and memory caches stay 100% disjoint:
        //   0 = BF16->FP32, 1 = BF16->BF16, 2 = non-Hopper FP32 pedantic nosplitK,
        //   3 = TF32 nosplitK, 4 = Hopper strict FP32 nosplitK,
        //   5 = Hopper strict IEEE FP32 FMA w/ workspace splitK, 6 = Hopper TF32 w/ splitK.
        const bool hopper_strict_f32 = is_hopper && !use_tf32;
        const int mode_id =
            allow_splitk ? (use_tf32 ? 6 : 5) : (use_tf32 ? 3 : (hopper_strict_f32 ? 4 : 2));
        const LtShapeKey key{m_out, n_rows, k_in, mode_id};
        auto it = lt_plans.find(key);
        if (it == lt_plans.end()) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (stream != nullptr) {
                (void)cudaStreamIsCapturing(stream, &cap_st);
            }
            if (cap_st != cudaStreamCaptureStatusNone) {
                return false;
            }
            LtPlanGuard plan_guard{};
            LtPlanEntry& p = plan_guard.plan;
            const cublasComputeType_t ct = use_tf32
                ? CUBLAS_COMPUTE_32F_FAST_TF32
                : (hopper_strict_f32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC);
            const cublasOperation_t op_a = CUBLAS_OP_T;
            const cublasOperation_t op_b = CUBLAS_OP_N;
            ck_bl(cublasLtMatmulDescCreate(&p.op_desc, ct, CUDA_R_32F), "m lt f32 op");
            ck_bl(
                cublasLtMatmulDescSetAttribute(
                    p.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &op_a,
                    sizeof(op_a)
                ),
                "m lt f32 ta"
            );
            ck_bl(
                cublasLtMatmulDescSetAttribute(
                    p.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &op_b,
                    sizeof(op_b)
                ),
                "m lt f32 tb"
            );
            const auto m_u64 = static_cast<std::uint64_t>(m_out);
            const auto n_u64 = static_cast<std::uint64_t>(n_rows);
            const auto k_u64 = static_cast<std::uint64_t>(k_in);
            const auto m_i64 = static_cast<std::int64_t>(m_out);
            const auto k_i64 = static_cast<std::int64_t>(k_in);
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_32F, k_u64, m_u64, k_i64),
                "m lt f32 layout a"
            );
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_32F, k_u64, n_u64, k_i64),
                "m lt f32 layout b"
            );
            ck_bl(
                cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, m_u64, n_u64, m_i64),
                "m lt f32 layout c"
            );
            // Strict IEEE FP32 guard: forbid Tensor Cores, TF32, FP16/BF16 down-conversion, and
            // Gaussian 3M paths so Hopper FP32 runs exclusively on IEEE-754 FP32 FFMA hardware.
            constexpr std::uint64_t kStrictFp32ForbiddenImpl =
                CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK |
                CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF |
                CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32 | CUBLASLT_NUMERICAL_IMPL_FLAGS_GAUSSIAN;
            const MortalDeviceSig sig = query_mortal_dev_sig();
            auto algo_is_valid_nosplitk = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
                std::size_t sz_out = 0U;
                if (!allow_splitk) {
                    std::int32_t splitk = 1;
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
                    std::uint32_t red = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
                    if (cublasLtMatmulAlgoConfigGetAttribute(
                            &cand,
                            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                            &red,
                            sizeof(red),
                            &sz_out
                        ) == CUBLAS_STATUS_SUCCESS &&
                        red != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE)) {
                        return false;
                    }
                }
                if (!use_tf32) {
                    std::uint64_t impl_flags = 0ULL;
                    if (cublasLtMatmulAlgoCapGetAttribute(
                            &cand,
                            CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                            &impl_flags,
                            sizeof(impl_flags),
                            &sz_out
                        ) == CUBLAS_STATUS_SUCCESS &&
                        (impl_flags & kStrictFp32ForbiddenImpl) != 0ULL) {
                        return false;
                    }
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
                LtPrefGuard pref_guard{};
                ck_bl(cublasLtMatmulPreferenceCreate(&pref_guard.pref), "m lt f32 pref");
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        &cublas_ws_bytes,
                        sizeof(cublas_ws_bytes)
                    ),
                    "m lt f32 pref ws"
                );
                const std::uint32_t red_mask = allow_splitk
                    ? static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK)
                    : static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                        &red_mask,
                        sizeof(red_mask)
                    ),
                    "m lt f32 pref red"
                );
                if (!use_tf32) {
                    const std::uint64_t impl_mask = ~kStrictFp32ForbiddenImpl;
                    ck_bl(
                        cublasLtMatmulPreferenceSetAttribute(
                            pref_guard.pref,
                            CUBLASLT_MATMUL_PREF_IMPL_MASK,
                            &impl_mask,
                            sizeof(impl_mask)
                        ),
                        "m lt f32 pref impl"
                    );
                }
                constexpr int kMaxCand = 64;
                cublasLtMatmulHeuristicResult_t heur[kMaxCand]{};
                int n_found = 0;
                cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    cublas_lt,
                    p.op_desc,
                    p.a_desc,
                    p.b_desc,
                    p.c_desc,
                    p.c_desc,
                    pref_guard.pref,
                    kMaxCand,
                    heur,
                    &n_found
                );
                if (!use_tf32 && (hst != CUBLAS_STATUS_SUCCESS || n_found == 0)) {
                    const std::uint64_t all_impl = ~std::uint64_t{0};
                    (void)cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_IMPL_MASK,
                        &all_impl,
                        sizeof(all_impl)
                    );
                    n_found = 0;
                    hst = cublasLtMatmulAlgoGetHeuristic(
                        cublas_lt,
                        p.op_desc,
                        p.a_desc,
                        p.b_desc,
                        p.c_desc,
                        p.c_desc,
                        pref_guard.pref,
                        kMaxCand,
                        heur,
                        &n_found
                    );
                }
                if (hst == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                    const float alpha = 1.0F;
                    const float beta = 0.0F;
                    const bool skip_tune = !is_hopper || mortal_lt_autotune_disabled();
                    bool tuned_for_disk = false;
                    if (skip_tune || n_found == 1) {
                        for (int i = 0; i < n_found; ++i) {
                            if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
                                heur[i].workspaceSize <= cublas_ws_bytes &&
                                algo_is_valid_nosplitk(heur[i].algo)) {
                                p.algo = heur[i].algo;
                                p.has_algo = true;
                                tuned_for_disk = is_hopper && has_disk_cache_env && !skip_tune;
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
                                w_f32,
                                p.a_desc,
                                a_f32,
                                p.b_desc,
                                &beta,
                                c_f32,
                                p.c_desc,
                                c_f32,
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
                                ck(cudaEventRecord(ev0.ev, stream), "m lt f32 rec0");
                                if (cublasLtMatmul(
                                        cublas_lt,
                                        p.op_desc,
                                        &alpha,
                                        w_f32,
                                        p.a_desc,
                                        a_f32,
                                        p.b_desc,
                                        &beta,
                                        c_f32,
                                        p.c_desc,
                                        c_f32,
                                        p.c_desc,
                                        &heur[i].algo,
                                        cublas_ws,
                                        cublas_ws_bytes,
                                        stream
                                    ) != CUBLAS_STATUS_SUCCESS) {
                                    ok = false;
                                    break;
                                }
                                ck(cudaEventRecord(ev1.ev, stream), "m lt f32 rec1");
                                ck(cudaEventSynchronize(ev1.ev), "m lt f32 sync");
                                ck(cudaEventElapsedTime(&samples[rep], ev0.ev, ev1.ev),
                                   "m lt f32 elapsed");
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
                                tuned_for_disk = has_disk_cache_env;
                            }
                        }
                    }
                    if (p.has_algo) {
                        std::lock_guard<std::mutex> lk(dcache.mu);
                        mortal_lt_persist_disk_locked(dcache, sig, key, p.algo, tuned_for_disk);
                    }
                }
            }
            it = lt_plans.emplace(key, p).first;
            plan_guard.release();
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
                w_f32,
                pl.a_desc,
                a_f32,
                pl.b_desc,
                &beta,
                c_f32,
                pl.c_desc,
                c_f32,
                pl.c_desc,
                &pl.algo,
                cublas_ws,
                cublas_ws_bytes,
                stream
            ),
            "mortal lt f32 gemm"
        );
        return true;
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
        cudaStream_t stream,
        bool force_lt_nosplitk = false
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
            const bool use_tf32 = (prec == MortalPrecision::Tf32);
            const bool allow_splitk = is_hopper && !force_lt_nosplitk;
            if ((is_hopper || force_lt_nosplitk) &&
                try_gemm_lt_f32_nosplitk(
                    m_out,
                    n_rows,
                    k_in,
                    w_f32,
                    a_f32,
                    c_f32,
                    use_tf32,
                    allow_splitk,
                    stream
                )) {
                return;
            }
            const cublasComputeType_t ct =
                use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC;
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
    const int stem_k = (ws.is_hopper && is_bf16) ? w.stem_k_bf16 : kStemKRaw;
    if (ws.is_hopper) {
        mortal_stem_im2col_tiled_kernel<<<static_cast<unsigned int>(B * 32), 256U, 0U, stream>>>(
            {d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B, stem_k}
        );
    } else {
        mortal_stem_im2col_kernel<<<static_cast<unsigned int>(n_tok), 256U, 0U, stream>>>(
            {d_obs_nchw, ws.col_f32, ws.col_bf16, d_real_b, B}
        );
    }
    ck(cudaGetLastError(), "mortal stem im2col launch");
    ws.gemm_tn(
        kC,
        n_tok,
        stem_k,
        w.stem_w_f32,
        w.stem_w_bf16,
        ws.col_f32,
        ws.col_bf16,
        ws.x_nlc,
        stream
    );

    const int hopper_bn_chunks = (B <= 16)
        ? 34
        : ((B <= 32) ? 17 : ((B <= 64) ? 12 : ((B <= 128) ? 7 : ((B <= 256) ? 4 : 2))));
    const int hopper_bn_step = (kLen + hopper_bn_chunks - 1) / hopper_bn_chunks;
    const int hopper_bn_smem_rows = std::min(kLen, hopper_bn_step + 2);
    const unsigned int hopper_bn_smem_bytes = static_cast<unsigned int>(hopper_bn_smem_rows) * 32U *
        static_cast<unsigned int>(sizeof(uint4));
    const unsigned int hopper_bn_f32_smem_bytes = static_cast<unsigned int>(hopper_bn_smem_rows) *
        64U * static_cast<unsigned int>(sizeof(float4));
    const int hopper_ca_splits = (B <= 16) ? 8 : ((B <= 32) ? 4 : ((B <= 64) ? 2 : 1));
    auto launch_bn_mish = [&](const float* xf, const Bf16* xb, const float* sc, const float* sh) {
        if (ws.is_hopper && is_bf16) {
            mortal_bn_mish_im2col_hopper_kernel<<<
                static_cast<unsigned int>(B * hopper_bn_chunks),
                128U,
                hopper_bn_smem_bytes,
                stream>>>({xf, xb, sc, sh, ws.col_bf16, B, hopper_bn_chunks});
        } else if (ws.is_hopper) {
            mortal_bn_mish_im2col_hopper_f32_kernel<<<
                static_cast<unsigned int>(B * hopper_bn_chunks),
                128U,
                hopper_bn_f32_smem_bytes,
                stream>>>({xf, sc, sh, ws.col_f32, B, hopper_bn_chunks});
        } else {
            mortal_bn_mish_im2col_kernel<<<static_cast<unsigned int>(B * 2), 256U, 0U, stream>>>(
                {xf, xb, sc, sh, ws.col_f32, ws.col_bf16, B}
            );
        }
        ck(cudaGetLastError(), "mortal bn_mish im2col launch");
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
            launch_bn_mish(ws.h_nlc, nullptr, bw.bn1_s, bw.bn1_b);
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
        if (ws.is_hopper && is_bf16) {
            const CaResAddHopperArgs ca_h_args{
                ws.x_nlc,
                ws.h_nlc_bf16,
                bw.ca_fc0_w,
                bw.ca_fc0_b,
                bw.ca_fc1_w,
                bw.ca_fc1_b,
                n_s,
                n_b,
                ws.col_bf16,
                B,
                hopper_ca_splits
            };
            const dim3 ca_grid(
                static_cast<unsigned int>(B),
                static_cast<unsigned int>(hopper_ca_splits)
            );
            mortal_ca_resadd_hopper_kernel<<<ca_grid, 544U, 0U, stream>>>(ca_h_args);
        } else if (ws.is_hopper) {
            const CaResAddHopperF32Args ca_f32_args{
                ws.x_nlc,
                ws.h_nlc,
                bw.ca_fc0_w,
                bw.ca_fc0_b,
                bw.ca_fc1_w,
                bw.ca_fc1_b,
                n_s,
                n_b,
                ws.col_f32,
                B,
                hopper_ca_splits
            };
            const dim3 ca_grid(
                static_cast<unsigned int>(B),
                static_cast<unsigned int>(hopper_ca_splits)
            );
            mortal_ca_resadd_hopper_f32_kernel<<<ca_grid, 544U, 0U, stream>>>(ca_f32_args);
        } else {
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
            mortal_ca_resadd_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(ca_args);
        }
        ck(cudaGetLastError(), "mortal ca_resadd launch");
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
        ck(cudaGetLastError(), "mortal head_conv bias_mish launch");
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
        ck(cudaGetLastError(), "mortal head_fc bias_mish launch");
    }

    // 4. Dueling DQN Head (always FP32, routed through canonical no-splitK cublasLt so batch-size
    // changes never introduce Split-K reduction drift or Stream-17 splitKreduce launches!)
    ws.gemm_tn(kDqnOut, B, kFcDim, w.dqn_w_f32, nullptr, ws.phi, nullptr, ws.raw47, stream, true);
    mortal_dueling_dqn_kernel<<<static_cast<unsigned int>(B), 64U, 0U, stream>>>(
        {ws.raw47, w.dqn_b, d_mask46, d_q46_out, d_act_out, d_real_b, B}
    );
    ck(cudaGetLastError(), "mortal dueling_dqn launch");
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
            const HopperGraphKey
                key{w.stem_w_f32, d_obs_nchw, d_mask46, d_q46_out, d_act_out, b_pad};
            auto it = ws.hopper_graphs.find(key);
            if (it != ws.hopper_graphs.end() || ws.hopper_graphs.size() < 256U) {
                mortal_set_real_b_kernel<<<1U, 32U, 0U, stream>>>(ws.d_real_b, cur_b);
                ck(cudaGetLastError(), "mortal hopper set_real_b launch");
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
                    CudaStreamCaptureGuard cap(stream, "mortal hopper graph begin");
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
                    CudaGraphGuard graph_guard{};
                    graph_guard.graph = cap.end("mortal hopper graph end");
                    CudaGraphExecGuard exec_guard{};
                    ck(cudaGraphInstantiate(&exec_guard.exec, graph_guard.graph, 0ULL),
                       "mortal hopper graph instantiate");
                    ws.hopper_graphs.emplace(key, exec_guard.exec);
                    (void)exec_guard.release();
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
    // Hopper sm_90a isolated path: L2-resident chunks (384 BF16 / 256 FP32 < 50 MB GH200 L2) +
    // two-tier autotuned cublasLt + cached CUDA Graphs for Pass-1 slices and Pass-2 batches!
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
                ws.g_w_id = w.stem_w_f32;
                ws.g_obs = d_obs_nchw;
                ws.g_mask = d_mask46;
                ws.g_q46 = d_q46_out;
                ws.g_act = d_act_out;
            }
            if (ws.g_w_id == w.stem_w_f32 && d_obs_nchw == ws.g_obs && d_mask46 == ws.g_mask &&
                d_q46_out == ws.g_q46 && d_act_out == ws.g_act) {
                mortal_set_real_b_kernel<<<1U, 32U, 0U, stream>>>(ws.d_real_b, B);
                ck(cudaGetLastError(), "mortal set_real_b launch");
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
                        ws.d_real_b,
                        stream
                    );
                    CudaStreamCaptureGuard cap(stream, "mortal graph begin");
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
                    CudaGraphGuard graph_guard{};
                    graph_guard.graph = cap.end("mortal graph end");
                    CudaGraphExecGuard exec_guard{};
                    ck(cudaGraphInstantiate(&exec_guard.exec, graph_guard.graph, 0ULL),
                       "mortal graph instantiate");
                    ws.graph_exec[b_idx] = exec_guard.release();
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
