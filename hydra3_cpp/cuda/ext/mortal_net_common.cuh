#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "ext/mortal_v4_common.cuh"

namespace hydra3::ext::mortal_detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kStemKRaw = 3 * kInCh;  // 3036
constexpr int kHopperStemKPad = 3040;  // +4 zero BF16s (3040 % 16 == 0, 16B TMA/WGMMA aligned)
constexpr int kHopperMaxChunkBf16 = 384;  // 38.25 MiB (40.1 MB) active WS < 50 MB GH200 L2
constexpr int kHopperMaxChunkF32 = 512;  // Full 128x128/256x64 FP32 FFMA occupancy on 132 SMs
constexpr int kHopperCaBf16RowU4 = 36;  // 32 + 4 uint4 pad (+16 banks/row -> 0 bank conflicts)
constexpr int kHopperCaBf16RowBf16x2 = kHopperCaBf16RowU4 * 4;  // 144 bfloat162/row

inline bool query_is_hopper_device() noexcept {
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

inline void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

inline void ck_bl(cublasStatus_t s, const char* msg) {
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

struct StemIm2ColTiledArgs {
    const float* obs_nchw;  // [B, 1012, 34]
    float* col_f32;  // [B * 34, 3036] (when !use_bf16)
    Bf16* col_bf16;  // [B * 34, k_stride] (3040 on Hopper BF16)
    const int* d_real_b;  // optional device scalar real batch (< B for padded CUDA Graph buckets)
    int B;
    int k_stride;  // 3040 for Hopper BF16 (16B TMA aligned), 3036 for FP32/TF32
};

struct BnMishIm2ColArgs {
    const float* x_f32;  // optional [B, 34, 256]
    const Bf16* x_bf16;  // optional [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    float* col_f32;  // [B * 34, 768]
    Bf16* col_bf16;  // [B * 34, 768]
    int B;
};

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

struct BnMishIm2ColHopperF32Args {
    const float* x_f32;  // [B, 34, 256]
    const float* scale;  // [256]
    const float* shift;  // [256]
    float* col_f32;  // [B * 34, 768]
    int B;
    int chunks_per_b;
};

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

struct BiasMishArgs {
    float* x_f32;
    Bf16* out_bf16_opt;
    const float* bias;
    int rows;
    int cols;
};

struct DuelingDqnArgs {
    const float* raw47;  // [B, 47]
    const float* bias47;  // [47]
    const std::uint8_t* mask46;  // [B, 46]
    float* q46_out;  // [B, 46]
    std::int32_t* act_out;  // optional [B]
    const int* d_real_b;  // optional real batch (< B for padded CUDA Graph buckets)
    int B;
};

struct CastF32ToBf16Args {
    const float* src;
    Bf16* dst;
    Sz n;
};

struct CastF32ToBf16PaddedRowsArgs {
    const float* src;  // [rows, src_cols]
    Bf16* dst;  // [rows, dst_cols]
    int rows;
    int src_cols;
    int dst_cols;
};

}  // namespace hydra3::ext::mortal_detail
