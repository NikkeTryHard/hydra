#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ >= 1200)) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define HYDRA3_SM120A_MXFP8 1
#else
#define HYDRA3_SM120A_MXFP8 0
#endif

namespace hydra3::kernels::detail {

inline constexpr int kK384DynSmemBytes = 65 * 1024;  // 48 KiB sB + 16 KiB sA[2] + 1 KiB sLN
inline constexpr int kDwDynSmemBytes = 96 * 1024;  // 3 stages x (16 KiB sA + 16 KiB sB)

#if HYDRA3_SM120A_MXFP8

inline constexpr float kLnEps = 1e-5f;
inline constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ void cp_async_cg_16(std::uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    std::uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    std::uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void red_global_add_v2_f32(float* ptr, float x, float y) {
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
}

// Full-rate Blackwell sm_120a block-scaled MMA with constant unit UE8M0 scales
// (0x7F = 2^0 = 1.0). Escapes the 0.5x GeForce FP32-accum throttle on plain FP8.
__device__ __forceinline__ void mma_mxfp8_e4m3_e4m3(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1
) {
    constexpr std::uint32_t kUnitScale = 0x7F7F7F7FU;
    constexpr std::uint16_t kZero = 0U;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%10}, {%11, %12};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1),
          "r"(kUnitScale),
          "h"(kZero),
          "h"(kZero)
    );
}

__device__ __forceinline__ void mma_mxfp8_e5m2_e4m3(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1
) {
    constexpr std::uint32_t kUnitScale = 0x7F7F7F7FU;
    constexpr std::uint16_t kZero = 0U;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
        "f32.e5m2.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%10}, {%11, %12};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1),
          "r"(kUnitScale),
          "h"(kZero),
          "h"(kZero)
    );
}

__device__ __forceinline__ std::uint16_t f32x2_to_e4m3x2(float a, float b) {
    std::uint16_t out = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ std::uint16_t f32x2_to_e5m2x2(float a, float b) {
    std::uint16_t out = 0U;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ std::uint32_t fast_gelu_tanh_bf16x2(float x0, float x1) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubicCoeff = 0.044715f * kSqrt2OverPi;
    const float i0 = fmaf(x0 * x0, kCubicCoeff, kSqrt2OverPi) * x0;
    const float i1 = fmaf(x1 * x1, kCubicCoeff, kSqrt2OverPi) * x1;
    const __nv_bfloat162 in2 = __floats2bfloat162_rn(i0, i1);
    std::uint32_t in_u = 0U;
    std::memcpy(&in_u, &in2, sizeof(in_u));
    std::uint32_t out_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(out_u) : "r"(in_u));
    return out_u;
}

__device__ __forceinline__ float2 fast_gelu_finish_bf16x2(float x0, float x1, std::uint32_t out_u) {
    __nv_bfloat162 out2{};
    std::memcpy(&out2, &out_u, sizeof(out2));
    const float2 th = __bfloat1622float2(out2);
    const float hx0 = 0.5f * x0;
    const float hx1 = 0.5f * x1;
    return make_float2(fmaf(hx0, th.x, hx0), fmaf(hx1, th.y, hx1));
}

__device__ __forceinline__ float2 fast_gelu_pair_bf16x2(float x0, float x1) {
    return fast_gelu_finish_bf16x2(x0, x1, fast_gelu_tanh_bf16x2(x0, x1));
}

__device__ __forceinline__ std::uint16_t quant_pre_gelu_i8x2(float a, float b) {
    const int qa = __float2int_rn(fminf(fmaxf(a * 20.0f, -127.0f), 127.0f));
    const int qb = __float2int_rn(fminf(fmaxf(b * 20.0f, -127.0f), 127.0f));
    const auto ua =
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qa)));
    const auto ub =
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(qb)));
    return static_cast<std::uint16_t>(ua | (ub << 8U));
}

// Register-only 4-lane 4x4 transpose of uint32_t words (e.g. packed bf16x2).
// Self-inverse: converts between m16n8k32 column-strided pairs and contiguous
// 16-byte uint4 vectors for coalesced LDG.128 / STG.128 with zero SMEM.
__device__ __forceinline__ uint4 transpose_4x4_u32(uint4 v, int q_id) {
    const int b0 = q_id & 1;
    const int b1 = q_id >> 1;
    const std::uint32_t r_a = __shfl_xor_sync(kFullMask, b0 ? v.x : v.y, 1);
    const std::uint32_t r_b = __shfl_xor_sync(kFullMask, b0 ? v.z : v.w, 1);
    const std::uint32_t p0 = b0 ? r_a : v.x;
    const std::uint32_t p1 = b0 ? v.y : r_a;
    const std::uint32_t p2 = b0 ? r_b : v.z;
    const std::uint32_t p3 = b0 ? v.w : r_b;

    const std::uint32_t u_a = __shfl_xor_sync(kFullMask, b1 ? p0 : p2, 2);
    const std::uint32_t u_b = __shfl_xor_sync(kFullMask, b1 ? p1 : p3, 2);
    uint4 out;
    out.x = b1 ? u_a : p0;
    out.y = b1 ? u_b : p1;
    out.z = b1 ? p2 : u_a;
    out.w = b1 ? p3 : u_b;
    return out;
}

// Register-only 4-lane shuffle packing 8 MMA column-pairs (64 bytes/row) into
// 16 contiguous bytes per lane for bank-conflict-free STG.128 stores.
__device__ __forceinline__ uint4 pack_64b_row_quad(const std::uint16_t p[8], int q_id) {
    const std::uint32_t w0 =
        static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 16U);
    const std::uint32_t w1 =
        static_cast<std::uint32_t>(p[2]) | (static_cast<std::uint32_t>(p[3]) << 16U);
    const std::uint32_t w2 =
        static_cast<std::uint32_t>(p[4]) | (static_cast<std::uint32_t>(p[5]) << 16U);
    const std::uint32_t w3 =
        static_cast<std::uint32_t>(p[6]) | (static_cast<std::uint32_t>(p[7]) << 16U);
    const uint4 t = transpose_4x4_u32(make_uint4(w0, w1, w2, w3), q_id);
    uint4 out;
    out.x = __byte_perm(t.x, t.y, 0x5410U);
    out.y = __byte_perm(t.z, t.w, 0x5410U);
    out.z = __byte_perm(t.x, t.y, 0x7632U);
    out.w = __byte_perm(t.z, t.w, 0x7632U);
    return out;
}

__device__ __forceinline__ void unpack_64b_row_quad(uint4 v, int q_id, std::uint16_t p[8]) {
    const std::uint32_t x0 = __byte_perm(v.x, v.z, 0x5410U);
    const std::uint32_t x1 = __byte_perm(v.x, v.z, 0x7632U);
    const std::uint32_t x2 = __byte_perm(v.y, v.w, 0x5410U);
    const std::uint32_t x3 = __byte_perm(v.y, v.w, 0x7632U);

    const int b0 = q_id & 1;
    const int b1 = q_id >> 1;
    const std::uint32_t r_a = __shfl_xor_sync(kFullMask, b0 ? x0 : x1, 1);
    const std::uint32_t r_b = __shfl_xor_sync(kFullMask, b0 ? x2 : x3, 1);
    const std::uint32_t p0_lo = b0 ? r_a : x0;
    const std::uint32_t p0_hi = b0 ? x1 : r_a;
    const std::uint32_t p1_lo = b0 ? r_b : x2;
    const std::uint32_t p1_hi = b0 ? x3 : r_b;

    const std::uint32_t u_a = __shfl_xor_sync(kFullMask, b1 ? p0_lo : p1_lo, 2);
    const std::uint32_t u_b = __shfl_xor_sync(kFullMask, b1 ? p0_hi : p1_hi, 2);
    const std::uint32_t w0 = b1 ? u_a : p0_lo;
    const std::uint32_t w1 = b1 ? u_b : p0_hi;
    const std::uint32_t w2 = b1 ? p1_lo : u_a;
    const std::uint32_t w3 = b1 ? p1_hi : u_b;

    p[0] = static_cast<std::uint16_t>(w0 & 0xFFFFU);
    p[1] = static_cast<std::uint16_t>(w0 >> 16U);
    p[2] = static_cast<std::uint16_t>(w1 & 0xFFFFU);
    p[3] = static_cast<std::uint16_t>(w1 >> 16U);
    p[4] = static_cast<std::uint16_t>(w2 & 0xFFFFU);
    p[5] = static_cast<std::uint16_t>(w2 >> 16U);
    p[6] = static_cast<std::uint16_t>(w3 & 0xFFFFU);
    p[7] = static_cast<std::uint16_t>(w3 >> 16U);
}

#endif  // HYDRA3_SM120A_MXFP8

inline int query_sm_count() noexcept {
    static constexpr int kMaxDevices = 64;

    struct SmCountCache {
        std::atomic<int> cached[kMaxDevices];

        SmCountCache() noexcept {
            for (auto& slot : cached) {
                slot.store(0, std::memory_order_relaxed);
            }
        }
    };

    static SmCountCache cache;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 48;
    }
    if (dev >= 0 && dev < kMaxDevices) {
        const int v = cache.cached[dev].load(std::memory_order_relaxed);
        if (v > 0) {
            return v;
        }
    }
    int n_sms = 0;
    if (cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 48;
    }
    if (n_sms <= 0) {
        return 48;
    }
    if (dev >= 0 && dev < kMaxDevices) {
        cache.cached[dev].store(n_sms, std::memory_order_relaxed);
    }
    return n_sms;
}

inline bool query_is_sm120_device() noexcept {
    static constexpr int kMaxDevices = 64;

    struct Sm120Cache {
        std::atomic<std::int8_t> cached[kMaxDevices];

        Sm120Cache() noexcept {
            for (auto& slot : cached) {
                slot.store(std::int8_t{-1}, std::memory_order_relaxed);
            }
        }
    };

    static Sm120Cache cache;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev >= 0 && dev < kMaxDevices) {
        const std::int8_t v = cache.cached[dev].load(std::memory_order_relaxed);
        if (v >= 0) {
            return v != 0;
        }
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const bool is_sm120 = (major == 12 && minor == 0);
    if (dev >= 0 && dev < kMaxDevices) {
        cache.cached[dev].store(
            is_sm120 ? std::int8_t{1} : std::int8_t{0},
            std::memory_order_relaxed
        );
    }
    return is_sm120;
}

inline bool stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;
}

inline void set_smem_carveout_100(const void* fn) noexcept {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

inline void set_dyn_smem_and_carveout(const void* fn, int bytes) noexcept {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void ensure_mxfp8_k128_carveout(cudaStream_t stream) noexcept;
void ensure_mxfp8_k128_bf16_carveout(cudaStream_t stream) noexcept;
void ensure_mxfp8_add_ln_carveout(cudaStream_t stream) noexcept;
void ensure_mxfp8_k384_add_ln_carveout(cudaStream_t stream) noexcept;
void ensure_mxfp8_dx_bwd_carveout(cudaStream_t stream) noexcept;
void ensure_mxfp8_dw_carveout(cudaStream_t stream) noexcept;

}  // namespace hydra3::kernels::detail
