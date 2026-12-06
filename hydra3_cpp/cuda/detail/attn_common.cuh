#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels::detail {

inline constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ std::uint16_t pack_fp8x2_e4m3(float a, float b) {
    return __nv_fp8x2_e4m3(make_float2(a, b)).__x;
}

__device__ __forceinline__ std::uint16_t pack_fp8x2_e5m2(float a, float b) {
    return __nv_fp8x2_e5m2(make_float2(a, b)).__x;
}

__device__ __forceinline__ float warp_max_attn(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ void atomic_max_amax_u32(std::uint32_t* d_amax_cur, float val) {
    if (d_amax_cur != nullptr && val > 0.0f && isfinite(val)) {
        const std::uint32_t u = __float_as_uint(val);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

__device__ __forceinline__ std::uint32_t splat_u8_to_u32(std::uint32_t v) {
    return v | (v << 8U) | (v << 16U) | (v << 24U);
}

__device__ __forceinline__ void red_global_add_v2_f32_attn(float* ptr, float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
#else
    atomicAdd(ptr, x);
    atomicAdd(ptr + 1, y);
#endif
}

template <int D>
__device__ __forceinline__ int swiz_fp8_d(int r, int ch) {
    if constexpr (D == 32) {
        return ch ^ ((r >> 2) & 1);
    } else {
        return ch ^ ((r >> 1) & 3);
    }
}

__device__ __forceinline__ std::uint32_t add_bf16x2_u32(std::uint32_t a, std::uint32_t b) {
    const __nv_bfloat162 pa = *reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162 pb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162 s = __hadd2(pa, pb);
    return *reinterpret_cast<const std::uint32_t*>(&s);
}

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
    return make_uint4(
        add_bf16x2_u32(a.x, b.x),
        add_bf16x2_u32(a.y, b.y),
        add_bf16x2_u32(a.z, b.z),
        add_bf16x2_u32(a.w, b.w)
    );
}

template <bool kSelectedQuery>
__device__ __forceinline__ int selected_query_row(
    const std::uint8_t* query_idx,
    int batch_index,
    int seq_len,
    int row
) {
    if (row >= seq_len) {
        return -1;
    }
    if constexpr (kSelectedQuery) {
        const std::size_t base =
            static_cast<std::size_t>(batch_index) * static_cast<std::size_t>(seq_len);
        return static_cast<int>(query_idx[base + static_cast<std::size_t>(row)]);
    }
    return row;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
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
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void transpose_4x4_u32_quad(
    int g_col,
    std::uint32_t& a,
    std::uint32_t& b,
    std::uint32_t& c,
    std::uint32_t& d
) {
    const bool odd = (g_col & 1) != 0;
    const std::uint32_t s0 = odd ? a : b;
    const std::uint32_t s1 = odd ? c : d;
    const std::uint32_t r0 = __shfl_xor_sync(kFullMask, s0, 1);
    const std::uint32_t r1 = __shfl_xor_sync(kFullMask, s1, 1);
    const std::uint32_t t0 = odd ? r0 : a;
    const std::uint32_t t1 = odd ? b : r0;
    const std::uint32_t t2 = odd ? r1 : c;
    const std::uint32_t t3 = odd ? d : r1;

    const bool hi = (g_col & 2) != 0;
    const std::uint32_t u0 = hi ? t0 : t2;
    const std::uint32_t u1 = hi ? t1 : t3;
    const std::uint32_t w0 = __shfl_xor_sync(kFullMask, u0, 2);
    const std::uint32_t w1 = __shfl_xor_sync(kFullMask, u1, 2);
    a = hi ? w0 : t0;
    b = hi ? w1 : t1;
    c = hi ? t2 : w0;
    d = hi ? t3 : w1;
}

__device__ __forceinline__ void ldmatrix_x2(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void stmatrix_x4(
    void* smem_ptr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};"
                 :
                 : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
#else
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int group = lane >> 2;
    const std::uint32_t word_off = static_cast<std::uint32_t>(lane & 3) * 4U;
    auto store_mat = [&](int src_base, std::uint32_t val) {
        const std::uint32_t row_addr = __shfl_sync(kFullMask, addr, src_base + group);
        asm volatile("st.shared.u32 [%0], %1;\n" : : "r"(row_addr + word_off), "r"(val) : "memory");
    };
    store_mat(0, r0);
    store_mat(8, r1);
    store_mat(16, r2);
    store_mat(24, r3);
#endif
}

#if (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1200) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
#define HYDRA3_SM120A_MXFP8 1
#else
#define HYDRA3_SM120A_MXFP8 0
#endif

#if HYDRA3_SM120A_MXFP8
__device__ __forceinline__ void mma_mxfp8_m16n8k32_e4m3(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1,
    std::uint32_t sfa,
    std::uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0),
          "r"(a1),
          "r"(a2),
          "r"(a3),
          "r"(b0),
          "r"(b1),
          "r"(sfa),
          "h"(static_cast<std::uint16_t>(0U)),
          "h"(static_cast<std::uint16_t>(0U)),
          "r"(sfb),
          "h"(static_cast<std::uint16_t>(0U)),
          "h"(static_cast<std::uint16_t>(0U))
    );
}

__device__ __forceinline__ void ldmatrix_m16n16_x1_trans_b8(
    std::uint32_t& r0,
    std::uint32_t& r1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void stmatrix_x2(void* smem_ptr, std::uint32_t r0, std::uint32_t r1) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [%0], {%1, %2};"
                 :
                 : "r"(addr), "r"(r0), "r"(r1)
                 : "memory");
}

__device__ __forceinline__ std::uint16_t cvt_bf16x2_to_e4m3x2(std::uint32_t bf2) {
    std::uint16_t out = 0U;
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(out) : "r"(bf2));
#else
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(f.x), "f"(f.y));
#endif
    return out;
}

__device__ __forceinline__ std::uint32_t habs2_u32(std::uint32_t x) {
    const __nv_bfloat162 v = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

__device__ __forceinline__ std::uint32_t hmax2_u32(std::uint32_t a, std::uint32_t b) {
    const __nv_bfloat162 v = __hmax2(
        *reinterpret_cast<const __nv_bfloat162*>(&a),
        *reinterpret_cast<const __nv_bfloat162*>(&b)
    );
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

__device__ __forceinline__ float amax_bf16x8(uint4 v) {
    const std::uint32_t m01 = hmax2_u32(habs2_u32(v.x), habs2_u32(v.y));
    const std::uint32_t m23 = hmax2_u32(habs2_u32(v.z), habs2_u32(v.w));
    const std::uint32_t m = hmax2_u32(m01, m23);
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m));
    return fmaxf(f.x, f.y);
}

__device__ __forceinline__ void compute_ue8m0_e4m3(
    float amax,
    std::uint32_t& out_sf,
    float& out_inv
) {
    if (amax <= 0.0f) {
        out_sf = 127U;
        out_inv = 0.0f;
        return;
    }
    const float scaled = amax * (1.0f / 448.0f);
    std::uint32_t exp_u = (__float_as_uint(scaled) + 0x007FFFFFU) >> 23U;
    if (exp_u < 1U) {
        exp_u = 1U;
    } else if (exp_u > 254U) {
        exp_u = 254U;
    }
    out_sf = exp_u;
    out_inv = __uint_as_float((254U - exp_u) << 23U);
}

__device__ __forceinline__ uint2 quant_bf16x8_to_e4m3x8(uint4 v, float inv) {
    const __nv_bfloat162 s = __float2bfloat162_rn(inv);
    const __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.x), s);
    const __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.y), s);
    const __nv_bfloat162 b2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.z), s);
    const __nv_bfloat162 b3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v.w), s);
    const std::uint32_t lo = static_cast<std::uint32_t>(
                                 cvt_bf16x2_to_e4m3x2(*reinterpret_cast<const std::uint32_t*>(&b0))
                             ) |
        (static_cast<std::uint32_t>(
             cvt_bf16x2_to_e4m3x2(*reinterpret_cast<const std::uint32_t*>(&b1))
         )
         << 16U);
    const std::uint32_t hi = static_cast<std::uint32_t>(
                                 cvt_bf16x2_to_e4m3x2(*reinterpret_cast<const std::uint32_t*>(&b2))
                             ) |
        (static_cast<std::uint32_t>(
             cvt_bf16x2_to_e4m3x2(*reinterpret_cast<const std::uint32_t*>(&b3))
         )
         << 16U);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ std::uint32_t pack_p_pair_u32(
    int lane,
    std::uint32_t p0,
    std::uint32_t p1
) {
    const int g_col = lane & 3;
    const bool odd = (g_col & 1) != 0;
    const std::uint32_t keep = odd ? p1 : p0;
    const std::uint32_t send = odd ? p0 : p1;
    const std::uint32_t recv = __shfl_xor_sync(kFullMask, send, 1);
    const std::uint32_t lo = odd ? recv : keep;
    const std::uint32_t hi = odd ? keep : recv;
    const std::uint32_t word = lo | (hi << 16U);
    const int src = (lane & ~3) | ((g_col & 1) << 1) | (g_col >> 1);
    return __shfl_sync(kFullMask, word, src);
}

__device__ __forceinline__ void shuffle_e4m3x8_to_m16n8k32_a(
    int lane,
    uint2 r0_q,
    uint2 r1_q,
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3
) {
    const int g_col = lane & 3;
    const int src0 = (lane & ~3) | (g_col >> 1);
    const int src1 = (lane & ~3) | 2 | (g_col >> 1);
    const bool odd = (g_col & 1) != 0;
    const std::uint32_t a0_lo = __shfl_sync(kFullMask, r0_q.x, src0);
    const std::uint32_t a0_hi = __shfl_sync(kFullMask, r0_q.y, src0);
    const std::uint32_t a1_lo = __shfl_sync(kFullMask, r1_q.x, src0);
    const std::uint32_t a1_hi = __shfl_sync(kFullMask, r1_q.y, src0);
    const std::uint32_t a2_lo = __shfl_sync(kFullMask, r0_q.x, src1);
    const std::uint32_t a2_hi = __shfl_sync(kFullMask, r0_q.y, src1);
    const std::uint32_t a3_lo = __shfl_sync(kFullMask, r1_q.x, src1);
    const std::uint32_t a3_hi = __shfl_sync(kFullMask, r1_q.y, src1);
    a0 = odd ? a0_hi : a0_lo;
    a1 = odd ? a1_hi : a1_lo;
    a2 = odd ? a2_hi : a2_lo;
    a3 = odd ? a3_hi : a3_lo;
}

template <bool kApplyScale = true>
__device__ __forceinline__ void pack_5tiles_to_m16n8k32_fp8(
    int lane,
    const float m[5][4],
    float sc0,
    float sc1,
    std::uint32_t& pa00,
    std::uint32_t& pa01,
    std::uint32_t& pa02,
    std::uint32_t& pa03,
    std::uint32_t& pa10,
    std::uint32_t& pa11
) {
    auto q2 = [](float a, float b, float sc) -> std::uint32_t {
        if constexpr (kApplyScale) {
            return static_cast<std::uint32_t>(pack_fp8x2_e4m3(a * sc, b * sc));
        } else {
            (void)sc;
            return static_cast<std::uint32_t>(pack_fp8x2_e4m3(a, b));
        }
    };
    pa00 = pack_p_pair_u32(lane, q2(m[0][0], m[0][1], sc0), q2(m[1][0], m[1][1], sc0));
    pa01 = pack_p_pair_u32(lane, q2(m[0][2], m[0][3], sc1), q2(m[1][2], m[1][3], sc1));
    pa02 = pack_p_pair_u32(lane, q2(m[2][0], m[2][1], sc0), q2(m[3][0], m[3][1], sc0));
    pa03 = pack_p_pair_u32(lane, q2(m[2][2], m[2][3], sc1), q2(m[3][2], m[3][3], sc1));
    pa10 = pack_p_pair_u32(lane, q2(m[4][0], m[4][1], sc0), 0U);
    pa11 = pack_p_pair_u32(lane, q2(m[4][2], m[4][3], sc1), 0U);
}
#endif

}  // namespace hydra3::kernels::detail
