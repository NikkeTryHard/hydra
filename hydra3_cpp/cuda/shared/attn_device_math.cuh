#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "../detail/v8_ptx_guards.cuh"
#include "attn_graph_shape.cuh"

namespace hydra3::kernels::v8::detail {

__device__ __forceinline__ void v8_pdl_wait() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void v8_pdl_launch_dependents() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float v8_fast_exp2f(float x) {
    float y = 0.0f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float v8_sigmoid_f32(float x) {
    return __frcp_rn(1.0f + v8_fast_exp2f(-x * kAttnLog2e));
}

__device__ __forceinline__ std::uint32_t v8_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &p, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 v8_unpack_bf16x2(std::uint32_t u) {
    __nv_bfloat162 p{};
    std::memcpy(&p, &u, sizeof(p));
    return __bfloat1622float2(p);
}

__device__ __forceinline__ float v8_warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float v8_warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kAttnFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float v8_quad_sum_f32(float v) {
    v += __shfl_xor_sync(kAttnFullMask, v, 1);
    v += __shfl_xor_sync(kAttnFullMask, v, 2);
    return v;
}

__device__ __forceinline__ float v8_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kAttnFullMask, v, 2));
    return v;
}

__device__ __forceinline__ float v8_sub8_sum_f32(float v) {
    v += __shfl_xor_sync(kAttnFullMask, v, 1);
    v += __shfl_xor_sync(kAttnFullMask, v, 2);
    v += __shfl_xor_sync(kAttnFullMask, v, 4);
    return v;
}

// Clamps fmaxf(0.0f, val) before signed int atomicMax (#466 H1).
__device__ __forceinline__ void v8_atomic_max_nonneg_f32(float* addr, float val) {
    const float clamped = fmaxf(0.0f, val);
    if (isfinite(clamped)) {
        const int bits = __float_as_int(clamped);
        auto* iaddr = reinterpret_cast<int*>(addr);
        if (bits > *iaddr) {
            atomicMax(iaddr, bits);
        }
    }
}

__device__ __forceinline__ void v8_red_global_add_v2_f32(float* ptr, float x, float y) {
#if HYDRA3_V8_HAS_PDL
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
#else
    atomicAdd(ptr, x);
    atomicAdd(ptr + 1, y);
#endif
}

__device__ __forceinline__ void v8_mma_m16n8k16_bf16(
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

__device__ __forceinline__ void v8_transpose_4x4_u32_quad(
    int g_col,
    std::uint32_t& a,
    std::uint32_t& b,
    std::uint32_t& c,
    std::uint32_t& d
) {
    const bool odd = (g_col & 1) != 0;
    const std::uint32_t s0 = odd ? a : b;
    const std::uint32_t s1 = odd ? c : d;
    const std::uint32_t r0 = __shfl_xor_sync(kAttnFullMask, s0, 1);
    const std::uint32_t r1 = __shfl_xor_sync(kAttnFullMask, s1, 1);
    const std::uint32_t t0 = odd ? r0 : a;
    const std::uint32_t t1 = odd ? b : r0;
    const std::uint32_t t2 = odd ? r1 : c;
    const std::uint32_t t3 = odd ? d : r1;

    const bool hi = (g_col & 2) != 0;
    const std::uint32_t u0 = hi ? t0 : t2;
    const std::uint32_t u1 = hi ? t1 : t3;
    const std::uint32_t w0 = __shfl_xor_sync(kAttnFullMask, u0, 2);
    const std::uint32_t w1 = __shfl_xor_sync(kAttnFullMask, u1, 2);
    a = hi ? w0 : t0;
    b = hi ? w1 : t1;
    c = hi ? t2 : w0;
    d = hi ? t3 : w1;
}

__device__ __forceinline__ void v8_ldmatrix_x2(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x4(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x2_trans(
    std::uint32_t& b0,
    std::uint32_t& b1,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_ldmatrix_x4_trans(
    std::uint32_t& a0,
    std::uint32_t& a1,
    std::uint32_t& a2,
    std::uint32_t& a3,
    const void* smem_ptr
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void v8_stmatrix_x4(
    void* smem_ptr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if HYDRA3_V8_HAS_PDL
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};"
                 :
                 : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
#else
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int group = lane >> 2;
    const std::uint32_t word_off = static_cast<std::uint32_t>(lane & 3) * 4U;
    auto store_mat = [&](int src_base, std::uint32_t val) {
        const std::uint32_t row_addr = __shfl_sync(kAttnFullMask, addr, src_base + group);
        asm volatile("st.shared.u32 [%0], %1;\n" : : "r"(row_addr + word_off), "r"(val) : "memory");
    };
    store_mat(0, r0);
    store_mat(8, r1);
    store_mat(16, r2);
    store_mat(24, r3);
#endif
}

// Normalizes 8 BF16 elements owned by lane8 (0..7) for a single 64-dim row and
// writes the swizzled BF16 result + optional FP32 rstd.
__device__ __forceinline__ void v8_norm_row_d64_sub8(
    uint4 raw_u4,
    const __nv_bfloat16* __restrict__ s_gamma,
    int lane8,
    float rms_eps,
    float* __restrict__ rstd_out_elem,
    uint4& out_u4
) {
    const float2 f0 = v8_unpack_bf16x2(raw_u4.x);
    const float2 f1 = v8_unpack_bf16x2(raw_u4.y);
    const float2 f2 = v8_unpack_bf16x2(raw_u4.z);
    const float2 f3 = v8_unpack_bf16x2(raw_u4.w);

    const float partial_sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x +
        f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    const float sum_sq = v8_sub8_sum_f32(partial_sq);
    const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps);
    if (lane8 == 0 && rstd_out_elem != nullptr) {
        *rstd_out_elem = rstd;
    }

    const uint4 g_u4 = reinterpret_cast<const uint4*>(s_gamma)[lane8];
    const float2 g0 = v8_unpack_bf16x2(g_u4.x);
    const float2 g1 = v8_unpack_bf16x2(g_u4.y);
    const float2 g2 = v8_unpack_bf16x2(g_u4.z);
    const float2 g3 = v8_unpack_bf16x2(g_u4.w);

    out_u4.x = v8_pack_bf16x2(f0.x * rstd * g0.x, f0.y * rstd * g0.y);
    out_u4.y = v8_pack_bf16x2(f1.x * rstd * g1.x, f1.y * rstd * g1.y);
    out_u4.z = v8_pack_bf16x2(f2.x * rstd * g2.x, f2.y * rstd * g2.y);
    out_u4.w = v8_pack_bf16x2(f3.x * rstd * g3.x, f3.y * rstd * g3.y);
}

// Loads a 64-dim row via 8-lane sub-group, fetches cached rstd (or computes it
// if null), normalizes with FP32 s_gamma, and returns BF16 uint4.
__device__ __forceinline__ uint4 v8_load_and_norm_row_bwd_sub8(
    const uint4* __restrict__ qkv_v,
    const float* __restrict__ rstd_in,
    const float* __restrict__ s_gamma,
    float* __restrict__ s_rstd_dst,
    int bh,
    int r,
    int lane8,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    float rms_eps
) {
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    if (r >= kAttnSeqLen) {
        if (lane8 == 0) {
            s_rstd_dst[r] = 0.0f;
        }
        return zero4;
    }

    const std::size_t row_off =
        static_cast<std::size_t>(r) * static_cast<std::size_t>(row_stride_vec);
    const uint4 raw = qkv_v[row_off + static_cast<std::size_t>(comp_vec_off + h_vec + lane8)];
    const float2 f0 = v8_unpack_bf16x2(raw.x);
    const float2 f1 = v8_unpack_bf16x2(raw.y);
    const float2 f2 = v8_unpack_bf16x2(raw.z);
    const float2 f3 = v8_unpack_bf16x2(raw.w);

    float rstd = 0.0f;
    if (rstd_in != nullptr) {
        rstd = rstd_in
            [static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen) +
             static_cast<std::size_t>(r)];
    } else {
        const float partial_sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
            f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
        const float sum_sq = v8_sub8_sum_f32(partial_sq);
        rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps);
    }
    if (lane8 == 0) {
        s_rstd_dst[r] = rstd;
    }

    const int d_base = lane8 * 8;
    return make_uint4(
        v8_pack_bf16x2(f0.x * rstd * s_gamma[d_base + 0], f0.y * rstd * s_gamma[d_base + 1]),
        v8_pack_bf16x2(f1.x * rstd * s_gamma[d_base + 2], f1.y * rstd * s_gamma[d_base + 3]),
        v8_pack_bf16x2(f2.x * rstd * s_gamma[d_base + 4], f2.y * rstd * s_gamma[d_base + 5]),
        v8_pack_bf16x2(f3.x * rstd * s_gamma[d_base + 6], f3.y * rstd * s_gamma[d_base + 7])
    );
}

}  // namespace hydra3::kernels::v8::detail
