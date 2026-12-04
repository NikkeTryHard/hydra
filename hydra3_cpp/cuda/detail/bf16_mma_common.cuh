#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace hydra3::kernels::detail {

inline constexpr float kScorerLnEps = 1e-5f;
inline constexpr unsigned int kScorerFullMask = 0xFFFFFFFFU;
inline constexpr int kScorerMlpDynSmemBytes = 66 * 1024;  // 32 KiB sAct + 32 KiB sW[2] + 2 KiB sLN
inline constexpr int kScorerMlpBwdDynSmemBytes =
    72 * 1024;  // 32 KiB sAct + 32 KiB sW[2] + 2 KiB sLN + 6 KiB sGrad
inline constexpr int kBf16DwDynSmemBytes = 96 * 1024;  // 3 stages x (16 KiB sA + 16 KiB sB)

__device__ __forceinline__ void sc_cp_async_cg_16(std::uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void sc_ldmatrix_x4(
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

__device__ __forceinline__ void sc_ldmatrix_x4_trans(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    std::uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void sc_red_global_add_v2_f32(float* ptr, float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
#else
    atomicAdd(ptr, x);
    atomicAdd(ptr + 1, y);
#endif
}

__device__ __forceinline__ float sc_dgelu_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float x2 = x * x;
    const float inner = kSqrt2OverPi * x * (1.0f + kCoeff * x2);
    float th = 0.0f;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(inner));
    const float sech2 = 1.0f - th * th;
    const float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2);
    return 0.5f * (1.0f + th + x * sech2 * d_inner);
}

__device__ __forceinline__ void sc_mma_bf16(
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
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float2 sc_gelu_pair(float x0, float x1) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float i0 = kSqrt2OverPi * x0 * (1.0f + 0.044715f * x0 * x0);
    const float i1 = kSqrt2OverPi * x1 * (1.0f + 0.044715f * x1 * x1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const __nv_bfloat162 in2 = __floats2bfloat162_rn(i0, i1);
    std::uint32_t in_u = 0U;
    std::memcpy(&in_u, &in2, sizeof(in_u));
    std::uint32_t out_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(out_u) : "r"(in_u));
    __nv_bfloat162 out2{};
    std::memcpy(&out2, &out_u, sizeof(out2));
    const float2 th = __bfloat1622float2(out2);
    return make_float2(0.5f * x0 * (1.0f + th.x), 0.5f * x1 * (1.0f + th.y));
#else
    float t0 = 0.0f;
    float t1 = 0.0f;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(i0));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(i1));
    return make_float2(0.5f * x0 * (1.0f + t0), 0.5f * x1 * (1.0f + t1));
#endif
}

__device__ __forceinline__ uint4 sc_transpose_4x4(uint4 v, int q_id) {
    const int b0 = q_id & 1;
    const int b1 = q_id >> 1;
    const std::uint32_t r_a = __shfl_xor_sync(kScorerFullMask, b0 ? v.x : v.y, 1);
    const std::uint32_t r_b = __shfl_xor_sync(kScorerFullMask, b0 ? v.z : v.w, 1);
    const std::uint32_t p0 = b0 ? r_a : v.x;
    const std::uint32_t p1 = b0 ? v.y : r_a;
    const std::uint32_t p2 = b0 ? r_b : v.z;
    const std::uint32_t p3 = b0 ? v.w : r_b;

    const std::uint32_t u_a = __shfl_xor_sync(kScorerFullMask, b1 ? p0 : p2, 2);
    const std::uint32_t u_b = __shfl_xor_sync(kScorerFullMask, b1 ? p1 : p3, 2);
    uint4 out;
    out.x = b1 ? u_a : p0;
    out.y = b1 ? u_b : p1;
    out.z = b1 ? p2 : u_a;
    out.w = b1 ? p3 : u_b;
    return out;
}

__device__ __forceinline__ void sc_gemm_slab_64x128_k64(
    float acc[8][4],
    std::uint32_t sAct_slab_base,
    std::uint32_t sW_slot_base,
    int warp_m,
    int warp_n,
    int a_lane_r,
    int a_lane_c,
    int b_lane_r,
    int b_lane_c
) {
    constexpr int kSlabRowBytes = 128;  // 64 BF16 = 8 x 16B chunks, swizzle ch ^ (r & 7)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k_chunk = ks * 2;
        std::uint32_t a0 = 0U, a1 = 0U, a2 = 0U, a3 = 0U;
        {
            const int r = warp_m + a_lane_r;
            const int c = (k_chunk + a_lane_c) ^ (r & 7);
            sc_ldmatrix_x4(
                a0,
                a1,
                a2,
                a3,
                sAct_slab_base + static_cast<std::uint32_t>(r * kSlabRowBytes + (c << 4))
            );
        }
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int n = warp_n + pair * 16 + b_lane_r;
            const int c = (k_chunk + b_lane_c) ^ (n & 7);
            std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
            sc_ldmatrix_x4(
                b00,
                b01,
                b10,
                b11,
                sW_slot_base + static_cast<std::uint32_t>(n * kSlabRowBytes + (c << 4))
            );
            sc_mma_bf16(
                acc[pair * 2 + 0][0],
                acc[pair * 2 + 0][1],
                acc[pair * 2 + 0][2],
                acc[pair * 2 + 0][3],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01
            );
            sc_mma_bf16(
                acc[pair * 2 + 1][0],
                acc[pair * 2 + 1][1],
                acc[pair * 2 + 1][2],
                acc[pair * 2 + 1][3],
                a0,
                a1,
                a2,
                a3,
                b10,
                b11
            );
        }
    }
}

void ensure_scorer_mlp_fwd_carveout(cudaStream_t stream) noexcept;
void ensure_critic_fwd_carveout(cudaStream_t stream) noexcept;
void ensure_bf16_dw_splitk_carveout(cudaStream_t stream) noexcept;
void ensure_scorer_mlp_bwd_carveout(cudaStream_t stream) noexcept;

}  // namespace hydra3::kernels::detail
