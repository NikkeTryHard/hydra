#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

constexpr float kEmbedLnEps = 1e-5f;
constexpr unsigned int kEmbedFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ void embed_cp_async_cg_16(
    std::uint32_t smem_addr,
    const void* gmem_ptr
) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void embed_ldmatrix_x4(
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

__device__ __forceinline__ void embed_mma_m16n8k16_bf16(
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

__device__ __forceinline__ std::uint16_t embed_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    std::uint16_t out = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    const __nv_fp8x2_e4m3 p(make_float2(a, b));
    return static_cast<std::uint16_t>(p.__x);
#endif
}

__device__ __forceinline__ uint4 embed_transpose_4x4_u32(uint4 v, int q_id) {
    const int b0 = q_id & 1;
    const int b1 = q_id >> 1;
    const std::uint32_t r_a = __shfl_xor_sync(kEmbedFullMask, b0 ? v.x : v.y, 1);
    const std::uint32_t r_b = __shfl_xor_sync(kEmbedFullMask, b0 ? v.z : v.w, 1);
    const std::uint32_t p0 = b0 ? r_a : v.x;
    const std::uint32_t p1 = b0 ? v.y : r_a;
    const std::uint32_t p2 = b0 ? r_b : v.z;
    const std::uint32_t p3 = b0 ? v.w : r_b;

    const std::uint32_t u_a = __shfl_xor_sync(kEmbedFullMask, b1 ? p0 : p2, 2);
    const std::uint32_t u_b = __shfl_xor_sync(kEmbedFullMask, b1 ? p1 : p3, 2);
    uint4 out;
    out.x = b1 ? u_a : p0;
    out.y = b1 ? u_b : p1;
    out.z = b1 ? p2 : u_a;
    out.w = b1 ? p3 : u_b;
    return out;
}

__device__ __forceinline__ uint4 embed_pack_64b_row_quad(const std::uint16_t p[8], int q_id) {
    const std::uint32_t w0 =
        static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 16U);
    const std::uint32_t w1 =
        static_cast<std::uint32_t>(p[2]) | (static_cast<std::uint32_t>(p[3]) << 16U);
    const std::uint32_t w2 =
        static_cast<std::uint32_t>(p[4]) | (static_cast<std::uint32_t>(p[5]) << 16U);
    const std::uint32_t w3 =
        static_cast<std::uint32_t>(p[6]) | (static_cast<std::uint32_t>(p[7]) << 16U);
    const uint4 t = embed_transpose_4x4_u32(make_uint4(w0, w1, w2, w3), q_id);
    uint4 out;
    out.x = __byte_perm(t.x, t.y, 0x5410U);
    out.y = __byte_perm(t.z, t.w, 0x5410U);
    out.z = __byte_perm(t.x, t.y, 0x7632U);
    out.w = __byte_perm(t.z, t.w, 0x7632U);
    return out;
}

// Persistent BF16 Tensor Core kernel (sm_80+ through sm_120a) fusing:
//   1. Token projection: x_proj[M, 128] = tokens[M, 48] @ features_w^T + features_b
//   2. Role addition:    x_pre[M, 128]  = x_proj + role_table[row % 39]
//   3. norm_in:          x_in0[M, 128]  = LN(x_pre, norm_in_w, norm_in_b)
//   4. Layer-0 norm_attn: ln_attn0      = LN(x_in0, norm_attn_w, norm_attn_b)
//      emitted as either FP8 E4M3 (kEmitFp8=true) or BF16 (kEmitFp8=false).
// Pins features_w (12 KiB) and role_table (9.75 KiB) in SMEM with 2-stage
// double-buffered token tiles (12 KiB) and split sLN buffers (2 KiB) for
// 2 CTAs/SM occupancy (35.75 KiB SMEM/CTA) and zero DRAM round-trips of x_proj
// or x_in0.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kEmbedLnMinBlocks = 1;
#else
constexpr int kEmbedLnMinBlocks = 2;
#endif

template <bool kEmitFp8, bool kSaveStats>
__global__ __launch_bounds__(256, kEmbedLnMinBlocks) void embed_ln_bf16_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ features_w,
    const __nv_bfloat16* __restrict__ features_b,
    const __nv_bfloat16* __restrict__ role_table,
    const __nv_bfloat16* __restrict__ norm_in_w,
    const __nv_bfloat16* __restrict__ norm_in_b,
    const __nv_bfloat16* __restrict__ norm_attn_w,
    const __nv_bfloat16* __restrict__ norm_attn_b,
    __nv_bfloat16* __restrict__ x_pre_out,
    __nv_bfloat16* __restrict__ x_in0_out,
    float* __restrict__ norm_in_mean,
    float* __restrict__ norm_in_rstd,
    void* __restrict__ ln_attn_out,
    float* __restrict__ ln_attn_mean,
    float* __restrict__ ln_attn_rstd,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int M
) {
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kK = kTokenWidth;  // 48
    constexpr int kKSteps = 3;  // 3 x 16 = 48
    constexpr int kSlabStrideBytes = 32;  // 16 BF16 per row per k-slab

    __shared__ alignas(128) std::uint8_t sW[kKSteps * kBN * kSlabStrideBytes];  // 12 KiB
    __shared__ alignas(128) __nv_bfloat16 sRole[kTokenCount * kBN];  // 9.75 KiB
    __shared__ alignas(128) std::uint8_t sA[2][kKSteps * kBM * kSlabStrideBytes];  // 12 KiB
    __shared__ float sLN0[kBM * 4];  // 1 KiB (norm_in)
    __shared__ float sLN1[kBM * 4];  // 1 KiB (norm_attn0)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sW_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sW));
    const auto sRole_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sRole));
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[0]));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[1]));

    // Load features_w [128, 48] into 3 bank-conflict-free [128][32B] k-slabs.
    const int w_r = tid >> 1;  // 0..127
    const int w_c = tid & 1;  // 0..1 (16B chunk within 32B k-slab)
    const int w_c_swiz = w_c ^ ((w_r >> 2) & 1);
#pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
        const std::uint32_t dst_off =
            static_cast<std::uint32_t>((ks * kBN + w_r) * kSlabStrideBytes + (w_c_swiz << 4));
        embed_cp_async_cg_16(
            sW_base + dst_off,
            features_w + static_cast<std::size_t>(w_r) * kK +
                static_cast<std::size_t>((ks * 2 + w_c) * 8)
        );
    }

    // Load role_table [39, 128] (624 x 16B chunks).
    constexpr int kRoleChunks = (kTokenCount * kBN) / 8;  // 624
    for (int i = tid; i < kRoleChunks; i += 256) {
        embed_cp_async_cg_16(
            sRole_base + static_cast<std::uint32_t>(i << 4),
            role_table + static_cast<std::size_t>(i) * 8U
        );
    }

    auto issue_a = [&](int stage, int mt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        std::uint8_t* ptr = sA[stage];
        const int mb = mt * kBM;
        {
            const int ks = tid >> 7;  // 0..1
            const int r = (tid >> 1) & 63;  // 0..63
            const int c = tid & 1;  // 0..1
            const int c_swiz = c ^ ((r >> 2) & 1);
            const std::uint32_t off =
                static_cast<std::uint32_t>((ks * kBM + r) * kSlabStrideBytes + (c_swiz << 4));
            const int gr = mb + r;
            if (gr < M) {
                embed_cp_async_cg_16(
                    base + off,
                    tokens + static_cast<std::size_t>(gr) * kK +
                        static_cast<std::size_t>((ks * 2 + c) * 8)
                );
            } else {
                *reinterpret_cast<uint4*>(ptr + off) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        if (tid < 128) {
            constexpr int ks = 2;
            const int r = tid >> 1;  // 0..63
            const int c = tid & 1;  // 0..1
            const int c_swiz = c ^ ((r >> 2) & 1);
            const std::uint32_t off =
                static_cast<std::uint32_t>((ks * kBM + r) * kSlabStrideBytes + (c_swiz << 4));
            const int gr = mb + r;
            if (gr < M) {
                embed_cp_async_cg_16(
                    base + off,
                    tokens + static_cast<std::size_t>(gr) * kK +
                        static_cast<std::size_t>((ks * 2 + c) * 8)
                );
            } else {
                *reinterpret_cast<uint4*>(ptr + off) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Commit sW + sRole + first sA[0] tile together in group 0.
    issue_a(0, m_worker);

    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;

    const float inv_s = kEmitFp8 ? (*d_inv_scale) : 0.0f;
    float local_max = 0.0f;

    int stage = 0;
    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int next_mt = mt + m_stride;
        if (next_mt < m_tiles) {
            issue_a(stage ^ 1, next_mt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const std::uint32_t cur_sA = (stage == 0) ? sA_base0 : sA_base1;
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            std::uint32_t a0 = 0U;
            std::uint32_t a1 = 0U;
            std::uint32_t a2 = 0U;
            std::uint32_t a3 = 0U;
            {
                const int r = warp_m + a_lane_r;
                const int c = a_lane_c ^ ((r >> 2) & 1);
                embed_ldmatrix_x4(
                    a0,
                    a1,
                    a2,
                    a3,
                    cur_sA +
                        static_cast<std::uint32_t>((ks * kBM + r) * kSlabStrideBytes + (c << 4))
                );
            }
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n = warp_n + pair * 16 + b_lane_r;
                const int c = b_lane_c ^ ((n >> 2) & 1);
                std::uint32_t b00 = 0U;
                std::uint32_t b01 = 0U;
                std::uint32_t b10 = 0U;
                std::uint32_t b11 = 0U;
                embed_ldmatrix_x4(
                    b00,
                    b01,
                    b10,
                    b11,
                    sW_base +
                        static_cast<std::uint32_t>((ks * kBN + n) * kSlabStrideBytes + (c << 4))
                );
                embed_mma_m16n8k16_bf16(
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
                embed_mma_m16n8k16_bf16(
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

        const int mb = mt * kBM;

        // Stage 1: add features_b + role_table[gr % 39], optionally store x_pre_out,
        // and reduce norm_in (sum, sum2) into sLN0.
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const int tok_s = valid ? (gr % kTokenCount) : 0;
            const __nv_bfloat16* role_row = sRole + tok_s * kBN;

            std::uint32_t pre_u32[8];
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 fbf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(features_b + c))
                );
                const __nv_bfloat162 xp = __floats2bfloat162_rn(
                    acc[ni][sub * 2 + 0] + fbf.x,
                    acc[ni][sub * 2 + 1] + fbf.y
                );
                const __nv_bfloat162 rv = *reinterpret_cast<const __nv_bfloat162*>(role_row + c);
                const __nv_bfloat162 xpre = __hadd2(xp, rv);
                if constexpr (kSaveStats) {
                    std::memcpy(&pre_u32[ni], &xpre, sizeof(xpre));
                }
                const float2 xf = __bfloat1622float2(xpre);
                acc[ni][sub * 2 + 0] = xf.x;
                acc[ni][sub * 2 + 1] = xf.y;
                sum += xf.x + xf.y;
                sum2 += xf.x * xf.x + xf.y * xf.y;
            }
            if constexpr (kSaveStats) {
                if (x_pre_out != nullptr) {
                    const uint4 st0 = embed_transpose_4x4_u32(
                        make_uint4(pre_u32[0], pre_u32[1], pre_u32[2], pre_u32[3]),
                        q_id
                    );
                    const uint4 st1 = embed_transpose_4x4_u32(
                        make_uint4(pre_u32[4], pre_u32[5], pre_u32[6], pre_u32[7]),
                        q_id
                    );
                    if (valid) {
                        const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                        *reinterpret_cast<uint4*>(x_pre_out + row_off + q_id * 8) = st0;
                        *reinterpret_cast<uint4*>(x_pre_out + row_off + 32 + q_id * 8) = st1;
                    }
                }
            }
            sum += __shfl_xor_sync(kEmbedFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kEmbedFullMask, sum2, 1);
            sum += __shfl_xor_sync(kEmbedFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kEmbedFullMask, sum2, 2);
            if (q_id == 0) {
                sLN0[r * 4 + half_n * 2 + 0] = sum;
                sLN0[r * 4 + half_n * 2 + 1] = sum2;
            }
        }

        __syncthreads();

        // Stage 2: finish norm_in -> store x_in0_out (BF16), and immediately reduce
        // Layer-0 norm_attn (sum, sum2) from the BF16-rounded x_in0 values into sLN1.
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const float mean1 = (sLN0[r * 4 + 0] + sLN0[r * 4 + 2]) * (1.0f / 128.0f);
            const float var1 =
                fmaxf((sLN0[r * 4 + 1] + sLN0[r * 4 + 3]) * (1.0f / 128.0f) - mean1 * mean1, 0.0f);
            const float rstd1 = rsqrtf(var1 + kEmbedLnEps);
            if constexpr (kSaveStats) {
                if (valid && half_n == 0 && q_id == 0) {
                    if (norm_in_mean != nullptr) {
                        norm_in_mean[gr] = mean1;
                    }
                    if (norm_in_rstd != nullptr) {
                        norm_in_rstd[gr] = rstd1;
                    }
                }
            }

            std::uint32_t in0_u32[8];
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 g1 = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_in_w + c))
                );
                const float2 b1 = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_in_b + c))
                );
                const float y0 = (acc[ni][sub * 2 + 0] - mean1) * rstd1 * g1.x + b1.x;
                const float y1 = (acc[ni][sub * 2 + 1] - mean1) * rstd1 * g1.y + b1.y;
                const __nv_bfloat162 ybf = __floats2bfloat162_rn(y0, y1);
                std::memcpy(&in0_u32[ni], &ybf, sizeof(ybf));
                const float2 yf = __bfloat1622float2(ybf);
                acc[ni][sub * 2 + 0] = yf.x;
                acc[ni][sub * 2 + 1] = yf.y;
                sum += yf.x + yf.y;
                sum2 += yf.x * yf.x + yf.y * yf.y;
            }
            const uint4 st0 = embed_transpose_4x4_u32(
                make_uint4(in0_u32[0], in0_u32[1], in0_u32[2], in0_u32[3]),
                q_id
            );
            const uint4 st1 = embed_transpose_4x4_u32(
                make_uint4(in0_u32[4], in0_u32[5], in0_u32[6], in0_u32[7]),
                q_id
            );
            if (valid && x_in0_out != nullptr) {
                const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                *reinterpret_cast<uint4*>(x_in0_out + row_off + q_id * 8) = st0;
                *reinterpret_cast<uint4*>(x_in0_out + row_off + 32 + q_id * 8) = st1;
            }
            sum += __shfl_xor_sync(kEmbedFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kEmbedFullMask, sum2, 1);
            sum += __shfl_xor_sync(kEmbedFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kEmbedFullMask, sum2, 2);
            if (q_id == 0) {
                sLN1[r * 4 + half_n * 2 + 0] = sum;
                sLN1[r * 4 + half_n * 2 + 1] = sum2;
            }
        }

        __syncthreads();

        // Stage 3: finish Layer-0 norm_attn -> emit FP8 E4M3 or BF16.
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const float mean2 = (sLN1[r * 4 + 0] + sLN1[r * 4 + 2]) * (1.0f / 128.0f);
            const float var2 =
                fmaxf((sLN1[r * 4 + 1] + sLN1[r * 4 + 3]) * (1.0f / 128.0f) - mean2 * mean2, 0.0f);
            const float rstd2 = rsqrtf(var2 + kEmbedLnEps);
            if constexpr (kSaveStats) {
                if (valid && half_n == 0 && q_id == 0) {
                    if (ln_attn_mean != nullptr) {
                        ln_attn_mean[gr] = mean2;
                    }
                    if (ln_attn_rstd != nullptr) {
                        ln_attn_rstd[gr] = rstd2;
                    }
                }
            }
            if constexpr (kEmitFp8) {
                std::uint16_t fp8_p[8];
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int c = warp_n + ni * 8 + g_col;
                    const float2 g2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_attn_w + c))
                    );
                    const float2 b2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_attn_b + c))
                    );
                    const float y0 = (acc[ni][sub * 2 + 0] - mean2) * rstd2 * g2.x + b2.x;
                    const float y1 = (acc[ni][sub * 2 + 1] - mean2) * rstd2 * g2.y + b2.y;
                    if (valid) {
                        local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
                    }
                    fp8_p[ni] = embed_f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s);
                }
                const uint4 out_v = embed_pack_64b_row_quad(fp8_p, q_id);
                if (valid) {
                    auto* dst = static_cast<std::uint8_t*>(ln_attn_out);
                    *reinterpret_cast<uint4*>(
                        dst + static_cast<std::size_t>(gr) * 128U + warp_n + q_id * 16
                    ) = out_v;
                }
            } else {
                std::uint32_t out_u32[8];
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int c = warp_n + ni * 8 + g_col;
                    const float2 g2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_attn_w + c))
                    );
                    const float2 b2 = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(norm_attn_b + c))
                    );
                    const float y0 = (acc[ni][sub * 2 + 0] - mean2) * rstd2 * g2.x + b2.x;
                    const float y1 = (acc[ni][sub * 2 + 1] - mean2) * rstd2 * g2.y + b2.y;
                    const __nv_bfloat162 ybf = __floats2bfloat162_rn(y0, y1);
                    std::memcpy(&out_u32[ni], &ybf, sizeof(ybf));
                }
                const uint4 st0 = embed_transpose_4x4_u32(
                    make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]),
                    q_id
                );
                const uint4 st1 = embed_transpose_4x4_u32(
                    make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]),
                    q_id
                );
                if (valid) {
                    auto* dst = static_cast<__nv_bfloat16*>(ln_attn_out);
                    const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                    *reinterpret_cast<uint4*>(dst + row_off + q_id * 8) = st0;
                    *reinterpret_cast<uint4*>(dst + row_off + 32 + q_id * 8) = st1;
                }
            }
        }
        stage ^= 1;
    }

    if constexpr (kEmitFp8) {
        if (d_amax_cur != nullptr) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(kEmbedFullMask, local_max, off));
            }
            __syncthreads();
            if (lane == 0) {
                sLN0[warp] = local_max;
            }
            __syncthreads();
            if (tid == 0) {
                float cm = sLN0[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    cm = fmaxf(cm, sLN0[w]);
                }
                if (isfinite(cm)) {
                    const std::uint32_t u = __float_as_uint(cm);
                    if (u > *d_amax_cur) {
                        atomicMax(d_amax_cur, u);
                    }
                }
            }
        }
    }
}

void ensure_embed_ln_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (detail::stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        detail::set_smem_carveout_100(
            reinterpret_cast<const void*>(embed_ln_bf16_kernel<true, true>)
        );
        detail::set_smem_carveout_100(
            reinterpret_cast<const void*>(embed_ln_bf16_kernel<true, false>)
        );
        detail::set_smem_carveout_100(
            reinterpret_cast<const void*>(embed_ln_bf16_kernel<false, true>)
        );
        detail::set_smem_carveout_100(
            reinterpret_cast<const void*>(embed_ln_bf16_kernel<false, false>)
        );
    });
}

}  // namespace

void prepare_embed_ln_kernels() noexcept {
    (void)detail::query_sm_count();
    ensure_embed_ln_carveout(nullptr);
}

void launch_embed_ln_bf16_to_fp8_e4m3(
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* features_w,
    const __nv_bfloat16* features_b,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_w,
    const __nv_bfloat16* norm_in_b,
    const __nv_bfloat16* norm_attn_w,
    const __nv_bfloat16* norm_attn_b,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean,
    float* norm_in_rstd,
    std::uint8_t* ln_attn_fp8_out,
    float* ln_attn_mean,
    float* ln_attn_rstd,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    ensure_embed_ln_carveout(stream);
    const int m_tiles = (rows + 63) / 64;
    const int max_ctas = detail::query_sm_count() * 2;
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    const bool save_stats = (x_pre_out != nullptr) || (norm_in_mean != nullptr) ||
        (norm_in_rstd != nullptr) || (ln_attn_mean != nullptr) || (ln_attn_rstd != nullptr);
    if (save_stats) {
        embed_ln_bf16_kernel<true, true><<<grid, 256U, 0U, stream>>>(
            tokens_bf16,
            features_w,
            features_b,
            role_table,
            norm_in_w,
            norm_in_b,
            norm_attn_w,
            norm_attn_b,
            x_pre_out,
            x_in0_out,
            norm_in_mean,
            norm_in_rstd,
            ln_attn_fp8_out,
            ln_attn_mean,
            ln_attn_rstd,
            d_inv_scale,
            d_amax_cur,
            rows
        );
    } else {
        embed_ln_bf16_kernel<true, false><<<grid, 256U, 0U, stream>>>(
            tokens_bf16,
            features_w,
            features_b,
            role_table,
            norm_in_w,
            norm_in_b,
            norm_attn_w,
            norm_attn_b,
            nullptr,
            x_in0_out,
            nullptr,
            nullptr,
            ln_attn_fp8_out,
            nullptr,
            nullptr,
            d_inv_scale,
            d_amax_cur,
            rows
        );
    }
}

void launch_embed_ln_bf16(
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* features_w,
    const __nv_bfloat16* features_b,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_w,
    const __nv_bfloat16* norm_in_b,
    const __nv_bfloat16* norm_attn_w,
    const __nv_bfloat16* norm_attn_b,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean,
    float* norm_in_rstd,
    __nv_bfloat16* ln_attn_bf16_out,
    float* ln_attn_mean,
    float* ln_attn_rstd,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    ensure_embed_ln_carveout(stream);
    const int m_tiles = (rows + 63) / 64;
    const int max_ctas = detail::query_sm_count() * 2;
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    const bool save_stats = (x_pre_out != nullptr) || (norm_in_mean != nullptr) ||
        (norm_in_rstd != nullptr) || (ln_attn_mean != nullptr) || (ln_attn_rstd != nullptr);
    if (save_stats) {
        embed_ln_bf16_kernel<false, true><<<grid, 256U, 0U, stream>>>(
            tokens_bf16,
            features_w,
            features_b,
            role_table,
            norm_in_w,
            norm_in_b,
            norm_attn_w,
            norm_attn_b,
            x_pre_out,
            x_in0_out,
            norm_in_mean,
            norm_in_rstd,
            ln_attn_bf16_out,
            ln_attn_mean,
            ln_attn_rstd,
            nullptr,
            nullptr,
            rows
        );
    } else {
        embed_ln_bf16_kernel<false, false><<<grid, 256U, 0U, stream>>>(
            tokens_bf16,
            features_w,
            features_b,
            role_table,
            norm_in_w,
            norm_in_b,
            norm_attn_w,
            norm_attn_b,
            nullptr,
            x_in0_out,
            nullptr,
            nullptr,
            ln_attn_bf16_out,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            rows
        );
    }
}

}  // namespace hydra3::kernels
