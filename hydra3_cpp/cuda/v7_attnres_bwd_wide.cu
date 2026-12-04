#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

template <bool kOverwrite>
__device__ __forceinline__ void bwd_chunk(
    const detail::Bf16x8& dyv,
    const detail::Bf16x8& qv,
    const detail::Bf16x8& vk,
    float ak,
    float rk,
    float sk,
    float dsk,
    float inv_w,
    __nv_bfloat16* dst,
    float& dq0,
    float& dq1,
    float& dq2,
    float& dq3,
    float& dq4,
    float& dq5,
    float& dq6,
    float& dq7
) {
    const float2 d0 = __bfloat1622float2(dyv.v0), q0 = __bfloat1622float2(qv.v0);
    const float2 d1 = __bfloat1622float2(dyv.v1), q1 = __bfloat1622float2(qv.v1);
    const float2 d2 = __bfloat1622float2(dyv.v2), q2 = __bfloat1622float2(qv.v2);
    const float2 d3 = __bfloat1622float2(dyv.v3), q3 = __bfloat1622float2(qv.v3);
    const float2 v0 = __bfloat1622float2(vk.v0);
    const float2 v1 = __bfloat1622float2(vk.v1);
    const float2 v2 = __bfloat1622float2(vk.v2);
    const float2 v3 = __bfloat1622float2(vk.v3);

    const float dr = dsk * rk;
    const float srw = sk * rk * inv_w;
    dq0 = fmaf(dr, v0.x, dq0);
    dq1 = fmaf(dr, v0.y, dq1);
    dq2 = fmaf(dr, v1.x, dq2);
    dq3 = fmaf(dr, v1.y, dq3);
    dq4 = fmaf(dr, v2.x, dq4);
    dq5 = fmaf(dr, v2.y, dq5);
    dq6 = fmaf(dr, v3.x, dq6);
    dq7 = fmaf(dr, v3.y, dq7);

    if (dst != nullptr) {
        float g0 = ak * d0.x + dr * (q0.x - srw * v0.x);
        float g1 = ak * d0.y + dr * (q0.y - srw * v0.y);
        float g2 = ak * d1.x + dr * (q1.x - srw * v1.x);
        float g3 = ak * d1.y + dr * (q1.y - srw * v1.y);
        float g4 = ak * d2.x + dr * (q2.x - srw * v2.x);
        float g5 = ak * d2.y + dr * (q2.y - srw * v2.y);
        float g6 = ak * d3.x + dr * (q3.x - srw * v3.x);
        float g7 = ak * d3.y + dr * (q3.y - srw * v3.y);
        if constexpr (!kOverwrite) {
            const detail::Bf16x8 pv = detail::load_bf16x8(dst);
            const float2 p0 = __bfloat1622float2(pv.v0);
            const float2 p1 = __bfloat1622float2(pv.v1);
            const float2 p2 = __bfloat1622float2(pv.v2);
            const float2 p3 = __bfloat1622float2(pv.v3);
            g0 += p0.x;
            g1 += p0.y;
            g2 += p1.x;
            g3 += p1.y;
            g4 += p2.x;
            g5 += p2.y;
            g6 += p3.x;
            g7 += p3.y;
        }
        detail::store_bf16x8(dst, g0, g1, g2, g3, g4, g5, g6, g7);
    }
}

template <int kWidth, int kN, bool kOverwrite>
__global__ __launch_bounds__(128) void block_attnres_bwd_bf16_w_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    const __nv_bfloat16* __restrict__ s4,
    const __nv_bfloat16* __restrict__ query,
    const float* __restrict__ alpha,
    const float* __restrict__ rms_inv,
    __nv_bfloat16* __restrict__ ds0,
    __nv_bfloat16* __restrict__ ds1,
    __nv_bfloat16* __restrict__ ds2,
    __nv_bfloat16* __restrict__ ds3,
    __nv_bfloat16* __restrict__ ds4,
    float* __restrict__ d_query_f32,
    int rows
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kRowsPerWarp = 4;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kWidth / 32);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col0 = lane * 8;
    const int col1 = 256 + lane * 8;

    alignas(16) __shared__ __nv_bfloat16 s_q[static_cast<std::size_t>(kWidth)];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_dq[4U][kSmemRows][32U];

    if (tid * 8 < kWidth) {
        *reinterpret_cast<uint4*>(s_q + tid * 8) = *reinterpret_cast<const uint4*>(query + tid * 8);
    }
    __syncthreads();

    const detail::Bf16x8 q0 = detail::load_bf16x8(s_q + col0);
    detail::Bf16x8 q1{};
    if constexpr (kHasCh1) {
        q1 = detail::load_bf16x8(s_q + col1);
    }

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    float dq4 = 0.0f, dq5 = 0.0f, dq6 = 0.0f, dq7 = 0.0f;
    float dq8 = 0.0f, dq9 = 0.0f, dq10 = 0.0f, dq11 = 0.0f;
    float dq12 = 0.0f, dq13 = 0.0f, dq14 = 0.0f, dq15 = 0.0f;

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t row_off =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);
        if (lane < kN) {
            const std::size_t st_idx =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = alpha[st_idx];
            s_r[warp][lane] = rms_inv[st_idx];
        }
        __syncwarp();

        const detail::Bf16x8 dy0 =
            detail::load_bf16x8(d_out + row_off + static_cast<std::size_t>(col0));
        detail::Bf16x8 dy1{};
        if constexpr (kHasCh1) {
            dy1 = detail::load_bf16x8(d_out + row_off + static_cast<std::size_t>(col1));
        }

        detail::unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            const detail::Bf16x8 v0 = detail::load_bf16x8(src + static_cast<std::size_t>(col0));
            float da = detail::dot8(dy0, v0);
            float qdot = detail::dot8(q0, v0);
            if constexpr (kHasCh1) {
                const detail::Bf16x8 v1 = detail::load_bf16x8(src + static_cast<std::size_t>(col1));
                da += detail::dot8(dy1, v1);
                qdot += detail::dot8(q1, v1);
            }
            da = detail::warp_sum(da);
            qdot = detail::warp_sum(qdot);
            if (lane == 0) {
                s_ds[warp][k] = da;
                s_s[warp][k] = qdot * s_r[warp][k];
            }
        });
        __syncwarp();

        if (lane == 0) {
            float dot_a = 0.0f;
            for (int k = 0; k < kN; ++k) {
                dot_a += s_a[warp][k] * s_ds[warp][k];
            }
            for (int k = 0; k < kN; ++k) {
                s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
            }
        }
        __syncwarp();

        detail::unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            __nv_bfloat16* dst = detail::pick_ptr<k>(ds0, ds1, ds2, ds3, ds4);
            __nv_bfloat16* dst_row = (dst != nullptr) ? (dst + row_off) : nullptr;
            const float ak = s_a[warp][k];
            const float rk = s_r[warp][k];
            const float sk = s_s[warp][k];
            const float dsk = s_ds[warp][k];

            const detail::Bf16x8 v0 = detail::load_bf16x8(src + static_cast<std::size_t>(col0));
            bwd_chunk<kOverwrite>(
                dy0,
                q0,
                v0,
                ak,
                rk,
                sk,
                dsk,
                kInvW,
                (dst_row != nullptr) ? (dst_row + static_cast<std::size_t>(col0)) : nullptr,
                dq0,
                dq1,
                dq2,
                dq3,
                dq4,
                dq5,
                dq6,
                dq7
            );
            if constexpr (kHasCh1) {
                const detail::Bf16x8 v1 = detail::load_bf16x8(src + static_cast<std::size_t>(col1));
                bwd_chunk<kOverwrite>(
                    dy1,
                    q1,
                    v1,
                    ak,
                    rk,
                    sk,
                    dsk,
                    kInvW,
                    (dst_row != nullptr) ? (dst_row + static_cast<std::size_t>(col1)) : nullptr,
                    dq8,
                    dq9,
                    dq10,
                    dq11,
                    dq12,
                    dq13,
                    dq14,
                    dq15
                );
            }
        });
    }

    if (d_query_f32 != nullptr) {
        s_dq[warp][0][lane] = dq0;
        s_dq[warp][1][lane] = dq1;
        s_dq[warp][2][lane] = dq2;
        s_dq[warp][3][lane] = dq3;
        s_dq[warp][4][lane] = dq4;
        s_dq[warp][5][lane] = dq5;
        s_dq[warp][6][lane] = dq6;
        s_dq[warp][7][lane] = dq7;
        if constexpr (kHasCh1) {
            s_dq[warp][8][lane] = dq8;
            s_dq[warp][9][lane] = dq9;
            s_dq[warp][10][lane] = dq10;
            s_dq[warp][11][lane] = dq11;
            s_dq[warp][12][lane] = dq12;
            s_dq[warp][13][lane] = dq13;
            s_dq[warp][14][lane] = dq14;
            s_dq[warp][15][lane] = dq15;
        }
        __syncthreads();
        for (int i = tid; i < kWidth; i += 128) {
            const int k = i >> 5;
            const int cl = i & 31;
            const int col = (k >> 3) * 256 + cl * 8 + (k & 7);
            const float sum = s_dq[0][k][cl] + s_dq[1][k][cl] + s_dq[2][k][cl] + s_dq[3][k][cl];
            if (sum != 0.0f) {
                atomicAdd(&d_query_f32[col], sum);
            }
        }
    }
}

template <int kN>
__global__ __launch_bounds__(128) void block_attnres_bwd_bf16_generic_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    const __nv_bfloat16* __restrict__ s4,
    const __nv_bfloat16* __restrict__ query,
    const float* __restrict__ alpha,
    const float* __restrict__ rms_inv,
    __nv_bfloat16* __restrict__ ds0,
    __nv_bfloat16* __restrict__ ds1,
    __nv_bfloat16* __restrict__ ds2,
    __nv_bfloat16* __restrict__ ds3,
    __nv_bfloat16* __restrict__ ds4,
    float* __restrict__ d_query_f32,
    int rows,
    int width,
    bool overwrite
) {
    constexpr int kMaxSmemCols = 1024;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const float inv_w = 1.0f / static_cast<float>(width);
    const int smem_cols = (width < kMaxSmemCols) ? width : kMaxSmemCols;

    __shared__ float s_a[4][5];
    __shared__ float s_r[4][5];
    __shared__ float s_s[4][5];
    __shared__ float s_ds[4][5];
    __shared__ float s_dq[kMaxSmemCols];

    for (int i = tid; i < smem_cols; i += static_cast<int>(blockDim.x)) {
        s_dq[i] = 0.0f;
    }
    __syncthreads();

    if (row < rows) {
        const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        if (lane < kN) {
            const std::size_t st_idx =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = alpha[st_idx];
            s_r[warp][lane] = rms_inv[st_idx];
        }
        __syncwarp();

        detail::unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            float da = 0.0f;
            float qdot = 0.0f;
            const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            const __nv_bfloat16* dy_ptr = d_out + row_off;
            for (int col = lane; col < width; col += 32) {
                const float vk = __bfloat162float(src[col]);
                da += __bfloat162float(dy_ptr[col]) * vk;
                qdot += __bfloat162float(query[col]) * vk;
            }
            da = detail::warp_sum(da);
            qdot = detail::warp_sum(qdot);
            if (lane == 0) {
                s_ds[warp][k] = da;
                s_s[warp][k] = qdot * s_r[warp][k];
            }
        });
        __syncwarp();
        if (lane == 0) {
            float dot_a = 0.0f;
            for (int k = 0; k < kN; ++k) {
                dot_a += s_a[warp][k] * s_ds[warp][k];
            }
            for (int k = 0; k < kN; ++k) {
                s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
            }
        }
        __syncwarp();

        const __nv_bfloat16* dy_ptr = d_out + row_off;
        for (int col = lane; col < width; col += 32) {
            const float dy_v = __bfloat162float(dy_ptr[col]);
            const float q_v = __bfloat162float(query[col]);
            float dq_row = 0.0f;
            detail::unroll_k<0, kN>([&](auto k_tag) {
                constexpr int k = decltype(k_tag)::value;
                const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4);
                __nv_bfloat16* dst = detail::pick_ptr<k>(ds0, ds1, ds2, ds3, ds4);
                const float vk = __bfloat162float(src[row_off + static_cast<std::size_t>(col)]);
                const float ak = s_a[warp][k];
                const float rk = s_r[warp][k];
                const float sk = s_s[warp][k];
                const float dsk = s_ds[warp][k];
                dq_row += dsk * rk * vk;
                if (dst != nullptr) {
                    const std::size_t idx = row_off + static_cast<std::size_t>(col);
                    const float delta = ak * dy_v + dsk * rk * (q_v - (sk * rk * inv_w) * vk);
                    const float prev = overwrite ? 0.0f : __bfloat162float(dst[idx]);
                    dst[idx] = __float2bfloat16(prev + delta);
                }
            });
            if (d_query_f32 != nullptr && dq_row != 0.0f) {
                if (col < kMaxSmemCols) {
                    atomicAdd(&s_dq[col], dq_row);
                } else {
                    atomicAdd(&d_query_f32[col], dq_row);
                }
            }
        }
    }
    __syncthreads();
    if (d_query_f32 != nullptr) {
        for (int i = tid; i < smem_cols; i += static_cast<int>(blockDim.x)) {
            const float v = s_dq[i];
            if (v != 0.0f) {
                atomicAdd(&d_query_f32[i], v);
            }
        }
    }
}

template <bool kHasBgrad, std::size_t kRows>
struct Bf16E5m2BgradSmem {
    float buf[2U][kRows][32U];
};

template <std::size_t kRows>
struct Bf16E5m2BgradSmem<false, kRows> {
    float buf[1U][1U][1U];
};

template <bool kHasFp8, bool kHasBgrad, std::size_t kSmemRows>
__device__ __forceinline__ void quant_bgrad_chunk(
    const detail::Bf16x8& xv,
    std::uint8_t* dst_fp8,
    float inv_scale,
    float& local_max,
    Bf16E5m2BgradSmem<kHasBgrad, kSmemRows>& sb,
    int warp,
    int lane,
    int smem_base
) {
    const float2 x0 = __bfloat1622float2(xv.v0);
    const float2 x1 = __bfloat1622float2(xv.v1);
    const float2 x2 = __bfloat1622float2(xv.v2);
    const float2 x3 = __bfloat1622float2(xv.v3);
    if constexpr (kHasBgrad) {
        sb.buf[warp][smem_base + 0][lane] += x0.x;
        sb.buf[warp][smem_base + 1][lane] += x0.y;
        sb.buf[warp][smem_base + 2][lane] += x1.x;
        sb.buf[warp][smem_base + 3][lane] += x1.y;
        sb.buf[warp][smem_base + 4][lane] += x2.x;
        sb.buf[warp][smem_base + 5][lane] += x2.y;
        sb.buf[warp][smem_base + 6][lane] += x3.x;
        sb.buf[warp][smem_base + 7][lane] += x3.y;
    }
    if constexpr (kHasFp8) {
        detail::store_fp8x8_e5m2(
            dst_fp8,
            inv_scale,
            x0.x,
            x0.y,
            x1.x,
            x1.y,
            x2.x,
            x2.y,
            x3.x,
            x3.y
        );
        const float m0 = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x1.x), fabsf(x1.y)));
        const float m1 = fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x3.x), fabsf(x3.y)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
}

template <int kWidth, bool kHasFp8, bool kHasBgrad>
__global__ __launch_bounds__(64) void bf16_to_fp8_e5m2_bgrad_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    std::uint8_t* __restrict__ dst_fp8_e5m2,
    float* __restrict__ db_f32,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kRowsPerWarp = 16;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kWidth / 32);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (2 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col0 = lane * 8;

    __shared__ Bf16E5m2BgradSmem<kHasBgrad, kSmemRows> sb;
    if constexpr (kHasBgrad) {
        for (std::size_t k = 0U; k < kSmemRows; ++k) {
            sb.buf[warp][k][lane] = 0.0f;
        }
    }

    const float inv_scale = kHasFp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t off0 = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col0);
        const detail::Bf16x8 x0 = detail::load_bf16x8(src_bf16 + off0);
        quant_bgrad_chunk<kHasFp8, kHasBgrad, kSmemRows>(
            x0,
            kHasFp8 ? (dst_fp8_e5m2 + off0) : nullptr,
            inv_scale,
            local_max,
            sb,
            warp,
            lane,
            0
        );
        if constexpr (kHasCh1) {
            const std::size_t off1 = off0 + 256U;
            const detail::Bf16x8 x1 = detail::load_bf16x8(src_bf16 + off1);
            quant_bgrad_chunk<kHasFp8, kHasBgrad, kSmemRows>(
                x1,
                kHasFp8 ? (dst_fp8_e5m2 + off1) : nullptr,
                inv_scale,
                local_max,
                sb,
                warp,
                lane,
                8
            );
        }
    }

    if constexpr (kHasFp8) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0 && isfinite(local_max)) {
            const std::uint32_t u = __float_as_uint(local_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
    if constexpr (kHasBgrad) {
        __syncthreads();
        for (int i = tid; i < kWidth; i += 64) {
            const int k = i >> 5;
            const int cl = i & 31;
            const int col = (k >> 3) * 256 + cl * 8 + (k & 7);
            atomicAdd(&db_f32[col], sb.buf[0][k][cl] + sb.buf[1][k][cl]);
        }
    }
}

}  // namespace

void launch_block_attnres_bwd_bf16(
    const __nv_bfloat16* d_out,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    bool overwrite,
    cudaStream_t stream
) {
    detail::validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    bool aligned = detail::ptr_aligned16(d_out) && detail::ptr_aligned16(query);
    for (int i = 0; i < num_sources; ++i) {
        aligned = aligned && detail::ptr_aligned16(sources.ptr[i]) &&
            detail::ptr_aligned16(d_sources_bf16.ptr[i]);
    }
    if ((width == 256 || width == 512) && aligned) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 15U) / 16U;
        auto run = [&](auto w_tag, auto n_tag, auto ow_tag) {
            block_attnres_bwd_bf16_w_kernel<w_tag.value, n_tag.value, ow_tag.value>
                <<<blocks, 128U, 0U, stream>>>(
                    d_out,
                    sources.ptr[0],
                    sources.ptr[1],
                    sources.ptr[2],
                    sources.ptr[3],
                    sources.ptr[4],
                    query,
                    alpha,
                    rms_inv,
                    d_sources_bf16.ptr[0],
                    d_sources_bf16.ptr[1],
                    d_sources_bf16.ptr[2],
                    d_sources_bf16.ptr[3],
                    d_sources_bf16.ptr[4],
                    d_query_f32,
                    rows
                );
        };
        auto dispatch_n = [&](auto w_tag, auto ow_tag) {
            switch (num_sources) {
                case 1:
                    run(w_tag, std::integral_constant<int, 1>{}, ow_tag);
                    break;
                case 2:
                    run(w_tag, std::integral_constant<int, 2>{}, ow_tag);
                    break;
                case 3:
                    run(w_tag, std::integral_constant<int, 3>{}, ow_tag);
                    break;
                case 4:
                    run(w_tag, std::integral_constant<int, 4>{}, ow_tag);
                    break;
                default:
                    run(w_tag, std::integral_constant<int, 5>{}, ow_tag);
                    break;
            }
        };
        if (width == 512) {
            if (overwrite) {
                dispatch_n(std::integral_constant<int, 512>{}, std::true_type{});
            } else {
                dispatch_n(std::integral_constant<int, 512>{}, std::false_type{});
            }
        } else {
            if (overwrite) {
                dispatch_n(std::integral_constant<int, 256>{}, std::true_type{});
            } else {
                dispatch_n(std::integral_constant<int, 256>{}, std::false_type{});
            }
        }
        return;
    }

    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    auto run_gen = [&](auto n_tag) {
        block_attnres_bwd_bf16_generic_kernel<n_tag.value><<<blocks, 128U, 0U, stream>>>(
            d_out,
            sources.ptr[0],
            sources.ptr[1],
            sources.ptr[2],
            sources.ptr[3],
            sources.ptr[4],
            query,
            alpha,
            rms_inv,
            d_sources_bf16.ptr[0],
            d_sources_bf16.ptr[1],
            d_sources_bf16.ptr[2],
            d_sources_bf16.ptr[3],
            d_sources_bf16.ptr[4],
            d_query_f32,
            rows,
            width,
            overwrite
        );
    };
    switch (num_sources) {
        case 1:
            run_gen(std::integral_constant<int, 1>{});
            break;
        case 2:
            run_gen(std::integral_constant<int, 2>{});
            break;
        case 3:
            run_gen(std::integral_constant<int, 3>{});
            break;
        case 4:
            run_gen(std::integral_constant<int, 4>{});
            break;
        default:
            run_gen(std::integral_constant<int, 5>{});
            break;
    }
}

void launch_bf16_to_fp8_e5m2_bgrad(
    const __nv_bfloat16* src_bf16,
    std::uint8_t* dst_fp8_e5m2,
    float* db_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
) {
    const bool has_fp8 = (dst_fp8_e5m2 != nullptr);
    const bool has_bgrad = (db_f32 != nullptr);
    if (rows <= 0 || width <= 0 || (!has_fp8 && !has_bgrad)) {
        return;
    }
    if ((width == 256 || width == 512) && detail::ptr_aligned16(src_bf16) &&
        detail::ptr_aligned8(dst_fp8_e5m2)) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
        auto run = [&](auto w_tag, auto fp8_tag, auto bg_tag) {
            bf16_to_fp8_e5m2_bgrad_kernel<w_tag.value, fp8_tag.value, bg_tag.value>
                <<<blocks, 64U, 0U, stream>>>(
                    src_bf16,
                    dst_fp8_e5m2,
                    db_f32,
                    d_inv_scale,
                    d_amax_cur,
                    rows
                );
        };
        auto dispatch_flags = [&](auto w_tag) {
            if (has_fp8 && has_bgrad) {
                run(w_tag, std::true_type{}, std::true_type{});
            } else if (has_fp8) {
                run(w_tag, std::true_type{}, std::false_type{});
            } else {
                run(w_tag, std::false_type{}, std::true_type{});
            }
        };
        if (width == 512) {
            dispatch_flags(std::integral_constant<int, 512>{});
        } else {
            dispatch_flags(std::integral_constant<int, 256>{});
        }
        return;
    }
    if (has_fp8) {
        const std::size_t numel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
        launch_quantize_bf16_to_fp8_e5m2_delayed(
            src_bf16,
            dst_fp8_e5m2,
            d_inv_scale,
            d_amax_cur,
            numel,
            stream
        );
    }
    if (has_bgrad) {
        launch_bias_grad_bf16(src_bf16, db_f32, rows, width, stream);
    }
}

}  // namespace hydra3::kernels
