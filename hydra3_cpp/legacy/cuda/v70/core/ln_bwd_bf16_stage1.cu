#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Four warps handle 16 rows each (32 threads/row with uint2 loads/stores, 48 regs,
// high wave occupancy), so one CTA covers 64 rows and emits one atomic add per
// column. When enabled, it also accumulates the column sums of dx_final into
// dx_bias_grad_f32 without reading DRAM again.
// Persistent atomic-free two-stage LayerNorm backward for D = 128 (32 threads/row).
// Keeps REG <= 48 (10+ CTAs/SM) for the FP8-output variants where 16t/row crosses
// the 64-register occupancy cliff.
template <bool kAddDx, bool kAccDxBias, bool kFp8Out = false>
__global__ __launch_bounds__(128) void ln_bwd_bf16_d128_stage1_t32_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ partial_buf,
    std::uint8_t* __restrict__ dx_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane * 4;
    const int grid_s1 = static_cast<int>(gridDim.x);

    const Bf16x4 gv = load_bf16x4(gamma + col);
    const float2 g01 = __bfloat1622float2(gv.lo);
    const float2 g23 = __bfloat1622float2(gv.hi);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float adx0 = 0.0f, adx1 = 0.0f, adx2 = 0.0f, adx3 = 0.0f;
    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    const int stride_rows = grid_s1 * 4;
#pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < rows; row += stride_rows) {
        const std::size_t off =
            static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);
        const Bf16x4 xv = load_bf16x4(x + off);
        const Bf16x4 dyv = load_bf16x4(dy + off);
        const float m = __ldg(mean + row);
        const float rs = __ldg(rstd + row);

        const float2 x01 = __bfloat1622float2(xv.lo);
        const float2 x23 = __bfloat1622float2(xv.hi);
        const float2 y01 = __bfloat1622float2(dyv.lo);
        const float2 y23 = __bfloat1622float2(dyv.hi);

        const float xh0 = (x01.x - m) * rs;
        const float xh1 = (x01.y - m) * rs;
        const float xh2 = (x23.x - m) * rs;
        const float xh3 = (x23.y - m) * rs;

        ag0 += y01.x * xh0;
        ag1 += y01.y * xh1;
        ag2 += y23.x * xh2;
        ag3 += y23.y * xh3;
        ab0 += y01.x;
        ab1 += y01.y;
        ab2 += y23.x;
        ab3 += y23.y;

        const float dg0 = y01.x * g01.x;
        const float dg1 = y01.y * g01.y;
        const float dg2 = y23.x * g23.x;
        const float dg3 = y23.y * g23.y;
        const float s1 = warp_sum(dg0 + dg1 + dg2 + dg3) * (1.0f / 128.0f);
        const float s2 = warp_sum(dg0 * xh0 + dg1 * xh1 + dg2 * xh2 + dg3 * xh3) * (1.0f / 128.0f);

        float dx0 = rs * (dg0 - s1 - xh0 * s2);
        float dx1 = rs * (dg1 - s1 - xh1 * s2);
        float dx2 = rs * (dg2 - s1 - xh2 * s2);
        float dx3 = rs * (dg3 - s1 - xh3 * s2);
        if constexpr (kAddDx) {
            const Bf16x4 prev = load_bf16x4(dx + off);
            const float2 p01 = __bfloat1622float2(prev.lo);
            const float2 p23 = __bfloat1622float2(prev.hi);
            dx0 += p01.x;
            dx1 += p01.y;
            dx2 += p23.x;
            dx3 += p23.y;
        }
        store_bf16x4(dx + off, dx0, dx1, dx2, dx3);
        if constexpr (kFp8Out) {
            local_max = fmaxf(
                local_max,
                fmaxf(fmaxf(fabsf(dx0), fabsf(dx1)), fmaxf(fabsf(dx2), fabsf(dx3)))
            );
            store_fp8x4_e5m2(dx_fp8 + off, inv_scale, dx0, dx1, dx2, dx3);
        }
        if constexpr (kAccDxBias) {
            adx0 += dx0;
            adx1 += dx1;
            adx2 += dx2;
            adx3 += dx3;
        }
    }

    __shared__ float s_red[4][128];
    const std::size_t cta_row_off =
        static_cast<std::size_t>(blockIdx.x) * 128U + static_cast<std::size_t>(tid);
    const std::size_t vec_stride = static_cast<std::size_t>(grid_s1) * 128U;

    auto reduce_store = [&](std::size_t vec_idx, float v0, float v1, float v2, float v3) {
        s_red[warp][col + 0] = v0;
        s_red[warp][col + 1] = v1;
        s_red[warp][col + 2] = v2;
        s_red[warp][col + 3] = v3;
        __syncthreads();
        partial_buf[vec_idx * vec_stride + cta_row_off] =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    };

    reduce_store(0U, ag0, ag1, ag2, ag3);
    __syncthreads();
    reduce_store(1U, ab0, ab1, ab2, ab3);
    if constexpr (kAccDxBias) {
        __syncthreads();
        reduce_store(2U, adx0, adx1, adx2, adx3);
    }
    if constexpr (kFp8Out) {
        local_max = warp_max_ln(local_max);
        __syncthreads();
        if (lane == 0) {
            s_red[0][warp] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            const float cmax =
                fmaxf(fmaxf(s_red[0][0], s_red[0][1]), fmaxf(s_red[0][2], s_red[0][3]));
            if (isfinite(cmax)) {
                const std::uint32_t u = __float_as_uint(cmax);
                if (u > *d_amax_cur) {
                    atomicMax(d_amax_cur, u);
                }
            }
        }
    }
}

// Persistent atomic-free two-stage LayerNorm backward for D = 128.
// Uses 16 threads per row (8 BF16s per lane via 128-bit uint4 loads/stores,
// 8 rows/CTA/step, 4 shuffles instead of 5) with a 4 KiB SMEM staging tile.
template <bool kAddDx, bool kAccDxBias, bool kFp8Out = false>
__global__ __launch_bounds__(128) void ln_bwd_bf16_d128_stage1_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ partial_buf,
    std::uint8_t* __restrict__ dx_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7 half-warps per CTA
    const int hlane = tid & 15;  // 0..15 -> 8 cols per thread
    const unsigned int hmask = ((tid & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const int grid_s1 = static_cast<int>(gridDim.x);

    const Bf16x8 gv = load_bf16x8(gamma + col);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float ab4 = 0.0f, ab5 = 0.0f, ab6 = 0.0f, ab7 = 0.0f;
    float adx0 = 0.0f, adx1 = 0.0f, adx2 = 0.0f, adx3 = 0.0f;
    float adx4 = 0.0f, adx5 = 0.0f, adx6 = 0.0f, adx7 = 0.0f;
    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    const int stride_rows = grid_s1 * 8;
#pragma unroll 1
    for (int row = static_cast<int>(blockIdx.x) * 8 + hw; row < rows; row += stride_rows) {
        const std::size_t off =
            static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);
        const Bf16x8 xv = load_bf16x8(x + off);
        const Bf16x8 dyv = load_bf16x8(dy + off);
        const float m = __ldg(mean + row);
        const float rs = __ldg(rstd + row);

        const float2 x01 = __bfloat1622float2(xv.v0);
        const float2 x23 = __bfloat1622float2(xv.v1);
        const float2 x45 = __bfloat1622float2(xv.v2);
        const float2 x67 = __bfloat1622float2(xv.v3);
        const float2 y01 = __bfloat1622float2(dyv.v0);
        const float2 y23 = __bfloat1622float2(dyv.v1);
        const float2 y45 = __bfloat1622float2(dyv.v2);
        const float2 y67 = __bfloat1622float2(dyv.v3);

        const float xh0 = (x01.x - m) * rs, xh1 = (x01.y - m) * rs;
        const float xh2 = (x23.x - m) * rs, xh3 = (x23.y - m) * rs;
        const float xh4 = (x45.x - m) * rs, xh5 = (x45.y - m) * rs;
        const float xh6 = (x67.x - m) * rs, xh7 = (x67.y - m) * rs;

        ag0 += y01.x * xh0;
        ag1 += y01.y * xh1;
        ag2 += y23.x * xh2;
        ag3 += y23.y * xh3;
        ag4 += y45.x * xh4;
        ag5 += y45.y * xh5;
        ag6 += y67.x * xh6;
        ag7 += y67.y * xh7;
        ab0 += y01.x;
        ab1 += y01.y;
        ab2 += y23.x;
        ab3 += y23.y;
        ab4 += y45.x;
        ab5 += y45.y;
        ab6 += y67.x;
        ab7 += y67.y;

        const float2 g01 = __bfloat1622float2(gv.v0);
        const float2 g23 = __bfloat1622float2(gv.v1);
        const float2 g45 = __bfloat1622float2(gv.v2);
        const float2 g67 = __bfloat1622float2(gv.v3);
        const float dg0 = y01.x * g01.x, dg1 = y01.y * g01.y;
        const float dg2 = y23.x * g23.x, dg3 = y23.y * g23.y;
        const float dg4 = y45.x * g45.x, dg5 = y45.y * g45.y;
        const float dg6 = y67.x * g67.x, dg7 = y67.y * g67.y;
        const float s1 =
            half_warp_sum(dg0 + dg1 + dg2 + dg3 + dg4 + dg5 + dg6 + dg7, hmask) * (1.0f / 128.0f);
        const float s2 = half_warp_sum(
                             dg0 * xh0 + dg1 * xh1 + dg2 * xh2 + dg3 * xh3 + dg4 * xh4 + dg5 * xh5 +
                                 dg6 * xh6 + dg7 * xh7,
                             hmask
                         ) *
            (1.0f / 128.0f);

        float dx0 = rs * (dg0 - s1 - xh0 * s2);
        float dx1 = rs * (dg1 - s1 - xh1 * s2);
        float dx2 = rs * (dg2 - s1 - xh2 * s2);
        float dx3 = rs * (dg3 - s1 - xh3 * s2);
        float dx4 = rs * (dg4 - s1 - xh4 * s2);
        float dx5 = rs * (dg5 - s1 - xh5 * s2);
        float dx6 = rs * (dg6 - s1 - xh6 * s2);
        float dx7 = rs * (dg7 - s1 - xh7 * s2);
        if constexpr (kAddDx) {
            const Bf16x8 prev = load_bf16x8(dx + off);
            const float2 p01 = __bfloat1622float2(prev.v0);
            const float2 p23 = __bfloat1622float2(prev.v1);
            const float2 p45 = __bfloat1622float2(prev.v2);
            const float2 p67 = __bfloat1622float2(prev.v3);
            dx0 += p01.x;
            dx1 += p01.y;
            dx2 += p23.x;
            dx3 += p23.y;
            dx4 += p45.x;
            dx5 += p45.y;
            dx6 += p67.x;
            dx7 += p67.y;
        }
        store_bf16x8(dx + off, dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7);
        if constexpr (kFp8Out) {
            const float m0 = fmaxf(fmaxf(fabsf(dx0), fabsf(dx1)), fmaxf(fabsf(dx2), fabsf(dx3)));
            const float m1 = fmaxf(fmaxf(fabsf(dx4), fabsf(dx5)), fmaxf(fabsf(dx6), fabsf(dx7)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
            store_fp8x8_e5m2(dx_fp8 + off, inv_scale, dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7);
        }
        if constexpr (kAccDxBias) {
            adx0 += dx0;
            adx1 += dx1;
            adx2 += dx2;
            adx3 += dx3;
            adx4 += dx4;
            adx5 += dx5;
            adx6 += dx6;
            adx7 += dx7;
        }
    }

    __shared__ float s_red[8][128];
    const std::size_t cta_row_off =
        static_cast<std::size_t>(blockIdx.x) * 128U + static_cast<std::size_t>(tid);
    const std::size_t vec_stride = static_cast<std::size_t>(grid_s1) * 128U;

    auto reduce_store = [&](std::size_t vec_idx,
                            float v0,
                            float v1,
                            float v2,
                            float v3,
                            float v4,
                            float v5,
                            float v6,
                            float v7) {
        s_red[hw][col + 0] = v0;
        s_red[hw][col + 1] = v1;
        s_red[hw][col + 2] = v2;
        s_red[hw][col + 3] = v3;
        s_red[hw][col + 4] = v4;
        s_red[hw][col + 5] = v5;
        s_red[hw][col + 6] = v6;
        s_red[hw][col + 7] = v7;
        __syncthreads();
        partial_buf[vec_idx * vec_stride + cta_row_off] = s_red[0][tid] + s_red[1][tid] +
            s_red[2][tid] + s_red[3][tid] + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] +
            s_red[7][tid];
    };

    reduce_store(0U, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
    __syncthreads();
    reduce_store(1U, ab0, ab1, ab2, ab3, ab4, ab5, ab6, ab7);
    if constexpr (kAccDxBias) {
        __syncthreads();
        reduce_store(2U, adx0, adx1, adx2, adx3, adx4, adx5, adx6, adx7);
    }
    if constexpr (kFp8Out) {
        local_max = warp_max_ln(local_max);
        __syncthreads();
        if ((tid & 31) == 0) {
            s_red[0][tid >> 5] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            const float cmax =
                fmaxf(fmaxf(s_red[0][0], s_red[0][1]), fmaxf(s_red[0][2], s_red[0][3]));
            if (isfinite(cmax)) {
                const std::uint32_t u = __float_as_uint(cmax);
                if (u > *d_amax_cur) {
                    atomicMax(d_amax_cur, u);
                }
            }
        }
    }
}

template <bool kAccDxBias, bool kSplitAtomic>
__global__ __launch_bounds__(128) void ln_bwd_d128_finalize_kernel(
    const float* __restrict__ partial_buf,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    float* __restrict__ dx_bias_grad_f32,
    int grid_s1,
    int splits
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int vec_id = bid / splits;
    const int sp = bid - vec_id * splits;
    const int r_beg = (grid_s1 * sp) / splits;
    const int r_end = (grid_s1 * (sp + 1)) / splits;
    const float* src =
        partial_buf + static_cast<std::size_t>(vec_id) * static_cast<std::size_t>(grid_s1) * 128U;
    float acc = 0.0f;
    for (int r = r_beg; r < r_end; ++r) {
        acc += src[static_cast<std::size_t>(r) * 128U + static_cast<std::size_t>(tid)];
    }
    float* dst = (vec_id == 0) ? dgamma_f32 : ((vec_id == 1) ? dbeta_f32 : dx_bias_grad_f32);
    if constexpr (kSplitAtomic) {
        atomicAdd(&dst[tid], acc);
    } else {
        dst[tid] += acc;
    }
}

}  // namespace

namespace detail {

void launch_ln_bwd_bf16_d128_2stage(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    bool add_dx,
    cudaStream_t stream,
    float* dx_bias_grad_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* partial_buf
) {
    const bool fp8_out = (dx_fp8_e5m2 != nullptr);
    auto launch_2stage = [&](auto add_tag, auto bias_tag, auto fp8_tag) {
        const int need_blocks = fp8_tag.value ? ((rows + 3) / 4) : ((rows + 7) / 8);
        const int g_s1 =
            (need_blocks < kLnBwdMaxPartialBlocks) ? need_blocks : kLnBwdMaxPartialBlocks;
        if constexpr (fp8_tag.value) {
            ln_bwd_bf16_d128_stage1_t32_kernel<add_tag.value, bias_tag.value, true>
                <<<static_cast<unsigned int>(g_s1), 128U, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    partial_buf,
                    dx_fp8_e5m2,
                    d_inv_scale,
                    d_amax_cur,
                    rows
                );
        } else {
            ln_bwd_bf16_d128_stage1_kernel<add_tag.value, bias_tag.value, false>
                <<<static_cast<unsigned int>(g_s1), 128U, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    partial_buf,
                    nullptr,
                    nullptr,
                    nullptr,
                    rows
                );
        }
        constexpr int kVecs = bias_tag.value ? 3 : 2;
        if (g_s1 >= 64) {
            constexpr int kSplits = 4;
            ln_bwd_d128_finalize_kernel<bias_tag.value, true>
                <<<static_cast<unsigned int>(kVecs * kSplits), 128U, 0, stream>>>(
                    partial_buf,
                    dgamma_f32,
                    dbeta_f32,
                    bias_tag.value ? dx_bias_grad_f32 : nullptr,
                    g_s1,
                    kSplits
                );
        } else {
            ln_bwd_d128_finalize_kernel<bias_tag.value, false>
                <<<static_cast<unsigned int>(kVecs), 128U, 0, stream>>>(
                    partial_buf,
                    dgamma_f32,
                    dbeta_f32,
                    bias_tag.value ? dx_bias_grad_f32 : nullptr,
                    g_s1,
                    1
                );
        }
    };
    if (add_dx) {
        if (dx_bias_grad_f32 != nullptr) {
            if (fp8_out) {
                launch_2stage(std::true_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_2stage(std::true_type{}, std::true_type{}, std::false_type{});
            }
        } else {
            if (fp8_out) {
                launch_2stage(std::true_type{}, std::false_type{}, std::true_type{});
            } else {
                launch_2stage(std::true_type{}, std::false_type{}, std::false_type{});
            }
        }
    } else {
        if (dx_bias_grad_f32 != nullptr) {
            if (fp8_out) {
                launch_2stage(std::false_type{}, std::true_type{}, std::true_type{});
            } else {
                launch_2stage(std::false_type{}, std::true_type{}, std::false_type{});
            }
        } else {
            if (fp8_out) {
                launch_2stage(std::false_type{}, std::false_type{}, std::true_type{});
            } else {
                launch_2stage(std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    }
}

}  // namespace detail

}  // namespace hydra3::kernels
