#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

struct BwdEmitArgs {
    float ak;
    float dr;
    float srw;
    bool has_dst;
    bool emit_fp8_now;
    bool has_bgrad;
};

template <std::size_t kSmemWords, std::size_t kSmemRows>
struct BwdLaneCtx {
    const std::uint32_t (&s_q_w)[kSmemWords][32U];
    float (&s_acc)[4U][kSmemRows][32U];
    const float& s_inv_scale;
    float* dq;
    float& local_max;
};

template <bool kOverwrite, bool kEmitNextFp8, std::size_t kSmemWords, std::size_t kSmemRows>
__device__ __forceinline__ void bwd_half_8(
    const detail::Bf16x8& dyv,
    const detail::Bf16x8& vk,
    const detail::Bf16x8& pv,
    const BwdEmitArgs& a,
    const BwdLaneCtx<kSmemWords, kSmemRows>& ctx,
    int q_base,
    int smem_base,
    detail::Bf16x8& out_bf16,
    uint2& out_fp8
) {
    const int w = static_cast<int>(threadIdx.x) >> 5;
    const int l = static_cast<int>(threadIdx.x) & 31;
    std::uint16_t p0 = 0U, p1 = 0U, p2 = 0U, p3 = 0U;
    auto step =
        [&](int i, __nv_bfloat162 dy, __nv_bfloat162 v, __nv_bfloat162 p, std::uint16_t& fp8_out) {
            const int idx = smem_base + 2 * i;
            const float2 vf = __bfloat1622float2(v);
            if constexpr (kEmitNextFp8) {
                ctx.dq[idx] = fmaf(a.dr, vf.x, ctx.dq[idx]);
                ctx.dq[idx + 1] = fmaf(a.dr, vf.y, ctx.dq[idx + 1]);
            } else {
                ctx.s_acc[w][idx][l] = fmaf(a.dr, vf.x, ctx.s_acc[w][idx][l]);
                ctx.s_acc[w][idx + 1][l] = fmaf(a.dr, vf.y, ctx.s_acc[w][idx + 1][l]);
            }
            if (!a.has_dst) {
                return __nv_bfloat162{};
            }
            const float2 df = __bfloat1622float2(dy);
            const float2 qf =
                __bfloat1622float2(detail::load_smem_bf16x2(ctx.s_q_w, q_base + i, l));
            float g0 = a.ak * df.x + a.dr * (qf.x - a.srw * vf.x);
            float g1 = a.ak * df.y + a.dr * (qf.y - a.srw * vf.y);
            if constexpr (!kOverwrite) {
                const float2 pf = __bfloat1622float2(p);
                g0 += pf.x;
                g1 += pf.y;
            }
            if constexpr (kEmitNextFp8) {
                if (a.emit_fp8_now) {
                    const float inv_s = ctx.s_inv_scale;
                    const __nv_fp8x2_e5m2 packed(make_float2(g0 * inv_s, g1 * inv_s));
                    fp8_out = packed.__x;
                    ctx.local_max = fmaxf(ctx.local_max, fmaxf(fabsf(g0), fabsf(g1)));
                    if (a.has_bgrad) {
                        ctx.s_acc[w][idx][l] += g0;
                        ctx.s_acc[w][idx + 1][l] += g1;
                    }
                }
            }
            return __floats2bfloat162_rn(g0, g1);
        };
    out_bf16.v0 = step(0, dyv.v0, vk.v0, pv.v0, p0);
    out_bf16.v1 = step(1, dyv.v1, vk.v1, pv.v1, p1);
    out_bf16.v2 = step(2, dyv.v2, vk.v2, pv.v2, p2);
    out_bf16.v3 = step(3, dyv.v3, vk.v3, pv.v3, p3);
    if constexpr (kEmitNextFp8) {
        if (a.emit_fp8_now) {
            out_fp8 = make_uint2(
                static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16U),
                static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16U)
            );
        }
    }
}

template <
    int kWidth,
    bool kOverwrite,
    bool kEmitNextFp8,
    std::size_t kSmemWords,
    std::size_t kSmemRows>
__device__ __forceinline__ void bwd_emit_lane(
    const detail::LaneBf16Vec<kWidth>& dy,
    const detail::LaneBf16Vec<kWidth>& v,
    const BwdEmitArgs& a,
    const BwdLaneCtx<kSmemWords, kSmemRows>& ctx,
    __nv_bfloat16* dst,
    [[maybe_unused]] std::uint8_t* next_fp8_base,
    [[maybe_unused]] std::size_t row_col
) {
    detail::LaneBf16Vec<kWidth> out{};
    if constexpr (kWidth == 512) {
        detail::Bf16x8 pv_lo{}, pv_hi{};
        if constexpr (!kOverwrite && !kEmitNextFp8) {
            if (a.has_dst) {
                const detail::Bf16x16 pv = detail::load_bf16x16_evict_last(dst);
                pv_lo = pv.lo;
                pv_hi = pv.hi;
            }
        }
        uint2 fp8_lo{}, fp8_hi{};
        if constexpr (!kOverwrite && kEmitNextFp8) {
            if (a.has_dst) {
                pv_lo = detail::load_bf16x8(dst);
            }
        }
        bwd_half_8<kOverwrite, kEmitNextFp8>(dy.lo, v.lo, pv_lo, a, ctx, 0, 0, out.lo, fp8_lo);
        if constexpr (!kOverwrite && kEmitNextFp8) {
            if (a.has_dst) {
                pv_hi = detail::load_bf16x8(dst + 8);
            }
        }
        bwd_half_8<kOverwrite, kEmitNextFp8>(dy.hi, v.hi, pv_hi, a, ctx, 4, 8, out.hi, fp8_hi);
        if (a.has_dst) {
            detail::store_bf16x16_evict_last(dst, out);
            if constexpr (kEmitNextFp8) {
                if (a.emit_fp8_now) {
                    detail::store_fp8x16_stream(next_fp8_base + row_col, fp8_lo, fp8_hi);
                }
            }
        }
    } else {
        detail::Bf16x8 pv{};
        if constexpr (!kOverwrite) {
            if (a.has_dst) {
                pv = detail::load_bf16x8(dst);
            }
        }
        uint2 fp8_lo{};
        bwd_half_8<kOverwrite, kEmitNextFp8>(dy, v, pv, a, ctx, 0, 0, out, fp8_lo);
        if (a.has_dst) {
            detail::store_bf16x8_raw(dst, out.v0, out.v1, out.v2, out.v3);
            if constexpr (kEmitNextFp8) {
                if (a.emit_fp8_now) {
                    detail::store_fp8x8_stream(next_fp8_base + row_col, fp8_lo);
                }
            }
        }
    }
}

template <int kWidth, int kN, bool kOverwrite, bool kEmitNextFp8 = false>
__global__ __launch_bounds__(128, 6) void block_attnres_bwd_bf16_w_kernel(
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
    std::uint8_t* __restrict__ next_fp8_e5m2,
    float* __restrict__ next_bgrad_f32,
    const float* __restrict__ next_d_inv_scale,
    std::uint32_t* __restrict__ next_d_amax_cur
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kElemsPerLane = kWidth / 32;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kElemsPerLane);
    constexpr std::size_t kSmemWords = static_cast<std::size_t>(kWidth / 64);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane * kElemsPerLane;

    __shared__ float s_acc[4U][kSmemRows][32U];
    __shared__ std::uint32_t s_q_w[kSmemWords][32U];
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ __nv_bfloat16* ds_ptrs[5U];
    __shared__ float s_a[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_r[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_s[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_ds[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_max[4U];
    __shared__ float s_inv_scale;

    if (tid == 0) {
        s_ptrs[0] = s0;
        s_ptrs[1] = s1;
        s_ptrs[2] = s2;
        s_ptrs[3] = s3;
        s_ptrs[4] = s4;
        ds_ptrs[0] = ds0;
        ds_ptrs[1] = ds1;
        ds_ptrs[2] = ds2;
        ds_ptrs[3] = ds3;
        ds_ptrs[4] = ds4;
        s_inv_scale = kEmitNextFp8 ? *next_d_inv_scale : 0.0f;
    }

    if (warp == 0) {
        detail::store_smem_bf16x8(s_q_w, 0, lane, detail::load_bf16x8(query + col));
        if constexpr (kHasCh1) {
            detail::store_smem_bf16x8(s_q_w, 4, lane, detail::load_bf16x8(query + col + 8));
        }
    }

    const bool has_bgrad = kEmitNextFp8 && (next_bgrad_f32 != nullptr);
    if (!kEmitNextFp8 || has_bgrad) {
        for (std::size_t j = 0U; j < kSmemRows; ++j) {
            s_acc[warp][j][lane] = 0.0f;
        }
    }
    __syncthreads();

    float dq[kEmitNextFp8 ? kElemsPerLane : 1]{};
    float local_max = 0.0f;
    const BwdLaneCtx<kSmemWords, kSmemRows> lane_ctx{s_q_w, s_acc, s_inv_scale, dq, local_max};

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < rows;
         row += static_cast<int>(gridDim.x) * 4) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);
        if (lane < kN) {
            const std::size_t st_idx =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = alpha[st_idx];
            s_r[warp][lane] = rms_inv[st_idx];
        }
        __syncwarp();

        const auto dy = detail::load_lane_stream<kWidth>(d_out + row_col);

        auto eval_bwd_src = [&](int k, const detail::LaneBf16Vec<kWidth>& v) {
            float da = 0.0f;
            float qdot = 0.0f;
            if constexpr (kHasCh1) {
                da = detail::dot8(dy.lo, v.lo) + detail::dot8(dy.hi, v.hi);
                qdot = detail::dot8(detail::load_smem_bf16x8(s_q_w, 0, lane), v.lo) +
                    detail::dot8(detail::load_smem_bf16x8(s_q_w, 4, lane), v.hi);
            } else {
                da = detail::dot8(dy, v);
                qdot = detail::dot8(detail::load_smem_bf16x8(s_q_w, 0, lane), v);
            }
            da = detail::warp_sum(da);
            qdot = detail::warp_sum(qdot);
            if (lane == 0) {
                s_ds[warp][k] = da;
                s_s[warp][k] = qdot * s_r[warp][k];
            }
        };

        auto make_args = [&](int k, bool has_dst, bool emit_now) {
            const float rk = s_r[warp][k];
            return BwdEmitArgs{
                s_a[warp][k],
                s_ds[warp][k] * rk,
                s_s[warp][k] * rk * kInvW,
                has_dst,
                emit_now,
                emit_now && has_bgrad
            };
        };

        if constexpr (kN == 1) {
            const auto v0 = detail::load_lane_evict_last<kWidth>(s0 + row_col);
            eval_bwd_src(0, v0);
            if (lane == 0) {
                const float ak = s_a[warp][0];
                const float da = s_ds[warp][0];
                s_ds[warp][0] = ak * (da - ak * da);
            }
            __syncwarp();
            bwd_emit_lane<kWidth, kOverwrite, kEmitNextFp8>(
                dy,
                v0,
                make_args(0, ds0 != nullptr, kEmitNextFp8),
                lane_ctx,
                (ds0 != nullptr) ? (ds0 + row_col) : nullptr,
                next_fp8_e5m2,
                row_col
            );
        } else {
#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                eval_bwd_src(k, vk);
            }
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

#pragma unroll 1
            for (int k = 0; k < kN; ++k) {
                __nv_bfloat16* dst = ds_ptrs[k];
                const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                const bool emit_now = kEmitNextFp8 && (k == kN - 1);
                bwd_emit_lane<kWidth, kOverwrite, kEmitNextFp8>(
                    dy,
                    vk,
                    make_args(k, dst != nullptr, emit_now),
                    lane_ctx,
                    (dst != nullptr) ? (dst + row_col) : nullptr,
                    next_fp8_e5m2,
                    row_col
                );
            }
        }
    }

    if constexpr (kEmitNextFp8) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
    }
    __syncthreads();
    if constexpr (kEmitNextFp8) {
        if (tid == 0 && next_d_amax_cur != nullptr) {
            const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cta_max)) {
                const std::uint32_t u = __float_as_uint(cta_max);
                if (u > *next_d_amax_cur) {
                    atomicMax(next_d_amax_cur, u);
                }
            }
        }
    }

    auto flush_smem_acc = [&](float* dst_f32) {
        for (int i = tid; i < kWidth; i += 128) {
            const int j = i >> 5;
            const int cl = i & 31;
            const int col_out = cl * kElemsPerLane + j;
            const float sum = s_acc[0][j][cl] + s_acc[1][j][cl] + s_acc[2][j][cl] + s_acc[3][j][cl];
            if (sum != 0.0f) {
                atomicAdd(&dst_f32[col_out], sum);
            }
        }
        __syncthreads();
    };
    if constexpr (kEmitNextFp8) {
        if (has_bgrad) {
            flush_smem_acc(next_bgrad_f32);
        }
        if (d_query_f32 != nullptr) {
            for (std::size_t j = 0U; j < kSmemRows; ++j) {
                s_acc[warp][j][lane] = dq[j];
            }
            __syncthreads();
            flush_smem_acc(d_query_f32);
        }
    } else if (d_query_f32 != nullptr) {
        flush_smem_acc(d_query_f32);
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
__device__ __forceinline__ uint2 quant_bgrad_8(
    const detail::Bf16x8& xv,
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
        local_max =
            fmaxf(local_max, detail::max_abs8(x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y));
        return detail::pack_fp8x8_e5m2(inv_scale, x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y);
    } else {
        return make_uint2(0U, 0U);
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
    constexpr int kElemsPerLane = kWidth / 32;
    constexpr int kRowsPerWarp = 16;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kElemsPerLane);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (2 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col = lane * kElemsPerLane;

    __shared__ Bf16E5m2BgradSmem<kHasBgrad, kSmemRows> sb;
    if constexpr (kHasBgrad) {
        for (std::size_t j = 0U; j < kSmemRows; ++j) {
            sb.buf[warp][j][lane] = 0.0f;
        }
    }

    const float inv_scale = kHasFp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);
        const auto xv = detail::load_lane_stream<kWidth>(src_bf16 + off);
        if constexpr (kWidth == 512) {
            const uint2 p_lo = quant_bgrad_8<kHasFp8, kHasBgrad, kSmemRows>(
                xv.lo,
                inv_scale,
                local_max,
                sb,
                warp,
                lane,
                0
            );
            const uint2 p_hi = quant_bgrad_8<kHasFp8, kHasBgrad, kSmemRows>(
                xv.hi,
                inv_scale,
                local_max,
                sb,
                warp,
                lane,
                8
            );
            if constexpr (kHasFp8) {
                detail::store_fp8x16_stream(dst_fp8_e5m2 + off, p_lo, p_hi);
            }
        } else {
            const uint2 p_lo = quant_bgrad_8<kHasFp8, kHasBgrad, kSmemRows>(
                xv,
                inv_scale,
                local_max,
                sb,
                warp,
                lane,
                0
            );
            if constexpr (kHasFp8) {
                detail::store_fp8x8_stream(dst_fp8_e5m2 + off, p_lo);
            }
        }
    }

    if constexpr (kHasFp8) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
            const std::uint32_t u = __float_as_uint(local_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
    if constexpr (kHasBgrad) {
        __syncthreads();
        for (int i = tid; i < kWidth; i += 64) {
            const int j = i >> 5;
            const int cl = i & 31;
            const int col_out = cl * kElemsPerLane + j;
            atomicAdd(&db_f32[col_out], sb.buf[0][j][cl] + sb.buf[1][j][cl]);
        }
    }
}

template <typename Fn>
inline void dispatch_bool(bool v, Fn&& fn) {
    v ? fn(std::true_type{}) : fn(std::false_type{});
}

template <int kI = 1, typename Fn>
inline void dispatch_sources(int n, Fn&& fn) {
    if constexpr (kI <= 5) {
        if (n == kI || kI == 5) {
            fn(std::integral_constant<int, kI>{});
        } else {
            dispatch_sources<kI + 1>(n, fn);
        }
    }
}

template <int kN>
void set_bwd_carveout_n() noexcept {
    auto reg = [](const void* fn) {
        detail::set_preferred_smem_carveout(fn, 50);
    };
    reg(reinterpret_cast<const void*>(block_attnres_bwd_bf16_w_kernel<512, kN, false, false>));
    reg(reinterpret_cast<const void*>(block_attnres_bwd_bf16_w_kernel<512, kN, false, true>));
    reg(reinterpret_cast<const void*>(block_attnres_bwd_bf16_w_kernel<512, kN, true, false>));
    reg(reinterpret_cast<const void*>(block_attnres_bwd_bf16_w_kernel<512, kN, true, true>));
}

void ensure_attnres_bwd_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || detail::attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        set_bwd_carveout_n<2>();
        set_bwd_carveout_n<3>();
        set_bwd_carveout_n<4>();
        set_bwd_carveout_n<5>();
        configured.store(true, std::memory_order_release);
    });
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
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2,
    float* next_bgrad_f32,
    const float* next_d_inv_scale,
    std::uint32_t* next_d_amax_cur
) {
    detail::validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    bool aligned = detail::ptr_aligned_2d(d_out, width) && detail::ptr_aligned16(query) &&
        detail::ptr_aligned_fp8(next_fp8_e5m2, width);
    for (int i = 0; i < num_sources; ++i) {
        aligned = aligned && detail::ptr_aligned_2d(sources.ptr[i], width) &&
            detail::ptr_aligned_2d(d_sources_bf16.ptr[i], width);
    }
    const bool emit_fp8 = (next_fp8_e5m2 != nullptr);
    if ((width == 256 || width == 512) && aligned) {
        ensure_attnres_bwd_carveout(stream);
        const unsigned int kMaxBlocks = query_device_profile().sm_grid(6U);
        const unsigned int need_blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
        const unsigned int blocks = (need_blocks < kMaxBlocks) ? need_blocks : kMaxBlocks;
        dispatch_bool(width == 512, [&](auto w_flag) {
            constexpr int kW = w_flag.value ? 512 : 256;
            dispatch_bool(overwrite, [&](auto ow_flag) {
                dispatch_bool(emit_fp8, [&](auto fp8_flag) {
                    dispatch_sources(num_sources, [&](auto n_tag) {
                        block_attnres_bwd_bf16_w_kernel<
                            kW,
                            n_tag.value,
                            ow_flag.value,
                            fp8_flag.value><<<blocks, 128U, 0U, stream>>>(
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
                            next_fp8_e5m2,
                            next_bgrad_f32,
                            next_d_inv_scale,
                            next_d_amax_cur
                        );
                    });
                });
            });
        });
        return;
    }

    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    dispatch_sources(num_sources, [&](auto n_tag) {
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
    });
    if (emit_fp8) {
        launch_bf16_to_fp8_e5m2_bgrad(
            d_sources_bf16.ptr[num_sources - 1],
            next_fp8_e5m2,
            next_bgrad_f32,
            next_d_inv_scale,
            next_d_amax_cur,
            rows,
            width,
            stream
        );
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
    if ((width == 256 || width == 512) && detail::ptr_aligned_2d(src_bf16, width) &&
        detail::ptr_aligned_fp8(dst_fp8_e5m2, width)) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
        dispatch_bool(width == 512, [&](auto w_flag) {
            constexpr int kW = w_flag.value ? 512 : 256;
            dispatch_bool(has_fp8, [&](auto fp8_tag) {
                dispatch_bool(has_bgrad, [&](auto bg_tag) {
                    bf16_to_fp8_e5m2_bgrad_kernel<kW, fp8_tag.value, bg_tag.value>
                        <<<blocks, 64U, 0U, stream>>>(
                            src_bf16,
                            dst_fp8_e5m2,
                            db_f32,
                            d_inv_scale,
                            d_amax_cur,
                            rows
                        );
                });
            });
        });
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
