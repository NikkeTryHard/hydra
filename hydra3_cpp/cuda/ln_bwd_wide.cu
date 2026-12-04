#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

template <bool kHasBiasGrad, std::size_t kRows>
struct BiasGradSmem {
    float buf[2][kRows][32];
};

template <std::size_t kRows>
struct BiasGradSmem<false, kRows> {
    float buf[1][1][1];
};

template <bool kFuseGateDx, std::size_t kWidth>
struct WGateSmem {
    alignas(16) __nv_bfloat16 buf[8U][kWidth];
};

template <std::size_t kWidth>
struct WGateSmem<false, kWidth> {
    std::uint32_t dummy;
};

template <std::size_t kRows>
__device__ __forceinline__ void pass1_chunk(
    const detail::Bf16x8& xv,
    const detail::Bf16x8& yv,
    const detail::Bf16x8& gv,
    float m,
    float rs,
    int warp,
    int lane,
    int smem_base,
    float& s1,
    float& s2,
    float sg[2][kRows][32],
    float sb[2][kRows][32]
) {
    const float2 x01 = __bfloat1622float2(xv.v0);
    const float2 x23 = __bfloat1622float2(xv.v1);
    const float2 x45 = __bfloat1622float2(xv.v2);
    const float2 x67 = __bfloat1622float2(xv.v3);
    const float2 y01 = __bfloat1622float2(yv.v0);
    const float2 y23 = __bfloat1622float2(yv.v1);
    const float2 y45 = __bfloat1622float2(yv.v2);
    const float2 y67 = __bfloat1622float2(yv.v3);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);

    const float xh0 = (x01.x - m) * rs, xh1 = (x01.y - m) * rs;
    const float xh2 = (x23.x - m) * rs, xh3 = (x23.y - m) * rs;
    const float xh4 = (x45.x - m) * rs, xh5 = (x45.y - m) * rs;
    const float xh6 = (x67.x - m) * rs, xh7 = (x67.y - m) * rs;

    const float dg0 = y01.x * g01.x, dg1 = y01.y * g01.y;
    const float dg2 = y23.x * g23.x, dg3 = y23.y * g23.y;
    const float dg4 = y45.x * g45.x, dg5 = y45.y * g45.y;
    const float dg6 = y67.x * g67.x, dg7 = y67.y * g67.y;

    s1 += dg0 + dg1 + dg2 + dg3 + dg4 + dg5 + dg6 + dg7;
    s2 += dg0 * xh0 + dg1 * xh1 + dg2 * xh2 + dg3 * xh3 + dg4 * xh4 + dg5 * xh5 + dg6 * xh6 +
        dg7 * xh7;

    sg[warp][smem_base + 0][lane] += y01.x * xh0;
    sg[warp][smem_base + 1][lane] += y01.y * xh1;
    sg[warp][smem_base + 2][lane] += y23.x * xh2;
    sg[warp][smem_base + 3][lane] += y23.y * xh3;
    sg[warp][smem_base + 4][lane] += y45.x * xh4;
    sg[warp][smem_base + 5][lane] += y45.y * xh5;
    sg[warp][smem_base + 6][lane] += y67.x * xh6;
    sg[warp][smem_base + 7][lane] += y67.y * xh7;
    sb[warp][smem_base + 0][lane] += y01.x;
    sb[warp][smem_base + 1][lane] += y01.y;
    sb[warp][smem_base + 2][lane] += y23.x;
    sb[warp][smem_base + 3][lane] += y23.y;
    sb[warp][smem_base + 4][lane] += y45.x;
    sb[warp][smem_base + 5][lane] += y45.y;
    sb[warp][smem_base + 6][lane] += y67.x;
    sb[warp][smem_base + 7][lane] += y67.y;
}

template <
    int kWidth,
    bool kAddDx,
    bool kHasBiasGrad,
    bool kHasFp8,
    bool kDualAttnRes,
    bool kFuseGateDx,
    std::size_t kSmemRows>
__device__ __forceinline__ void pass2_chunk(
    const detail::Bf16x8& xv,
    const detail::Bf16x8& yv,
    const detail::Bf16x8& gv,
    float m,
    float rs,
    float s1,
    float s2,
    std::size_t off,
    int col,
    int warp,
    int lane,
    int smem_base,
    __nv_bfloat16* dx_or_dln,
    const __nv_bfloat16* dual_res_in,
    __nv_bfloat16* dual_res_out,
    std::uint8_t* dx_fp8,
    float inv_scale,
    float& local_max,
    BiasGradSmem<kHasBiasGrad, kSmemRows>& s_bdx,
    const float s_dz[2][8],
    const __nv_bfloat16* w_gate,
    int heads
) {
    const float2 x01 = __bfloat1622float2(xv.v0);
    const float2 x23 = __bfloat1622float2(xv.v1);
    const float2 x45 = __bfloat1622float2(xv.v2);
    const float2 x67 = __bfloat1622float2(xv.v3);
    const float2 y01 = __bfloat1622float2(yv.v0);
    const float2 y23 = __bfloat1622float2(yv.v1);
    const float2 y45 = __bfloat1622float2(yv.v2);
    const float2 y67 = __bfloat1622float2(yv.v3);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);

    float v0 = rs * (y01.x * g01.x - s1 - ((x01.x - m) * rs) * s2);
    float v1 = rs * (y01.y * g01.y - s1 - ((x01.y - m) * rs) * s2);
    float v2 = rs * (y23.x * g23.x - s1 - ((x23.x - m) * rs) * s2);
    float v3 = rs * (y23.y * g23.y - s1 - ((x23.y - m) * rs) * s2);
    float v4 = rs * (y45.x * g45.x - s1 - ((x45.x - m) * rs) * s2);
    float v5 = rs * (y45.y * g45.y - s1 - ((x45.y - m) * rs) * s2);
    float v6 = rs * (y67.x * g67.x - s1 - ((x67.x - m) * rs) * s2);
    float v7 = rs * (y67.y * g67.y - s1 - ((x67.y - m) * rs) * s2);

    const std::size_t idx = off + static_cast<std::size_t>(col);
    if constexpr (kDualAttnRes) {
        detail::store_bf16x8(dx_or_dln + idx, v0, v1, v2, v3, v4, v5, v6, v7);
        const detail::Bf16x8 rv = detail::load_bf16x8(dual_res_in + idx);
        const float2 r01 = __bfloat1622float2(rv.v0);
        const float2 r23 = __bfloat1622float2(rv.v1);
        const float2 r45 = __bfloat1622float2(rv.v2);
        const float2 r67 = __bfloat1622float2(rv.v3);
        const float u0 = r01.x + v0, u1 = r01.y + v1;
        const float u2 = r23.x + v2, u3 = r23.y + v3;
        const float u4 = r45.x + v4, u5 = r45.y + v5;
        const float u6 = r67.x + v6, u7 = r67.y + v7;
        if (dual_res_out != nullptr) {
            detail::store_bf16x8(dual_res_out + idx, u0, u1, u2, u3, u4, u5, u6, u7);
        }
        if constexpr (kHasBiasGrad) {
            s_bdx.buf[warp][smem_base + 0][lane] += u0;
            s_bdx.buf[warp][smem_base + 1][lane] += u1;
            s_bdx.buf[warp][smem_base + 2][lane] += u2;
            s_bdx.buf[warp][smem_base + 3][lane] += u3;
            s_bdx.buf[warp][smem_base + 4][lane] += u4;
            s_bdx.buf[warp][smem_base + 5][lane] += u5;
            s_bdx.buf[warp][smem_base + 6][lane] += u6;
            s_bdx.buf[warp][smem_base + 7][lane] += u7;
        }
        if constexpr (kHasFp8) {
            detail::store_fp8x8_e5m2(dx_fp8 + idx, inv_scale, u0, u1, u2, u3, u4, u5, u6, u7);
            const float m0 = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
            const float m1 = fmaxf(fmaxf(fabsf(u4), fabsf(u5)), fmaxf(fabsf(u6), fabsf(u7)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    } else {
        if constexpr (kAddDx) {
            const detail::Bf16x8 pv = detail::load_bf16x8(dx_or_dln + idx);
            const float2 p01 = __bfloat1622float2(pv.v0);
            const float2 p23 = __bfloat1622float2(pv.v1);
            const float2 p45 = __bfloat1622float2(pv.v2);
            const float2 p67 = __bfloat1622float2(pv.v3);
            v0 += p01.x;
            v1 += p01.y;
            v2 += p23.x;
            v3 += p23.y;
            v4 += p45.x;
            v5 += p45.y;
            v6 += p67.x;
            v7 += p67.y;
        }
        if constexpr (kFuseGateDx) {
            for (int h = 0; h < heads; ++h) {
                const float dz = s_dz[warp][h];
                const detail::Bf16x8 wv = detail::load_bf16x8(
                    w_gate + static_cast<std::size_t>(h) * static_cast<std::size_t>(kWidth) +
                    static_cast<std::size_t>(col)
                );
                const float2 w01 = __bfloat1622float2(wv.v0);
                const float2 w23 = __bfloat1622float2(wv.v1);
                const float2 w45 = __bfloat1622float2(wv.v2);
                const float2 w67 = __bfloat1622float2(wv.v3);
                v0 = fmaf(dz, w01.x, v0);
                v1 = fmaf(dz, w01.y, v1);
                v2 = fmaf(dz, w23.x, v2);
                v3 = fmaf(dz, w23.y, v3);
                v4 = fmaf(dz, w45.x, v4);
                v5 = fmaf(dz, w45.y, v5);
                v6 = fmaf(dz, w67.x, v6);
                v7 = fmaf(dz, w67.y, v7);
            }
        }
        detail::store_bf16x8(dx_or_dln + idx, v0, v1, v2, v3, v4, v5, v6, v7);
        if constexpr (kHasBiasGrad) {
            s_bdx.buf[warp][smem_base + 0][lane] += v0;
            s_bdx.buf[warp][smem_base + 1][lane] += v1;
            s_bdx.buf[warp][smem_base + 2][lane] += v2;
            s_bdx.buf[warp][smem_base + 3][lane] += v3;
            s_bdx.buf[warp][smem_base + 4][lane] += v4;
            s_bdx.buf[warp][smem_base + 5][lane] += v5;
            s_bdx.buf[warp][smem_base + 6][lane] += v6;
            s_bdx.buf[warp][smem_base + 7][lane] += v7;
        }
        if constexpr (kHasFp8) {
            detail::store_fp8x8_e5m2(dx_fp8 + idx, inv_scale, v0, v1, v2, v3, v4, v5, v6, v7);
            const float m0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            const float m1 = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    }
}

template <
    int kWidth,
    bool kAddDx,
    bool kHasBiasGrad,
    bool kHasFp8,
    bool kDualAttnRes,
    bool kFuseGateDx>
__global__ __launch_bounds__(64) void ln_bwd_bf16_w_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* dx_or_dln,
    const __nv_bfloat16* dual_res_in,
    __nv_bfloat16* dual_res_out,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    float* __restrict__ dx_bias_grad_f32,
    std::uint8_t* __restrict__ dx_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    const float* __restrict__ gate_dz,
    const __nv_bfloat16* __restrict__ w_gate,
    int rows,
    int heads
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kWidth / 32);
    constexpr int kRowsPerWarp = 16;
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (2 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col0 = lane * 8;
    const int col1 = 256 + lane * 8;

    __shared__ float sg[2][kSmemRows][32];
    __shared__ float sb[2][kSmemRows][32];
    __shared__ BiasGradSmem<kHasBiasGrad, kSmemRows> s_bdx;
    __shared__ float s_dz[2][8];
    alignas(16) __shared__ WGateSmem<kFuseGateDx, static_cast<std::size_t>(kWidth)> s_wg;

    for (std::size_t k = 0U; k < kSmemRows; ++k) {
        sg[warp][k][lane] = 0.0f;
        sb[warp][k][lane] = 0.0f;
        if constexpr (kHasBiasGrad) {
            s_bdx.buf[warp][k][lane] = 0.0f;
        }
    }

    const __nv_bfloat16* wg_src = w_gate;
    if constexpr (kFuseGateDx) {
        for (int h = 0; h < heads; ++h) {
            if (tid * 8 < kWidth) {
                const std::size_t wg_off =
                    static_cast<std::size_t>(h) * static_cast<std::size_t>(kWidth) +
                    static_cast<std::size_t>(tid) * 8U;
                *reinterpret_cast<uint4*>(&s_wg.buf[h][tid * 8]) =
                    *reinterpret_cast<const uint4*>(w_gate + wg_off);
            }
        }
        __syncthreads();
        wg_src = &s_wg.buf[0][0];
    }

    const detail::Bf16x8 g0 = detail::load_bf16x8(gamma + col0);
    detail::Bf16x8 g1{};
    if constexpr (kHasCh1) {
        g1 = detail::load_bf16x8(gamma + col1);
    }
    const float inv_scale = kHasFp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);
        const float m = mean[row];
        const float rs = rstd[row];
        if constexpr (kFuseGateDx) {
            if (lane < heads) {
                s_dz[warp][lane] = gate_dz
                    [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                     static_cast<std::size_t>(lane)];
            }
            __syncwarp();
        }

        const detail::Bf16x8 x0 = detail::load_bf16x8(x + off + col0);
        const detail::Bf16x8 y0 = detail::load_bf16x8(dy + off + col0);
        detail::Bf16x8 x1{};
        detail::Bf16x8 y1{};
        float s1 = 0.0f;
        float s2 = 0.0f;
        pass1_chunk<kSmemRows>(x0, y0, g0, m, rs, warp, lane, 0, s1, s2, sg, sb);
        if constexpr (kHasCh1) {
            x1 = detail::load_bf16x8(x + off + col1);
            y1 = detail::load_bf16x8(dy + off + col1);
            pass1_chunk<kSmemRows>(x1, y1, g1, m, rs, warp, lane, 8, s1, s2, sg, sb);
        }
        s1 = detail::warp_sum(s1) * kInvW;
        s2 = detail::warp_sum(s2) * kInvW;

        pass2_chunk<kWidth, kAddDx, kHasBiasGrad, kHasFp8, kDualAttnRes, kFuseGateDx, kSmemRows>(
            x0,
            y0,
            g0,
            m,
            rs,
            s1,
            s2,
            off,
            col0,
            warp,
            lane,
            0,
            dx_or_dln,
            dual_res_in,
            dual_res_out,
            dx_fp8,
            inv_scale,
            local_max,
            s_bdx,
            s_dz,
            wg_src,
            heads
        );
        if constexpr (kHasCh1) {
            pass2_chunk<
                kWidth,
                kAddDx,
                kHasBiasGrad,
                kHasFp8,
                kDualAttnRes,
                kFuseGateDx,
                kSmemRows>(
                x1,
                y1,
                g1,
                m,
                rs,
                s1,
                s2,
                off,
                col1,
                warp,
                lane,
                8,
                dx_or_dln,
                dual_res_in,
                dual_res_out,
                dx_fp8,
                inv_scale,
                local_max,
                s_bdx,
                s_dz,
                wg_src,
                heads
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
    __syncthreads();
    for (int i = tid; i < kWidth; i += 64) {
        const int k = i >> 5;
        const int cl = i & 31;
        const int ch = k >> 3;
        const int col = ch * 256 + cl * 8 + (k & 7);
        atomicAdd(&dgamma_f32[col], sg[0][k][cl] + sg[1][k][cl]);
        atomicAdd(&dbeta_f32[col], sb[0][k][cl] + sb[1][k][cl]);
        if constexpr (kHasBiasGrad) {
            if (dx_bias_grad_f32 != nullptr) {
                atomicAdd(&dx_bias_grad_f32[col], s_bdx.buf[0][k][cl] + s_bdx.buf[1][k][cl]);
            }
        }
    }
}

bool ptr_aligned16(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

bool ptr_aligned8(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U);
}

template <int kWidth>
void launch_standard_w(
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
    float* dx_bias_grad_f32,
    cudaStream_t stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    const bool has_bgrad = (dx_bias_grad_f32 != nullptr);
    auto run = [&](auto add_t, auto bg_t) {
        ln_bwd_bf16_w_kernel<kWidth, add_t.value, bg_t.value, false, false, false>
            <<<blocks, 64U, 0U, stream>>>(
                dy,
                x,
                gamma,
                mean,
                rstd,
                dx,
                nullptr,
                nullptr,
                dgamma_f32,
                dbeta_f32,
                dx_bias_grad_f32,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                rows,
                0
            );
    };
    if (add_dx) {
        if (has_bgrad) {
            run(std::true_type{}, std::true_type{});
        } else {
            run(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_bgrad) {
            run(std::false_type{}, std::true_type{});
        } else {
            run(std::false_type{}, std::false_type{});
        }
    }
}

__global__ __launch_bounds__(256) void dual_res_fallback_kernel(
    const __nv_bfloat16* __restrict__ dual_res_in,
    const __nv_bfloat16* __restrict__ d_ln_out,
    __nv_bfloat16* __restrict__ dual_res_out,
    float* __restrict__ dx_bias_grad_f32,
    std::uint8_t* __restrict__ dx_fp8_e5m2,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
    const float inv_s = (dx_fp8_e5m2 != nullptr && d_inv_scale != nullptr) ? *d_inv_scale : 0.0f;
    float u = 0.0f;
    if (idx < total) {
        u = __bfloat162float(dual_res_in[idx]) + __bfloat162float(d_ln_out[idx]);
        if (dual_res_out != nullptr) {
            dual_res_out[idx] = __float2bfloat16(u);
        }
        if (dx_bias_grad_f32 != nullptr) {
            atomicAdd(&dx_bias_grad_f32[idx % static_cast<std::size_t>(width)], u);
        }
        if (dx_fp8_e5m2 != nullptr) {
            const __nv_fp8_e5m2 q(u * inv_s);
            dx_fp8_e5m2[idx] = q.__x;
        }
    }
    if (dx_fp8_e5m2 != nullptr && d_amax_cur != nullptr) {
        const float amax = detail::warp_max_ln((idx < total) ? fabsf(u) : 0.0f);
        if ((threadIdx.x & 31U) == 0U && isfinite(amax) && amax > 0.0f) {
            atomicMax(d_amax_cur, __float_as_uint(amax));
        }
    }
}

}  // namespace

namespace detail {

bool try_launch_ln_bwd_bf16_wide(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    bool add_dx,
    float* dx_bias_grad_f32,
    cudaStream_t stream
) {
    if ((width != 256 && width != 512) || !ptr_aligned16(dy) || !ptr_aligned16(x) ||
        !ptr_aligned16(gamma) || !ptr_aligned16(dx)) {
        return false;
    }
    if (width == 512) {
        launch_standard_w<512>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            add_dx,
            dx_bias_grad_f32,
            stream
        );
    } else {
        launch_standard_w<256>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            add_dx,
            dx_bias_grad_f32,
            stream
        );
    }
    return true;
}

}  // namespace detail

void launch_ln_bwd_attnres_normff_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_ln_out,
    const __nv_bfloat16* dual_res_in,
    __nv_bfloat16* dual_res_out,
    float* dgamma_f32,
    float* dbeta_f32,
    float* dx_bias_grad_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream,
    float* partial_buf
) {
    if (rows <= 0) {
        return;
    }
    if ((width == 256 || width == 512) && ptr_aligned16(dy) && ptr_aligned16(x) &&
        ptr_aligned16(gamma) && ptr_aligned16(d_ln_out) && ptr_aligned16(dual_res_in) &&
        ptr_aligned16(dual_res_out) && ptr_aligned8(dx_fp8_e5m2)) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
        const bool fp8_out = (dx_fp8_e5m2 != nullptr);
        auto run = [&](auto w_tag, auto fp8_tag) {
            ln_bwd_bf16_w_kernel<w_tag.value, false, true, fp8_tag.value, true, false>
                <<<blocks, 64U, 0U, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    d_ln_out,
                    dual_res_in,
                    dual_res_out,
                    dgamma_f32,
                    dbeta_f32,
                    dx_bias_grad_f32,
                    fp8_tag.value ? dx_fp8_e5m2 : nullptr,
                    fp8_tag.value ? d_inv_scale : nullptr,
                    fp8_tag.value ? d_amax_cur : nullptr,
                    nullptr,
                    nullptr,
                    rows,
                    0
                );
        };
        if (width == 512) {
            if (fp8_out) {
                run(std::integral_constant<int, 512>{}, std::true_type{});
            } else {
                run(std::integral_constant<int, 512>{}, std::false_type{});
            }
        } else {
            if (fp8_out) {
                run(std::integral_constant<int, 256>{}, std::true_type{});
            } else {
                run(std::integral_constant<int, 256>{}, std::false_type{});
            }
        }
        return;
    }
    launch_ln_bwd_bf16(
        dy,
        x,
        gamma,
        mean,
        rstd,
        d_ln_out,
        dgamma_f32,
        dbeta_f32,
        rows,
        width,
        false,
        stream,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        partial_buf
    );
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
    const unsigned int fb_blocks = static_cast<unsigned int>((elems + 255U) / 256U);
    dual_res_fallback_kernel<<<fb_blocks, 256U, 0U, stream>>>(
        dual_res_in,
        d_ln_out,
        dual_res_out,
        dx_bias_grad_f32,
        dx_fp8_e5m2,
        d_inv_scale,
        d_amax_cur,
        rows,
        width
    );
}

bool try_launch_ln_bwd_bf16_fused_gate_dx(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    const float* gate_dz,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* dx_inout,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return true;
    }
    if ((width != 256 && width != 512) || heads <= 0 || heads > 8 || !ptr_aligned16(dy) ||
        !ptr_aligned16(x) || !ptr_aligned16(gamma) || !ptr_aligned16(w_gate) ||
        !ptr_aligned16(dx_inout)) {
        return false;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    if (width == 512) {
        ln_bwd_bf16_w_kernel<512, true, false, false, false, true><<<blocks, 64U, 0U, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx_inout,
            nullptr,
            nullptr,
            dgamma_f32,
            dbeta_f32,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            gate_dz,
            w_gate,
            rows,
            heads
        );
    } else {
        ln_bwd_bf16_w_kernel<256, true, false, false, false, true><<<blocks, 64U, 0U, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx_inout,
            nullptr,
            nullptr,
            dgamma_f32,
            dbeta_f32,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            gate_dz,
            w_gate,
            rows,
            heads
        );
    }
    return true;
}

}  // namespace hydra3::kernels
