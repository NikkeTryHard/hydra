#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

__device__ __forceinline__ void bf16x8_to_f8(
    const detail::Bf16x8& v,
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7
) {
    const float2 f0 = __bfloat1622float2(v.v0);
    const float2 f1 = __bfloat1622float2(v.v1);
    const float2 f2 = __bfloat1622float2(v.v2);
    const float2 f3 = __bfloat1622float2(v.v3);
    r0 = f0.x;
    r1 = f0.y;
    r2 = f1.x;
    r3 = f1.y;
    r4 = f2.x;
    r5 = f2.y;
    r6 = f3.x;
    r7 = f3.y;
}

__device__ __forceinline__ void fma8_from_bf16(
    const detail::Bf16x8& v,
    float a,
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7
) {
    const float2 f0 = __bfloat1622float2(v.v0);
    const float2 f1 = __bfloat1622float2(v.v1);
    const float2 f2 = __bfloat1622float2(v.v2);
    const float2 f3 = __bfloat1622float2(v.v3);
    r0 = fmaf(a, f0.x, r0);
    r1 = fmaf(a, f0.y, r1);
    r2 = fmaf(a, f1.x, r2);
    r3 = fmaf(a, f1.y, r3);
    r4 = fmaf(a, f2.x, r4);
    r5 = fmaf(a, f2.y, r5);
    r6 = fmaf(a, f3.x, r6);
    r7 = fmaf(a, f3.y, r7);
}

__device__ __forceinline__ void round_bf16_8(
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7,
    __nv_bfloat16* opt_out
) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(r4, r5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(r6, r7);
    if (opt_out != nullptr) {
        detail::store_bf16x8_raw(opt_out, b0, b1, b2, b3);
    }
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    r0 = f0.x;
    r1 = f0.y;
    r2 = f1.x;
    r3 = f1.y;
    r4 = f2.x;
    r5 = f2.y;
    r6 = f3.x;
    r7 = f3.y;
}

template <bool kFp8Out>
__device__ __forceinline__ void emit_ln_8(
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7,
    const __nv_bfloat16* gamma_ptr,
    const __nv_bfloat16* beta_ptr,
    float m,
    float rs,
    __nv_bfloat16* bf16_dst,
    std::uint8_t* fp8_dst,
    float inv_scale,
    float& local_max
) {
    const detail::Bf16x8 gm = detail::load_bf16x8(gamma_ptr);
    const detail::Bf16x8 bt = detail::load_bf16x8(beta_ptr);
    const float2 gm0 = __bfloat1622float2(gm.v0), bt0 = __bfloat1622float2(bt.v0);
    const float2 gm1 = __bfloat1622float2(gm.v1), bt1 = __bfloat1622float2(bt.v1);
    const float2 gm2 = __bfloat1622float2(gm.v2), bt2 = __bfloat1622float2(bt.v2);
    const float2 gm3 = __bfloat1622float2(gm.v3), bt3 = __bfloat1622float2(bt.v3);

    const float y0 = fmaf((x0 - m) * rs, gm0.x, bt0.x);
    const float y1 = fmaf((x1 - m) * rs, gm0.y, bt0.y);
    const float y2 = fmaf((x2 - m) * rs, gm1.x, bt1.x);
    const float y3 = fmaf((x3 - m) * rs, gm1.y, bt1.y);
    const float y4 = fmaf((x4 - m) * rs, gm2.x, bt2.x);
    const float y5 = fmaf((x5 - m) * rs, gm2.y, bt2.y);
    const float y6 = fmaf((x6 - m) * rs, gm3.x, bt3.x);
    const float y7 = fmaf((x7 - m) * rs, gm3.y, bt3.y);

    if constexpr (kFp8Out) {
        detail::store_fp8x8_e4m3(fp8_dst, inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    } else {
        detail::store_bf16x8(bf16_dst, y0, y1, y2, y3, y4, y5, y6, y7);
    }
}

template <int kWidth, int kN, bool kFp8Out>
__global__ __launch_bounds__(128) void block_attnres_fwd_ln_bf16_w_kernel(
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    const __nv_bfloat16* __restrict__ s4,
    const __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ res_out,
    float* __restrict__ alpha_out,
    float* __restrict__ rms_inv_out,
    const __nv_bfloat16* __restrict__ ln_gamma,
    const __nv_bfloat16* __restrict__ ln_beta,
    __nv_bfloat16* __restrict__ ln_out,
    std::uint8_t* __restrict__ ln_fp8_out,
    float* __restrict__ ln_mean_out,
    float* __restrict__ ln_rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    alignas(16) __shared__ __nv_bfloat16 s_q[static_cast<std::size_t>(kWidth)];
    __shared__ float s_rms_inv[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_alpha[4U][static_cast<std::size_t>(kN)];

    if (tid * 8 < kWidth) {
        *reinterpret_cast<uint4*>(s_q + tid * 8) = *reinterpret_cast<const uint4*>(query + tid * 8);
    }
    __syncthreads();
    if (row >= rows) {
        return;
    }

    const int col0 = lane * 8;
    const int col1 = 256 + lane * 8;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);
    const detail::Bf16x8 q0 = detail::load_bf16x8(s_q + col0);
    detail::Bf16x8 q1{};
    if constexpr (kHasCh1) {
        q1 = detail::load_bf16x8(s_q + col1);
    }

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
    float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;

    if constexpr (kN == 1) {
        const detail::Bf16x8 v0 =
            detail::load_bf16x8(s0 + row_off + static_cast<std::size_t>(col0));
        bf16x8_to_f8(v0, r0, r1, r2, r3, r4, r5, r6, r7);
        float sq_sum =
            r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
        if constexpr (kHasCh1) {
            const detail::Bf16x8 v1 =
                detail::load_bf16x8(s0 + row_off + static_cast<std::size_t>(col1));
            bf16x8_to_f8(v1, r8, r9, r10, r11, r12, r13, r14, r15);
            sq_sum += r8 * r8 + r9 * r9 + r10 * r10 + r11 * r11 + r12 * r12 + r13 * r13 +
                r14 * r14 + r15 * r15;
        }
        if (rms_inv_out != nullptr) {
            sq_sum = detail::warp_sum(sq_sum);
            if (lane == 0) {
                rms_inv_out[static_cast<std::size_t>(row) * 5U] =
                    rsqrtf(sq_sum * kInvW + detail::kLnEps);
            }
        }
        if (alpha_out != nullptr && lane == 0) {
            alpha_out[static_cast<std::size_t>(row) * 5U] = 1.0f;
        }
    } else {
        detail::unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            const detail::Bf16x8 v0 = detail::load_bf16x8(src + static_cast<std::size_t>(col0));
            float sq_sum = detail::dot8(v0, v0);
            float qdot = detail::dot8(q0, v0);
            if constexpr (kHasCh1) {
                const detail::Bf16x8 v1 = detail::load_bf16x8(src + static_cast<std::size_t>(col1));
                sq_sum += detail::dot8(v1, v1);
                qdot += detail::dot8(q1, v1);
            }
            sq_sum = detail::warp_sum(sq_sum);
            qdot = detail::warp_sum(qdot);
            if (lane == 0) {
                const float r_k = rsqrtf(sq_sum * kInvW + detail::kLnEps);
                s_rms_inv[warp][k] = r_k;
                s_alpha[warp][k] = qdot * r_k;
            }
        });
        __syncwarp();

        if (lane == 0) {
            float mx = s_alpha[warp][0];
            for (int k = 1; k < kN; ++k) {
                mx = fmaxf(mx, s_alpha[warp][k]);
            }
            float se = 0.0f;
            for (int k = 0; k < kN; ++k) {
                const float e = expf(s_alpha[warp][k] - mx);
                s_alpha[warp][k] = e;
                se += e;
            }
            const float inv_se = 1.0f / se;
            for (int k = 0; k < kN; ++k) {
                const float a = s_alpha[warp][k] * inv_se;
                s_alpha[warp][k] = a;
                const std::size_t st_idx =
                    static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(k);
                if (alpha_out != nullptr) {
                    alpha_out[st_idx] = a;
                }
                if (rms_inv_out != nullptr) {
                    rms_inv_out[st_idx] = s_rms_inv[warp][k];
                }
            }
        }
        __syncwarp();

        detail::unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            const float ak = s_alpha[warp][k];
            const __nv_bfloat16* src = detail::pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            const detail::Bf16x8 v0 = detail::load_bf16x8(src + static_cast<std::size_t>(col0));
            fma8_from_bf16(v0, ak, r0, r1, r2, r3, r4, r5, r6, r7);
            if constexpr (kHasCh1) {
                const detail::Bf16x8 v1 = detail::load_bf16x8(src + static_cast<std::size_t>(col1));
                fma8_from_bf16(v1, ak, r8, r9, r10, r11, r12, r13, r14, r15);
            }
        });
    }

    round_bf16_8(
        r0,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        (res_out != nullptr) ? (res_out + row_off + static_cast<std::size_t>(col0)) : nullptr
    );
    if constexpr (kHasCh1) {
        round_bf16_8(
            r8,
            r9,
            r10,
            r11,
            r12,
            r13,
            r14,
            r15,
            (res_out != nullptr) ? (res_out + row_off + static_cast<std::size_t>(col1)) : nullptr
        );
    }

    float sum = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
    if constexpr (kHasCh1) {
        sum += r8 + r9 + r10 + r11 + r12 + r13 + r14 + r15;
    }
    const float m = detail::warp_sum(sum) * kInvW;

    const float d0 = r0 - m, d1 = r1 - m, d2 = r2 - m, d3 = r3 - m;
    const float d4 = r4 - m, d5 = r5 - m, d6 = r6 - m, d7 = r7 - m;
    float var = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    if constexpr (kHasCh1) {
        const float d8 = r8 - m, d9 = r9 - m, d10 = r10 - m, d11 = r11 - m;
        const float d12 = r12 - m, d13 = r13 - m, d14 = r14 - m, d15 = r15 - m;
        var += d8 * d8 + d9 * d9 + d10 * d10 + d11 * d11 + d12 * d12 + d13 * d13 + d14 * d14 +
            d15 * d15;
    }
    const float rs = rsqrtf(detail::warp_sum(var) * kInvW + detail::kLnEps);
    if (lane == 0) {
        if (ln_mean_out != nullptr) {
            ln_mean_out[row] = m;
        }
        if (ln_rstd_out != nullptr) {
            ln_rstd_out[row] = rs;
        }
    }

    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;
    emit_ln_8<kFp8Out>(
        r0,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        r7,
        ln_gamma + col0,
        ln_beta + col0,
        m,
        rs,
        kFp8Out ? nullptr : (ln_out + row_off + static_cast<std::size_t>(col0)),
        kFp8Out ? (ln_fp8_out + row_off + static_cast<std::size_t>(col0)) : nullptr,
        inv_scale,
        local_max
    );
    if constexpr (kHasCh1) {
        emit_ln_8<kFp8Out>(
            r8,
            r9,
            r10,
            r11,
            r12,
            r13,
            r14,
            r15,
            ln_gamma + col1,
            ln_beta + col1,
            m,
            rs,
            kFp8Out ? nullptr : (ln_out + row_off + static_cast<std::size_t>(col1)),
            kFp8Out ? (ln_fp8_out + row_off + static_cast<std::size_t>(col1)) : nullptr,
            inv_scale,
            local_max
        );
    }
    if constexpr (kFp8Out) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0 && isfinite(local_max)) {
            const std::uint32_t u = __float_as_uint(local_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
}

__device__ __forceinline__ void accum_delta_chunk(
    const __nv_bfloat16* partial_in_p,
    const __nv_bfloat16* x_in_p,
    const __nv_bfloat16* x_mid_p,
    const __nv_bfloat16* ff2_p,
    const detail::Bf16x8& bias_v,
    __nv_bfloat16* partial_out_p
) {
    const detail::Bf16x8 xi = detail::load_bf16x8(x_in_p);
    const detail::Bf16x8 xm = detail::load_bf16x8(x_mid_p);
    const detail::Bf16x8 ff = detail::load_bf16x8(ff2_p);
    detail::Bf16x8 pin{};
    if (partial_in_p != nullptr) {
        pin = detail::load_bf16x8(partial_in_p);
    }

    const float2 xi0 = __bfloat1622float2(xi.v0), xm0 = __bfloat1622float2(xm.v0);
    const float2 xi1 = __bfloat1622float2(xi.v1), xm1 = __bfloat1622float2(xm.v1);
    const float2 xi2 = __bfloat1622float2(xi.v2), xm2 = __bfloat1622float2(xm.v2);
    const float2 xi3 = __bfloat1622float2(xi.v3), xm3 = __bfloat1622float2(xm.v3);
    const float2 ff0 = __bfloat1622float2(ff.v0), bt0 = __bfloat1622float2(bias_v.v0);
    const float2 ff1 = __bfloat1622float2(ff.v1), bt1 = __bfloat1622float2(bias_v.v1);
    const float2 ff2 = __bfloat1622float2(ff.v2), bt2 = __bfloat1622float2(bias_v.v2);
    const float2 ff3 = __bfloat1622float2(ff.v3), bt3 = __bfloat1622float2(bias_v.v3);

    float p0x = 0.0f, p0y = 0.0f, p1x = 0.0f, p1y = 0.0f;
    float p2x = 0.0f, p2y = 0.0f, p3x = 0.0f, p3y = 0.0f;
    if (partial_in_p != nullptr) {
        const float2 p0 = __bfloat1622float2(pin.v0);
        const float2 p1 = __bfloat1622float2(pin.v1);
        const float2 p2 = __bfloat1622float2(pin.v2);
        const float2 p3 = __bfloat1622float2(pin.v3);
        p0x = p0.x;
        p0y = p0.y;
        p1x = p1.x;
        p1y = p1.y;
        p2x = p2.x;
        p2y = p2.y;
        p3x = p3.x;
        p3y = p3.y;
    }

    detail::store_bf16x8(
        partial_out_p,
        p0x + (xm0.x - xi0.x) + ff0.x + bt0.x,
        p0y + (xm0.y - xi0.y) + ff0.y + bt0.y,
        p1x + (xm1.x - xi1.x) + ff1.x + bt1.x,
        p1y + (xm1.y - xi1.y) + ff1.y + bt1.y,
        p2x + (xm2.x - xi2.x) + ff2.x + bt2.x,
        p2y + (xm2.y - xi2.y) + ff2.y + bt2.y,
        p3x + (xm3.x - xi3.x) + ff3.x + bt3.x,
        p3y + (xm3.y - xi3.y) + ff3.y + bt3.y
    );
}

template <int kWidth>
__global__ __launch_bounds__(128) void accum_block_delta_bf16_vec8_kernel(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ x_mid,
    const __nv_bfloat16* __restrict__ ff2_out,
    const __nv_bfloat16* __restrict__ ff2_bias,
    __nv_bfloat16* partial_out,
    int rows
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr int kThreadsPerRow = kWidth / 8;
    constexpr int kRowsPerBlock = 128 / kThreadsPerRow;

    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + (tid / kThreadsPerRow);
    if (row >= rows) {
        return;
    }
    const int col = (tid % kThreadsPerRow) * 8;
    detail::Bf16x8 bv{};
    if (ff2_bias != nullptr) {
        bv = detail::load_bf16x8(ff2_bias + col);
    }
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
        static_cast<std::size_t>(col);
    accum_delta_chunk(
        (partial_in != nullptr) ? (partial_in + off) : nullptr,
        x_in + off,
        x_mid + off,
        ff2_out + off,
        bv,
        partial_out + off
    );
}

__global__ __launch_bounds__(256) void bf16_add_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    std::size_t numel_vec8
) {
    const std::size_t vec_idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (vec_idx >= numel_vec8) {
        return;
    }
    const std::size_t off = vec_idx * 8U;
    const detail::Bf16x8 dv = detail::load_bf16x8(dst + off);
    const detail::Bf16x8 sv = detail::load_bf16x8(src + off);
    const float2 d0 = __bfloat1622float2(dv.v0), s0 = __bfloat1622float2(sv.v0);
    const float2 d1 = __bfloat1622float2(dv.v1), s1 = __bfloat1622float2(sv.v1);
    const float2 d2 = __bfloat1622float2(dv.v2), s2 = __bfloat1622float2(sv.v2);
    const float2 d3 = __bfloat1622float2(dv.v3), s3 = __bfloat1622float2(sv.v3);
    detail::store_bf16x8(
        dst + off,
        d0.x + s0.x,
        d0.y + s0.y,
        d1.x + s1.x,
        d1.y + s1.y,
        d2.x + s2.x,
        d2.y + s2.y,
        d3.x + s3.x,
        d3.y + s3.y
    );
}

}  // namespace

namespace detail {

bool try_launch_accum_block_delta_bf16_wide(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* partial_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if ((width != 256 && width != 512) || !ptr_aligned16(partial_in) || !ptr_aligned16(x_in) ||
        !ptr_aligned16(x_mid) || !ptr_aligned16(ff2_out) || !ptr_aligned16(ff2_bias) ||
        !ptr_aligned16(partial_out)) {
        return false;
    }
    if (width == 512) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 1U) / 2U;
        accum_block_delta_bf16_vec8_kernel<512><<<blocks, 128U, 0U, stream>>>(
            partial_in,
            x_in,
            x_mid,
            ff2_out,
            ff2_bias,
            partial_out,
            rows
        );
    } else {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
        accum_block_delta_bf16_vec8_kernel<256><<<blocks, 128U, 0U, stream>>>(
            partial_in,
            x_in,
            x_mid,
            ff2_out,
            ff2_bias,
            partial_out,
            rows
        );
    }
    return true;
}

bool try_launch_bf16_add_inplace_vec8(
    __nv_bfloat16* dst_inout,
    const __nv_bfloat16* src,
    std::size_t numel,
    cudaStream_t stream
) {
    if ((numel % 8U) != 0U || !ptr_aligned16(dst_inout) || !ptr_aligned16(src)) {
        return false;
    }
    const std::size_t numel_vec8 = numel / 8U;
    const unsigned int blocks = static_cast<unsigned int>((numel_vec8 + 255U) / 256U);
    bf16_add_inplace_vec8_kernel<<<blocks, 256U, 0U, stream>>>(dst_inout, src, numel_vec8);
    return true;
}

}  // namespace detail

void launch_block_attnres_fwd_ln_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    __nv_bfloat16* res_out,
    float* alpha_out,
    float* rms_inv_out,
    const __nv_bfloat16* ln_gamma,
    const __nv_bfloat16* ln_beta,
    __nv_bfloat16* ln_out,
    std::uint8_t* ln_fp8_out,
    float* ln_mean_out,
    float* ln_rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
) {
    detail::validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    const bool fp8_out = (ln_fp8_out != nullptr);
    bool aligned = detail::ptr_aligned16(query) && detail::ptr_aligned16(res_out) &&
        detail::ptr_aligned16(ln_gamma) && detail::ptr_aligned16(ln_beta) &&
        detail::ptr_aligned16(ln_out) && detail::ptr_aligned8(ln_fp8_out);
    for (int i = 0; i < num_sources; ++i) {
        aligned = aligned && detail::ptr_aligned16(sources.ptr[i]);
    }
    if ((width == 256 || width == 512) && aligned) {
        const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
        auto run = [&](auto w_tag, auto n_tag, auto fp8_tag) {
            block_attnres_fwd_ln_bf16_w_kernel<w_tag.value, n_tag.value, fp8_tag.value>
                <<<blocks, 128U, 0U, stream>>>(
                    sources.ptr[0],
                    sources.ptr[1],
                    sources.ptr[2],
                    sources.ptr[3],
                    sources.ptr[4],
                    query,
                    res_out,
                    alpha_out,
                    rms_inv_out,
                    ln_gamma,
                    ln_beta,
                    ln_out,
                    ln_fp8_out,
                    ln_mean_out,
                    ln_rstd_out,
                    d_inv_scale,
                    d_amax_cur,
                    rows
                );
        };
        auto dispatch_n = [&](auto w_tag, auto fp8_tag) {
            switch (num_sources) {
                case 1:
                    run(w_tag, std::integral_constant<int, 1>{}, fp8_tag);
                    break;
                case 2:
                    run(w_tag, std::integral_constant<int, 2>{}, fp8_tag);
                    break;
                case 3:
                    run(w_tag, std::integral_constant<int, 3>{}, fp8_tag);
                    break;
                case 4:
                    run(w_tag, std::integral_constant<int, 4>{}, fp8_tag);
                    break;
                default:
                    run(w_tag, std::integral_constant<int, 5>{}, fp8_tag);
                    break;
            }
        };
        if (width == 512) {
            if (fp8_out) {
                dispatch_n(std::integral_constant<int, 512>{}, std::true_type{});
            } else {
                dispatch_n(std::integral_constant<int, 512>{}, std::false_type{});
            }
        } else {
            if (fp8_out) {
                dispatch_n(std::integral_constant<int, 256>{}, std::true_type{});
            } else {
                dispatch_n(std::integral_constant<int, 256>{}, std::false_type{});
            }
        }
        return;
    }

    __nv_bfloat16* tmp_res = res_out;
    if (tmp_res == nullptr) {
        if (fp8_out) {
            throw std::invalid_argument(
                "launch_block_attnres_fwd_ln_bf16 fallback requires res_out != nullptr for FP8"
            );
        }
        tmp_res = ln_out;
    }
    launch_block_attnres_fwd_bf16(
        sources,
        num_sources,
        query,
        tmp_res,
        alpha_out,
        rms_inv_out,
        rows,
        width,
        stream
    );
    if (fp8_out) {
        launch_ln_fwd_bf16_to_fp8_e4m3(
            tmp_res,
            ln_gamma,
            ln_beta,
            ln_fp8_out,
            ln_mean_out,
            ln_rstd_out,
            d_inv_scale,
            d_amax_cur,
            rows,
            width,
            stream
        );
    } else {
        launch_ln_fwd_bf16(
            tmp_res,
            ln_gamma,
            ln_beta,
            ln_out,
            ln_mean_out,
            ln_rstd_out,
            rows,
            width,
            stream
        );
    }
}

}  // namespace hydra3::kernels
