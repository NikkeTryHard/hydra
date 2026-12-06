#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/pdl.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

__device__ __forceinline__ __nv_bfloat162 delta_pair(
    __nv_bfloat162 xi,
    __nv_bfloat162 xm,
    __nv_bfloat162 ff,
    __nv_bfloat162 pin,
    float xi_sign,
    __nv_bfloat162 bt
) {
    const float2 xi_f = __bfloat1622float2(xi);
    const float2 xm_f = __bfloat1622float2(xm);
    const float2 ff_f = __bfloat1622float2(ff);
    const float2 p_f = __bfloat1622float2(pin);
    const float2 bt_f = __bfloat1622float2(bt);
    const float dx_x = fmaf(xi_sign, xi_f.x, xm_f.x);
    const float dx_y = fmaf(xi_sign, xi_f.y, xm_f.y);
    return __floats2bfloat162_rn(p_f.x + dx_x + ff_f.x + bt_f.x, p_f.y + dx_y + ff_f.y + bt_f.y);
}

__device__ __forceinline__ detail::Bf16x8 compute_delta_bf16x8_vals(
    const detail::Bf16x8& xi,
    const detail::Bf16x8& xm,
    const detail::Bf16x8& ff,
    const detail::Bf16x8& pin,
    float xi_sign,
    const detail::Bf16x8& bias_v
) {
    detail::Bf16x8 out{};
    out.v0 = delta_pair(xi.v0, xm.v0, ff.v0, pin.v0, xi_sign, bias_v.v0);
    out.v1 = delta_pair(xi.v1, xm.v1, ff.v1, pin.v1, xi_sign, bias_v.v1);
    out.v2 = delta_pair(xi.v2, xm.v2, ff.v2, pin.v2, xi_sign, bias_v.v2);
    out.v3 = delta_pair(xi.v3, xm.v3, ff.v3, pin.v3, xi_sign, bias_v.v3);
    return out;
}

template <int kWidth, std::size_t kSmemWords>
__device__ __forceinline__ detail::LaneBf16Vec<kWidth> compute_delta_lane(
    const __nv_bfloat16* partial_in_p,
    const __nv_bfloat16* x_in_p,
    const __nv_bfloat16* x_mid_p,
    const __nv_bfloat16* ff2_p,
    const std::uint32_t (&s_bias)[kSmemWords][32U],
    int lane,
    __nv_bfloat16* delta_dst_p
) {
    const float xi_sign = (x_in_p != nullptr) ? ((x_mid_p != nullptr) ? -1.0f : 1.0f) : 0.0f;
    detail::LaneBf16Vec<kWidth> xi{};
    detail::LaneBf16Vec<kWidth> xm{};
    if (x_in_p != nullptr) {
        xi = detail::load_lane_stream<kWidth>(x_in_p);
    }
    if (x_mid_p != nullptr) {
        xm = detail::load_lane_stream<kWidth>(x_mid_p);
    }
    const auto ff = detail::load_lane_stream<kWidth>(ff2_p);
    detail::LaneBf16Vec<kWidth> pin{};
    if (partial_in_p != nullptr) {
        pin = detail::load_lane_stream<kWidth>(partial_in_p);
    }

    detail::LaneBf16Vec<kWidth> out{};
    if constexpr (kWidth == 512) {
        out.lo = compute_delta_bf16x8_vals(
            xi.lo,
            xm.lo,
            ff.lo,
            pin.lo,
            xi_sign,
            detail::load_smem_bf16x8(s_bias, 0, lane)
        );
        out.hi = compute_delta_bf16x8_vals(
            xi.hi,
            xm.hi,
            ff.hi,
            pin.hi,
            xi_sign,
            detail::load_smem_bf16x8(s_bias, 4, lane)
        );
    } else {
        out = compute_delta_bf16x8_vals(
            xi,
            xm,
            ff,
            pin,
            xi_sign,
            detail::load_smem_bf16x8(s_bias, 0, lane)
        );
    }
    if (delta_dst_p != nullptr) {
        detail::store_lane_evict_last<kWidth>(delta_dst_p, out);
    }
    return out;
}

__device__ __forceinline__ float dot4_u2(float4 v, std::uint32_t u0, std::uint32_t u1, float acc) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    return fmaf(v.x, f0.x, fmaf(v.y, f0.y, fmaf(v.z, f1.x, fmaf(v.w, f1.y, acc))));
}

__device__ __forceinline__ void emit_delta_g1_gate_512_h8(
    float4 a,
    float4 b,
    float4 c,
    float4 d,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ b_gate,
    float* __restrict__ gate_probs_out,
    int row,
    int col,
    int lane
) {
#pragma unroll 1
    for (int h = 0; h < 8; ++h) {
        const auto* wp = reinterpret_cast<const uint4*>(
            w_gate + static_cast<std::size_t>(h) * 512U + static_cast<std::size_t>(col)
        );
        const uint4 w0 = __ldg(wp);
        const uint4 w1 = __ldg(wp + 1);
        float dot = dot4_u2(a, w0.x, w0.y, 0.0f);
        dot = dot4_u2(b, w0.z, w0.w, dot);
        dot = dot4_u2(c, w1.x, w1.y, dot);
        dot = detail::warp_sum(dot4_u2(d, w1.z, w1.w, dot));
        if (lane == 0) {
            const float bv = (b_gate != nullptr) ? __bfloat162float(__ldg(b_gate + h)) : 0.0f;
            gate_probs_out[static_cast<std::size_t>(row) * 8U + static_cast<std::size_t>(h)] =
                1.0f / (1.0f + expf(-(dot + bv)));
        }
    }
}

__global__ __launch_bounds__(128) void delta_g1_gate_probs_fallback_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ b_gate,
    float* __restrict__ gate_probs_out,
    int rows,
    int width,
    int heads
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }
    const __nv_bfloat16* xr =
        x_in + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* wr =
            w_gate + static_cast<std::size_t>(h) * static_cast<std::size_t>(width);
        float dot = 0.0f;
        for (int c = lane; c < width; c += 32) {
            dot = fmaf(__bfloat162float(xr[c]), __bfloat162float(wr[c]), dot);
        }
        dot = detail::warp_sum(dot);
        if (lane == 0) {
            const float b = (b_gate != nullptr) ? __bfloat162float(b_gate[h]) : 0.0f;
            gate_probs_out
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)] = 1.0f / (1.0f + expf(-(dot + b)));
        }
    }
}

template <int kWidth, int kN, bool kFp8Out, bool kEmitG1Gate = false>
__global__
__launch_bounds__(128, (kWidth == 512) ? 6 : 8) void block_attnres_delta_fwd_ln_bf16_w_kernel(
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    const __nv_bfloat16* __restrict__ s4,
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* __restrict__ ff2_out,
    const __nv_bfloat16* __restrict__ ff2_bias,
    __nv_bfloat16* delta_dst,
    const __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* res_out,
    float* __restrict__ alpha_out,
    float* __restrict__ rms_inv_out,
    const __nv_bfloat16* __restrict__ ln_gamma,
    const __nv_bfloat16* __restrict__ ln_beta,
    __nv_bfloat16* ln_out,
    std::uint8_t* __restrict__ ln_fp8_out,
    float* __restrict__ ln_mean_out,
    float* __restrict__ ln_rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    const __nv_bfloat16* __restrict__ g1_w_gate,
    const __nv_bfloat16* __restrict__ g1_b_gate,
    float* __restrict__ g1_gate_probs_out,
    int rows,
    int rows_per_warp
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kElemsPerLane = kWidth / 32;
    constexpr std::size_t kSmemWords = static_cast<std::size_t>(kWidth / 64);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * rows_per_warp) + warp * rows_per_warp;
    const int col = lane * kElemsPerLane;

    __shared__ std::uint32_t s_const[4U][kSmemWords][32U];
    __shared__ const __nv_bfloat16* s_ptrs[5U];
    __shared__ float s_rms_inv[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_alpha[4U][static_cast<std::size_t>(kN)];
    __shared__ float s_max[4U];

    if (tid == 0) {
        s_ptrs[0] = s0;
        s_ptrs[1] = s1;
        s_ptrs[2] = s2;
        s_ptrs[3] = s3;
        s_ptrs[4] = s4;
    }

    {
        const __nv_bfloat16* const src_ptr = (warp == 0) ? query
            : (warp == 1)                                ? ff2_bias
            : (warp == 2)                                ? ln_gamma
                                                         : ln_beta;
        const detail::Bf16x8 c0 =
            (src_ptr != nullptr) ? detail::load_bf16x8(src_ptr + col) : detail::Bf16x8{};
        detail::store_smem_bf16x8(s_const[warp], 0, lane, c0);
        if constexpr (kHasCh1) {
            const detail::Bf16x8 c1 =
                (src_ptr != nullptr) ? detail::load_bf16x8(src_ptr + col + 8) : detail::Bf16x8{};
            detail::store_smem_bf16x8(s_const[warp], 4, lane, c1);
        }
    }
    __syncthreads();
    if constexpr (kWidth == 512) {
        detail::pdl_wait();
    }

    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int r_off = 0; r_off < rows_per_warp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);

        const auto d_v = compute_delta_lane<kWidth>(
            (partial_in != nullptr) ? (partial_in + row_col) : nullptr,
            (x_in != nullptr) ? (x_in + row_col) : nullptr,
            (x_mid != nullptr) ? (x_mid + row_col) : nullptr,
            ff2_out + row_col,
            s_const[1],
            lane,
            (delta_dst != nullptr) ? (delta_dst + row_col) : nullptr
        );

        float r0, r1, r2, r3, r4, r5, r6, r7;
        float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
        float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;

        if constexpr (kN == 1) {
            if constexpr (kHasCh1) {
                detail::bf16x8_to_f8(d_v.lo, r0, r1, r2, r3, r4, r5, r6, r7);
                detail::bf16x8_to_f8(d_v.hi, r8, r9, r10, r11, r12, r13, r14, r15);
            } else {
                detail::bf16x8_to_f8(d_v, r0, r1, r2, r3, r4, r5, r6, r7);
            }
            if (rms_inv_out != nullptr) {
                float sq_sum =
                    r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
                if constexpr (kHasCh1) {
                    sq_sum += r8 * r8 + r9 * r9 + r10 * r10 + r11 * r11 + r12 * r12 + r13 * r13 +
                        r14 * r14 + r15 * r15;
                }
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
            detail::LaneBf16Vec<kWidth> v_reg0{};

            auto eval_src = [&](int k, const detail::LaneBf16Vec<kWidth>& v) {
                float sq_sum = 0.0f;
                float qdot = 0.0f;
                detail::score_lane_vec<kWidth>(v, s_const[0], lane, sq_sum, qdot);
                sq_sum = detail::warp_sum(sq_sum);
                qdot = detail::warp_sum(qdot);
                if (lane == 0) {
                    const float r_k = rsqrtf(sq_sum * kInvW + detail::kLnEps);
                    s_rms_inv[warp][k] = r_k;
                    s_alpha[warp][k] = qdot * r_k;
                }
            };

            if constexpr (kN == 3) {
#pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                    eval_src(k, vk);
                }
            } else {
                v_reg0 = detail::load_lane_evict_last<kWidth>(s0 + row_col);
                eval_src(0, v_reg0);
                if constexpr (kN >= 4) {
#pragma unroll 1
                    for (int k = 1; k < kN - 1; ++k) {
                        const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                        eval_src(k, vk);
                    }
                }
            }
            eval_src(kN - 1, d_v);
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

            r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 0.0f;
            if constexpr (kN == 3) {
#pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                    detail::fma_lane_vec<kWidth>(
                        vk,
                        s_alpha[warp][k],
                        r0,
                        r1,
                        r2,
                        r3,
                        r4,
                        r5,
                        r6,
                        r7,
                        r8,
                        r9,
                        r10,
                        r11,
                        r12,
                        r13,
                        r14,
                        r15
                    );
                }
            } else {
                detail::fma_lane_vec<kWidth>(
                    v_reg0,
                    s_alpha[warp][0],
                    r0,
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    r6,
                    r7,
                    r8,
                    r9,
                    r10,
                    r11,
                    r12,
                    r13,
                    r14,
                    r15
                );
                if constexpr (kN >= 4) {
#pragma unroll 1
                    for (int k = 1; k < kN - 1; ++k) {
                        const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                        detail::fma_lane_vec<kWidth>(
                            vk,
                            s_alpha[warp][k],
                            r0,
                            r1,
                            r2,
                            r3,
                            r4,
                            r5,
                            r6,
                            r7,
                            r8,
                            r9,
                            r10,
                            r11,
                            r12,
                            r13,
                            r14,
                            r15
                        );
                    }
                }
            }
            detail::fma_lane_vec<kWidth>(
                d_v,
                s_alpha[warp][kN - 1],
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                r15
            );
        }

        detail::round_bf16_lane<kWidth>(
            r0,
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            r7,
            r8,
            r9,
            r10,
            r11,
            r12,
            r13,
            r14,
            r15,
            (res_out != nullptr) ? (res_out + row_col) : nullptr
        );

        float sum = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7;
        if constexpr (kHasCh1) {
            sum += r8 + r9 + r10 + r11 + r12 + r13 + r14 + r15;
        }
        const float m = detail::warp_sum(sum) * kInvW;

        const float e0 = r0 - m, e1 = r1 - m, e2 = r2 - m, e3 = r3 - m;
        const float e4 = r4 - m, e5 = r5 - m, e6 = r6 - m, e7 = r7 - m;
        float var = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7;
        if constexpr (kHasCh1) {
            const float e8 = r8 - m, e9 = r9 - m, e10 = r10 - m, e11 = r11 - m;
            const float e12 = r12 - m, e13 = r13 - m, e14 = r14 - m, e15 = r15 - m;
            var += e8 * e8 + e9 * e9 + e10 * e10 + e11 * e11 + e12 * e12 + e13 * e13 + e14 * e14 +
                e15 * e15;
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

        if constexpr (kHasCh1) {
            if (r_off + 1 == rows_per_warp || row + 1 >= rows) {
                detail::pdl_trigger();
            }
            detail::emit_ln_16_vecs<kFp8Out>(
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                r15,
                detail::load_smem_bf16x8(s_const[2], 0, lane),
                detail::load_smem_bf16x8(s_const[3], 0, lane),
                detail::load_smem_bf16x8(s_const[2], 4, lane),
                detail::load_smem_bf16x8(s_const[3], 4, lane),
                m,
                rs,
                kFp8Out ? nullptr : (ln_out + row_col),
                kFp8Out ? (ln_fp8_out + row_col) : nullptr,
                inv_scale,
                local_max
            );
            if constexpr (kEmitG1Gate) {
                emit_delta_g1_gate_512_h8(
                    make_float4(r0, r1, r2, r3),
                    make_float4(r4, r5, r6, r7),
                    make_float4(r8, r9, r10, r11),
                    make_float4(r12, r13, r14, r15),
                    g1_w_gate,
                    g1_b_gate,
                    g1_gate_probs_out,
                    row,
                    col,
                    lane
                );
            }
        } else {
            detail::emit_ln_8_vecs<kFp8Out>(
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                detail::load_smem_bf16x8(s_const[2], 0, lane),
                detail::load_smem_bf16x8(s_const[3], 0, lane),
                m,
                rs,
                kFp8Out ? nullptr : (ln_out + row_col),
                kFp8Out ? (ln_fp8_out + row_col) : nullptr,
                inv_scale,
                local_max
            );
        }
    }

    if constexpr (kFp8Out) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0 && d_amax_cur != nullptr) {
            const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cta_max)) {
                const std::uint32_t u = __float_as_uint(cta_max);
                if (u > *d_amax_cur) {
                    atomicMax(d_amax_cur, u);
                }
            }
        }
    }
}

void ensure_attnres_delta_fwd_ln_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || detail::attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        auto set_n = [](auto w_tag, auto fp8_tag, auto g1_tag) {
            auto reg = [](const void* fn) {
                detail::set_preferred_smem_carveout(fn, 25);
            };
            reg(reinterpret_cast<const void*>(block_attnres_delta_fwd_ln_bf16_w_kernel<
                                              w_tag.value,
                                              3,
                                              fp8_tag.value,
                                              g1_tag.value>));
            reg(reinterpret_cast<const void*>(block_attnres_delta_fwd_ln_bf16_w_kernel<
                                              w_tag.value,
                                              4,
                                              fp8_tag.value,
                                              g1_tag.value>));
            reg(reinterpret_cast<const void*>(block_attnres_delta_fwd_ln_bf16_w_kernel<
                                              w_tag.value,
                                              5,
                                              fp8_tag.value,
                                              g1_tag.value>));
        };
        set_n(std::integral_constant<int, 512>{}, std::false_type{}, std::false_type{});
        set_n(std::integral_constant<int, 512>{}, std::true_type{}, std::false_type{});
        set_n(std::integral_constant<int, 512>{}, std::false_type{}, std::true_type{});
        set_n(std::integral_constant<int, 512>{}, std::true_type{}, std::true_type{});
        set_n(std::integral_constant<int, 256>{}, std::false_type{}, std::false_type{});
        set_n(std::integral_constant<int, 256>{}, std::true_type{}, std::false_type{});
        configured.store(true, std::memory_order_release);
    });
}

}  // namespace

void launch_block_attnres_delta_fwd_ln_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* delta_dst,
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
    cudaStream_t stream,
    const __nv_bfloat16* g1_w_gate,
    const __nv_bfloat16* g1_b_gate,
    float* g1_gate_probs_out,
    int g1_heads
) {
    detail::validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    const bool want_g1 = (g1_gate_probs_out != nullptr);
    if (want_g1 && (g1_w_gate == nullptr || g1_heads <= 0)) {
        throw std::invalid_argument(
            "launch_block_attnres_delta_fwd_ln_bf16 g1_gate_probs_out requires g1_w_gate and "
            "g1_heads > 0"
        );
    }
    const bool fp8_out = (ln_fp8_out != nullptr);
    const bool fuse_g1_w512 =
        want_g1 && (width == 512) && (g1_heads == 8) && detail::ptr_aligned16(g1_w_gate);
    bool aligned = detail::ptr_aligned_2d(partial_in, width) &&
        detail::ptr_aligned_2d(x_in, width) && detail::ptr_aligned_2d(x_mid, width) &&
        detail::ptr_aligned_2d(ff2_out, width) && detail::ptr_aligned16(ff2_bias) &&
        detail::ptr_aligned_2d(delta_dst, width) && detail::ptr_aligned16(query) &&
        detail::ptr_aligned_2d(res_out, width) && detail::ptr_aligned16(ln_gamma) &&
        detail::ptr_aligned16(ln_beta) && detail::ptr_aligned_2d(ln_out, width) &&
        detail::ptr_aligned_fp8(ln_fp8_out, width);
    for (int i = 0; i < num_sources - 1; ++i) {
        aligned = aligned && detail::ptr_aligned_2d(sources.ptr[i], width);
    }
    const bool delta_is_last_src =
        (delta_dst == nullptr) || (sources.ptr[num_sources - 1] == delta_dst);
    if ((width == 256 || width == 512) && aligned && delta_is_last_src &&
        (!want_g1 || fuse_g1_w512 || res_out != nullptr)) {
        ensure_attnres_delta_fwd_ln_carveout(stream);
        const int rpw = (rows >= 19968) ? 2 : 1;
        const unsigned int rows_per_cta = static_cast<unsigned int>(4 * rpw);
        const unsigned int blocks =
            (static_cast<unsigned int>(rows) + rows_per_cta - 1U) / rows_per_cta;
        auto run = [&](auto w_tag, auto n_tag, auto fp8_tag, auto g1_tag) {
            detail::launch_kernel_pdl_if<w_tag.value == 512>(
                blocks,
                128U,
                0U,
                stream,
                block_attnres_delta_fwd_ln_bf16_w_kernel<
                    w_tag.value,
                    n_tag.value,
                    fp8_tag.value,
                    g1_tag.value>,
                sources.ptr[0],
                sources.ptr[1],
                sources.ptr[2],
                sources.ptr[3],
                sources.ptr[4],
                partial_in,
                x_in,
                x_mid,
                ff2_out,
                ff2_bias,
                delta_dst,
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
                g1_tag.value ? g1_w_gate : nullptr,
                g1_tag.value ? g1_b_gate : nullptr,
                g1_tag.value ? g1_gate_probs_out : nullptr,
                rows,
                rpw
            );
        };
        auto dispatch_bool = [](bool v, auto&& fn) {
            if (v) {
                fn(std::true_type{});
            } else {
                fn(std::false_type{});
            }
        };
        auto dispatch_n = [&](auto w_tag, auto fp8_tag, auto g1_tag) {
            switch (num_sources) {
                case 1:
                    run(w_tag, std::integral_constant<int, 1>{}, fp8_tag, g1_tag);
                    break;
                case 2:
                    run(w_tag, std::integral_constant<int, 2>{}, fp8_tag, g1_tag);
                    break;
                case 3:
                    run(w_tag, std::integral_constant<int, 3>{}, fp8_tag, g1_tag);
                    break;
                case 4:
                    run(w_tag, std::integral_constant<int, 4>{}, fp8_tag, g1_tag);
                    break;
                default:
                    run(w_tag, std::integral_constant<int, 5>{}, fp8_tag, g1_tag);
                    break;
            }
        };
        if (width == 512) {
            dispatch_bool(fp8_out, [&](auto fp8_tag) {
                dispatch_bool(fuse_g1_w512, [&](auto g1_tag) {
                    dispatch_n(std::integral_constant<int, 512>{}, fp8_tag, g1_tag);
                });
            });
        } else {
            dispatch_bool(fp8_out, [&](auto fp8_tag) {
                dispatch_n(std::integral_constant<int, 256>{}, fp8_tag, std::false_type{});
            });
        }
        if (want_g1 && !fuse_g1_w512) {
            const unsigned int g_blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
            delta_g1_gate_probs_fallback_kernel<<<g_blocks, 128U, 0U, stream>>>(
                res_out,
                g1_w_gate,
                g1_b_gate,
                g1_gate_probs_out,
                rows,
                width,
                g1_heads
            );
        }
        return;
    }

    if (delta_dst == nullptr || x_in == nullptr || x_mid == nullptr) {
        throw std::invalid_argument(
            "launch_block_attnres_delta_fwd_ln_bf16 fallback requires non-null delta_dst, x_in, "
            "x_mid"
        );
    }
    launch_accum_block_delta_bf16(
        partial_in,
        x_in,
        x_mid,
        ff2_out,
        ff2_bias,
        delta_dst,
        rows,
        width,
        stream
    );
    launch_block_attnres_fwd_ln_bf16(
        sources,
        num_sources,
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
        rows,
        width,
        stream,
        g1_w_gate,
        g1_b_gate,
        g1_gate_probs_out,
        g1_heads
    );
}

void launch_ln_bwd_norm_out_final_attnres_bwd_bf16(
    const __nv_bfloat16* d_encoded,
    const __nv_bfloat16* norm_out_gamma,
    const float* norm_out_mean,
    const float* norm_out_rstd,
    float* d_norm_out_gamma_f32,
    float* d_norm_out_beta_f32,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2,
    float* next_bgrad_f32,
    const float* next_d_inv_scale,
    std::uint32_t* next_d_amax_cur
) {
    launch_ln_bwd_attnres_bwd_bf16(
        d_encoded,
        nullptr,
        norm_out_gamma,
        norm_out_mean,
        norm_out_rstd,
        d_norm_out_gamma_f32,
        d_norm_out_beta_f32,
        nullptr,
        nullptr,
        0,
        sources,
        num_sources,
        query,
        alpha,
        rms_inv,
        d_sources_bf16,
        d_query_f32,
        rows,
        width,
        true,
        stream,
        next_fp8_e5m2,
        next_bgrad_f32,
        next_d_inv_scale,
        next_d_amax_cur
    );
}

}  // namespace hydra3::kernels
