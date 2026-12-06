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
#include "detail/v7_common.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

__device__ __forceinline__ float dot4_u2(float4 v, std::uint32_t u0, std::uint32_t u1, float acc) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    return fmaf(v.x, f0.x, fmaf(v.y, f0.y, fmaf(v.z, f1.x, fmaf(v.w, f1.y, acc))));
}

__device__ __forceinline__ void emit_g1_gate_512_h8(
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

__global__ __launch_bounds__(128) void g1_gate_probs_only_bf16_kernel(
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
__launch_bounds__(128, (kWidth == 512) ? ((kN <= 2 && !kEmitG1Gate) ? 8 : 6) : 8) void block_attnres_fwd_ln_bf16_w_kernel(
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

    __shared__ std::uint32_t s_const[3U][kSmemWords][32U];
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

    if (warp < 3) {
        const __nv_bfloat16* const src_ptr =
            (warp == 0) ? query : ((warp == 1) ? ln_gamma : ln_beta);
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

        float r0, r1, r2, r3, r4, r5, r6, r7;
        float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
        float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;

        if constexpr (kN == 1) {
            const auto v = detail::load_lane_evict_last<kWidth>(s0 + row_col);
            if constexpr (kHasCh1) {
                detail::bf16x8_to_f8(v.lo, r0, r1, r2, r3, r4, r5, r6, r7);
                detail::bf16x8_to_f8(v.hi, r8, r9, r10, r11, r12, r13, r14, r15);
            } else {
                detail::bf16x8_to_f8(v, r0, r1, r2, r3, r4, r5, r6, r7);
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
            detail::LaneBf16Vec<kWidth> v_reg1{};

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

            v_reg0 = detail::load_lane_evict_last<kWidth>(s0 + row_col);
            eval_src(0, v_reg0);
            v_reg1 = detail::load_lane_evict_last<kWidth>(s1 + row_col);
            eval_src(1, v_reg1);
            if constexpr (kN >= 3) {
#pragma unroll 1
                for (int k = 2; k < kN; ++k) {
                    const auto vk = detail::load_lane_evict_last<kWidth>(s_ptrs[k] + row_col);
                    eval_src(k, vk);
                }
            }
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

            r0 = 0.0f;
            r1 = 0.0f;
            r2 = 0.0f;
            r3 = 0.0f;
            r4 = 0.0f;
            r5 = 0.0f;
            r6 = 0.0f;
            r7 = 0.0f;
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
            detail::fma_lane_vec<kWidth>(
                v_reg1,
                s_alpha[warp][1],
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
            if constexpr (kN >= 3) {
#pragma unroll 1
                for (int k = 2; k < kN; ++k) {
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

        if constexpr (kHasCh1) {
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
                detail::load_smem_bf16x8(s_const[1], 0, lane),
                detail::load_smem_bf16x8(s_const[2], 0, lane),
                detail::load_smem_bf16x8(s_const[1], 4, lane),
                detail::load_smem_bf16x8(s_const[2], 4, lane),
                m,
                rs,
                kFp8Out ? nullptr : (ln_out + row_col),
                kFp8Out ? (ln_fp8_out + row_col) : nullptr,
                inv_scale,
                local_max
            );
            if constexpr (kEmitG1Gate) {
                emit_g1_gate_512_h8(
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
                detail::load_smem_bf16x8(s_const[1], 0, lane),
                detail::load_smem_bf16x8(s_const[2], 0, lane),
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

void ensure_attnres_fwd_ln_carveout(cudaStream_t stream) noexcept {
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
            reg(reinterpret_cast<const void*>(
                block_attnres_fwd_ln_bf16_w_kernel<w_tag.value, 3, fp8_tag.value, g1_tag.value>
            ));
            reg(reinterpret_cast<const void*>(
                block_attnres_fwd_ln_bf16_w_kernel<w_tag.value, 4, fp8_tag.value, g1_tag.value>
            ));
            reg(reinterpret_cast<const void*>(
                block_attnres_fwd_ln_bf16_w_kernel<w_tag.value, 5, fp8_tag.value, g1_tag.value>
            ));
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
            "launch_block_attnres_fwd_ln_bf16 g1_gate_probs_out requires g1_w_gate and g1_heads > 0"
        );
    }
    const bool fp8_out = (ln_fp8_out != nullptr);
    const bool fuse_g1_w512 =
        want_g1 && (width == 512) && (g1_heads == 8) && detail::ptr_aligned16(g1_w_gate);
    bool aligned = detail::ptr_aligned16(query) && detail::ptr_aligned_2d(res_out, width) &&
        detail::ptr_aligned16(ln_gamma) && detail::ptr_aligned16(ln_beta) &&
        detail::ptr_aligned_2d(ln_out, width) && detail::ptr_aligned_fp8(ln_fp8_out, width);
    for (int i = 0; i < num_sources; ++i) {
        aligned = aligned && detail::ptr_aligned_2d(sources.ptr[i], width);
    }
    if ((width == 256 || width == 512) && aligned &&
        (!want_g1 || fuse_g1_w512 || res_out != nullptr)) {
        ensure_attnres_fwd_ln_carveout(stream);
        const int rpw = (rows >= 19968) ? 2 : 1;
        const unsigned int rows_per_cta = static_cast<unsigned int>(4 * rpw);
        const unsigned int blocks =
            (static_cast<unsigned int>(rows) + rows_per_cta - 1U) / rows_per_cta;
        auto run = [&](auto w_tag, auto n_tag, auto fp8_tag, auto g1_tag) {
            block_attnres_fwd_ln_bf16_w_kernel<
                w_tag.value,
                n_tag.value,
                fp8_tag.value,
                g1_tag.value><<<blocks, 128U, 0U, stream>>>(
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
            g1_gate_probs_only_bf16_kernel<<<g_blocks, 128U, 0U, stream>>>(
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

    __nv_bfloat16* tmp_res = res_out;
    if (tmp_res == nullptr) {
        if (fp8_out || want_g1) {
            throw std::invalid_argument(
                "launch_block_attnres_fwd_ln_bf16 fallback requires res_out != nullptr for FP8/G1"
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
    if (want_g1) {
        const unsigned int g_blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
        g1_gate_probs_only_bf16_kernel<<<g_blocks, 128U, 0U, stream>>>(
            tmp_res,
            g1_w_gate,
            g1_b_gate,
            g1_gate_probs_out,
            rows,
            width,
            g1_heads
        );
    }
}

}  // namespace hydra3::kernels
