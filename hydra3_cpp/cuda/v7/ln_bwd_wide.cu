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
#include "hydra3/kernels/g4/v7_ln_g4.cuh"
#include "hydra3/kernels/layernorm.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

namespace {

struct LnBwdWArgs {
    const __nv_bfloat16* dy;
    const __nv_bfloat16* x;
    const __nv_bfloat16* gamma;
    const float* mean;
    const float* rstd;
    __nv_bfloat16* dx_or_dln;
    const __nv_bfloat16* dual_res_in;
    __nv_bfloat16* dual_res_out;
    float* dgamma_f32;
    float* dbeta_f32;
    float* dx_bias_grad_f32;
    std::uint8_t* dx_fp8;
    const float* d_inv_scale;
    std::uint32_t* d_amax_cur;
    const float* gate_dz;
    const __nv_bfloat16* w_gate;
    int rows;
    int heads;
};

template <bool kActive>
struct SmemGateDz {
    float dz[4U][8U];
};

template <>
struct SmemGateDz<false> {
    float dummy;
};

template <std::size_t kN>
struct RegAcc {
    float v[kN]{};
};

__device__ __forceinline__ detail::Bf16x8 ldg_bf16x8(const __nv_bfloat16* p) {
    return detail::unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(p)));
}

template <int kWidth, int kChunk, typename Vec>
__device__ __forceinline__ auto& lane_half(Vec& v) {
    if constexpr (kWidth == 256) {
        return v;
    } else if constexpr (kChunk == 0) {
        return v.lo;
    } else {
        return v.hi;
    }
}

template <int kWidth>
constexpr int ln_bwd_min_blocks() noexcept {
    return (kWidth == 512) ? 4 : 6;
}

// 32-thread warp-per-row LayerNorm backward (128T = 4 rows/CTA): zero barriers
// and zero SMEM RMW inside the persistent row loop. At W=512 (32B-aligned 2D
// tensors, 16B-aligned 1D params), emits sm_120a LDG.E.NA.EFL2.256 /
// STG.E.NA.EFL2.256 / LDG.E.ELL2.256 / STG.E.EF.128 with register dg/db/bg.
template <
    int kWidth,
    bool kAddDx,
    bool kHasBiasGrad,
    bool kHasFp8,
    bool kDualAttnRes,
    bool kHasDualResOut,
    bool kFuseGateDx,
    int kFixedHeads = 0>
__global__ __launch_bounds__(128, ln_bwd_min_blocks<kWidth>()) void ln_bwd_bf16_w_kernel(
    LnBwdWArgs a
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr int kChunks = kHasCh1 ? 2 : 1;
    constexpr int kElems = kWidth / 32;
    constexpr std::size_t kSmemRows = static_cast<std::size_t>(kElems);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);
    constexpr bool kDualNeedsRes = kDualAttnRes && (kHasDualResOut || kHasBiasGrad || kHasFp8);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane * kElems;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    __shared__ float s_ep[4U][kSmemRows][33U];
    __shared__ SmemGateDz<kFuseGateDx> s_dz;
    __shared__ float s_max[4U];

    RegAcc<kSmemRows> dg{};
    RegAcc<kSmemRows> db{};
    [[maybe_unused]] RegAcc<kHasBiasGrad ? kSmemRows : 1U> bg{};

    const float inv_scale = kHasFp8 ? *a.d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows; row += row_stride) {
        const std::size_t row_col =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
            static_cast<std::size_t>(col);
        const float m = a.mean[row];
        const float rs = a.rstd[row];
        if constexpr (kFuseGateDx) {
            const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : a.heads;
            if (lane < h_cnt) {
                s_dz.dz[warp][lane] =
                    a.gate_dz
                        [static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads) +
                         static_cast<std::size_t>(lane)];
            }
            __syncwarp();
        }

        const auto xv = detail::load_lane_stream<kWidth>(a.x + row_col);
        const auto yv = detail::load_lane_stream<kWidth>(a.dy + row_col);

        float s1 = 0.0f;
        float s2 = 0.0f;
        detail::unroll_k<0, kChunks>([&](auto ch) {
            const auto& xh = lane_half<kWidth, ch.value>(xv);
            const auto& yh = lane_half<kWidth, ch.value>(yv);
            const detail::Bf16x8 gh = ldg_bf16x8(a.gamma + col + ch.value * 8);
            auto step = [&](auto o_tag, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
                constexpr int kIdx = ch.value * 8 + decltype(o_tag)::value;
                const float2 xf = __bfloat1622float2(x2);
                const float2 yf = __bfloat1622float2(y2);
                const float2 gf = __bfloat1622float2(g2);
                const float x0 = (xf.x - m) * rs;
                const float x1 = (xf.y - m) * rs;
                const float d0 = yf.x * gf.x;
                const float d1 = yf.y * gf.y;
                s1 += d0 + d1;
                s2 += d0 * x0 + d1 * x1;
                dg.v[kIdx] = fmaf(yf.x, x0, dg.v[kIdx]);
                dg.v[kIdx + 1] = fmaf(yf.y, x1, dg.v[kIdx + 1]);
                db.v[kIdx] += yf.x;
                db.v[kIdx + 1] += yf.y;
            };
            step(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0);
            step(std::integral_constant<int, 2>{}, xh.v1, yh.v1, gh.v1);
            step(std::integral_constant<int, 4>{}, xh.v2, yh.v2, gh.v2);
            step(std::integral_constant<int, 6>{}, xh.v3, yh.v3, gh.v3);
        });
        s1 = detail::warp_sum(s1) * kInvW;
        s2 = detail::warp_sum(s2) * kInvW;

        if constexpr (kDualAttnRes) {
            [[maybe_unused]] detail::LaneBf16Vec<kWidth> rv{};
            if constexpr (kDualNeedsRes) {
                rv = detail::load_lane_evict_last<kWidth>(a.dual_res_in + row_col);
            }
            detail::LaneBf16Vec<kWidth> out_dln{};
            [[maybe_unused]] detail::LaneBf16Vec<kWidth> out_u{};
            [[maybe_unused]] uint2 fp8_v[kChunks]{};
            detail::unroll_k<0, kChunks>([&](auto ch) {
                const auto& xh = lane_half<kWidth, ch.value>(xv);
                const auto& yh = lane_half<kWidth, ch.value>(yv);
                [[maybe_unused]] const auto& rh = lane_half<kWidth, ch.value>(rv);
                const detail::Bf16x8 gh = ldg_bf16x8(a.gamma + col + ch.value * 8);
                auto& od = lane_half<kWidth, ch.value>(out_dln);
                [[maybe_unused]] auto& ou = lane_half<kWidth, ch.value>(out_u);
                [[maybe_unused]] std::uint16_t p[4]{};
                auto step = [&](auto i_tag,
                                __nv_bfloat162 x2,
                                __nv_bfloat162 y2,
                                __nv_bfloat162 g2,
                                [[maybe_unused]] __nv_bfloat162 r2,
                                __nv_bfloat162& dln_o,
                                [[maybe_unused]] __nv_bfloat162& u_o) {
                    [[maybe_unused]] constexpr int kI = decltype(i_tag)::value;
                    const float2 xf = __bfloat1622float2(x2);
                    const float2 yf = __bfloat1622float2(y2);
                    const float2 gf = __bfloat1622float2(g2);
                    const float v0 = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                    const float v1 = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                    dln_o = __floats2bfloat162_rn(v0, v1);
                    if constexpr (kDualNeedsRes) {
                        const float2 rf = __bfloat1622float2(r2);
                        const float u0 = rf.x + v0;
                        const float u1 = rf.y + v1;
                        if constexpr (kHasDualResOut) {
                            u_o = __floats2bfloat162_rn(u0, u1);
                        }
                        if constexpr (kHasBiasGrad) {
                            constexpr int kIdx = ch.value * 8 + 2 * kI;
                            bg.v[kIdx] += u0;
                            bg.v[kIdx + 1] += u1;
                        }
                        if constexpr (kHasFp8) {
                            p[kI] =
                                __nv_fp8x2_e5m2(make_float2(u0 * inv_scale, u1 * inv_scale)).__x;
                            local_max = fmaxf(local_max, fmaxf(fabsf(u0), fabsf(u1)));
                        }
                    }
                };
                step(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0, rh.v0, od.v0, ou.v0);
                step(std::integral_constant<int, 1>{}, xh.v1, yh.v1, gh.v1, rh.v1, od.v1, ou.v1);
                step(std::integral_constant<int, 2>{}, xh.v2, yh.v2, gh.v2, rh.v2, od.v2, ou.v2);
                step(std::integral_constant<int, 3>{}, xh.v3, yh.v3, gh.v3, rh.v3, od.v3, ou.v3);
                if constexpr (kHasFp8) {
                    fp8_v[ch.value] = make_uint2(
                        static_cast<std::uint32_t>(p[0]) |
                            (static_cast<std::uint32_t>(p[1]) << 16U),
                        static_cast<std::uint32_t>(p[2]) | (static_cast<std::uint32_t>(p[3]) << 16U)
                    );
                }
            });
            detail::store_lane_stream<kWidth>(a.dx_or_dln + row_col, out_dln);
            if constexpr (kHasDualResOut) {
                detail::store_lane_stream<kWidth>(a.dual_res_out + row_col, out_u);
            }
            if constexpr (kHasFp8) {
                if constexpr (kHasCh1) {
                    detail::store_fp8x16_stream(a.dx_fp8 + row_col, fp8_v[0], fp8_v[1]);
                } else {
                    detail::store_fp8x8_stream(a.dx_fp8 + row_col, fp8_v[0]);
                }
            }
        } else {
            [[maybe_unused]] detail::LaneBf16Vec<kWidth> pv{};
            if constexpr (kAddDx) {
                pv = detail::load_lane_stream<kWidth>(a.dx_or_dln + row_col);
            }
            detail::LaneBf16Vec<kWidth> out{};
            [[maybe_unused]] uint2 fp8_v[kChunks]{};
            detail::unroll_k<0, kChunks>([&](auto ch) {
                const auto& xh = lane_half<kWidth, ch.value>(xv);
                const auto& yh = lane_half<kWidth, ch.value>(yv);
                const detail::Bf16x8 gh = ldg_bf16x8(a.gamma + col + ch.value * 8);
                [[maybe_unused]] const auto& ph = lane_half<kWidth, ch.value>(pv);
                auto& ob = lane_half<kWidth, ch.value>(out);
                if constexpr (kFuseGateDx) {
                    float v[8];
                    auto comp = [&](int o,
                                    __nv_bfloat162 x2,
                                    __nv_bfloat162 y2,
                                    __nv_bfloat162 g2,
                                    __nv_bfloat162 p2) {
                        const float2 xf = __bfloat1622float2(x2);
                        const float2 yf = __bfloat1622float2(y2);
                        const float2 gf = __bfloat1622float2(g2);
                        v[o] = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                        v[o + 1] = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                        if constexpr (kAddDx) {
                            const float2 pf = __bfloat1622float2(p2);
                            v[o] += pf.x;
                            v[o + 1] += pf.y;
                        }
                    };
                    comp(0, xh.v0, yh.v0, gh.v0, ph.v0);
                    comp(2, xh.v1, yh.v1, gh.v1, ph.v1);
                    comp(4, xh.v2, yh.v2, gh.v2, ph.v2);
                    comp(6, xh.v3, yh.v3, gh.v3, ph.v3);
                    const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : a.heads;
#pragma unroll 1
                    for (int h = 0; h < h_cnt; ++h) {
                        const std::size_t wo =
                            static_cast<std::size_t>(h) * static_cast<std::size_t>(kWidth) +
                            static_cast<std::size_t>(col + ch.value * 8);
                        detail::fma8_from_bf16(
                            ldg_bf16x8(a.w_gate + wo),
                            s_dz.dz[warp][h],
                            v[0],
                            v[1],
                            v[2],
                            v[3],
                            v[4],
                            v[5],
                            v[6],
                            v[7]
                        );
                    }
                    ob.v0 = __floats2bfloat162_rn(v[0], v[1]);
                    ob.v1 = __floats2bfloat162_rn(v[2], v[3]);
                    ob.v2 = __floats2bfloat162_rn(v[4], v[5]);
                    ob.v3 = __floats2bfloat162_rn(v[6], v[7]);
                } else {
                    [[maybe_unused]] std::uint16_t p[4]{};
                    auto step = [&](auto i_tag,
                                    __nv_bfloat162 x2,
                                    __nv_bfloat162 y2,
                                    __nv_bfloat162 g2,
                                    [[maybe_unused]] __nv_bfloat162 p2) {
                        [[maybe_unused]] constexpr int kI = decltype(i_tag)::value;
                        const float2 xf = __bfloat1622float2(x2);
                        const float2 yf = __bfloat1622float2(y2);
                        const float2 gf = __bfloat1622float2(g2);
                        float v0 = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                        float v1 = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                        if constexpr (kAddDx) {
                            const float2 pf = __bfloat1622float2(p2);
                            v0 += pf.x;
                            v1 += pf.y;
                        }
                        if constexpr (kHasBiasGrad) {
                            constexpr int kIdx = ch.value * 8 + 2 * kI;
                            bg.v[kIdx] += v0;
                            bg.v[kIdx + 1] += v1;
                        }
                        if constexpr (kHasFp8) {
                            p[kI] =
                                __nv_fp8x2_e5m2(make_float2(v0 * inv_scale, v1 * inv_scale)).__x;
                            local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
                        }
                        return __floats2bfloat162_rn(v0, v1);
                    };
                    ob.v0 = step(std::integral_constant<int, 0>{}, xh.v0, yh.v0, gh.v0, ph.v0);
                    ob.v1 = step(std::integral_constant<int, 1>{}, xh.v1, yh.v1, gh.v1, ph.v1);
                    ob.v2 = step(std::integral_constant<int, 2>{}, xh.v2, yh.v2, gh.v2, ph.v2);
                    ob.v3 = step(std::integral_constant<int, 3>{}, xh.v3, yh.v3, gh.v3, ph.v3);
                    if constexpr (kHasFp8) {
                        fp8_v[ch.value] = make_uint2(
                            static_cast<std::uint32_t>(p[0]) |
                                (static_cast<std::uint32_t>(p[1]) << 16U),
                            static_cast<std::uint32_t>(p[2]) |
                                (static_cast<std::uint32_t>(p[3]) << 16U)
                        );
                    }
                }
            });
            detail::store_lane_stream<kWidth>(a.dx_or_dln + row_col, out);
            if constexpr (kHasFp8) {
                if constexpr (kHasCh1) {
                    detail::store_fp8x16_stream(a.dx_fp8 + row_col, fp8_v[0], fp8_v[1]);
                } else {
                    detail::store_fp8x8_stream(a.dx_fp8 + row_col, fp8_v[0]);
                }
            }
        }
    }

    if constexpr (kHasFp8) {
        local_max = detail::warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
    }
    __syncthreads();

    auto flush_reg = [&](const RegAcc<kSmemRows>& acc, float* dst_f32) {
        if (dst_f32 == nullptr) {
            return;
        }
        detail::unroll_k<0, kElems>([&](auto j) {
            s_ep[warp][j.value][lane] = acc.v[j.value];
        });
        __syncthreads();
        for (int c = tid; c < kWidth; c += 128) {
            const int cl = c / kElems;
            const int j = c & (kElems - 1);
            const float sum = s_ep[0][j][cl] + s_ep[1][j][cl] + s_ep[2][j][cl] + s_ep[3][j][cl];
            if (sum != 0.0f) {
                atomicAdd(&dst_f32[c], sum);
            }
        }
        __syncthreads();
    };

    flush_reg(dg, a.dgamma_f32);
    flush_reg(db, a.dbeta_f32);
    if constexpr (kHasBiasGrad) {
        flush_reg(bg, a.dx_bias_grad_f32);
    }

    if constexpr (kHasFp8) {
        if (tid == 0 && a.d_amax_cur != nullptr) {
            const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cta_max)) {
                const std::uint32_t u = __float_as_uint(cta_max);
                if (u > *a.d_amax_cur) {
                    atomicMax(a.d_amax_cur, u);
                }
            }
        }
    }
}

template <bool kA, bool kB, bool kC, bool kD, bool kE, bool kF, int kH = 0>
void set_carveout512() noexcept {
    detail::set_preferred_smem_carveout(
        reinterpret_cast<const void*>(ln_bwd_bf16_w_kernel<512, kA, kB, kC, kD, kE, kF, kH>),
        50
    );
}

void ensure_ln_bwd_w_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || detail::attnres_stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        set_carveout512<false, false, false, false, false, false>();
        set_carveout512<false, true, false, false, false, false>();
        set_carveout512<true, false, false, false, false, false>();
        set_carveout512<true, true, false, false, false, false>();
        set_carveout512<false, false, false, true, false, false>();
        set_carveout512<false, false, false, true, true, false>();
        set_carveout512<false, false, true, true, false, false>();
        set_carveout512<false, false, true, true, true, false>();
        set_carveout512<false, true, false, true, false, false>();
        set_carveout512<false, true, false, true, true, false>();
        set_carveout512<false, true, true, true, false, false>();
        set_carveout512<false, true, true, true, true, false>();
        set_carveout512<true, false, false, false, false, true, 0>();
        set_carveout512<true, false, false, false, false, true, 8>();
        configured.store(true, std::memory_order_release);
    });
}

template <typename Fn>
void dispatch_bool(bool flag, Fn&& fn) {
    flag ? fn(std::true_type{}) : fn(std::false_type{});
}

template <typename Fn>
void dispatch_width(int width, Fn&& fn) {
    (width == 512) ? fn(std::integral_constant<int, 512>{})
                   : fn(std::integral_constant<int, 256>{});
}

inline unsigned int ln_bwd_w_blocks(int rows, unsigned int max_blocks) noexcept {
    const unsigned int need_blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    return (need_blocks < max_blocks) ? need_blocks : max_blocks;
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
    if (rows <= 0) {
        return true;
    }
    if (query_device_profile().is_g4 && width == 512) {
        const LnBwdW512G4Params g4_p{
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
            0,
            add_dx,
            false
        };
        if (launch_ln_bwd_bf16_w512_g4(g4_p, stream)) {
            return true;
        }
    }
    if ((width != 256 && width != 512) || !detail::ptr_aligned_2d(dy, width) ||
        !detail::ptr_aligned_2d(x, width) || !detail::ptr_aligned16(gamma) ||
        !detail::ptr_aligned_2d(dx, width)) {
        return false;
    }
    if (width == 512) {
        ensure_ln_bwd_w_carveout(stream);
    }
    const LnBwdWArgs args{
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
    };
    dispatch_width(width, [&](auto w_tag) {
        dispatch_bool(add_dx, [&](auto add_t) {
            dispatch_bool(dx_bias_grad_f32 != nullptr, [&](auto bg_t) {
                const unsigned int kMaxBlocks = static_cast<unsigned int>(
                    query_device_profile().sm_grid_i(ln_bwd_min_blocks<w_tag.value>())
                );
                const unsigned int blocks = ln_bwd_w_blocks(rows, kMaxBlocks);
                ln_bwd_bf16_w_kernel<
                    w_tag.value,
                    add_t.value,
                    bg_t.value,
                    false,
                    false,
                    false,
                    false><<<blocks, 128U, 0U, stream>>>(args);
            });
        });
    });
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
    const bool fp8_out = (dx_fp8_e5m2 != nullptr);
    if (query_device_profile().is_g4 && width == 512) {
        const LnBwdW512G4Params g4_p{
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
            fp8_out ? dx_fp8_e5m2 : nullptr,
            fp8_out ? d_inv_scale : nullptr,
            fp8_out ? d_amax_cur : nullptr,
            nullptr,
            nullptr,
            rows,
            0,
            false,
            true
        };
        if (launch_ln_bwd_bf16_w512_g4(g4_p, stream)) {
            return;
        }
    }
    if ((width == 256 || width == 512) && detail::ptr_aligned_2d(dy, width) &&
        detail::ptr_aligned_2d(x, width) && detail::ptr_aligned16(gamma) &&
        detail::ptr_aligned_2d(d_ln_out, width) && detail::ptr_aligned_2d(dual_res_in, width) &&
        detail::ptr_aligned_2d(dual_res_out, width) &&
        detail::ptr_aligned_fp8(dx_fp8_e5m2, width) && (!fp8_out || d_inv_scale != nullptr)) {
        if (width == 512) {
            ensure_ln_bwd_w_carveout(stream);
        }
        const LnBwdWArgs args{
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
            fp8_out ? dx_fp8_e5m2 : nullptr,
            fp8_out ? d_inv_scale : nullptr,
            fp8_out ? d_amax_cur : nullptr,
            nullptr,
            nullptr,
            rows,
            0
        };
        dispatch_width(width, [&](auto w_tag) {
            dispatch_bool(dx_bias_grad_f32 != nullptr, [&](auto bg_tag) {
                dispatch_bool(fp8_out, [&](auto fp8_tag) {
                    dispatch_bool(dual_res_out != nullptr, [&](auto dro_tag) {
                        const unsigned int kMaxBlocks = static_cast<unsigned int>(
                            query_device_profile().sm_grid_i(ln_bwd_min_blocks<w_tag.value>())
                        );
                        const unsigned int blocks = ln_bwd_w_blocks(rows, kMaxBlocks);
                        ln_bwd_bf16_w_kernel<
                            w_tag.value,
                            false,
                            bg_tag.value,
                            fp8_tag.value,
                            true,
                            dro_tag.value,
                            false><<<blocks, 128U, 0U, stream>>>(args);
                    });
                });
            });
        });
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
    if (query_device_profile().is_g4 && width == 512 && gate_dz != nullptr) {
        const LnBwdW512G4Params g4_p{dy,       x,       gamma,   mean,       rstd,
                                     dx_inout, nullptr, nullptr, dgamma_f32, dbeta_f32,
                                     nullptr,  nullptr, nullptr, nullptr,    gate_dz,
                                     w_gate,   rows,    heads,   true,       false};
        if (launch_ln_bwd_bf16_w512_g4(g4_p, stream)) {
            return true;
        }
    }
    if ((width != 256 && width != 512) || heads <= 0 || heads > 8 ||
        !detail::ptr_aligned_2d(dy, width) || !detail::ptr_aligned_2d(x, width) ||
        !detail::ptr_aligned16(gamma) || !detail::ptr_aligned16(w_gate) ||
        !detail::ptr_aligned_2d(dx_inout, width)) {
        return false;
    }
    if (width == 512) {
        ensure_ln_bwd_w_carveout(stream);
    }
    const LnBwdWArgs args{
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
    };
    dispatch_width(width, [&](auto w_tag) {
        dispatch_bool(heads == 8, [&](auto h8_tag) {
            constexpr int kH = h8_tag.value ? 8 : 0;
            const unsigned int kMaxBlocks = static_cast<unsigned int>(
                query_device_profile().sm_grid_i(ln_bwd_min_blocks<w_tag.value>())
            );
            const unsigned int blocks = ln_bwd_w_blocks(rows, kMaxBlocks);
            ln_bwd_bf16_w_kernel<w_tag.value, true, false, false, false, false, true, kH>
                <<<blocks, 128U, 0U, stream>>>(args);
        });
    });
    return true;
}

}  // namespace hydra3::kernels
