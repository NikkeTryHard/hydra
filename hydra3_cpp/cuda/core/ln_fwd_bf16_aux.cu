#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/pdl.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

__device__ __forceinline__ Bf16x8 hadd2_bf16x8(const Bf16x8& a, const Bf16x8& b) {
    return {__hadd2(a.v0, b.v0), __hadd2(a.v1, b.v1), __hadd2(a.v2, b.v2), __hadd2(a.v3, b.v3)};
}

__device__ __forceinline__ float sum8_bf16(const Bf16x8& v) {
    const float2 a = __bfloat1622float2(v.v0), b = __bfloat1622float2(v.v1);
    const float2 c = __bfloat1622float2(v.v2), d = __bfloat1622float2(v.v3);
    return a.x + a.y + b.x + b.y + c.x + c.y + d.x + d.y;
}

__device__ __forceinline__ float sqdiff8_bf16(const Bf16x8& v, float m) {
    const float2 a = __bfloat1622float2(v.v0), b = __bfloat1622float2(v.v1);
    const float2 c = __bfloat1622float2(v.v2), d = __bfloat1622float2(v.v3);
    const float d0 = a.x - m, d1 = a.y - m, d2 = b.x - m, d3 = b.y - m;
    const float d4 = c.x - m, d5 = c.y - m, d6 = d.x - m, d7 = d.y - m;
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
}

__device__ __forceinline__ Bf16x8
norm8_bf16(const Bf16x8& v, const Bf16x8& g, const Bf16x8& b, float m, float rs) {
    auto pair = [&](__nv_bfloat162 x2, __nv_bfloat162 g2, __nv_bfloat162 b2) {
        const float2 xf = __bfloat1622float2(x2), gf = __bfloat1622float2(g2);
        const float2 bf = __bfloat1622float2(b2);
        return __floats2bfloat162_rn((xf.x - m) * rs * gf.x + bf.x, (xf.y - m) * rs * gf.y + bf.y);
    };
    return {
        pair(v.v0, g.v0, b.v0),
        pair(v.v1, g.v1, b.v1),
        pair(v.v2, g.v2, b.v2),
        pair(v.v3, g.v3, b.v3)
    };
}

__device__ __forceinline__ Bf16x16 ln_512_from_bf16x16(
    const Bf16x16& xv,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int row,
    int col,
    int lane
) {
    const float m = warp_sum(sum8_bf16(xv.lo) + sum8_bf16(xv.hi)) * (1.0f / 512.0f);
    const float rs = rsqrtf(
        warp_sum(sqdiff8_bf16(xv.lo, m) + sqdiff8_bf16(xv.hi, m)) * (1.0f / 512.0f) + kLnEps
    );
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = m;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rs;
        }
    }
    return {
        norm8_bf16(xv.lo, load_bf16x8(gamma + col), load_bf16x8(beta + col), m, rs),
        norm8_bf16(xv.hi, load_bf16x8(gamma + col + 8), load_bf16x8(beta + col + 8), m, rs)
    };
}

__device__ __forceinline__ void pair_ln_d128_stats(
    const __nv_bfloat16* lr,
    const __nv_bfloat16* rr,
    float* mean_out,
    float* rstd_out,
    int row,
    int lane,
    float (&dl)[4],
    float (&dr)[4],
    float& rstd
) {
    const Bf16x4 lv = load_bf16x4(lr), rv = load_bf16x4(rr);
    const float2 l01 = __bfloat1622float2(lv.lo), l23 = __bfloat1622float2(lv.hi);
    const float2 r01 = __bfloat1622float2(rv.lo), r23 = __bfloat1622float2(rv.hi);
    const float mean =
        warp_sum(l01.x + l01.y + l23.x + l23.y + r01.x + r01.y + r23.x + r23.y) * (1.0f / 256.0f);
    dl[0] = l01.x - mean;
    dl[1] = l01.y - mean;
    dl[2] = l23.x - mean;
    dl[3] = l23.y - mean;
    dr[0] = r01.x - mean;
    dr[1] = r01.y - mean;
    dr[2] = r23.x - mean;
    dr[3] = r23.y - mean;
    float vs = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vs += dl[j] * dl[j] + dr[j] * dr[j];
    }
    rstd = rsqrtf(warp_sum(vs) * (1.0f / 256.0f) + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
}

__device__ __forceinline__ void pair_ln_d128_emit_bf16(
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* yr,
    int col,
    const float (&dl)[4],
    const float (&dr)[4],
    float rstd
) {
    auto emit4 = [&](int goff, const float (&d)[4], __nv_bfloat16* dst) {
        const Bf16x4 g = load_bf16x4(gamma + goff), b = load_bf16x4(beta + goff);
        const float2 g0 = __bfloat1622float2(g.lo), g1 = __bfloat1622float2(g.hi);
        const float2 b0 = __bfloat1622float2(b.lo), b1 = __bfloat1622float2(b.hi);
        store_bf16x4(
            dst,
            d[0] * rstd * g0.x + b0.x,
            d[1] * rstd * g0.y + b0.y,
            d[2] * rstd * g1.x + b1.x,
            d[3] * rstd * g1.y + b1.y
        );
    };
    emit4(col, dl, yr + col);
    emit4(128 + col, dr, yr + 128 + col);
}

__device__ __forceinline__ void pair_ln_generic_row(
    const __nv_bfloat16* lr,
    const __nv_bfloat16* rr,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* yr,
    float* mean_out,
    float* rstd_out,
    int row,
    int lane,
    int half_width
) {
    float sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        sum += __bfloat162float(lr[i]) + __bfloat162float(rr[i]);
    }
    const float inv_w = 1.0f / static_cast<float>(2 * half_width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        const float dl = __bfloat162float(lr[i]) - mean, dr = __bfloat162float(rr[i]) - mean;
        var_sum += dl * dl + dr * dr;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * inv_w + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
    for (int i = lane; i < half_width; i += 32) {
        const float xl = (__bfloat162float(lr[i]) - mean) * rstd;
        const float xr = (__bfloat162float(rr[i]) - mean) * rstd;
        yr[i] = __float2bfloat16(xl * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
        yr[half_width + i] = __float2bfloat16(
            xr * __bfloat162float(gamma[half_width + i]) + __bfloat162float(beta[half_width + i])
        );
    }
}

struct AddRoleAr1Args {
    const __nv_bfloat16* x_proj;
    const __nv_bfloat16* role_table;
    const __nv_bfloat16* norm_in_gamma;
    const __nv_bfloat16* norm_in_beta;
    __nv_bfloat16* x_pre_out;
    __nv_bfloat16* res_out;
    __nv_bfloat16* x_in0_out;
    float* norm_in_mean_out;
    float* norm_in_rstd_out;
    float* alpha_out;
    float* rms_inv_out;
    const __nv_bfloat16* ln_gamma;
    const __nv_bfloat16* ln_beta;
    __nv_bfloat16* ln_out;
    std::uint8_t* ln_fp8_out;
    float* ln_mean_out;
    float* ln_rstd_out;
    const float* d_inv_scale;
    std::uint32_t* d_amax_cur;
    const __nv_bfloat16* g1_w_gate;
    const __nv_bfloat16* g1_b_gate;
    float* g1_gate_probs_out;
    int total_rows;
    int seq_len;
};

template <bool kFp8Out, bool kEmitG1Gate, bool kCacheFp8 = false>
__global__ __launch_bounds__(128, 6) void add_role_ln_attnres1_fwd_bf16_w512_kernel(
    AddRoleAr1Args a
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp, col = lane * 16;
    __shared__ float s_max[4U];
    const float inv_scale = kFp8Out ? *a.d_inv_scale : 0.0f;
    float local_max = 0.0f;
    // Launched with cudaLaunchAttributeProgrammaticStreamSerialization when kCacheFp8 is true;
    // must synchronize with any PDL-emitting predecessor (e.g. CUDA 13.5 cuBLASLt features GEMM)
    // before reading a.x_proj.
    if constexpr (kCacheFp8) {
        detail::pdl_wait();
    }

    if (row < a.total_rows) {
        const std::size_t off = static_cast<std::size_t>(row) * 512U + col;
        const std::size_t roff = static_cast<std::size_t>(row % a.seq_len) * 512U + col;
        const Bf16x16 xv = load_bf16x16_stream(a.x_proj + off);
        const Bf16x16 hv{
            hadd2_bf16x8(xv.lo, load_bf16x8(a.role_table + roff)),
            hadd2_bf16x8(xv.hi, load_bf16x8(a.role_table + roff + 8))
        };
        if (a.x_pre_out != nullptr) {
            store_bf16x16_stream(a.x_pre_out + off, hv);
        }
        const Bf16x16 res_b = ln_512_from_bf16x16(
            hv,
            a.norm_in_gamma,
            a.norm_in_beta,
            a.norm_in_mean_out,
            a.norm_in_rstd_out,
            row,
            col,
            lane
        );
        if (a.res_out != nullptr) {
            store_bf16x16_evict_last(a.res_out + off, res_b);
        }
        if (a.x_in0_out != nullptr && a.x_in0_out != a.res_out) {
            store_bf16x16_stream(a.x_in0_out + off, res_b);
        }
        if (a.rms_inv_out != nullptr) {
            const float sq = warp_sum(dot8(res_b.lo, res_b.lo) + dot8(res_b.hi, res_b.hi));
            if (lane == 0) {
                a.rms_inv_out[static_cast<std::size_t>(row) * 5U] =
                    rsqrtf(sq * (1.0f / 512.0f) + kLnEps);
            }
        }
        if (a.alpha_out != nullptr && lane == 0) {
            a.alpha_out[static_cast<std::size_t>(row) * 5U] = 1.0f;
        }

        if constexpr (!kFp8Out) {
            store_bf16x16_stream(
                a.ln_out + off,
                ln_512_from_bf16x16(
                    res_b,
                    a.ln_gamma,
                    a.ln_beta,
                    a.ln_mean_out,
                    a.ln_rstd_out,
                    row,
                    col,
                    lane
                )
            );
        } else {
            const float m = warp_sum(sum8_bf16(res_b.lo) + sum8_bf16(res_b.hi)) * (1.0f / 512.0f);
            const float rs = rsqrtf(
                warp_sum(sqdiff8_bf16(res_b.lo, m) + sqdiff8_bf16(res_b.hi, m)) * (1.0f / 512.0f) +
                kLnEps
            );
            if (lane == 0) {
                if (a.ln_mean_out != nullptr) {
                    a.ln_mean_out[row] = m;
                }
                if (a.ln_rstd_out != nullptr) {
                    a.ln_rstd_out[row] = rs;
                }
            }
            float r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15;
            bf16x8_to_f8(res_b.lo, r0, r1, r2, r3, r4, r5, r6, r7);
            bf16x8_to_f8(res_b.hi, r8, r9, r10, r11, r12, r13, r14, r15);
            emit_ln_16_vecs<true, kCacheFp8>(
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
                load_bf16x8(a.ln_gamma + col),
                load_bf16x8(a.ln_beta + col),
                load_bf16x8(a.ln_gamma + col + 8),
                load_bf16x8(a.ln_beta + col + 8),
                m,
                rs,
                nullptr,
                a.ln_fp8_out + off,
                inv_scale,
                local_max
            );
            if constexpr (kCacheFp8) {
                detail::pdl_trigger();
            }
        }
        if constexpr (kEmitG1Gate) {
#pragma unroll 1
            for (int h = 0; h < 8; ++h) {
                const auto* wp = reinterpret_cast<const uint4*>(
                    a.g1_w_gate + static_cast<std::size_t>(h) * 512U + col
                );
                const float dot = warp_sum(
                    dot8(res_b.lo, unpack_bf16x8(__ldg(wp))) +
                    dot8(res_b.hi, unpack_bf16x8(__ldg(wp + 1)))
                );
                if (lane == 0) {
                    const float bv =
                        (a.g1_b_gate != nullptr) ? __bfloat162float(__ldg(a.g1_b_gate + h)) : 0.0f;
                    a.g1_gate_probs_out[static_cast<std::size_t>(row) * 8U + h] =
                        1.0f / (1.0f + expf(-(dot + bv)));
                }
            }
        }
    }
    if constexpr (kFp8Out) {
        local_max = warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0 && a.d_amax_cur != nullptr) {
            const float cm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cm)) {
                const std::uint32_t u = __float_as_uint(cm);
                if (u > *a.d_amax_cur) {
                    atomicMax(a.d_amax_cur, u);
                }
            }
        }
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void cat2_ln_fwd_bf16_to_fp8_d128_kernel(
    const __nv_bfloat16* __restrict__ left,
    const __nv_bfloat16* __restrict__ right,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ y_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31, col = lane * 4;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    float dl[4], dr[4], rstd = 0.0f;
    pair_ln_d128_stats(left + off, right + off, mean_out, rstd_out, row, lane, dl, dr, rstd);
    const float inv_scale = *d_inv_scale;
    std::uint8_t* yr = y_fp8 + static_cast<std::size_t>(row) * 256U + col;
    auto emit4 = [&](int goff, const float (&d)[4], std::uint8_t* dst) {
        const Bf16x4 g = load_bf16x4(gamma + goff), b = load_bf16x4(beta + goff);
        const float2 g0 = __bfloat1622float2(g.lo), g1 = __bfloat1622float2(g.hi);
        const float2 b0 = __bfloat1622float2(b.lo), b1 = __bfloat1622float2(b.hi);
        const float y0 = d[0] * rstd * g0.x + b0.x, y1 = d[1] * rstd * g0.y + b0.y;
        const float y2 = d[2] * rstd * g1.x + b1.x, y3 = d[3] * rstd * g1.y + b1.y;
        const __nv_fp8x2_e4m3 p0(make_float2(y0 * inv_scale, y1 * inv_scale));
        const __nv_fp8x2_e4m3 p1(make_float2(y2 * inv_scale, y3 * inv_scale));
        *reinterpret_cast<std::uint32_t*>(dst) =
            static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
        return fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    };
    const float lmax = warp_max_ln(fmaxf(emit4(col, dl, yr), emit4(128 + col, dr, yr + 128)));
    if (lane == 0 && d_amax_cur != nullptr && isfinite(lmax)) {
        const std::uint32_t u = __float_as_uint(lmax);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

template <bool kGather>
__global__ __launch_bounds__(kLnBlockThreads) void pair_ln_fwd_bf16_w512_kernel(
    const __nv_bfloat16* __restrict__ src0,
    const __nv_bfloat16* __restrict__ src1,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    int seq_len,
    int idx0,
    int idx1
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31, col = lane * 16;
    const __nv_bfloat16* lr = nullptr;
    const __nv_bfloat16* rr = nullptr;
    if constexpr (kGather) {
        const std::size_t base =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(seq_len) * 512U;
        lr = src0 + base + static_cast<std::size_t>(idx0) * 512U + col;
        rr = src0 + base + static_cast<std::size_t>(idx1) * 512U + col;
    } else {
        const std::size_t off = static_cast<std::size_t>(row) * 512U + col;
        lr = src0 + off;
        rr = src1 + off;
    }
    const Bf16x16 lv = load_bf16x16_stream(lr), rv = load_bf16x16_stream(rr);
    const float m =
        warp_sum(sum8_bf16(lv.lo) + sum8_bf16(lv.hi) + sum8_bf16(rv.lo) + sum8_bf16(rv.hi)) *
        (1.0f / 1024.0f);
    const float rs = rsqrtf(
        warp_sum(
            sqdiff8_bf16(lv.lo, m) + sqdiff8_bf16(lv.hi, m) + sqdiff8_bf16(rv.lo, m) +
            sqdiff8_bf16(rv.hi, m)
        ) * (1.0f / 1024.0f) +
        kLnEps
    );
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = m;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rs;
        }
    }
    __nv_bfloat16* yr = y + static_cast<std::size_t>(row) * 1024U + col;
    store_bf16x16_stream(
        yr,
        Bf16x16{
            norm8_bf16(lv.lo, load_bf16x8(gamma + col), load_bf16x8(beta + col), m, rs),
            norm8_bf16(lv.hi, load_bf16x8(gamma + col + 8), load_bf16x8(beta + col + 8), m, rs)
        }
    );
    store_bf16x16_stream(
        yr + 512U,
        Bf16x16{
            norm8_bf16(rv.lo, load_bf16x8(gamma + 512 + col), load_bf16x8(beta + 512 + col), m, rs),
            norm8_bf16(rv.hi, load_bf16x8(gamma + 520 + col), load_bf16x8(beta + 520 + col), m, rs)
        }
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void cat2_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ left,
    const __nv_bfloat16* __restrict__ right,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    int half_width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* lr =
        left + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    const __nv_bfloat16* rr =
        right + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    __nv_bfloat16* yr =
        y + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * half_width);
    if (half_width == 128) {
        const int col = lane * 4;
        float dl[4], dr[4], rstd = 0.0f;
        pair_ln_d128_stats(lr + col, rr + col, mean_out, rstd_out, row, lane, dl, dr, rstd);
        pair_ln_d128_emit_bf16(gamma, beta, yr, col, dl, dr, rstd);
        return;
    }
    pair_ln_generic_row(lr, rr, gamma, beta, yr, mean_out, rstd_out, row, lane, half_width);
}

__global__ void gather_pair_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    __nv_bfloat16* __restrict__ pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width_vec8
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_vecs = static_cast<std::size_t>(2 * width_vec8);
    if (idx >= static_cast<std::size_t>(batch) * row_vecs) {
        return;
    }
    const int b = static_cast<int>(idx / row_vecs);
    const int col = static_cast<int>(idx - static_cast<std::size_t>(b) * row_vecs);
    const int tok = (col < width_vec8) ? idx0 : idx1;
    const int c = (col < width_vec8) ? col : (col - width_vec8);
    const auto* enc_v = reinterpret_cast<const uint4*>(encoded);
    reinterpret_cast<uint4*>(pair_out)[idx] = enc_v
        [(static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) +
          static_cast<std::size_t>(tok)) *
             static_cast<std::size_t>(width_vec8) +
         static_cast<std::size_t>(c)];
}

__global__ __launch_bounds__(kLnBlockThreads) void gather_pair_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width
) {
    const int b = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (b >= batch) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) *
        static_cast<std::size_t>(width);
    const __nv_bfloat16* lr =
        encoded + base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
    const __nv_bfloat16* rr =
        encoded + base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
    __nv_bfloat16* yr = y + static_cast<std::size_t>(b) * static_cast<std::size_t>(2 * width);
    if (width == 128) {
        const int col = lane * 4;
        float dl[4], dr[4], rstd = 0.0f;
        pair_ln_d128_stats(lr + col, rr + col, mean_out, rstd_out, b, lane, dl, dr, rstd);
        pair_ln_d128_emit_bf16(gamma, beta, yr, col, dl, dr, rstd);
        return;
    }
    pair_ln_generic_row(lr, rr, gamma, beta, yr, mean_out, rstd_out, b, lane, width);
}

}  // namespace

void launch_add_role_ln_attnres1_fwd_bf16(
    const __nv_bfloat16* x_proj,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_gamma,
    const __nv_bfloat16* norm_in_beta,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* res_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean_out,
    float* norm_in_rstd_out,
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
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* g1_w_gate,
    const __nv_bfloat16* g1_b_gate,
    float* g1_gate_probs_out,
    int g1_heads
) {
    const int total = batch * seq_len;
    if (total <= 0) {
        return;
    }
    const bool want_g1 = (g1_gate_probs_out != nullptr);
    if (want_g1 && (g1_w_gate == nullptr || g1_heads <= 0)) {
        throw std::invalid_argument("launch_add_role_ln_attnres1_fwd_bf16 invalid g1 args");
    }
    const bool fp8_out = (ln_fp8_out != nullptr);
    const bool aligned = (width == 512) && ptr_aligned32(x_proj) && ptr_aligned16(role_table) &&
        ptr_aligned16(norm_in_gamma) && ptr_aligned16(norm_in_beta) && ptr_aligned32(x_pre_out) &&
        ptr_aligned32(res_out) && ptr_aligned32(x_in0_out) && ptr_aligned16(ln_gamma) &&
        ptr_aligned16(ln_beta) && ptr_aligned32(ln_out) && ptr_aligned16(ln_fp8_out) &&
        (!want_g1 || (g1_heads == 8 && ptr_aligned16(g1_w_gate)));
    if (aligned) {
        const AddRoleAr1Args args{x_proj,
                                  role_table,
                                  norm_in_gamma,
                                  norm_in_beta,
                                  x_pre_out,
                                  res_out,
                                  x_in0_out,
                                  norm_in_mean_out,
                                  norm_in_rstd_out,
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
                                  g1_w_gate,
                                  g1_b_gate,
                                  g1_gate_probs_out,
                                  total,
                                  seq_len};
        const bool cache_fp8 = fp8_out && query_device_profile().is_g4;
        auto run = [&](auto f_t, auto g_t, auto c_t) {
            auto* fn = add_role_ln_attnres1_fwd_bf16_w512_kernel<f_t.value, g_t.value, c_t.value>;
            if constexpr (c_t.value) {
                (void)detail::launch_kernel_pdl(
                    ln_blocks(total),
                    kLnBlockThreads,
                    0U,
                    stream,
                    fn,
                    args
                );
            } else {
                fn<<<ln_blocks(total), kLnBlockThreads, 0, stream>>>(args);
            }
        };
        auto run_c = [&](auto f_t, auto g_t) {
            cache_fp8 ? run(f_t, g_t, std::true_type{}) : run(f_t, g_t, std::false_type{});
        };
        auto run_g = [&](auto f_t) {
            want_g1 ? run_c(f_t, std::true_type{}) : run_c(f_t, std::false_type{});
        };
        fp8_out ? run_g(std::true_type{}) : run_g(std::false_type{});
        return;
    }
    __nv_bfloat16* res_buf = (res_out != nullptr) ? res_out : x_in0_out;
    if (res_buf == nullptr) {
        throw std::invalid_argument(
            "launch_add_role_ln_attnres1_fwd_bf16 fallback requires res_out or x_in0_out"
        );
    }
    launch_add_role_ln_fwd_bf16(
        x_proj,
        role_table,
        norm_in_gamma,
        norm_in_beta,
        x_pre_out,
        res_buf,
        norm_in_mean_out,
        norm_in_rstd_out,
        batch,
        seq_len,
        width,
        stream
    );
    AttnResPtrs<__nv_bfloat16> srcs{};
    srcs.ptr[0] = res_buf;
    launch_block_attnres_fwd_ln_bf16(
        srcs,
        1,
        norm_in_gamma,
        (x_in0_out != nullptr && x_in0_out != res_buf) ? x_in0_out : res_buf,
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
        total,
        width,
        stream,
        g1_w_gate,
        g1_b_gate,
        g1_gate_probs_out,
        g1_heads
    );
}

void launch_cat2_ln_fwd_bf16(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    if (half_width == 512 && ptr_aligned32(left) && ptr_aligned32(right) && ptr_aligned32(y) &&
        ptr_aligned16(gamma) && ptr_aligned16(beta)) {
        pair_ln_fwd_bf16_w512_kernel<false><<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
            left,
            right,
            gamma,
            beta,
            y,
            mean_out,
            rstd_out,
            rows,
            0,
            0,
            0
        );
        return;
    }
    cat2_ln_fwd_bf16_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        left,
        right,
        gamma,
        beta,
        y,
        mean_out,
        rstd_out,
        rows,
        half_width
    );
}

void launch_cat2_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* y_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0 || half_width != 128) {
        return;
    }
    cat2_ln_fwd_bf16_to_fp8_d128_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        left,
        right,
        gamma,
        beta,
        y_fp8,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        rows
    );
}

void launch_gather_pair_bf16(
    const __nv_bfloat16* encoded,
    __nv_bfloat16* pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    if ((width & 7) == 0) {
        const int w8 = width / 8;
        const std::size_t total =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * w8);
        gather_pair_bf16_vec8_kernel<<<
            static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
            kThreads,
            0,
            stream>>>(encoded, pair_out, batch, seq_len, idx0, idx1, w8);
        return;
    }
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * width);
    gather_pair_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(encoded, pair_out, batch, seq_len, idx0, idx1, width);
}

void launch_gather_pair_ln_fwd_bf16(
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (width == 512 && ptr_aligned32(encoded) && ptr_aligned32(y) && ptr_aligned16(gamma) &&
        ptr_aligned16(beta)) {
        pair_ln_fwd_bf16_w512_kernel<true><<<ln_blocks(batch), kLnBlockThreads, 0, stream>>>(
            encoded,
            nullptr,
            gamma,
            beta,
            y,
            mean_out,
            rstd_out,
            batch,
            seq_len,
            idx0,
            idx1
        );
        return;
    }
    gather_pair_ln_fwd_bf16_kernel<<<ln_blocks(batch), kLnBlockThreads, 0, stream>>>(
        encoded,
        gamma,
        beta,
        y,
        mean_out,
        rstd_out,
        batch,
        seq_len,
        idx0,
        idx1,
        width
    );
}

}  // namespace hydra3::kernels
