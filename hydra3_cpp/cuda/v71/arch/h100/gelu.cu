#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Sz = std::size_t;

constexpr int kGeluF8Bx = 16;
constexpr int kGeluF8By = 16;
constexpr int kGeluF32Bx = 32;
constexpr int kGeluF32By = 8;

template <bool kPre>
__device__ __forceinline__ unsigned int gf2_h100(
    unsigned int xu,
    float2 b,
    [[maybe_unused]] unsigned int& pu
) {
    const float2 x = u2f2(xu);
    const float x0 = x.x + b.x;
    const float x1 = x.y + b.y;
    if constexpr (kPre) {
        pu = f2u(x0, x1);
    }
    return f2u(gelu_f_h100(x0), gelu_f_h100(x1));
}

__device__ __forceinline__ unsigned int gb2_h100(
    unsigned int xu,
    unsigned int du,
    float2 b,
    float& d0,
    float& d1
) {
    const float2 x = u2f2(xu);
    const float2 d = u2f2(du);
    const float o0 = gelu_b_h100(x.x + b.x, d.x);
    const float o1 = gelu_b_h100(x.y + b.y, d.y);
    d0 += o0;
    d1 += o1;
    return f2u(o0, o1);
}

__device__ __forceinline__ float4 shfl_xor16_f4(float4 v) {
    return make_float4(
        v.x + __shfl_xor_sync(kVecFullMask, v.x, 16),
        v.y + __shfl_xor_sync(kVecFullMask, v.y, 16),
        v.z + __shfl_xor_sync(kVecFullMask, v.z, 16),
        v.w + __shfl_xor_sync(kVecFullMask, v.w, 16)
    );
}

template <bool kPre>
__global__ __launch_bounds__(256, 6) void v71_gelu_erff_fwd_bf16_h100_f8_kernel(
    GeluErffConfig c,
    GeluBf16G4Views v
) {
    const int w8 = c.width >> 3;
    const Sz w8s = static_cast<Sz>(w8);
    const Sz tot = static_cast<Sz>(c.rows) * w8s;
    const Sz i0 = static_cast<Sz>(blockIdx.x) * Sz{256} + static_cast<Sz>(threadIdx.x);
    const Sz str = static_cast<Sz>(gridDim.x) * Sz{256};
    const auto* b4 = (c.has_bias && v.bias) ? reinterpret_cast<const float4*>(v.bias) : nullptr;
    const int step = b4 ? static_cast<int>(str % w8s) : 0;
    int col = b4 ? static_cast<int>(i0 % w8s) : 0;
    for (Sz i = i0; i < tot; i += str) {
        const uint4 xv = reinterpret_cast<const uint4*>(v.x_bf16_in)[i];
        const float4 b0 = (b4 != nullptr) ? __ldg(b4 + (col << 1)) : f4_zero();
        unsigned int p0 = 0U, p1 = 0U, p2 = 0U, p3 = 0U;
        const unsigned int o0 = gf2_h100<kPre>(xv.x, {b0.x, b0.y}, p0);
        const unsigned int o1 = gf2_h100<kPre>(xv.y, {b0.z, b0.w}, p1);
        const float4 b1 = (b4 != nullptr) ? __ldg(b4 + (col << 1) + 1) : f4_zero();
        const unsigned int o2 = gf2_h100<kPre>(xv.z, {b1.x, b1.y}, p2);
        const unsigned int o3 = gf2_h100<kPre>(xv.w, {b1.z, b1.w}, p3);
        if constexpr (kPre) {
            reinterpret_cast<uint4*>(v.pre_bf16_out)[i] = make_uint4(p0, p1, p2, p3);
        }
        reinterpret_cast<uint4*>(v.y_bf16_out)[i] = make_uint4(o0, o1, o2, o3);
        col = b4 ? ((col + step >= w8) ? (col + step - w8) : (col + step)) : 0;
    }
}

// Hopper single-wave (16x16) BF16 GELU backward: exact divisor for F=1408 (xe=176 -> gx=11,
// 0% dead threads), hoisted bias loads, streaming ld.global.cs on dead-after-read x/dy, and
// warp-pair + zero-bank-conflict SMEM reduction emitting 2x red.global.v4.f32.add for dbias.
__global__ __launch_bounds__(256, 5) void v71_gelu_erff_bwd_bf16_h100_f8_kernel(
    GeluErffConfig c,
    GeluBf16G4Views v
) {
    __shared__ float s_db[kGeluF8By / 2][8][kGeluF8Bx];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int w8 = c.width >> 3;
    const int col = static_cast<int>(blockIdx.x) * kGeluF8Bx + tx;
    const bool act = (col < w8);
    float4 db0 = f4_zero();
    float4 db1 = f4_zero();
    const Sz w8s = static_cast<Sz>(w8);
    const Sz lim = static_cast<Sz>(c.rows) * w8s;
    const Sz step = static_cast<Sz>(gridDim.y) * static_cast<Sz>(kGeluF8By) * w8s;
    const Sz i0 =
        (static_cast<Sz>(blockIdx.y) * static_cast<Sz>(kGeluF8By) + static_cast<Sz>(ty)) * w8s +
        static_cast<Sz>(col);
    const auto* b4 = (act && c.has_bias && v.bias != nullptr)
        ? reinterpret_cast<const float4*>(v.bias)
        : nullptr;
    const float4 b0 = (b4 != nullptr) ? __ldg(b4 + (col << 1)) : f4_zero();
    const float4 b1 = (b4 != nullptr) ? __ldg(b4 + (col << 1) + 1) : f4_zero();
    const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in);
    const auto* d8 = reinterpret_cast<const uint4*>(v.dy_bf16);
    auto* y8 = reinterpret_cast<uint4*>(v.y_bf16_out);
    for (Sz i = i0; act && i < lim; i += step) {
        const uint4 xv = ld_global_cs_u4(x8 + i);
        const uint4 dv = ld_global_cs_u4(d8 + i);
        const unsigned int o0 = gb2_h100(xv.x, dv.x, {b0.x, b0.y}, db0.x, db0.y);
        const unsigned int o1 = gb2_h100(xv.y, dv.y, {b0.z, b0.w}, db0.z, db0.w);
        const unsigned int o2 = gb2_h100(xv.z, dv.z, {b1.x, b1.y}, db1.x, db1.y);
        const unsigned int o3 = gb2_h100(xv.w, dv.w, {b1.z, b1.w}, db1.z, db1.w);
        y8[i] = make_uint4(o0, o1, o2, o3);
    }
    if (v.dbias != nullptr) {
        // In a (16,16) block each warp holds 2 ty-rows (ty=2w in lanes 0..15, ty=2w+1 in 16..31).
        db0 = shfl_xor16_f4(db0);
        db1 = shfl_xor16_f4(db1);
        if ((ty & 1) == 0) {
            const int w = ty >> 1;
            s_db[w][0][tx] = db0.x;
            s_db[w][1][tx] = db1.x;
            s_db[w][2][tx] = db0.y;
            s_db[w][3][tx] = db1.y;
            s_db[w][4][tx] = db0.z;
            s_db[w][5][tx] = db1.z;
            s_db[w][6][tx] = db0.w;
            s_db[w][7][tx] = db1.w;
        }
        __syncthreads();
        if (ty < 2 && act) {
            float r0 = 0.0F;
            float r1 = 0.0F;
            float r2 = 0.0F;
            float r3 = 0.0F;
#pragma unroll
            for (int w = 0; w < kGeluF8By / 2; ++w) {
                r0 += s_db[w][0 + ty][tx];
                r1 += s_db[w][2 + ty][tx];
                r2 += s_db[w][4 + ty][tx];
                r3 += s_db[w][6 + ty][tx];
            }
            const Sz dst_off = (static_cast<Sz>(col) << 3U) + (ty != 0 ? Sz{4U} : Sz{0U});
            red_v4_nz(v.dbias + dst_off, is_al(v.dbias, 15U), r0, r1, r2, r3);
        }
    }
}

// Hopper vectorized FP32-input GELU backward (Scorer score1 & edit0): float4 streaming loads,
// fast A&S erfc_half_tail, optional FP32/BF16 outputs, and red.global.v4.f32.add for dbias.
__global__ __launch_bounds__(256, 5) void v71_gelu_erff_bwd_f32_h100_kernel(
    GeluErffConfig c,
    GeluBf16G4Views v
) {
    __shared__ float s_db[kGeluF32By][4][kGeluF32Bx];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int w4 = c.width >> 2;
    const int col4 = static_cast<int>(blockIdx.x) * kGeluF32Bx + tx;
    const bool act = (col4 < w4);
    const Sz w4s = static_cast<Sz>(w4);
    const Sz lim = static_cast<Sz>(c.rows) * w4s;
    const Sz step = static_cast<Sz>(gridDim.y) * static_cast<Sz>(kGeluF32By) * w4s;
    const Sz i0 =
        (static_cast<Sz>(blockIdx.y) * static_cast<Sz>(kGeluF32By) + static_cast<Sz>(ty)) * w4s +
        static_cast<Sz>(col4);
    const float4 bv = (act && c.has_bias && v.bias != nullptr)
        ? __ldg(reinterpret_cast<const float4*>(v.bias) + col4)
        : f4_zero();
    const auto* x4 = reinterpret_cast<const float4*>(v.x_in);
    const auto* d4 = reinterpret_cast<const float4*>(v.dy);
    auto* yf4 = (v.y_f32_out != nullptr) ? reinterpret_cast<float4*>(v.y_f32_out) : nullptr;
    auto* yb2 = (v.y_bf16_out != nullptr) ? reinterpret_cast<uint2*>(v.y_bf16_out) : nullptr;
    float4 db = f4_zero();
    for (Sz i = i0; act && i < lim; i += step) {
        const float4 xv = f4_add(ld_global_cs_f4(x4 + i), bv);
        const float4 dv = ld_global_cs_f4(d4 + i);
        const float4 out = make_float4(
            gelu_b_h100(xv.x, dv.x),
            gelu_b_h100(xv.y, dv.y),
            gelu_b_h100(xv.z, dv.z),
            gelu_b_h100(xv.w, dv.w)
        );
        db = f4_add(db, out);
        if (yf4 != nullptr) {
            yf4[i] = out;
        }
        if (yb2 != nullptr) {
            yb2[i] = make_uint2(f2u(out.x, out.y), f2u(out.z, out.w));
        }
    }
    if (v.dbias != nullptr) {
        s_db[ty][0][tx] = db.x;
        s_db[ty][1][tx] = db.y;
        s_db[ty][2][tx] = db.z;
        s_db[ty][3][tx] = db.w;
        __syncthreads();
        if (ty == 0 && act) {
            float r0 = 0.0F;
            float r1 = 0.0F;
            float r2 = 0.0F;
            float r3 = 0.0F;
#pragma unroll
            for (int w = 0; w < kGeluF32By; ++w) {
                r0 += s_db[w][0][tx];
                r1 += s_db[w][1][tx];
                r2 += s_db[w][2][tx];
                r3 += s_db[w][3][tx];
            }
            red_v4_nz(v.dbias + (static_cast<Sz>(col4) << 2U), is_al(v.dbias, 15U), r0, r1, r2, r3);
        }
    }
}

bool gelu_f8_eligible(const GeluErffConfig& c, const GeluBf16G4Views& v, bool bwd) noexcept {
    const bool e = bwd ? (v.dy_bf16 != nullptr && is_al(v.dy_bf16, 15U))
                       : (v.pre_out == nullptr && is_al(v.pre_bf16_out, 15U));
    return (c.rows > 0) && (c.width > 0) && ((c.width & 7) == 0) && (v.x_bf16_in != nullptr) &&
        is_al(v.x_bf16_in, 15U) && (v.y_f32_out == nullptr) && (v.y_bf16_out != nullptr) &&
        is_al(v.y_bf16_out, 15U) && is_al(v.bias, 15U) && e;
}

bool gelu_f32_bwd_eligible(const GeluErffConfig& c, const GeluBf16G4Views& v) noexcept {
    return (c.rows > 0) && (c.width > 0) && ((c.width & 3) == 0) && (v.x_bf16_in == nullptr) &&
        (v.dy_bf16 == nullptr) && (v.x_in != nullptr) && (v.dy != nullptr) &&
        ((v.y_f32_out != nullptr) || (v.y_bf16_out != nullptr)) && is_al(v.x_in, 15U) &&
        is_al(v.dy, 15U) && is_al(v.y_f32_out, 15U) && is_al(v.y_bf16_out, 7U) &&
        is_al(v.bias, 15U);
}

}  // namespace

bool try_launch_v71_gelu_erff_fwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
) {
    if (!gelu_f8_eligible(cfg, v, false)) {
        return false;
    }
    const Sz nb = (static_cast<Sz>(cfg.rows) * static_cast<Sz>(cfg.width >> 3) + 255U) / 256U;
    const auto cap = static_cast<Sz>(std::max(256, query_cur_sm_count() * 12));
    auto fn = (v.pre_bf16_out != nullptr) ? v71_gelu_erff_fwd_bf16_h100_f8_kernel<true>
                                          : v71_gelu_erff_fwd_bf16_h100_f8_kernel<false>;
    fn<<<static_cast<unsigned int>(std::min(nb, cap)), 256U, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_gelu_erff_bwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
) {
    if (gelu_f8_eligible(cfg, v, true)) {
        const unsigned int xe = static_cast<unsigned int>(cfg.width >> 3);
        const unsigned int gx =
            (xe + static_cast<unsigned int>(kGeluF8Bx) - 1U) / static_cast<unsigned int>(kGeluF8Bx);
        const unsigned int rb =
            (static_cast<unsigned int>(cfg.rows) + static_cast<unsigned int>(kGeluF8By) - 1U) /
            static_cast<unsigned int>(kGeluF8By);
        const unsigned int max_ctas =
            static_cast<unsigned int>(std::max(1, detail::query_cur_bwd_sm_count() * 5));
        const unsigned int gy = std::min(rb, std::max(1U, max_ctas / gx));
        const dim3 grid(gx, gy);
        const dim3 block(
            static_cast<unsigned int>(kGeluF8Bx),
            static_cast<unsigned int>(kGeluF8By)
        );
        v71_gelu_erff_bwd_bf16_h100_f8_kernel<<<grid, block, 0U, stream>>>(cfg, v);
        return true;
    }
    if (gelu_f32_bwd_eligible(cfg, v)) {
        const unsigned int w4 = static_cast<unsigned int>(cfg.width >> 2);
        const unsigned int gx = (w4 + static_cast<unsigned int>(kGeluF32Bx) - 1U) /
            static_cast<unsigned int>(kGeluF32Bx);
        const unsigned int rb =
            (static_cast<unsigned int>(cfg.rows) + static_cast<unsigned int>(kGeluF32By) - 1U) /
            static_cast<unsigned int>(kGeluF32By);
        const unsigned int max_ctas =
            static_cast<unsigned int>(std::max(1, detail::query_cur_bwd_sm_count() * 5));
        const unsigned int gy = std::min(rb, std::max(1U, max_ctas / gx));
        const dim3 grid(gx, gy);
        const dim3 block(
            static_cast<unsigned int>(kGeluF32Bx),
            static_cast<unsigned int>(kGeluF32By)
        );
        v71_gelu_erff_bwd_f32_h100_kernel<<<grid, block, 0U, stream>>>(cfg, v);
        return true;
    }
    return false;
}

}  // namespace hydra3::v71::kernels
