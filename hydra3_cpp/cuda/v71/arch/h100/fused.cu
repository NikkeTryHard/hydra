#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kInvSqrt2Pi = 0.39894228040143267794F;
constexpr int kHd64 = 64;
constexpr int kW512Heads = 8;
constexpr int kW512 = kW512Heads * kHd64;
constexpr int kQkThreads = 256;
constexpr int kQkRowsPerCta = kQkThreads / 64;
constexpr float kInvHd64 = 1.0F / static_cast<float>(kHd64);
constexpr int kPmaThreads = 128;
constexpr int kPmaWarps = kPmaThreads / 32;
constexpr int kMaxPmaSeq = 128;
constexpr int kGeluF8Bx = 16;
constexpr int kGeluF8By = 16;
constexpr int kGeluF32Bx = 32;
constexpr int kGeluF32By = 8;
constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float2 u2f2(unsigned int a) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
}

__device__ __forceinline__ unsigned int f2u(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&v);
}

// Abramowitz & Stegun 7.1.26 erfc(|x|/sqrt(2))/2 sharing e = __expf(-0.5*x*x) with GELU pdf.
// Eliminates heavy IEEE erff + expf SIMT stalls on H100 PCIe (51 TFLOPS FP32 SIMT) while keeping
// max absolute error <= 1.5e-7 across all finite x (25,000x tighter than BF16 ULP).
__device__ __forceinline__ float erfc_half_tail(float ax, float e) {
    const float t = __frcp_rn(fmaf(0.3275911F * kInvSqrt2, ax, 1.0F));
    const float p = fmaf(
        fmaf(fmaf(fmaf(1.061405429F, t, -1.453152027F), t, 1.421413741F), t, -0.284496736F),
        t,
        0.254829592F
    );
    return p * (0.5F * t * e);
}

__device__ __forceinline__ float gelu_f_h100(float x) {
    const float tail = erfc_half_tail(fabsf(x), __expf(-0.5F * x * x));
    return x * ((x >= 0.0F) ? (1.0F - tail) : tail);
}

__device__ __forceinline__ float gelu_b_h100(float x, float dy) {
    const float e = __expf(-0.5F * x * x);
    const float tail = erfc_half_tail(fabsf(x), e);
    const float cdf = (x >= 0.0F) ? (1.0F - tail) : tail;
    return dy * fmaf(x, kInvSqrt2Pi * e, cdf);
}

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

__device__ __forceinline__ void atomic_add_nz(float* dst, float val) {
    if (val != 0.0F) {
        atomicAdd(dst, val);
    }
}

__device__ __forceinline__ void red_v4_nz(
    float* dst,
    bool al16,
    float a,
    float b,
    float c,
    float d
) {
    if (a == 0.0F && b == 0.0F && c == 0.0F && d == 0.0F) {
        return;
    }
    if (al16) {
        h100_ptx::red_global_add_v4_f32(dst, a, b, c, d);
    } else {
        atomic_add_nz(dst + 0, a);
        atomic_add_nz(dst + 1, b);
        atomic_add_nz(dst + 2, c);
        atomic_add_nz(dst + 3, d);
    }
}

__device__ __forceinline__ float4 shfl_xor16_f4(float4 v) {
    return make_float4(
        v.x + __shfl_xor_sync(kFullMask, v.x, 16),
        v.y + __shfl_xor_sync(kFullMask, v.y, 16),
        v.z + __shfl_xor_sync(kFullMask, v.z, 16),
        v.w + __shfl_xor_sync(kFullMask, v.w, 16)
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

template <int kStart>
__device__ __forceinline__ float shfl_sum(float val) {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        val += __shfl_xor_sync(kFullMask, val, d);
    }
    return val;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ void f4_acc_dg(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
}

// Hopper single-unpack BF16 QK-RMSNorm backward (H=8, HD=64, W=512): unpacks rx/rd once per row,
// hoists gamma into registers, and launches sm*6 blocks for full wave fill on 114-SM H100.
__global__ __launch_bounds__(kQkThreads, 4) void v71_qk_rmsnorm_bwd_bf16_h100_w512_hd64_kernel(
    QkRmsNormConfig cfg,
    QkRmsNormBf16G4BwdViews v
) {
    __shared__ alignas(16) float s_g[kW512];
    __shared__ alignas(16) float s_red[kQkRowsPerCta][kW512];
    const int tid = static_cast<int>(threadIdx.x);
    const int row_slot = tid >> 6;
    const int col8 = tid & 63;
    const int head = col8 >> 3;
    const int g_base = col8 << 3;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * kW512);
    const int row0 = static_cast<int>(blockIdx.x) * kQkRowsPerCta + row_slot;
    const int row_stride = static_cast<int>(gridDim.x) * kQkRowsPerCta;

#pragma unroll 1
    for (int is_k = 0; is_k < 2; ++is_k) {
        const Bf16* dy_ptr = (is_k != 0) ? v.dk_norm_bf16 : v.dq_norm_bf16;
        if (dy_ptr == nullptr) {
            continue;
        }
        if (is_k != 0) {
            __syncthreads();
        }
        const float* g_ptr = (is_k != 0) ? v.k_gamma : v.q_gamma;
        const float* rstd_ptr = (is_k != 0) ? v.k_rstd : v.q_rstd;
        float* dg_ptr = (is_k != 0) ? v.dk_gamma : v.dq_gamma;
        const bool do_dg = (dg_ptr != nullptr);
        const Sz slice_off = (is_k != 0) ? static_cast<Sz>(2 * kW512) : 0U;

        if (tid < kW512 / 4) {
            reinterpret_cast<float4*>(s_g)[tid] = (g_ptr != nullptr)
                ? reinterpret_cast<const float4*>(g_ptr)[tid]
                : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        }
        __syncthreads();

        const float4* s_g4 = reinterpret_cast<const float4*>(s_g + g_base);
        const float4 g_lo = s_g4[0];
        const float4 g_hi = s_g4[1];
        float4 dg_lo = f4_zero();
        float4 dg_hi = f4_zero();
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const Sz r = static_cast<Sz>(row);
            const Sz x_off = r * static_cast<Sz>(stride) + slice_off;
            const Sz noff = r * static_cast<Sz>(kW512);
            const uint4 rx = reinterpret_cast<const uint4*>(v.qgkv_bf16 + x_off)[col8];
            const uint4 rd = reinterpret_cast<const uint4*>(dy_ptr + noff)[col8];
            const float2 x0 = u2f2(rx.x), x1 = u2f2(rx.y), x2 = u2f2(rx.z), x3 = u2f2(rx.w);
            const float2 d0 = u2f2(rd.x), d1 = u2f2(rd.y), d2 = u2f2(rd.z), d3 = u2f2(rd.w);
            const float rs = (rstd_ptr != nullptr)
                ? rstd_ptr[r * static_cast<Sz>(kW512Heads) + static_cast<Sz>(head)]
                : rsqrtf(
                      shfl_sum<4>(
                          fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y))) +
                          fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x3.x, x3.x, x3.y * x3.y)))
                      ) * kInvHd64 +
                      cfg.eps
                  );
            float dot_gx = fmaf(
                d0.x * g_lo.x,
                x0.x,
                fmaf(d0.y * g_lo.y, x0.y, fmaf(d1.x * g_lo.z, x1.x, (d1.y * g_lo.w) * x1.y))
            );
            dot_gx = fmaf(
                d2.x * g_hi.x,
                x2.x,
                fmaf(
                    d2.y * g_hi.y,
                    x2.y,
                    fmaf(d3.x * g_hi.z, x3.x, fmaf(d3.y * g_hi.w, x3.y, dot_gx))
                )
            );
            if (do_dg) {
                f4_acc_dg(dg_lo, {d0.x, d0.y, d1.x, d1.y}, {x0.x, x0.y, x1.x, x1.y}, rs);
                f4_acc_dg(dg_hi, {d2.x, d2.y, d3.x, d3.y}, {x2.x, x2.y, x3.x, x3.y}, rs);
            }
            const float c = (shfl_sum<4>(dot_gx) * kInvHd64) * rs * rs;
            reinterpret_cast<uint4*>(v.dqgkv_bf16_out + x_off)[col8] = make_uint4(
                f2u(rs * (d0.x * g_lo.x - x0.x * c), rs * (d0.y * g_lo.y - x0.y * c)),
                f2u(rs * (d1.x * g_lo.z - x1.x * c), rs * (d1.y * g_lo.w - x1.y * c)),
                f2u(rs * (d2.x * g_hi.x - x2.x * c), rs * (d2.y * g_hi.y - x2.y * c)),
                f2u(rs * (d3.x * g_hi.z - x3.x * c), rs * (d3.y * g_hi.w - x3.y * c))
            );
        }
        if (do_dg) {
            auto* s_row = reinterpret_cast<float4*>(s_red[row_slot] + g_base);
            s_row[0] = dg_lo;
            s_row[1] = dg_hi;
            __syncthreads();
            for (int c = tid; c < kW512; c += kQkThreads) {
                const float sum = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
                if (sum != 0.0F) {
                    atomicAdd(dg_ptr + c, sum);
                }
            }
        }
    }
}

// Hopper single-read PMA4 forward (head_dim == 64, seeds <= 4): reads K and V once across all
// seeds instead of 4x, caches seed_q in SMEM/regs, and reduces warp outputs in SMEM.
__global__ __launch_bounds__(kPmaThreads, 4) void v71_pma4_fwd_h100_kernel(
    Pma4Config cfg,
    Pma4FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    __shared__ float s_scores[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_q[kPmaWarps][64];
    __shared__ float s_out[kPmaWarps][kPmaWarps][64];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Sz w_sz = static_cast<Sz>(cfg.heads * 64);
    const Sz h_off = static_cast<Sz>(h * 64);
    const Sz kv_b = static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w_sz + h_off;
    const float scale = 0.125F;

    if (warp < cfg.seeds) {
        const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
        s_q[warp][lane] = v.seed_q[q_off + static_cast<Sz>(lane)];
        s_q[warp][lane + 32] = v.seed_q[q_off + static_cast<Sz>(lane + 32)];
    }
    __syncthreads();

    float q0[kPmaWarps], q1[kPmaWarps];
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        q0[s] = (s < cfg.seeds) ? s_q[s][lane] : 0.0F;
        q1[s] = (s < cfg.seeds) ? s_q[s][lane + 32] : 0.0F;
    }
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz k_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float k0 = v.k_proj[k_off + static_cast<Sz>(lane)];
        const float k1 = v.k_proj[k_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float dot = warp_sum_f32(fmaf(q0[s], k0, q1[s] * k1));
                if (lane == 0) {
                    s_scores[s][t] = dot * scale;
                }
            }
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        float mx = -INFINITY;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            mx = fmaxf(mx, s_scores[warp][t]);
        }
        mx = warp_max_f32(mx);
        float sum_e = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float ex = __expf(s_scores[warp][t] - mx);
            s_scores[warp][t] = ex;
            sum_e += ex;
        }
        const float inv_se = __frcp_rn(fmaxf(warp_sum_f32(sum_e), 1.0e-30F));
        const Sz p_base = ((static_cast<Sz>(b) * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)) *
                               static_cast<Sz>(cfg.seeds) +
                           static_cast<Sz>(warp)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float p = s_scores[warp][t] * inv_se;
            s_scores[warp][t] = p;
            if (v.attn_probs != nullptr) {
                v.attn_probs[p_base + static_cast<Sz>(t)] = p;
            }
        }
    }
    __syncthreads();

    float acc0[kPmaWarps]{}, acc1[kPmaWarps]{};
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz v_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float v0 = v.v_proj[v_off + static_cast<Sz>(lane)];
        const float v1 = v.v_proj[v_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float p = s_scores[s][t];
                acc0[s] = fmaf(p, v0, acc0[s]);
                acc1[s] = fmaf(p, v1, acc1[s]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        if (s < cfg.seeds) {
            s_out[warp][s][lane] = acc0[s];
            s_out[warp][s][lane + 32] = acc1[s];
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        const Sz out_off =
            (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(warp)) * w_sz +
            h_off;
        v.pooled_out[out_off + static_cast<Sz>(lane)] = s_out[0][warp][lane] +
            s_out[1][warp][lane] + s_out[2][warp][lane] + s_out[3][warp][lane];
        v.pooled_out[out_off + static_cast<Sz>(lane + 32)] = s_out[0][warp][lane + 32] +
            s_out[1][warp][lane + 32] + s_out[2][warp][lane + 32] + s_out[3][warp][lane + 32];
    }
}

// Hopper single-read PMA4 backward (head_dim == 64, seeds <= 4): reads V and K once across all
// seeds instead of 4x, caches seed_q and d_pooled in SMEM/regs, and reduces d_seed_q in SMEM.
__global__ __launch_bounds__(kPmaThreads, 4) void v71_pma4_bwd_h100_kernel(
    Pma4Config cfg,
    Pma4BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    __shared__ float s_probs[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_dscore[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_q[kPmaWarps][64];
    __shared__ float s_dp[kPmaWarps][64];
    __shared__ float s_dq[kPmaWarps][kPmaWarps][64];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Sz w_sz = static_cast<Sz>(cfg.heads * 64);
    const Sz h_off = static_cast<Sz>(h * 64);
    const Sz kv_b = static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w_sz + h_off;
    const float scale = 0.125F;

    if (warp < cfg.seeds) {
        const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
        const Sz dp_off =
            (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(warp)) * w_sz +
            h_off;
        s_q[warp][lane] = v.seed_q[q_off + static_cast<Sz>(lane)];
        s_q[warp][lane + 32] = v.seed_q[q_off + static_cast<Sz>(lane + 32)];
        s_dp[warp][lane] = v.d_pooled[dp_off + static_cast<Sz>(lane)];
        s_dp[warp][lane + 32] = v.d_pooled[dp_off + static_cast<Sz>(lane + 32)];
    }
    __syncthreads();

    float dp0[kPmaWarps], dp1[kPmaWarps];
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        dp0[s] = (s < cfg.seeds) ? s_dp[s][lane] : 0.0F;
        dp1[s] = (s < cfg.seeds) ? s_dp[s][lane + 32] : 0.0F;
    }
    const Sz bh_base = (static_cast<Sz>(b) * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)) *
        static_cast<Sz>(cfg.seeds);
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz v_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float v0 = v.v_proj[v_off + static_cast<Sz>(lane)];
        const float v1 = v.v_proj[v_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float dp_s = warp_sum_f32(fmaf(dp0[s], v0, dp1[s] * v1));
                if (lane == 0) {
                    const Sz p_idx = (bh_base + static_cast<Sz>(s)) * static_cast<Sz>(cfg.seq_len) +
                        static_cast<Sz>(t);
                    s_probs[s][t] = v.attn_probs[p_idx];
                    s_dscore[s][t] = dp_s;
                }
            }
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        float dot_p = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            dot_p = fmaf(s_probs[warp][t], s_dscore[warp][t], dot_p);
        }
        dot_p = warp_sum_f32(dot_p);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            s_dscore[warp][t] = s_probs[warp][t] * (s_dscore[warp][t] - dot_p) * scale;
        }
    }
    __syncthreads();

    float q0[kPmaWarps], q1[kPmaWarps];
    float dq0[kPmaWarps]{}, dq1[kPmaWarps]{};
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        q0[s] = (s < cfg.seeds) ? s_q[s][lane] : 0.0F;
        q1[s] = (s < cfg.seeds) ? s_q[s][lane + 32] : 0.0F;
    }
    const bool want_dv = (v.d_v_proj != nullptr);
    const bool want_dk = (v.d_k_proj != nullptr);
    const bool want_dq = (v.d_seed_q != nullptr);
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz kv_t = kv_b + static_cast<Sz>(t) * w_sz;
        float dv0 = 0.0F, dv1 = 0.0F, dk0 = 0.0F, dk1 = 0.0F;
        const float k0 = want_dq ? v.k_proj[kv_t + static_cast<Sz>(lane)] : 0.0F;
        const float k1 = want_dq ? v.k_proj[kv_t + static_cast<Sz>(lane + 32)] : 0.0F;
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float p = s_probs[s][t];
                const float ds = s_dscore[s][t];
                dv0 = fmaf(p, dp0[s], dv0);
                dv1 = fmaf(p, dp1[s], dv1);
                dk0 = fmaf(ds, q0[s], dk0);
                dk1 = fmaf(ds, q1[s], dk1);
                if (want_dq) {
                    dq0[s] = fmaf(ds, k0, dq0[s]);
                    dq1[s] = fmaf(ds, k1, dq1[s]);
                }
            }
        }
        if (want_dv) {
            v.d_v_proj[kv_t + static_cast<Sz>(lane)] = dv0;
            v.d_v_proj[kv_t + static_cast<Sz>(lane + 32)] = dv1;
        }
        if (want_dk) {
            v.d_k_proj[kv_t + static_cast<Sz>(lane)] = dk0;
            v.d_k_proj[kv_t + static_cast<Sz>(lane + 32)] = dk1;
        }
    }
    if (want_dq) {
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                s_dq[warp][s][lane] = dq0[s];
                s_dq[warp][s][lane + 32] = dq1[s];
            }
        }
        __syncthreads();
        if (warp < cfg.seeds) {
            const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
            const float sum0 = s_dq[0][warp][lane] + s_dq[1][warp][lane] + s_dq[2][warp][lane] +
                s_dq[3][warp][lane];
            const float sum1 = s_dq[0][warp][lane + 32] + s_dq[1][warp][lane + 32] +
                s_dq[2][warp][lane + 32] + s_dq[3][warp][lane + 32];
            atomic_add_nz(v.d_seed_q + q_off + static_cast<Sz>(lane), sum0);
            atomic_add_nz(v.d_seed_q + q_off + static_cast<Sz>(lane + 32), sum1);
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

bool try_launch_v71_qk_rmsnorm_bwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t stream
) {
    const int w = cfg.heads * cfg.head_dim;
    const int stride = (cfg.qgkv_stride > 0) ? cfg.qgkv_stride : (4 * w);
    const bool ok = (cfg.rows > 0) && (cfg.heads == kW512Heads) && (cfg.head_dim == kHd64) &&
        ((stride & 7) == 0) && (v.qgkv_bf16 != nullptr) &&
        (v.dq_norm_bf16 != nullptr || v.dq_norm == nullptr) &&
        (v.dk_norm_bf16 != nullptr || v.dk_norm == nullptr) && (v.dqgkv_bf16_out != nullptr) &&
        (v.dqgkv_f32_out == nullptr) && (v.dqgkv_gv_in == nullptr) && is_al(v.qgkv_bf16, 15U) &&
        is_al(v.dq_norm_bf16, 15U) && is_al(v.dk_norm_bf16, 15U) && is_al(v.dqgkv_bf16_out, 15U) &&
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kQkRowsPerCta - 1) / kQkRowsPerCta;
    const auto gx =
        static_cast<unsigned int>(std::min(rb, std::max(256, query_cur_sm_count() * 6)));
    v71_qk_rmsnorm_bwd_bf16_h100_w512_hd64_kernel<<<gx, kQkThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_pma4_fwd_h100(
    const Pma4Config& cfg,
    const Pma4FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kPmaWarps || cfg.heads <= 0 || cfg.head_dim != kHd64 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.pooled_out == nullptr) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_fwd_h100_kernel<<<grid, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_pma4_bwd_h100(
    const Pma4Config& cfg,
    const Pma4BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kPmaWarps || cfg.heads <= 0 || cfg.head_dim != kHd64 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.attn_probs == nullptr ||
        v.d_pooled == nullptr) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_bwd_h100_kernel<<<grid, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v71::kernels
