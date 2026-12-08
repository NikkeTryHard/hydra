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

constexpr int kFastRmsW = 512;
constexpr int kRmsThreads = 128;
constexpr int kRmsWarps = kRmsThreads / 32;
constexpr int kOptThreads = 256;
constexpr int kOptWarps = kOptThreads / 32;
constexpr int kMaxMetaSpans = 256;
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

__device__ __forceinline__ uint2 ld_global_cs_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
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

__device__ __forceinline__ void st_global_cs_f4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(ptr),
                 "f"(val.x),
                 "f"(val.y),
                 "f"(val.z),
                 "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_cs_u2(uint2* ptr, uint2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(ptr), "r"(val.x), "r"(val.y)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ float2 u2f2(unsigned int a) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
}

__device__ __forceinline__ unsigned int f2u(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ void unpack_u4_f4x2(uint4 u, float4& v0, float4& v1) {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    const float2 c = u2f2(u.z);
    const float2 d = u2f2(u.w);
    v0 = make_float4(a.x, a.y, b.x, b.y);
    v1 = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ float4 unpack_u2_f4(uint2 u) {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ uint4 pack_f4x2_u4(float4 v0, float4 v1) {
    return make_uint4(f2u(v0.x, v0.y), f2u(v0.z, v0.w), f2u(v1.x, v1.y), f2u(v1.z, v1.w));
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ std::uint32_t warp_sum_u32(std::uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

// One 64-bit SplitMix64 hash supplies 4 independent 16-bit uniform random lanes for float4 SR,
// cutting 64-bit emulated integer multiplies by 4x on Hopper vs scalar per-element hashing.
__device__ __forceinline__ std::uint64_t splitmix64_vec4(
    std::uint64_t seed,
    std::uint32_t step,
    Sz idx4
) {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(idx4) * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

__device__ __forceinline__ __nv_bfloat16 sr_cast_f32_to_bf16(float x, std::uint32_t rand16) {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x7F800000U) {
        return __float2bfloat16(x);
    }
    if (abs_bits >= 0x7F7F0000U) {
        const std::uint32_t sign_hi = (bits >> 16U) & 0x8000U;
        return __ushort_as_bfloat16(static_cast<unsigned short>(sign_hi | 0x7F7FU));
    }
    const std::uint32_t rounded = bits + (rand16 & 0xFFFFU);
    return __ushort_as_bfloat16(static_cast<unsigned short>(rounded >> 16U));
}

__device__ __forceinline__ float lr_from_grp(const CautiousAdamWConfig& cfg, std::uint8_t grp) {
    return (grp == 0U) ? cfg.lr_enc : ((grp == 1U) ? cfg.lr_scorer : cfg.lr_critic);
}

__device__ __forceinline__ float wd_rate_from_grp(
    const CautiousAdamWConfig& cfg,
    std::uint8_t grp
) {
    return (grp == 2U && cfg.weight_decay_critic >= 0.0F) ? cfg.weight_decay_critic
                                                          : cfg.weight_decay;
}

// Hopper 8-CTA/SM single-unpack BF16 RMSNorm forward (width <= 512, 16B aligned).
// Hoists gamma into registers once per CTA and unpacks x once per row (zero double-unpack).
__global__ __launch_bounds__(kRmsThreads, 8) void v71_rmsnorm_fwd_bf16_h100_kernel(
    RmsNormConfig c,
    RmsNormBf16G4FwdViews v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsWarps;
    const Sz w_sz = static_cast<Sz>(c.width);
    const int w8 = c.width >> 3;
    const int w4 = c.width >> 2;
    const float inv_w = 1.0F / static_cast<float>(c.width);
    const auto* g4 = reinterpret_cast<const float4*>(v.gamma);

    float4 g[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = ((lane + (k >> 1) * 32) << 1) | (k & 1);
        g[k] = load_g4(g4, i4, w4);
    }

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff = static_cast<Sz>(row) * w_sz;
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
        auto* y8 =
            (v.y_bf16_out != nullptr) ? reinterpret_cast<uint4*>(v.y_bf16_out + roff) : nullptr;
        auto* y4 =
            (v.y_f32_out != nullptr) ? reinterpret_cast<float4*>(v.y_f32_out + roff) : nullptr;
        float4 x[4];
        const uint4 u0 = (lane < w8) ? x8[lane] : uint4{};
        const uint4 u1 = (lane + 32 < w8) ? x8[lane + 32] : uint4{};
        unpack_u4_f4x2(u0, x[0], x[1]);
        unpack_u4_f4x2(u1, x[2], x[3]);
        const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
            dot4_f32(x[3], x[3]);
        const float rs = rsqrtf(warp_sum_f32(sq) * inv_w + c.eps);
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[row] = rs;
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int i8 = lane + grp * 32;
            if (i8 < w8) {
                const int j = grp * 2;
                const float4 o0 = f4_scale(f4_mul(x[j], g[j]), rs);
                const float4 o1 = f4_scale(f4_mul(x[j + 1], g[j + 1]), rs);
                if (y4 != nullptr) {
                    y4[i8 * 2] = o0;
                    y4[i8 * 2 + 1] = o1;
                }
                if (y8 != nullptr) {
                    y8[i8] = pack_f4x2_u4(o0, o1);
                }
            }
        }
    }
}

// Hopper 4-CTA/SM zero-SMEM register-resident mixed-dtype RMSNorm backward (width <= 512).
// Holds gamma[4], dgamma[4], and single-unpacked x[4]/dy[4] 100% in registers (0 SMEM ops in the
// row loop), uses streaming ld.global.cs on dead-after-read x and dy, reduces dgamma once in the
// CTA epilogue across 4 warps, and emits fire-and-forget red.global.v4.f32.add.
constexpr int kRmsBwdH100MinBlocks = 4;

template <bool kXbf, bool kDybf>
__global__ __launch_bounds__(
    kRmsThreads,
    kRmsBwdH100MinBlocks
) void v71_rmsnorm_bwd_bf16_h100_kernel(RmsNormConfig c, RmsNormBf16G4BwdViews v) {
    __shared__ float s_dg[kRmsWarps][4][4][32];
    constexpr bool kPack8 = kXbf && kDybf;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int r_str = static_cast<int>(gridDim.x) * kRmsWarps;
    const Sz w_sz = static_cast<Sz>(c.width);
    const int w8 = c.width >> 3;
    const int w4 = c.width >> 2;
    const float iw = 1.0F / static_cast<float>(c.width);
    const bool do_dg = (v.dgamma != nullptr);
    const bool wd = (v.dot_dx_x_out != nullptr);
    const bool emit_dx = (v.dx_f32 != nullptr) || (v.dx_bf16 != nullptr) || wd;
    const bool g_al16 = is_al(v.gamma, 15U);

    auto col_i4 = [lane](int k) -> int {
        if constexpr (kPack8) {
            return ((lane + (k >> 1) * 32) << 1) | (k & 1);
        } else {
            return lane + k * 32;
        }
    };

    float4 g[4];
    float4 dg[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i4 = col_i4(k);
        if (v.gamma != nullptr && i4 < w4) {
            if (g_al16) {
                g[k] = __ldg(reinterpret_cast<const float4*>(v.gamma) + i4);
            } else {
                const int col0 = i4 << 2;
                g[k] = make_float4(
                    v.gamma[col0 + 0],
                    v.gamma[col0 + 1],
                    v.gamma[col0 + 2],
                    v.gamma[col0 + 3]
                );
            }
        } else {
            g[k] = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        }
        dg[k] = f4_zero();
    }

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff = static_cast<Sz>(row) * w_sz;
        float4 x[4];
        float4 d[4];
        if constexpr (kPack8) {
            const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
            const auto* d8 = reinterpret_cast<const uint4*>(v.dy_bf16_in + roff);
            const uint4 xu0 = (lane < w8) ? ld_global_cs_u4(x8 + lane) : uint4{};
            const uint4 xu1 = (lane + 32 < w8) ? ld_global_cs_u4(x8 + lane + 32) : uint4{};
            const uint4 du0 = (lane < w8) ? ld_global_cs_u4(d8 + lane) : uint4{};
            const uint4 du1 = (lane + 32 < w8) ? ld_global_cs_u4(d8 + lane + 32) : uint4{};
            unpack_u4_f4x2(xu0, x[0], x[1]);
            unpack_u4_f4x2(xu1, x[2], x[3]);
            unpack_u4_f4x2(du0, d[0], d[1]);
            unpack_u4_f4x2(du1, d[2], d[3]);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i4 = lane + k * 32;
                if constexpr (kXbf) {
                    const auto* x2 = reinterpret_cast<const uint2*>(v.x_bf16_in + roff);
                    x[k] = (i4 < w4) ? unpack_u2_f4(ld_global_cs_u2(x2 + i4)) : f4_zero();
                } else {
                    const auto* x4 = reinterpret_cast<const float4*>(v.x_in + roff);
                    x[k] = (i4 < w4) ? ld_global_cs_f4(x4 + i4) : f4_zero();
                }
                if constexpr (kDybf) {
                    const auto* d2 = reinterpret_cast<const uint2*>(v.dy_bf16_in + roff);
                    d[k] = (i4 < w4) ? unpack_u2_f4(ld_global_cs_u2(d2 + i4)) : f4_zero();
                } else {
                    const auto* d4 = reinterpret_cast<const float4*>(v.dy + roff);
                    d[k] = (i4 < w4) ? ld_global_cs_f4(d4 + i4) : f4_zero();
                }
            }
        }

        float rs = (v.rstd != nullptr) ? __ldg(v.rstd + row) : 0.0F;
        if (v.rstd == nullptr) {
            const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
                dot4_f32(x[3], x[3]);
            rs = rsqrtf(warp_sum_f32(sq) * iw + c.eps);
        }

        float gx = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            gx += dot4_f32(f4_mul(d[k], g[k]), x[k]);
            if (do_dg) {
                dg[k] = f4_fma_s(rs, f4_mul(d[k], x[k]), dg[k]);
            }
        }
        const float cc = (warp_sum_f32(gx) * iw) * rs * rs;

        if (emit_dx) {
            auto* dx4 =
                (v.dx_f32 != nullptr) ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
            float dxx = 0.0F;
            if constexpr (kPack8) {
                auto* dx8 =
                    (v.dx_bf16 != nullptr) ? reinterpret_cast<uint4*>(v.dx_bf16 + roff) : nullptr;
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    const int i8 = lane + grp * 32;
                    if (i8 < w8) {
                        const int j = grp * 2;
                        const float4 dv0 = f4_scale(f4_fma_s(-cc, x[j], f4_mul(d[j], g[j])), rs);
                        const float4 dv1 =
                            f4_scale(f4_fma_s(-cc, x[j + 1], f4_mul(d[j + 1], g[j + 1])), rs);
                        if (wd) {
                            dxx += dot4_f32(dv0, x[j]) + dot4_f32(dv1, x[j + 1]);
                        }
                        float4 o0 = dv0;
                        float4 o1 = dv1;
                        if (dx4 != nullptr) {
                            if (c.accumulate_dx) {
                                o0 = f4_add(dx4[i8 * 2], o0);
                                o1 = f4_add(dx4[i8 * 2 + 1], o1);
                            }
                            dx4[i8 * 2] = o0;
                            dx4[i8 * 2 + 1] = o1;
                        }
                        if (dx8 != nullptr) {
                            dx8[i8] = pack_f4x2_u4(o0, o1);
                        }
                    }
                }
            } else {
                auto* dx2 =
                    (v.dx_bf16 != nullptr) ? reinterpret_cast<uint2*>(v.dx_bf16 + roff) : nullptr;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i4 = lane + k * 32;
                    if (i4 < w4) {
                        const float4 dv = f4_scale(f4_fma_s(-cc, x[k], f4_mul(d[k], g[k])), rs);
                        if (wd) {
                            dxx += dot4_f32(dv, x[k]);
                        }
                        float4 ov = dv;
                        if (dx4 != nullptr) {
                            if (c.accumulate_dx) {
                                ov = f4_add(dx4[i4], ov);
                            }
                            dx4[i4] = ov;
                        }
                        if (dx2 != nullptr) {
                            dx2[i4] = make_uint2(f2u(ov.x, ov.y), f2u(ov.z, ov.w));
                        }
                    }
                }
            }
            if (wd) {
                dxx = warp_sum_f32(dxx);
                if (lane == 0) {
                    v.dot_dx_x_out[row] = dxx;
                }
            }
        }
    }

    if (do_dg) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_dg[warp][k][0][lane] = dg[k].x;
            s_dg[warp][k][1][lane] = dg[k].y;
            s_dg[warp][k][2][lane] = dg[k].z;
            s_dg[warp][k][3][lane] = dg[k].w;
        }
        __syncthreads();
        const int i4_ep = col_i4(warp);
        if (i4_ep < w4) {
            const float s0 = s_dg[0][warp][0][lane] + s_dg[1][warp][0][lane] +
                s_dg[2][warp][0][lane] + s_dg[3][warp][0][lane];
            const float s1 = s_dg[0][warp][1][lane] + s_dg[1][warp][1][lane] +
                s_dg[2][warp][1][lane] + s_dg[3][warp][1][lane];
            const float s2 = s_dg[0][warp][2][lane] + s_dg[1][warp][2][lane] +
                s_dg[2][warp][2][lane] + s_dg[3][warp][2][lane];
            const float s3 = s_dg[0][warp][3][lane] + s_dg[1][warp][3][lane] +
                s_dg[2][warp][3][lane] + s_dg[3][warp][3][lane];
            if (s0 != 0.0F || s1 != 0.0F || s2 != 0.0F || s3 != 0.0F) {
                float* dst = v.dgamma + (i4_ep << 2);
                if (is_al(v.dgamma, 15U)) {
                    h100_ptx::red_global_add_v4_f32(dst, s0, s1, s2, s3);
                } else {
                    if (s0 != 0.0F) {
                        atomicAdd(dst + 0, s0);
                    }
                    if (s1 != 0.0F) {
                        atomicAdd(dst + 1, s1);
                    }
                    if (s2 != 0.0F) {
                        atomicAdd(dst + 2, s2);
                    }
                    if (s3 != 0.0F) {
                        atomicAdd(dst + 3, s3);
                    }
                }
            }
        }
    }
}

// Hopper vectorized float4 gradient norm squared + non-finite detector with fused FP64 grad_scale.
__global__ __launch_bounds__(kOptThreads, 4) void v71_grad_norm_sq_h100_kernel(
    const float* __restrict__ grad_f32,
    Sz total_numel,
    float* __restrict__ d_norm_sq_out,
    std::uint32_t* __restrict__ d_nonfinite_out,
    float grad_scale
) {
    __shared__ double s_sq[kOptWarps];
    __shared__ std::uint32_t s_bad[kOptWarps];

    const Sz tid =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * static_cast<Sz>(blockDim.x);
    const Sz n4 = total_numel >> 2U;
    const auto* g4 = reinterpret_cast<const float4*>(grad_f32);

    double local_sq = 0.0;
    std::uint32_t bad = 0U;
    auto acc_g = [&](float g) {
        if (!isfinite(g)) {
            bad = 1U;
        } else {
            const double gd = static_cast<double>(g);
            local_sq += gd * gd;
        }
    };
    for (Sz i = tid; i < n4; i += stride) {
        const float4 gv = g4[i];
        acc_g(gv.x);
        acc_g(gv.y);
        acc_g(gv.z);
        acc_g(gv.w);
    }
    const Sz tail = n4 << 2U;
    if (tail + tid < total_numel) {
        acc_g(grad_f32[tail + tid]);
    }

    local_sq = warp_sum_f64(local_sq);
    const std::uint32_t warp_bad = (__ballot_sync(kFullMask, bad != 0U) != 0U) ? 1U : 0U;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sq[warp] = local_sq;
        s_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        double tot_sq = 0.0;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < kOptWarps; ++w) {
            tot_sq += s_sq[w];
            any_bad |= s_bad[w];
        }
        const double gs = static_cast<double>(grad_scale);
        tot_sq *= gs * gs;
        const float tot_f32 = static_cast<float>(tot_sq);
        if (any_bad != 0U || !isfinite(grad_scale) || !isfinite(tot_f32)) {
            if (d_nonfinite_out != nullptr) {
                atomicOr(d_nonfinite_out, 1U);
            }
            if (d_norm_sq_out != nullptr) {
                atomicAdd(d_norm_sq_out, INFINITY);
            }
        } else if (d_norm_sq_out != nullptr && tot_f32 > 0.0F) {
            atomicAdd(d_norm_sq_out, tot_f32);
        }
    }
}

// Hopper L2-resident float4 Cautious AdamW + 4-way Fair Cast SR kernel:
// uses sm*64 blocks (~33.3 MiB active wave < 50 MiB H100 L2) so Pass-1 grad+m stays L2-resident
// into Pass 2, streaming ld.global.cs/st.global.cs on Pass-2 traffic, optional SMEM-staged
// AdamWMetaSpan table eliminating 55.8 MB lr_group/wd_mask HBM reads, and one SplitMix64 per f4.
__global__ __launch_bounds__(kOptThreads, 4) void v71_cautious_adamw_step_h100_kernel(
    CautiousAdamWConfig cfg,
    CautiousAdamWViews v,
    float bc1_inv,
    float bc2_inv
) {
    if (v.nonfinite_flag != nullptr && *v.nonfinite_flag != 0U) {
        return;
    }
    float clip_scale = 1.0F;
    if (v.grad_norm_sq != nullptr) {
        const float gn_sq = *v.grad_norm_sq;
        if (!isfinite(gn_sq)) {
            return;
        }
        if (cfg.max_grad_norm > 0.0F) {
            const float grad_norm = sqrtf(fmaxf(gn_sq, 0.0F));
            if (grad_norm > cfg.max_grad_norm) {
                clip_scale = cfg.max_grad_norm / grad_norm;
            }
        }
    }

    const float eff_scale = clip_scale * cfg.grad_scale;

    const Sz n4 = cfg.total_numel >> 2U;
    const Sz grid = static_cast<Sz>(gridDim.x);
    const Sz chunk4 = (n4 + grid - 1U) / grid;
    const Sz start4 = static_cast<Sz>(blockIdx.x) * chunk4;
    const Sz end4 = (start4 + chunk4 < n4) ? (start4 + chunk4) : n4;
    const bool handle_tail = (blockIdx.x == gridDim.x - 1U);
    const Sz tail_start = n4 << 2U;
    if (start4 >= n4 && (!handle_tail || tail_start >= cfg.total_numel)) {
        return;
    }

    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz bdim = static_cast<Sz>(blockDim.x);
    const float one_m_b1 = 1.0F - cfg.beta1;
    const float one_m_b2 = 1.0F - cfg.beta2;
    const std::uint32_t eff_step = (cfg.step > 0U) ? cfg.step : 1U;

    const auto* grad4 = reinterpret_cast<const float4*>(v.grad_f32);
    auto* m4 = reinterpret_cast<float4*>(v.m_f32);
    auto* v4 = reinterpret_cast<float4*>(v.v_f32);
    auto* p4 = reinterpret_cast<float4*>(v.param_f32);
    const auto* anc4 =
        (v.anchor_f32 != nullptr) ? reinterpret_cast<const float4*>(v.anchor_f32) : nullptr;
    auto* pb4 = (v.param_bf16 != nullptr) ? reinterpret_cast<uint2*>(v.param_bf16) : nullptr;
    const auto* grp4 =
        (v.lr_group_id != nullptr) ? reinterpret_cast<const uchar4*>(v.lr_group_id) : nullptr;
    const auto* wd4 =
        (v.apply_wd_mask != nullptr) ? reinterpret_cast<const uchar4*>(v.apply_wd_mask) : nullptr;

    __shared__ std::uint32_t s_align[kOptWarps];
    __shared__ std::uint32_t s_active[kOptWarps];
    __shared__ float s_cautious_scale;
    __shared__ AdamWMetaSpan s_spans[kMaxMetaSpans];

    const bool use_spans = (v.meta_spans != nullptr) && (v.num_meta_spans > 0) &&
        (v.num_meta_spans <= kMaxMetaSpans) && (cfg.total_numel <= static_cast<Sz>(0xFFFFFFFFU));
    const int last_sp = use_spans ? (v.num_meta_spans - 1) : 0;
    if (use_spans) {
        if (static_cast<int>(tid) < v.num_meta_spans) {
            s_spans[tid] = v.meta_spans[tid];
        }
        __syncthreads();
    }

    auto find_span = [&](Sz elem) -> int {
        int lo = 0;
        int hi = last_sp;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (elem < static_cast<Sz>(s_spans[mid].end_elem)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    };

    auto span_at = [&](Sz ek, int& lsp) -> AdamWMetaSpan {
        while (lsp < last_sp && ek >= static_cast<Sz>(s_spans[lsp].end_elem)) {
            ++lsp;
        }
        return s_spans[lsp];
    };

    auto lookup_grp4 = [&](Sz i4, int& sp) -> uchar4 {
        const Sz e0 = i4 << 2U;
        while (sp < last_sp && e0 >= static_cast<Sz>(s_spans[sp].end_elem)) {
            ++sp;
        }
        const AdamWMetaSpan cur = s_spans[sp];
        if (e0 + 3U < static_cast<Sz>(cur.end_elem) || sp == last_sp) {
            return make_uchar4(cur.lr_group, cur.lr_group, cur.lr_group, cur.lr_group);
        }
        int lsp = sp;
        const std::uint8_t g0 = span_at(e0 + 0U, lsp).lr_group;
        const std::uint8_t g1 = span_at(e0 + 1U, lsp).lr_group;
        const std::uint8_t g2 = span_at(e0 + 2U, lsp).lr_group;
        const std::uint8_t g3 = span_at(e0 + 3U, lsp).lr_group;
        sp = lsp;
        return make_uchar4(g0, g1, g2, g3);
    };

    auto lookup_meta4 = [&](Sz i4, int& sp, uchar4& gp, uchar4& wd) {
        const Sz e0 = i4 << 2U;
        while (sp < last_sp && e0 >= static_cast<Sz>(s_spans[sp].end_elem)) {
            ++sp;
        }
        const AdamWMetaSpan cur = s_spans[sp];
        if (e0 + 3U < static_cast<Sz>(cur.end_elem) || sp == last_sp) {
            gp = make_uchar4(cur.lr_group, cur.lr_group, cur.lr_group, cur.lr_group);
            wd = make_uchar4(cur.wd_mode, cur.wd_mode, cur.wd_mode, cur.wd_mode);
            return;
        }
        int lsp = sp;
        const AdamWMetaSpan s0 = span_at(e0 + 0U, lsp);
        const AdamWMetaSpan s1 = span_at(e0 + 1U, lsp);
        const AdamWMetaSpan s2 = span_at(e0 + 2U, lsp);
        const AdamWMetaSpan s3 = span_at(e0 + 3U, lsp);
        sp = lsp;
        gp = make_uchar4(s0.lr_group, s1.lr_group, s2.lr_group, s3.lr_group);
        wd = make_uchar4(s0.wd_mode, s1.wd_mode, s2.wd_mode, s3.wd_mode);
    };

    const int sp0 = (use_spans && start4 + tid < end4) ? find_span((start4 + tid) << 2U) : 0;

    float cautious_scale = 1.0F;
    if (cfg.cautious) {
        std::uint32_t loc_aligned = 0U;
        std::uint32_t loc_active = 0U;
        auto tally = [&](float g_raw, float m_old, std::uint8_t grp) {
            const float lr = lr_from_grp(cfg, grp);
            const float g = g_raw * eff_scale;
            if (lr > 0.0F && g != 0.0F) {
                ++loc_active;
                const float m_new = fmaf(cfg.beta1, m_old, one_m_b1 * g);
                if (m_new * g > 0.0F) {
                    ++loc_aligned;
                }
            }
        };
        int sp = sp0;
        for (Sz i4 = start4 + tid; i4 < end4; i4 += bdim) {
            const float4 gv = grad4[i4];
            const float4 mv = m4[i4];
            const uchar4 gp = use_spans
                ? lookup_grp4(i4, sp)
                : ((grp4 != nullptr) ? grp4[i4] : make_uchar4(0U, 0U, 0U, 0U));
            tally(gv.x, mv.x, gp.x);
            tally(gv.y, mv.y, gp.y);
            tally(gv.z, mv.z, gp.z);
            tally(gv.w, mv.w, gp.w);
        }
        if (handle_tail && tail_start + tid < cfg.total_numel) {
            const Sz idx = tail_start + tid;
            const std::uint8_t gp = use_spans
                ? s_spans[find_span(idx)].lr_group
                : ((v.lr_group_id != nullptr) ? v.lr_group_id[idx] : 0U);
            tally(v.grad_f32[idx], v.m_f32[idx], gp);
        }
        loc_aligned = warp_sum_u32(loc_aligned);
        loc_active = warp_sum_u32(loc_active);
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        if (lane == 0) {
            s_align[warp] = loc_aligned;
            s_active[warp] = loc_active;
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            std::uint32_t tot_aligned = 0U;
            std::uint32_t tot_active = 0U;
#pragma unroll
            for (int w = 0; w < kOptWarps; ++w) {
                tot_aligned += s_align[w];
                tot_active += s_active[w];
            }
            const float phi = (tot_active > 0U)
                ? (static_cast<float>(tot_aligned) / static_cast<float>(tot_active))
                : 1.0F;
            s_cautious_scale = __frcp_rn(fmaxf(phi, 1.0e-3F));
        }
        __syncthreads();
        cautious_scale = s_cautious_scale;
    }

    auto step_one = [&](float w_old,
                        float g_raw,
                        float& m_val,
                        float& v_val,
                        float anc_val,
                        std::uint8_t grp,
                        std::uint8_t wd_mode) -> float {
        const float lr = lr_from_grp(cfg, grp);
        if (lr <= 0.0F) {
            return w_old;
        }
        const float g = g_raw * eff_scale;
        const float m_new = fmaf(cfg.beta1, m_val, one_m_b1 * g);
        const float v_new = fmaf(cfg.beta2, v_val, one_m_b2 * g * g);
        m_val = m_new;
        v_val = v_new;

        const float m_hat = m_new * bc1_inv;
        const float v_hat = v_new * bc2_inv;
        const float u_raw = m_hat * __frcp_rn(sqrtf(fmaxf(v_hat, 0.0F)) + cfg.eps);
        const float upd =
            cfg.cautious ? ((m_new * g > 0.0F) ? (u_raw * cautious_scale) : 0.0F) : u_raw;
        const float wd_rate = wd_rate_from_grp(cfg, grp);
        const bool wd_active =
            !cfg.cautious || (cfg.cautious_wd ? (g != 0.0F && u_raw * w_old > 0.0F) : (g != 0.0F));
        float w_new = w_old;
        if (wd_mode == 1U) {
            if (wd_rate > 0.0F && wd_active) {
                w_new = fmaf(-lr * wd_rate, w_old, w_new);
            }
            if (anc4 != nullptr && cfg.anchor_wd > 0.0F) {
                w_new = fmaf(-lr * cfg.anchor_wd, w_old - anc_val, w_new);
            }
        } else if (wd_mode == 2U) {
            if (cfg.norm_wd > 0.0F && wd_active) {
                w_new = fmaf(-lr * cfg.norm_wd, w_old - 1.0F, w_new);
            }
        }
        return fmaf(-lr, upd, w_new);
    };

    int sp = sp0;
    for (Sz i4 = start4 + tid; i4 < end4; i4 += bdim) {
        const float4 gv = ld_global_cs_f4(grad4 + i4);
        float4 mv = ld_global_cs_f4(m4 + i4);
        float4 vv = ld_global_cs_f4(v4 + i4);
        const float4 wv = ld_global_cs_f4(p4 + i4);
        const float4 av = (anc4 != nullptr) ? ld_global_cs_f4(anc4 + i4) : f4_zero();
        uchar4 gp{};
        uchar4 wd{};
        if (use_spans) {
            lookup_meta4(i4, sp, gp, wd);
        } else {
            gp = (grp4 != nullptr) ? grp4[i4] : make_uchar4(0U, 0U, 0U, 0U);
            wd = (wd4 != nullptr) ? wd4[i4] : make_uchar4(1U, 1U, 1U, 1U);
        }

        const float4 wn{
            step_one(wv.x, gv.x, mv.x, vv.x, av.x, gp.x, wd.x),
            step_one(wv.y, gv.y, mv.y, vv.y, av.y, gp.y, wd.y),
            step_one(wv.z, gv.z, mv.z, vv.z, av.z, gp.z, wd.z),
            step_one(wv.w, gv.w, mv.w, vv.w, av.w, gp.w, wd.w),
        };
        st_global_cs_f4(m4 + i4, mv);
        st_global_cs_f4(v4 + i4, vv);
        const std::uint32_t chg_mask = ((wn.x != wv.x) ? 1U : 0U) | ((wn.y != wv.y) ? 2U : 0U) |
            ((wn.z != wv.z) ? 4U : 0U) | ((wn.w != wv.w) ? 8U : 0U);
        if (chg_mask != 0U) {
            st_global_cs_f4(p4 + i4, wn);
            if (pb4 != nullptr) {
                uint2 out_b{};
                if (cfg.fair_cast_sr) {
                    const std::uint64_t r64 = splitmix64_vec4(cfg.sr_seed, eff_step, i4);
                    const __nv_bfloat16 b0 =
                        sr_cast_f32_to_bf16(wn.x, static_cast<std::uint32_t>(r64));
                    const __nv_bfloat16 b1 =
                        sr_cast_f32_to_bf16(wn.y, static_cast<std::uint32_t>(r64 >> 16U));
                    const __nv_bfloat16 b2 =
                        sr_cast_f32_to_bf16(wn.z, static_cast<std::uint32_t>(r64 >> 32U));
                    const __nv_bfloat16 b3 =
                        sr_cast_f32_to_bf16(wn.w, static_cast<std::uint32_t>(r64 >> 48U));
                    const __nv_bfloat162 lo{b0, b1};
                    const __nv_bfloat162 hi{b2, b3};
                    out_b = make_uint2(
                        *reinterpret_cast<const unsigned int*>(&lo),
                        *reinterpret_cast<const unsigned int*>(&hi)
                    );
                } else {
                    out_b = make_uint2(f2u(wn.x, wn.y), f2u(wn.z, wn.w));
                }
                if (chg_mask == 0xFU) {
                    st_global_cs_u2(pb4 + i4, out_b);
                } else {
                    // Write only changed lanes so frozen/zero-grad siblings stay bit-exact without
                    // reading potentially uninitialized BF16 shadow buffers.
                    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&out_b.x);
                    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&out_b.y);
                    __nv_bfloat16* const pb_lane = v.param_bf16 + (i4 * 4U);
                    if ((chg_mask & 1U) != 0U) {
                        pb_lane[0] = lo.x;
                    }
                    if ((chg_mask & 2U) != 0U) {
                        pb_lane[1] = lo.y;
                    }
                    if ((chg_mask & 4U) != 0U) {
                        pb_lane[2] = hi.x;
                    }
                    if ((chg_mask & 8U) != 0U) {
                        pb_lane[3] = hi.y;
                    }
                }
            }
        }
    }

    if (handle_tail && tail_start + tid < cfg.total_numel) {
        const Sz idx = tail_start + tid;
        float m_val = v.m_f32[idx];
        float v_val = v.v_f32[idx];
        const float w_old = v.param_f32[idx];
        const float anc_val = (v.anchor_f32 != nullptr) ? v.anchor_f32[idx] : 0.0F;
        std::uint8_t gp = 0U;
        std::uint8_t wd = 1U;
        if (use_spans) {
            const AdamWMetaSpan ms = s_spans[find_span(idx)];
            gp = ms.lr_group;
            wd = ms.wd_mode;
        } else {
            gp = (v.lr_group_id != nullptr) ? v.lr_group_id[idx] : 0U;
            wd = (v.apply_wd_mask != nullptr) ? v.apply_wd_mask[idx] : 1U;
        }
        const float w_new = step_one(w_old, v.grad_f32[idx], m_val, v_val, anc_val, gp, wd);
        v.m_f32[idx] = m_val;
        v.v_f32[idx] = v_val;
        if (w_new != w_old) {
            v.param_f32[idx] = w_new;
            if (v.param_bf16 != nullptr) {
                if (cfg.fair_cast_sr) {
                    const std::uint64_t r64 = splitmix64_vec4(cfg.sr_seed, eff_step, idx);
                    v.param_bf16[idx] = sr_cast_f32_to_bf16(w_new, static_cast<std::uint32_t>(r64));
                } else {
                    v.param_bf16[idx] = __float2bfloat16(w_new);
                }
            }
        }
    }
    h100_ptx::pdl_launch_dependents();
}

// Hopper dual-matrix warp-per-row SimBaV2 unit-L2 projection (cols == 512) with PDL overlap.
// Holds each 512-wide row in 16 regs (4x float4), zero __syncthreads(), bit-exact skip guard,
// and coalesced uint2 BF16 stores.
__global__ __launch_bounds__(kRmsThreads, 8) void v71_simbav2_weight_l2_proj_dual_h100_kernel(
    SimBaV2DualProjConfig cfg,
    SimBaV2DualProjViews v
) {
    h100_ptx::pdl_wait_prior_grid();
    if (v.nonfinite_flag != nullptr && *v.nonfinite_flag != 0U) {
        return;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_g = static_cast<int>(blockIdx.x) * kRmsWarps + warp;
    const int mat_idx = (row_g >= cfg.rows) ? 1 : 0;
    const int r = (mat_idx == 0) ? row_g : (row_g - cfg.rows);
    float* wf = (mat_idx == 0) ? v.w1_f32 : v.w2_f32;
    Bf16* wb = (mat_idx == 0) ? v.w1_bf16 : v.w2_bf16;
    const float* gf = (mat_idx == 0) ? v.g1_f32 : v.g2_f32;
    if (wf == nullptr || r >= cfg.rows) {
        return;
    }

    const Sz off4 = static_cast<Sz>(r) * 128U;
    auto* w4 = reinterpret_cast<float4*>(wf) + off4;
    const auto* g4 = (gf != nullptr) ? (reinterpret_cast<const float4*>(gf) + off4) : nullptr;
    float4 wv[4];
    float sq = 0.0F;
    bool g_nz = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = lane + k * 32;
        wv[k] = w4[i];
        sq += dot4_f32(wv[k], wv[k]);
        if (g4 != nullptr) {
            const float4 gv = g4[i];
            g_nz = g_nz || (gv.x != 0.0F || gv.y != 0.0F || gv.z != 0.0F || gv.w != 0.0F);
        }
    }
    const float tot_sq = warp_sum_f32(sq);
    if (g4 != nullptr && (__any_sync(kFullMask, g_nz) == 0) && fabsf(tot_sq - 1.0F) <= 1.0e-5F) {
        return;
    }
    const float inv_norm = __frcp_rn(fmaxf(sqrtf(fmaxf(tot_sq, 0.0F)), fmaxf(cfg.eps, 1.0e-12F)));
    auto* wb2 = (wb != nullptr) ? (reinterpret_cast<uint2*>(wb) + off4) : nullptr;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = lane + k * 32;
        const float4 p = f4_scale(wv[k], inv_norm);
        w4[i] = p;
        if (wb2 != nullptr) {
            wb2[i] = make_uint2(f2u(p.x, p.y), f2u(p.z, p.w));
        }
    }
}

}  // namespace

bool try_launch_v71_rmsnorm_fwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) &&
        ((cfg.width & 7) == 0) && (v.x_bf16_in != nullptr) && is_al(v.x_bf16_in, 15U) &&
        is_al(v.y_f32_out, 15U) && is_al(v.y_bf16_out, 15U) && is_al(v.gamma, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const int cap = std::max(1, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_rmsnorm_fwd_bf16_h100_kernel<<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_launch_v71_rmsnorm_bwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t stream
) {
    const bool x_bf = (v.x_bf16_in != nullptr);
    const bool dy_bf = (v.dy_bf16_in != nullptr);
    const bool has_x = x_bf || (v.x_in != nullptr);
    const bool has_dy = dy_bf || (v.dy != nullptr);
    const bool pack8 = x_bf && dy_bf;
    const bool w_ok = pack8 ? ((cfg.width & 7) == 0) : ((cfg.width & 3) == 0);
    const bool x_ok = x_bf ? is_al(v.x_bf16_in, pack8 ? 15U : 7U) : is_al(v.x_in, 15U);
    const bool dy_ok = dy_bf ? is_al(v.dy_bf16_in, pack8 ? 15U : 7U) : is_al(v.dy, 15U);
    const bool dx_bf_ok = is_al(v.dx_bf16, pack8 ? 15U : 7U);
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) && w_ok &&
        has_x && has_dy && x_ok && dy_ok && is_al(v.dx_f32, 15U) && dx_bf_ok;
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const int cap = std::max(1, detail::query_cur_bwd_sm_count() * 4);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    if (x_bf && dy_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<true, true><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else if (x_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<true, false><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else if (dy_bf) {
        v71_rmsnorm_bwd_bf16_h100_kernel<false, true><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_rmsnorm_bwd_bf16_h100_kernel<false, false><<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_launch_v71_grad_norm_sq_h100(
    const float* grad_f32,
    Sz total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t stream,
    float grad_scale
) {
    if (total_numel == 0U || grad_f32 == nullptr || !is_al(grad_f32, 15U) ||
        (d_norm_sq_out == nullptr && d_nonfinite_out == nullptr)) {
        return false;
    }
    const Sz work = (total_numel + 3U) >> 2U;
    const Sz need = (work + static_cast<Sz>(kOptThreads) - 1U) / static_cast<Sz>(kOptThreads);
    const Sz cap = static_cast<Sz>(std::max(256, query_cur_sm_count() * 6));
    const unsigned int grid = static_cast<unsigned int>(std::min(need, cap));
    v71_grad_norm_sq_h100_kernel<<<grid, kOptThreads, 0U, stream>>>(
        grad_f32,
        total_numel,
        d_norm_sq_out,
        d_nonfinite_out,
        grad_scale
    );
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_launch_v71_cautious_adamw_step_h100(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t stream
) {
    const bool use_spans = (v.meta_spans != nullptr) && (v.num_meta_spans > 0) &&
        (v.num_meta_spans <= kMaxMetaSpans) && (cfg.total_numel <= static_cast<Sz>(0xFFFFFFFFU));
    const bool meta_ok = use_spans || (is_al(v.lr_group_id, 3U) && is_al(v.apply_wd_mask, 3U));
    const bool ok = (cfg.total_numel > 0U) && (v.param_f32 != nullptr) && (v.grad_f32 != nullptr) &&
        (v.m_f32 != nullptr) && (v.v_f32 != nullptr) && is_al(v.param_f32, 15U) &&
        is_al(v.grad_f32, 15U) && is_al(v.m_f32, 15U) && is_al(v.v_f32, 15U) &&
        is_al(v.anchor_f32, 15U) && is_al(v.param_bf16, 7U) && meta_ok;
    if (!ok) {
        return false;
    }
    const Sz n4 = (cfg.total_numel + 3U) >> 2U;
    const Sz need = (n4 + 255U) / 256U;
    // Target ~3,828 params/CTA (sm*64 blocks on 114-SM H100) so concurrent Pass-1 grad+m stays
    // ~33.3 MiB < 50 MiB H100 L2 cache and Pass 2 hits L2 instead of re-reading from HBM.
    const Sz cap = static_cast<Sz>(std::max(256, query_cur_sm_count() * 64));
    const unsigned int grid = static_cast<unsigned int>(std::max<Sz>(1U, std::min(need, cap)));
    v71_cautious_adamw_step_h100_kernel<<<grid, kOptThreads, 0U, stream>>>(
        cfg,
        v,
        bc1_inv,
        bc2_inv
    );
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_launch_v71_simbav2_weight_l2_proj_dual_h100(
    const SimBaV2DualProjConfig& cfg,
    const SimBaV2DualProjViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.cols == kFastRmsW) &&
        ((v.w1_f32 != nullptr) || (v.w2_f32 != nullptr)) && is_al(v.w1_f32, 15U) &&
        is_al(v.w2_f32, 15U) && is_al(v.g1_f32, 15U) && is_al(v.g2_f32, 15U) &&
        is_al(v.w1_bf16, 7U) && is_al(v.w2_bf16, 7U);
    if (!ok) {
        return false;
    }
    const int total_rows = (v.w2_f32 != nullptr) ? (2 * cfg.rows) : cfg.rows;
    const unsigned int grid = static_cast<unsigned int>((total_rows + kRmsWarps - 1) / kRmsWarps);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (query_cur_is_hopper()) {
        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = dim3(grid, 1U, 1U);
        lcfg.blockDim = dim3(static_cast<unsigned int>(kRmsThreads), 1U, 1U);
        lcfg.dynamicSmemBytes = 0U;
        lcfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        lcfg.attrs = &attr;
        lcfg.numAttrs = 1U;
        if (cudaLaunchKernelEx(&lcfg, v71_simbav2_weight_l2_proj_dual_h100_kernel, cfg, v) ==
            cudaSuccess) {
            return true;
        }
        (void)cudaGetLastError();
    }
#endif
    v71_simbav2_weight_l2_proj_dual_h100_kernel<<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace hydra3::v71::kernels
