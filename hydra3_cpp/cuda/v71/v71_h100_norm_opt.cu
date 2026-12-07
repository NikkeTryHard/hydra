#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"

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
constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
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

// Hopper 6-CTA/SM single-unpack BF16 RMSNorm backward (width <= 512, 16B aligned).
// Hoists gamma in SMEM (2 KiB) + 4-warp s_dg (8 KiB), unpacks x and dy ONCE per row and caches
// dy*gamma in registers so pass 2 avoids both re-unpacking and re-multiplying by gamma.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kRmsBwdH100MinBlocks = 6;
#else
constexpr int kRmsBwdH100MinBlocks = 4;
#endif

__global__ __launch_bounds__(
    kRmsThreads,
    kRmsBwdH100MinBlocks
) void v71_rmsnorm_bwd_bf16_h100_kernel(RmsNormConfig c, RmsNormBf16G4BwdViews v) {
    alignas(16) __shared__ float s_dg[kRmsWarps][kFastRmsW];
    alignas(16) __shared__ float s_g[kFastRmsW];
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

    for (int col = tid; col < c.width; col += kRmsThreads) {
        s_g[col] = (v.gamma != nullptr) ? v.gamma[col] : 1.0F;
    }
    if (do_dg) {
        for (int i4 = lane; i4 < w4; i4 += 32) {
            reinterpret_cast<float4*>(s_dg[warp])[i4] = f4_zero();
        }
    }
    __syncthreads();

    const auto* sg4 = reinterpret_cast<const float4*>(s_g);
    auto* wdg4 = reinterpret_cast<float4*>(s_dg[warp]);

    for (int row = row0; row < c.rows; row += r_str) {
        const Sz roff = static_cast<Sz>(row) * w_sz;
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_bf16_in + roff);
        const auto* d8 = reinterpret_cast<const uint4*>(v.dy_bf16_in + roff);
        const uint4 xu0 = (lane < w8) ? x8[lane] : uint4{};
        const uint4 xu1 = (lane + 32 < w8) ? x8[lane + 32] : uint4{};
        const uint4 du0 = (lane < w8) ? d8[lane] : uint4{};
        const uint4 du1 = (lane + 32 < w8) ? d8[lane + 32] : uint4{};
        float4 x[4];
        float4 dg_v[4];
        unpack_u4_f4x2(xu0, x[0], x[1]);
        unpack_u4_f4x2(xu1, x[2], x[3]);
        unpack_u4_f4x2(du0, dg_v[0], dg_v[1]);
        unpack_u4_f4x2(du1, dg_v[2], dg_v[3]);

        float rs = (v.rstd != nullptr) ? __ldg(v.rstd + row) : 0.0F;
        if (v.rstd == nullptr) {
            const float sq = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) + dot4_f32(x[2], x[2]) +
                dot4_f32(x[3], x[3]);
            rs = rsqrtf(warp_sum_f32(sq) * iw + c.eps);
        }

        float gx = 0.0F;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i4 = ((lane + (k >> 1) * 32) << 1) | (k & 1);
            if (i4 < w4) {
                if (do_dg) {
                    wdg4[i4] = f4_fma_s(rs, f4_mul(dg_v[k], x[k]), wdg4[i4]);
                }
                dg_v[k] = f4_mul(dg_v[k], sg4[i4]);
                gx += dot4_f32(dg_v[k], x[k]);
            }
        }
        const float cc = (warp_sum_f32(gx) * iw) * rs * rs;

        if (emit_dx) {
            auto* dx4 =
                (v.dx_f32 != nullptr) ? reinterpret_cast<float4*>(v.dx_f32 + roff) : nullptr;
            auto* dx8 =
                (v.dx_bf16 != nullptr) ? reinterpret_cast<uint4*>(v.dx_bf16 + roff) : nullptr;
            float dxx = 0.0F;
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int i8 = lane + grp * 32;
                if (i8 < w8) {
                    const int j = grp * 2;
                    float4 o0 = f4_scale(f4_fma_s(-cc, x[j], dg_v[j]), rs);
                    float4 o1 = f4_scale(f4_fma_s(-cc, x[j + 1], dg_v[j + 1]), rs);
                    if (wd) {
                        dxx += dot4_f32(o0, x[j]) + dot4_f32(o1, x[j + 1]);
                    }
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
            if (wd) {
                dxx = warp_sum_f32(dxx);
                if (lane == 0) {
                    v.dot_dx_x_out[row] = dxx;
                }
            }
        }
    }

    if (do_dg) {
        __syncthreads();
        for (int col = tid; col < c.width; col += kRmsThreads) {
            const float sum = s_dg[0][col] + s_dg[1][col] + s_dg[2][col] + s_dg[3][col];
            if (sum != 0.0F) {
                atomicAdd(v.dgamma + col, sum);
            }
        }
    }
}

// Hopper vectorized float4 gradient norm squared + non-finite detector (sm*6 wave fill).
__global__ __launch_bounds__(kOptThreads, 4) void v71_grad_norm_sq_h100_kernel(
    const float* __restrict__ grad_f32,
    Sz total_numel,
    float* __restrict__ d_norm_sq_out,
    std::uint32_t* __restrict__ d_nonfinite_out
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
        const float tot_f32 = static_cast<float>(tot_sq);
        if (any_bad != 0U || !isfinite(tot_f32)) {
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
// uses sm*32 blocks (~29 MiB active wave < 50 MiB H100 L2) so Pass 2 reads grad and m from L2,
// float4 128B loads/stores + uint2 BF16 stores, uint32 alignment counters (zero FP64), and one
// SplitMix64 hash per float4 (4x fewer 64-bit multiplies).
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

    float cautious_scale = 1.0F;
    if (cfg.cautious) {
        std::uint32_t loc_aligned = 0U;
        std::uint32_t loc_active = 0U;
        auto tally = [&](float g_raw, float m_old, std::uint8_t grp) {
            const float lr = lr_from_grp(cfg, grp);
            const float g = g_raw * clip_scale;
            if (lr > 0.0F && g != 0.0F) {
                ++loc_active;
                const float m_new = fmaf(cfg.beta1, m_old, one_m_b1 * g);
                if (m_new * g > 0.0F) {
                    ++loc_aligned;
                }
            }
        };
        for (Sz i4 = start4 + tid; i4 < end4; i4 += bdim) {
            const float4 gv = grad4[i4];
            const float4 mv = m4[i4];
            const uchar4 gp = (grp4 != nullptr) ? grp4[i4] : make_uchar4(0U, 0U, 0U, 0U);
            tally(gv.x, mv.x, gp.x);
            tally(gv.y, mv.y, gp.y);
            tally(gv.z, mv.z, gp.z);
            tally(gv.w, mv.w, gp.w);
        }
        if (handle_tail && tail_start + tid < cfg.total_numel) {
            const Sz idx = tail_start + tid;
            const std::uint8_t gp = (v.lr_group_id != nullptr) ? v.lr_group_id[idx] : 0U;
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
        const float g = g_raw * clip_scale;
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

    for (Sz i4 = start4 + tid; i4 < end4; i4 += bdim) {
        const float4 gv = grad4[i4];
        float4 mv = m4[i4];
        float4 vv = v4[i4];
        const float4 wv = p4[i4];
        const float4 av = (anc4 != nullptr) ? anc4[i4] : f4_zero();
        const uchar4 gp = (grp4 != nullptr) ? grp4[i4] : make_uchar4(0U, 0U, 0U, 0U);
        const uchar4 wd = (wd4 != nullptr) ? wd4[i4] : make_uchar4(1U, 1U, 1U, 1U);

        const float4 wn{
            step_one(wv.x, gv.x, mv.x, vv.x, av.x, gp.x, wd.x),
            step_one(wv.y, gv.y, mv.y, vv.y, av.y, gp.y, wd.y),
            step_one(wv.z, gv.z, mv.z, vv.z, av.z, gp.z, wd.z),
            step_one(wv.w, gv.w, mv.w, vv.w, av.w, gp.w, wd.w),
        };
        m4[i4] = mv;
        v4[i4] = vv;
        if (wn.x != wv.x || wn.y != wv.y || wn.z != wv.z || wn.w != wv.w) {
            p4[i4] = wn;
            if (pb4 != nullptr) {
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
                    pb4[i4] = make_uint2(
                        *reinterpret_cast<const unsigned int*>(&lo),
                        *reinterpret_cast<const unsigned int*>(&hi)
                    );
                } else {
                    pb4[i4] = make_uint2(f2u(wn.x, wn.y), f2u(wn.z, wn.w));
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
        const std::uint8_t gp = (v.lr_group_id != nullptr) ? v.lr_group_id[idx] : 0U;
        const std::uint8_t wd = (v.apply_wd_mask != nullptr) ? v.apply_wd_mask[idx] : 1U;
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
    return true;
}

bool try_launch_v71_rmsnorm_bwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastRmsW) &&
        ((cfg.width & 7) == 0) && (v.x_bf16_in != nullptr) && (v.dy_bf16_in != nullptr) &&
        is_al(v.x_bf16_in, 15U) && is_al(v.dy_bf16_in, 15U) && is_al(v.dx_f32, 15U) &&
        is_al(v.dx_bf16, 15U);
    if (!ok) {
        return false;
    }
    const int rb = (cfg.rows + kRmsWarps - 1) / kRmsWarps;
    const int cap = std::max(256, query_cur_sm_count() * 8);
    const unsigned int grid = static_cast<unsigned int>(std::min(rb, cap));
    v71_rmsnorm_bwd_bf16_h100_kernel<<<grid, kRmsThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_grad_norm_sq_h100(
    const float* grad_f32,
    Sz total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t stream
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
        d_nonfinite_out
    );
    return true;
}

bool try_launch_v71_cautious_adamw_step_h100(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t stream
) {
    const bool ok = (cfg.total_numel > 0U) && (v.param_f32 != nullptr) && (v.grad_f32 != nullptr) &&
        (v.m_f32 != nullptr) && (v.v_f32 != nullptr) && is_al(v.param_f32, 15U) &&
        is_al(v.grad_f32, 15U) && is_al(v.m_f32, 15U) && is_al(v.v_f32, 15U) &&
        is_al(v.anchor_f32, 15U) && is_al(v.param_bf16, 7U) && is_al(v.lr_group_id, 3U) &&
        is_al(v.apply_wd_mask, 3U);
    if (!ok) {
        return false;
    }
    const Sz n4 = (cfg.total_numel + 3U) >> 2U;
    const Sz need = (n4 + 255U) / 256U;
    // Target ~8,000 params/CTA (sm*32 blocks on 114-SM H100) so concurrent Pass-1 grad+m stays
    // inside H100's 50 MiB L2 cache and Pass 2 hits L2 instead of re-reading 233 MiB from HBM.
    const Sz cap = static_cast<Sz>(std::max(256, query_cur_sm_count() * 32));
    const unsigned int grid = static_cast<unsigned int>(std::max<Sz>(1U, std::min(need, cap)));
    v71_cautious_adamw_step_h100_kernel<<<grid, kOptThreads, 0U, stream>>>(
        cfg,
        v,
        bc1_inv,
        bc2_inv
    );
    return true;
}

}  // namespace hydra3::v71::kernels
