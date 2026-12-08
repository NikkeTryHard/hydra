#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_h100_ptx.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kFastWidth = 512;
constexpr int kMaxSources = 32;
constexpr int kMaxBwdDynSmem = 65536;
constexpr Sz kBwdDgBytes = static_cast<Sz>(4 * kFastWidth) * sizeof(float);
constexpr Sz kBwdVkBytes = static_cast<Sz>(4 * kFastWidth) * sizeof(float);
constexpr Sz kBwdDyBytes = static_cast<Sz>(2 * 4 * 64) * sizeof(uint4);
constexpr Sz kBwdBaseSmemBytes = kBwdDgBytes + kBwdVkBytes + kBwdDyBytes;

struct U4x2 {
    uint4 v[2];
};

[[nodiscard]] constexpr __host__ __device__ Sz uz(int x) noexcept {
    return static_cast<Sz>(x);
}

[[nodiscard]] inline __host__ __device__ bool is_al(const void* p, std::uintptr_t m) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & m) == 0U);
}

template <typename T>
__device__ __forceinline__ T* row_ptr(T* p, Sz off) {
    return (p != nullptr) ? (p + off) : nullptr;
}

__device__ __forceinline__ Sz bank_off(int k, int r, int rows, int w) {
    return (uz(k) * uz(rows) + uz(r)) * uz(w);
}

__device__ __forceinline__ void unpack_u4_to_f4x2(uint4 u, float4& v0, float4& v1) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    v0 = make_float4(a.x, a.y, b.x, b.y);
    v1 = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ U4x2 ld_u4_cs(const void* ptr, int lane, int w8) {
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    U4x2 out;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int i8 = lane + g * 32;
        const bool ok = (i8 < w8);
        out.v[g] = {0U, 0U, 0U, 0U};
        asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t"
            "@p ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n\t}"
            : "+r"(out.v[g].x), "+r"(out.v[g].y), "+r"(out.v[g].z), "+r"(out.v[g].w)
            : "l"(ok ? (p + i8) : p), "r"(ok ? 1 : 0));
    }
    return out;
}

__device__ __forceinline__ U4x2 ld_u4_l2_256b(const void* ptr, int lane, int w8) {
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    U4x2 out;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int i8 = lane + g * 32;
        const bool ok = (i8 < w8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        out.v[g] = {0U, 0U, 0U, 0U};
        asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t"
            "@p ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n\t}"
            : "+r"(out.v[g].x), "+r"(out.v[g].y), "+r"(out.v[g].z), "+r"(out.v[g].w)
            : "l"(ok ? (p + i8) : p), "r"(ok ? 1 : 0));
#else
        out.v[g] = ok ? p[i8] : make_uint4(0U, 0U, 0U, 0U);
#endif
    }
    return out;
}

__device__ __forceinline__ void ld_bf16_f4(const void* ptr, int ln, int w8, bool cs, float4 d[4]) {
    const U4x2 r = cs ? ld_u4_cs(ptr, ln, w8) : ld_u4_l2_256b(ptr, ln, w8);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        unpack_u4_to_f4x2(r.v[g], d[g * 2], d[g * 2 + 1]);
    }
}

__device__ __forceinline__ void cp_async_slice_h100(
    uint4* smem_warp_buf,
    const Bf16* row_bf16,
    int lane,
    int w8,
    bool evict_first,
    std::uint64_t ev_pol
) {
    const auto* p = reinterpret_cast<const uint4*>(row_bf16);
    if (evict_first) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
            h100_ptx::cp_async_cg_16_l2_256b<true>(
                smem_warp_buf + i8,
                ok ? (p + i8) : p,
                ok,
                ev_pol
            );
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
            h100_ptx::cp_async_cg_16_l2_256b<false>(smem_warp_buf + i8, ok ? (p + i8) : p, ok);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ uint2 pack_bf4(float4 v) {
    const auto a = __float22bfloat162_rn({v.x, v.y});
    const auto b = __float22bfloat162_rn({v.z, v.w});
    return {*reinterpret_cast<const unsigned int*>(&a), *reinterpret_cast<const unsigned int*>(&b)};
}

__device__ __forceinline__ void st_aligned8(float* f, Bf16* b, int i8, float4 v0, float4 v1) {
    if (f != nullptr) {
        const int i4 = i8 * 2;
        reinterpret_cast<float4*>(f)[i4] = v0;
        reinterpret_cast<float4*>(f)[i4 + 1] = v1;
    }
    if (b != nullptr) {
        const uint2 lo = pack_bf4(v0);
        const uint2 hi = pack_bf4(v1);
        reinterpret_cast<uint4*>(b)[i8] = {lo.x, lo.y, hi.x, hi.y};
    }
}

__device__ __forceinline__ float4 f4_mul3(float4 x, float s, float4 g) {
    return make_float4(x.x * s * g.x, x.y * s * g.y, x.z * s * g.z, x.w * s * g.w);
}

__device__ __forceinline__ float4 f4_post_dx(float4 d, float4 g, float4 x, float rs, float c) {
    return make_float4(
        rs * (d.x * g.x - x.x * c),
        rs * (d.y * g.y - x.y * c),
        rs * (d.z * g.z - x.z * c),
        rs * (d.w * g.w - x.w * c)
    );
}

__device__ __forceinline__ void flush_dgamma_post_h100(
    const float* s_dg,
    float* dgamma_post,
    int tid,
    int w,
    int w4
) {
    if (is_al(dgamma_post, 15U) && ((w & 3) == 0)) {
        const auto* dg0 = reinterpret_cast<const float4*>(s_dg);
        const auto* dg1 = reinterpret_cast<const float4*>(s_dg + kFastWidth);
        const auto* dg2 = reinterpret_cast<const float4*>(s_dg + 2 * kFastWidth);
        const auto* dg3 = reinterpret_cast<const float4*>(s_dg + 3 * kFastWidth);
        for (int c4 = tid; c4 < w4; c4 += 128) {
            const float4 sum = f4_add(f4_add(dg0[c4], dg1[c4]), f4_add(dg2[c4], dg3[c4]));
            if (sum.x != 0.0F || sum.y != 0.0F || sum.z != 0.0F || sum.w != 0.0F) {
                h100_ptx::red_global_add_v4_f32(
                    dgamma_post + uz(c4) * 4U,
                    sum.x,
                    sum.y,
                    sum.z,
                    sum.w
                );
            }
        }
    } else {
        for (int c = tid; c < w; c += 128) {
            const float sum = s_dg[c] + s_dg[kFastWidth + c] + s_dg[2 * kFastWidth + c] +
                s_dg[3 * kFastWidth + c];
            if (sum != 0.0F) {
                atomicAdd(dgamma_post + c, sum);
            }
        }
    }
}

// Hopper 8-CTA/SM occupancy bounds for fwd (<=64 regs, 13 KiB SMEM -> 50% occupancy on H100 PCIe).
// Backward uses 4-CTA/SM (128-reg budget) with dynamic SMEM s_q for zero spills and zero L1 thrash.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kH100ArFwdMinBlocks = 8;
#else
constexpr int kH100ArFwdMinBlocks = 6;
#endif
constexpr int kH100ArBwdMinBlocks = 4;

// 2-stage cp.async.cg.L2::256B[.L2::cache_hint] Hopper BF16 AttnRes + RMSNorm Forward:
// Pins slices k < l2_pin in L2 and marks k >= l2_pin evict-first so streaming slices never
// evict L2-pinned v_bank slices or hot GEMM weights.
__global__
__launch_bounds__(128, kH100ArFwdMinBlocks) void v71_attnres_rmsnorm_fwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v,
    int l2_pin
) {
    alignas(16) __shared__ uint4 s_v[2][4][64];
    alignas(16) __shared__ float s_q[kFastWidth];
    alignas(16) __shared__ float s_g[kFastWidth];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[4][kMaxSources];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r = cfg.rows;
    const int w = cfg.width;
    const int w8 = w >> 3;
    for (int col = tid; col < w; col += 128) {
        s_q[col] = (v.query != nullptr) ? v.query[col] : 0.0F;
        s_g[col] = (v.norm_gamma != nullptr) ? v.norm_gamma[col] : 1.0F;
    }
    __syncthreads();
    if (row >= r) {
        return;
    }

    const Sz row_off = uz(row) * uz(w);
    const float wf = static_cast<float>(w);
    const float inv_w = 1.0F / wf;
    const float inv_sqrt_w = rsqrtf(wf);
    const bool emit_x = (v.x_in_f32_out != nullptr) || (v.x_in_bf16_out != nullptr);
    const bool emit_ln = (v.ln_f32_out != nullptr) || (v.ln_bf16_out != nullptr);
    const bool need_ln = emit_ln || (v.ln_rstd_out != nullptr);
    const auto* sq4 = reinterpret_cast<const float4*>(s_q);
    const std::uint64_t ev_pol = h100_ptx::make_evict_first_policy();

    float4 a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
    float m_run = -INFINITY;
    float l_run = 1.0F;

    cp_async_slice_h100(
        s_v[0][warp],
        v.v_bank_bf16 + bank_off(0, row, r, w),
        lane,
        w8,
        0 >= l2_pin,
        ev_pol
    );
    {
        if (1 < cfg.num_sources) {
            cp_async_slice_h100(
                s_v[1][warp],
                v.v_bank_bf16 + bank_off(1, row, r, w),
                lane,
                w8,
                1 >= l2_pin,
                ev_pol
            );
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        float sq0 = 0.0F;
        float qd0 = 0.0F;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const int i4 = i8 * 2;
            float4 v0;
            float4 v1;
            unpack_u4_to_f4x2(s_v[0][warp][i8], v0, v1);
            a[g * 2] = v0;
            a[g * 2 + 1] = v1;
            sq0 += dot4_f32(v0, v0) + dot4_f32(v1, v1);
            if (i8 < w8) {
                qd0 += dot4_f32(sq4[i4], v0) + dot4_f32(sq4[i4 + 1], v1);
            }
        }
        const float rs0 = rsqrtf(warp_sum_f32(sq0) * inv_w + cfg.rms_eps);
        const float sc0 = (warp_sum_f32(qd0) * rs0) * inv_sqrt_w;
        if (lane == 0) {
            s_rstd[warp][0] = rs0;
            s_score[warp][0] = sc0;
        }
        m_run = sc0;
    }

    for (int k = 1; k < cfg.num_sources; ++k) {
        const int cur = k & 1;
        if (k + 1 < cfg.num_sources) {
            cp_async_slice_h100(
                s_v[cur ^ 1][warp],
                v.v_bank_bf16 + bank_off(k + 1, row, r, w),
                lane,
                w8,
                (k + 1) >= l2_pin,
                ev_pol
            );
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        float4 vj[4];
        float sq_k = 0.0F;
        float qd_k = 0.0F;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const int i4 = i8 * 2;
            unpack_u4_to_f4x2(s_v[cur][warp][i8], vj[g * 2], vj[g * 2 + 1]);
            sq_k += dot4_f32(vj[g * 2], vj[g * 2]) + dot4_f32(vj[g * 2 + 1], vj[g * 2 + 1]);
            if (i8 < w8) {
                qd_k += dot4_f32(sq4[i4], vj[g * 2]) + dot4_f32(sq4[i4 + 1], vj[g * 2 + 1]);
            }
        }
        const float rstd_k = rsqrtf(warp_sum_f32(sq_k) * inv_w + cfg.rms_eps);
        const float score_k = (warp_sum_f32(qd_k) * rstd_k) * inv_sqrt_w;
        const bool grew = (score_k > m_run);
        float ex = 0.0F;
        if (lane == 0) {
            s_rstd[warp][k] = rstd_k;
            s_score[warp][k] = score_k;
            ex = __expf(grew ? (m_run - score_k) : (score_k - m_run));
        }
        ex = __shfl_sync(0xFFFFFFFFU, ex, 0);
        if (grew) {
            l_run = fmaf(l_run, ex, 1.0F);
            m_run = score_k;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = f4_fma_s(ex, a[j], vj[j]);
            }
        } else {
            l_run += ex;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = f4_fma_s(ex, vj[j], a[j]);
            }
        }
    }

    float* xr = row_ptr(v.x_in_f32_out, row_off);
    float* lr = row_ptr(v.ln_f32_out, row_off);
    Bf16* xbr = row_ptr(v.x_in_bf16_out, row_off);
    Bf16* lbr = row_ptr(v.ln_bf16_out, row_off);
    const float inv_l = __frcp_rn(l_run);
    float sq_x = 0.0F;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int j = g * 2;
        const int i8 = lane + g * 32;
        a[j] = f4_scale(a[j], inv_l);
        a[j + 1] = f4_scale(a[j + 1], inv_l);
        sq_x += dot4_f32(a[j], a[j]) + dot4_f32(a[j + 1], a[j + 1]);
        if (emit_x && i8 < w8) {
            st_aligned8(xr, xbr, i8, a[j], a[j + 1]);
        }
    }
    const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
    if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rs;
    }
    if (emit_ln) {
        const auto* sg4 = reinterpret_cast<const float4*>(s_g);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = g * 2;
            const int i8 = lane + g * 32;
            if (i8 < w8) {
                const float4 y0 = f4_mul3(a[j], ln_rs, sg4[i8 * 2]);
                const float4 y1 = f4_mul3(a[j + 1], ln_rs, sg4[i8 * 2 + 1]);
                st_aligned8(lr, lbr, i8, y0, y1);
            }
        }
    }
    __syncwarp();
    const Sz a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
    for (int k = lane; (v.alpha_out != nullptr || v.rstd_out != nullptr) && k < cfg.num_sources;
         k += 32) {
        if (v.alpha_out != nullptr) {
            v.alpha_out[a_off + uz(k)] = __expf(s_score[warp][k] - m_run) * inv_l;
        }
        if (v.rstd_out != nullptr) {
            v.rstd_out[a_off + uz(k)] = s_rstd[warp][k];
        }
    }
}

// Hopper BF16 AttnRes Pull + Post-Norm RMSNorm Backward (single-unpack s_dy, dynamic SMEM s_q,
// fixed pin_q L2 evict-first policy, L2::256B v_bank load, vectorized red.global.v4 dgamma).
// Dynamic SMEM layout (all 2048B-aligned):
//   s_dg[4][512] (8192B) | s_vk[4][512] (8192B) | s_dy[2][4][64] (8192B) | s_q[ndq][512] (ndq*2048B)
__global__
__launch_bounds__(128, kH100ArBwdMinBlocks) void v71_attnres_pull_postnorm_bwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int l2_pin
) {
    extern __shared__ std::byte smem_dyn[];
    auto* const s_dg = reinterpret_cast<float*>(smem_dyn);
    auto* const s_vk = reinterpret_cast<float*>(smem_dyn + kBwdDgBytes);
    auto* const s_dy = reinterpret_cast<uint4*>(smem_dyn + kBwdDgBytes + kBwdVkBytes);
    auto* const s_q = reinterpret_cast<float*>(smem_dyn + kBwdBaseSmemBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = cfg.rows;
    const int w = cfg.width;
    const int w8 = w >> 3;
    const int w4 = w >> 2;
    const int src_k = v.src_index;
    const int q0 = (src_k > 0) ? src_k : 1;
    const int ndq = (total_q > q0) ? (total_q - q0) : 0;
    const int pin_q = total_q - l2_pin;
    const bool do_dg = (v.dgamma_post != nullptr);
    const bool dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr);
    const bool post = do_dg || dx;
    const Sz w_sz = uz(w);

    auto* const wdg4 = reinterpret_cast<float4*>(s_dg + uz(warp) * uz(kFastWidth));
    if (do_dg) {
        for (int i4 = lane; i4 < w4; i4 += 32) {
            wdg4[i4] = f4_zero();
        }
    }
    if (ndq > 0) {
        const int total_q_f4 = ndq * (kFastWidth / 4);
        auto* const sq_all4 = reinterpret_cast<float4*>(s_q);
        for (int idx4 = tid; idx4 < total_q_f4; idx4 += 128) {
            const int dq = idx4 >> 7;
            const int c4 = idx4 & 127;
            sq_all4[idx4] = (v.queries != nullptr && c4 < w4)
                ? reinterpret_cast<const float4*>(v.queries + uz(q0 + dq) * w_sz)[c4]
                : f4_zero();
        }
    }
    if (do_dg || ndq > 0) {
        __syncthreads();
    }

    const float wf = static_cast<float>(w);
    const float inv_w = 1.0F / wf;
    const float inv_sqrt_w = rsqrtf(wf);
    const int r0 = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r_s = static_cast<int>(gridDim.x) * 4;
    const std::uint64_t ev_pol = h100_ptx::make_evict_first_policy();
    auto* const svk4 = reinterpret_cast<float4*>(s_vk + uz(warp) * uz(kFastWidth));
    auto s_dy_ptr = [s_dy, warp](int stage) -> uint4* {
        return s_dy + (stage * 4 + warp) * 64;
    };

    for (int row = r0; row < r; row += r_s) {
        const Sz row_off = uz(row) * w_sz;
        float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        if (src_k == 0) {
            ld_bf16_f4(v.dy_bank_bf16 + row_off, lane, w8, 0 < pin_q, dv);
        }
        if (q0 < total_q) {
            // Issue async copy of q0 dy slice (with pin_q cache policy) while unpacking vk.
            cp_async_slice_h100(
                s_dy_ptr(0),
                v.dy_bank_bf16 + bank_off(q0, row, r, w),
                lane,
                w8,
                q0 < pin_q,
                ev_pol
            );
            const U4x2 vk_raw = ld_u4_l2_256b(v.v_bank_bf16 + bank_off(src_k, row, r, w), lane, w8);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(vk_raw.v[g], v0, v1);
                svk4[i8 * 2] = v0;
                svk4[i8 * 2 + 1] = v1;
            }
            float vk_coeff_sum = 0.0F;
            for (int q = q0; q < total_q; ++q) {
                const int cur = (q - q0) & 1;
                if (q + 1 < total_q) {
                    cp_async_slice_h100(
                        s_dy_ptr(cur ^ 1),
                        v.dy_bank_bf16 + bank_off(q + 1, row, r, w),
                        lane,
                        w8,
                        (q + 1) < pin_q,
                        ev_pol
                    );
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                const auto* sq4 =
                    reinterpret_cast<const float4*>(s_q + uz(q - q0) * uz(kFastWidth));
                const uint4* dy_cur = s_dy_ptr(cur);
                float4 d[4];
                float da_loc = 0.0F;
                float qv_loc = 0.0F;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int i8 = lane + g * 32;
                    const int i4 = i8 * 2;
                    const float4 v0 = svk4[i4];
                    const float4 v1 = svk4[i4 + 1];
                    unpack_u4_to_f4x2(dy_cur[i8], d[g * 2], d[g * 2 + 1]);
                    qv_loc += dot4_f32(sq4[i4], v0) + dot4_f32(sq4[i4 + 1], v1);
                    da_loc += dot4_f32(d[g * 2], v0) + dot4_f32(d[g * 2 + 1], v1);
                }
                const float da_k = warp_sum_f32(da_loc);
                const float qv_k = warp_sum_f32(qv_loc);
                const Sz ab_idx = bank_off(q, row, r, total_q) + uz(src_k);
                const float a_qk = __ldg(v.alpha_bank + ab_idx);
                const float r_qk = __ldg(v.rstd_bank + ab_idx);
                const float mda = __ldg(v.mean_da_bank + bank_off(q, row, r, 1));
                const float coeff = a_qk * (da_k - mda) * inv_sqrt_w * r_qk;
                const float srw = qv_k * r_qk * r_qk * inv_w;
                if (lane == 0) {
                    v.coeff_bf16_out[uz(q - q0) * uz(r) + uz(row)] = __float2bfloat16_rn(coeff);
                }
                vk_coeff_sum = fmaf(coeff, srw, vk_coeff_sum);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int j = g * 2;
                    const int i4 = (lane + g * 32) * 2;
                    dv[j] = f4_fma_s(coeff, sq4[i4], f4_fma_s(a_qk, d[j], dv[j]));
                    dv[j + 1] = f4_fma_s(coeff, sq4[i4 + 1], f4_fma_s(a_qk, d[j + 1], dv[j + 1]));
                }
            }
            const float neg_vcs = -vk_coeff_sum;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = g * 2;
                const int i4 = (lane + g * 32) * 2;
                dv[j] = f4_fma_s(neg_vcs, svk4[i4], dv[j]);
                dv[j + 1] = f4_fma_s(neg_vcs, svk4[i4 + 1], dv[j + 1]);
            }
        }
        if (post) {
            // Reuse s_vk[warp] to hold unpacked post_x without adding 16 live registers.
            if (v.post_x_bf16_in != nullptr) {
                const U4x2 px_raw = ld_u4_l2_256b(v.post_x_bf16_in + row_off, lane, w8);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int i4 = (lane + g * 32) * 2;
                    float4 x0;
                    float4 x1;
                    unpack_u4_to_f4x2(px_raw.v[g], x0, x1);
                    svk4[i4] = x0;
                    svk4[i4 + 1] = x1;
                }
            } else {
                const auto* px4 = reinterpret_cast<const float4*>(v.post_x_in + row_off);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int i8 = lane + g * 32;
                    const int i4 = i8 * 2;
                    svk4[i4] = (i8 < w8) ? px4[i4] : f4_zero();
                    svk4[i4 + 1] = (i8 < w8) ? px4[i4 + 1] : f4_zero();
                }
            }
            float rs = (v.post_rstd != nullptr) ? __ldg(v.post_rstd + row) : 0.0F;
            if (v.post_rstd == nullptr) {
                float xx = 0.0F;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int i4 = (lane + g * 32) * 2;
                    const float4 x0 = svk4[i4];
                    const float4 x1 = svk4[i4 + 1];
                    xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                }
                rs = rsqrtf(warp_sum_f32(xx) * inv_w + cfg.rms_eps);
            }
            const auto* pg4 = reinterpret_cast<const float4*>(v.post_gamma);
            float gx = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i4 = ((lane + (j >> 1) * 32) << 1) | (j & 1);
                const float4 xj = svk4[i4];
                if (do_dg && i4 < w4) {
                    wdg4[i4] = f4_add(wdg4[i4], f4_mul3(dv[j], rs, xj));
                }
                if (dx) {
                    gx += dot4_f32(f4_mul3(dv[j], 1.0F, load_g4(pg4, i4, w4)), xj);
                }
            }
            if (dx) {
                const float c = (warp_sum_f32(gx) * inv_w) * rs * rs;
                float* dxf = row_ptr(v.dx_f32_out, row_off);
                Bf16* dxb = row_ptr(v.dx_bf16_out, row_off);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int j = g * 2;
                    const int j1 = j + 1;
                    const int i8 = lane + g * 32;
                    const int i4 = i8 * 2;
                    if (i8 < w8) {
                        const float4 g0 = load_g4(pg4, i4, w4);
                        const float4 g1 = load_g4(pg4, i4 + 1, w4);
                        const float4 o0 = f4_post_dx(dv[j], g0, svk4[i4], rs, c);
                        const float4 o1 = f4_post_dx(dv[j1], g1, svk4[i4 + 1], rs, c);
                        st_aligned8(dxf, dxb, i8, o0, o1);
                    }
                }
            }
        }
    }

    if (do_dg) {
        __syncthreads();
        flush_dgamma_post_h100(s_dg, v.dgamma_post, tid, w, w4);
    }
}

bool ensure_h100_ar_bwd_smem(cudaStream_t s) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    const cudaError_t err = cudaFuncSetAttribute(
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kMaxBwdDynSmem
    );
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    (void)cudaFuncSetAttribute(
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    (void)cudaGetLastError();
    done_mask.fetch_or(bit, std::memory_order_release);
    return true;
}

}  // namespace

bool try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    int l2_pin,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (cfg.num_sources > 0) && (cfg.num_sources <= kMaxSources) &&
        (v.v_bank_bf16 != nullptr) && is_al(v.v_bank_bf16, 15U) && is_al(v.x_in_f32_out, 15U) &&
        is_al(v.x_in_bf16_out, 15U) && is_al(v.ln_f32_out, 15U) && is_al(v.ln_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    v71_attnres_rmsnorm_fwd_bf16_h100_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
    return true;
}

bool try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
) {
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    const void* px =
        (v.post_x_bf16_in != nullptr) ? static_cast<const void*>(v.post_x_bf16_in) : v.post_x_in;
    const int q0 = (v.src_index > 0) ? v.src_index : 1;
    const int ndq = (total_q > q0) ? (total_q - q0) : 0;
    const Sz dyn_smem = kBwdBaseSmemBytes + uz(ndq) * uz(kFastWidth) * sizeof(float);
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (total_q >= 1) && (total_q <= kMaxSources) &&
        (v.src_index >= 0) && (v.src_index < total_q) && (dyn_smem <= uz(kMaxBwdDynSmem)) &&
        (v.mean_da_bank != nullptr) && (v.coeff_bf16_out != nullptr) && (v.dq_bank == nullptr) &&
        (v.v_bank_bf16 != nullptr) && (v.dy_bank_bf16 != nullptr) &&
        (!need_post || (px != nullptr && is_al(px, 15U))) && is_al(v.v_bank_bf16, 15U) &&
        is_al(v.dy_bank_bf16, 15U) && is_al(v.queries, 15U) && is_al(v.post_gamma, 15U) &&
        is_al(v.dx_f32_out, 15U) && is_al(v.dx_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const bool smem_ready = ensure_h100_ar_bwd_smem(stream);
    if (dyn_smem > 49152U && !smem_ready) {
        return false;
    }
    const int sm = query_cur_sm_count();
    const int rb = (cfg.rows + 3) / 4;
    const int nb = (v.dgamma_post != nullptr) ? std::min(rb, sm * 16) : rb;
    v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<<<
        static_cast<unsigned int>(nb),
        128U,
        dyn_smem,
        stream>>>(cfg, v, total_q, l2_pin);
    return true;
}

}  // namespace hydra3::v71::kernels
