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

constexpr int kFastWidth = 512;
constexpr int kMaxSources = 32;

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

__device__ __forceinline__ float4 u4_f4(const U4x2& r, int j) {
    const uint4 u = r.v[j >> 1];
    const unsigned int a = ((j & 1) != 0) ? u.z : u.x;
    const unsigned int b = ((j & 1) != 0) ? u.w : u.y;
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <bool kStream>
__device__ __forceinline__ U4x2 ld_u4(const void* ptr, int lane, int w8, bool on = true) {
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    U4x2 out;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int i8 = lane + g * 32;
        const bool ok = on && (i8 < w8);
        if constexpr (kStream) {
            out.v[g] = {0U, 0U, 0U, 0U};
            asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t"
                "@p ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n\t}"
                : "+r"(out.v[g].x), "+r"(out.v[g].y), "+r"(out.v[g].z), "+r"(out.v[g].w)
                : "l"(p + i8), "r"(ok ? 1 : 0));
        } else {
            out.v[g] = ok ? p[i8] : make_uint4(0U, 0U, 0U, 0U);
        }
    }
    return out;
}

__device__ __forceinline__ U4x2 ld_u4_sel(const void* p, int ln, int w8, bool cs, bool on = true) {
    return cs ? ld_u4<true>(p, ln, w8, on) : ld_u4<false>(p, ln, w8, on);
}

__device__ __forceinline__ void ld_bf16_f4(const void* ptr, int ln, int w8, bool cs, float4 d[4]) {
    const U4x2 r = ld_u4_sel(ptr, ln, w8, cs);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        d[j] = u4_f4(r, j);
    }
}

__device__ __forceinline__ void ld_f4_u8(const float* ptr, int lane, int w8, float4 dst[4]) {
    const auto* p = reinterpret_cast<const float4*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i8 = lane + (j >> 1) * 32;
        dst[j] = (p != nullptr && i8 < w8) ? p[(i8 << 1) | (j & 1)] : f4_zero();
    }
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

// Hopper 8-CTA/SM (64-reg, 50% occupancy) fused online-softmax BF16 FlashAttnRes + RMSNorm fwd.
// Peels k=0, reads query from SMEM to keep REG <= 64, unpacks vr once per source, and computes a
// single warp-uniform __expf on lane 0 with zero redundant f4_scale when m_run does not grow.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kH100ArFwdMinBlocks = 8;
constexpr int kH100ArBwdMinBlocks = 5;
#else
constexpr int kH100ArFwdMinBlocks = 6;
constexpr int kH100ArBwdMinBlocks = 4;
#endif

__global__
__launch_bounds__(128, kH100ArFwdMinBlocks) void v71_attnres_rmsnorm_fwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v,
    int l2_pin
) {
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

    float4 a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
    float m_run = -INFINITY;
    float l_run = 1.0F;
    U4x2 vr = ld_u4<false>(v.v_bank_bf16 + bank_off(0, row, r, w), lane, w8);
    {
        const bool hn0 = (1 < cfg.num_sources);
        const auto* vpn0 = v.v_bank_bf16 + bank_off(hn0 ? 1 : 0, row, r, w);
        const U4x2 vn0 = ld_u4_sel(vpn0, lane, w8, 1 >= l2_pin, hn0);
        float sq0 = 0.0F;
        float qd0 = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i8 = lane + (j >> 1) * 32;
            const float4 vj = u4_f4(vr, j);
            a[j] = vj;
            sq0 += dot4_f32(vj, vj);
            if (i8 < w8) {
                qd0 += dot4_f32(sq4[(i8 << 1) | (j & 1)], vj);
            }
        }
        const float rs0 = rsqrtf(warp_sum_f32(sq0) * inv_w + cfg.rms_eps);
        const float sc0 = (warp_sum_f32(qd0) * rs0) * inv_sqrt_w;
        if (lane == 0) {
            s_rstd[warp][0] = rs0;
            s_score[warp][0] = sc0;
        }
        m_run = sc0;
        vr = vn0;
    }
    for (int k = 1; k < cfg.num_sources; ++k) {
        const bool hn = (k + 1 < cfg.num_sources);
        const auto* vpn = v.v_bank_bf16 + bank_off(hn ? k + 1 : k, row, r, w);
        const U4x2 vn = ld_u4_sel(vpn, lane, w8, k + 1 >= l2_pin, hn);
        float4 vj[4];
        float sq_k = 0.0F;
        float qd_k = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i8 = lane + (j >> 1) * 32;
            vj[j] = u4_f4(vr, j);
            sq_k += dot4_f32(vj[j], vj[j]);
            if (i8 < w8) {
                qd_k += dot4_f32(sq4[(i8 << 1) | (j & 1)], vj[j]);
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
        vr = vn;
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

// Hopper 6-CTA/SM (<=80-reg, zero-spill) specialized BF16 pull + postnorm backward kernel for the
// production kFast4=true, kWriteCoeff=true aligned path: collapses the -coeff*srw*vk term out of
// the inner q loop (saving 16 FMAs + 16 BF16 unpacks per q) and drops non-coeff/unaligned branches.
__global__
__launch_bounds__(128, kH100ArBwdMinBlocks) void v71_attnres_pull_postnorm_bwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int l2_pin
) {
    alignas(16) __shared__ float s_dg[4][kFastWidth];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = cfg.rows;
    const int w = cfg.width;
    const int w8 = w >> 3;
    const int w4 = w >> 2;
    const int src_k = v.src_index;
    const int q0 = (src_k > 0) ? src_k : 1;
    const int pin_q = total_q - l2_pin;
    const bool do_dg = (v.dgamma_post != nullptr);
    const bool dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr);
    const bool post = do_dg || dx;

    if (do_dg) {
        for (int i4 = lane; i4 < w4; i4 += 32) {
            reinterpret_cast<float4*>(s_dg[warp])[i4] = f4_zero();
        }
        __syncthreads();
    }

    const Sz w_sz = uz(w);
    const float wf = static_cast<float>(w);
    const float inv_w = 1.0F / wf;
    const float inv_sqrt_w = rsqrtf(wf);
    const int r0 = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r_s = static_cast<int>(gridDim.x) * 4;

    for (int row = r0; row < r; row += r_s) {
        const Sz row_off = uz(row) * w_sz;
        float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        if (src_k == 0) {
            ld_bf16_f4(v.dy_bank_bf16 + row_off, lane, w8, 0 < pin_q, dv);
        }
        if (q0 < total_q) {
            const U4x2 vk = ld_u4<false>(v.v_bank_bf16 + bank_off(src_k, row, r, w), lane, w8);
            U4x2 d0 = ld_u4_sel(v.dy_bank_bf16 + bank_off(q0, row, r, w), lane, w8, q0 < pin_q);
            float vk_coeff_sum = 0.0F;
            for (int q = q0; q < total_q; ++q) {
                const bool hn = (q + 1 < total_q);
                const int qn = hn ? (q + 1) : q;
                const U4x2 d1 =
                    ld_u4_sel(v.dy_bank_bf16 + bank_off(qn, row, r, w), lane, w8, qn < pin_q, hn);
                const auto* q4 = reinterpret_cast<const float4*>(row_ptr(v.queries, uz(q) * w_sz));
                float da_loc = 0.0F;
                float qv_loc = 0.0F;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const int j = g * 2;
                    const int i8 = lane + g * 32;
                    const int i4 = i8 * 2;
                    const float4 v0 = u4_f4(vk, j);
                    const float4 v1 = u4_f4(vk, j + 1);
                    if (q4 != nullptr && i8 < w8) {
                        qv_loc += dot4_f32(__ldg(q4 + i4), v0) + dot4_f32(__ldg(q4 + i4 + 1), v1);
                    }
                    da_loc += dot4_f32(u4_f4(d0, j), v0) + dot4_f32(u4_f4(d0, j + 1), v1);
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
                    const int j1 = j + 1;
                    const int i8 = lane + g * 32;
                    const int i4 = i8 * 2;
                    const bool hq = (q4 != nullptr) && (i8 < w8);
                    const float4 qv0 = hq ? __ldg(q4 + i4) : f4_zero();
                    dv[j] = f4_fma_s(coeff, qv0, f4_fma_s(a_qk, u4_f4(d0, j), dv[j]));
                    const float4 qv1 = hq ? __ldg(q4 + i4 + 1) : f4_zero();
                    dv[j1] = f4_fma_s(coeff, qv1, f4_fma_s(a_qk, u4_f4(d0, j1), dv[j1]));
                }
                d0 = d1;
            }
            const float neg_vcs = -vk_coeff_sum;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dv[j] = f4_fma_s(neg_vcs, u4_f4(vk, j), dv[j]);
            }
        }
        if (post) {
            float4 x[4];
            if (v.post_x_bf16_in != nullptr) {
                ld_bf16_f4(v.post_x_bf16_in + row_off, lane, w8, false, x);
            } else {
                ld_f4_u8(v.post_x_in + row_off, lane, w8, x);
            }
            float rs = (v.post_rstd != nullptr) ? __ldg(v.post_rstd + row) : 0.0F;
            if (v.post_rstd == nullptr) {
                const float xx = dot4_f32(x[0], x[0]) + dot4_f32(x[1], x[1]) +
                    dot4_f32(x[2], x[2]) + dot4_f32(x[3], x[3]);
                rs = rsqrtf(warp_sum_f32(xx) * inv_w + cfg.rms_eps);
            }
            const auto* pg4 = reinterpret_cast<const float4*>(v.post_gamma);
            auto* wdg4 = reinterpret_cast<float4*>(s_dg[warp]);
            float gx = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i4 = ((lane + (j >> 1) * 32) << 1) | (j & 1);
                if (do_dg && i4 < w4) {
                    wdg4[i4] = f4_add(wdg4[i4], f4_mul3(dv[j], rs, x[j]));
                }
                if (dx) {
                    gx += dot4_f32(f4_mul3(dv[j], 1.0F, load_g4(pg4, i4, w4)), x[j]);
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
                        const float4 o0 = f4_post_dx(dv[j], g0, x[j], rs, c);
                        const float4 o1 = f4_post_dx(dv[j1], g1, x[j1], rs, c);
                        st_aligned8(dxf, dxb, i8, o0, o1);
                    }
                }
            }
        }
    }

    if (do_dg) {
        __syncthreads();
        for (int c = tid; c < w; c += 128) {
            const float sum = s_dg[0][c] + s_dg[1][c] + s_dg[2][c] + s_dg[3][c];
            if (sum != 0.0F) {
                atomicAdd(v.dgamma_post + c, sum);
            }
        }
    }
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
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (total_q >= 1) && (total_q <= kMaxSources) &&
        (v.src_index >= 0) && (v.src_index < total_q) && (v.mean_da_bank != nullptr) &&
        (v.coeff_bf16_out != nullptr) && (v.dq_bank == nullptr) && (v.v_bank_bf16 != nullptr) &&
        (v.dy_bank_bf16 != nullptr) && (!need_post || (px != nullptr && is_al(px, 15U))) &&
        is_al(v.v_bank_bf16, 15U) && is_al(v.dy_bank_bf16, 15U) && is_al(v.queries, 15U) &&
        is_al(v.post_gamma, 15U) && is_al(v.dx_f32_out, 15U) && is_al(v.dx_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const int sm = query_cur_sm_count();
    const int rb = (cfg.rows + 3) / 4;
    const int nb = (v.dgamma_post != nullptr) ? std::min(rb, sm * 12) : rb;
    v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<<<
        static_cast<unsigned int>(nb),
        128U,
        0U,
        stream>>>(cfg, v, total_q, l2_pin);
    return true;
}

}  // namespace hydra3::v71::kernels
