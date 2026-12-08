#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {
namespace {
using namespace detail;

constexpr int kFastWidth = 512, kMaxSources = 32, kL2Pin = 5, kMaxFbDq = 10240, kFbScr = 384;

struct U4x2 {
    uint4 v[2];
};

[[nodiscard]] constexpr __host__ __device__ std::size_t uz(int x) noexcept {
    return static_cast<std::size_t>(x);
}

[[nodiscard]] inline __host__ __device__ bool is_al(const void* p, std::uintptr_t m) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & m) == 0U);
}

template <typename T>
__device__ __forceinline__ T* row_ptr(T* p, std::size_t off) {
    return (p != nullptr) ? (p + off) : nullptr;
}

__device__ __forceinline__ std::size_t bank_off(int k, int r, int rows, int w) {
    return (uz(k) * uz(rows) + uz(r)) * uz(w);
}

__device__ __forceinline__ float4 u4_f4(const U4x2& r, int j) {
    const uint4 u = r.v[j >> 1];
    const unsigned a = ((j & 1) != 0) ? u.z : u.x, b = ((j & 1) != 0) ? u.w : u.y;
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a)),
                 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Predicated 128-bit load: L2-cached (.ca) when !kStream, streaming evict-first (.cs) when kStream.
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

__device__ __forceinline__ void store_pair(float* f32, __nv_bfloat16* bf, int col, float v) {
    if (f32 != nullptr) {
        f32[col] = v;
    }
    if (bf != nullptr) {
        bf[col] = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ uint2 pack_bf4(float4 v) {
    const auto a = __float22bfloat162_rn({v.x, v.y}), b = __float22bfloat162_rn({v.z, v.w});
    return {*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b)};
}

__device__ __forceinline__ void st_s4(float* f, __nv_bfloat16* b, int o, float4 v) {
    store_pair(f, b, o, v.x);
    store_pair(f, b, o + 1, v.y);
    store_pair(f, b, o + 2, v.z);
    store_pair(f, b, o + 3, v.w);
}

__device__ __forceinline__ void st_out8(float* f, __nv_bfloat16* b, int i8, float4 v0, float4 v1) {
    const int i4 = i8 * 2, c0 = i8 << 3;
    if (f != nullptr && is_al(f, 15U)) {
        reinterpret_cast<float4*>(f)[i4] = v0;
        reinterpret_cast<float4*>(f)[i4 + 1] = v1;
    } else if (f != nullptr) {
        st_s4(f, nullptr, c0, v0);
        st_s4(f, nullptr, c0 + 4, v1);
    }
    if (b != nullptr && is_al(b, 15U)) {
        const uint2 lo = pack_bf4(v0), hi = pack_bf4(v1);
        reinterpret_cast<uint4*>(b)[i8] = {lo.x, lo.y, hi.x, hi.y};
    } else if (b != nullptr && is_al(b, 7U)) {
        reinterpret_cast<uint2*>(b)[i4] = pack_bf4(v0);
        reinterpret_cast<uint2*>(b)[i4 + 1] = pack_bf4(v1);
    } else if (b != nullptr) {
        st_s4(nullptr, b, c0, v0);
        st_s4(nullptr, b, c0 + 4, v1);
    }
}

__device__ __forceinline__ float4 f4_mul3(float4 x, float s, float4 g) {
    return make_float4(x.x * s * g.x, x.y * s * g.y, x.z * s * g.z, x.w * s * g.w);
}

__device__ __forceinline__ float4 f4_post_dx(float4 d, float4 g, float4 x, float rs, float c) {
    const float x0 = rs * (d.x * g.x - x.x * c), x1 = rs * (d.y * g.y - x.y * c),
                x2 = rs * (d.z * g.z - x.z * c), x3 = rs * (d.w * g.w - x.w * c);
    return make_float4(x0, x1, x2, x3);
}

// Fused 1-Pass Online-Softmax BF16 FlashAttnRes + RMSNorm Forward (FP32 accumulation).
__global__ __launch_bounds__(128, 6) void v71_attnres_rmsnorm_fwd_bf16_g4_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v,
    int l2_pin
) {
    alignas(16) __shared__ float s_q[kFastWidth], s_g[kFastWidth];
    __shared__ float s_score[4][kMaxSources], s_rstd[4][kMaxSources], s_wgt[4][kMaxSources];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31,
              row = static_cast<int>(blockIdx.x) * 4 + warp, r = cfg.rows, w = cfg.width,
              cache_w = (w < kFastWidth) ? w : kFastWidth;
    for (int col = tid; col < cache_w; col += 128) {
        s_q[col] = (v.query != nullptr) ? v.query[col] : 0.0F;
        s_g[col] = (v.norm_gamma != nullptr) ? v.norm_gamma[col] : 1.0F;
    }
    __syncthreads();
    if (row >= r) {
        return;
    }
    const std::size_t row_off = uz(row) * uz(w);
    const float wf = static_cast<float>(w), inv_w = 1.0F / wf, inv_sqrt_w = rsqrtf(wf);
    const bool emit_x = v.x_in_f32_out || v.x_in_bf16_out, emit_ln = v.ln_f32_out || v.ln_bf16_out,
               need_ln = emit_ln || (v.ln_rstd_out != nullptr);
    float m_run = -INFINITY, l_run = 0.0F;
    if ((w <= kFastWidth) && ((w & 7) == 0) && is_al(v.v_bank_bf16, 15U)) {
        const int w8 = w >> 3;
        float4 q[4], a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        ld_f4_u8(s_q, lane, w8, q);
        U4x2 vr = ld_u4<false>(v.v_bank_bf16 + bank_off(0, row, r, w), lane, w8);
        for (int k = 0; k < cfg.num_sources; ++k) {
            const bool hn = (k + 1 < cfg.num_sources);
            const auto* vpn = v.v_bank_bf16 + bank_off(hn ? k + 1 : k, row, r, w);
            const U4x2 vn = ld_u4_sel(vpn, lane, w8, k + 1 >= l2_pin, hn);
            float sq_k = 0.0F, qd_k = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 vj = u4_f4(vr, j);
                sq_k += dot4_f32(vj, vj);
                qd_k += dot4_f32(q[j], vj);
            }
            const float rstd_k = rsqrtf(warp_sum_f32(sq_k) * inv_w + cfg.rms_eps),
                        score_k = (warp_sum_f32(qd_k) * rstd_k) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][k] = rstd_k;
                s_score[warp][k] = score_k;
            }
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k),
                        rescale = (k == 0) ? 0.0F : expf(m_run - m_new),
                        p_k = (k == 0) ? 1.0F : expf(score_k - m_new);
            l_run = l_run * rescale + p_k;
            m_run = m_new;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 vj = u4_f4(vr, j);
                a[j] = (k == 0) ? vj : f4_fma_s(p_k, vj, f4_scale(a[j], rescale));
            }
            vr = vn;
        }
        float *xr = row_ptr(v.x_in_f32_out, row_off), *lr = row_ptr(v.ln_f32_out, row_off);
        auto *xbr = row_ptr(v.x_in_bf16_out, row_off), *lbr = row_ptr(v.ln_bf16_out, row_off);
        float inv_l = 1.0F / l_run, sq_x = 0.0F;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = g * 2, i8 = lane + g * 32;
            a[j] = f4_scale(a[j], inv_l);
            a[j + 1] = f4_scale(a[j + 1], inv_l);
            sq_x += dot4_f32(a[j], a[j]) + dot4_f32(a[j + 1], a[j + 1]);
            if (emit_x && i8 < w8) {
                st_out8(xr, xbr, i8, a[j], a[j + 1]);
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
                const int j = g * 2, i8 = lane + g * 32;
                if (i8 < w8) {
                    const float4 y0 = f4_mul3(a[j], ln_rs, sg4[i8 * 2]),
                                 y1 = f4_mul3(a[j + 1], ln_rs, sg4[i8 * 2 + 1]);
                    st_out8(lr, lbr, i8, y0, y1);
                }
            }
        }
    } else {
        const float *qp = v.query, *gp = v.norm_gamma;
        for (int k = 0; k < cfg.num_sources; ++k) {
            const __nv_bfloat16* v_k = v.v_bank_bf16 + bank_off(k, row, r, w);
            float sq_sum = 0.0F, qdot = 0.0F;
            for (int col = lane; col < w; col += 32) {
                const float vk = __bfloat162float(__ldcs(v_k + col));
                sq_sum = fmaf(vk, vk, sq_sum);
                qdot = fmaf((col < kFastWidth) ? s_q[col] : (qp ? qp[col] : 0.0F), vk, qdot);
            }
            const float rstd_k = rsqrtf(warp_sum_f32(sq_sum) * inv_w + cfg.rms_eps),
                        score_k = (warp_sum_f32(qdot) * rstd_k) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][k] = rstd_k;
                s_score[warp][k] = score_k;
            }
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k);
            l_run = l_run * ((k == 0) ? 0.0F : expf(m_run - m_new)) + expf(score_k - m_new);
            m_run = m_new;
        }
        __syncwarp();
        if (lane < cfg.num_sources) {
            s_wgt[warp][lane] = expf(s_score[warp][lane] - m_run) / l_run;
        }
        __syncwarp();
        float *xr = row_ptr(v.x_in_f32_out, row_off), *lr = row_ptr(v.ln_f32_out, row_off);
        auto *xbr = row_ptr(v.x_in_bf16_out, row_off), *lbr = row_ptr(v.ln_bf16_out, row_off);
        auto mix = [&](int col) {
            float acc = 0.0F;
            for (int k = 0; k < cfg.num_sources; ++k) {
                const auto* vk = v.v_bank_bf16 + bank_off(k, row, r, w);
                acc = fmaf(s_wgt[warp][k], __bfloat162float(__ldcs(vk + col)), acc);
            }
            return acc;
        };
        float sq_x = 0.0F;
        for (int col = lane; (emit_x || need_ln) && col < w; col += 32) {
            const float xv = mix(col);
            store_pair(xr, xbr, col, xv);
            sq_x = fmaf(xv, xv, sq_x);
        }
        const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
        if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        for (int col = lane; emit_ln && col < w; col += 32) {
            const float gv = (col < kFastWidth) ? s_g[col] : (gp ? gp[col] : 1.0F);
            store_pair(lr, lbr, col, ((xr != nullptr) ? xr[col] : mix(col)) * ln_rs * gv);
        }
    }
    __syncwarp();
    const float inv_l = 1.0F / l_run;
    const std::size_t a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
    for (int k = lane; (v.alpha_out || v.rstd_out) && k < cfg.num_sources; k += 32) {
        if (v.alpha_out != nullptr) {
            v.alpha_out[a_off + uz(k)] = expf(s_score[warp][k] - m_run) * inv_l;
        }
        if (v.rstd_out != nullptr) {
            v.rstd_out[a_off + uz(k)] = s_rstd[warp][k];
        }
    }
}

// Fused BF16 Exact-Pull + Post-Norm RMSNorm Backward (zero dv HBM round-trip).
template <bool kFast4, bool kWriteCoeff>
__global__
__launch_bounds__(128, kWriteCoeff ? 5 : 4) void v71_attnres_pull_postnorm_bwd_bf16_g4_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int smem_w,
    int l2_pin
) {
    extern __shared__ float s_dq[];
    alignas(16) __shared__ float s_dg[kFast4 ? 4 : 1][kFastWidth];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, r = cfg.rows,
              w = cfg.width, src_k = v.src_index, q0 = (src_k > 0) ? src_k : 1,
              n_cons = total_q - src_k, pin_q = total_q - l2_pin, dg_w = min(w, kFastWidth);
    const bool do_dq = !kWriteCoeff && v.dq_bank, dq_sm = do_dq && (smem_w > 0),
               do_dg = v.dgamma_post, dx = v.dx_f32_out || v.dx_bf16_out, post = do_dg || dx;
    for (int i = tid; !kWriteCoeff && dq_sm && i < n_cons * smem_w; i += 128) {
        s_dq[i] = 0.0F;
    }
    if constexpr (kFast4) {
        for (int i4 = lane; do_dg && i4 < (w >> 2); i4 += 32) {
            reinterpret_cast<float4*>(s_dg[warp])[i4] = f4_zero();
        }
    } else {
        for (int c = tid; do_dg && c < dg_w; c += 128) {
            s_dg[0][c] = 0.0F;
        }
    }
    if (dq_sm || do_dg) {
        __syncthreads();
    }
    const std::size_t w_sz = uz(w);
    const float wf = static_cast<float>(w), inv_w = 1.0F / wf, inv_sqrt_w = rsqrtf(wf);
    const int r0 = static_cast<int>(blockIdx.x) * 4 + warp, r_s = static_cast<int>(gridDim.x) * 4;
    if constexpr (kFast4) {
        const int w8 = w >> 3, w4 = w >> 2;
        for (int row = r0; row < r; row += r_s) {
            const std::size_t row_off = uz(row) * w_sz;
            float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
            if (src_k == 0) {
                ld_bf16_f4(v.dy_bank_bf16 + row_off, lane, w8, 0 < pin_q, dv);
            }
            if (q0 < total_q) {
                const U4x2 vk = ld_u4<false>(v.v_bank_bf16 + bank_off(src_k, row, r, w), lane, w8);
                const auto* dy0 = v.dy_bank_bf16 + bank_off(q0, row, r, w);
                U4x2 d0 = kWriteCoeff ? ld_u4_sel(dy0, lane, w8, q0 < pin_q) : U4x2{};
                for (int q = q0; q < total_q; ++q) {
                    const bool hn = (q + 1 < total_q);
                    const int qn = kWriteCoeff ? (hn ? (q + 1) : q) : q;
                    const auto* dqp = v.dy_bank_bf16 + bank_off(qn, row, r, w);
                    const U4x2 d1 = kWriteCoeff ? ld_u4_sel(dqp, lane, w8, qn < pin_q, hn) : U4x2{};
                    d0 = kWriteCoeff ? d0 : ld_u4_sel(dqp, lane, w8, qn < pin_q);
                    const auto* q4 =
                        reinterpret_cast<const float4*>(row_ptr(v.queries, uz(q) * w_sz));
                    float da_loc = 0.0F, qv_loc = 0.0F;
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int j = g * 2, i8 = lane + g * 32, i4 = i8 * 2;
                        const float4 v0 = u4_f4(vk, j), v1 = u4_f4(vk, j + 1);
                        if (q4 != nullptr && i8 < w8) {
                            qv_loc +=
                                dot4_f32(__ldg(q4 + i4), v0) + dot4_f32(__ldg(q4 + i4 + 1), v1);
                        }
                        da_loc += dot4_f32(u4_f4(d0, j), v0) + dot4_f32(u4_f4(d0, j + 1), v1);
                    }
                    const float da_k = warp_sum_f32(da_loc), qv_k = warp_sum_f32(qv_loc);
                    const std::size_t ab_idx = bank_off(q, row, r, total_q) + uz(src_k);
                    const float a_qk = __ldg(v.alpha_bank + ab_idx),
                                r_qk = __ldg(v.rstd_bank + ab_idx),
                                mda = __ldg(v.mean_da_bank + bank_off(q, row, r, 1)),
                                coeff = a_qk * (da_k - mda) * inv_sqrt_w * r_qk,
                                srw = qv_k * r_qk * r_qk * inv_w;
                    if (kWriteCoeff && lane == 0) {
                        v.coeff_bf16_out[uz(q - q0) * uz(r) + uz(row)] = __float2bfloat16_rn(coeff);
                    }
                    float *s_row = kWriteCoeff ? nullptr : (s_dq + uz(q - src_k) * uz(smem_w)),
                          *g_row = kWriteCoeff ? nullptr : row_ptr(v.dq_bank, uz(q) * w_sz);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int j = g * 2, j1 = j + 1, i8 = lane + g * 32, i4 = i8 * 2;
                        const bool hq = (q4 != nullptr) && (i8 < w8);
                        const float4 v0 = u4_f4(vk, j), v1 = u4_f4(vk, j1);
                        const float4 qv0 = hq ? __ldg(q4 + i4) : f4_zero(),
                                     qv1 = hq ? __ldg(q4 + i4 + 1) : f4_zero();
                        dv[j] = f4_attnres_dv(dv[j], a_qk, u4_f4(d0, j), coeff, qv0, srw, v0);
                        dv[j1] = f4_attnres_dv(dv[j1], a_qk, u4_f4(d0, j1), coeff, qv1, srw, v1);
                        if (!kWriteCoeff && dq_sm && coeff != 0.0F) {
                            flush_dq4(s_row, g_row, i4, w4, smem_w, coeff, v0);
                            flush_dq4(s_row, g_row, i4 + 1, w4, smem_w, coeff, v1);
                        }
                    }
                    d0 = kWriteCoeff ? d1 : d0;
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
                    auto* dxb = row_ptr(v.dx_bf16_out, row_off);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int j = g * 2, j1 = j + 1, i8 = lane + g * 32, i4 = i8 * 2;
                        if (i8 < w8) {
                            const float4 g0 = load_g4(pg4, i4, w4), g1 = load_g4(pg4, i4 + 1, w4);
                            const float4 o0 = f4_post_dx(dv[j], g0, x[j], rs, c),
                                         o1 = f4_post_dx(dv[j1], g1, x[j1], rs, c);
                            st_out8(dxf, dxb, i8, o0, o1);
                        }
                    }
                }
            }
        }
    } else {
        float *sa = s_dq + uz(n_cons) * uz(smem_w) + warp * 3 * kMaxSources, *sc = sa + kMaxSources,
              *ss = sc + kMaxSources;
        const bool has_mda = (v.mean_da_bank != nullptr);
        const float *ab = v.alpha_bank, *pg = v.post_gamma, *pr = v.post_rstd;
        if (src_k == 0 && lane == 0) {
            sa[0] = 1.0F;
            sc[0] = ss[0] = 0.0F;
        }
        __syncwarp();
        for (int row = r0; row < r; row += r_s) {
            const std::size_t row_off = uz(row) * w_sz;
            const __nv_bfloat16* v_k = v.v_bank_bf16 + bank_off(src_k, row, r, w);
            for (int q = q0; q < total_q; ++q) {
                const __nv_bfloat16* dy_q = v.dy_bank_bf16 + bank_off(q, row, r, w);
                const float* qp = row_ptr(v.queries, uz(q) * w_sz);
                const std::size_t ab_off = bank_off(q, row, r, total_q);
                float mean_da = 0.0F, da_k = 0.0F, qv_k = 0.0F;
                for (int j = has_mda ? src_k : 0; j <= (has_mda ? src_k : q); ++j) {
                    const auto* v_j = v.v_bank_bf16 + bank_off(j, row, r, w);
                    float dot_dy = 0.0F, dot_qv = 0.0F;
                    for (int col = lane; col < w; col += 32) {
                        const float vj = __bfloat162float(v_j[col]);
                        dot_dy = fmaf(__bfloat162float(__ldcs(dy_q + col)), vj, dot_dy);
                        dot_qv = (j == src_k && qp != nullptr) ? fmaf(qp[col], vj, dot_qv) : dot_qv;
                    }
                    const float dy_s = warp_sum_f32(dot_dy), qv_s = warp_sum_f32(dot_qv);
                    da_k = (j == src_k) ? dy_s : da_k;
                    qv_k = (j == src_k) ? qv_s : qv_k;
                    mean_da = has_mda ? mean_da : fmaf(ab[ab_off + uz(j)], dy_s, mean_da);
                }
                mean_da = has_mda ? v.mean_da_bank[bank_off(q, row, r, 1)] : mean_da;
                if (lane == 0) {
                    const float a = ab[ab_off + uz(src_k)], rk = v.rstd_bank[ab_off + uz(src_k)],
                                ck = a * (da_k - mean_da) * inv_sqrt_w * rk;
                    sa[q] = a;
                    sc[q] = ck;
                    ss[q] = qv_k * rk * rk * inv_w;
                    if (auto* co = v.coeff_bf16_out) {
                        co[uz(q - q0) * uz(r) + uz(row)] = __float2bfloat16_rn(ck);
                    }
                }
            }
            __syncwarp();
            auto eval_dv = [&](int col, bool accum_dq) {
                const float vk_c = __bfloat162float(v_k[col]);
                float dv_acc = 0.0F;
                for (int q = src_k; q < total_q; ++q) {
                    const auto* dyr = v.dy_bank_bf16 + bank_off(q, row, r, w);
                    dv_acc = fmaf(sa[q], __bfloat162float(__ldcs(dyr + col)), dv_acc);
                    if (q > 0) {
                        const std::size_t qoff = uz(q) * w_sz + uz(col);
                        const float coeff = sc[q], dqp = coeff * vk_c,
                                    qv = v.queries ? v.queries[qoff] : 0.0F;
                        dv_acc = fmaf(coeff, qv - ss[q] * vk_c, dv_acc);
                        if (accum_dq && dqp != 0.0F) {
                            float* dst = (col < smem_w) ? (s_dq + uz(q - src_k) * uz(smem_w) + col)
                                                        : (v.dq_bank + qoff);
                            atomicAdd(dst, dqp);
                        }
                    }
                }
                return dv_acc;
            };
            auto pxv = [&](int c) {
                return v.post_x_bf16_in ? __bfloat162float(v.post_x_bf16_in[row_off + uz(c)])
                                        : v.post_x_in[row_off + uz(c)];
            };
            float sq = 0.0F;
            for (int col = lane; post && pr == nullptr && col < w; col += 32) {
                const float xv = pxv(col);
                sq = fmaf(xv, xv, sq);
            }
            const float rs =
                !post ? 0.0F : (pr ? pr[row] : rsqrtf(warp_sum_f32(sq) * inv_w + cfg.rms_eps));
            float dot_gx = 0.0F;
            for (int col = lane; (do_dq || post) && col < w; col += 32) {
                const float dv_c = eval_dv(col, do_dq);
                if (post) {
                    const float xv = pxv(col), gv = (pg != nullptr) ? pg[col] : 1.0F;
                    dot_gx = fmaf(dv_c * gv, xv, dot_gx);
                    if (do_dg) {
                        float* dgp = (col < kFastWidth) ? &s_dg[0][col] : (v.dgamma_post + col);
                        atomicAdd(dgp, dv_c * xv * rs);
                    }
                }
            }
            const float c = dx ? ((warp_sum_f32(dot_gx) * inv_w) * rs * rs) : 0.0F;
            float* dxr = row_ptr(v.dx_f32_out, row_off);
            auto* dxbr = row_ptr(v.dx_bf16_out, row_off);
            for (int col = lane; dx && col < w; col += 32) {
                const float gv = (pg != nullptr) ? pg[col] : 1.0F;
                store_pair(dxr, dxbr, col, rs * (eval_dv(col, false) * gv - pxv(col) * c));
            }
            __syncwarp();
        }
    }
    if (dq_sm || do_dg) {
        __syncthreads();
        for (int i = tid; !kWriteCoeff && dq_sm && i < n_cons * smem_w; i += 128) {
            if (s_dq[i] != 0.0F) {
                const int o = i / smem_w;
                atomicAdd(v.dq_bank + uz(src_k + o) * w_sz + uz(i - o * smem_w), s_dq[i]);
            }
        }
        for (int c = tid; do_dg && c < dg_w; c += 128) {
            float sum = s_dg[0][c];
            if constexpr (kFast4) {
                sum += s_dg[1][c] + s_dg[2][c] + s_dg[3][c];
            }
            if (sum != 0.0F) {
                atomicAdd(v.dgamma_post + c, sum);
            }
        }
    }
}

[[nodiscard]] int select_l2_pin_slices(int rows, int width) noexcept {
    constexpr std::size_t kLargeL2Bytes = std::size_t{96U} * 1024U * 1024U;
    constexpr int kL2PinH100 = 16;
    const bool is_hopper = query_cur_is_hopper();
    const std::size_t l2_bytes = query_cur_l2_bytes();
    if (!is_hopper && l2_bytes >= kLargeL2Bytes) {
        return kL2Pin;
    }
    const std::size_t slice_bytes = uz(rows) * uz(width) * sizeof(__nv_bfloat16);
    if (slice_bytes == 0U || l2_bytes == 0U) {
        return 1;
    }
    if (is_hopper && (slice_bytes * 4U > l2_bytes)) {
        return 0;
    }
    const int max_pin = is_hopper ? kL2PinH100 : kL2Pin;
    const std::size_t budget = (l2_bytes * 85U) / 100U;
    return static_cast<int>(std::clamp<std::size_t>(budget / slice_bytes, 1U, uz(max_pin)));
}

}  // namespace

void launch_v71_attnres_rmsnorm_fwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || cfg.num_sources <= 0) {
        return;
    }
    if (cfg.num_sources > kMaxSources || v.v_bank_bf16 == nullptr) {
        throw std::invalid_argument("attnres_rms_fwd_g4");
    }
    const int l2_pin = select_l2_pin_slices(cfg.rows, cfg.width);
    if (query_cur_is_hopper() && try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(cfg, v, l2_pin, s)) {
        return;
    }
    if (v.alpha_src_major) {
        throw std::invalid_argument(
            "launch_v71_attnres_rmsnorm_fwd_bf16_g4: alpha_src_major requires Hopper kernel"
        );
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    v71_attnres_rmsnorm_fwd_bf16_g4_kernel<<<blocks, 128U, 0U, s>>>(cfg, v, l2_pin);
}

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0 || cfg.width <= 0) {
        return;
    }
    const int tq = (v.total_queries > 0) ? v.total_queries : cfg.total_queries,
              nq = (tq > 0) ? tq : cfg.num_sources, sk = v.src_index, nc = nq - sk;
    const bool need_post = v.dx_f32_out || v.dx_bf16_out || v.dgamma_post;
    const void* px = v.post_x_bf16_in ? static_cast<const void*>(v.post_x_bf16_in) : v.post_x_in;
    if (nq < 1 || nq > kMaxSources || sk < 0 || sk >= nq || !v.v_bank_bf16 || !v.dy_bank_bf16 ||
        (need_post && !px) || (nq > 1 && !v.alpha_bank)) {
        throw std::invalid_argument("v71_attnres_pull_postnorm_bwd_bf16_g4 invalid args");
    }
    const int l2_pin = select_l2_pin_slices(cfg.rows, cfg.width);
    if (query_cur_is_hopper() &&
        try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(cfg, v, nq, l2_pin, s)) {
        return;
    }
    if (v.alpha_src_major) {
        throw std::invalid_argument(
            "launch_v71_attnres_pull_postnorm_bwd_bf16_g4: alpha_src_major requires Hopper kernel"
        );
    }
    if (nq > 1 && !v.rstd_bank) {
        throw std::invalid_argument("v71_attnres_pull_postnorm_bwd_bf16_g4 invalid args");
    }
    const bool fast = (cfg.width <= kFastWidth) && ((cfg.width & 7) == 0) && v.mean_da_bank &&
        !(v.dq_bank && v.coeff_bf16_out) && is_al(v.v_bank_bf16, 15U) &&
        is_al(v.dy_bank_bf16, 15U) && is_al(v.queries, 15U) && is_al(v.post_gamma, 15U) &&
        (!need_post || is_al(px, 15U)),
               coeff = fast && v.coeff_bf16_out && !v.dq_bank;
    const int sm = query_cur_sm_count(), cap = coeff ? (sm * 10) : std::max(256, sm * 4),
              rb = (cfg.rows + 3) / 4, nb = (v.dq_bank || v.dgamma_post) ? std::min(rb, cap) : rb,
              sw = v.dq_bank ? (fast ? cfg.width : std::min(cfg.width, kMaxFbDq / nc)) : 0;
    const std::size_t sb = (uz(nc) * uz(sw) + uz(fast ? 0 : kFbScr)) * 4U;
    auto* const fn = coeff ? v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<true, true>
        : fast             ? v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<true, false>
                           : v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<false, false>;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (sb + uz(fast ? 4 : 1) * uz(kFastWidth) * 4U + 1024U > 49152U &&
        cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
        const int sbi = static_cast<int>(sb);
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sbi);
    }
    fn<<<static_cast<unsigned int>(nb), 128U, sb, s>>>(cfg, v, nq, sw, l2_pin);
}

}  // namespace hydra3::v71::kernels
