#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;

constexpr int kFastWidth = 512, kMaxSources = 32, kMaxFallbackDqFloats = 10240,
              kFallbackScratchFloats = 4 * 3 * kMaxSources;
constexpr std::size_t kDefaultMaxSmemBytes = 49152U;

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

template <typename T>
__device__ __forceinline__ T* bptr(T* p, int k, int r, int rows, int w) {
    return p + bank_off(k, r, rows, w);
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void load_bf16_raw(const void* ptr, int lane, int w4, uint2 dst[4]) {
    const auto* p = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = (lane + j * 32 < w4) ? p[lane + j * 32] : make_uint2(0U, 0U);
    }
}

__device__ __forceinline__ void load_bf16_quad(const void* ptr, int lane, int w4, float4 dst[4]) {
    const auto* p = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = unpack_bf16x4((lane + j * 32 < w4) ? p[lane + j * 32] : make_uint2(0U, 0U));
    }
}

__device__ __forceinline__ void load_f4_quad(const float* ptr, int lane, int w4, float4 dst[4]) {
    const auto* p = reinterpret_cast<const float4*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = (p != nullptr) ? load_f4(p, lane + j * 32, w4) : f4_zero();
    }
}

struct RowOut4 {
    float* f32;
    float4* f4;
    __nv_bfloat16* bf;
    uint2* b4;
};

__device__ __forceinline__ RowOut4 make_out4(float* f, __nv_bfloat16* b, std::size_t off) {
    float* fr = row_ptr(f, off);
    __nv_bfloat16* br = row_ptr(b, off);
    auto* f4 = is_al(fr, 15U) ? reinterpret_cast<float4*>(fr) : nullptr;
    auto* b4 = is_al(br, 7U) ? reinterpret_cast<uint2*>(br) : nullptr;
    return {fr, f4, br, b4};
}

__device__ __forceinline__ void store_pair(float* f32, __nv_bfloat16* bf, int col, float v) {
    if (f32 != nullptr) {
        f32[col] = v;
    }
    if (bf != nullptr) {
        bf[col] = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ unsigned pack_bf2(float a, float b) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void store_out4(const RowOut4& o, int i, float4 v) {
    if (o.f4 != nullptr) {
        o.f4[i] = v;
    } else if (o.f32 != nullptr) {
        float* p = o.f32 + (i << 2);
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
        p[3] = v.w;
    }
    if (o.b4 != nullptr) {
        o.b4[i] = make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
    } else if (o.bf != nullptr) {
        __nv_bfloat16* p = o.bf + (i << 2);
        p[0] = __float2bfloat16_rn(v.x);
        p[1] = __float2bfloat16_rn(v.y);
        p[2] = __float2bfloat16_rn(v.z);
        p[3] = __float2bfloat16_rn(v.w);
    }
}

__device__ __forceinline__ float dot4_quad(const float4 a[4], const float4 b[4]) {
    return dot4_f32(a[0], b[0]) + dot4_f32(a[1], b[1]) + dot4_f32(a[2], b[2]) +
        dot4_f32(a[3], b[3]);
}

__device__ __forceinline__ float f4_gx_dot(float4 d, float4 g, float4 x) {
    return fmaf(d.x * g.x, x.x, fmaf(d.y * g.y, x.y, fmaf(d.z * g.z, x.z, (d.w * g.w) * x.w)));
}

__device__ __forceinline__ float4 f4_mul3(float4 x, float s, float4 g) {
    return make_float4(x.x * s * g.x, x.y * s * g.y, x.z * s * g.z, x.w * s * g.w);
}

__device__ __forceinline__ float4 f4_post_dx(float4 d, float4 g, float4 x, float rs, float c) {
    const float x0 = rs * (d.x * g.x - x.x * c), x1 = rs * (d.y * g.y - x.y * c),
                x2 = rs * (d.z * g.z - x.z * c), x3 = rs * (d.w * g.w - x.w * c);
    return make_float4(x0, x1, x2, x3);
}

__device__ __forceinline__ float cached_or(const float* sm, const float* gm, int c, float def) {
    return (c < kFastWidth) ? sm[c] : ((gm != nullptr) ? gm[c] : def);
}

// Fused 1-Pass Online-Softmax BF16 FlashAttnRes + RMSNorm Forward (FP32 accumulation).
__global__ __launch_bounds__(128, 4) void v71_attnres_rmsnorm_fwd_bf16_g4_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v
) {
    alignas(16) __shared__ float s_q[kFastWidth], s_g[kFastWidth];
    __shared__ float s_score[4][kMaxSources], s_rstd[4][kMaxSources], s_wgt[4][kMaxSources];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int cache_w = (cfg.width < kFastWidth) ? cfg.width : kFastWidth;
    for (int col = tid; col < cache_w; col += 128) {
        s_q[col] = (v.query != nullptr) ? v.query[col] : 0.0F;
        s_g[col] = (v.norm_gamma != nullptr) ? v.norm_gamma[col] : 1.0F;
    }
    __syncthreads();
    if (row >= cfg.rows) {
        return;
    }
    const std::size_t row_off = uz(row) * uz(cfg.width);
    const float wf = static_cast<float>(cfg.width), inv_w = 1.0F / wf, inv_sqrt_w = rsqrtf(wf);
    const bool emit_ln = (v.ln_f32_out != nullptr) || (v.ln_bf16_out != nullptr),
               need_ln = emit_ln || (v.ln_rstd_out != nullptr);
    float m_run = -INFINITY, l_run = 0.0F;

    if ((cfg.width <= kFastWidth) && ((cfg.width & 3) == 0) && is_al(v.v_bank_bf16, 7U)) {
        const int w4 = cfg.width >> 2;
        float4 q[4], a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        load_f4_quad(s_q, lane, w4, q);
        for (int k = 0; k < cfg.num_sources; ++k) {
            float4 vv[4];
            load_bf16_quad(v.v_bank_bf16 + bank_off(k, row, cfg.rows, cfg.width), lane, w4, vv);
            const float rstd_k = rsqrtf(warp_sum_f32(dot4_quad(vv, vv)) * inv_w + cfg.rms_eps);
            const float score_k = (warp_sum_f32(dot4_quad(q, vv)) * rstd_k) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][k] = rstd_k;
                s_score[warp][k] = score_k;
            }
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k),
                        rescale = (k == 0) ? 0.0F : expf(m_run - m_new),
                        p_k = expf(score_k - m_new);
            l_run = l_run * rescale + p_k;
            m_run = m_new;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = (k == 0) ? vv[j] : f4_fma_s(p_k, vv[j], f4_scale(a[j], rescale));
            }
        }
        const float inv_l = 1.0F / l_run;
        const RowOut4 xo = make_out4(v.x_in_f32_out, nullptr, row_off);
        float sq_x = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = f4_scale(a[j], inv_l);
            sq_x += dot4_f32(a[j], a[j]);
            if (v.x_in_f32_out != nullptr && lane + j * 32 < w4) {
                store_out4(xo, lane + j * 32, a[j]);
            }
        }
        const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
        if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        if (emit_ln) {
            const auto* sg4 = reinterpret_cast<const float4*>(s_g);
            const RowOut4 lo = make_out4(v.ln_f32_out, v.ln_bf16_out, row_off);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (lane + j * 32 < w4) {
                    store_out4(lo, lane + j * 32, f4_mul3(a[j], ln_rs, sg4[lane + j * 32]));
                }
            }
        }
    } else {
        for (int k = 0; k < cfg.num_sources; ++k) {
            const __nv_bfloat16* v_k = v.v_bank_bf16 + bank_off(k, row, cfg.rows, cfg.width);
            float sq_sum = 0.0F, qdot = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float vk = __bfloat162float(v_k[col]);
                sq_sum = fmaf(vk, vk, sq_sum);
                qdot = fmaf(cached_or(s_q, v.query, col, 0.0F), vk, qdot);
            }
            const float rstd_k = rsqrtf(warp_sum_f32(sq_sum) * inv_w + cfg.rms_eps);
            const float score_k = (warp_sum_f32(qdot) * rstd_k) * inv_sqrt_w;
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
        float* xr = row_ptr(v.x_in_f32_out, row_off);
        auto mix = [&](int col) {
            float acc = 0.0F;
            for (int k = 0; k < cfg.num_sources; ++k) {
                const auto* vk = v.v_bank_bf16 + bank_off(k, row, cfg.rows, cfg.width);
                acc = fmaf(s_wgt[warp][k], __bfloat162float(vk[col]), acc);
            }
            return acc;
        };
        float sq_x = 0.0F;
        for (int col = lane; (xr != nullptr || need_ln) && col < cfg.width; col += 32) {
            const float xv = mix(col);
            if (xr != nullptr) {
                xr[col] = xv;
            }
            sq_x = fmaf(xv, xv, sq_x);
        }
        const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
        if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        float* lr = row_ptr(v.ln_f32_out, row_off);
        __nv_bfloat16* lbr = row_ptr(v.ln_bf16_out, row_off);
        for (int col = lane; emit_ln && col < cfg.width; col += 32) {
            const float xv = (xr != nullptr) ? xr[col] : mix(col);
            store_pair(lr, lbr, col, xv * ln_rs * cached_or(s_g, v.norm_gamma, col, 1.0F));
        }
    }
    if (v.alpha_out != nullptr || v.rstd_out != nullptr) {
        __syncwarp();
        const float inv_l = 1.0F / l_run;
        const std::size_t a_off = uz(row) *
            uz((cfg.total_queries > cfg.num_sources) ? cfg.total_queries : cfg.num_sources);
        for (int k = lane; k < cfg.num_sources; k += 32) {
            if (v.alpha_out != nullptr) {
                v.alpha_out[a_off + uz(k)] = expf(s_score[warp][k] - m_run) * inv_l;
            }
            if (v.rstd_out != nullptr) {
                v.rstd_out[a_off + uz(k)] = s_rstd[warp][k];
            }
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
    int smem_w
) {
    extern __shared__ float s_dq[];
    __shared__ float s_dg[kFastWidth];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = cfg.rows, w = cfg.width, src_k = v.src_index, q_start = (src_k > 0) ? src_k : 1;
    const int n_cons = total_q - src_k, dg_w = (w < kFastWidth) ? w : kFastWidth;
    const bool do_dq = !kWriteCoeff && (v.dq_bank != nullptr), do_dq_smem = do_dq && (smem_w > 0);
    const bool do_dg = (v.dgamma_post != nullptr),
               emit_dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr),
               need_post = do_dg || emit_dx;

    for (int i = tid; !kWriteCoeff && do_dq_smem && i < n_cons * smem_w; i += 128) {
        s_dq[i] = 0.0F;
    }
    for (int c = tid; do_dg && c < dg_w; c += 128) {
        s_dg[c] = 0.0F;
    }
    if (do_dq_smem || do_dg) {
        __syncthreads();
    }

    const std::size_t w_sz = uz(w);
    const float wf = static_cast<float>(w), inv_w = 1.0F / wf, inv_sqrt_w = rsqrtf(wf);
    const int row0 = static_cast<int>(blockIdx.x) * 4 + warp,
              row_stride = static_cast<int>(gridDim.x) * 4;

    if constexpr (kFast4) {
        const int w4 = w >> 2;
        for (int row = row0; row < r; row += row_stride) {
            const std::size_t row_off = uz(row) * w_sz;
            float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
            if (src_k == 0) {
                load_bf16_quad(v.dy_bank_bf16 + row_off, lane, w4, dv);
            }
            if (q_start < total_q) {
                uint2 vk_r[4];
                load_bf16_raw(bptr(v.v_bank_bf16, src_k, row, r, w), lane, w4, vk_r);
                for (int q = q_start; q < total_q; ++q) {
                    uint2 d_r[4];
                    load_bf16_raw(bptr(v.dy_bank_bf16, q, row, r, w), lane, w4, d_r);
                    const auto* qp4 =
                        reinterpret_cast<const float4*>(row_ptr(v.queries, uz(q) * w_sz));
                    float da_loc = 0.0F, qv_loc = 0.0F;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 vkj = unpack_bf16x4(vk_r[j]);
                        const float4 qqj =
                            (qp4 != nullptr) ? load_f4(qp4, lane + j * 32, w4) : f4_zero();
                        da_loc += dot4_f32(unpack_bf16x4(d_r[j]), vkj);
                        qv_loc += dot4_f32(qqj, vkj);
                    }
                    const float da_k = warp_sum_f32(da_loc), qv_k = warp_sum_f32(qv_loc);
                    const std::size_t ab_idx = bank_off(q, row, r, total_q) + uz(src_k);
                    const float a_qk = v.alpha_bank[ab_idx], r_qk = v.rstd_bank[ab_idx];
                    const float mda = v.mean_da_bank[bank_off(q, row, r, 1)];
                    const float coeff = a_qk * (da_k - mda) * inv_sqrt_w * r_qk;
                    const float srw = qv_k * r_qk * r_qk * inv_w;
                    if constexpr (kWriteCoeff) {
                        if (lane == 0) {
                            v.coeff_bf16_out[uz(q - q_start) * uz(r) + uz(row)] =
                                __float2bfloat16_rn(coeff);
                        }
                    }
                    float* s_row = kWriteCoeff ? nullptr : (s_dq + uz(q - src_k) * uz(smem_w));
                    float* g_row = kWriteCoeff ? nullptr : row_ptr(v.dq_bank, uz(q) * w_sz);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 vkj = unpack_bf16x4(vk_r[j]), dj = unpack_bf16x4(d_r[j]);
                        const float4 qqj =
                            (qp4 != nullptr) ? load_f4(qp4, lane + j * 32, w4) : f4_zero();
                        dv[j] = f4_attnres_dv(dv[j], a_qk, dj, coeff, qqj, srw, vkj);
                        if constexpr (!kWriteCoeff) {
                            if (do_dq_smem && coeff != 0.0F) {
                                flush_dq4(s_row, g_row, lane + j * 32, w4, smem_w, coeff, vkj);
                            }
                        }
                    }
                }
            }
            if (need_post) {
                float4 x[4];
                if (v.post_x_bf16_in != nullptr) {
                    load_bf16_quad(v.post_x_bf16_in + row_off, lane, w4, x);
                } else {
                    load_f4_quad(v.post_x_in + row_off, lane, w4, x);
                }
                const float rs = (v.post_rstd != nullptr)
                    ? v.post_rstd[row]
                    : rsqrtf(warp_sum_f32(dot4_quad(x, x)) * inv_w + cfg.rms_eps);
                const auto* pg4 = reinterpret_cast<const float4*>(v.post_gamma);
                float gx = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (do_dg) {
                        flush_f4_smem(s_dg, lane + j * 32, w4, f4_mul3(dv[j], rs, x[j]));
                    }
                    gx += emit_dx ? f4_gx_dot(dv[j], load_g4(pg4, lane + j * 32, w4), x[j]) : 0.0F;
                }
                if (emit_dx) {
                    const float c = (warp_sum_f32(gx) * inv_w) * rs * rs;
                    const RowOut4 o = make_out4(v.dx_f32_out, v.dx_bf16_out, row_off);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (lane + j * 32 < w4) {
                            const float4 gj = load_g4(pg4, lane + j * 32, w4);
                            store_out4(o, lane + j * 32, f4_post_dx(dv[j], gj, x[j], rs, c));
                        }
                    }
                }
            }
        }
    } else {
        float* sa = s_dq + uz(n_cons) * uz(smem_w) + warp * 3 * kMaxSources;
        float *sc = sa + kMaxSources, *ss = sc + kMaxSources;
        const bool has_mda = (v.mean_da_bank != nullptr);
        for (int row = row0; row < r; row += row_stride) {
            const std::size_t row_off = uz(row) * w_sz;
            const __nv_bfloat16* v_k = bptr(v.v_bank_bf16, src_k, row, r, w);
            for (int q = src_k; q < total_q; ++q) {
                if (q == 0) {
                    if (lane == 0) {
                        sa[0] = 1.0F;
                        sc[0] = ss[0] = 0.0F;
                    }
                    continue;
                }
                const __nv_bfloat16* dy_q = bptr(v.dy_bank_bf16, q, row, r, w);
                const float* qp = row_ptr(v.queries, uz(q) * w_sz);
                const std::size_t ab_off = bank_off(q, row, r, total_q);
                const int j0 = has_mda ? src_k : 0, j1 = has_mda ? src_k : q;
                float mean_da = 0.0F, da_k = 0.0F, qv_k = 0.0F;
                for (int j = j0; j <= j1; ++j) {
                    const auto* v_j = bptr(v.v_bank_bf16, j, row, r, w);
                    float dot_dy = 0.0F, dot_qv = 0.0F;
                    for (int col = lane; col < w; col += 32) {
                        const float vj = __bfloat162float(v_j[col]);
                        dot_dy = fmaf(__bfloat162float(dy_q[col]), vj, dot_dy);
                        dot_qv = (j == src_k && qp != nullptr) ? fmaf(qp[col], vj, dot_qv) : dot_qv;
                    }
                    dot_dy = warp_sum_f32(dot_dy);
                    if (j == src_k) {
                        da_k = dot_dy;
                        qv_k = warp_sum_f32(dot_qv);
                    }
                    if (!has_mda) {
                        mean_da = fmaf(v.alpha_bank[ab_off + uz(j)], dot_dy, mean_da);
                    }
                }
                mean_da = has_mda ? v.mean_da_bank[bank_off(q, row, r, 1)] : mean_da;
                if (lane == 0) {
                    const float a_qk = v.alpha_bank[ab_off + uz(src_k)],
                                r_qk = v.rstd_bank[ab_off + uz(src_k)],
                                c_qk = a_qk * (da_k - mean_da) * inv_sqrt_w * r_qk;
                    sa[q] = a_qk;
                    sc[q] = c_qk;
                    ss[q] = qv_k * r_qk * r_qk * inv_w;
                    if (v.coeff_bf16_out != nullptr) {
                        auto* co = v.coeff_bf16_out;
                        co[uz(q - q_start) * uz(r) + uz(row)] = __float2bfloat16_rn(c_qk);
                    }
                }
            }
            __syncwarp();
            auto eval_dv = [&](int col, bool accum_dq) {
                const float vk_c = __bfloat162float(v_k[col]);
                float dv_acc = 0.0F;
                for (int q = src_k; q < total_q; ++q) {
                    const auto* dyr = bptr(v.dy_bank_bf16, q, row, r, w);
                    dv_acc = fmaf(sa[q], __bfloat162float(dyr[col]), dv_acc);
                    if (q > 0) {
                        const float coeff = sc[q], dqp = coeff * vk_c;
                        const float qv =
                            (v.queries != nullptr) ? v.queries[uz(q) * w_sz + uz(col)] : 0.0F;
                        dv_acc = fmaf(coeff, qv - ss[q] * vk_c, dv_acc);
                        if (accum_dq && dqp != 0.0F) {
                            float* dst = (col < smem_w)
                                ? (s_dq + uz(q - src_k) * uz(smem_w) + uz(col))
                                : (v.dq_bank + uz(q) * w_sz + uz(col));
                            atomicAdd(dst, dqp);
                        }
                    }
                }
                return dv_acc;
            };
            const __nv_bfloat16* pxb = need_post ? row_ptr(v.post_x_bf16_in, row_off) : nullptr;
            const float* pxr = need_post ? row_ptr(v.post_x_in, row_off) : nullptr;
            float sq = 0.0F;
            const bool calc_rs = need_post && (v.post_rstd == nullptr);
            for (int col = lane; calc_rs && col < w; col += 32) {
                const float xv = (pxb != nullptr) ? __bfloat162float(pxb[col]) : pxr[col];
                sq = fmaf(xv, xv, sq);
            }
            const float rs = need_post
                ? (calc_rs ? rsqrtf(warp_sum_f32(sq) * inv_w + cfg.rms_eps) : v.post_rstd[row])
                : 0.0F;
            float dot_gx = 0.0F;
            for (int col = lane; (do_dq || need_post) && col < w; col += 32) {
                const float dv_c = eval_dv(col, do_dq);
                if (need_post) {
                    const float xv = (pxb != nullptr) ? __bfloat162float(pxb[col]) : pxr[col];
                    const float gv = (v.post_gamma != nullptr) ? v.post_gamma[col] : 1.0F;
                    dot_gx = fmaf(dv_c * gv, xv, dot_gx);
                    if (do_dg) {
                        float* dp = (col < kFastWidth) ? &s_dg[col] : (v.dgamma_post + col);
                        atomicAdd(dp, dv_c * xv * rs);
                    }
                }
            }
            const float c = emit_dx ? ((warp_sum_f32(dot_gx) * inv_w) * rs * rs) : 0.0F;
            float* dxr = row_ptr(v.dx_f32_out, row_off);
            __nv_bfloat16* dxbr = row_ptr(v.dx_bf16_out, row_off);
            for (int col = lane; emit_dx && col < w; col += 32) {
                const float xv = (pxb != nullptr) ? __bfloat162float(pxb[col]) : pxr[col];
                const float gv = (v.post_gamma != nullptr) ? v.post_gamma[col] : 1.0F;
                store_pair(dxr, dxbr, col, rs * (eval_dv(col, false) * gv - xv * c));
            }
        }
    }
    if (do_dq_smem || do_dg) {
        __syncthreads();
        for (int i = tid; !kWriteCoeff && do_dq_smem && i < n_cons * smem_w; i += 128) {
            if (s_dq[i] != 0.0F) {
                const int o = i / smem_w;
                atomicAdd(v.dq_bank + uz(src_k + o) * w_sz + uz(i - o * smem_w), s_dq[i]);
            }
        }
        for (int c = tid; do_dg && c < dg_w; c += 128) {
            if (s_dg[c] != 0.0F) {
                atomicAdd(v.dgamma_post + c, s_dg[c]);
            }
        }
    }
}

void check_arg(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(msg);
    }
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
    check_arg(cfg.num_sources <= kMaxSources && v.v_bank_bf16 != nullptr, "attnres_rms_fwd_g4");
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    v71_attnres_rmsnorm_fwd_bf16_g4_kernel<<<blocks, 128U, 0U, s>>>(cfg, v);
}

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0 || cfg.width <= 0) {
        return;
    }
    const int tq = (v.total_queries > 0) ? v.total_queries : cfg.total_queries;
    const int total_q = (tq > 0) ? tq : cfg.num_sources;
    const int src_k = v.src_index, n_cons = total_q - src_k, rb = (cfg.rows + 3) / 4;
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    check_arg(
        total_q >= 1 && total_q <= kMaxSources && src_k >= 0 && src_k < total_q &&
            v.v_bank_bf16 != nullptr && v.dy_bank_bf16 != nullptr &&
            (!need_post || v.post_x_in != nullptr || v.post_x_bf16_in != nullptr) &&
            (total_q == 1 || (v.alpha_bank != nullptr && v.rstd_bank != nullptr)),
        "v71_attnres_pull_postnorm_bwd_bf16_g4 invalid args"
    );
    const bool use_fast = (cfg.width <= kFastWidth) && ((cfg.width & 3) == 0) &&
        (v.mean_da_bank != nullptr) && !(v.dq_bank != nullptr && v.coeff_bf16_out != nullptr) &&
        is_al(v.v_bank_bf16, 7U) && is_al(v.dy_bank_bf16, 7U) && is_al(v.queries, 15U) &&
        is_al(v.post_gamma, 15U) &&
        (!need_post ||
         ((v.post_x_bf16_in != nullptr) ? is_al(v.post_x_bf16_in, 7U) : is_al(v.post_x_in, 15U)));
    const bool use_coeff = use_fast && (v.coeff_bf16_out != nullptr) && (v.dq_bank == nullptr);
    const int sm = query_cur_sm_count(), cap = use_coeff ? (sm * 10) : std::max(256, sm * 4);
    const unsigned int blocks = static_cast<unsigned int>(
        (v.dq_bank != nullptr || v.dgamma_post != nullptr) ? std::min(rb, cap) : rb
    );
    const int smem_w = (v.dq_bank == nullptr)
        ? 0
        : (use_fast ? cfg.width : std::min(cfg.width, kMaxFallbackDqFloats / n_cons));
    const std::size_t smem_bytes =
        (uz(n_cons) * uz(smem_w) + uz(use_fast ? 0 : kFallbackScratchFloats)) * sizeof(float);
    auto* const fn = use_coeff ? v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<true, true>
        : use_fast             ? v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<true, false>
                               : v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<false, false>;
    if (use_fast && smem_bytes + uz(kFastWidth) * sizeof(float) > kDefaultMaxSmemBytes) {
        const int sb = static_cast<int>(smem_bytes);
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sb);
    }
    fn<<<blocks, 128U, smem_bytes, s>>>(cfg, v, total_q, smem_w);
}

}  // namespace hydra3::v71::kernels
