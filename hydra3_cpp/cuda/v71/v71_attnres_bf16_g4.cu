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

constexpr int kFastWidth = 512, kMaxSources = 32, kMaxFallbackDqFloats = 10240;
constexpr int kFallbackScratchFloats = 4 * 3 * kMaxSources;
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

__device__ __forceinline__ void load_bf16_quad(const void* ptr, int lane, int w4, float4 dst[4]) {
    const auto* p = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 raw = (lane + j * 32 < w4) ? p[lane + j * 32] : make_uint2(0U, 0U);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        dst[j] = make_float4(lo.x, lo.y, hi.x, hi.y);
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
    return {
        fr,
        is_al(fr, 15U) ? reinterpret_cast<float4*>(fr) : nullptr,
        br,
        is_al(br, 7U) ? reinterpret_cast<uint2*>(br) : nullptr
    };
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
        const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
        o.b4[i] = {
            *reinterpret_cast<const unsigned*>(&lo),
            *reinterpret_cast<const unsigned*>(&hi)
        };
    } else if (o.bf != nullptr) {
        __nv_bfloat16* p = o.bf + (i << 2);
        p[0] = __float2bfloat16_rn(v.x);
        p[1] = __float2bfloat16_rn(v.y);
        p[2] = __float2bfloat16_rn(v.z);
        p[3] = __float2bfloat16_rn(v.w);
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

__device__ __forceinline__ float dot4_quad(const float4 a[4], const float4 b[4]) {
    return dot4_f32(a[0], b[0]) + dot4_f32(a[1], b[1]) + dot4_f32(a[2], b[2]) +
        dot4_f32(a[3], b[3]);
}

__device__ __forceinline__ float f4_gx_dot(float4 d, float4 g, float4 x) {
    return fmaf(d.x * g.x, x.x, fmaf(d.y * g.y, x.y, fmaf(d.z * g.z, x.z, (d.w * g.w) * x.w)));
}

__device__ __forceinline__ void f4_acc_dg(float4& dg, float4 d, float4 x, float rs) {
    dg.x = fmaf(d.x * x.x, rs, dg.x);
    dg.y = fmaf(d.y * x.y, rs, dg.y);
    dg.z = fmaf(d.z * x.z, rs, dg.z);
    dg.w = fmaf(d.w * x.w, rs, dg.w);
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
    const bool emit_ln = (v.ln_f32_out != nullptr) || (v.ln_bf16_out != nullptr);
    const bool need_ln = emit_ln || (v.ln_rstd_out != nullptr);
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
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k);
            const float rescale = (k == 0) ? 0.0F : expf(m_run - m_new);
            const float p_k = expf(score_k - m_new);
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
template <bool kFast4>
__global__ __launch_bounds__(128, 4) void v71_attnres_pull_postnorm_bwd_bf16_g4_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int smem_w
) {
    extern __shared__ float s_dq[];
    __shared__ float s_dg[kFastWidth];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int src_k = v.src_index, n_cons = total_q - src_k;
    const int dg_w = (cfg.width < kFastWidth) ? cfg.width : kFastWidth;
    const bool do_dq = (v.dq_bank != nullptr), do_dq_smem = do_dq && (smem_w > 0);
    const bool do_dg = (v.dgamma_post != nullptr);
    const bool emit_dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr);
    const bool need_post = do_dg || emit_dx;

    for (int i = tid; do_dq_smem && i < n_cons * smem_w; i += 128) {
        s_dq[i] = 0.0F;
    }
    for (int c = tid; do_dg && c < dg_w; c += 128) {
        s_dg[c] = 0.0F;
    }
    if (do_dq_smem || do_dg) {
        __syncthreads();
    }

    const std::size_t w_sz = uz(cfg.width);
    const float wf = static_cast<float>(cfg.width), inv_w = 1.0F / wf, inv_sqrt_w = rsqrtf(wf);
    const int row0 = static_cast<int>(blockIdx.x) * 4 + warp;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    if constexpr (kFast4) {
        const int w4 = cfg.width >> 2;
        float4 dg[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        bool any_row = false;
        for (int row = row0; row < cfg.rows; row += row_stride) {
            any_row = true;
            const std::size_t row_off = uz(row) * w_sz;
            float4 vk[4], dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
            load_bf16_quad(v.v_bank_bf16 + bank_off(src_k, row, cfg.rows, cfg.width), lane, w4, vk);
            for (int q = src_k; q < total_q; ++q) {
                float4 d[4];
                load_bf16_quad(v.dy_bank_bf16 + bank_off(q, row, cfg.rows, cfg.width), lane, w4, d);
                if (q == 0) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dv[j] = f4_add(dv[j], d[j]);
                    }
                    continue;
                }
                float4 qq[4];
                load_f4_quad(row_ptr(v.queries, uz(q) * w_sz), lane, w4, qq);
                const float da_k = warp_sum_f32(dot4_quad(d, vk));
                const float qv_k = warp_sum_f32(dot4_quad(qq, vk));
                const std::size_t ab_idx = bank_off(q, row, cfg.rows, total_q) + uz(src_k);
                const float a_qk = v.alpha_bank[ab_idx], r_qk = v.rstd_bank[ab_idx];
                const float mda = v.mean_da_bank[bank_off(q, row, cfg.rows, 1)];
                const float coeff = a_qk * (da_k - mda) * inv_sqrt_w * r_qk;
                const float srw = qv_k * r_qk * r_qk * inv_w;
                float* s_row = s_dq + uz(q - src_k) * uz(smem_w);
                float* g_row = row_ptr(v.dq_bank, uz(q) * w_sz);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dv[j] = f4_attnres_dv(dv[j], a_qk, d[j], coeff, qq[j], srw, vk[j]);
                    if (do_dq_smem && coeff != 0.0F) {
                        flush_dq4(s_row, g_row, lane + j * 32, w4, smem_w, coeff, vk[j]);
                    }
                }
            }
            if (need_post) {
                float4 x[4], g[4];
                load_f4_quad(v.post_x_in + row_off, lane, w4, x);
                const float rs = (v.post_rstd != nullptr)
                    ? v.post_rstd[row]
                    : rsqrtf(warp_sum_f32(dot4_quad(x, x)) * inv_w + cfg.rms_eps);
                const auto* pg4 = reinterpret_cast<const float4*>(v.post_gamma);
                float gx = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (do_dg) {
                        f4_acc_dg(dg[j], dv[j], x[j], rs);
                    }
                    g[j] = emit_dx ? load_g4(pg4, lane + j * 32, w4) : f4_zero();
                    gx += emit_dx ? f4_gx_dot(dv[j], g[j], x[j]) : 0.0F;
                }
                if (emit_dx) {
                    const float c = (warp_sum_f32(gx) * inv_w) * rs * rs;
                    const RowOut4 dxo = make_out4(v.dx_f32_out, v.dx_bf16_out, row_off);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (lane + j * 32 < w4) {
                            store_out4(dxo, lane + j * 32, f4_post_dx(dv[j], g[j], x[j], rs, c));
                        }
                    }
                }
            }
        }
        if (do_dg && any_row) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                flush_f4_smem(s_dg, lane + j * 32, w4, dg[j]);
            }
        }
    } else {
        float* sa = s_dq + uz(n_cons) * uz(smem_w) + warp * 3 * kMaxSources;
        float *sc = sa + kMaxSources, *ss = sc + kMaxSources;
        const bool has_mda = (v.mean_da_bank != nullptr);
        for (int row = row0; row < cfg.rows; row += row_stride) {
            const std::size_t row_off = uz(row) * w_sz;
            const __nv_bfloat16* v_k = v.v_bank_bf16 + bank_off(src_k, row, cfg.rows, cfg.width);
            for (int q = src_k; q < total_q; ++q) {
                if (q == 0) {
                    if (lane == 0) {
                        sa[0] = 1.0F;
                        sc[0] = ss[0] = 0.0F;
                    }
                    continue;
                }
                const __nv_bfloat16* dy_q = v.dy_bank_bf16 + bank_off(q, row, cfg.rows, cfg.width);
                const float* qp = row_ptr(v.queries, uz(q) * w_sz);
                const std::size_t ab_off = bank_off(q, row, cfg.rows, total_q);
                const int j0 = has_mda ? src_k : 0, j1 = has_mda ? src_k : q;
                float mean_da = 0.0F, da_k = 0.0F, qv_k = 0.0F;
                for (int j = j0; j <= j1; ++j) {
                    const auto* v_j = v.v_bank_bf16 + bank_off(j, row, cfg.rows, cfg.width);
                    float dot_dy = 0.0F, dot_qv = 0.0F;
                    for (int col = lane; col < cfg.width; col += 32) {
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
                mean_da = has_mda ? v.mean_da_bank[bank_off(q, row, cfg.rows, 1)] : mean_da;
                if (lane == 0) {
                    const float a_qk = v.alpha_bank[ab_off + uz(src_k)],
                                r_qk = v.rstd_bank[ab_off + uz(src_k)];
                    sa[q] = a_qk;
                    sc[q] = a_qk * (da_k - mean_da) * inv_sqrt_w * r_qk;
                    ss[q] = qv_k * r_qk * r_qk * inv_w;
                }
            }
            __syncwarp();
            auto eval_dv = [&](int col, bool accum_dq) {
                const float vk_c = __bfloat162float(v_k[col]);
                float dv_acc = 0.0F;
                for (int q = src_k; q < total_q; ++q) {
                    const auto* dyr = v.dy_bank_bf16 + bank_off(q, row, cfg.rows, cfg.width);
                    dv_acc = fmaf(sa[q], __bfloat162float(dyr[col]), dv_acc);
                    if (q > 0) {
                        const float coeff = sc[q], dqp = coeff * vk_c;
                        const float* qp = row_ptr(v.queries, uz(q) * w_sz);
                        dv_acc =
                            fmaf(coeff, ((qp != nullptr) ? qp[col] : 0.0F) - ss[q] * vk_c, dv_acc);
                        if (accum_dq && dqp != 0.0F) {
                            const std::size_t si = uz(q - src_k) * uz(smem_w) + uz(col);
                            float* dst =
                                (col < smem_w) ? (s_dq + si) : (v.dq_bank + uz(q) * w_sz + uz(col));
                            atomicAdd(dst, dqp);
                        }
                    }
                }
                return dv_acc;
            };
            const float* post_xr = need_post ? (v.post_x_in + row_off) : nullptr;
            float sq = 0.0F;
            const bool calc_rs = need_post && (v.post_rstd == nullptr);
            for (int col = lane; calc_rs && col < cfg.width; col += 32) {
                sq = fmaf(post_xr[col], post_xr[col], sq);
            }
            const float rs = need_post
                ? (calc_rs ? rsqrtf(warp_sum_f32(sq) * inv_w + cfg.rms_eps) : v.post_rstd[row])
                : 0.0F;
            float dot_gx = 0.0F;
            for (int col = lane; (do_dq || need_post) && col < cfg.width; col += 32) {
                const float dv_c = eval_dv(col, do_dq);
                if (need_post) {
                    const float xv = post_xr[col];
                    const float gv = (v.post_gamma != nullptr) ? v.post_gamma[col] : 1.0F;
                    dot_gx = fmaf(dv_c * gv, xv, dot_gx);
                    if (do_dg) {
                        atomicAdd(
                            (col < kFastWidth) ? &s_dg[col] : (v.dgamma_post + col),
                            dv_c * xv * rs
                        );
                    }
                }
            }
            const float c = emit_dx ? ((warp_sum_f32(dot_gx) * inv_w) * rs * rs) : 0.0F;
            float* dxr = row_ptr(v.dx_f32_out, row_off);
            __nv_bfloat16* dxbr = row_ptr(v.dx_bf16_out, row_off);
            for (int col = lane; emit_dx && col < cfg.width; col += 32) {
                const float gv = (v.post_gamma != nullptr) ? v.post_gamma[col] : 1.0F;
                store_pair(dxr, dxbr, col, rs * (eval_dv(col, false) * gv - post_xr[col] * c));
            }
        }
    }
    if (do_dq_smem || do_dg) {
        __syncthreads();
        for (int i = tid; do_dq_smem && i < n_cons * smem_w; i += 128) {
            if (s_dq[i] != 0.0F) {
                const int dq_off = i / smem_w;
                atomicAdd(v.dq_bank + uz(src_k + dq_off) * w_sz + uz(i - dq_off * smem_w), s_dq[i]);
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
    const int total_q = (v.total_queries > 0)
        ? v.total_queries
        : ((cfg.total_queries > 0) ? cfg.total_queries : cfg.num_sources);
    const int src_k = v.src_index;
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    check_arg(
        total_q >= 1 && total_q <= kMaxSources && src_k >= 0 && src_k < total_q &&
            v.v_bank_bf16 != nullptr && v.dy_bank_bf16 != nullptr &&
            (!need_post || v.post_x_in != nullptr) &&
            (total_q == 1 || (v.alpha_bank != nullptr && v.rstd_bank != nullptr)),
        "v71_attnres_pull_postnorm_bwd_bf16_g4 invalid args"
    );
    const int n_cons = total_q - src_k, rb = (cfg.rows + 3) / 4;
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const unsigned int blocks = static_cast<unsigned int>(
        (v.dq_bank != nullptr || v.dgamma_post != nullptr) ? std::min(rb, cap) : rb
    );
    const bool use_fast = (cfg.width <= kFastWidth) && ((cfg.width & 3) == 0) &&
        (v.mean_da_bank != nullptr) && is_al(v.v_bank_bf16, 7U) && is_al(v.dy_bank_bf16, 7U) &&
        is_al(v.queries, 15U) && is_al(v.post_x_in, 15U) && is_al(v.post_gamma, 15U);
    const int smem_w = (v.dq_bank == nullptr)
        ? 0
        : (use_fast ? cfg.width : std::min(cfg.width, kMaxFallbackDqFloats / n_cons));
    const std::size_t smem_bytes =
        (uz(n_cons) * uz(smem_w) + uz(use_fast ? 0 : kFallbackScratchFloats)) * sizeof(float);
    if (use_fast) {
        auto* const fn = v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<true>;
        if (smem_bytes + uz(kFastWidth) * sizeof(float) > kDefaultMaxSmemBytes) {
            (void)cudaFuncSetAttribute(
                fn,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            );
        }
        fn<<<blocks, 128U, smem_bytes, s>>>(cfg, v, total_q, smem_w);
    } else {
        v71_attnres_pull_postnorm_bwd_bf16_g4_kernel<false>
            <<<blocks, 128U, smem_bytes, s>>>(cfg, v, total_q, smem_w);
    }
}

}  // namespace hydra3::v71::kernels
