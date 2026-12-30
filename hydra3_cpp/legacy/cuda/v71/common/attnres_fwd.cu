#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

using detail::dot4_f32;
using detail::f4_fma_s;
using detail::f4_scale;
using detail::f4_zero;
using detail::is_aligned16;
using detail::load_f4;
using detail::warp_sum_f32;

constexpr int kFastWidth = 512;
constexpr int kMaxSmemWidth = 1024;
constexpr int kMaxSources = 32;

// 1-Pass Online-Softmax FlashAttnRes Forward with 1/sqrt(W) query-key scaling.
// For width <= 512 (aligned float4), each source row is loaded strictly once into registers.
__global__ __launch_bounds__(128, 4) void v71_sublayer_attnres_fwd_kernel(
    SublayerAttnResConfig cfg,
    SublayerAttnResFwdViews v
) {
    alignas(16) __shared__ float s_q[kFastWidth];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[4][kMaxSources];
    __shared__ float s_wgt[4][kMaxSources];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    const int q_cache_w = (cfg.width < kFastWidth) ? cfg.width : kFastWidth;
    for (int col = tid; col < q_cache_w; col += 128) {
        s_q[col] = (v.query != nullptr) ? v.query[col] : 0.0F;
    }
    __syncthreads();
    if (row >= cfg.rows) {
        return;
    }

    const std::size_t rows_sz = static_cast<std::size_t>(cfg.rows);
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t row_sz = static_cast<std::size_t>(row);
    const std::size_t row_off = row_sz * width_sz;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    float m_run = -INFINITY;
    float l_run = 0.0F;
    const bool fast4 = (cfg.width <= kFastWidth) && ((cfg.width & 3) == 0) &&
        is_aligned16(v.v_bank) && is_aligned16(v.out);

    if (fast4) {
        const int w4 = cfg.width >> 2;
        const auto* sq4 = reinterpret_cast<const float4*>(s_q);
        const float4 q0 = load_f4(sq4, lane, w4);
        const float4 q1 = load_f4(sq4, lane + 32, w4);
        const float4 q2 = load_f4(sq4, lane + 64, w4);
        const float4 q3 = load_f4(sq4, lane + 96, w4);
        float4 a0 = f4_zero();
        float4 a1 = f4_zero();
        float4 a2 = f4_zero();
        float4 a3 = f4_zero();

        for (int k = 0; k < cfg.num_sources; ++k) {
            const auto* vk4 = reinterpret_cast<const float4*>(
                v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz
            );
            const float4 v0 = load_f4(vk4, lane, w4);
            const float4 v1 = load_f4(vk4, lane + 32, w4);
            const float4 v2 = load_f4(vk4, lane + 64, w4);
            const float4 v3 = load_f4(vk4, lane + 96, w4);
            const float sq = warp_sum_f32(
                dot4_f32(v0, v0) + dot4_f32(v1, v1) + dot4_f32(v2, v2) + dot4_f32(v3, v3)
            );
            const float qd = warp_sum_f32(
                dot4_f32(q0, v0) + dot4_f32(q1, v1) + dot4_f32(q2, v2) + dot4_f32(q3, v3)
            );
            const float rstd_k = rsqrtf(sq * inv_w + cfg.rms_eps);
            const float score_k = (qd * rstd_k) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][k] = rstd_k;
                s_score[warp][k] = score_k;
            }
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k);
            const float rescale = (k == 0) ? 0.0F : expf(m_run - m_new);
            const float p_k = expf(score_k - m_new);
            l_run = l_run * rescale + p_k;
            m_run = m_new;
            if (k == 0) {
                a0 = v0;
                a1 = v1;
                a2 = v2;
                a3 = v3;
            } else {
                a0 = f4_fma_s(p_k, v0, f4_scale(a0, rescale));
                a1 = f4_fma_s(p_k, v1, f4_scale(a1, rescale));
                a2 = f4_fma_s(p_k, v2, f4_scale(a2, rescale));
                a3 = f4_fma_s(p_k, v3, f4_scale(a3, rescale));
            }
        }
        const float inv_l = 1.0F / l_run;
        auto* out4 = reinterpret_cast<float4*>(v.out + row_off);
        if (lane < w4) {
            out4[lane] = f4_scale(a0, inv_l);
        }
        if (lane + 32 < w4) {
            out4[lane + 32] = f4_scale(a1, inv_l);
        }
        if (lane + 64 < w4) {
            out4[lane + 64] = f4_scale(a2, inv_l);
        }
        if (lane + 96 < w4) {
            out4[lane + 96] = f4_scale(a3, inv_l);
        }
        // Synchronize warp before lanes > 0 read s_score/s_rstd written by lane 0 under Volta+ ITS.
        __syncwarp();
    } else {
        for (int k = 0; k < cfg.num_sources; ++k) {
            const float* v_k =
                v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz;
            float sq_sum = 0.0F;
            float qdot = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float vk = v_k[col];
                const float qv =
                    (col < kFastWidth) ? s_q[col] : ((v.query != nullptr) ? v.query[col] : 0.0F);
                sq_sum = fmaf(vk, vk, sq_sum);
                qdot = fmaf(qv, vk, qdot);
            }
            sq_sum = warp_sum_f32(sq_sum);
            qdot = warp_sum_f32(qdot);
            const float rstd_k = rsqrtf(sq_sum * inv_w + cfg.rms_eps);
            const float score_k = (qdot * rstd_k) * inv_sqrt_w;
            if (lane == 0) {
                s_rstd[warp][k] = rstd_k;
                s_score[warp][k] = score_k;
            }
            const float m_new = (k == 0) ? score_k : fmaxf(m_run, score_k);
            const float rescale = (k == 0) ? 0.0F : expf(m_run - m_new);
            l_run = l_run * rescale + expf(score_k - m_new);
            m_run = m_new;
        }
        __syncwarp();
        const float inv_l = 1.0F / l_run;
        if (lane < cfg.num_sources) {
            s_wgt[warp][lane] = expf(s_score[warp][lane] - m_run) * inv_l;
        }
        __syncwarp();
        float* out_row = v.out + row_off;
        for (int col = lane; col < cfg.width; col += 32) {
            float acc = 0.0F;
            for (int k = 0; k < cfg.num_sources; ++k) {
                const float* v_k =
                    v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz;
                acc = fmaf(s_wgt[warp][k], v_k[col], acc);
            }
            out_row[col] = acc;
        }
    }

    if (v.alpha_out != nullptr || v.rstd_out != nullptr) {
        const float inv_l = 1.0F / l_run;
        const int a_stride =
            (cfg.total_queries > cfg.num_sources) ? cfg.total_queries : cfg.num_sources;
        const std::size_t a_row_off = row_sz * static_cast<std::size_t>(a_stride);
        for (int k = lane; k < cfg.num_sources; k += 32) {
            const std::size_t idx = a_row_off + static_cast<std::size_t>(k);
            if (v.alpha_out != nullptr) {
                v.alpha_out[idx] = expf(s_score[warp][k] - m_run) * inv_l;
            }
            if (v.rstd_out != nullptr) {
                v.rstd_out[idx] = s_rstd[warp][k];
            }
        }
    }
}

// Single-query exact backward (dQ accumulated + dV[0..num_sources-1]) with 1/sqrt(W) scaling.
__global__ __launch_bounds__(
    128
) void v71_sublayer_attnres_bwd_kernel(SublayerAttnResConfig cfg, SublayerAttnResSingleBwdViews v) {
    alignas(16) __shared__ float s_q[kMaxSmemWidth];
    alignas(16) __shared__ float s_dq[kMaxSmemWidth];
    __shared__ float s_alpha[4][kMaxSources];
    __shared__ float s_rstd[4][kMaxSources];
    __shared__ float s_coeff[4][kMaxSources];
    __shared__ float s_srw[4][kMaxSources];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool do_dq = (v.dq_out != nullptr);
    const int smem_w = (cfg.width < kMaxSmemWidth) ? cfg.width : kMaxSmemWidth;

    for (int col = tid; col < smem_w; col += 128) {
        s_q[col] = (v.query != nullptr) ? v.query[col] : 0.0F;
        if (do_dq) {
            s_dq[col] = 0.0F;
        }
    }
    __syncthreads();

    const std::size_t rows_sz = static_cast<std::size_t>(cfg.rows);
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t stride_k = rows_sz * width_sz;
    const std::size_t a_stride_sz = static_cast<std::size_t>(
        (cfg.total_queries > cfg.num_sources) ? cfg.total_queries : cfg.num_sources
    );
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const std::size_t row_sz = static_cast<std::size_t>(row);
        const std::size_t row_off = row_sz * width_sz;
        const std::size_t a_row_off = row_sz * a_stride_sz;
        const float* dy_row = v.dy + row_off;

        if (lane < cfg.num_sources) {
            s_alpha[warp][lane] = v.alpha[a_row_off + static_cast<std::size_t>(lane)];
            s_rstd[warp][lane] = v.rstd[a_row_off + static_cast<std::size_t>(lane)];
        }
        __syncwarp();

        float mean_da = 0.0F;
#pragma unroll 1
        for (int k = 0; k < cfg.num_sources; ++k) {
            const float* v_k = v.v_bank + static_cast<std::size_t>(k) * stride_k + row_off;
            float da_k = 0.0F;
            float qv_k = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float vk = v_k[col];
                const float qv =
                    (col < kMaxSmemWidth) ? s_q[col] : ((v.query != nullptr) ? v.query[col] : 0.0F);
                da_k = fmaf(dy_row[col], vk, da_k);
                qv_k = fmaf(qv, vk, qv_k);
            }
            da_k = warp_sum_f32(da_k);
            qv_k = warp_sum_f32(qv_k);
            const float ak = s_alpha[warp][k];
            mean_da = fmaf(ak, da_k, mean_da);
            if (lane == 0) {
                s_coeff[warp][k] = da_k;
                const float rk = s_rstd[warp][k];
                s_srw[warp][k] = qv_k * rk * rk * inv_w;
            }
        }
        __syncwarp();

        if (lane < cfg.num_sources) {
            const float ak = s_alpha[warp][lane];
            const float rk = s_rstd[warp][lane];
            const float d_score = ak * (s_coeff[warp][lane] - mean_da);
            s_coeff[warp][lane] = d_score * inv_sqrt_w * rk;
        }
        __syncwarp();

        for (int col = lane; col < cfg.width; col += 32) {
            const float dy_c = dy_row[col];
            const float q_c =
                (col < kMaxSmemWidth) ? s_q[col] : ((v.query != nullptr) ? v.query[col] : 0.0F);
            float dq_c = 0.0F;
            std::size_t elem_off = row_off + static_cast<std::size_t>(col);
#pragma unroll 1
            for (int k = 0; k < cfg.num_sources; ++k, elem_off += stride_k) {
                const float vk_c = v.v_bank[elem_off];
                const float coeff_k = s_coeff[warp][k];
                dq_c = fmaf(coeff_k, vk_c, dq_c);
                if (v.dv_bank != nullptr) {
                    const float dv_val =
                        fmaf(s_alpha[warp][k], dy_c, coeff_k * (q_c - s_srw[warp][k] * vk_c));
                    if (v.accumulate_dv) {
                        v.dv_bank[elem_off] += dv_val;
                    } else {
                        v.dv_bank[elem_off] = dv_val;
                    }
                }
            }
            if (do_dq && dq_c != 0.0F) {
                if (col < kMaxSmemWidth) {
                    atomicAdd(&s_dq[col], dq_c);
                } else {
                    atomicAdd(v.dq_out + col, dq_c);
                }
            }
        }
    }

    if (do_dq) {
        __syncthreads();
        for (int col = tid; col < smem_w; col += 128) {
            const float total = s_dq[col];
            if (total != 0.0F) {
                atomicAdd(v.dq_out + col, total);
            }
        }
    }
}

void validate_sublayer_common(int width, int num_sources) {
    if (width <= 0) {
        throw std::invalid_argument("v71_sublayer_attnres requires width > 0");
    }
    if (num_sources < 1 || num_sources > kMaxSources) {
        throw std::invalid_argument("v71_sublayer_attnres requires 1 <= num_sources <= 32");
    }
}

}  // namespace

void launch_v71_sublayer_attnres_fwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResFwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    validate_sublayer_common(cfg.width, cfg.num_sources);
    if (v.v_bank == nullptr || v.out == nullptr) {
        throw std::invalid_argument("v71_sublayer_attnres_fwd requires non-null v_bank and out");
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    v71_sublayer_attnres_fwd_kernel<<<blocks, 128U, 0U, s>>>(cfg, v);
}

void launch_v71_sublayer_attnres_bwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResSingleBwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    validate_sublayer_common(cfg.width, cfg.num_sources);
    if (v.v_bank == nullptr || v.alpha == nullptr || v.rstd == nullptr || v.dy == nullptr) {
        throw std::invalid_argument("v71_sublayer_attnres_bwd requires non-null inputs");
    }
    const int row_blocks = (cfg.rows + 3) / 4;
    const int capped = (v.dq_out != nullptr) ? std::min(row_blocks, 256) : row_blocks;
    v71_sublayer_attnres_bwd_kernel<<<static_cast<unsigned int>(capped), 128U, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
