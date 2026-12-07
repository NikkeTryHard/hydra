#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr int kFastWidth = 512;
constexpr int kMaxSmemWidth = 1024;
constexpr int kMaxSources = 32;
constexpr int kMaxPullDqSmemFloats = 10240;

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 1);
    return val;
}

// 1-Pass Online-Softmax FlashAttnRes Forward with 1/sqrt(W) query-key scaling.
// For width <= 512 (covering both tiny W=64 gradcheck and production W=512), each source
// row in v_bank is loaded from DRAM strictly once into SMEM and folded via online softmax.
__global__ __launch_bounds__(
    128
) void v71_sublayer_attnres_fwd_kernel(SublayerAttnResConfig cfg, SublayerAttnResFwdViews v) {
    __shared__ float s_q[kFastWidth];
    __shared__ float s_acc[4][kFastWidth];
    __shared__ float s_vcur[4][kFastWidth];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[4][kMaxSources];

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

    if (cfg.width <= kFastWidth) {
        for (int k = 0; k < cfg.num_sources; ++k) {
            const float* v_k =
                v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz;
            float sq_sum = 0.0F;
            float qdot = 0.0F;
            for (int col = lane; col < cfg.width; col += 32) {
                const float vk = v_k[col];
                s_vcur[warp][col] = vk;
                sq_sum = fmaf(vk, vk, sq_sum);
                qdot = fmaf(s_q[col], vk, qdot);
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
            const float p_k = expf(score_k - m_new);
            l_run = l_run * rescale + p_k;
            m_run = m_new;
            if (k == 0) {
                for (int col = lane; col < cfg.width; col += 32) {
                    s_acc[warp][col] = s_vcur[warp][col];
                }
            } else {
                for (int col = lane; col < cfg.width; col += 32) {
                    s_acc[warp][col] = fmaf(p_k, s_vcur[warp][col], s_acc[warp][col] * rescale);
                }
            }
        }
        __syncwarp();
        const float inv_l = 1.0F / l_run;
        float* out_row = v.out + row_off;
        for (int col = lane; col < cfg.width; col += 32) {
            out_row[col] = s_acc[warp][col] * inv_l;
        }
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
            s_vcur[warp][lane] = expf(s_score[warp][lane] - m_run) * inv_l;
        }
        __syncwarp();
        float* out_row = v.out + row_off;
        for (int col = lane; col < cfg.width; col += 32) {
            float acc = 0.0F;
            for (int k = 0; k < cfg.num_sources; ++k) {
                const float* v_k =
                    v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz;
                acc = fmaf(s_vcur[warp][k], v_k[col], acc);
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
    __shared__ float s_q[kMaxSmemWidth];
    __shared__ float s_dq[kMaxSmemWidth];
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
        for (int k = 0; k < cfg.num_sources; ++k) {
            const float* v_k =
                v.v_bank + (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz;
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
            for (int k = 0; k < cfg.num_sources; ++k) {
                const std::size_t elem_off =
                    (static_cast<std::size_t>(k) * rows_sz + row_sz) * width_sz +
                    static_cast<std::size_t>(col);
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

// Atomic-free Exact-Pull backward for source `k = v.src_index`: pulls contributions from all
// consumer queries q in [k .. total_q - 1] directly into dv_bank[k] with ZERO atomicAdds on
// dv_bank, and accumulates source k's exact contribution into dq_bank[k .. total_q - 1].
__global__ __launch_bounds__(128) void v71_sublayer_attnres_pull_bwd_kernel(
    SublayerAttnResConfig cfg,
    SublayerAttnResBwdViews v,
    int total_q,
    int max_src,
    int smem_w
) {
    extern __shared__ float s_dq[];
    __shared__ float s_alpha_q[4][kMaxSources];
    __shared__ float s_coeff_q[4][kMaxSources];
    __shared__ float s_srw_q[4][kMaxSources];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int src_k = v.src_index;
    const int n_cons = total_q - src_k;
    const bool do_dq = (v.dq_bank != nullptr);

    if (do_dq && smem_w > 0) {
        const int total_smem = n_cons * smem_w;
        for (int idx = tid; idx < total_smem; idx += 128) {
            s_dq[idx] = 0.0F;
        }
        __syncthreads();
    }

    const std::size_t rows_sz = static_cast<std::size_t>(cfg.rows);
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t max_src_sz = static_cast<std::size_t>(max_src);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const std::size_t row_sz = static_cast<std::size_t>(row);

        for (int q = src_k; q < total_q; ++q) {
            if (q == 0) {
                if (lane == 0) {
                    s_alpha_q[warp][0] = 1.0F;
                    s_coeff_q[warp][0] = 0.0F;
                    s_srw_q[warp][0] = 0.0F;
                }
                continue;
            }
            const std::size_t q_sz = static_cast<std::size_t>(q);
            const float* dy_q = v.dy_bank + (q_sz * rows_sz + row_sz) * width_sz;
            const float* query_q = (v.queries != nullptr) ? (v.queries + q_sz * width_sz) : nullptr;
            const std::size_t ab_q_off = (q_sz * rows_sz + row_sz) * max_src_sz;

            float mean_da = 0.0F;
            float da_k = 0.0F;
            float qv_k = 0.0F;
            for (int j = 0; j <= q; ++j) {
                const float* v_j =
                    v.v_bank + (static_cast<std::size_t>(j) * rows_sz + row_sz) * width_sz;
                const float a_qj = v.alpha_bank[ab_q_off + static_cast<std::size_t>(j)];
                float dot_dy = 0.0F;
                if (j == src_k) {
                    float dot_qv = 0.0F;
                    for (int col = lane; col < cfg.width; col += 32) {
                        const float vj_c = v_j[col];
                        dot_dy = fmaf(dy_q[col], vj_c, dot_dy);
                        if (query_q != nullptr) {
                            dot_qv = fmaf(query_q[col], vj_c, dot_qv);
                        }
                    }
                    dot_dy = warp_sum_f32(dot_dy);
                    dot_qv = warp_sum_f32(dot_qv);
                    da_k = dot_dy;
                    qv_k = dot_qv;
                } else {
                    for (int col = lane; col < cfg.width; col += 32) {
                        dot_dy = fmaf(dy_q[col], v_j[col], dot_dy);
                    }
                    dot_dy = warp_sum_f32(dot_dy);
                }
                mean_da = fmaf(a_qj, dot_dy, mean_da);
            }

            if (lane == 0) {
                const float a_qk = v.alpha_bank[ab_q_off + static_cast<std::size_t>(src_k)];
                const float r_qk = v.rstd_bank[ab_q_off + static_cast<std::size_t>(src_k)];
                const float d_score = a_qk * (da_k - mean_da);
                s_alpha_q[warp][q] = a_qk;
                s_coeff_q[warp][q] = d_score * inv_sqrt_w * r_qk;
                s_srw_q[warp][q] = qv_k * r_qk * r_qk * inv_w;
            }
        }
        __syncwarp();

        const std::size_t src_row_off =
            (static_cast<std::size_t>(src_k) * rows_sz + row_sz) * width_sz;
        const float* v_k = v.v_bank + src_row_off;
        float* dv_k = (v.dv_bank != nullptr) ? (v.dv_bank + src_row_off) : nullptr;

        for (int col = lane; col < cfg.width; col += 32) {
            const float vk_c = v_k[col];
            const std::size_t col_sz = static_cast<std::size_t>(col);
            float dv_acc = 0.0F;
            for (int q = src_k; q < total_q; ++q) {
                const std::size_t q_sz = static_cast<std::size_t>(q);
                const float a_qk = s_alpha_q[warp][q];
                const float coeff_qk = s_coeff_q[warp][q];
                const float srw_qk = s_srw_q[warp][q];
                const float dy_qc = v.dy_bank[(q_sz * rows_sz + row_sz) * width_sz + col_sz];
                const float q_qc =
                    (v.queries != nullptr) ? v.queries[q_sz * width_sz + col_sz] : 0.0F;
                dv_acc = fmaf(a_qk, dy_qc, dv_acc);
                dv_acc = fmaf(coeff_qk, q_qc - srw_qk * vk_c, dv_acc);
                const float dq_part = coeff_qk * vk_c;
                if (do_dq && dq_part != 0.0F) {
                    if (col < smem_w) {
                        const std::size_t sm_idx =
                            static_cast<std::size_t>(q - src_k) * static_cast<std::size_t>(smem_w) +
                            col_sz;
                        atomicAdd(s_dq + sm_idx, dq_part);
                    } else {
                        atomicAdd(v.dq_bank + q_sz * width_sz + col_sz, dq_part);
                    }
                }
            }
            if (dv_k != nullptr) {
                if (v.accumulate_dv) {
                    dv_k[col] += dv_acc;
                } else {
                    dv_k[col] = dv_acc;
                }
            }
        }
    }

    if (do_dq && smem_w > 0) {
        __syncthreads();
        const int total_smem = n_cons * smem_w;
        for (int idx = tid; idx < total_smem; idx += 128) {
            const float total = s_dq[idx];
            if (total != 0.0F) {
                const int dq_off = idx / smem_w;
                const int col = idx - dq_off * smem_w;
                const std::size_t out_idx = static_cast<std::size_t>(src_k + dq_off) * width_sz +
                    static_cast<std::size_t>(col);
                atomicAdd(v.dq_bank + out_idx, total);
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

void launch_v71_sublayer_attnres_pull_bwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResBwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int total_q = (cfg.total_queries > 0) ? cfg.total_queries : cfg.num_sources;
    validate_sublayer_common(cfg.width, total_q);
    const int max_src = (v.max_sources > 0) ? v.max_sources : total_q;
    if (v.src_index < 0 || v.src_index >= total_q) {
        throw std::invalid_argument("v71_sublayer_attnres_pull_bwd src_index out of range");
    }
    if (max_src < total_q) {
        throw std::invalid_argument("v71_sublayer_attnres_pull_bwd max_sources < total_queries");
    }
    if (v.v_bank == nullptr || v.dy_bank == nullptr || v.alpha_bank == nullptr ||
        v.rstd_bank == nullptr) {
        throw std::invalid_argument("v71_sublayer_attnres_pull_bwd requires non-null bank inputs");
    }
    const int n_cons = total_q - v.src_index;
    const int smem_w =
        (v.dq_bank != nullptr) ? std::min(cfg.width, kMaxPullDqSmemFloats / n_cons) : 0;
    const std::size_t smem_bytes =
        static_cast<std::size_t>(n_cons) * static_cast<std::size_t>(smem_w) * sizeof(float);
    const int row_blocks = (cfg.rows + 3) / 4;
    const int capped = (v.dq_bank != nullptr) ? std::min(row_blocks, 256) : row_blocks;
    v71_sublayer_attnres_pull_bwd_kernel<<<
        static_cast<unsigned int>(capped),
        128U,
        smem_bytes,
        s>>>(cfg, v, total_q, max_src, smem_w);
}

}  // namespace hydra3::v71::kernels
