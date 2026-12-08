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
using detail::f4_add;
using detail::f4_attnres_dv;
using detail::f4_zero;
using detail::flush_dq4;
using detail::load_f4;
using detail::query_cur_sm_count;
using detail::warp_sum_f32;

constexpr int kFastWidth = 512;
constexpr int kMaxSources = 32;
constexpr int kMaxPullDqSmemFloats = 10240;

// Fallback Exact-Pull backward when mean_da_bank is absent or width > 512.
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
                dv_k[col] = v.accumulate_dv ? (dv_k[col] + dv_acc) : dv_acc;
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

// O(D^2) Single-Pass Register-Cached Exact-Pull Backward using precomputed mean_da_bank.
// Reads v_k once and each consumer dy_q strictly once via float4; zero j=0..q inner loop.
__global__ __launch_bounds__(128, 4) void v71_sublayer_attnres_pull_bwd_fast_kernel(
    SublayerAttnResConfig cfg,
    SublayerAttnResBwdViews v,
    int total_q,
    int max_src,
    int smem_w
) {
    extern __shared__ float s_dq[];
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

    const int w4 = cfg.width >> 2;
    const std::size_t rows_sz = static_cast<std::size_t>(cfg.rows);
    const std::size_t width_sz = static_cast<std::size_t>(cfg.width);
    const std::size_t max_src_sz = static_cast<std::size_t>(max_src);
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < cfg.rows; row += row_stride) {
        const std::size_t row_sz = static_cast<std::size_t>(row);
        const std::size_t src_off = (static_cast<std::size_t>(src_k) * rows_sz + row_sz) * width_sz;
        const auto* vk4 = reinterpret_cast<const float4*>(v.v_bank + src_off);
        const float4 vk0 = load_f4(vk4, lane, w4);
        const float4 vk1 = load_f4(vk4, lane + 32, w4);
        const float4 vk2 = load_f4(vk4, lane + 64, w4);
        const float4 vk3 = load_f4(vk4, lane + 96, w4);
        float4 dv0 = f4_zero();
        float4 dv1 = f4_zero();
        float4 dv2 = f4_zero();
        float4 dv3 = f4_zero();

        for (int q = src_k; q < total_q; ++q) {
            const std::size_t q_sz = static_cast<std::size_t>(q);
            const auto* dy4 =
                reinterpret_cast<const float4*>(v.dy_bank + (q_sz * rows_sz + row_sz) * width_sz);
            const float4 d0 = load_f4(dy4, lane, w4);
            const float4 d1 = load_f4(dy4, lane + 32, w4);
            const float4 d2 = load_f4(dy4, lane + 64, w4);
            const float4 d3 = load_f4(dy4, lane + 96, w4);
            if (q == 0) {
                dv0 = f4_add(dv0, d0);
                dv1 = f4_add(dv1, d1);
                dv2 = f4_add(dv2, d2);
                dv3 = f4_add(dv3, d3);
                continue;
            }
            const auto* q4 = (v.queries != nullptr)
                ? reinterpret_cast<const float4*>(v.queries + q_sz * width_sz)
                : nullptr;
            const float4 qq0 = (q4 != nullptr) ? load_f4(q4, lane, w4) : f4_zero();
            const float4 qq1 = (q4 != nullptr) ? load_f4(q4, lane + 32, w4) : f4_zero();
            const float4 qq2 = (q4 != nullptr) ? load_f4(q4, lane + 64, w4) : f4_zero();
            const float4 qq3 = (q4 != nullptr) ? load_f4(q4, lane + 96, w4) : f4_zero();

            const float da_k = warp_sum_f32(
                dot4_f32(d0, vk0) + dot4_f32(d1, vk1) + dot4_f32(d2, vk2) + dot4_f32(d3, vk3)
            );
            const float qv_k = warp_sum_f32(
                dot4_f32(qq0, vk0) + dot4_f32(qq1, vk1) + dot4_f32(qq2, vk2) + dot4_f32(qq3, vk3)
            );
            const std::size_t ab_idx =
                (q_sz * rows_sz + row_sz) * max_src_sz + static_cast<std::size_t>(src_k);
            const float a_qk = v.alpha_bank[ab_idx];
            const float r_qk = v.rstd_bank[ab_idx];
            const float mean_da = v.mean_da_bank[q_sz * rows_sz + row_sz];
            const float coeff_qk = a_qk * (da_k - mean_da) * inv_sqrt_w * r_qk;
            const float srw_qk = qv_k * r_qk * r_qk * inv_w;

            dv0 = f4_attnres_dv(dv0, a_qk, d0, coeff_qk, qq0, srw_qk, vk0);
            dv1 = f4_attnres_dv(dv1, a_qk, d1, coeff_qk, qq1, srw_qk, vk1);
            dv2 = f4_attnres_dv(dv2, a_qk, d2, coeff_qk, qq2, srw_qk, vk2);
            dv3 = f4_attnres_dv(dv3, a_qk, d3, coeff_qk, qq3, srw_qk, vk3);
            if (do_dq && coeff_qk != 0.0F) {
                float* s_row =
                    s_dq + static_cast<std::size_t>(q - src_k) * static_cast<std::size_t>(smem_w);
                float* g_row = v.dq_bank + q_sz * width_sz;
                flush_dq4(s_row, g_row, lane, w4, smem_w, coeff_qk, vk0);
                flush_dq4(s_row, g_row, lane + 32, w4, smem_w, coeff_qk, vk1);
                flush_dq4(s_row, g_row, lane + 64, w4, smem_w, coeff_qk, vk2);
                flush_dq4(s_row, g_row, lane + 96, w4, smem_w, coeff_qk, vk3);
            }
        }
        if (v.dv_bank != nullptr) {
            auto* dv4 = reinterpret_cast<float4*>(v.dv_bank + src_off);
            auto st = [&](int idx, float4 val) {
                if (idx < w4) {
                    dv4[idx] = v.accumulate_dv ? f4_add(dv4[idx], val) : val;
                }
            };
            st(lane, dv0);
            st(lane + 32, dv1);
            st(lane + 64, dv2);
            st(lane + 96, dv3);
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

void validate_pull_bwd(int width, int total_q, int max_src, const SublayerAttnResBwdViews& v) {
    if (width <= 0) {
        throw std::invalid_argument("v71_sublayer_attnres requires width > 0");
    }
    if (total_q < 1 || total_q > kMaxSources) {
        throw std::invalid_argument("v71_sublayer_attnres requires 1 <= num_sources <= 32");
    }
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
}

}  // namespace

void launch_v71_sublayer_attnres_pull_bwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResBwdViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0) {
        return;
    }
    const int total_q = (cfg.total_queries > 0) ? cfg.total_queries : cfg.num_sources;
    const int max_src = (v.max_sources > 0) ? v.max_sources : total_q;
    validate_pull_bwd(cfg.width, total_q, max_src, v);
    const int n_cons = total_q - v.src_index;
    const int smem_w =
        (v.dq_bank != nullptr) ? std::min(cfg.width, kMaxPullDqSmemFloats / n_cons) : 0;
    const std::size_t smem_bytes =
        static_cast<std::size_t>(n_cons) * static_cast<std::size_t>(smem_w) * sizeof(float);
    const int row_blocks = (cfg.rows + 3) / 4;
    const int cap = std::max(256, query_cur_sm_count() * 4);
    const int capped = (v.dq_bank != nullptr) ? std::min(row_blocks, cap) : row_blocks;
    const bool use_fast = (v.mean_da_bank != nullptr) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(v.v_bank) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(v.dy_bank) & 15U) == 0U) &&
        ((v.dv_bank == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.dv_bank) & 15U) == 0U)) &&
        ((v.queries == nullptr) || ((reinterpret_cast<std::uintptr_t>(v.queries) & 15U) == 0U));
    if (use_fast) {
        v71_sublayer_attnres_pull_bwd_fast_kernel<<<
            static_cast<unsigned int>(capped),
            128U,
            smem_bytes,
            s>>>(cfg, v, total_q, max_src, smem_w);
    } else {
        v71_sublayer_attnres_pull_bwd_kernel<<<
            static_cast<unsigned int>(capped),
            128U,
            smem_bytes,
            s>>>(cfg, v, total_q, max_src, smem_w);
    }
}

}  // namespace hydra3::v71::kernels
