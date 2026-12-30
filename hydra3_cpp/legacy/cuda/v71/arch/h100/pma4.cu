#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Sz = std::size_t;

constexpr int kHd64 = 64;
constexpr int kPmaThreads = 128;
constexpr int kPmaWarps = kPmaThreads / 32;
constexpr int kMaxPmaSeq = 128;

// Hopper single-read PMA4 forward (head_dim == 64, seeds <= 4): reads K and V once across all
// seeds instead of 4x, caches seed_q in SMEM/regs, and reduces warp outputs in SMEM.
__global__ __launch_bounds__(kPmaThreads, 4) void v71_pma4_fwd_h100_kernel(
    Pma4Config cfg,
    Pma4FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    __shared__ float s_scores[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_q[kPmaWarps][64];
    __shared__ float s_out[kPmaWarps][kPmaWarps][64];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Sz w_sz = static_cast<Sz>(cfg.heads * 64);
    const Sz h_off = static_cast<Sz>(h * 64);
    const Sz kv_b = static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w_sz + h_off;
    const float scale = 0.125F;

    if (warp < cfg.seeds) {
        const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
        s_q[warp][lane] = v.seed_q[q_off + static_cast<Sz>(lane)];
        s_q[warp][lane + 32] = v.seed_q[q_off + static_cast<Sz>(lane + 32)];
    }
    __syncthreads();

    float q0[kPmaWarps], q1[kPmaWarps];
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        q0[s] = (s < cfg.seeds) ? s_q[s][lane] : 0.0F;
        q1[s] = (s < cfg.seeds) ? s_q[s][lane + 32] : 0.0F;
    }
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz k_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float k0 = v.k_proj[k_off + static_cast<Sz>(lane)];
        const float k1 = v.k_proj[k_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float dot = warp_sum_f32(fmaf(q0[s], k0, q1[s] * k1));
                if (lane == 0) {
                    s_scores[s][t] = dot * scale;
                }
            }
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        float mx = -INFINITY;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            mx = fmaxf(mx, s_scores[warp][t]);
        }
        mx = warp_max_f32(mx);
        float sum_e = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float ex = __expf(s_scores[warp][t] - mx);
            s_scores[warp][t] = ex;
            sum_e += ex;
        }
        const float inv_se = __frcp_rn(fmaxf(warp_sum_f32(sum_e), 1.0e-30F));
        const Sz p_base = ((static_cast<Sz>(b) * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)) *
                               static_cast<Sz>(cfg.seeds) +
                           static_cast<Sz>(warp)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float p = s_scores[warp][t] * inv_se;
            s_scores[warp][t] = p;
            if (v.attn_probs != nullptr) {
                v.attn_probs[p_base + static_cast<Sz>(t)] = p;
            }
        }
    }
    __syncthreads();

    float acc0[kPmaWarps]{}, acc1[kPmaWarps]{};
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz v_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float v0 = v.v_proj[v_off + static_cast<Sz>(lane)];
        const float v1 = v.v_proj[v_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float p = s_scores[s][t];
                acc0[s] = fmaf(p, v0, acc0[s]);
                acc1[s] = fmaf(p, v1, acc1[s]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        if (s < cfg.seeds) {
            s_out[warp][s][lane] = acc0[s];
            s_out[warp][s][lane + 32] = acc1[s];
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        const Sz out_off =
            (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(warp)) * w_sz +
            h_off;
        v.pooled_out[out_off + static_cast<Sz>(lane)] = s_out[0][warp][lane] +
            s_out[1][warp][lane] + s_out[2][warp][lane] + s_out[3][warp][lane];
        v.pooled_out[out_off + static_cast<Sz>(lane + 32)] = s_out[0][warp][lane + 32] +
            s_out[1][warp][lane + 32] + s_out[2][warp][lane + 32] + s_out[3][warp][lane + 32];
    }
}

// Hopper single-read PMA4 backward (head_dim == 64, seeds <= 4): reads V and K once across all
// seeds instead of 4x, caches seed_q and d_pooled in SMEM/regs, and reduces d_seed_q in SMEM.
__global__ __launch_bounds__(kPmaThreads, 4) void v71_pma4_bwd_h100_kernel(
    Pma4Config cfg,
    Pma4BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    __shared__ float s_probs[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_dscore[kPmaWarps][kMaxPmaSeq];
    __shared__ float s_q[kPmaWarps][64];
    __shared__ float s_dp[kPmaWarps][64];
    __shared__ float s_dq[kPmaWarps][kPmaWarps][64];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const Sz w_sz = static_cast<Sz>(cfg.heads * 64);
    const Sz h_off = static_cast<Sz>(h * 64);
    const Sz kv_b = static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w_sz + h_off;
    const float scale = 0.125F;

    if (warp < cfg.seeds) {
        const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
        const Sz dp_off =
            (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(warp)) * w_sz +
            h_off;
        s_q[warp][lane] = v.seed_q[q_off + static_cast<Sz>(lane)];
        s_q[warp][lane + 32] = v.seed_q[q_off + static_cast<Sz>(lane + 32)];
        s_dp[warp][lane] = v.d_pooled[dp_off + static_cast<Sz>(lane)];
        s_dp[warp][lane + 32] = v.d_pooled[dp_off + static_cast<Sz>(lane + 32)];
    }
    __syncthreads();

    float dp0[kPmaWarps], dp1[kPmaWarps];
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        dp0[s] = (s < cfg.seeds) ? s_dp[s][lane] : 0.0F;
        dp1[s] = (s < cfg.seeds) ? s_dp[s][lane + 32] : 0.0F;
    }
    const Sz bh_base = (static_cast<Sz>(b) * static_cast<Sz>(cfg.heads) + static_cast<Sz>(h)) *
        static_cast<Sz>(cfg.seeds);
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz v_off = kv_b + static_cast<Sz>(t) * w_sz;
        const float v0 = v.v_proj[v_off + static_cast<Sz>(lane)];
        const float v1 = v.v_proj[v_off + static_cast<Sz>(lane + 32)];
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float dp_s = warp_sum_f32(fmaf(dp0[s], v0, dp1[s] * v1));
                if (lane == 0) {
                    const Sz p_idx = (bh_base + static_cast<Sz>(s)) * static_cast<Sz>(cfg.seq_len) +
                        static_cast<Sz>(t);
                    s_probs[s][t] = v.attn_probs[p_idx];
                    s_dscore[s][t] = dp_s;
                }
            }
        }
    }
    __syncthreads();

    if (warp < cfg.seeds) {
        float dot_p = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            dot_p = fmaf(s_probs[warp][t], s_dscore[warp][t], dot_p);
        }
        dot_p = warp_sum_f32(dot_p);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            s_dscore[warp][t] = s_probs[warp][t] * (s_dscore[warp][t] - dot_p) * scale;
        }
    }
    __syncthreads();

    float q0[kPmaWarps], q1[kPmaWarps];
    float dq0[kPmaWarps]{}, dq1[kPmaWarps]{};
#pragma unroll
    for (int s = 0; s < kPmaWarps; ++s) {
        q0[s] = (s < cfg.seeds) ? s_q[s][lane] : 0.0F;
        q1[s] = (s < cfg.seeds) ? s_q[s][lane + 32] : 0.0F;
    }
    const bool want_dv = (v.d_v_proj != nullptr);
    const bool want_dk = (v.d_k_proj != nullptr);
    const bool want_dq = (v.d_seed_q != nullptr);
    for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
        const Sz kv_t = kv_b + static_cast<Sz>(t) * w_sz;
        float dv0 = 0.0F, dv1 = 0.0F, dk0 = 0.0F, dk1 = 0.0F;
        const float k0 = want_dq ? v.k_proj[kv_t + static_cast<Sz>(lane)] : 0.0F;
        const float k1 = want_dq ? v.k_proj[kv_t + static_cast<Sz>(lane + 32)] : 0.0F;
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                const float p = s_probs[s][t];
                const float ds = s_dscore[s][t];
                dv0 = fmaf(p, dp0[s], dv0);
                dv1 = fmaf(p, dp1[s], dv1);
                dk0 = fmaf(ds, q0[s], dk0);
                dk1 = fmaf(ds, q1[s], dk1);
                if (want_dq) {
                    dq0[s] = fmaf(ds, k0, dq0[s]);
                    dq1[s] = fmaf(ds, k1, dq1[s]);
                }
            }
        }
        if (want_dv) {
            v.d_v_proj[kv_t + static_cast<Sz>(lane)] = dv0;
            v.d_v_proj[kv_t + static_cast<Sz>(lane + 32)] = dv1;
        }
        if (want_dk) {
            v.d_k_proj[kv_t + static_cast<Sz>(lane)] = dk0;
            v.d_k_proj[kv_t + static_cast<Sz>(lane + 32)] = dk1;
        }
    }
    if (want_dq) {
#pragma unroll
        for (int s = 0; s < kPmaWarps; ++s) {
            if (s < cfg.seeds) {
                s_dq[warp][s][lane] = dq0[s];
                s_dq[warp][s][lane + 32] = dq1[s];
            }
        }
        __syncthreads();
        if (warp < cfg.seeds) {
            const Sz q_off = static_cast<Sz>(warp) * w_sz + h_off;
            const float sum0 = s_dq[0][warp][lane] + s_dq[1][warp][lane] + s_dq[2][warp][lane] +
                s_dq[3][warp][lane];
            const float sum1 = s_dq[0][warp][lane + 32] + s_dq[1][warp][lane + 32] +
                s_dq[2][warp][lane + 32] + s_dq[3][warp][lane + 32];
            atomic_add_nz(v.d_seed_q + q_off + static_cast<Sz>(lane), sum0);
            atomic_add_nz(v.d_seed_q + q_off + static_cast<Sz>(lane + 32), sum1);
        }
    }
}

}  // namespace

bool try_launch_v71_pma4_fwd_h100(
    const Pma4Config& cfg,
    const Pma4FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kPmaWarps || cfg.heads <= 0 || cfg.head_dim != kHd64 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.pooled_out == nullptr) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_fwd_h100_kernel<<<grid, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v71_pma4_bwd_h100(
    const Pma4Config& cfg,
    const Pma4BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kPmaWarps || cfg.heads <= 0 || cfg.head_dim != kHd64 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.attn_probs == nullptr ||
        v.d_pooled == nullptr) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_bwd_h100_kernel<<<grid, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v71::kernels
