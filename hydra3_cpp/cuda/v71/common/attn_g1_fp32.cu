#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps = kAttnThreads / 32;
constexpr int kMaxSeqLen = 64;
constexpr int kFastBwdMaxSeq = 48;
constexpr int kMaxHeadDim = 64;

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 1);
    return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 1));
    return val;
}

__device__ __forceinline__ float sigmoid_f32(float z) {
    return 1.0F / (1.0F + expf(-z));
}

__host__ __device__ __forceinline__ int bwd_p_stride(int seq_len) {
    return ((seq_len & 1) == 0) ? (seq_len + 1) : (seq_len + 2);
}

__global__ __launch_bounds__(
    kAttnThreads,
    2
) void v71_attn_g1_fwd_fp32_kernel(AttnG1Config cfg, AttnG1FwdViews v, float scale) {
    extern __shared__ float smem[];
    __shared__ float s_sc[kAttnWarps][kMaxSeqLen];
    __shared__ float s_health[kAttnWarps][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / cfg.heads;
    const int h = bh - b * cfg.heads;

    const int seq_len = cfg.seq_len;
    const int head_dim = cfg.head_dim;
    const int width = cfg.heads * head_dim;
    const int head_off = h * head_dim;
    const int td = seq_len * head_dim;

    float* s_k = smem;
    float* s_v = smem + td;

    const std::size_t width_sz = static_cast<std::size_t>(width);
    const std::size_t qgkv_stride_sz = static_cast<std::size_t>(4 * width);
    const std::size_t head_off_sz = static_cast<std::size_t>(head_off);
    const std::size_t bt_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len);

    for (int idx = tid; idx < td; idx += kAttnThreads) {
        const int t = idx / head_dim;
        const int d = idx - t * head_dim;
        const std::size_t row = bt_base + static_cast<std::size_t>(t);
        const std::size_t col_off = head_off_sz + static_cast<std::size_t>(d);
        s_k[idx] = v.k_norm[row * width_sz + col_off];
        s_v[idx] = v.qgkv[row * qgkv_stride_sz + static_cast<std::size_t>(3 * width) + col_off];
    }
    __syncthreads();

    const int d0 = lane;
    const int d1 = lane + 32;
    const bool valid0 = (d0 < head_dim);
    const bool valid1 = (d1 < head_dim);
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);

    float h_sum = 0.0F;
    float h_sum2 = 0.0F;
    float h_lo = 0.0F;
    float h_hi = 0.0F;

    for (int i = warp; i < seq_len; i += kAttnWarps) {
        const std::size_t row = bt_base + static_cast<std::size_t>(i);
        const std::size_t out_base = row * width_sz + head_off_sz;
        const std::size_t g_base = row * qgkv_stride_sz + width_sz + head_off_sz;

        const float q0 = valid0 ? v.q_norm[out_base + static_cast<std::size_t>(d0)] : 0.0F;
        const float q1 = valid1 ? v.q_norm[out_base + static_cast<std::size_t>(d1)] : 0.0F;

        // Pass 1: 4-way unrolled QK^T dot products.
        int j = 0;
        for (; j + 3 < seq_len; j += 4) {
            const int jb0 = j * head_dim;
            const int jb1 = jb0 + head_dim;
            const int jb2 = jb1 + head_dim;
            const int jb3 = jb2 + head_dim;
            const float p0 =
                fmaf(q0, valid0 ? s_k[jb0 + d0] : 0.0F, q1 * (valid1 ? s_k[jb0 + d1] : 0.0F));
            const float p1 =
                fmaf(q0, valid0 ? s_k[jb1 + d0] : 0.0F, q1 * (valid1 ? s_k[jb1 + d1] : 0.0F));
            const float p2 =
                fmaf(q0, valid0 ? s_k[jb2 + d0] : 0.0F, q1 * (valid1 ? s_k[jb2 + d1] : 0.0F));
            const float p3 =
                fmaf(q0, valid0 ? s_k[jb3 + d0] : 0.0F, q1 * (valid1 ? s_k[jb3 + d1] : 0.0F));
            const float sc0 = warp_sum_f32(p0) * scale;
            const float sc1 = warp_sum_f32(p1) * scale;
            const float sc2 = warp_sum_f32(p2) * scale;
            const float sc3 = warp_sum_f32(p3) * scale;
            if (lane == 0) {
                s_sc[warp][j + 0] = sc0;
                s_sc[warp][j + 1] = sc1;
                s_sc[warp][j + 2] = sc2;
                s_sc[warp][j + 3] = sc3;
            }
        }
        for (; j < seq_len; ++j) {
            const int jb = j * head_dim;
            const float sc =
                warp_sum_f32(
                    fmaf(q0, valid0 ? s_k[jb + d0] : 0.0F, q1 * (valid1 ? s_k[jb + d1] : 0.0F))
                ) *
                scale;
            if (lane == 0) {
                s_sc[warp][j] = sc;
            }
        }
        __syncwarp();

        // Pass 2: 32-lane parallel exact FP32 softmax (only 2 expf calls per row!).
        const float x0 = (lane < seq_len) ? s_sc[warp][lane] : -INFINITY;
        const float x1 = (lane + 32 < seq_len) ? s_sc[warp][lane + 32] : -INFINITY;
        const float m_i = warp_max_f32(fmaxf(x0, x1));
        const float e0 = (lane < seq_len) ? expf(x0 - m_i) : 0.0F;
        const float e1 = (lane + 32 < seq_len) ? expf(x1 - m_i) : 0.0F;
        const float l_i = warp_sum_f32(e0 + e1);
        const float inv_l = 1.0F / l_i;
        __syncwarp();
        if (lane < seq_len) {
            s_sc[warp][lane] = e0 * inv_l;
        }
        if (lane + 32 < seq_len) {
            s_sc[warp][lane + 32] = e1 * inv_l;
        }
        __syncwarp();

        if (lane == 0 && v.lse_out != nullptr) {
            v.lse_out
                [static_cast<std::size_t>(bh) * static_cast<std::size_t>(seq_len) +
                 static_cast<std::size_t>(i)] = m_i + logf(l_i);
        }

        // Pass 3: pure FMA weighted sum P @ V (zero expf, zero shuffles).
        float acc0 = 0.0F;
        float acc1 = 0.0F;
#pragma unroll 4
        for (int k = 0; k < seq_len; ++k) {
            const float p = s_sc[warp][k];
            const int kb = k * head_dim;
            if (valid0) {
                acc0 = fmaf(p, s_v[kb + d0], acc0);
            }
            if (valid1) {
                acc1 = fmaf(p, s_v[kb + d1], acc1);
            }
        }
        __syncwarp();

        if (valid0) {
            if (v.attn_raw_out != nullptr) {
                v.attn_raw_out[out_base + static_cast<std::size_t>(d0)] = acc0;
            }
            const float gate0 = sigmoid_f32(v.qgkv[g_base + static_cast<std::size_t>(d0)]);
            v.out_gated[out_base + static_cast<std::size_t>(d0)] = acc0 * gate0;
            if (do_health) {
                h_sum += gate0;
                h_sum2 = fmaf(gate0, gate0, h_sum2);
                h_lo += (gate0 < 0.05F) ? 1.0F : 0.0F;
                h_hi += (gate0 > 0.95F) ? 1.0F : 0.0F;
            }
        }
        if (valid1) {
            if (v.attn_raw_out != nullptr) {
                v.attn_raw_out[out_base + static_cast<std::size_t>(d1)] = acc1;
            }
            const float gate1 = sigmoid_f32(v.qgkv[g_base + static_cast<std::size_t>(d1)]);
            v.out_gated[out_base + static_cast<std::size_t>(d1)] = acc1 * gate1;
            if (do_health) {
                h_sum += gate1;
                h_sum2 = fmaf(gate1, gate1, h_sum2);
                h_lo += (gate1 < 0.05F) ? 1.0F : 0.0F;
                h_hi += (gate1 > 0.95F) ? 1.0F : 0.0F;
            }
        }
    }

    if (do_health) {
        h_sum = warp_sum_f32(h_sum);
        h_sum2 = warp_sum_f32(h_sum2);
        h_lo = warp_sum_f32(h_lo);
        h_hi = warp_sum_f32(h_hi);
        if (lane == 0) {
            s_health[warp][0] = h_sum;
            s_health[warp][1] = h_sum2;
            s_health[warp][2] = h_lo;
            s_health[warp][3] = h_hi;
        }
        __syncthreads();
        if (tid < 4) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                total += s_health[w][tid];
            }
            if (total != 0.0F) {
                atomicAdd(v.g1_head_stats + h * 4 + tid, total);
            }
        }
    }
}

__global__ __launch_bounds__(
    kAttnThreads,
    2
) void v71_attn_g1_bwd_fp32_kernel(AttnG1Config cfg, AttnG1BwdViews v, float scale) {
    extern __shared__ float smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / cfg.heads;
    const int h = bh - b * cfg.heads;

    const int seq_len = cfg.seq_len;
    const int head_dim = cfg.head_dim;
    const int width = cfg.heads * head_dim;
    const int head_off = h * head_dim;
    const int td = seq_len * head_dim;
    const bool use_cache = (seq_len <= kFastBwdMaxSeq);
    const int ps = bwd_p_stride(seq_len);

    float* s_a = smem;
    float* s_b = smem + td;
    float* s_p = use_cache ? (smem + 2 * td) : nullptr;
    float* s_ds = use_cache ? (s_p + seq_len * ps) : nullptr;
    float* s_lse = use_cache ? (s_ds + seq_len * ps) : (smem + 2 * td);
    float* s_d = use_cache ? nullptr : (s_lse + seq_len);

    const std::size_t width_sz = static_cast<std::size_t>(width);
    const std::size_t qgkv_stride_sz = static_cast<std::size_t>(4 * width);
    const std::size_t head_off_sz = static_cast<std::size_t>(head_off);
    const std::size_t bt_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len);
    const std::size_t lse_base = static_cast<std::size_t>(bh) * static_cast<std::size_t>(seq_len);

    if (tid < seq_len) {
        s_lse[tid] = v.lse[lse_base + static_cast<std::size_t>(tid)];
    }
    for (int idx = tid; idx < td; idx += kAttnThreads) {
        const int t = idx / head_dim;
        const int d = idx - t * head_dim;
        const std::size_t row = bt_base + static_cast<std::size_t>(t);
        const std::size_t col_off = head_off_sz + static_cast<std::size_t>(d);
        s_a[idx] = v.k_norm[row * width_sz + col_off];
        s_b[idx] = v.qgkv[row * qgkv_stride_sz + static_cast<std::size_t>(3 * width) + col_off];
    }
    __syncthreads();

    const int d0 = lane;
    const int d1 = lane + 32;
    const bool valid0 = (d0 < head_dim);
    const bool valid1 = (d1 < head_dim);

    // Phase 1: compute dG, D_i, cached (P, dS) [for seq_len <= 48], and dQ = dS @ K.
    for (int i = warp; i < seq_len; i += kAttnWarps) {
        const std::size_t row = bt_base + static_cast<std::size_t>(i);
        const std::size_t norm_base = row * width_sz + head_off_sz;
        const std::size_t g_base = row * qgkv_stride_sz + width_sz + head_off_sz;

        const float q0 = valid0 ? v.q_norm[norm_base + static_cast<std::size_t>(d0)] : 0.0F;
        const float q1 = valid1 ? v.q_norm[norm_base + static_cast<std::size_t>(d1)] : 0.0F;
        float dr0 = 0.0F;
        float dr1 = 0.0F;
        float raw0 = 0.0F;
        float raw1 = 0.0F;
        if (valid0) {
            const float dout0 = v.dout_gated[norm_base + static_cast<std::size_t>(d0)];
            raw0 = v.attn_raw[norm_base + static_cast<std::size_t>(d0)];
            const float gate0 = sigmoid_f32(v.qgkv[g_base + static_cast<std::size_t>(d0)]);
            dr0 = dout0 * gate0;
            if (v.dqgkv != nullptr) {
                v.dqgkv[g_base + static_cast<std::size_t>(d0)] =
                    dout0 * raw0 * gate0 * (1.0F - gate0);
            }
        }
        if (valid1) {
            const float dout1 = v.dout_gated[norm_base + static_cast<std::size_t>(d1)];
            raw1 = v.attn_raw[norm_base + static_cast<std::size_t>(d1)];
            const float gate1 = sigmoid_f32(v.qgkv[g_base + static_cast<std::size_t>(d1)]);
            dr1 = dout1 * gate1;
            if (v.dqgkv != nullptr) {
                v.dqgkv[g_base + static_cast<std::size_t>(d1)] =
                    dout1 * raw1 * gate1 * (1.0F - gate1);
            }
        }

        const float d_i = warp_sum_f32(fmaf(dr0, raw0, dr1 * raw1));
        const float lse_i = s_lse[i];
        float dq0 = 0.0F;
        float dq1 = 0.0F;

        if (use_cache) {
            const int prow = i * ps;
            for (int j = 0; j < seq_len; ++j) {
                const int jb = j * head_dim;
                const float k0 = valid0 ? s_a[jb + d0] : 0.0F;
                const float k1 = valid1 ? s_a[jb + d1] : 0.0F;
                const float v0 = valid0 ? s_b[jb + d0] : 0.0F;
                const float v1 = valid1 ? s_b[jb + d1] : 0.0F;
                const float sc = warp_sum_f32(fmaf(q0, k0, q1 * k1)) * scale;
                const float dp = warp_sum_f32(fmaf(dr0, v0, dr1 * v1));
                if (lane == 0) {
                    s_p[prow + j] = sc;
                    s_ds[prow + j] = dp;
                }
            }
            __syncwarp();
            if (lane < seq_len) {
                const int idx0 = prow + lane;
                const float p0 = expf(s_p[idx0] - lse_i);
                s_p[idx0] = p0;
                s_ds[idx0] = p0 * (s_ds[idx0] - d_i) * scale;
            }
            if (lane + 32 < seq_len) {
                const int idx1 = prow + lane + 32;
                const float p1 = expf(s_p[idx1] - lse_i);
                s_p[idx1] = p1;
                s_ds[idx1] = p1 * (s_ds[idx1] - d_i) * scale;
            }
            __syncwarp();
#pragma unroll 4
            for (int j = 0; j < seq_len; ++j) {
                const float ds = s_ds[prow + j];
                const int jb = j * head_dim;
                if (valid0) {
                    dq0 = fmaf(ds, s_a[jb + d0], dq0);
                }
                if (valid1) {
                    dq1 = fmaf(ds, s_a[jb + d1], dq1);
                }
            }
        } else {
            if (lane == 0) {
                s_d[i] = d_i;
            }
            for (int j = 0; j < seq_len; ++j) {
                const int jb = j * head_dim;
                const float k0 = valid0 ? s_a[jb + d0] : 0.0F;
                const float k1 = valid1 ? s_a[jb + d1] : 0.0F;
                const float v0 = valid0 ? s_b[jb + d0] : 0.0F;
                const float v1 = valid1 ? s_b[jb + d1] : 0.0F;
                const float score = warp_sum_f32(fmaf(q0, k0, q1 * k1)) * scale;
                const float p = expf(score - lse_i);
                const float dp = warp_sum_f32(fmaf(dr0, v0, dr1 * v1));
                const float ds = p * (dp - d_i) * scale;
                dq0 = fmaf(ds, k0, dq0);
                dq1 = fmaf(ds, k1, dq1);
            }
        }

        if (v.dq_norm != nullptr) {
            if (valid0) {
                v.dq_norm[norm_base + static_cast<std::size_t>(d0)] = dq0;
            }
            if (valid1) {
                v.dq_norm[norm_base + static_cast<std::size_t>(d1)] = dq1;
            }
        }
    }
    __syncthreads();

    // Phase 2: cache Q in s_a and d_attn_raw in s_b; compute dK and dV.
    for (int idx = tid; idx < td; idx += kAttnThreads) {
        const int t = idx / head_dim;
        const int d = idx - t * head_dim;
        const std::size_t row = bt_base + static_cast<std::size_t>(t);
        const std::size_t col_off = head_off_sz + static_cast<std::size_t>(d);
        s_a[idx] = v.q_norm[row * width_sz + col_off];
        const float gate = sigmoid_f32(v.qgkv[row * qgkv_stride_sz + width_sz + col_off]);
        s_b[idx] = v.dout_gated[row * width_sz + col_off] * gate;
    }
    __syncthreads();

    for (int j = warp; j < seq_len; j += kAttnWarps) {
        const std::size_t row = bt_base + static_cast<std::size_t>(j);
        const std::size_t norm_base = row * width_sz + head_off_sz;
        const std::size_t v_base =
            row * qgkv_stride_sz + static_cast<std::size_t>(3 * width) + head_off_sz;

        float dk0 = 0.0F;
        float dk1 = 0.0F;
        float dv0 = 0.0F;
        float dv1 = 0.0F;

        if (use_cache) {
            // Pure FMA loop reusing exact cached P and dS (zero expf, zero shuffles!).
#pragma unroll 4
            for (int i = 0; i < seq_len; ++i) {
                const float p = s_p[i * ps + j];
                const float ds = s_ds[i * ps + j];
                const int ib = i * head_dim;
                if (valid0) {
                    dk0 = fmaf(ds, s_a[ib + d0], dk0);
                    dv0 = fmaf(p, s_b[ib + d0], dv0);
                }
                if (valid1) {
                    dk1 = fmaf(ds, s_a[ib + d1], dk1);
                    dv1 = fmaf(p, s_b[ib + d1], dv1);
                }
            }
        } else {
            const float k0 = valid0 ? v.k_norm[norm_base + static_cast<std::size_t>(d0)] : 0.0F;
            const float k1 = valid1 ? v.k_norm[norm_base + static_cast<std::size_t>(d1)] : 0.0F;
            const float v0 = valid0 ? v.qgkv[v_base + static_cast<std::size_t>(d0)] : 0.0F;
            const float v1 = valid1 ? v.qgkv[v_base + static_cast<std::size_t>(d1)] : 0.0F;
            for (int i = 0; i < seq_len; ++i) {
                const int ib = i * head_dim;
                const float q0 = valid0 ? s_a[ib + d0] : 0.0F;
                const float q1 = valid1 ? s_a[ib + d1] : 0.0F;
                const float dr0 = valid0 ? s_b[ib + d0] : 0.0F;
                const float dr1 = valid1 ? s_b[ib + d1] : 0.0F;
                const float score = warp_sum_f32(fmaf(q0, k0, q1 * k1)) * scale;
                const float p = expf(score - s_lse[i]);
                const float dp = warp_sum_f32(fmaf(dr0, v0, dr1 * v1));
                const float ds = p * (dp - s_d[i]) * scale;
                dk0 = fmaf(ds, q0, dk0);
                dk1 = fmaf(ds, q1, dk1);
                dv0 = fmaf(p, dr0, dv0);
                dv1 = fmaf(p, dr1, dv1);
            }
        }

        if (v.dk_norm != nullptr) {
            if (valid0) {
                v.dk_norm[norm_base + static_cast<std::size_t>(d0)] = dk0;
            }
            if (valid1) {
                v.dk_norm[norm_base + static_cast<std::size_t>(d1)] = dk1;
            }
        }
        if (v.dqgkv != nullptr) {
            if (valid0) {
                v.dqgkv[v_base + static_cast<std::size_t>(d0)] = dv0;
            }
            if (valid1) {
                v.dqgkv[v_base + static_cast<std::size_t>(d1)] = dv1;
            }
        }
    }
}

void validate_attn_g1_config(const AttnG1Config& cfg) {
    if (cfg.seq_len <= 0 || cfg.seq_len > kMaxSeqLen) {
        throw std::invalid_argument("v71_attn_g1 requires 1 <= seq_len <= 64");
    }
    if (cfg.heads <= 0) {
        throw std::invalid_argument("v71_attn_g1 requires heads > 0");
    }
    if (cfg.head_dim <= 0 || cfg.head_dim > kMaxHeadDim) {
        throw std::invalid_argument("v71_attn_g1 requires 1 <= head_dim <= 64");
    }
}

}  // namespace

void launch_v71_attn_g1_fwd(const AttnG1Config& cfg, const AttnG1FwdViews& v, cudaStream_t s) {
    if (cfg.batch <= 0) {
        return;
    }
    validate_attn_g1_config(cfg);
    if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr || v.out_gated == nullptr) {
        throw std::invalid_argument("v71_attn_g1_fwd requires non-null inputs and out_gated");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    const std::size_t smem_bytes = 2U * static_cast<std::size_t>(cfg.seq_len) *
        static_cast<std::size_t>(cfg.head_dim) * sizeof(float);
    const float scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
    v71_attn_g1_fwd_fp32_kernel<<<blocks, kAttnThreads, smem_bytes, s>>>(cfg, v, scale);
}

void launch_v71_attn_g1_bwd(const AttnG1Config& cfg, const AttnG1BwdViews& v, cudaStream_t s) {
    if (cfg.batch <= 0) {
        return;
    }
    validate_attn_g1_config(cfg);
    if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr || v.attn_raw == nullptr ||
        v.lse == nullptr || v.dout_gated == nullptr) {
        throw std::invalid_argument("v71_attn_g1_bwd requires non-null inputs, attn_raw, and lse");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    const std::size_t seq_u = static_cast<std::size_t>(cfg.seq_len);
    const std::size_t hd_u = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t smem_floats = (cfg.seq_len <= kFastBwdMaxSeq)
        ? (2U * seq_u * hd_u + 2U * seq_u * static_cast<std::size_t>(bwd_p_stride(cfg.seq_len)) +
           seq_u)
        : (2U * seq_u * hd_u + 2U * seq_u);
    const float scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
    v71_attn_g1_bwd_fp32_kernel<<<blocks, kAttnThreads, smem_floats * sizeof(float), s>>>(
        cfg,
        v,
        scale
    );
}

}  // namespace hydra3::v71::kernels
