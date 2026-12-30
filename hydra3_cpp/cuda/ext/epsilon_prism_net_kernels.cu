#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {
namespace {

// Constant FieldPack tables (exact match to Epsilon v760 InputSchema)
__device__ __constant__ int kEmbG[11] = {0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19};
__device__ __constant__ int kOffG[11] = {0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143};
__device__ __constant__ int kFlgG[10] = {7, 8, 9, 10, 11, 12, 13, 17, 18, 20};

__device__ __constant__ int kEmbP[15] = {0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20};
__device__ __constant__ int kOffP[15] =
    {0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223};
__device__ __constant__ int kFlgP[6] = {4, 5, 6, 12, 13, 15};

__device__ __constant__ int kEmbT[12] = {0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15};
__device__ __constant__ int kOffT[12] = {0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84};
__device__ __constant__ int kFlgT[6] = {2, 3, 7, 8, 16, 17};

__device__ __constant__ int kEmbE[8] = {0, 1, 2, 6, 7, 8, 9, 10};
__device__ __constant__ int kOffE[8] = {0, 8, 13, 54, 59, 94, 99, 104};
__device__ __constant__ int kFlgE[4] = {3, 4, 5, 11};

__device__ __constant__ int kEmbC[16] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
__device__ __constant__ int kOffC[16] =
    {0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249};
__device__ __constant__ int kFlgC[2] = {4, 5};

__device__ __forceinline__ float silu_f32(float x) noexcept {
    return x / (1.0F + __expf(-x));
}

// Device Kernels (all <= 10 params via structs, STACK: 0)
__global__ void __launch_bounds__(256, 4) eps_pack_tokens_kernel(PackTokArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const bool bf16 = (a.out_bf16 != nullptr);

    auto write_val = [&](Sz dst_i, float v) {
        if (bf16) {
            a.out_bf16[dst_i] = __float2bfloat16(v);
        } else {
            a.out_f32[dst_i] = v;
        }
    };

    if (a.kind == 0) {
        if (tid >= kProjInG)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kRoundCatW;
        float v = 0.0F;
        if (tid < 11 * 16) {
            const int k = tid >> 4;
            const int d = tid & 15;
            const int id = c[kEmbG[k]] + kOffG[k];
            v = a.table[static_cast<Sz>(id) * 16U + static_cast<Sz>(d)];
        } else if (tid < 11 * 16 + 10) {
            v = static_cast<float>(c[kFlgG[tid - 11 * 16]]);
        } else {
            v = a.scl0[row];
        }
        write_val(static_cast<Sz>(row) * kProjInG + static_cast<Sz>(tid), v);
    } else if (a.kind == 1) {
        if (tid >= kProjInP)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kSeatCatW;
        float v = 0.0F;
        if (tid < 15 * 16) {
            const int k = tid >> 4;
            const int d = tid & 15;
            const int id = c[kEmbP[k]] + kOffP[k];
            v = a.table[static_cast<Sz>(id) * 16U + static_cast<Sz>(d)];
        } else if (tid < 15 * 16 + 6) {
            v = static_cast<float>(c[kFlgP[tid - 15 * 16]]);
        } else {
            v = a.scl0[static_cast<Sz>(row) * 2U + static_cast<Sz>(tid - 246)];
        }
        write_val(static_cast<Sz>(row) * kProjInP + static_cast<Sz>(tid), v);
    } else if (a.kind == 2) {
        if (tid >= kProjInT)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kTileCatW;
        float v = 0.0F;
        if (tid < 12 * 8) {
            const int k = tid >> 3;
            const int d = tid & 7;
            const int id = c[kEmbT[k]] + kOffT[k];
            v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
        } else {
            v = static_cast<float>(c[kFlgT[tid - 12 * 8]]);
        }
        write_val(static_cast<Sz>(row) * kProjInT + static_cast<Sz>(tid), v);
    } else if (a.kind == 3) {
        if (tid >= kProjInE)
            return;
        const int b = row / a.max_ev;
        const int ev = row - b * a.max_ev;
        float v = 0.0F;
        if (ev < a.ev_cnt[b]) {
            const Sz src_row = static_cast<Sz>(b) * kMaxEv + static_cast<Sz>(ev);
            const i32* c = a.cat + src_row * kEventCatW;
            if (tid < 8 * 8) {
                const int k = tid >> 3;
                const int d = tid & 7;
                const int id = c[kEmbE[k]] + kOffE[k];
                v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
            } else if (tid < 8 * 8 + 4) {
                v = static_cast<float>(c[kFlgE[tid - 64]]);
            } else {
                v = a.scl0[src_row];
            }
        }
        write_val(static_cast<Sz>(row) * kProjInE + static_cast<Sz>(tid), v);
    } else {
        if (tid >= kProjInC)
            return;
        const i32* c = a.cat + static_cast<Sz>(row) * kTransCatW;
        float v = 0.0F;
        if (tid < 16 * 8) {
            const int k = tid >> 3;
            const int d = tid & 7;
            const int id = c[kEmbC[k]] + kOffC[k];
            v = a.table[static_cast<Sz>(id) * 8U + static_cast<Sz>(d)];
        } else if (tid < 16 * 8 + 2) {
            v = static_cast<float>(c[kFlgC[tid - 128]]);
        } else if (tid < 16 * 8 + 8) {
            v = a.scl0[static_cast<Sz>(row) * 6U + static_cast<Sz>(tid - 130)];
        } else {
            v = a.scl1[static_cast<Sz>(row) * 8U + static_cast<Sz>(tid - 136)];
        }
        write_val(static_cast<Sz>(row) * kProjInC + static_cast<Sz>(tid), v);
    }
}

__global__ void __launch_bounds__(256, 4) eps_scatter_h0_kernel(ScatterInitH0Args a) {
    const int S = kFixed + a.max_ev;
    const int bs = static_cast<int>(blockIdx.x);
    if (bs >= a.B * S)
        return;
    const int b = bs / S;
    const int s = bs - b * S;
    const int c = static_cast<int>(threadIdx.x);
    float v = 0.0F;
    if (s == 0) {
        v = a.g_out[static_cast<Sz>(b) * kHidden + static_cast<Sz>(c)] + a.bg[c];
    } else if (s < 5) {
        v = a.p_out
                [(static_cast<Sz>(b) * 4U + static_cast<Sz>(s - 1)) * kHidden +
                 static_cast<Sz>(c)] +
            a.bp[c];
    } else if (s < kFixed) {
        v = a.t_out
                [(static_cast<Sz>(b) * 34U + static_cast<Sz>(s - 5)) * kHidden +
                 static_cast<Sz>(c)] +
            a.bt[c];
    } else {
        const int ev = s - kFixed;
        if (ev < a.ev_cnt[b]) {
            v = a.e_out
                    [(static_cast<Sz>(b) * static_cast<Sz>(a.max_ev) + static_cast<Sz>(ev)) *
                         kHidden +
                     static_cast<Sz>(c)] +
                a.be[c];
        }
    }
    a.h0_out[static_cast<Sz>(bs) * kHidden + static_cast<Sz>(c)] = v;
}

__global__ void __launch_bounds__(256, 4) eps_rmsnorm_256_kernel(RmsNormArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const float v = a.x[static_cast<Sz>(row) * kHidden + static_cast<Sz>(c)];
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0) {
        s_w[c >> 5] = sq;
    }
    __syncthreads();
    float tot = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
    const float y = v * inv * a.gain[c];
    const Sz idx = static_cast<Sz>(row) * kHidden + static_cast<Sz>(c);
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = y;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(y);
}

// Fused (y + bias + res -> res) + optional fixed-39 extract + RMSNorm -> (out_f32, out_bf16)!
__global__ void __launch_bounds__(256, 4) eps_bias_res_rmsnorm_256_kernel(BiasResRmsNormArgs a) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= a.rows)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const Sz idx = static_cast<Sz>(row) * kHidden + static_cast<Sz>(c);
    float v = a.y[idx] + a.res[idx];
    if (a.bias != nullptr)
        v += a.bias[c];
    if (a.write_res)
        a.res[idx] = v;
    if (a.copy_fixed_opt != nullptr && a.s_stride > 0) {
        const int b = row / a.s_stride;
        const int s = row - b * a.s_stride;
        if (s < kFixed) {
            a.copy_fixed_opt
                [(static_cast<Sz>(b) * kFixed + static_cast<Sz>(s)) * kHidden +
                 static_cast<Sz>(c)] = v;
        }
    }
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0) {
        s_w[c >> 5] = sq;
    }
    __syncthreads();
    float tot = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        tot += s_w[w];
    const float inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
    const float ny = v * inv * a.gain[c];
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = ny;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(ny);
}

__global__ void __launch_bounds__(256, 4) eps_bias_act_res_kernel(AddBiasArgs a) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz tot = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    if (idx >= tot)
        return;
    const int col = static_cast<int>(idx % static_cast<Sz>(a.cols));
    float v = a.y[idx] + ((a.bias != nullptr) ? a.bias[col] : 0.0F);
    if (a.apply_silu)
        v = silu_f32(v);
    if (a.res_opt != nullptr)
        v += a.res_opt[idx];
    if (a.write_to_res && a.res_opt != nullptr) {
        a.res_opt[idx] = v;
    } else {
        a.y[idx] = v;
    }
    if (a.out_bf16_opt != nullptr) {
        a.out_bf16_opt[idx] = __float2bfloat16(v);
    }
}

// Flash-style 8xQ-tiled SMEM K/V + lane-0 rel_bias broadcast 7-nibble relational self-attention!
// Grid: B * ceil(Q_len / 8), Block: (128, 2) = 256 threads (2 groups x 4 queries share 8-row K/V!).
// Shared memory: 11.5 KB -> 6 blocks/SM, STACK: 0, exact FP32 accumulation.
__global__ void __launch_bounds__(256, 4) eps_rel_attn_kernel(RelAttnArgs a) {
    constexpr int kTileK = 8;
    const int q_tiles = (a.Q_len + 7) >> 3;
    const int bqt = static_cast<int>(blockIdx.x);
    if (bqt >= a.B * q_tiles)
        return;
    const int b = bqt / q_tiles;
    const int qt = bqt - b * q_tiles;
    const int tid = static_cast<int>(threadIdx.x);  // 0..127 (8 heads x 16 dim)
    const int gy = static_cast<int>(threadIdx.y);  // 0..1
    const int lin_tid = (gy << 7) | tid;  // 0..255
    const int h = tid >> 4;  // 0..7
    const int head_lane = tid & 15;
    const int warp_head_root = tid & 16;

    const int q0 = qt * 8 + gy * 4;
    const int q1 = q0 + 1;
    const int q2 = q0 + 2;
    const int q3 = q0 + 3;
    const bool has_q0 = (q0 < a.Q_len);
    const bool has_q1 = (q1 < a.Q_len);
    const bool has_q2 = (q2 < a.Q_len);
    const bool has_q3 = (q3 < a.Q_len);

    __shared__ float s_rel[112 * 8];
    __shared__ float s_k[kTileK][kAttnDim];
    __shared__ float s_v[kTileK][kAttnDim];
    for (int i = lin_tid; i < 112 * 8; i += 256) {
        s_rel[i] = a.rel_table[i];
    }
    __syncthreads();

    const int valid_len = kFixed + a.ev_cnt[b];
    const int k_lim = (valid_len < a.S) ? valid_len : a.S;
    const Sz b_seq_base = static_cast<Sz>(b) * static_cast<Sz>(a.S);
    const float q_bias = a.qkv_bias[tid];
    const float k_bias = a.qkv_bias[128 + tid];
    const float v_bias = a.qkv_bias[256 + tid];

    const float qv0 = has_q0
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q0)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv1 = has_q1
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q1)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv2 = has_q2
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q2)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;
    const float qv3 = has_q3
        ? (a.qkv[(b_seq_base + static_cast<Sz>(q3)) * 384U + static_cast<Sz>(tid)] + q_bias)
        : 0.0F;

    // Only lanes 0..3 of each 16-thread head hold their assigned query's rel_codes row pointer!
    // Cuts 64-bit pointer register pressure by 4x AND parallelizes the 4x 7-nibble rel_bias lookups!
    const int my_q = (head_lane == 0)
        ? q0
        : ((head_lane == 1) ? q1 : ((head_lane == 2) ? q2 : ((head_lane == 3) ? q3 : -1)));
    const bool my_q_valid = (my_q >= 0 && my_q < a.Q_len);
    const u32* my_r_row = my_q_valid
        ? reinterpret_cast<const u32*>(
              a.rel_codes + ((static_cast<Sz>(b) * kMaxSeq + static_cast<Sz>(my_q)) * kMaxSeq) * 2U
          )
        : nullptr;

    float m0 = -1.0e30F, l0 = 0.0F, acc0 = 0.0F;
    float m1 = -1.0e30F, l1 = 0.0F, acc1 = 0.0F;
    float m2 = -1.0e30F, l2 = 0.0F, acc2 = 0.0F;
    float m3 = -1.0e30F, l3 = 0.0F, acc3 = 0.0F;

    auto rel_bias = [&](u32 pk) -> float {
        const int s0 = static_cast<int>(pk & 0xFU);
        const int s1 = static_cast<int>((pk >> 4U) & 0xFU);
        const int s2 = static_cast<int>((pk >> 8U) & 0xFU);
        const int s3 = static_cast<int>((pk >> 12U) & 0xFU);
        const int s4 = static_cast<int>((pk >> 16U) & 0xFU);
        const int s5 = static_cast<int>((pk >> 20U) & 0xFU);
        const int s6 = static_cast<int>((pk >> 24U) & 0xFU);
        return s_rel[(0 + s0) * 8 + h] + s_rel[(16 + s1) * 8 + h] + s_rel[(32 + s2) * 8 + h] +
            s_rel[(48 + s3) * 8 + h] + s_rel[(64 + s4) * 8 + h] + s_rel[(80 + s5) * 8 + h] +
            s_rel[(96 + s6) * 8 + h];
    };

    for (int k0 = 0; k0 < k_lim; k0 += kTileK) {
        const int lim_t = ((k_lim - k0) < kTileK) ? (k_lim - k0) : kTileK;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int tk = (st << 1) | gy;
            if (tk < lim_t) {
                const Sz k_base = (b_seq_base + static_cast<Sz>(k0 + tk)) * 384U;
                s_k[tk][tid] = a.qkv[k_base + 128U + static_cast<Sz>(tid)] + k_bias;
                s_v[tk][tid] = a.qkv[k_base + 256U + static_cast<Sz>(tid)] + v_bias;
            }
        }
        __syncthreads();

        if (has_q0) {
            for (int tk = 0; tk < lim_t; ++tk) {
                const float kv = s_k[tk][tid];
                const float vv = s_v[tk][tid];
                float d0 = qv0 * kv;
                float d1 = qv1 * kv;
                float d2 = qv2 * kv;
                float d3 = qv3 * kv;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFU, d0, off);
                    d1 += __shfl_xor_sync(0xFFFFFFFFU, d1, off);
                    d2 += __shfl_xor_sync(0xFFFFFFFFU, d2, off);
                    d3 += __shfl_xor_sync(0xFFFFFFFFU, d3, off);
                }
                const float my_rb = my_q_valid ? rel_bias(my_r_row[k0 + tk]) : 0.0F;
                const float rb0 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 0);
                const float rb1 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 1);
                const float rb2 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 2);
                const float rb3 = __shfl_sync(0xFFFFFFFFU, my_rb, warp_head_root + 3);

                auto upd = [&](float d, float rb, float& m, float& l, float& acc) {
                    const float lg = fmaf(d, 0.25F, rb);
                    const float nm = fmaxf(m, lg);
                    const float al = __expf(m - nm);
                    const float p = __expf(lg - nm);
                    l = fmaf(l, al, p);
                    acc = fmaf(acc, al, p * vv);
                    m = nm;
                };
                upd(d0, rb0, m0, l0, acc0);
                if (has_q1)
                    upd(d1, rb1, m1, l1, acc1);
                if (has_q2)
                    upd(d2, rb2, m2, l2, acc2);
                if (has_q3)
                    upd(d3, rb3, m3, l3, acc3);
            }
        }
        __syncthreads();
    }

    auto emit = [&](int q, float acc, float l) {
        const float out = (l > 0.0F) ? (acc / l) : 0.0F;
        const Sz dst =
            (static_cast<Sz>(b) * static_cast<Sz>(a.Q_len) + static_cast<Sz>(q)) * kAttnDim +
            static_cast<Sz>(tid);
        if (a.out_f32 != nullptr)
            a.out_f32[dst] = out;
        if (a.out_bf16 != nullptr)
            a.out_bf16[dst] = __float2bfloat16(out);
    };
    if (has_q0)
        emit(q0, acc0, l0);
    if (has_q1)
        emit(q1, acc1, l1);
    if (has_q2)
        emit(q2, acc2, l2);
    if (has_q3)
        emit(q3, acc3, l3);
}

}  // namespace

void launch_eps_pack_tokens(const PackTokArgs& a, unsigned int threads, cudaStream_t stream) {
    if (a.rows <= 0) {
        return;
    }
    eps_pack_tokens_kernel<<<static_cast<unsigned int>(a.rows), threads, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps pack_tokens launch");
}

void launch_eps_scatter_h0(const ScatterInitH0Args& a, cudaStream_t stream) {
    const int S = kFixed + a.max_ev;
    if (a.B <= 0 || S <= 0) {
        return;
    }
    eps_scatter_h0_kernel<<<static_cast<unsigned int>(a.B * S), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps scatter_h0 launch");
}

void launch_eps_rmsnorm_256(const RmsNormArgs& a, cudaStream_t stream) {
    if (a.rows <= 0) {
        return;
    }
    eps_rmsnorm_256_kernel<<<static_cast<unsigned int>(a.rows), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps rmsnorm_256 launch");
}

void launch_eps_bias_res_rmsnorm_256(const BiasResRmsNormArgs& a, cudaStream_t stream) {
    if (a.rows <= 0) {
        return;
    }
    eps_bias_res_rmsnorm_256_kernel<<<static_cast<unsigned int>(a.rows), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps bias_res_rmsnorm_256 launch");
}

void launch_eps_bias_act_res(const AddBiasArgs& a, cudaStream_t stream) {
    const Sz tot = static_cast<Sz>(a.rows) * static_cast<Sz>(a.cols);
    const unsigned int blks = static_cast<unsigned int>((tot + 255U) / 256U);
    if (blks == 0U) {
        return;
    }
    eps_bias_act_res_kernel<<<blks, 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps bias_act_res launch");
}

void launch_eps_rel_attn(const RelAttnArgs& a, cudaStream_t stream) {
    if (a.B <= 0 || a.Q_len <= 0) {
        return;
    }
    const unsigned int q_blks = static_cast<unsigned int>(a.B * ((a.Q_len + 7) >> 3));
    eps_rel_attn_kernel<<<q_blks, dim3(128U, 2U, 1U), 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps rel_attn launch");
}

}  // namespace hydra3::ext::epsilon_detail
