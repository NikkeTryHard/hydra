// Clean-room 100% GPU CUDA Epsilon-Prism v760 (`epsilon-prism-v2`) neural device kernels.
// 7-nibble Flash-style Relational Self-Attention, Candidate Cross-Attention, and B/Delta Value
// Graph Head (zero stack spills, STACK: 0, all launchers checked via cudaGetLastError()).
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

__global__ void __launch_bounds__(256, 4) eps_gather_tile_state_kernel(GatherTileStateArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const i32* tc = a.trans_cat + static_cast<Sz>(t) * kTransCatW;
    const int tid = (tc[3] > 0) ? tc[3] : tc[1];  // CALL_DISCARD else MAIN_TILE (0..34)
    float v = 0.0F;
    if (tid > 0 && tid <= 34) {
        const int b = a.trans_batch[t];
        v = a.states
                [(static_cast<Sz>(b) * kFixed + static_cast<Sz>(4 + tid)) * kHidden +
                 static_cast<Sz>(c)];
    }
    const Sz idx = static_cast<Sz>(t) * kHidden + static_cast<Sz>(c);
    if (a.out_f32 != nullptr)
        a.out_f32[idx] = v;
    if (a.out_bf16 != nullptr)
        a.out_bf16[idx] = __float2bfloat16(v);
}

// 1 block (128 threads = 8 heads x 16 dim) per transition -> Flash cross-attention over 39 fixed!
__global__ void __launch_bounds__(128, 6) eps_cand_cross_attn_kernel(CandCrossAttnArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int b = a.trans_batch[t];

    const float qb = a.q_bias[tid];
    const float kb = a.kv_bias[tid];
    const float vb = a.kv_bias[128 + tid];
    const float qv = a.q_cand[static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid)] + qb;

    const i32* tcodes = a.trans_code + static_cast<Sz>(t) * kFixed;
    float m_max = -1.0e30F;
    float l_sum = 0.0F;
    float acc_v = 0.0F;

    for (int k = 0; k < kFixed; ++k) {
        const Sz kv_base = (static_cast<Sz>(b) * kFixed + static_cast<Sz>(k)) * 256U;
        const int code = tcodes[k];
        const float kv = a.kv_fixed[kv_base + static_cast<Sz>(tid)] + kb +
            a.code_key[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        const float vv = a.kv_fixed[kv_base + 128U + static_cast<Sz>(tid)] + vb +
            a.code_val[static_cast<Sz>(code) * kAttnDim + static_cast<Sz>(tid)];
        float dot = qv * kv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
        }
        const float logit = dot * 0.25F;
        const float new_m = fmaxf(m_max, logit);
        const float alpha = __expf(m_max - new_m);
        const float p = __expf(logit - new_m);
        l_sum = fmaf(l_sum, alpha, p);
        acc_v = fmaf(acc_v, alpha, p * vv);
        m_max = new_m;
    }

    const float out = (l_sum > 0.0F) ? (acc_v / l_sum) : 0.0F;
    const Sz dst = static_cast<Sz>(t) * kAttnDim + static_cast<Sz>(tid);
    if (a.out_f32 != nullptr)
        a.out_f32[dst] = out;
    if (a.out_bf16 != nullptr)
        a.out_bf16[dst] = __float2bfloat16(out);
}

__global__ void __launch_bounds__(256, 4) eps_discard_value_kernel(DiscardValArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= a.T_tot)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const float u = a.u_hid[static_cast<Sz>(t) * kHidden + static_cast<Sz>(c)] + a.u_bias[c];
    float prod = silu_f32(u) * a.dv_out[c];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    }
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float val = 0.0F;
        for (int w = 0; w < 8; ++w)
            val += s_w[w];
        const float* ex = a.disc_exact + static_cast<Sz>(t) * 8U;
        for (int i = 0; i < 8; ++i)
            val += ex[i] * a.dv_exact[i];
        a.B_out[t] = val;
    }
}

// 1 block (256 threads) per active lane b -> builds [RMSNorm(chosen), RMSNorm(base), states[b,0]]!
__global__ void __launch_bounds__(256, 4) eps_prep_gates_kernel(PrepGatesArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.B)
        return;
    const int c = static_cast<int>(threadIdx.x);
    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    __shared__ float s_bar[kHidden];
    __shared__ float s_w[8];
    __shared__ float s_inv;

    // 1. Compute `bar`: softmax(B / 0.01) over unique representative DISCARD (role == 0) transitions!
    float bar_v = 0.0F;
    {
        float max_b = -1.0e30F;
        int n_disc = 0;
        for (int ai = 0; ai < acnt; ++ai) {
            const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
            if (col[3] == 0 && col[5] == ai) {
                const float bv = a.B_val[toff + col[1]];
                if (bv > max_b)
                    max_b = bv;
                ++n_disc;
            }
        }
        if (n_disc == 1) {
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    bar_v = a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                    break;
                }
            }
        } else if (n_disc > 1) {
            float sum_w = 0.0F;
            float num = 0.0F;
            for (int ai = 0; ai < acnt; ++ai) {
                const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
                if (col[3] == 0 && col[5] == ai) {
                    const float w = expf((a.B_val[toff + col[1]] - max_b) * 100.0F);
                    sum_w += w;
                    num +=
                        w * a.z_fp32[static_cast<Sz>(toff + col[1]) * kHidden + static_cast<Sz>(c)];
                }
            }
            bar_v = (sum_w > 0.0F) ? (num / sum_w) : 0.0F;
        }
    }
    s_bar[c] = bar_v;
    __syncthreads();

    auto rms_norm_val = [&](float v) -> float {
        float sq = v * v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
        if ((c & 31) == 0)
            s_w[c >> 5] = sq;
        __syncthreads();
        if (c == 0) {
            float tot = 0.0F;
            for (int w = 0; w < 8; ++w)
                tot += s_w[w];
            s_inv = rsqrtf(tot * (1.0F / 256.0F) + 1.0e-5F);
        }
        __syncthreads();
        const float y = v * s_inv * a.gate_norm[c];
        return y;
    };

    const float bar_norm = rms_norm_val(s_bar[c]);
    const float st0 = a.states[(static_cast<Sz>(b) * kFixed) * kHidden + static_cast<Sz>(c)];

    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        if (role < 1 || role > 6) {
            // Zero skipped rows so downstream GEMM over all A_tot rows never reads stale/uninit
            // VRAM (initcheck clean).
            const Sz row = static_cast<Sz>(aoff + ai) * 768U;
            if (a.g_in_bf16 != nullptr) {
                const Bf16 z = __float2bfloat16(0.0F);
                a.g_in_bf16[row + static_cast<Sz>(c)] = z;
                a.g_in_bf16[row + 256U + static_cast<Sz>(c)] = z;
                a.g_in_bf16[row + 512U + static_cast<Sz>(c)] = z;
            } else {
                a.g_in_f32[row + static_cast<Sz>(c)] = 0.0F;
                a.g_in_f32[row + 256U + static_cast<Sz>(c)] = 0.0F;
                a.g_in_f32[row + 512U + static_cast<Sz>(c)] = 0.0F;
            }
            continue;
        }
        const int rep = col[5];
        const i32* rcol = a.action_col + static_cast<Sz>(aoff + rep) * 6U;
        const int first_t = toff + rcol[1];
        const int cnt_t = rcol[2];

        // chosen[ai]: temperature-0.01 softmax pool over [first_t, first_t + cnt_t)
        float chosen_v = 0.0F;
        if (cnt_t == 1) {
            chosen_v = a.z_fp32[static_cast<Sz>(first_t) * kHidden + static_cast<Sz>(c)];
        } else if (cnt_t > 1) {
            float mb = -1.0e30F;
            for (int k = 0; k < cnt_t; ++k) {
                const float bv = a.B_val[first_t + k];
                if (bv > mb)
                    mb = bv;
            }
            float sw = 0.0F, num = 0.0F;
            for (int k = 0; k < cnt_t; ++k) {
                const float w = expf((a.B_val[first_t + k] - mb) * 100.0F);
                sw += w;
                num += w * a.z_fp32[static_cast<Sz>(first_t + k) * kHidden + static_cast<Sz>(c)];
            }
            chosen_v = (sw > 0.0F) ? (num / sw) : 0.0F;
        }
        const float ch_norm = rms_norm_val(chosen_v);

        float b_norm = bar_norm;
        if (role == 1 || role == 2 || role == 5) {
            const int base_ai = col[4];
            float bv = 0.0F;
            if (base_ai >= 0 && base_ai < acnt) {
                const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
                const int base_t = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
                bv = a.z_fp32[static_cast<Sz>(base_t) * kHidden + static_cast<Sz>(c)];
            }
            b_norm = rms_norm_val(bv);
        }

        const Sz row = static_cast<Sz>(aoff + ai) * 768U;
        if (a.g_in_bf16 != nullptr) {
            a.g_in_bf16[row + static_cast<Sz>(c)] = __float2bfloat16(ch_norm);
            a.g_in_bf16[row + 256U + static_cast<Sz>(c)] = __float2bfloat16(b_norm);
            a.g_in_bf16[row + 512U + static_cast<Sz>(c)] = __float2bfloat16(st0);
        } else {
            a.g_in_f32[row + static_cast<Sz>(c)] = ch_norm;
            a.g_in_f32[row + 256U + static_cast<Sz>(c)] = b_norm;
            a.g_in_f32[row + 512U + static_cast<Sz>(c)] = st0;
        }
    }
}

__global__ void __launch_bounds__(256, 4) eps_gate_delta_kernel(GateDeltaArgs a) {
    const int ai = static_cast<int>(blockIdx.x);
    if (ai >= a.A_tot)
        return;
    const int role = a.action_col[static_cast<Sz>(ai) * 6U + 3U];
    if (role < 1 || role > 6)
        return;
    const int kind = role - 1;
    const int c = static_cast<int>(threadIdx.x);

    float u = a.g_hid[static_cast<Sz>(ai) * kHidden + static_cast<Sz>(c)] + a.g_hid_bias[c];
    u += a.kind_off[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];

    const float* ex = a.action_exact + static_cast<Sz>(ai) * 10U;
    const float* ep = a.exact_proj + (static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)) * 10U;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        u = fmaf(ep[i], ex[i], u);
    }
    float prod = silu_f32(u) * a.g_out[static_cast<Sz>(kind) * kHidden + static_cast<Sz>(c)];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
    __shared__ float s_w[8];
    if ((c & 31) == 0)
        s_w[c >> 5] = prod;
    __syncthreads();
    if (c == 0) {
        float d = a.g_out_bias[kind];
        for (int w = 0; w < 8; ++w)
            d += s_w[w];
        const float* eo = a.exact_out + static_cast<Sz>(kind) * 10U;
        for (int i = 0; i < 10; ++i)
            d += eo[i] * ex[i];
        a.delta_out[ai] = d;
    }
}

__global__ void __launch_bounds__(128, 4) eps_compose_greedy_kernel(ComposeGreedyArgs a) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= a.B)
        return;
    if (a.is_trivial != nullptr && a.is_trivial[b] != 0U) {
        if (a.chosen_idx_out != nullptr)
            a.chosen_idx_out[b] = 0;
        if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr) {
            a.mahcu_actions_out[a.active_lanes[b]] = a.trivial_mahcu_act[b];
        }
        return;
    }

    const int toff = a.trans_off[b];
    const int aoff = a.act_off[b];
    const int acnt = a.act_cnt[b];
    if (acnt <= 0)
        return;

    // Pass 1: score DISCARD (0), RIICHI (1), CALL (2), RON (5), PASS (7) and compute `peak`!
    float peak = -1.0e30F;
    bool has_peak = false;
    for (int ai = 0; ai < acnt; ++ai) {
        const i32* col = a.action_col + static_cast<Sz>(aoff + ai) * 6U;
        const int role = col[3];
        float sc = 0.0F;
        if (role == 0) {
            const int rep = col[5];
            const int t0 = toff + a.action_col[static_cast<Sz>(aoff + rep) * 6U + 1U];
            sc = a.B_val[t0];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 1) {
            const int base_ai = col[4];
            float base_b = 0.0F;
            if (base_ai >= 0 && base_ai < acnt) {
                const int base_rep = a.action_col[static_cast<Sz>(aoff + base_ai) * 6U + 5U];
                if (base_rep >= 0 && base_rep < acnt) {
                    const int bt = toff + a.action_col[static_cast<Sz>(aoff + base_rep) * 6U + 1U];
                    base_b = a.B_val[bt];
                }
            }
            sc = base_b + a.delta_val[aoff + ai];
            if (sc > peak)
                peak = sc;
            has_peak = true;
        } else if (role == 2 || role == 5) {
            sc = a.delta_val[aoff + ai];
        } else if (role == 7) {
            sc = 0.0F;
        }
        a.scores_out[aoff + ai] = sc;
    }
    const float peak_val = has_peak ? peak : 0.0F;

    // Pass 2: score turn gates KAN (3), TSUMO (4), KYUSHU (6) and pick Greedy.argmax!
    int best_i = 0;
    float best_s = -1.0e30F;
    float best_p = -1.0e30F;
    for (int ai = 0; ai < acnt; ++ai) {
        const int role = a.action_col[static_cast<Sz>(aoff + ai) * 6U + 3U];
        float sc = a.scores_out[aoff + ai];
        if (role == 3 || role == 4 || role == 6) {
            sc = peak_val + a.delta_val[aoff + ai];
            a.scores_out[aoff + ai] = sc;
        }
        const float pr = a.prior[aoff + ai];
        if (ai == 0 || sc > best_s || (sc == best_s && pr > best_p)) {
            best_i = ai;
            best_s = sc;
            best_p = pr;
        }
    }
    if (a.chosen_idx_out != nullptr) {
        a.chosen_idx_out[b] = best_i;
    }
    if (a.mahcu_actions_out != nullptr && a.active_lanes != nullptr && a.act_mahcu_id != nullptr) {
        a.mahcu_actions_out[a.active_lanes[b]] = a.act_mahcu_id[aoff + best_i];
    }
}

__global__ void __launch_bounds__(256, 4) eps_cast_f32_bf16_kernel(CastF32Bf16Args a) {
    const Sz i = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (i < a.n)
        a.dst[i] = __float2bfloat16(a.src[i]);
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

void launch_eps_gather_tile_state(const GatherTileStateArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_gather_tile_state_kernel<<<static_cast<unsigned int>(a.T_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps gather_tile_state launch");
}

void launch_eps_cand_cross_attn(const CandCrossAttnArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_cand_cross_attn_kernel<<<static_cast<unsigned int>(a.T_tot), 128U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps cand_cross_attn launch");
}

void launch_eps_discard_value(const DiscardValArgs& a, cudaStream_t stream) {
    if (a.T_tot <= 0) {
        return;
    }
    eps_discard_value_kernel<<<static_cast<unsigned int>(a.T_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps discard_value launch");
}

void launch_eps_prep_gates(const PrepGatesArgs& a, cudaStream_t stream) {
    if (a.B <= 0) {
        return;
    }
    eps_prep_gates_kernel<<<static_cast<unsigned int>(a.B), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps prep_gates launch");
}

void launch_eps_gate_delta(const GateDeltaArgs& a, cudaStream_t stream) {
    if (a.A_tot <= 0) {
        return;
    }
    eps_gate_delta_kernel<<<static_cast<unsigned int>(a.A_tot), 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps gate_delta launch");
}

void launch_eps_compose_greedy(const ComposeGreedyArgs& a, cudaStream_t stream) {
    if (a.B <= 0) {
        return;
    }
    const unsigned int g_blks = static_cast<unsigned int>((a.B + 127) / 128);
    eps_compose_greedy_kernel<<<g_blks, 128U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps compose_greedy launch");
}

void launch_eps_cast_f32_bf16(const CastF32Bf16Args& a, cudaStream_t stream) {
    const unsigned int blks = static_cast<unsigned int>((a.n + 255U) / 256U);
    if (blks == 0U) {
        return;
    }
    eps_cast_f32_bf16_kernel<<<blks, 256U, 0U, stream>>>(a);
    eps_ck(cudaGetLastError(), "eps cast_f32_bf16 launch");
}

}  // namespace hydra3::ext::epsilon_detail
