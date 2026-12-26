#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../common/v72_heads_detail.cuh"
#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/gh200_evt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "v72_gemm_detail.cuh"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

__global__ void __launch_bounds__(256, 4) v72_relu_bf16_bwd_kernel(
    const Bf16* __restrict__ pre,
    const Bf16* __restrict__ d_act,
    Bf16* __restrict__ d_pre_out,
    Sz numel
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (idx >= numel) {
        return;
    }
    const float p = __bfloat162float(pre[idx]);
    d_pre_out[idx] = (p > 0.0F) ? d_act[idx] : __float2bfloat16(0.0F);
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_bias_bf16_kernel(const Bf16* x, const Bf16* bias, Bf16* out, int rows, int cols) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(rows) * static_cast<Sz>(cols);
    if (idx >= total) {
        return;
    }
    const int c = static_cast<int>(idx % static_cast<Sz>(cols));
    out[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
}

// Register-reduced 2D SiLU + bias backward: each thread accumulates d_bias across row-stride
// before 1 atomicAdd -> eliminates 32-64x global atomic contention!
__global__ void __launch_bounds__(256, 4) v72_silu_bias_bwd_kernel(
    const Bf16* pre,
    const Bf16* d_act,
    Bf16* d_pre_out,
    float* d_bias_f32_io,
    int rows,
    int cols
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= cols) {
        return;
    }
    const Sz cs = static_cast<Sz>(cols);
    float db = 0.0F;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const Sz idx = static_cast<Sz>(r) * cs + static_cast<Sz>(c);
        const float x = __bfloat162float(pre[idx]);
        const float s = __frcp_rn(1.0F + __expf(-x));
        const float dp = __bfloat162float(d_act[idx]) * s * (1.0F + x * (1.0F - s));
        d_pre_out[idx] = __float2bfloat16(dp);
        db += dp;
    }
    if (d_bias_f32_io != nullptr && db != 0.0F) {
        atomicAdd(d_bias_f32_io + c, db);
    }
}

void launch_silu_bias_bwd(
    const Bf16* pre,
    const Bf16* d_act,
    Bf16* d_pre_out,
    float* d_bias_f32_io,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const unsigned int gx = static_cast<unsigned int>((cols + 255) / 256);
    const unsigned int gy = static_cast<unsigned int>((rows < 64) ? rows : 64);
    v72_silu_bias_bwd_kernel<<<dim3(gx, gy), 256U, 0U, stream>>>(
        pre,
        d_act,
        d_pre_out,
        d_bias_f32_io,
        rows,
        cols
    );
}

// Parallel block reduction for bias gradients (1 CTA of 256 threads per column -> 50x faster on TC~3000!).
__global__ void __launch_bounds__(
    256,
    4
) v72_reduce_bias_f32_kernel(const float* dy, float* db_f32_io, int rows, int cols) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= cols) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const Sz cs = static_cast<Sz>(cols);
    float acc = 0.0F;
    for (int r = tid; r < rows; r += 256) {
        acc += dy[static_cast<Sz>(r) * cs + static_cast<Sz>(c)];
    }
    __shared__ float s_red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFU, acc, off);
    }
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        db_f32_io[c] += tot;
    }
}

__device__ __forceinline__ void accum_bf16_u4_stem(
    uint4 u,
    float& a0,
    float& a1,
    float& a2,
    float& a3,
    float& a4,
    float& a5,
    float& a6,
    float& a7
) noexcept {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    a0 += f0.x;
    a1 += f0.y;
    a2 += f1.x;
    a3 += f1.y;
    a4 += f2.x;
    a5 += f2.y;
    a6 += f3.x;
    a7 += f3.y;
}

// Split-B vectorized stem pos_emb backward: grid = (chunks_b, kV72SeqLen), block = 256.
// Requires (width & 7) == 0, 8 <= width <= 2048, and 16-byte aligned d_stem_pre.
__global__ void __launch_bounds__(256, 4) v72_stem_pos_bwd_kernel(
    const Bf16* __restrict__ d_stem_pre,  // [B, 39, W]
    float* __restrict__ d_pos_emb_f32,  // [39, W]
    int batch,
    int width
) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= kV72SeqLen || batch <= 0) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int w8 = width >> 3;
    const int rows_per_step = 256 / w8;
    const int active_threads = rows_per_step * w8;
    const int chunks_b = static_cast<int>(gridDim.x);
    const int chunk_id = static_cast<int>(blockIdx.x);
    const int b_start = static_cast<int>(
        (static_cast<Sz>(batch) * static_cast<Sz>(chunk_id)) / static_cast<Sz>(chunks_b)
    );
    const int b_end = static_cast<int>(
        (static_cast<Sz>(batch) * static_cast<Sz>(chunk_id + 1)) / static_cast<Sz>(chunks_b)
    );
    const Sz w = static_cast<Sz>(width);
    __shared__ float s_acc[2048];

    if (tid < active_threads) {
        const int rb = tid / w8;
        const int c8 = tid - rb * w8;
        const Sz col = static_cast<Sz>(c8) * 8U;
        float a0 = 0.0F;
        float a1 = 0.0F;
        float a2 = 0.0F;
        float a3 = 0.0F;
        float a4 = 0.0F;
        float a5 = 0.0F;
        float a6 = 0.0F;
        float a7 = 0.0F;

        int b = b_start + rb;
        if (b < b_end) {
            const Sz row_stride = static_cast<Sz>(kV72SeqLen) * w;
            const Sz step_elems = static_cast<Sz>(rows_per_step) * row_stride;
            Sz elem_idx =
                (static_cast<Sz>(b) * static_cast<Sz>(kV72SeqLen) + static_cast<Sz>(t)) * w + col;
            const int step2 = rows_per_step * 2;
            for (; b + rows_per_step < b_end; b += step2) {
                const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(d_stem_pre + elem_idx));
                const uint4 u1 =
                    __ldg(reinterpret_cast<const uint4*>(d_stem_pre + elem_idx + step_elems));
                accum_bf16_u4_stem(u0, a0, a1, a2, a3, a4, a5, a6, a7);
                accum_bf16_u4_stem(u1, a0, a1, a2, a3, a4, a5, a6, a7);
                elem_idx += 2U * step_elems;
            }
            if (b < b_end) {
                const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(d_stem_pre + elem_idx));
                accum_bf16_u4_stem(u0, a0, a1, a2, a3, a4, a5, a6, a7);
            }
        }

        float* s_row = s_acc + rb * width + c8 * 8;
        *reinterpret_cast<float4*>(s_row) = make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4*>(s_row + 4) = make_float4(a4, a5, a6, a7);
    }
    __syncthreads();

    float* dst_row = d_pos_emb_f32 + static_cast<Sz>(t) * w;
    for (int col = tid; col < width; col += 256) {
        float tot = 0.0F;
        for (int r = 0; r < rows_per_step; ++r) {
            tot += s_acc[r * width + col];
        }
        if (chunks_b == 1) {
            dst_row[col] += tot;
        } else {
            atomicAdd(dst_row + col, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_stem_pos_bwd_scalar_kernel(
    const Bf16* d_stem_pre,  // [B, 39, W]
    float* d_pos_emb_f32,  // [39, W]
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (t >= kV72SeqLen || c >= width) {
        return;
    }
    float acc = 0.0F;
    for (int b = 0; b < batch; ++b) {
        acc += __bfloat162float(
            d_stem_pre[(static_cast<Sz>(b) * kV72SeqLen + static_cast<Sz>(t)) * w + c]
        );
    }
    d_pos_emb_f32[static_cast<Sz>(t) * w + c] += acc;
}

__global__ void __launch_bounds__(256, 4) v72_b1_active_scale_kernel(
    const float* __restrict__ row_sums_4,
    int batch,
    float b1_weight,
    float* __restrict__ out2
) {
    const int tid = static_cast<int>(threadIdx.x);
    int local_active = 0;
    for (int b = tid; b < batch; b += 256) {
        const float* rs = row_sums_4 + static_cast<Sz>(b) * 4U;
        if (rs[0] + rs[1] + rs[2] + rs[3] > 0.0F) {
            ++local_active;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_active += __shfl_down_sync(0xFFFFFFFFU, local_active, off);
    }
    __shared__ int s_act[8];
    if ((tid & 31) == 0) {
        s_act[tid >> 5] = local_active;
    }
    __syncthreads();
    if (tid == 0) {
        const int active =
            s_act[0] + s_act[1] + s_act[2] + s_act[3] + s_act[4] + s_act[5] + s_act[6] + s_act[7];
        if (active > 0) {
            const float inv_act = 1.0F / static_cast<float>(active);
            out2[0] = b1_weight * inv_act;
            out2[1] = static_cast<float>(batch) * inv_act;
        } else {
            out2[0] = 0.0F;
            out2[1] = 0.0F;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_kl_loss_kernel(
    const float* __restrict__ probs,
    const float* __restrict__ targets,
    const float* __restrict__ row_sums_4,
    float* __restrict__ d_loss_out,
    float loss_scale,
    Sz total_elems,
    const float* __restrict__ loss_scale_dev_opt
) {
    const float eff_scale = (loss_scale_dev_opt != nullptr) ? loss_scale_dev_opt[0] : loss_scale;
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    float val = 0.0F;
    if (idx < total_elems && eff_scale > 0.0F) {
        const float t = targets[idx];
        if (t > 0.0F) {
            const Sz b = idx / 148U;
            const float n_unseen = fmaxf(
                row_sums_4[b * 4U + 0U] + row_sums_4[b * 4U + 1U] + row_sums_4[b * 4U + 2U] +
                    row_sums_4[b * 4U + 3U],
                1.0F
            );
            const float p = fmaxf(probs[idx], 1.0e-7F);
            val = t * (logf(t) - logf(p)) * (eff_scale / n_unseen);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, off);
    }
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        if (tot != 0.0F) {
            atomicAdd(d_loss_out, tot);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_bwd_kernel(
    const float* d_logits,  // [B, 4, 37]
    const float* seat_p,  // [B, 4, 128]
    const float* tile_p,  // [B, 37, 128]
    float* d_seat_p,  // [B, 4, 128]
    float* d_tile_p,  // [B, 37, 128]
    float* d_b1_bias_io,  // [4, 37]
    int batch,
    const float* b1_rescale_dev_opt
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int r = static_cast<int>(threadIdx.x);  // 0..127
    constexpr int kR = kV72BeliefRank;
    const float b1_mult = (b1_rescale_dev_opt != nullptr) ? b1_rescale_dev_opt[0] : 1.0F;
    const float scale = rsqrtf(static_cast<float>(kR)) * b1_mult;
    const float* dl = d_logits + static_cast<Sz>(b) * 148U;
    const float* sp = seat_p + static_cast<Sz>(b) * 4U * kR;
    const float* tp = tile_p + static_cast<Sz>(b) * 37U * kR;
    float* dsp = d_seat_p + static_cast<Sz>(b) * 4U * kR;
    float* dtp = d_tile_p + static_cast<Sz>(b) * 37U * kR;

    for (int z = 0; z < 4; ++z) {
        float acc = 0.0F;
        for (int f = 0; f < 37; ++f) {
            acc += dl[z * 37 + f] * tp[f * kR + r];
        }
        dsp[z * kR + r] = acc * scale;
    }
    for (int f = 0; f < 37; ++f) {
        float acc = 0.0F;
        for (int z = 0; z < 4; ++z) {
            acc += dl[z * 37 + f] * sp[z * kR + r];
        }
        dtp[f * kR + r] = acc * scale;
    }
    for (int zf = r; zf < 148; zf += 128) {
        atomicAdd(d_b1_bias_io + zf, dl[zf] * b1_mult);
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_unpack_dtiles37_kernel(
    const float* dt37,  // [B, 37, 128]
    float* dt34,  // [B, 34, 128]
    float* dt3,  // [3, B, 128]
    int batch
) {
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 37U * kV72BeliefRank;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / kV72BeliefRank;
    const Sz c = idx - row * kV72BeliefRank;
    const Sz b = row / 37U;
    const Sz f = row - b * 37U;
    if (f < 34U) {
        dt34[(b * 34U + f) * kV72BeliefRank + c] = dt37[idx];
    } else {
        dt3[((f - 34U) * bu + b) * kV72BeliefRank + c] = dt37[idx];
    }
}

__global__ void __launch_bounds__(256, 4) v72_b1_scatter_tokens_kernel(
    const Bf16* d_zones,  // [B, 4, W] -> slots 35,36,37,38
    const Bf16* d_red5,  // [3, B, W] -> slots 4,13,22
    float* d_encoded_f32,
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        const int tok = 35 + slot;
        d_encoded_f32[(b * 39U + static_cast<Sz>(tok)) * w + col] +=
            __bfloat162float(d_zones[(b * 4U + static_cast<Sz>(slot)) * w + col]);
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        d_encoded_f32[(b * 39U + red_face) * w + col] +=
            __bfloat162float(d_red5[(rslot * bu + b) * w + col]);
    }
}

// Block-reduced B2 untranspose backward: eliminates 8,700-way global atomicAdd collision on 3 floats!
__global__ void __launch_bounds__(256, 4) v72_b2_untranspose_bwd_kernel(
    const float* d_b3_34,
    float* d_b34_3,
    float* d_bias3_io,
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 102U;
    float b0 = 0.0F;
    float b1 = 0.0F;
    float b2 = 0.0F;
    if (idx < total) {
        const Sz b = idx / 102U;
        const Sz rem = idx - b * 102U;
        const Sz opp = rem / 34U;
        const Sz f = rem - opp * 34U;
        const float v = d_b3_34[idx];
        d_b34_3[(b * 34U + f) * 3U + opp] = v;
        if (opp == 0U) {
            b0 = v;
        } else if (opp == 1U) {
            b1 = v;
        } else {
            b2 = v;
        }
    }
    __shared__ float s_b[3][8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        b0 += __shfl_xor_sync(0xFFFFFFFFU, b0, off);
        b1 += __shfl_xor_sync(0xFFFFFFFFU, b1, off);
        b2 += __shfl_xor_sync(0xFFFFFFFFU, b2, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_b[0][w] = b0;
        s_b[1][w] = b1;
        s_b[2][w] = b2;
    }
    __syncthreads();
    if (tid < 3) {
        const float tot = s_b[tid][0] + s_b[tid][1] + s_b[tid][2] + s_b[tid][3] + s_b[tid][4] +
            s_b[tid][5] + s_b[tid][6] + s_b[tid][7];
        if (tot != 0.0F) {
            atomicAdd(d_bias3_io + tid, tot);
        }
    }
}

// Re-gather B1 zone [B, 4, W] and red5 [3, B, W] input tokens for dW
__global__ void __launch_bounds__(256, 4) v72_b1_regather_tokens_kernel(
    const Bf16* encoded,
    Bf16* zones_out,
    Bf16* red5_out,
    int batch,
    int width
) {
    const Sz w = static_cast<Sz>(width);
    const Sz bu = static_cast<Sz>(batch);
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = bu * 7U * w;
    if (idx >= total) {
        return;
    }
    const Sz row = idx / w;
    const Sz col = idx - row * w;
    const Sz b = row / 7U;
    const int slot = static_cast<int>(row - b * 7U);
    if (slot < 4) {
        zones_out[(b * 4U + static_cast<Sz>(slot)) * w + col] =
            encoded[(b * 39U + static_cast<Sz>(35 + slot)) * w + col];
    } else {
        const Sz rslot = static_cast<Sz>(slot - 4);
        const Sz red_face = 4U + 9U * rslot;
        red5_out[(rslot * bu + b) * w + col] = encoded[(b * 39U + red_face) * w + col];
    }
}

// GH200-isolated fused B1 bilinear backward -> direct BF16 unpacked outputs (d_seat_bf16,
// dt34_bf16, dt3_bf16) + persistent CTA SMEM d_b1_bias reduction: eliminates 163.6 MB/mb FP32
// intermediate round-trips, v72_b1_unpack_dtiles37_kernel, and 3x f32_to_bf16 launches (STACK: 0).
struct B1BilinearBwdFusedArgs {
    const float* d_logits = nullptr;  // [B, 4, 37]
    const float* seat_p = nullptr;  // [B, 4, 128]
    const float* tile_p = nullptr;  // [B, 37, 128]
    Bf16* d_seat_bf16_out = nullptr;  // [B, 4, 128]
    Bf16* dt34_bf16_out = nullptr;  // [B, 34, 128]
    Bf16* dt3_bf16_out = nullptr;  // [3, B, 128]
    float* d_b1_bias_io = nullptr;  // [4, 37]
    const float* b1_rescale_dev_opt = nullptr;
    int batch = 0;
};

__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_bwd_fused_bf16_kernel(
    B1BilinearBwdFusedArgs a
) {
    static_assert(
        kV72BeliefRank == 128,
        "v72_b1_bilinear_bwd_fused_bf16_kernel requires kV72BeliefRank == 128"
    );
    __shared__ float s_dl[148];
    __shared__ float s_dbias[148];

    const int r = static_cast<int>(threadIdx.x);  // 0..127
    constexpr int kR = kV72BeliefRank;
    const float b1_mult = (a.b1_rescale_dev_opt != nullptr) ? a.b1_rescale_dev_opt[0] : 1.0F;
    const float scale = rsqrtf(static_cast<float>(kR)) * b1_mult;
    const Sz batch_u = static_cast<Sz>(a.batch);

    for (int zf = r; zf < 148; zf += 128) {
        s_dbias[zf] = 0.0F;
    }

    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += stride_b) {
        const Sz bu = static_cast<Sz>(b);
        const float* dl = a.d_logits + bu * 148U;
        for (int zf = r; zf < 148; zf += 128) {
            const float v = __ldg(dl + zf);
            s_dl[zf] = v;
            s_dbias[zf] += v * b1_mult;
        }
        __syncthreads();

        const float* sp = a.seat_p + bu * 4U * kR + r;
        const float sp0 = __ldg(sp);
        const float sp1 = __ldg(sp + kR);
        const float sp2 = __ldg(sp + 2 * kR);
        const float sp3 = __ldg(sp + 3 * kR);
        const float* tp = a.tile_p + bu * 37U * kR + r;

        float dsp0 = 0.0F;
        float dsp1 = 0.0F;
        float dsp2 = 0.0F;
        float dsp3 = 0.0F;
        for (int f = 0; f < 37; ++f) {
            const float tpf = __ldg(tp + f * kR);
            const float l0 = s_dl[f];
            const float l1 = s_dl[37 + f];
            const float l2 = s_dl[74 + f];
            const float l3 = s_dl[111 + f];
            dsp0 = fmaf(l0, tpf, dsp0);
            dsp1 = fmaf(l1, tpf, dsp1);
            dsp2 = fmaf(l2, tpf, dsp2);
            dsp3 = fmaf(l3, tpf, dsp3);
            const float dtf = fmaf(l0, sp0, fmaf(l1, sp1, fmaf(l2, sp2, l3 * sp3))) * scale;
            const Bf16 dtb = __float2bfloat16_rn(dtf);
            if (f < 34) {
                a.dt34_bf16_out[(bu * 34U + static_cast<Sz>(f)) * kR + r] = dtb;
            } else {
                a.dt3_bf16_out[(static_cast<Sz>(f - 34) * batch_u + bu) * kR + r] = dtb;
            }
        }
        Bf16* dsb = a.d_seat_bf16_out + bu * 4U * kR + r;
        dsb[0] = __float2bfloat16_rn(dsp0 * scale);
        dsb[kR] = __float2bfloat16_rn(dsp1 * scale);
        dsb[2 * kR] = __float2bfloat16_rn(dsp2 * scale);
        dsb[3 * kR] = __float2bfloat16_rn(dsp3 * scale);
        __syncthreads();
    }

    if (a.d_b1_bias_io != nullptr) {
        for (int zf = r; zf < 148; zf += 128) {
            const float v = s_dbias[zf];
            if (v != 0.0F) {
                atomicAdd(a.d_b1_bias_io + zf, v);
            }
        }
    }
}

// GH200-isolated vectorized 128-bit uint4 B1 token regather (W % 8 == 0, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_b1_regather_tokens_vec8_kernel(
    const Bf16* __restrict__ encoded,
    Bf16* __restrict__ zones_out,
    Bf16* __restrict__ red5_out,
    int batch,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int w8 = width >> 3;
    const int tid = static_cast<int>(threadIdx.x);
    const Sz bu = static_cast<Sz>(batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz wu = static_cast<Sz>(width);
    for (int i = tid; i < 7 * w8; i += 256) {
        const int slot = i / w8;
        const int c8 = i - slot * w8;
        if (slot < 4) {
            reinterpret_cast<uint4*>(zones_out + (bs * 4U + static_cast<Sz>(slot)) * wu)[c8] =
                __ldg(
                    reinterpret_cast<const uint4*>(
                        encoded + (bs * 39U + static_cast<Sz>(35 + slot)) * wu
                    ) +
                    c8
                );
        } else {
            const Sz rslot = static_cast<Sz>(slot - 4);
            const Sz red_face = 4U + 9U * rslot;
            reinterpret_cast<uint4*>(red5_out + (rslot * bu + bs) * wu)[c8] =
                __ldg(reinterpret_cast<const uint4*>(encoded + (bs * 39U + red_face) * wu) + c8);
        }
    }
}

// GH200-isolated single-pass 128-bit scatter-add of B1 d_tiles + d_zones + d_red5 into
// d_encoded_f32: eliminates launch_v72_scatter_add_slices + scalar v72_b1_scatter_tokens (STACK:0).
struct B1ScatterAllArgs {
    const Bf16* d_tiles = nullptr;
    const Bf16* d_zones = nullptr;
    const Bf16* d_red5 = nullptr;
    float* d_encoded_f32_io = nullptr;
    int batch = 0;
    int width = 0;
};

__global__ void __launch_bounds__(256, 4) v72_b1_scatter_all_gh200_kernel(B1ScatterAllArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.batch) {
        return;
    }
    const int vecs = a.width >> 3;
    const int local_v = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int t = (vecs == 32) ? (local_v >> 5) : (local_v / vecs);
    if (t >= kV72SeqLen || t == 34) {
        return;
    }
    const int c8 = (vecs == 32) ? (local_v & 31) : (local_v - t * vecs);
    const int col = c8 * 8;
    const Sz bu = static_cast<Sz>(a.batch);
    const Sz bs = static_cast<Sz>(b);
    const Sz wu = static_cast<Sz>(a.width);

    const Bf16* src = (t < 34) ? (a.d_tiles + (bs * 34U + static_cast<Sz>(t)) * wu + col)
                               : (a.d_zones + (bs * 4U + static_cast<Sz>(t - 35)) * wu + col);
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));

    if (t == 4 || t == 13 || t == 22) {
        const Sz rslot = (t == 4) ? 0U : ((t == 13) ? 1U : 2U);
        const uint4 ur =
            __ldg(reinterpret_cast<const uint4*>(a.d_red5 + (rslot * bu + bs) * wu + col));
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
        const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.z));
        const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.w));
        f0.x += r0.x;
        f0.y += r0.y;
        f1.x += r1.x;
        f1.y += r1.y;
        f2.x += r2.x;
        f2.y += r2.y;
        f3.x += r3.x;
        f3.y += r3.y;
    }

    float* dst = a.d_encoded_f32_io + (bs * 39U + static_cast<Sz>(t)) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

EventGruWeights make_eg_weights_bwd(const V72ModelParams& p) noexcept {
    EventGruWeights eg{};
    eg.emb_table = p.f32.eg_emb_table;
    eg.dw1_w = p.f32.eg_dw1_w;
    eg.dw1_b = p.f32.eg_dw1_b;
    eg.dw2_w = p.f32.eg_dw2_w;
    eg.dw2_b = p.f32.eg_dw2_b;
    eg.gru_wx = p.f32.eg_gru_wx;
    eg.gru_wh = p.f32.eg_gru_wh;
    eg.gru_bx = p.f32.eg_gru_bx;
    eg.gru_bh = p.f32.eg_gru_bh;
    return eg;
}

EventGruGradViews make_eg_grad_views(
    V72ModelParams& p,
    const V72ModelWorkspace& ws,
    const V72ForwardInput& in
) noexcept {
    EventGruGradViews gv{};
    gv.events_u32 = in.events_u32;
    gv.event_lens = in.event_lens;
    gv.d_out_tokens_2d = ws.d_eg_tokens_2d_f32;
    gv.cache_x0 = ws.eg_cache_x0;
    gv.cache_c1 = ws.eg_cache_c1;
    gv.cache_c2 = ws.eg_cache_c2;
    gv.cache_h = ws.eg_cache_h;
    gv.cache_gates = ws.eg_cache_gates;
    gv.d_emb_table = p.grad.eg_emb_table;
    gv.d_dw1_w = p.grad.eg_dw1_w;
    gv.d_dw1_b = p.grad.eg_dw1_b;
    gv.d_dw2_w = p.grad.eg_dw2_w;
    gv.d_dw2_b = p.grad.eg_dw2_b;
    gv.d_gru_wx = p.grad.eg_gru_wx;
    gv.d_gru_wh = p.grad.eg_gru_wh;
    gv.d_gru_bx = p.grad.eg_gru_bx;
    gv.d_gru_bh = p.grad.eg_gru_bh;
    return gv;
}

__device__ __forceinline__ V72PayoffVec
dev_payoff_vec_bwd(V72UtilityMode mode, float uma_lambda) noexcept {
    if (mode == V72UtilityMode::ArenaPlackettLuce) {
        return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
    }
    if (mode == V72UtilityMode::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
}

struct DistQActiveScalesArgs {
    const float* q_rk4_soft_tgt = nullptr;
    const float* q_rk4_mask = nullptr;
    const float* q_scalar_mask = nullptr;
    const float* q_rk4_opp_soft_tgt = nullptr;
    const float* q_rk4_opp_mask = nullptr;
    float* scales_out3 = nullptr;  // [3]: {ce_scale, mse_scale, opp_ce_scale}
    int total_cands = 0;
    float ce_weight = 0.0F;
    float mse_weight = 0.0F;
    float opp_ce_weight = 0.0F;
};

// Computes exact active-mask normalization scales for PrivQ action heads (matching ValueHead &
// TPU 1.000x under 1/8 TV holdout and League hero_mask) while preserving V72-DEF-7 masked NaN
// safety (never reading targets where mask <= 0). Multi-CTA when gridDim.x > 1 (paired with
// v72_dist_q_finalize_scales_kernel); single-CTA direct finalize when gridDim.x == 1.
__global__ void __launch_bounds__(256, 4) v72_dist_q_active_scales_kernel(DistQActiveScalesArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float loc_ce = 0.0F;
    float loc_mse = 0.0F;
    float loc_opp = 0.0F;
    const bool need_ce = (a.q_rk4_soft_tgt != nullptr && a.ce_weight > 0.0F);
    const bool need_mse = (a.mse_weight > 0.0F);
    const bool need_opp = (a.q_rk4_opp_soft_tgt != nullptr && a.opp_ce_weight > 0.0F);
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        if (need_ce) {
            const float m = (a.q_rk4_mask != nullptr) ? a.q_rk4_mask[c] : 1.0F;
            if (m > 0.0F) {
                const float* y = a.q_rk4_soft_tgt + static_cast<Sz>(c) * 4U;
                if (y[0] + y[1] + y[2] + y[3] > 0.5F) {
                    loc_ce += m;
                }
            }
        }
        if (need_mse && a.q_scalar_mask != nullptr) {
            const float m = a.q_scalar_mask[c];
            if (m > 0.0F) {
                loc_mse += m;
            }
        }
        if (need_opp) {
            const float m = (a.q_rk4_opp_mask != nullptr) ? a.q_rk4_opp_mask[c] : 1.0F;
            if (m > 0.0F) {
                const float* ybase = a.q_rk4_opp_soft_tgt + static_cast<Sz>(c) * 12U;
                int valid_opps = 0;
#pragma unroll
                for (int opp = 0; opp < 3; ++opp) {
                    const float* y = ybase + opp * 4;
                    if (y[0] + y[1] + y[2] + y[3] > 0.5F) {
                        ++valid_opps;
                    }
                }
                if (valid_opps > 0) {
                    loc_opp += m * static_cast<float>(valid_opps);
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_ce += __shfl_down_sync(0xFFFFFFFFU, loc_ce, off);
        loc_mse += __shfl_down_sync(0xFFFFFFFFU, loc_mse, off);
        loc_opp += __shfl_down_sync(0xFFFFFFFFU, loc_opp, off);
    }
    __shared__ float s_red[3][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_red[0][w] = loc_ce;
        s_red[1][w] = loc_mse;
        s_red[2][w] = loc_opp;
    }
    __syncthreads();
    if (tid == 0) {
        const float sum_ce = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + s_red[0][4] +
            s_red[0][5] + s_red[0][6] + s_red[0][7];
        const float sum_mse = (need_mse && a.q_scalar_mask == nullptr)
            ? static_cast<float>(a.total_cands)
            : (s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + s_red[1][4] + s_red[1][5] +
               s_red[1][6] + s_red[1][7]);
        const float sum_opp = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + s_red[2][4] +
            s_red[2][5] + s_red[2][6] + s_red[2][7];
        if (gridDim.x == 1U) {
            a.scales_out3[0] =
                (need_ce && sum_ce > 0.0F) ? (a.ce_weight / fmaxf(sum_ce, 1.0F)) : 0.0F;
            a.scales_out3[1] =
                (need_mse && sum_mse > 0.0F) ? (a.mse_weight / fmaxf(sum_mse, 1.0F)) : 0.0F;
            a.scales_out3[2] =
                (need_opp && sum_opp > 0.0F) ? (a.opp_ce_weight / fmaxf(sum_opp, 1.0F)) : 0.0F;
        } else {
            if (need_ce && sum_ce > 0.0F) {
                atomicAdd(a.scales_out3 + 0, sum_ce);
            }
            if (need_mse && a.q_scalar_mask != nullptr && sum_mse > 0.0F) {
                atomicAdd(a.scales_out3 + 1, sum_mse);
            }
            if (need_opp && sum_opp > 0.0F) {
                atomicAdd(a.scales_out3 + 2, sum_opp);
            }
        }
    }
}

__global__ void __launch_bounds__(32, 1) v72_dist_q_finalize_scales_kernel(
    DistQActiveScalesArgs a
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const bool need_ce = (a.q_rk4_soft_tgt != nullptr && a.ce_weight > 0.0F);
    const bool need_mse = (a.mse_weight > 0.0F);
    const bool need_opp = (a.q_rk4_opp_soft_tgt != nullptr && a.opp_ce_weight > 0.0F);
    const float sum_ce = a.scales_out3[0];
    const float sum_mse = (need_mse && a.q_scalar_mask == nullptr)
        ? static_cast<float>(a.total_cands)
        : a.scales_out3[1];
    const float sum_opp = a.scales_out3[2];
    a.scales_out3[0] = (need_ce && sum_ce > 0.0F) ? (a.ce_weight / fmaxf(sum_ce, 1.0F)) : 0.0F;
    a.scales_out3[1] = (need_mse && sum_mse > 0.0F) ? (a.mse_weight / fmaxf(sum_mse, 1.0F)) : 0.0F;
    a.scales_out3[2] =
        (need_opp && sum_opp > 0.0F) ? (a.opp_ce_weight / fmaxf(sum_opp, 1.0F)) : 0.0F;
}

struct DistQRank4BwdArgs {
    const float* q_rk4_logits = nullptr;  // [TC, 4]
    const float* q_rk4_soft_tgt = nullptr;  // optional [TC, 4]
    const float* q_rk4_mask = nullptr;  // optional [TC]
    const float* q_scalar_tgt = nullptr;  // optional [TC]
    const float* q_scalar_mask = nullptr;  // optional [TC]
    const float* q_pair_grad_in = nullptr;  // optional [TC]
    const float* active_scales_dev = nullptr;  // optional [3]: {ce_scale, mse_scale, opp_ce_scale}
    float* d_q_rk4_out = nullptr;  // [TC, 4]
    float* loss_out = nullptr;  // optional combined scalar accumulator (slot 1)
    float* ce_loss_out = nullptr;  // optional pure weighted q_rank4 CE accumulator (slot 4)
    float* mse_loss_out = nullptr;  // optional pure weighted scalar q_mse accumulator (slot 5)
    const std::uint32_t* offsets = nullptr;  // [B] for per-lane lambda
    const std::uint8_t* legal_count = nullptr;  // [B] for per-lane lambda
    const float* lane_lambda_opt = nullptr;  // optional [B] per-lane lambda (R-01)
    V72PayoffVec payoff{};
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
    int batch = 0;
    int total_cands = 0;
    float ce_scale = 0.0F;
    float mse_scale = 0.0F;
    float huber_delta = 0.0F;
    bool fix_qmse_jacobian = false;
};

__device__ __forceinline__ void dist_q_rank4_eval_cand(
    const DistQRank4BwdArgs& a,
    int c,
    const V72PayoffVec& pv,
    float eff_ce_scale,
    float eff_mse_scale,
    float& ce_acc,
    float& mse_acc
) noexcept {
    const float* z = a.q_rk4_logits + static_cast<Sz>(c) * 4U;
    const float z0 = z[0];
    const float z1 = z[1];
    const float z2 = z[2];
    const float z3 = z[3];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float lse = mx + logf(fmaxf(e0 + e1 + e2 + e3, 1.0e-30F));
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    const float p0 = e0 * inv;
    const float p1 = e1 * inv;
    const float p2 = e2 * inv;
    const float p3 = e3 * inv;

    float g0 = 0.0F;
    float g1 = 0.0F;
    float g2 = 0.0F;
    float g3 = 0.0F;

    if (a.q_rk4_soft_tgt != nullptr && eff_ce_scale > 0.0F) {
        const float m = (a.q_rk4_mask != nullptr) ? a.q_rk4_mask[c] : 1.0F;
        if (m > 0.0F) {
            const float* y = a.q_rk4_soft_tgt + static_cast<Sz>(c) * 4U;
            const float ysum = y[0] + y[1] + y[2] + y[3];
            if (ysum > 0.5F) {
                const float w = eff_ce_scale * m;
                const float ce =
                    -(y[0] * (z0 - lse) + y[1] * (z1 - lse) + y[2] * (z2 - lse) +
                      y[3] * (z3 - lse));
                ce_acc += w * ce;
                g0 += w * (p0 - y[0]);
                g1 += w * (p1 - y[1]);
                g2 += w * (p2 - y[2]);
                g3 += w * (p3 - y[3]);
            }
        }
    }

    const float u0 = pv.u[0];
    const float u1 = pv.u[1];
    const float u2 = pv.u[2];
    const float u3 = pv.u[3];
    const float u_min = fminf(fminf(u0, u1), fminf(u2, u3));
    const float u_max = fmaxf(fmaxf(u0, u1), fmaxf(u2, u3));

    float dq_u = 0.0F;
    const float q_u = p0 * u0 + p1 * u1 + p2 * u2 + p3 * u3;
    if (a.q_scalar_tgt != nullptr && eff_mse_scale > 0.0F) {
        const float m = (a.q_scalar_mask != nullptr) ? a.q_scalar_mask[c] : 1.0F;
        if (m > 0.0F) {
            const float tgt_c = fminf(fmaxf(a.q_scalar_tgt[c], u_min), u_max);
            const float diff = q_u - tgt_c;
            const float adiff = fabsf(diff);
            if (a.huber_delta > 0.0F && adiff > a.huber_delta) {
                mse_acc += eff_mse_scale * m * a.huber_delta * (adiff - 0.5F * a.huber_delta);
                dq_u += eff_mse_scale * m * copysignf(a.huber_delta, diff);
            } else {
                mse_acc += 0.5F * eff_mse_scale * m * diff * diff;
                dq_u += eff_mse_scale * m * diff;
            }
        }
    }
    if (a.q_pair_grad_in != nullptr) {
        dq_u += a.q_pair_grad_in[c];
    }
    if (dq_u != 0.0F) {
        if (a.fix_qmse_jacobian) {
            // 2C safe_clamped_st: gate kEta = 0 when pushing past a saturated extreme vertex
            // so logits stay bounded while retaining 100% saddle escape.
            const bool sat_out =
                (dq_u < 0.0F && q_u >= u_max - 1.0e-4F) || (dq_u > 0.0F && q_u <= u_min + 1.0e-4F);
            const float kEta = sat_out ? 0.0F : 0.25F;
            const float kKeep = 1.0F - kEta;
            const float u_bar = 0.25F * (u0 + u1 + u2 + u3);
            g0 += dq_u * (kKeep * p0 * (u0 - q_u) + (0.25F * kEta) * (u0 - u_bar));
            g1 += dq_u * (kKeep * p1 * (u1 - q_u) + (0.25F * kEta) * (u1 - u_bar));
            g2 += dq_u * (kKeep * p2 * (u2 - q_u) + (0.25F * kEta) * (u2 - u_bar));
            g3 += dq_u * (kKeep * p3 * (u3 - q_u) + (0.25F * kEta) * (u3 - u_bar));
        } else {
            g0 += dq_u * p0 * (u0 - q_u);
            g1 += dq_u * p1 * (u1 - q_u);
            g2 += dq_u * p2 * (u2 - q_u);
            g3 += dq_u * p3 * (u3 - q_u);
        }
    }

    float* dst = a.d_q_rk4_out + static_cast<Sz>(c) * 4U;
    dst[0] = g0;
    dst[1] = g1;
    dst[2] = g2;
    dst[3] = g3;
}

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_loss_bwd_kernel(DistQRank4BwdArgs a) {
    const float eff_ce_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[0] : a.ce_scale;
    const float eff_mse_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[1] : a.mse_scale;
    float ce_acc = 0.0F;
    float mse_acc = 0.0F;
    if (a.lane_lambda_opt != nullptr) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int b = static_cast<int>(blockIdx.x) * 8 + warp;
        if (b < a.batch) {
            const int lc = static_cast<int>(a.legal_count[b]);
            if (lc > 0) {
                const int off = static_cast<int>(a.offsets[b]);
                const V72PayoffVec pv = dev_payoff_vec_bwd(a.u_mode, a.lane_lambda_opt[b]);
                for (int k = lane; k < lc; k += 32) {
                    dist_q_rank4_eval_cand(
                        a,
                        off + k,
                        pv,
                        eff_ce_scale,
                        eff_mse_scale,
                        ce_acc,
                        mse_acc
                    );
                }
            }
        }
    } else {
        const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (c < a.total_cands) {
            dist_q_rank4_eval_cand(a, c, a.payoff, eff_ce_scale, eff_mse_scale, ce_acc, mse_acc);
        }
    }
    if (a.loss_out != nullptr || a.ce_loss_out != nullptr || a.mse_loss_out != nullptr) {
        __shared__ float s_red[2][8];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ce_acc += __shfl_down_sync(0xFFFFFFFFU, ce_acc, off);
            mse_acc += __shfl_down_sync(0xFFFFFFFFU, mse_acc, off);
        }
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            s_red[0][w] = ce_acc;
            s_red[1][w] = mse_acc;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_ce = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
            const float tot_mse = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
            const float tot = tot_ce + tot_mse;
            if (tot != 0.0F && a.loss_out != nullptr) {
                atomicAdd(a.loss_out, tot);
            }
            if (tot_ce != 0.0F && a.ce_loss_out != nullptr) {
                atomicAdd(a.ce_loss_out, tot_ce);
            }
            if (tot_mse != 0.0F && a.mse_loss_out != nullptr) {
                atomicAdd(a.mse_loss_out, tot_mse);
            }
        }
    }
}

struct DistQRank4OppBwdArgs {
    const float* q_rk4_opp_logits = nullptr;  // [TC, 12]
    const float* q_rk4_opp_soft_tgt = nullptr;  // [TC, 12]
    const float* q_rk4_opp_mask = nullptr;  // optional [TC]
    const float* active_scales_dev = nullptr;  // optional [3]: uses slot 2
    float* d_q_rk4_opp_out = nullptr;  // [TC, 12]
    int total_cands = 0;
    float ce_scale = 0.0F;
};

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_opp_ce_bwd_kernel(
    DistQRank4OppBwdArgs a
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= a.total_cands) {
        return;
    }
    const float eff_ce_scale =
        (a.active_scales_dev != nullptr) ? a.active_scales_dev[2] : a.ce_scale;
    const float m = (a.q_rk4_opp_mask != nullptr) ? a.q_rk4_opp_mask[c] : 1.0F;
    float* dst = a.d_q_rk4_opp_out + static_cast<Sz>(c) * 12U;
    if (m <= 0.0F || eff_ce_scale <= 0.0F || a.q_rk4_opp_soft_tgt == nullptr) {
#pragma unroll
        for (int k = 0; k < 12; ++k) {
            dst[k] = 0.0F;
        }
        return;
    }
    const float w = eff_ce_scale * m;
    const float* zbase = a.q_rk4_opp_logits + static_cast<Sz>(c) * 12U;
    const float* ybase = a.q_rk4_opp_soft_tgt + static_cast<Sz>(c) * 12U;
#pragma unroll
    for (int opp = 0; opp < 3; ++opp) {
        const float* y = ybase + opp * 4;
        float* g = dst + opp * 4;
        const float ysum = y[0] + y[1] + y[2] + y[3];
        if (ysum <= 0.5F) {
            g[0] = 0.0F;
            g[1] = 0.0F;
            g[2] = 0.0F;
            g[3] = 0.0F;
            continue;
        }
        const float* z = zbase + opp * 4;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        g[0] = w * (e0 * inv - y[0]);
        g[1] = w * (e1 * inv - y[1]);
        g[2] = w * (e2 * inv - y[2]);
        g[3] = w * (e3 * inv - y[3]);
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_add_f32_inplace_kernel(float* dst_io, const float* src, int n) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < n) {
        dst_io[idx] += src[idx];
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_reduce_loop_emb_bwd_kernel(const Bf16* d_in, float* d_loop_emb_io, int rows, int width) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= width) {
        return;
    }
    float acc = 0.0F;
    const Sz wu = static_cast<Sz>(width);
    for (int r = 0; r < rows; ++r) {
        acc += __bfloat162float(d_in[static_cast<Sz>(r) * wu + static_cast<Sz>(c)]);
    }
    d_loop_emb_io[c] += acc;
}

// GH200-isolated direct overwrite of d_encoded_f32 from (d_tiles, d_seats, d_glob, optional
// d_hero_opt at slot 34) BF16 slices: zero 64-bit divisions, eliminates 122.7 MB memset,
// read-of-zeros, and separate v72_scatter_hero_seat_grad_kernel launch (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_scatter_store_slices_kernel(
    int batch,
    int width,
    const Bf16* __restrict__ d_tiles,
    const Bf16* __restrict__ d_seats,
    const Bf16* __restrict__ d_glob,
    float* __restrict__ d_encoded_f32_out,
    const Bf16* __restrict__ d_hero_opt
) {
    const int b_i = static_cast<int>(blockIdx.x);
    if (b_i >= batch) {
        return;
    }
    const int vecs = width >> 3;
    const int local_v = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    const int t = (vecs == 32) ? (local_v >> 5) : (local_v / vecs);
    if (t >= kV72SeqLen) {
        return;
    }
    const int c8 = (vecs == 32) ? (local_v & 31) : (local_v - t * vecs);
    const int col = c8 * 8;
    const Sz b = static_cast<Sz>(b_i);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34) {
        src = d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t < 38) {
        src = d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else {
        src = d_glob + b * w + col;
    }
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    if (t == 34 && d_hero_opt != nullptr) {
        const uint4 hu = __ldg(reinterpret_cast<const uint4*>(d_hero_opt + b * w + col));
        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
        const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
        const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
        f0.x += h0.x;
        f0.y += h0.y;
        f1.x += h1.x;
        f1.y += h1.y;
        f2.x += h2.x;
        f2.y += h2.y;
        f3.x += h3.x;
        f3.y += h3.y;
    }
    float* dst = d_encoded_f32_out + (b * 39U + static_cast<Sz>(t)) * w + col;
    *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// M4b CandDirect FP32 backward: d_w_cand_direct[kind, j] += sum_c d_logits_raw[c] * cand_feat[c, j].
struct CandDirectBwdArgs {
    const float* d_logits_raw_f32 = nullptr;  // [TC]
    const Bf16* cand_feat_bf16 = nullptr;  // [TC, 16]
    const std::int8_t* desc_i8 = nullptr;  // [TC, 16]
    float* dw_cand_direct_f32_io = nullptr;  // [13, 16]
    int total_cands = 0;
};

__global__ void __launch_bounds__(256, 4) v72_cand_direct_bwd_kernel(CandDirectBwdArgs a) {
    __shared__ float s_dw[kV72ActionKindCount * kV73CandFeatCols];  // 208 floats = 832 B
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kV72ActionKindCount * kV73CandFeatCols) {
        s_dw[tid] = 0.0F;
    }
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        const float dy = a.d_logits_raw_f32[c];
        if (dy == 0.0F) {
            continue;
        }
        const int kr = static_cast<int>(a.desc_i8[static_cast<Sz>(c) * kV72ActionDescWidth + 1U]);
        const int kind =
            (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
        const Bf16* cf = a.cand_feat_bf16 + static_cast<Sz>(c) * kV73CandFeatCols;
        const int base = kind * kV73CandFeatCols;
#pragma unroll
        for (int j = 0; j < kV73CandFeatCols; ++j) {
            const float g = dy * __bfloat162float(cf[j]);
            if (g != 0.0F) {
                atomicAdd(&s_dw[base + j], g);
            }
        }
    }
    __syncthreads();

    if (tid < kV72ActionKindCount * kV73CandFeatCols) {
        const float v = s_dw[tid];
        if (v != 0.0F) {
            atomicAdd(a.dw_cand_direct_f32_io + tid, v);
        }
    }
}

// Extracts hero seat [B, W] from seats [B, 4, W] (slot 0) for w_hero_seat dW.
__global__ void __launch_bounds__(
    256,
    4
) v72_bwd_extract_hero_seat_kernel(const Bf16* seats, Bf16* hero_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - b * static_cast<Sz>(w8));
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(hero_out + b * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + b * 4U * wu) + c8);
}

// Accumulates d_hero_seat [B, W] BF16 into d_encoded_f32 [B, 39, W] at token slot 34.
__global__ void __launch_bounds__(256, 4) v72_scatter_hero_seat_grad_kernel(
    const Bf16* d_hero_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz b = g / static_cast<Sz>(w8);
    const int col = static_cast<int>(g - b * static_cast<Sz>(w8)) * 8;
    const Sz wu = static_cast<Sz>(width);
    const uint4 u = *reinterpret_cast<const uint4*>(d_hero_bf16 + b * wu + col);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float* dst = d_encoded_f32_io + (b * 39U + 34U) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

// Extracts 3 opponent seats [B, 3, W] from seats [B, 4, W] (slots 1..3) for w_read_opp dW.
__global__ void __launch_bounds__(
    256,
    4
) v72_bwd_extract_opp_seats_kernel(const Bf16* seats, Bf16* opp_out, int batch, int width) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int c8 = static_cast<int>(g - row * static_cast<Sz>(w8));
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    reinterpret_cast<uint4*>(opp_out + row * wu)[c8] =
        __ldg(reinterpret_cast<const uint4*>(seats + (b * 4U + 1U + opp) * wu) + c8);
}

// Accumulates d_opp_seats [B, 3, W] BF16 into d_encoded_f32 [B, 39, W] at token slots 35..37.
__global__ void __launch_bounds__(256, 4) v72_scatter_opp_seats_grad_kernel(
    const Bf16* d_opp_bf16,
    float* d_encoded_f32_io,
    int batch,
    int width
) {
    const int w8 = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 3U * static_cast<Sz>(w8);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz row = g / static_cast<Sz>(w8);
    const int col = static_cast<int>(g - row * static_cast<Sz>(w8)) * 8;
    const Sz b = row / 3U;
    const Sz opp = row - b * 3U;
    const Sz wu = static_cast<Sz>(width);
    const uint4 u = *reinterpret_cast<const uint4*>(d_opp_bf16 + row * wu + col);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float* dst = d_encoded_f32_io + (b * 39U + 35U + opp) * wu + col;
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += f0.x;
    lo.y += f0.y;
    lo.z += f1.x;
    lo.w += f1.y;
    hi.x += f2.x;
    hi.y += f2.y;
    hi.z += f3.x;
    hi.w += f3.y;
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

// ABC-2: Strictly mask-preserving HL-Gauss soft-blended CE backward (STACK: 0, <= 10 struct args).
// Preserves mask == 0.0F rows identically (held-out 1/8 TV lanes, truncated kyokus, non-hero)
// so PrivV_ema probabilities NEVER unmask zeroed targets!
struct HlGaussSoftBlendBwdArgs {
    const float* logits_f32 = nullptr;  // [B, num_bins]
    const float* targets_f32 = nullptr;  // [B] raw point delta
    const float* weights_opt = nullptr;  // optional [B] mask (0 => exact zero grad/loss)
    const Bf16* priv_probs_bf16 = nullptr;  // [B, num_bins] PrivV_ema softmax probs
    float* d_logits_f32 = nullptr;  // [B, num_bins]
    float* d_loss_sum = nullptr;  // optional [1] atomicAdd
    int batch = 0;
    int num_bins = 21;
    float v_min = kV72HlGaussMin;
    float v_max = kV72HlGaussMax;
    float sigma = kV72HlGaussSigma;
    float loss_weight = 0.0F;
    float blend_beta = 0.0F;
};

__device__ __forceinline__ float v72_hlg_cdf_f32(float x, float mean, float inv_s) noexcept {
    return 0.5F * (1.0F + erff((x - mean) * inv_s));
}

__device__ __forceinline__ float v72_hlg_bin_prob_f32(
    int k,
    int num_bins,
    float target,
    float v_min,
    float v_max,
    float sigma
) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440F;
    const float clamped = fminf(fmaxf(target, v_min), v_max);
    const float inv_s = kInvSqrt2 / fmaxf(sigma, 1.0e-6F);
    const float cdf_lo = v72_hlg_cdf_f32(v_min, clamped, inv_s);
    const float cdf_hi = v72_hlg_cdf_f32(v_max, clamped, inv_s);
    const float denom = fmaxf(cdf_hi - cdf_lo, 1.0e-7F);
    const float bw = (v_max - v_min) / static_cast<float>(num_bins);
    const float e0 = v_min + static_cast<float>(k) * bw;
    const float e1 = (k + 1 == num_bins) ? v_max : (v_min + static_cast<float>(k + 1) * bw);
    const float raw = v72_hlg_cdf_f32(e1, clamped, inv_s) - v72_hlg_cdf_f32(e0, clamped, inv_s);
    return fmaxf(raw, 0.0F) / denom;
}

__global__ void __launch_bounds__(256, 4) v72_hlgauss_soft_blend_loss_bwd_kernel(
    HlGaussSoftBlendBwdArgs a
) {
    constexpr unsigned int kFullMask = 0xFFFFFFFFU;
    constexpr int kWarpsPerBlk = 8;
    __shared__ float s_w[kWarpsPerBlk];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto warp_sum = [](float val) noexcept {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(kFullMask, val, off);
        }
        return val;
    };
    auto warp_max = [](float val) noexcept {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(kFullMask, val, off));
        }
        return val;
    };

    float inv_denom = (a.batch > 0) ? (1.0F / static_cast<float>(a.batch)) : 0.0F;
    if (a.weights_opt != nullptr) {
        float w_loc = 0.0F;
        for (int i = tid; i < a.batch; i += 256) {
            w_loc += fmaxf(a.weights_opt[i], 0.0F);
        }
        w_loc = warp_sum(w_loc);
        if (lane == 0) {
            s_w[warp] = w_loc;
        }
        __syncthreads();
        if (warp == 0) {
            float w_tot = (lane < kWarpsPerBlk) ? s_w[lane] : 0.0F;
            w_tot = warp_sum(w_tot);
            if (lane == 0) {
                s_w[0] = (w_tot > 0.0F) ? (1.0F / w_tot) : 0.0F;
            }
        }
        __syncthreads();
        inv_denom = s_w[0];
    }

    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch || a.num_bins <= 0 || a.num_bins > 32) {
        return;
    }
    const Sz off = static_cast<Sz>(b) * static_cast<Sz>(a.num_bins);
    const bool active = (lane < a.num_bins);
    const float row_w = (a.weights_opt != nullptr) ? fmaxf(a.weights_opt[b], 0.0F) : 1.0F;
    if (!(row_w > 0.0F) || !(inv_denom > 0.0F) || !(a.loss_weight > 0.0F)) {
        if (active && a.d_logits_f32 != nullptr) {
            a.d_logits_f32[off + static_cast<Sz>(lane)] = 0.0F;
        }
        return;
    }

    const float z = active ? a.logits_f32[off + static_cast<Sz>(lane)] : -INFINITY;
    const float mx = warp_max(z);
    const float ex = active ? expf(z - mx) : 0.0F;
    const float se = warp_sum(ex);
    const float lse = mx + logf(fmaxf(se, 1.0e-30F));
    const float p_pred = active ? (ex / fmaxf(se, 1.0e-30F)) : 0.0F;

    const float p_mc = active
        ? v72_hlg_bin_prob_f32(lane, a.num_bins, a.targets_f32[b], a.v_min, a.v_max, a.sigma)
        : 0.0F;
    const float p_priv_raw = (active && a.priv_probs_bf16 != nullptr)
        ? fmaxf(__bfloat162float(a.priv_probs_bf16[off + static_cast<Sz>(lane)]), 0.0F)
        : 0.0F;
    const float p_priv_sum = warp_sum(p_priv_raw);
    const float p_priv = (p_priv_sum > 1.0e-6F) ? (p_priv_raw / p_priv_sum) : p_mc;
    const float beta = fminf(fmaxf(a.blend_beta, 0.0F), 1.0F);
    const float p_tgt = active ? ((1.0F - beta) * p_mc + beta * p_priv) : 0.0F;

    const float ce = warp_sum(active ? (-p_tgt * (z - lse)) : 0.0F);
    const float scale = a.loss_weight * row_w * inv_denom;
    if (active && a.d_logits_f32 != nullptr) {
        a.d_logits_f32[off + static_cast<Sz>(lane)] = scale * (p_pred - p_tgt);
    }
    if (lane == 0 && a.d_loss_sum != nullptr) {
        const float contrib = scale * ce;
        if (contrib != 0.0F) {
            atomicAdd(a.d_loss_sum, contrib);
        }
    }
}

// M4c CandTarget loss backward: exact rl_loss.py:2345-2360 parity:
//   ch 0..2 = BCE(logits, target), ch 3 = Huber(delta=1.0), per-row mean 0.25*(bce0+bce1+bce2+huber3).
struct CandTargetLossBwdArgs {
    const float* logits = nullptr;  // [TC, 4]
    const float* targets = nullptr;  // [TC, 4]
    const float* mask_opt = nullptr;  // optional [TC]
    float* d_logits_out = nullptr;  // [TC, 4]
    const float* w_sum_dev = nullptr;  // optional device mask weight sum for multi-CTA launch
    int total_cands = 0;
    float weight = 0.0F;
};

__global__ void __launch_bounds__(256, 4) v72_cand_target_weight_sum_kernel(
    const float* __restrict__ mask,
    int total_cands,
    float* __restrict__ w_sum_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    float loc_w = 0.0F;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < total_cands; c += stride) {
        const float m = mask[c];
        if (m > 0.0F) {
            loc_w += m;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_w += __shfl_down_sync(0xFFFFFFFFU, loc_w, off);
    }
    __shared__ float s_w[8];
    if ((tid & 31) == 0) {
        s_w[tid >> 5] = loc_w;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        if (tot > 0.0F) {
            atomicAdd(w_sum_out, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_cand_target_loss_bwd_kernel(CandTargetLossBwdArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    float w_sum = 0.0F;
    if (a.mask_opt == nullptr) {
        w_sum = static_cast<float>(a.total_cands);
    } else if (a.w_sum_dev != nullptr) {
        w_sum = *a.w_sum_dev;
    } else {
        float loc_w = 0.0F;
        for (int c = tid; c < a.total_cands; c += 256) {
            const float m = a.mask_opt[c];
            if (m > 0.0F) {
                loc_w += m;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_w += __shfl_down_sync(0xFFFFFFFFU, loc_w, off);
        }
        __shared__ float s_w[8];
        if ((tid & 31) == 0) {
            s_w[tid >> 5] = loc_w;
        }
        __syncthreads();
        if (tid == 0) {
            s_w[0] = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        }
        __syncthreads();
        w_sum = s_w[0];
    }
    const float base_scale = (w_sum > 0.0F) ? (0.25F * a.weight / fmaxf(w_sum, 1.0e-30F)) : 0.0F;

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int c = static_cast<int>(blockIdx.x) * 256 + tid; c < a.total_cands; c += stride) {
        const float m = (a.mask_opt != nullptr) ? a.mask_opt[c] : 1.0F;
        float* dst = a.d_logits_out + static_cast<Sz>(c) * 4U;
        if (!(m > 0.0F) || base_scale <= 0.0F) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            continue;
        }
        const float sc = base_scale * m;
        const float* x = a.logits + static_cast<Sz>(c) * 4U;
        const float* y = a.targets + static_cast<Sz>(c) * 4U;
        const float p0 = 1.0F / (1.0F + expf(-x[0]));
        const float p1 = 1.0F / (1.0F + expf(-x[1]));
        const float p2 = 1.0F / (1.0F + expf(-x[2]));
        dst[0] = sc * (p0 - y[0]);
        dst[1] = sc * (p1 - y[1]);
        dst[2] = sc * (p2 - y[2]);
        const float diff3 = x[3] - y[3];
        const float g3 = (fabsf(diff3) > 1.0F) ? copysignf(1.0F, diff3) : diff3;
        dst[3] = sc * g3;
    }
}

// Multi-CTA exact active-row counter for ReadingTarget opp [B*3, 8] and tile [B*34, 3] heads.
__global__ void __launch_bounds__(256, 4) v72_reading_count_active_kernel(
    const float* __restrict__ opp_targets,
    int opp_rows,
    const float* __restrict__ tile_targets,
    int tile_rows,
    int* __restrict__ out2
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int idx0 = static_cast<int>(blockIdx.x) * 256 + tid;
    int loc_opp = 0;
    if (opp_targets != nullptr) {
        for (int r = idx0; r < opp_rows; r += stride) {
            if (opp_targets[static_cast<Sz>(r) * 8U] >= 0.0F) {
                ++loc_opp;
            }
        }
    }
    int loc_tile = 0;
    if (tile_targets != nullptr) {
        for (int r = idx0; r < tile_rows; r += stride) {
            if (tile_targets[static_cast<Sz>(r) * 3U + 1U] >= 0.0F) {
                ++loc_tile;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_opp += __shfl_down_sync(0xFFFFFFFFU, loc_opp, off);
        loc_tile += __shfl_down_sync(0xFFFFFFFFU, loc_tile, off);
    }
    __shared__ int s_red[2][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_red[0][w] = loc_opp;
        s_red[1][w] = loc_tile;
    }
    __syncthreads();
    if (tid == 0) {
        const int tot_opp = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + s_red[0][4] +
            s_red[0][5] + s_red[0][6] + s_red[0][7];
        const int tot_tile = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + s_red[1][4] +
            s_red[1][5] + s_red[1][6] + s_red[1][7];
        if (tot_opp > 0) {
            atomicAdd(out2 + 0, tot_opp);
        }
        if (tot_tile > 0) {
            atomicAdd(out2 + 1, tot_tile);
        }
    }
}

// ReadingTarget Opp-Seat [B, 3, 8] loss backward (exact rl_loss.py:1138-1178 & 1210-1220 parity):
//   ch 0: tenpai BCE (w=1.0), ch 1..4: 4-class shanten CE (w=0.25), ch 5: dama-tenpai BCE (w=1.0),
//   ch 6: opp_dora Huber(0.25) (w=2.0), ch 7: opp_live_w Huber(0.25) (w=2.0), scaled by 1/8.
struct ReadingOppLossBwdArgs {
    const float* logits = nullptr;  // [B*3, 8]
    const float* targets = nullptr;  // [B*3, 8] (tgt[0] < 0 => masked inactive)
    float* d_logits_out = nullptr;  // [B*3, 8]
    const int* n_act_dev = nullptr;  // optional device active row count for multi-CTA launch
    int total_rows = 0;  // B * 3
    float weight = 0.0F;
};

__global__ void __launch_bounds__(128, 6) v72_reading_opp_loss_bwd_kernel(ReadingOppLossBwdArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    int n_act = 0;
    if (a.n_act_dev != nullptr) {
        n_act = *a.n_act_dev;
    } else {
        int loc_act = 0;
        for (int r = tid; r < a.total_rows; r += 128) {
            if (a.targets[static_cast<Sz>(r) * 8U] >= 0.0F) {
                ++loc_act;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_act += __shfl_down_sync(0xFFFFFFFFU, loc_act, off);
        }
        __shared__ int s_act[4];
        if ((tid & 31) == 0) {
            s_act[tid >> 5] = loc_act;
        }
        __syncthreads();
        if (tid == 0) {
            s_act[0] = s_act[0] + s_act[1] + s_act[2] + s_act[3];
        }
        __syncthreads();
        n_act = s_act[0];
    }
    const float scale =
        (n_act > 0 && a.weight > 0.0F) ? (a.weight / (8.0F * static_cast<float>(n_act))) : 0.0F;

    constexpr float kDelta = 0.25F;
    const int stride = static_cast<int>(gridDim.x) * 128;
    for (int r = static_cast<int>(blockIdx.x) * 128 + tid; r < a.total_rows; r += stride) {
        float* dst = a.d_logits_out + static_cast<Sz>(r) * 8U;
        const float* y = a.targets + static_cast<Sz>(r) * 8U;
        if (!(y[0] >= 0.0F) || scale <= 0.0F) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                dst[c] = 0.0F;
            }
            continue;
        }
        const float* x = a.logits + static_cast<Sz>(r) * 8U;
        const float p0 = 1.0F / (1.0F + expf(-x[0]));
        dst[0] = scale * (p0 - y[0]);

        const float ysum = y[1] + y[2] + y[3] + y[4];
        if (ysum > 0.5F) {
            const float inv_y = 1.0F / ysum;
            const float mx = fmaxf(fmaxf(x[1], x[2]), fmaxf(x[3], x[4]));
            const float e0 = expf(x[1] - mx);
            const float e1 = expf(x[2] - mx);
            const float e2 = expf(x[3] - mx);
            const float e3 = expf(x[4] - mx);
            const float inv_e = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
            const float sc_sh = 0.25F * scale;
            dst[1] = sc_sh * (e0 * inv_e - y[1] * inv_y);
            dst[2] = sc_sh * (e1 * inv_e - y[2] * inv_y);
            dst[3] = sc_sh * (e2 * inv_e - y[3] * inv_y);
            dst[4] = sc_sh * (e3 * inv_e - y[4] * inv_y);
        } else {
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            dst[4] = 0.0F;
        }

        const float p5 = 1.0F / (1.0F + expf(-x[5]));
        dst[5] = scale * (p5 - y[5]);

        const float d6 = x[6] - y[6];
        dst[6] = 2.0F * scale * ((fabsf(d6) > kDelta) ? copysignf(kDelta, d6) : d6);
        const float d7 = x[7] - y[7];
        dst[7] = 2.0F * scale * ((fabsf(d7) > kDelta) ? copysignf(kDelta, d7) : d7);
    }
}

// ReadingTarget Tile-Dpts [B, 34, 3] loss backward (exact rl_loss.py:1180-1220 parity):
//   ch 0: danger-weighted max_dora_wait Huber(0.25) (w=4.0, 4x when danger),
//   ch 1: any_rii_wait BCE(pos_weight=4.0) (w=0.5),
//   ch 2: any_dama_wait BCE(pos_weight=4.0) (w=0.5), scaled by 1/8.
struct ReadingTileLossBwdArgs {
    const float* logits = nullptr;  // [B*34, 3]
    const float* targets = nullptr;  // [B*34, 3] (tgt[1] < 0 => masked inactive)
    float* d_logits_out = nullptr;  // [B*34, 3]
    const int* n_act_dev = nullptr;  // optional device active row count for multi-CTA launch
    int total_rows = 0;  // B * 34
    float weight = 0.0F;
};

__global__ void __launch_bounds__(256, 4) v72_reading_tile_loss_bwd_kernel(
    ReadingTileLossBwdArgs a
) {
    const int tid = static_cast<int>(threadIdx.x);
    int n_act = 0;
    if (a.n_act_dev != nullptr) {
        n_act = *a.n_act_dev;
    } else {
        int loc_act = 0;
        for (int r = tid; r < a.total_rows; r += 256) {
            if (a.targets[static_cast<Sz>(r) * 3U + 1U] >= 0.0F) {
                ++loc_act;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_act += __shfl_down_sync(0xFFFFFFFFU, loc_act, off);
        }
        __shared__ int s_act[8];
        if ((tid & 31) == 0) {
            s_act[tid >> 5] = loc_act;
        }
        __syncthreads();
        if (tid == 0) {
            s_act[0] = s_act[0] + s_act[1] + s_act[2] + s_act[3] + s_act[4] + s_act[5] + s_act[6] +
                s_act[7];
        }
        __syncthreads();
        n_act = s_act[0];
    }
    const float scale =
        (n_act > 0 && a.weight > 0.0F) ? (a.weight / (8.0F * static_cast<float>(n_act))) : 0.0F;

    constexpr float kDelta = 0.25F;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int r = static_cast<int>(blockIdx.x) * 256 + tid; r < a.total_rows; r += stride) {
        float* dst = a.d_logits_out + static_cast<Sz>(r) * 3U;
        const float* y = a.targets + static_cast<Sz>(r) * 3U;
        if (!(y[1] >= 0.0F) || scale <= 0.0F) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            continue;
        }
        const float* x = a.logits + static_cast<Sz>(r) * 3U;
        const float w_dpts = (y[1] > 0.5F || y[2] > 0.5F) ? 4.0F : 1.0F;
        const float d0 = x[0] - y[0];
        dst[0] = 4.0F * w_dpts * scale * ((fabsf(d0) > kDelta) ? copysignf(kDelta, d0) : d0);
        const float p1 = 1.0F / (1.0F + expf(-x[1]));
        dst[1] = 0.5F * scale * (p1 * (1.0F + 3.0F * y[1]) - 4.0F * y[1]);
        const float p2 = 1.0F / (1.0F + expf(-x[2]));
        dst[2] = 0.5F * scale * (p2 * (1.0F + 3.0F * y[2]) - 4.0F * y[2]);
    }
}

struct DecodedDescFusedBwd {
    std::uint32_t scal_mask;
    std::uint32_t uniq_face_pack;
    std::uint32_t uniq_n_pack;
    std::uint32_t uniq_red_mask;
    std::int8_t kind;
    std::int8_t src;
    std::int8_t pri;
    std::int8_t chi_geom;
    std::uint8_t flags;  // bit 0: src_ok, bit 1: pri_ok
    std::uint8_t uniq_cnt;
    std::uint8_t pad0;
    std::uint8_t pad1;
};

static_assert(sizeof(DecodedDescFusedBwd) == 24U, "compact 24B descriptor");

__device__ __forceinline__ int unpack_s8_u32_bwd(
    std::uint32_t word,
    unsigned int byte_idx
) noexcept {
    return static_cast<int>(
        static_cast<std::int8_t>(static_cast<std::uint8_t>((word >> (byte_idx * 8U)) & 0xFFU))
    );
}

__device__ __forceinline__ uint4 load_desc16_bwd(const std::int8_t* row) noexcept {
    if ((reinterpret_cast<std::uintptr_t>(row) & 15U) == 0U) {
        return __ldg(reinterpret_cast<const uint4*>(row));
    }
    auto pack4 = [](const std::int8_t* p) -> std::uint32_t {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[0])) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[1])) << 8U) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[2])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[3])) << 24U);
    };
    return make_uint4(pack4(row), pack4(row + 4), pack4(row + 8), pack4(row + 12));
}

__device__ __forceinline__ void red_global_add_v4_f32_bwd(
    float* addr,
    float a,
    float b,
    float c,
    float d
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};\n" ::"l"(addr),
                 "f"(a),
                 "f"(b),
                 "f"(c),
                 "f"(d)
                 : "memory");
#else
    atomicAdd(addr + 0, a);
    atomicAdd(addr + 1, b);
    atomicAdd(addr + 2, c);
    atomicAdd(addr + 3, d);
#endif
}

__device__ __forceinline__ DecodedDescFusedBwd
decode_desc_fused_bwd(const std::int8_t* row) noexcept {
    const uint4 q = load_desc16_bwd(row);
    DecodedDescFusedBwd d{};
    const int kr = unpack_s8_u32_bwd(q.x, 1U);
    const int kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    const int src = unpack_s8_u32_bwd(q.x, 2U);
    const bool src_ok = (src >= 0 && src < kV72SeatTokens);
    const int pri = unpack_s8_u32_bwd(q.x, 3U);
    const bool pri_ok = (pri >= 0 && pri < kV72TileFaces);
    d.kind = static_cast<std::int8_t>(kind);
    d.src = src_ok ? static_cast<std::int8_t>(src) : static_cast<std::int8_t>(-1);
    d.pri = pri_ok ? static_cast<std::int8_t>(pri) : static_cast<std::int8_t>(-1);
    d.flags = static_cast<std::uint8_t>((src_ok ? 1U : 0U) | (pri_ok ? 2U : 0U));

    const int rf0 = unpack_s8_u32_bwd(q.y, 3U);
    const int rf1 = unpack_s8_u32_bwd(q.z, 0U);
    const int rf2 = unpack_s8_u32_bwd(q.z, 1U);
    const int rf3 = unpack_s8_u32_bwd(q.z, 2U);
    const int rr0 = unpack_s8_u32_bwd(q.z, 3U);
    const int rr1 = unpack_s8_u32_bwd(q.w, 0U);
    const int rr2 = unpack_s8_u32_bwd(q.w, 1U);
    const int rr3 = unpack_s8_u32_bwd(q.w, 2U);

    int chi_geom = -1;
    if (kind == 4 && pri_ok) {
        if (rf0 >= 0 && rf0 < kV72TileFaces && rf1 >= 0 && rf1 < kV72TileFaces) {
            const int lo_r = (rf0 < rf1) ? rf0 : rf1;
            const int hi_r = (rf0 > rf1) ? rf0 : rf1;
            if (lo_r == pri + 1 && hi_r == pri + 2) {
                chi_geom = 0;
            } else if (lo_r == pri - 1 && hi_r == pri + 1) {
                chi_geom = 1;
            } else if (lo_r == pri - 2 && hi_r == pri - 1) {
                chi_geom = 2;
            }
        }
    }
    d.chi_geom = static_cast<std::int8_t>(chi_geom);

    std::uint32_t sm = ((pri_ok && unpack_s8_u32_bwd(q.y, 0U) > 0) ? 1U : 0U) |
        ((unpack_s8_u32_bwd(q.y, 1U) > 0) ? 2U : 0U) |
        ((unpack_s8_u32_bwd(q.y, 2U) > 0) ? 4U : 0U) |
        ((unpack_s8_u32_bwd(q.w, 3U) > 0) ? 8U : 0U) | (src_ok ? 16U : 0U) | (pri_ok ? 32U : 0U);

    std::uint32_t rem_pack = 0xFFFFFFFFU;
    std::uint32_t rred_mask = 0U;
    auto push_rem = [&](unsigned int ju, int rf, int rr) {
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<std::uint32_t>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (rr > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    };
    push_rem(0U, rf0, rr0);
    push_rem(1U, rf1, rr1);
    push_rem(2U, rf2, rr2);
    push_rem(3U, rf3, rr3);
    d.scal_mask = sm;

    int uc = 0;
    std::uint32_t uf_pack = 0U;
    std::uint32_t un_pack = 0U;
    std::uint32_t ur_mask = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t f = (rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
        if (f == 0xFFU) {
            continue;
        }
        bool seen = false;
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                seen = true;
            }
        }
        if (seen) {
            continue;
        }
        std::uint32_t cnt = 0U;
        std::uint32_t has_r = 0U;
#pragma unroll
        for (int j = i; j < 4; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                ++cnt;
                has_r |= ((rred_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
        const unsigned int ucu = static_cast<unsigned int>(uc);
        uf_pack |= (f << (ucu * 8U));
        un_pack |= (((cnt > 4U ? 4U : cnt) - 1U) << (ucu * 2U));
        ur_mask |= (has_r << ucu);
        ++uc;
    }
    d.uniq_cnt = static_cast<std::uint8_t>(uc);
    d.uniq_face_pack = uf_pack;
    d.uniq_n_pack = un_pack;
    d.uniq_red_mask = ur_mask;
    return d;
}

__device__ __forceinline__ float dsilu_fast_bwd(float x) noexcept {
    const float s = __frcp_rn(1.0F + __expf(-x));
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ std::uint32_t pack_f2_bf16_bwd(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&h);
}

struct EditScorerBwdFusedBf16Args {
    int batch = 0;
    int width = 0;
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const Bf16* h_pre = nullptr;
    const Bf16* d_h_act = nullptr;
    Bf16* d_tile_prim_bf16_out = nullptr;
    Bf16* d_tile_edit_bf16_out = nullptr;
    Bf16* d_seat_proj_bf16_out = nullptr;
    Bf16* d_glob_proj_bf16_out = nullptr;
    Bf16* d_hero_seat_proj_bf16_out = nullptr;
    float* d_kind_emb_f32_io = nullptr;
    float* d_scal_emb_f32_io = nullptr;
    float* d_null_prim_f32_io = nullptr;
    float* d_null_seat_f32_io = nullptr;
    float* d_edit_cnt_emb_f32_io = nullptr;
    float* d_edit_red_emb_f32_io = nullptr;
    float* d_chi_geom_emb_f32_io = nullptr;
    float* d_w_cand_feat_f32_io = nullptr;
    const Bf16* cand_feat_bf16 = nullptr;
    float* d_b_scorer_f32_io = nullptr;
};

[[nodiscard]] bool al16_bwd(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

__device__ __forceinline__ uint4 pack_f8_bf16_bwd(const float* src) noexcept {
    const float4 lo = *reinterpret_cast<const float4*>(src);
    const float4 hi = *reinterpret_cast<const float4*>(src + 4);
    return make_uint4(
        pack_f2_bf16_bwd(lo.x, lo.y),
        pack_f2_bf16_bwd(lo.z, lo.w),
        pack_f2_bf16_bwd(hi.x, hi.y),
        pack_f2_bf16_bwd(hi.z, hi.w)
    );
}

__device__ __forceinline__ std::uint64_t warp_or_u64_bwd(std::uint64_t v) noexcept {
    std::uint32_t lo = static_cast<std::uint32_t>(v);
    std::uint32_t hi = static_cast<std::uint32_t>(v >> 32U);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo |= __shfl_xor_sync(0xFFFFFFFFU, lo, off);
        hi |= __shfl_xor_sync(0xFFFFFFFFU, hi, off);
    }
    return (static_cast<std::uint64_t>(hi) << 32U) | static_cast<std::uint64_t>(lo);
}

// GH200-isolated 4-warp (128-thread) cooperative uint4 EditScorer backward -> direct BF16 outputs.
//   - kFaceSlots = 28 guarantees 100% single-pass for every 14-tile Riichi Mahjong hand (<=14 tp +
//     <=14 te = 28 active faces; exact overflow passes for arbitrary synthetic descriptors >28),
//   - Register-resident dw_cf[16] + 7 scalar accumulators eliminate 11.5 KiB SMEM & 32 SMEM ops/
//     cand, shrinking total SMEM to 37.0 KiB -> 6 CTAs/SM (24 warps/SM) on Hopper 228 KiB carveout,
//   - Phase-1 decoded descriptor cache s_desc_cache[32] eliminates Phase-2 desc_i8 re-decoding,
//   - Hopper fire-and-forget red.global.v4.f32.add epilogue cuts global atomic traffic 4x (STACK: 0).
__global__ void __launch_bounds__(128, 4) v72_edit_scorer_bwd_fused_bf16_kernel(
    EditScorerBwdFusedBf16Args a
) {
    constexpr int kTblRows = 31;  // 0..12 kind, 13..26 scal, 27..30 edit_cnt
    constexpr int kFaceSlots = 28;
    constexpr int kDescCacheMax = 32;
    alignas(16) __shared__ float s_tbl[kTblRows][128];
    alignas(16) __shared__ float s_face[kFaceSlots][128];
    alignas(16) __shared__ float s_sp[kV72SeatTokens][128];
    alignas(16) __shared__ float s_dp_tile[8][128];
    alignas(16) __shared__ float s_cf_tile[8][kV73CandFeatCols];
    __shared__ DecodedDescFusedBwd s_desc_cache[kDescCacheMax];
    __shared__ std::uint64_t s_w_tp[4];
    __shared__ std::uint64_t s_w_te[4];
    __shared__ std::uint32_t s_w_sp[4];
    __shared__ std::uint64_t s_tp_mask;
    __shared__ std::uint64_t s_te_mask;
    __shared__ std::uint32_t s_sp_mask;
    __shared__ int s_n_active;
    __shared__ std::int8_t s_active_tag[kV72TileFaces * 2];
    __shared__ std::int8_t s_tp_slot[kV72TileFaces];
    __shared__ std::int8_t s_te_slot[kV72TileFaces];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + tid;
    const int col_u4 = col_base + hl * 8;
    const bool col_ok = (col < a.width);
    const bool u4_ok = (col_u4 < a.width);
    const bool has_cf = (a.d_w_cand_feat_f32_io != nullptr && a.cand_feat_bf16 != nullptr);

#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][tid] = 0.0F;
    }

    float dw_cf[kV73CandFeatCols]{};
    float d_null_prim = 0.0F;
    float d_null_seat = 0.0F;
    float d_edit_red = 0.0F;
    float d_b_scorer = 0.0F;
    float d_cg0 = 0.0F;
    float d_cg1 = 0.0F;
    float d_cg2 = 0.0F;

    const Sz w = static_cast<Sz>(a.width);
    const int stride_b = static_cast<int>(gridDim.x);
    const uint4 zero_u4 = make_uint4(0U, 0U, 0U, 0U);

    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += stride_b) {
        const Sz bu = static_cast<Sz>(b);
        const int lc = static_cast<int>(a.legal_count[b]);
        Bf16* dtp_b = a.d_tile_prim_bf16_out + bu * static_cast<Sz>(kV72TileFaces) * w + col_u4;
        Bf16* dte_b = a.d_tile_edit_bf16_out + bu * static_cast<Sz>(kV72TileFaces) * w + col_u4;
        Bf16* dsp_b = a.d_seat_proj_bf16_out + bu * static_cast<Sz>(kV72SeatTokens) * w + col_u4;
        Bf16* dgp_b = a.d_glob_proj_bf16_out + bu * w + col_u4;
        Bf16* dhsp_b = (a.d_hero_seat_proj_bf16_out != nullptr)
            ? (a.d_hero_seat_proj_bf16_out + bu * w + col_u4)
            : nullptr;

        if (lc <= 0) {
            if (u4_ok) {
                for (int f = hw; f < kV72TileFaces; f += 8) {
                    *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) = zero_u4;
                }
                for (int f = hw; f < kV72TileFaces; f += 8) {
                    *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) = zero_u4;
                }
                if (hw < kV72SeatTokens) {
                    *reinterpret_cast<uint4*>(dsp_b + static_cast<Sz>(hw) * w) = zero_u4;
                } else if (hw == kV72SeatTokens) {
                    *reinterpret_cast<uint4*>(dgp_b) = zero_u4;
                } else if (hw == kV72SeatTokens + 1 && dhsp_b != nullptr) {
                    *reinterpret_cast<uint4*>(dhsp_b) = zero_u4;
                }
            }
            continue;
        }

        const Sz off = static_cast<Sz>(a.offsets[b]);
        const bool use_cached_desc = (lc <= kDescCacheMax);

        // Phase 1: cooperative parallel active-face discovery (+ cache decoded descs for lc <= 32).
        std::uint64_t l_tp = 0ULL;
        std::uint64_t l_te = 0ULL;
        std::uint32_t l_sp = 0U;
        for (int k = tid; k < lc; k += 128) {
            const DecodedDescFusedBwd d =
                decode_desc_fused_bwd(a.desc_i8 + (off + static_cast<Sz>(k)) * kV72ActionDescWidth);
            if (use_cached_desc) {
                s_desc_cache[k] = d;
            }
            if ((d.flags & 2U) != 0U) {
                l_tp |= (1ULL << static_cast<unsigned int>(d.pri));
            }
            if ((d.flags & 1U) != 0U) {
                l_sp |= (1U << static_cast<unsigned int>(d.src));
            }
            const int uc = static_cast<int>(d.uniq_cnt);
            for (int u = 0; u < uc; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const unsigned int f = (d.uniq_face_pack >> (uu * 8U)) & 0xFFU;
                l_te |= (1ULL << f);
            }
        }
        l_tp = warp_or_u64_bwd(l_tp);
        l_te = warp_or_u64_bwd(l_te);
#pragma unroll
        for (int s_off = 16; s_off > 0; s_off >>= 1) {
            l_sp |= __shfl_xor_sync(0xFFFFFFFFU, l_sp, s_off);
        }
        if (lane == 0) {
            s_w_tp[warp] = l_tp;
            s_w_te[warp] = l_te;
            s_w_sp[warp] = l_sp;
        }
        __syncthreads();
        if (tid == 0) {
            const std::uint64_t tp_m = s_w_tp[0] | s_w_tp[1] | s_w_tp[2] | s_w_tp[3];
            const std::uint64_t te_m = s_w_te[0] | s_w_te[1] | s_w_te[2] | s_w_te[3];
            const std::uint32_t sp_m = s_w_sp[0] | s_w_sp[1] | s_w_sp[2] | s_w_sp[3];
            s_tp_mask = tp_m;
            s_te_mask = te_m;
            s_sp_mask = sp_m;
            int n_act = 0;
            std::uint64_t tmp = tp_m;
            while (tmp != 0ULL) {
                const int f = __ffsll(static_cast<long long>(tmp)) - 1;
                tmp &= (tmp - 1ULL);
                s_active_tag[n_act++] = static_cast<std::int8_t>(f);
            }
            tmp = te_m;
            while (tmp != 0ULL) {
                const int f = __ffsll(static_cast<long long>(tmp)) - 1;
                tmp &= (tmp - 1ULL);
                s_active_tag[n_act++] = static_cast<std::int8_t>(kV72TileFaces + f);
            }
            s_n_active = n_act;
        }
        __syncthreads();

        const std::uint64_t tp_mask = s_tp_mask;
        const std::uint64_t te_mask = s_te_mask;
        const std::uint32_t sp_mask = s_sp_mask;
        const int n_active = s_n_active;

        // Phase 2: 1 pass for all hands with <= 28 active (tp + te) faces; exact overflow passes
        // handle arbitrary synthetic descriptors up to all 68 faces without spilling SMEM.
        for (int pass = 0; pass == 0 || pass * kFaceSlots < n_active; ++pass) {
            const int p_start = pass * kFaceSlots;
            const int p_rem = n_active - p_start;
            const int p_cnt = (p_rem <= 0) ? 0 : ((p_rem < kFaceSlots) ? p_rem : kFaceSlots);

            if (tid < kV72TileFaces) {
                s_tp_slot[tid] = static_cast<std::int8_t>(-1);
                s_te_slot[tid] = static_cast<std::int8_t>(-1);
            }
            __syncthreads();
            if (tid < p_cnt) {
                const int tag = static_cast<int>(s_active_tag[p_start + tid]);
                if (tag < kV72TileFaces) {
                    s_tp_slot[tag] = static_cast<std::int8_t>(tid);
                } else {
                    s_te_slot[tag - kV72TileFaces] = static_cast<std::int8_t>(tid);
                }
            }
            for (int sl = 0; sl < p_cnt; ++sl) {
                s_face[sl][tid] = 0.0F;
            }
            float dg = 0.0F;
            if (pass == 0) {
#pragma unroll
                for (int s = 0; s < kV72SeatTokens; ++s) {
                    if (((sp_mask >> static_cast<unsigned int>(s)) & 1U) != 0U) {
                        s_sp[s][tid] = 0.0F;
                    }
                }
            }
            __syncthreads();

            for (int k_base = 0; k_base < lc; k_base += 8) {
                const int k_tile_n = ((lc - k_base) < 8) ? (lc - k_base) : 8;
                if (!use_cached_desc && tid < k_tile_n) {
                    const Sz crow_d = off + static_cast<Sz>(k_base + tid);
                    s_desc_cache[tid] =
                        decode_desc_fused_bwd(a.desc_i8 + crow_d * kV72ActionDescWidth);
                }
                if (pass == 0 && has_cf && tid < k_tile_n * 2) {
                    const int cj = tid >> 1;
                    const int ch = tid & 1;
                    const Sz crow_cf = off + static_cast<Sz>(k_base + cj);
                    const uint4 cfu = __ldg(
                        reinterpret_cast<const uint4*>(
                            a.cand_feat_bf16 + crow_cf * static_cast<Sz>(kV73CandFeatCols) + ch * 8
                        )
                    );
                    const float2 f0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.x));
                    const float2 f1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.y));
                    const float2 f2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.z));
                    const float2 f3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cfu.w));
                    *reinterpret_cast<float4*>(&s_cf_tile[cj][ch * 8]) =
                        make_float4(f0.x, f0.y, f1.x, f1.y);
                    *reinterpret_cast<float4*>(&s_cf_tile[cj][ch * 8 + 4]) =
                        make_float4(f2.x, f2.y, f3.x, f3.y);
                }
                if (hw < k_tile_n && u4_ok) {
                    const Sz crow = off + static_cast<Sz>(k_base + hw);
                    const uint4 pre_u =
                        __ldg(reinterpret_cast<const uint4*>(a.h_pre + crow * w + col_u4));
                    const uint4 da_u =
                        __ldg(reinterpret_cast<const uint4*>(a.d_h_act + crow * w + col_u4));
                    const float2 p0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.x));
                    const float2 p1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.y));
                    const float2 p2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.z));
                    const float2 p3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_u.w));
                    const float2 a0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.x));
                    const float2 a1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.y));
                    const float2 a2 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.z));
                    const float2 a3 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_u.w));
                    *reinterpret_cast<float4*>(&s_dp_tile[hw][hl * 8]) = make_float4(
                        a0.x * dsilu_fast_bwd(p0.x),
                        a0.y * dsilu_fast_bwd(p0.y),
                        a1.x * dsilu_fast_bwd(p1.x),
                        a1.y * dsilu_fast_bwd(p1.y)
                    );
                    *reinterpret_cast<float4*>(&s_dp_tile[hw][hl * 8 + 4]) = make_float4(
                        a2.x * dsilu_fast_bwd(p2.x),
                        a2.y * dsilu_fast_bwd(p2.y),
                        a3.x * dsilu_fast_bwd(p3.x),
                        a3.y * dsilu_fast_bwd(p3.y)
                    );
                }
                __syncthreads();

                if (col_ok) {
                    for (int j = 0; j < k_tile_n; ++j) {
                        const DecodedDescFusedBwd d =
                            s_desc_cache[use_cached_desc ? (k_base + j) : j];
                        const float dp = s_dp_tile[j][tid];
                        const bool pri_ok = ((d.flags & 2U) != 0U);
                        const bool src_ok = ((d.flags & 1U) != 0U);
                        if (pri_ok) {
                            const int sl = static_cast<int>(s_tp_slot[static_cast<int>(d.pri)]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                        } else if (pass == 0) {
                            d_null_prim += dp;
                        }
                        const int uc = static_cast<int>(d.uniq_cnt);
                        for (int u = 0; u < uc; ++u) {
                            const unsigned int uu = static_cast<unsigned int>(u);
                            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                            const int sl = static_cast<int>(s_te_slot[f]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                            if (pass == 0) {
                                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                                s_tbl[27 + cn][tid] += dp;
                                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                                    d_edit_red += dp;
                                }
                            }
                        }
                        if (pass == 0) {
                            dg += dp;
                            if (src_ok) {
                                s_sp[static_cast<int>(d.src)][tid] += dp;
                            } else {
                                d_null_seat += dp;
                            }
                            s_tbl[static_cast<int>(d.kind)][tid] += dp;
                            std::uint32_t mask = d.scal_mask;
                            while (mask != 0U) {
                                const int bit = __ffs(static_cast<int>(mask)) - 1;
                                mask &= (mask - 1U);
                                s_tbl[13 + bit][tid] += dp;
                            }
                            if (a.d_chi_geom_emb_f32_io != nullptr && d.chi_geom >= 0) {
                                if (d.chi_geom == 0) {
                                    d_cg0 += dp;
                                } else if (d.chi_geom == 1) {
                                    d_cg1 += dp;
                                } else {
                                    d_cg2 += dp;
                                }
                            }
                            if (has_cf) {
#pragma unroll
                                for (int f = 0; f < kV73CandFeatCols; ++f) {
                                    dw_cf[f] = fmaf(dp, s_cf_tile[j][f], dw_cf[f]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Phase 3: vectorized 128-bit uint4 BF16 stores (contiguous zero-u4 on untouched rows).
            if (pass == 0) {
                if (col_ok) {
                    d_b_scorer += dg;
                    s_dp_tile[0][tid] = dg;
                }
                __syncthreads();
                if (u4_ok) {
                    if (hw < kV72SeatTokens) {
                        const uint4 val = (((sp_mask >> static_cast<unsigned int>(hw)) & 1U) != 0U)
                            ? pack_f8_bf16_bwd(&s_sp[hw][hl * 8])
                            : zero_u4;
                        *reinterpret_cast<uint4*>(dsp_b + static_cast<Sz>(hw) * w) = val;
                    } else if (hw == kV72SeatTokens) {
                        *reinterpret_cast<uint4*>(dgp_b) = pack_f8_bf16_bwd(&s_dp_tile[0][hl * 8]);
                    } else if (hw == kV72SeatTokens + 1 && dhsp_b != nullptr) {
                        *reinterpret_cast<uint4*>(dhsp_b) = pack_f8_bf16_bwd(&s_dp_tile[0][hl * 8]);
                    }
                    for (int f = hw; f < kV72TileFaces; f += 8) {
                        const int sl = static_cast<int>(s_tp_slot[f]);
                        if (sl >= 0) {
                            *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) =
                                pack_f8_bf16_bwd(&s_face[sl][hl * 8]);
                        } else if (((tp_mask >> static_cast<unsigned int>(f)) & 1ULL) == 0ULL) {
                            *reinterpret_cast<uint4*>(dtp_b + static_cast<Sz>(f) * w) = zero_u4;
                        }
                    }
                    for (int f = hw; f < kV72TileFaces; f += 8) {
                        const int sl = static_cast<int>(s_te_slot[f]);
                        if (sl >= 0) {
                            *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) =
                                pack_f8_bf16_bwd(&s_face[sl][hl * 8]);
                        } else if (((te_mask >> static_cast<unsigned int>(f)) & 1ULL) == 0ULL) {
                            *reinterpret_cast<uint4*>(dte_b + static_cast<Sz>(f) * w) = zero_u4;
                        }
                    }
                }
            } else if (u4_ok) {
                for (int i = hw; i < p_cnt; i += 8) {
                    const int tag = static_cast<int>(s_active_tag[p_start + i]);
                    Bf16* dst = (tag < kV72TileFaces)
                        ? (dtp_b + static_cast<Sz>(tag) * w)
                        : (dte_b + static_cast<Sz>(tag - kV72TileFaces) * w);
                    *reinterpret_cast<uint4*>(dst) = pack_f8_bf16_bwd(&s_face[i][hl * 8]);
                }
            }
            __syncthreads();
        }
    }

    // Stage 7 register accumulators into free s_dp_tile[0..6] for coalesced 128-bit red.v4.f32!
    s_dp_tile[0][tid] = col_ok ? d_null_prim : 0.0F;
    s_dp_tile[1][tid] = col_ok ? d_null_seat : 0.0F;
    s_dp_tile[2][tid] = col_ok ? d_edit_red : 0.0F;
    s_dp_tile[3][tid] = col_ok ? d_b_scorer : 0.0F;
    s_dp_tile[4][tid] = col_ok ? d_cg0 : 0.0F;
    s_dp_tile[5][tid] = col_ok ? d_cg1 : 0.0F;
    s_dp_tile[6][tid] = col_ok ? d_cg2 : 0.0F;
    __syncthreads();

    if (tid < 32 && (col_base + tid * 4 + 3) < a.width) {
        const int c4 = col_base + tid * 4;
        auto flush_v4 = [&](float* dst, const float* row_s) {
            if (dst != nullptr) {
                const float4 t = *reinterpret_cast<const float4*>(row_s + tid * 4);
                if (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F) {
                    red_global_add_v4_f32_bwd(dst + c4, t.x, t.y, t.z, t.w);
                }
            }
        };
        if (a.d_kind_emb_f32_io != nullptr) {
            for (int k = 0; k < kV72ActionKindCount; ++k) {
                flush_v4(a.d_kind_emb_f32_io + static_cast<Sz>(k) * w, s_tbl[k]);
            }
        }
        if (a.d_scal_emb_f32_io != nullptr) {
            for (int s = 0; s < kV72ScalarFlagCount; ++s) {
                flush_v4(a.d_scal_emb_f32_io + static_cast<Sz>(s) * w, s_tbl[13 + s]);
            }
        }
        flush_v4(a.d_null_prim_f32_io, s_dp_tile[0]);
        flush_v4(a.d_null_seat_f32_io, s_dp_tile[1]);
        if (a.d_edit_cnt_emb_f32_io != nullptr) {
            for (int c = 0; c < kV72EditCountBuckets; ++c) {
                flush_v4(a.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w, s_tbl[27 + c]);
            }
        }
        flush_v4(a.d_edit_red_emb_f32_io, s_dp_tile[2]);
        flush_v4(a.d_b_scorer_f32_io, s_dp_tile[3]);
        if (a.d_chi_geom_emb_f32_io != nullptr) {
            flush_v4(a.d_chi_geom_emb_f32_io + 0U * w, s_dp_tile[4]);
            flush_v4(a.d_chi_geom_emb_f32_io + 1U * w, s_dp_tile[5]);
            flush_v4(a.d_chi_geom_emb_f32_io + 2U * w, s_dp_tile[6]);
        }
    }
    if (has_cf && col_ok) {
        float* dst_cf =
            a.d_w_cand_feat_f32_io + static_cast<Sz>(col) * static_cast<Sz>(kV73CandFeatCols);
        auto flush_cf4 = [&](int f0, float x0, float x1, float x2, float x3) {
            if (x0 != 0.0F || x1 != 0.0F || x2 != 0.0F || x3 != 0.0F) {
                red_global_add_v4_f32_bwd(dst_cf + f0, x0, x1, x2, x3);
            }
        };
        flush_cf4(0, dw_cf[0], dw_cf[1], dw_cf[2], dw_cf[3]);
        flush_cf4(4, dw_cf[4], dw_cf[5], dw_cf[6], dw_cf[7]);
        flush_cf4(8, dw_cf[8], dw_cf[9], dw_cf[10], dw_cf[11]);
        flush_cf4(12, dw_cf[12], dw_cf[13], dw_cf[14], dw_cf[15]);
    }
}

void ensure_edit_scorer_fused_smem_carveout(int dev, cudaStream_t stream) noexcept {
    if (dev < 0 || dev >= 64) {
        return;
    }
    static std::atomic<std::uint64_t> done_mask{0ULL};
    const std::uint64_t bit = 1ULL << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (stream != nullptr && cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    if (cudaFuncSetAttribute(
            reinterpret_cast<const void*>(v72_edit_scorer_bwd_fused_bf16_kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        ) == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    } else {
        (void)cudaGetLastError();
    }
}

struct SmallOutProjBwdArgs {
    const float* dy_f32 = nullptr;  // [M, kN]
    const Bf16* x_bf16 = nullptr;  // [M, W]
    const Bf16* w_bf16 = nullptr;  // [kN, W]
    Bf16* dx_bf16_io = nullptr;  // [M, W]
    float* dw_f32_io = nullptr;  // [kN, W]
    float* db_f32_io = nullptr;  // optional [kN]
    int rows = 0;
    int width = 0;
    bool accum_dx = false;
};

template <int kVec>
__device__ __forceinline__ void load_bf16_vec_bwd(const Bf16* src, float* out) noexcept {
    if constexpr (kVec == 8) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    } else if constexpr (kVec == 4) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const std::uint32_t u = __ldg(reinterpret_cast<const std::uint32_t*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        out[0] = f0.x;
        out[1] = f0.y;
    }
}

template <int kVec>
__device__ __forceinline__ void load_bf16_smem_vec_bwd(const Bf16* src, float* out) noexcept {
    if constexpr (kVec == 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    } else if constexpr (kVec == 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        out[0] = f0.x;
        out[1] = f0.y;
    }
}

template <int kVec>
__device__ __forceinline__ void store_bf16_vec_bwd(Bf16* dst, const float* in) noexcept {
    if constexpr (kVec == 8) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(
            pack_f2_bf16_bwd(in[0], in[1]),
            pack_f2_bf16_bwd(in[2], in[3]),
            pack_f2_bf16_bwd(in[4], in[5]),
            pack_f2_bf16_bwd(in[6], in[7])
        );
    } else if constexpr (kVec == 4) {
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(pack_f2_bf16_bwd(in[0], in[1]), pack_f2_bf16_bwd(in[2], in[3]));
    } else {
        *reinterpret_cast<std::uint32_t*>(dst) = pack_f2_bf16_bwd(in[0], in[1]);
    }
}

// Single-pass fused small-N (N in {1, 4, 12}) backward for dX, dW, and dB directly from FP32 dY:
// eliminates bias-reduce, f32->bf16 cast, pad memset, and both Turing cutlass_75_align1 GEMMs.
template <int kN, int kVec>
__global__ void __launch_bounds__(128, 4) v72_small_out_proj_bwd_kernel(SmallOutProjBwdArgs a) {
    constexpr int kThreadsPerRow = 128 / kVec;
    constexpr int kRowsPerCta = 128 / kThreadsPerRow;
    alignas(16) __shared__ Bf16 s_w[kN][128];
    alignas(16) __shared__ float s_dw[kRowsPerCta][128];
    __shared__ float s_db[kRowsPerCta][kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid / kThreadsPerRow;
    const int rl = tid & (kThreadsPerRow - 1);
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + rl * kVec;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const bool do_dx = (a.dx_bf16_io != nullptr);
    const Sz wu = static_cast<Sz>(a.width);

    if (do_dx && col_ok) {
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            s_w[n][tid] = __ldg(a.w_bf16 + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
        }
    }
    __syncthreads();

    float dw[kN][kVec]{};
    float db[kN]{};
    const bool do_db = (blockIdx.y == 0U && a.db_f32_io != nullptr);
    const int row_stride = static_cast<int>(gridDim.x) * kRowsPerCta;

    for (int r = static_cast<int>(blockIdx.x) * kRowsPerCta + rg; r < a.rows; r += row_stride) {
        float dy[kN];
        const float* dy_row = a.dy_f32 + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            dy[n] = __ldg(dy_row + n);
        }
        if (do_db && rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                db[n] += dy[n];
            }
        }
        if (vec_ok) {
            const Sz off = static_cast<Sz>(r) * wu + static_cast<Sz>(col_v);
            float xv[kVec];
            load_bf16_vec_bwd<kVec>(a.x_bf16 + off, xv);
            if (do_dx) {
                float dxv[kVec]{};
                if (a.accum_dx) {
                    load_bf16_vec_bwd<kVec>(a.dx_bf16_io + off, dxv);
                }
#pragma unroll
                for (int n = 0; n < kN; ++n) {
                    float wv[kVec];
                    load_bf16_smem_vec_bwd<kVec>(&s_w[n][rl * kVec], wv);
#pragma unroll
                    for (int i = 0; i < kVec; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw[n][i] = fmaf(dy[n], xv[i], dw[n][i]);
                    }
                }
                store_bf16_vec_bwd<kVec>(a.dx_bf16_io + off, dxv);
            } else {
#pragma unroll
                for (int n = 0; n < kN; ++n) {
#pragma unroll
                    for (int i = 0; i < kVec; ++i) {
                        dw[n][i] = fmaf(dy[n], xv[i], dw[n][i]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int n = 0; n < kN; ++n) {
        if (vec_ok) {
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                s_dw[rg][rl * kVec + i] = dw[n][i];
            }
        }
        __syncthreads();
        if (col_ok) {
            float tot = 0.0F;
#pragma unroll
            for (int g = 0; g < kRowsPerCta; ++g) {
                tot += s_dw[g][tid];
            }
            if (tot != 0.0F) {
                atomicAdd(a.dw_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    }

    if (do_db) {
        if (rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                s_db[rg][n] = db[n];
            }
        }
        __syncthreads();
        if (tid < kN) {
            float tot = 0.0F;
#pragma unroll
            for (int g = 0; g < kRowsPerCta; ++g) {
                tot += s_db[g][tid];
            }
            if (tot != 0.0F) {
                atomicAdd(a.db_f32_io + tid, tot);
            }
        }
    }
}

template <int kN, int kVec>
[[nodiscard]] bool try_launch_small_out_proj_bwd(
    const SmallOutProjBwdArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.rows <= 0) {
        return true;
    }
    const bool do_dx = (a.dx_bf16_io != nullptr);
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.dy_f32 == nullptr ||
        a.x_bf16 == nullptr || a.dw_f32_io == nullptr || !al16_bwd(a.x_bf16) ||
        (do_dx && (a.w_bf16 == nullptr || !al16_bwd(a.w_bf16) || !al16_bwd(a.dx_bf16_io)))) {
        return false;
    }
    constexpr int kRowsPerCta = kVec;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((a.rows + kRowsPerCta - 1) / kRowsPerCta);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_small_out_proj_bwd_kernel<kN, kVec><<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_small_out_proj_bwd");
    return true;
}

struct B2ProjBwdScatterArgs {
    const Bf16* tiles = nullptr;  // [B, 34, W]
    const float* d_wait_b3_34 = nullptr;  // optional [B, 3, 34]
    const Bf16* w_wait = nullptr;  // optional [3, W]
    float* dw_wait_f32_io = nullptr;  // optional [3, W]
    float* db_wait_f32_io = nullptr;  // optional [3]
    const float* d_danger_b3_34 = nullptr;  // optional [B, 3, 34]
    const Bf16* w_danger = nullptr;  // optional [3, W]
    float* dw_danger_f32_io = nullptr;  // optional [3, W]
    float* db_danger_f32_io = nullptr;  // optional [3]
    const float* d_read_tile_b34_3 = nullptr;  // optional [B, 34, 3]
    const Bf16* w_read_tile = nullptr;  // optional [3, W]
    float* dw_read_tile_f32_io = nullptr;  // optional [3, W]
    float* db_read_tile_f32_io = nullptr;  // optional [3]
    float* d_encoded_f32_io = nullptr;  // [B, 39, W]
    int batch = 0;
    int width = 0;
};

// Single-pass fused B2a wait + B2b danger (+ optional ReadingTarget tile) backward (untranspose +
// dB + dW + dX + scatter-add into d_encoded_f32): shares 1 ws.tiles read & 1 d_encoded_f32 RMW
// across all 6..9 outputs and eliminates N=3 align1 GEMMs + scatter_add_slices (STACK: 0).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kB2ProjBwdMinBlocks = 6;
#else
constexpr int kB2ProjBwdMinBlocks = 4;
#endif
__global__ void __launch_bounds__(128, kB2ProjBwdMinBlocks) v72_b2_proj_bwd_scatter_kernel(
    B2ProjBwdScatterArgs a
) {
    alignas(16) __shared__ Bf16 s_w[9][128];
    alignas(16) __shared__ float s_dw[4][128];
    __shared__ float s_db[4][9];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + lane * 4;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const bool has_wait = (a.d_wait_b3_34 != nullptr);
    const bool has_danger = (a.d_danger_b3_34 != nullptr);
    const bool has_rt = (a.d_read_tile_b34_3 != nullptr);
    const Sz wu = static_cast<Sz>(a.width);

    if (col_ok) {
        if (has_wait) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[n][tid] = __ldg(a.w_wait + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
        if (has_danger) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[3 + n][tid] =
                    __ldg(a.w_danger + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
        if (has_rt) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[6 + n][tid] =
                    __ldg(a.w_read_tile + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
    }
    const bool do_db = (blockIdx.y == 0U);
    if (do_db && lane < 9) {
        s_db[warp][lane] = 0.0F;
    }
    __syncthreads();

    float dw_w[3][4]{};
    float dw_d[3][4]{};
    float dw_rt[3][4]{};
    const int total_rows = a.batch * 34;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < total_rows; r += row_stride) {
        const Sz b = static_cast<Sz>(r / 34);
        const Sz f = static_cast<Sz>(r) - b * 34U;
        const Sz b3_off = b * 102U + f;

        float xv[4];
        if (vec_ok) {
            load_bf16_vec_bwd<4>(a.tiles + static_cast<Sz>(r) * wu + static_cast<Sz>(col_v), xv);
        }
        float dxv[4] = {0.0F, 0.0F, 0.0F, 0.0F};

        if (has_wait) {
            const float dy0 = __ldg(a.d_wait_b3_34 + b3_off);
            const float dy1 = __ldg(a.d_wait_b3_34 + b3_off + 34U);
            const float dy2 = __ldg(a.d_wait_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                s_db[warp][0] += dy0;
                s_db[warp][1] += dy1;
                s_db[warp][2] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_w[n][i] = fmaf(dy[n], xv[i], dw_w[n][i]);
                    }
                }
            }
        }
        if (has_danger) {
            const float dy0 = __ldg(a.d_danger_b3_34 + b3_off);
            const float dy1 = __ldg(a.d_danger_b3_34 + b3_off + 34U);
            const float dy2 = __ldg(a.d_danger_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                s_db[warp][3] += dy0;
                s_db[warp][4] += dy1;
                s_db[warp][5] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[3 + n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_d[n][i] = fmaf(dy[n], xv[i], dw_d[n][i]);
                    }
                }
            }
        }
        if (has_rt) {
            const float* drt_row = a.d_read_tile_b34_3 + static_cast<Sz>(r) * 3U;
            const float dy0 = __ldg(drt_row + 0);
            const float dy1 = __ldg(drt_row + 1);
            const float dy2 = __ldg(drt_row + 2);
            if (do_db && lane == 0) {
                s_db[warp][6] += dy0;
                s_db[warp][7] += dy1;
                s_db[warp][8] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[6 + n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_rt[n][i] = fmaf(dy[n], xv[i], dw_rt[n][i]);
                    }
                }
            }
        }

        if (vec_ok) {
            float* enc_dst = a.d_encoded_f32_io + (b * 39U + f) * wu + static_cast<Sz>(col_v);
            float4 cur = *reinterpret_cast<const float4*>(enc_dst);
            cur.x += dxv[0];
            cur.y += dxv[1];
            cur.z += dxv[2];
            cur.w += dxv[3];
            *reinterpret_cast<float4*>(enc_dst) = cur;
        }
    }

    auto flush_dw_row = [&](float v0, float v1, float v2, float v3, float* dw_row) {
        if (vec_ok) {
            s_dw[warp][lane * 4 + 0] = v0;
            s_dw[warp][lane * 4 + 1] = v1;
            s_dw[warp][lane * 4 + 2] = v2;
            s_dw[warp][lane * 4 + 3] = v3;
        }
        __syncthreads();
        if (col_ok) {
            const float tot = s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid];
            if (tot != 0.0F) {
                atomicAdd(dw_row + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    };

    if (has_wait) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_w[n][0],
                dw_w[n][1],
                dw_w[n][2],
                dw_w[n][3],
                a.dw_wait_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }
    if (has_danger) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_d[n][0],
                dw_d[n][1],
                dw_d[n][2],
                dw_d[n][3],
                a.dw_danger_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }
    if (has_rt) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_rt[n][0],
                dw_rt[n][1],
                dw_rt[n][2],
                dw_rt[n][3],
                a.dw_read_tile_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }

    if (do_db) {
        __syncthreads();
        if (tid < 3 && has_wait) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_wait_f32_io + tid, tot);
            }
        } else if (tid >= 3 && tid < 6 && has_danger) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_danger_f32_io + (tid - 3), tot);
            }
        } else if (tid >= 6 && tid < 9 && has_rt) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_read_tile_f32_io + (tid - 6), tot);
            }
        }
    }
}

[[nodiscard]] bool try_launch_b2_proj_bwd_scatter(
    const B2ProjBwdScatterArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0 ||
        (a.d_wait_b3_34 == nullptr && a.d_danger_b3_34 == nullptr &&
         a.d_read_tile_b34_3 == nullptr)) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.tiles == nullptr ||
        a.d_encoded_f32_io == nullptr || !al16_bwd(a.tiles) || !al16_bwd(a.d_encoded_f32_io)) {
        return false;
    }
    if (a.d_wait_b3_34 != nullptr &&
        (a.w_wait == nullptr || a.dw_wait_f32_io == nullptr || a.db_wait_f32_io == nullptr ||
         !al16_bwd(a.w_wait))) {
        return false;
    }
    if (a.d_danger_b3_34 != nullptr &&
        (a.w_danger == nullptr || a.dw_danger_f32_io == nullptr || a.db_danger_f32_io == nullptr ||
         !al16_bwd(a.w_danger))) {
        return false;
    }
    if (a.d_read_tile_b34_3 != nullptr &&
        (a.w_read_tile == nullptr || a.dw_read_tile_f32_io == nullptr ||
         a.db_read_tile_f32_io == nullptr || !al16_bwd(a.w_read_tile))) {
        return false;
    }
    const int total_rows = a.batch * 34;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((total_rows + 3) / 4);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_b2_proj_bwd_scatter_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_b2_proj_bwd_scatter");
    return true;
}

// GH200-isolated fused ReadingTarget opponent-seat backward (reads ws.seats slots 1..3 directly
// and scatters dX directly into d_encoded_f32 slots 35..37, eliminating extract+scatter passes).
struct ReadOppProjBwdScatterArgs {
    const float* dy_f32 = nullptr;  // [B*3, 8]
    const Bf16* seats_bf16 = nullptr;  // [B, 4, W] (reads slots 1..3)
    const Bf16* w_bf16 = nullptr;  // [8, W]
    float* d_encoded_f32_io = nullptr;  // [B, 39, W] (scatters into slots 35..37)
    float* dw_f32_io = nullptr;  // [8, W]
    float* db_f32_io = nullptr;  // [8]
    int batch = 0;
    int width = 0;
};

__global__ void __launch_bounds__(128, 4) v72_read_opp_proj_bwd_scatter_kernel(
    ReadOppProjBwdScatterArgs a
) {
    constexpr int kN = kV73ReadingOppDim;
    alignas(16) __shared__ Bf16 s_w[kN][128];
    alignas(16) __shared__ float s_dw[2][128];
    __shared__ float s_db[2][kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid >> 6;  // 0..1 (2 rows/CTA)
    const int rl = tid & 63;  // 0..63 (2 cols/thread = 128 cols)
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + rl * 2;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const Sz wu = static_cast<Sz>(a.width);

    if (col_ok) {
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            s_w[n][tid] = __ldg(a.w_bf16 + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
        }
    }
    const bool do_db = (blockIdx.y == 0U && a.db_f32_io != nullptr);
    if (do_db && rl < kN) {
        s_db[rg][rl] = 0.0F;
    }
    __syncthreads();

    float dw[kN][2]{};
    const int total_rows = a.batch * 3;
    const int row_stride = static_cast<int>(gridDim.x) * 2;

    for (int r = static_cast<int>(blockIdx.x) * 2 + rg; r < total_rows; r += row_stride) {
        const Sz b = static_cast<Sz>(r / 3);
        const Sz opp = static_cast<Sz>(r) - b * 3U;
        float dy[kN];
        const float* dy_row = a.dy_f32 + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            dy[n] = __ldg(dy_row + n);
        }
        if (do_db && rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                s_db[rg][n] += dy[n];
            }
        }
        if (vec_ok) {
            float xv[2];
            load_bf16_vec_bwd<2>(
                a.seats_bf16 + (b * 4U + 1U + opp) * wu + static_cast<Sz>(col_v),
                xv
            );
            float dxv[2] = {0.0F, 0.0F};
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                float wv[2];
                load_bf16_smem_vec_bwd<2>(&s_w[n][rl * 2], wv);
                dxv[0] = fmaf(dy[n], wv[0], dxv[0]);
                dxv[1] = fmaf(dy[n], wv[1], dxv[1]);
                dw[n][0] = fmaf(dy[n], xv[0], dw[n][0]);
                dw[n][1] = fmaf(dy[n], xv[1], dw[n][1]);
            }
            float* enc_dst =
                a.d_encoded_f32_io + (b * 39U + 35U + opp) * wu + static_cast<Sz>(col_v);
            float2 cur = *reinterpret_cast<const float2*>(enc_dst);
            cur.x += dxv[0];
            cur.y += dxv[1];
            *reinterpret_cast<float2*>(enc_dst) = cur;
        }
    }

#pragma unroll
    for (int n = 0; n < kN; ++n) {
        if (vec_ok) {
            s_dw[rg][rl * 2 + 0] = dw[n][0];
            s_dw[rg][rl * 2 + 1] = dw[n][1];
        }
        __syncthreads();
        if (col_ok) {
            const float tot = s_dw[0][tid] + s_dw[1][tid];
            if (tot != 0.0F) {
                atomicAdd(a.dw_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    }

    if (do_db) {
        if (tid < kN) {
            const float tot = s_db[0][tid] + s_db[1][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_f32_io + tid, tot);
            }
        }
    }
}

[[nodiscard]] bool try_launch_read_opp_proj_bwd_scatter(
    const ReadOppProjBwdScatterArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.dy_f32 == nullptr ||
        a.seats_bf16 == nullptr || a.w_bf16 == nullptr || a.d_encoded_f32_io == nullptr ||
        a.dw_f32_io == nullptr || !al16_bwd(a.seats_bf16) || !al16_bwd(a.w_bf16) ||
        !al16_bwd(a.d_encoded_f32_io)) {
        return false;
    }
    const int total_rows = a.batch * 3;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((total_rows + 1) / 2);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_read_opp_proj_bwd_scatter_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_read_opp_proj_bwd_scatter");
    return true;
}

// Gap #4: Exact match to v72_model_fwd.cu coarse 2048-aligned candidate bucketing on GH200.
[[nodiscard]] int gh200_bucket_tc(int tc, int max_cands) noexcept {
    const int step = (tc > 2048) ? 2048 : ((tc > 512) ? 256 : 64);
    const int pad = ((tc + step - 1) / step) * step;
    if (pad <= max_cands) {
        return pad;
    }
    const int pad64 = ((tc + 63) / 64) * 64;
    return (pad64 <= max_cands) ? pad64 : max_cands;
}

[[nodiscard]] bool gh200_stream_dw_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_STREAM_DW");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] bool gh200_backbone_graph_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_BACKBONE_GRAPH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] std::uint32_t float_bits_u32(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

[[nodiscard]] int query_cur_sm_count_bwd(int dev) noexcept {
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sm <= 0) {
        (void)cudaGetLastError();
        return 132;
    }
    return sm;
}

// Lazily initializes GH200 secondary dW stream, isolated cuBLASLt handle/workspace, and
// zero-timing events inside V72ModelWorkspace::gh200_exec (RAII destroyed with workspace).
bool ensure_gh200_dw_stream(V72ModelWorkspace& ws, int cur_dev, cudaStream_t main_stream) noexcept {
    auto& gx = ws.gh200_exec;
    if (gx.stream_dw != nullptr) {
        return gx.dev == cur_dev && gx.dw_cublas_lt != nullptr && gx.dw_cublas_ws != nullptr;
    }
    if (gx.stream_init_attempted) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (main_stream != nullptr && cudaStreamIsCapturing(main_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    gx.stream_init_attempted = true;
    gx.dev = cur_dev;

    int least_prio = 0;
    int greatest_prio = 0;
    cudaError_t serr = cudaErrorUnknown;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
        least_prio > greatest_prio) {
        serr = cudaStreamCreateWithPriority(&gx.stream_dw, cudaStreamNonBlocking, least_prio);
    } else {
        (void)cudaGetLastError();
        serr = cudaStreamCreateWithFlags(&gx.stream_dw, cudaStreamNonBlocking);
    }
    if (serr != cudaSuccess || gx.stream_dw == nullptr) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    if (cublasLtCreate(&gx.dw_cublas_lt) != CUBLAS_STATUS_SUCCESS || gx.dw_cublas_lt == nullptr) {
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    const Sz ws_bytes = (ws.cublas_ws_bytes > 0U) ? ws.cublas_ws_bytes : (std::size_t{32U} << 20U);
    if (cudaMalloc(&gx.dw_cublas_ws, ws_bytes) != cudaSuccess || gx.dw_cublas_ws == nullptr) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    if (cudaMemset(gx.dw_cublas_ws, 0, ws_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    gx.dw_cublas_ws_bytes = ws_bytes;

    auto mk_ev = [](cudaEvent_t& ev) noexcept -> bool {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            ev = nullptr;
            return false;
        }
        return true;
    };
    bool ok = mk_ev(gx.ev_aux_ready) && mk_ev(gx.ev_dw_chunk_done);
    for (int l = 0; l < kV72MaxDepth && ok; ++l) {
        ok = mk_ev(gx.ev_ffn_ready[l]) && mk_ev(gx.ev_d2f_ready[l]) && mk_ev(gx.ev_d2f_done[l]) &&
            mk_ev(gx.ev_attn_ready[l]) && mk_ev(gx.ev_d4w_ready[l]) && mk_ev(gx.ev_d4w_done[l]);
    }
    if (!ok) {
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    return true;
}

struct ScopedBwdGraphCapture {
    cudaStream_t s = nullptr;
    bool active = false;

    explicit ScopedBwdGraphCapture(cudaStream_t stream) noexcept : s(stream) {}

    ~ScopedBwdGraphCapture() {
        if (active && s != nullptr) {
            cudaGraph_t dummy = nullptr;
            (void)cudaStreamEndCapture(s, &dummy);
            if (dummy != nullptr) {
                (void)cudaGraphDestroy(dummy);
            }
            (void)cudaGetLastError();
        }
    }

    ScopedBwdGraphCapture(const ScopedBwdGraphCapture&) = delete;
    ScopedBwdGraphCapture& operator=(const ScopedBwdGraphCapture&) = delete;
};

}  // namespace

void v72_model_backward_and_loss(
    V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    const V72LossTargets& tgt,
    float* d_loss_slots7,
    cudaStream_t stream
) {
    if (ws.inference_only) {
        throw std::logic_error("v72_model_backward_and_loss called on inference_only workspace");
    }
    const auto& cfg = params.cfg;
    const int B = in.batch;
    const int TC = in.total_cands;
    const int S = kV72SeqLen;
    const int R = B * S;
    const int W = cfg.width;
    const Sz wu = static_cast<Sz>(W);
    const int H = cfg.heads;
    const int F = cfg.swiglu_ff;
    const Sz rw_elems = static_cast<Sz>(R) * static_cast<Sz>(W);
    detail::ck_blas(cublasSetStream(ws.cublas, stream), "v72_model_bwd setStream");
    if (stream != ws.active_stream && ws.cublas_ws != nullptr && ws.cublas_ws_bytes > 0U) {
        (void)cublasSetWorkspace(ws.cublas, ws.cublas_ws, ws.cublas_ws_bytes);
    }
    ws.active_stream = stream;

    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool use_gh200 = gh200::v72_use_gh200_opt();
    int cur_dev = 0;
    if (use_gh200) {
        ws.gh200_exec.ensure_bound(
            ws.arena,
            ws.arena_bytes,
            ws.cublas_ws,
            reinterpret_cast<std::uintptr_t>(ws.cublas_lt)
        );
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            cur_dev = 0;
        }
    }
    const bool use_stream_dw =
        use_gh200 && gh200_stream_dw_enabled() && ensure_gh200_dw_stream(ws, cur_dev, stream);
    cudaStream_t dw_stream = use_stream_dw ? ws.gh200_exec.stream_dw : stream;

    struct ScopedDwStreamJoin {
        cudaStream_t s = nullptr;
        bool pending = false;

        ~ScopedDwStreamJoin() noexcept {
            if (pending && s != nullptr) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(s, &cap) != cudaSuccess ||
                    cap == cudaStreamCaptureStatusNone) {
                    (void)cudaStreamSynchronize(s);
                }
            }
        }
    };

    ScopedDwStreamJoin dw_join_guard{use_stream_dw ? dw_stream : nullptr, false};
    auto run_dw_gemm = [&](int m_rows,
                           int n_out,
                           int k_in,
                           const Bf16* dy,
                           const Bf16* x,
                           float* dw_f32,
                           cudaStream_t target_stream) {
        if (use_stream_dw && target_stream == dw_stream) {
            dw_join_guard.pending = true;
        }
        if (use_gh200) {
            gh200::lt_gemm_bf16_gh200(
                ws,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k_in,
                n_out,
                m_rows,
                x,
                k_in,
                dy,
                n_out,
                dw_f32,
                dw_f32,
                k_in,
                CUDA_R_32F,
                1.0F,
                target_stream
            );
        } else {
            detail::gemm_dw_bf16_accum_f32(ws, m_rows, n_out, k_in, dy, x, dw_f32);
        }
    };
    auto run_f32_to_bf16 = [&](const float* src_f32, Bf16* dst_bf16, Sz numel) {
        if (use_gh200 &&
            gh200::try_launch_v72_f32_to_bf16_gh200(src_f32, dst_bf16, numel, stream)) {
            return;
        }
        launch_v72_f32_to_bf16(src_f32, dst_bf16, numel, stream);
    };
    auto run_silu_bias_bwd = [&](const Bf16* pre,
                                 const Bf16* d_act,
                                 Bf16* d_pre_out,
                                 float* d_bias_f32_io,
                                 int rows,
                                 int cols) {
        if (use_gh200 &&
            gh200::try_launch_v72_silu_bias_bwd_gh200(
                {rows, cols},
                {pre, d_act, d_pre_out, d_bias_f32_io},
                stream
            )) {
            return;
        }
        launch_silu_bias_bwd(pre, d_act, d_pre_out, d_bias_f32_io, rows, cols, stream);
    };

    // 1. Action Head Loss & Backward (Actor Soft-KL Distill OR PrivQCritic MSE)
    const bool has_ext_dl = (TC > 0 && tgt.external_d_logits_f32 != nullptr);
    const bool has_pol_loss =
        (!has_ext_dl && !cfg.is_priv_qcritic && TC > 0 && tgt.teacher_logits != nullptr &&
         tgt.distill_weight > 0.0F);
    const bool has_q_loss =
        (!has_ext_dl && cfg.is_priv_qcritic && TC > 0 && tgt.q_targets != nullptr &&
         tgt.q_weight > 0.0F);
    const bool has_q_rk4 =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && TC > 0 &&
         tgt.q_rank4_soft_targets != nullptr && tgt.q_rank4_weight > 0.0F);
    const bool has_q_rk4_opp =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 &&
         params.enable_qboost_4seat && params.bf16.w_q_rank4_opp != nullptr &&
         ws.q_rank4_opp_logits != nullptr && ws.d_q_rank4_opp_f32 != nullptr && TC > 0 &&
         tgt.q_rank4_opp_soft_targets != nullptr && tgt.q_rank4_weight > 0.0F);
    const bool has_q_pair =
        (!has_ext_dl && cfg.is_priv_qcritic && TC > 0 && tgt.q_pair_grad_in != nullptr);
    const bool has_regret_grad =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && TC > 0 &&
         tgt.regret_grad_in != nullptr && params.bf16.w_scorer_out != nullptr);
    const bool has_cand_target =
        (!cfg.is_priv_qcritic && cfg.enable_cand_target && TC > 0 &&
         params.bf16.w_cand_target != nullptr && ws.cand_target_logits != nullptr &&
         ws.d_cand_target_f32 != nullptr && tgt.cand_target_targets != nullptr &&
         tgt.cand_target_weight > 0.0F);
    const bool has_q_pub_rank4 =
        (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4 && TC > 0 &&
         params.bf16.w_q_pub_rank4 != nullptr && ws.actor_q_pub_rank4_logits != nullptr &&
         tgt.d_actor_q_pub_rank4_logits != nullptr);
    const bool has_action_head =
        (has_ext_dl || has_pol_loss || has_q_loss || has_q_rk4 || has_q_rk4_opp || has_q_pair ||
         has_regret_grad || has_cand_target || has_q_pub_rank4);
    const bool has_scorer_trunk_grad =
        (has_ext_dl || has_pol_loss || has_q_loss || has_q_rk4 || has_q_rk4_opp || has_q_pair ||
         has_regret_grad || (has_cand_target && !tgt.cand_target_stop_grad) || has_q_pub_rank4);
    const bool gh200_direct_store_d_enc = (use_gh200 && has_scorer_trunk_grad && (W & 7) == 0);
    if (!gh200_direct_store_d_enc) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.d_encoded_f32, 0, rw_elems * sizeof(float), stream),
            "v72 zero d_enc"
        );
    }
    if (has_action_head) {
        const int tc_gemm = use_gh200 ? gh200_bucket_tc(TC, ws.max_cands) : TC;
        bool wrote_d_sc_mid = false;
        if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr &&
            !has_ext_dl) {
            const bool has_dist_q = (has_q_loss || has_q_rk4 || has_q_pair);
            const float* q_rk4_mask_eff =
                (tgt.q_rank4_mask != nullptr) ? tgt.q_rank4_mask : tgt.q_mask;
            const float* q_opp_mask_eff =
                (tgt.q_rank4_opp_mask != nullptr) ? tgt.q_rank4_opp_mask : q_rk4_mask_eff;
            const bool use_dist_q_active_scales =
                (has_q_loss || has_q_rk4 || has_q_rk4_opp) && ws.bwd_scalar_scratch != nullptr;
            if (use_dist_q_active_scales) {
                DistQActiveScalesArgs sa{};
                sa.q_rk4_soft_tgt = has_q_rk4 ? tgt.q_rank4_soft_targets : nullptr;
                sa.q_rk4_mask = q_rk4_mask_eff;
                sa.q_scalar_mask = tgt.q_mask;
                sa.q_rk4_opp_soft_tgt = has_q_rk4_opp ? tgt.q_rank4_opp_soft_targets : nullptr;
                sa.q_rk4_opp_mask = q_opp_mask_eff;
                sa.scales_out3 = ws.bwd_scalar_scratch;
                sa.total_cands = TC;
                sa.ce_weight = has_q_rk4 ? tgt.q_rank4_weight : 0.0F;
                sa.mse_weight = has_q_loss ? tgt.q_weight : 0.0F;
                sa.opp_ce_weight = has_q_rk4_opp ? tgt.q_rank4_weight : 0.0F;
                const unsigned int raw_sblk = static_cast<unsigned int>((TC + 255) / 256);
                const unsigned int sblk = (raw_sblk < 256U) ? raw_sblk : 256U;
                if (use_gh200 && sblk > 1U) {
                    detail::ck_cuda(
                        cudaMemsetAsync(ws.bwd_scalar_scratch, 0, 3U * sizeof(float), stream),
                        "v72 zero dist_q active sums"
                    );
                    v72_dist_q_active_scales_kernel<<<sblk, 256U, 0U, stream>>>(sa);
                    v72_dist_q_finalize_scales_kernel<<<1U, 32U, 0U, stream>>>(sa);
                } else {
                    v72_dist_q_active_scales_kernel<<<1U, 256U, 0U, stream>>>(sa);
                }
            }
            if (has_dist_q) {
                const float inv_b = 1.0F / static_cast<float>(B);
                const float* eff_lane_lam = (tgt.q_lane_lambda_opt != nullptr)
                    ? tgt.q_lane_lambda_opt
                    : in.q_lane_lambda_opt;
                const V72UtilityMode eff_u_mode =
                    (tgt.q_lane_lambda_opt != nullptr) ? tgt.q_utility_mode : in.q_utility_mode;
                DistQRank4BwdArgs da{};
                da.q_rk4_logits = ws.q_rank4_logits;
                da.q_rk4_soft_tgt = tgt.q_rank4_soft_targets;
                da.q_rk4_mask = q_rk4_mask_eff;
                da.q_scalar_tgt = tgt.q_targets;
                da.q_scalar_mask = tgt.q_mask;
                da.q_pair_grad_in = tgt.q_pair_grad_in;
                da.active_scales_dev = use_dist_q_active_scales ? ws.bwd_scalar_scratch : nullptr;
                da.d_q_rk4_out = ws.d_q_rank4_f32;
                da.loss_out = d_loss_slots7 ? (d_loss_slots7 + 1) : nullptr;
                da.ce_loss_out = d_loss_slots7 ? (d_loss_slots7 + 4) : nullptr;
                da.mse_loss_out = d_loss_slots7 ? (d_loss_slots7 + 5) : nullptr;
                da.offsets = in.offsets;
                da.legal_count = in.legal_count;
                da.lane_lambda_opt = eff_lane_lam;
                da.payoff = in.q_payoff;
                da.u_mode = eff_u_mode;
                da.batch = B;
                da.total_cands = TC;
                da.ce_scale = has_q_rk4 ? (tgt.q_rank4_weight * inv_b) : 0.0F;
                da.mse_scale = has_q_loss ? (tgt.q_weight * inv_b) : 0.0F;
                da.huber_delta = tgt.q_huber_delta;
                da.fix_qmse_jacobian = tgt.fix_qmse_jacobian;
                if (eff_lane_lam != nullptr) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            ws.d_q_rank4_f32,
                            0,
                            static_cast<Sz>(TC) * 4U * sizeof(float),
                            stream
                        ),
                        "v72 zero d_q_rk4 per-lane"
                    );
                }
                const unsigned int dq_blocks = (eff_lane_lam != nullptr)
                    ? static_cast<unsigned int>((B + 7) / 8)
                    : static_cast<unsigned int>((TC + 255) / 256);
                v72_dist_q_rank4_loss_bwd_kernel<<<dq_blocks, 256U, 0U, stream>>>(da);
                if (!try_launch_small_out_proj_bwd<4, 4>(
                        {ws.d_q_rank4_f32,
                         ws.sc_mid_act,
                         params.bf16.w_q_rank4,
                         ws.d_sc_mid_act,
                         params.grad.w_q_rank4,
                         params.grad.b_q_rank4,
                         TC,
                         W,
                         false},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                        ws.d_q_rank4_f32,
                        params.grad.b_q_rank4,
                        TC,
                        4
                    );
                    Bf16* dqr_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(ws.d_q_rank4_f32, dqr_bf16, static_cast<Sz>(TC) * 4U);
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                dqr_bf16 + static_cast<Sz>(TC) * 4U,
                                0,
                                static_cast<Sz>(tc_gemm - TC) * 4U * sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero dqr pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        dqr_bf16,
                        ws.sc_mid_act,
                        params.grad.w_q_rank4
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        dqr_bf16,
                        params.bf16.w_q_rank4,
                        ws.d_sc_mid_act
                    );
                }
                wrote_d_sc_mid = true;
            }
            if (has_q_rk4_opp) {
                const float inv_b = 1.0F / static_cast<float>(B);
                DistQRank4OppBwdArgs oa{};
                oa.q_rk4_opp_logits = ws.q_rank4_opp_logits;
                oa.q_rk4_opp_soft_tgt = tgt.q_rank4_opp_soft_targets;
                oa.q_rk4_opp_mask = q_opp_mask_eff;
                oa.active_scales_dev = ws.bwd_scalar_scratch;
                oa.d_q_rk4_opp_out = ws.d_q_rank4_opp_f32;
                oa.total_cands = TC;
                // Fallback when scratch unavailable: 3-opponent rank-4 CE scaled by 1/3.
                oa.ce_scale = tgt.q_rank4_weight * inv_b * (1.0F / 3.0F);
                v72_dist_q_rank4_opp_ce_bwd_kernel<<<
                    static_cast<unsigned int>((TC + 255) / 256),
                    256U,
                    0U,
                    stream>>>(oa);
                if (!try_launch_small_out_proj_bwd<12, 2>(
                        {ws.d_q_rank4_opp_f32,
                         ws.sc_mid_act,
                         params.bf16.w_q_rank4_opp,
                         ws.d_sc_mid_act,
                         params.grad.w_q_rank4_opp,
                         params.grad.b_q_rank4_opp,
                         TC,
                         W,
                         wrote_d_sc_mid},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<12U, 256U, 0U, stream>>>(
                        ws.d_q_rank4_opp_f32,
                        params.grad.b_q_rank4_opp,
                        TC,
                        12
                    );
                    Bf16* dqo_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(ws.d_q_rank4_opp_f32, dqo_bf16, static_cast<Sz>(TC) * 12U);
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                dqo_bf16 + static_cast<Sz>(TC) * 12U,
                                0,
                                static_cast<Sz>(tc_gemm - TC) * 12U * sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero dqo pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        12,
                        W,
                        dqo_bf16,
                        ws.sc_mid_act,
                        params.grad.w_q_rank4_opp
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        tc_gemm,
                        12,
                        W,
                        dqo_bf16,
                        params.bf16.w_q_rank4_opp,
                        ws.d_sc_mid_act,
                        wrote_d_sc_mid ? 1.0F : 0.0F
                    );
                }
                wrote_d_sc_mid = true;
            }
            if (has_regret_grad) {
                if (!try_launch_small_out_proj_bwd<1, 8>(
                        {tgt.regret_grad_in,
                         ws.sc_mid_act,
                         params.bf16.w_scorer_out,
                         ws.d_sc_mid_act,
                         params.grad.w_scorer_out,
                         params.grad.b_scorer_out,
                         TC,
                         W,
                         wrote_d_sc_mid},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<1U, 256U, 0U, stream>>>(
                        tgt.regret_grad_in,
                        params.grad.b_scorer_out,
                        TC,
                        1
                    );
                    Bf16* drg_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(tgt.regret_grad_in, drg_bf16, static_cast<Sz>(TC));
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                drg_bf16 + static_cast<Sz>(TC),
                                0,
                                static_cast<Sz>(tc_gemm - TC) * sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero drg pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        drg_bf16,
                        ws.sc_mid_act,
                        params.grad.w_scorer_out
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        drg_bf16,
                        params.bf16.w_scorer_out,
                        ws.d_sc_mid_act,
                        wrote_d_sc_mid ? 1.0F : 0.0F
                    );
                }
                wrote_d_sc_mid = true;
            }
        } else {
            const bool has_main_scalar = (has_ext_dl || has_pol_loss || has_q_loss || has_q_pair);
            if (has_main_scalar) {
                const float* d_logits_src = ws.d_logits_f32;
                if (has_ext_dl) {
                    d_logits_src = tgt.external_d_logits_f32;
                } else if (has_pol_loss) {
                    launch_v72_distill_kl_loss_bwd(
                        {B, tgt.distill_temp, tgt.distill_weight / static_cast<float>(B)},
                        {in.offsets,
                         in.legal_count,
                         tgt.teacher_logits,
                         ws.logits_out,
                         ws.d_logits_f32,
                         d_loss_slots7},
                        stream
                    );
                } else if (has_q_loss) {
                    (use_gh200 ? launch_v72_cand_mse_loss_bwd_multi_cta
                               : launch_v72_cand_mse_loss_bwd)(
                        {TC, tgt.q_weight, tgt.q_huber_delta},
                        ws.logits_out,
                        tgt.q_targets,
                        tgt.q_mask,
                        ws.d_logits_f32,
                        d_loss_slots7 ? (d_loss_slots7 + 1) : nullptr,
                        stream
                    );
                    if (has_q_pair) {
                        v72_add_f32_inplace_kernel<<<
                            static_cast<unsigned int>((TC + 255) / 256),
                            256U,
                            0U,
                            stream>>>(ws.d_logits_f32, tgt.q_pair_grad_in, TC);
                    }
                } else {
                    d_logits_src = tgt.q_pair_grad_in;
                }
                const float cap = cfg.is_priv_qcritic ? 0.0F : cfg.logit_softcap;
                launch_v72_softcap_bwd(
                    {TC, cap},
                    ws.logits_raw,
                    d_logits_src,
                    ws.d_logits_raw_f32,
                    stream
                );

                // Optional M4b CandDirect FP32 backward (logits_raw = linear_out + direct_delta)
                if (!cfg.is_priv_qcritic && cfg.is_v73_wire() && cfg.enable_cand_direct &&
                    params.grad.w_cand_direct != nullptr && in.cand_feat_bf16 != nullptr &&
                    in.desc_i8 != nullptr) {
                    const unsigned int raw_cd = static_cast<unsigned int>((TC + 255) / 256);
                    const unsigned int blk_cd = (raw_cd < 256U) ? raw_cd : 256U;
                    v72_cand_direct_bwd_kernel<<<blk_cd, 256U, 0U, stream>>>(
                        {ws.d_logits_raw_f32,
                         in.cand_feat_bf16,
                         in.desc_i8,
                         params.grad.w_cand_direct,
                         TC}
                    );
                }

                // Bias, weight & input grad for w_scorer_out [1, W]
                if (!try_launch_small_out_proj_bwd<1, 8>(
                        {ws.d_logits_raw_f32,
                         ws.sc_mid_act,
                         params.bf16.w_scorer_out,
                         ws.d_sc_mid_act,
                         params.grad.w_scorer_out,
                         params.grad.b_scorer_out,
                         TC,
                         W,
                         false},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<1U, 256U, 0U, stream>>>(
                        ws.d_logits_raw_f32,
                        params.grad.b_scorer_out,
                        TC,
                        1
                    );
                    Bf16* dlr_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(ws.d_logits_raw_f32, dlr_bf16, static_cast<Sz>(TC));
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                dlr_bf16 + static_cast<Sz>(TC),
                                0,
                                static_cast<Sz>(tc_gemm - TC) * sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero dlr pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        dlr_bf16,
                        ws.sc_mid_act,
                        params.grad.w_scorer_out
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        dlr_bf16,
                        params.bf16.w_scorer_out,
                        ws.d_sc_mid_act
                    );
                }
                wrote_d_sc_mid = true;
            }
            if (has_cand_target) {
                const unsigned int raw_ct = static_cast<unsigned int>((TC + 255) / 256);
                const unsigned int blk_ct = (raw_ct < 512U) ? raw_ct : 512U;
                const float* ct_w_sum_dev = nullptr;
                unsigned int launch_ct = blk_ct;
                if (tgt.cand_target_mask != nullptr) {
                    if (ws.bwd_scalar_scratch != nullptr) {
                        detail::ck_cuda(
                            cudaMemsetAsync(ws.bwd_scalar_scratch, 0, sizeof(float), stream),
                            "v72 zero cand_target w_sum"
                        );
                        v72_cand_target_weight_sum_kernel<<<blk_ct, 256U, 0U, stream>>>(
                            tgt.cand_target_mask,
                            TC,
                            ws.bwd_scalar_scratch
                        );
                        ct_w_sum_dev = ws.bwd_scalar_scratch;
                    } else {
                        launch_ct = 1U;
                    }
                }
                v72_cand_target_loss_bwd_kernel<<<launch_ct, 256U, 0U, stream>>>(
                    {ws.cand_target_logits,
                     tgt.cand_target_targets,
                     tgt.cand_target_mask,
                     ws.d_cand_target_f32,
                     ct_w_sum_dev,
                     TC,
                     tgt.cand_target_weight}
                );
                const bool ct_stop_grad = tgt.cand_target_stop_grad;
                if (!try_launch_small_out_proj_bwd<4, 4>(
                        {ws.d_cand_target_f32,
                         ws.sc_mid_act,
                         params.bf16.w_cand_target,
                         ct_stop_grad ? nullptr : ws.d_sc_mid_act,
                         params.grad.w_cand_target,
                         params.grad.b_cand_target,
                         TC,
                         W,
                         ct_stop_grad ? false : wrote_d_sc_mid},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                        ws.d_cand_target_f32,
                        params.grad.b_cand_target,
                        TC,
                        kV73CandTargetDim
                    );
                    Bf16* dct_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(
                        ws.d_cand_target_f32,
                        dct_bf16,
                        static_cast<Sz>(TC) * static_cast<Sz>(kV73CandTargetDim)
                    );
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                dct_bf16 + static_cast<Sz>(TC) * static_cast<Sz>(kV73CandTargetDim),
                                0,
                                static_cast<Sz>(tc_gemm - TC) * static_cast<Sz>(kV73CandTargetDim) *
                                    sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero dct pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        kV73CandTargetDim,
                        W,
                        dct_bf16,
                        ws.sc_mid_act,
                        params.grad.w_cand_target
                    );
                    if (!ct_stop_grad) {
                        detail::gemm_dx_bf16(
                            ws,
                            tc_gemm,
                            kV73CandTargetDim,
                            W,
                            dct_bf16,
                            params.bf16.w_cand_target,
                            ws.d_sc_mid_act,
                            wrote_d_sc_mid ? 1.0F : 0.0F
                        );
                    }
                }
                if (!ct_stop_grad) {
                    wrote_d_sc_mid = true;
                }
            }
            if (has_q_pub_rank4) {
                if (!try_launch_small_out_proj_bwd<4, 4>(
                        {tgt.d_actor_q_pub_rank4_logits,
                         ws.sc_mid_act,
                         params.bf16.w_q_pub_rank4,
                         ws.d_sc_mid_act,
                         params.grad.w_q_pub_rank4,
                         params.grad.b_q_pub_rank4,
                         TC,
                         W,
                         wrote_d_sc_mid},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                        tgt.d_actor_q_pub_rank4_logits,
                        params.grad.b_q_pub_rank4,
                        TC,
                        4
                    );
                    Bf16* dqp_bf16 = ws.d_sc_mid_pre;
                    run_f32_to_bf16(
                        tgt.d_actor_q_pub_rank4_logits,
                        dqp_bf16,
                        static_cast<Sz>(TC) * 4U
                    );
                    if (use_gh200 && tc_gemm > TC) {
                        detail::ck_cuda(
                            cudaMemsetAsync(
                                dqp_bf16 + static_cast<Sz>(TC) * 4U,
                                0,
                                static_cast<Sz>(tc_gemm - TC) * 4U * sizeof(Bf16),
                                stream
                            ),
                            "v72 gh200 zero dqp pad"
                        );
                    }
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        dqp_bf16,
                        ws.sc_mid_act,
                        params.grad.w_q_pub_rank4
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        dqp_bf16,
                        params.bf16.w_q_pub_rank4,
                        ws.d_sc_mid_act,
                        wrote_d_sc_mid ? 1.0F : 0.0F
                    );
                }
                wrote_d_sc_mid = true;
            }
        }

        // Deep 2nd scorer layer backward (residual + SiLU); skipped if every active head was stop-grad.
        if (wrote_d_sc_mid) {
            run_silu_bias_bwd(
                ws.sc_mid_pre,
                ws.d_sc_mid_act,
                ws.d_sc_mid_pre,
                params.grad.b_scorer_mid,
                TC,
                W
            );
            if (use_gh200 && tc_gemm > TC) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_sc_mid_pre + static_cast<Sz>(TC) * wu,
                        0,
                        static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                        stream
                    ),
                    "v72 gh200 zero d_sc_mid_pre pad"
                );
            }
            detail::gemm_dw_bf16_accum_f32(
                ws,
                tc_gemm,
                W,
                W,
                ws.d_sc_mid_pre,
                ws.sc_hact,
                params.grad.w_scorer_mid
            );
            if (use_sm120) {
                sm120::lt_gemm_bf16_sm120(
                    ws,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    W,
                    TC,
                    W,
                    params.bf16.w_scorer_mid,
                    W,
                    ws.d_sc_mid_pre,
                    W,
                    ws.d_sc_mid_pre,
                    ws.d_sc_hact,
                    W,
                    CUDA_R_16BF,
                    1.0F,
                    stream
                );
            } else if (use_gh200) {
                gh200::lt_gemm_bf16_gh200(
                    ws,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    W,
                    tc_gemm,
                    W,
                    params.bf16.w_scorer_mid,
                    W,
                    ws.d_sc_mid_pre,
                    W,
                    ws.d_sc_mid_pre,
                    ws.d_sc_hact,
                    W,
                    CUDA_R_16BF,
                    1.0F,
                    stream
                );
            } else {
                detail::gemm_dx_bf16(
                    ws,
                    TC,
                    W,
                    W,
                    ws.d_sc_mid_pre,
                    params.bf16.w_scorer_mid,
                    ws.d_sc_hact
                );
                // Add residual skip from sc_mid_pre into d_sc_hact
                launch_v72_bf16_add(
                    ws.d_sc_hact,
                    ws.d_sc_mid_pre,
                    ws.d_sc_hact,
                    static_cast<Sz>(TC) * static_cast<Sz>(W),
                    stream
                );
            }

            const bool has_hero =
                (cfg.is_v73_wire() && params.bf16.w_hero_seat != nullptr &&
                 ws.d_hero_seat_proj_bf16 != nullptr && ws.d_hero_seat_proj_f32 != nullptr);
            const bool has_cf =
                (cfg.is_v73_wire() && params.grad.w_cand_feat != nullptr &&
                 in.cand_feat_bf16 != nullptr);

            if (use_gh200 && (W & 63) == 0 && W >= 64 && al16_bwd(ws.sc_hpre) &&
                al16_bwd(ws.d_sc_hact) && al16_bwd(ws.d_tile_prim_bf16) &&
                al16_bwd(ws.d_tile_edit_bf16) && al16_bwd(ws.d_seat_proj_bf16) &&
                al16_bwd(ws.d_glob_proj_bf16) &&
                (!has_hero || al16_bwd(ws.d_hero_seat_proj_bf16)) &&
                al16_bwd(params.grad.kind_emb) && al16_bwd(params.grad.scal_emb) &&
                al16_bwd(params.grad.null_prim) && al16_bwd(params.grad.null_seat) &&
                al16_bwd(params.grad.edit_cnt_emb) && al16_bwd(params.grad.edit_red_emb) &&
                al16_bwd(params.grad.b_scorer) &&
                (!cfg.is_v73_wire() || al16_bwd(params.grad.chi_geom_emb)) &&
                (!has_cf || (al16_bwd(params.grad.w_cand_feat) && al16_bwd(in.cand_feat_bf16)))) {
                // GH200-isolated 4-warp cooperative uint4 EditScorer backward -> direct BF16 outputs.
                // 100% single-pass (kFaceSlots=28), 37.0 KiB SMEM -> 6 CTAs/SM, red.global.v4.f32!
                ensure_edit_scorer_fused_smem_carveout(cur_dev, stream);
                const unsigned int gy = static_cast<unsigned int>((W + 127) / 128);
                const int sm_cnt = query_cur_sm_count_bwd(cur_dev);
                const int max_gx = std::max(1, (sm_cnt * 6) / std::max(1, static_cast<int>(gy)));
                const unsigned int gx = static_cast<unsigned int>((B < max_gx) ? B : max_gx);
                EditScorerBwdFusedBf16Args eargs{};
                eargs.batch = B;
                eargs.width = W;
                eargs.desc_i8 = in.desc_i8;
                eargs.offsets = in.offsets;
                eargs.legal_count = in.legal_count;
                eargs.h_pre = ws.sc_hpre;
                eargs.d_h_act = ws.d_sc_hact;
                eargs.d_tile_prim_bf16_out = ws.d_tile_prim_bf16;
                eargs.d_tile_edit_bf16_out = ws.d_tile_edit_bf16;
                eargs.d_seat_proj_bf16_out = ws.d_seat_proj_bf16;
                eargs.d_glob_proj_bf16_out = ws.d_glob_proj_bf16;
                eargs.d_hero_seat_proj_bf16_out = has_hero ? ws.d_hero_seat_proj_bf16 : nullptr;
                eargs.d_kind_emb_f32_io = params.grad.kind_emb;
                eargs.d_scal_emb_f32_io = params.grad.scal_emb;
                eargs.d_null_prim_f32_io = params.grad.null_prim;
                eargs.d_null_seat_f32_io = params.grad.null_seat;
                eargs.d_edit_cnt_emb_f32_io = params.grad.edit_cnt_emb;
                eargs.d_edit_red_emb_f32_io = params.grad.edit_red_emb;
                eargs.d_chi_geom_emb_f32_io =
                    cfg.is_v73_wire() ? params.grad.chi_geom_emb : nullptr;
                eargs.d_w_cand_feat_f32_io = has_cf ? params.grad.w_cand_feat : nullptr;
                eargs.cand_feat_bf16 = has_cf ? in.cand_feat_bf16 : nullptr;
                eargs.d_b_scorer_f32_io = params.grad.b_scorer;
                v72_edit_scorer_bwd_fused_bf16_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(
                    eargs
                );
                detail::ck_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_fused_bf16");
            } else {
                // Zero FP32 projection grads before edit_scorer_bwd
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_tile_prim_f32,
                        0,
                        static_cast<Sz>(B) * 34U * wu * 4U,
                        stream
                    ),
                    "v72 zero dtp"
                );
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_tile_edit_f32,
                        0,
                        static_cast<Sz>(B) * 34U * wu * 4U,
                        stream
                    ),
                    "v72 zero dte"
                );
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_seat_proj_f32,
                        0,
                        static_cast<Sz>(B) * 4U * wu * 4U,
                        stream
                    ),
                    "v72 zero dsp"
                );
                detail::ck_cuda(
                    cudaMemsetAsync(ws.d_glob_proj_f32, 0, static_cast<Sz>(B) * wu * 4U, stream),
                    "v72 zero dgp"
                );
                if (has_hero) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            ws.d_hero_seat_proj_f32,
                            0,
                            static_cast<Sz>(B) * wu * 4U,
                            stream
                        ),
                        "v72 zero dhsp"
                    );
                }
                EditScorerV72BwdViews ebv{};
                ebv.desc_i8 = in.desc_i8;
                ebv.offsets = in.offsets;
                ebv.legal_count = in.legal_count;
                ebv.h_pre = ws.sc_hpre;
                ebv.d_h_act = ws.d_sc_hact;
                ebv.d_tile_prim_f32_io = ws.d_tile_prim_f32;
                ebv.d_tile_edit_f32_io = ws.d_tile_edit_f32;
                ebv.d_seat_proj_f32_io = ws.d_seat_proj_f32;
                ebv.d_glob_proj_f32_io = ws.d_glob_proj_f32;
                ebv.d_hero_seat_proj_f32_io = has_hero ? ws.d_hero_seat_proj_f32 : nullptr;
                ebv.d_kind_emb_f32_io = params.grad.kind_emb;
                ebv.d_scal_emb_f32_io = params.grad.scal_emb;
                ebv.d_null_prim_f32_io = params.grad.null_prim;
                ebv.d_null_seat_f32_io = params.grad.null_seat;
                ebv.d_edit_cnt_emb_f32_io = params.grad.edit_cnt_emb;
                ebv.d_edit_red_emb_f32_io = params.grad.edit_red_emb;
                ebv.d_chi_geom_emb_f32_io = cfg.is_v73_wire() ? params.grad.chi_geom_emb : nullptr;
                ebv.d_w_cand_feat_f32_io = has_cf ? params.grad.w_cand_feat : nullptr;
                ebv.cand_feat_bf16 = has_cf ? in.cand_feat_bf16 : nullptr;
                ebv.d_b_scorer_f32_io = params.grad.b_scorer;

                if (!(use_gh200 &&
                      gh200::try_launch_v72_edit_scorer_bwd_gh200({B, W}, ebv, stream))) {
                    launch_v72_edit_scorer_bwd({B, W}, ebv, stream);
                }

                run_f32_to_bf16(
                    ws.d_tile_prim_f32,
                    ws.d_tile_prim_bf16,
                    static_cast<Sz>(B) * 34U * wu
                );
                run_f32_to_bf16(
                    ws.d_tile_edit_f32,
                    ws.d_tile_edit_bf16,
                    static_cast<Sz>(B) * 34U * wu
                );
                run_f32_to_bf16(
                    ws.d_seat_proj_f32,
                    ws.d_seat_proj_bf16,
                    static_cast<Sz>(B) * 4U * wu
                );
                run_f32_to_bf16(ws.d_glob_proj_f32, ws.d_glob_proj_bf16, static_cast<Sz>(B) * wu);
                if (has_hero) {
                    run_f32_to_bf16(
                        ws.d_hero_seat_proj_f32,
                        ws.d_hero_seat_proj_bf16,
                        static_cast<Sz>(B) * wu
                    );
                }
            }

            if (has_hero) {
                const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
                const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
                v72_bwd_extract_hero_seat_kernel<<<blk_hs, 256U, 0U, stream>>>(
                    ws.seats,
                    ws.d_tmp_w0,
                    B,
                    W
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                    "v72 gh200 scorer dw ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                    "v72 gh200 scorer dw wait"
                );
            }
            run_dw_gemm(
                B * 34,
                W,
                W,
                ws.d_tile_prim_bf16,
                ws.tiles,
                params.grad.w_tile_prim,
                dw_stream
            );
            run_dw_gemm(
                B * 34,
                W,
                W,
                ws.d_tile_edit_bf16,
                ws.tiles,
                params.grad.w_tile_edit,
                dw_stream
            );
            run_dw_gemm(B * 4, W, W, ws.d_seat_proj_bf16, ws.seats, params.grad.w_seat, dw_stream);
            run_dw_gemm(B, W, W, ws.d_glob_proj_bf16, ws.glob, params.grad.w_glob, dw_stream);
            if (has_hero) {
                run_dw_gemm(
                    B,
                    W,
                    W,
                    ws.d_hero_seat_proj_bf16,
                    ws.d_tmp_w0,
                    params.grad.w_hero_seat,
                    dw_stream
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
                    "v72 gh200 scorer dw done"
                );
            }

            detail::gemm_dx_bf16(
                ws,
                B * 34,
                W,
                W,
                ws.d_tile_prim_bf16,
                params.bf16.w_tile_prim,
                ws.d_tiles_bf16,
                0.0F
            );
            detail::gemm_dx_bf16(
                ws,
                B * 34,
                W,
                W,
                ws.d_tile_edit_bf16,
                params.bf16.w_tile_edit,
                ws.d_tiles_bf16,
                1.0F
            );
            detail::gemm_dx_bf16(
                ws,
                B * 4,
                W,
                W,
                ws.d_seat_proj_bf16,
                params.bf16.w_seat,
                ws.d_seats_bf16,
                0.0F
            );
            detail::gemm_dx_bf16(
                ws,
                B,
                W,
                W,
                ws.d_glob_proj_bf16,
                params.bf16.w_glob,
                ws.d_glob_bf16,
                0.0F
            );
            if (has_hero) {
                detail::gemm_dx_bf16(
                    ws,
                    B,
                    W,
                    W,
                    ws.d_hero_seat_proj_bf16,
                    params.bf16.w_hero_seat,
                    ws.d_tmp_w1,
                    0.0F
                );
            }
            if (gh200_direct_store_d_enc) {
                const unsigned int blk_y = static_cast<unsigned int>((39 * (W >> 3) + 255) / 256);
                v72_scatter_store_slices_kernel<<<
                    dim3(static_cast<unsigned int>(B), blk_y),
                    256U,
                    0U,
                    stream>>>(
                    B,
                    W,
                    ws.d_tiles_bf16,
                    ws.d_seats_bf16,
                    ws.d_glob_bf16,
                    ws.d_encoded_f32,
                    has_hero ? ws.d_tmp_w1 : nullptr
                );
                detail::ck_cuda(cudaGetLastError(), "v72_scatter_store_slices");
            } else {
                launch_v72_scatter_add_slices(
                    B,
                    W,
                    {ws.d_tiles_bf16, ws.d_seats_bf16, ws.d_glob_bf16, ws.d_encoded_f32},
                    stream
                );
                if (has_hero) {
                    const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
                    const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
                    v72_scatter_hero_seat_grad_kernel<<<blk_hs, 256U, 0U, stream>>>(
                        ws.d_tmp_w1,
                        ws.d_encoded_f32,
                        B,
                        W
                    );
                }
            }
            if (use_stream_dw) {
                // Join scorer dW before downstream belief heads reuse d_tile_prim_bf16 / d_tile_edit_bf16.
                detail::ck_cuda(
                    cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
                    "v72 gh200 scorer dw join"
                );
                dw_join_guard.pending = false;
            }
        }
    }

    // 2. PMA-4 + SimBaV2 4-Seat Critic (+ HL-Gauss) Loss & Backward
    const bool has_rk4 = !in.skip_value_head &&
        ((tgt.rank4_targets != nullptr || tgt.rank4_soft_targets != nullptr) &&
         tgt.rank4_weight > 0.0F);
    const bool has_hlg =
        !in.skip_value_head && (tgt.hlgauss_targets != nullptr && tgt.hlgauss_weight > 0.0F);
    if (has_rk4 || has_hlg) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.d_cr_h2, 0, static_cast<Sz>(B) * wu * sizeof(Bf16), stream),
            "v72 zero d_cr_h2"
        );
        if (has_rk4) {
            (use_gh200 ? launch_v72_rank4_ce_loss_bwd_multi_cta : launch_v72_rank4_ce_loss_bwd)(
                {B, tgt.rank4_weight},
                ws.rank4_logits,
                tgt.rank4_targets,
                ws.d_rank4_f32,
                d_loss_slots7 ? (d_loss_slots7 + 2) : nullptr,
                stream,
                tgt.rank4_soft_targets
            );
            v72_reduce_bias_f32_kernel<<<16U, 256U, 0U, stream>>>(
                ws.d_rank4_f32,
                params.grad.b_rank4,
                B,
                16
            );
            Bf16* drk_b = ws.d_cr_sb_res;  // B*W >= B*16
            run_f32_to_bf16(ws.d_rank4_f32, drk_b, static_cast<Sz>(B) * 16U);
            detail::gemm_dw_bf16_accum_f32(ws, B, 16, W, drk_b, ws.cr_h2, params.grad.w_rank4);
            detail::gemm_dx_bf16(ws, B, 16, W, drk_b, params.bf16.w_rank4, ws.d_cr_h2, 1.0F);
        }
        if (has_hlg) {
            if (tgt.hlgauss_soft_blend_bf16 != nullptr && tgt.hlgauss_soft_blend_beta > 0.0F) {
                const unsigned int hlg_blks = static_cast<unsigned int>((B + 7) / 8);
                v72_hlgauss_soft_blend_loss_bwd_kernel<<<hlg_blks, 256U, 0U, stream>>>(
                    {ws.hlgauss_logits,
                     tgt.hlgauss_targets,
                     tgt.hlgauss_mask,
                     tgt.hlgauss_soft_blend_bf16,
                     ws.d_hlgauss_f32,
                     d_loss_slots7 ? (d_loss_slots7 + 3) : nullptr,
                     B,
                     cfg.hl_gauss_bins,
                     kV72HlGaussMin,
                     kV72HlGaussMax,
                     kV72HlGaussSigma,
                     tgt.hlgauss_weight,
                     tgt.hlgauss_soft_blend_beta}
                );
                detail::ck_cuda(cudaGetLastError(), "v72_hlgauss_soft_blend_loss_bwd");
            } else {
                hydra3::kernels::v8::launch_v8_hl_gauss_loss_bwd(
                    {B,
                     cfg.hl_gauss_bins,
                     kV72HlGaussMin,
                     kV72HlGaussMax,
                     kV72HlGaussSigma,
                     tgt.hlgauss_weight},
                    ws.hlgauss_logits,
                    tgt.hlgauss_targets,
                    tgt.hlgauss_mask,
                    ws.d_hlgauss_f32,
                    d_loss_slots7 ? (d_loss_slots7 + 3) : nullptr,
                    stream
                );
            }
            v72_reduce_bias_f32_kernel<<<
                static_cast<unsigned int>(cfg.hl_gauss_bins),
                256U,
                0U,
                stream>>>(ws.d_hlgauss_f32, params.grad.b_hlgauss, B, cfg.hl_gauss_bins);
            Bf16* dhlg_b = ws.d_cr_sb_res;
            run_f32_to_bf16(
                ws.d_hlgauss_f32,
                dhlg_b,
                static_cast<Sz>(B) * static_cast<Sz>(cfg.hl_gauss_bins)
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B,
                cfg.hl_gauss_bins,
                W,
                dhlg_b,
                ws.cr_h2,
                params.grad.w_hlgauss
            );
            detail::gemm_dx_bf16(
                ws,
                B,
                cfg.hl_gauss_bins,
                W,
                dhlg_b,
                params.bf16.w_hlgauss,
                ws.d_cr_h2,
                1.0F
            );
        }

        // SimBaV2 Hyper-MLP backward: block LERP+L2Norm -> w_sb2 -> ReLU -> w_sb1 (accum into skip d_cr_h0).
        hydra3::kernels::v8::launch_v8_simbav2_block_bwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.d_cr_h2,
             ws.cr_h0,
             ws.cr_sb2_res,
             params.f32.alpha_sb1,
             ws.cr_sb1_rstd,
             ws.d_cr_h0,
             ws.d_cr_sb_res,
             params.grad.alpha_sb1},
            stream
        );
        detail::gemm_dw_bf16_accum_f32(ws, B, W, W, ws.d_cr_sb_res, ws.cr_h1, params.grad.w_sb2);
        detail::gemm_dx_bf16(ws, B, W, W, ws.d_cr_sb_res, params.bf16.w_sb2, ws.d_cr_h1);
        const Sz cr_numel = static_cast<Sz>(B) * wu;
        const unsigned int blk_sb_relu = static_cast<unsigned int>((cr_numel + 255U) / 256U);
        v72_relu_bf16_bwd_kernel<<<blk_sb_relu, 256U, 0U, stream>>>(
            ws.cr_sb1_res,
            ws.d_cr_h1,
            ws.d_cr_sb_res,
            cr_numel
        );
        detail::gemm_dw_bf16_accum_f32(ws, B, W, W, ws.d_cr_sb_res, ws.cr_h0, params.grad.w_sb1);
        detail::gemm_dx_bf16(ws, B, W, W, ws.d_cr_sb_res, params.bf16.w_sb1, ws.d_cr_h0, 1.0F);

        // Recompute cr_h0 pre-activation (small [B, W] GEMM) for exact SiLU bwd -> d_pma_pooled
        detail::gemm_fwd_bf16(
            ws,
            B,
            W,
            4 * W,
            ws.pma_pooled,
            params.bf16.w_critic_in,
            ws.d_cr_sb_res
        );
        const unsigned int blk_cr =
            static_cast<unsigned int>((static_cast<Sz>(B) * wu + 255U) / 256U);
        v72_add_bias_bf16_kernel<<<blk_cr, 256U, 0U, stream>>>(
            ws.d_cr_sb_res,
            params.bf16.b_critic_in,
            ws.d_cr_h2,
            B,
            W
        );
        run_silu_bias_bwd(ws.d_cr_h2, ws.d_cr_h0, ws.d_cr_sb_res, params.grad.b_critic_in, B, W);
        detail::gemm_dw_bf16_accum_f32(
            ws,
            B,
            W,
            4 * W,
            ws.d_cr_sb_res,
            ws.pma_pooled,
            params.grad.w_critic_in
        );
        detail::gemm_dx_bf16(
            ws,
            B,
            W,
            4 * W,
            ws.d_cr_sb_res,
            params.bf16.w_critic_in,
            ws.d_pma_pooled
        );
        if (!(use_sm120 &&
              sm120::try_launch_v72_pma4_pool_bwd_sm120(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded,
                   params.bf16.pma_seeds,
                   ws.pma_attn_w,
                   ws.d_pma_pooled,
                   ws.d_encoded_f32,
                   params.grad.pma_seeds},
                  stream
              )) &&
            !(use_gh200 &&
              gh200::try_launch_v72_pma4_pool_bwd_gh200(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded,
                   params.bf16.pma_seeds,
                   ws.pma_attn_w,
                   ws.d_pma_pooled,
                   ws.d_encoded_f32,
                   params.grad.pma_seeds},
                  stream
              ))) {
            launch_v72_pma4_pool_bwd(
                {B, S, W, cfg.pma_seeds},
                {ws.encoded,
                 params.bf16.pma_seeds,
                 ws.pma_attn_w,
                 ws.d_pma_pooled,
                 ws.d_encoded_f32,
                 params.grad.pma_seeds},
                stream
            );
        }
    }

    // 3. Belief Heads Loss & Backward (Actor only: B1_CD1 + B2a + B2b)
    if (!cfg.is_priv_qcritic && !in.skip_belief_heads) {
        if (tgt.b1_target_counts != nullptr && in.cd1_row_sums_4 != nullptr &&
            in.cd1_col_sums_37 != nullptr && tgt.b1_weight > 0.0F) {
            // Scale B1 loss & Schur VJP by exact active hero count (row_sum > 0) so League masking
            // never dilutes B1 gradients or telemetry.
            const float* b1_scale_dev = nullptr;
            const float* b1_rescale_dev = nullptr;
            if (ws.bwd_scalar_scratch != nullptr) {
                v72_b1_active_scale_kernel<<<1U, 256U, 0U, stream>>>(
                    in.cd1_row_sums_4,
                    B,
                    tgt.b1_weight,
                    ws.bwd_scalar_scratch
                );
                b1_scale_dev = ws.bwd_scalar_scratch;
                b1_rescale_dev = ws.bwd_scalar_scratch + 1;
            }
            // Use tikhonov_damp=1e-3 (well above FP32 ULP of wall Laplacian s33~50) to pin the
            // Laplacian [1,1,1,1] gauge mode cleanly without Cholesky cancellation in FP32.
            hydra3::kernels::v8::Cd1SchurBwdConfig cd1_bwd_cfg{};
            cd1_bwd_cfg.batch = B;
            cd1_bwd_cfg.tikhonov_damp = 1.0e-3F;
            cd1_bwd_cfg.box_eps = 1.0e-6F;
            cd1_bwd_cfg.loss_scale = tgt.b1_weight / static_cast<float>(B);
            cd1_bwd_cfg.fused_kl_mode = true;
            cd1_bwd_cfg.normalize_by_unseen = true;
            if (d_loss_slots7 != nullptr) {
                const Sz b1_elems = static_cast<Sz>(B) * 148U;
                const unsigned int blk_l = static_cast<unsigned int>((b1_elems + 255U) / 256U);
                v72_b1_kl_loss_kernel<<<blk_l, 256U, 0U, stream>>>(
                    ws.b1_probs,
                    tgt.b1_target_counts,
                    in.cd1_row_sums_4,
                    d_loss_slots7 + 4,
                    cd1_bwd_cfg.loss_scale,
                    b1_elems,
                    b1_scale_dev
                );
            }
            hydra3::kernels::v8::launch_v8_cd1_schur_4x4_vjp_bwd(
                cd1_bwd_cfg,
                {ws.b1_probs,
                 in.cd1_row_sums_4,
                 in.cd1_col_sums_37,
                 nullptr,
                 tgt.b1_target_counts,
                 ws.d_b1_logits_f32},
                stream
            );
            const bool b1_fused_gh200 =
                (use_gh200 && (W & 7) == 0 && al16_bwd(ws.d_b1_logits_f32) &&
                 al16_bwd(ws.b1_seat_p) && al16_bwd(ws.b1_tile_p) &&
                 al16_bwd(ws.d_tile_prim_bf16) && al16_bwd(ws.d_b1_tile_p_f32) &&
                 al16_bwd(ws.encoded) && al16_bwd(ws.d_tiles_bf16) &&
                 al16_bwd(ws.d_tile_edit_bf16) && al16_bwd(ws.d_tmp_w0) &&
                 al16_bwd(ws.d_encoded_f32));
            Bf16* b1_zones_tok = ws.d_tiles_bf16;
            Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * wu;
            Bf16* d_zones_out = ws.d_tile_edit_bf16;
            Bf16* d_red5_out = ws.d_tile_edit_bf16 + static_cast<Sz>(B) * 4U * wu;
            Bf16* d_b1_tiles_out =
                ws.d_tmp_w0;  // B*39*W >= B*34*W (no overlap with d_tile_edit_bf16)

            if (b1_fused_gh200) {
                Bf16* d_b1s_bf16 = ws.d_tile_prim_bf16;
                Bf16* dt34_b = reinterpret_cast<Bf16*>(ws.d_b1_tile_p_f32);
                Bf16* dt3_b = dt34_b + static_cast<Sz>(B) * 34U * kV72BeliefRank;
                const int sm_cnt = query_cur_sm_count_bwd(cur_dev);
                const int max_b1_blks = std::max(1, sm_cnt * 6);
                const unsigned int b1_blks =
                    static_cast<unsigned int>((B < max_b1_blks) ? B : max_b1_blks);
                v72_b1_bilinear_bwd_fused_bf16_kernel<<<b1_blks, 128U, 0U, stream>>>(
                    {ws.d_b1_logits_f32,
                     ws.b1_seat_p,
                     ws.b1_tile_p,
                     d_b1s_bf16,
                     dt34_b,
                     dt3_b,
                     params.grad.b1_bias,
                     b1_rescale_dev,
                     B}
                );
                v72_b1_regather_tokens_vec8_kernel<<<
                    static_cast<unsigned int>(B),
                    256U,
                    0U,
                    stream>>>(ws.encoded, b1_zones_tok, b1_red5_tok, B, W);
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 4,
                    kV72BeliefRank,
                    W,
                    d_b1s_bf16,
                    b1_zones_tok,
                    params.grad.w_b1_seat
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 4,
                    kV72BeliefRank,
                    W,
                    d_b1s_bf16,
                    params.bf16.w_b1_seat,
                    d_zones_out
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 34,
                    kV72BeliefRank,
                    W,
                    dt34_b,
                    ws.tiles,
                    params.grad.w_b1_tile
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 34,
                    kV72BeliefRank,
                    W,
                    dt34_b,
                    params.bf16.w_b1_tile,
                    d_b1_tiles_out
                );
                for (int r = 0; r < 3; ++r) {
                    const Sz r_off_b = static_cast<Sz>(r) * static_cast<Sz>(B);
                    detail::gemm_dx_bf16(
                        ws,
                        B,
                        kV72BeliefRank,
                        W,
                        dt3_b + r_off_b * kV72BeliefRank,
                        params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                        d_red5_out + r_off_b * wu
                    );
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        B,
                        kV72BeliefRank,
                        W,
                        dt3_b + r_off_b * kV72BeliefRank,
                        b1_red5_tok + r_off_b * wu,
                        params.grad.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu
                    );
                }
                const unsigned int blk_y = static_cast<unsigned int>((39 * (W >> 3) + 255) / 256);
                v72_b1_scatter_all_gh200_kernel<<<
                    dim3(static_cast<unsigned int>(B), blk_y),
                    256U,
                    0U,
                    stream>>>({d_b1_tiles_out, d_zones_out, d_red5_out, ws.d_encoded_f32, B, W});
            } else {
                v72_b1_bilinear_bwd_kernel<<<static_cast<unsigned int>(B), 128U, 0U, stream>>>(
                    ws.d_b1_logits_f32,
                    ws.b1_seat_p,
                    ws.b1_tile_p,
                    ws.d_b1_seat_p_f32,
                    ws.d_b1_tile_p_f32,
                    params.grad.b1_bias,
                    B,
                    b1_rescale_dev
                );

                const unsigned int blk_g =
                    static_cast<unsigned int>((static_cast<Sz>(B) * 7U * wu + 255U) / 256U);
                v72_b1_regather_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                    ws.encoded,
                    b1_zones_tok,
                    b1_red5_tok,
                    B,
                    W
                );

                // Seat projection dW & dX
                Bf16* d_b1s_bf16 = ws.d_tile_prim_bf16;
                run_f32_to_bf16(
                    ws.d_b1_seat_p_f32,
                    d_b1s_bf16,
                    static_cast<Sz>(B) * 4U * kV72BeliefRank
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 4,
                    kV72BeliefRank,
                    W,
                    d_b1s_bf16,
                    b1_zones_tok,
                    params.grad.w_b1_seat
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 4,
                    kV72BeliefRank,
                    W,
                    d_b1s_bf16,
                    params.bf16.w_b1_seat,
                    d_zones_out
                );

                // Unpack d_b1_tile_p [B, 37, 128] -> dt34 [B, 34, 128] & dt3 [B, 3, 128]
                float* dt34_f = ws.d_tile_prim_f32;
                float* dt3_f = ws.d_tile_prim_f32 + static_cast<Sz>(B) * 34U * kV72BeliefRank;
                const unsigned int blk_u = static_cast<unsigned int>(
                    (static_cast<Sz>(B) * 37U * kV72BeliefRank + 255U) / 256U
                );
                v72_b1_unpack_dtiles37_kernel<<<blk_u, 256U, 0U, stream>>>(
                    ws.d_b1_tile_p_f32,
                    dt34_f,
                    dt3_f,
                    B
                );
                Bf16* dt34_b = ws.d_tile_prim_bf16;
                run_f32_to_bf16(dt34_f, dt34_b, static_cast<Sz>(B) * 34U * kV72BeliefRank);
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 34,
                    kV72BeliefRank,
                    W,
                    dt34_b,
                    ws.tiles,
                    params.grad.w_b1_tile
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 34,
                    kV72BeliefRank,
                    W,
                    dt34_b,
                    params.bf16.w_b1_tile,
                    d_b1_tiles_out
                );
                launch_v72_scatter_add_slices(
                    B,
                    W,
                    {d_b1_tiles_out, nullptr, nullptr, ws.d_encoded_f32},
                    stream
                );

                // Red5 dW & dX: contiguous [3, B, W] & [3, B, 128] -> standard TensorCore GEMMs!
                Bf16* dt3_b = ws.d_tile_prim_bf16;
                run_f32_to_bf16(dt3_f, dt3_b, static_cast<Sz>(B) * 3U * kV72BeliefRank);
                for (int r = 0; r < 3; ++r) {
                    const Sz r_off_b = static_cast<Sz>(r) * static_cast<Sz>(B);
                    detail::gemm_dx_bf16(
                        ws,
                        B,
                        kV72BeliefRank,
                        W,
                        dt3_b + r_off_b * kV72BeliefRank,
                        params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                        d_red5_out + r_off_b * wu
                    );
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        B,
                        kV72BeliefRank,
                        W,
                        dt3_b + r_off_b * kV72BeliefRank,
                        b1_red5_tok + r_off_b * wu,
                        params.grad.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu
                    );
                }
                v72_b1_scatter_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                    d_zones_out,
                    d_red5_out,
                    ws.d_encoded_f32,
                    B,
                    W
                );
            }
        }

        const bool has_b2_wait = (tgt.b2_wait_targets != nullptr && tgt.b2_wait_weight > 0.0F);
        const bool has_b2_danger =
            (tgt.b2_danger_targets != nullptr && tgt.b2_danger_weight > 0.0F);
        const bool want_reading =
            (cfg.enable_reading_heads && tgt.read_target_weight > 0.0F && B > 0);
        const bool has_read_opp =
            (want_reading && tgt.read_opp_targets != nullptr && params.bf16.w_read_opp != nullptr &&
             ws.read_opp_logits != nullptr && ws.d_read_opp_f32 != nullptr);
        const bool has_read_tile =
            (want_reading && tgt.read_tile_targets != nullptr &&
             params.bf16.w_read_tile != nullptr && ws.read_tile_logits != nullptr &&
             ws.d_read_tile_f32 != nullptr);

        if (has_b2_wait) {
            (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
                {B * 102, tgt.b2_wait_weight, tgt.b2_pos_weight},
                ws.b2_wait_logits,
                tgt.b2_wait_targets,
                ws.d_b2_wait_f32,
                d_loss_slots7 ? (d_loss_slots7 + 5) : nullptr,
                stream
            );
        }
        if (has_b2_danger) {
            (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
                {B * 102, tgt.b2_danger_weight, tgt.b2_pos_weight},
                ws.b2_danger_logits,
                tgt.b2_danger_targets,
                ws.d_b2_danger_f32,
                d_loss_slots7 ? (d_loss_slots7 + 6) : nullptr,
                stream
            );
        }
        int* read_n_act2 = nullptr;
        if ((has_read_opp || has_read_tile) && ws.bwd_scalar_scratch != nullptr) {
            detail::ck_cuda(
                cudaMemsetAsync(ws.bwd_scalar_scratch, 0, 2U * sizeof(int), stream),
                "v72 zero reading active counts"
            );
            read_n_act2 = reinterpret_cast<int*>(ws.bwd_scalar_scratch);
            const int opp_rows = has_read_opp ? (B * 3) : 0;
            const int tile_rows = has_read_tile ? (B * 34) : 0;
            const int max_rows = (opp_rows > tile_rows) ? opp_rows : tile_rows;
            const unsigned int raw_cnt = static_cast<unsigned int>((max_rows + 255) / 256);
            const unsigned int blk_cnt = (raw_cnt < 512U) ? raw_cnt : 512U;
            v72_reading_count_active_kernel<<<blk_cnt, 256U, 0U, stream>>>(
                has_read_opp ? tgt.read_opp_targets : nullptr,
                opp_rows,
                has_read_tile ? tgt.read_tile_targets : nullptr,
                tile_rows,
                read_n_act2
            );
        }
        if (has_read_tile) {
            const int* tile_n_act_dev = (read_n_act2 != nullptr) ? (read_n_act2 + 1) : nullptr;
            const unsigned int raw_tile = static_cast<unsigned int>((B * 34 + 255) / 256);
            const unsigned int blk_tile_loss =
                (tile_n_act_dev != nullptr) ? ((raw_tile < 512U) ? raw_tile : 512U) : 1U;
            v72_reading_tile_loss_bwd_kernel<<<blk_tile_loss, 256U, 0U, stream>>>(
                {ws.read_tile_logits,
                 tgt.read_tile_targets,
                 ws.d_read_tile_f32,
                 tile_n_act_dev,
                 B * 34,
                 tgt.read_target_weight}
            );
        }

        const bool tile_heads_fused = (has_b2_wait || has_b2_danger || has_read_tile) &&
            try_launch_b2_proj_bwd_scatter(
                                          {ws.tiles,
                                           has_b2_wait ? ws.d_b2_wait_f32 : nullptr,
                                           has_b2_wait ? params.bf16.w_b2_wait : nullptr,
                                           has_b2_wait ? params.grad.w_b2_wait : nullptr,
                                           has_b2_wait ? params.grad.b_b2_wait : nullptr,
                                           has_b2_danger ? ws.d_b2_danger_f32 : nullptr,
                                           has_b2_danger ? params.bf16.w_b2_danger : nullptr,
                                           has_b2_danger ? params.grad.w_b2_danger : nullptr,
                                           has_b2_danger ? params.grad.b_b2_danger : nullptr,
                                           has_read_tile ? ws.d_read_tile_f32 : nullptr,
                                           has_read_tile ? params.bf16.w_read_tile : nullptr,
                                           has_read_tile ? params.grad.w_read_tile : nullptr,
                                           has_read_tile ? params.grad.b_read_tile : nullptr,
                                           ws.d_encoded_f32,
                                           B,
                                           W},
                                          stream
            );
        if (!tile_heads_fused && (has_b2_wait || has_b2_danger)) {
            auto run_b2_bwd_proj =
                [&](const float* d_logits, const Bf16* w_bf16, float* dw_f32, float* db_f32) {
                    float* d_b34_3 = ws.d_tile_prim_f32;
                    const unsigned int blk = static_cast<unsigned int>((B * 102 + 255) / 256);
                    v72_b2_untranspose_bwd_kernel<<<blk, 256U, 0U, stream>>>(
                        d_logits,
                        d_b34_3,
                        db_f32,
                        B
                    );
                    Bf16* d_b34_3_bf = ws.d_tile_prim_bf16;
                    run_f32_to_bf16(d_b34_3, d_b34_3_bf, static_cast<Sz>(B) * 102U);
                    detail::gemm_dw_bf16_accum_f32(ws, B * 34, 3, W, d_b34_3_bf, ws.tiles, dw_f32);
                    detail::gemm_dx_bf16(ws, B * 34, 3, W, d_b34_3_bf, w_bf16, ws.d_tiles_bf16);
                    launch_v72_scatter_add_slices(
                        B,
                        W,
                        {ws.d_tiles_bf16, nullptr, nullptr, ws.d_encoded_f32},
                        stream
                    );
                };
            if (has_b2_wait) {
                run_b2_bwd_proj(
                    ws.d_b2_wait_f32,
                    params.bf16.w_b2_wait,
                    params.grad.w_b2_wait,
                    params.grad.b_b2_wait
                );
            }
            if (has_b2_danger) {
                run_b2_bwd_proj(
                    ws.d_b2_danger_f32,
                    params.bf16.w_b2_danger,
                    params.grad.w_b2_danger,
                    params.grad.b_b2_danger
                );
            }
        }

        // Optional Actor ReadingTarget aux heads backward (opp [B, 3, 8] + fallback tile [B, 34, 3])
        if (has_read_opp) {
            const int* opp_n_act_dev = (read_n_act2 != nullptr) ? (read_n_act2 + 0) : nullptr;
            const unsigned int raw_opp = static_cast<unsigned int>((B * 3 + 127) / 128);
            const unsigned int blk_opp_loss =
                (opp_n_act_dev != nullptr) ? ((raw_opp < 512U) ? raw_opp : 512U) : 1U;
            v72_reading_opp_loss_bwd_kernel<<<blk_opp_loss, 128U, 0U, stream>>>(
                {ws.read_opp_logits,
                 tgt.read_opp_targets,
                 ws.d_read_opp_f32,
                 opp_n_act_dev,
                 B * 3,
                 tgt.read_target_weight}
            );
            if (!try_launch_read_opp_proj_bwd_scatter(
                    {ws.d_read_opp_f32,
                     ws.seats,
                     params.bf16.w_read_opp,
                     ws.d_encoded_f32,
                     params.grad.w_read_opp,
                     params.grad.b_read_opp,
                     B,
                     W},
                    stream
                )) {
                Bf16* opp_seats_buf = ws.d_tiles_bf16;
                Bf16* d_opp_seats_bf16 = ws.d_tile_edit_bf16;
                const Sz tot_opp_v8 = static_cast<Sz>(B) * 3U * static_cast<Sz>(W >> 3);
                const unsigned int blk_opp = static_cast<unsigned int>((tot_opp_v8 + 255U) / 256U);
                v72_bwd_extract_opp_seats_kernel<<<blk_opp, 256U, 0U, stream>>>(
                    ws.seats,
                    opp_seats_buf,
                    B,
                    W
                );
                if (!try_launch_small_out_proj_bwd<8, 2>(
                        {ws.d_read_opp_f32,
                         opp_seats_buf,
                         params.bf16.w_read_opp,
                         d_opp_seats_bf16,
                         params.grad.w_read_opp,
                         params.grad.b_read_opp,
                         B * 3,
                         W,
                         false},
                        stream
                    )) {
                    v72_reduce_bias_f32_kernel<<<
                        static_cast<unsigned int>(kV73ReadingOppDim),
                        256U,
                        0U,
                        stream>>>(
                        ws.d_read_opp_f32,
                        params.grad.b_read_opp,
                        B * 3,
                        kV73ReadingOppDim
                    );
                    Bf16* dro_bf = ws.d_tile_prim_bf16;
                    run_f32_to_bf16(
                        ws.d_read_opp_f32,
                        dro_bf,
                        static_cast<Sz>(B) * 3U * static_cast<Sz>(kV73ReadingOppDim)
                    );
                    detail::gemm_dw_bf16_accum_f32(
                        ws,
                        B * 3,
                        kV73ReadingOppDim,
                        W,
                        dro_bf,
                        opp_seats_buf,
                        params.grad.w_read_opp
                    );
                    detail::gemm_dx_bf16(
                        ws,
                        B * 3,
                        kV73ReadingOppDim,
                        W,
                        dro_bf,
                        params.bf16.w_read_opp,
                        d_opp_seats_bf16
                    );
                }
                v72_scatter_opp_seats_grad_kernel<<<blk_opp, 256U, 0U, stream>>>(
                    d_opp_seats_bf16,
                    ws.d_encoded_f32,
                    B,
                    W
                );
            }
        }
        if (has_read_tile && !tile_heads_fused) {
            if (!try_launch_small_out_proj_bwd<3, 4>(
                    {ws.d_read_tile_f32,
                     ws.tiles,
                     params.bf16.w_read_tile,
                     ws.d_tiles_bf16,
                     params.grad.w_read_tile,
                     params.grad.b_read_tile,
                     B * 34,
                     W,
                     false},
                    stream
                )) {
                v72_reduce_bias_f32_kernel<<<
                    static_cast<unsigned int>(kV73ReadingTileDim),
                    256U,
                    0U,
                    stream>>>(
                    ws.d_read_tile_f32,
                    params.grad.b_read_tile,
                    B * 34,
                    kV73ReadingTileDim
                );
                Bf16* drt_bf = ws.d_tile_prim_bf16;
                run_f32_to_bf16(
                    ws.d_read_tile_f32,
                    drt_bf,
                    static_cast<Sz>(B) * 34U * static_cast<Sz>(kV73ReadingTileDim)
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 34,
                    kV73ReadingTileDim,
                    W,
                    drt_bf,
                    ws.tiles,
                    params.grad.w_read_tile
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 34,
                    kV73ReadingTileDim,
                    W,
                    drt_bf,
                    params.bf16.w_read_tile,
                    ws.d_tiles_bf16
                );
            }
            launch_v72_scatter_add_slices(
                B,
                W,
                {ws.d_tiles_bf16, nullptr, nullptr, ws.d_encoded_f32},
                stream
            );
        }
    }

    // 4-6a. Final Norm + Backbone Reverse Pass + Stem/EgProj Backward
    //       On sm_120, process contiguous L2-resident chunks so d_res_hist, d_tmp_*,
    //       ffn_gu, and qgkv stay inside RTX 5070's 48 MB L2 cache; on other GPUs chunk_b == B.
    auto run_rmsnorm_bwd = [&](const RmsNormV72Config& rcfg, const RmsNormV72BwdViews& rv) {
        if (use_sm120 && sm120::try_launch_v72_rmsnorm_bwd_sm120(rcfg, rv, stream)) {
            return;
        }
        if (use_gh200 && gh200::try_launch_v72_rmsnorm_bwd_gh200(rcfg, rv, stream)) {
            return;
        }
        launch_v72_rmsnorm_bwd(rcfg, rv, stream);
    };
    auto run_attnres_bwd = [&](const BlockAttnResV72Config& acfg,
                               const BlockAttnResV72BwdBf16Views& av,
                               const Bf16* skip_src = nullptr,
                               bool overwrite_all = false) {
        if (use_sm120 &&
            sm120::try_launch_v72_block_attnres_bwd_bf16_sm120(
                acfg,
                av,
                {skip_src, overwrite_all},
                stream
            )) {
            return;
        }
        if (use_gh200 &&
            gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
                acfg,
                av,
                {skip_src, overwrite_all},
                stream
            )) {
            return;
        }
        launch_v72_block_attnres_bwd_bf16(acfg, av, stream);
    };
    const int eff_d = cfg.effective_depth();
    const int sub_fin = 2 * eff_d;
    const Sz hu = static_cast<Sz>(H);
    const Sz fu = static_cast<Sz>(F);
    const bool has_eg =
        (cfg.enable_event_gru && in.events_u32 != nullptr && in.event_lens != nullptr &&
         in.event_seq_len > 0);
    // On sm_120 and gh200 with BlockAttnRes and eff_d <= 6 (ns <= 4), sub_fin initializes all
    // block-boundary slots via overwrite_all=true and each non-boundary slot fuses its skip read
    // directly, eliminating the d_res_hist memset AND all backward v72_bf16_add launches!
    const bool fast_ar_bwd =
        ((use_sm120 || use_gh200) && cfg.enable_attn_res && W <= 512 && (W & 7) == 0 &&
         sub_fin <= 12);
    const int chunk_b = use_sm120 ? sm120::v72_sm120_backbone_chunk_batch(B, F)
                                  : (use_gh200 ? gh200::v72_gh200_backbone_chunk_batch(B, F) : B);
    const bool allow_gh200_graph = use_gh200 && gh200_backbone_graph_enabled() &&
        stream != nullptr && params.weight_bf16 != nullptr && params.grad_f32 != nullptr &&
        ws.arena != nullptr;
    const int min_graph_warmup = has_eg ? 13 : ((12 / std::max(1, eff_d)) + 1);
    // GH200 W==256 multi-subchunk single-graph backward: captures all B/chunk_b subchunks inside 1
    // single CUDA Graph (1 cudaGraphLaunch per minibatch) with native intra-graph stream_dw fork/
    // join DAG dependencies, while B_chunk=256 keeps active activations L2-resident (<50 MB L2).
    // sm_120, W=384, and W=512 stay strictly on the original per-chunk loop.
    const bool gh200_multi_subchunk = (use_gh200 && W == 256);

    auto run_one_bwd_subchunk = [&](int b0, int bc, Bf16* d_stem_pre_dst) {
        const int rc = bc * S;
        const Sz rw_c = static_cast<Sz>(rc) * wu;
        const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
        if (!fast_ar_bwd) {
            if (chunk_b == B && B == ws.max_batch) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_res_hist_base,
                        0,
                        static_cast<Sz>(sub_fin + 1) * static_cast<Sz>(ws.max_batch) * 39U * wu *
                            sizeof(Bf16),
                        stream
                    ),
                    "v72 zero d_res_hist"
                );
            } else {
                for (int s = 0; s <= sub_fin; ++s) {
                    detail::ck_cuda(
                        cudaMemsetAsync(ws.d_res_hist[s], 0, rw_c * sizeof(Bf16), stream),
                        "v72 zero d_res_hist chunk"
                    );
                }
            }
        }
        run_f32_to_bf16(ws.d_encoded_f32 + r0 * wu, ws.d_tmp_w0, rw_c);
        bool fused_fin_bwd = false;
        if (use_gh200 && cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            gh200::BlockAttnResRmsNormBwdGh200Views bv{};
            for (int k = 0; k < ns; ++k) {
                bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
            }
            bv.query_bf16 = params.bf16.attnres_q[sub_fin];
            bv.rms_gamma_bf16 = params.bf16.gamma_final;
            bv.d_ln_out_bf16 = ws.d_tmp_w0;
            bv.alpha = ws.ar_alpha[sub_fin] + r0 * nsu;
            bv.rstd_src = ws.ar_rstd[sub_fin] + r0 * nsu;
            bv.ln_rstd = ws.final_rstd + r0;
            bv.d_query_f32_io = params.grad.attnres_q[sub_fin];
            bv.d_rms_gamma_f32_io = params.grad.gamma_final;
            fused_fin_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
                {rc, W, ns, cfg.rms_eps},
                bv,
                {nullptr, fast_ar_bwd},
                stream
            );
        }
        if (!fused_fin_bwd) {
            if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && (W == 384 || W == 256)) {
                int slots_chk[kV72MaxAttnResSources]{};
                const int ns_chk = detail::attnres_source_slots(sub_fin, eff_d, slots_chk);
                if (ns_chk >= 1 && ns_chk <= 4) {
                    throw std::logic_error(
                        "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                        "provenance mismatch on final AttnRes"
                    );
                }
            }
            const Bf16* fin_in =
                (cfg.enable_attn_res ? ws.ar_out[sub_fin] : ws.res_hist[sub_fin]) + r0 * wu;
            run_rmsnorm_bwd(
                {rc, W, cfg.rms_eps},
                {ws.d_tmp_w0,
                 fin_in,
                 params.bf16.gamma_final,
                 ws.final_rstd + r0,
                 ws.d_tmp_w1,
                 params.grad.gamma_final}
            );
            if (cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                BlockAttnResV72BwdBf16Views bv{};
                for (int k = 0; k < ns; ++k) {
                    bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                    bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
                }
                bv.query_bf16 = params.bf16.attnres_q[sub_fin];
                bv.d_out_bf16 = ws.d_tmp_w1;
                bv.alpha = ws.ar_alpha[sub_fin] + r0 * nsu;
                bv.rstd = ws.ar_rstd[sub_fin] + r0 * nsu;
                bv.d_query_f32_io = params.grad.attnres_q[sub_fin];
                run_attnres_bwd({rc, W, ns, cfg.rms_eps}, bv, nullptr, fast_ar_bwd);
            } else {
                detail::ck_cuda(
                    cudaMemcpyAsync(
                        ws.d_res_hist[sub_fin],
                        ws.d_tmp_w1,
                        rw_c * sizeof(Bf16),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ),
                    "v72 copy d_res_fin"
                );
            }
        }

        // 5. Backbone Reverse Pass (l = eff_d-1 .. 0; tied weights accumulate cleanly).
        //    On GH200, independent dW GEMMs overlap on stream_dw with critical-path dX /
        //    SwiGLU / AttnRes / Attention kernels on stream (100% event-synchronized!).
        bool has_pending_d2f = false;
        bool has_pending_d4w = false;
        bool dw_stream_used = false;
        for (int l = eff_d - 1; l >= 0; --l) {
            const int pl = cfg.phys_layer_for_exec(l);
            const auto& lp = params.bf16.layers[pl];
            auto& lg = params.grad.layers[pl];
            const int sub_a = 2 * l;
            const int sub_f = 2 * l + 1;

            // FFN Sub-layer Backward
            const Bf16* d_delta_ffn = ws.d_res_hist[sub_f + 1];
            if (!fast_ar_bwd) {
                launch_v72_bf16_add(
                    ws.d_res_hist[sub_f],
                    d_delta_ffn,
                    ws.d_res_hist[sub_f],
                    rw_c,
                    stream
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_ffn_ready[l], stream),
                    "v72 gh200 ffn ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_ffn_ready[l], 0U),
                    "v72 gh200 ffn wait"
                );
                run_dw_gemm(rc, W, F, d_delta_ffn, ws.ffn_act[l] + r0 * fu, lg.w_down, dw_stream);
                dw_stream_used = true;
            } else {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    W,
                    F,
                    d_delta_ffn,
                    ws.ffn_act[l] + r0 * fu,
                    lg.w_down
                );
            }
            if (use_stream_dw && has_pending_d2f) {
                detail::ck_cuda(
                    cudaStreamWaitEvent(stream, ws.gh200_exec.ev_d2f_done[l + 1], 0U),
                    "v72 gh200 d2f war wait"
                );
            }
            if (!(use_gh200 &&
                  gh200::try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
                      {rc, F, W},
                      {d_delta_ffn, lp.w_down, ws.ffn_gu[l] + r0 * 2U * fu, ws.d_tmp_2f},
                      stream
                  ))) {
                detail::gemm_dx_bf16(ws, rc, W, F, d_delta_ffn, lp.w_down, ws.d_tmp_f);
                launch_v72_swiglu_bwd(
                    {rc, F},
                    {ws.ffn_gu[l] + r0 * 2U * fu, nullptr, ws.d_tmp_f, ws.d_tmp_2f},
                    stream
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_d2f_ready[l], stream),
                    "v72 gh200 d2f ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_d2f_ready[l], 0U),
                    "v72 gh200 d2f wait"
                );
                run_dw_gemm(
                    rc,
                    2 * F,
                    W,
                    ws.d_tmp_2f,
                    ws.ln_ffn_out[l] + r0 * wu,
                    lg.w_gate_up,
                    dw_stream
                );
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_d2f_done[l], dw_stream),
                    "v72 gh200 d2f done"
                );
                has_pending_d2f = true;
            } else {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    2 * F,
                    W,
                    ws.d_tmp_2f,
                    ws.ln_ffn_out[l] + r0 * wu,
                    lg.w_gate_up
                );
            }
            detail::gemm_dx_bf16(ws, rc, 2 * F, W, ws.d_tmp_2f, lp.w_gate_up, ws.d_tmp_w0);
            bool fused_ffn_bwd = false;
            if (use_gh200 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                gh200::BlockAttnResRmsNormBwdGh200Views bv{};
                for (int k = 0; k < ns; ++k) {
                    bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                    bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
                }
                bv.query_bf16 = params.bf16.attnres_q[sub_f];
                bv.rms_gamma_bf16 = lp.gamma_pre_ffn;
                bv.d_ln_out_bf16 = ws.d_tmp_w0;
                bv.alpha = ws.ar_alpha[sub_f] + r0 * nsu;
                bv.rstd_src = ws.ar_rstd[sub_f] + r0 * nsu;
                bv.ln_rstd = ws.ln_ffn_rstd[l] + r0;
                bv.d_query_f32_io = params.grad.attnres_q[sub_f];
                bv.d_rms_gamma_f32_io = lg.gamma_pre_ffn;
                fused_ffn_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
                    {rc, W, ns, cfg.rms_eps},
                    bv,
                    {fast_ar_bwd ? d_delta_ffn : nullptr, false},
                    stream
                );
            }
            if (!fused_ffn_bwd) {
                if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar &&
                    (W == 384 || W == 256)) {
                    int slots_chk[kV72MaxAttnResSources]{};
                    const int ns_chk = detail::attnres_source_slots(sub_f, eff_d, slots_chk);
                    if (ns_chk >= 1 && ns_chk <= 4) {
                        throw std::logic_error(
                            "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                            "provenance mismatch on FFN AttnRes"
                        );
                    }
                }
                const Bf16* ffn_in =
                    (cfg.enable_attn_res ? ws.ar_out[sub_f] : ws.res_hist[sub_f]) + r0 * wu;
                run_rmsnorm_bwd(
                    {rc, W, cfg.rms_eps},
                    {ws.d_tmp_w0,
                     ffn_in,
                     lp.gamma_pre_ffn,
                     ws.ln_ffn_rstd[l] + r0,
                     ws.d_tmp_w1,
                     lg.gamma_pre_ffn}
                );
                if (cfg.enable_attn_res) {
                    int slots[kV72MaxAttnResSources]{};
                    const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
                    const Sz nsu = static_cast<Sz>(ns);
                    BlockAttnResV72BwdBf16Views bv{};
                    for (int k = 0; k < ns; ++k) {
                        bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                        bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
                    }
                    bv.query_bf16 = params.bf16.attnres_q[sub_f];
                    bv.d_out_bf16 = ws.d_tmp_w1;
                    bv.alpha = ws.ar_alpha[sub_f] + r0 * nsu;
                    bv.rstd = ws.ar_rstd[sub_f] + r0 * nsu;
                    bv.d_query_f32_io = params.grad.attnres_q[sub_f];
                    run_attnres_bwd(
                        {rc, W, ns, cfg.rms_eps},
                        bv,
                        fast_ar_bwd ? d_delta_ffn : nullptr,
                        false
                    );
                } else {
                    launch_v72_bf16_add(
                        ws.d_res_hist[sub_f],
                        ws.d_tmp_w1,
                        ws.d_res_hist[sub_f],
                        rw_c,
                        stream
                    );
                }
            }

            // Attention Sub-layer Backward
            const Bf16* d_delta_attn = ws.d_res_hist[sub_a + 1];
            const bool attn_has_skip =
                !(cfg.enable_attn_res && detail::is_attnres_block_start(sub_a));
            if (attn_has_skip && !fast_ar_bwd) {
                launch_v72_bf16_add(
                    ws.d_res_hist[sub_a],
                    d_delta_attn,
                    ws.d_res_hist[sub_a],
                    rw_c,
                    stream
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_attn_ready[l], stream),
                    "v72 gh200 attn ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_attn_ready[l], 0U),
                    "v72 gh200 attn wait"
                );
                run_dw_gemm(rc, W, W, d_delta_attn, ws.attn_gated[l] + r0 * wu, lg.w_o, dw_stream);
            } else {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    W,
                    W,
                    d_delta_attn,
                    ws.attn_gated[l] + r0 * wu,
                    lg.w_o
                );
            }
            detail::gemm_dx_bf16(ws, rc, W, W, d_delta_attn, lp.w_o, ws.d_tmp_w0);

            if (use_stream_dw && has_pending_d4w) {
                detail::ck_cuda(
                    cudaStreamWaitEvent(stream, ws.gh200_exec.ev_d4w_done[l + 1], 0U),
                    "v72 gh200 d4w war wait"
                );
            }
            const bool want_bgraph = (cfg.enable_graph_bias && lp.b_graph != nullptr);
            const bool fused_qk_bwd_gh200 =
                use_gh200 && ws.last_fwd_used_gh200_df1b &&
                gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
                    {bc, S, H, cfg.head_dim, cfg.rms_eps, cfg.graph_edge_types()},
                    {ws.qgkv[l] + r0 * 4U * wu,
                     lp.gamma_q,
                     lp.gamma_k,
                     want_bgraph ? lp.b_graph : nullptr,
                     nullptr,  // DF1b zero-HBM attn_raw recompute matching GH200 fwd!
                     ws.attn_lse[l] + r0 * hu,
                     ws.rstd_q[l] + r0 * hu,
                     ws.rstd_k[l] + r0 * hu,
                     ws.d_tmp_w0,
                     ws.d_tmp_4w,
                     lg.gamma_q,
                     lg.gamma_k,
                     want_bgraph ? lg.b_graph : nullptr},
                    stream
                );
            if (!fused_qk_bwd_gh200) {
                // ARCH-U3: never fall back to reading unsaved q_norm/k_norm if
                // forward ran GH200 fused QK-graph!
                if (ws.last_fwd_used_gh200_df1b) {
                    throw std::logic_error(
                        "v72_model_backward_and_loss: forward used GH200 fused QK-graph "
                        "(q_norm/k_norm unsaved), but GH200 fused backward was not "
                        "executed"
                    );
                }
                if (use_sm120 && !cfg.directed_graph_bias) {
                    sm120::launch_v72_attn_g1_direct_graph_bwd_sm120(
                        {bc, S, H, cfg.head_dim},
                        {ws.q_norm[l] + r0 * wu,
                         ws.k_norm[l] + r0 * wu,
                         ws.qgkv[l] + r0 * 4U * wu,
                         want_bgraph ? lp.b_graph : nullptr,
                         ws.attn_raw[l] + r0 * wu,
                         ws.attn_lse[l] + r0 * hu,
                         ws.d_tmp_w0,
                         ws.d_tmp_w1,
                         ws.d_tmp_f,
                         ws.d_tmp_4w,
                         want_bgraph ? lg.b_graph : nullptr},
                        stream
                    );
                } else {
                    launch_v72_attn_g1_graph_bwd(
                        {bc, S, H, cfg.head_dim},
                        {ws.q_norm[l] + r0 * wu,
                         ws.k_norm[l] + r0 * wu,
                         ws.qgkv[l] + r0 * 4U * wu,
                         want_bgraph ? ws.b_shared[l] : nullptr,
                         ws.attn_raw[l] + r0 * wu,
                         ws.attn_lse[l] + r0 * hu,
                         ws.d_tmp_w0,
                         ws.d_tmp_w1,
                         ws.d_tmp_f,
                         ws.d_tmp_4w,
                         want_bgraph ? ws.d_b_shared_f32 : nullptr},
                        stream
                    );
                    if (want_bgraph) {
                        hydra3::kernels::v8::SmolgenBiasConfig
                            bcfg{bc, H, S, 0, cfg.graph_edge_types()};
                        hydra3::kernels::v8::SmolgenBiasBwdViews
                            bbv{ws.d_b_shared_f32, nullptr, nullptr, nullptr, nullptr, lg.b_graph};
                        hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(bcfg, bbv, stream);
                    }
                }
                launch_v72_qk_rmsnorm_bwd(
                    {rc, H, cfg.head_dim, cfg.rms_eps},
                    {ws.d_tmp_w1,
                     ws.d_tmp_f,
                     ws.qgkv[l] + r0 * 4U * wu,
                     lp.gamma_q,
                     lp.gamma_k,
                     ws.rstd_q[l] + r0 * hu,
                     ws.rstd_k[l] + r0 * hu,
                     ws.d_tmp_4w,
                     lg.gamma_q,
                     lg.gamma_k},
                    stream
                );
            }
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_d4w_ready[l], stream),
                    "v72 gh200 d4w ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_d4w_ready[l], 0U),
                    "v72 gh200 d4w wait"
                );
                run_dw_gemm(
                    rc,
                    4 * W,
                    W,
                    ws.d_tmp_4w,
                    ws.ln_attn_out[l] + r0 * wu,
                    lg.w_qgkv,
                    dw_stream
                );
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_d4w_done[l], dw_stream),
                    "v72 gh200 d4w done"
                );
                has_pending_d4w = true;
            } else {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    4 * W,
                    W,
                    ws.d_tmp_4w,
                    ws.ln_attn_out[l] + r0 * wu,
                    lg.w_qgkv
                );
            }
            detail::gemm_dx_bf16(ws, rc, 4 * W, W, ws.d_tmp_4w, lp.w_qgkv, ws.d_tmp_w0);
            const int lp_pass = cfg.loop_pass_for_exec(l);
            const bool has_loop_emb =
                (lp_pass >= 1 && ((l - cfg.rec_core_start) % cfg.rec_core_len) == 0);
            bool fused_attn_bwd = false;
            if (use_gh200 && cfg.enable_attn_res) {
                int slots[kV72MaxAttnResSources]{};
                const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                const Sz nsu = static_cast<Sz>(ns);
                gh200::BlockAttnResRmsNormBwdGh200Views bv{};
                for (int k = 0; k < ns; ++k) {
                    bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                    bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
                }
                bv.query_bf16 = params.bf16.attnres_q[sub_a];
                bv.loop_emb_opt = has_loop_emb ? params.bf16.loop_emb[lp_pass] : nullptr;
                bv.rms_gamma_bf16 = lp.gamma_pre_attn;
                bv.d_ln_out_bf16 = ws.d_tmp_w0;
                bv.alpha = ws.ar_alpha[sub_a] + r0 * nsu;
                bv.rstd_src = ws.ar_rstd[sub_a] + r0 * nsu;
                bv.ln_rstd = ws.ln_attn_rstd[l] + r0;
                bv.d_query_f32_io = params.grad.attnres_q[sub_a];
                bv.d_rms_gamma_f32_io = lg.gamma_pre_attn;
                bv.d_loop_emb_f32_io = has_loop_emb ? params.grad.loop_emb[lp_pass] : nullptr;
                fused_attn_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
                    {rc, W, ns, cfg.rms_eps},
                    bv,
                    {(fast_ar_bwd && attn_has_skip) ? d_delta_attn : nullptr, false},
                    stream
                );
            }
            if (!fused_attn_bwd) {
                if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar &&
                    (W == 384 || W == 256)) {
                    int slots_chk[kV72MaxAttnResSources]{};
                    const int ns_chk = detail::attnres_source_slots(sub_a, eff_d, slots_chk);
                    if (ns_chk >= 1 && ns_chk <= 4) {
                        throw std::logic_error(
                            "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                            "provenance mismatch on Attn AttnRes"
                        );
                    }
                }
                const Bf16* attn_in = ((cfg.enable_attn_res || has_loop_emb) ? ws.ar_out[sub_a]
                                                                             : ws.res_hist[sub_a]) +
                    r0 * wu;
                run_rmsnorm_bwd(
                    {rc, W, cfg.rms_eps},
                    {ws.d_tmp_w0,
                     attn_in,
                     lp.gamma_pre_attn,
                     ws.ln_attn_rstd[l] + r0,
                     ws.d_tmp_w1,
                     lg.gamma_pre_attn}
                );
                if (has_loop_emb && params.grad.loop_emb[lp_pass] != nullptr) {
                    const unsigned int blk_le = static_cast<unsigned int>((W + 255) / 256);
                    v72_reduce_loop_emb_bwd_kernel<<<blk_le, 256U, 0U, stream>>>(
                        ws.d_tmp_w1,
                        params.grad.loop_emb[lp_pass],
                        rc,
                        W
                    );
                    detail::ck_cuda(cudaGetLastError(), "v72_reduce_loop_emb_bwd");
                }
                if (cfg.enable_attn_res) {
                    int slots[kV72MaxAttnResSources]{};
                    const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
                    const Sz nsu = static_cast<Sz>(ns);
                    BlockAttnResV72BwdBf16Views bv{};
                    for (int k = 0; k < ns; ++k) {
                        bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                        bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
                    }
                    bv.query_bf16 = params.bf16.attnres_q[sub_a];
                    bv.d_out_bf16 = ws.d_tmp_w1;
                    bv.alpha = ws.ar_alpha[sub_a] + r0 * nsu;
                    bv.rstd = ws.ar_rstd[sub_a] + r0 * nsu;
                    bv.d_query_f32_io = params.grad.attnres_q[sub_a];
                    run_attnres_bwd(
                        {rc, W, ns, cfg.rms_eps},
                        bv,
                        (fast_ar_bwd && attn_has_skip) ? d_delta_attn : nullptr,
                        false
                    );
                } else {
                    launch_v72_bf16_add(
                        ws.d_res_hist[sub_a],
                        ws.d_tmp_w1,
                        ws.d_res_hist[sub_a],
                        rw_c,
                        stream
                    );
                }
            }
        }

        // 6a. Stem RMSNorm, Pos-Emb & Event-GRU Projection Backward (chunked; w_stem dW runs
        //     after the chunk/multi-subchunk graph so captured graphs stay 100% independent of
        //     varying minibatch in.tokens_bf16 pointers).
        run_rmsnorm_bwd(
            {rc, W, cfg.rms_eps},
            {ws.d_res_hist[0],
             ws.stem_pre + r0 * wu,
             params.bf16.gamma_stem,
             ws.stem_rstd + r0,
             d_stem_pre_dst,
             params.grad.gamma_stem}
        );
        const bool use_vec_stem_pos =
            ((W & 7) == 0 && W >= 8 && W <= 2048 &&
             (reinterpret_cast<std::uintptr_t>(d_stem_pre_dst) & 15U) == 0U);
        if (use_vec_stem_pos) {
            const int chunks_b = (bc >= 32) ? std::min(16, bc / 32) : 1;
            const dim3 pos_grid(static_cast<unsigned int>(chunks_b), static_cast<unsigned int>(S));
            v72_stem_pos_bwd_kernel<<<pos_grid, 256U, 0U, stream>>>(
                d_stem_pre_dst,
                params.grad.pos_emb,
                bc,
                W
            );
        } else {
            const dim3 pos_grid(
                static_cast<unsigned int>((W + 255) / 256),
                static_cast<unsigned int>(S)
            );
            v72_stem_pos_bwd_scalar_kernel<<<pos_grid, 256U, 0U, stream>>>(
                d_stem_pre_dst,
                params.grad.pos_emb,
                bc,
                W
            );
        }
        if (has_eg) {
            const int De2 = 2 * cfg.event_dim;
            const Sz de2u = static_cast<Sz>(De2);
            if (use_stream_dw) {
                detail::ck_cuda(
                    cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                    "v72 gh200 eg dw ready"
                );
                detail::ck_cuda(
                    cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                    "v72 gh200 eg dw wait"
                );
                run_dw_gemm(
                    rc,
                    W,
                    De2,
                    d_stem_pre_dst,
                    ws.eg_tokens_2d_bf16 + r0 * de2u,
                    params.grad.eg_w_out_proj,
                    dw_stream
                );
                dw_stream_used = true;
            } else {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    W,
                    De2,
                    d_stem_pre_dst,
                    ws.eg_tokens_2d_bf16 + r0 * de2u,
                    params.grad.eg_w_out_proj
                );
            }
            detail::lt_gemm_bf16(
                ws,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                De2,
                rc,
                W,
                params.bf16.eg_w_out_proj,
                De2,
                d_stem_pre_dst,
                W,
                ws.d_eg_tokens_2d_f32 + r0 * de2u,
                De2,
                CUDA_R_32F,
                0.0F,
                stream
            );
        }
        if (dw_stream_used) {
            // Mandatory fork/join barrier before next chunk reuse, graph end-capture, or opt step!
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
                "v72 gh200 bwd dw chunk done"
            );
            detail::ck_cuda(
                cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
                "v72 gh200 bwd dw chunk join"
            );
            dw_join_guard.pending = false;
        }
    };

    auto run_or_capture_gh200_bwd_graph = [&](const V72Gh200ChunkGraphKey& gkey,
                                              int warmup_target,
                                              auto&& body_fn) {
        bool executed = false;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (allow_gh200_graph && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
            V72Gh200ChunkGraphEntry* entry = nullptr;
            for (auto& g : ws.gh200_exec.graphs) {
                if (g.key == gkey) {
                    entry = &g;
                    break;
                }
            }
            if (entry == nullptr && ws.gh200_exec.graphs.size() < V72Gh200ExecState::kMaxGraphs) {
                V72Gh200ChunkGraphEntry new_ent{};
                new_ent.key = gkey;
                ws.gh200_exec.graphs.push_back(new_ent);
                entry = &ws.gh200_exec.graphs.back();
            }
            if (entry != nullptr) {
                if (entry->exec != nullptr) {
                    detail::ck_cuda(
                        cudaGraphLaunch(entry->exec, stream),
                        "v72 gh200 bwd chunk graph launch"
                    );
                    executed = true;
                } else if (!entry->capture_failed) {
                    if (entry->warmup_hits < warmup_target) {
                        ++entry->warmup_hits;
                    } else {
                        ScopedBwdGraphCapture cap_guard(stream);
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) ==
                            cudaSuccess) {
                            cap_guard.active = true;
                            body_fn();
                            cudaGraph_t graph = nullptr;
                            const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                            cap_guard.active = false;
                            if (end_err == cudaSuccess && graph != nullptr) {
                                cudaGraphExec_t exec = nullptr;
                                cudaError_t inst_err = cudaGraphInstantiate(
                                    &exec,
                                    graph,
                                    cudaGraphInstantiateFlagUseNodePriority
                                );
                                if (inst_err != cudaSuccess) {
                                    (void)cudaGetLastError();
                                    inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
                                }
                                (void)cudaGraphDestroy(graph);
                                if (inst_err == cudaSuccess && exec != nullptr) {
                                    entry->exec = exec;
                                    detail::ck_cuda(
                                        cudaGraphLaunch(entry->exec, stream),
                                        "v72 gh200 bwd chunk graph first launch"
                                    );
                                    executed = true;
                                } else {
                                    (void)cudaGetLastError();
                                    entry->capture_failed = true;
                                }
                            } else {
                                if (graph != nullptr) {
                                    (void)cudaGraphDestroy(graph);
                                }
                                (void)cudaGetLastError();
                                entry->capture_failed = true;
                            }
                        } else {
                            (void)cudaGetLastError();
                            entry->capture_failed = true;
                        }
                    }
                }
            }
        }
        if (!executed) {
            body_fn();
        }
    };

    auto make_bwd_graph_key = [&](int kb0, int kbc, int kchunk_b, std::uint16_t extra_flags) {
        V72Gh200ChunkGraphKey gkey{};
        gkey.arena = ws.arena;
        gkey.arena_bytes = ws.arena_bytes;
        gkey.cublas_ws = ws.cublas_ws;
        gkey.cublas_ws_bytes = ws.cublas_ws_bytes;
        gkey.dw_cublas_ws = use_stream_dw ? ws.gh200_exec.dw_cublas_ws : nullptr;
        gkey.weight_bf16 = params.weight_bf16;
        gkey.grad_f32 = params.grad_f32;
        gkey.cublas_lt_handle = reinterpret_cast<std::uintptr_t>(ws.cublas_lt);
        gkey.dev = cur_dev;
        gkey.b0 = kb0;
        gkey.bc = kbc;
        gkey.chunk_b = kchunk_b;
        gkey.max_batch = ws.max_batch;
        gkey.wire_width = cfg.wire_width;
        gkey.width = W;
        gkey.depth = cfg.depth;
        gkey.eff_depth = eff_d;
        gkey.heads = H;
        gkey.swiglu_ff = F;
        gkey.event_dim = cfg.event_dim;
        gkey.rec_core_start = cfg.rec_core_start;
        gkey.rec_core_len = cfg.rec_core_len;
        gkey.rec_loops = cfg.rec_loops;
        gkey.rms_eps_bits = float_bits_u32(cfg.rms_eps);
        gkey.flags = static_cast<std::uint16_t>(
            1U | (has_eg ? (1U << 2U) : 0U) | (cfg.enable_attn_res ? (1U << 3U) : 0U) |
            (cfg.enable_graph_bias ? (1U << 4U) : 0U) | (fast_ar_bwd ? (1U << 5U) : 0U) |
            (use_stream_dw ? (1U << 6U) : 0U) | (ws.last_fwd_used_gh200_df1b ? (1U << 8U) : 0U) |
            (ws.last_fwd_used_gh200_zero_ar ? (1U << 9U) : 0U) | extra_flags
        );
        gkey.is_priv_qcritic = cfg.is_priv_qcritic;
        gkey.enable_event_gru = cfg.enable_event_gru;
        gkey.wire_version = cfg.wire_version;
        gkey.directed_graph_bias = cfg.directed_graph_bias;
        return gkey;
    };

    const bool has_stem_ext =
        (cfg.is_v73_wire() && in.tok_ext_bf16 != nullptr && params.grad.w_stem_ext != nullptr);
    bool stem_dw_pending_on_dw_stream = false;

    if (gh200_multi_subchunk) {
        auto run_all_bwd_subchunks = [&]() {
            for (int b0 = 0; b0 < B; b0 += chunk_b) {
                const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
                const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
                run_one_bwd_subchunk(b0, bc, ws.stem_spatial + r0 * wu);
            }
        };
        if (B >= 256) {
            const int bwd_sub_reps = has_eg ? 1 : std::max(1, eff_d);
            const int bwd_full_reps =
                ((B % chunk_b) == 0) ? (bwd_sub_reps * std::max(1, B / chunk_b)) : bwd_sub_reps;
            const int min_multi_warmup = (12 + bwd_full_reps - 1) / bwd_full_reps;
            run_or_capture_gh200_bwd_graph(
                make_bwd_graph_key(0, B, chunk_b, static_cast<std::uint16_t>(1U << 11U)),
                min_multi_warmup,
                run_all_bwd_subchunks
            );
        } else {
            run_all_bwd_subchunks();
        }
        // Full-batch w_stem (+ w_stem_ext) dW reads ws.stem_spatial (d_stem_pre) and in.tokens_bf16
        // outside the graph; overlap on dw_stream behind Event-GRU Backward when has_eg!
        if (has_eg && use_stream_dw) {
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                "v72 gh200 stem dw ready"
            );
            detail::ck_cuda(
                cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                "v72 gh200 stem dw wait"
            );
            run_dw_gemm(
                R,
                W,
                cfg.wire_width,
                ws.stem_spatial,
                in.tokens_bf16,
                params.grad.w_stem,
                dw_stream
            );
            if (has_stem_ext) {
                run_dw_gemm(
                    R,
                    W,
                    cfg.tok_ext_cols(),
                    ws.stem_spatial,
                    in.tok_ext_bf16,
                    params.grad.w_stem_ext,
                    dw_stream
                );
            }
            stem_dw_pending_on_dw_stream = true;
        } else {
            detail::gemm_dw_bf16_accum_f32(
                ws,
                R,
                W,
                cfg.wire_width,
                ws.stem_spatial,
                in.tokens_bf16,
                params.grad.w_stem
            );
            if (has_stem_ext) {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    R,
                    W,
                    cfg.tok_ext_cols(),
                    ws.stem_spatial,
                    in.tok_ext_bf16,
                    params.grad.w_stem_ext
                );
            }
        }
    } else {
        for (int b0 = 0; b0 < B; b0 += chunk_b) {
            const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
            const int rc = bc * S;
            const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
            auto run_bwd_chunk_body = [&]() {
                run_one_bwd_subchunk(b0, bc, ws.d_tmp_w0);
            };
            if (bc >= 256) {
                run_or_capture_gh200_bwd_graph(
                    make_bwd_graph_key(b0, bc, 0, 0U),
                    min_graph_warmup,
                    run_bwd_chunk_body
                );
            } else {
                run_bwd_chunk_body();
            }
            // Stem linear dW runs right after the chunk body/graph using ws.d_tmp_w0 (d_stem_pre)
            // and in.tokens_bf16 so captured chunk graphs remain invariant across minibatch ptrs.
            detail::gemm_dw_bf16_accum_f32(
                ws,
                rc,
                W,
                cfg.wire_width,
                ws.d_tmp_w0,
                in.tokens_bf16 + r0 * static_cast<Sz>(cfg.wire_width),
                params.grad.w_stem
            );
            if (has_stem_ext) {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    W,
                    cfg.tok_ext_cols(),
                    ws.d_tmp_w0,
                    in.tok_ext_bf16 + r0 * static_cast<Sz>(cfg.tok_ext_cols()),
                    params.grad.w_stem_ext
                );
            }
        }
    }

    // 6b. Event-GRU Backward at full batch B (keeps recurrence SMs saturated!)
    if (has_eg) {
        // ARCH-U3: GH200 Event-GRU writes ws.c2_act as BF16 while sm120/common write FP32.
        if (ws.last_fwd_used_gh200_eg_bf16 != use_gh200) {
            throw std::logic_error(
                "v72_model_backward_and_loss: GH200 Event-GRU BF16/FP32 cache provenance "
                "mismatch between forward and backward"
            );
        }
        if (in.event_seq_len > cfg.effective_max_events()) {
            throw std::invalid_argument(
                "v72_model_backward_and_loss: event_seq_len exceeds cfg.effective_max_events()"
            );
        }
        EventGruConfig
            ecfg{B, in.event_seq_len, cfg.event_dim, cfg.event_conv_k, false, in.event_stride};
        const EventGruWorkspace eg_ws = bind_event_gru_workspace(ws.eg_ws_buf, ecfg, true);
        if (use_sm120) {
            sm120::launch_v72_event_gru_bwd_sm120(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        } else if (use_gh200) {
            gh200::launch_v72_event_gru_bwd_gh200(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        } else {
            launch_v72_event_gru_bwd(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        }
    }
    if (stem_dw_pending_on_dw_stream) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
            "v72 gh200 stem dw done"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
            "v72 gh200 stem dw join"
        );
        dw_join_guard.pending = false;
    }
}

}  // namespace hydra3::v72
