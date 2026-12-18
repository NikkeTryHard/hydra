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

__global__ void __launch_bounds__(256, 4) v72_stem_pos_bwd_kernel(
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
            mse_acc += 0.5F * eff_mse_scale * m * diff * diff;
            dq_u += eff_mse_scale * m * diff;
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

// GH200-isolated direct overwrite of d_encoded_f32 from (d_tiles, d_seats, d_glob) BF16 slices,
// eliminating both the 122.7 MB cudaMemsetAsync(d_encoded_f32) and the 122.7 MB read-of-zeros!
__global__ void __launch_bounds__(256, 4) v72_scatter_store_slices_kernel(
    int batch,
    int width,
    const Bf16* __restrict__ d_tiles,
    const Bf16* __restrict__ d_seats,
    const Bf16* __restrict__ d_glob,
    float* __restrict__ d_encoded_f32_out
) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34) {
        src = d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t < 38) {
        src = d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else {
        src = d_glob + b * w + col;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float* dst = d_encoded_f32_out + tok_idx * w + col;
    *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
}

struct DecodedDescFusedBwd {
    int kind;
    int src;
    int pri;
    bool src_ok;
    bool pri_ok;
    std::uint32_t scal_mask;
    int uniq_cnt;
    std::uint32_t uniq_face_pack;
    std::uint32_t uniq_n_pack;
    std::uint32_t uniq_red_mask;
};

__device__ __forceinline__ DecodedDescFusedBwd
decode_desc_fused_bwd(const std::int8_t* row) noexcept {
    DecodedDescFusedBwd d{};
    const int kr = static_cast<int>(row[1]);
    d.kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    d.src = static_cast<int>(row[2]);
    d.src_ok = (d.src >= 0 && d.src < kV72SeatTokens);
    d.pri = static_cast<int>(row[3]);
    d.pri_ok = (d.pri >= 0 && d.pri < kV72TileFaces);

    std::uint32_t sm = ((d.pri_ok && static_cast<int>(row[4]) > 0) ? 1U : 0U) |
        ((static_cast<int>(row[5]) > 0) ? 2U : 0U) | ((static_cast<int>(row[6]) > 0) ? 4U : 0U) |
        ((static_cast<int>(row[15]) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);

    std::uint32_t rem_pack = 0xFFFFFFFFU;
    std::uint32_t rred_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rf = static_cast<int>(row[7 + j]);
        const unsigned int ju = static_cast<unsigned int>(j);
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<std::uint32_t>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (static_cast<int>(row[11 + j]) > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    }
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
    d.uniq_cnt = uc;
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
    float* d_kind_emb_f32_io = nullptr;
    float* d_scal_emb_f32_io = nullptr;
    float* d_null_prim_f32_io = nullptr;
    float* d_null_seat_f32_io = nullptr;
    float* d_edit_cnt_emb_f32_io = nullptr;
    float* d_edit_red_emb_f32_io = nullptr;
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
// Replaces the 1-warp 26.75 KiB (12.5% occ) uint32_t kernel with:
//   - 128 cols/CTA (gy=3 vs 6 -> 2x fewer CTA tiles) + 1-thread/cand cooperative decode (64x fewer),
//   - compact 16-slot active-face SMEM (~32 KiB total -> 7 CTAs/SM = 28 warps/SM = 43.75% occ on
//     Hopper 228 KiB carveout; 100% single-pass for Mahjong hands, exact multi-pass overflow),
//   - 8 half-warps issuing 100% coalesced 128-bit uint4 (8-BF16) loads/stores and direct zero-u4
//     stores for untouched faces without SMEM reads or float->bf16 packing (STACK: 0).
__global__ void __launch_bounds__(128, 6) v72_edit_scorer_bwd_fused_bf16_kernel(
    EditScorerBwdFusedBf16Args a
) {
    constexpr int kTblRows = 35;
    constexpr int kFaceSlots = 16;
    alignas(16) __shared__ float s_tbl[kTblRows][128];
    alignas(16) __shared__ float s_face[kFaceSlots][128];
    alignas(16) __shared__ float s_sp[kV72SeatTokens][128];
    alignas(16) __shared__ float s_dp_tile[8][128];
    __shared__ DecodedDescFusedBwd s_desc_tile[8];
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

#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][tid] = 0.0F;
    }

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
                }
            }
            continue;
        }

        const Sz off = static_cast<Sz>(a.offsets[b]);

        // Phase 1: cooperative parallel active-face discovery (1 decode per candidate).
        std::uint64_t l_tp = 0ULL;
        std::uint64_t l_te = 0ULL;
        std::uint32_t l_sp = 0U;
        for (int k = tid; k < lc; k += 128) {
            const DecodedDescFusedBwd d =
                decode_desc_fused_bwd(a.desc_i8 + (off + static_cast<Sz>(k)) * kV72ActionDescWidth);
            if (d.pri_ok) {
                l_tp |= (1ULL << static_cast<unsigned int>(d.pri));
            }
            if (d.src_ok) {
                l_sp |= (1U << static_cast<unsigned int>(d.src));
            }
            for (int u = 0; u < d.uniq_cnt; ++u) {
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

        // Phase 2: 1 pass for all hands with <= 16 active (tp + te) faces; exact overflow passes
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
                if (tid < k_tile_n) {
                    const Sz crow_d = off + static_cast<Sz>(k_base + tid);
                    s_desc_tile[tid] =
                        decode_desc_fused_bwd(a.desc_i8 + crow_d * kV72ActionDescWidth);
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
                        const DecodedDescFusedBwd d = s_desc_tile[j];
                        const float dp = s_dp_tile[j][tid];
                        if (d.pri_ok) {
                            const int sl = static_cast<int>(s_tp_slot[d.pri]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                        } else if (pass == 0) {
                            s_tbl[27][tid] += dp;
                        }
                        for (int u = 0; u < d.uniq_cnt; ++u) {
                            const unsigned int uu = static_cast<unsigned int>(u);
                            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                            const int sl = static_cast<int>(s_te_slot[f]);
                            if (sl >= 0) {
                                s_face[sl][tid] += dp;
                            }
                            if (pass == 0) {
                                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                                s_tbl[29 + cn][tid] += dp;
                                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                                    s_tbl[33][tid] += dp;
                                }
                            }
                        }
                        if (pass == 0) {
                            dg += dp;
                            if (d.src_ok) {
                                s_sp[d.src][tid] += dp;
                            } else {
                                s_tbl[28][tid] += dp;
                            }
                            s_tbl[d.kind][tid] += dp;
                            std::uint32_t mask = d.scal_mask;
                            while (mask != 0U) {
                                const int bit = __ffs(static_cast<int>(mask)) - 1;
                                mask &= (mask - 1U);
                                s_tbl[13 + bit][tid] += dp;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            // Phase 3: vectorized 128-bit uint4 BF16 stores (contiguous zero-u4 on untouched rows).
            if (pass == 0) {
                if (col_ok) {
                    s_tbl[34][tid] += dg;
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

    if (col_ok) {
        auto flush_row = [&](float* dst, int r) {
            if (dst != nullptr) {
                const float v = s_tbl[r][tid];
                if (v != 0.0F) {
                    atomicAdd(dst + col, v);
                }
            }
        };
        if (a.d_kind_emb_f32_io != nullptr) {
            for (int k = 0; k < kV72ActionKindCount; ++k) {
                flush_row(a.d_kind_emb_f32_io + static_cast<Sz>(k) * w, k);
            }
        }
        if (a.d_scal_emb_f32_io != nullptr) {
            for (int s = 0; s < kV72ScalarFlagCount; ++s) {
                flush_row(a.d_scal_emb_f32_io + static_cast<Sz>(s) * w, 13 + s);
            }
        }
        flush_row(a.d_null_prim_f32_io, 27);
        flush_row(a.d_null_seat_f32_io, 28);
        if (a.d_edit_cnt_emb_f32_io != nullptr) {
            for (int c = 0; c < kV72EditCountBuckets; ++c) {
                flush_row(a.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w, 29 + c);
            }
        }
        flush_row(a.d_edit_red_emb_f32_io, 33);
        flush_row(a.d_b_scorer_f32_io, 34);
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
    const Sz wu = static_cast<Sz>(a.width);

    if (col_ok) {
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
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.dy_f32 == nullptr ||
        a.x_bf16 == nullptr || a.w_bf16 == nullptr || a.dx_bf16_io == nullptr ||
        a.dw_f32_io == nullptr || !al16_bwd(a.x_bf16) || !al16_bwd(a.w_bf16) ||
        !al16_bwd(a.dx_bf16_io)) {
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
    float* d_encoded_f32_io = nullptr;  // [B, 39, W]
    int batch = 0;
    int width = 0;
};

// Single-pass fused B2a wait + B2b danger backward (untranspose + dB + dW + dX + scatter-add into
// d_encoded_f32): cuts HBM traffic 2.8x and kills 4 N=3 Turing cutlass_75_align1 GEMMs (STACK: 0).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kB2ProjBwdMinBlocks = 6;
#else
constexpr int kB2ProjBwdMinBlocks = 4;
#endif
__global__ void __launch_bounds__(128, kB2ProjBwdMinBlocks) v72_b2_proj_bwd_scatter_kernel(
    B2ProjBwdScatterArgs a
) {
    alignas(16) __shared__ Bf16 s_w[6][128];
    alignas(16) __shared__ float s_dw[4][128];
    __shared__ float s_db[4][6];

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
    }
    __syncthreads();

    float dw_w[3][4]{};
    float dw_d[3][4]{};
    float db_w[3]{};
    float db_d[3]{};
    const bool do_db = (blockIdx.y == 0U);
    const int total_rows = a.batch * 34;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < total_rows; r += row_stride) {
        const Sz b = static_cast<Sz>(r / 34);
        const Sz f = static_cast<Sz>(r) - b * 34U;
        const Sz b3_off = b * 102U + f;

        float dyw0 = 0.0F;
        float dyw1 = 0.0F;
        float dyw2 = 0.0F;
        if (has_wait) {
            dyw0 = __ldg(a.d_wait_b3_34 + b3_off);
            dyw1 = __ldg(a.d_wait_b3_34 + b3_off + 34U);
            dyw2 = __ldg(a.d_wait_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                db_w[0] += dyw0;
                db_w[1] += dyw1;
                db_w[2] += dyw2;
            }
        }
        float dyd0 = 0.0F;
        float dyd1 = 0.0F;
        float dyd2 = 0.0F;
        if (has_danger) {
            dyd0 = __ldg(a.d_danger_b3_34 + b3_off);
            dyd1 = __ldg(a.d_danger_b3_34 + b3_off + 34U);
            dyd2 = __ldg(a.d_danger_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                db_d[0] += dyd0;
                db_d[1] += dyd1;
                db_d[2] += dyd2;
            }
        }

        if (vec_ok) {
            float xv[4];
            load_bf16_vec_bwd<4>(a.tiles + static_cast<Sz>(r) * wu + static_cast<Sz>(col_v), xv);
            float dxv[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            if (has_wait) {
                const float dyw[3] = {dyw0, dyw1, dyw2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dyw[n], wv[i], dxv[i]);
                        dw_w[n][i] = fmaf(dyw[n], xv[i], dw_w[n][i]);
                    }
                }
            }
            if (has_danger) {
                const float dyd[3] = {dyd0, dyd1, dyd2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[3 + n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dyd[n], wv[i], dxv[i]);
                        dw_d[n][i] = fmaf(dyd[n], xv[i], dw_d[n][i]);
                    }
                }
            }
            float* enc_dst = a.d_encoded_f32_io + (b * 39U + f) * wu + static_cast<Sz>(col_v);
            float4 cur = *reinterpret_cast<const float4*>(enc_dst);
            cur.x += dxv[0];
            cur.y += dxv[1];
            cur.z += dxv[2];
            cur.w += dxv[3];
            *reinterpret_cast<float4*>(enc_dst) = cur;
        }
    }

    if (has_wait) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            if (vec_ok) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_dw[warp][lane * 4 + i] = dw_w[n][i];
                }
            }
            __syncthreads();
            if (col_ok) {
                const float tot = s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid];
                if (tot != 0.0F) {
                    atomicAdd(
                        a.dw_wait_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t),
                        tot
                    );
                }
            }
            __syncthreads();
        }
    }
    if (has_danger) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            if (vec_ok) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_dw[warp][lane * 4 + i] = dw_d[n][i];
                }
            }
            __syncthreads();
            if (col_ok) {
                const float tot = s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid];
                if (tot != 0.0F) {
                    atomicAdd(
                        a.dw_danger_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t),
                        tot
                    );
                }
            }
            __syncthreads();
        }
    }

    if (do_db) {
        if (lane == 0) {
            s_db[warp][0] = db_w[0];
            s_db[warp][1] = db_w[1];
            s_db[warp][2] = db_w[2];
            s_db[warp][3] = db_d[0];
            s_db[warp][4] = db_d[1];
            s_db[warp][5] = db_d[2];
        }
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
    if (a.batch <= 0 || (a.d_wait_b3_34 == nullptr && a.d_danger_b3_34 == nullptr)) {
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
    const int total_rows = a.batch * 34;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((total_rows + 3) / 4);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_b2_proj_bwd_scatter_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_b2_proj_bwd_scatter");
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
    const bool has_action_head =
        (has_ext_dl || has_pol_loss || has_q_loss || has_q_rk4 || has_q_rk4_opp || has_q_pair ||
         has_regret_grad);
    const bool gh200_direct_store_d_enc = (use_gh200 && has_action_head && (W & 7) == 0);
    if (!gh200_direct_store_d_enc) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.d_encoded_f32, 0, rw_elems * sizeof(float), stream),
            "v72 zero d_enc"
        );
    }
    if (has_action_head) {
        const int tc_gemm = use_gh200 ? gh200_bucket_tc(TC, ws.max_cands) : TC;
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
            bool wrote_d_sc_mid = false;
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
            }
        } else {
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
                (use_gh200 ? launch_v72_cand_mse_loss_bwd_multi_cta : launch_v72_cand_mse_loss_bwd)(
                    {TC, tgt.q_weight},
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
                // Convert d_logits_raw [TC] to BF16 in d_sc_mid_pre (scratch) for TensorCore dX/dW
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
        }

        // Deep 2nd scorer layer backward (residual + SiLU)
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

        if (use_gh200 && (W & 63) == 0 && W >= 64 && al16_bwd(ws.sc_hpre) &&
            al16_bwd(ws.d_sc_hact) && al16_bwd(ws.d_tile_prim_bf16) &&
            al16_bwd(ws.d_tile_edit_bf16) && al16_bwd(ws.d_seat_proj_bf16) &&
            al16_bwd(ws.d_glob_proj_bf16)) {
            // GH200-isolated 4-warp cooperative uint4 EditScorer backward -> direct BF16 outputs.
            // Eliminates 230 MB/mb cudaMemsetAsync + 4 f32_to_bf16 passes at 28 warps/SM (7 CTAs/SM)!
            ensure_edit_scorer_fused_smem_carveout(cur_dev, stream);
            const unsigned int gy = static_cast<unsigned int>((W + 127) / 128);
            const int sm_cnt = query_cur_sm_count_bwd(cur_dev);
            const int max_gx = std::max(1, (sm_cnt * 7) / std::max(1, static_cast<int>(gy)));
            const unsigned int gx = static_cast<unsigned int>((B < max_gx) ? B : max_gx);
            const EditScorerBwdFusedBf16Args eargs{
                B,
                W,
                in.desc_i8,
                in.offsets,
                in.legal_count,
                ws.sc_hpre,
                ws.d_sc_hact,
                ws.d_tile_prim_bf16,
                ws.d_tile_edit_bf16,
                ws.d_seat_proj_bf16,
                ws.d_glob_proj_bf16,
                params.grad.kind_emb,
                params.grad.scal_emb,
                params.grad.null_prim,
                params.grad.null_seat,
                params.grad.edit_cnt_emb,
                params.grad.edit_red_emb,
                params.grad.b_scorer
            };
            v72_edit_scorer_bwd_fused_bf16_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(eargs);
            detail::ck_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_fused_bf16");
        } else {
            // Zero FP32 projection grads before edit_scorer_bwd
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_tile_prim_f32, 0, static_cast<Sz>(B) * 34U * wu * 4U, stream),
                "v72 zero dtp"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_tile_edit_f32, 0, static_cast<Sz>(B) * 34U * wu * 4U, stream),
                "v72 zero dte"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_seat_proj_f32, 0, static_cast<Sz>(B) * 4U * wu * 4U, stream),
                "v72 zero dsp"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_glob_proj_f32, 0, static_cast<Sz>(B) * wu * 4U, stream),
                "v72 zero dgp"
            );
            if (!(use_gh200 &&
                  gh200::try_launch_v72_edit_scorer_bwd_gh200(
                      {B, W},
                      {in.desc_i8,
                       in.offsets,
                       in.legal_count,
                       ws.sc_hpre,
                       ws.d_sc_hact,
                       ws.d_tile_prim_f32,
                       ws.d_tile_edit_f32,
                       ws.d_seat_proj_f32,
                       ws.d_glob_proj_f32,
                       params.grad.kind_emb,
                       params.grad.scal_emb,
                       params.grad.null_prim,
                       params.grad.null_seat,
                       params.grad.edit_cnt_emb,
                       params.grad.edit_red_emb,
                       params.grad.b_scorer},
                      stream
                  ))) {
                launch_v72_edit_scorer_bwd(
                    {B, W},
                    {in.desc_i8,
                     in.offsets,
                     in.legal_count,
                     ws.sc_hpre,
                     ws.d_sc_hact,
                     ws.d_tile_prim_f32,
                     ws.d_tile_edit_f32,
                     ws.d_seat_proj_f32,
                     ws.d_glob_proj_f32,
                     params.grad.kind_emb,
                     params.grad.scal_emb,
                     params.grad.null_prim,
                     params.grad.null_seat,
                     params.grad.edit_cnt_emb,
                     params.grad.edit_red_emb,
                     params.grad.b_scorer},
                    stream
                );
            }

            run_f32_to_bf16(ws.d_tile_prim_f32, ws.d_tile_prim_bf16, static_cast<Sz>(B) * 34U * wu);
            run_f32_to_bf16(ws.d_tile_edit_f32, ws.d_tile_edit_bf16, static_cast<Sz>(B) * 34U * wu);
            run_f32_to_bf16(ws.d_seat_proj_f32, ws.d_seat_proj_bf16, static_cast<Sz>(B) * 4U * wu);
            run_f32_to_bf16(ws.d_glob_proj_f32, ws.d_glob_proj_bf16, static_cast<Sz>(B) * wu);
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
        if (gh200_direct_store_d_enc) {
            const Sz total_v8 = static_cast<Sz>(B) * 39U * static_cast<Sz>(W >> 3);
            const unsigned int blk_ss = static_cast<unsigned int>((total_v8 + 255U) / 256U);
            v72_scatter_store_slices_kernel<<<blk_ss, 256U, 0U, stream>>>(
                B,
                W,
                ws.d_tiles_bf16,
                ws.d_seats_bf16,
                ws.d_glob_bf16,
                ws.d_encoded_f32
            );
            detail::ck_cuda(cudaGetLastError(), "v72_scatter_store_slices");
        } else {
            launch_v72_scatter_add_slices(
                B,
                W,
                {ws.d_tiles_bf16, ws.d_seats_bf16, ws.d_glob_bf16, ws.d_encoded_f32},
                stream
            );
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

            Bf16* b1_zones_tok = ws.d_tiles_bf16;
            Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * wu;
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
            Bf16* d_zones_out = ws.d_tile_edit_bf16;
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
            Bf16* d_b1_tiles_out =
                ws.d_tmp_w0;  // B*39*W >= B*34*W (no overlap with d_tile_edit_bf16)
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
            Bf16* d_red5_out = ws.d_tile_edit_bf16 + static_cast<Sz>(B) * 4U * wu;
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

        const bool has_b2_wait = (tgt.b2_wait_targets != nullptr && tgt.b2_wait_weight > 0.0F);
        const bool has_b2_danger =
            (tgt.b2_danger_targets != nullptr && tgt.b2_danger_weight > 0.0F);
        if (has_b2_wait) {
            (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
                {B * 102, tgt.b2_wait_weight},
                ws.b2_wait_logits,
                tgt.b2_wait_targets,
                ws.d_b2_wait_f32,
                d_loss_slots7 ? (d_loss_slots7 + 5) : nullptr,
                stream
            );
        }
        if (has_b2_danger) {
            (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
                {B * 102, tgt.b2_danger_weight},
                ws.b2_danger_logits,
                tgt.b2_danger_targets,
                ws.d_b2_danger_f32,
                d_loss_slots7 ? (d_loss_slots7 + 6) : nullptr,
                stream
            );
        }
        if ((has_b2_wait || has_b2_danger) &&
            !try_launch_b2_proj_bwd_scatter(
                {ws.tiles,
                 has_b2_wait ? ws.d_b2_wait_f32 : nullptr,
                 has_b2_wait ? params.bf16.w_b2_wait : nullptr,
                 has_b2_wait ? params.grad.w_b2_wait : nullptr,
                 has_b2_wait ? params.grad.b_b2_wait : nullptr,
                 has_b2_danger ? ws.d_b2_danger_f32 : nullptr,
                 has_b2_danger ? params.bf16.w_b2_danger : nullptr,
                 has_b2_danger ? params.grad.w_b2_danger : nullptr,
                 has_b2_danger ? params.grad.b_b2_danger : nullptr,
                 ws.d_encoded_f32,
                 B,
                 W},
                stream
            )) {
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

    for (int b0 = 0; b0 < B; b0 += chunk_b) {
        const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
        const int rc = bc * S;
        const Sz rw_c = static_cast<Sz>(rc) * wu;
        const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);

        auto run_bwd_chunk_body = [&]() {
            if (!fast_ar_bwd) {
                if (chunk_b == B && B == ws.max_batch) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            ws.d_res_hist_base,
                            0,
                            static_cast<Sz>(sub_fin + 1) * static_cast<Sz>(ws.max_batch) * 39U *
                                wu * sizeof(Bf16),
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
                if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && W == 384) {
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
                    run_dw_gemm(
                        rc,
                        W,
                        F,
                        d_delta_ffn,
                        ws.ffn_act[l] + r0 * fu,
                        lg.w_down,
                        dw_stream
                    );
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
                    if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && W == 384) {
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
                    run_dw_gemm(
                        rc,
                        W,
                        W,
                        d_delta_attn,
                        ws.attn_gated[l] + r0 * wu,
                        lg.w_o,
                        dw_stream
                    );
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
                        {bc, S, H, cfg.head_dim, cfg.rms_eps},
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
                    if (use_sm120) {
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
                            hydra3::kernels::v8::SmolgenBiasConfig bcfg{bc, H, S, 0};
                            hydra3::kernels::v8::SmolgenBiasBwdViews bbv{
                                ws.d_b_shared_f32,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                lg.b_graph
                            };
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
                    if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && W == 384) {
                        int slots_chk[kV72MaxAttnResSources]{};
                        const int ns_chk = detail::attnres_source_slots(sub_a, eff_d, slots_chk);
                        if (ns_chk >= 1 && ns_chk <= 4) {
                            throw std::logic_error(
                                "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                                "provenance mismatch on Attn AttnRes"
                            );
                        }
                    }
                    const Bf16* attn_in =
                        ((cfg.enable_attn_res || has_loop_emb) ? ws.ar_out[sub_a]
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
            //     immediately after so captured chunk graphs stay 100% independent of in.tokens_bf16).
            run_rmsnorm_bwd(
                {rc, W, cfg.rms_eps},
                {ws.d_res_hist[0],
                 ws.stem_pre + r0 * wu,
                 params.bf16.gamma_stem,
                 ws.stem_rstd + r0,
                 ws.d_tmp_w0,
                 params.grad.gamma_stem}
            );
            const dim3 pos_grid(
                static_cast<unsigned int>((W + 255) / 256),
                static_cast<unsigned int>(S)
            );
            v72_stem_pos_bwd_kernel<<<pos_grid, 256U, 0U, stream>>>(
                ws.d_tmp_w0,
                params.grad.pos_emb,
                bc,
                W
            );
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
                        ws.d_tmp_w0,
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
                        ws.d_tmp_w0,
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
                    ws.d_tmp_w0,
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

        bool executed = false;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (allow_gh200_graph && bc >= 256 &&
            cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone) {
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
            gkey.b0 = b0;
            gkey.bc = bc;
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
                (use_stream_dw ? (1U << 6U) : 0U) |
                (ws.last_fwd_used_gh200_df1b ? (1U << 8U) : 0U) |
                (ws.last_fwd_used_gh200_zero_ar ? (1U << 9U) : 0U)
            );
            gkey.is_priv_qcritic = cfg.is_priv_qcritic;
            gkey.enable_event_gru = cfg.enable_event_gru;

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
                    if (entry->warmup_hits < min_graph_warmup) {
                        ++entry->warmup_hits;
                    } else {
                        ScopedBwdGraphCapture cap_guard(stream);
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) ==
                            cudaSuccess) {
                            cap_guard.active = true;
                            run_bwd_chunk_body();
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
            run_bwd_chunk_body();
        }
        // Stem linear dW runs right after the chunk body/graph using ws.d_tmp_w0 (d_stem_pre) and
        // in.tokens_bf16 so captured chunk graphs remain 100% invariant across minibatch pointers.
        detail::gemm_dw_bf16_accum_f32(
            ws,
            rc,
            W,
            cfg.wire_width,
            ws.d_tmp_w0,
            in.tokens_bf16 + r0 * static_cast<Sz>(cfg.wire_width),
            params.grad.w_stem
        );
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
}

}  // namespace hydra3::v72
