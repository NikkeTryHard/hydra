#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_model.hpp"
#include "params_internal.hpp"
#include "params_kernels_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_compute_slice_frob_radii_kernel(SliceRadiusArgs a) {
    const int sl = static_cast<int>(blockIdx.x);
    if (sl >= a.num_slices) {
        return;
    }
    __shared__ double s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const Sz sc = static_cast<Sz>(a.slice_cols);
    const Sz fc = static_cast<Sz>(a.full_cols);
    const Sz mn = static_cast<Sz>(a.rows) * sc;
    const Sz sl_u = static_cast<Sz>(sl);

    double loc = 0.0;
    for (Sz i = static_cast<Sz>(tid); i < mn; i += 256U) {
        Sz phys = 0U;
        if (a.col_slices) {
            const Sz r = i / sc;
            const Sz c = i - r * sc;
            phys = r * fc + sl_u * sc + c;
        } else {
            phys = sl_u * mn + i;
        }
        const float w = a.weight_f32[phys];
        loc += static_cast<double>(w) * static_cast<double>(w);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc += __shfl_xor_sync(0xFFFFFFFFU, loc, off);
    }
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = loc;
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[w];
        }
        a.radii_out[sl] = static_cast<float>(sqrt(tot));
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ema_update_kernel(float* ema, const float* src, float beta, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float one_m = 1.0F - beta;
    if (idx + 4U <= numel) {
        float4 e = *reinterpret_cast<const float4*>(ema + idx);
        const float4 s = *reinterpret_cast<const float4*>(src + idx);
        e.x = beta * e.x + one_m * s.x;
        e.y = beta * e.y + one_m * s.y;
        e.z = beta * e.z + one_m * s.z;
        e.w = beta * e.w + one_m * s.w;
        *reinterpret_cast<float4*>(ema + idx) = e;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            ema[i] = beta * ema[i] + one_m * src[i];
        }
    }
}

__global__ void __launch_bounds__(32, 1) v72_accum_opt_gen_stats_kernel(
    float* d_norm_sq8,
    std::uint32_t* d_nonfinite2
) {
    if (threadIdx.x == 0) {
        bool nf = (d_nonfinite2 != nullptr && d_nonfinite2[0] != 0U);
        if (d_norm_sq8 != nullptr) {
            const float step_sq = d_norm_sq8[0];
            if (!isfinite(step_sq)) {
                nf = true;
                if (d_nonfinite2 != nullptr) {
                    d_nonfinite2[0] = 1U;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float s = d_norm_sq8[c];
                    if (isfinite(s) && s > d_norm_sq8[4 + c]) {
                        d_norm_sq8[4 + c] = s;
                    }
                }
            }
        }
        if (d_nonfinite2 != nullptr && nf) {
            d_nonfinite2[1] += 1U;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_scale_grads_kernel(
    float* grads,
    const float* d_norm_sq,
    const std::uint32_t* d_nonfinite,
    float max_norm,
    Sz numel
) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float norm_sq = (d_norm_sq != nullptr) ? d_norm_sq[0] : 0.0F;
    const float norm = sqrtf(fmaxf(norm_sq, 0.0F));
    if ((d_nonfinite != nullptr && *d_nonfinite != 0U) || !isfinite(norm_sq) || !isfinite(norm)) {
        if (idx + 4U <= numel) {
            *reinterpret_cast<float4*>(grads + idx) = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        } else {
            for (Sz i = idx; i < numel; ++i) {
                grads[i] = 0.0F;
            }
        }
        return;
    }
    if (norm <= max_norm || norm <= 1.0e-12F) {
        return;
    }
    const float scale = max_norm / norm;
    if (idx + 4U <= numel) {
        float4 g = *reinterpret_cast<const float4*>(grads + idx);
        g.x *= scale;
        g.y *= scale;
        g.z *= scale;
        g.w *= scale;
        *reinterpret_cast<float4*>(grads + idx) = g;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            grads[i] *= scale;
        }
    }
}

__device__ __forceinline__ float v72_warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float v72_region_b_wd_term(
    float w,
    float u_step,
    float lr,
    float wd,
    bool cautious_wd
) noexcept {
    if (wd <= 0.0F) {
        return 0.0F;
    }
    const float gate = (!cautious_wd || (u_step * w > 0.0F)) ? 1.0F : 0.0F;
    return lr * wd * gate * w;
}

// Option S3-C: exact 6x suit-symmetry averaging across 3 suit blocks of `block_rows` rows each.
// Option S3-C: exact 6x suit-symmetry averaging across 3 suit blocks of `block_rows` rows each.
__global__ void __launch_bounds__(256, 4) v72_s3_proj_rows3xN_kernel(
    float* f32,
    Bf16* bf16_opt,
    int row_off,
    int block_rows,
    int stride_cols
) {
    const Sz cols = static_cast<Sz>(stride_cols);
    const Sz total = static_cast<Sz>(block_rows) * cols;
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (idx >= total) {
        return;
    }
    const Sz r = idx / cols;
    const Sz c = idx - r * cols;
    const Sz br = static_cast<Sz>(block_rows);
    const Sz i0 = (static_cast<Sz>(row_off) + r) * cols + c;
    const Sz i1 = (static_cast<Sz>(row_off) + br + r) * cols + c;
    const Sz i2 = (static_cast<Sz>(row_off) + 2U * br + r) * cols + c;
    const float avg = (f32[i0] + f32[i1] + f32[i2]) * (1.0F / 3.0F);
    f32[i0] = avg;
    f32[i1] = avg;
    f32[i2] = avg;
    if (bf16_opt != nullptr) {
        const Bf16 bavg = __float2bfloat16_rn(avg);
        bf16_opt[i0] = bavg;
        bf16_opt[i1] = bavg;
        bf16_opt[i2] = bavg;
    }
}

// Option S3-C: exact 6x suit-symmetry averaging for belief.b1_bias [4, 37] (cols 0..26 & 34..36).
__global__ void __launch_bounds__(64, 2) v72_s3_proj_b1_bias_kernel(float* f32, Bf16* bf16_opt) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= 40) {
        return;
    }
    const int z = tid / 10;
    const int k = tid - z * 10;
    const Sz row = static_cast<Sz>(z) * 37U;
    Sz i0 = 0U;
    Sz i1 = 0U;
    Sz i2 = 0U;
    if (k < 9) {
        i0 = row + static_cast<Sz>(k);
        i1 = row + static_cast<Sz>(9 + k);
        i2 = row + static_cast<Sz>(18 + k);
    } else {
        i0 = row + 34U;
        i1 = row + 35U;
        i2 = row + 36U;
    }
    const float avg = (f32[i0] + f32[i1] + f32[i2]) * (1.0F / 3.0F);
    f32[i0] = avg;
    f32[i1] = avg;
    f32[i2] = avg;
    if (bf16_opt != nullptr) {
        const Bf16 bavg = __float2bfloat16_rn(avg);
        bf16_opt[i0] = bavg;
        bf16_opt[i1] = bavg;
        bf16_opt[i2] = bavg;
    }
}

void project_s3_equiv_ptrs(
    const V72ParamPtrs<float>& pf,
    const V72ParamPtrs<Bf16>* pb_opt,
    const V72ModelConfig& cfg,
    cudaStream_t stream
) {
    const int W = cfg.width;
    if (pf.pos_emb != nullptr && W > 0) {
        const Sz total = 9U * static_cast<Sz>(W);
        const unsigned int blks = static_cast<unsigned int>((total + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks, 256U, 0U, stream>>>(
            pf.pos_emb,
            (pb_opt != nullptr) ? pb_opt->pos_emb : nullptr,
            0,
            9,
            W
        );
    }
    if (cfg.enable_event_gru && pf.eg_emb_table != nullptr && cfg.event_dim > 0) {
        const int De = cfg.event_dim;
        const Sz tot_suited = 9U * static_cast<Sz>(De);
        const unsigned int blks_s = static_cast<unsigned int>((tot_suited + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks_s, 256U, 0U, stream>>>(
            pf.eg_emb_table,
            (pb_opt != nullptr) ? pb_opt->eg_emb_table : nullptr,
            14,
            9,
            De
        );
        const unsigned int blks_r = static_cast<unsigned int>((static_cast<Sz>(De) + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks_r, 256U, 0U, stream>>>(
            pf.eg_emb_table,
            (pb_opt != nullptr) ? pb_opt->eg_emb_table : nullptr,
            48,
            1,
            De
        );
    }
    if (!cfg.is_priv_qcritic && pf.w_b1_red5 != nullptr && W > 0) {
        const Sz total = static_cast<Sz>(kV72BeliefRank) * static_cast<Sz>(W);
        const unsigned int blks = static_cast<unsigned int>((total + 255U) / 256U);
        v72_s3_proj_rows3xN_kernel<<<blks, 256U, 0U, stream>>>(
            pf.w_b1_red5,
            (pb_opt != nullptr) ? pb_opt->w_b1_red5 : nullptr,
            0,
            kV72BeliefRank,
            W
        );
    }
    if (!cfg.is_priv_qcritic && pf.b1_bias != nullptr) {
        v72_s3_proj_b1_bias_kernel<<<1U, 64U, 0U, stream>>>(
            pf.b1_bias,
            (pb_opt != nullptr) ? pb_opt->b1_bias : nullptr
        );
    }
    ck(cudaGetLastError(), "v72_project_s3_equiv");
}

// Region-B fused float4 AdamW matching v8_cautious_adamw_vec4_kernel with a dedicated 5x
// fan-in-matched LR multiplier exclusively on event_gru.dw1_w and event_gru.dw2_w.
__global__ void __launch_bounds__(256, 4) v72_region_b_adamw_vec4_kernel(V72RegionBAdamWArgs a) {
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    const Sz tid =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * static_cast<Sz>(blockDim.x);

    auto* p4 = reinterpret_cast<float4*>(a.param_f32);
    auto* m4 = reinterpret_cast<float4*>(a.m_f32);
    auto* v4 = reinterpret_cast<float4*>(a.v_f32);
    const auto* g4 = reinterpret_cast<const float4*>(a.grad_f32);
    auto* bf2 = (a.param_bf16_opt != nullptr) ? reinterpret_cast<__nv_bfloat162*>(a.param_bf16_opt)
                                              : nullptr;
    const float one_m_b1 = 1.0F - a.beta1;
    const float one_m_b2 = 1.0F - a.beta2;
    const Sz n4_ceil = ((a.n4 + 31U) / 32U) * 32U;

    for (Sz i = tid; i < n4_ceil; i += stride) {
        const bool valid = (i < a.n4);
        const unsigned int lmask = (valid && a.live_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.live_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        const unsigned int wdmask = (valid && a.wd_mask4_opt != nullptr)
            ? (static_cast<unsigned int>(a.wd_mask4_opt[i]) & 0xFU)
            : (valid ? 0xFU : 0U);
        float4 w{};
        float u0 = 0.0F;
        float u1 = 0.0F;
        float u2 = 0.0F;
        float u3 = 0.0F;
        unsigned int a_mask = 0U;

        if (valid && lmask != 0U) {
            w = p4[i];
            const float4 m = m4[i];
            const float4 v = v4[i];
            const float4 gr = g4[i];

            const float g0 = ((lmask & 1U) != 0U) ? gr.x : 0.0F;
            const float g1 = ((lmask & 2U) != 0U) ? gr.y : 0.0F;
            const float g2 = ((lmask & 4U) != 0U) ? gr.z : 0.0F;
            const float g3 = ((lmask & 8U) != 0U) ? gr.w : 0.0F;

            const float nm0 = ((lmask & 1U) != 0U) ? (a.beta1 * m.x + one_m_b1 * g0) : m.x;
            const float nm1 = ((lmask & 2U) != 0U) ? (a.beta1 * m.y + one_m_b1 * g1) : m.y;
            const float nm2 = ((lmask & 4U) != 0U) ? (a.beta1 * m.z + one_m_b1 * g2) : m.z;
            const float nm3 = ((lmask & 8U) != 0U) ? (a.beta1 * m.w + one_m_b1 * g3) : m.w;

            const float nv0 = ((lmask & 1U) != 0U) ? (a.beta2 * v.x + one_m_b2 * g0 * g0) : v.x;
            const float nv1 = ((lmask & 2U) != 0U) ? (a.beta2 * v.y + one_m_b2 * g1 * g1) : v.y;
            const float nv2 = ((lmask & 4U) != 0U) ? (a.beta2 * v.z + one_m_b2 * g2 * g2) : v.z;
            const float nv3 = ((lmask & 8U) != 0U) ? (a.beta2 * v.w + one_m_b2 * g3 * g3) : v.w;

            m4[i] = make_float4(nm0, nm1, nm2, nm3);
            v4[i] = make_float4(nv0, nv1, nv2, nv3);

            const float mh0 = nm0 * a.bc1_inv;
            const float mh1 = nm1 * a.bc1_inv;
            const float mh2 = nm2 * a.bc1_inv;
            const float mh3 = nm3 * a.bc1_inv;

            u0 = ((lmask & 1U) != 0U) ? (mh0 / (sqrtf(nv0 * a.bc2_inv) + a.eps)) : 0.0F;
            u1 = ((lmask & 2U) != 0U) ? (mh1 / (sqrtf(nv1 * a.bc2_inv) + a.eps)) : 0.0F;
            u2 = ((lmask & 4U) != 0U) ? (mh2 / (sqrtf(nv2 * a.bc2_inv) + a.eps)) : 0.0F;
            u3 = ((lmask & 8U) != 0U) ? (mh3 / (sqrtf(nv3 * a.bc2_inv) + a.eps)) : 0.0F;

            if (a.cautious_mask) {
                a_mask = ((((lmask & 1U) != 0U) && (mh0 * g0 > 0.0F)) ? 1U : 0U) |
                    ((((lmask & 2U) != 0U) && (mh1 * g1 > 0.0F)) ? 2U : 0U) |
                    ((((lmask & 4U) != 0U) && (mh2 * g2 > 0.0F)) ? 4U : 0U) |
                    ((((lmask & 8U) != 0U) && (mh3 * g3 > 0.0F)) ? 8U : 0U);
            }
        }

        if (a.cautious_mask) {
            a_mask &= lmask;
            const float lane_act = static_cast<float>(__popc(a_mask));
            const float lane_live = static_cast<float>(__popc(lmask));
            const float warp_act = v72_warp_sum_f32(lane_act);
            const float warp_live = v72_warp_sum_f32(lane_live);
            const float phi =
                (warp_live > 0.0F) ? fminf(4.0F, warp_live / fmaxf(warp_act, 1.0F)) : 1.0F;
            u0 = ((a_mask & 1U) != 0U) ? (phi * u0) : 0.0F;
            u1 = ((a_mask & 2U) != 0U) ? (phi * u1) : 0.0F;
            u2 = ((a_mask & 4U) != 0U) ? (phi * u2) : 0.0F;
            u3 = ((a_mask & 8U) != 0U) ? (phi * u3) : 0.0F;
        }

        if (valid && lmask != 0U) {
            const bool is_eg_dw =
                (i >= a.dw1_n4_beg && i < a.dw1_n4_end) || (i >= a.dw2_n4_beg && i < a.dw2_n4_end);
            const unsigned int v73mask = (a.v73_mask4_opt != nullptr)
                ? (static_cast<unsigned int>(a.v73_mask4_opt[i]) & 0xFU)
                : 0U;
            const float base_lr = is_eg_dw ? (a.lr * a.dw_lr_mult) : a.lr;
            const float lr0 = ((v73mask & 1U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr1 = ((v73mask & 2U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr2 = ((v73mask & 4U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float lr3 = ((v73mask & 8U) != 0U) ? (base_lr * a.v73_lr_mult) : base_lr;
            const float wd0 = ((wdmask & 1U) != 0U) ? a.weight_decay : 0.0F;
            const float wd1 = ((wdmask & 2U) != 0U) ? a.weight_decay : 0.0F;
            const float wd2 = ((wdmask & 4U) != 0U) ? a.weight_decay : 0.0F;
            const float wd3 = ((wdmask & 8U) != 0U) ? a.weight_decay : 0.0F;
            const bool has_l2i = (a.init_f32_opt != nullptr && a.l2_init_wd > 0.0F);
            const float4 wi = has_l2i ? reinterpret_cast<const float4*>(a.init_f32_opt)[i]
                                      : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            const float l2i0 =
                (has_l2i && (wdmask & 1U) != 0U) ? (lr0 * a.l2_init_wd * (w.x - wi.x)) : 0.0F;
            const float l2i1 =
                (has_l2i && (wdmask & 2U) != 0U) ? (lr1 * a.l2_init_wd * (w.y - wi.y)) : 0.0F;
            const float l2i2 =
                (has_l2i && (wdmask & 4U) != 0U) ? (lr2 * a.l2_init_wd * (w.z - wi.z)) : 0.0F;
            const float l2i3 =
                (has_l2i && (wdmask & 8U) != 0U) ? (lr3 * a.l2_init_wd * (w.w - wi.w)) : 0.0F;
            const float nw0 = ((lmask & 1U) != 0U)
                ? (w.x - lr0 * u0 - v72_region_b_wd_term(w.x, u0, lr0, wd0, a.cautious_wd) - l2i0)
                : w.x;
            const float nw1 = ((lmask & 2U) != 0U)
                ? (w.y - lr1 * u1 - v72_region_b_wd_term(w.y, u1, lr1, wd1, a.cautious_wd) - l2i1)
                : w.y;
            const float nw2 = ((lmask & 4U) != 0U)
                ? (w.z - lr2 * u2 - v72_region_b_wd_term(w.z, u2, lr2, wd2, a.cautious_wd) - l2i2)
                : w.z;
            const float nw3 = ((lmask & 8U) != 0U)
                ? (w.w - lr3 * u3 - v72_region_b_wd_term(w.w, u3, lr3, wd3, a.cautious_wd) - l2i3)
                : w.w;

            p4[i] = make_float4(nw0, nw1, nw2, nw3);
            if (bf2 != nullptr) {
                bf2[i * 2U + 0U] = __floats2bfloat162_rn(nw0, nw1);
                bf2[i * 2U + 1U] = __floats2bfloat162_rn(nw2, nw3);
            }
        }
    }
}

void launch_v72_compute_slice_frob_radii(const SliceRadiusArgs& a, cudaStream_t stream) {
    v72_compute_slice_frob_radii_kernel<<<
        static_cast<unsigned int>(a.num_slices),
        256U,
        0U,
        stream>>>(a);
}

void launch_v72_ema_update(
    float* ema,
    const float* src,
    float beta,
    Sz numel,
    cudaStream_t stream
) {
    const Sz vecs = (numel + 3U) / 4U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_ema_update_kernel<<<blocks, 256U, 0U, stream>>>(ema, src, beta, numel);
}

void launch_v72_scale_grads(
    float* grads,
    const float* d_norm_sq,
    const std::uint32_t* d_nonfinite,
    float max_norm,
    Sz numel,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_scale_grads_kernel<<<blocks, 256U, 0U, stream>>>(
        grads,
        d_norm_sq,
        d_nonfinite,
        max_norm,
        numel
    );
}

void launch_v72_region_b_adamw(
    const V72RegionBAdamWArgs& a,
    unsigned int grid,
    cudaStream_t stream
) {
    v72_region_b_adamw_vec4_kernel<<<grid, 256U, 0U, stream>>>(a);
}

void v72_accum_opt_gen_stats(
    float* grad_norm_sq5_dev,
    std::uint32_t* nonfinite2_dev,
    cudaStream_t stream
) {
    v72_accum_opt_gen_stats_kernel<<<1U, 32U, 0U, stream>>>(grad_norm_sq5_dev, nonfinite2_dev);
}

}  // namespace hydra3::v72
