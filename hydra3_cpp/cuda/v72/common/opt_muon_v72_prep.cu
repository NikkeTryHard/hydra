#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "hydra3/v72/opt_muon_v72.hpp"
#include "opt_muon_v72_detail.cuh"

namespace hydra3::v72 {
using namespace opt_muon_detail;

__global__ void __launch_bounds__(kThreads, 4) v72_muon_prep_kernel(MuonPrepArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    __shared__ double s_sq[kWarps];
    __shared__ double s_gsq[kWarps];

    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * a.numel;
    const float* grad_sl =
        a.col_slices ? (a.grad_f32 + spec_off) : (a.grad_f32 + spec_off + local_off);
    float* mom_sl = a.col_slices ? (a.mom_f32 + spec_off) : (a.mom_f32 + spec_off + local_off);
    float* x_f32_sl = a.x_cur_f32 + scratch_off;
    float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;

    float clip = 1.0F;
    if (a.grad_norm_sq != nullptr && a.max_grad_norm > 0.0F) {
        const float gn = sqrtf(fmaxf(*a.grad_norm_sq, 0.0F));
        if (gn > a.max_grad_norm) {
            clip = a.max_grad_norm / gn;
        }
    }
    const float eff_scale = clip * a.grad_scale;
    const float one_m_b1 = 1.0F - a.beta1;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double loc_sq = 0.0;
    double loc_gsq = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float g = grad_sl[phys] * eff_scale;
        loc_gsq += static_cast<double>(g) * static_cast<double>(g);
        const float m_new = a.beta1 * mom_sl[phys] + one_m_b1 * g;
        mom_sl[phys] = m_new;
        const float x0 = a.beta1 * m_new + one_m_b1 * g;
        x_f32_sl[i] = x0;
        loc_sq += static_cast<double>(x0) * static_cast<double>(x0);
    }

    loc_sq = warp_sum_f64(loc_sq);
    loc_gsq = warp_sum_f64(loc_gsq);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_gsq[warp] = loc_gsq;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        double tot = 0.0;
        double tot_g = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tot += s_sq[w];
            tot_g += s_gsq[w];
        }
        if (tot > 0.0) {
            atomicAdd(sc, static_cast<float>(tot));
        }
        if (tot_g > 0.0) {
            atomicAdd(sc + 1, fmaxf(static_cast<float>(tot_g), 1.0e-30F));
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_frob_norm_kernel(MuonPrepArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(sl) * a.numel;
    float* x_f32_sl = a.x_cur_f32 + off;
    __nv_bfloat16* x_bf16_sl = (a.x_cur_bf16 != nullptr) ? (a.x_cur_bf16 + off) : nullptr;
    const float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;

    const bool has_grad = (sc[1] > 0.0F);
    const float frob = has_grad ? sqrtf(fmaxf(sc[0], 0.0F)) : 0.0F;
    const float inv_frob =
        (has_grad && frob > 1.0e-12F) ? (1.0F / (a.frob_cushion * frob + 1.0e-7F)) : 0.0F;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const float v = (inv_frob > 0.0F) ? (x_f32_sl[i] * inv_frob) : 0.0F;
        if (x_bf16_sl != nullptr) {
            x_bf16_sl[i] = __float2bfloat16_rn(v);
        } else {
            x_f32_sl[i] = v;
        }
    }
}

// Single-CTA-per-slice fused momentum prep + Frobenius norm for multi-slice per-head matrices.
// Eliminates global atomics, separate frob_norm launch, and scalars_all memset.
__global__ void __launch_bounds__(kThreads, 4) v72_muon_prep_frob_1cta_kernel(MuonPrepArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.x);
    if (sl >= a.total_slices) {
        return;
    }
    __shared__ double s_sq[kWarps];
    __shared__ double s_gsq[kWarps];
    __shared__ float s_inv_frob;

    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * a.numel;
    const float* grad_sl =
        a.col_slices ? (a.grad_f32 + spec_off) : (a.grad_f32 + spec_off + local_off);
    float* mom_sl = a.col_slices ? (a.mom_f32 + spec_off) : (a.mom_f32 + spec_off + local_off);
    float* x_f32_sl = a.x_cur_f32 + scratch_off;
    __nv_bfloat16* x_bf16_sl = (a.x_cur_bf16 != nullptr) ? (a.x_cur_bf16 + scratch_off) : nullptr;
    float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;

    float clip = 1.0F;
    if (a.grad_norm_sq != nullptr && a.max_grad_norm > 0.0F) {
        const float gn = sqrtf(fmaxf(*a.grad_norm_sq, 0.0F));
        if (gn > a.max_grad_norm) {
            clip = a.max_grad_norm / gn;
        }
    }
    const float eff_scale = clip * a.grad_scale;
    const float one_m_b1 = 1.0F - a.beta1;

    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    double loc_sq = 0.0;
    double loc_gsq = 0.0;
    for (std::size_t i = tid; i < a.numel; i += static_cast<std::size_t>(kThreads)) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float g = grad_sl[phys] * eff_scale;
        loc_gsq += static_cast<double>(g) * static_cast<double>(g);
        const float m_new = a.beta1 * mom_sl[phys] + one_m_b1 * g;
        mom_sl[phys] = m_new;
        const float x0 = a.beta1 * m_new + one_m_b1 * g;
        x_f32_sl[i] = x0;
        loc_sq += static_cast<double>(x0) * static_cast<double>(x0);
    }

    loc_sq = warp_sum_f64(loc_sq);
    loc_gsq = warp_sum_f64(loc_gsq);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sq[warp] = loc_sq;
        s_gsq[warp] = loc_gsq;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        double tot = 0.0;
        double tot_g = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tot += s_sq[w];
            tot_g += s_gsq[w];
        }
        const float gsq = (tot_g > 0.0) ? fmaxf(static_cast<float>(tot_g), 1.0e-30F) : 0.0F;
        sc[1] = gsq;
        const bool has_grad = (gsq > 0.0F);
        const float frob = has_grad ? sqrtf(fmaxf(static_cast<float>(tot), 0.0F)) : 0.0F;
        s_inv_frob =
            (has_grad && frob > 1.0e-12F) ? (1.0F / (a.frob_cushion * frob + 1.0e-7F)) : 0.0F;
    }
    __syncthreads();

    const float inv_frob = s_inv_frob;
    for (std::size_t i = tid; i < a.numel; i += static_cast<std::size_t>(kThreads)) {
        const float v = (inv_frob > 0.0F) ? (x_f32_sl[i] * inv_frob) : 0.0F;
        if (x_bf16_sl != nullptr) {
            x_bf16_sl[i] = __float2bfloat16_rn(v);
        } else {
            x_f32_sl[i] = v;
        }
    }
}

__global__ void __launch_bounds__(256, 2) v72_muon_zero_wsq_kernel(
    float* d_scalars_all,
    int num_slices
) {
    const int sl = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (sl < num_slices) {
        d_scalars_all[static_cast<std::size_t>(sl) * 4U] = 0.0F;
    }
}

}  // namespace hydra3::v72
