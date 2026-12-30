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

__global__ void __launch_bounds__(kThreads, 4) v72_muon_apply_kernel(MuonApplyArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * a.numel;
    const float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    float* weight_sl =
        a.col_slices ? (a.weight_f32 + spec_off) : (a.weight_f32 + spec_off + local_off);
    __nv_bfloat16* weight_bf16_sl = (a.weight_bf16 != nullptr)
        ? (a.col_slices ? (a.weight_bf16 + spec_off) : (a.weight_bf16 + spec_off + local_off))
        : nullptr;
    const float* orth_f32_sl = (a.orth_f32 != nullptr) ? (a.orth_f32 + scratch_off) : nullptr;
    const __nv_bfloat16* orth_bf16_sl =
        (a.orth_bf16 != nullptr) ? (a.orth_bf16 + scratch_off) : nullptr;
    const float* weight_init_sl = (a.weight_init_f32 != nullptr && a.l2_init_wd > 0.0F)
        ? (a.col_slices ? (a.weight_init_f32 + spec_off)
                        : (a.weight_init_f32 + spec_off + local_off))
        : nullptr;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;
    const std::size_t elem_offset = a.col_slices ? 0U : local_off;
    const std::uint64_t sr_seed = a.meta.sr_seed[spec_idx];

    const bool has_grad = (sc[1] > 0.0F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;

    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float raw_u =
            (orth_bf16_sl != nullptr) ? __bfloat162float(orth_bf16_sl[i]) : orth_f32_sl[i];
        const float u = has_grad ? (raw_u * a.eff_rms_scale) : 0.0F;
        const float w_old = weight_sl[phys];
        float wd_term = 0.0F;
        if (a.weight_decay > 0.0F) {
            const bool active_wd = a.cautious_wd ? (u * w_old > 0.0F) : has_grad;
            if (active_wd) {
                wd_term = a.lr * a.weight_decay * w_old;
            }
        }
        float l2_init_term = 0.0F;
        if (weight_init_sl != nullptr) {
            l2_init_term = a.lr * a.l2_init_wd * (w_old - weight_init_sl[phys]);
        }
        const float w_new = w_old - a.lr * u - wd_term - l2_init_term;
        if (w_new != w_old) {
            weight_sl[phys] = w_new;
            if (weight_bf16_sl != nullptr) {
                if (a.fair_cast_sr) {
                    weight_bf16_sl[phys] = sr_cast_f32_to_bf16(
                        w_new,
                        splitmix64_rand16(sr_seed, eff_step, elem_offset + phys)
                    );
                } else {
                    weight_bf16_sl[phys] = __float2bfloat16(w_new);
                }
            }
        }
    }
}

// Muown row-wise tangent projection: O[r] <- O[r] - (<O[r], W[r]> / ||W[r]||^2) * W[r].
__global__ void __launch_bounds__(kThreads, 4) v72_muon_row_tangent_proj_kernel(
    MuonRowTangentArgs a
) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.x);
    if (sl >= a.total_slices || r >= a.rows) {
        return;
    }
    const float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    if (!(sc[1] > 0.0F)) {
        return;
    }
    __shared__ double s_dot[kWarps];
    __shared__ double s_wsq[kWarps];

    const std::size_t mn = static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(a.cols);
    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * mn;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * mn;
    const float* weight_sl =
        a.col_slices ? (a.weight_f32 + spec_off) : (a.weight_f32 + spec_off + local_off);
    float* orth_f32_sl = (a.orth_f32 != nullptr) ? (a.orth_f32 + scratch_off) : nullptr;
    __nv_bfloat16* orth_bf16_sl = (a.orth_bf16 != nullptr) ? (a.orth_bf16 + scratch_off) : nullptr;
    const int col_off = a.col_slices ? (local_sl * a.cols) : 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t row_o = static_cast<std::size_t>(r) * static_cast<std::size_t>(a.cols);
    const std::size_t row_w = a.col_slices
        ? (static_cast<std::size_t>(r) * static_cast<std::size_t>(a.full_cols) +
           static_cast<std::size_t>(col_off))
        : row_o;

    double loc_dot = 0.0;
    double loc_wsq = 0.0;
    for (int c = tid; c < a.cols; c += kThreads) {
        const float w = weight_sl[row_w + static_cast<std::size_t>(c)];
        const float o = (orth_bf16_sl != nullptr)
            ? __bfloat162float(orth_bf16_sl[row_o + static_cast<std::size_t>(c)])
            : orth_f32_sl[row_o + static_cast<std::size_t>(c)];
        loc_dot += static_cast<double>(o) * static_cast<double>(w);
        loc_wsq += static_cast<double>(w) * static_cast<double>(w);
    }
    loc_dot = warp_sum_f64(loc_dot);
    loc_wsq = warp_sum_f64(loc_wsq);
    if (lane == 0) {
        s_dot[warp] = loc_dot;
        s_wsq[warp] = loc_wsq;
    }
    __syncthreads();
    if (tid == 0) {
        double td = 0.0;
        double tw = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            td += s_dot[w];
            tw += s_wsq[w];
        }
        s_dot[0] = (tw > 1.0e-12) ? (td / tw) : 0.0;
    }
    __syncthreads();
    const float proj = static_cast<float>(s_dot[0]);
    for (int c = tid; c < a.cols; c += kThreads) {
        const std::size_t oi = row_o + static_cast<std::size_t>(c);
        const float w = weight_sl[row_w + static_cast<std::size_t>(c)];
        const float o =
            (orth_bf16_sl != nullptr) ? __bfloat162float(orth_bf16_sl[oi]) : orth_f32_sl[oi];
        const float ot = o - proj * w;
        if (orth_bf16_sl != nullptr) {
            orth_bf16_sl[oi] = __float2bfloat16_rn(ot);
        } else {
            orth_f32_sl[oi] = ot;
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_stats_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    if (!(sc[1] > 0.0F)) {
        return;
    }
    __shared__ double s_usq[kWarps];
    __shared__ double s_wsq[kWarps];
    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * a.numel;
    const float* weight_sl =
        a.col_slices ? (a.weight_f32 + spec_off) : (a.weight_f32 + spec_off + local_off);
    const float* orth_f32_sl = (a.orth_f32 != nullptr) ? (a.orth_f32 + scratch_off) : nullptr;
    const __nv_bfloat16* orth_bf16_sl =
        (a.orth_bf16 != nullptr) ? (a.orth_bf16 + scratch_off) : nullptr;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool need_w = (a.d_radii_opt == nullptr);

    double loc_u = 0.0;
    double loc_w = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const float u =
            (orth_bf16_sl != nullptr) ? __bfloat162float(orth_bf16_sl[i]) : orth_f32_sl[i];
        loc_u += static_cast<double>(u) * static_cast<double>(u);
        if (need_w) {
            const std::size_t phys =
                muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
            const float w = weight_sl[phys];
            loc_w += static_cast<double>(w) * static_cast<double>(w);
        }
    }
    loc_u = warp_sum_f64(loc_u);
    loc_w = warp_sum_f64(loc_w);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_usq[warp] = loc_u;
        s_wsq[warp] = loc_w;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        double tu = 0.0;
        double tw = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tu += s_usq[w];
            tw += s_wsq[w];
        }
        if (tu > 0.0) {
            atomicAdd(sc + 2, static_cast<float>(tu));
        }
        if (need_w && tw > 0.0) {
            atomicAdd(sc, static_cast<float>(tw));
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_step_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    if (!(sc[1] > 0.0F)) {
        return;
    }
    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const float u_frob = sqrtf(fmaxf(sc[2], 0.0F));
    const float rad = (a.d_radii_opt != nullptr)
        ? a.d_radii_opt[a.meta.radius_off[spec_idx] + static_cast<std::size_t>(local_sl)]
        : sqrtf(fmaxf(sc[0], 0.0F));
    if (u_frob <= 1.0e-12F || rad <= 1.0e-12F) {
        return;
    }
    __shared__ double s_wtsq[kWarps];
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    const std::size_t scratch_off = static_cast<std::size_t>(sl) * a.numel;
    float* weight_sl =
        a.col_slices ? (a.weight_f32 + spec_off) : (a.weight_f32 + spec_off + local_off);
    __nv_bfloat16* weight_bf16_sl = (a.weight_bf16 != nullptr)
        ? (a.col_slices ? (a.weight_bf16 + spec_off) : (a.weight_bf16 + spec_off + local_off))
        : nullptr;
    const float* orth_f32_sl = (a.orth_f32 != nullptr) ? (a.orth_f32 + scratch_off) : nullptr;
    const __nv_bfloat16* orth_bf16_sl =
        (a.orth_bf16 != nullptr) ? (a.orth_bf16 + scratch_off) : nullptr;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;
    const std::size_t elem_offset = a.col_slices ? 0U : local_off;
    const std::uint64_t sr_seed = a.meta.sr_seed[spec_idx];
    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;

    // Soft-Hyperball noise floor (floor=1.0F): preserves 100% of rank>=1 signals while
    // eliminating 158x-306x re-amplification of Pion-suppressed pure-noise slices.
    const float step_scale = a.lr * rad / fmaxf(u_frob, 1.0F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double loc_wt = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float u =
            (orth_bf16_sl != nullptr) ? __bfloat162float(orth_bf16_sl[i]) : orth_f32_sl[i];
        const float wt = weight_sl[phys] - step_scale * u;
        weight_sl[phys] = wt;
        if (a.skip_frob_proj) {
            if (weight_bf16_sl != nullptr) {
                if (a.fair_cast_sr) {
                    weight_bf16_sl[phys] = sr_cast_f32_to_bf16(
                        wt,
                        splitmix64_rand16(sr_seed, eff_step, elem_offset + phys)
                    );
                } else {
                    weight_bf16_sl[phys] = __float2bfloat16(wt);
                }
            }
        } else {
            loc_wt += static_cast<double>(wt) * static_cast<double>(wt);
        }
    }
    if (a.skip_frob_proj) {
        return;
    }
    loc_wt = warp_sum_f64(loc_wt);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_wtsq[warp] = loc_wt;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        double tw = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tw += s_wtsq[w];
        }
        if (tw > 0.0) {
            atomicAdd(sc + 3, static_cast<float>(tw));
        }
    }
}

}  // namespace hydra3::v72
