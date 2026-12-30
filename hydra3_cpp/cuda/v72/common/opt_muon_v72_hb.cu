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

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_proj_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.y);
    if (sl >= a.total_slices) {
        return;
    }
    const float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    if (!(sc[1] > 0.0F)) {
        return;
    }
    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
    const float wt_frob = sqrtf(fmaxf(sc[3], 0.0F));
    const float rad = (a.d_radii_opt != nullptr)
        ? a.d_radii_opt[a.meta.radius_off[spec_idx] + static_cast<std::size_t>(local_sl)]
        : sqrtf(fmaxf(sc[0], 0.0F));
    if (wt_frob <= 1.0e-12F || rad <= 1.0e-12F) {
        return;
    }
    const std::size_t spec_off = a.meta.param_off[spec_idx];
    const std::size_t local_off = static_cast<std::size_t>(local_sl) * a.numel;
    float* weight_sl =
        a.col_slices ? (a.weight_f32 + spec_off) : (a.weight_f32 + spec_off + local_off);
    __nv_bfloat16* weight_bf16_sl = (a.weight_bf16 != nullptr)
        ? (a.col_slices ? (a.weight_bf16 + spec_off) : (a.weight_bf16 + spec_off + local_off))
        : nullptr;
    const int col_off = a.col_slices ? (local_sl * a.slice_cols) : 0;
    const std::size_t elem_offset = a.col_slices ? 0U : local_off;
    const std::uint64_t sr_seed = a.meta.sr_seed[spec_idx];

    const float proj_scale = rad / (wt_frob + 1.0e-12F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;

    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float w_new = weight_sl[phys] * proj_scale;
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

// Single-CTA-per-slice fused Hyperball stats + step + Frobenius sphere projection (0 atomics!).
__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_fused_1cta_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const int sl = static_cast<int>(blockIdx.x);
    if (sl >= a.total_slices) {
        return;
    }
    const float* sc = a.d_scalars_all + static_cast<std::size_t>(sl) * 4U;
    if (!(sc[1] > 0.0F)) {
        return;
    }
    __shared__ double s_red0[kWarps];
    __shared__ double s_red1[kWarps];
    __shared__ float s_scale;
    __shared__ float s_rad;

    const int spec_idx = sl / a.meta.slices_per_spec;
    const int local_sl = sl - spec_idx * a.meta.slices_per_spec;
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
    const bool need_w = (a.d_radii_opt == nullptr);
    const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    double loc_u = 0.0;
    double loc_w = 0.0;
    for (std::size_t i = tid; i < a.numel; i += static_cast<std::size_t>(kThreads)) {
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
    if (lane == 0) {
        s_red0[warp] = loc_u;
        s_red1[warp] = loc_w;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        double tu = 0.0;
        double tw = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            tu += s_red0[w];
            tw += s_red1[w];
        }
        const float u_frob = sqrtf(fmaxf(static_cast<float>(tu), 0.0F));
        const float rad = need_w
            ? sqrtf(fmaxf(static_cast<float>(tw), 0.0F))
            : a.d_radii_opt[a.meta.radius_off[spec_idx] + static_cast<std::size_t>(local_sl)];
        s_rad = rad;
        // Soft-Hyperball noise floor (floor=1.0F): preserves rank>=1 signals, damps pure noise.
        s_scale = (u_frob > 1.0e-12F && rad > 1.0e-12F) ? (a.lr * rad / fmaxf(u_frob, 1.0F)) : 0.0F;
    }
    __syncthreads();
    const float step_scale = s_scale;
    const float rad = s_rad;
    if (step_scale <= 0.0F) {
        return;
    }

    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;
    double loc_wt = 0.0;
    for (std::size_t i = tid; i < a.numel; i += static_cast<std::size_t>(kThreads)) {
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
    if (lane == 0) {
        s_red0[warp] = loc_wt;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        double twt = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            twt += s_red0[w];
        }
        const float wt_frob = sqrtf(fmaxf(static_cast<float>(twt), 0.0F));
        s_scale = (wt_frob > 1.0e-12F) ? (rad / (wt_frob + 1.0e-12F)) : 0.0F;
    }
    __syncthreads();
    const float proj_scale = s_scale;
    if (proj_scale <= 0.0F) {
        return;
    }

    for (std::size_t i = tid; i < a.numel; i += static_cast<std::size_t>(kThreads)) {
        const std::size_t phys = muon_phys_idx(i, a.slice_cols, a.full_cols, col_off, a.col_slices);
        const float w_new = weight_sl[phys] * proj_scale;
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

}  // namespace hydra3::v72
