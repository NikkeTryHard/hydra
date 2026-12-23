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

namespace hydra3::v72 {
namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr unsigned int kMaxBlocks = 256U;

// Remez-verified 5-step Polar Express minimax schedule (arXiv:2505.16932;
// l0 = 1e-2, safety cushion = 1.01 on initial Frobenius normalization).
constexpr float kPolarExpress5[5][3] = {
    {8.013236F, -22.925757F, 16.599415F},
    {3.607024F, -2.648598F, 0.511924F},
    {2.653628F, -1.939234F, 0.435039F},
    {1.949647F, -1.317431F, 0.371711F},
    {1.877922F, -1.255627F, 0.377704F},
};

constexpr float kStaticNsA = 3.4445F;
constexpr float kStaticNsB = -4.7750F;
constexpr float kStaticNsC = 2.0315F;

// Pion High-Pass NS (arXiv:2605.19282 Eqs. 7-8, strictly Promotion-then-Suppression order):
//   Promotion:   f_p(s) = 1.875*s - 1.25*s^3 + 0.375*s^5
//   Suppression: f_s(s) = 0.0*s   + 2.5*s^3  - 1.5*s^5  (cubic noise rejection, a=0 skips copy!)
constexpr float kPionPromo[3] = {1.875F, -1.25F, 0.375F};
constexpr float kPionSupp[3] = {0.0F, 2.5F, -1.5F};

__device__ __forceinline__ std::size_t muon_phys_idx(
    std::size_t i,
    int slice_cols,
    int full_cols,
    int slice_col_offset,
    bool col_slices
) noexcept {
    if (!col_slices) {
        return i;
    }
    const std::size_t sc = static_cast<std::size_t>(slice_cols);
    const std::size_t r = i / sc;
    const std::size_t c = i - r * sc;
    return r * static_cast<std::size_t>(full_cols) + static_cast<std::size_t>(slice_col_offset) + c;
}

__device__ __forceinline__ double warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ std::uint32_t splitmix64_rand16(
    std::uint64_t seed,
    std::uint32_t step,
    std::size_t idx
) noexcept {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31U);
    return static_cast<std::uint32_t>(z & 0xFFFFU);
}

__device__ __forceinline__ __nv_bfloat16 sr_cast_f32_to_bf16(float x, std::uint32_t r16) noexcept {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x7F800000U) {
        return __float2bfloat16(x);
    }
    if (abs_bits >= 0x7F7F0000U) {
        const std::uint32_t sign_hi = (bits >> 16U) & 0x8000U;
        return __ushort_as_bfloat16(static_cast<unsigned short>(sign_hi | 0x7F7FU));
    }
    const std::uint32_t rounded = bits + (r16 & 0xFFFFU);
    return __ushort_as_bfloat16(static_cast<unsigned short>(rounded >> 16U));
}

__device__ __forceinline__ bool should_skip(
    const std::uint32_t* nonfinite_flag,
    const float* grad_norm_sq
) noexcept {
    if (nonfinite_flag != nullptr && *nonfinite_flag != 0U) {
        return true;
    }
    if (grad_norm_sq != nullptr && !isfinite(*grad_norm_sq)) {
        return true;
    }
    return false;
}

struct MuonGroupSpecMeta {
    std::size_t param_off[kV72MuonMaxGroupSpecs]{};
    std::size_t radius_off[kV72MuonMaxGroupSpecs]{};
    std::uint64_t sr_seed[kV72MuonMaxGroupSpecs]{};
    int slices_per_spec = 1;
    int num_specs = 1;
};

struct MuonPrepArgs {
    const float* grad_f32 = nullptr;
    float* mom_f32 = nullptr;
    float* x_cur_f32 = nullptr;
    __nv_bfloat16* x_cur_bf16 = nullptr;
    float* d_scalars_all = nullptr;  // [total_slices, 4]
    const float* grad_norm_sq = nullptr;
    const std::uint32_t* nonfinite_flag = nullptr;
    std::size_t numel = 0U;
    int slice_cols = 0;
    int full_cols = 0;
    int total_slices = 0;
    bool col_slices = false;
    float beta1 = 0.0F;
    float max_grad_norm = 0.0F;
    float frob_cushion = 1.0F;
    float grad_scale = 1.0F;
    MuonGroupSpecMeta meta{};
};

struct MuonApplyArgs {
    float* weight_f32 = nullptr;
    __nv_bfloat16* weight_bf16 = nullptr;
    const float* orth_f32 = nullptr;
    const __nv_bfloat16* orth_bf16 = nullptr;
    const float* weight_init_f32 = nullptr;
    const float* d_scalars_all = nullptr;
    const float* grad_norm_sq = nullptr;
    const std::uint32_t* nonfinite_flag = nullptr;
    std::size_t numel = 0U;
    int slice_cols = 0;
    int full_cols = 0;
    int total_slices = 0;
    bool col_slices = false;
    float lr = 0.0F;
    float eff_rms_scale = 0.0F;
    float weight_decay = 0.0F;
    float l2_init_wd = 0.0F;
    bool cautious_wd = true;
    bool fair_cast_sr = false;
    std::uint32_t step = 1U;
    MuonGroupSpecMeta meta{};
};

struct MuonHyperballArgs {
    float* weight_f32 = nullptr;
    __nv_bfloat16* weight_bf16 = nullptr;
    const float* orth_f32 = nullptr;
    const __nv_bfloat16* orth_bf16 = nullptr;
    const float* d_radii_opt = nullptr;  // optional base pointer
    float* d_scalars_all = nullptr;  // [total_slices, 4]
    const float* grad_norm_sq = nullptr;
    const std::uint32_t* nonfinite_flag = nullptr;
    std::size_t numel = 0U;
    int slice_cols = 0;
    int full_cols = 0;
    int total_slices = 0;
    bool col_slices = false;
    float lr = 0.0F;
    bool fair_cast_sr = false;
    bool skip_frob_proj = false;
    std::uint32_t step = 1U;
    MuonGroupSpecMeta meta{};
};

struct MuonRowTangentArgs {
    const float* weight_f32 = nullptr;
    float* orth_f32 = nullptr;
    __nv_bfloat16* orth_bf16 = nullptr;
    const float* d_scalars_all = nullptr;
    const float* grad_norm_sq = nullptr;
    const std::uint32_t* nonfinite_flag = nullptr;
    int rows = 0;
    int cols = 0;
    int full_cols = 0;
    int total_slices = 0;
    bool col_slices = false;
    MuonGroupSpecMeta meta{};
};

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

__global__ void __launch_bounds__(256, 2) v72_muon_zero_wsq_kernel(
    float* d_scalars_all,
    int num_slices
) {
    const int sl = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (sl < num_slices) {
        d_scalars_all[static_cast<std::size_t>(sl) * 4U] = 0.0F;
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

void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* tag) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(tag) + ": cublas error " + std::to_string(st));
    }
}

struct MuonLtDeviceCtx {
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    std::size_t ws_bytes = 0U;
};

struct MuonLtKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int batch = 0;
    std::int64_t stride_a = 0;
    std::int64_t stride_b = 0;
    std::int64_t stride_c = 0;
    int op_a = 0;
    int op_b = 0;
    int dtype_id = 0;  // 0 = FP32, 1 = BF16
    int compute_id = 0;  // 0 = 32F, 1 = 32F_FAST_TF32
    int has_beta = 0;
    int c_eq_d = 1;
    int dev = 0;

    bool operator==(const MuonLtKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
            batch == o.batch && stride_a == o.stride_a && stride_b == o.stride_b &&
            stride_c == o.stride_c && op_a == o.op_a && op_b == o.op_b && dtype_id == o.dtype_id &&
            compute_id == o.compute_id && has_beta == o.has_beta && c_eq_d == o.c_eq_d &&
            dev == o.dev;
    }
};

struct MuonLtKeyHash {
    std::size_t operator()(const MuonLtKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        std::size_t h = static_cast<std::size_t>(x.m) * kMix;
        auto mix = [&](std::size_t v) noexcept {
            h ^= v + kMix + (h << 6U) + (h >> 2U);
        };
        mix(static_cast<std::size_t>(x.n));
        mix(static_cast<std::size_t>(x.k));
        mix(static_cast<std::size_t>(x.lda));
        mix(static_cast<std::size_t>(x.ldb));
        mix(static_cast<std::size_t>(x.ldc));
        mix(static_cast<std::size_t>(x.batch));
        mix(static_cast<std::size_t>(x.stride_a));
        mix(static_cast<std::size_t>(x.stride_b));
        mix(static_cast<std::size_t>(x.stride_c));
        mix(static_cast<std::size_t>(
            (x.op_a << 12) | (x.op_b << 10) | (x.dtype_id << 8) | (x.compute_id << 6) |
            (x.has_beta << 5) | (x.c_eq_d << 4) | x.dev
        ));
        return h;
    }
};

struct MuonLtStreamKey {
    int dev = 0;
    std::uintptr_t stream_id = 0U;

    bool operator==(const MuonLtStreamKey& o) const noexcept {
        return dev == o.dev && stream_id == o.stream_id;
    }
};

struct MuonLtStreamKeyHash {
    std::size_t operator()(const MuonLtStreamKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        return (static_cast<std::size_t>(x.dev) * kMix) ^ (x.stream_id + (x.stream_id >> 7U));
    }
};

struct MuonLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::size_t algo_ws_bytes = 0U;
    bool has_algo = false;
};

struct MuonLtRegistry {
    std::mutex mu;
    std::unordered_map<int, cublasLtHandle_t> dev_handles;
    std::unordered_map<int, int> dev_ws_count;
    std::unordered_map<MuonLtStreamKey, MuonLtDeviceCtx, MuonLtStreamKeyHash> stream_ctxs;
    std::unordered_map<MuonLtKey, MuonLtPlan, MuonLtKeyHash> plans;
};

MuonLtRegistry& muon_lt_registry() {
    // Intentionally immortal to avoid CUDA teardown order issues at process exit.
    static auto* reg = new MuonLtRegistry();
    return *reg;
}

MuonLtDeviceCtx get_muon_lt_dev_ctx(int dev, cudaStream_t stream) {
    const MuonLtStreamKey skey{dev, reinterpret_cast<std::uintptr_t>(stream)};
    thread_local std::unordered_map<MuonLtStreamKey, MuonLtDeviceCtx, MuonLtStreamKeyHash> tl_ctxs;
    const auto tl_it = tl_ctxs.find(skey);
    if (tl_it != tl_ctxs.end()) {
        return tl_it->second;
    }
    auto& reg = muon_lt_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const auto it = reg.stream_ctxs.find(skey);
    if (it != reg.stream_ctxs.end()) {
        tl_ctxs.emplace(skey, it->second);
        return it->second;
    }
    cublasLtHandle_t handle = nullptr;
    const auto hit = reg.dev_handles.find(dev);
    if (hit != reg.dev_handles.end()) {
        handle = hit->second;
    } else {
        check_cublas(cublasLtCreate(&handle), "v72_muon_lt_create");
        reg.dev_handles.emplace(dev, handle);
    }
    MuonLtDeviceCtx ctx{};
    ctx.handle = handle;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    constexpr int kMaxStreamWsPerDev = 32;
    int& ws_cnt = reg.dev_ws_count[dev];
    if (!capturing && ws_cnt < kMaxStreamWsPerDev) {
        constexpr std::size_t kMuonLtWsBytes = std::size_t{4U} << 20U;
        if (cudaMalloc(&ctx.ws, kMuonLtWsBytes) == cudaSuccess && ctx.ws != nullptr) {
            ctx.ws_bytes = kMuonLtWsBytes;
            ++ws_cnt;
        } else {
            (void)cudaGetLastError();
            ctx.ws = nullptr;
            ctx.ws_bytes = 0U;
        }
    }
    if (!capturing && ctx.ws != nullptr) {
        reg.stream_ctxs.emplace(skey, ctx);
        tl_ctxs.emplace(skey, ctx);
    }
    return ctx;
}

MuonLtPlan build_muon_lt_plan(
    const MuonLtDeviceCtx& ctx,
    const MuonLtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t dtype,
    cublasComputeType_t ct
) {
    MuonLtPlan p{};
    check_cublas(cublasLtMatmulDescCreate(&p.op_desc, ct, CUDA_R_32F), "v72_muon_lt_op");
    check_cublas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
        "v72_muon_lt_ta"
    );
    check_cublas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
        "v72_muon_lt_tb"
    );

    const std::uint64_t a_rows = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.m : key.k);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.k : key.n);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    check_cublas(
        cublasLtMatrixLayoutCreate(&p.a_desc, dtype, a_rows, a_cols, key.lda),
        "v72_muon_lt_adesc"
    );
    check_cublas(
        cublasLtMatrixLayoutCreate(&p.b_desc, dtype, b_rows, b_cols, key.ldb),
        "v72_muon_lt_bdesc"
    );
    check_cublas(
        cublasLtMatrixLayoutCreate(
            &p.c_desc,
            dtype,
            static_cast<std::uint64_t>(key.m),
            static_cast<std::uint64_t>(key.n),
            key.ldc
        ),
        "v72_muon_lt_cdesc"
    );
    if (key.batch > 1) {
        const std::int32_t bc = static_cast<std::int32_t>(key.batch);
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.a_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_abc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.a_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_a,
                sizeof(key.stride_a)
            ),
            "v72_muon_lt_asa"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.b_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_bbc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.b_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_b,
                sizeof(key.stride_b)
            ),
            "v72_muon_lt_bsb"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.c_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_cbc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.c_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_c,
                sizeof(key.stride_c)
            ),
            "v72_muon_lt_csc"
        );
    }

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "v72_muon_lt_pref");
    check_cublas(
        cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx.ws_bytes,
            sizeof(ctx.ws_bytes)
        ),
        "v72_muon_lt_pref_ws"
    );
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        ctx.handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        pref,
        1,
        &res,
        &returned
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0 && res.state == CUBLAS_STATUS_SUCCESS &&
        res.workspaceSize <= ctx.ws_bytes) {
        p.algo = res.algo;
        p.algo_ws_bytes = res.workspaceSize;
        p.has_algo = true;
    }
    return p;
}

struct MuonLtGemmArgs {
    int dev = 0;
    cublasOperation_t op_a = CUBLAS_OP_N;
    cublasOperation_t op_b = CUBLAS_OP_N;
    int m = 0;
    int n = 0;
    int k = 0;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int batch = 0;
    std::int64_t stride_a = 0;
    std::int64_t stride_b = 0;
    std::int64_t stride_c = 0;
    cudaDataType_t dtype = CUDA_R_32F;
    cublasComputeType_t ct = CUBLAS_COMPUTE_32F;
    float alpha = 1.0F;
    float beta = 0.0F;
    const void* a = nullptr;
    const void* b = nullptr;
    const void* c = nullptr;
    void* d = nullptr;
    std::size_t d_bytes = 0U;
    cudaStream_t stream = nullptr;
    const char* tag = "";
};

void run_muon_lt_gemm(const MuonLtGemmArgs& g) {
    const MuonLtDeviceCtx ctx = get_muon_lt_dev_ctx(g.dev, g.stream);
    const MuonLtKey key{
        g.m,
        g.n,
        g.k,
        g.lda,
        g.ldb,
        g.ldc,
        g.batch,
        g.stride_a,
        g.stride_b,
        g.stride_c,
        static_cast<int>(g.op_a),
        static_cast<int>(g.op_b),
        (g.dtype == CUDA_R_16BF) ? 1 : 0,
        (g.ct == CUBLAS_COMPUTE_32F_FAST_TF32) ? 1 : 0,
        (g.beta != 0.0F) ? 1 : 0,
        (g.c == g.d) ? 1 : 0,
        g.dev
    };

    thread_local std::unordered_map<MuonLtKey, MuonLtPlan, MuonLtKeyHash> tl_plans;
    auto tl_it = tl_plans.find(key);
    if (tl_it == tl_plans.end()) {
        auto& reg = muon_lt_registry();
        MuonLtPlan plan{};
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            const auto it = reg.plans.find(key);
            if (it != reg.plans.end()) {
                plan = it->second;
                found = true;
            }
        }
        if (!found) {
            MuonLtPlan built = build_muon_lt_plan(ctx, key, g.op_a, g.op_b, g.dtype, g.ct);
            std::lock_guard<std::mutex> lk(reg.mu);
            const auto [ins_it, inserted] = reg.plans.emplace(key, built);
            plan = ins_it->second;
            if (!inserted) {
                (void)cublasLtMatrixLayoutDestroy(built.c_desc);
                (void)cublasLtMatrixLayoutDestroy(built.b_desc);
                (void)cublasLtMatrixLayoutDestroy(built.a_desc);
                (void)cublasLtMatmulDescDestroy(built.op_desc);
            }
        }
        tl_it = tl_plans.emplace(key, plan).first;
    }

    const MuonLtPlan& plan = tl_it->second;
    const cublasLtMatmulAlgo_t* algo_ptr =
        (plan.has_algo && plan.algo_ws_bytes <= ctx.ws_bytes) ? &plan.algo : nullptr;
    cublasStatus_t st = cublasLtMatmul(
        ctx.handle,
        plan.op_desc,
        &g.alpha,
        g.a,
        plan.a_desc,
        g.b,
        plan.b_desc,
        &g.beta,
        g.c,
        plan.c_desc,
        g.d,
        plan.c_desc,
        algo_ptr,
        ctx.ws,
        ctx.ws_bytes,
        g.stream
    );
    if (st != CUBLAS_STATUS_SUCCESS && algo_ptr != nullptr) {
        st = cublasLtMatmul(
            ctx.handle,
            plan.op_desc,
            &g.alpha,
            g.a,
            plan.a_desc,
            g.b,
            plan.b_desc,
            &g.beta,
            g.c,
            plan.c_desc,
            g.d,
            plan.c_desc,
            nullptr,
            ctx.ws,
            ctx.ws_bytes,
            g.stream
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS && g.c != g.d && g.beta != 0.0F) {
        check_cuda(
            cudaMemcpyAsync(g.d, g.c, g.d_bytes, cudaMemcpyDeviceToDevice, g.stream),
            "v72_muon_lt_fallback_copy"
        );
        st = cublasLtMatmul(
            ctx.handle,
            plan.op_desc,
            &g.alpha,
            g.a,
            plan.a_desc,
            g.b,
            plan.b_desc,
            &g.beta,
            g.d,
            plan.c_desc,
            g.d,
            plan.c_desc,
            algo_ptr,
            ctx.ws,
            ctx.ws_bytes,
            g.stream
        );
        if (st != CUBLAS_STATUS_SUCCESS && algo_ptr != nullptr) {
            st = cublasLtMatmul(
                ctx.handle,
                plan.op_desc,
                &g.alpha,
                g.a,
                plan.a_desc,
                g.b,
                plan.b_desc,
                &g.beta,
                g.d,
                plan.c_desc,
                g.d,
                plan.c_desc,
                nullptr,
                ctx.ws,
                ctx.ws_bytes,
                g.stream
            );
        }
    }
    check_cublas(st, g.tag);
}

}  // namespace

void launch_v72_muon_group_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72GroupViews& v,
    cudaStream_t stream
) {
    (void)cublas;
    if (cfg.rows <= 0 || cfg.cols <= 0 || cfg.num_slices <= 0 || cfg.lr <= 0.0F ||
        v.num_items <= 0 || v.items == nullptr || v.weight_f32 == nullptr ||
        v.grad_f32 == nullptr || v.mom_f32 == nullptr || v.scratch_f32 == nullptr) {
        return;
    }
    if (v.num_items > kV72MuonMaxGroupSpecs) {
        throw std::invalid_argument(
            "launch_v72_muon_group_step: num_items > kV72MuonMaxGroupSpecs"
        );
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }

    MuonGroupSpecMeta meta{};
    meta.slices_per_spec = cfg.num_slices;
    meta.num_specs = v.num_items;
    for (int i = 0; i < v.num_items; ++i) {
        meta.param_off[i] = v.items[i].param_offset;
        meta.radius_off[i] = v.items[i].radius_offset;
        meta.sr_seed[i] = v.items[i].sr_seed;
    }

    const int m = cfg.rows;
    const int n = cfg.cols;
    const int sl_per = cfg.num_slices;
    const int total_sl = v.num_items * sl_per;
    const std::size_t mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const bool wide = (m <= n);
    const int s_dim = wide ? m : n;
    const int max_dim = wide ? n : m;
    const std::size_t ss = static_cast<std::size_t>(s_dim) * static_cast<std::size_t>(s_dim);
    const bool is_pion = (cfg.ns_mode != V72NsMode::PolarExpress5);
    const bool use_pe = (!is_pion && cfg.ns_iters >= 5);
    const int pion_kp = (cfg.ns_mode == V72NsMode::Pion23) ? 2 : 3;
    const bool use_bf16 = cfg.bf16_ns;
    const int full_cols = cfg.col_slices ? (sl_per * n) : n;
    const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const std::size_t elem_bytes = use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const cublasComputeType_t ct =
        (!use_bf16 && cfg.allow_tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    const std::size_t total_sl_u = static_cast<std::size_t>(total_sl);
    float* x_f32_all = v.scratch_f32;
    float* second_all = x_f32_all + total_sl_u * mn;
    float* gram_a_all = second_all + total_sl_u * mn;
    float* gram_b_all = gram_a_all + total_sl_u * ss;
    float* scalars_all = gram_b_all + total_sl_u * ss;

    void* x_cur = use_bf16 ? static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(second_all))
                           : static_cast<void*>(x_f32_all);
    void* x_nxt = use_bf16
        ? static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(second_all) + total_sl_u * mn)
        : static_cast<void*>(second_all);
    void* gram_a = static_cast<void*>(gram_a_all);
    void* gram_b = static_cast<void*>(gram_b_all);

    const std::size_t need = (mn + kThreads - 1U) / kThreads;
    const unsigned int cap_x = (total_sl > 4) ? ((1024U / static_cast<unsigned int>(total_sl)) > 0U
                                                     ? (1024U / static_cast<unsigned int>(total_sl))
                                                     : 1U)
                                              : kMaxBlocks;
    const unsigned int max_x = (cap_x < kMaxBlocks) ? cap_x : kMaxBlocks;
    const unsigned int grid_1d = static_cast<unsigned int>(need < max_x ? need : max_x);
    const dim3 grid_2d(grid_1d, static_cast<unsigned int>(total_sl));
    const float eff_rms_scale = cfg.rms_scale * std::sqrt(static_cast<float>(max_dim));
    const bool use_1cta_fused = (total_sl >= 4 && mn <= 65536U);
    const bool use_hb = cfg.enable_hyperball;

    const MuonPrepArgs prep{
        v.grad_f32,
        v.mom_f32,
        x_f32_all,
        use_bf16 ? reinterpret_cast<__nv_bfloat16*>(x_cur) : nullptr,
        scalars_all,
        v.grad_norm_sq,
        v.nonfinite_flag,
        mn,
        n,
        full_cols,
        total_sl,
        cfg.col_slices,
        cfg.beta1,
        cfg.max_grad_norm,
        (use_pe || is_pion) ? 1.01F : 1.0F,
        cfg.grad_scale,
        meta
    };
    if (use_1cta_fused) {
        v72_muon_prep_frob_1cta_kernel<<<
            static_cast<unsigned int>(total_sl),
            kThreads,
            0U,
            stream>>>(prep);
    } else {
        check_cuda(
            cudaMemsetAsync(scalars_all, 0, total_sl_u * 4U * sizeof(float), stream),
            "v72_muon_zero_sc"
        );
        v72_muon_prep_kernel<<<grid_2d, kThreads, 0U, stream>>>(prep);
        v72_muon_frob_norm_kernel<<<grid_2d, kThreads, 0U, stream>>>(prep);
    }
    check_cuda(cudaGetLastError(), "v72_muon_prep");

    const std::int64_t stride_mn = static_cast<std::int64_t>(mn);
    const std::int64_t stride_ss = static_cast<std::int64_t>(ss);
    const std::size_t gram_bytes = total_sl_u * ss * elem_bytes;
    const std::size_t x_bytes = total_sl_u * mn * elem_bytes;

    for (int it = 0; it < cfg.ns_iters; ++it) {
        float ca = kStaticNsA;
        float cb = kStaticNsB;
        float cc = kStaticNsC;
        if (is_pion) {
            const float* coeff = (it < pion_kp) ? kPionPromo : kPionSupp;
            ca = coeff[0];
            cb = coeff[1];
            cc = coeff[2];
        } else if (use_pe) {
            const int pe_idx = (it < 5) ? it : 4;
            ca = kPolarExpress5[pe_idx][0];
            cb = kPolarExpress5[pe_idx][1];
            cc = kPolarExpress5[pe_idx][2];
        }

        if (wide) {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_T, CUBLAS_OP_N, m,          m,         n,
                 n,         n,           m,           total_sl,   stride_mn, stride_mn,
                 stride_ss, dtype,       ct,          1.0F,       0.0F,      x_cur,
                 x_cur,     gram_a,      gram_a,      gram_bytes, stream,    "v72_muon_gram_wide"}
            );
        } else {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_T, n,          n,         m,
                 n,         n,           n,           total_sl,   stride_mn, stride_mn,
                 stride_ss, dtype,       ct,          1.0F,       0.0F,      x_cur,
                 x_cur,     gram_a,      gram_a,      gram_bytes, stream,    "v72_muon_gram_tall"}
            );
        }

        // Out-of-place C != D: gram_b = cc * (gram_a @ gram_a) + cb * gram_a (zero D2D copy!).
        run_muon_lt_gemm(
            {dev,       CUBLAS_OP_N, CUBLAS_OP_N, s_dim,      s_dim,     s_dim,
             s_dim,     s_dim,       s_dim,       total_sl,   stride_ss, stride_ss,
             stride_ss, dtype,       ct,          cc,         cb,        gram_a,
             gram_a,    gram_a,      gram_b,      gram_bytes, stream,    "v72_muon_b_poly"}
        );

        // Out-of-place C != D: x_nxt = B @ X + ca * X (or X @ B + ca * X) with zero D2D copy!
        const void* c_apply = (ca != 0.0F) ? x_cur : x_nxt;
        if (wide) {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_N, n,        m,         m,
                 n,         m,           n,           total_sl, stride_mn, stride_ss,
                 stride_mn, dtype,       ct,          1.0F,     ca,        x_cur,
                 gram_b,    c_apply,     x_nxt,       x_bytes,  stream,    "v72_muon_apply_wide"}
            );
        } else {
            run_muon_lt_gemm(
                {dev,       CUBLAS_OP_N, CUBLAS_OP_N, n,        m,         n,
                 n,         n,           n,           total_sl, stride_ss, stride_mn,
                 stride_mn, dtype,       ct,          1.0F,     ca,        gram_b,
                 x_cur,     c_apply,     x_nxt,       x_bytes,  stream,    "v72_muon_apply_tall"}
            );
        }
        void* tmp = x_cur;
        x_cur = x_nxt;
        x_nxt = tmp;
    }

    if (cfg.row_tangent_proj) {
        const MuonRowTangentArgs rta{
            v.weight_f32,
            use_bf16 ? nullptr : static_cast<float*>(x_cur),
            use_bf16 ? static_cast<__nv_bfloat16*>(x_cur) : nullptr,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            m,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            meta
        };
        const dim3 rt_grid(static_cast<unsigned int>(m), static_cast<unsigned int>(total_sl));
        v72_muon_row_tangent_proj_kernel<<<rt_grid, kThreads, 0U, stream>>>(rta);
    }
    if (use_hb) {
        const MuonHyperballArgs hb{
            v.weight_f32,
            v.weight_bf16,
            use_bf16 ? nullptr : static_cast<const float*>(x_cur),
            use_bf16 ? static_cast<const __nv_bfloat16*>(x_cur) : nullptr,
            v.hyperball_radii_f32,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            mn,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            cfg.lr,
            cfg.fair_cast_sr,
            cfg.row_tangent_proj,
            cfg.step,
            meta
        };
        if (use_1cta_fused) {
            v72_muon_hb_fused_1cta_kernel<<<
                static_cast<unsigned int>(total_sl),
                kThreads,
                0U,
                stream>>>(hb);
        } else {
            if (v.hyperball_radii_f32 == nullptr) {
                const unsigned int z_blk = static_cast<unsigned int>((total_sl + 255) / 256);
                v72_muon_zero_wsq_kernel<<<z_blk, 256U, 0U, stream>>>(scalars_all, total_sl);
            }
            v72_muon_hb_stats_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            v72_muon_hb_step_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            if (!cfg.row_tangent_proj) {
                v72_muon_hb_proj_kernel<<<grid_2d, kThreads, 0U, stream>>>(hb);
            }
        }
    } else {
        const float eff_l2_init_wd =
            (cfg.row_tangent_proj || cfg.l2_init_wd <= 0.0F) ? 0.0F : cfg.l2_init_wd;
        const float* eff_init_ptr = (eff_l2_init_wd > 0.0F) ? v.weight_init_f32 : nullptr;
        const MuonApplyArgs apply{
            v.weight_f32,
            v.weight_bf16,
            use_bf16 ? nullptr : static_cast<const float*>(x_cur),
            use_bf16 ? static_cast<const __nv_bfloat16*>(x_cur) : nullptr,
            eff_init_ptr,
            scalars_all,
            v.grad_norm_sq,
            v.nonfinite_flag,
            mn,
            n,
            full_cols,
            total_sl,
            cfg.col_slices,
            cfg.lr,
            eff_rms_scale,
            cfg.row_tangent_proj ? 0.0F : cfg.weight_decay,
            eff_l2_init_wd,
            cfg.cautious_wd,
            cfg.fair_cast_sr,
            cfg.step,
            meta
        };
        v72_muon_apply_kernel<<<grid_2d, kThreads, 0U, stream>>>(apply);
    }
    check_cuda(cudaGetLastError(), "v72_muon_step");
}

void launch_v72_muon_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72Views& v,
    cudaStream_t stream
) {
    const MuonV72GroupItem item{0U, 0U, cfg.sr_seed};
    const MuonV72GroupViews gv{
        v.weight_f32,
        v.weight_bf16,
        v.grad_f32,
        v.mom_f32,
        v.scratch_f32,
        v.grad_norm_sq,
        v.nonfinite_flag,
        v.hyperball_radii_f32,
        v.weight_init_f32,
        &item,
        1
    };
    launch_v72_muon_group_step(cublas, cfg, gv, stream);
}

}  // namespace hydra3::v72
