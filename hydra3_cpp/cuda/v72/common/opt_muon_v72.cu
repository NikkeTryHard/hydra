#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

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

struct MuonPrepArgs {
    const float* grad_f32;
    float* mom_f32;
    float* x_cur_f32;
    __nv_bfloat16* x_cur_bf16;
    float* d_frob_sq;
    float* d_grad_sq;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    std::size_t numel;
    int slice_cols;
    int full_cols;
    int slice_col_offset;
    bool col_slices;
    float beta1;
    float max_grad_norm;
    float frob_cushion;
    float grad_scale;
};

struct MuonApplyArgs {
    float* weight_f32;
    __nv_bfloat16* weight_bf16;
    const float* orth_f32;
    const __nv_bfloat16* orth_bf16;
    const float* d_grad_sq;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    std::size_t numel;
    std::size_t elem_offset;
    int slice_cols;
    int full_cols;
    int slice_col_offset;
    bool col_slices;
    float lr;
    float eff_rms_scale;
    float weight_decay;
    bool cautious_wd;
    bool fair_cast_sr;
    std::uint32_t step;
    std::uint64_t sr_seed;
};

struct MuonHyperballArgs {
    float* weight_f32;
    __nv_bfloat16* weight_bf16;
    const float* orth_f32;
    const __nv_bfloat16* orth_bf16;
    const float* d_radius_opt;
    float* d_w_frob_sq;
    const float* d_grad_sq;
    float* d_u_frob_sq;
    float* d_wt_frob_sq;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    std::size_t numel;
    std::size_t elem_offset;
    int slice_cols;
    int full_cols;
    int slice_col_offset;
    bool col_slices;
    float lr;
    bool fair_cast_sr;
    std::uint32_t step;
    std::uint64_t sr_seed;
};

struct MuonRowTangentArgs {
    const float* weight_f32;
    float* orth_f32;
    __nv_bfloat16* orth_bf16;
    const float* d_grad_sq;
    const float* grad_norm_sq;
    const std::uint32_t* nonfinite_flag;
    int rows;
    int cols;
    int full_cols;
    int slice_col_offset;
    bool col_slices;
};

__global__ void __launch_bounds__(kThreads, 4) v72_muon_prep_kernel(MuonPrepArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    __shared__ double s_sq[kWarps];
    __shared__ double s_gsq[kWarps];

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
        const std::size_t phys =
            muon_phys_idx(i, a.slice_cols, a.full_cols, a.slice_col_offset, a.col_slices);
        const float g = a.grad_f32[phys] * eff_scale;
        loc_gsq += static_cast<double>(g) * static_cast<double>(g);
        const float m_new = a.beta1 * a.mom_f32[phys] + one_m_b1 * g;
        a.mom_f32[phys] = m_new;
        const float x0 = a.beta1 * m_new + one_m_b1 * g;
        a.x_cur_f32[i] = x0;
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
            atomicAdd(a.d_frob_sq, static_cast<float>(tot));
        }
        if (tot_g > 0.0) {
            atomicAdd(a.d_grad_sq, fmaxf(static_cast<float>(tot_g), 1.0e-30F));
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_frob_norm_kernel(MuonPrepArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const bool has_grad = (*a.d_grad_sq > 0.0F);
    const float frob = has_grad ? sqrtf(fmaxf(*a.d_frob_sq, 0.0F)) : 0.0F;
    const float inv_frob =
        (has_grad && frob > 1.0e-12F) ? (1.0F / (a.frob_cushion * frob + 1.0e-7F)) : 0.0F;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const float v = (inv_frob > 0.0F) ? (a.x_cur_f32[i] * inv_frob) : 0.0F;
        if (a.x_cur_bf16 != nullptr) {
            a.x_cur_bf16[i] = __float2bfloat16_rn(v);
        } else {
            a.x_cur_f32[i] = v;
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_apply_kernel(MuonApplyArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq)) {
        return;
    }
    const bool has_grad = (*a.d_grad_sq > 0.0F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;

    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys =
            muon_phys_idx(i, a.slice_cols, a.full_cols, a.slice_col_offset, a.col_slices);
        const float raw_u =
            (a.orth_bf16 != nullptr) ? __bfloat162float(a.orth_bf16[i]) : a.orth_f32[i];
        const float u = has_grad ? (raw_u * a.eff_rms_scale) : 0.0F;
        const float w_old = a.weight_f32[phys];
        float wd_term = 0.0F;
        if (a.weight_decay > 0.0F) {
            const bool active_wd = a.cautious_wd ? (u * w_old > 0.0F) : has_grad;
            if (active_wd) {
                wd_term = a.lr * a.weight_decay * w_old;
            }
        }
        const float w_new = w_old - a.lr * u - wd_term;
        if (w_new != w_old) {
            a.weight_f32[phys] = w_new;
            if (a.weight_bf16 != nullptr) {
                if (a.fair_cast_sr) {
                    a.weight_bf16[phys] = sr_cast_f32_to_bf16(
                        w_new,
                        splitmix64_rand16(a.sr_seed, eff_step, a.elem_offset + phys)
                    );
                } else {
                    a.weight_bf16[phys] = __float2bfloat16(w_new);
                }
            }
        }
    }
}

// Muown row-wise tangent projection: O[r] <- O[r] - (<O[r], W[r]> / ||W[r]||^2) * W[r].
__global__ void __launch_bounds__(kThreads, 4) v72_muon_row_tangent_proj_kernel(
    MuonRowTangentArgs a
) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq) || !(*a.d_grad_sq > 0.0F)) {
        return;
    }
    const int r = static_cast<int>(blockIdx.x);
    if (r >= a.rows) {
        return;
    }
    __shared__ double s_dot[kWarps];
    __shared__ double s_wsq[kWarps];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t row_o = static_cast<std::size_t>(r) * static_cast<std::size_t>(a.cols);
    const std::size_t row_w = a.col_slices
        ? (static_cast<std::size_t>(r) * static_cast<std::size_t>(a.full_cols) +
           static_cast<std::size_t>(a.slice_col_offset))
        : row_o;

    double loc_dot = 0.0;
    double loc_wsq = 0.0;
    for (int c = tid; c < a.cols; c += kThreads) {
        const float w = a.weight_f32[row_w + static_cast<std::size_t>(c)];
        const float o = (a.orth_bf16 != nullptr)
            ? __bfloat162float(a.orth_bf16[row_o + static_cast<std::size_t>(c)])
            : a.orth_f32[row_o + static_cast<std::size_t>(c)];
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
        const float w = a.weight_f32[row_w + static_cast<std::size_t>(c)];
        const float o =
            (a.orth_bf16 != nullptr) ? __bfloat162float(a.orth_bf16[oi]) : a.orth_f32[oi];
        const float ot = o - proj * w;
        if (a.orth_bf16 != nullptr) {
            a.orth_bf16[oi] = __float2bfloat16_rn(ot);
        } else {
            a.orth_f32[oi] = ot;
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_stats_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq) || !(*a.d_grad_sq > 0.0F)) {
        return;
    }
    __shared__ double s_usq[kWarps];
    __shared__ double s_wsq[kWarps];
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool need_w = (a.d_radius_opt == nullptr);

    double loc_u = 0.0;
    double loc_w = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const float u = (a.orth_bf16 != nullptr) ? __bfloat162float(a.orth_bf16[i]) : a.orth_f32[i];
        loc_u += static_cast<double>(u) * static_cast<double>(u);
        if (need_w) {
            const std::size_t phys =
                muon_phys_idx(i, a.slice_cols, a.full_cols, a.slice_col_offset, a.col_slices);
            const float w = a.weight_f32[phys];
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
            atomicAdd(a.d_u_frob_sq, static_cast<float>(tu));
        }
        if (need_w && tw > 0.0) {
            atomicAdd(a.d_w_frob_sq, static_cast<float>(tw));
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_step_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq) || !(*a.d_grad_sq > 0.0F)) {
        return;
    }
    const float u_frob = sqrtf(fmaxf(*a.d_u_frob_sq, 0.0F));
    const float rad =
        (a.d_radius_opt != nullptr) ? (*a.d_radius_opt) : sqrtf(fmaxf(*a.d_w_frob_sq, 0.0F));
    if (u_frob <= 1.0e-12F || rad <= 1.0e-12F) {
        return;
    }
    __shared__ double s_wtsq[kWarps];
    const float step_scale = a.lr * rad / (u_frob + 1.0e-12F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double loc_wt = 0.0;
    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys =
            muon_phys_idx(i, a.slice_cols, a.full_cols, a.slice_col_offset, a.col_slices);
        const float u = (a.orth_bf16 != nullptr) ? __bfloat162float(a.orth_bf16[i]) : a.orth_f32[i];
        const float wt = a.weight_f32[phys] - step_scale * u;
        a.weight_f32[phys] = wt;
        loc_wt += static_cast<double>(wt) * static_cast<double>(wt);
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
            atomicAdd(a.d_wt_frob_sq, static_cast<float>(tw));
        }
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_muon_hb_proj_kernel(MuonHyperballArgs a) {
    if (should_skip(a.nonfinite_flag, a.grad_norm_sq) || !(*a.d_grad_sq > 0.0F)) {
        return;
    }
    const float wt_frob = sqrtf(fmaxf(*a.d_wt_frob_sq, 0.0F));
    const float rad =
        (a.d_radius_opt != nullptr) ? (*a.d_radius_opt) : sqrtf(fmaxf(*a.d_w_frob_sq, 0.0F));
    if (wt_frob <= 1.0e-12F || rad <= 1.0e-12F) {
        return;
    }
    const float proj_scale = rad / (wt_frob + 1.0e-12F);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::uint32_t eff_step = (a.step > 0U) ? a.step : 1U;

    for (std::size_t i = tid; i < a.numel; i += stride) {
        const std::size_t phys =
            muon_phys_idx(i, a.slice_cols, a.full_cols, a.slice_col_offset, a.col_slices);
        const float w_new = a.weight_f32[phys] * proj_scale;
        a.weight_f32[phys] = w_new;
        if (a.weight_bf16 != nullptr) {
            if (a.fair_cast_sr) {
                a.weight_bf16[phys] = sr_cast_f32_to_bf16(
                    w_new,
                    splitmix64_rand16(a.sr_seed, eff_step, a.elem_offset + phys)
                );
            } else {
                a.weight_bf16[phys] = __float2bfloat16(w_new);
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

}  // namespace

void launch_v72_muon_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0 || cfg.num_slices <= 0 || cfg.lr <= 0.0F ||
        v.weight_f32 == nullptr || v.grad_f32 == nullptr || v.mom_f32 == nullptr ||
        v.scratch_f32 == nullptr) {
        return;
    }
    check_cublas(cublasSetStream(cublas, stream), "v72_muon_stream");

    const int m = cfg.rows;
    const int n = cfg.cols;
    const int sl_n = cfg.num_slices;
    const std::size_t mn = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const bool wide = (m <= n);
    const int s_dim = wide ? m : n;
    const int max_dim = wide ? n : m;
    const std::size_t ss = static_cast<std::size_t>(s_dim) * static_cast<std::size_t>(s_dim);
    const bool is_pion = (cfg.ns_mode != V72NsMode::PolarExpress5);
    const bool use_pe = (!is_pion && cfg.ns_iters >= 5);
    const int pion_kp = (cfg.ns_mode == V72NsMode::Pion23) ? 2 : 3;
    const bool use_bf16 = cfg.bf16_ns;
    const int full_cols = cfg.col_slices ? (sl_n * n) : n;
    const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const std::size_t elem_bytes = use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const cublasComputeType_t ct =
        (!use_bf16 && cfg.allow_tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    float* x_f32_all = v.scratch_f32;
    float* second_all = x_f32_all + static_cast<std::size_t>(sl_n) * mn;
    float* gram_a_all = second_all + static_cast<std::size_t>(sl_n) * mn;
    float* gram_b_all = gram_a_all + static_cast<std::size_t>(sl_n) * ss;
    float* scalars_all = gram_b_all + static_cast<std::size_t>(sl_n) * ss;

    void* x_cur = use_bf16 ? static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(second_all))
                           : static_cast<void*>(x_f32_all);
    void* x_nxt = use_bf16
        ? static_cast<void*>(
              reinterpret_cast<__nv_bfloat16*>(second_all) + static_cast<std::size_t>(sl_n) * mn
          )
        : static_cast<void*>(second_all);
    void* gram_a = static_cast<void*>(gram_a_all);
    void* gram_b = static_cast<void*>(gram_b_all);

    const std::size_t need = (mn + kThreads - 1U) / kThreads;
    const unsigned int grid_1d = static_cast<unsigned int>(need < kMaxBlocks ? need : kMaxBlocks);
    const float eff_rms_scale = cfg.rms_scale * std::sqrt(static_cast<float>(max_dim));

    check_cuda(
        cudaMemsetAsync(
            scalars_all,
            0,
            static_cast<std::size_t>(sl_n) * 4U * sizeof(float),
            stream
        ),
        "v72_muon_zero_sc"
    );
    for (int sl = 0; sl < sl_n; ++sl) {
        const std::size_t off = static_cast<std::size_t>(sl) * mn;
        float* sc = scalars_all + static_cast<std::size_t>(sl) * 4U;
        const MuonPrepArgs prep{
            cfg.col_slices ? v.grad_f32 : (v.grad_f32 + off),
            cfg.col_slices ? v.mom_f32 : (v.mom_f32 + off),
            x_f32_all + off,
            use_bf16 ? (reinterpret_cast<__nv_bfloat16*>(x_cur) + off) : nullptr,
            sc,
            sc + 1,
            v.grad_norm_sq,
            v.nonfinite_flag,
            mn,
            n,
            full_cols,
            cfg.col_slices ? (sl * n) : 0,
            cfg.col_slices,
            cfg.beta1,
            cfg.max_grad_norm,
            (use_pe || is_pion) ? 1.01F : 1.0F,
            cfg.grad_scale
        };
        v72_muon_prep_kernel<<<grid_1d, kThreads, 0U, stream>>>(prep);
        v72_muon_frob_norm_kernel<<<grid_1d, kThreads, 0U, stream>>>(prep);
    }
    check_cuda(cudaGetLastError(), "v72_muon_prep");

    const float one = 1.0F;
    const float zero = 0.0F;
    const long long stride_mn = static_cast<long long>(mn);
    const long long stride_ss = static_cast<long long>(ss);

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
            check_cublas(
                cublasGemmStridedBatchedEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m,
                    m,
                    n,
                    &one,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    &zero,
                    gram_a,
                    dtype,
                    m,
                    stride_ss,
                    sl_n,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_muon_gram_wide"
            );
        } else {
            check_cublas(
                cublasGemmStridedBatchedEx(
                    cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_T,
                    n,
                    n,
                    m,
                    &one,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    &zero,
                    gram_a,
                    dtype,
                    n,
                    stride_ss,
                    sl_n,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_muon_gram_tall"
            );
        }

        check_cuda(
            cudaMemcpyAsync(
                gram_b,
                gram_a,
                static_cast<std::size_t>(sl_n) * ss * elem_bytes,
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "v72_muon_copy_gram"
        );
        check_cublas(
            cublasGemmStridedBatchedEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                s_dim,
                s_dim,
                s_dim,
                &cc,
                gram_a,
                dtype,
                s_dim,
                stride_ss,
                gram_a,
                dtype,
                s_dim,
                stride_ss,
                &cb,
                gram_b,
                dtype,
                s_dim,
                stride_ss,
                sl_n,
                ct,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_muon_b_poly"
        );

        if (ca != 0.0F) {
            check_cuda(
                cudaMemcpyAsync(
                    x_nxt,
                    x_cur,
                    static_cast<std::size_t>(sl_n) * mn * elem_bytes,
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "v72_muon_copy_x"
            );
        }
        if (wide) {
            check_cublas(
                cublasGemmStridedBatchedEx(
                    cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n,
                    m,
                    m,
                    &one,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    gram_b,
                    dtype,
                    m,
                    stride_ss,
                    &ca,
                    x_nxt,
                    dtype,
                    n,
                    stride_mn,
                    sl_n,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_muon_apply_wide"
            );
        } else {
            check_cublas(
                cublasGemmStridedBatchedEx(
                    cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n,
                    m,
                    n,
                    &one,
                    gram_b,
                    dtype,
                    n,
                    stride_ss,
                    x_cur,
                    dtype,
                    n,
                    stride_mn,
                    &ca,
                    x_nxt,
                    dtype,
                    n,
                    stride_mn,
                    sl_n,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_muon_apply_tall"
            );
        }
        void* tmp = x_cur;
        x_cur = x_nxt;
        x_nxt = tmp;
    }

    for (int sl = 0; sl < sl_n; ++sl) {
        const std::size_t off = static_cast<std::size_t>(sl) * mn;
        float* sc = scalars_all + static_cast<std::size_t>(sl) * 4U;
        if (cfg.row_tangent_proj) {
            const MuonRowTangentArgs rta{
                cfg.col_slices ? v.weight_f32 : (v.weight_f32 + off),
                use_bf16 ? nullptr : (static_cast<float*>(x_cur) + off),
                use_bf16 ? (static_cast<__nv_bfloat16*>(x_cur) + off) : nullptr,
                sc + 1,
                v.grad_norm_sq,
                v.nonfinite_flag,
                m,
                n,
                full_cols,
                cfg.col_slices ? (sl * n) : 0,
                cfg.col_slices
            };
            v72_muon_row_tangent_proj_kernel<<<
                static_cast<unsigned int>(m),
                kThreads,
                0U,
                stream>>>(rta);
        }
        if (cfg.enable_hyperball && !cfg.row_tangent_proj) {
            // Reuse sc[0] as optional fallback ||W||_F^2 (sc[2]=||u||_F^2, sc[3]=||W_tilde||_F^2).
            if (v.hyperball_radii_f32 == nullptr) {
                check_cuda(cudaMemsetAsync(sc, 0, sizeof(float), stream), "v72_muon_zero_wsq");
            }
            const MuonHyperballArgs hb{
                cfg.col_slices ? v.weight_f32 : (v.weight_f32 + off),
                (v.weight_bf16 != nullptr)
                    ? (cfg.col_slices ? v.weight_bf16 : (v.weight_bf16 + off))
                    : nullptr,
                use_bf16 ? nullptr : (static_cast<const float*>(x_cur) + off),
                use_bf16 ? (static_cast<const __nv_bfloat16*>(x_cur) + off) : nullptr,
                (v.hyperball_radii_f32 != nullptr) ? (v.hyperball_radii_f32 + sl) : nullptr,
                sc,
                sc + 1,
                sc + 2,
                sc + 3,
                v.grad_norm_sq,
                v.nonfinite_flag,
                mn,
                cfg.col_slices ? 0U : off,
                n,
                full_cols,
                cfg.col_slices ? (sl * n) : 0,
                cfg.col_slices,
                cfg.lr,
                cfg.fair_cast_sr,
                cfg.step,
                cfg.sr_seed
            };
            v72_muon_hb_stats_kernel<<<grid_1d, kThreads, 0U, stream>>>(hb);
            v72_muon_hb_step_kernel<<<grid_1d, kThreads, 0U, stream>>>(hb);
            v72_muon_hb_proj_kernel<<<grid_1d, kThreads, 0U, stream>>>(hb);
        } else {
            const MuonApplyArgs apply{
                cfg.col_slices ? v.weight_f32 : (v.weight_f32 + off),
                (v.weight_bf16 != nullptr)
                    ? (cfg.col_slices ? v.weight_bf16 : (v.weight_bf16 + off))
                    : nullptr,
                use_bf16 ? nullptr : (static_cast<const float*>(x_cur) + off),
                use_bf16 ? (static_cast<const __nv_bfloat16*>(x_cur) + off) : nullptr,
                sc + 1,
                v.grad_norm_sq,
                v.nonfinite_flag,
                mn,
                cfg.col_slices ? 0U : off,
                n,
                full_cols,
                cfg.col_slices ? (sl * n) : 0,
                cfg.col_slices,
                cfg.lr,
                eff_rms_scale,
                cfg.row_tangent_proj ? 0.0F : cfg.weight_decay,
                cfg.cautious_wd,
                cfg.fair_cast_sr,
                cfg.step,
                cfg.sr_seed
            };
            v72_muon_apply_kernel<<<grid_1d, kThreads, 0U, stream>>>(apply);
        }
    }
    check_cuda(cudaGetLastError(), "v72_muon_step");
}

}  // namespace hydra3::v72
