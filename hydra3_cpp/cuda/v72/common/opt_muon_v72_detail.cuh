#pragma once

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

namespace hydra3::v72::opt_muon_detail {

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

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

inline void check_cublas(cublasStatus_t st, const char* tag) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(tag) + ": cublas error " + std::to_string(st));
    }
}

}  // namespace hydra3::v72::opt_muon_detail
