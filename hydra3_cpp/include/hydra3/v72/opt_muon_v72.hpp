#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v72 {

// Hydra3 v7.2 TensorCore Polar-Express Muon Optimizer (isolated from v7.1 opt_muon_pion.cu):
//   - Factorized quintic NS-5 / Polar Express:
//       A = X @ X^T (wide) or X^T @ X (tall)
//       B = b * A + c * (A @ A)          [cuBLAS TensorCore GEMM, 33-50% fewer FLOPs!]
//       X_next = a * X + B @ X           [cuBLAS TensorCore GEMM, beta = a, ZERO combine kernel!]
//   - Supports independent Q/K/V slice orthogonalization (`num_slices = 3` for fused QKV).
//   - Vectorized float4 apply + Cautious Weight Decay (u * w > 0) + optional Fair-Cast SR BF16.
//   - Strict nonfinite/overflow skip guard on both momentum and weight updates.

enum class V72NsMode : std::uint8_t {
    PolarExpress5 = 0,
    Pion32 = 1,  // 3 Promotion + 2 Suppression (whole-matrix FFN / scorer safe default)
    Pion23 = 2,  // 2 Promotion + 3 Suppression (per-head [64, 384] / [384, 64] attention)
};

struct MuonV72Config {
    int rows = 0;  // per-slice rows (e.g. 640 for Q, K, V each; 64 for per-head w_qgkv)
    int cols = 0;  // per-slice cols (e.g. 64 for col-sliced per-head w_o)
    int num_slices = 1;  // >1 for fused QKV [3*W, W] or per-head w_qgkv (4*H) / w_o (H)
    int ns_iters = 5;  // 5 = Remez Polar Express / Pion fixed 5-step schedule
    float lr = 1.0e-3F;
    float beta1 = 0.95F;
    float weight_decay = 0.01F;
    float l2_init_wd = 0.0F;  // >0 => L2-Init decay toward weight_init_f32 (arXiv:2308.11958)
    float rms_scale = 0.2F;  // Moonshot RMS match: 0.2 * sqrt(max(rows, cols))
    float grad_scale = 1.0F;
    float max_grad_norm = 1.0F;
    bool cautious_wd = true;
    bool fair_cast_sr = false;
    bool allow_tf32 = true;
    bool bf16_ns = false;  // FP32 NS default (0.0005% vs 9.5%-12.6% BF16 spiked-RL error)
    bool col_slices = false;  // true for column-sliced per-head w_o [W, H * d_head]
    V72NsMode ns_mode = V72NsMode::PolarExpress5;
    bool enable_hyperball = false;  // Frobenius-sphere Hyperball projection (wd=0)
    bool row_tangent_proj = false;  // Muown row-wise tangent proj for SimBaV2 unit-sphere w_sb1/2
    std::uint32_t step = 1U;
    std::uint64_t sr_seed = 0x517CC1B727220A95ULL;
};

struct MuonV72Views {
    float* weight_f32 = nullptr;  // [num_slices * rows * cols]
    __nv_bfloat16* weight_bf16 = nullptr;  // optional BF16 mirror
    const float* grad_f32 = nullptr;  // [num_slices * rows * cols]
    float* mom_f32 = nullptr;  // [num_slices * rows * cols]
    float* scratch_f32 = nullptr;  // >= v72_muon_scratch_floats(rows, cols, num_slices)
    const float* grad_norm_sq = nullptr;  // optional global squared grad norm on device
    const std::uint32_t* nonfinite_flag = nullptr;  // optional nonfinite flag on device
    const float* hyperball_radii_f32 = nullptr;  // optional [num_slices] initial Frobenius radii R
    const float* weight_init_f32 = nullptr;  // optional [num_slices * rows * cols] frozen W_0
};

inline constexpr int kV72MuonMaxGroupSpecs = 16;

struct MuonV72GroupItem {
    std::size_t param_offset =
        0U;  // element offset from weight_f32 / weight_bf16 / grad_f32 / mom_f32
    std::size_t radius_offset = 0U;  // element offset from hyperball_radii_f32
    std::uint64_t sr_seed = 0x517CC1B727220A95ULL;
};

struct MuonV72GroupViews {
    float* weight_f32 = nullptr;  // base pointer (each item adds item.param_offset)
    __nv_bfloat16* weight_bf16 = nullptr;  // optional BF16 mirror base pointer
    const float* grad_f32 = nullptr;  // base pointer
    float* mom_f32 = nullptr;  // base pointer
    float* scratch_f32 =
        nullptr;  // >= v72_muon_scratch_floats(rows, cols, num_items * slices_per_item)
    const float* grad_norm_sq = nullptr;  // optional global squared grad norm on device
    const std::uint32_t* nonfinite_flag = nullptr;  // optional nonfinite flag on device
    const float* hyperball_radii_f32 =
        nullptr;  // optional base pointer (each item adds item.radius_offset)
    const float* weight_init_f32 = nullptr;  // optional base pointer for frozen W_0 (L2-Init)
    const MuonV72GroupItem* items = nullptr;  // host array [num_items], 1..kV72MuonMaxGroupSpecs
    int num_items = 0;
};

inline std::size_t v72_muon_scratch_floats(int rows, int cols, int num_slices = 1) noexcept {
    const auto sl = static_cast<std::size_t>(num_slices > 0 ? num_slices : 1);
    const std::size_t mn = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const auto s = static_cast<std::size_t>(rows <= cols ? rows : cols);
    // Per-slice batched scratch: x_cur[mn] + x_next[mn] + gram_a[s*s] + gram_b[s*s] + scalars[4]
    return sl * (2U * mn + 2U * s * s + 4U);
}

void launch_v72_muon_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72Views& v,
    cudaStream_t stream
);

void launch_v72_muon_group_step(
    cublasHandle_t cublas,
    const MuonV72Config& cfg,
    const MuonV72GroupViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72
