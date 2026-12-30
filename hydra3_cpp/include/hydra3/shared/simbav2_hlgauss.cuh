#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels::v8 {

struct SimBaV2Config {
    int batch = 0;
    int width = 768;
    float eps = 1.0e-6f;
    float lerp_alpha_init = 0.1f;
};

struct SimBaV2FwdViews {
    const __nv_bfloat16* x_in = nullptr;
    const __nv_bfloat16* residual_in = nullptr;
    const float* alpha_f32 = nullptr;
    __nv_bfloat16* out = nullptr;
    float* rstd_out = nullptr;
};

struct SimBaV2BwdViews {
    const __nv_bfloat16* d_out = nullptr;
    const __nv_bfloat16* x_in = nullptr;
    const __nv_bfloat16* residual_in = nullptr;
    const float* alpha_f32 = nullptr;
    const float* rstd = nullptr;
    __nv_bfloat16* d_x_out = nullptr;
    __nv_bfloat16* d_residual_out = nullptr;
    float* d_alpha_f32_out = nullptr;
};

// Supports runtime num_bins <= 32 (31-bin terminal margin & 21-bin B3 kyoku).
struct HlGaussConfig {
    int batch = 0;
    int num_bins = 31;
    float v_min = -30000.0f;
    float v_max = 60000.0f;
    float sigma = 2250.0f;
    float loss_weight = 1.0f;
};

void launch_v8_simbav2_block_fwd(
    const SimBaV2Config& cfg,
    const SimBaV2FwdViews& v,
    cudaStream_t s
);
void launch_v8_simbav2_block_bwd(
    const SimBaV2Config& cfg,
    const SimBaV2BwdViews& v,
    cudaStream_t s
);
void launch_v8_simbav2_weight_l2_proj(
    int rows,
    int cols,
    float* w_f32,
    __nv_bfloat16* w_bf16_opt,
    float eps,
    cudaStream_t stream,
    const std::uint32_t* nonfinite_dev_opt = nullptr
);
void launch_v8_hl_gauss_loss_bwd(
    const HlGaussConfig& cfg,
    const float* logits_f32,
    const float* targets_f32,
    const float* weights_opt,
    float* d_logits_f32,
    float* d_loss_sum,
    cudaStream_t stream
);

}  // namespace hydra3::kernels::v8
