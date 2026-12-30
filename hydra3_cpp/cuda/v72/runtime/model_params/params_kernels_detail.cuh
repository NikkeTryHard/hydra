#pragma once

#include "params_internal.hpp"

namespace hydra3::v72 {

struct SliceRadiusArgs {
    const float* weight_f32 = nullptr;
    float* radii_out = nullptr;
    int rows = 0;
    int slice_cols = 0;
    int full_cols = 0;
    int num_slices = 0;
    bool col_slices = false;
};

struct V72RegionBAdamWArgs {
    float* param_f32 = nullptr;
    Bf16* param_bf16_opt = nullptr;
    float* m_f32 = nullptr;
    float* v_f32 = nullptr;
    const float* grad_f32 = nullptr;
    const float* init_f32_opt = nullptr;
    const std::uint32_t* nonfinite_dev_opt = nullptr;
    const std::uint8_t* live_mask4_opt = nullptr;
    const std::uint8_t* wd_mask4_opt = nullptr;
    const std::uint8_t* v73_mask4_opt = nullptr;
    Sz n4 = 0U;
    Sz dw1_n4_beg = 0U;
    Sz dw1_n4_end = 0U;
    Sz dw2_n4_beg = 0U;
    Sz dw2_n4_end = 0U;
    float lr = 0.0F;
    float dw_lr_mult = 5.0F;
    float v73_lr_mult = 1.0F;
    float beta1 = 0.9F;
    float beta2 = 0.95F;
    float eps = 1.0e-8F;
    float weight_decay = 0.01F;
    float l2_init_wd = 0.0F;
    float bc1_inv = 1.0F;
    float bc2_inv = 1.0F;
    bool cautious_wd = false;
    bool cautious_mask = false;
};

void project_s3_equiv_ptrs(
    const V72ParamPtrs<float>& pf,
    const V72ParamPtrs<Bf16>* pb_opt,
    const V72ModelConfig& cfg,
    cudaStream_t stream
);

void launch_v72_compute_slice_frob_radii(const SliceRadiusArgs& a, cudaStream_t stream);
void launch_v72_ema_update(float* ema, const float* src, float beta, Sz numel, cudaStream_t stream);
void launch_v72_scale_grads(
    float* grads,
    const float* d_norm_sq,
    const std::uint32_t* d_nonfinite,
    float max_norm,
    Sz numel,
    unsigned int blocks,
    cudaStream_t stream
);
void launch_v72_region_b_adamw(
    const V72RegionBAdamWArgs& a,
    unsigned int grid,
    cudaStream_t stream
);

}  // namespace hydra3::v72
