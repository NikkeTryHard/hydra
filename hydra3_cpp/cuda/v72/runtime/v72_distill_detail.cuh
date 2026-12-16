#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72::detail {

V72ModelConfig make_v72_distill_model_cfg(const V72DistillConfig& d);

void launch_v72_distill_bf16_u16_to_f32(
    const std::uint16_t* src_u16,
    float* dst_f32,
    std::size_t numel,
    cudaStream_t stream
);

void launch_v72_distill_teacher_v71_soft_rank4(
    const float* teacher_val4c,
    float* rank4_soft_out,
    int games,
    cudaStream_t stream
);

}  // namespace hydra3::v72::detail
