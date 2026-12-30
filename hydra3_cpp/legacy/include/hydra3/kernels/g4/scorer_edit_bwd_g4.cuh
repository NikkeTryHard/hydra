#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "hydra3/kernels/scorer.cuh"

namespace hydra3::kernels {

struct ScorerEditBwdG4Params {
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const __nv_bfloat16* tokens_bf16 = nullptr;
    const __nv_bfloat16* tile_all = nullptr;
    const __nv_bfloat16* w_count = nullptr;
    const __nv_bfloat16* w_red = nullptr;
    const __nv_bfloat16* b_edit = nullptr;
    const __nv_bfloat16* desc_pre = nullptr;
    const __nv_bfloat16* d_desc_hidden = nullptr;
    const __nv_bfloat16* d_delta_hidden = nullptr;
    __nv_bfloat16* d_tile_all = nullptr;
    __nv_bfloat16* d_seat_proj = nullptr;
    __nv_bfloat16* d_global_term = nullptr;
    PackedScorerGradsF32 shared_grads{};
    const float* actor_weight = nullptr;
    std::uint8_t* fp8_d_tile_all = nullptr;
    const float* d_dtile_inv_scale = nullptr;
    std::uint32_t* d_dtile_amax_cur = nullptr;
    int batch = 0;
    bool is_edit = true;
    bool fp8_only_dtile = false;
};

bool launch_fused_desc_edit_bwd_bf16_w512_g4(const ScorerEditBwdG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
