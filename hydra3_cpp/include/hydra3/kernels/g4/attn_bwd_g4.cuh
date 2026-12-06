#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels {

struct AttnBwdFp8G4Params {
    const std::uint8_t* qkv_fp8 = nullptr;
    const float* d_qkv_scale = nullptr;
    const __nv_bfloat16* dout = nullptr;
    const float* gate_probs = nullptr;
    const float* lse = nullptr;
    std::uint8_t* dqkv_fp8 = nullptr;
    float* dqkv_bias_grad_f32 = nullptr;
    const float* d_inv_dqkv_scale = nullptr;
    std::uint32_t* d_amax_cur = nullptr;
    float* dz_out = nullptr;
    float* d_b_gate_f32 = nullptr;
    int batch = 0;
    float scale = 0.125f;
};

bool launch_attn_bwd_qkv_fp8_g1_g4(const AttnBwdFp8G4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
