#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

struct LnBwdAttnResBwdG4Params {
    const __nv_bfloat16* dy_ln;
    const __nv_bfloat16* d_res_in;
    const __nv_bfloat16* ln_gamma;
    const float* ln_mean;
    const float* ln_rstd;
    float* d_ln_gamma_f32;
    float* d_ln_beta_f32;
    const float* gate_dz;
    const __nv_bfloat16* w_gate;
    int heads;
    AttnResPtrs<__nv_bfloat16> sources;
    int num_sources;
    const __nv_bfloat16* query;
    const float* alpha;
    const float* rms_inv;
    AttnResGradBf16Ptrs d_sources_bf16;
    float* d_query_f32;
    int rows;
    bool overwrite;
    std::uint8_t* next_fp8_e5m2;
    float* next_bgrad_f32;
    const float* next_d_inv_scale;
    std::uint32_t* next_d_amax_cur;
};

bool launch_ln_bwd_attnres_bwd_w512_g4(const LnBwdAttnResBwdG4Params& p, cudaStream_t stream);

struct AttnResDeltaFwdLnG4Params {
    AttnResPtrs<__nv_bfloat16> sources;
    int num_sources;
    const __nv_bfloat16* partial_in;
    const __nv_bfloat16* x_in;
    const __nv_bfloat16* x_mid;
    const __nv_bfloat16* ff2_out;
    const __nv_bfloat16* ff2_bias;
    __nv_bfloat16* delta_dst;
    const __nv_bfloat16* query;
    __nv_bfloat16* res_out;
    float* alpha_out;
    float* rms_inv_out;
    const __nv_bfloat16* ln_gamma;
    const __nv_bfloat16* ln_beta;
    __nv_bfloat16* ln_out;
    std::uint8_t* ln_fp8_out;
    float* ln_mean_out;
    float* ln_rstd_out;
    const float* d_inv_scale;
    std::uint32_t* d_amax_cur;
    const __nv_bfloat16* g1_w_gate;
    const __nv_bfloat16* g1_b_gate;
    float* g1_gate_probs_out;
    int g1_heads;
    int rows;
};

bool launch_block_attnres_delta_fwd_ln_w512_g4(
    const AttnResDeltaFwdLnG4Params& p,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
