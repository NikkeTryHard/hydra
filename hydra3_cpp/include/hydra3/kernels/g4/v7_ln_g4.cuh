#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hydra3::kernels {

struct LnBwdW512G4Params {
    const __nv_bfloat16* dy;
    const __nv_bfloat16* x;
    const __nv_bfloat16* gamma;
    const float* mean;
    const float* rstd;
    __nv_bfloat16* dx_or_dln;
    const __nv_bfloat16* dual_res_in;
    __nv_bfloat16* dual_res_out;
    float* dgamma_f32;
    float* dbeta_f32;
    float* dx_bias_grad_f32;
    std::uint8_t* dx_fp8;
    const float* d_inv_scale;
    std::uint32_t* d_amax_cur;
    const float* gate_dz;
    const __nv_bfloat16* w_gate;
    int rows;
    int heads;
    bool add_dx;
    bool dual_attnres;
};

bool launch_ln_bwd_bf16_w512_g4(const LnBwdW512G4Params& p, cudaStream_t stream);

struct AddLnFwdFp8W512G4Params {
    const __nv_bfloat16* res;
    const __nv_bfloat16* branch;
    const __nv_bfloat16* branch_bias;
    __nv_bfloat16* res_out;
    const __nv_bfloat16* gamma;
    const __nv_bfloat16* beta;
    std::uint8_t* ln_out_fp8;
    float* mean_out;
    float* rstd_out;
    const float* d_inv_scale;
    std::uint32_t* d_amax_cur;
    int rows;
};

bool launch_add_ln_fwd_bf16_to_fp8_w512_g4(const AddLnFwdFp8W512G4Params& p, cudaStream_t stream);

struct G1GateProjDwG4Params {
    const float* d_z;
    const __nv_bfloat16* x_in;
    float* d_w_gate_f32;
    int rows;
    int width;
    int heads;
};

bool launch_g1_gate_proj_dw_g4(const G1GateProjDwG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
