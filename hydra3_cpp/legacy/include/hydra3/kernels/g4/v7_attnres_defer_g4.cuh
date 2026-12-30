#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

struct AttnResBwdDeferG4Params {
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
    __nv_bfloat16* d_h_out;
    float* d_dr_out;
    float* d_c_out;
    __nv_bfloat16* d_top_out;
    bool overwrite_top;
    int ext_top_cnt;
    const __nv_bfloat16* ext_dh[2];
    const __nv_bfloat16* ext_query[2];
    const float* ext_alpha[2];
    const float* ext_dr[2];
    const float* ext_c[2];
    float* d_query_f32;
    std::uint8_t* next_fp8_e5m2;
    float* next_bgrad_f32;
    const float* next_d_inv_scale;
    std::uint32_t* next_d_amax_cur;
    int rows;
};

struct AttnResBwdFlushG4Params {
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
    AttnResGradBf16Ptrs d_sources_bf16;
    int num_sources;
    const __nv_bfloat16* query;
    const float* alpha;
    const float* rms_inv;
    int def_cnt;
    const __nv_bfloat16* def_dh[4];
    const __nv_bfloat16* def_query[4];
    const float* def_alpha[4];
    const float* def_dr[4];
    const float* def_c[4];
    float* d_query_f32;
    bool overwrite;
    std::uint8_t* next_fp8_e5m2;
    float* next_bgrad_f32;
    const float* next_d_inv_scale;
    std::uint32_t* next_d_amax_cur;
    int rows;
};

bool launch_ln_bwd_attnres_bwd_defer_w512_g4(const AttnResBwdDeferG4Params& p, cudaStream_t stream);

bool launch_ln_bwd_attnres_bwd_flush_w512_g4(const AttnResBwdFlushG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
