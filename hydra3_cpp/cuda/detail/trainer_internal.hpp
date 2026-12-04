#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "hydra3/cublas_ctx.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3::detail {

void forward_bf16_model_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    ForwardDebugCapture* debug
);

void forward_bf16_critic(
    CublasLtContext& cublas,
    const PolicyParams& params,
    const __nv_bfloat16* encoded,
    __nv_bfloat16* critic_ln,
    float* critic_mean,
    float* critic_rstd,
    __nv_bfloat16* critic_h1_pre,
    __nv_bfloat16* critic_h1,
    float* values_f32,
    int batch,
    bool save_train,
    cudaStream_t stream
);

void forward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    cudaStream_t stream
);

void backward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
);

bool backward_bf16_encoder_fp8_layer(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int l,
    int c,
    int b_ch,
    int bs_ch,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    bool use_ff0_pre_i8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
);

}  // namespace hydra3::detail
