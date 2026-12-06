#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "hydra3/cublas_ctx.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/trainer_bwd_g4.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3::detail {

inline int encoder_chunk_count(
    const ModelConfig& cfg,
    int batch,
    bool run_fp8,
    bool is_train
) noexcept {
    if (cfg.width <= 256) {
        return is_train ? ((batch >= 768 && (batch % 32) == 0) ? 2 : 1)
                        : ((!run_fp8 && batch >= 768 && (batch % 32) == 0) ? 2 : 1);
    }
    const auto& prof = query_device_profile();
    const int target = is_train ? prof.enc_train_chunk_w512 : prof.enc_rollout_chunk_w512;
    if (batch > target && (batch % target) == 0) {
        return batch / target;
    }
    return 1;
}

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
    cudaEvent_t ev_join,
    CublasLtContext* cublas_aux = nullptr,
    const G4EncBwdEvents* g4_ev = nullptr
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

[[nodiscard]] bool should_use_qkv_fp8(const ModelConfig& cfg, bool run_fp8) noexcept;

}  // namespace hydra3::detail
