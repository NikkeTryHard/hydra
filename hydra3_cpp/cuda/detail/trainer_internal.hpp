#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include "hydra3/cublas_ctx.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3::detail {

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

}  // namespace hydra3::detail
