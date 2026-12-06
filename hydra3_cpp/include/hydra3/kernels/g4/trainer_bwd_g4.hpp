#pragma once

#include <cuda_runtime_api.h>

namespace hydra3 {

class CublasLtContext;
class PolicyOptimState;
class PolicyParams;
class PolicyTrainWorkspace;

namespace detail {

struct G4EncBwdEvents {
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_res_done[2]{nullptr, nullptr};
    cudaEvent_t ev_a_done[2]{nullptr, nullptr};
    cudaEvent_t ev_dz_done = nullptr;
};

// G4 2-slot ping-pong concurrent FP8 encoder chunk backward.
// Returns true if executed, false if prerequisites are not met (caller falls back).
bool backward_bf16_encoder_fp8_chunk_g4(
    CublasLtContext& cublas,
    CublasLtContext& cublas_aux,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int chunk_idx,
    int b_ch,
    int bs_ch,
    bool run_qkv_fp8,
    bool use_ff0_pre_i8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    const G4EncBwdEvents& ev
);

}  // namespace detail

}  // namespace hydra3
