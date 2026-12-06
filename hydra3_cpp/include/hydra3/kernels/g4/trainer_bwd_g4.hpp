#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3 {

class CublasLtContext;
struct ModelConfig;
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

struct G4DeferredAttnResNext {
    std::uint8_t* next_fp8 = nullptr;
    float* prev_ff2_b = nullptr;
    const float* next_inv = nullptr;
    std::uint32_t* next_amax = nullptr;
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

bool g4_deferred_attnres_eligible(
    const ModelConfig& cfg,
    const PolicyTrainWorkspace& ws,
    int bs_ch,
    bool run_fp8,
    bool run_mxfp8_fused,
    bool can_fork,
    const G4EncBwdEvents* g4_ev
) noexcept;

bool launch_g4_deferred_attnres_final_bwd(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int chunk_idx,
    int bs_ch,
    bool top_fp8,
    cudaStream_t stream
);

bool launch_g4_deferred_attnres_layer_bwd(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    int layer,
    int chunk_idx,
    int bs_ch,
    const G4DeferredAttnResNext& next,
    cudaStream_t stream
);

}  // namespace detail

}  // namespace hydra3
