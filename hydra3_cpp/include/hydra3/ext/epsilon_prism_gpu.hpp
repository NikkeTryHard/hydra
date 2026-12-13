#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "mahcu/cuda_batch.hpp"

namespace hydra3::ext {

enum class EpsilonPrecision : std::uint8_t {
    Fp32 = 0,  // pure FP32 compute (matches CPU reference Epsilon-Prism v760)
    Bf16 = 1,  // mixed BF16 GEMM + FP32 norm/attn/value-head (matches GPU Context.java)
    Tf32 = 2,  // TF32 Tensor Core GEMM + FP32 norm/attn/value-head
};

struct EpsilonPrismConfig {
    std::string weights_bin;  // path to Epsilon-Prism v760 m0/weights.bin (DJL format)
    EpsilonPrecision precision = EpsilonPrecision::Bf16;
};

// Flat host/device test interface matching epsilonjax's tokenized row contract for exact
// bit-parity verification of the neural network forward pass independent of feature extraction.
struct EpsilonTokenizedRowView {
    const std::int32_t* round_cat;  // [21]
    const float* round_scalar;  // [1]
    const std::int32_t* seat_cat;  // [4, 21]
    const float* seat_scalar;  // [4, 2]
    const std::int32_t* tile_cat;  // [34, 18]
    const std::int32_t* event_cat;  // [n_events, 12]
    const float* event_scalar;  // [n_events, 1]
    const std::int16_t* rel_codes;  // [(39+n_events), (39+n_events), 2]
    const std::int32_t* trans_cat;  // [n_trans, 18]
    const float* trans_scalar;  // [n_trans, 6]
    const std::int32_t* trans_code;  // [n_trans, 39]
    const float* discard_exact;  // [n_trans, 8]
    const std::int32_t* action_col;  // [n_actions, 6]
    const float* action_exact;  // [n_actions, 10]
    const float* prior;  // [n_actions]
    int n_events;
    int n_trans;
    int n_actions;
};

// Clean-room 100% GPU CUDA/cuBLAS Epsilon-Prism v760 (`epsilon-prism-v2`, 1.77M infer params)
// operating directly on mahcu::CudaBatch with zero JVM, zero CPU inference, zero Python loop.
class EpsilonPrismGpuEngine {
public:
    EpsilonPrismGpuEngine(const EpsilonPrismConfig& cfg, int max_batch);
    ~EpsilonPrismGpuEngine();
    EpsilonPrismGpuEngine(const EpsilonPrismGpuEngine&) = delete;
    EpsilonPrismGpuEngine& operator=(const EpsilonPrismGpuEngine&) = delete;

    // Pure neural forward pass on a single host-provided tokenized row (exact unit parity test
    // vs reference Epsilon-Prism v760 / EpsilonJAX!). Writes FP32 scores[n_actions] and returns
    // Greedy.argmax index in [0, n_actions).
    int forward_tokenized_row_sync(
        const EpsilonTokenizedRowView& row,
        float* scores_out,
        void* cuda_stream = nullptr
    );

    // End-to-end 100% GPU decision step directly on mahcu::CudaBatch:
    //   - Runs only active lanes selected by optional d_lane_mask (null => all non-done lanes)
    //   - Handles suit canonicalization, EventTable + deferred kan-dora interleaving,
    //     ScoreLadder, WaitProjection, WinFacts, ShapeAnalysis, 7-nibble relations,
    //     post-call discard expansion, 2-layer Relational Transformer, Candidate Cross-Attention,
    //     B/Delta Value Graph Head, and Greedy+RulePrior selection 100% on GPU!
    //   - Emits legal mahcu actions (including fused Riichi 87..124) into d_mahcu_actions_out.
    void infer_batch_actions_async(
        const mahcu::CudaBatch& batch,
        const std::uint8_t* d_lane_mask,
        std::int32_t* d_mahcu_actions_out,
        void* cuda_stream = nullptr
    );

    // Zero-redundant-sync entry point when caller already compacted active lanes & count.
    void infer_active_lanes_async(
        const mahcu::CudaBatch& batch,
        const int* d_active_lanes,
        int active_count,
        std::int32_t* d_mahcu_actions_out,
        void* cuda_stream = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::ext
