#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "mahcu/cuda_batch.hpp"

namespace hydra3::ext {

enum class MortalPrecision : std::uint8_t {
    Fp32 = 0,  // pedantic FP32 cuBLAS (exact bit-parity reference vs PyTorch allow_tf32=False)
    Tf32 = 1,  // TF32 Tensor Cores on Ampere/Hopper/Blackwell
    Bf16 = 2,  // BF16 Tensor Core Conv1d/Linear with FP32 residual stream & FP32 CA/DQN
};

struct MortalV4Config {
    std::string weights_safetensors;  // exported by scripts/export_ext_weights.py
    MortalPrecision precision = MortalPrecision::Bf16;
    bool enable_agari_guard = true;  // official Mortal 0308 rule_based_agari_guard
    bool enable_quick_eval = true;  // bypass NN when only 1 legal discard (non-decision)
};

// 100% GPU CUDA/cuBLAS Mortal v4 (`0308`, b54c256, 1012-ch + GPU SPTable + BN/Mish/CA/DQN)
// operating directly on mahcu::CudaBatch with zero CPU inference and zero libriichi dependency.
class MortalV4GpuEngine {
public:
    MortalV4GpuEngine(const MortalV4Config& cfg, int max_batch);
    ~MortalV4GpuEngine();
    MortalV4GpuEngine(const MortalV4GpuEngine&) = delete;
    MortalV4GpuEngine& operator=(const MortalV4GpuEngine&) = delete;

    // Pure neural forward pass (for exact unit parity testing vs PyTorch Brain+DQN):
    //   d_obs_nchw: [batch, 1012, 34] FP32
    //   d_mask46:   [batch, 46] u8 (0/1 legal mask)
    //   d_q46_out:  [batch, 46] FP32 dueling Q-values (-1e30f on illegal actions)
    //   d_act_out:  optional [batch] i32 greedy argmax action in 0..45
    void forward_net_async(
        const float* d_obs_nchw,
        const std::uint8_t* d_mask46,
        int batch,
        float* d_q46_out,
        std::int32_t* d_act_out,
        void* cuda_stream = nullptr
    );

    // Encode 1,012x34 observation + 46-action legal mask directly from mahcu::CudaBatch on GPU
    // (for exact obs/mask parity testing vs libriichi PlayerState::encode_obs(4, at_kan_select)).
    void encode_obs_from_batch_async(
        const mahcu::CudaBatch& batch,
        float* d_obs_nchw,
        std::uint8_t* d_mask46,
        bool at_kan_select = false,
        void* cuda_stream = nullptr
    );

    // End-to-end 100% GPU decision step directly on mahcu::CudaBatch:
    //   - Runs only active lanes selected by optional d_lane_mask (null => all non-done lanes)
    //   - Handles quick-eval bypass, Pass-1 NN, agari_guard, Step-2 Riichi discard -> fused 87..124,
    //     and Pass-2 kan_select cleanly on GPU!
    //   - Writes legal mahcu actions into d_mahcu_actions_out[batch.games()].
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
