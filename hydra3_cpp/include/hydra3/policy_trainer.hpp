#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/config.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/model.hpp"
#include "hydra3/trainer_config.hpp"
#include "hydra3/trainer_workspace.hpp"

namespace hydra3 {

// Runs the forward pass, the PPO or behaviour-cloning loss, the recompute
// backward pass, and the two-kernel gradient norm and AdamW step.
class PolicyTrainer {
public:
    explicit PolicyTrainer(std::size_t cublas_ws_bytes = 32U * 1024U * 1024U, bool use_fp8 = false);
    ~PolicyTrainer();

    PolicyTrainer(const PolicyTrainer&) = delete;
    PolicyTrainer& operator=(const PolicyTrainer&) = delete;
    PolicyTrainer(PolicyTrainer&&) = delete;
    PolicyTrainer& operator=(PolicyTrainer&&) = delete;

    [[nodiscard]] bool use_fp8() const noexcept {
        return use_fp8_;
    }

    void set_use_fp8(bool enabled) noexcept {
        use_fp8_ = enabled;
    }

    // Probe every forward and backward cuBLASLt plan for the fixed (batch, cand_rows)
    // shape before graph capture. When `bc_mode` is true, critic-only plans are skipped.
    void prepare_bf16(
        const ModelConfig& cfg,
        int batch,
        int cand_rows,
        cudaStream_t stream = nullptr,
        bool bc_mode = false
    );

    // Run the BF16 forward pass, the PPO or behaviour-cloning loss, and the full
    // backward pass into optim.grad_base().
    void forward_backward_bf16(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        bool zero_grads = true,
        const __half* anchor_cand_logp = nullptr
    );

    // Run the exact FP32 forward pass, the PPO or behaviour-cloning loss, and the
    // full backward pass into optim.grad_base().
    void forward_backward_fp32(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    // Two-kernel zero-sync gradient norm and vectorized AdamW, followed by the BF16
    // and derived weight refresh.
    void step_optimizer_bf16(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        bool critic_only = false,
        float grad_scale_override = 0.0f,
        const float* d_opt_dyn = nullptr,
        float* d_epoch_grad_stats = nullptr
    );

    void step_optimizer_fp32(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        bool critic_only = false,
        float grad_scale_override = 0.0f
    );

    [[nodiscard]] static TrainStepMetrics download_metrics(
        const PolicyTrainWorkspace& ws,
        cudaStream_t stream = nullptr
    );

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

    [[nodiscard]] CublasLtContext& cublas_aux() noexcept {
        return cublas_aux_;
    }

private:
    void forward_bf16_impl(
        const PolicyParams& params,
        PolicyTrainWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    void backward_bf16_impl(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        bool zero_grads = true
    );

    void forward_fp32_impl(
        const PolicyParams& params,
        PolicyTrainWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    void backward_fp32_impl(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream
    );

    CublasLtContext cublas_;
    CublasLtContext cublas_aux_;
    bool use_fp8_ = false;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    cudaEvent_t ev_res_done_g4_[2]{nullptr, nullptr};
    cudaEvent_t ev_a_done_g4_[2]{nullptr, nullptr};
    cudaEvent_t ev_dz_done_g4_ = nullptr;
};

}  // namespace hydra3
