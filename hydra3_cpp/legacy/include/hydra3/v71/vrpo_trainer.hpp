#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "hydra3/arena.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"

namespace hydra3::v71 {

struct V71VrpoGenDiag {
    double q_loss = 0.0;
    double q_grad_norm = 0.0;
    double adv_std = 0.0;
    double q_adv_mean = 0.0;
    double blend_weight = 0.0;
    std::uint64_t q_steps = 0U;
};

struct V71VrpoDdpHook {
    void* ctx = nullptr;
    void (*allreduce_sum_f32)(void* ctx, float* grad_base, std::size_t numel, cudaStream_t s) =
        nullptr;
    bool (*any_nonfinite)(void* ctx, bool local_nf) = nullptr;
    int world_size = 1;
};

// Reusable Phase-5A VRPO / Q-Boosting bilinear 4-rank privileged action-value head trainer.
// Holds a single 256B-aligned contiguous FP32 parameter buffer (92.9 KiB at canonical R=32)
// so every sub-tensor is 16B-aligned for Hopper SMEM kernels and DDP needs only 1 AllReduce.
class V71VrpoQHeadTrainer {
public:
    V71VrpoQHeadTrainer(
        int rank,
        std::uint32_t cap_dec,
        std::uint32_t cap_act,
        std::uint64_t init_seed,
        cudaStream_t stream = nullptr
    );
    ~V71VrpoQHeadTrainer() noexcept = default;
    V71VrpoQHeadTrainer(const V71VrpoQHeadTrainer&) = delete;
    V71VrpoQHeadTrainer& operator=(const V71VrpoQHeadTrainer&) = delete;
    V71VrpoQHeadTrainer(V71VrpoQHeadTrainer&&) = delete;
    V71VrpoQHeadTrainer& operator=(V71VrpoQHeadTrainer&&) = delete;

    [[nodiscard]] std::size_t total_numel() const noexcept {
        return total_numel_;
    }

    [[nodiscard]] int rank() const noexcept {
        return rank_;
    }

    [[nodiscard]] std::uint32_t opt_step() const noexcept {
        return opt_step_;
    }

    void set_opt_step(std::uint32_t step) noexcept {
        opt_step_ = step;
    }

    [[nodiscard]] float* param_base() noexcept {
        return d_param_;
    }

    [[nodiscard]] float* ema_base() noexcept {
        return d_ema_;
    }

    [[nodiscard]] float* grad_base() noexcept {
        return d_grad_;
    }

    [[nodiscard]] float* opt_m_base() noexcept {
        return d_m_;
    }

    [[nodiscard]] float* opt_v_base() noexcept {
        return d_v_;
    }

    // Evaluates frozen EMA Q_priv(s, a) with base_logits_v4 = V_priv_ema(s), computes Expected
    // SARSA(lambda) VRPO advantages, and optionally blends into `arch.adv` when blend_w > 0.
    void compute_adv_and_blend(
        V71SemiMdpArchive& arch,
        std::uint32_t num_decs,
        int num_games,
        const V71PpoOptions& opt,
        const V71RlPhaseValues& ph,
        float blend_w,
        V71VrpoGenDiag& diag_out,
        cudaStream_t stream = nullptr
    );

    // Trains the bilinear Q-head on the current generation archive (soft-4-class CE on ret_v4 or
    // Huber on Expected SARSA q_target) with optional multi-GPU DDP AllReduce & EMA update.
    void train_gen(
        const V71SemiMdpArchive& arch,
        std::uint32_t num_decs,
        const V71PpoOptions& opt,
        const V71RlPhaseValues& ph,
        std::uint64_t gen_seed,
        const V71VrpoDdpHook* ddp,
        V71VrpoGenDiag& diag_out,
        cudaStream_t stream = nullptr
    );

    // Crash-safe companion persistence (`<stem>.vrpo_q.safetensors`).
    void save_safetensors(
        const std::filesystem::path& path,
        std::uint64_t updates,
        cudaStream_t stream = nullptr
    ) const;
    bool load_safetensors(
        const std::filesystem::path& path,
        bool reset_opt,
        cudaStream_t stream = nullptr
    );

private:
    int rank_ = 32;
    std::uint32_t cap_dec_ = 0U;
    std::uint32_t cap_act_ = 0U;
    std::uint32_t opt_step_ = 0U;
    std::size_t off_w_priv_ = 0U;
    std::size_t off_w_act_ = 0U;
    std::size_t off_u_priv_ = 0U;
    std::size_t off_u_act_ = 0U;
    std::size_t off_bias_ = 0U;
    std::size_t total_numel_ = 0U;

    GpuArena arena_;
    float* d_param_ = nullptr;
    float* d_ema_ = nullptr;
    float* d_grad_ = nullptr;
    float* d_m_ = nullptr;
    float* d_v_ = nullptr;
    std::uint8_t* d_wd_mask_ = nullptr;
    std::uint8_t* d_lr_grp_ = nullptr;
    float* d_base_logits_ = nullptr;  // [cap_dec, 4]
    float* d_q_pred_ = nullptr;  // [cap_act]
    float* d_v_exp_ = nullptr;  // [cap_dec]
    float* d_adv_vrpo_ = nullptr;  // [cap_dec]
    float* d_q_target_ = nullptr;  // [cap_dec]
    float* d_vrpo_aw_ = nullptr;  // [cap_dec]
    static constexpr std::size_t kHistChunk = 64U;

    struct PinnedHostDeleter {
        void operator()(void* ptr) const noexcept {
            if (ptr != nullptr) {
                (void)cudaFreeHost(ptr);
            }
        }
    };

    float* d_diag_ = nullptr;  // [4]
    float* d_loss_ = nullptr;  // [kHistChunk]
    float* d_gn_sq_ = nullptr;  // [kHistChunk]
    std::uint32_t* d_nf_ = nullptr;  // [kHistChunk]
    std::unique_ptr<float, PinnedHostDeleter> h_diag_pin_;  // pinned [4 + 2 * kHistChunk]
    std::unique_ptr<std::uint32_t, PinnedHostDeleter> h_nf_pin_;  // pinned [kHistChunk]

    [[nodiscard]] kernels::V71VrpoQHeadViews make_views(
        const float* base_p,
        float* grad_p
    ) const noexcept;
};

}  // namespace hydra3::v71
