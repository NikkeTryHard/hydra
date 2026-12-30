#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

namespace bc_test {

struct CeLossTestArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* forced = nullptr;
    const float* actor_weight = nullptr;
    float* d_logits_out = nullptr;
    float* stats_out7 = nullptr;
    int batch = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    float grad_scale = 1.0F;
};

struct MatchChosenTestArgs {
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    const std::uint8_t* term_ranks4_abs = nullptr;
    const std::uint8_t* actor_seat = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    std::uint8_t* chosen_idx_out = nullptr;
    std::uint8_t* rank4_rel_out = nullptr;
    float* hlgauss_mask_out = nullptr;
    std::uint32_t* mismatch_count = nullptr;
    int batch = 0;
};

struct ScatterQTestArgs {
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    const std::uint8_t* rank4_rel = nullptr;
    const float* kyoku_delta_pts = nullptr;
    float* q_rank4_soft_targets = nullptr;
    float* q_rank4_mask = nullptr;
    float* q_targets = nullptr;
    float* q_mask = nullptr;
    float* q_rank4_opp_soft_targets = nullptr;
    float* q_rank4_opp_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    V72PayoffVec payoff{};
    int batch = 0;
};

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream);
void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream);
void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream);
double last_ddp_max_abs_diff() noexcept;
bool last_ddp_ranks_bit_identical() noexcept;

}  // namespace bc_test

}  // namespace hydra3::v72
