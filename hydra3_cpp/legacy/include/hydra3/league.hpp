#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/model.hpp"
#include "mahcu/cuda_batch.hpp"

namespace hydra3 {

struct LeagueRolloutStats {
    double elapsed_ms = 0.0;
    double candidate_mean_rank = 0.0;
    double d_star_phoenix = 0.0;
    double delta_pt_10d = 0.0;
    std::array<int, 4> placements_first_to_fourth{0, 0, 0, 0};
    int turns_executed = 0;
    std::uint32_t candidate_decisions = 0U;
    std::uint32_t candidate_candidates = 0U;
    bool has_d_star = false;
};

// Executes 1-focal-vs-3-opponent duplicate-wall rollouts over a `mahcu::CudaBatch`,
// stochastically sampling focal decisions and archiving ONLY focal-seat
// trajectories into a shared `EpisodeAppendViews` (using `slot_offset`).
class LeagueRolloutCollector {
public:
    explicit LeagueRolloutCollector(
        const ModelConfig& cfg,
        int max_games,
        int max_turn_acts_per_game = 16
    );
    ~LeagueRolloutCollector();

    LeagueRolloutCollector(const LeagueRolloutCollector&) = delete;
    LeagueRolloutCollector& operator=(const LeagueRolloutCollector&) = delete;
    LeagueRolloutCollector(LeagueRolloutCollector&&) = delete;
    LeagueRolloutCollector& operator=(LeagueRolloutCollector&&) = delete;

    LeagueRolloutStats collect_cohort(
        mahcu::CudaBatch& batch,
        const PolicyParams& candidate,
        const PolicyParams& opponent,
        PolicyRunner& runner,
        std::uint64_t rng_seed,
        const kernels::EpisodeAppendViews* archive,
        std::int32_t* d_scores4_dst,
        std::uint8_t* d_ranks4_dst,
        float ppo_lambda,
        bool opp_greedy = false,
        bool opp_use_fp8 = false
    );

    [[nodiscard]] const kernels::Fp8DelayedScaleState& cand_fp8_scales() const noexcept {
        return ws_cand_.fp8_scales;
    }

private:
    struct FwdGraphEntry {
        std::uint64_t key = 0ULL;
        cudaGraphExec_t exec = nullptr;
    };

    void destroy_fwd_graphs() noexcept;
    void run_fwd_graphed(
        const PolicyParams& params,
        PolicyForwardWorkspace& ws,
        PolicyRunner& runner,
        const std::uint32_t* off,
        const std::uint8_t* lc,
        int b_buck,
        int a_buck,
        float* val_out,
        bool is_ref,
        cudaStream_t stream
    );

    ModelConfig cfg_;
    int max_games_ = 0;
    int ws_games_ = 0;
    int ws_acts_ = 0;

    GpuArena arena_;
    mahcu::CompactArchiveViews turn_arch_{};
    std::uint32_t* d_cand_counts_ = nullptr;
    std::uint32_t* d_ref_counts_ = nullptr;
    std::int32_t* cand_ids_ = nullptr;
    std::uint32_t* cand_off_ = nullptr;
    std::uint8_t* cand_lc_ = nullptr;
    std::int32_t* ref_ids_ = nullptr;
    std::uint32_t* ref_off_ = nullptr;
    std::uint8_t* ref_lc_ = nullptr;
    std::uint16_t* sub_tok_ = nullptr;
    std::int8_t* sub_desc_ = nullptr;
    float* sub_log_ = nullptr;
    float* sub_val_ = nullptr;
    std::uint8_t* cand_chosen_ = nullptr;
    float* cand_old_logp_ = nullptr;
    float* cand_old_value_ = nullptr;
    std::uint32_t* d_span_bases_ = nullptr;
    std::uint32_t* h_counts_ = nullptr;

    PolicyForwardWorkspace ws_cand_;
    std::unique_ptr<PolicyForwardWorkspace> ws_ref_;
    std::vector<FwdGraphEntry> fwd_graphs_;
    const void* cap_cand_ = nullptr;
    const void* cap_opp_ = nullptr;
    const void* cap_ws_ref_ = nullptr;
    ModelConfig ws_ref_cfg_{};
    bool has_ws_ref_ = false;
    bool cap_has_arch_ = false;
    bool cap_fp8_ = false;
};

}  // namespace hydra3
