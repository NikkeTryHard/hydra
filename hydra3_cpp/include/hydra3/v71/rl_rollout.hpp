#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hydra3/v71/model.hpp"
#include "hydra3/v71/rl_archive.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v71 {

// 4. Self-Play & M=4 PFSP Multi-Opponent Rollout Collectors
struct V71RolloutStats {
    std::uint32_t decisions = 0U;
    std::uint32_t candidates = 0U;
    std::uint32_t cand_overflows = 0U;
    int games_completed = 0;
    double elapsed_ms = 0.0;
};

class V71RolloutCollector {
public:
    V71RolloutCollector(
        V71ModelConfig actor_cfg,
        int max_games,
        PrecisionMode precision = PrecisionMode::Tf32,
        const V71ModelConfig* priv_critic_cfg = nullptr
    );
    ~V71RolloutCollector();
    V71RolloutCollector(const V71RolloutCollector&) = delete;
    V71RolloutCollector& operator=(const V71RolloutCollector&) = delete;
    V71RolloutCollector(V71RolloutCollector&&) = delete;
    V71RolloutCollector& operator=(V71RolloutCollector&&) = delete;

    V71RolloutStats collect_self_play(
        mahcu::CudaBatch& batch,
        const V71PolicyParams& actor,
        V71PolicyRunner& runner,
        V71SemiMdpArchive& archive,
        const std::uint64_t* h_lane_seeds,
        std::uint64_t sample_seed,
        float temperature,
        const V71PolicyParams* priv_critic = nullptr,
        cudaStream_t stream = nullptr
    );

    // Populates per-candidate log-probs for an anchor/EMA policy over archived decisions.
    // Optional `h_legal_count` (length >= num_decs) avoids per-chunk GPU->host candidate syncs.
    void compute_ref_cand_logp(
        const V71PolicyParams& ref_params,
        V71PolicyRunner& runner,
        const V71SemiMdpArchive& archive,
        std::uint32_t num_decs,
        float* d_out_cand_logp,
        cudaStream_t stream = nullptr,
        const std::uint8_t* h_legal_count = nullptr
    );

    // Dual-reference overload: unpacks each archive chunk once and evaluates both anchor and EMA
    // policies over the shared unpacked token/descriptor chunk (bit-exact with two single calls).
    void compute_ref_cand_logp_pair(
        const V71PolicyParams& ref0,
        float* d_out_cand_logp0,
        const V71PolicyParams& ref1,
        float* d_out_cand_logp1,
        V71PolicyRunner& runner,
        const V71SemiMdpArchive& archive,
        std::uint32_t num_decs,
        cudaStream_t stream = nullptr,
        const std::uint8_t* h_legal_count = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct V71LeagueSubCohort {
    const V71PolicyParams* opponent = nullptr;
    std::string opp_name;
    int games = 0;
    int focal_seat_offset = 0;
};

struct V71LeagueRolloutStats {
    std::uint32_t focal_decisions = 0U;
    std::uint32_t focal_candidates = 0U;
    std::uint32_t cand_overflows = 0U;
    int total_games = 0;
    std::array<double, kPfspMaxSubCohorts> sub_focal_mean_rank{};
    std::array<int, kPfspMaxSubCohorts> sub_games{};
    double elapsed_ms = 0.0;
};

class V71LeagueRolloutCollector {
public:
    V71LeagueRolloutCollector(
        V71ModelConfig actor_cfg,
        int max_games_per_cohort,
        PrecisionMode precision = PrecisionMode::Tf32,
        const V71ModelConfig* priv_critic_cfg = nullptr
    );
    ~V71LeagueRolloutCollector();
    V71LeagueRolloutCollector(const V71LeagueRolloutCollector&) = delete;
    V71LeagueRolloutCollector& operator=(const V71LeagueRolloutCollector&) = delete;
    V71LeagueRolloutCollector(V71LeagueRolloutCollector&&) = delete;
    V71LeagueRolloutCollector& operator=(V71LeagueRolloutCollector&&) = delete;

    void set_crn_group(int crn_group) noexcept;
    // -1: auto (enabled on Hopper H100), 0: force sequential, 1: force unified cohort.
    void set_unified_cohorts(int mode) noexcept;
    // 0: unlimited full hanchan (default); >0: bound turn loop for bounded smoke tests.
    void set_max_turns(int max_turns) noexcept;

    // Runs up to M=4 PFSP sub-cohorts with STRICT symmetric T_opp == T_cand, CRN shared wall
    // blocks, all-4-seat kyoku-start value logit capture, and focal-seat-only archiving.
    V71LeagueRolloutStats collect_pfsp_cohorts(
        const mahcu::Tables& tables,
        const V71PolicyParams& candidate,
        V71PolicyRunner& runner,
        V71SemiMdpArchive& archive,
        const std::vector<V71LeagueSubCohort>& cohorts,
        std::uint64_t sample_seed,
        float temperature,
        int game_slot_offset,
        const V71PolicyParams* priv_critic = nullptr,
        cudaStream_t stream = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::v71
