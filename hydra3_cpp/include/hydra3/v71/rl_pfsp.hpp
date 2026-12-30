#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/rl_rollout.hpp"

namespace hydra3::v71 {

// 5. 5-Tier PFSP League Pool & Two-Tier Fresh-Seed Evaluator
enum class PfspTier : std::uint8_t {
    Anchor = 0,
    Recent = 1,
    Milestone = 2,
    HardPfsp = 3,
    Exploiter = 4,
};

struct V71PfspEntry {
    std::string name;
    std::filesystem::path path;
    PfspTier tier = PfspTier::Recent;
    std::uint64_t gen_added = 0U;
    double games_played = 0.0;
    double sum_focal_rank = 0.0;  // lower is better for candidate -> higher is harder opp
    double ema_focal_rank = 2.5;  // EMA (beta = 0.25) persisted in league_stats.json
    std::unique_ptr<V71PolicyParams> cached;
};

class V71PfspPool {
public:
    explicit V71PfspPool(
        std::filesystem::path league_dir,
        PrecisionMode precision = PrecisionMode::Tf32,
        int max_recent = 12,
        int max_milestone = 16
    );

    void register_anchor(const std::filesystem::path& path, const V71PolicyParams* already_loaded);
    void register_snapshot(const std::filesystem::path& path, std::uint64_t gen, bool is_milestone);
    void register_exploiter(const std::filesystem::path& path, std::uint64_t gen);
    void scan_directory();
    void save_stats_json(const std::filesystem::path& path) const;
    void load_stats_json(const std::filesystem::path& path);

    void set_no_anchor_slot(bool v) noexcept {
        no_anchor_slot_ = v;
    }

    void set_opponent_weights(std::vector<std::pair<std::string, double>> weights);
    void load_opponent_weights_json(const std::filesystem::path& path);

    // Selects up to M=4 diverse opponents (Anchor / Recent / Milestone / Hard-PFSP via Wilson-LCB).
    [[nodiscard]] std::vector<V71LeagueSubCohort> sample_sub_cohorts(
        int total_league_games,
        int num_cohorts,
        std::uint64_t seed,
        cudaStream_t stream = nullptr
    );

    void record_cohort_result(const std::string& opp_name, int games, double focal_mean_rank);

    [[nodiscard]] std::size_t size() const noexcept {
        return entries_.size();
    }

private:
    std::filesystem::path league_dir_;
    PrecisionMode precision_ = PrecisionMode::Tf32;
    int max_recent_ = 12;
    int max_milestone_ = 16;
    const V71PolicyParams* anchor_ptr_ = nullptr;
    bool no_anchor_slot_ = false;
    std::vector<std::pair<std::string, double>> custom_weights_;
    std::vector<V71PfspEntry> entries_;

    [[nodiscard]] const V71PolicyParams* ensure_loaded(V71PfspEntry& e, cudaStream_t stream);
    [[nodiscard]] static double wilson_lcb_hardness(double games, double sum_rank) noexcept;
};

}  // namespace hydra3::v71
