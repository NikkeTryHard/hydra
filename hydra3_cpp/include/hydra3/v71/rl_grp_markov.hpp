#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "hydra3/v71/rl_archive.hpp"

namespace hydra3::v71 {

// 2. Online-Refreshed 24-Perm Markov GRP Table (`v71_grp_markov.cpp`)
struct V71KyokuState {
    std::uint8_t grand_kyoku = 0U;  // 0..15 (round_wind * 4 + kyoku)
    std::uint8_t honba = 0U;
    std::uint8_t kyotaku = 0U;
    std::array<std::int32_t, 4> scores{25000, 25000, 25000, 25000};
    // init_wind[phys_seat] = initial East-1 wind (0=E, 1=S, 2=W, 3=N) for H3GRP1 seat alignment.
    std::array<std::uint8_t, 4> init_wind{0U, 1U, 2U, 3U};
};

struct V71KyokuTransition {
    V71KyokuState state{};
    std::array<std::uint8_t, 4> final_ranks{0U, 1U, 2U, 3U};
};

class V71GrpMarkovTable {
public:
    V71GrpMarkovTable() = default;

    // Loads offline H3GRP1\0\0 binary (exact PyTorch/Rust parity with grp_v71.bin).
    void load_h3grp1(const std::filesystem::path& path);
    [[nodiscard]] bool has_offline_model() const noexcept;

    // Evaluates exact 24-perm GRU probabilities (1-step or full kyoku sequence)
    // and reduces to marginal [seat][rank] placement matrix.
    [[nodiscard]] std::array<float, kGrpPermCount> predict_perms_seq(
        const std::vector<V71KyokuState>& seq
    ) const;
    [[nodiscard]] std::array<std::array<float, 4>, 4> predict_marginals(
        const V71KyokuState& st
    ) const;
    [[nodiscard]] std::vector<std::array<std::array<float, 4>, 4>> predict_marginals_seq(
        const std::vector<V71KyokuState>& seq
    ) const;

    // Accumulates self-play kyoku states + final ranks and updates online Markov
    // empirical bucket table (blended with offline GRU via shrinkage prior N0).
    void record_transitions(const std::vector<V71KyokuTransition>& transitions);
    void refresh_online_table(float prior_strength = 64.0F);

    [[nodiscard]] std::size_t online_sample_count() const noexcept {
        return total_samples_;
    }

    // Blended doubly-stochastic (sum_r = sum_s = 1) offline+online placement matrix.
    [[nodiscard]] std::array<std::array<float, 4>, 4> predict_blended_marginals(
        const V71KyokuState& st
    ) const;
    [[nodiscard]] std::vector<std::array<std::array<float, 4>, 4>> predict_blended_marginals_seq(
        const std::vector<V71KyokuState>& seq
    ) const;

    // Blended offline + online 4-class placement distribution for seat `s` (0..3).
    [[nodiscard]] std::array<float, 4> seat_placement_probs(
        const V71KyokuState& st,
        int seat
    ) const;

    // Deterministic sigma_SP(lambda)-normalized centered utility w_tilde(lambda).
    [[nodiscard]] static float sigma_sp(float ppo_lambda) noexcept;
    [[nodiscard]] static std::array<float, 4> w_tilde(float ppo_lambda) noexcept;
    [[nodiscard]] static float centered_utility(
        const std::array<float, 4>& p4,
        float ppo_lambda
    ) noexcept;

    // Legacy raw Tenhou 10d utility u(p4, lambda) = 90*p0 + 45*p1 - 15*lambda*p3.
    [[nodiscard]] static float placement_utility(
        const std::array<float, 4>& p4,
        float ppo_lambda
    ) noexcept;

private:
    struct GruLayer {
        int in_dim = 0;
        std::vector<double> w_ih;
        std::vector<double> w_hh;
        std::vector<double> b_ih;
        std::vector<double> b_hh;
    };

    static constexpr int kRoundBuckets = 16;
    static constexpr int kDiffBuckets = 25;  // [-24k, +24k] in 2k steps
    static constexpr std::size_t kTableSlots =
        static_cast<std::size_t>(kRoundBuckets) * static_cast<std::size_t>(kDiffBuckets);

    int hidden_ = 0;
    std::vector<GruLayer> layers_;
    std::vector<double> head_w_;
    std::vector<double> head_b_;

    // Empirical counts per (round_bucket, score_diff_bucket) -> [4] rank counts
    std::array<std::array<double, 4>, kTableSlots> bucket_counts_{};
    std::array<double, kTableSlots> bucket_totals_{};
    std::array<std::array<float, 4>, kTableSlots> cached_online_{};
    float online_prior_ = 64.0F;
    std::size_t total_samples_ = 0U;
    bool online_ready_ = false;

    [[nodiscard]] static int bucket_index(const V71KyokuState& st, int seat) noexcept;
};

}  // namespace hydra3::v71
