#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "hydra3/arena.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rl.hpp"
#include "mahcu/common.hpp"
#include "mahcu/search_primitives.hpp"

namespace hydra3::v71 {

// Exact All-Last (Oorasu) pMCPA eval/serving override configuration (Phase 5C-1).
// Disabled by default so existing evaluation and serving paths stay bit-identical.
struct V71OorasuOptions {
    bool enabled = false;
    float tau_al = 2.0F;
    float sashikomi_tau = 0.0F;  // <= 0 falls back to tau_al; higher temp softens noisy deal-in
    float ppo_lambda = 8.0F;
    std::string grp_path;
    // Ruleset / round-limit settings forwarded into V71AllLastPmcpaConfig (defaults match
    // MahJax red_4p / Tenhou hanchan: round_limit=7, target_score=30000, West/tobi/agariyame on).
    mahcu::RuleConfig rules{};
    int round_limit = 7;  // 7 = South-4 hanchan; 3 = East-4 tonpuusen
    int sudden_death_rounds = mahcu::kSuddenDeathRounds;  // 4 = West 1..4
    int target_score = mahcu::kTargetScore * 100;  // 30000 pts
};

// Mirror of C ABI H3MjaiOorasuMeta and MahCu device extraction metadata (1-pt score units).
struct V71OorasuDecisionMeta {
    std::uint8_t valid = 0U;
    std::uint8_t is_all_last = 0U;
    std::uint8_t seat = 0U;
    std::uint8_t dealer = 3U;
    std::uint8_t round_num = 0U;
    std::uint8_t kyotaku = 0U;
    std::uint8_t honba = 0U;
    std::uint8_t live_wall = 0U;
    std::uint8_t riichi_accepted = 0U;
    std::uint8_t can_ron = 0U;
    std::uint8_t can_tsumo = 0U;
    std::uint8_t ron_target_seat = kAllLastNoSeat;
    std::array<std::uint8_t, 4> init_wind4{0U, 1U, 2U, 3U};
    std::array<std::int32_t, 4> scores4{25000, 25000, 25000, 25000};
    std::int32_t ron_pts = 0;
    std::int32_t ron_pts_ura1 = 0;
    std::int32_t tsumo_basic_pts = 0;
    std::int32_t tsumo_basic_ura1 = 0;
    std::uint8_t win_han = 0U;
    std::uint8_t win_fu = 0U;
    std::uint8_t win_yakuman = 0U;
    std::uint8_t pad0 = 0U;
    // 4-bit absolute seat mask of opponents in Riichi (bit p=1 iff seat p declared Riichi);
    // used as a conservative minimum-tenpai guard on Haitei/Houtei (live_wall == 0).
    std::uint8_t opp_riichi_mask = 0U;
    // Optional per-decision round_limit override (>= 0 overrides V71OorasuOptions::round_limit).
    std::int8_t round_limit = -1;
};

// Pure-host helper: applies exact Ron or Tsumo 4-seat transfer (matching pikl_rerank.cu).
[[nodiscard]] std::array<std::int32_t, 4> oorasu_apply_win_scores(
    const V71OorasuDecisionMeta& m,
    bool is_tsumo,
    std::int32_t win_pts
) noexcept;

// Pure-host helper: exact Kamicha-tie-broken 0-based rank (0=1st .. 3=4th).
[[nodiscard]] int oorasu_rank_of_seat(
    const std::array<std::int32_t, 4>& scores4,
    const std::array<std::uint8_t, 4>& init_wind4,
    int seat
) noexcept;

// Pure-host helper: exact MahCu is_game_end predicate (matches oorasu_is_game_end in CUDA).
[[nodiscard]] bool oorasu_game_ends(
    const kernels::V71AllLastPmcpaConfig& cfg,
    const std::array<std::int32_t, 4>& scores4,
    const std::array<std::uint8_t, 4>& init_wind4,
    int round_num,
    int dealer,
    bool dealer_continues
) noexcept;

// Reusable Phase 5C-1 All-Last Oorasu pMCPA reranker backed by launch_v71_all_last_pmcpa
// (automatically using the H100 warp-parallel kernel on Hopper via 16B-aligned buffers).
// Zero GPU allocations when opt.enabled == false; zero GPU launches on non-Oorasu turns.
class V71OorasuPmcpaRunner {
public:
    explicit V71OorasuPmcpaRunner(V71OorasuOptions opt, int max_batch = 256);

    [[nodiscard]] bool enabled() const noexcept {
        return opt_.enabled;
    }

    [[nodiscard]] const V71OorasuOptions& options() const noexcept {
        return opt_;
    }

    // Reranks host logits in-place ONLY for active All-Last Ron/Tsumo decisions (lc >= 2).
    // When `is_action_kind == false`, `cand_codes[i * cand_stride + k]` holds MJAI action IDs
    // (73 = Tsumo, 74 = Ron). When `is_action_kind == true`, `cand_codes[offsets[i] + k]` holds
    // v7.1 descriptor action kinds (9 = Ron, 10 = Tsumo) packed densely at `offsets[i]`.
    // Returns the number of decisions reranked.
    std::size_t apply_host_logits(
        std::span<const V71OorasuDecisionMeta> metas,
        std::span<const std::uint32_t> offsets,
        std::span<const std::uint8_t> legal_count,
        std::span<const std::uint8_t> cand_codes,
        bool is_action_kind,
        std::size_t cand_stride,
        float* h_logits,
        cudaStream_t stream = nullptr
    );

    // Reranks host logits in-place for an All-Last (South-4 / West-4) discard decision using
    // the exact 3-opponent-weighted DealInTable34 (enabling both Sashikomi — intentionally
    // dealing into a cheap opponent to lock 1st/2nd — and lethal deal-in avoidance).
    // `cand_tiles37[k]` holds tile37 in [0..36] for discard/riichi-discard actions, or >= 37
    // for non-discard actions (Pass/Tsumo/Kan). Returns true if reranked.
    bool apply_host_discard_sashikomi_logits(
        const V71OorasuDecisionMeta& meta,
        std::span<const std::uint8_t> cand_tiles37,
        const mahcu::DealInTable34& dealin,
        std::span<float> logits
    ) const noexcept;

    [[nodiscard]] std::array<float, 4> lookup_p4(const V71KyokuState& st, int seat) const noexcept;

private:
    V71OorasuOptions opt_;
    int max_batch_ = 0;
    int max_cands_ = 0;
    std::unique_ptr<V71GrpMarkovTable> grp_;
    GpuArena arena_;
    std::int32_t* d_scores4_ = nullptr;
    std::int32_t* d_win_delta_ = nullptr;
    std::int32_t* d_di_delta_ = nullptr;
    std::uint32_t* d_offsets_ = nullptr;
    std::uint8_t* d_seat_ = nullptr;
    std::uint8_t* d_lc_ = nullptr;
    std::uint8_t* d_init_wind4_ = nullptr;
    std::uint8_t* d_dealer_ = nullptr;
    std::uint8_t* d_round_num_ = nullptr;
    std::uint8_t* d_kyotaku_ = nullptr;
    std::uint8_t* d_honba_ = nullptr;
    std::uint8_t* d_win_kind_ = nullptr;
    std::uint8_t* d_win_tgt_ = nullptr;
    std::uint8_t* d_di_winner_ = nullptr;
    std::uint8_t* d_ryu_mask_ = nullptr;
    std::uint8_t* d_chosen_ = nullptr;
    float* d_prior_ = nullptr;
    float* d_win_prob_ = nullptr;
    float* d_di_prob_ = nullptr;
    float* d_ryu_p4_ = nullptr;
    float* d_cont_p4_ = nullptr;
    float* d_logits_out_ = nullptr;

    void ensure_capacity(int need_batch, int need_cands);
};

}  // namespace hydra3::v71
