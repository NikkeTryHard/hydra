#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"

namespace hydra3::v71 {

// Constants & Safe Sizing Helpers
inline constexpr std::size_t kPackedTokenBytesV71 = 2080U;
inline constexpr int kGrpInputDim = 7;
inline constexpr int kGrpPermCount = 24;
inline constexpr int kRlLossMetricCount = 32;
inline constexpr int kPfspMaxSubCohorts = 4;
inline constexpr int kCrnKeyRounds = 16;
inline constexpr int kCrnKeyHonba = 8;
inline constexpr int kCrnKeyCount = kCrnKeyRounds * kCrnKeyHonba;  // 128

// Slot layout of `d_metrics[kRlLossMetricCount]` from `v71_rl_dapo_cispo_kl_loss_kernel`:
inline constexpr int kRlMetPolLoss = 0, kRlMetValLoss = 1, kRlMetExactAnchorKl = 2;
inline constexpr int kRlMetExactAnchorKlGt05 = 3, kRlMetExactEmaKl = 4, kRlMetEp0InitKl = 5;
inline constexpr int kRlMetClipFrac = 6, kRlMetClipHiFrac = 7, kRlMetClipLoFrac = 8;
inline constexpr int kRlMetRatioMin = 9, kRlMetRatioMax = 10;
inline constexpr int kRlMetEntDiscSum = 11, kRlMetEntDiscCnt = 12;
inline constexpr int kRlMetEntCallSum = 13, kRlMetEntCallCnt = 14;
inline constexpr int kRlMetEntRiiSum = 15, kRlMetEntRiiCnt = 16;
inline constexpr int kRlMetWinProbSum = 17, kRlMetWinChoiceCnt = 18;
inline constexpr int kRlMetActorRows = 19, kRlMetCriticRows = 20, kRlMetChordLoss = 21;
inline constexpr int kRlMetPredValSum = 22, kRlMetTgtValSum = 23, kRlMetValSqErr = 24;
inline constexpr int kRlMetTgtSqSum = 25, kRlMetActiveWeight = 26, kRlMetCriticWeight = 27;
inline constexpr int kRlMetEntKanSum = 28, kRlMetEntKanCnt = 29;
inline constexpr int kRlMetAnchorKlFwd = 30, kRlMetAnchorKlJsd = 31;

// Step flags (`step_flags[d]`) and 4-category action entropy buckets:
inline constexpr std::uint8_t kStepFlagRoundStart = 1U << 0U, kStepFlagRiichiDeclared = 1U << 1U;
inline constexpr std::uint8_t kStepFlagOppRiichi = 1U << 2U, kStepFlagIsLeague = 1U << 3U;
inline constexpr std::uint8_t kStepFlagDealtIn = 1U << 4U;
inline constexpr std::uint8_t kEntCatDiscard = 0U, kEntCatCall = 1U;
inline constexpr std::uint8_t kEntCatRiichi = 2U, kEntCatKan = 3U;

[[nodiscard]] constexpr int compute_safe_cand_cap(int max_batch) noexcept {
    return (max_batch > 0) ? (max_batch * kMaxLegalCandsV71) : kMaxLegalCandsV71;
}

// 1. Semi-MDP GPU Rollout Archive (Lossless 2,080 B Tokens + Priv + Beliefs)
struct V71SemiMdpArchive {
    GpuArena arena;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
    int max_games = 0;

    std::uint8_t *packed_tokens = nullptr, *legal_count = nullptr, *chosen_idx = nullptr;
    std::uint8_t *seat = nullptr, *round_id = nullptr, *honba_id = nullptr;
    std::uint8_t *step_flags = nullptr, *is_win_choice = nullptr, *ent_category = nullptr;
    std::int8_t* desc_i8 = nullptr;  // [cap_act, 16] compacted legal descriptors
    std::uint32_t* offsets = nullptr;  // [cap_dec] start row in desc_i8
    std::uint16_t* slot = nullptr;  // [cap_dec] game lane index

    // Behaviour-policy, critic, GRP & score-delta rollout caches:
    float *old_logp = nullptr, *old_value4 = nullptr, *old_value4_logits = nullptr;
    float *kyoku_start_p4 = nullptr, *kyoku_term_p4 = nullptr, *kyoku_score_delta = nullptr;

    // Privileged critic + live B1/B2 belief ground-truth targets:
    float* priv_f32 = nullptr;  // [cap_dec, 160] order-invariant priv feats
    std::uint8_t *b1_owner_u8 = nullptr, *b2a_tenpai_u8 = nullptr;
    std::uint64_t* b2b_waits_u64 = nullptr;  // [cap_dec, 3]

    // Trajectory linked-list & computed advantage/return/weight outputs:
    std::int32_t *prev_dec = nullptr, *traj_head = nullptr;
    float *adv = nullptr, *ret_v4 = nullptr, *actor_weight = nullptr, *critic_weight = nullptr;

    // Dual-anchor per-candidate log-prob caches (exact full-support KL) & optional Phase-5A VRPO
    // behaviour-policy per-candidate log-probs (allocated only when alloc_vrpo_cand_logp=true):
    float *anchor_cand_logp = nullptr, *ema_cand_logp = nullptr, *actor_cand_logp = nullptr;

    // Episode-level outcomes, cursors & all-4-seat CRN kyoku-residual caches:
    std::int32_t* d_scores4 = nullptr;  // [max_games, 4]
    std::uint8_t *d_ranks4 = nullptr, *crn_opp_seen = nullptr;
    std::uint32_t* d_cursors = nullptr;  // [4]: dec_cur, act_cur, active, overflow
    float *d_sigma_sp = nullptr, *crn_kyoku_z = nullptr;
    float *crn_opp_v4_logits = nullptr, *d_crn_stats = nullptr;

    V71SemiMdpArchive() = default;
    V71SemiMdpArchive(
        std::uint32_t cap_dec_in,
        std::uint32_t cap_act_in,
        int max_games_in,
        bool alloc_vrpo_cand_logp = false
    );

    void reset_cursors(cudaStream_t stream = nullptr);
};

}  // namespace hydra3::v71
