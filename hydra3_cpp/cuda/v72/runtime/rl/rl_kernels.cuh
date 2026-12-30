#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "rl_types.cuh"

namespace hydra3::v72::rl {

struct CompactDescArgs {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* event_lens = nullptr;
    std::int8_t* compact_desc = nullptr;
    U32* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    U32* d_tc2 = nullptr;  // [2] {total_cands, max_evlen}
    int games = 0;
    U32 cap_cands = 0U;
    const std::uint16_t* dense_cand_feat = nullptr;  // optional [games, 125, 16] BF16 (wire v7)
    std::uint16_t* compact_cand_feat = nullptr;  // optional [cap_cands, 16] BF16 (wire v7)
};

struct RlCandTargetArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const float* hlgauss_tgt = nullptr;
    const float* hlgauss_mask = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    int batch = 0;
};

struct RewardDelta4Args {
    const mahcu::LaneRolloutMeta* pre = nullptr;
    const mahcu::LaneRolloutMeta* post = nullptr;
    const float* lane_lambda = nullptr;  // optional [B] Stage-2C multi-lambda
    std::uint8_t* actor_seat_out = nullptr;  // [B] acting seat 0..3
    std::uint8_t* valid_out = nullptr;  // [B] 1 iff pre.done == 0
    float* rewards4_out = nullptr;  // [B, 4] all 4 seats' score-shaping or terminal uma
    float* ds4_pts_out = nullptr;  // [B, 4] all 4 seats' raw point delta (scores * 100)
    std::uint8_t* term_done_out = nullptr;  // [B] 1 iff match terminated on this step
    std::uint8_t* kyoku_done_out = nullptr;  // [B] 1 iff kyoku ended on this step
    std::uint8_t* term_rank4_abs_out = nullptr;  // [B, 4] abs-seat terminal rank 0..3
    U32* game_stats4_out = nullptr;  // optional [4] {hanchans, kyokus, ron_dealins, tsumo_wins}
    int games = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
    std::uint8_t* round_id_out =
        nullptr;  // optional [B] pre-step round idx (0..3 E, 4..6 S, 7+ S4)
};

struct StampLambdaArgs {
    std::uint16_t* tok_pub = nullptr;  // optional [games, 39, 128]
    std::uint16_t* tok_priv = nullptr;  // optional [games, 39, 144]
    const std::uint8_t* lane_lid = nullptr;  // [B] in 0..4
    const float* lane_lambda = nullptr;  // [B] in {2.5, 7.4, 8.5, 10.0, 12.0}
    int games = 0;  // B (or 2*num_forks for counterfactual fork obs)
    const int* fork_src_lane =
        nullptr;  // optional [num_forks] source lane index in [0..src_games-1]
    int num_forks = 0;  // >0 when stamping paired counterfactual fork obs
    int src_games = 0;  // source B bounds check for fork_src_lane
};

struct MaskNonHeroArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* d_logits_io = nullptr;
    int games = 0;
};

struct RlCstarOppArgs {
    const float* adv_raw = nullptr;
    const float* opp_cv_unit = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* hero_mask_opt = nullptr;
    double* stats5_out = nullptr;
    int n = 0;
};

// Per-stage (East: round < 4, South: 4..6, S4+: round >= 7) critic EV & bias accumulator
// launched with grid=(blocks_x, 3, 1), block=256 (STACK: 0, zero extra syncs).
struct RlStageCriticEvArgs {
    const float* pred_v = nullptr;
    const float* target_ret = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* round_id = nullptr;
    double* stats15_out = nullptr;  // [3, 5] {sy, sy2, se, se2, cnt}
    int n = 0;
    const std::uint8_t* hero_mask_opt = nullptr;
};

// 4-category policy entropy accumulator (0=disc, 1=riichi, 2=meld, 3=other) over rollout old_logp
// (1 warp per decision, STACK: 0, runs once per logged gen).
struct RlCatEntArgs {
    const float* old_logp = nullptr;  // [T, cap_cands]
    const U32* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* cat_win = nullptr;  // [T, B]
    const std::uint8_t* valid_step = nullptr;  // [T, B]
    const std::uint8_t* hero_mask = nullptr;  // optional [T, B]
    double* out8 = nullptr;  // [8] {sum_ent[0..3], cnt[0..3]}
    int horizon = 0;
    int games = 0;
    U32 cap_cands = 0U;
};

// Event-GRU weight L2 norm canary matching TPU's event_gru_norm (dw1_w, dw2_w, gru_wx, gru_wh).
struct RlEventGruNormArgs {
    const float* dw1_w = nullptr;
    const float* dw2_w = nullptr;
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    double* out3 = nullptr;  // [3] {sum(dw1^2+dw2^2), sum(wx^2), sum(wh^2)}
    Sz dw_numel = 0U;
    Sz gru_numel = 0U;
};

void launch_v72_rl_compact_desc(const CompactDescArgs& a, cudaStream_t stream);
void launch_v72_rl_scatter_cand_target(const RlCandTargetArgs& a, cudaStream_t stream);
void launch_v72_rl_unpack_b2(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games,
    cudaStream_t stream
);
void launch_v72_rl_reward_delta4(const RewardDelta4Args& a, cudaStream_t stream);
void launch_v72_rl_stamp_lambda(const StampLambdaArgs& a, cudaStream_t stream);
void launch_v72_rl_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
);
void launch_v72_rl_mask_nonhero_dlogits(const MaskNonHeroArgs& a, cudaStream_t stream);
void launch_v72_rl_cstar_opp_stats(const RlCstarOppArgs& a, cudaStream_t stream);
void launch_v72_rl_stage_critic_ev(const RlStageCriticEvArgs& a, cudaStream_t stream);
void launch_v72_rl_cat_entropy(const RlCatEntArgs& a, cudaStream_t stream);
void launch_v72_rl_event_gru_norm(
    unsigned int blocks,
    const RlEventGruNormArgs& a,
    cudaStream_t stream
);

}  // namespace hydra3::v72::rl
