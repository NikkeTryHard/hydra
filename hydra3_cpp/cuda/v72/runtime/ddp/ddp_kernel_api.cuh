#pragma once

namespace hydra3::v72::ddp {
struct DdpCompactArgs {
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

struct DdpCandTargetArgs {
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

struct DdpCstarOppArgs {
    const float* adv_raw = nullptr;
    const float* opp_cv_unit = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* hero_mask_opt = nullptr;
    double* stats5_out = nullptr;  // {sum_x, sum_z, sum_xz, sum_z2, cnt}
    int n = 0;
};

struct DdpReward4Args {
    const mahcu::LaneRolloutMeta* pre = nullptr;
    const mahcu::LaneRolloutMeta* post = nullptr;
    std::uint8_t* actor_seat_out = nullptr;
    std::uint8_t* valid_out = nullptr;
    float* rewards4_out = nullptr;
    float* ds4_pts_out = nullptr;
    std::uint8_t* term_done_out = nullptr;
    std::uint8_t* kyoku_done_out = nullptr;
    std::uint8_t* term_rank4_abs_out = nullptr;
    U32* game_stats4_out = nullptr;
    int games = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
    std::uint8_t* round_id_out = nullptr;
    const float* lane_lambda = nullptr;
};

struct DdpStampLambdaArgs {
    std::uint16_t* tok_pub = nullptr;
    std::uint16_t* tok_priv = nullptr;
    const std::uint8_t* lane_lid = nullptr;
    const float* lane_lambda = nullptr;
    int games = 0;
    const int* fork_src_lane = nullptr;
    int num_forks = 0;
    int src_games = 0;
};

struct DdpStageCriticEvArgs {
    const float* pred_v = nullptr;
    const float* target_ret = nullptr;
    const std::uint8_t* valid_opt = nullptr;
    const std::uint8_t* round_id = nullptr;
    double* stats15_out = nullptr;
    int n = 0;
    const std::uint8_t* hero_mask_opt = nullptr;
};

struct DdpCatEntArgs {
    const float* old_logp = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* cat_win = nullptr;
    const std::uint8_t* valid_step = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    double* out8 = nullptr;
    int horizon = 0;
    int games = 0;
    U32 cap_cands = 0U;
};

struct DdpEventGruNormArgs {
    const float* dw1_w = nullptr;
    const float* dw2_w = nullptr;
    const float* gru_wx = nullptr;
    const float* gru_wh = nullptr;
    double* out3 = nullptr;
    Sz dw_numel = 0U;
    Sz gru_numel = 0U;
};

struct DdpLeagueMergeSliceArgs {
    RlLeagueMergeArgs base{};
    const U32* opp_offsets_opt = nullptr;  // [B - slice_start] when trailing-slice league active
    int slice_start = 0;  // leading [0 .. slice_start - 1] lanes are guaranteed 4x-self (255)
};

struct DdpMaskNonHeroArgs {
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* hero_mask = nullptr;
    float* d_logits_io = nullptr;
    int games = 0;
};

cudaError_t launch_v72_ddp_compact_desc(const DdpCompactArgs& a, cudaStream_t stream);
cudaError_t launch_v72_ddp_bf16_to_f32(
    const std::uint16_t* src_u16,
    float* dst_f32,
    Sz numel,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_unpack_b2_wait_danger(
    const U64* b2_wait_u64,
    const U64* b2_danger_u64,
    float* b2_wait_out,
    float* b2_danger_out,
    int games,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_teacher_soft_rank4(
    const float* teacher_val4c,
    float* rank4_soft_out,
    int games,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_scatter_cand_target(const DdpCandTargetArgs& a, cudaStream_t stream);
cudaError_t launch_v72_ddp_cstar_opp_stats(
    const DdpCstarOppArgs& a,
    unsigned int blocks,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_stamp_lambda(const DdpStampLambdaArgs& a, cudaStream_t stream);
cudaError_t launch_v72_ddp_reward_delta4(const DdpReward4Args& a, cudaStream_t stream);
cudaError_t launch_v72_ddp_extract_cur_player(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_stage_critic_ev(
    const DdpStageCriticEvArgs& a,
    unsigned int blocks,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_cat_entropy(
    const DdpCatEntArgs& a,
    unsigned int blocks,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_event_gru_norm(
    const DdpEventGruNormArgs& a,
    unsigned int blocks,
    cudaStream_t stream
);
cudaError_t launch_v72_ddp_mask_nonhero_dlogits(const DdpMaskNonHeroArgs& a, cudaStream_t stream);

}  // namespace hydra3::v72::ddp
