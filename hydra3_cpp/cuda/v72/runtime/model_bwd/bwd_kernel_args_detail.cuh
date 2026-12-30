#pragma once

#include "bwd_common_detail.cuh"

namespace hydra3::v72 {

struct B1BilinearBwdFusedArgs {
    const float* d_logits = nullptr;  // [B, 4, 37]
    const float* seat_p = nullptr;  // [B, 4, 128]
    const float* tile_p = nullptr;  // [B, 37, 128]
    Bf16* d_seat_bf16_out = nullptr;  // [B, 4, 128]
    Bf16* dt34_bf16_out = nullptr;  // [B, 34, 128]
    Bf16* dt3_bf16_out = nullptr;  // [3, B, 128]
    float* d_b1_bias_io = nullptr;  // [4, 37]
    const float* b1_rescale_dev_opt = nullptr;
    int batch = 0;
};

struct B1ScatterAllArgs {
    const Bf16* d_tiles = nullptr;
    const Bf16* d_zones = nullptr;
    const Bf16* d_red5 = nullptr;
    float* d_encoded_f32_io = nullptr;
    int batch = 0;
    int width = 0;
};

struct DistQActiveScalesArgs {
    const float* q_rk4_soft_tgt = nullptr;
    const float* q_rk4_mask = nullptr;
    const float* q_scalar_mask = nullptr;
    const float* q_rk4_opp_soft_tgt = nullptr;
    const float* q_rk4_opp_mask = nullptr;
    float* scales_out3 = nullptr;  // [3]: {ce_scale, mse_scale, opp_ce_scale}
    int total_cands = 0;
    float ce_weight = 0.0F;
    float mse_weight = 0.0F;
    float opp_ce_weight = 0.0F;
};

struct DistQRank4BwdArgs {
    const float* q_rk4_logits = nullptr;  // [TC, 4]
    const float* q_rk4_soft_tgt = nullptr;  // optional [TC, 4]
    const float* q_rk4_mask = nullptr;  // optional [TC]
    const float* q_scalar_tgt = nullptr;  // optional [TC]
    const float* q_scalar_mask = nullptr;  // optional [TC]
    const float* q_pair_grad_in = nullptr;  // optional [TC]
    const float* active_scales_dev = nullptr;  // optional [3]: {ce_scale, mse_scale, opp_ce_scale}
    float* d_q_rk4_out = nullptr;  // [TC, 4]
    float* loss_out = nullptr;  // optional combined scalar accumulator (slot 1)
    float* ce_loss_out = nullptr;  // optional pure weighted q_rank4 CE accumulator (slot 4)
    float* mse_loss_out = nullptr;  // optional pure weighted scalar q_mse accumulator (slot 5)
    const std::uint32_t* offsets = nullptr;  // [B] for per-lane lambda
    const std::uint8_t* legal_count = nullptr;  // [B] for per-lane lambda
    const float* lane_lambda_opt = nullptr;  // optional [B] per-lane lambda (R-01)
    V72PayoffVec payoff{};
    V72UtilityMode u_mode = V72UtilityMode::TenhouUma;
    int batch = 0;
    int total_cands = 0;
    float ce_scale = 0.0F;
    float mse_scale = 0.0F;
    float huber_delta = 0.0F;
    bool fix_qmse_jacobian = false;
};

struct DistQRank4OppBwdArgs {
    const float* q_rk4_opp_logits = nullptr;  // [TC, 12]
    const float* q_rk4_opp_soft_tgt = nullptr;  // [TC, 12]
    const float* q_rk4_opp_mask = nullptr;  // optional [TC]
    const float* active_scales_dev = nullptr;  // optional [3]: uses slot 2
    float* d_q_rk4_opp_out = nullptr;  // [TC, 12]
    int total_cands = 0;
    float ce_scale = 0.0F;
};

struct CandDirectBwdArgs {
    const float* d_logits_raw_f32 = nullptr;  // [TC]
    const Bf16* cand_feat_bf16 = nullptr;  // [TC, 16]
    const std::int8_t* desc_i8 = nullptr;  // [TC, 16]
    float* dw_cand_direct_f32_io = nullptr;  // [13, 16]
    int total_cands = 0;
};

struct HlGaussSoftBlendBwdArgs {
    const float* logits_f32 = nullptr;  // [B, num_bins]
    const float* targets_f32 = nullptr;  // [B] raw point delta
    const float* weights_opt = nullptr;  // optional [B] mask (0 => exact zero grad/loss)
    const Bf16* priv_probs_bf16 = nullptr;  // [B, num_bins] PrivV_ema softmax probs
    float* d_logits_f32 = nullptr;  // [B, num_bins]
    float* d_loss_sum = nullptr;  // optional [1] atomicAdd
    int batch = 0;
    int num_bins = 21;
    float v_min = kV72HlGaussMin;
    float v_max = kV72HlGaussMax;
    float sigma = kV72HlGaussSigma;
    float loss_weight = 0.0F;
    float blend_beta = 0.0F;
};

struct CandTargetLossBwdArgs {
    const float* logits = nullptr;  // [TC, 4]
    const float* targets = nullptr;  // [TC, 4]
    const float* mask_opt = nullptr;  // optional [TC]
    float* d_logits_out = nullptr;  // [TC, 4]
    const float* w_sum_dev = nullptr;  // optional device mask weight sum for multi-CTA launch
    int total_cands = 0;
    float weight = 0.0F;
};

struct ReadingOppLossBwdArgs {
    const float* logits = nullptr;  // [B*3, 8]
    const float* targets = nullptr;  // [B*3, 8] (tgt[0] < 0 => masked inactive)
    float* d_logits_out = nullptr;  // [B*3, 8]
    const int* n_act_dev = nullptr;  // optional device active row count for multi-CTA launch
    int total_rows = 0;  // B * 3
    float weight = 0.0F;
};

struct ReadingTileLossBwdArgs {
    const float* logits = nullptr;  // [B*34, 3]
    const float* targets = nullptr;  // [B*34, 3] (tgt[1] < 0 => masked inactive)
    float* d_logits_out = nullptr;  // [B*34, 3]
    const int* n_act_dev = nullptr;  // optional device active row count for multi-CTA launch
    int total_rows = 0;  // B * 34
    float weight = 0.0F;
};

struct EditScorerBwdFusedBf16Args {
    int batch = 0;
    int width = 0;
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const Bf16* h_pre = nullptr;
    const Bf16* d_h_act = nullptr;
    Bf16* d_tile_prim_bf16_out = nullptr;
    Bf16* d_tile_edit_bf16_out = nullptr;
    Bf16* d_seat_proj_bf16_out = nullptr;
    Bf16* d_glob_proj_bf16_out = nullptr;
    Bf16* d_hero_seat_proj_bf16_out = nullptr;
    float* d_kind_emb_f32_io = nullptr;
    float* d_scal_emb_f32_io = nullptr;
    float* d_null_prim_f32_io = nullptr;
    float* d_null_seat_f32_io = nullptr;
    float* d_edit_cnt_emb_f32_io = nullptr;
    float* d_edit_red_emb_f32_io = nullptr;
    float* d_chi_geom_emb_f32_io = nullptr;
    float* d_w_cand_feat_f32_io = nullptr;
    const Bf16* cand_feat_bf16 = nullptr;
    float* d_b_scorer_f32_io = nullptr;
};

struct SmallOutProjBwdArgs {
    const float* dy_f32 = nullptr;  // [M, kN]
    const Bf16* x_bf16 = nullptr;  // [M, W]
    const Bf16* w_bf16 = nullptr;  // [kN, W]
    Bf16* dx_bf16_io = nullptr;  // [M, W]
    float* dw_f32_io = nullptr;  // [kN, W]
    float* db_f32_io = nullptr;  // optional [kN]
    int rows = 0;
    int width = 0;
    bool accum_dx = false;
};

struct B2ProjBwdScatterArgs {
    const Bf16* tiles = nullptr;  // [B, 34, W]
    const float* d_wait_b3_34 = nullptr;  // optional [B, 3, 34]
    const Bf16* w_wait = nullptr;  // optional [3, W]
    float* dw_wait_f32_io = nullptr;  // optional [3, W]
    float* db_wait_f32_io = nullptr;  // optional [3]
    const float* d_danger_b3_34 = nullptr;  // optional [B, 3, 34]
    const Bf16* w_danger = nullptr;  // optional [3, W]
    float* dw_danger_f32_io = nullptr;  // optional [3, W]
    float* db_danger_f32_io = nullptr;  // optional [3]
    const float* d_read_tile_b34_3 = nullptr;  // optional [B, 34, 3]
    const Bf16* w_read_tile = nullptr;  // optional [3, W]
    float* dw_read_tile_f32_io = nullptr;  // optional [3, W]
    float* db_read_tile_f32_io = nullptr;  // optional [3]
    float* d_encoded_f32_io = nullptr;  // [B, 39, W]
    int batch = 0;
    int width = 0;
};

struct ReadOppProjBwdScatterArgs {
    const float* dy_f32 = nullptr;  // [B*3, 8]
    const Bf16* seats_bf16 = nullptr;  // [B, 4, W] (reads slots 1..3)
    const Bf16* w_bf16 = nullptr;  // [8, W]
    float* d_encoded_f32_io = nullptr;  // [B, 39, W] (scatters into slots 35..37)
    float* dw_f32_io = nullptr;  // [8, W]
    float* db_f32_io = nullptr;  // [8]
    int batch = 0;
    int width = 0;
};

}  // namespace hydra3::v72
