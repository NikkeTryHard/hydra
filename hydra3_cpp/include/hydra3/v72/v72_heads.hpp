#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::v72 {

inline constexpr int kV72ActionDescWidth = 16;
inline constexpr int kV72ActionKindCount = 13;
inline constexpr int kV72ScalarFlagCount = 14;
inline constexpr int kV72EditCountBuckets = 4;
inline constexpr int kV72TileFaces = 34;
inline constexpr int kV72SeatTokens = 4;
inline constexpr int kV72PmaSeeds = 4;

struct EditScorerV72Config {
    int batch = 0;
    int width = 640;  // multiple of 8, <= 1024
};

struct EditScorerV72FwdViews {
    const std::int8_t* desc_i8 = nullptr;  // [total_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const __nv_bfloat16* tile_prim = nullptr;  // [batch, 34, W]
    const __nv_bfloat16* tile_edit = nullptr;  // [batch, 34, W]
    const __nv_bfloat16* seat_proj = nullptr;  // [batch, 4, W]
    const __nv_bfloat16* glob_proj = nullptr;  // [batch, W]
    const __nv_bfloat16* hero_seat_proj = nullptr;  // optional [batch, W] (wire_version >= 7)
    const __nv_bfloat16* kind_emb = nullptr;  // [13, W]
    const __nv_bfloat16* scal_emb = nullptr;  // [14, W]
    const __nv_bfloat16* null_prim = nullptr;  // [W]
    const __nv_bfloat16* null_seat = nullptr;  // [W]
    const __nv_bfloat16* edit_cnt_emb = nullptr;  // [4, W]
    const __nv_bfloat16* edit_red_emb = nullptr;  // [W]
    const __nv_bfloat16* chi_geom_emb = nullptr;  // optional [3, W] (wire_version >= 7)
    const __nv_bfloat16* w_cand_feat = nullptr;  // optional [W, 16] (wire_version >= 7)
    const __nv_bfloat16* cand_feat_bf16 =
        nullptr;  // optional [total_cands, 16] (wire_version >= 7)
    const __nv_bfloat16* b_scorer = nullptr;  // [W]
    __nv_bfloat16* h_pre_out = nullptr;  // [total_cands, W]
    __nv_bfloat16* h_act_out = nullptr;  // [total_cands, W]
};

// All gradient outputs are FP32 and accumulated (+=); caller zeroes before backward.
struct EditScorerV72BwdViews {
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const __nv_bfloat16* h_pre = nullptr;  // [total_cands, W]
    const __nv_bfloat16* d_h_act = nullptr;  // [total_cands, W]
    float* d_tile_prim_f32_io = nullptr;  // [batch, 34, W]
    float* d_tile_edit_f32_io = nullptr;  // [batch, 34, W]
    float* d_seat_proj_f32_io = nullptr;  // [batch, 4, W]
    float* d_glob_proj_f32_io = nullptr;  // [batch, W]
    float* d_hero_seat_proj_f32_io = nullptr;  // optional [batch, W] (wire_version >= 7)
    float* d_kind_emb_f32_io = nullptr;  // [13, W]
    float* d_scal_emb_f32_io = nullptr;  // [14, W]
    float* d_null_prim_f32_io = nullptr;  // [W]
    float* d_null_seat_f32_io = nullptr;  // [W]
    float* d_edit_cnt_emb_f32_io = nullptr;  // [4, W]
    float* d_edit_red_emb_f32_io = nullptr;  // [W]
    float* d_chi_geom_emb_f32_io = nullptr;  // optional [3, W] (wire_version >= 7)
    float* d_w_cand_feat_f32_io = nullptr;  // optional [W, 16] (wire_version >= 7)
    const __nv_bfloat16* cand_feat_bf16 =
        nullptr;  // optional [total_cands, 16] (wire_version >= 7)
    float* d_b_scorer_f32_io = nullptr;  // [W]
};

struct SoftcapV72Config {
    int total_cands = 0;
    float softcap = 18.0F;  // <= 0 disables softcap (linear Q-head)
};

struct Pma4V72Config {
    int batch = 0;
    int seq_len = 39;
    int width = 640;  // multiple of 8, <= 1024
    int seeds = kV72PmaSeeds;
};

struct Pma4V72FwdViews {
    const __nv_bfloat16* encoded = nullptr;  // [batch, 39, W]
    const __nv_bfloat16* seeds = nullptr;  // [4, W]
    __nv_bfloat16* pooled_out = nullptr;  // [batch, 4, W]
    float* attn_w_out = nullptr;  // [batch, 4, 39]
};

struct Pma4V72BwdViews {
    const __nv_bfloat16* encoded = nullptr;  // [batch, 39, W]
    const __nv_bfloat16* seeds = nullptr;  // [4, W]
    const float* attn_w = nullptr;  // [batch, 4, 39]
    const __nv_bfloat16* d_pooled = nullptr;  // [batch, 4, W]
    float* d_encoded_f32_io = nullptr;  // [batch, 39, W] (accumulated +=)
    float* d_seeds_f32_io = nullptr;  // [4, W] (accumulated +=)
};

struct SliceExtractV72Views {
    const __nv_bfloat16* encoded = nullptr;  // [batch, 39, W]
    __nv_bfloat16* tiles_out = nullptr;  // [batch, 34, W]
    __nv_bfloat16* seats_out = nullptr;  // [batch, 4, W]
    __nv_bfloat16* glob_out = nullptr;  // [batch, W]
};

struct SliceScatterV72Views {
    const __nv_bfloat16* d_tiles = nullptr;  // [batch, 34, W] (nullable)
    const __nv_bfloat16* d_seats = nullptr;  // [batch, 4, W] (nullable)
    const __nv_bfloat16* d_glob = nullptr;  // [batch, W] (nullable)
    float* d_encoded_f32_io = nullptr;  // [batch, 39, W] (accumulated +=)
};

// 4-seat simultaneous rank CE loss: logits [B, 4, 4] FP32 vs targets_rank_u8 [B, 4] (0..3).
struct Rank4CeV72Config {
    int batch = 0;
    float loss_weight = 1.0F;
};

// Binary cross-entropy with logits: logits [N] FP32 vs targets [N] FP32 in [0, 1].
struct BceLogitsV72Config {
    int numel = 0;
    float loss_weight = 1.0F;
    float pos_weight = 1.0F;  // positive-class BCE weight (e.g. 4.0 for sparse B2)
};

// Exact candidate MSE/Huber loss for Privileged Q-Critic: q_pred [total_cands] vs q_target
struct CandMseV72Config {
    int total_cands = 0;
    float loss_weight = 1.0F;
    float huber_delta = 0.0F;  // >0 => smooth Huber(delta) loss
};

void launch_v72_edit_scorer_fwd(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
);

void launch_v72_edit_scorer_bwd(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
);

void launch_v72_softcap_fwd(
    const SoftcapV72Config& cfg,
    const float* raw_logits,
    float* out_logits,
    cudaStream_t stream
);

void launch_v72_softcap_bwd(
    const SoftcapV72Config& cfg,
    const float* raw_logits,
    const float* d_out_logits,
    float* d_raw_logits_out,
    cudaStream_t stream
);

void launch_v72_pma4_pool_fwd(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
);

void launch_v72_pma4_pool_bwd(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
);

void launch_v72_extract_slices(
    int batch,
    int width,
    const SliceExtractV72Views& v,
    cudaStream_t stream
);

void launch_v72_scatter_add_slices(
    int batch,
    int width,
    const SliceScatterV72Views& v,
    cudaStream_t stream
);

void launch_v72_rank4_ce_loss_bwd(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32 = nullptr
);

void launch_v72_bce_logits_loss_bwd(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
);

void launch_v72_cand_mse_loss_bwd(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
);

}  // namespace hydra3::v72
