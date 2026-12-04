#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels {

// Factored descriptor and sparse edit scorer kernels.

// Build the [39, D] role table from the suit [3, D], rank [9, D], honor [7, D],
// seat [4, D], and match [D] embeddings.
void launch_build_role_table_bf16(
    const __nv_bfloat16* suit,
    const __nv_bfloat16* rank,
    const __nv_bfloat16* honor,
    const __nv_bfloat16* seat,
    const __nv_bfloat16* match,
    __nv_bfloat16* role_out,
    int width,
    cudaStream_t stream
);

void launch_build_role_table_fp32(
    const float* suit,
    const float* rank,
    const float* honor,
    const float* seat,
    const float* match,
    float* role_out,
    int width,
    cudaStream_t stream
);

// Pack the sliced descriptor and edit weights into contiguous, aligned buffers
// for Tensor Core GEMMs.
struct PackedScorerWeightsBf16 {
    __nv_bfloat16* w_tile_all = nullptr;  // [3*D, D] (edit) or [2*D, D] (plain)
    __nv_bfloat16* w_seat = nullptr;  // [D, D]
    __nv_bfloat16* w_global = nullptr;  // [D, 2*D] = [w_match, w_actor]
    __nv_bfloat16* w_kind = nullptr;  // [D, D]
    __nv_bfloat16* w_scal_t = nullptr;  // [14, D] transposed for coalesced col reads
    __nv_bfloat16* kind_table = nullptr;  // [13, D] = kind.weight @ w_kind^T
    __nv_bfloat16* null_seat_proj = nullptr;  // [D] = null_seat @ w_seat^T
    __nv_bfloat16* null_prim = nullptr;  // [D] = null_tile @ w_prim^T
    __nv_bfloat16* w_count = nullptr;  // [D] = 0.25 * edit0[:, D]
    __nv_bfloat16* w_red = nullptr;  // [D] = edit0[:, D+1]
};

struct PackedScorerWeightsFp32 {
    float* w_tile_all = nullptr;
    float* w_seat = nullptr;
    float* w_global = nullptr;
    float* w_kind = nullptr;
    float* w_scal_t = nullptr;
    float* kind_table = nullptr;
    float* null_seat_proj = nullptr;
    float* null_prim = nullptr;
    float* w_count = nullptr;
    float* w_red = nullptr;
};

void launch_pack_scorer_weights_bf16(
    const __nv_bfloat16* desc_w0,
    const __nv_bfloat16* kind_w,
    const __nv_bfloat16* null_seat,
    const __nv_bfloat16* null_tile,
    const __nv_bfloat16* edit_w0,
    bool is_edit,
    int width,
    const PackedScorerWeightsBf16& out,
    cudaStream_t stream
);

void launch_pack_scorer_weights_fp32(
    const float* desc_w0,
    const float* kind_w,
    const float* null_seat,
    const float* null_tile,
    const float* edit_w0,
    bool is_edit,
    int width,
    const PackedScorerWeightsFp32& out,
    cudaStream_t stream
);

// Gather tile slices encoded[:, :34, :] and seat slices encoded[:, 34:38, :] contiguously.
void launch_extract_tiles_and_seats_bf16(
    const __nv_bfloat16* encoded,
    __nv_bfloat16* tiles_out,
    __nv_bfloat16* seats_out,
    int batch,
    int width,
    cudaStream_t stream
);

void launch_extract_tiles_fp8_and_seats_bf16(
    const __nv_bfloat16* encoded,
    std::uint8_t* tiles_fp8_out,
    __nv_bfloat16* seats_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int width,
    cudaStream_t stream,
    __nv_bfloat16* global_out = nullptr
);

void launch_extract_tiles_and_seats_fp32(
    const float* encoded,
    float* tiles_out,
    float* seats_out,
    int batch,
    int width,
    cudaStream_t stream
);

// Fused forward pass for the ragged descriptor and the sparse, unique-first
// private edit.
void launch_fused_desc_edit_fwd_bf16(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* kind_table,
    const __nv_bfloat16* seat_proj,
    const __nv_bfloat16* null_seat_proj,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* null_prim,
    const __nv_bfloat16* global_term,
    const __nv_bfloat16* w_scal_t,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    __nv_bfloat16* desc_pre_out,
    __nv_bfloat16* desc_hidden_out,
    __nv_bfloat16* delta_hidden_out,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream,
    std::uint8_t* desc_hidden_fp8 = nullptr,
    const float* desc_inv_scale = nullptr,
    std::uint32_t* desc_amax_cur = nullptr,
    std::uint8_t* delta_hidden_fp8 = nullptr,
    const float* delta_inv_scale = nullptr,
    std::uint32_t* delta_amax_cur = nullptr
);

void launch_fused_desc_edit_fwd_fp32(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const float* tokens_fp32,
    const float* kind_table,
    const float* seat_proj,
    const float* null_seat_proj,
    const float* tile_all,
    const float* null_prim,
    const float* global_term,
    const float* w_scal_t,
    const float* w_count,
    const float* w_red,
    const float* b_edit,
    float* desc_pre_out,
    float* desc_hidden_out,
    float* delta_hidden_out,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
);

struct PackedScorerGradsF32 {
    float* d_w_tile_all = nullptr;  // [3*D, D] (or [2*D, D])
    float* d_w_seat = nullptr;  // [D, D]
    float* d_w_global = nullptr;  // [D, 2*D]
    float* d_kind_table = nullptr;  // [13, D]
    float* d_null_seat_proj = nullptr;  // [D]
    float* d_null_prim = nullptr;  // [D]
    float* d_w_scal_t = nullptr;  // [14, D]
    float* d_w_count = nullptr;  // [D]
    float* d_w_red = nullptr;  // [D]
    float* d_b_edit = nullptr;  // [D]
};

void launch_fused_desc_edit_bwd_bf16(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    const __nv_bfloat16* desc_pre,
    const __nv_bfloat16* d_desc_hidden,
    const __nv_bfloat16* d_delta_hidden,
    __nv_bfloat16* d_tile_all,
    __nv_bfloat16* d_seat_proj,
    __nv_bfloat16* d_global_term,
    const PackedScorerGradsF32& shared_grads,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
);

void launch_fused_desc_edit_bwd_fp32(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const float* tokens_fp32,
    const float* tile_all,
    const float* w_count,
    const float* w_red,
    const float* b_edit,
    const float* desc_pre,
    const float* d_desc_hidden,
    const float* d_delta_hidden,
    float* d_tile_all,
    float* d_seat_proj,
    float* d_global_term,
    const PackedScorerGradsF32& shared_grads,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
);

// Add d_tiles[B, 34, D], d_seats[B, 4, D], and d_global_in[B, 2, D] back into
// d_encoded[B, 39, D].
void launch_scatter_scorer_d_encoded_bf16(
    const __nv_bfloat16* d_tiles,
    const __nv_bfloat16* d_seats,
    const __nv_bfloat16* d_global_in,
    __nv_bfloat16* d_encoded,
    int batch,
    int width,
    cudaStream_t stream,
    bool overwrite_d_encoded = false
);

void launch_scatter_scorer_d_encoded_fp32(
    const float* d_tiles,
    const float* d_seats,
    const float* d_global_in,
    float* d_encoded,
    int batch,
    int width,
    cudaStream_t stream
);

// Unpack the factored scorer weight gradients and backpropagate kind_table,
// null_seat_proj, and null_prim into the parameter gradients.
void launch_unpack_scorer_grads_f32(
    const PackedScorerGradsF32& g,
    const float* desc_w0_f32,
    const float* kind_w_f32,
    const float* null_seat_f32,
    const float* null_tile_f32,
    float* grad_desc_w0,
    float* grad_kind_w,
    float* grad_null_seat,
    float* grad_null_tile,
    float* grad_edit_w0,
    float* grad_edit_b0,
    bool is_edit,
    int width,
    cudaStream_t stream
);

struct ScorerEditMlpFwdParams {
    const __nv_bfloat16* desc_hid = nullptr;  // [M, 128]
    const __nv_bfloat16* delta_hid = nullptr;  // [M, 128]
    const __nv_bfloat16* desc_p2_w = nullptr;  // [128, 128]
    const __nv_bfloat16* desc_p2_b = nullptr;  // [128]
    const __nv_bfloat16* edit2_w = nullptr;  // [128, 128]
    const __nv_bfloat16* fuse_ln_w = nullptr;  // [256]
    const __nv_bfloat16* fuse_ln_b = nullptr;  // [256]
    const __nv_bfloat16* fuse1_w = nullptr;  // [128, 256]
    const __nv_bfloat16* fuse1_b = nullptr;  // [128]
    const __nv_bfloat16* fuse3_w = nullptr;  // [128, 128]
    const __nv_bfloat16* fuse3_b = nullptr;  // [128]
    const __nv_bfloat16* score_ln_w = nullptr;  // [128]
    const __nv_bfloat16* score_ln_b = nullptr;  // [128]
    const __nv_bfloat16* score1_w = nullptr;  // [128, 128]
    const __nv_bfloat16* score1_b = nullptr;  // [128]
    const __nv_bfloat16* score3_w = nullptr;  // [128]
    const __nv_bfloat16* score3_b = nullptr;  // [1]
    __nv_bfloat16* priv_out = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* pub_out = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* fuse_ln = nullptr;  // [M, 256] (train only)
    float* fuse_mean = nullptr;  // [M] (train only)
    float* fuse_rstd = nullptr;  // [M] (train only)
    __nv_bfloat16* fuse_h1_pre = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* fuse_h1 = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* fuse_out = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* score_ln = nullptr;  // [M, 128] (train only)
    float* score_mean = nullptr;  // [M] (train only)
    float* score_rstd = nullptr;  // [M] (train only)
    __nv_bfloat16* score_h1_pre = nullptr;  // [M, 128] (train only)
    __nv_bfloat16* score_h1 = nullptr;  // [M, 128] (train only)
    float* logits_f32 = nullptr;  // [M]
};

struct CriticFwdParams {
    const __nv_bfloat16* encoded = nullptr;  // [B, 39, 128]
    const __nv_bfloat16* critic_ln_w = nullptr;  // [256]
    const __nv_bfloat16* critic_ln_b = nullptr;  // [256]
    const __nv_bfloat16* critic1_w = nullptr;  // [128, 256]
    const __nv_bfloat16* critic1_b = nullptr;  // [128]
    const __nv_bfloat16* critic3_w = nullptr;  // [128]
    const __nv_bfloat16* critic3_b = nullptr;  // [1]
    __nv_bfloat16* critic_ln = nullptr;  // [B, 256] (train only)
    float* critic_mean = nullptr;  // [B] (train only)
    float* critic_rstd = nullptr;  // [B] (train only)
    __nv_bfloat16* critic_h1_pre = nullptr;  // [B, 128] (train only)
    __nv_bfloat16* critic_h1 = nullptr;  // [B, 128] (train only)
    float* values_f32 = nullptr;  // [B]
    int idx0 = 0;
    int idx1 = 0;
};

void prepare_scorer_mlp_kernels() noexcept;

void launch_scorer_edit_mlp_fwd_bf16(
    const ScorerEditMlpFwdParams& params,
    int cand_rows,
    bool save_train,
    cudaStream_t stream
);

void launch_critic_fwd_bf16(
    const CriticFwdParams& params,
    int batch,
    bool save_train,
    cudaStream_t stream
);

struct ScorerEditMlpBwdParams {
    const float* d_logits_f32 = nullptr;  // [M]
    const __nv_bfloat16* score_h1 = nullptr;  // [M, 128]
    const __nv_bfloat16* score_h1_pre = nullptr;  // [M, 128]
    const __nv_bfloat16* fuse_out = nullptr;  // [M, 128]
    const float* score_mean = nullptr;  // [M]
    const float* score_rstd = nullptr;  // [M]
    const __nv_bfloat16* fuse_h1_pre = nullptr;  // [M, 128]
    const __nv_bfloat16* priv_out = nullptr;  // [M, 128]
    const __nv_bfloat16* pub_out = nullptr;  // [M, 128]
    const float* fuse_mean = nullptr;  // [M]
    const float* fuse_rstd = nullptr;  // [M]
    const __nv_bfloat16* score3_w = nullptr;  // [128]
    const __nv_bfloat16* score1_w = nullptr;  // [128, 128]
    const __nv_bfloat16* score_ln_w = nullptr;  // [128]
    const __nv_bfloat16* fuse3_w = nullptr;  // [128, 128]
    const __nv_bfloat16* fuse1_w = nullptr;  // [128, 256]
    const __nv_bfloat16* fuse_ln_w = nullptr;  // [256]
    const __nv_bfloat16* edit2_w = nullptr;  // [128, 128]
    const __nv_bfloat16* desc_p2_w = nullptr;  // [128, 128]
    __nv_bfloat16* d_score1_pre_out = nullptr;  // [M, 128] (may alias score_h1_pre)
    __nv_bfloat16* d_fuse_out = nullptr;  // [M, 128] (may alias fuse_out)
    __nv_bfloat16* d_fuse1_pre_out = nullptr;  // [M, 128] (may alias fuse_h1_pre)
    __nv_bfloat16* d_priv_out = nullptr;  // [M, 128] (may alias priv_out)
    __nv_bfloat16* d_pub_out = nullptr;  // [M, 128] (may alias pub_out)
    __nv_bfloat16* d_delta_hid = nullptr;  // [M, 128]
    __nv_bfloat16* d_desc_hid = nullptr;  // [M, 128]
    float* d_score3_w = nullptr;  // [128]
    float* d_score3_b = nullptr;  // [1]
    float* d_score1_b = nullptr;  // [128]
    float* d_score_ln_w = nullptr;  // [128]
    float* d_score_ln_b = nullptr;  // [128]
    float* d_fuse3_b = nullptr;  // [128]
    float* d_fuse1_b = nullptr;  // [128]
    float* d_fuse_ln_w = nullptr;  // [256]
    float* d_fuse_ln_b = nullptr;  // [256]
    float* d_desc_p2_b = nullptr;  // [128]
};

void launch_bf16_dw_fp32(
    const __nv_bfloat16* dy_bf16,
    const __nv_bfloat16* x_bf16,
    float* dw_f32,
    int rows,
    int out_dim,
    int in_dim,
    bool accumulate,
    cudaStream_t stream
);

void launch_scorer_edit_mlp_bwd_bf16(
    const ScorerEditMlpBwdParams& params,
    int cand_rows,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
