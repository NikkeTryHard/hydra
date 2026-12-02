#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels {

// -----------------------------------------------------------------------------
// LayerNorm & Residual/Concat Fusions (cuda/layernorm.cu)
// -----------------------------------------------------------------------------

void launch_add_role_ln_fwd_bf16(const __nv_bfloat16 *x_proj, const __nv_bfloat16 *role_table,
                                 const __nv_bfloat16 *gamma, const __nv_bfloat16 *beta,
                                 __nv_bfloat16 *x_pre_out, __nv_bfloat16 *y_out, float *mean_out,
                                 float *rstd_out, int batch, int seq_len, int width,
                                 cudaStream_t stream);

void launch_ln_fwd_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *gamma,
                        const __nv_bfloat16 *beta, __nv_bfloat16 *y, float *mean_out,
                        float *rstd_out, int rows, int width, cudaStream_t stream);

void launch_add_ln_fwd_bf16(const __nv_bfloat16 *res, const __nv_bfloat16 *branch,
                            __nv_bfloat16 *res_out, const __nv_bfloat16 *gamma,
                            const __nv_bfloat16 *beta, __nv_bfloat16 *ln_out, float *mean_out,
                            float *rstd_out, int rows, int width, cudaStream_t stream,
                            const __nv_bfloat16 *branch_bias = nullptr);

void launch_cat2_ln_fwd_bf16(const __nv_bfloat16 *left, const __nv_bfloat16 *right,
                             const __nv_bfloat16 *gamma, const __nv_bfloat16 *beta,
                             __nv_bfloat16 *y, float *mean_out, float *rstd_out, int rows,
                             int half_width, cudaStream_t stream);

void launch_gather_pair_bf16(const __nv_bfloat16 *encoded, __nv_bfloat16 *pair_out, int batch,
                             int seq_len, int idx0, int idx1, int width, cudaStream_t stream);

void launch_gather_pair_ln_fwd_bf16(const __nv_bfloat16 *encoded, const __nv_bfloat16 *gamma,
                                    const __nv_bfloat16 *beta, __nv_bfloat16 *y, float *mean_out,
                                    float *rstd_out, int batch, int seq_len, int idx0, int idx1,
                                    int width, cudaStream_t stream);

// Exact FP32 counterparts for parity & Phase 3 finite-difference gradcheck.
void launch_add_role_ln_fwd_fp32(const float *x_proj, const float *role_table, const float *gamma,
                                 const float *beta, float *x_pre_out, float *y_out, float *mean_out,
                                 float *rstd_out, int batch, int seq_len, int width,
                                 cudaStream_t stream);

void launch_ln_fwd_fp32(const float *x, const float *gamma, const float *beta, float *y,
                        float *mean_out, float *rstd_out, int rows, int width, cudaStream_t stream);

void launch_add_ln_fwd_fp32(const float *res, const float *branch, float *res_out,
                            const float *gamma, const float *beta, float *ln_out, float *mean_out,
                            float *rstd_out, int rows, int width, cudaStream_t stream);

void launch_cat2_ln_fwd_fp32(const float *left, const float *right, const float *gamma,
                             const float *beta, float *y, float *mean_out, float *rstd_out,
                             int rows, int half_width, cudaStream_t stream);

void launch_gather_pair_fp32(const float *encoded, float *pair_out, int batch, int seq_len,
                             int idx0, int idx1, int width, cudaStream_t stream);

void launch_gather_pair_ln_fwd_fp32(const float *encoded, const float *gamma, const float *beta,
                                    float *y, float *mean_out, float *rstd_out, int batch,
                                    int seq_len, int idx0, int idx1, int width,
                                    cudaStream_t stream);

void launch_fp32_to_bf16(const float *src, __nv_bfloat16 *dst, std::size_t n, cudaStream_t stream);
void launch_bf16_to_fp32(const __nv_bfloat16 *src, float *dst, std::size_t n, cudaStream_t stream);
void launch_bf16_add_to_fp32(const __nv_bfloat16 *src, float *dst, std::size_t n,
                             cudaStream_t stream);

// Fast warp-per-row [M, D] @ [D] + bias[0] -> float[M] for score.3 and critic.3 (avoids N=1 cuBLASLt).
void launch_dot1_bias_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                           const __nv_bfloat16 *bias, float *out_f32, int rows, int width,
                           cudaStream_t stream);

void launch_dot1_bias_fp32(const float *x, const float *w, const float *bias, float *out_f32,
                           int rows, int width, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Pure-CUDA Tensor Core Attention (cuda/attn.cu)
// -----------------------------------------------------------------------------

// Consumes interleaved QKV [B, S, 3, H, D_head] directly (zero transpose launches!)
// and writes attended output O [B, S, H, D_head] (= [B, S, D]) + optional LSE [B, H, S].
void launch_attn_fwd_qkv_bf16(const __nv_bfloat16 *qkv, __nv_bfloat16 *out, float *lse_out,
                              int batch, int seq_len, int heads, int head_dim, cudaStream_t stream,
                              const __nv_bfloat16 *qkv_bias = nullptr);

// Selected-query last-layer attention: reads Q at `query_idx[b, 0..sq-1]` and all
// SKV=39 keys/values from QKV [B, 39, 3, H, D_head], writes O [B, sq, D].
void launch_attn_fwd_qkv_selected_bf16(const __nv_bfloat16 *qkv, const std::uint8_t *query_idx,
                                       __nv_bfloat16 *out, int batch, int sq, int skv, int heads,
                                       int head_dim, cudaStream_t stream);

void launch_attn_fwd_qkv_fp32(const float *qkv, float *out, float *lse_out, int batch, int seq_len,
                              int heads, int head_dim, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Factored Descriptor + Sparse Edit Scorer (cuda/scorer_edit.cu)
// -----------------------------------------------------------------------------

// Assemble [39, D] role table from suit[3,D], rank[9,D], honor[7,D], seat[4,D], match[D].
void launch_build_role_table_bf16(const __nv_bfloat16 *suit, const __nv_bfloat16 *rank,
                                  const __nv_bfloat16 *honor, const __nv_bfloat16 *seat,
                                  const __nv_bfloat16 *match, __nv_bfloat16 *role_out, int width,
                                  cudaStream_t stream);

void launch_build_role_table_fp32(const float *suit, const float *rank, const float *honor,
                                  const float *seat, const float *match, float *role_out, int width,
                                  cudaStream_t stream);

// Pack sliced descriptor & edit weights into contiguous aligned buffers for Tensor Core GEMMs.
struct PackedScorerWeightsBf16 {
    __nv_bfloat16 *w_tile_all = nullptr;     // [3*D, D] (edit) or [2*D, D] (plain)
    __nv_bfloat16 *w_seat = nullptr;         // [D, D]
    __nv_bfloat16 *w_global = nullptr;       // [D, 2*D] = [w_match, w_actor]
    __nv_bfloat16 *w_kind = nullptr;         // [D, D]
    __nv_bfloat16 *w_scal_t = nullptr;       // [14, D] transposed for coalesced col reads
    __nv_bfloat16 *kind_table = nullptr;     // [13, D] = kind.weight @ w_kind^T
    __nv_bfloat16 *null_seat_proj = nullptr; // [D] = null_seat @ w_seat^T
    __nv_bfloat16 *null_prim = nullptr;      // [D] = null_tile @ w_prim^T
    __nv_bfloat16 *w_count = nullptr;        // [D] = 0.25 * edit0[:, D]
    __nv_bfloat16 *w_red = nullptr;          // [D] = edit0[:, D+1]
};

struct PackedScorerWeightsFp32 {
    float *w_tile_all = nullptr;
    float *w_seat = nullptr;
    float *w_global = nullptr;
    float *w_kind = nullptr;
    float *w_scal_t = nullptr;
    float *kind_table = nullptr;
    float *null_seat_proj = nullptr;
    float *null_prim = nullptr;
    float *w_count = nullptr;
    float *w_red = nullptr;
};

void launch_pack_scorer_weights_bf16(const __nv_bfloat16 *desc_w0, const __nv_bfloat16 *kind_w,
                                     const __nv_bfloat16 *null_seat, const __nv_bfloat16 *null_tile,
                                     const __nv_bfloat16 *edit_w0, bool is_edit, int width,
                                     const PackedScorerWeightsBf16 &out, cudaStream_t stream);

void launch_pack_scorer_weights_fp32(const float *desc_w0, const float *kind_w,
                                     const float *null_seat, const float *null_tile,
                                     const float *edit_w0, bool is_edit, int width,
                                     const PackedScorerWeightsFp32 &out, cudaStream_t stream);

// Gather tile slices encoded[:, :34, :] and seat slices encoded[:, 34:38, :] contiguously.
void launch_extract_tiles_and_seats_bf16(const __nv_bfloat16 *encoded, __nv_bfloat16 *tiles_out,
                                         __nv_bfloat16 *seats_out, int batch, int width,
                                         cudaStream_t stream);

void launch_extract_tiles_and_seats_fp32(const float *encoded, float *tiles_out, float *seats_out,
                                         int batch, int width, cudaStream_t stream);

// Fused ragged descriptor + sparse unique-first private edit forward pass (grid=(B,), block=(D,)).
// Reads own_count = tokens[b, f, 0] and own_red = tokens[b, f, 1] directly.
void launch_fused_desc_edit_fwd_bf16(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const __nv_bfloat16 *tokens_bf16, const __nv_bfloat16 *kind_table,
        const __nv_bfloat16 *seat_proj, const __nv_bfloat16 *null_seat_proj,
        const __nv_bfloat16 *tile_all, const __nv_bfloat16 *null_prim,
        const __nv_bfloat16 *global_term, const __nv_bfloat16 *w_scal_t,
        const __nv_bfloat16 *w_count, const __nv_bfloat16 *w_red, const __nv_bfloat16 *b_edit,
        __nv_bfloat16 *desc_pre_out, __nv_bfloat16 *desc_hidden_out,
        __nv_bfloat16 *delta_hidden_out, bool is_edit, int batch, int width, cudaStream_t stream);

void launch_fused_desc_edit_fwd_fp32(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const float *tokens_fp32, const float *kind_table, const float *seat_proj,
        const float *null_seat_proj, const float *tile_all, const float *null_prim,
        const float *global_term, const float *w_scal_t, const float *w_count, const float *w_red,
        const float *b_edit, float *desc_pre_out, float *desc_hidden_out, float *delta_hidden_out,
        bool is_edit, int batch, int width, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Ragged Rollout Sampling / Argmax, Archive Append & Eval Partitioning (cuda/loss_opt.cu)
// -----------------------------------------------------------------------------

// Resets fixed-address per-turn staging cursors and zeros legal_count[0..games-1].
void launch_reset_turn_stage(std::uint32_t *d_turn_dec, std::uint32_t *d_turn_act,
                             std::uint32_t *d_turn_active, std::uint8_t *turn_legal_count,
                             int games, cudaStream_t stream);

// Samples (greedy=false) or takes argmax (greedy=true) over ragged FP32 logits for all
// active games in a turn, writing external action IDs and optional per-turn behavior metadata.
// Reads RNG seed from device pointer `d_rng_seed` when non-null (avoids graph recapture).
void launch_ragged_sample_or_argmax_f32(
        const float *logits_f32, const float *values_f32, const std::int8_t *desc_i8,
        const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const std::int32_t *turn_dec_map, std::int32_t *out_ext_actions,
        std::uint8_t *out_chosen_idx, float *out_old_logp, float *out_old_value,
        const std::uint64_t *d_rng_seed, std::uint32_t *d_step_counter, bool greedy, int games,
        cudaStream_t stream);

// Coalesced GPU-to-GPU append of one turn's active staging records into the full EpisodeArchive.
struct TurnStageViews {
    const std::uint16_t *tokens = nullptr;
    const std::int8_t *desc_i8 = nullptr;
    const std::uint32_t *offsets = nullptr;
    const std::uint8_t *legal_count = nullptr;
    const std::uint16_t *slot = nullptr;
    const std::uint8_t *seat = nullptr;
    const std::uint8_t *round_id = nullptr;
    const std::uint8_t *step_flags = nullptr;
    const std::uint8_t *max_readout = nullptr;
    const std::uint8_t *chosen_idx = nullptr;
    const float *old_logp = nullptr;
    const float *old_value = nullptr;
    const std::uint32_t *d_dec_count = nullptr;
    const std::uint32_t *d_act_count = nullptr;
};

struct EpisodeAppendViews {
    std::uint16_t *tokens = nullptr;
    std::int8_t *desc_i8 = nullptr;
    std::uint32_t *offsets = nullptr;
    std::uint8_t *legal_count = nullptr;
    std::uint16_t *slot = nullptr;
    std::uint8_t *seat = nullptr;
    std::uint8_t *round_id = nullptr;
    std::uint8_t *step_flags = nullptr;
    std::uint8_t *max_readout = nullptr;
    std::uint8_t *chosen_idx = nullptr;
    float *old_logp = nullptr;
    float *old_value = nullptr;
    std::uint32_t *d_dec_cursor = nullptr;
    std::uint32_t *d_act_cursor = nullptr;
    std::uint32_t *d_scratch_bases = nullptr; // 2 u32 device scratch for [dec_base, act_base]
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
};

void launch_append_turn_to_archive(const TurnStageViews &src, const EpisodeAppendViews &dst,
                                   int max_games, int max_turn_acts, cudaStream_t stream);

// GPU Paired Evaluation helpers: split active turn decisions by focal seat (seat == (slot & 3)).
void launch_eval_partition_turn(const std::uint16_t *turn_slot, const std::uint8_t *turn_seat,
                                const std::uint8_t *turn_legal, const std::uint32_t *d_turn_dec,
                                std::int32_t *cand_dec_ids, std::uint32_t *cand_offsets,
                                std::uint8_t *cand_legal, std::uint32_t *d_cand_counts,
                                std::int32_t *ref_dec_ids, std::uint32_t *ref_offsets,
                                std::uint8_t *ref_legal, std::uint32_t *d_ref_counts,
                                int max_games, cudaStream_t stream);

void launch_eval_gather_subset(const std::uint16_t *turn_tokens, const std::int8_t *turn_desc_i8,
                               const std::uint32_t *turn_offsets, const std::int32_t *sub_dec_ids,
                               const std::uint32_t *sub_offsets, const std::uint8_t *sub_legal,
                               std::uint16_t *sub_tokens, std::int8_t *sub_desc_i8, int sub_n,
                               cudaStream_t stream);

void launch_eval_argmax_scatter(const float *sub_logits, const std::int8_t *sub_desc_i8,
                                const std::int32_t *sub_dec_ids, const std::uint32_t *sub_offsets,
                                const std::uint8_t *sub_legal, const std::uint16_t *turn_slot,
                                std::int32_t *out_ext_actions, int sub_n, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Phase 3 Backward Kernels: LN, dGELU, BiasGrad, Dot1, Attention, Scorer
// -----------------------------------------------------------------------------

// Fast zero-reduction LayerNorm recompute using saved FP32 mean/rstd (16B uint4 loads/stores).
void launch_ln_apply_stats_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *gamma,
                                const __nv_bfloat16 *beta, const float *mean, const float *rstd,
                                __nv_bfloat16 *y, int rows, int width, cudaStream_t stream);

// Block-reduced LayerNorm backward (32 rows/CTA -> 1 atomicAdd/col/CTA, zero spill!).
// If add_dx == true, accumulates dx += grad_x; otherwise overwrites dx.
// If dx_bias_grad_f32 != nullptr, fuses sum_rows(dx_final) into dx_bias_grad_f32 for zero extra DRAM!
void launch_ln_bwd_bf16(const __nv_bfloat16 *dy, const __nv_bfloat16 *x,
                        const __nv_bfloat16 *gamma, const float *mean, const float *rstd,
                        __nv_bfloat16 *dx, float *dgamma_f32, float *dbeta_f32, int rows,
                        int width, bool add_dx, cudaStream_t stream,
                        float *dx_bias_grad_f32 = nullptr);

void launch_ln_bwd_fp32(const float *dy, const float *x, const float *gamma, const float *mean,
                        const float *rstd, float *dx, float *dgamma_f32, float *dbeta_f32,
                        int rows, int width, bool add_dx, cudaStream_t stream);

// Backward of LN(cat(left, right)) -> splits dx directly into d_left and d_right.
void launch_cat2_ln_bwd_bf16(const __nv_bfloat16 *dy, const __nv_bfloat16 *left,
                             const __nv_bfloat16 *right, const __nv_bfloat16 *gamma,
                             const float *mean, const float *rstd, __nv_bfloat16 *d_left,
                             __nv_bfloat16 *d_right, float *dgamma_f32, float *dbeta_f32, int rows,
                             int half_width, cudaStream_t stream);

void launch_cat2_ln_bwd_fp32(const float *dy, const float *left, const float *right,
                             const float *gamma, const float *mean, const float *rstd,
                             float *d_left, float *d_right, float *dgamma_f32, float *dbeta_f32,
                             int rows, int half_width, cudaStream_t stream);

// Backward of LN(cat(encoded[:, idx0], encoded[:, idx1])) -> accumulates into d_encoded!
void launch_gather_pair_ln_bwd_bf16(const __nv_bfloat16 *dy, const __nv_bfloat16 *encoded,
                                    const __nv_bfloat16 *gamma, const float *mean,
                                    const float *rstd, __nv_bfloat16 *d_encoded, float *dgamma_f32,
                                    float *dbeta_f32, int batch, int seq_len, int idx0, int idx1,
                                    int width, bool add_to_d_encoded, cudaStream_t stream);

void launch_gather_pair_ln_bwd_fp32(const float *dy, const float *encoded, const float *gamma,
                                    const float *mean, const float *rstd, float *d_encoded,
                                    float *dgamma_f32, float *dbeta_f32, int batch, int seq_len,
                                    int idx0, int idx1, int width, bool add_to_d_encoded,
                                    cudaStream_t stream);

// Reduce d_x_pre[B, 39, D] over batch into d_suit[3,D], d_rank[9,D], d_honor[7,D], d_seat[4,D], d_match[D].
void launch_role_table_bwd_bf16(const __nv_bfloat16 *d_x_pre, float *d_suit, float *d_rank,
                                float *d_honor, float *d_seat, float *d_match, int batch,
                                int width, cudaStream_t stream);

void launch_role_table_bwd_fp32(const float *d_x_pre, float *d_suit, float *d_rank, float *d_honor,
                                float *d_seat, float *d_match, int batch, int width,
                                cudaStream_t stream);

// Custom fused exact-erf dGELU + block-reduced bias_grad (replaces slow cuBLASLt DGELU_BGRAD).
void launch_dgelu_bgrad_bf16(const __nv_bfloat16 *dy, const __nv_bfloat16 *pre_gelu,
                             __nv_bfloat16 *dz, float *dbias_f32, int rows, int width,
                             cudaStream_t stream);

void launch_dgelu_bgrad_fp32(const float *dy, const float *pre_gelu, float *dz, float *dbias_f32,
                             int rows, int width, cudaStream_t stream);

// Block-reduced bias gradient for plain Linear + bias layers.
void launch_bias_grad_bf16(const __nv_bfloat16 *dy, float *dbias_f32, int rows, int width,
                           cudaStream_t stream);

void launch_bias_grad_fp32(const float *dy, float *dbias_f32, int rows, int width,
                           cudaStream_t stream);

// Backward of dot1_bias: y[m] = dot(x[m], w) + b[0] -> dx[m, d], dw_f32[d], db_f32[0].
void launch_dot1_bias_bwd_bf16(const float *dy_f32, const __nv_bfloat16 *x,
                               const __nv_bfloat16 *w, __nv_bfloat16 *dx, float *dw_f32,
                               float *db_f32, int rows, int width, cudaStream_t stream);

void launch_dot1_bias_bwd_fp32(const float *dy_f32, const float *x, const float *w, float *dx,
                               float *dw_f32, float *db_f32, int rows, int width,
                               cudaStream_t stream);

// Single-kernel atomic-free attention backward (recomputes P and rowdot=sum(P*dP) without O).
// If dqkv_bias_grad_f32 != nullptr, fuses sum_{b,s}(dQ, dK, dV) into dqkv_bias_grad_f32[3*W]!
void launch_attn_bwd_qkv_bf16(const __nv_bfloat16 *qkv, const __nv_bfloat16 *dout,
                              const float *lse, __nv_bfloat16 *dqkv, int batch, int seq_len,
                              int heads, int head_dim, cudaStream_t stream,
                              float *dqkv_bias_grad_f32 = nullptr,
                              const __nv_bfloat16 *qkv_bias = nullptr);

void launch_attn_bwd_qkv_fp32(const float *qkv, const float *dout, const float *lse, float *dqkv,
                              int batch, int seq_len, int heads, int head_dim, cudaStream_t stream);

// Fused ragged descriptor + sparse unique-first private edit backward pass.
// Zero-inits block-exclusive d_tile_all[b], d_seat_proj[b], d_global_term[b] (zero atomics!)
// and accumulates shared grads via direct fast FP32 atomicAdd.
struct PackedScorerGradsF32 {
    float *d_w_tile_all = nullptr;     // [3*D, D] (or [2*D, D])
    float *d_w_seat = nullptr;         // [D, D]
    float *d_w_global = nullptr;       // [D, 2*D]
    float *d_kind_table = nullptr;     // [13, D]
    float *d_null_seat_proj = nullptr; // [D]
    float *d_null_prim = nullptr;      // [D]
    float *d_w_scal_t = nullptr;       // [14, D]
    float *d_w_count = nullptr;        // [D]
    float *d_w_red = nullptr;          // [D]
    float *d_b_edit = nullptr;         // [D]
};

void launch_fused_desc_edit_bwd_bf16(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const __nv_bfloat16 *tokens_bf16, const __nv_bfloat16 *tile_all,
        const __nv_bfloat16 *w_count, const __nv_bfloat16 *w_red, const __nv_bfloat16 *b_edit,
        const __nv_bfloat16 *desc_pre, const __nv_bfloat16 *d_desc_hidden,
        const __nv_bfloat16 *d_delta_hidden, __nv_bfloat16 *d_tile_all, __nv_bfloat16 *d_seat_proj,
        __nv_bfloat16 *d_global_term, const PackedScorerGradsF32 &shared_grads, bool is_edit,
        int batch, int width, cudaStream_t stream);

void launch_fused_desc_edit_bwd_fp32(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const float *tokens_fp32, const float *tile_all, const float *w_count, const float *w_red,
        const float *b_edit, const float *desc_pre, const float *d_desc_hidden,
        const float *d_delta_hidden, float *d_tile_all, float *d_seat_proj, float *d_global_term,
        const PackedScorerGradsF32 &shared_grads, bool is_edit, int batch, int width,
        cudaStream_t stream);

// Scatter d_tiles[B,34,D] + d_seats[B,4,D] + d_global_in[B,2,D] back into d_encoded[B,39,D] (add!).
void launch_scatter_scorer_d_encoded_bf16(const __nv_bfloat16 *d_tiles,
                                          const __nv_bfloat16 *d_seats,
                                          const __nv_bfloat16 *d_global_in,
                                          __nv_bfloat16 *d_encoded, int batch, int width,
                                          cudaStream_t stream);

void launch_scatter_scorer_d_encoded_fp32(const float *d_tiles, const float *d_seats,
                                          const float *d_global_in, float *d_encoded, int batch,
                                          int width, cudaStream_t stream);

// Unpack factored scorer weight grads & backprop kind_table/null_seat_proj/null_prim into param grads.
// Reads w_kind/w_seat/w_prim directly from fp32 desc_w0 so it stays fresh across in-graph AdamW steps!
void launch_unpack_scorer_grads_f32(
        const PackedScorerGradsF32 &g, const float *desc_w0_f32, const float *kind_w_f32,
        const float *null_seat_f32, const float *null_tile_f32, float *grad_desc_w0,
        float *grad_kind_w, float *grad_null_seat, float *grad_null_tile, float *grad_edit_w0,
        float *grad_edit_b0, bool is_edit, int width, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Phase 3 Loss, Minibatch Gather & 2-Kernel Zero-Sync GradNorm + Vec4 AdamW
// -----------------------------------------------------------------------------

// Fused ragged PPO or BC loss + exact d_logits / d_value + 6-float device metrics:
// metrics = [total_loss, policy_sum, entropy_sum, value_sum, kl_sum, clip_hits].
void launch_ppo_or_bc_loss_bwd(
        const float *logits_f32, const float *value_f32, const std::uint32_t *offsets,
        const std::uint8_t *legal_count, const std::uint8_t *chosen_idx, const float *target,
        const float *old_logp, const float *old_value, float *d_logits_f32, float *d_value_f32,
        float *d_metrics6, std::uint32_t *d_actor_rows, int batch, int total_cand_rows,
        bool bc_mode, float ppo_clip, float value_coef, float entropy_coef, cudaStream_t stream);

// Gather one shuffled minibatch of `batch` decisions from an EpisodeArchive into a contiguous
// fixed-capacity training batch buffer (in-graph!).
struct ArchiveGatherSrc {
    const std::uint16_t *tokens = nullptr;
    const std::int8_t *desc_i8 = nullptr;
    const std::uint32_t *offsets = nullptr;
    const std::uint8_t *legal_count = nullptr;
    const std::uint8_t *chosen_idx = nullptr;
    const float *target = nullptr;
    const float *old_logp = nullptr;
    const float *old_value = nullptr;
};

struct MinibatchDst {
    std::uint16_t *tokens = nullptr;
    std::int8_t *desc_i8 = nullptr;
    std::uint32_t *offsets = nullptr;
    std::uint8_t *legal_count = nullptr;
    std::uint8_t *chosen_idx = nullptr;
    float *target = nullptr;
    float *old_logp = nullptr;
    float *old_value = nullptr;
    std::uint32_t *d_total_cands = nullptr; // 1 u32 counter
};

void launch_gather_minibatch_bf16(const ArchiveGatherSrc &src, const std::uint32_t *mb_indices,
                                  const MinibatchDst &dst, int batch, int cand_cap,
                                  cudaStream_t stream,
                                  const std::uint32_t *d_mb_cursor = nullptr);

// Scatter per-seat terminal credit `2.5f - rank` from game ranks [G*4] into decision targets [D].
void launch_fill_terminal_targets_f32(const std::uint16_t *d_slot, const std::uint8_t *d_seat,
                                      const std::uint8_t *d_ranks4, float *d_target, int num_dec,
                                      cudaStream_t stream);

// Accumulate per-minibatch metrics6 + actor_rows into epoch totals on device (zero host sync),
// and optionally increment `*d_mb_cursor` in-graph so consecutive graph replays need zero D2D copy.
void launch_accum_epoch_metrics(const float *d_mb_metrics6, const std::uint32_t *d_mb_actor_rows,
                                float *d_epoch_metrics6, std::uint64_t *d_epoch_actor_rows,
                                cudaStream_t stream, std::uint32_t *d_mb_cursor = nullptr);

// 2-kernel zero-sync Global GradNorm + Vec4 Decoupled AdamW + BF16 compute copy sync.
// `d_sum_sq` & `d_step_nonfinite` are reset each step; `d_epoch_nonfinite` accumulates skips.
// `d_step_t` is a 1-u32 device step counter incremented in-graph on each valid step.
void launch_gradnorm_and_adamw_vec4(float *fp32_master, float *adam_m, float *adam_v,
                                    const float *grad_fp32, __nv_bfloat16 *bf16_compute,
                                    std::size_t padded_numel, float lr, float beta1, float beta2,
                                    float eps, float weight_decay, float max_grad_norm,
                                    float *d_sum_sq, std::uint32_t *d_step_nonfinite,
                                    std::uint32_t *d_epoch_nonfinite, std::uint32_t *d_step_t,
                                    cudaStream_t stream);

} // namespace hydra3::kernels
