#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace hydra3::v72 {

// Phase-2 / Rung-2 Detached 12-Step Suit-Block Autoregressive B-Net v7.2 (~4.7M params).
// Conditions on detached `enc_final [B, 39, W]` (with optional 0.2 dropout during training)
// and autoregressively models correlated hidden-tile assignments across 12 suit-rank blocks
// partitioning all 37 hidden tile faces ({0..33 standard, 34..36 red fives}) into 4 zones
// ({Opp1, Opp2, Opp3, WallBag}) with mathematically exact conservation during sampling:
//   - TileConserved: sum_z world[z, f] == col_sum[f]
//   - Exact hand_size: sum_f world[z, f] == row_sum[z]
//   - Exact 3 aka5 caps (0/1) & SameInfoset (col_sum[f] == 0 => world[z, f] == 0)

inline constexpr int kBNetBlocks = 12;
inline constexpr int kBNetZones = 4;
inline constexpr int kBNetFaces37 = 37;
inline constexpr int kBNetMaxFacesPerBlock = 4;  // block 9 (Winds) has 4 faces; all others have 3
inline constexpr int kBNetSfRank = 16;  // rank-16 Seat x Face bilinear residual logit

struct BNetV72Config {
    int enc_width = 640;  // detached actor enc_final width (640 for 54M, 384 for Fast12M)
    int width = 384;  // B-Net transformer width D_b
    int depth = 3;  // 3 causal Suit-Block transformer layers (~4.75M params)
    int heads = 6;  // head_dim = 64
    int swiglu_ff = 768;
    float cond_dropout = 0.2F;  // Phase-2 conditioning dropout during training
    float rms_eps = 1.0e-6F;
    bool enable_seat_face_res = true;  // explicit Seat x Tile-Face rank-16 residual logit
};

struct BNetV72Params {
    BNetV72Config cfg{};
    std::size_t total_numel = 0U;
    float* master_f32 = nullptr;
    __nv_bfloat16* weight_bf16 = nullptr;
    float* grad_f32 = nullptr;
    float* adam_m = nullptr;
    float* adam_v = nullptr;
    float* d_gnorm_sq4 = nullptr;
    std::uint32_t* d_nonfinite = nullptr;

    // Slice offsets into flat master_f32 / weight_bf16 / grad_f32
    std::size_t o_enc_proj = 0U;  // [D, W_enc]
    std::size_t o_ctx_proj = 0U;  // [D, 152] (148 prefix counts + 4 rem row caps)
    std::size_t o_blk_pos = 0U;  // [12, D]
    std::size_t o_ln1_g[6]{};  // [D]
    std::size_t o_wqkv[6]{};  // [3D, D]
    std::size_t o_wo[6]{};  // [D, D]
    std::size_t o_ln2_g[6]{};  // [D]
    std::size_t o_wup[6]{};  // [2F, D]
    std::size_t o_wdown[6]{};  // [D, F]
    std::size_t o_lnf_g = 0U;  // [D]
    std::size_t o_wout = 0U;  // [16, D] (4 max faces * 4 zones)
    std::size_t o_bout = 0U;  // [16]
    // Explicit Seat x Tile-Face rank-16 bilinear residual (Frontier §2 / §6.2)
    std::size_t o_sf_ws = 0U;  // [16, W_enc] seat/wall zone projection (enc tokens 35..38)
    std::size_t o_sf_wt = 0U;  // [16, W_enc] tile-face projection (enc tokens 0..33)
    std::size_t o_sf_bred = 0U;  // [8] zone x {std, red5} additive bias

    void allocate_and_init(const BNetV72Config& c, std::uint64_t seed);
    void free_all() noexcept;
    void zero_grad(cudaStream_t stream);
    void sync_bf16(cudaStream_t stream);
    void save_safetensors(const std::string& path) const;
    void load_safetensors(const std::string& path);

    BNetV72Params() = default;

    ~BNetV72Params() {
        free_all();
    }

    BNetV72Params(const BNetV72Params&) = delete;
    BNetV72Params& operator=(const BNetV72Params&) = delete;
    BNetV72Params(BNetV72Params&&) = delete;
    BNetV72Params& operator=(BNetV72Params&&) = delete;
};

struct BNetV72Workspace {
    BNetV72Config cfg{};
    int max_batch = 0;  // K worlds or B training states
    cublasHandle_t cublas = nullptr;
    void* arena = nullptr;
    std::size_t arena_bytes = 0U;

    // Pooled & projected conditioning [B, D]
    __nv_bfloat16* enc_mean_bf16 = nullptr;  // [B, W_enc]
    __nv_bfloat16* cond_bf16 = nullptr;  // [B, D]
    __nv_bfloat16* ctx_in_bf16 = nullptr;  // [B*12, 152]
    __nv_bfloat16* x_blk[7]{};  // [B*12, D] layer inputs/outputs
    __nv_bfloat16* ln1_out[6]{};
    float* ln1_rstd[6]{};
    __nv_bfloat16* qkv[6]{};  // [B*12, 3D]
    __nv_bfloat16* attn_out[6]{};  // [B*12, D]
    float* attn_probs[6]{};  // [B*H, 12, 12]
    __nv_bfloat16* x_mid[6]{};  // [B*12, D]
    __nv_bfloat16* ln2_out[6]{};
    float* ln2_rstd[6]{};
    __nv_bfloat16* ffn_gu[6]{};  // [B*12, 2F]
    __nv_bfloat16* ffn_act[6]{};  // [B*12, F]
    __nv_bfloat16* x_final = nullptr;  // [B*12, D]
    float* lnf_rstd = nullptr;  // [B*12]
    float* block_logits = nullptr;  // [B*12, 16]
    float* logits_4x37 = nullptr;  // [B, 4, 37]
    // Seat x Tile-Face bilinear residual buffers (computed once per state!)
    __nv_bfloat16* sf_zones_bf16 = nullptr;  // [B, 4, W_enc]
    __nv_bfloat16* sf_tiles_bf16 = nullptr;  // [B, 34, W_enc]
    float* sf_seat_p = nullptr;  // [B, 4, 16]
    float* sf_tile_p = nullptr;  // [B, 34, 16]
    float* sf_res_4x37 = nullptr;  // [B, 4, 37]
    float* d_sf_seat_p = nullptr;  // [B, 4, 16]
    float* d_sf_tile_p = nullptr;  // [B, 34, 16]

    // Sampling scratch [K, ...]
    float* sample_prefix = nullptr;  // [K, 148]
    float* sample_rem_row = nullptr;  // [K, 4]
    std::uint64_t* d_sample_seed = nullptr;  // [1] dynamic seed for CUDA Graph replay
    float* d_sample_inv_temp = nullptr;  // [1] dynamic 1/T for CUDA Graph replay
    __nv_bfloat16* step_ctx_bf16 = nullptr;  // [K, 152]
    __nv_bfloat16* step_tok_bf16 = nullptr;  // [K, D]
    __nv_bfloat16* kv_cache_k[6]{};  // [K, 12, D]
    __nv_bfloat16* kv_cache_v[6]{};  // [K, 12, D]
    float* step_logits16 = nullptr;  // [K, 16]

    // Cached CUDA Graph for 12-step AR world sampling (~360 kernels -> 1 launch)
    cudaStream_t capture_stream = nullptr;
    cudaGraphExec_t sample_graph_exec = nullptr;
    const void* cg_params_ptr = nullptr;
    const void* cg_enc_ptr = nullptr;
    const void* cg_rows_ptr = nullptr;
    const void* cg_cols_ptr = nullptr;
    const void* cg_forbid_ptr = nullptr;
    void* cg_worlds_ptr = nullptr;
    int cg_num_worlds = 0;
    bool cg_broadcast = false;

    // Backward scratch
    float* d_block_logits = nullptr;  // [B*12, 16]
    __nv_bfloat16* d_x_cur = nullptr;  // [B*12, D]
    __nv_bfloat16* d_tmp_d = nullptr;  // [B*12, D]
    __nv_bfloat16* d_qkv = nullptr;  // [B*12, 3D]
    __nv_bfloat16* d_ffn_gu = nullptr;  // [B*12, 2F]
    __nv_bfloat16* d_ffn_act = nullptr;  // [B*12, F]
    float* d_loss_out = nullptr;  // [2] {nll_sum, total_tiles}

    void allocate(const BNetV72Config& c, int max_b);
    void free_all() noexcept;

    BNetV72Workspace() = default;

    ~BNetV72Workspace() {
        free_all();
    }

    BNetV72Workspace(const BNetV72Workspace&) = delete;
    BNetV72Workspace& operator=(const BNetV72Workspace&) = delete;
    BNetV72Workspace(BNetV72Workspace&&) = delete;
    BNetV72Workspace& operator=(BNetV72Workspace&&) = delete;
};

struct BNetTrainBatch {
    int batch = 0;
    const __nv_bfloat16* enc_final_bf16 = nullptr;  // [B, 39, W_enc] detached
    const float* target_counts_4x37 = nullptr;  // [B, 4, 37] true hidden counts
    const float* row_sums_4 = nullptr;  // [B, 4]
    const float* col_sums_37 = nullptr;  // [B, 37]
    std::uint64_t dropout_seed = 0ULL;
    float lr = 3.0e-4F;
    float weight_decay = 1.0e-2F;
    int step_idx = 1;
};

struct BNetSampleInput {
    int num_worlds = 0;  // K worlds (can all share 1 enc_final or have K distinct states)
    bool broadcast_single_state = true;  // true => enc_final/row_sums/col_sums have batch 1!
    const __nv_bfloat16* enc_final_bf16 = nullptr;  // [1 or K, 39, W_enc]
    const float* row_sums_4 = nullptr;  // [1 or K, 4]
    const float* col_sums_37 = nullptr;  // [1 or K, 37]
    const std::uint8_t* forbid_4x37_opt = nullptr;  // optional [1 or K, 4, 37] non-zero => avoid
    float temperature = 1.0F;
    std::uint64_t rng_seed = 72000ULL;
    std::uint8_t* worlds_out_4x37 = nullptr;  // [K, 4, 37] conserved integer counts in 0..4
};

// Teacher-forced parallel 12-block training forward + backward + Cautious-AdamW step.
// Returns mean per-tile NLL on host if `sync_return_nll == true`.
float v72_bnet_train_step(
    BNetV72Params& params,
    BNetV72Workspace& ws,
    const BNetTrainBatch& batch,
    bool sync_return_nll,
    cudaStream_t stream
);

// Autoregressive 12-step Suit-Block KV-cached correlated world sampler with exact conservation.
void v72_bnet_sample_worlds(
    const BNetV72Params& params,
    BNetV72Workspace& ws,
    const BNetSampleInput& in,
    cudaStream_t stream
);

}  // namespace hydra3::v72
