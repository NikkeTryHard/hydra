#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/v71/config.hpp"

namespace hydra3::v71 {

struct V71ParamSpec {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t offset_elems = 0U;
    std::size_t numel = 0U;
    LrGroup lr_group = LrGroup::Encoder;
    bool apply_wd = false;
    bool is_2d_muon = false;
    std::uint8_t wd_mode = 0U;  // 0=none, 1=decay toward 0.0, 2=L2-Init decay toward 1.0 (norms)
};

struct V71BlockParamIds {
    int norm_attn = -1;
    int qgkv_w = -1;
    int q_norm = -1;
    int k_norm = -1;
    int attn_out_w = -1;
    int post_attn_norm = -1;
    int norm_ff = -1;
    int ff0_w = -1;
    int ff0_b = -1;
    int ff2_w = -1;
    int post_ff_norm = -1;
};

struct V71ParamIds {
    int feat_w = -1;
    int feat_b = -1;
    int roles = -1;
    int stem_norm = -1;
    std::vector<V71BlockParamIds> blocks;
    int attnres_q = -1;  // [2*D + 1, W]
    int final_norm = -1;

    // Cleaned Edit Scorer (no edit2_b, no score3_b, no null_seat)
    int kind_emb = -1;
    int null_tile = -1;
    int edit0_w = -1;
    int edit0_b = -1;
    int edit2_w = -1;
    int desc_w = -1;
    int desc_b = -1;
    int score1_w = -1;
    int score1_b = -1;
    int score3_w = -1;

    // PMA-4 + SimBaV2 + 4-class + 21-bin HL-Gauss Critic
    int pma_q = -1;
    int pma_k_w = -1;
    int pma_v_w = -1;
    int pma_out_w = -1;
    int pma_out_b = -1;
    int simba_w1 = -1;
    int simba_w2 = -1;
    int simba_alpha = -1;
    int critic_4c_w = -1;
    int critic_4c_b = -1;
    int critic_hl_w = -1;
    int critic_hl_b = -1;

    // Optional C1 Separate Privileged Critic
    int priv_proj_w = -1;
    int priv_delta_w = -1;

    // Optional Separate-Bilinear Belief Heads (B1, B2a, B2b, B3)
    int b1_tile_w = -1;
    int b1_seat_w = -1;
    int b1_bias = -1;
    int b2a_w = -1;
    int b2a_b = -1;
    int b2b_tile_w = -1;
    int b2b_seat_w = -1;
    int b2b_bias = -1;
    int b3_in_w = -1;
    int b3_in_b = -1;
    int b3_hl_w = -1;
    int b3_hl_b = -1;
    int b3_cls_w = -1;
    int b3_cls_b = -1;
};

class V71PolicyParams {
public:
    explicit V71PolicyParams(V71ModelConfig cfg, PrecisionMode precision = PrecisionMode::Fp32);

    [[nodiscard]] const V71ModelConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] PrecisionMode precision() const noexcept {
        return precision_;
    }

    [[nodiscard]] const V71ParamIds& ids() const noexcept {
        return ids_;
    }

    [[nodiscard]] const std::vector<V71ParamSpec>& specs() const noexcept {
        return specs_;
    }

    [[nodiscard]] std::size_t total_numel() const noexcept {
        return total_numel_;
    }

    [[nodiscard]] std::size_t bf16_arena_bytes() const noexcept {
        return bf16_arena_.bytes();
    }

    [[nodiscard]] float* f32_base() noexcept {
        return d_f32_;
    }

    [[nodiscard]] const float* f32_base() const noexcept {
        return d_f32_;
    }

    [[nodiscard]] __nv_bfloat16* bf16_base() noexcept {
        return d_bf16_;
    }

    [[nodiscard]] const __nv_bfloat16* bf16_base() const noexcept {
        return d_bf16_;
    }

    [[nodiscard]] float* f32_ptr(int id) noexcept {
        return d_f32_ + specs_[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] const float* f32_ptr(int id) const noexcept {
        return d_f32_ + specs_[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] __nv_bfloat16* bf16_ptr(int id) noexcept {
        return (d_bf16_ != nullptr) ? (d_bf16_ + specs_[static_cast<std::size_t>(id)].offset_elems)
                                    : nullptr;
    }

    [[nodiscard]] const __nv_bfloat16* bf16_ptr(int id) const noexcept {
        return (d_bf16_ != nullptr) ? (d_bf16_ + specs_[static_cast<std::size_t>(id)].offset_elems)
                                    : nullptr;
    }

    [[nodiscard]] const std::uint8_t* apply_wd_mask() const noexcept {
        return d_apply_wd_;
    }

    [[nodiscard]] const std::uint8_t* lr_group_id() const noexcept {
        return d_lr_group_;
    }

    void init_seeded(std::uint64_t seed, cudaStream_t stream = nullptr);
    void sync_bf16_from_f32(
        bool stochastic_round = false,
        std::uint64_t sr_seed = 0ULL,
        std::uint32_t step = 0U,
        cudaStream_t stream = nullptr
    );
    void copy_f32_to_host(std::vector<float>& dst, cudaStream_t stream = nullptr) const;
    void copy_f32_from_host(const std::vector<float>& src, cudaStream_t stream = nullptr);

private:
    V71ModelConfig cfg_{};
    PrecisionMode precision_ = PrecisionMode::Fp32;
    V71ParamIds ids_{};
    std::vector<V71ParamSpec> specs_;
    std::size_t total_numel_ = 0U;
    GpuArena f32_arena_;
    GpuArena bf16_arena_;  // 0 bytes when precision != Bf16Sr!
    GpuArena meta_arena_;
    float* d_f32_ = nullptr;
    __nv_bfloat16* d_bf16_ = nullptr;
    std::uint8_t* d_apply_wd_ = nullptr;
    std::uint8_t* d_lr_group_ = nullptr;
};

struct V71ForwardWorkspace {
    V71ModelConfig cfg{};
    PrecisionMode precision = PrecisionMode::Fp32;
    int max_batch = 0;
    int max_cands = 0;
    bool prefer_bf16_vbank_inference = false;
    GpuArena f32_arena;
    GpuArena bf16_arena;  // 0 bytes when precision != Bf16Sr!

    // Pure-FP32 state/norms/residuals/attention/scorer/critic buffers:
    float* v_bank = nullptr;  // [2*D + 1, B*T, W]
    float* x_norm = nullptr;  // [B*T, W]
    float* rstd_tmp = nullptr;  // [B*T]
    float* qgkv = nullptr;  // [B*T, 4W]
    float* q_norm = nullptr;  // [B*T, W]
    float* k_norm = nullptr;  // [B*T, W]
    float* q_rstd = nullptr;  // [B*T, H]
    float* k_rstd = nullptr;  // [B*T, H]
    float* attn_gated = nullptr;  // [B*T, W]
    float* sub_out = nullptr;  // [B*T, W]
    float* ff_pre = nullptr;  // [B*T, F]
    float* ff_act = nullptr;  // [B*T, F]
    float* enc_final = nullptr;  // [B*T, W]

    // Scorer scratch
    float* edit_in = nullptr;  // [max_cands, 6W]
    float* edit_h = nullptr;  // [max_cands, W]
    float* edit_out = nullptr;  // [max_cands, W]
    float* desc_in = nullptr;  // [max_cands, 4W]
    float* desc_out = nullptr;  // [max_cands, W]
    float* score_n0 = nullptr;  // [max_cands, W]
    float* score_h1 = nullptr;  // [max_cands, W]
    float* score_rstd = nullptr;  // [max_cands]
    float* z_raw = nullptr;  // [max_cands]

    // PMA-4 + SimBaV2 critic scratch
    float* pma_k = nullptr;  // [B*T, W]
    float* pma_v = nullptr;  // [B*T, W]
    float* pma_pool = nullptr;  // [B, ps*W]
    float* critic_h0 = nullptr;  // [B, W]
    float* critic_h1 = nullptr;  // [B, W]
    float* critic_res = nullptr;  // [B, W]
    float* critic_out = nullptr;  // [B, W]
    float* priv_proj_out = nullptr;  // [B, W] (when is_priv_critic)

    // Optional BF16 scratch for Bf16Sr GEMM inputs (nullptr in Fp32/Tf32!)
    __nv_bfloat16* bf16_act_a = nullptr;
    __nv_bfloat16* bf16_act_b = nullptr;
    __nv_bfloat16* v_bank_bf16 = nullptr;  // [2*D + 1, B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* qgkv_bf16 = nullptr;  // [B*T, 4W] (G4 Bf16Sr only)
    __nv_bfloat16* q_norm_bf16 = nullptr;  // [B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* k_norm_bf16 = nullptr;  // [B*T, W] (G4 Bf16Sr only)
    __nv_bfloat16* act_bf16_out = nullptr;  // [B*T, max(W, F)] (G4 Bf16Sr only)

    V71ForwardWorkspace(
        V71ModelConfig cfg_in,
        int max_batch_in,
        int max_cands_in,
        PrecisionMode precision_in = PrecisionMode::Fp32,
        bool prefer_bf16_vbank_inference_in = false
    );

    [[nodiscard]] std::size_t bf16_arena_bytes() const noexcept {
        return bf16_arena.bytes();
    }
};

struct V71ForwardInputs {
    const float* tokens_f32 = nullptr;  // [B, 39, token_width]
    const std::int8_t* desc_i8 = nullptr;  // [cand_cap, 16] (nullptr if is_priv_critic)
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const float* priv_feats_f32 = nullptr;  // optional [B, priv_feat_dim]
    int batch = 0;
    int total_cands = 0;
    int cand_cap = 0;
    bool run_value_hl = true;
    bool run_belief_b12 = true;
    bool run_belief_b3 = true;
    // Optional active-row critic compaction (Hopper DF5b under --critic-subsample-kyoku):
    // crit_active_idx[0..crit_batch_cap-1] holds source batch indices in [0, batch) or 0xFFFFU pad.
    const std::uint16_t* crit_active_idx = nullptr;
    int crit_active_count = 0;
    int crit_batch_cap = 0;  // 0 => uncompacted full batch
    bool expect_backward = true;
    bool run_critic = true;
};

struct V71ForwardOutputs {
    float* logits_out = nullptr;  // [cand_cap] (nullptr if is_priv_critic)
    float* value_4c_out = nullptr;  // [B, 4]
    float* value_hl_out = nullptr;  // [B, 21] optional
    float* enc_final_out = nullptr;  // [B, 39, W] optional
    float* b1_logits_out = nullptr;  // [B, 34, 4] optional (enable_belief_heads)
    float* b2a_logits_out = nullptr;  // [B, 3] optional (enable_belief_heads)
    float* b2b_logits_out = nullptr;  // [B, 3, 34] optional (enable_belief_heads)
};

class V71PolicyRunner {
public:
    explicit V71PolicyRunner(
        std::size_t cublas_ws_bytes = 32U * 1024U * 1024U,
        bool allow_inplace_reduction = false
    );

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

    void forward(
        const V71PolicyParams& params,
        V71ForwardWorkspace& ws,
        const V71ForwardInputs& in,
        const V71ForwardOutputs& out,
        cudaStream_t stream = nullptr
    );

private:
    CublasLtContext cublas_;
};

}  // namespace hydra3::v71
