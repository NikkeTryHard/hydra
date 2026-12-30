#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"

namespace hydra3 {

// Owns FP32 gradients, AdamW first/second moments, step counter, and non-finite counters
// aligned 1-to-1 with PolicyParams' flat 16B-aligned padded parameter arena.
class PolicyOptimState {
public:
    explicit PolicyOptimState(const PolicyParams& params);

    void zero_grads_async(cudaStream_t stream) const;
    void zero_grads_range_async(std::size_t start_elem, cudaStream_t stream) const;
    void zero_non_enc_dw_grads_async(const PolicyParams& params, cudaStream_t stream) const;
    void reset_optimizer_async(cudaStream_t stream) const;

    [[nodiscard]] float* grad_base() const noexcept {
        return grad_base_;
    }

    [[nodiscard]] float* m_base() const noexcept {
        return m_base_;
    }

    [[nodiscard]] float* v_base() const noexcept {
        return v_base_;
    }

    [[nodiscard]] float* grad(const PolicyParams& params, int id) const noexcept {
        return grad_base_ + params.specs()[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] float* d_sum_sq() const noexcept {
        return d_sum_sq_;
    }

    [[nodiscard]] float* d_sum_sq_parts() const noexcept {
        return d_sum_sq_parts_;
    }

    [[nodiscard]] std::uint32_t* d_step_nonfinite() const noexcept {
        return d_step_nonfinite_;
    }

    [[nodiscard]] std::uint32_t* d_epoch_nonfinite() const noexcept {
        return d_epoch_nonfinite_;
    }

    [[nodiscard]] std::uint32_t* d_step_t() const noexcept {
        return d_step_t_;
    }

    [[nodiscard]] std::size_t padded_numel() const noexcept {
        return padded_numel_;
    }

    [[nodiscard]] const std::uint32_t* wd_mask() const noexcept {
        return d_wd_mask_;
    }

    [[nodiscard]] std::size_t arena_bytes() const noexcept {
        return arena_.bytes();
    }

    [[nodiscard]] std::uint32_t download_step(cudaStream_t stream = nullptr) const;
    [[nodiscard]] std::uint32_t download_epoch_nonfinite(cudaStream_t stream = nullptr) const;
    void reset_epoch_nonfinite_async(cudaStream_t stream = nullptr) const;

private:
    std::size_t padded_numel_ = 0U;
    GpuArena arena_;
    GpuArena wd_mask_arena_;
    float* grad_base_ = nullptr;
    float* m_base_ = nullptr;
    float* v_base_ = nullptr;
    float* d_sum_sq_ = nullptr;
    float* d_sum_sq_parts_ = nullptr;
    std::uint32_t* d_step_nonfinite_ = nullptr;
    std::uint32_t* d_epoch_nonfinite_ = nullptr;
    std::uint32_t* d_step_t_ = nullptr;
    std::uint32_t* d_wd_mask_ = nullptr;
};

// Single-arena training workspace that saves all encoder activations across
// forward and backward passes with no recomputation.
class PolicyTrainWorkspace {
public:
    PolicyTrainWorkspace(
        const ModelConfig& cfg,
        int max_batch,
        int max_cand_rows,
        bool enable_fp32 = false,
        bool enable_fp8 = false
    );

    [[nodiscard]] int max_batch() const noexcept {
        return max_batch_;
    }

    [[nodiscard]] int max_cand_rows() const noexcept {
        return max_cand_rows_;
    }

    [[nodiscard]] std::size_t bf16_arena_bytes() const noexcept {
        return bf16_arena_.bytes();
    }

    // BF16 saved activations and shared scratch. Stage buffers alias across
    // non-overlapping scorer and encoder backward phases.
    __nv_bfloat16* x_pre_in = nullptr;
    std::vector<__nv_bfloat16*> x_in_blk;
    std::vector<__nv_bfloat16*> x_mid_blk;
    std::vector<__nv_bfloat16*> ln_attn_out;
    std::vector<__nv_bfloat16*> ln_ff_out;
    std::vector<__nv_bfloat16*> attn_o;
    std::vector<__nv_bfloat16*> qkv_saved;
    std::vector<__nv_bfloat16*> ff0_pre;
    std::vector<__nv_bfloat16*> ff0_act;
    __nv_bfloat16* x_final = nullptr;
    __nv_bfloat16* encoded = nullptr;
    __nv_bfloat16* d_encoded = nullptr;  // aliases encoded in place after the critic backward pass

    __nv_bfloat16* desc_pre = nullptr;
    __nv_bfloat16* desc_hid = nullptr;
    __nv_bfloat16* delta_hid = nullptr;
    __nv_bfloat16* pub_out = nullptr;
    __nv_bfloat16* priv_out = nullptr;
    __nv_bfloat16* fuse_ln = nullptr;
    __nv_bfloat16* fuse_h1_pre = nullptr;
    __nv_bfloat16* fuse_h1 = nullptr;
    __nv_bfloat16* fuse_out = nullptr;
    __nv_bfloat16* score_ln = nullptr;
    __nv_bfloat16* score_h1_pre = nullptr;
    __nv_bfloat16* score_h1 = nullptr;
    __nv_bfloat16* critic_ln = nullptr;
    __nv_bfloat16* critic_h1_pre = nullptr;
    __nv_bfloat16* critic_h1 = nullptr;

    __nv_bfloat16* tile_all_buf =
        nullptr;  // [B*(34*tile_cols + 4*W + W)] live during scorer fwd+bwd
    __nv_bfloat16* d_tile_all_buf = nullptr;  // aliases dead pub_out..score_h1 during scorer bwd
    __nv_bfloat16* buf_3d_a =
        nullptr;  // aliases stage_pool during encoder bwd (after norm_out bwd)
    __nv_bfloat16* d_res = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_branch = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_aux = nullptr;  // [max(B*39, 2*N), W]
    __nv_bfloat16* d_bgrad_bf16 =
        nullptr;  // [max(F, 3*W)] scratch for cuBLASLt DGELU_BGRAD bias out
    float* ln_bwd_partial = nullptr;  // [3 * kLnBwdMaxPartialBlocks * 128] L2 partial reductions

    // FP32 statistics and loss metrics, shared by the BF16 and FP32 modes.
    float *norm_in_mean = nullptr, *norm_in_rstd = nullptr;
    float *norm_out_mean = nullptr, *norm_out_rstd = nullptr;
    std::vector<float*> ln_attn_mean, ln_attn_rstd;
    std::vector<float*> ln_ff_mean, ln_ff_rstd;
    std::vector<float*> attn_lse;
    float *fuse_mean = nullptr, *fuse_rstd = nullptr;
    float *score_mean = nullptr, *score_rstd = nullptr;
    float *critic_mean = nullptr, *critic_rstd = nullptr;
    float *logits_f32 = nullptr, *values_f32 = nullptr;
    float *d_logits_f32 = nullptr, *d_values_f32 = nullptr;
    float* d_metrics6 = nullptr;
    float* d_exact_kl_sum = nullptr;
    std::uint32_t* d_actor_rows = nullptr;
    kernels::PackedScorerGradsF32 shared_grads{};
    std::byte* shared_grads_raw = nullptr;
    std::size_t shared_grads_bytes = 0U;

    // Optional FP8 saved activations and gradient scratch, allocated when
    // enable_fp8 is true. The four per-layer E4M3 buffers alias ln_attn_out,
    // ln_ff_out, attn_o, and ff0_act.
    std::vector<std::uint8_t*> ln_attn_fp8;
    std::vector<std::uint8_t*> qkv_fp8;
    std::vector<std::uint8_t*> ln_ff_fp8;
    std::vector<std::uint8_t*> attn_o_fp8;
    std::vector<std::uint8_t*> ff0_act_fp8;
    std::vector<std::int8_t*> ff0_pre_i8;
    __nv_bfloat16* ff0_pre_scratch =
        nullptr;  // L2-hot [B/2 * 39, F] aliasing ff0_pre[0] upper half
    std::uint8_t* tiles_in_fp8 = nullptr;
    std::uint8_t* fp8_grad_a = nullptr;
    std::uint8_t* fp8_grad_res = nullptr;
    std::uint8_t* fp8_grad_a_g4_alt =
        nullptr;  // G4 ping-pong slot 1 (only when enable_fp8 && is_g4)
    std::uint8_t* fp8_grad_res_g4_alt =
        nullptr;  // G4 ping-pong slot 1 (only when enable_fp8 && is_g4)
    float* fp8_chunk_amax = nullptr;  // 1-float scratch for chunked FP8 AMAX_D_POINTER
    bool fp8_only_acts = false;  // True when ln_attn_out/ln_ff_out/ff0_act are 1B FP8-sized
    bool overwrite_enc_dw_on_c0 = false;  // True during MB0 capture to use beta=0 on encoder dW
    CublasLtContext* cublas_aux_ptr = nullptr;  // Optional 2nd handle for concurrent aux dW
    const float* d_anchor_kl_coef_ptr = nullptr;  // Dynamic device scalar set during graph capture
    kernels::Fp8DelayedScaleState fp8_scales{};

    // v7 G1 gate & Block AttnRes state/scratch (allocated only when enabled in cfg).
    std::vector<float*> attn_gate_probs;  // L x [B*39, H]
    float* attn_gate_dz = nullptr;  // [B*39, H]
    std::array<__nv_bfloat16*, 5> res_summaries{};  // [B*39, W] each
    std::vector<__nv_bfloat16*> res_partial;  // L x [B*39, W] (tail aliases res_summaries[s+1])
    std::vector<float*> res_alpha;  // (L+1) x [B*39, 5]
    std::vector<float*> res_rms_inv;  // (L+1) x [B*39, 5]
    std::array<float*, 5> d_res_summaries{};  // [B*39, W] FP32
    float* d_res_partial = nullptr;  // [B*39, W] FP32
    std::array<__nv_bfloat16*, 5> d_res_summaries_bf16{};  // [B*39, W] BF16
    __nv_bfloat16* d_lnff_tmp = nullptr;  // [B*39, W] BF16

    // G4 Wave 6 deferred AttnRes scratch (0 bytes unless is_g4 && fp8 && W=512 D=8 seg=2).
    __nv_bfloat16* attnres_g4_dh_final = nullptr;
    float* attnres_g4_dr_final = nullptr;
    float* attnres_g4_c_final = nullptr;
    std::array<__nv_bfloat16*, 3> attnres_g4_dh_ch{};
    std::array<float*, 3> attnres_g4_dr_ch{};
    std::array<float*, 3> attnres_g4_c_ch{};
    std::size_t attnres_g4_ch_rows = 0U;
    bool g4_defer_attnres_active = false;

    // Contiguous hot recurring backward buffers for hardware L2 persistence pinning.
    void* l2_persist_base = nullptr;
    std::size_t l2_persist_bytes = 0U;

    // Optional FP32 activation buffers, allocated only when enable_fp32 is true.
    float* fx_pre_in = nullptr;
    std::vector<float*> fx_in_blk;
    std::vector<float*> fx_mid_blk;
    std::vector<float*> fattn_o;
    float* fx_final = nullptr;
    float* fencoded = nullptr;
    float* fd_encoded = nullptr;

    float* fdesc_pre = nullptr;
    float* fdesc_hid = nullptr;
    float* fdelta_hid = nullptr;
    float* fpub_out = nullptr;
    float* fpriv_out = nullptr;
    float* ffuse_ln = nullptr;
    float* ffuse_h1_pre = nullptr;
    float* ffuse_h1 = nullptr;
    float* ffuse_out = nullptr;
    float* fscore_ln = nullptr;
    float* fscore_h1_pre = nullptr;
    float* fscore_h1 = nullptr;
    float* fcritic_ln = nullptr;
    float* fcritic_h1_pre = nullptr;
    float* fcritic_h1 = nullptr;

    float* fbuf_3d_a = nullptr;
    float* fbuf_3d_b = nullptr;
    float* fd_res = nullptr;
    float* fd_branch = nullptr;
    float* fd_aux = nullptr;
    std::array<float*, 5> fres_summaries{};
    std::vector<float*> fres_partial;
    float* fd_lnff_tmp = nullptr;

private:
    int max_batch_ = 0;
    int max_cand_rows_ = 0;
    GpuArena bf16_arena_;
    GpuArena fp32_arena_;
};

}  // namespace hydra3
