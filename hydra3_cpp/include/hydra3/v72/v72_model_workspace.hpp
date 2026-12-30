#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model_optim.hpp"
#include "hydra3/v72/v72_model_types.hpp"

namespace hydra3::v72 {

struct V72ModelWorkspace {
    V72ModelConfig cfg{};
    bool enable_qboost_4seat = false;
    int max_batch = 0;
    int max_cands = 0;
    bool inference_only = false;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* cublas_ws = nullptr;
    std::size_t cublas_ws_bytes = 0U;
    cudaStream_t active_stream = nullptr;
    float* eg_ws_buf = nullptr;
    std::size_t eg_ws_floats = 0U;

    // Saved activations for backward (flat device arena)
    void* arena = nullptr;
    std::size_t arena_bytes = 0U;

    // Pointers carved inside arena
    __nv_bfloat16* x_wire_bf16 = nullptr;  // [B*39, wire_width]
    __nv_bfloat16* x_ext_bf16 = nullptr;  // optional [B*39, 16] (wire_version >= 7)
    __nv_bfloat16* stem_spatial = nullptr;  // [B*39, W]
    __nv_bfloat16* stem_pre = nullptr;  // [B*39, W]
    __nv_bfloat16* stem_norm = nullptr;  // [B*39, W]
    float* stem_rstd = nullptr;  // [B*39]
    float* eg_tokens_2d_f32 = nullptr;  // [B*39, 2*D_e]
    __nv_bfloat16* eg_tokens_2d_bf16 = nullptr;  // [B*39, 2*D_e]
    __nv_bfloat16* eg_proj_bf16 = nullptr;  // [B*39, W]
    float* eg_cache_x0 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_c1 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_c2 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_h = nullptr;  // [T_max, B, D_e]
    float* eg_cache_gates = nullptr;  // [T_max, B, 3*D_e]

    // Residual / BlockAttnRes snapshots: [2*D + 1] buffers of [B*39, W] BF16
    // slot 0 = stem_norm, slot 2*l+1 = after attn l, slot 2*l+2 = after ffn l
    __nv_bfloat16* res_hist[2 * kV72MaxDepth + 1]{};
    __nv_bfloat16* ar_out[2 * kV72MaxDepth + 1]{};  // [B*39, W]
    float* ar_alpha[2 * kV72MaxDepth + 1]{};  // [B*39, 8]
    float* ar_rstd[2 * kV72MaxDepth + 1]{};  // [B*39, 8]

    // Per-layer saved intermediates
    __nv_bfloat16* ln_attn_out[kV72MaxDepth]{};  // [B*39, W]
    float* ln_attn_rstd[kV72MaxDepth]{};  // [B*39]
    __nv_bfloat16* qgkv[kV72MaxDepth]{};  // [B*39, 4*W]
    __nv_bfloat16* q_norm[kV72MaxDepth]{};  // [B*39, W]
    __nv_bfloat16* k_norm[kV72MaxDepth]{};  // [B*39, W]
    float* rstd_q[kV72MaxDepth]{};  // [B*39, H]
    float* rstd_k[kV72MaxDepth]{};  // [B*39, H]
    __nv_bfloat16* attn_raw[kV72MaxDepth]{};  // [B*39, W]
    __nv_bfloat16* attn_gated[kV72MaxDepth]{};  // [B*39, W]
    float* attn_lse[kV72MaxDepth]{};  // [B*39, H]
    __nv_bfloat16* b_shared[kV72MaxDepth]{};  // [B*H*39*39]

    __nv_bfloat16* ln_ffn_out[kV72MaxDepth]{};  // [B*39, W]
    float* ln_ffn_rstd[kV72MaxDepth]{};  // [B*39]
    __nv_bfloat16* ffn_gu[kV72MaxDepth]{};  // [B*39, 2*F]
    __nv_bfloat16* ffn_act[kV72MaxDepth]{};  // [B*39, F]

    // Final norm & head activations
    __nv_bfloat16* encoded = nullptr;  // [B*39, W]
    float* final_rstd = nullptr;  // [B*39]
    __nv_bfloat16* tiles = nullptr;  // [B*34, W]
    __nv_bfloat16* seats = nullptr;  // [B*4, W]
    __nv_bfloat16* glob = nullptr;  // [B, W]

    // Edit scorer activations
    __nv_bfloat16* tile_prim = nullptr;  // [B*34, W]
    __nv_bfloat16* tile_edit = nullptr;  // [B*34, W]
    __nv_bfloat16* seat_proj = nullptr;  // [B*4, W]
    __nv_bfloat16* glob_proj = nullptr;  // [B, W]
    __nv_bfloat16* hero_seat_proj = nullptr;  // optional [B, W] (wire_version >= 7)
    __nv_bfloat16* sc_hpre = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_hact = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_mid_pre = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_mid_act = nullptr;  // [max_cands, W]
    float* logits_raw = nullptr;  // [max_cands]
    float* logits_out = nullptr;  // [max_cands]
    float* cand_target_logits = nullptr;  // optional [max_cands, 4] (M4c Actor aux)
    float* actor_q_pub_rank4_logits = nullptr;  // optional [max_cands, 4] (ABC-1b Actor aux)
    float* q_rank4_logits = nullptr;  // [max_cands, 4] (distributional PrivQCritic)
    float* q_rank4_opp_logits = nullptr;  // [max_cands, 12] (VR-1C 3 opp relative seats x 4 ranks)
    float* action_q4_rel = nullptr;  // [max_cands, 4] (VR-1C repriced Q for rel=0..3)

    // Critic activations
    __nv_bfloat16* pma_pooled = nullptr;  // [B*4, W]
    float* pma_attn_w = nullptr;  // [B*4*39]
    __nv_bfloat16* cr_h0 = nullptr;  // [B, W]
    __nv_bfloat16* cr_sb1_res = nullptr;  // [B, W]
    __nv_bfloat16* cr_h1 = nullptr;  // [B, W]
    float* cr_sb1_rstd = nullptr;  // [B]
    __nv_bfloat16* cr_sb2_res = nullptr;  // [B, W]
    __nv_bfloat16* cr_h2 = nullptr;  // [B, W]
    float* cr_sb2_rstd = nullptr;  // [B]
    float* rank4_logits = nullptr;  // [B*16]
    float* hlgauss_logits = nullptr;  // [B*21]

    // Belief activations (Actor)
    float* b1_seat_p = nullptr;  // [B*4*128]
    float* b1_tile_p = nullptr;  // [B*37*128]
    float* b1_logits = nullptr;  // [B*4*37]
    float* b1_probs = nullptr;  // [B*4*37]
    float* b2_wait_logits = nullptr;  // [B*3*34]
    float* b2_danger_logits = nullptr;  // [B*3*34]
    float* read_opp_logits = nullptr;  // optional [B*3*8] (ReadingTarget opp-seat)
    float* read_tile_logits = nullptr;  // optional [B*34*3] (ReadingTarget tile-dpts)

    // Backward scratch buffers (reused layer-by-layer; d_res_hist_base is contiguous)
    __nv_bfloat16* d_res_hist_base = nullptr;
    __nv_bfloat16* d_res_hist[2 * kV72MaxDepth + 1]{};  // [B*39, W] BF16
    float* d_encoded_f32 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_w0 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_w1 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_4w = nullptr;  // [B*39, 4*W]
    __nv_bfloat16* d_tmp_2f = nullptr;  // [B*39, 2*F]
    __nv_bfloat16* d_tmp_f = nullptr;  // [B*39, F]
    float* d_b_shared_f32 = nullptr;  // [B*H*39*39]

    // Backward scratch for heads
    float* d_logits_f32 = nullptr;  // [max_cands]
    float* d_logits_raw_f32 = nullptr;  // [max_cands]
    float* d_q_rank4_f32 = nullptr;  // [max_cands, 4]
    float* d_q_rank4_opp_f32 = nullptr;  // [max_cands, 12] (VR-1C)
    __nv_bfloat16* d_sc_mid_act = nullptr;  // [max_cands, W]
    __nv_bfloat16* d_sc_mid_pre = nullptr;  // [max_cands, W]
    __nv_bfloat16* d_sc_hact = nullptr;  // [max_cands, W]
    float* d_tile_prim_f32 = nullptr;  // [B*34, W]
    float* d_tile_edit_f32 = nullptr;  // [B*34, W]
    float* d_seat_proj_f32 = nullptr;  // [B*4, W]
    float* d_glob_proj_f32 = nullptr;  // [B, W]
    float* d_hero_seat_proj_f32 = nullptr;  // optional [B, W] (wire_version >= 7)
    __nv_bfloat16* d_tile_prim_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_tile_edit_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_seat_proj_bf16 = nullptr;  // [B*4, W]
    __nv_bfloat16* d_glob_proj_bf16 = nullptr;  // [B, W]
    __nv_bfloat16* d_hero_seat_proj_bf16 = nullptr;  // optional [B, W] (wire_version >= 7)
    float* d_cand_target_f32 = nullptr;  // optional [max_cands, 4]
    float* d_actor_q_pub_rank4_f32 = nullptr;  // optional [max_cands, 4] (ABC-1b)
    float* d_read_opp_f32 = nullptr;  // optional [B*3*8]
    float* d_read_tile_f32 = nullptr;  // optional [B*34*3]
    __nv_bfloat16* d_tiles_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_seats_bf16 = nullptr;  // [B*4, W]
    __nv_bfloat16* d_glob_bf16 = nullptr;  // [B, W]

    float* d_rank4_f32 = nullptr;  // [B*16]
    float* d_hlgauss_f32 = nullptr;  // [B*21]
    __nv_bfloat16* d_cr_h2 = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_h1 = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_sb_res = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_h0 = nullptr;  // [B, W]
    __nv_bfloat16* d_pma_pooled = nullptr;  // [B*4, W]

    float* d_b1_logits_f32 = nullptr;  // [B*4*37]
    float* d_b1_seat_p_f32 = nullptr;  // [B*4*128]
    float* d_b1_tile_p_f32 = nullptr;  // [B*37*128]
    float* d_b2_wait_f32 = nullptr;  // [B*3*34]
    float* d_b2_danger_f32 = nullptr;  // [B*3*34]
    float* d_eg_tokens_2d_f32 = nullptr;  // [B*39, 2*D_e]
    float* bwd_scalar_scratch = nullptr;  // [8] device-side active mask / B1 scale scratch

    // ARCH-U3: Forward -> backward GH200 layout provenance (prevents silent fallback mismatch).
    bool last_fwd_used_gh200_df1b = false;
    bool last_fwd_used_gh200_eg_bf16 = false;
    bool last_fwd_used_gh200_zero_ar = false;

    // GH200-isolated secondary dW stream + captured backbone chunk graphs (unused on sm_120).
    V72Gh200ExecState gh200_exec;

    V72ModelWorkspace() = default;
    ~V72ModelWorkspace();
    V72ModelWorkspace(const V72ModelWorkspace&) = delete;
    V72ModelWorkspace& operator=(const V72ModelWorkspace&) = delete;
    V72ModelWorkspace(V72ModelWorkspace&&) = delete;
    V72ModelWorkspace& operator=(V72ModelWorkspace&&) = delete;

    void allocate(
        const V72ModelConfig& config,
        int max_b,
        int max_c,
        bool infer_only = false,
        bool enable_qboost_4seat_opt = false
    );
    void free_all() noexcept;
};

}  // namespace hydra3::v72
