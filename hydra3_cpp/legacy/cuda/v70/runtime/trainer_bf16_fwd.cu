#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/trainer_internal.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3::kernels::detail {

void launch_extract_tiles_fp8_and_seats_bf16_masked(
    const __nv_bfloat16* encoded,
    std::uint8_t* tiles_fp8_out,
    __nv_bfloat16* seats_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int width,
    cudaStream_t stream,
    __nv_bfloat16* global_out,
    const float* actor_weight
);

void launch_fused_desc_edit_fwd_bf16_masked(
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
    std::uint8_t* desc_hidden_fp8,
    const float* desc_inv_scale,
    std::uint32_t* desc_amax_cur,
    std::uint8_t* delta_hidden_fp8,
    const float* delta_inv_scale,
    std::uint32_t* delta_amax_cur,
    const float* actor_weight
);

}  // namespace hydra3::kernels::detail

namespace hydra3 {

void PolicyTrainer::forward_bf16_impl(
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    int batch,
    int cand_rows,
    const PpoConfig& ppo_cfg,
    cudaStream_t stream,
    const float* precomputed_adv,
    const float* actor_weight,
    const float* critic_weight,
    const __half* anchor_cand_logp
) {
    if (batch <= 0) {
        return;
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_bf16_impl exceeds workspace");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // 1. Forward pass with full activation caching. Large batches split into two
    //    L2-resident chunks so layer scratch stays inside the 48 MiB L2 cache.
    const bool run_fp8 = use_fp8_ && ((W % 16) == 0) && ((batch % 16) == 0) && ((F % 16) == 0);
    if (run_fp8 && ws.fp8_grad_a == nullptr) {
        throw std::runtime_error("PolicyTrainWorkspace was constructed without enable_fp8=true");
    }
    const bool run_qkv_fp8 = detail::should_use_qkv_fp8(cfg, run_fp8);
    const bool run_mxfp8_fused = run_qkv_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32) &&
        !cfg.gated_attn && (W == 128) && (F > 0) && ((F % 128) == 0) && !cfg.attn_res &&
        kernels::mxfp8_fused_gemm_available();
    const auto& sc = ws.fp8_scales;

    detail::forward_bf16_encoder(
        cublas_,
        params,
        ws,
        tokens_bf16,
        batch,
        run_fp8,
        run_qkv_fp8,
        run_mxfp8_fused,
        stream
    );

    // Critic forward (always run in PPO mode; optional in BC when train_value_in_bc is enabled)
    if (ppo_cfg.run_critic()) {
        detail::forward_bf16_critic(
            cublas_,
            params,
            ws.encoded,
            ws.critic_ln,
            ws.critic_mean,
            ws.critic_rstd,
            ws.critic_h1_pre,
            ws.critic_h1,
            ws.values_f32,
            batch,
            true,
            stream
        );
    }
    if (ppo_cfg.critic_only) {
        kernels::launch_ppo_or_bc_loss_bwd(
            nullptr,
            ws.values_f32,
            offsets,
            legal_count,
            chosen_idx,
            target,
            old_logp,
            old_value,
            nullptr,
            ws.d_values_f32,
            ws.d_metrics6,
            ws.d_actor_rows,
            batch,
            cand_rows,
            false,
            ppo_cfg.clip,
            ppo_cfg.value_coef,
            ppo_cfg.entropy_coef,
            stream,
            cfg.critic_classes,
            ppo_cfg.ppo_lambda,
            precomputed_adv,
            actor_weight,
            critic_weight,
            false,
            true
        );
        return;
    }

    // Scorer forward. The tiles_in, seats_in, and global_in buffers live in ws.d_res;
    // tile_all, seat_proj, and global_term live in ws.tile_all_buf.
    const std::size_t tiles_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(W);
    const std::size_t seats_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kSeatTokens) * static_cast<std::size_t>(W);
    __nv_bfloat16* tiles_in = ws.d_res;
    __nv_bfloat16* seats_in = tiles_in + tiles_elems;
    __nv_bfloat16* global_in = seats_in + seats_elems;

    const std::size_t tile_all_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(tile_cols);
    __nv_bfloat16* tile_all = ws.tile_all_buf;
    __nv_bfloat16* seat_proj = tile_all + tile_all_elems;
    __nv_bfloat16* global_term = seat_proj + seats_elems;

    const auto& pk = params.packed_bf16();
    const int s_tile = fp8_tile_slot(cfg.depth);
    if (run_fp8) {
        kernels::detail::launch_extract_tiles_fp8_and_seats_bf16_masked(
            ws.encoded,
            ws.tiles_in_fp8,
            seats_in,
            sc.inv_scale + s_tile,
            sc.amax_cur + s_tile,
            batch,
            W,
            stream,
            global_in,
            actor_weight
        );
        if (run_mxfp8_fused && (tile_cols % 128) == 0) {
            kernels::launch_mxfp8_k128_fwd_bf16(
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                tile_all,
                batch * kTileFaces,
                tile_cols,
                stream
            );
        } else {
            cublas_.linear_fp8_e4m3(
                batch * kTileFaces,
                tile_cols,
                W,
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                nullptr,
                tile_all,
                GemmEpilogue::Default,
                stream
            );
        }
    } else {
        kernels::launch_extract_tiles_and_seats_bf16(
            ws.encoded,
            tiles_in,
            seats_in,
            batch,
            W,
            stream
        );
        kernels::launch_gather_pair_bf16(
            ws.encoded,
            global_in,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_bf16(
            batch * kTileFaces,
            tile_cols,
            W,
            tiles_in,
            pk.w_tile_all,
            nullptr,
            tile_all,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
    }
    cublas_.linear_bf16(
        batch * kSeatTokens,
        W,
        W,
        seats_in,
        pk.w_seat,
        nullptr,
        seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch,
        W,
        2 * W,
        global_in,
        pk.w_global,
        params.bf16(ids.desc_p0_b),
        global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::detail::launch_fused_desc_edit_fwd_bf16_masked(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        pk.kind_table,
        seat_proj,
        pk.null_seat_proj,
        tile_all,
        pk.null_prim,
        global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        ws.desc_pre,
        ws.desc_hid,
        ws.delta_hid,
        is_edit,
        batch,
        W,
        stream,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        actor_weight
    );

    if (is_edit && W == 128) {
        kernels::launch_scorer_edit_mlp_fwd_bf16(
            {ws.desc_hid,
             ws.delta_hid,
             params.bf16(ids.desc_p2_w),
             params.bf16(ids.desc_p2_b),
             params.bf16(ids.edit2_w),
             params.bf16(ids.fuse_ln_w),
             params.bf16(ids.fuse_ln_b),
             params.bf16(ids.fuse1_w),
             params.bf16(ids.fuse1_b),
             params.bf16(ids.fuse3_w),
             params.bf16(ids.fuse3_b),
             params.bf16(ids.score_ln_w),
             params.bf16(ids.score_ln_b),
             params.bf16(ids.score1_w),
             params.bf16(ids.score1_b),
             params.bf16(ids.score3_w),
             params.bf16(ids.score3_b),
             ws.priv_out,
             ws.pub_out,
             ws.fuse_ln,
             ws.fuse_mean,
             ws.fuse_rstd,
             ws.fuse_h1_pre,
             ws.fuse_h1,
             ws.fuse_out,
             ws.score_ln,
             ws.score_mean,
             ws.score_rstd,
             ws.score_h1_pre,
             ws.score_h1,
             ws.logits_f32},
            cand_rows,
            true,
            stream
        );
    } else {
        const __nv_bfloat16* rep = ws.pub_out;
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.desc_hid,
            params.bf16(ids.desc_p2_w),
            params.bf16(ids.desc_p2_b),
            ws.pub_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        if (is_edit) {
            cublas_.linear_bf16(
                cand_rows,
                W,
                W,
                ws.delta_hid,
                params.bf16(ids.edit2_w),
                nullptr,
                ws.priv_out,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            kernels::launch_cat2_ln_fwd_bf16(
                ws.priv_out,
                ws.pub_out,
                params.bf16(ids.fuse_ln_w),
                params.bf16(ids.fuse_ln_b),
                ws.fuse_ln,
                ws.fuse_mean,
                ws.fuse_rstd,
                cand_rows,
                W,
                stream
            );
            cublas_.linear_bf16(
                cand_rows,
                W,
                2 * W,
                ws.fuse_ln,
                params.bf16(ids.fuse1_w),
                params.bf16(ids.fuse1_b),
                ws.fuse_h1,
                GemmEpilogue::GeluAuxBias,
                ws.fuse_h1_pre,
                stream
            );
            cublas_.linear_bf16(
                cand_rows,
                W,
                W,
                ws.fuse_h1,
                params.bf16(ids.fuse3_w),
                params.bf16(ids.fuse3_b),
                ws.fuse_out,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            rep = ws.fuse_out;
        }
        kernels::launch_ln_fwd_bf16(
            rep,
            params.bf16(ids.score_ln_w),
            params.bf16(ids.score_ln_b),
            ws.score_ln,
            ws.score_mean,
            ws.score_rstd,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.score_ln,
            params.bf16(ids.score1_w),
            params.bf16(ids.score1_b),
            ws.score_h1,
            GemmEpilogue::GeluAuxBias,
            ws.score_h1_pre,
            stream
        );
        kernels::launch_dot1_bias_bf16(
            ws.score_h1,
            params.bf16(ids.score3_w),
            params.bf16(ids.score3_b),
            ws.logits_f32,
            cand_rows,
            W,
            stream
        );
    }

    // 2. PPO or BC loss and output gradients.
    kernels::launch_ppo_or_bc_loss_bwd(
        ws.logits_f32,
        ppo_cfg.run_critic() ? ws.values_f32 : nullptr,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        ws.d_logits_f32,
        ws.d_values_f32,
        ws.d_metrics6,
        ws.d_actor_rows,
        batch,
        cand_rows,
        ppo_cfg.bc_mode,
        ppo_cfg.clip,
        ppo_cfg.value_coef,
        ppo_cfg.entropy_coef,
        stream,
        cfg.critic_classes,
        ppo_cfg.ppo_lambda,
        precomputed_adv,
        actor_weight,
        critic_weight,
        ppo_cfg.chord_parabolic,
        ppo_cfg.critic_only,
        anchor_cand_logp,
        ppo_cfg.anchor_kl_coef,
        ws.d_exact_kl_sum,
        ws.d_anchor_kl_coef_ptr,
        static_cast<std::uint32_t>(ppo_cfg.anchor_kl_mode)
    );
}

}  // namespace hydra3
