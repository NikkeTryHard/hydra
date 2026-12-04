#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/trainer.hpp"

namespace hydra3 {

void PolicyTrainer::forward_fp32_impl(
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const float* tokens_fp32,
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
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (ws.fx_pre_in == nullptr) {
        throw std::runtime_error("PolicyTrainWorkspace constructed without enable_fp32=true");
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_fp32_impl exceeds workspace");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // 1. FP32 Forward
    cublas_.linear_fp32(
        BS,
        W,
        kTokenWidth,
        tokens_fp32,
        params.fp32(ids.features_w),
        params.fp32(ids.features_b),
        ws.fd_branch,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    kernels::launch_add_role_ln_fwd_fp32(
        ws.fd_branch,
        params.role_table_fp32(),
        params.fp32(ids.norm_in_w),
        params.fp32(ids.norm_in_b),
        ws.fx_pre_in,
        ws.fx_in_blk[0],
        ws.norm_in_mean,
        ws.norm_in_rstd,
        batch,
        kTokenCount,
        W,
        stream
    );
    kernels::launch_ln_fwd_fp32(
        ws.fx_in_blk[0],
        params.fp32(ids.blocks[0].norm_attn_w),
        params.fp32(ids.blocks[0].norm_attn_b),
        ws.fd_aux,
        ws.ln_attn_mean[0],
        ws.ln_attn_rstd[0],
        BS,
        W,
        stream
    );

    for (int l = 0; l < cfg.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b = ids.blocks[lu];
        cublas_.linear_fp32(
            BS,
            3 * W,
            W,
            ws.fd_aux,
            params.fp32(b.qkv_w),
            params.fp32(b.qkv_b),
            ws.fbuf_3d_a,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_attn_fwd_qkv_fp32(
            ws.fbuf_3d_a,
            ws.fattn_o[lu],
            ws.attn_lse[lu],
            batch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream
        );
        cublas_.linear_fp32(
            BS,
            W,
            W,
            ws.fattn_o[lu],
            params.fp32(b.attn_out_w),
            params.fp32(b.attn_out_b),
            ws.fd_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_ln_fwd_fp32(
            ws.fx_in_blk[lu],
            ws.fd_branch,
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            params.fp32(b.norm_ff_b),
            ws.fd_aux,
            ws.ln_ff_mean[lu],
            ws.ln_ff_rstd[lu],
            BS,
            W,
            stream
        );
        cublas_.linear_fp32(
            BS,
            F,
            W,
            ws.fd_aux,
            params.fp32(b.ff0_w),
            params.fp32(b.ff0_b),
            ws.fbuf_3d_a,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        cublas_.linear_fp32(
            BS,
            W,
            F,
            ws.fbuf_3d_a,
            params.fp32(b.ff2_w),
            params.fp32(b.ff2_b),
            ws.fd_branch,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        if (l + 1 < cfg.depth) {
            const auto& nb = ids.blocks[lu + 1U];
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_mid_blk[lu],
                ws.fd_branch,
                ws.fx_in_blk[lu + 1U],
                params.fp32(nb.norm_attn_w),
                params.fp32(nb.norm_attn_b),
                ws.fd_aux,
                ws.ln_attn_mean[lu + 1U],
                ws.ln_attn_rstd[lu + 1U],
                BS,
                W,
                stream
            );
        } else {
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_mid_blk[lu],
                ws.fd_branch,
                ws.fx_final,
                params.fp32(ids.norm_out_w),
                params.fp32(ids.norm_out_b),
                ws.fencoded,
                ws.norm_out_mean,
                ws.norm_out_rstd,
                BS,
                W,
                stream
            );
        }
    }

    if (!ppo_cfg.bc_mode) {
        kernels::launch_gather_pair_ln_fwd_fp32(
            ws.fencoded,
            params.fp32(ids.critic_ln_w),
            params.fp32(ids.critic_ln_b),
            ws.fcritic_ln,
            ws.critic_mean,
            ws.critic_rstd,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_fp32(
            batch,
            W,
            2 * W,
            ws.fcritic_ln,
            params.fp32(ids.critic1_w),
            params.fp32(ids.critic1_b),
            ws.fcritic_h1,
            GemmEpilogue::GeluAuxBias,
            ws.fcritic_h1_pre,
            stream
        );
        kernels::launch_dot1_bias_fp32(
            ws.fcritic_h1,
            params.fp32(ids.critic3_w),
            params.fp32(ids.critic3_b),
            ws.values_f32,
            batch,
            W,
            stream
        );
    }

    const std::size_t tiles_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(W);
    const std::size_t seats_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kSeatTokens) * static_cast<std::size_t>(W);
    float* tiles_in = ws.fd_res;
    float* seats_in = tiles_in + tiles_elems;
    float* global_in = seats_in + seats_elems;

    const std::size_t tile_all_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(tile_cols);
    float* tile_all = ws.fbuf_3d_a;
    float* seat_proj = tile_all + tile_all_elems;
    float* global_term = seat_proj + seats_elems;

    kernels::launch_extract_tiles_and_seats_fp32(ws.fencoded, tiles_in, seats_in, batch, W, stream);
    kernels::launch_gather_pair_fp32(
        ws.fencoded,
        global_in,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );

    const auto& pk = params.packed_fp32();
    cublas_.linear_fp32(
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
    cublas_.linear_fp32(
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
    cublas_.linear_fp32(
        batch,
        W,
        2 * W,
        global_in,
        pk.w_global,
        params.fp32(ids.desc_p0_b),
        global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::launch_fused_desc_edit_fwd_fp32(
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        pk.kind_table,
        seat_proj,
        pk.null_seat_proj,
        tile_all,
        pk.null_prim,
        global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.fp32(ids.edit0_b) : nullptr,
        ws.fdesc_pre,
        ws.fdesc_hid,
        ws.fdelta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fdesc_hid,
        params.fp32(ids.desc_p2_w),
        params.fp32(ids.desc_p2_b),
        ws.fpub_out,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    const float* rep = ws.fpub_out;
    if (is_edit) {
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.fdelta_hid,
            params.fp32(ids.edit2_w),
            nullptr,
            ws.fpriv_out,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
        kernels::launch_cat2_ln_fwd_fp32(
            ws.fpriv_out,
            ws.fpub_out,
            params.fp32(ids.fuse_ln_w),
            params.fp32(ids.fuse_ln_b),
            ws.ffuse_ln,
            ws.fuse_mean,
            ws.fuse_rstd,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            2 * W,
            ws.ffuse_ln,
            params.fp32(ids.fuse1_w),
            params.fp32(ids.fuse1_b),
            ws.ffuse_h1,
            GemmEpilogue::GeluAuxBias,
            ws.ffuse_h1_pre,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.ffuse_h1,
            params.fp32(ids.fuse3_w),
            params.fp32(ids.fuse3_b),
            ws.ffuse_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        rep = ws.ffuse_out;
    }

    kernels::launch_ln_fwd_fp32(
        rep,
        params.fp32(ids.score_ln_w),
        params.fp32(ids.score_ln_b),
        ws.fscore_ln,
        ws.score_mean,
        ws.score_rstd,
        cand_rows,
        W,
        stream
    );
    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fscore_ln,
        params.fp32(ids.score1_w),
        params.fp32(ids.score1_b),
        ws.fscore_h1,
        GemmEpilogue::GeluAuxBias,
        ws.fscore_h1_pre,
        stream
    );
    kernels::launch_dot1_bias_fp32(
        ws.fscore_h1,
        params.fp32(ids.score3_w),
        params.fp32(ids.score3_b),
        ws.logits_f32,
        cand_rows,
        W,
        stream
    );

    // 2. PPO or BC loss and output gradients.
    kernels::launch_ppo_or_bc_loss_bwd(
        ws.logits_f32,
        ppo_cfg.bc_mode ? nullptr : ws.values_f32,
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
        stream
    );
}

void PolicyTrainer::forward_backward_fp32(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const float* tokens_fp32,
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
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (ws.fx_pre_in == nullptr) {
        throw std::runtime_error("PolicyTrainWorkspace constructed without enable_fp32=true");
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_backward_fp32 exceeds workspace");
    }
    forward_fp32_impl(
        params,
        ws,
        tokens_fp32,
        desc_i8,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        batch,
        cand_rows,
        ppo_cfg,
        stream
    );
    backward_fp32_impl(
        params,
        optim,
        ws,
        tokens_fp32,
        desc_i8,
        offsets,
        legal_count,
        batch,
        cand_rows,
        ppo_cfg,
        stream
    );
}

}  // namespace hydra3
