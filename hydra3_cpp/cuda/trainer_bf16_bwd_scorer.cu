#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3 {

void PolicyTrainer::backward_bf16_impl(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    const PpoConfig& ppo_cfg,
    cudaStream_t stream
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);
    const bool run_fp8 = use_fp8_ && ((W % 16) == 0) && ((batch % 16) == 0) && ((F % 16) == 0);
    const bool run_qkv_fp8 =
        run_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32) && !cfg.gated_attn;
    const bool run_mxfp8_fused = run_qkv_fp8 && (W == 128) && (F > 0) && ((F % 128) == 0) &&
        !cfg.attn_res && kernels::mxfp8_fused_gemm_available();
    const auto& sc = ws.fp8_scales;
    const int bwd_base = cfg.depth * 5 + 5;
    const int s_tile = cfg.depth * 4;
    const auto& pk = params.packed_bf16();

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
    const __nv_bfloat16* rep = is_edit ? ws.fuse_out : ws.pub_out;

    optim.zero_grads_async(stream);
    cuda_check(
        cudaMemsetAsync(ws.shared_grads_raw, 0, ws.shared_grads_bytes, stream),
        "zero shared_grads"
    );

    // Critic backward. It initializes ws.d_encoded on tokens 34 and 38.
    if (ppo_cfg.run_critic()) {
        if (cfg.critic_classes == 1) {
            kernels::launch_dot1_bias_bwd_bf16(
                ws.d_values_f32,
                ws.critic_h1,
                params.bf16(ids.critic3_w),
                ws.d_aux,
                optim.grad(params, ids.critic3_w),
                optim.grad(params, ids.critic3_b),
                batch,
                W,
                stream
            );
        } else {
            kernels::launch_critic_head_c_bwd_bf16(
                ws.d_values_f32,
                ws.critic_h1,
                params.bf16(ids.critic3_w),
                ws.d_aux,
                optim.grad(params, ids.critic3_w),
                optim.grad(params, ids.critic3_b),
                batch,
                W,
                cfg.critic_classes,
                stream
            );
        }
        kernels::launch_dgelu_bgrad_bf16(
            ws.d_aux,
            ws.critic_h1_pre,
            ws.d_branch,
            optim.grad(params, ids.critic1_b),
            batch,
            W,
            stream
        );
        if (W == 128) {
            bool forked_critic_dw = false;
            cudaStream_t critic_dw_stream = stream;
            if (aux_stream_ != nullptr) {
                cuda_check(cudaEventRecord(ev_fork_, stream), "critic_dw fork record");
                cuda_check(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0), "critic_dw fork wait");
                critic_dw_stream = aux_stream_;
                forked_critic_dw = true;
            }
            kernels::launch_bf16_dw_fp32(
                ws.d_branch,
                ws.critic_ln,
                optim.grad(params, ids.critic1_w),
                batch,
                W,
                2 * W,
                true,
                critic_dw_stream
            );
            cublas_.linear_bwd_dx_bf16(
                batch,
                W,
                2 * W,
                ws.d_branch,
                params.bf16(ids.critic1_w),
                ws.d_aux,
                false,
                stream
            );
            kernels::launch_gather_pair_ln_bwd_bf16(
                ws.d_aux,
                ws.encoded,
                params.bf16(ids.critic_ln_w),
                ws.critic_mean,
                ws.critic_rstd,
                ws.d_encoded,
                optim.grad(params, ids.critic_ln_w),
                optim.grad(params, ids.critic_ln_b),
                batch,
                kTokenCount,
                kMatchToken,
                kSelfSeatToken,
                W,
                false,
                stream
            );
            if (forked_critic_dw) {
                cuda_check(cudaEventRecord(ev_join_, aux_stream_), "critic_dw join record");
                cuda_check(cudaStreamWaitEvent(stream, ev_join_, 0), "critic_dw join wait");
            }
        } else {
            cublas_.linear_bwd_dw_bf16_f32(
                batch,
                W,
                2 * W,
                ws.d_branch,
                ws.critic_ln,
                optim.grad(params, ids.critic1_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                batch,
                W,
                2 * W,
                ws.d_branch,
                params.bf16(ids.critic1_w),
                ws.d_aux,
                false,
                stream
            );
            kernels::launch_gather_pair_ln_bwd_bf16(
                ws.d_aux,
                ws.encoded,
                params.bf16(ids.critic_ln_w),
                ws.critic_mean,
                ws.critic_rstd,
                ws.d_encoded,
                optim.grad(params, ids.critic_ln_w),
                optim.grad(params, ids.critic_ln_b),
                batch,
                kTokenCount,
                kMatchToken,
                kSelfSeatToken,
                W,
                false,
                stream
            );
        }
    }
    if (ppo_cfg.critic_only) {
        if (run_fp8) {
            kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
        }
        return;
    }
    // In bc_mode, scatter_scorer_d_encoded overwrites d_encoded directly (no 10 MiB memset).

    // Score head + fuse/edit/descriptor MLP backward (BF16).
    const std::size_t cand_w = static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
    __nv_bfloat16* d_desc_hid = ws.d_aux;
    __nv_bfloat16* d_delta_hid = ws.d_aux + cand_w;
    if (is_edit && W == 128) {
        // Single fused persistent backward dX + dGELU + LN_BWD + 1D grad kernel.
        // The 5 pre-GEMM BF16 gradients safely overwrite their now-dead forward buffers
        // in stage_pool; the 5 split-K dW GEMMs consume them before d_tile_all_buf runs.
        kernels::ScorerEditMlpBwdParams bp{};
        bp.d_logits_f32 = ws.d_logits_f32;
        bp.score_h1 = ws.score_h1;
        bp.score_h1_pre = ws.score_h1_pre;
        bp.fuse_out = ws.fuse_out;
        bp.score_mean = ws.score_mean;
        bp.score_rstd = ws.score_rstd;
        bp.fuse_h1_pre = ws.fuse_h1_pre;
        bp.priv_out = ws.priv_out;
        bp.pub_out = ws.pub_out;
        bp.fuse_mean = ws.fuse_mean;
        bp.fuse_rstd = ws.fuse_rstd;
        bp.score3_w = params.bf16(ids.score3_w);
        bp.score1_w = params.bf16(ids.score1_w);
        bp.score_ln_w = params.bf16(ids.score_ln_w);
        bp.fuse3_w = params.bf16(ids.fuse3_w);
        bp.fuse1_w = params.bf16(ids.fuse1_w);
        bp.fuse_ln_w = params.bf16(ids.fuse_ln_w);
        bp.edit2_w = params.bf16(ids.edit2_w);
        bp.desc_p2_w = params.bf16(ids.desc_p2_w);
        bp.d_score1_pre_out = ws.score_h1_pre;
        bp.d_fuse_out = ws.fuse_out;
        bp.d_fuse1_pre_out = ws.fuse_h1_pre;
        bp.d_priv_out = ws.priv_out;
        bp.d_pub_out = ws.pub_out;
        bp.d_delta_hid = d_delta_hid;
        bp.d_desc_hid = d_desc_hid;
        bp.d_score3_w = optim.grad(params, ids.score3_w);
        bp.d_score3_b = optim.grad(params, ids.score3_b);
        bp.d_score1_b = optim.grad(params, ids.score1_b);
        bp.d_score_ln_w = optim.grad(params, ids.score_ln_w);
        bp.d_score_ln_b = optim.grad(params, ids.score_ln_b);
        bp.d_fuse3_b = optim.grad(params, ids.fuse3_b);
        bp.d_fuse1_b = optim.grad(params, ids.fuse1_b);
        bp.d_fuse_ln_w = optim.grad(params, ids.fuse_ln_w);
        bp.d_fuse_ln_b = optim.grad(params, ids.fuse_ln_b);
        bp.d_desc_p2_b = optim.grad(params, ids.desc_p2_b);
        kernels::launch_scorer_edit_mlp_bwd_bf16(bp, cand_rows, stream);

        cudaStream_t dw_aux = stream;
        bool forked_mlp_dw = false;
        if (aux_stream_ != nullptr) {
            cuda_check(cudaEventRecord(ev_fork_, stream), "scorer_mlp_dw fork record");
            cuda_check(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0), "scorer_mlp_dw fork wait");
            dw_aux = aux_stream_;
            forked_mlp_dw = true;
        }
        kernels::launch_bf16_dw_fp32(
            ws.score_h1_pre,
            ws.score_ln,
            optim.grad(params, ids.score1_w),
            cand_rows,
            W,
            W,
            true,
            stream
        );
        kernels::launch_bf16_dw_fp32(
            ws.fuse_out,
            ws.fuse_h1,
            optim.grad(params, ids.fuse3_w),
            cand_rows,
            W,
            W,
            true,
            dw_aux
        );
        kernels::launch_bf16_dw_fp32(
            ws.fuse_h1_pre,
            ws.fuse_ln,
            optim.grad(params, ids.fuse1_w),
            cand_rows,
            W,
            2 * W,
            true,
            stream
        );
        kernels::launch_bf16_dw_fp32(
            ws.priv_out,
            ws.delta_hid,
            optim.grad(params, ids.edit2_w),
            cand_rows,
            W,
            W,
            true,
            dw_aux
        );
        kernels::launch_bf16_dw_fp32(
            ws.pub_out,
            ws.desc_hid,
            optim.grad(params, ids.desc_p2_w),
            cand_rows,
            W,
            W,
            true,
            stream
        );
        if (forked_mlp_dw) {
            cuda_check(cudaEventRecord(ev_join_, aux_stream_), "scorer_mlp_dw join record");
            cuda_check(cudaStreamWaitEvent(stream, ev_join_, 0), "scorer_mlp_dw join wait");
        }
    } else {
        kernels::launch_dot1_bias_bwd_bf16(
            ws.d_logits_f32,
            ws.score_h1,
            params.bf16(ids.score3_w),
            ws.d_aux,
            optim.grad(params, ids.score3_w),
            optim.grad(params, ids.score3_b),
            cand_rows,
            W,
            stream
        );
        kernels::launch_dgelu_bgrad_bf16(
            ws.d_aux,
            ws.score_h1_pre,
            ws.d_branch,
            optim.grad(params, ids.score1_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            cand_rows,
            W,
            W,
            ws.d_branch,
            ws.score_ln,
            optim.grad(params, ids.score1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            cand_rows,
            W,
            W,
            ws.d_branch,
            params.bf16(ids.score1_w),
            ws.d_aux,
            false,
            stream
        );
        kernels::launch_ln_bwd_bf16(
            ws.d_aux,
            rep,
            params.bf16(ids.score_ln_w),
            ws.score_mean,
            ws.score_rstd,
            ws.d_branch,
            optim.grad(params, ids.score_ln_w),
            optim.grad(params, ids.score_ln_b),
            cand_rows,
            W,
            false,
            stream,
            is_edit ? optim.grad(params, ids.fuse3_b) : optim.grad(params, ids.desc_p2_b),
            nullptr,
            nullptr,
            nullptr,
            ws.ln_bwd_partial
        );
        if (is_edit) {
            cublas_.linear_bwd_dw_bf16_f32(
                cand_rows,
                W,
                W,
                ws.d_branch,
                ws.fuse_h1,
                optim.grad(params, ids.fuse3_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                cand_rows,
                W,
                W,
                ws.d_branch,
                params.bf16(ids.fuse3_w),
                ws.d_aux,
                false,
                stream
            );
            kernels::launch_dgelu_bgrad_bf16(
                ws.d_aux,
                ws.fuse_h1_pre,
                ws.d_branch,
                optim.grad(params, ids.fuse1_b),
                cand_rows,
                W,
                stream
            );
            cublas_.linear_bwd_dw_bf16_f32(
                cand_rows,
                W,
                2 * W,
                ws.d_branch,
                ws.fuse_ln,
                optim.grad(params, ids.fuse1_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                cand_rows,
                W,
                2 * W,
                ws.d_branch,
                params.bf16(ids.fuse1_w),
                ws.d_aux,
                false,
                stream
            );
            __nv_bfloat16* d_priv = ws.d_branch;
            __nv_bfloat16* d_pub = ws.d_branch + cand_w;
            kernels::launch_cat2_ln_bwd_bf16(
                ws.d_aux,
                ws.priv_out,
                ws.pub_out,
                params.bf16(ids.fuse_ln_w),
                ws.fuse_mean,
                ws.fuse_rstd,
                d_priv,
                d_pub,
                optim.grad(params, ids.fuse_ln_w),
                optim.grad(params, ids.fuse_ln_b),
                cand_rows,
                W,
                stream,
                optim.grad(params, ids.desc_p2_b)
            );
            cublas_.linear_bwd_dw_bf16_f32(
                cand_rows,
                W,
                W,
                d_priv,
                ws.delta_hid,
                optim.grad(params, ids.edit2_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                cand_rows,
                W,
                W,
                d_priv,
                params.bf16(ids.edit2_w),
                d_delta_hid,
                false,
                stream
            );
            cublas_.linear_bwd_dw_bf16_f32(
                cand_rows,
                W,
                W,
                d_pub,
                ws.desc_hid,
                optim.grad(params, ids.desc_p2_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                cand_rows,
                W,
                W,
                d_pub,
                params.bf16(ids.desc_p2_w),
                d_desc_hid,
                false,
                stream
            );
        } else {
            __nv_bfloat16* d_pub = ws.d_branch;
            cublas_.linear_bwd_dw_bf16_f32(
                cand_rows,
                W,
                W,
                d_pub,
                ws.desc_hid,
                optim.grad(params, ids.desc_p2_w),
                true,
                stream
            );
            cublas_.linear_bwd_dx_bf16(
                cand_rows,
                W,
                W,
                d_pub,
                params.bf16(ids.desc_p2_w),
                d_desc_hid,
                false,
                stream
            );
        }
    }

    __nv_bfloat16* d_tile_all = ws.d_tile_all_buf;
    __nv_bfloat16* d_seat_proj = d_tile_all + tile_all_elems;
    __nv_bfloat16* d_global_term = d_seat_proj + seats_elems;
    kernels::launch_fused_desc_edit_bwd_bf16(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        tile_all,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        ws.desc_pre,
        d_desc_hid,
        d_delta_hid,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        ws.shared_grads,
        is_edit,
        batch,
        W,
        stream
    );

    __nv_bfloat16* d_tiles = ws.d_branch;
    __nv_bfloat16* d_seats = d_tiles + tiles_elems;
    __nv_bfloat16* d_global_in = d_seats + seats_elems;

    bool forked_tile_dw = false;
    if (run_fp8) {
        const int s_dtile = bwd_base + cfg.depth * 4;
        kernels::launch_quantize_bf16_to_fp8_e5m2_delayed(
            d_tile_all,
            ws.fp8_grad_a,
            sc.inv_scale + s_dtile,
            sc.amax_cur + s_dtile,
            tile_all_elems,
            stream
        );
        if (run_mxfp8_fused && (tile_cols % 128) == 0) {
            // shared_grads_raw was zeroed before loss backward, so accumulate=true skips memset.
            // Fork tiles_proj_dw onto aux_stream_ to overlap with tiles_proj_dx, seats, and global.
            cudaStream_t dw_stream = stream;
            if (aux_stream_ != nullptr) {
                cuda_check(cudaEventRecord(ev_fork_, stream), "tiles_dw fork record");
                cuda_check(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0), "tiles_dw fork wait");
                dw_stream = aux_stream_;
                forked_tile_dw = true;
            }
            kernels::launch_mxfp8_dw_fp32(
                ws.fp8_grad_a,
                sc.scale + s_dtile,
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                ws.shared_grads.d_w_tile_all,
                batch * kTileFaces,
                tile_cols,
                W,
                true,
                dw_stream
            );
        } else {
            cublas_.linear_bwd_dw_fp8_f32(
                batch * kTileFaces,
                tile_cols,
                W,
                ws.fp8_grad_a,
                sc.scale + s_dtile,
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                ws.shared_grads.d_w_tile_all,
                false,
                stream
            );
        }
        if (run_mxfp8_fused && tile_cols == 384) {
            kernels::launch_mxfp8_k384_dx_bf16(
                ws.fp8_grad_a,
                sc.scale + s_dtile,
                params.fp8().w_tile_all_wt,
                params.fp8().s_w_tile_all,
                d_tiles,
                batch * kTileFaces,
                stream
            );
        } else {
            cublas_.linear_bwd_dx_fp8(
                batch * kTileFaces,
                tile_cols,
                W,
                ws.fp8_grad_a,
                sc.scale + s_dtile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                d_tiles,
                false,
                stream
            );
        }
    } else {
        cublas_.linear_bwd_dw_bf16_f32(
            batch * kTileFaces,
            tile_cols,
            W,
            d_tile_all,
            tiles_in,
            ws.shared_grads.d_w_tile_all,
            false,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch * kTileFaces,
            tile_cols,
            W,
            d_tile_all,
            pk.w_tile_all,
            d_tiles,
            false,
            stream
        );
    }
    if (W == 128) {
        // shared_grads_raw was zeroed before loss backward, so accumulate=true skips memset.
        cudaStream_t sg_dw_stream = forked_tile_dw ? aux_stream_ : stream;
        kernels::launch_bf16_dw_fp32(
            d_seat_proj,
            seats_in,
            ws.shared_grads.d_w_seat,
            batch * kSeatTokens,
            W,
            W,
            true,
            sg_dw_stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch * kSeatTokens,
            W,
            W,
            d_seat_proj,
            pk.w_seat,
            d_seats,
            false,
            stream
        );
        kernels::launch_bias_grad_bf16(
            d_global_term,
            optim.grad(params, ids.desc_p0_b),
            batch,
            W,
            stream
        );
        kernels::launch_bf16_dw_fp32(
            d_global_term,
            global_in,
            ws.shared_grads.d_w_global,
            batch,
            W,
            2 * W,
            true,
            sg_dw_stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch,
            W,
            2 * W,
            d_global_term,
            pk.w_global,
            d_global_in,
            false,
            stream
        );
    } else {
        cublas_.linear_bwd_dw_bf16_f32(
            batch * kSeatTokens,
            W,
            W,
            d_seat_proj,
            seats_in,
            ws.shared_grads.d_w_seat,
            false,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch * kSeatTokens,
            W,
            W,
            d_seat_proj,
            pk.w_seat,
            d_seats,
            false,
            stream
        );
        kernels::launch_bias_grad_bf16(
            d_global_term,
            optim.grad(params, ids.desc_p0_b),
            batch,
            W,
            stream
        );
        cublas_.linear_bwd_dw_bf16_f32(
            batch,
            W,
            2 * W,
            d_global_term,
            global_in,
            ws.shared_grads.d_w_global,
            false,
            stream
        );
        cublas_.linear_bwd_dx_bf16(
            batch,
            W,
            2 * W,
            d_global_term,
            pk.w_global,
            d_global_in,
            false,
            stream
        );
    }

    if (forked_tile_dw) {
        cuda_check(cudaEventRecord(ev_join_, aux_stream_), "tiles_dw join record");
        cuda_check(cudaStreamWaitEvent(stream, ev_join_, 0), "tiles_dw join wait");
    }

    kernels::launch_unpack_scorer_grads_f32(
        ws.shared_grads,
        params.fp32(ids.desc_p0_w),
        params.fp32(ids.desc_kind),
        params.fp32(ids.desc_null_seat),
        params.fp32(ids.desc_null_tile),
        optim.grad(params, ids.desc_p0_w),
        optim.grad(params, ids.desc_kind),
        optim.grad(params, ids.desc_null_seat),
        optim.grad(params, ids.desc_null_tile),
        is_edit ? optim.grad(params, ids.edit0_w) : nullptr,
        is_edit ? optim.grad(params, ids.edit0_b) : nullptr,
        is_edit,
        W,
        stream
    );

    kernels::launch_scatter_scorer_d_encoded_bf16(
        d_tiles,
        d_seats,
        d_global_in,
        ws.d_encoded,
        batch,
        W,
        stream,
        !ppo_cfg.run_critic()
    );

    detail::backward_bf16_encoder(
        cublas_,
        params,
        optim,
        ws,
        tokens_bf16,
        batch,
        run_fp8,
        stream,
        aux_stream_,
        ev_fork_,
        ev_join_
    );
}

void PolicyTrainer::forward_backward_bf16(
    const PolicyParams& params,
    PolicyOptimState& optim,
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
    const float* critic_weight
) {
    if (batch <= 0) {
        return;
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_backward_bf16 exceeds workspace");
    }
    forward_bf16_impl(
        params,
        ws,
        tokens_bf16,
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
        stream,
        precomputed_adv,
        actor_weight,
        critic_weight
    );
    backward_bf16_impl(
        params,
        optim,
        ws,
        tokens_bf16,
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
