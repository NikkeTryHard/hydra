#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/trainer.hpp"

namespace hydra3 {

void PolicyTrainer::backward_fp32_impl(
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const float* tokens_fp32,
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
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;
    const auto& pk = params.packed_fp32();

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
    const float* rep = is_edit ? ws.ffuse_out : ws.fpub_out;

    optim.zero_grads_async(stream);
    cuda_check(
        cudaMemsetAsync(ws.shared_grads_raw, 0, ws.shared_grads_bytes, stream),
        "zero shared_grads fp32"
    );

    if (ppo_cfg.run_critic()) {
        if (cfg.critic_classes == 1) {
            kernels::launch_dot1_bias_bwd_fp32(
                ws.d_values_f32,
                ws.fcritic_h1,
                params.fp32(ids.critic3_w),
                ws.fd_aux,
                optim.grad(params, ids.critic3_w),
                optim.grad(params, ids.critic3_b),
                batch,
                W,
                stream
            );
        } else {
            kernels::launch_critic_head_c_bwd_fp32(
                ws.d_values_f32,
                ws.fcritic_h1,
                params.fp32(ids.critic3_w),
                ws.fd_aux,
                optim.grad(params, ids.critic3_w),
                optim.grad(params, ids.critic3_b),
                batch,
                W,
                cfg.critic_classes,
                stream
            );
        }
        kernels::launch_dgelu_bgrad_fp32(
            ws.fd_aux,
            ws.fcritic_h1_pre,
            ws.fd_branch,
            optim.grad(params, ids.critic1_b),
            batch,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            batch,
            W,
            2 * W,
            ws.fd_branch,
            ws.fcritic_ln,
            optim.grad(params, ids.critic1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            batch,
            W,
            2 * W,
            ws.fd_branch,
            params.fp32(ids.critic1_w),
            ws.fd_aux,
            false,
            stream
        );
        kernels::launch_gather_pair_ln_bwd_fp32(
            ws.fd_aux,
            ws.fencoded,
            params.fp32(ids.critic_ln_w),
            ws.critic_mean,
            ws.critic_rstd,
            ws.fd_encoded,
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
    } else {
        cuda_check(
            cudaMemsetAsync(
                ws.fd_encoded,
                0,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W) * sizeof(float),
                stream
            ),
            "zero fd_encoded bc"
        );
    }
    if (ppo_cfg.critic_only) {
        return;
    }

    kernels::launch_dot1_bias_bwd_fp32(
        ws.d_logits_f32,
        ws.fscore_h1,
        params.fp32(ids.score3_w),
        ws.fd_aux,
        optim.grad(params, ids.score3_w),
        optim.grad(params, ids.score3_b),
        cand_rows,
        W,
        stream
    );
    kernels::launch_dgelu_bgrad_fp32(
        ws.fd_aux,
        ws.fscore_h1_pre,
        ws.fd_branch,
        optim.grad(params, ids.score1_b),
        cand_rows,
        W,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        cand_rows,
        W,
        W,
        ws.fd_branch,
        ws.fscore_ln,
        optim.grad(params, ids.score1_w),
        true,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        cand_rows,
        W,
        W,
        ws.fd_branch,
        params.fp32(ids.score1_w),
        ws.fd_aux,
        false,
        stream
    );
    kernels::launch_ln_bwd_fp32(
        ws.fd_aux,
        rep,
        params.fp32(ids.score_ln_w),
        ws.score_mean,
        ws.score_rstd,
        ws.fd_branch,
        optim.grad(params, ids.score_ln_w),
        optim.grad(params, ids.score_ln_b),
        cand_rows,
        W,
        false,
        stream
    );

    const std::size_t cand_w = static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
    float* d_desc_hid = ws.fd_aux;
    float* d_delta_hid = ws.fd_aux + cand_w;
    if (is_edit) {
        kernels::launch_bias_grad_fp32(
            ws.fd_branch,
            optim.grad(params, ids.fuse3_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            ws.fd_branch,
            ws.ffuse_h1,
            optim.grad(params, ids.fuse3_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            ws.fd_branch,
            params.fp32(ids.fuse3_w),
            ws.fd_aux,
            false,
            stream
        );
        kernels::launch_dgelu_bgrad_fp32(
            ws.fd_aux,
            ws.ffuse_h1_pre,
            ws.fd_branch,
            optim.grad(params, ids.fuse1_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            2 * W,
            ws.fd_branch,
            ws.ffuse_ln,
            optim.grad(params, ids.fuse1_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            2 * W,
            ws.fd_branch,
            params.fp32(ids.fuse1_w),
            ws.fd_aux,
            false,
            stream
        );
        float* d_priv = ws.fd_branch;
        float* d_pub = ws.fd_branch + cand_w;
        kernels::launch_cat2_ln_bwd_fp32(
            ws.fd_aux,
            ws.fpriv_out,
            ws.fpub_out,
            params.fp32(ids.fuse_ln_w),
            ws.fuse_mean,
            ws.fuse_rstd,
            d_priv,
            d_pub,
            optim.grad(params, ids.fuse_ln_w),
            optim.grad(params, ids.fuse_ln_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_priv,
            ws.fdelta_hid,
            optim.grad(params, ids.edit2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_priv,
            params.fp32(ids.edit2_w),
            d_delta_hid,
            false,
            stream
        );
        kernels::launch_bias_grad_fp32(
            d_pub,
            optim.grad(params, ids.desc_p2_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.fdesc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            params.fp32(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    } else {
        float* d_pub = ws.fd_branch;
        kernels::launch_bias_grad_fp32(
            d_pub,
            optim.grad(params, ids.desc_p2_b),
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            ws.fdesc_hid,
            optim.grad(params, ids.desc_p2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            cand_rows,
            W,
            W,
            d_pub,
            params.fp32(ids.desc_p2_w),
            d_desc_hid,
            false,
            stream
        );
    }

    float* d_tile_all = ws.fbuf_3d_b;
    float* d_seat_proj = d_tile_all + tile_all_elems;
    float* d_global_term = d_seat_proj + seats_elems;
    kernels::launch_fused_desc_edit_bwd_fp32(
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        tile_all,
        pk.w_count,
        pk.w_red,
        is_edit ? params.fp32(ids.edit0_b) : nullptr,
        ws.fdesc_pre,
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

    float* d_tiles = ws.fd_branch;
    float* d_seats = d_tiles + tiles_elems;
    float* d_global_in = d_seats + seats_elems;

    cublas_.linear_bwd_dw_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        tiles_in,
        ws.shared_grads.d_w_tile_all,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        d_tile_all,
        pk.w_tile_all,
        d_tiles,
        false,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        seats_in,
        ws.shared_grads.d_w_seat,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch * kSeatTokens,
        W,
        W,
        d_seat_proj,
        pk.w_seat,
        d_seats,
        false,
        stream
    );
    kernels::launch_bias_grad_fp32(
        d_global_term,
        optim.grad(params, ids.desc_p0_b),
        batch,
        W,
        stream
    );
    cublas_.linear_bwd_dw_fp32(
        batch,
        W,
        2 * W,
        d_global_term,
        global_in,
        ws.shared_grads.d_w_global,
        false,
        stream
    );
    cublas_.linear_bwd_dx_fp32(
        batch,
        W,
        2 * W,
        d_global_term,
        pk.w_global,
        d_global_in,
        false,
        stream
    );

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

    kernels::launch_scatter_scorer_d_encoded_fp32(
        d_tiles,
        d_seats,
        d_global_in,
        ws.fd_encoded,
        batch,
        W,
        stream
    );

    // 3. Encoder FP32 Backward
    kernels::launch_ln_bwd_fp32(
        ws.fd_encoded,
        ws.fx_final,
        params.fp32(ids.norm_out_w),
        ws.norm_out_mean,
        ws.norm_out_rstd,
        ws.fd_res,
        optim.grad(params, ids.norm_out_w),
        optim.grad(params, ids.norm_out_b),
        BS,
        W,
        false,
        stream
    );
    const std::size_t bs_w = static_cast<std::size_t>(BS) * static_cast<std::size_t>(W);
    if (cfg.attn_res) {
        for (int s = 0; s <= num_segs; ++s) {
            cuda_check(
                cudaMemsetAsync(
                    ws.d_res_summaries[static_cast<std::size_t>(s)],
                    0,
                    bs_w * sizeof(float),
                    stream
                ),
                "attnres fp32 zero d_res_summaries"
            );
        }
        cuda_check(
            cudaMemsetAsync(ws.d_res_partial, 0, bs_w * sizeof(float), stream),
            "attnres fp32 zero d_res_partial"
        );
        kernels::AttnResPtrs<float> final_ptrs{};
        kernels::AttnResGradPtrs d_final_ptrs{};
        for (int i = 0; i <= num_segs; ++i) {
            final_ptrs.ptr[i] = ws.fres_summaries[static_cast<std::size_t>(i)];
            d_final_ptrs.ptr[i] = ws.d_res_summaries[static_cast<std::size_t>(i)];
        }
        kernels::launch_block_attnres_bwd_fp32(
            ws.fd_res,
            final_ptrs,
            num_segs + 1,
            params.fp32(ids.attn_res_q) +
                static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
            ws.res_alpha[static_cast<std::size_t>(cfg.depth)],
            ws.res_rms_inv[static_cast<std::size_t>(cfg.depth)],
            d_final_ptrs,
            optim.grad(params, ids.attn_res_q) +
                static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
            BS,
            W,
            stream
        );
    }

    for (int l = cfg.depth - 1; l >= 0; --l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b = ids.blocks[lu];
        const int r_s = l / r_seglen;
        const bool r_seg_start = (l % r_seglen) == 0;
        const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
        if (cfg.attn_res) {
            const float* src_g = r_seg_end ? ws.d_res_summaries[static_cast<std::size_t>(r_s + 1)]
                                           : ws.d_res_partial;
            cuda_check(
                cudaMemcpyAsync(
                    ws.fd_res,
                    src_g,
                    bs_w * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "attnres fp32 copy G to fd_res"
            );
            if (r_seg_end && !r_seg_start) {
                cuda_check(
                    cudaMemcpyAsync(
                        ws.d_res_partial,
                        ws.d_res_summaries[static_cast<std::size_t>(r_s + 1)],
                        bs_w * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ),
                    "attnres fp32 copy G to d_res_partial"
                );
            }
        }

        kernels::launch_ln_fwd_fp32(
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            params.fp32(b.norm_ff_b),
            ws.fd_aux,
            nullptr,
            nullptr,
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
            GemmEpilogue::GeluAuxBias,
            ws.fbuf_3d_b,
            stream
        );

        kernels::launch_bias_grad_fp32(ws.fd_res, optim.grad(params, b.ff2_b), BS, W, stream);
        cublas_.linear_bwd_dw_fp32(
            BS,
            W,
            F,
            ws.fd_res,
            ws.fbuf_3d_a,
            optim.grad(params, b.ff2_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            W,
            F,
            ws.fd_res,
            params.fp32(b.ff2_w),
            ws.fbuf_3d_a,
            false,
            stream
        );
        kernels::launch_dgelu_bgrad_fp32(
            ws.fbuf_3d_a,
            ws.fbuf_3d_b,
            ws.fbuf_3d_b,
            optim.grad(params, b.ff0_b),
            BS,
            F,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            BS,
            F,
            W,
            ws.fbuf_3d_b,
            ws.fd_aux,
            optim.grad(params, b.ff0_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            F,
            W,
            ws.fbuf_3d_b,
            params.fp32(b.ff0_w),
            ws.fd_branch,
            false,
            stream
        );
        kernels::launch_ln_bwd_fp32(
            ws.fd_branch,
            ws.fx_mid_blk[lu],
            params.fp32(b.norm_ff_w),
            ws.ln_ff_mean[lu],
            ws.ln_ff_rstd[lu],
            cfg.attn_res ? ws.fd_lnff_tmp : ws.fd_res,
            optim.grad(params, b.norm_ff_w),
            optim.grad(params, b.norm_ff_b),
            BS,
            W,
            !cfg.attn_res,
            stream
        );
        if (cfg.attn_res) {
            kernels::launch_f32_add_inplace(ws.fd_res, ws.fd_lnff_tmp, bs_w, stream);
        }

        kernels::launch_bias_grad_fp32(ws.fd_res, optim.grad(params, b.attn_out_b), BS, W, stream);
        const float* attn_out_in = ws.fattn_o[lu];
        if (cfg.gated_attn) {
            kernels::launch_g1_apply_gate_fp32(
                ws.fattn_o[lu],
                ws.attn_gate_probs[lu],
                ws.fd_aux,
                BS,
                W,
                cfg.heads,
                stream
            );
            attn_out_in = ws.fd_aux;
        }
        cublas_.linear_bwd_dw_fp32(
            BS,
            W,
            W,
            ws.fd_res,
            attn_out_in,
            optim.grad(params, b.attn_out_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            W,
            W,
            ws.fd_res,
            params.fp32(b.attn_out_w),
            ws.fd_branch,
            false,
            stream
        );
        if (cfg.gated_attn) {
            kernels::launch_g1_attn_gate_bwd_fp32(
                ws.fd_branch,
                ws.fattn_o[lu],
                ws.attn_gate_probs[lu],
                ws.fd_branch,
                ws.attn_gate_dz,
                optim.grad(params, b.attn_gate_b),
                BS,
                W,
                cfg.heads,
                stream
            );
        }

        kernels::launch_ln_fwd_fp32(
            ws.fx_in_blk[lu],
            params.fp32(b.norm_attn_w),
            params.fp32(b.norm_attn_b),
            ws.fd_aux,
            nullptr,
            nullptr,
            BS,
            W,
            stream
        );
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
        kernels::launch_attn_bwd_qkv_fp32(
            ws.fbuf_3d_a,
            ws.fd_branch,
            ws.attn_lse[lu],
            ws.fbuf_3d_b,
            batch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream
        );
        kernels::launch_bias_grad_fp32(
            ws.fbuf_3d_b,
            optim.grad(params, b.qkv_b),
            BS,
            3 * W,
            stream
        );
        cublas_.linear_bwd_dw_fp32(
            BS,
            3 * W,
            W,
            ws.fbuf_3d_b,
            ws.fd_aux,
            optim.grad(params, b.qkv_w),
            true,
            stream
        );
        cublas_.linear_bwd_dx_fp32(
            BS,
            3 * W,
            W,
            ws.fbuf_3d_b,
            params.fp32(b.qkv_w),
            ws.fd_branch,
            false,
            stream
        );
        float* dx_attn_target = cfg.attn_res ? ws.fd_lnff_tmp : ws.fd_res;
        kernels::launch_ln_bwd_fp32(
            ws.fd_branch,
            ws.fx_in_blk[lu],
            params.fp32(b.norm_attn_w),
            ws.ln_attn_mean[lu],
            ws.ln_attn_rstd[lu],
            dx_attn_target,
            optim.grad(params, b.norm_attn_w),
            optim.grad(params, b.norm_attn_b),
            BS,
            W,
            true,
            stream
        );
        if (cfg.gated_attn) {
            kernels::launch_g1_gate_proj_bwd_fp32(
                ws.attn_gate_dz,
                ws.fx_in_blk[lu],
                params.fp32(b.attn_gate_w),
                dx_attn_target,
                optim.grad(params, b.attn_gate_w),
                BS,
                W,
                cfg.heads,
                stream
            );
        }
        if (cfg.attn_res) {
            kernels::AttnResPtrs<float> res_ptrs{};
            kernels::AttnResGradPtrs d_res_ptrs{};
            for (int i = 0; i <= r_s; ++i) {
                res_ptrs.ptr[i] = ws.fres_summaries[static_cast<std::size_t>(i)];
                d_res_ptrs.ptr[i] = ws.d_res_summaries[static_cast<std::size_t>(i)];
            }
            int n_src = r_s + 1;
            if (!r_seg_start) {
                res_ptrs.ptr[n_src] = ws.fres_partial[lu - 1U];
                d_res_ptrs.ptr[n_src] = ws.d_res_partial;
                ++n_src;
            }
            kernels::launch_block_attnres_bwd_fp32(
                ws.fd_lnff_tmp,
                res_ptrs,
                n_src,
                params.fp32(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                ws.res_alpha[lu],
                ws.res_rms_inv[lu],
                d_res_ptrs,
                optim.grad(params, ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                BS,
                W,
                stream
            );
        }
    }
    if (cfg.attn_res) {
        cuda_check(
            cudaMemcpyAsync(
                ws.fd_res,
                ws.d_res_summaries[0],
                bs_w * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "attnres fp32 copy d_b0"
        );
    }

    kernels::launch_ln_bwd_fp32(
        ws.fd_res,
        ws.fx_pre_in,
        params.fp32(ids.norm_in_w),
        ws.norm_in_mean,
        ws.norm_in_rstd,
        ws.fd_branch,
        optim.grad(params, ids.norm_in_w),
        optim.grad(params, ids.norm_in_b),
        BS,
        W,
        false,
        stream
    );
    kernels::launch_role_table_bwd_fp32(
        ws.fd_branch,
        optim.grad(params, ids.role_suit),
        optim.grad(params, ids.role_rank),
        optim.grad(params, ids.role_honor),
        optim.grad(params, ids.role_seat),
        optim.grad(params, ids.role_match),
        batch,
        W,
        stream
    );
    kernels::launch_bias_grad_fp32(ws.fd_branch, optim.grad(params, ids.features_b), BS, W, stream);
    cublas_.linear_bwd_dw_fp32(
        BS,
        W,
        kTokenWidth,
        ws.fd_branch,
        tokens_fp32,
        optim.grad(params, ids.features_w),
        true,
        stream
    );
}

}  // namespace hydra3
