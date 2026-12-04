#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"

namespace hydra3::detail {

void backward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyOptimState& optim,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    cudaStream_t aux_stream,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const int enc_chunks = (batch >= 768 && (batch % 32) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    const bool run_qkv_fp8 = run_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32);
    const bool run_mxfp8_fused = run_qkv_fp8 && (W == 128) && (F > 0) && ((F % 128) == 0) &&
        kernels::mxfp8_fused_gemm_available();
    const bool use_ff0_pre_i8 = run_fp8 &&
        (run_mxfp8_fused || ((ws.ff0_pre_scratch != nullptr) && (b_ch * 2 <= ws.max_batch())));
    const auto& sc = ws.fp8_scales;
    const int s_qkv_base = cfg.depth * 4 + 5;
    const int bwd_base = cfg.depth * 5 + 5;
    const bool can_fork = (aux_stream != nullptr) && (ev_fork != nullptr) && (ev_join != nullptr);
    auto fork_aux = [&]() {
        cuda_check(cudaEventRecord(ev_fork, stream), "enc_bwd fork record");
        cuda_check(cudaStreamWaitEvent(aux_stream, ev_fork, 0), "enc_bwd fork wait");
    };
    auto join_aux = [&]() {
        cuda_check(cudaEventRecord(ev_join, aux_stream), "enc_bwd join record");
        cuda_check(cudaStreamWaitEvent(stream, ev_join, 0), "enc_bwd join wait");
    };

    // Encoder backward with all forward activations saved (zero recompute).
    const bool use_fused_dgelu_bgrad = cublas.is_prepared(
        GemmKey{bs_ch, F, W, GemmDtype::BF16, false, false, GemmEpilogue::DgeluBgrad, false}
    );

    // Run the norm_out backward once across the full batch, so x_final and
    // d_encoded in stage_pool are completely dead before buf_3d_a reuses that
    // memory. In FP8 mode, also emit E5M2 fp8_grad_res for the top block.
    const bool norm_out_fp8 = run_fp8 && (cfg.depth > 0);
    const int s_last_ff = bwd_base + (cfg.depth - 1) * 4 + 0;
    kernels::launch_ln_bwd_bf16(
        ws.d_encoded,
        ws.x_final,
        params.bf16(ids.norm_out_w),
        ws.norm_out_mean,
        ws.norm_out_rstd,
        ws.d_res,
        optim.grad(params, ids.norm_out_w),
        optim.grad(params, ids.norm_out_b),
        BS,
        W,
        false,
        stream,
        (cfg.depth > 0)
            ? optim.grad(params, ids.blocks[static_cast<std::size_t>(cfg.depth - 1)].ff2_b)
            : nullptr,
        norm_out_fp8 ? ws.fp8_grad_res : nullptr,
        norm_out_fp8 ? (sc.inv_scale + s_last_ff) : nullptr,
        norm_out_fp8 ? (sc.amax_cur + s_last_ff) : nullptr,
        ws.ln_bwd_partial
    );

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t ff_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(F);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);
        __nv_bfloat16* d_res_c = ws.d_res + row_off;
        std::uint8_t* fp8_grad_res_c = run_fp8 ? (ws.fp8_grad_res + row_off) : nullptr;

        for (int l = cfg.depth - 1; l >= 0; --l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];

            if (run_fp8) {
                const auto& fb = params.fp8().blocks[lu];
                const int sf = l * 4;
                const int sb = bwd_base + l * 4;

                // FFN backward in FP8 E5M2 x E4M3 (zero separate quantize passes).
                // Overlap each custom MXFP8 dW on aux_stream with the concurrent dX
                // chain on stream (disjoint outputs; joined before buffer reuse).
                const bool fork_dw = run_mxfp8_fused && can_fork;
                if (run_mxfp8_fused) {
                    if (fork_dw) {
                        fork_aux();
                    }
                    kernels::launch_mxfp8_dw_fp32(
                        fp8_grad_res_c,
                        sc.scale + sb + 0,
                        ws.ff0_act_fp8[lu] + ff_off,
                        sc.scale + sf + 3,
                        optim.grad(params, b.ff2_w),
                        bs_ch,
                        W,
                        F,
                        true,
                        fork_dw ? aux_stream : stream
                    );
                } else {
                    cublas.linear_bwd_dw_fp8_f32(
                        bs_ch,
                        W,
                        F,
                        fp8_grad_res_c,
                        sc.scale + sb + 0,
                        ws.ff0_act_fp8[lu] + ff_off,
                        sc.scale + sf + 3,
                        optim.grad(params, b.ff2_w),
                        true,
                        stream
                    );
                }
                if (run_mxfp8_fused) {
                    kernels::launch_mxfp8_ff1_dx_dgelu_bgrad_e5m2(
                        fp8_grad_res_c,
                        sc.scale + sb + 0,
                        fb.ff2_wt,
                        fb.s_ff2_w,
                        ws.ff0_pre_i8[lu] + ff_off,
                        ws.fp8_grad_a,
                        optim.grad(params, b.ff0_b),
                        sc.inv_scale + sb + 1,
                        sc.amax_cur + sb + 1,
                        bs_ch,
                        F,
                        stream
                    );
                } else {
                    cublas.linear_bwd_dx_fp8(
                        bs_ch,
                        W,
                        F,
                        fp8_grad_res_c,
                        sc.scale + sb + 0,
                        fb.ff2_w,
                        fb.s_ff2_w,
                        ws.buf_3d_a,
                        false,
                        stream
                    );
                    if (use_ff0_pre_i8) {
                        kernels::launch_dgelu_bgrad_i8_to_fp8_e5m2(
                            ws.buf_3d_a,
                            ws.ff0_pre_i8[lu] + ff_off,
                            ws.fp8_grad_a,
                            optim.grad(params, b.ff0_b),
                            sc.inv_scale + sb + 1,
                            sc.amax_cur + sb + 1,
                            bs_ch,
                            F,
                            stream
                        );
                    } else {
                        kernels::launch_dgelu_bgrad_bf16_to_fp8_e5m2(
                            ws.buf_3d_a,
                            ws.ff0_pre[lu] + ff_off,
                            ws.fp8_grad_a,
                            optim.grad(params, b.ff0_b),
                            sc.inv_scale + sb + 1,
                            sc.amax_cur + sb + 1,
                            bs_ch,
                            F,
                            stream
                        );
                    }
                }
                if (fork_dw) {
                    join_aux();
                }
                if (run_mxfp8_fused) {
                    if (fork_dw) {
                        fork_aux();
                    }
                    kernels::launch_mxfp8_dw_fp32(
                        ws.fp8_grad_a,
                        sc.scale + sb + 1,
                        ws.ln_ff_fp8[lu] + row_off,
                        sc.scale + sf + 2,
                        optim.grad(params, b.ff0_w),
                        bs_ch,
                        F,
                        W,
                        true,
                        fork_dw ? aux_stream : stream
                    );
                } else {
                    cublas.linear_bwd_dw_fp8_f32(
                        bs_ch,
                        F,
                        W,
                        ws.fp8_grad_a,
                        sc.scale + sb + 1,
                        ws.ln_ff_fp8[lu] + row_off,
                        sc.scale + sf + 2,
                        optim.grad(params, b.ff0_w),
                        true,
                        stream
                    );
                }
                if (run_mxfp8_fused && F == 384) {
                    kernels::launch_mxfp8_k384_dx_ln_bwd(
                        ws.fp8_grad_a,
                        sc.scale + sb + 1,
                        fb.ff0_wt,
                        fb.s_ff0_w,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        d_res_c,
                        optim.grad(params, b.norm_ff_w),
                        optim.grad(params, b.norm_ff_b),
                        optim.grad(params, b.attn_out_b),
                        fp8_grad_res_c,
                        sc.inv_scale + sb + 2,
                        sc.amax_cur + sb + 2,
                        bs_ch,
                        stream
                    );
                } else {
                    cublas.linear_bwd_dx_fp8(
                        bs_ch,
                        F,
                        W,
                        ws.fp8_grad_a,
                        sc.scale + sb + 1,
                        fb.ff0_w,
                        fb.s_ff0_w,
                        ws.d_branch,
                        false,
                        stream
                    );
                    kernels::launch_ln_bwd_bf16(
                        ws.d_branch,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        d_res_c,
                        optim.grad(params, b.norm_ff_w),
                        optim.grad(params, b.norm_ff_b),
                        bs_ch,
                        W,
                        true,
                        stream,
                        optim.grad(params, b.attn_out_b),
                        fp8_grad_res_c,
                        sc.inv_scale + sb + 2,
                        sc.amax_cur + sb + 2,
                        ws.ln_bwd_partial
                    );
                }

                if (fork_dw) {
                    join_aux();
                }

                // Attention backward in FP8 E5M2 x E4M3 (zero separate quantize passes).
                if (run_mxfp8_fused) {
                    if (fork_dw) {
                        fork_aux();
                    }
                    kernels::launch_mxfp8_dw_fp32(
                        fp8_grad_res_c,
                        sc.scale + sb + 2,
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + sf + 1,
                        optim.grad(params, b.attn_out_w),
                        bs_ch,
                        W,
                        W,
                        true,
                        fork_dw ? aux_stream : stream
                    );
                } else {
                    cublas.linear_bwd_dw_fp8_f32(
                        bs_ch,
                        W,
                        W,
                        fp8_grad_res_c,
                        sc.scale + sb + 2,
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + sf + 1,
                        optim.grad(params, b.attn_out_w),
                        true,
                        stream
                    );
                }
                if (run_mxfp8_fused) {
                    kernels::launch_mxfp8_k128_dx_bf16(
                        fp8_grad_res_c,
                        sc.scale + sb + 2,
                        fb.attn_out_wt,
                        fb.s_attn_out_w,
                        ws.d_branch,
                        bs_ch,
                        stream
                    );
                } else {
                    cublas.linear_bwd_dx_fp8(
                        bs_ch,
                        W,
                        W,
                        fp8_grad_res_c,
                        sc.scale + sb + 2,
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        ws.d_branch,
                        false,
                        stream
                    );
                }
                if (run_qkv_fp8) {
                    const int s_qkv = s_qkv_base + l;
                    kernels::launch_attn_bwd_qkv_fp8_e4m3_to_fp8_e5m2(
                        ws.qkv_fp8[lu] + qkv_off,
                        sc.scale + s_qkv,
                        ws.d_branch,
                        ws.attn_lse[lu] + lse_off,
                        ws.fp8_grad_a,
                        sc.inv_scale + sb + 3,
                        sc.amax_cur + sb + 3,
                        b_ch,
                        kTokenCount,
                        cfg.heads,
                        cfg.head_dim(),
                        stream,
                        optim.grad(params, b.qkv_b)
                    );
                } else {
                    kernels::launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
                        ws.qkv_saved[lu] + qkv_off,
                        ws.d_branch,
                        ws.attn_lse[lu] + lse_off,
                        ws.fp8_grad_a,
                        sc.inv_scale + sb + 3,
                        sc.amax_cur + sb + 3,
                        b_ch,
                        kTokenCount,
                        cfg.heads,
                        cfg.head_dim(),
                        stream,
                        optim.grad(params, b.qkv_b),
                        params.bf16(b.qkv_b)
                    );
                }
                if (fork_dw) {
                    join_aux();
                }
                if (run_mxfp8_fused) {
                    if (fork_dw) {
                        fork_aux();
                    }
                    kernels::launch_mxfp8_dw_fp32(
                        ws.fp8_grad_a,
                        sc.scale + sb + 3,
                        ws.ln_attn_fp8[lu] + row_off,
                        sc.scale + sf + 0,
                        optim.grad(params, b.qkv_w),
                        bs_ch,
                        3 * W,
                        W,
                        true,
                        fork_dw ? aux_stream : stream
                    );
                } else {
                    cublas.linear_bwd_dw_fp8_f32(
                        bs_ch,
                        3 * W,
                        W,
                        ws.fp8_grad_a,
                        sc.scale + sb + 3,
                        ws.ln_attn_fp8[lu] + row_off,
                        sc.scale + sf + 0,
                        optim.grad(params, b.qkv_w),
                        true,
                        stream
                    );
                }
                const int s_next_ff = bwd_base + (l - 1) * 4 + 0;
                if (run_mxfp8_fused) {
                    kernels::launch_mxfp8_k384_dx_ln_bwd(
                        ws.fp8_grad_a,
                        sc.scale + sb + 3,
                        fb.qkv_wt,
                        fb.s_qkv_w,
                        ws.x_in_blk[lu] + row_off,
                        params.bf16(b.norm_attn_w),
                        ws.ln_attn_mean[lu] + stat_off,
                        ws.ln_attn_rstd[lu] + stat_off,
                        d_res_c,
                        optim.grad(params, b.norm_attn_w),
                        optim.grad(params, b.norm_attn_b),
                        (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
                        (l > 0) ? fp8_grad_res_c : nullptr,
                        (l > 0) ? (sc.inv_scale + s_next_ff) : nullptr,
                        (l > 0) ? (sc.amax_cur + s_next_ff) : nullptr,
                        bs_ch,
                        stream
                    );
                } else {
                    cublas.linear_bwd_dx_fp8(
                        bs_ch,
                        3 * W,
                        W,
                        ws.fp8_grad_a,
                        sc.scale + sb + 3,
                        fb.qkv_w,
                        fb.s_qkv_w,
                        ws.d_branch,
                        false,
                        stream
                    );
                    kernels::launch_ln_bwd_bf16(
                        ws.d_branch,
                        ws.x_in_blk[lu] + row_off,
                        params.bf16(b.norm_attn_w),
                        ws.ln_attn_mean[lu] + stat_off,
                        ws.ln_attn_rstd[lu] + stat_off,
                        d_res_c,
                        optim.grad(params, b.norm_attn_w),
                        optim.grad(params, b.norm_attn_b),
                        bs_ch,
                        W,
                        true,
                        stream,
                        (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
                        (l > 0) ? fp8_grad_res_c : nullptr,
                        (l > 0) ? (sc.inv_scale + s_next_ff) : nullptr,
                        (l > 0) ? (sc.amax_cur + s_next_ff) : nullptr,
                        ws.ln_bwd_partial
                    );
                }
                if (fork_dw) {
                    join_aux();
                }
                continue;
            }

            // FFN backward using saved ff0_act, ff0_pre, and ln_ff_out.
            cublas.linear_bwd_dw_bf16_f32(
                bs_ch,
                W,
                F,
                d_res_c,
                ws.ff0_act[lu] + ff_off,
                optim.grad(params, b.ff2_w),
                true,
                stream
            );
            if (use_fused_dgelu_bgrad) {
                cublas.linear_bwd_dx_dgelu_bgrad_bf16(
                    bs_ch,
                    W,
                    F,
                    d_res_c,
                    params.bf16(b.ff2_w),
                    ws.ff0_pre[lu] + ff_off,
                    ws.buf_3d_a,
                    ws.d_bgrad_bf16,
                    stream
                );
                kernels::launch_bf16_add_to_fp32(
                    ws.d_bgrad_bf16,
                    optim.grad(params, b.ff0_b),
                    static_cast<std::size_t>(F),
                    stream
                );
            } else {
                cublas.linear_bwd_dx_bf16(
                    bs_ch,
                    W,
                    F,
                    d_res_c,
                    params.bf16(b.ff2_w),
                    ws.buf_3d_a,
                    false,
                    stream
                );
                kernels::launch_dgelu_bgrad_bf16(
                    ws.buf_3d_a,
                    ws.ff0_pre[lu] + ff_off,
                    ws.buf_3d_a,
                    optim.grad(params, b.ff0_b),
                    bs_ch,
                    F,
                    stream
                );
            }
            cublas.linear_bwd_dw_bf16_f32(
                bs_ch,
                F,
                W,
                ws.buf_3d_a,
                ws.ln_ff_out[lu] + row_off,
                optim.grad(params, b.ff0_w),
                true,
                stream
            );
            cublas.linear_bwd_dx_bf16(
                bs_ch,
                F,
                W,
                ws.buf_3d_a,
                params.bf16(b.ff0_w),
                ws.d_branch,
                false,
                stream
            );
            kernels::launch_ln_bwd_bf16(
                ws.d_branch,
                ws.x_mid_blk[lu] + row_off,
                params.bf16(b.norm_ff_w),
                ws.ln_ff_mean[lu] + stat_off,
                ws.ln_ff_rstd[lu] + stat_off,
                d_res_c,
                optim.grad(params, b.norm_ff_w),
                optim.grad(params, b.norm_ff_b),
                bs_ch,
                W,
                true,
                stream,
                optim.grad(params, b.attn_out_b),
                nullptr,
                nullptr,
                nullptr,
                ws.ln_bwd_partial
            );

            // Attention backward (attn_out_b fused above; qkv_b fused into attn_bwd).
            cublas.linear_bwd_dw_bf16_f32(
                bs_ch,
                W,
                W,
                d_res_c,
                ws.attn_o[lu] + row_off,
                optim.grad(params, b.attn_out_w),
                true,
                stream
            );
            cublas.linear_bwd_dx_bf16(
                bs_ch,
                W,
                W,
                d_res_c,
                params.bf16(b.attn_out_w),
                ws.d_branch,
                false,
                stream
            );
            kernels::launch_attn_bwd_qkv_bf16(
                ws.qkv_saved[lu] + qkv_off,
                ws.d_branch,
                ws.attn_lse[lu] + lse_off,
                ws.buf_3d_a,
                b_ch,
                kTokenCount,
                cfg.heads,
                cfg.head_dim(),
                stream,
                optim.grad(params, b.qkv_b),
                params.bf16(b.qkv_b)
            );
            cublas.linear_bwd_dw_bf16_f32(
                bs_ch,
                3 * W,
                W,
                ws.buf_3d_a,
                ws.ln_attn_out[lu] + row_off,
                optim.grad(params, b.qkv_w),
                true,
                stream
            );
            cublas.linear_bwd_dx_bf16(
                bs_ch,
                3 * W,
                W,
                ws.buf_3d_a,
                params.bf16(b.qkv_w),
                ws.d_branch,
                false,
                stream
            );
            kernels::launch_ln_bwd_bf16(
                ws.d_branch,
                ws.x_in_blk[lu] + row_off,
                params.bf16(b.norm_attn_w),
                ws.ln_attn_mean[lu] + stat_off,
                ws.ln_attn_rstd[lu] + stat_off,
                d_res_c,
                optim.grad(params, b.norm_attn_w),
                optim.grad(params, b.norm_attn_b),
                bs_ch,
                W,
                true,
                stream,
                (l > 0) ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
                nullptr,
                nullptr,
                nullptr,
                ws.ln_bwd_partial
            );
        }

        // Run norm_in, role, and features backward passes from the saved x_pre_in.
        kernels::launch_ln_bwd_bf16(
            d_res_c,
            ws.x_pre_in + row_off,
            params.bf16(ids.norm_in_w),
            ws.norm_in_mean + stat_off,
            ws.norm_in_rstd + stat_off,
            ws.d_branch,
            optim.grad(params, ids.norm_in_w),
            optim.grad(params, ids.norm_in_b),
            bs_ch,
            W,
            false,
            stream,
            optim.grad(params, ids.features_b),
            nullptr,
            nullptr,
            nullptr,
            ws.ln_bwd_partial
        );
        if (can_fork) {
            fork_aux();
        }
        kernels::launch_role_table_bwd_bf16(
            ws.d_branch,
            optim.grad(params, ids.role_suit),
            optim.grad(params, ids.role_rank),
            optim.grad(params, ids.role_honor),
            optim.grad(params, ids.role_seat),
            optim.grad(params, ids.role_match),
            b_ch,
            W,
            can_fork ? aux_stream : stream
        );
        cublas.linear_bwd_dw_bf16_f32(
            bs_ch,
            W,
            kTokenWidth,
            ws.d_branch,
            tokens_bf16 + tok_off,
            optim.grad(params, ids.features_w),
            true,
            stream
        );
        if (can_fork) {
            join_aux();
        }
    }
    if (run_fp8) {
        kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
    }
}

}  // namespace hydra3::detail
