#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/trainer_internal.hpp"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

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
    cudaEvent_t ev_join,
    CublasLtContext* cublas_aux,
    const G4EncBwdEvents* g4_ev
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const int enc_chunks = encoder_chunk_count(cfg, batch, run_fp8, true);
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    const bool run_qkv_fp8 = should_use_qkv_fp8(cfg, run_fp8);
    const bool run_mxfp8_fused = run_qkv_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32) &&
        !cfg.gated_attn && (W == 128) && (F > 0) && ((F % 128) == 0) && !cfg.attn_res &&
        kernels::mxfp8_fused_gemm_available();
    if (!run_fp8 && ws.fp8_only_acts) {
        throw std::runtime_error(
            "PolicyTrainWorkspace allocated for FP8-only activations cannot run BF16 encoder"
        );
    }
    const bool use_sm120a_ffn =
        run_fp8 && !run_mxfp8_fused && kernels::sm120a_ffn_fused_supported(bs_ch, W, F);
    const bool use_ff0_pre_i8 = run_fp8 && (ws.ff0_pre_scratch != nullptr) &&
        (run_mxfp8_fused || use_sm120a_ffn || (enc_chunks == 1) || (b_ch * 2 <= ws.max_batch()));
    const auto& sc = ws.fp8_scales;
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;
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

    // Run norm_out backward (+ final Block AttnRes backward when enabled) across all chunks
    // before the layer loop so x_final and d_encoded in stage_pool are dead before buf_3d_a
    // reuses that memory. Emits top-layer ff2_b grad and FP8 E5M2 fp8_grad_res when applicable.
    const int s_last_ff = fp8_bwd_slot(cfg.depth, cfg.depth - 1, Fp8BwdSlot::DResFf);
    const bool use_g4_defer_ar = detail::g4_deferred_attnres_eligible(
        cfg,
        ws,
        bs_ch,
        run_fp8,
        run_mxfp8_fused,
        can_fork,
        g4_ev
    );
    ws.g4_defer_attnres_active = use_g4_defer_ar;
    if (cfg.attn_res) {
        kernels::AttnResPtrs<__nv_bfloat16> final_ptrs{};
        kernels::AttnResGradBf16Ptrs d_final_ptrs{};
        const bool has_top = (cfg.depth > 0);
        const bool top_fp8 = run_fp8 && has_top;
        for (int c = 0; c < enc_chunks; ++c) {
            const std::size_t row_off = static_cast<std::size_t>(c) *
                static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(W);
            const std::size_t stat_off =
                static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
            const std::size_t stat5_off = stat_off * 5U;
            if (use_g4_defer_ar &&
                detail::launch_g4_deferred_attnres_final_bwd(
                    params,
                    optim,
                    ws,
                    c,
                    bs_ch,
                    top_fp8,
                    stream
                )) {
                continue;
            }
            ws.g4_defer_attnres_active = false;
            for (int i = 0; i <= num_segs; ++i) {
                final_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
                d_final_ptrs.ptr[i] =
                    ws.d_res_summaries_bf16[static_cast<std::size_t>(i)] + row_off;
            }
            kernels::launch_ln_bwd_norm_out_final_attnres_bwd_bf16(
                ws.d_encoded + row_off,
                params.bf16(ids.norm_out_w),
                ws.norm_out_mean + stat_off,
                ws.norm_out_rstd + stat_off,
                optim.grad(params, ids.norm_out_w),
                optim.grad(params, ids.norm_out_b),
                final_ptrs,
                num_segs + 1,
                params.bf16(ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                ws.res_alpha[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                ws.res_rms_inv[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                d_final_ptrs,
                optim.grad(params, ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                bs_ch,
                W,
                stream,
                top_fp8 ? (ws.fp8_grad_res + row_off) : nullptr,
                has_top
                    ? optim.grad(params, ids.blocks[static_cast<std::size_t>(cfg.depth - 1)].ff2_b)
                    : nullptr,
                top_fp8 ? (sc.inv_scale + s_last_ff) : nullptr,
                top_fp8 ? (sc.amax_cur + s_last_ff) : nullptr
            );
        }
    } else {
        const bool norm_out_fp8 = run_fp8 && (cfg.depth > 0);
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
    }

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t stat5_off = stat_off * 5U;
        const std::size_t gate_off = stat_off * static_cast<std::size_t>(cfg.heads);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t ff_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(F);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);
        __nv_bfloat16* d_res_c = ws.d_res + row_off;
        std::uint8_t* fp8_grad_res_c = run_fp8 ? (ws.fp8_grad_res + row_off) : nullptr;

        bool ran_g4_chunk = false;
        if (run_fp8 && !run_mxfp8_fused && query_device_profile().is_g4 && can_fork &&
            g4_ev != nullptr) {
            CublasLtContext& aux_ctx = (cublas_aux != nullptr)
                ? *cublas_aux
                : ((ws.cublas_aux_ptr != nullptr) ? *ws.cublas_aux_ptr : cublas);
            ran_g4_chunk = backward_bf16_encoder_fp8_chunk_g4(
                cublas,
                aux_ctx,
                params,
                optim,
                ws,
                c,
                b_ch,
                bs_ch,
                run_qkv_fp8,
                use_ff0_pre_i8,
                stream,
                aux_stream,
                *g4_ev
            );
        }

        for (int l = ran_g4_chunk ? -1 : (cfg.depth - 1); l >= 0; --l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            __nv_bfloat16* d_res_sum_c = cfg.attn_res
                ? (ws.d_res_summaries_bf16[static_cast<std::size_t>(r_s + 1)] + row_off)
                : d_res_c;

            if (run_fp8) {
                (void)backward_bf16_encoder_fp8_layer(
                    cublas,
                    params,
                    optim,
                    ws,
                    l,
                    c,
                    b_ch,
                    bs_ch,
                    run_qkv_fp8,
                    run_mxfp8_fused,
                    use_ff0_pre_i8,
                    stream,
                    aux_stream,
                    ev_fork,
                    ev_join
                );
            } else {
                const bool acc_dw = !(ws.overwrite_enc_dw_on_c0 && (c == 0));
                // FFN backward using saved ff0_act, ff0_pre, and ln_ff_out.
                cublas.linear_bwd_dw_bf16_f32(
                    bs_ch,
                    W,
                    F,
                    d_res_sum_c,
                    ws.ff0_act[lu] + ff_off,
                    optim.grad(params, b.ff2_w),
                    acc_dw,
                    stream
                );
                if (use_fused_dgelu_bgrad) {
                    cublas.linear_bwd_dx_dgelu_bgrad_bf16(
                        bs_ch,
                        W,
                        F,
                        d_res_sum_c,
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
                        d_res_sum_c,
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
                    acc_dw,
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
                if (cfg.attn_res) {
                    kernels::launch_ln_bwd_attnres_normff_bf16(
                        ws.d_branch,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        ws.d_lnff_tmp + row_off,
                        d_res_sum_c,
                        d_res_c,
                        optim.grad(params, b.norm_ff_w),
                        optim.grad(params, b.norm_ff_b),
                        optim.grad(params, b.attn_out_b),
                        nullptr,
                        nullptr,
                        nullptr,
                        bs_ch,
                        W,
                        stream,
                        ws.ln_bwd_partial
                    );
                } else {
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
                }

                // Attention backward (attn_out_b fused above; qkv_b fused into attn_bwd).
                const __nv_bfloat16* attn_out_in = ws.attn_o[lu] + row_off;
                if (cfg.gated_attn) {
                    kernels::launch_g1_apply_gate_bf16(
                        ws.attn_o[lu] + row_off,
                        ws.attn_gate_probs[lu] + gate_off,
                        ws.d_aux,
                        bs_ch,
                        W,
                        cfg.heads,
                        stream
                    );
                    attn_out_in = ws.d_aux;
                }
                cublas.linear_bwd_dw_bf16_f32(
                    bs_ch,
                    W,
                    W,
                    d_res_c,
                    attn_out_in,
                    optim.grad(params, b.attn_out_w),
                    acc_dw,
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
                if (cfg.gated_attn) {
                    kernels::launch_g1_attn_gate_bwd_bf16(
                        ws.d_branch,
                        ws.attn_o[lu] + row_off,
                        ws.attn_gate_probs[lu] + gate_off,
                        ws.d_branch,
                        ws.attn_gate_dz + gate_off,
                        optim.grad(params, b.attn_gate_b),
                        bs_ch,
                        W,
                        cfg.heads,
                        stream
                    );
                }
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
                    acc_dw,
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
                if (!cfg.attn_res) {
                    if (cfg.gated_attn) {
                        kernels::launch_g1_gate_proj_bwd_bf16(
                            ws.attn_gate_dz + gate_off,
                            ws.x_in_blk[lu] + row_off,
                            params.bf16(b.attn_gate_w),
                            d_res_c,
                            optim.grad(params, b.attn_gate_w),
                            bs_ch,
                            W,
                            cfg.heads,
                            stream
                        );
                    }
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
            }
            if (cfg.attn_res) {
                kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
                kernels::AttnResGradBf16Ptrs d_res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
                    d_res_ptrs.ptr[i] =
                        ws.d_res_summaries_bf16[static_cast<std::size_t>(i)] + row_off;
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src] = ws.res_partial[lu - 1U] + row_off;
                    d_res_ptrs.ptr[n_src] = d_res_sum_c;
                    ++n_src;
                }
                const bool has_prev = (l > 0);
                const bool emit_next_fp8 = run_fp8 && has_prev;
                const int s_prev_ff = fp8_bwd_slot(cfg.depth, l - 1, Fp8BwdSlot::DResFf);
                kernels::launch_ln_bwd_attnres_bwd_bf16(
                    ws.d_branch,
                    ws.d_lnff_tmp + row_off,
                    params.bf16(b.norm_attn_w),
                    ws.ln_attn_mean[lu] + stat_off,
                    ws.ln_attn_rstd[lu] + stat_off,
                    optim.grad(params, b.norm_attn_w),
                    optim.grad(params, b.norm_attn_b),
                    cfg.gated_attn ? (ws.attn_gate_dz + gate_off) : nullptr,
                    cfg.gated_attn ? params.bf16(b.attn_gate_w) : nullptr,
                    cfg.gated_attn ? cfg.heads : 0,
                    res_ptrs,
                    n_src,
                    params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                    ws.res_alpha[lu] + stat5_off,
                    ws.res_rms_inv[lu] + stat5_off,
                    d_res_ptrs,
                    optim.grad(params, ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                    bs_ch,
                    W,
                    false,
                    stream,
                    emit_next_fp8 ? fp8_grad_res_c : nullptr,
                    has_prev ? optim.grad(params, ids.blocks[lu - 1U].ff2_b) : nullptr,
                    emit_next_fp8 ? (sc.inv_scale + s_prev_ff) : nullptr,
                    emit_next_fp8 ? (sc.amax_cur + s_prev_ff) : nullptr
                );
                if (cfg.gated_attn) {
                    kernels::launch_g1_gate_proj_dw_bf16(
                        ws.attn_gate_dz + gate_off,
                        (l == 0) ? (ws.res_summaries[0] + row_off) : (ws.x_in_blk[lu] + row_off),
                        optim.grad(params, b.attn_gate_w),
                        bs_ch,
                        W,
                        cfg.heads,
                        stream
                    );
                }
            }
            // Join deferred QKV_dW from aux_stream after fused norm_attn + attnres_bwd
            // and gate_proj_dw complete so QKV_dW overlaps with them.
            if (run_fp8 && !run_mxfp8_fused && can_fork) {
                join_aux();
            }
        }

        // Run norm_in, role, and features backward passes from the saved x_pre_in.
        kernels::launch_ln_bwd_bf16(
            cfg.attn_res ? (ws.d_res_summaries_bf16[0] + row_off) : d_res_c,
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
        if (can_fork) {
            join_aux();
        }
    }
    ws.g4_defer_attnres_active = false;
    if (run_fp8) {
        kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
    }
}

}  // namespace hydra3::detail
