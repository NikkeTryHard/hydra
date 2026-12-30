#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_stem_subchunk(V72BwdContext& ctx, V72BwdSubchunkState& st) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const int S = ctx.S;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const bool has_eg = ctx.bb.has_eg;
    const Sz r0 = st.r0;
    const Sz rw_c = st.rw_c;
    const int rc = st.rc;
    const int bc = st.bc;
    Bf16* d_stem_pre_dst = st.d_stem_pre_dst;
    bool& dw_stream_used = st.dw_stream_used;
    cudaStream_t stream = ctx.stream;
    cudaStream_t dw_stream = ctx.dw_stream;
    // 6a. Stem RMSNorm, Pos-Emb & Event-GRU Projection Backward (chunked; w_stem dW runs
    //     after the chunk/multi-subchunk graph so captured graphs stay 100% independent of
    //     varying minibatch in.tokens_bf16 pointers).
    v72_bwd_run_rmsnorm_bwd(
        ctx,
        {rc, W, cfg.rms_eps},
        {ws.d_res_hist[0],
         ws.stem_pre + r0 * wu,
         params.bf16.gamma_stem,
         ws.stem_rstd + r0,
         d_stem_pre_dst,
         params.grad.gamma_stem}
    );
    const bool use_vec_stem_pos =
        ((W & 7) == 0 && W >= 8 && W <= 2048 &&
         (reinterpret_cast<std::uintptr_t>(d_stem_pre_dst) & 15U) == 0U);
    if (use_vec_stem_pos) {
        const int chunks_b = (bc >= 32) ? std::min(16, bc / 32) : 1;
        const dim3 pos_grid(static_cast<unsigned int>(chunks_b), static_cast<unsigned int>(S));
        v72_stem_pos_bwd_kernel<<<pos_grid, 256U, 0U, stream>>>(
            d_stem_pre_dst,
            params.grad.pos_emb,
            bc,
            W
        );
    } else {
        const dim3 pos_grid(
            static_cast<unsigned int>((W + 255) / 256),
            static_cast<unsigned int>(S)
        );
        v72_stem_pos_bwd_scalar_kernel<<<pos_grid, 256U, 0U, stream>>>(
            d_stem_pre_dst,
            params.grad.pos_emb,
            bc,
            W
        );
    }
    if (has_eg) {
        const int De2 = 2 * cfg.event_dim;
        const Sz de2u = static_cast<Sz>(De2);
        if (use_stream_dw) {
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                "v72 gh200 eg dw ready"
            );
            detail::ck_cuda(
                cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                "v72 gh200 eg dw wait"
            );
            ctx.run_dw_gemm(
                rc,
                W,
                De2,
                d_stem_pre_dst,
                ws.eg_tokens_2d_bf16 + r0 * de2u,
                params.grad.eg_w_out_proj,
                dw_stream
            );
            dw_stream_used = true;
        } else {
            detail::gemm_dw_bf16_accum_f32(
                ws,
                rc,
                W,
                De2,
                d_stem_pre_dst,
                ws.eg_tokens_2d_bf16 + r0 * de2u,
                params.grad.eg_w_out_proj
            );
        }
        detail::lt_gemm_bf16(
            ws,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            De2,
            rc,
            W,
            params.bf16.eg_w_out_proj,
            De2,
            d_stem_pre_dst,
            W,
            ws.d_eg_tokens_2d_f32 + r0 * de2u,
            De2,
            CUDA_R_32F,
            0.0F,
            stream
        );
    }
    if (dw_stream_used) {
        // Mandatory fork/join barrier before next chunk reuse, graph end-capture, or opt step!
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
            "v72 gh200 bwd dw chunk done"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
            "v72 gh200 bwd dw chunk join"
        );
        ctx.dw_join_guard.pending = false;
    }
}

void v72_bwd_backbone_and_stem(V72BwdContext& ctx) {
    v72_bwd_init_backbone(ctx);
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const int B = ctx.B;
    const int S = ctx.S;
    const int W = ctx.W;
    const int F = ctx.F;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const int eff_d = ctx.bb.eff_d;
    const bool has_eg = ctx.bb.has_eg;
    const int chunk_b = ctx.bb.chunk_b;
    const bool gh200_multi_subchunk = ctx.bb.gh200_multi_subchunk;
    const int min_graph_warmup = ctx.bb.min_graph_warmup;
    cudaStream_t stream = ctx.stream;
    cudaStream_t dw_stream = ctx.dw_stream;

    const bool has_stem_ext =
        (cfg.is_v73_wire() && in.tok_ext_bf16 != nullptr && params.grad.w_stem_ext != nullptr);
    bool stem_dw_pending_on_dw_stream = false;

    if (gh200_multi_subchunk) {
        auto run_all_bwd_subchunks = [&]() {
            for (int b0 = 0; b0 < B; b0 += chunk_b) {
                const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
                const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
                v72_bwd_run_subchunk(ctx, b0, bc, ws.stem_spatial + r0 * wu);
            }
        };
        if (B >= 256) {
            const int bwd_sub_reps = has_eg ? 1 : std::max(1, eff_d);
            const int bwd_full_reps =
                ((B % chunk_b) == 0) ? (bwd_sub_reps * std::max(1, B / chunk_b)) : bwd_sub_reps;
            const int min_multi_warmup = (12 + bwd_full_reps - 1) / bwd_full_reps;
            v72_bwd_run_or_capture_graph(
                ctx,
                v72_bwd_make_graph_key(ctx, 0, B, chunk_b, static_cast<std::uint16_t>(1U << 11U)),
                min_multi_warmup,
                true,
                0,
                B
            );
        } else {
            run_all_bwd_subchunks();
        }
        // Full-batch w_stem (+ w_stem_ext) dW reads ws.stem_spatial (d_stem_pre) and in.tokens_bf16
        // outside the graph; overlap on dw_stream behind Event-GRU Backward when has_eg!
        if (has_eg && use_stream_dw) {
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                "v72 gh200 stem dw ready"
            );
            detail::ck_cuda(
                cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                "v72 gh200 stem dw wait"
            );
            ctx.run_dw_gemm(
                ctx.R,
                W,
                cfg.wire_width,
                ws.stem_spatial,
                in.tokens_bf16,
                params.grad.w_stem,
                dw_stream
            );
            if (has_stem_ext) {
                ctx.run_dw_gemm(
                    ctx.R,
                    W,
                    cfg.tok_ext_cols(),
                    ws.stem_spatial,
                    in.tok_ext_bf16,
                    params.grad.w_stem_ext,
                    dw_stream
                );
            }
            stem_dw_pending_on_dw_stream = true;
        } else {
            detail::gemm_dw_bf16_accum_f32(
                ws,
                ctx.R,
                W,
                cfg.wire_width,
                ws.stem_spatial,
                in.tokens_bf16,
                params.grad.w_stem
            );
            if (has_stem_ext) {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    ctx.R,
                    W,
                    cfg.tok_ext_cols(),
                    ws.stem_spatial,
                    in.tok_ext_bf16,
                    params.grad.w_stem_ext
                );
            }
        }
    } else {
        for (int b0 = 0; b0 < B; b0 += chunk_b) {
            const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
            const int rc = bc * S;
            const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
            if (bc >= 256) {
                v72_bwd_run_or_capture_graph(
                    ctx,
                    v72_bwd_make_graph_key(ctx, b0, bc, 0, 0U),
                    min_graph_warmup,
                    false,
                    b0,
                    bc
                );
            } else {
                v72_bwd_run_subchunk(ctx, b0, bc, ws.d_tmp_w0);
            }
            // Stem linear dW runs right after the chunk body/graph using ws.d_tmp_w0 (d_stem_pre)
            // and in.tokens_bf16 so captured chunk graphs remain invariant across minibatch ptrs.
            detail::gemm_dw_bf16_accum_f32(
                ws,
                rc,
                W,
                cfg.wire_width,
                ws.d_tmp_w0,
                in.tokens_bf16 + r0 * static_cast<Sz>(cfg.wire_width),
                params.grad.w_stem
            );
            if (has_stem_ext) {
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    rc,
                    W,
                    cfg.tok_ext_cols(),
                    ws.d_tmp_w0,
                    in.tok_ext_bf16 + r0 * static_cast<Sz>(cfg.tok_ext_cols()),
                    params.grad.w_stem_ext
                );
            }
        }
    }

    // 6b. Event-GRU Backward at full batch B (keeps recurrence SMs saturated!)
    if (has_eg) {
        // ARCH-U3: GH200 Event-GRU writes ws.c2_act as BF16 while sm120/common write FP32.
        if (ws.last_fwd_used_gh200_eg_bf16 != use_gh200) {
            throw std::logic_error(
                "v72_model_backward_and_loss: GH200 Event-GRU BF16/FP32 cache provenance "
                "mismatch between forward and backward"
            );
        }
        if (in.event_seq_len > cfg.effective_max_events()) {
            throw std::invalid_argument(
                "v72_model_backward_and_loss: event_seq_len exceeds cfg.effective_max_events()"
            );
        }
        EventGruConfig
            ecfg{B, in.event_seq_len, cfg.event_dim, cfg.event_conv_k, false, in.event_stride};
        const EventGruWorkspace eg_ws = bind_event_gru_workspace(ws.eg_ws_buf, ecfg, true);
        if (use_sm120) {
            sm120::launch_v72_event_gru_bwd_sm120(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        } else if (use_gh200) {
            gh200::launch_v72_event_gru_bwd_gh200(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        } else {
            launch_v72_event_gru_bwd(
                ws.cublas,
                ecfg,
                make_eg_weights_bwd(params),
                make_eg_grad_views(params, ws, in),
                eg_ws,
                stream
            );
        }
    }
    if (stem_dw_pending_on_dw_stream) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
            "v72 gh200 stem dw done"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
            "v72 gh200 stem dw join"
        );
        ctx.dw_join_guard.pending = false;
    }
}

}  // namespace hydra3::v72
