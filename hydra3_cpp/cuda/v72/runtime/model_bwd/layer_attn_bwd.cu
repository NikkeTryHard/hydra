#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_attn_sublayer(V72BwdContext& ctx, V72BwdSubchunkState& st, int l) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const int B = ctx.B;
    const int S = ctx.S;
    const int W = ctx.W;
    const int H = ctx.H;
    const Sz wu = ctx.wu;
    const Sz hu = ctx.bb.hu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const int eff_d = ctx.bb.eff_d;
    const bool fast_ar_bwd = ctx.bb.fast_ar_bwd;
    const Sz r0 = st.r0;
    const Sz rw_c = st.rw_c;
    const int rc = st.rc;
    const int bc = st.bc;
    bool& has_pending_d4w = st.has_pending_d4w;
    bool& dw_stream_used = st.dw_stream_used;
    cudaStream_t stream = ctx.stream;
    cudaStream_t dw_stream = ctx.dw_stream;
    const int pl = cfg.phys_layer_for_exec(l);
    const auto& lp = params.bf16.layers[pl];
    auto& lg = params.grad.layers[pl];
    const int sub_a = 2 * l;
    const int sub_f = 2 * l + 1;
    // Attention Sub-layer Backward
    const Bf16* d_delta_attn = ws.d_res_hist[sub_a + 1];
    const bool attn_has_skip = !(cfg.enable_attn_res && detail::is_attnres_block_start(sub_a));
    if (attn_has_skip && !fast_ar_bwd) {
        launch_v72_bf16_add(ws.d_res_hist[sub_a], d_delta_attn, ws.d_res_hist[sub_a], rw_c, stream);
    }
    if (use_stream_dw) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_attn_ready[l], stream),
            "v72 gh200 attn ready"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_attn_ready[l], 0U),
            "v72 gh200 attn wait"
        );
        ctx.run_dw_gemm(rc, W, W, d_delta_attn, ws.attn_gated[l] + r0 * wu, lg.w_o, dw_stream);
    } else {
        detail::gemm_dw_bf16_accum_f32(
            ws,
            rc,
            W,
            W,
            d_delta_attn,
            ws.attn_gated[l] + r0 * wu,
            lg.w_o
        );
    }
    detail::gemm_dx_bf16(ws, rc, W, W, d_delta_attn, lp.w_o, ws.d_tmp_w0);

    if (use_stream_dw && has_pending_d4w) {
        detail::ck_cuda(
            cudaStreamWaitEvent(stream, ws.gh200_exec.ev_d4w_done[l + 1], 0U),
            "v72 gh200 d4w war wait"
        );
    }
    const bool want_bgraph = (cfg.enable_graph_bias && lp.b_graph != nullptr);
    const bool fused_qk_bwd_gh200 =
        use_gh200 && ws.last_fwd_used_gh200_df1b &&
        gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
            {bc, S, H, cfg.head_dim, cfg.rms_eps, cfg.graph_edge_types()},
            {ws.qgkv[l] + r0 * 4U * wu,
             lp.gamma_q,
             lp.gamma_k,
             want_bgraph ? lp.b_graph : nullptr,
             nullptr,  // DF1b zero-HBM attn_raw recompute matching GH200 fwd!
             ws.attn_lse[l] + r0 * hu,
             ws.rstd_q[l] + r0 * hu,
             ws.rstd_k[l] + r0 * hu,
             ws.d_tmp_w0,
             ws.d_tmp_4w,
             lg.gamma_q,
             lg.gamma_k,
             want_bgraph ? lg.b_graph : nullptr},
            stream
        );
    if (!fused_qk_bwd_gh200) {
        // ARCH-U3: never fall back to reading unsaved q_norm/k_norm if
        // forward ran GH200 fused QK-graph!
        if (ws.last_fwd_used_gh200_df1b) {
            throw std::logic_error(
                "v72_model_backward_and_loss: forward used GH200 fused QK-graph "
                "(q_norm/k_norm unsaved), but GH200 fused backward was not "
                "executed"
            );
        }
        if (use_sm120 && !cfg.directed_graph_bias) {
            sm120::launch_v72_attn_g1_direct_graph_bwd_sm120(
                {bc, S, H, cfg.head_dim},
                {ws.q_norm[l] + r0 * wu,
                 ws.k_norm[l] + r0 * wu,
                 ws.qgkv[l] + r0 * 4U * wu,
                 want_bgraph ? lp.b_graph : nullptr,
                 ws.attn_raw[l] + r0 * wu,
                 ws.attn_lse[l] + r0 * hu,
                 ws.d_tmp_w0,
                 ws.d_tmp_w1,
                 ws.d_tmp_f,
                 ws.d_tmp_4w,
                 want_bgraph ? lg.b_graph : nullptr},
                stream
            );
        } else {
            launch_v72_attn_g1_graph_bwd(
                {bc, S, H, cfg.head_dim},
                {ws.q_norm[l] + r0 * wu,
                 ws.k_norm[l] + r0 * wu,
                 ws.qgkv[l] + r0 * 4U * wu,
                 want_bgraph ? ws.b_shared[l] : nullptr,
                 ws.attn_raw[l] + r0 * wu,
                 ws.attn_lse[l] + r0 * hu,
                 ws.d_tmp_w0,
                 ws.d_tmp_w1,
                 ws.d_tmp_f,
                 ws.d_tmp_4w,
                 want_bgraph ? ws.d_b_shared_f32 : nullptr},
                stream
            );
            if (want_bgraph) {
                hydra3::kernels::v8::SmolgenBiasConfig bcfg{bc, H, S, 0, cfg.graph_edge_types()};
                hydra3::kernels::v8::SmolgenBiasBwdViews
                    bbv{ws.d_b_shared_f32, nullptr, nullptr, nullptr, nullptr, lg.b_graph};
                hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(bcfg, bbv, stream);
            }
        }
        launch_v72_qk_rmsnorm_bwd(
            {rc, H, cfg.head_dim, cfg.rms_eps},
            {ws.d_tmp_w1,
             ws.d_tmp_f,
             ws.qgkv[l] + r0 * 4U * wu,
             lp.gamma_q,
             lp.gamma_k,
             ws.rstd_q[l] + r0 * hu,
             ws.rstd_k[l] + r0 * hu,
             ws.d_tmp_4w,
             lg.gamma_q,
             lg.gamma_k},
            stream
        );
    }
    if (use_stream_dw) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_d4w_ready[l], stream),
            "v72 gh200 d4w ready"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_d4w_ready[l], 0U),
            "v72 gh200 d4w wait"
        );
        ctx.run_dw_gemm(
            rc,
            4 * W,
            W,
            ws.d_tmp_4w,
            ws.ln_attn_out[l] + r0 * wu,
            lg.w_qgkv,
            dw_stream
        );
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_d4w_done[l], dw_stream),
            "v72 gh200 d4w done"
        );
        has_pending_d4w = true;
    } else {
        detail::gemm_dw_bf16_accum_f32(
            ws,
            rc,
            4 * W,
            W,
            ws.d_tmp_4w,
            ws.ln_attn_out[l] + r0 * wu,
            lg.w_qgkv
        );
    }
    detail::gemm_dx_bf16(ws, rc, 4 * W, W, ws.d_tmp_4w, lp.w_qgkv, ws.d_tmp_w0);
    const int lp_pass = cfg.loop_pass_for_exec(l);
    const bool has_loop_emb = (lp_pass >= 1 && ((l - cfg.rec_core_start) % cfg.rec_core_len) == 0);
    bool fused_attn_bwd = false;
    if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormBwdGh200Views bv{};
        for (int k = 0; k < ns; ++k) {
            bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
            bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
        }
        bv.query_bf16 = params.bf16.attnres_q[sub_a];
        bv.loop_emb_opt = has_loop_emb ? params.bf16.loop_emb[lp_pass] : nullptr;
        bv.rms_gamma_bf16 = lp.gamma_pre_attn;
        bv.d_ln_out_bf16 = ws.d_tmp_w0;
        bv.alpha = ws.ar_alpha[sub_a] + r0 * nsu;
        bv.rstd_src = ws.ar_rstd[sub_a] + r0 * nsu;
        bv.ln_rstd = ws.ln_attn_rstd[l] + r0;
        bv.d_query_f32_io = params.grad.attnres_q[sub_a];
        bv.d_rms_gamma_f32_io = lg.gamma_pre_attn;
        bv.d_loop_emb_f32_io = has_loop_emb ? params.grad.loop_emb[lp_pass] : nullptr;
        fused_attn_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            bv,
            {(fast_ar_bwd && attn_has_skip) ? d_delta_attn : nullptr, false},
            stream
        );
    }
    if (!fused_attn_bwd) {
        if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && (W == 384 || W == 256)) {
            int slots_chk[kV72MaxAttnResSources]{};
            const int ns_chk = detail::attnres_source_slots(sub_a, eff_d, slots_chk);
            if (ns_chk >= 1 && ns_chk <= 4) {
                throw std::logic_error(
                    "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                    "provenance mismatch on Attn AttnRes"
                );
            }
        }
        const Bf16* attn_in =
            ((cfg.enable_attn_res || has_loop_emb) ? ws.ar_out[sub_a] : ws.res_hist[sub_a]) +
            r0 * wu;
        v72_bwd_run_rmsnorm_bwd(
            ctx,
            {rc, W, cfg.rms_eps},
            {ws.d_tmp_w0,
             attn_in,
             lp.gamma_pre_attn,
             ws.ln_attn_rstd[l] + r0,
             ws.d_tmp_w1,
             lg.gamma_pre_attn}
        );
        if (has_loop_emb && params.grad.loop_emb[lp_pass] != nullptr) {
            const unsigned int blk_le = static_cast<unsigned int>((W + 255) / 256);
            v72_reduce_loop_emb_bwd_kernel<<<blk_le, 256U, 0U, stream>>>(
                ws.d_tmp_w1,
                params.grad.loop_emb[lp_pass],
                rc,
                W
            );
            detail::ck_cuda(cudaGetLastError(), "v72_reduce_loop_emb_bwd");
        }
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72BwdBf16Views bv{};
            for (int k = 0; k < ns; ++k) {
                bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
            }
            bv.query_bf16 = params.bf16.attnres_q[sub_a];
            bv.d_out_bf16 = ws.d_tmp_w1;
            bv.alpha = ws.ar_alpha[sub_a] + r0 * nsu;
            bv.rstd = ws.ar_rstd[sub_a] + r0 * nsu;
            bv.d_query_f32_io = params.grad.attnres_q[sub_a];
            v72_bwd_run_attnres_bwd(
                ctx,
                {rc, W, ns, cfg.rms_eps},
                bv,
                (fast_ar_bwd && attn_has_skip) ? d_delta_attn : nullptr,
                false
            );
        } else {
            launch_v72_bf16_add(
                ws.d_res_hist[sub_a],
                ws.d_tmp_w1,
                ws.d_res_hist[sub_a],
                rw_c,
                stream
            );
        }
    }
}

}  // namespace hydra3::v72
