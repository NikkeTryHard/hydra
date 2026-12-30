#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_ffn_sublayer(V72BwdContext& ctx, V72BwdSubchunkState& st, int l) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const int S = ctx.S;
    const int W = ctx.W;
    const int F = ctx.F;
    const Sz wu = ctx.wu;
    const Sz fu = ctx.bb.fu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const int eff_d = ctx.bb.eff_d;
    const bool fast_ar_bwd = ctx.bb.fast_ar_bwd;
    const Sz r0 = st.r0;
    const Sz rw_c = st.rw_c;
    const int rc = st.rc;
    bool& has_pending_d2f = st.has_pending_d2f;
    bool& dw_stream_used = st.dw_stream_used;
    cudaStream_t stream = ctx.stream;
    cudaStream_t dw_stream = ctx.dw_stream;
    const int pl = cfg.phys_layer_for_exec(l);
    const auto& lp = params.bf16.layers[pl];
    auto& lg = params.grad.layers[pl];
    const int sub_a = 2 * l;
    const int sub_f = 2 * l + 1;
    // FFN Sub-layer Backward
    const Bf16* d_delta_ffn = ws.d_res_hist[sub_f + 1];
    if (!fast_ar_bwd) {
        launch_v72_bf16_add(ws.d_res_hist[sub_f], d_delta_ffn, ws.d_res_hist[sub_f], rw_c, stream);
    }
    if (use_stream_dw) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_ffn_ready[l], stream),
            "v72 gh200 ffn ready"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_ffn_ready[l], 0U),
            "v72 gh200 ffn wait"
        );
        ctx.run_dw_gemm(rc, W, F, d_delta_ffn, ws.ffn_act[l] + r0 * fu, lg.w_down, dw_stream);
        dw_stream_used = true;
    } else {
        detail::gemm_dw_bf16_accum_f32(
            ws,
            rc,
            W,
            F,
            d_delta_ffn,
            ws.ffn_act[l] + r0 * fu,
            lg.w_down
        );
    }
    if (use_stream_dw && has_pending_d2f) {
        detail::ck_cuda(
            cudaStreamWaitEvent(stream, ws.gh200_exec.ev_d2f_done[l + 1], 0U),
            "v72 gh200 d2f war wait"
        );
    }
    if (!(use_gh200 &&
          gh200::try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
              {rc, F, W},
              {d_delta_ffn, lp.w_down, ws.ffn_gu[l] + r0 * 2U * fu, ws.d_tmp_2f},
              stream
          ))) {
        detail::gemm_dx_bf16(ws, rc, W, F, d_delta_ffn, lp.w_down, ws.d_tmp_f);
        launch_v72_swiglu_bwd(
            {rc, F},
            {ws.ffn_gu[l] + r0 * 2U * fu, nullptr, ws.d_tmp_f, ws.d_tmp_2f},
            stream
        );
    }
    if (use_stream_dw) {
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_d2f_ready[l], stream),
            "v72 gh200 d2f ready"
        );
        detail::ck_cuda(
            cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_d2f_ready[l], 0U),
            "v72 gh200 d2f wait"
        );
        ctx.run_dw_gemm(
            rc,
            2 * F,
            W,
            ws.d_tmp_2f,
            ws.ln_ffn_out[l] + r0 * wu,
            lg.w_gate_up,
            dw_stream
        );
        detail::ck_cuda(
            cudaEventRecord(ws.gh200_exec.ev_d2f_done[l], dw_stream),
            "v72 gh200 d2f done"
        );
        has_pending_d2f = true;
    } else {
        detail::gemm_dw_bf16_accum_f32(
            ws,
            rc,
            2 * F,
            W,
            ws.d_tmp_2f,
            ws.ln_ffn_out[l] + r0 * wu,
            lg.w_gate_up
        );
    }
    detail::gemm_dx_bf16(ws, rc, 2 * F, W, ws.d_tmp_2f, lp.w_gate_up, ws.d_tmp_w0);
    bool fused_ffn_bwd = false;
    if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormBwdGh200Views bv{};
        for (int k = 0; k < ns; ++k) {
            bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
            bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
        }
        bv.query_bf16 = params.bf16.attnres_q[sub_f];
        bv.rms_gamma_bf16 = lp.gamma_pre_ffn;
        bv.d_ln_out_bf16 = ws.d_tmp_w0;
        bv.alpha = ws.ar_alpha[sub_f] + r0 * nsu;
        bv.rstd_src = ws.ar_rstd[sub_f] + r0 * nsu;
        bv.ln_rstd = ws.ln_ffn_rstd[l] + r0;
        bv.d_query_f32_io = params.grad.attnres_q[sub_f];
        bv.d_rms_gamma_f32_io = lg.gamma_pre_ffn;
        fused_ffn_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            bv,
            {fast_ar_bwd ? d_delta_ffn : nullptr, false},
            stream
        );
    }
    if (!fused_ffn_bwd) {
        if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && (W == 384 || W == 256)) {
            int slots_chk[kV72MaxAttnResSources]{};
            const int ns_chk = detail::attnres_source_slots(sub_f, eff_d, slots_chk);
            if (ns_chk >= 1 && ns_chk <= 4) {
                throw std::logic_error(
                    "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                    "provenance mismatch on FFN AttnRes"
                );
            }
        }
        const Bf16* ffn_in =
            (cfg.enable_attn_res ? ws.ar_out[sub_f] : ws.res_hist[sub_f]) + r0 * wu;
        v72_bwd_run_rmsnorm_bwd(
            ctx,
            {rc, W, cfg.rms_eps},
            {ws.d_tmp_w0,
             ffn_in,
             lp.gamma_pre_ffn,
             ws.ln_ffn_rstd[l] + r0,
             ws.d_tmp_w1,
             lg.gamma_pre_ffn}
        );
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72BwdBf16Views bv{};
            for (int k = 0; k < ns; ++k) {
                bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
            }
            bv.query_bf16 = params.bf16.attnres_q[sub_f];
            bv.d_out_bf16 = ws.d_tmp_w1;
            bv.alpha = ws.ar_alpha[sub_f] + r0 * nsu;
            bv.rstd = ws.ar_rstd[sub_f] + r0 * nsu;
            bv.d_query_f32_io = params.grad.attnres_q[sub_f];
            v72_bwd_run_attnres_bwd(
                ctx,
                {rc, W, ns, cfg.rms_eps},
                bv,
                fast_ar_bwd ? d_delta_ffn : nullptr,
                false
            );
        } else {
            launch_v72_bf16_add(
                ws.d_res_hist[sub_f],
                ws.d_tmp_w1,
                ws.d_res_hist[sub_f],
                rw_c,
                stream
            );
        }
    }
}

}  // namespace hydra3::v72
