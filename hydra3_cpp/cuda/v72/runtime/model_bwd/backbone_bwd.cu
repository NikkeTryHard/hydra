#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_run_rmsnorm_bwd(
    V72BwdContext& ctx,
    const RmsNormV72Config& rcfg,
    const RmsNormV72BwdViews& rv
) {
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    if (use_sm120 && sm120::try_launch_v72_rmsnorm_bwd_sm120(rcfg, rv, stream)) {
        return;
    }
    if (use_gh200 && gh200::try_launch_v72_rmsnorm_bwd_gh200(rcfg, rv, stream)) {
        return;
    }
    launch_v72_rmsnorm_bwd(rcfg, rv, stream);
}

void v72_bwd_run_attnres_bwd(
    V72BwdContext& ctx,
    const BlockAttnResV72Config& acfg,
    const BlockAttnResV72BwdBf16Views& av,
    const Bf16* skip_src,
    bool overwrite_all
) {
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    if (use_sm120 &&
        sm120::try_launch_v72_block_attnres_bwd_bf16_sm120(
            acfg,
            av,
            {skip_src, overwrite_all},
            stream
        )) {
        return;
    }
    if (use_gh200 &&
        gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
            acfg,
            av,
            {skip_src, overwrite_all},
            stream
        )) {
        return;
    }
    launch_v72_block_attnres_bwd_bf16(acfg, av, stream);
}

void v72_bwd_init_backbone(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const int B = ctx.B;
    const int W = ctx.W;
    const int H = ctx.H;
    const int F = ctx.F;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const int eff_d = cfg.effective_depth();
    ctx.bb.eff_d = eff_d;
    const int sub_fin = 2 * eff_d;
    ctx.bb.sub_fin = sub_fin;
    ctx.bb.hu = static_cast<Sz>(H);
    ctx.bb.fu = static_cast<Sz>(F);
    ctx.bb.has_eg =
        (cfg.enable_event_gru && in.events_u32 != nullptr && in.event_lens != nullptr &&
         in.event_seq_len > 0);
    ctx.bb.fast_ar_bwd =
        ((use_sm120 || use_gh200) && cfg.enable_attn_res && W <= 512 && (W & 7) == 0 &&
         sub_fin <= 12);
    ctx.bb.chunk_b = use_sm120 ? sm120::v72_sm120_backbone_chunk_batch(B, F)
                               : (use_gh200 ? gh200::v72_gh200_backbone_chunk_batch(B, F) : B);
    ctx.bb.allow_gh200_graph = use_gh200 && gh200_backbone_graph_enabled() &&
        ctx.stream != nullptr && params.weight_bf16 != nullptr && params.grad_f32 != nullptr &&
        ws.arena != nullptr;
    ctx.bb.min_graph_warmup = ctx.bb.has_eg ? 13 : ((12 / std::max(1, eff_d)) + 1);
    ctx.bb.gh200_multi_subchunk = (use_gh200 && W == 256);
}

void v72_bwd_final_norm(V72BwdContext& ctx, V72BwdSubchunkState& st) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const int B = ctx.B;
    const int S = ctx.S;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_gh200 = ctx.use_gh200;
    const int eff_d = ctx.bb.eff_d;
    const int sub_fin = ctx.bb.sub_fin;
    const int chunk_b = ctx.bb.chunk_b;
    const bool fast_ar_bwd = ctx.bb.fast_ar_bwd;
    cudaStream_t stream = ctx.stream;
    const int rc = st.rc;
    const Sz rw_c = st.rw_c;
    const Sz r0 = st.r0;
    if (!fast_ar_bwd) {
        if (chunk_b == B && B == ws.max_batch) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.d_res_hist_base,
                    0,
                    static_cast<Sz>(sub_fin + 1) * static_cast<Sz>(ws.max_batch) * 39U * wu *
                        sizeof(Bf16),
                    stream
                ),
                "v72 zero d_res_hist"
            );
        } else {
            for (int s = 0; s <= sub_fin; ++s) {
                detail::ck_cuda(
                    cudaMemsetAsync(ws.d_res_hist[s], 0, rw_c * sizeof(Bf16), stream),
                    "v72 zero d_res_hist chunk"
                );
            }
        }
    }
    ctx.run_f32_to_bf16(ws.d_encoded_f32 + r0 * wu, ws.d_tmp_w0, rw_c);
    bool fused_fin_bwd = false;
    if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormBwdGh200Views bv{};
        for (int k = 0; k < ns; ++k) {
            bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
            bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
        }
        bv.query_bf16 = params.bf16.attnres_q[sub_fin];
        bv.rms_gamma_bf16 = params.bf16.gamma_final;
        bv.d_ln_out_bf16 = ws.d_tmp_w0;
        bv.alpha = ws.ar_alpha[sub_fin] + r0 * nsu;
        bv.rstd_src = ws.ar_rstd[sub_fin] + r0 * nsu;
        bv.ln_rstd = ws.final_rstd + r0;
        bv.d_query_f32_io = params.grad.attnres_q[sub_fin];
        bv.d_rms_gamma_f32_io = params.grad.gamma_final;
        fused_fin_bwd = gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            bv,
            {nullptr, fast_ar_bwd},
            stream
        );
    }
    if (!fused_fin_bwd) {
        if (cfg.enable_attn_res && ws.last_fwd_used_gh200_zero_ar && (W == 384 || W == 256)) {
            int slots_chk[kV72MaxAttnResSources]{};
            const int ns_chk = detail::attnres_source_slots(sub_fin, eff_d, slots_chk);
            if (ns_chk >= 1 && ns_chk <= 4) {
                throw std::logic_error(
                    "v72_model_backward_and_loss: GH200 zero-ar_out forward/backward "
                    "provenance mismatch on final AttnRes"
                );
            }
        }
        const Bf16* fin_in =
            (cfg.enable_attn_res ? ws.ar_out[sub_fin] : ws.res_hist[sub_fin]) + r0 * wu;
        v72_bwd_run_rmsnorm_bwd(
            ctx,
            {rc, W, cfg.rms_eps},
            {ws.d_tmp_w0,
             fin_in,
             params.bf16.gamma_final,
             ws.final_rstd + r0,
             ws.d_tmp_w1,
             params.grad.gamma_final}
        );
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72BwdBf16Views bv{};
            for (int k = 0; k < ns; ++k) {
                bv.sources_bf16[k] = ws.res_hist[slots[k]] + r0 * wu;
                bv.d_sources_bf16_io[k] = ws.d_res_hist[slots[k]];
            }
            bv.query_bf16 = params.bf16.attnres_q[sub_fin];
            bv.d_out_bf16 = ws.d_tmp_w1;
            bv.alpha = ws.ar_alpha[sub_fin] + r0 * nsu;
            bv.rstd = ws.ar_rstd[sub_fin] + r0 * nsu;
            bv.d_query_f32_io = params.grad.attnres_q[sub_fin];
            v72_bwd_run_attnres_bwd(ctx, {rc, W, ns, cfg.rms_eps}, bv, nullptr, fast_ar_bwd);
        } else {
            detail::ck_cuda(
                cudaMemcpyAsync(
                    ws.d_res_hist[sub_fin],
                    ws.d_tmp_w1,
                    rw_c * sizeof(Bf16),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                "v72 copy d_res_fin"
            );
        }
    }
}

void v72_bwd_layer_reverse(V72BwdContext& ctx, V72BwdSubchunkState& st) {
    for (int l = ctx.bb.eff_d - 1; l >= 0; --l) {
        v72_bwd_ffn_sublayer(ctx, st, l);
        v72_bwd_attn_sublayer(ctx, st, l);
    }
}

void v72_bwd_run_subchunk(V72BwdContext& ctx, int b0, int bc, Bf16* d_stem_pre_dst) {
    V72BwdSubchunkState st{};
    st.b0 = b0;
    st.bc = bc;
    st.rc = bc * ctx.S;
    st.rw_c = static_cast<Sz>(st.rc) * ctx.wu;
    st.r0 = static_cast<Sz>(b0) * static_cast<Sz>(ctx.S);
    st.d_stem_pre_dst = d_stem_pre_dst;
    v72_bwd_final_norm(ctx, st);
    v72_bwd_layer_reverse(ctx, st);
    v72_bwd_stem_subchunk(ctx, st);
}

}  // namespace hydra3::v72
