#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_attn_layer(
    V72FwdContext& ctx,
    int b0,
    int bc,
    int l,
    bool& chunk_used_df1b,
    bool& chunk_used_zero_ar
) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& cfg = ctx.cfg;
    const int S = ctx.S;
    const int W = ctx.W;
    const int H = ctx.H;
    const int rc = bc * S;
    const Sz wu = ctx.wu;
    const Sz hu = ctx.hu;
    const Sz rw_elems = static_cast<Sz>(rc) * wu;
    const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
    const bool save_bwd = ctx.save_bwd;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const int eff_d = ctx.eff_d;
    const Sz ar0 = save_bwd ? r0 : 0U;
    cudaStream_t stream = ctx.stream;
    const int ls = save_bwd ? l : 0;
    const int pl = cfg.phys_layer_for_exec(l);
    const auto& lp = params.bf16.layers[pl];
    const int sub_a = 2 * l;
    Bf16* ln_attn_c = ws.ln_attn_out[ls] + ar0 * wu;
    float* ln_attn_rstd_c = save_bwd ? (ws.ln_attn_rstd[ls] + r0) : nullptr;
    Bf16* qgkv_c = ws.qgkv[ls] + ar0 * 4U * wu;
    Bf16* q_norm_c = ws.q_norm[ls] + ar0 * wu;
    Bf16* k_norm_c = ws.k_norm[ls] + ar0 * wu;
    Bf16* attn_raw_c = save_bwd ? (ws.attn_raw[ls] + r0 * wu) : nullptr;
    Bf16* attn_gated_c = ws.attn_gated[ls] + ar0 * wu;
    float* attn_lse_c = save_bwd ? (ws.attn_lse[ls] + r0 * hu) : nullptr;
    // Attention Sub-layer
    const int lp_pass = cfg.loop_pass_for_exec(l);
    const Bf16* loop_emb_ptr = (lp_pass >= 1 && ((l - cfg.rec_core_start) % cfg.rec_core_len) == 0)
        ? params.bf16.loop_emb[lp_pass]
        : nullptr;
    bool fused_attn_ar = false;
    if (use_sm120 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        sm120::BlockAttnResRmsNormFwdSm120Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        fv.query_bf16 = params.bf16.attnres_q[sub_a];
        fv.loop_emb_opt = loop_emb_ptr;
        fv.rms_gamma_bf16 = lp.gamma_pre_attn;
        fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_a] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = ln_attn_c;
        fv.ln_rstd_out = ln_attn_rstd_c;
        fused_attn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
    } else if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormFwdGh200Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
        fv.query_bf16 = params.bf16.attnres_q[sub_a];
        fv.loop_emb_opt = loop_emb_ptr;
        fv.rms_gamma_bf16 = lp.gamma_pre_attn;
        fv.ar_out_opt = (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_a] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = ln_attn_c;
        fv.ln_rstd_out = ln_attn_rstd_c;
        fused_attn_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
        if (fused_attn_ar && gh200_zero_ar) {
            chunk_used_zero_ar = true;
        }
    }
    if (!fused_attn_ar) {
        const Bf16* attn_in = ws.res_hist[sub_a] + ar0 * wu;
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_a, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72FwdViews fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_a];
            fv.out_bf16 = (save_bwd ? ws.ar_out[sub_a] : ws.ar_out[0]) + ar0 * wu;
            fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_a] + r0 * nsu) : nullptr;
            fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_a] + r0 * nsu) : nullptr;
            launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
            attn_in = fv.out_bf16;
        }
        if (loop_emb_ptr != nullptr) {
            // Always write x_sub + loop_emb into ar_out (never mutating res_hist[sub_a]
            // in-place when !enable_attn_res) so loop_emb feeds only RMSNorm -> Attention
            // and backward d_tmp_w1 matches exact FD gradient!
            Bf16* loop_dst = (save_bwd ? ws.ar_out[sub_a] : ws.ar_out[0]) + ar0 * wu;
            const unsigned int blk_le = static_cast<unsigned int>((rw_elems + 255U) / 256U);
            v72_add_loop_emb_bf16_kernel<<<blk_le, 256U, 0U, stream>>>(
                attn_in,
                loop_emb_ptr,
                loop_dst,
                rc,
                W
            );
            attn_in = loop_dst;
        }
        launch_v72_rmsnorm_fwd(
            {rc, W, cfg.rms_eps},
            {attn_in, lp.gamma_pre_attn, ln_attn_c, ln_attn_rstd_c},
            stream
        );
    }
    detail::gemm_fwd_bf16(ws, rc, 4 * W, W, ln_attn_c, lp.w_qgkv, qgkv_c);
    const bool fused_qk_gh200 =
        use_gh200 &&
        gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
            {bc, S, H, cfg.head_dim, cfg.rms_eps, cfg.graph_edge_types()},
            {qgkv_c,
             lp.gamma_q,
             lp.gamma_k,
             (cfg.enable_graph_bias && lp.b_graph != nullptr) ? lp.b_graph : nullptr,
             nullptr,  // DF1b zero-HBM attn_raw recompute in GH200 bwd!
             attn_gated_c,
             attn_lse_c,
             save_bwd ? (ws.rstd_q[ls] + r0 * hu) : nullptr,
             save_bwd ? (ws.rstd_k[ls] + r0 * hu) : nullptr},
            stream
        );
    if (fused_qk_gh200) {
        chunk_used_df1b = true;
    }
    if (!fused_qk_gh200) {
        launch_v72_qk_rmsnorm_fwd(
            {rc, H, cfg.head_dim, cfg.rms_eps},
            {qgkv_c,
             lp.gamma_q,
             lp.gamma_k,
             q_norm_c,
             k_norm_c,
             save_bwd ? (ws.rstd_q[ls] + r0 * hu) : nullptr,
             save_bwd ? (ws.rstd_k[ls] + r0 * hu) : nullptr},
            stream
        );

        if (use_sm120 && !cfg.directed_graph_bias) {
            sm120::launch_v72_attn_g1_direct_graph_fwd_sm120(
                {bc, S, H, cfg.head_dim},
                {q_norm_c,
                 k_norm_c,
                 qgkv_c,
                 (cfg.enable_graph_bias && lp.b_graph != nullptr) ? lp.b_graph : nullptr,
                 attn_raw_c,
                 attn_gated_c,
                 attn_lse_c},
                stream
            );
        } else {
            const Bf16* bias_ptr = nullptr;
            if (cfg.enable_graph_bias && lp.b_graph != nullptr) {
                hydra3::kernels::v8::SmolgenBiasConfig bcfg{bc, H, S, 0, cfg.graph_edge_types()};
                hydra3::kernels::v8::SmolgenBiasFwdViews bfv{
                    nullptr,
                    nullptr,
                    lp.b_graph,
                    ws.b_shared[ls]
                };
                hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(bcfg, bfv, stream);
                bias_ptr = ws.b_shared[ls];
            }

            launch_v72_attn_g1_graph_fwd(
                {bc, S, H, cfg.head_dim},
                {q_norm_c,
                 k_norm_c,
                 qgkv_c,
                 bias_ptr,
                 save_bwd ? attn_raw_c : ws.attn_raw[0],
                 attn_gated_c,
                 save_bwd ? attn_lse_c : ws.attn_lse[0]},
                stream
            );
        }
    }

    // Output projection W_o -> res_hist[sub_a + 1] (fresh block start vs accumulate)
    if (cfg.enable_attn_res && detail::is_attnres_block_start(sub_a)) {
        detail::gemm_fwd_bf16(
            ws,
            rc,
            W,
            W,
            attn_gated_c,
            lp.w_o,
            ws.res_hist[sub_a + 1] + ar0 * wu
        );
    } else if (use_sm120) {
        detail::gemm_fwd_bf16_add_res_sm120(
            ws,
            rc,
            W,
            W,
            attn_gated_c,
            lp.w_o,
            ws.res_hist[sub_a] + ar0 * wu,
            ws.res_hist[sub_a + 1] + ar0 * wu
        );
    } else if (use_gh200) {
        detail::gemm_fwd_bf16_add_res_gh200(
            ws,
            rc,
            W,
            W,
            attn_gated_c,
            lp.w_o,
            ws.res_hist[sub_a] + ar0 * wu,
            ws.res_hist[sub_a + 1] + ar0 * wu
        );
    } else {
        detail::gemm_fwd_bf16(ws, rc, W, W, attn_gated_c, lp.w_o, ws.d_tmp_w0);
        launch_v72_bf16_add(
            ws.res_hist[sub_a] + ar0 * wu,
            ws.d_tmp_w0,
            ws.res_hist[sub_a + 1] + ar0 * wu,
            rw_elems,
            stream
        );
    }
}

}  // namespace hydra3::v72
