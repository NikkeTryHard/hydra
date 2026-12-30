#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_final_norm(V72FwdContext& ctx, int b0, int bc, bool& chunk_used_zero_ar) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& cfg = ctx.cfg;
    const int S = ctx.S;
    const int W = ctx.W;
    const int rc = bc * S;
    const Sz wu = ctx.wu;
    const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
    const bool save_bwd = ctx.save_bwd;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const int eff_d = ctx.eff_d;
    const int sub_fin = ctx.sub_fin;
    const Sz ar0 = save_bwd ? r0 : 0U;
    cudaStream_t stream = ctx.stream;
    // Final Block AttnRes Pull + Final RMSNorm -> encoded[b0..b0+bc, 39, W]
    Bf16* enc_c = ws.encoded + r0 * wu;
    float* final_rstd_c = save_bwd ? (ws.final_rstd + r0) : nullptr;
    bool fused_fin_ar = false;
    if (use_sm120 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        sm120::BlockAttnResRmsNormFwdSm120Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        fv.query_bf16 = params.bf16.attnres_q[sub_fin];
        fv.rms_gamma_bf16 = params.bf16.gamma_final;
        fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_fin] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = enc_c;
        fv.ln_rstd_out = final_rstd_c;
        fused_fin_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
    } else if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormFwdGh200Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
        fv.query_bf16 = params.bf16.attnres_q[sub_fin];
        fv.rms_gamma_bf16 = params.bf16.gamma_final;
        fv.ar_out_opt = (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_fin] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = enc_c;
        fv.ln_rstd_out = final_rstd_c;
        fused_fin_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
        if (fused_fin_ar && gh200_zero_ar) {
            chunk_used_zero_ar = true;
        }
    }
    if (!fused_fin_ar) {
        const Bf16* fin_in = ws.res_hist[sub_fin] + ar0 * wu;
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_fin, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72FwdViews fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_fin];
            fv.out_bf16 = (save_bwd ? ws.ar_out[sub_fin] : ws.ar_out[0]) + ar0 * wu;
            fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_fin] + r0 * nsu) : nullptr;
            fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_fin] + r0 * nsu) : nullptr;
            launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
            fin_in = fv.out_bf16;
        }
        launch_v72_rmsnorm_fwd(
            {rc, W, cfg.rms_eps},
            {fin_in, params.bf16.gamma_final, enc_c, final_rstd_c},
            stream
        );
    }
}

void v72_fwd_run_subchunk(V72FwdContext& ctx, V72FwdSubchunkArgs a) {
    bool& chunk_used_df1b = *a.chunk_used_df1b;
    bool& chunk_used_zero_ar = *a.chunk_used_zero_ar;
    v72_fwd_stem_norm(ctx, a.b0, a.bc, a.stem_sp_c, a.ext_proj_c);
    for (int l = 0; l < ctx.eff_d; ++l) {
        v72_fwd_attn_layer(ctx, a.b0, a.bc, l, chunk_used_df1b, chunk_used_zero_ar);
        v72_fwd_ffn_layer(ctx, a.b0, a.bc, l, chunk_used_zero_ar);
    }
    v72_fwd_final_norm(ctx, a.b0, a.bc, chunk_used_zero_ar);
}

}  // namespace hydra3::v72
