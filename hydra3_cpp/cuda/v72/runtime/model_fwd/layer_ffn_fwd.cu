#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_ffn_layer(V72FwdContext& ctx, int b0, int bc, int l, bool& chunk_used_zero_ar) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& cfg = ctx.cfg;
    const int S = ctx.S;
    const int W = ctx.W;
    const int F = ctx.F;
    const int rc = bc * S;
    const Sz wu = ctx.wu;
    const Sz fu = ctx.fu;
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
    const int sub_f = 2 * l + 1;
    Bf16* ln_ffn_c = ws.ln_ffn_out[ls] + ar0 * wu;
    float* ln_ffn_rstd_c = save_bwd ? (ws.ln_ffn_rstd[ls] + r0) : nullptr;
    Bf16* ffn_gu_c = ws.ffn_gu[ls] + ar0 * 2U * fu;
    Bf16* ffn_act_c = ws.ffn_act[ls] + ar0 * fu;
    // FFN Sub-layer (SwiGLU)
    bool fused_ffn_ar = false;
    if (use_sm120 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        sm120::BlockAttnResRmsNormFwdSm120Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        fv.query_bf16 = params.bf16.attnres_q[sub_f];
        fv.rms_gamma_bf16 = lp.gamma_pre_ffn;
        fv.ar_out_opt = save_bwd ? (ws.ar_out[sub_f] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = ln_ffn_c;
        fv.ln_rstd_out = ln_ffn_rstd_c;
        fused_ffn_ar = sm120::try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
    } else if (use_gh200 && cfg.enable_attn_res) {
        int slots[kV72MaxAttnResSources]{};
        const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
        const Sz nsu = static_cast<Sz>(ns);
        gh200::BlockAttnResRmsNormFwdGh200Views fv{};
        for (int k = 0; k < ns; ++k) {
            fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
        }
        const bool gh200_zero_ar = ((W == 384 || W == 256) && ns >= 1 && ns <= 4);
        fv.query_bf16 = params.bf16.attnres_q[sub_f];
        fv.rms_gamma_bf16 = lp.gamma_pre_ffn;
        fv.ar_out_opt = (save_bwd && !gh200_zero_ar) ? (ws.ar_out[sub_f] + r0 * wu) : nullptr;
        fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
        fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
        fv.ln_out_bf16 = ln_ffn_c;
        fv.ln_rstd_out = ln_ffn_rstd_c;
        fused_ffn_ar = gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
            {rc, W, ns, cfg.rms_eps},
            fv,
            stream
        );
        if (fused_ffn_ar && gh200_zero_ar) {
            chunk_used_zero_ar = true;
        }
    }
    if (!fused_ffn_ar) {
        const Bf16* ffn_in = ws.res_hist[sub_f] + ar0 * wu;
        if (cfg.enable_attn_res) {
            int slots[kV72MaxAttnResSources]{};
            const int ns = detail::attnres_source_slots(sub_f, eff_d, slots);
            const Sz nsu = static_cast<Sz>(ns);
            BlockAttnResV72FwdViews fv{};
            for (int k = 0; k < ns; ++k) {
                fv.sources_bf16[k] = ws.res_hist[slots[k]] + ar0 * wu;
            }
            fv.query_bf16 = params.bf16.attnres_q[sub_f];
            fv.out_bf16 = (save_bwd ? ws.ar_out[sub_f] : ws.ar_out[0]) + ar0 * wu;
            fv.alpha_out = save_bwd ? (ws.ar_alpha[sub_f] + r0 * nsu) : nullptr;
            fv.rstd_out = save_bwd ? (ws.ar_rstd[sub_f] + r0 * nsu) : nullptr;
            launch_v72_block_attnres_fwd({rc, W, ns, cfg.rms_eps}, fv, stream);
            ffn_in = fv.out_bf16;
        }

        launch_v72_rmsnorm_fwd(
            {rc, W, cfg.rms_eps},
            {ffn_in, lp.gamma_pre_ffn, ln_ffn_c, ln_ffn_rstd_c},
            stream
        );
    }
    if (!(use_gh200 &&
          gh200::try_launch_v72_gateup_swiglu_fwd_evt_gh200(
              {rc, F, W},
              {ln_ffn_c,
               lp.w_gate_up,
               save_bwd ? ffn_gu_c : nullptr,
               ffn_act_c,
               save_bwd ? nullptr : ffn_gu_c},
              stream
          ))) {
        detail::gemm_fwd_bf16(ws, rc, 2 * F, W, ln_ffn_c, lp.w_gate_up, ffn_gu_c);
        launch_v72_swiglu_fwd({rc, F}, {ffn_gu_c, ffn_act_c, nullptr, nullptr}, stream);
    }
    if (use_sm120) {
        detail::gemm_fwd_bf16_add_res_sm120(
            ws,
            rc,
            W,
            F,
            ffn_act_c,
            lp.w_down,
            ws.res_hist[sub_f] + ar0 * wu,
            ws.res_hist[sub_f + 1] + ar0 * wu
        );
    } else if (use_gh200) {
        detail::gemm_fwd_bf16_add_res_gh200(
            ws,
            rc,
            W,
            F,
            ffn_act_c,
            lp.w_down,
            ws.res_hist[sub_f] + ar0 * wu,
            ws.res_hist[sub_f + 1] + ar0 * wu
        );
    } else {
        detail::gemm_fwd_bf16(ws, rc, W, F, ffn_act_c, lp.w_down, ws.d_tmp_w0);
        launch_v72_bf16_add(
            ws.res_hist[sub_f] + ar0 * wu,
            ws.d_tmp_w0,
            ws.res_hist[sub_f + 1] + ar0 * wu,
            rw_elems,
            stream
        );
    }
}

}  // namespace hydra3::v72
