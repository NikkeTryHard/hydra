#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_critic(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const auto& tgt = ctx.tgt;
    float* d_loss_slots7 = ctx.d_loss_slots7;
    const int B = ctx.B;
    const int S = ctx.S;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    // 2. PMA-4 + SimBaV2 4-Seat Critic (+ HL-Gauss) Loss & Backward
    const bool has_rk4 = !in.skip_value_head &&
        ((tgt.rank4_targets != nullptr || tgt.rank4_soft_targets != nullptr) &&
         tgt.rank4_weight > 0.0F);
    const bool has_hlg =
        !in.skip_value_head && (tgt.hlgauss_targets != nullptr && tgt.hlgauss_weight > 0.0F);
    if (has_rk4 || has_hlg) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.d_cr_h2, 0, static_cast<Sz>(B) * wu * sizeof(Bf16), stream),
            "v72 zero d_cr_h2"
        );
        if (has_rk4) {
            (use_gh200 ? launch_v72_rank4_ce_loss_bwd_multi_cta : launch_v72_rank4_ce_loss_bwd)(
                {B, tgt.rank4_weight},
                ws.rank4_logits,
                tgt.rank4_targets,
                ws.d_rank4_f32,
                d_loss_slots7 ? (d_loss_slots7 + 2) : nullptr,
                stream,
                tgt.rank4_soft_targets
            );
            v72_reduce_bias_f32_kernel<<<16U, 256U, 0U, stream>>>(
                ws.d_rank4_f32,
                params.grad.b_rank4,
                B,
                16
            );
            Bf16* drk_b = ws.d_cr_sb_res;  // B*W >= B*16
            ctx.run_f32_to_bf16(ws.d_rank4_f32, drk_b, static_cast<Sz>(B) * 16U);
            detail::gemm_dw_bf16_accum_f32(ws, B, 16, W, drk_b, ws.cr_h2, params.grad.w_rank4);
            detail::gemm_dx_bf16(ws, B, 16, W, drk_b, params.bf16.w_rank4, ws.d_cr_h2, 1.0F);
        }
        if (has_hlg) {
            if (tgt.hlgauss_soft_blend_bf16 != nullptr && tgt.hlgauss_soft_blend_beta > 0.0F) {
                const unsigned int hlg_blks = static_cast<unsigned int>((B + 7) / 8);
                v72_hlgauss_soft_blend_loss_bwd_kernel<<<hlg_blks, 256U, 0U, stream>>>(
                    {ws.hlgauss_logits,
                     tgt.hlgauss_targets,
                     tgt.hlgauss_mask,
                     tgt.hlgauss_soft_blend_bf16,
                     ws.d_hlgauss_f32,
                     d_loss_slots7 ? (d_loss_slots7 + 3) : nullptr,
                     B,
                     cfg.hl_gauss_bins,
                     kV72HlGaussMin,
                     kV72HlGaussMax,
                     kV72HlGaussSigma,
                     tgt.hlgauss_weight,
                     tgt.hlgauss_soft_blend_beta}
                );
                detail::ck_cuda(cudaGetLastError(), "v72_hlgauss_soft_blend_loss_bwd");
            } else {
                hydra3::kernels::v8::launch_v8_hl_gauss_loss_bwd(
                    {B,
                     cfg.hl_gauss_bins,
                     kV72HlGaussMin,
                     kV72HlGaussMax,
                     kV72HlGaussSigma,
                     tgt.hlgauss_weight},
                    ws.hlgauss_logits,
                    tgt.hlgauss_targets,
                    tgt.hlgauss_mask,
                    ws.d_hlgauss_f32,
                    d_loss_slots7 ? (d_loss_slots7 + 3) : nullptr,
                    stream
                );
            }
            v72_reduce_bias_f32_kernel<<<
                static_cast<unsigned int>(cfg.hl_gauss_bins),
                256U,
                0U,
                stream>>>(ws.d_hlgauss_f32, params.grad.b_hlgauss, B, cfg.hl_gauss_bins);
            Bf16* dhlg_b = ws.d_cr_sb_res;
            ctx.run_f32_to_bf16(
                ws.d_hlgauss_f32,
                dhlg_b,
                static_cast<Sz>(B) * static_cast<Sz>(cfg.hl_gauss_bins)
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B,
                cfg.hl_gauss_bins,
                W,
                dhlg_b,
                ws.cr_h2,
                params.grad.w_hlgauss
            );
            detail::gemm_dx_bf16(
                ws,
                B,
                cfg.hl_gauss_bins,
                W,
                dhlg_b,
                params.bf16.w_hlgauss,
                ws.d_cr_h2,
                1.0F
            );
        }

        // SimBaV2 Hyper-MLP backward: block LERP+L2Norm -> w_sb2 -> ReLU -> w_sb1 (accum into skip d_cr_h0).
        hydra3::kernels::v8::launch_v8_simbav2_block_bwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.d_cr_h2,
             ws.cr_h0,
             ws.cr_sb2_res,
             params.f32.alpha_sb1,
             ws.cr_sb1_rstd,
             ws.d_cr_h0,
             ws.d_cr_sb_res,
             params.grad.alpha_sb1},
            stream
        );
        detail::gemm_dw_bf16_accum_f32(ws, B, W, W, ws.d_cr_sb_res, ws.cr_h1, params.grad.w_sb2);
        detail::gemm_dx_bf16(ws, B, W, W, ws.d_cr_sb_res, params.bf16.w_sb2, ws.d_cr_h1);
        const Sz cr_numel = static_cast<Sz>(B) * wu;
        const unsigned int blk_sb_relu = static_cast<unsigned int>((cr_numel + 255U) / 256U);
        v72_relu_bf16_bwd_kernel<<<blk_sb_relu, 256U, 0U, stream>>>(
            ws.cr_sb1_res,
            ws.d_cr_h1,
            ws.d_cr_sb_res,
            cr_numel
        );
        detail::gemm_dw_bf16_accum_f32(ws, B, W, W, ws.d_cr_sb_res, ws.cr_h0, params.grad.w_sb1);
        detail::gemm_dx_bf16(ws, B, W, W, ws.d_cr_sb_res, params.bf16.w_sb1, ws.d_cr_h0, 1.0F);

        // Recompute cr_h0 pre-activation (small [B, W] GEMM) for exact SiLU bwd -> d_pma_pooled
        detail::gemm_fwd_bf16(
            ws,
            B,
            W,
            4 * W,
            ws.pma_pooled,
            params.bf16.w_critic_in,
            ws.d_cr_sb_res
        );
        const unsigned int blk_cr =
            static_cast<unsigned int>((static_cast<Sz>(B) * wu + 255U) / 256U);
        v72_add_bias_bf16_kernel<<<blk_cr, 256U, 0U, stream>>>(
            ws.d_cr_sb_res,
            params.bf16.b_critic_in,
            ws.d_cr_h2,
            B,
            W
        );
        ctx.run_silu_bias_bwd(
            ws.d_cr_h2,
            ws.d_cr_h0,
            ws.d_cr_sb_res,
            params.grad.b_critic_in,
            B,
            W
        );
        detail::gemm_dw_bf16_accum_f32(
            ws,
            B,
            W,
            4 * W,
            ws.d_cr_sb_res,
            ws.pma_pooled,
            params.grad.w_critic_in
        );
        detail::gemm_dx_bf16(
            ws,
            B,
            W,
            4 * W,
            ws.d_cr_sb_res,
            params.bf16.w_critic_in,
            ws.d_pma_pooled
        );
        if (!(use_sm120 &&
              sm120::try_launch_v72_pma4_pool_bwd_sm120(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded,
                   params.bf16.pma_seeds,
                   ws.pma_attn_w,
                   ws.d_pma_pooled,
                   ws.d_encoded_f32,
                   params.grad.pma_seeds},
                  stream
              )) &&
            !(use_gh200 &&
              gh200::try_launch_v72_pma4_pool_bwd_gh200(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded,
                   params.bf16.pma_seeds,
                   ws.pma_attn_w,
                   ws.d_pma_pooled,
                   ws.d_encoded_f32,
                   params.grad.pma_seeds},
                  stream
              ))) {
            launch_v72_pma4_pool_bwd(
                {B, S, W, cfg.pma_seeds},
                {ws.encoded,
                 params.bf16.pma_seeds,
                 ws.pma_attn_w,
                 ws.d_pma_pooled,
                 ws.d_encoded_f32,
                 params.grad.pma_seeds},
                stream
            );
        }
    }
}

}  // namespace hydra3::v72
