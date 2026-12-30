#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_value_head(V72FwdContext& ctx) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    auto& out = ctx.out;
    const auto& cfg = ctx.cfg;
    const int B = ctx.B;
    const int S = ctx.S;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    // 7. PMA-4 + 2-Block SimBaV2 4-Seat Critic (+ HL-Gauss 21-bin head)
    if (!in.skip_value_head) {
        if (!(use_sm120 &&
              sm120::try_launch_v72_pma4_pool_fwd_sm120(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                  stream
              )) &&
            !(use_gh200 &&
              gh200::try_launch_v72_pma4_pool_fwd_gh200(
                  {B, S, W, cfg.pma_seeds},
                  {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                  stream
              ))) {
            launch_v72_pma4_pool_fwd(
                {B, S, W, cfg.pma_seeds},
                {ws.encoded, params.bf16.pma_seeds, ws.pma_pooled, ws.pma_attn_w},
                stream
            );
        }
        detail::gemm_fwd_bf16(ws, B, W, 4 * W, ws.pma_pooled, params.bf16.w_critic_in, ws.d_cr_h0);
        launch_add_bias_silu_bf16(
            ws.d_cr_h0,
            params.bf16.b_critic_in,
            nullptr,
            nullptr,
            ws.cr_h0,
            B,
            W,
            stream
        );
        // SimBaV2 Hyper-MLP (arXiv:2502.15280): ReLU(w_sb1 @ h0) -> w_sb2 -> pre-LERP L2Norm -> LERP -> L2Norm.
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h0, params.bf16.w_sb1, ws.cr_sb1_res);
        const Sz cr_numel = static_cast<Sz>(B) * wu;
        const unsigned int blk_sb_relu = static_cast<unsigned int>((cr_numel + 255U) / 256U);
        v72_relu_bf16_fwd_kernel<<<blk_sb_relu, 256U, 0U, stream>>>(
            ws.cr_sb1_res,
            ws.cr_h1,
            cr_numel
        );
        detail::gemm_fwd_bf16(ws, B, W, W, ws.cr_h1, params.bf16.w_sb2, ws.cr_sb2_res);
        hydra3::kernels::v8::launch_v8_simbav2_block_fwd(
            {B, W, cfg.rms_eps, 0.1F},
            {ws.cr_h0, ws.cr_sb2_res, params.f32.alpha_sb1, ws.cr_h2, ws.cr_sb1_rstd},
            stream
        );
        detail::gemm_fwd_bf16_to_f32(ws, B, 16, W, ws.cr_h2, params.bf16.w_rank4, ws.rank4_logits);
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * 16 + 255) / 256),
            256U,
            0U,
            stream>>>(ws.rank4_logits, params.f32.b_rank4, B, 16);
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B,
            cfg.hl_gauss_bins,
            W,
            ws.cr_h2,
            params.bf16.w_hlgauss,
            ws.hlgauss_logits
        );
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((B * cfg.hl_gauss_bins + 255) / 256),
            256U,
            0U,
            stream>>>(ws.hlgauss_logits, params.f32.b_hlgauss, B, cfg.hl_gauss_bins);
        out.rank4_logits = ws.rank4_logits;
        out.hlgauss_logits = ws.hlgauss_logits;
    } else {
        out.rank4_logits = nullptr;
        out.hlgauss_logits = nullptr;
    }
}

}  // namespace hydra3::v72
