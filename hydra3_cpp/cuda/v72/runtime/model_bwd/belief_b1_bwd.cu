#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_belief_b1(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const auto& tgt = ctx.tgt;
    float* d_loss_slots7 = ctx.d_loss_slots7;
    const int B = ctx.B;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_gh200 = ctx.use_gh200;
    const int cur_dev = ctx.cur_dev;
    cudaStream_t stream = ctx.stream;
    if (tgt.b1_target_counts != nullptr && in.cd1_row_sums_4 != nullptr &&
        in.cd1_col_sums_37 != nullptr && tgt.b1_weight > 0.0F) {
        // Scale B1 loss & Schur VJP by exact active hero count (row_sum > 0) so League masking
        // never dilutes B1 gradients or telemetry.
        const float* b1_scale_dev = nullptr;
        const float* b1_rescale_dev = nullptr;
        if (ws.bwd_scalar_scratch != nullptr) {
            v72_b1_active_scale_kernel<<<1U, 256U, 0U, stream>>>(
                in.cd1_row_sums_4,
                B,
                tgt.b1_weight,
                ws.bwd_scalar_scratch
            );
            b1_scale_dev = ws.bwd_scalar_scratch;
            b1_rescale_dev = ws.bwd_scalar_scratch + 1;
        }
        // Use tikhonov_damp=1e-3 (well above FP32 ULP of wall Laplacian s33~50) to pin the
        // Laplacian [1,1,1,1] gauge mode cleanly without Cholesky cancellation in FP32.
        hydra3::kernels::v8::Cd1SchurBwdConfig cd1_bwd_cfg{};
        cd1_bwd_cfg.batch = B;
        cd1_bwd_cfg.tikhonov_damp = 1.0e-3F;
        cd1_bwd_cfg.box_eps = 1.0e-6F;
        cd1_bwd_cfg.loss_scale = tgt.b1_weight / static_cast<float>(B);
        cd1_bwd_cfg.fused_kl_mode = true;
        cd1_bwd_cfg.normalize_by_unseen = true;
        if (d_loss_slots7 != nullptr) {
            const Sz b1_elems = static_cast<Sz>(B) * 148U;
            const unsigned int blk_l = static_cast<unsigned int>((b1_elems + 255U) / 256U);
            v72_b1_kl_loss_kernel<<<blk_l, 256U, 0U, stream>>>(
                ws.b1_probs,
                tgt.b1_target_counts,
                in.cd1_row_sums_4,
                d_loss_slots7 + 4,
                cd1_bwd_cfg.loss_scale,
                b1_elems,
                b1_scale_dev
            );
        }
        hydra3::kernels::v8::launch_v8_cd1_schur_4x4_vjp_bwd(
            cd1_bwd_cfg,
            {ws.b1_probs,
             in.cd1_row_sums_4,
             in.cd1_col_sums_37,
             nullptr,
             tgt.b1_target_counts,
             ws.d_b1_logits_f32},
            stream
        );
        const bool b1_fused_gh200 =
            (use_gh200 && (W & 7) == 0 && al16_bwd(ws.d_b1_logits_f32) && al16_bwd(ws.b1_seat_p) &&
             al16_bwd(ws.b1_tile_p) && al16_bwd(ws.d_tile_prim_bf16) &&
             al16_bwd(ws.d_b1_tile_p_f32) && al16_bwd(ws.encoded) && al16_bwd(ws.d_tiles_bf16) &&
             al16_bwd(ws.d_tile_edit_bf16) && al16_bwd(ws.d_tmp_w0) && al16_bwd(ws.d_encoded_f32));
        Bf16* b1_zones_tok = ws.d_tiles_bf16;
        Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * wu;
        Bf16* d_zones_out = ws.d_tile_edit_bf16;
        Bf16* d_red5_out = ws.d_tile_edit_bf16 + static_cast<Sz>(B) * 4U * wu;
        Bf16* d_b1_tiles_out = ws.d_tmp_w0;  // B*39*W >= B*34*W (no overlap with d_tile_edit_bf16)

        if (b1_fused_gh200) {
            Bf16* d_b1s_bf16 = ws.d_tile_prim_bf16;
            Bf16* dt34_b = reinterpret_cast<Bf16*>(ws.d_b1_tile_p_f32);
            Bf16* dt3_b = dt34_b + static_cast<Sz>(B) * 34U * kV72BeliefRank;
            const int sm_cnt = query_cur_sm_count_bwd(cur_dev);
            const int max_b1_blks = std::max(1, sm_cnt * 6);
            const unsigned int b1_blks =
                static_cast<unsigned int>((B < max_b1_blks) ? B : max_b1_blks);
            v72_b1_bilinear_bwd_fused_bf16_kernel<<<b1_blks, 128U, 0U, stream>>>(
                {ws.d_b1_logits_f32,
                 ws.b1_seat_p,
                 ws.b1_tile_p,
                 d_b1s_bf16,
                 dt34_b,
                 dt3_b,
                 params.grad.b1_bias,
                 b1_rescale_dev,
                 B}
            );
            v72_b1_regather_tokens_vec8_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B * 4,
                kV72BeliefRank,
                W,
                d_b1s_bf16,
                b1_zones_tok,
                params.grad.w_b1_seat
            );
            detail::gemm_dx_bf16(
                ws,
                B * 4,
                kV72BeliefRank,
                W,
                d_b1s_bf16,
                params.bf16.w_b1_seat,
                d_zones_out
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B * 34,
                kV72BeliefRank,
                W,
                dt34_b,
                ws.tiles,
                params.grad.w_b1_tile
            );
            detail::gemm_dx_bf16(
                ws,
                B * 34,
                kV72BeliefRank,
                W,
                dt34_b,
                params.bf16.w_b1_tile,
                d_b1_tiles_out
            );
            for (int r = 0; r < 3; ++r) {
                const Sz r_off_b = static_cast<Sz>(r) * static_cast<Sz>(B);
                detail::gemm_dx_bf16(
                    ws,
                    B,
                    kV72BeliefRank,
                    W,
                    dt3_b + r_off_b * kV72BeliefRank,
                    params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                    d_red5_out + r_off_b * wu
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B,
                    kV72BeliefRank,
                    W,
                    dt3_b + r_off_b * kV72BeliefRank,
                    b1_red5_tok + r_off_b * wu,
                    params.grad.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu
                );
            }
            const unsigned int blk_y = static_cast<unsigned int>((39 * (W >> 3) + 255) / 256);
            v72_b1_scatter_all_gh200_kernel<<<
                dim3(static_cast<unsigned int>(B), blk_y),
                256U,
                0U,
                stream>>>({d_b1_tiles_out, d_zones_out, d_red5_out, ws.d_encoded_f32, B, W});
        } else {
            v72_b1_bilinear_bwd_kernel<<<static_cast<unsigned int>(B), 128U, 0U, stream>>>(
                ws.d_b1_logits_f32,
                ws.b1_seat_p,
                ws.b1_tile_p,
                ws.d_b1_seat_p_f32,
                ws.d_b1_tile_p_f32,
                params.grad.b1_bias,
                B,
                b1_rescale_dev
            );

            const unsigned int blk_g =
                static_cast<unsigned int>((static_cast<Sz>(B) * 7U * wu + 255U) / 256U);
            v72_b1_regather_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );

            // Seat projection dW & dX
            Bf16* d_b1s_bf16 = ws.d_tile_prim_bf16;
            ctx.run_f32_to_bf16(
                ws.d_b1_seat_p_f32,
                d_b1s_bf16,
                static_cast<Sz>(B) * 4U * kV72BeliefRank
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B * 4,
                kV72BeliefRank,
                W,
                d_b1s_bf16,
                b1_zones_tok,
                params.grad.w_b1_seat
            );
            detail::gemm_dx_bf16(
                ws,
                B * 4,
                kV72BeliefRank,
                W,
                d_b1s_bf16,
                params.bf16.w_b1_seat,
                d_zones_out
            );

            // Unpack d_b1_tile_p [B, 37, 128] -> dt34 [B, 34, 128] & dt3 [B, 3, 128]
            float* dt34_f = ws.d_tile_prim_f32;
            float* dt3_f = ws.d_tile_prim_f32 + static_cast<Sz>(B) * 34U * kV72BeliefRank;
            const unsigned int blk_u = static_cast<unsigned int>(
                (static_cast<Sz>(B) * 37U * kV72BeliefRank + 255U) / 256U
            );
            v72_b1_unpack_dtiles37_kernel<<<blk_u, 256U, 0U, stream>>>(
                ws.d_b1_tile_p_f32,
                dt34_f,
                dt3_f,
                B
            );
            Bf16* dt34_b = ws.d_tile_prim_bf16;
            ctx.run_f32_to_bf16(dt34_f, dt34_b, static_cast<Sz>(B) * 34U * kV72BeliefRank);
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B * 34,
                kV72BeliefRank,
                W,
                dt34_b,
                ws.tiles,
                params.grad.w_b1_tile
            );
            detail::gemm_dx_bf16(
                ws,
                B * 34,
                kV72BeliefRank,
                W,
                dt34_b,
                params.bf16.w_b1_tile,
                d_b1_tiles_out
            );
            launch_v72_scatter_add_slices(
                B,
                W,
                {d_b1_tiles_out, nullptr, nullptr, ws.d_encoded_f32},
                stream
            );

            // Red5 dW & dX: contiguous [3, B, W] & [3, B, 128] -> standard TensorCore GEMMs!
            Bf16* dt3_b = ws.d_tile_prim_bf16;
            ctx.run_f32_to_bf16(dt3_f, dt3_b, static_cast<Sz>(B) * 3U * kV72BeliefRank);
            for (int r = 0; r < 3; ++r) {
                const Sz r_off_b = static_cast<Sz>(r) * static_cast<Sz>(B);
                detail::gemm_dx_bf16(
                    ws,
                    B,
                    kV72BeliefRank,
                    W,
                    dt3_b + r_off_b * kV72BeliefRank,
                    params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                    d_red5_out + r_off_b * wu
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B,
                    kV72BeliefRank,
                    W,
                    dt3_b + r_off_b * kV72BeliefRank,
                    b1_red5_tok + r_off_b * wu,
                    params.grad.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu
                );
            }
            v72_b1_scatter_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                d_zones_out,
                d_red5_out,
                ws.d_encoded_f32,
                B,
                W
            );
        }
    }
}

}  // namespace hydra3::v72
