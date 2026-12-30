#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_belief_b2(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& tgt = ctx.tgt;
    float* d_loss_slots7 = ctx.d_loss_slots7;
    const int B = ctx.B;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    const bool has_b2_wait = (tgt.b2_wait_targets != nullptr && tgt.b2_wait_weight > 0.0F);
    const bool has_b2_danger = (tgt.b2_danger_targets != nullptr && tgt.b2_danger_weight > 0.0F);
    const bool want_reading = (cfg.enable_reading_heads && tgt.read_target_weight > 0.0F && B > 0);
    const bool has_read_opp =
        (want_reading && tgt.read_opp_targets != nullptr && params.bf16.w_read_opp != nullptr &&
         ws.read_opp_logits != nullptr && ws.d_read_opp_f32 != nullptr);
    const bool has_read_tile =
        (want_reading && tgt.read_tile_targets != nullptr && params.bf16.w_read_tile != nullptr &&
         ws.read_tile_logits != nullptr && ws.d_read_tile_f32 != nullptr);

    if (has_b2_wait) {
        (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
            {B * 102, tgt.b2_wait_weight, tgt.b2_pos_weight},
            ws.b2_wait_logits,
            tgt.b2_wait_targets,
            ws.d_b2_wait_f32,
            d_loss_slots7 ? (d_loss_slots7 + 5) : nullptr,
            stream
        );
    }
    if (has_b2_danger) {
        (use_gh200 ? launch_v72_bce_logits_loss_bwd_multi_cta : launch_v72_bce_logits_loss_bwd)(
            {B * 102, tgt.b2_danger_weight, tgt.b2_pos_weight},
            ws.b2_danger_logits,
            tgt.b2_danger_targets,
            ws.d_b2_danger_f32,
            d_loss_slots7 ? (d_loss_slots7 + 6) : nullptr,
            stream
        );
    }
    int* read_n_act2 = nullptr;
    if ((has_read_opp || has_read_tile) && ws.bwd_scalar_scratch != nullptr) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.bwd_scalar_scratch, 0, 2U * sizeof(int), stream),
            "v72 zero reading active counts"
        );
        read_n_act2 = reinterpret_cast<int*>(ws.bwd_scalar_scratch);
        const int opp_rows = has_read_opp ? (B * 3) : 0;
        const int tile_rows = has_read_tile ? (B * 34) : 0;
        const int max_rows = (opp_rows > tile_rows) ? opp_rows : tile_rows;
        const unsigned int raw_cnt = static_cast<unsigned int>((max_rows + 255) / 256);
        const unsigned int blk_cnt = (raw_cnt < 512U) ? raw_cnt : 512U;
        v72_reading_count_active_kernel<<<blk_cnt, 256U, 0U, stream>>>(
            has_read_opp ? tgt.read_opp_targets : nullptr,
            opp_rows,
            has_read_tile ? tgt.read_tile_targets : nullptr,
            tile_rows,
            read_n_act2
        );
    }
    if (has_read_tile) {
        const int* tile_n_act_dev = (read_n_act2 != nullptr) ? (read_n_act2 + 1) : nullptr;
        const unsigned int raw_tile = static_cast<unsigned int>((B * 34 + 255) / 256);
        const unsigned int blk_tile_loss =
            (tile_n_act_dev != nullptr) ? ((raw_tile < 512U) ? raw_tile : 512U) : 1U;
        v72_reading_tile_loss_bwd_kernel<<<blk_tile_loss, 256U, 0U, stream>>>(
            {ws.read_tile_logits,
             tgt.read_tile_targets,
             ws.d_read_tile_f32,
             tile_n_act_dev,
             B * 34,
             tgt.read_target_weight}
        );
    }

    const bool tile_heads_fused = (has_b2_wait || has_b2_danger || has_read_tile) &&
        try_launch_b2_proj_bwd_scatter(
                                      {ws.tiles,
                                       has_b2_wait ? ws.d_b2_wait_f32 : nullptr,
                                       has_b2_wait ? params.bf16.w_b2_wait : nullptr,
                                       has_b2_wait ? params.grad.w_b2_wait : nullptr,
                                       has_b2_wait ? params.grad.b_b2_wait : nullptr,
                                       has_b2_danger ? ws.d_b2_danger_f32 : nullptr,
                                       has_b2_danger ? params.bf16.w_b2_danger : nullptr,
                                       has_b2_danger ? params.grad.w_b2_danger : nullptr,
                                       has_b2_danger ? params.grad.b_b2_danger : nullptr,
                                       has_read_tile ? ws.d_read_tile_f32 : nullptr,
                                       has_read_tile ? params.bf16.w_read_tile : nullptr,
                                       has_read_tile ? params.grad.w_read_tile : nullptr,
                                       has_read_tile ? params.grad.b_read_tile : nullptr,
                                       ws.d_encoded_f32,
                                       B,
                                       W},
                                      stream
        );
    if (!tile_heads_fused && (has_b2_wait || has_b2_danger)) {
        auto run_b2_bwd_proj = [&](const float* d_logits,
                                   const Bf16* w_bf16,
                                   float* dw_f32,
                                   float* db_f32) {
            float* d_b34_3 = ws.d_tile_prim_f32;
            const unsigned int blk = static_cast<unsigned int>((B * 102 + 255) / 256);
            v72_b2_untranspose_bwd_kernel<<<blk, 256U, 0U, stream>>>(d_logits, d_b34_3, db_f32, B);
            Bf16* d_b34_3_bf = ws.d_tile_prim_bf16;
            ctx.run_f32_to_bf16(d_b34_3, d_b34_3_bf, static_cast<Sz>(B) * 102U);
            detail::gemm_dw_bf16_accum_f32(ws, B * 34, 3, W, d_b34_3_bf, ws.tiles, dw_f32);
            detail::gemm_dx_bf16(ws, B * 34, 3, W, d_b34_3_bf, w_bf16, ws.d_tiles_bf16);
            launch_v72_scatter_add_slices(
                B,
                W,
                {ws.d_tiles_bf16, nullptr, nullptr, ws.d_encoded_f32},
                stream
            );
        };
        if (has_b2_wait) {
            run_b2_bwd_proj(
                ws.d_b2_wait_f32,
                params.bf16.w_b2_wait,
                params.grad.w_b2_wait,
                params.grad.b_b2_wait
            );
        }
        if (has_b2_danger) {
            run_b2_bwd_proj(
                ws.d_b2_danger_f32,
                params.bf16.w_b2_danger,
                params.grad.w_b2_danger,
                params.grad.b_b2_danger
            );
        }
    }

    // Optional Actor ReadingTarget aux heads backward (opp [B, 3, 8] + fallback tile [B, 34, 3])
    if (has_read_opp) {
        const int* opp_n_act_dev = (read_n_act2 != nullptr) ? (read_n_act2 + 0) : nullptr;
        const unsigned int raw_opp = static_cast<unsigned int>((B * 3 + 127) / 128);
        const unsigned int blk_opp_loss =
            (opp_n_act_dev != nullptr) ? ((raw_opp < 512U) ? raw_opp : 512U) : 1U;
        v72_reading_opp_loss_bwd_kernel<<<blk_opp_loss, 128U, 0U, stream>>>(
            {ws.read_opp_logits,
             tgt.read_opp_targets,
             ws.d_read_opp_f32,
             opp_n_act_dev,
             B * 3,
             tgt.read_target_weight}
        );
        if (!try_launch_read_opp_proj_bwd_scatter(
                {ws.d_read_opp_f32,
                 ws.seats,
                 params.bf16.w_read_opp,
                 ws.d_encoded_f32,
                 params.grad.w_read_opp,
                 params.grad.b_read_opp,
                 B,
                 W},
                stream
            )) {
            Bf16* opp_seats_buf = ws.d_tiles_bf16;
            Bf16* d_opp_seats_bf16 = ws.d_tile_edit_bf16;
            const Sz tot_opp_v8 = static_cast<Sz>(B) * 3U * static_cast<Sz>(W >> 3);
            const unsigned int blk_opp = static_cast<unsigned int>((tot_opp_v8 + 255U) / 256U);
            v72_bwd_extract_opp_seats_kernel<<<blk_opp, 256U, 0U, stream>>>(
                ws.seats,
                opp_seats_buf,
                B,
                W
            );
            if (!try_launch_small_out_proj_bwd<8, 2>(
                    {ws.d_read_opp_f32,
                     opp_seats_buf,
                     params.bf16.w_read_opp,
                     d_opp_seats_bf16,
                     params.grad.w_read_opp,
                     params.grad.b_read_opp,
                     B * 3,
                     W,
                     false},
                    stream
                )) {
                v72_reduce_bias_f32_kernel<<<
                    static_cast<unsigned int>(kV73ReadingOppDim),
                    256U,
                    0U,
                    stream>>>(ws.d_read_opp_f32, params.grad.b_read_opp, B * 3, kV73ReadingOppDim);
                Bf16* dro_bf = ws.d_tile_prim_bf16;
                ctx.run_f32_to_bf16(
                    ws.d_read_opp_f32,
                    dro_bf,
                    static_cast<Sz>(B) * 3U * static_cast<Sz>(kV73ReadingOppDim)
                );
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    B * 3,
                    kV73ReadingOppDim,
                    W,
                    dro_bf,
                    opp_seats_buf,
                    params.grad.w_read_opp
                );
                detail::gemm_dx_bf16(
                    ws,
                    B * 3,
                    kV73ReadingOppDim,
                    W,
                    dro_bf,
                    params.bf16.w_read_opp,
                    d_opp_seats_bf16
                );
            }
            v72_scatter_opp_seats_grad_kernel<<<blk_opp, 256U, 0U, stream>>>(
                d_opp_seats_bf16,
                ws.d_encoded_f32,
                B,
                W
            );
        }
    }
    if (has_read_tile && !tile_heads_fused) {
        if (!try_launch_small_out_proj_bwd<3, 4>(
                {ws.d_read_tile_f32,
                 ws.tiles,
                 params.bf16.w_read_tile,
                 ws.d_tiles_bf16,
                 params.grad.w_read_tile,
                 params.grad.b_read_tile,
                 B * 34,
                 W,
                 false},
                stream
            )) {
            v72_reduce_bias_f32_kernel<<<
                static_cast<unsigned int>(kV73ReadingTileDim),
                256U,
                0U,
                stream>>>(ws.d_read_tile_f32, params.grad.b_read_tile, B * 34, kV73ReadingTileDim);
            Bf16* drt_bf = ws.d_tile_prim_bf16;
            ctx.run_f32_to_bf16(
                ws.d_read_tile_f32,
                drt_bf,
                static_cast<Sz>(B) * 34U * static_cast<Sz>(kV73ReadingTileDim)
            );
            detail::gemm_dw_bf16_accum_f32(
                ws,
                B * 34,
                kV73ReadingTileDim,
                W,
                drt_bf,
                ws.tiles,
                params.grad.w_read_tile
            );
            detail::gemm_dx_bf16(
                ws,
                B * 34,
                kV73ReadingTileDim,
                W,
                drt_bf,
                params.bf16.w_read_tile,
                ws.d_tiles_bf16
            );
        }
        launch_v72_scatter_add_slices(
            B,
            W,
            {ws.d_tiles_bf16, nullptr, nullptr, ws.d_encoded_f32},
            stream
        );
    }
}

}  // namespace hydra3::v72
