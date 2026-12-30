#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_belief_heads(V72FwdContext& ctx) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    auto& out = ctx.out;
    const auto& cfg = ctx.cfg;
    const int B = ctx.B;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_gh200 = ctx.use_gh200;
    const bool run_belief = ctx.run_belief;
    cudaStream_t stream = ctx.stream;
    // 8. Belief Heads (Actor only: B1_CD1 + B2a wait + B2b danger)
    if (run_belief) {
        // Reuse d_seats_bf16 [B, 4, W] for zones (opp1,opp2,opp3,glob) & d_glob_bf16.. for red5 [B,3,W]
        // (Actually d_tiles_bf16 has B*34*W >= B*7*W, so place zones at d_tiles_bf16 and red5 at +B*4*W!)
        Bf16* b1_zones_tok = ws.d_tiles_bf16;
        Bf16* b1_red5_tok = ws.d_tiles_bf16 + static_cast<Sz>(B) * 4U * static_cast<Sz>(W);
        if (use_gh200 && (W & 7) == 0 && al16_fwd(ws.encoded) && al16_fwd(b1_zones_tok) &&
            al16_fwd(b1_red5_tok)) {
            v72_b1_gather_tokens_vec8_kernel<<<static_cast<unsigned int>(B), 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );
        } else {
            const unsigned int blk_g = static_cast<unsigned int>(
                (static_cast<Sz>(B) * 7U * static_cast<Sz>(W) + 255U) / 256U
            );
            v72_b1_gather_tokens_kernel<<<blk_g, 256U, 0U, stream>>>(
                ws.encoded,
                b1_zones_tok,
                b1_red5_tok,
                B,
                W
            );
        }
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 4,
            kV72BeliefRank,
            W,
            b1_zones_tok,
            params.bf16.w_b1_seat,
            ws.b1_seat_p
        );
        // Temporary [B*34, 128] and [B*3, 128] in d_tile_prim_f32 (sized >= max(B*34*W, B*37*128))
        float* b1_t34 = ws.d_tile_prim_f32;
        float* b1_t3 = ws.d_tile_prim_f32 + static_cast<Sz>(B) * 34U * kV72BeliefRank;
        detail::gemm_fwd_bf16_to_f32(
            ws,
            B * 34,
            kV72BeliefRank,
            W,
            ws.tiles,
            params.bf16.w_b1_tile,
            b1_t34
        );
        // Red5: contiguous [3, B, W] layout -> 3 standard TensorCore GEMMs (replaces slow n=1 WMMA!)
        for (int r = 0; r < 3; ++r) {
            detail::gemm_fwd_bf16_to_f32(
                ws,
                B,
                kV72BeliefRank,
                W,
                b1_red5_tok + static_cast<Sz>(r) * static_cast<Sz>(B) * wu,
                params.bf16.w_b1_red5 + static_cast<Sz>(r) * kV72BeliefRank * wu,
                b1_t3 + static_cast<Sz>(r) * static_cast<Sz>(B) * kV72BeliefRank
            );
        }
        if (use_gh200 && al16_fwd(b1_t34) && al16_fwd(b1_t3) && al16_fwd(ws.b1_tile_p)) {
            v72_b1_pack_tiles37_vec4_kernel<<<
                dim3(static_cast<unsigned int>(B), 5U),
                256U,
                0U,
                stream>>>(b1_t34, b1_t3, ws.b1_tile_p, B);
        } else {
            const unsigned int blk_p = static_cast<unsigned int>(
                (static_cast<Sz>(B) * 37U * kV72BeliefRank + 255U) / 256U
            );
            v72_b1_pack_tiles37_kernel<<<blk_p, 256U, 0U, stream>>>(b1_t34, b1_t3, ws.b1_tile_p, B);
        }
        v72_b1_bilinear_fwd_kernel<<<static_cast<unsigned int>(B), 128U, 0U, stream>>>(
            ws.b1_seat_p,
            ws.b1_tile_p,
            params.f32.b1_bias,
            ws.b1_logits,
            B
        );
        if (in.cd1_row_sums_4 != nullptr && in.cd1_col_sums_37 != nullptr) {
            hydra3::kernels::v8::launch_v8_cd1_bregman_dykstra_4x37_fwd(
                {B, 20, 1.0e-5F, 1.0e-12F},
                {ws.b1_logits, in.cd1_row_sums_4, in.cd1_col_sums_37, nullptr, ws.b1_probs},
                stream
            );
            out.b1_probs = ws.b1_probs;
        } else {
            out.b1_probs = nullptr;
        }
        out.b1_logits = ws.b1_logits;

        const bool want_reading =
            (cfg.enable_reading_heads && params.bf16.w_read_opp != nullptr &&
             params.bf16.w_read_tile != nullptr && ws.read_opp_logits != nullptr &&
             ws.read_tile_logits != nullptr);

        // B2a wait & B2b danger (+ fused ReadingTarget tile on GH200): 1 pass over ws.tiles!
        const bool b2_fused_ok = try_launch_b2_fused_fwd(
            {ws.tiles,
             params.bf16.w_b2_wait,
             params.f32.b_b2_wait,
             params.bf16.w_b2_danger,
             params.f32.b_b2_danger,
             ws.b2_wait_logits,
             ws.b2_danger_logits,
             want_reading ? params.bf16.w_read_tile : nullptr,
             want_reading ? params.f32.b_read_tile : nullptr,
             want_reading ? ws.read_tile_logits : nullptr,
             B,
             W},
            stream
        );
        if (!b2_fused_ok) {
            float* tmp_b2 = ws.d_tile_prim_f32;
            detail::gemm_fwd_bf16_to_f32(ws, B * 34, 3, W, ws.tiles, params.bf16.w_b2_wait, tmp_b2);
            const unsigned int blk_b2 = static_cast<unsigned int>((B * 102 + 255) / 256);
            v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
                tmp_b2,
                params.f32.b_b2_wait,
                ws.b2_wait_logits,
                B
            );
            detail::gemm_fwd_bf16_to_f32(
                ws,
                B * 34,
                3,
                W,
                ws.tiles,
                params.bf16.w_b2_danger,
                tmp_b2
            );
            v72_b2_transpose_bias_kernel<<<blk_b2, 256U, 0U, stream>>>(
                tmp_b2,
                params.f32.b_b2_danger,
                ws.b2_danger_logits,
                B
            );
        }
        out.b2_wait_logits = ws.b2_wait_logits;
        out.b2_danger_logits = ws.b2_danger_logits;

        // Optional Actor ReadingTarget aux heads: opp seats [B, 3, 8] + tiles [B, 34, 3]
        if (want_reading) {
            Bf16* opp_seats_buf = ws.d_tiles_bf16;
            const Sz tot_opp_v8 = static_cast<Sz>(B) * 3U * static_cast<Sz>(W >> 3);
            const unsigned int blk_opp = static_cast<unsigned int>((tot_opp_v8 + 255U) / 256U);
            v72_extract_opp_seats_bf16_kernel<<<blk_opp, 256U, 0U, stream>>>(
                ws.seats,
                opp_seats_buf,
                B,
                W
            );
            if (!try_launch_small_out_proj_fwd<8>(
                    {opp_seats_buf,
                     params.bf16.w_read_opp,
                     params.f32.b_read_opp,
                     ws.read_opp_logits,
                     nullptr,
                     0.0F,
                     B * 3,
                     W},
                    stream
                )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    B * 3,
                    kV73ReadingOppDim,
                    W,
                    opp_seats_buf,
                    params.bf16.w_read_opp,
                    ws.read_opp_logits
                );
                v72_add_bias_f32_kernel<<<
                    static_cast<unsigned int>((B * 3 * kV73ReadingOppDim + 255) / 256),
                    256U,
                    0U,
                    stream>>>(ws.read_opp_logits, params.f32.b_read_opp, B * 3, kV73ReadingOppDim);
            }
            if (!b2_fused_ok &&
                !try_launch_small_out_proj_fwd<3>(
                    {ws.tiles,
                     params.bf16.w_read_tile,
                     params.f32.b_read_tile,
                     ws.read_tile_logits,
                     nullptr,
                     0.0F,
                     B * 34,
                     W},
                    stream
                )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    B * 34,
                    kV73ReadingTileDim,
                    W,
                    ws.tiles,
                    params.bf16.w_read_tile,
                    ws.read_tile_logits
                );
                v72_add_bias_f32_kernel<<<
                    static_cast<unsigned int>((B * 34 * kV73ReadingTileDim + 255) / 256),
                    256U,
                    0U,
                    stream>>>(
                    ws.read_tile_logits,
                    params.f32.b_read_tile,
                    B * 34,
                    kV73ReadingTileDim
                );
            }
            out.read_opp_logits = ws.read_opp_logits;
            out.read_tile_logits = ws.read_tile_logits;
        } else {
            out.read_opp_logits = nullptr;
            out.read_tile_logits = nullptr;
        }
    } else {
        out.b1_probs = out.b1_logits = out.b2_wait_logits = out.b2_danger_logits = nullptr;
        out.read_opp_logits = out.read_tile_logits = nullptr;
    }
}

}  // namespace hydra3::v72
