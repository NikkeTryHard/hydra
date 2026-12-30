#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_scorer_layer(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const int B = ctx.B;
    const int TC = ctx.TC;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const int cur_dev = ctx.cur_dev;
    const int tc_gemm = ctx.tc_gemm;
    const bool wrote_d_sc_mid = ctx.wrote_d_sc_mid;
    const bool gh200_direct_store_d_enc = ctx.gh200_direct_store_d_enc;
    cudaStream_t stream = ctx.stream;
    cudaStream_t dw_stream = ctx.dw_stream;

    // Deep 2nd scorer layer backward (residual + SiLU); skipped if every active head was stop-grad.
    if (wrote_d_sc_mid) {
        ctx.run_silu_bias_bwd(
            ws.sc_mid_pre,
            ws.d_sc_mid_act,
            ws.d_sc_mid_pre,
            params.grad.b_scorer_mid,
            TC,
            W
        );
        if (use_gh200 && tc_gemm > TC) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.d_sc_mid_pre + static_cast<Sz>(TC) * wu,
                    0,
                    static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                    stream
                ),
                "v72 gh200 zero d_sc_mid_pre pad"
            );
        }
        detail::gemm_dw_bf16_accum_f32(
            ws,
            tc_gemm,
            W,
            W,
            ws.d_sc_mid_pre,
            ws.sc_hact,
            params.grad.w_scorer_mid
        );
        if (use_sm120) {
            sm120::lt_gemm_bf16_sm120(
                ws,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                W,
                TC,
                W,
                params.bf16.w_scorer_mid,
                W,
                ws.d_sc_mid_pre,
                W,
                ws.d_sc_mid_pre,
                ws.d_sc_hact,
                W,
                CUDA_R_16BF,
                1.0F,
                stream
            );
        } else if (use_gh200) {
            gh200::lt_gemm_bf16_gh200(
                ws,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                W,
                tc_gemm,
                W,
                params.bf16.w_scorer_mid,
                W,
                ws.d_sc_mid_pre,
                W,
                ws.d_sc_mid_pre,
                ws.d_sc_hact,
                W,
                CUDA_R_16BF,
                1.0F,
                stream
            );
        } else {
            detail::gemm_dx_bf16(
                ws,
                TC,
                W,
                W,
                ws.d_sc_mid_pre,
                params.bf16.w_scorer_mid,
                ws.d_sc_hact
            );
            // Add residual skip from sc_mid_pre into d_sc_hact
            launch_v72_bf16_add(
                ws.d_sc_hact,
                ws.d_sc_mid_pre,
                ws.d_sc_hact,
                static_cast<Sz>(TC) * static_cast<Sz>(W),
                stream
            );
        }

        const bool has_hero =
            (cfg.is_v73_wire() && params.bf16.w_hero_seat != nullptr &&
             ws.d_hero_seat_proj_bf16 != nullptr && ws.d_hero_seat_proj_f32 != nullptr);
        const bool has_cf =
            (cfg.is_v73_wire() && params.grad.w_cand_feat != nullptr &&
             in.cand_feat_bf16 != nullptr);

        if (use_gh200 && (W & 63) == 0 && W >= 64 && al16_bwd(ws.sc_hpre) &&
            al16_bwd(ws.d_sc_hact) && al16_bwd(ws.d_tile_prim_bf16) &&
            al16_bwd(ws.d_tile_edit_bf16) && al16_bwd(ws.d_seat_proj_bf16) &&
            al16_bwd(ws.d_glob_proj_bf16) && (!has_hero || al16_bwd(ws.d_hero_seat_proj_bf16)) &&
            al16_bwd(params.grad.kind_emb) && al16_bwd(params.grad.scal_emb) &&
            al16_bwd(params.grad.null_prim) && al16_bwd(params.grad.null_seat) &&
            al16_bwd(params.grad.edit_cnt_emb) && al16_bwd(params.grad.edit_red_emb) &&
            al16_bwd(params.grad.b_scorer) &&
            (!cfg.is_v73_wire() || al16_bwd(params.grad.chi_geom_emb)) &&
            (!has_cf || (al16_bwd(params.grad.w_cand_feat) && al16_bwd(in.cand_feat_bf16)))) {
            // GH200-isolated 4-warp cooperative uint4 EditScorer backward -> direct BF16 outputs.
            // 100% single-pass (kFaceSlots=28), 37.0 KiB SMEM -> 6 CTAs/SM, red.global.v4.f32!
            ensure_edit_scorer_fused_smem_carveout(cur_dev, stream);
            const unsigned int gy = static_cast<unsigned int>((W + 127) / 128);
            const int sm_cnt = query_cur_sm_count_bwd(cur_dev);
            const int max_gx = std::max(1, (sm_cnt * 6) / std::max(1, static_cast<int>(gy)));
            const unsigned int gx = static_cast<unsigned int>((B < max_gx) ? B : max_gx);
            EditScorerBwdFusedBf16Args eargs{};
            eargs.batch = B;
            eargs.width = W;
            eargs.desc_i8 = in.desc_i8;
            eargs.offsets = in.offsets;
            eargs.legal_count = in.legal_count;
            eargs.h_pre = ws.sc_hpre;
            eargs.d_h_act = ws.d_sc_hact;
            eargs.d_tile_prim_bf16_out = ws.d_tile_prim_bf16;
            eargs.d_tile_edit_bf16_out = ws.d_tile_edit_bf16;
            eargs.d_seat_proj_bf16_out = ws.d_seat_proj_bf16;
            eargs.d_glob_proj_bf16_out = ws.d_glob_proj_bf16;
            eargs.d_hero_seat_proj_bf16_out = has_hero ? ws.d_hero_seat_proj_bf16 : nullptr;
            eargs.d_kind_emb_f32_io = params.grad.kind_emb;
            eargs.d_scal_emb_f32_io = params.grad.scal_emb;
            eargs.d_null_prim_f32_io = params.grad.null_prim;
            eargs.d_null_seat_f32_io = params.grad.null_seat;
            eargs.d_edit_cnt_emb_f32_io = params.grad.edit_cnt_emb;
            eargs.d_edit_red_emb_f32_io = params.grad.edit_red_emb;
            eargs.d_chi_geom_emb_f32_io = cfg.is_v73_wire() ? params.grad.chi_geom_emb : nullptr;
            eargs.d_w_cand_feat_f32_io = has_cf ? params.grad.w_cand_feat : nullptr;
            eargs.cand_feat_bf16 = has_cf ? in.cand_feat_bf16 : nullptr;
            eargs.d_b_scorer_f32_io = params.grad.b_scorer;
            v72_edit_scorer_bwd_fused_bf16_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(eargs);
            detail::ck_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_fused_bf16");
        } else {
            // Zero FP32 projection grads before edit_scorer_bwd
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_tile_prim_f32, 0, static_cast<Sz>(B) * 34U * wu * 4U, stream),
                "v72 zero dtp"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_tile_edit_f32, 0, static_cast<Sz>(B) * 34U * wu * 4U, stream),
                "v72 zero dte"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_seat_proj_f32, 0, static_cast<Sz>(B) * 4U * wu * 4U, stream),
                "v72 zero dsp"
            );
            detail::ck_cuda(
                cudaMemsetAsync(ws.d_glob_proj_f32, 0, static_cast<Sz>(B) * wu * 4U, stream),
                "v72 zero dgp"
            );
            if (has_hero) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_hero_seat_proj_f32,
                        0,
                        static_cast<Sz>(B) * wu * 4U,
                        stream
                    ),
                    "v72 zero dhsp"
                );
            }
            EditScorerV72BwdViews ebv{};
            ebv.desc_i8 = in.desc_i8;
            ebv.offsets = in.offsets;
            ebv.legal_count = in.legal_count;
            ebv.h_pre = ws.sc_hpre;
            ebv.d_h_act = ws.d_sc_hact;
            ebv.d_tile_prim_f32_io = ws.d_tile_prim_f32;
            ebv.d_tile_edit_f32_io = ws.d_tile_edit_f32;
            ebv.d_seat_proj_f32_io = ws.d_seat_proj_f32;
            ebv.d_glob_proj_f32_io = ws.d_glob_proj_f32;
            ebv.d_hero_seat_proj_f32_io = has_hero ? ws.d_hero_seat_proj_f32 : nullptr;
            ebv.d_kind_emb_f32_io = params.grad.kind_emb;
            ebv.d_scal_emb_f32_io = params.grad.scal_emb;
            ebv.d_null_prim_f32_io = params.grad.null_prim;
            ebv.d_null_seat_f32_io = params.grad.null_seat;
            ebv.d_edit_cnt_emb_f32_io = params.grad.edit_cnt_emb;
            ebv.d_edit_red_emb_f32_io = params.grad.edit_red_emb;
            ebv.d_chi_geom_emb_f32_io = cfg.is_v73_wire() ? params.grad.chi_geom_emb : nullptr;
            ebv.d_w_cand_feat_f32_io = has_cf ? params.grad.w_cand_feat : nullptr;
            ebv.cand_feat_bf16 = has_cf ? in.cand_feat_bf16 : nullptr;
            ebv.d_b_scorer_f32_io = params.grad.b_scorer;

            if (!(use_gh200 && gh200::try_launch_v72_edit_scorer_bwd_gh200({B, W}, ebv, stream))) {
                launch_v72_edit_scorer_bwd({B, W}, ebv, stream);
            }

            ctx.run_f32_to_bf16(
                ws.d_tile_prim_f32,
                ws.d_tile_prim_bf16,
                static_cast<Sz>(B) * 34U * wu
            );
            ctx.run_f32_to_bf16(
                ws.d_tile_edit_f32,
                ws.d_tile_edit_bf16,
                static_cast<Sz>(B) * 34U * wu
            );
            ctx.run_f32_to_bf16(
                ws.d_seat_proj_f32,
                ws.d_seat_proj_bf16,
                static_cast<Sz>(B) * 4U * wu
            );
            ctx.run_f32_to_bf16(ws.d_glob_proj_f32, ws.d_glob_proj_bf16, static_cast<Sz>(B) * wu);
            if (has_hero) {
                ctx.run_f32_to_bf16(
                    ws.d_hero_seat_proj_f32,
                    ws.d_hero_seat_proj_bf16,
                    static_cast<Sz>(B) * wu
                );
            }
        }

        if (has_hero) {
            const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
            const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
            v72_bwd_extract_hero_seat_kernel<<<blk_hs, 256U, 0U, stream>>>(
                ws.seats,
                ws.d_tmp_w0,
                B,
                W
            );
        }
        if (use_stream_dw) {
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_aux_ready, stream),
                "v72 gh200 scorer dw ready"
            );
            detail::ck_cuda(
                cudaStreamWaitEvent(dw_stream, ws.gh200_exec.ev_aux_ready, 0U),
                "v72 gh200 scorer dw wait"
            );
        }
        ctx.run_dw_gemm(
            B * 34,
            W,
            W,
            ws.d_tile_prim_bf16,
            ws.tiles,
            params.grad.w_tile_prim,
            dw_stream
        );
        ctx.run_dw_gemm(
            B * 34,
            W,
            W,
            ws.d_tile_edit_bf16,
            ws.tiles,
            params.grad.w_tile_edit,
            dw_stream
        );
        ctx.run_dw_gemm(B * 4, W, W, ws.d_seat_proj_bf16, ws.seats, params.grad.w_seat, dw_stream);
        ctx.run_dw_gemm(B, W, W, ws.d_glob_proj_bf16, ws.glob, params.grad.w_glob, dw_stream);
        if (has_hero) {
            ctx.run_dw_gemm(
                B,
                W,
                W,
                ws.d_hero_seat_proj_bf16,
                ws.d_tmp_w0,
                params.grad.w_hero_seat,
                dw_stream
            );
        }
        if (use_stream_dw) {
            detail::ck_cuda(
                cudaEventRecord(ws.gh200_exec.ev_dw_chunk_done, dw_stream),
                "v72 gh200 scorer dw done"
            );
        }

        detail::gemm_dx_bf16(
            ws,
            B * 34,
            W,
            W,
            ws.d_tile_prim_bf16,
            params.bf16.w_tile_prim,
            ws.d_tiles_bf16,
            0.0F
        );
        detail::gemm_dx_bf16(
            ws,
            B * 34,
            W,
            W,
            ws.d_tile_edit_bf16,
            params.bf16.w_tile_edit,
            ws.d_tiles_bf16,
            1.0F
        );
        detail::gemm_dx_bf16(
            ws,
            B * 4,
            W,
            W,
            ws.d_seat_proj_bf16,
            params.bf16.w_seat,
            ws.d_seats_bf16,
            0.0F
        );
        detail::gemm_dx_bf16(
            ws,
            B,
            W,
            W,
            ws.d_glob_proj_bf16,
            params.bf16.w_glob,
            ws.d_glob_bf16,
            0.0F
        );
        if (has_hero) {
            detail::gemm_dx_bf16(
                ws,
                B,
                W,
                W,
                ws.d_hero_seat_proj_bf16,
                params.bf16.w_hero_seat,
                ws.d_tmp_w1,
                0.0F
            );
        }
        if (gh200_direct_store_d_enc) {
            const unsigned int blk_y = static_cast<unsigned int>((39 * (W >> 3) + 255) / 256);
            v72_scatter_store_slices_kernel<<<
                dim3(static_cast<unsigned int>(B), blk_y),
                256U,
                0U,
                stream>>>(
                B,
                W,
                ws.d_tiles_bf16,
                ws.d_seats_bf16,
                ws.d_glob_bf16,
                ws.d_encoded_f32,
                has_hero ? ws.d_tmp_w1 : nullptr
            );
            detail::ck_cuda(cudaGetLastError(), "v72_scatter_store_slices");
        } else {
            launch_v72_scatter_add_slices(
                B,
                W,
                {ws.d_tiles_bf16, ws.d_seats_bf16, ws.d_glob_bf16, ws.d_encoded_f32},
                stream
            );
            if (has_hero) {
                const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
                const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
                v72_scatter_hero_seat_grad_kernel<<<blk_hs, 256U, 0U, stream>>>(
                    ws.d_tmp_w1,
                    ws.d_encoded_f32,
                    B,
                    W
                );
            }
        }
        if (use_stream_dw) {
            // Join scorer dW before downstream belief heads reuse d_tile_prim_bf16 / d_tile_edit_bf16.
            detail::ck_cuda(
                cudaStreamWaitEvent(stream, ws.gh200_exec.ev_dw_chunk_done, 0U),
                "v72 gh200 scorer dw join"
            );
            ctx.dw_join_guard.pending = false;
        }
    }
}

}  // namespace hydra3::v72
