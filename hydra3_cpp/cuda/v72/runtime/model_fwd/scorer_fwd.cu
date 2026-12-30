#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_scorer_heads(V72FwdContext& ctx) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    auto& out = ctx.out;
    const auto& cfg = ctx.cfg;
    const int B = ctx.B;
    const int TC = ctx.TC;
    const int W = ctx.W;
    const int S = ctx.S;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool save_bwd = ctx.save_bwd;
    const bool run_scorer = ctx.run_scorer;
    const bool has_hero = ctx.has_hero;
    const bool extract_hero_in_graph = ctx.extract_hero_in_graph;
    cudaStream_t stream = ctx.stream;
    if (run_scorer) {
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_prim, ws.tile_prim);
        detail::gemm_fwd_bf16(ws, B * 34, W, W, ws.tiles, params.bf16.w_tile_edit, ws.tile_edit);
        detail::gemm_fwd_bf16(ws, B * 4, W, W, ws.seats, params.bf16.w_seat, ws.seat_proj);
        detail::gemm_fwd_bf16(ws, B, W, W, ws.glob, params.bf16.w_glob, ws.glob_proj);

        if (has_hero) {
            if (!extract_hero_in_graph) {
                const Sz tot_v8 = static_cast<Sz>(B) * static_cast<Sz>(W >> 3);
                const unsigned int blk_hs = static_cast<unsigned int>((tot_v8 + 255U) / 256U);
                v72_extract_hero_seat_bf16_kernel<<<blk_hs, 256U, 0U, stream>>>(
                    ws.seats,
                    ws.d_tmp_w0,
                    B,
                    W
                );
            }
            detail::gemm_fwd_bf16(
                ws,
                B,
                W,
                W,
                ws.d_tmp_w0,
                params.bf16.w_hero_seat,
                ws.hero_seat_proj
            );
        }

        EditScorerV72FwdViews efv{};
        efv.desc_i8 = in.desc_i8;
        efv.offsets = in.offsets;
        efv.legal_count = in.legal_count;
        efv.tile_prim = ws.tile_prim;
        efv.tile_edit = ws.tile_edit;
        efv.seat_proj = ws.seat_proj;
        efv.glob_proj = ws.glob_proj;
        efv.hero_seat_proj = has_hero ? ws.hero_seat_proj : nullptr;
        efv.kind_emb = params.bf16.kind_emb;
        efv.scal_emb = params.bf16.scal_emb;
        efv.null_prim = params.bf16.null_prim;
        efv.null_seat = params.bf16.null_seat;
        efv.edit_cnt_emb = params.bf16.edit_cnt_emb;
        efv.edit_red_emb = params.bf16.edit_red_emb;
        efv.chi_geom_emb = cfg.is_v73_wire() ? params.bf16.chi_geom_emb : nullptr;
        efv.w_cand_feat =
            (cfg.is_v73_wire() && in.cand_feat_bf16 != nullptr) ? params.bf16.w_cand_feat : nullptr;
        efv.cand_feat_bf16 =
            (cfg.is_v73_wire() && params.bf16.w_cand_feat != nullptr) ? in.cand_feat_bf16 : nullptr;
        efv.b_scorer = params.bf16.b_scorer;
        efv.h_pre_out = (save_bwd || !(use_gh200 && W == 256)) ? ws.sc_hpre : nullptr;
        efv.h_act_out = ws.sc_hact;

        if (!(use_gh200 && gh200::try_launch_v72_edit_scorer_fwd_gh200({B, W}, efv, stream))) {
            efv.h_pre_out = ws.sc_hpre;
            launch_v72_edit_scorer_fwd({B, W}, efv, stream);
        }
        // Gap #4: coarse 2048-aligned bucketing on GH200 eliminates cuBLASLt autotune storms
        // while keeping ragged TC aligned for Hopper WGMMA GEMMs (zeroed tail guarantees exact dW).
        const int tc_gemm = use_gh200 ? gh200_bucket_tc(TC, ws.max_cands) : TC;
        if (use_gh200 && tc_gemm > TC) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.sc_hact + static_cast<Sz>(TC) * wu,
                    0,
                    static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                    stream
                ),
                "v72 gh200 zero sc_hact pad"
            );
        }
        // Deep 2nd scorer layer (residual + SiLU)
        detail::gemm_fwd_bf16(
            ws,
            tc_gemm,
            W,
            W,
            ws.sc_hact,
            params.bf16.w_scorer_mid,
            ws.d_sc_mid_pre
        );
        launch_add_bias_silu_bf16(
            ws.d_sc_mid_pre,
            params.bf16.b_scorer_mid,
            ws.sc_hact,
            (save_bwd || !(use_gh200 && W == 256)) ? ws.sc_mid_pre : nullptr,
            ws.sc_mid_act,
            TC,
            W,
            stream
        );
        const bool can_fast_small_proj =
            ((W & 7) == 0 && W > 0 && W <= 1024 && al16_fwd(ws.sc_mid_act) &&
             (params.bf16.w_q_rank4 == nullptr || al16_fwd(params.bf16.w_q_rank4)) &&
             (params.bf16.w_q_rank4_opp == nullptr || al16_fwd(params.bf16.w_q_rank4_opp)) &&
             (params.bf16.w_scorer_out == nullptr || al16_fwd(params.bf16.w_scorer_out)) &&
             (params.bf16.w_cand_target == nullptr || al16_fwd(params.bf16.w_cand_target)));
        if (use_gh200 && tc_gemm > TC && !can_fast_small_proj) {
            detail::ck_cuda(
                cudaMemsetAsync(
                    ws.sc_mid_act + static_cast<Sz>(TC) * wu,
                    0,
                    static_cast<Sz>(tc_gemm - TC) * wu * sizeof(Bf16),
                    stream
                ),
                "v72 gh200 zero sc_mid_act pad"
            );
        }
        if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr) {
            v72_fwd_dist_q_privq(ctx, tc_gemm);
        } else {
            // Output dot -> raw_logits [TC] + b_scorer_out (+ optional M4b CandDirect) -> softcap
            const float cap = cfg.is_priv_qcritic ? 0.0F : cfg.logit_softcap;
            const bool has_cand_direct =
                (!cfg.is_priv_qcritic && cfg.is_v73_wire() && cfg.enable_cand_direct &&
                 params.f32.w_cand_direct != nullptr && in.cand_feat_bf16 != nullptr);
            if (has_cand_direct) {
                if (!try_launch_small_out_proj_fwd<1>(
                        {ws.sc_mid_act,
                         params.bf16.w_scorer_out,
                         params.f32.b_scorer_out,
                         ws.logits_raw,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        1,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_scorer_out,
                        ws.logits_raw
                    );
                    const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
                    v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                        ws.logits_raw,
                        params.f32.b_scorer_out,
                        TC,
                        1
                    );
                }
                const unsigned int blk_cd = static_cast<unsigned int>((TC + 255) / 256);
                v72_cand_direct_add_softcap_fwd_kernel<<<blk_cd, 256U, 0U, stream>>>(
                    {params.f32.w_cand_direct,
                     in.cand_feat_bf16,
                     in.desc_i8,
                     ws.logits_raw,
                     ws.logits_out,
                     TC,
                     cap}
                );
            } else if (!try_launch_small_out_proj_fwd<1>(
                           {ws.sc_mid_act,
                            params.bf16.w_scorer_out,
                            params.f32.b_scorer_out,
                            ws.logits_raw,
                            ws.logits_out,
                            cap,
                            TC,
                            W},
                           stream
                       )) {
                detail::gemm_fwd_bf16_to_f32(
                    ws,
                    tc_gemm,
                    1,
                    W,
                    ws.sc_mid_act,
                    params.bf16.w_scorer_out,
                    ws.logits_raw
                );
                const unsigned int blk_lr = static_cast<unsigned int>((TC + 255) / 256);
                v72_add_bias_f32_kernel<<<blk_lr, 256U, 0U, stream>>>(
                    ws.logits_raw,
                    params.f32.b_scorer_out,
                    TC,
                    1
                );
                launch_v72_softcap_fwd({TC, cap}, ws.logits_raw, ws.logits_out, stream);
            }
            // Optional M4c CandTarget head: sc_mid_act @ w_cand_target^T + b_cand_target -> [TC, 4]
            if (!cfg.is_priv_qcritic && cfg.enable_cand_target &&
                params.bf16.w_cand_target != nullptr && ws.cand_target_logits != nullptr) {
                if (!try_launch_small_out_proj_fwd<4>(
                        {ws.sc_mid_act,
                         params.bf16.w_cand_target,
                         params.f32.b_cand_target,
                         ws.cand_target_logits,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        kV73CandTargetDim,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_cand_target,
                        ws.cand_target_logits
                    );
                    v72_add_bias_f32_kernel<<<
                        static_cast<unsigned int>((TC * kV73CandTargetDim + 255) / 256),
                        256U,
                        0U,
                        stream>>>(
                        ws.cand_target_logits,
                        params.f32.b_cand_target,
                        TC,
                        kV73CandTargetDim
                    );
                }
                out.cand_target_logits = ws.cand_target_logits;
            }
            // Optional ABC-1b Actor Q_pub_rank4 aux head: sc_mid_act @ w_q_pub_rank4^T + b -> [TC, 4]
            // Skipped during rollout/eval via in.skip_q_pub_head (exact 0.0 ms inference cost!).
            if (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4 && !in.skip_q_pub_head &&
                params.bf16.w_q_pub_rank4 != nullptr && ws.actor_q_pub_rank4_logits != nullptr) {
                if (!try_launch_small_out_proj_fwd<4>(
                        {ws.sc_mid_act,
                         params.bf16.w_q_pub_rank4,
                         params.f32.b_q_pub_rank4,
                         ws.actor_q_pub_rank4_logits,
                         nullptr,
                         0.0F,
                         TC,
                         W},
                        stream
                    )) {
                    detail::gemm_fwd_bf16_to_f32(
                        ws,
                        tc_gemm,
                        4,
                        W,
                        ws.sc_mid_act,
                        params.bf16.w_q_pub_rank4,
                        ws.actor_q_pub_rank4_logits
                    );
                    v72_add_bias_f32_kernel<<<
                        static_cast<unsigned int>((TC * 4 + 255) / 256),
                        256U,
                        0U,
                        stream>>>(ws.actor_q_pub_rank4_logits, params.f32.b_q_pub_rank4, TC, 4);
                }
                out.actor_q_pub_rank4_logits = ws.actor_q_pub_rank4_logits;
            } else {
                out.actor_q_pub_rank4_logits = nullptr;
            }
            out.action_logits = ws.logits_out;
            out.q_rank4_logits = nullptr;
            out.q_rank4_opp_logits = nullptr;
            out.action_q4_rel = nullptr;
            out.regret_logits = nullptr;
        }
    } else {
        out.action_logits = nullptr;
        out.actor_q_pub_rank4_logits = nullptr;
        out.q_rank4_logits = nullptr;
        out.q_rank4_opp_logits = nullptr;
        out.action_q4_rel = nullptr;
        out.regret_logits = nullptr;
    }
}

}  // namespace hydra3::v72
