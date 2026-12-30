#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_action_privq(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const auto& tgt = ctx.tgt;
    float* d_loss_slots7 = ctx.d_loss_slots7;
    const int B = ctx.B;
    const int TC = ctx.TC;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool use_stream_dw = ctx.use_stream_dw;
    const bool has_ext_dl = ctx.has_ext_dl;
    const bool has_q_loss = ctx.has_q_loss;
    const bool has_q_rk4 = ctx.has_q_rk4;
    const bool has_q_rk4_opp = ctx.has_q_rk4_opp;
    const bool has_q_pair = ctx.has_q_pair;
    const bool has_regret_grad = ctx.has_regret_grad;
    bool& wrote_d_sc_mid = ctx.wrote_d_sc_mid;
    const int tc_gemm = ctx.tc_gemm;
    cudaStream_t stream = ctx.stream;
    if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr &&
        !has_ext_dl) {
        const bool has_dist_q = (has_q_loss || has_q_rk4 || has_q_pair);
        const float* q_rk4_mask_eff = (tgt.q_rank4_mask != nullptr) ? tgt.q_rank4_mask : tgt.q_mask;
        const float* q_opp_mask_eff =
            (tgt.q_rank4_opp_mask != nullptr) ? tgt.q_rank4_opp_mask : q_rk4_mask_eff;
        const bool use_dist_q_active_scales =
            (has_q_loss || has_q_rk4 || has_q_rk4_opp) && ws.bwd_scalar_scratch != nullptr;
        if (use_dist_q_active_scales) {
            DistQActiveScalesArgs sa{};
            sa.q_rk4_soft_tgt = has_q_rk4 ? tgt.q_rank4_soft_targets : nullptr;
            sa.q_rk4_mask = q_rk4_mask_eff;
            sa.q_scalar_mask = tgt.q_mask;
            sa.q_rk4_opp_soft_tgt = has_q_rk4_opp ? tgt.q_rank4_opp_soft_targets : nullptr;
            sa.q_rk4_opp_mask = q_opp_mask_eff;
            sa.scales_out3 = ws.bwd_scalar_scratch;
            sa.total_cands = TC;
            sa.ce_weight = has_q_rk4 ? tgt.q_rank4_weight : 0.0F;
            sa.mse_weight = has_q_loss ? tgt.q_weight : 0.0F;
            sa.opp_ce_weight = has_q_rk4_opp ? tgt.q_rank4_weight : 0.0F;
            const unsigned int raw_sblk = static_cast<unsigned int>((TC + 255) / 256);
            const unsigned int sblk = (raw_sblk < 256U) ? raw_sblk : 256U;
            if (use_gh200 && sblk > 1U) {
                detail::ck_cuda(
                    cudaMemsetAsync(ws.bwd_scalar_scratch, 0, 3U * sizeof(float), stream),
                    "v72 zero dist_q active sums"
                );
                v72_dist_q_active_scales_kernel<<<sblk, 256U, 0U, stream>>>(sa);
                v72_dist_q_finalize_scales_kernel<<<1U, 32U, 0U, stream>>>(sa);
            } else {
                v72_dist_q_active_scales_kernel<<<1U, 256U, 0U, stream>>>(sa);
            }
        }
        if (has_dist_q) {
            const float inv_b = 1.0F / static_cast<float>(B);
            const float* eff_lane_lam =
                (tgt.q_lane_lambda_opt != nullptr) ? tgt.q_lane_lambda_opt : in.q_lane_lambda_opt;
            const V72UtilityMode eff_u_mode =
                (tgt.q_lane_lambda_opt != nullptr) ? tgt.q_utility_mode : in.q_utility_mode;
            DistQRank4BwdArgs da{};
            da.q_rk4_logits = ws.q_rank4_logits;
            da.q_rk4_soft_tgt = tgt.q_rank4_soft_targets;
            da.q_rk4_mask = q_rk4_mask_eff;
            da.q_scalar_tgt = tgt.q_targets;
            da.q_scalar_mask = tgt.q_mask;
            da.q_pair_grad_in = tgt.q_pair_grad_in;
            da.active_scales_dev = use_dist_q_active_scales ? ws.bwd_scalar_scratch : nullptr;
            da.d_q_rk4_out = ws.d_q_rank4_f32;
            da.loss_out = d_loss_slots7 ? (d_loss_slots7 + 1) : nullptr;
            da.ce_loss_out = d_loss_slots7 ? (d_loss_slots7 + 4) : nullptr;
            da.mse_loss_out = d_loss_slots7 ? (d_loss_slots7 + 5) : nullptr;
            da.offsets = in.offsets;
            da.legal_count = in.legal_count;
            da.lane_lambda_opt = eff_lane_lam;
            da.payoff = in.q_payoff;
            da.u_mode = eff_u_mode;
            da.batch = B;
            da.total_cands = TC;
            da.ce_scale = has_q_rk4 ? (tgt.q_rank4_weight * inv_b) : 0.0F;
            da.mse_scale = has_q_loss ? (tgt.q_weight * inv_b) : 0.0F;
            da.huber_delta = tgt.q_huber_delta;
            da.fix_qmse_jacobian = tgt.fix_qmse_jacobian;
            if (eff_lane_lam != nullptr) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        ws.d_q_rank4_f32,
                        0,
                        static_cast<Sz>(TC) * 4U * sizeof(float),
                        stream
                    ),
                    "v72 zero d_q_rk4 per-lane"
                );
            }
            const unsigned int dq_blocks = (eff_lane_lam != nullptr)
                ? static_cast<unsigned int>((B + 7) / 8)
                : static_cast<unsigned int>((TC + 255) / 256);
            v72_dist_q_rank4_loss_bwd_kernel<<<dq_blocks, 256U, 0U, stream>>>(da);
            if (!try_launch_small_out_proj_bwd<4, 4>(
                    {ws.d_q_rank4_f32,
                     ws.sc_mid_act,
                     params.bf16.w_q_rank4,
                     ws.d_sc_mid_act,
                     params.grad.w_q_rank4,
                     params.grad.b_q_rank4,
                     TC,
                     W,
                     false},
                    stream
                )) {
                v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                    ws.d_q_rank4_f32,
                    params.grad.b_q_rank4,
                    TC,
                    4
                );
                Bf16* dqr_bf16 = ws.d_sc_mid_pre;
                ctx.run_f32_to_bf16(ws.d_q_rank4_f32, dqr_bf16, static_cast<Sz>(TC) * 4U);
                if (use_gh200 && tc_gemm > TC) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            dqr_bf16 + static_cast<Sz>(TC) * 4U,
                            0,
                            static_cast<Sz>(tc_gemm - TC) * 4U * sizeof(Bf16),
                            stream
                        ),
                        "v72 gh200 zero dqr pad"
                    );
                }
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    tc_gemm,
                    4,
                    W,
                    dqr_bf16,
                    ws.sc_mid_act,
                    params.grad.w_q_rank4
                );
                detail::gemm_dx_bf16(
                    ws,
                    tc_gemm,
                    4,
                    W,
                    dqr_bf16,
                    params.bf16.w_q_rank4,
                    ws.d_sc_mid_act
                );
            }
            wrote_d_sc_mid = true;
        }
        if (has_q_rk4_opp) {
            const float inv_b = 1.0F / static_cast<float>(B);
            DistQRank4OppBwdArgs oa{};
            oa.q_rk4_opp_logits = ws.q_rank4_opp_logits;
            oa.q_rk4_opp_soft_tgt = tgt.q_rank4_opp_soft_targets;
            oa.q_rk4_opp_mask = q_opp_mask_eff;
            oa.active_scales_dev = ws.bwd_scalar_scratch;
            oa.d_q_rk4_opp_out = ws.d_q_rank4_opp_f32;
            oa.total_cands = TC;
            // Fallback when scratch unavailable: 3-opponent rank-4 CE scaled by 1/3.
            oa.ce_scale = tgt.q_rank4_weight * inv_b * (1.0F / 3.0F);
            v72_dist_q_rank4_opp_ce_bwd_kernel<<<
                static_cast<unsigned int>((TC + 255) / 256),
                256U,
                0U,
                stream>>>(oa);
            if (!try_launch_small_out_proj_bwd<12, 2>(
                    {ws.d_q_rank4_opp_f32,
                     ws.sc_mid_act,
                     params.bf16.w_q_rank4_opp,
                     ws.d_sc_mid_act,
                     params.grad.w_q_rank4_opp,
                     params.grad.b_q_rank4_opp,
                     TC,
                     W,
                     wrote_d_sc_mid},
                    stream
                )) {
                v72_reduce_bias_f32_kernel<<<12U, 256U, 0U, stream>>>(
                    ws.d_q_rank4_opp_f32,
                    params.grad.b_q_rank4_opp,
                    TC,
                    12
                );
                Bf16* dqo_bf16 = ws.d_sc_mid_pre;
                ctx.run_f32_to_bf16(ws.d_q_rank4_opp_f32, dqo_bf16, static_cast<Sz>(TC) * 12U);
                if (use_gh200 && tc_gemm > TC) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            dqo_bf16 + static_cast<Sz>(TC) * 12U,
                            0,
                            static_cast<Sz>(tc_gemm - TC) * 12U * sizeof(Bf16),
                            stream
                        ),
                        "v72 gh200 zero dqo pad"
                    );
                }
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    tc_gemm,
                    12,
                    W,
                    dqo_bf16,
                    ws.sc_mid_act,
                    params.grad.w_q_rank4_opp
                );
                detail::gemm_dx_bf16(
                    ws,
                    tc_gemm,
                    12,
                    W,
                    dqo_bf16,
                    params.bf16.w_q_rank4_opp,
                    ws.d_sc_mid_act,
                    wrote_d_sc_mid ? 1.0F : 0.0F
                );
            }
            wrote_d_sc_mid = true;
        }
        if (has_regret_grad) {
            if (!try_launch_small_out_proj_bwd<1, 8>(
                    {tgt.regret_grad_in,
                     ws.sc_mid_act,
                     params.bf16.w_scorer_out,
                     ws.d_sc_mid_act,
                     params.grad.w_scorer_out,
                     params.grad.b_scorer_out,
                     TC,
                     W,
                     wrote_d_sc_mid},
                    stream
                )) {
                v72_reduce_bias_f32_kernel<<<1U, 256U, 0U, stream>>>(
                    tgt.regret_grad_in,
                    params.grad.b_scorer_out,
                    TC,
                    1
                );
                Bf16* drg_bf16 = ws.d_sc_mid_pre;
                ctx.run_f32_to_bf16(tgt.regret_grad_in, drg_bf16, static_cast<Sz>(TC));
                if (use_gh200 && tc_gemm > TC) {
                    detail::ck_cuda(
                        cudaMemsetAsync(
                            drg_bf16 + static_cast<Sz>(TC),
                            0,
                            static_cast<Sz>(tc_gemm - TC) * sizeof(Bf16),
                            stream
                        ),
                        "v72 gh200 zero drg pad"
                    );
                }
                detail::gemm_dw_bf16_accum_f32(
                    ws,
                    tc_gemm,
                    1,
                    W,
                    drg_bf16,
                    ws.sc_mid_act,
                    params.grad.w_scorer_out
                );
                detail::gemm_dx_bf16(
                    ws,
                    tc_gemm,
                    1,
                    W,
                    drg_bf16,
                    params.bf16.w_scorer_out,
                    ws.d_sc_mid_act,
                    wrote_d_sc_mid ? 1.0F : 0.0F
                );
            }
            wrote_d_sc_mid = true;
        }
    }
}

void v72_bwd_action_actor(V72BwdContext& ctx);

void v72_bwd_action_heads(V72BwdContext& ctx) {
    const auto& cfg = ctx.cfg;
    auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& tgt = ctx.tgt;
    const int TC = ctx.TC;
    const int W = ctx.W;
    const Sz wu = ctx.wu;
    const Sz rw_elems = ctx.rw_elems;
    const bool use_gh200 = ctx.use_gh200;
    cudaStream_t stream = ctx.stream;
    // 1. Action Head Loss & Backward (Actor Soft-KL Distill OR PrivQCritic MSE)
    const bool has_ext_dl = (TC > 0 && tgt.external_d_logits_f32 != nullptr);
    const bool has_pol_loss =
        (!has_ext_dl && !cfg.is_priv_qcritic && TC > 0 && tgt.teacher_logits != nullptr &&
         tgt.distill_weight > 0.0F);
    const bool has_q_loss =
        (!has_ext_dl && cfg.is_priv_qcritic && TC > 0 && tgt.q_targets != nullptr &&
         tgt.q_weight > 0.0F);
    const bool has_q_rk4 =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && TC > 0 &&
         tgt.q_rank4_soft_targets != nullptr && tgt.q_rank4_weight > 0.0F);
    const bool has_q_rk4_opp =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 &&
         params.enable_qboost_4seat && params.bf16.w_q_rank4_opp != nullptr &&
         ws.q_rank4_opp_logits != nullptr && ws.d_q_rank4_opp_f32 != nullptr && TC > 0 &&
         tgt.q_rank4_opp_soft_targets != nullptr && tgt.q_rank4_weight > 0.0F);
    const bool has_q_pair =
        (!has_ext_dl && cfg.is_priv_qcritic && TC > 0 && tgt.q_pair_grad_in != nullptr);
    const bool has_regret_grad =
        (!has_ext_dl && cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && TC > 0 &&
         tgt.regret_grad_in != nullptr && params.bf16.w_scorer_out != nullptr);
    const bool has_cand_target =
        (!cfg.is_priv_qcritic && cfg.enable_cand_target && TC > 0 &&
         params.bf16.w_cand_target != nullptr && ws.cand_target_logits != nullptr &&
         ws.d_cand_target_f32 != nullptr && tgt.cand_target_targets != nullptr &&
         tgt.cand_target_weight > 0.0F);
    const bool has_q_pub_rank4 =
        (!cfg.is_priv_qcritic && cfg.enable_actor_q_pub_rank4 && TC > 0 &&
         params.bf16.w_q_pub_rank4 != nullptr && ws.actor_q_pub_rank4_logits != nullptr &&
         tgt.d_actor_q_pub_rank4_logits != nullptr);
    const bool has_action_head =
        (has_ext_dl || has_pol_loss || has_q_loss || has_q_rk4 || has_q_rk4_opp || has_q_pair ||
         has_regret_grad || has_cand_target || has_q_pub_rank4);
    const bool has_scorer_trunk_grad =
        (has_ext_dl || has_pol_loss || has_q_loss || has_q_rk4 || has_q_rk4_opp || has_q_pair ||
         has_regret_grad || (has_cand_target && !tgt.cand_target_stop_grad) || has_q_pub_rank4);
    const bool gh200_direct_store_d_enc = (use_gh200 && has_scorer_trunk_grad && (W & 7) == 0);
    if (!gh200_direct_store_d_enc) {
        detail::ck_cuda(
            cudaMemsetAsync(ws.d_encoded_f32, 0, rw_elems * sizeof(float), stream),
            "v72 zero d_enc"
        );
    }
    ctx.has_ext_dl = has_ext_dl;
    ctx.has_pol_loss = has_pol_loss;
    ctx.has_q_loss = has_q_loss;
    ctx.has_q_rk4 = has_q_rk4;
    ctx.has_q_rk4_opp = has_q_rk4_opp;
    ctx.has_q_pair = has_q_pair;
    ctx.has_regret_grad = has_regret_grad;
    ctx.has_cand_target = has_cand_target;
    ctx.has_q_pub_rank4 = has_q_pub_rank4;
    ctx.has_action_head = has_action_head;
    ctx.has_scorer_trunk_grad = has_scorer_trunk_grad;
    ctx.gh200_direct_store_d_enc = gh200_direct_store_d_enc;
    ctx.wrote_d_sc_mid = false;
    if (has_action_head) {
        ctx.tc_gemm = use_gh200 ? gh200_bucket_tc(TC, ws.max_cands) : TC;
        if (cfg.is_priv_qcritic && cfg.enable_dist_q_rank4 && params.bf16.w_q_rank4 != nullptr &&
            !has_ext_dl) {
            v72_bwd_action_privq(ctx);
        } else {
            v72_bwd_action_actor(ctx);
        }
        if (ctx.wrote_d_sc_mid) {
            v72_bwd_scorer_layer(ctx);
        }
    }
}

}  // namespace hydra3::v72
