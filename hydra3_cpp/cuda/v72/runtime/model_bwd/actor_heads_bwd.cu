#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_action_actor(V72BwdContext& ctx) {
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
    const bool has_pol_loss = ctx.has_pol_loss;
    const bool has_q_loss = ctx.has_q_loss;
    const bool has_q_pair = ctx.has_q_pair;
    const bool has_regret_grad = ctx.has_regret_grad;
    const bool has_cand_target = ctx.has_cand_target;
    const bool has_q_pub_rank4 = ctx.has_q_pub_rank4;
    bool& wrote_d_sc_mid = ctx.wrote_d_sc_mid;
    const int tc_gemm = ctx.tc_gemm;
    cudaStream_t stream = ctx.stream;
    const bool has_main_scalar = (has_ext_dl || has_pol_loss || has_q_loss || has_q_pair);
    if (has_main_scalar) {
        const float* d_logits_src = ws.d_logits_f32;
        if (has_ext_dl) {
            d_logits_src = tgt.external_d_logits_f32;
        } else if (has_pol_loss) {
            launch_v72_distill_kl_loss_bwd(
                {B, tgt.distill_temp, tgt.distill_weight / static_cast<float>(B)},
                {in.offsets,
                 in.legal_count,
                 tgt.teacher_logits,
                 ws.logits_out,
                 ws.d_logits_f32,
                 d_loss_slots7},
                stream
            );
        } else if (has_q_loss) {
            (use_gh200 ? launch_v72_cand_mse_loss_bwd_multi_cta : launch_v72_cand_mse_loss_bwd)(
                {TC, tgt.q_weight, tgt.q_huber_delta},
                ws.logits_out,
                tgt.q_targets,
                tgt.q_mask,
                ws.d_logits_f32,
                d_loss_slots7 ? (d_loss_slots7 + 1) : nullptr,
                stream
            );
            if (has_q_pair) {
                v72_add_f32_inplace_kernel<<<
                    static_cast<unsigned int>((TC + 255) / 256),
                    256U,
                    0U,
                    stream>>>(ws.d_logits_f32, tgt.q_pair_grad_in, TC);
            }
        } else {
            d_logits_src = tgt.q_pair_grad_in;
        }
        const float cap = cfg.is_priv_qcritic ? 0.0F : cfg.logit_softcap;
        launch_v72_softcap_bwd({TC, cap}, ws.logits_raw, d_logits_src, ws.d_logits_raw_f32, stream);

        // Optional M4b CandDirect FP32 backward (logits_raw = linear_out + direct_delta)
        if (!cfg.is_priv_qcritic && cfg.is_v73_wire() && cfg.enable_cand_direct &&
            params.grad.w_cand_direct != nullptr && in.cand_feat_bf16 != nullptr &&
            in.desc_i8 != nullptr) {
            const unsigned int raw_cd = static_cast<unsigned int>((TC + 255) / 256);
            const unsigned int blk_cd = (raw_cd < 256U) ? raw_cd : 256U;
            v72_cand_direct_bwd_kernel<<<blk_cd, 256U, 0U, stream>>>(
                {ws.d_logits_raw_f32, in.cand_feat_bf16, in.desc_i8, params.grad.w_cand_direct, TC}
            );
        }

        // Bias, weight & input grad for w_scorer_out [1, W]
        if (!try_launch_small_out_proj_bwd<1, 8>(
                {ws.d_logits_raw_f32,
                 ws.sc_mid_act,
                 params.bf16.w_scorer_out,
                 ws.d_sc_mid_act,
                 params.grad.w_scorer_out,
                 params.grad.b_scorer_out,
                 TC,
                 W,
                 false},
                stream
            )) {
            v72_reduce_bias_f32_kernel<<<1U, 256U, 0U, stream>>>(
                ws.d_logits_raw_f32,
                params.grad.b_scorer_out,
                TC,
                1
            );
            Bf16* dlr_bf16 = ws.d_sc_mid_pre;
            ctx.run_f32_to_bf16(ws.d_logits_raw_f32, dlr_bf16, static_cast<Sz>(TC));
            if (use_gh200 && tc_gemm > TC) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        dlr_bf16 + static_cast<Sz>(TC),
                        0,
                        static_cast<Sz>(tc_gemm - TC) * sizeof(Bf16),
                        stream
                    ),
                    "v72 gh200 zero dlr pad"
                );
            }
            detail::gemm_dw_bf16_accum_f32(
                ws,
                tc_gemm,
                1,
                W,
                dlr_bf16,
                ws.sc_mid_act,
                params.grad.w_scorer_out
            );
            detail::gemm_dx_bf16(
                ws,
                tc_gemm,
                1,
                W,
                dlr_bf16,
                params.bf16.w_scorer_out,
                ws.d_sc_mid_act
            );
        }
        wrote_d_sc_mid = true;
    }
    if (has_cand_target) {
        const unsigned int raw_ct = static_cast<unsigned int>((TC + 255) / 256);
        const unsigned int blk_ct = (raw_ct < 512U) ? raw_ct : 512U;
        const float* ct_w_sum_dev = nullptr;
        unsigned int launch_ct = blk_ct;
        if (tgt.cand_target_mask != nullptr) {
            if (ws.bwd_scalar_scratch != nullptr) {
                detail::ck_cuda(
                    cudaMemsetAsync(ws.bwd_scalar_scratch, 0, sizeof(float), stream),
                    "v72 zero cand_target w_sum"
                );
                v72_cand_target_weight_sum_kernel<<<blk_ct, 256U, 0U, stream>>>(
                    tgt.cand_target_mask,
                    TC,
                    ws.bwd_scalar_scratch
                );
                ct_w_sum_dev = ws.bwd_scalar_scratch;
            } else {
                launch_ct = 1U;
            }
        }
        v72_cand_target_loss_bwd_kernel<<<launch_ct, 256U, 0U, stream>>>(
            {ws.cand_target_logits,
             tgt.cand_target_targets,
             tgt.cand_target_mask,
             ws.d_cand_target_f32,
             ct_w_sum_dev,
             TC,
             tgt.cand_target_weight}
        );
        const bool ct_stop_grad = tgt.cand_target_stop_grad;
        if (!try_launch_small_out_proj_bwd<4, 4>(
                {ws.d_cand_target_f32,
                 ws.sc_mid_act,
                 params.bf16.w_cand_target,
                 ct_stop_grad ? nullptr : ws.d_sc_mid_act,
                 params.grad.w_cand_target,
                 params.grad.b_cand_target,
                 TC,
                 W,
                 ct_stop_grad ? false : wrote_d_sc_mid},
                stream
            )) {
            v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                ws.d_cand_target_f32,
                params.grad.b_cand_target,
                TC,
                kV73CandTargetDim
            );
            Bf16* dct_bf16 = ws.d_sc_mid_pre;
            ctx.run_f32_to_bf16(
                ws.d_cand_target_f32,
                dct_bf16,
                static_cast<Sz>(TC) * static_cast<Sz>(kV73CandTargetDim)
            );
            if (use_gh200 && tc_gemm > TC) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        dct_bf16 + static_cast<Sz>(TC) * static_cast<Sz>(kV73CandTargetDim),
                        0,
                        static_cast<Sz>(tc_gemm - TC) * static_cast<Sz>(kV73CandTargetDim) *
                            sizeof(Bf16),
                        stream
                    ),
                    "v72 gh200 zero dct pad"
                );
            }
            detail::gemm_dw_bf16_accum_f32(
                ws,
                tc_gemm,
                kV73CandTargetDim,
                W,
                dct_bf16,
                ws.sc_mid_act,
                params.grad.w_cand_target
            );
            if (!ct_stop_grad) {
                detail::gemm_dx_bf16(
                    ws,
                    tc_gemm,
                    kV73CandTargetDim,
                    W,
                    dct_bf16,
                    params.bf16.w_cand_target,
                    ws.d_sc_mid_act,
                    wrote_d_sc_mid ? 1.0F : 0.0F
                );
            }
        }
        if (!ct_stop_grad) {
            wrote_d_sc_mid = true;
        }
    }
    if (has_q_pub_rank4) {
        if (!try_launch_small_out_proj_bwd<4, 4>(
                {tgt.d_actor_q_pub_rank4_logits,
                 ws.sc_mid_act,
                 params.bf16.w_q_pub_rank4,
                 ws.d_sc_mid_act,
                 params.grad.w_q_pub_rank4,
                 params.grad.b_q_pub_rank4,
                 TC,
                 W,
                 wrote_d_sc_mid},
                stream
            )) {
            v72_reduce_bias_f32_kernel<<<4U, 256U, 0U, stream>>>(
                tgt.d_actor_q_pub_rank4_logits,
                params.grad.b_q_pub_rank4,
                TC,
                4
            );
            Bf16* dqp_bf16 = ws.d_sc_mid_pre;
            ctx.run_f32_to_bf16(tgt.d_actor_q_pub_rank4_logits, dqp_bf16, static_cast<Sz>(TC) * 4U);
            if (use_gh200 && tc_gemm > TC) {
                detail::ck_cuda(
                    cudaMemsetAsync(
                        dqp_bf16 + static_cast<Sz>(TC) * 4U,
                        0,
                        static_cast<Sz>(tc_gemm - TC) * 4U * sizeof(Bf16),
                        stream
                    ),
                    "v72 gh200 zero dqp pad"
                );
            }
            detail::gemm_dw_bf16_accum_f32(
                ws,
                tc_gemm,
                4,
                W,
                dqp_bf16,
                ws.sc_mid_act,
                params.grad.w_q_pub_rank4
            );
            detail::gemm_dx_bf16(
                ws,
                tc_gemm,
                4,
                W,
                dqp_bf16,
                params.bf16.w_q_pub_rank4,
                ws.d_sc_mid_act,
                wrote_d_sc_mid ? 1.0F : 0.0F
            );
        }
        wrote_d_sc_mid = true;
    }
}

}  // namespace hydra3::v72
