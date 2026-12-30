#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_dist_q_privq(V72FwdContext& ctx, int tc_gemm) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    auto& out = ctx.out;
    const int B = ctx.B;
    const int TC = ctx.TC;
    const int W = ctx.W;
    cudaStream_t stream = ctx.stream;
    if (!try_launch_small_out_proj_fwd<4>(
            {ws.sc_mid_act,
             params.bf16.w_q_rank4,
             params.f32.b_q_rank4,
             ws.q_rank4_logits,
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
            params.bf16.w_q_rank4,
            ws.q_rank4_logits
        );
        v72_add_bias_f32_kernel<<<
            static_cast<unsigned int>((TC * 4 + 255) / 256),
            256U,
            0U,
            stream>>>(ws.q_rank4_logits, params.f32.b_q_rank4, TC, 4);
    }
    if (in.q_lane_lambda_opt != nullptr) {
        const unsigned int blk_pl = static_cast<unsigned int>((B + 7) / 8);
        v72_dist_q_rank4_reprice_per_lane_kernel<<<blk_pl, 256U, 0U, stream>>>(
            {ws.q_rank4_logits,
             ws.logits_out,
             in.offsets,
             in.legal_count,
             in.q_lane_lambda_opt,
             B,
             in.q_utility_mode}
        );
    } else {
        v72_dist_q_rank4_reprice_kernel<<<
            static_cast<unsigned int>((TC + 255) / 256),
            256U,
            0U,
            stream>>>(ws.q_rank4_logits, ws.logits_out, TC, in.q_payoff);
    }
    out.action_logits = ws.logits_out;
    out.q_rank4_logits = ws.q_rank4_logits;
    if (params.enable_qboost_4seat && params.bf16.w_q_rank4_opp != nullptr &&
        ws.q_rank4_opp_logits != nullptr && ws.action_q4_rel != nullptr) {
        if (!try_launch_small_out_proj_fwd<12>(
                {ws.sc_mid_act,
                 params.bf16.w_q_rank4_opp,
                 params.f32.b_q_rank4_opp,
                 ws.q_rank4_opp_logits,
                 nullptr,
                 0.0F,
                 TC,
                 W},
                stream
            )) {
            detail::gemm_fwd_bf16_to_f32(
                ws,
                tc_gemm,
                12,
                W,
                ws.sc_mid_act,
                params.bf16.w_q_rank4_opp,
                ws.q_rank4_opp_logits
            );
            v72_add_bias_f32_kernel<<<
                static_cast<unsigned int>((TC * 12 + 255) / 256),
                256U,
                0U,
                stream>>>(ws.q_rank4_opp_logits, params.f32.b_q_rank4_opp, TC, 12);
        }
        if (in.q_lane_lambda_opt != nullptr) {
            const unsigned int blk_pl = static_cast<unsigned int>((B + 7) / 8);
            v72_dist_q_rank4_reprice_all4_per_lane_kernel<<<blk_pl, 256U, 0U, stream>>>(
                {ws.logits_out,
                 ws.q_rank4_opp_logits,
                 ws.action_q4_rel,
                 in.offsets,
                 in.legal_count,
                 in.q_lane_lambda_opt,
                 B,
                 in.q_utility_mode}
            );
        } else {
            v72_dist_q_rank4_reprice_all4_kernel<<<
                static_cast<unsigned int>((TC + 255) / 256),
                256U,
                0U,
                stream>>>(ws.logits_out, ws.q_rank4_opp_logits, ws.action_q4_rel, TC, in.q_payoff);
        }
        out.q_rank4_opp_logits = ws.q_rank4_opp_logits;
        out.action_q4_rel = ws.action_q4_rel;
    } else {
        out.q_rank4_opp_logits = nullptr;
        out.action_q4_rel = nullptr;
    }
    if (in.emit_regret_head && params.bf16.w_scorer_out != nullptr) {
        // Dedicated Decision-Regret head D(w, a) reuses pre-allocated scorer.w_out/b_out
        // + ws.logits_raw with zero extra params and 100% safetensors compatibility!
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
        out.regret_logits = ws.logits_raw;
    } else {
        out.regret_logits = nullptr;
    }
    out.actor_q_pub_rank4_logits = nullptr;
}

}  // namespace hydra3::v72
