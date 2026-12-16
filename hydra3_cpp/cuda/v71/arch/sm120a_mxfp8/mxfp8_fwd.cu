#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "detail/v71_trainer_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/v71/arch/sm120a_mxfp8.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "v71/arch/sm120a_mxfp8/detail/mxfp8_internal.cuh"

namespace hydra3::v71 {

namespace {

using mxfp8_detail::run_mxfp8_gemm;
using mxfp8_detail::V71FwdRunCtx;

void run_mxfp8_encoder_blocks(
    const V71FwdRunCtx& ctx,
    const V71Mxfp8WeightPack& pack,
    V71Mxfp8EncoderWorkspace& mx_ws,
    int batch
) {
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int bt = batch * kTokenCount;
    const int w = cfg.width;
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const int f = cfg.ff;
    const std::size_t bt_w = static_cast<std::size_t>(bt) * static_cast<std::size_t>(w);

    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b_ids = ids.blocks[static_cast<std::size_t>(l)];
        const auto& b_mx = pack.block(l);
        const int s_attn = 2 * l;
        const int s_ff = 2 * l + 1;

        ctx.attnres(bt, s_attn);
        kernels::launch_v71_rmsnorm_quant_ue8m0_1x32(
            {bt, w, cfg.rms_eps, false},
            {ws.sub_out,
             ctx.params->f32_ptr(b_ids.norm_attn),
             mx_ws.act_e4m3,
             mx_ws.act_sf,
             nullptr},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, 4 * w, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.qgkv_e4m3, b_mx.qgkv_sf},
            ws.qgkv,
            true,
            ctx.stream
        );
        kernels::launch_v71_qk_rmsnorm_fwd(
            {bt, h, hd, 4 * w, cfg.rms_eps},
            {ws.qgkv,
             ctx.params->f32_ptr(b_ids.q_norm),
             ctx.params->f32_ptr(b_ids.k_norm),
             ws.q_norm,
             ws.k_norm,
             ws.q_rstd,
             ws.k_rstd},
            ctx.stream
        );
        kernels::launch_v71_attn_g1_fwd(
            {batch, kTokenCount, h, hd, false},
            {ws.q_norm, ws.k_norm, ws.qgkv, ws.attn_gated, nullptr, nullptr, nullptr},
            ctx.stream
        );
        kernels::launch_v71_quant_f32_to_ue8m0_1x32(
            {bt, w},
            {ws.attn_gated, mx_ws.act_e4m3, mx_ws.act_sf},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, w, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.attn_out_e4m3, b_mx.attn_out_sf},
            ws.sub_out,
            true,
            ctx.stream
        );
        ctx.rms(
            bt,
            ws.sub_out,
            b_ids.post_attn_norm,
            ws.v_bank + static_cast<std::size_t>(s_attn + 1) * bt_w,
            ws.rstd_tmp
        );

        ctx.attnres(bt, s_ff);
        kernels::launch_v71_rmsnorm_quant_ue8m0_1x32(
            {bt, w, cfg.rms_eps, false},
            {ws.sub_out, ctx.params->f32_ptr(b_ids.norm_ff), mx_ws.act_e4m3, mx_ws.act_sf, nullptr},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, f, w, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.ff0_e4m3, b_mx.ff0_sf},
            mx_ws.gemm_out_bf16,
            false,
            ctx.stream
        );
        kernels::launch_v71_gelu_erff_quant_ue8m0_1x32(
            {bt, f},
            {mx_ws.gemm_out_bf16, ctx.params->f32_ptr(b_ids.ff0_b), mx_ws.act_e4m3, mx_ws.act_sf},
            ctx.stream
        );
        run_mxfp8_gemm(
            {bt, w, f, mx_ws.act_e4m3, mx_ws.act_sf, b_mx.ff2_e4m3, b_mx.ff2_sf},
            ws.sub_out,
            true,
            ctx.stream
        );
        ctx.rms(
            bt,
            ws.sub_out,
            b_ids.post_ff_norm,
            ws.v_bank + static_cast<std::size_t>(s_ff + 1) * bt_w,
            ws.rstd_tmp
        );
    }
}

void run_v71_scorer_head(
    const V71FwdRunCtx& ctx,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out
) {
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    const PrecisionMode prec = ctx.params->precision();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int eff_cap = std::max(in.cand_cap, in.total_cands);
    if (cfg.is_priv_critic || in.desc_i8 == nullptr || out.logits_out == nullptr || eff_cap <= 0) {
        return;
    }

    const int w = cfg.width;
    const auto w_sz = static_cast<std::size_t>(w);
    kernels::launch_v71_scorer_edit_gather_fwd(
        {in.batch, in.total_cands, eff_cap, w, cfg.token_width, cfg.logit_softcap, cfg.rms_eps},
        {in.tokens_f32,
         ws.enc_final,
         in.desc_i8,
         in.offsets,
         in.legal_count,
         ctx.params->f32_ptr(ids.kind_emb),
         ctx.params->f32_ptr(ids.null_tile),
         ws.edit_in,
         ws.desc_in},
        ctx.stream
    );
    ctx.lin(prec, eff_cap, w, 6 * w, ws.edit_in, ids.edit0_w, -1, ws.edit_out);
    ctx.gelu(eff_cap, w, ws.edit_out, ids.edit0_b, ws.edit_h);
    ctx.lin(prec, eff_cap, w, w, ws.edit_h, ids.edit2_w, -1, ws.edit_out);
    ctx.lin(prec, eff_cap, w, 4 * w, ws.desc_in, ids.desc_w, ids.desc_b, ws.desc_out);
    detail::v71_add_inplace_f32(
        ws.desc_out,
        ws.edit_out,
        static_cast<std::size_t>(eff_cap) * w_sz,
        ctx.stream
    );
    ctx.rms(eff_cap, ws.desc_out, -1, ws.score_n0, ws.score_rstd);
    ctx.lin(prec, eff_cap, w, w, ws.score_n0, ids.score1_w, -1, ws.edit_out);
    ctx.gelu(eff_cap, w, ws.edit_out, ids.score1_b, ws.score_h1);
    kernels::launch_v71_scorer_dot_softcap_fwd(
        {in.total_cands, eff_cap, w, cfg.logit_softcap, cfg.rms_eps},
        {ws.score_h1, ctx.params->f32_ptr(ids.score3_w), ws.score_rstd, ws.z_raw, out.logits_out},
        ctx.stream
    );
}

void run_v71_critic_head(
    const V71FwdRunCtx& ctx,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out
) {
    if (out.value_4c_out == nullptr && out.value_hl_out == nullptr) {
        return;
    }
    const V71ModelConfig& cfg = ctx.params->config();
    const V71ParamIds& ids = ctx.params->ids();
    V71ForwardWorkspace& ws = *ctx.ws;
    const int b = in.batch;
    const int bt = b * kTokenCount;
    const int w = cfg.width;
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const auto w_sz = static_cast<std::size_t>(w);

    ctx.f32_lin(bt, w, w, ws.enc_final, ids.pma_k_w, -1, ws.pma_k);
    ctx.f32_lin(bt, w, w, ws.enc_final, ids.pma_v_w, -1, ws.pma_v);
    kernels::launch_v71_pma4_fwd(
        {b, kTokenCount, cfg.pma_seeds, h, hd},
        {ctx.params->f32_ptr(ids.pma_q), ws.pma_k, ws.pma_v, ws.pma_pool, nullptr},
        ctx.stream
    );
    ctx.f32_lin(b, w, cfg.pma_seeds * w, ws.pma_pool, ids.pma_out_w, ids.pma_out_b, ws.critic_h0);
    if (cfg.is_priv_critic && in.priv_feats_f32 != nullptr) {
        ctx.f32_lin(
            b,
            w,
            cfg.priv_feat_dim,
            in.priv_feats_f32,
            ids.priv_proj_w,
            -1,
            ws.priv_proj_out
        );
        detail::v71_add_inplace_f32(
            ws.critic_h0,
            ws.priv_proj_out,
            static_cast<std::size_t>(b) * w_sz,
            ctx.stream
        );
    }
    ctx.f32_lin(b, w, w, ws.critic_h0, ids.simba_w1, -1, ws.critic_res);
    ctx.gelu(b, w, ws.critic_res, -1, ws.critic_h1);
    ctx.f32_lin(b, w, w, ws.critic_h1, ids.simba_w2, -1, ws.critic_res);
    kernels::launch_v71_simbav2_fwd(
        {b, w, cfg.rms_eps},
        {ws.critic_h0, ws.critic_res, ctx.params->f32_ptr(ids.simba_alpha), ws.critic_out, nullptr},
        ctx.stream
    );
    if (out.value_4c_out != nullptr) {
        ctx.f32_lin(
            b,
            cfg.critic_classes,
            w,
            ws.critic_out,
            ids.critic_4c_w,
            ids.critic_4c_b,
            out.value_4c_out
        );
        if (cfg.is_priv_critic) {
            ctx.f32_lin(
                b,
                cfg.critic_classes,
                w,
                ws.critic_out,
                ids.priv_delta_w,
                -1,
                ws.priv_proj_out
            );
            const auto v4_n =
                static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.critic_classes);
            detail::v71_add_inplace_f32(out.value_4c_out, ws.priv_proj_out, v4_n, ctx.stream);
        }
    }
    if (out.value_hl_out != nullptr) {
        ctx.f32_lin(
            b,
            cfg.hl_gauss_bins,
            w,
            ws.critic_out,
            ids.critic_hl_w,
            ids.critic_hl_b,
            out.value_hl_out
        );
    }
}

}  // namespace

void v71_forward_mxfp8_sm120a(
    V71PolicyRunner& runner,
    const V71PolicyParams& params,
    const V71Mxfp8WeightPack& pack,
    V71ForwardWorkspace& base_ws,
    V71Mxfp8EncoderWorkspace& mx_ws,
    const V71ForwardInputs& in,
    const V71ForwardOutputs& out,
    cudaStream_t stream
) {
    const V71ModelConfig& cfg = params.config();
    const bool want_belief = (out.b1_logits_out != nullptr) || (out.b2a_logits_out != nullptr) ||
        (out.b2b_logits_out != nullptr);
    if (in.batch <= 0 || !v71_mxfp8_sm120a_supported() || (cfg.width % 128) != 0 ||
        (cfg.ff % 128) != 0 || in.batch > mx_ws.max_batch || want_belief) {
        runner.forward(params, base_ws, in, out, stream);
        return;
    }
    if (params.precision() != base_ws.precision) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a precision mismatch");
    }
    if (in.batch > base_ws.max_batch || in.cand_cap > base_ws.max_cands ||
        in.total_cands > in.cand_cap) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a exceeds workspace capacity");
    }
    if (in.tokens_f32 == nullptr) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a tokens_f32 is null");
    }
    if (pack.config().width != cfg.width || pack.config().depth != cfg.depth ||
        pack.config().ff != cfg.ff || mx_ws.cfg.width != cfg.width || mx_ws.cfg.ff != cfg.ff) {
        throw std::invalid_argument("v71_forward_mxfp8_sm120a pack/workspace config mismatch");
    }

    const V71ParamIds& ids = params.ids();
    const int b = in.batch;
    const int bt = b * kTokenCount;
    const int w = cfg.width;
    const std::size_t bt_w = static_cast<std::size_t>(bt) * static_cast<std::size_t>(w);
    const V71FwdRunCtx ctx{&runner, &params, &base_ws, stream};

    // 1. Stem: linear + roles + stem RMSNorm -> v_bank[0] (strictly FP32/BF16).
    ctx.lin(
        params.precision(),
        bt,
        w,
        cfg.token_width,
        in.tokens_f32,
        ids.feat_w,
        ids.feat_b,
        base_ws.sub_out
    );
    detail::v71_add_roles_f32(
        base_ws.sub_out,
        params.f32_ptr(ids.roles),
        b,
        kTokenCount,
        w,
        stream
    );
    ctx.rms(bt, base_ws.sub_out, ids.stem_norm, base_ws.v_bank, base_ws.rstd_tmp);

    // 2. Encoder blocks: FP32 AttnRes/Norms/QK-Norm/SDPA+G1 + sm_120a block-32 MXFP8 2D GEMMs.
    run_mxfp8_encoder_blocks(ctx, pack, mx_ws, b);

    // 3. Final encoder AttnRes + final RMSNorm (strictly FP32).
    ctx.attnres(bt, cfg.sublayer_count());
    ctx.rms(bt, base_ws.sub_out, ids.final_norm, base_ws.enc_final, base_ws.rstd_tmp);
    if (out.enc_final_out != nullptr && out.enc_final_out != base_ws.enc_final) {
        cuda_check(
            cudaMemcpyAsync(
                out.enc_final_out,
                base_ws.enc_final,
                bt_w * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "v71_forward_mxfp8_sm120a copy enc_final"
        );
    }

    // 4. Cleaned v7.1 Edit Scorer + Gemma-2 Logit Soft-Cap (strictly FP32/BF16).
    run_v71_scorer_head(ctx, in, out);

    // 5. PMA-4 + SimBaV2 + 4c/21-bin HL-Gauss Critic (strictly IEEE FP32).
    run_v71_critic_head(ctx, in, out);
}

}  // namespace hydra3::v71
