#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/g4/mxfp8_gemm_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::detail {

namespace {

__global__ void fold_fp8_chunk_amax_kernel(
    const float* __restrict__ d_chunk_amax,
    std::uint32_t* __restrict__ d_amax_cur
) {
    const float v = *d_chunk_amax;
    if (isfinite(v) && v > 0.0f) {
        const std::uint32_t u = __float_as_uint(v);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

}  // namespace

void forward_bf16_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    bool run_qkv_fp8,
    bool run_mxfp8_fused,
    cudaStream_t stream
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const int enc_chunks = encoder_chunk_count(cfg, batch, run_fp8, true);
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    if (!run_fp8 && ws.fp8_only_acts) {
        throw std::runtime_error(
            "PolicyTrainWorkspace allocated for FP8-only activations cannot run BF16 encoder"
        );
    }
    const bool use_sm120a_ffn =
        run_fp8 && !run_mxfp8_fused && kernels::sm120a_ffn_fused_supported(bs_ch, W, F);
    const bool use_ff0_pre_i8 = run_fp8 && (ws.ff0_pre_scratch != nullptr) &&
        (run_mxfp8_fused || use_sm120a_ffn || (enc_chunks == 1) || (b_ch * 2 <= ws.max_batch()));
    const bool emit_g1_in_attnres = cfg.gated_attn && run_qkv_fp8;
    const bool fused_l0_attnres = cfg.attn_res && (cfg.depth > 0);
    const bool is_g4 = query_device_profile().is_g4;
    const bool use_g4_opt1a = is_g4 && cfg.attn_res && run_fp8 && !run_mxfp8_fused && (W == 512);
    const bool alias_l0_xin = use_g4_opt1a && fused_l0_attnres;
    const std::size_t bs_f_elems = static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(F);
    const auto& sc = ws.fp8_scales;
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t stat5_off = stat_off * 5U;
        const std::size_t gate_off = stat_off * static_cast<std::size_t>(cfg.heads);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t ff_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(F);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);

        const bool use_fused_embed = (kTokenWidth == 48) && (W == 128) && !cfg.attn_res &&
            (cfg.depth > 0) &&
            ((reinterpret_cast<std::uintptr_t>(tokens_bf16 + tok_off) & 15U) == 0U);
        if (use_fused_embed) {
            if (run_fp8) {
                kernels::launch_embed_ln_bf16_to_fp8_e4m3(
                    tokens_bf16 + tok_off,
                    params.bf16(ids.features_w),
                    params.bf16(ids.features_b),
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    params.bf16(ids.blocks[0].norm_attn_w),
                    params.bf16(ids.blocks[0].norm_attn_b),
                    ws.x_pre_in + row_off,
                    ws.x_in_blk[0] + row_off,
                    ws.norm_in_mean + stat_off,
                    ws.norm_in_rstd + stat_off,
                    ws.ln_attn_fp8[0] + row_off,
                    ws.ln_attn_mean[0] + stat_off,
                    ws.ln_attn_rstd[0] + stat_off,
                    sc.inv_scale + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                    sc.amax_cur + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                    bs_ch,
                    stream
                );
            } else {
                kernels::launch_embed_ln_bf16(
                    tokens_bf16 + tok_off,
                    params.bf16(ids.features_w),
                    params.bf16(ids.features_b),
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    params.bf16(ids.blocks[0].norm_attn_w),
                    params.bf16(ids.blocks[0].norm_attn_b),
                    ws.x_pre_in + row_off,
                    ws.x_in_blk[0] + row_off,
                    ws.norm_in_mean + stat_off,
                    ws.norm_in_rstd + stat_off,
                    ws.ln_attn_out[0] + row_off,
                    ws.ln_attn_mean[0] + stat_off,
                    ws.ln_attn_rstd[0] + stat_off,
                    bs_ch,
                    stream
                );
            }
        } else {
            cublas.linear_bf16(
                bs_ch,
                W,
                kTokenWidth,
                tokens_bf16 + tok_off,
                params.bf16(ids.features_w),
                params.bf16(ids.features_b),
                ws.d_branch,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            if (fused_l0_attnres) {
                const auto& b0 = ids.blocks[0];
                kernels::launch_add_role_ln_attnres1_fwd_bf16(
                    ws.d_branch,
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    ws.x_pre_in + row_off,
                    ws.res_summaries[0] + row_off,
                    alias_l0_xin ? nullptr : (ws.x_in_blk[0] + row_off),
                    ws.norm_in_mean + stat_off,
                    ws.norm_in_rstd + stat_off,
                    ws.res_alpha[0] + stat5_off,
                    ws.res_rms_inv[0] + stat5_off,
                    params.bf16(b0.norm_attn_w),
                    params.bf16(b0.norm_attn_b),
                    run_fp8 ? nullptr : (ws.ln_attn_out[0] + row_off),
                    run_fp8 ? (ws.ln_attn_fp8[0] + row_off) : nullptr,
                    ws.ln_attn_mean[0] + stat_off,
                    ws.ln_attn_rstd[0] + stat_off,
                    run_fp8 ? (sc.inv_scale + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn)) : nullptr,
                    run_fp8 ? (sc.amax_cur + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn)) : nullptr,
                    b_ch,
                    kTokenCount,
                    W,
                    stream,
                    emit_g1_in_attnres ? params.bf16(b0.attn_gate_w) : nullptr,
                    emit_g1_in_attnres ? params.bf16(b0.attn_gate_b) : nullptr,
                    emit_g1_in_attnres ? (ws.attn_gate_probs[0] + gate_off) : nullptr,
                    emit_g1_in_attnres ? cfg.heads : 0
                );
            } else {
                kernels::launch_add_role_ln_fwd_bf16(
                    ws.d_branch,
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    ws.x_pre_in + row_off,
                    cfg.attn_res ? (ws.res_summaries[0] + row_off) : (ws.x_in_blk[0] + row_off),
                    ws.norm_in_mean + stat_off,
                    ws.norm_in_rstd + stat_off,
                    b_ch,
                    kTokenCount,
                    W,
                    stream
                );
                if (!cfg.attn_res) {
                    if (run_fp8) {
                        kernels::launch_ln_fwd_bf16_to_fp8_e4m3(
                            ws.x_in_blk[0] + row_off,
                            params.bf16(ids.blocks[0].norm_attn_w),
                            params.bf16(ids.blocks[0].norm_attn_b),
                            ws.ln_attn_fp8[0] + row_off,
                            ws.ln_attn_mean[0] + stat_off,
                            ws.ln_attn_rstd[0] + stat_off,
                            sc.inv_scale + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                            sc.amax_cur + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                            bs_ch,
                            W,
                            stream
                        );
                    } else {
                        kernels::launch_ln_fwd_bf16(
                            ws.x_in_blk[0] + row_off,
                            params.bf16(ids.blocks[0].norm_attn_w),
                            params.bf16(ids.blocks[0].norm_attn_b),
                            ws.ln_attn_out[0] + row_off,
                            ws.ln_attn_mean[0] + stat_off,
                            ws.ln_attn_rstd[0] + stat_off,
                            bs_ch,
                            W,
                            stream
                        );
                    }
                }
            }
        }

        struct PendingAttnResDelta {
            bool active = false;
            const __nv_bfloat16* partial_in = nullptr;
            const __nv_bfloat16* x_in = nullptr;
            const __nv_bfloat16* x_mid = nullptr;
            const __nv_bfloat16* ff2_out = nullptr;
            const __nv_bfloat16* ff2_bias = nullptr;
            __nv_bfloat16* delta_dst = nullptr;
        } pending_delta;

        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const __nv_bfloat16* x_in_l = (l == 0 && alias_l0_xin) ? (ws.res_summaries[0] + row_off)
                                                                   : (ws.x_in_blk[lu] + row_off);
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            if (cfg.attn_res && !(l == 0 && fused_l0_attnres)) {
                kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src++] = ws.res_partial[lu - 1U] + row_off;
                }
                const __nv_bfloat16* g1_w =
                    emit_g1_in_attnres ? params.bf16(b.attn_gate_w) : nullptr;
                const __nv_bfloat16* g1_b =
                    emit_g1_in_attnres ? params.bf16(b.attn_gate_b) : nullptr;
                float* g1_out = emit_g1_in_attnres ? (ws.attn_gate_probs[lu] + gate_off) : nullptr;
                const int g1_h = emit_g1_in_attnres ? cfg.heads : 0;
                if (pending_delta.active) {
                    kernels::launch_block_attnres_delta_fwd_ln_bf16(
                        res_ptrs,
                        n_src,
                        pending_delta.partial_in,
                        pending_delta.x_in,
                        pending_delta.x_mid,
                        pending_delta.ff2_out,
                        pending_delta.ff2_bias,
                        pending_delta.delta_dst,
                        params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                        ws.x_in_blk[lu] + row_off,
                        ws.res_alpha[lu] + stat5_off,
                        ws.res_rms_inv[lu] + stat5_off,
                        params.bf16(b.norm_attn_w),
                        params.bf16(b.norm_attn_b),
                        run_fp8 ? nullptr : (ws.ln_attn_out[lu] + row_off),
                        run_fp8 ? (ws.ln_attn_fp8[lu] + row_off) : nullptr,
                        ws.ln_attn_mean[lu] + stat_off,
                        ws.ln_attn_rstd[lu] + stat_off,
                        run_fp8 ? (sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                        run_fp8 ? (sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                        bs_ch,
                        W,
                        stream,
                        g1_w,
                        g1_b,
                        g1_out,
                        g1_h
                    );
                    pending_delta.active = false;
                } else {
                    kernels::launch_block_attnres_fwd_ln_bf16(
                        res_ptrs,
                        n_src,
                        params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                        ws.x_in_blk[lu] + row_off,
                        ws.res_alpha[lu] + stat5_off,
                        ws.res_rms_inv[lu] + stat5_off,
                        params.bf16(b.norm_attn_w),
                        params.bf16(b.norm_attn_b),
                        run_fp8 ? nullptr : (ws.ln_attn_out[lu] + row_off),
                        run_fp8 ? (ws.ln_attn_fp8[lu] + row_off) : nullptr,
                        ws.ln_attn_mean[lu] + stat_off,
                        ws.ln_attn_rstd[lu] + stat_off,
                        run_fp8 ? (sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                        run_fp8 ? (sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                        bs_ch,
                        W,
                        stream,
                        g1_w,
                        g1_b,
                        g1_out,
                        g1_h
                    );
                }
            }
            __nv_bfloat16* qkv_dst = ws.qkv_saved[lu] + qkv_off;
            if (run_fp8) {
                const auto& fb = params.fp8().blocks[lu];
                if (run_qkv_fp8) {
                    const int s_qkv = fp8_qkv_slot(cfg.depth, l);
                    std::uint8_t* qkv_fp8_dst = ws.qkv_fp8[lu] + qkv_off;
                    if (run_mxfp8_fused) {
                        kernels::launch_mxfp8_qkv_fwd_fp8(
                            ws.ln_attn_fp8[lu] + row_off,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                            fb.qkv_w,
                            fb.s_qkv_w,
                            params.bf16(b.qkv_b),
                            qkv_fp8_dst,
                            sc.inv_scale + s_qkv,
                            sc.amax_cur + s_qkv,
                            bs_ch,
                            stream
                        );
                    } else {
                        const kernels::Mxfp8GemmG4Params qkv_gp{
                            ws.ln_attn_fp8[lu] + row_off,
                            fb.qkv_w,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                            fb.s_qkv_w,
                            params.bf16(b.qkv_b),
                            qkv_fp8_dst,
                            sc.inv_scale + s_qkv,
                            sc.amax_cur + s_qkv,
                            bs_ch,
                            3 * W,
                            W,
                            false,
                            true,
                        };
                        if (is_g4 && kernels::mxfp8_gemm_g4_supported(qkv_gp)) {
                            kernels::launch_mxfp8_gemm_g4(qkv_gp, stream);
                        } else {
                            const bool use_chunk_amax =
                                (enc_chunks > 1) && (ws.fp8_chunk_amax != nullptr);
                            float* amax_dst = use_chunk_amax
                                ? ws.fp8_chunk_amax
                                : reinterpret_cast<float*>(sc.amax_cur + s_qkv);
                            cublas.linear_fp8_e4m3_to_e4m3(
                                bs_ch,
                                3 * W,
                                W,
                                ws.ln_attn_fp8[lu] + row_off,
                                sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                                fb.qkv_w,
                                fb.s_qkv_w,
                                params.bf16(b.qkv_b),
                                qkv_fp8_dst,
                                sc.inv_scale + s_qkv,
                                amax_dst,
                                GemmEpilogue::Bias,
                                stream
                            );
                            if (use_chunk_amax) {
                                fold_fp8_chunk_amax_kernel<<<1U, 1U, 0, stream>>>(
                                    ws.fp8_chunk_amax,
                                    sc.amax_cur + s_qkv
                                );
                            }
                        }
                    }
                    kernels::launch_attn_fwd_qkv_fp8_e4m3_g1_to_fp8_e4m3(
                        qkv_fp8_dst,
                        sc.scale + s_qkv,
                        cfg.gated_attn ? (ws.attn_gate_probs[lu] + gate_off) : nullptr,
                        ws.attn_o_fp8[lu] + row_off,
                        ws.attn_lse[lu] + lse_off,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        b_ch,
                        kTokenCount,
                        cfg.heads,
                        cfg.head_dim(),
                        stream
                    );
                } else {
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        3 * W,
                        W,
                        ws.ln_attn_fp8[lu] + row_off,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                        fb.qkv_w,
                        fb.s_qkv_w,
                        nullptr,
                        qkv_dst,
                        GemmEpilogue::Default,
                        stream
                    );
                    if (cfg.gated_attn) {
                        kernels::launch_attn_fwd_qkv_bf16(
                            qkv_dst,
                            ws.attn_o[lu] + row_off,
                            ws.attn_lse[lu] + lse_off,
                            b_ch,
                            kTokenCount,
                            cfg.heads,
                            cfg.head_dim(),
                            stream,
                            params.bf16(b.qkv_b)
                        );
                        kernels::launch_g1_attn_gate_fwd_bf16(
                            ws.attn_o[lu] + row_off,
                            x_in_l,
                            params.bf16(b.attn_gate_w),
                            params.bf16(b.attn_gate_b),
                            nullptr,
                            ws.attn_gate_probs[lu] + gate_off,
                            ws.attn_o_fp8[lu] + row_off,
                            sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                            sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                            bs_ch,
                            W,
                            cfg.heads,
                            stream
                        );
                    } else {
                        kernels::launch_attn_fwd_qkv_bf16_to_fp8_e4m3(
                            qkv_dst,
                            ws.attn_o_fp8[lu] + row_off,
                            ws.attn_lse[lu] + lse_off,
                            sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                            sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                            b_ch,
                            kTokenCount,
                            cfg.heads,
                            cfg.head_dim(),
                            stream,
                            params.bf16(b.qkv_b)
                        );
                    }
                }
                if (run_mxfp8_fused) {
                    kernels::launch_mxfp8_attn_o_fwd_add_ln_fp8(
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        params.bf16(b.attn_out_b),
                        ws.x_in_blk[lu] + row_off,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        params.bf16(b.norm_ff_b),
                        ws.ln_ff_fp8[lu] + row_off,
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        bs_ch,
                        stream
                    );
                    kernels::launch_mxfp8_ff0_fwd_gelu_fp8(
                        ws.ln_ff_fp8[lu] + row_off,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        fb.ff0_w,
                        fb.s_ff0_w,
                        params.bf16(b.ff0_b),
                        ws.ff0_act_fp8[lu] + ff_off,
                        ws.ff0_pre_i8[lu] + ff_off,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        bs_ch,
                        F,
                        stream
                    );
                } else {
                    __nv_bfloat16* const attn_out_dst = use_g4_opt1a ? ws.d_aux : ws.d_branch;
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        W,
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        use_g4_opt1a ? params.bf16(b.attn_out_b) : nullptr,
                        attn_out_dst,
                        use_g4_opt1a ? GemmEpilogue::Bias : GemmEpilogue::Default,
                        stream
                    );
                    kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                        x_in_l,
                        attn_out_dst,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        params.bf16(b.norm_ff_b),
                        ws.ln_ff_fp8[lu] + row_off,
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        bs_ch,
                        W,
                        stream,
                        use_g4_opt1a ? nullptr : params.bf16(b.attn_out_b)
                    );
                    if (use_sm120a_ffn) {
                        if (query_device_profile().is_g4 && (W % 128 == 0)) {
                            const kernels::Mxfp8FfnFwdG4Params fp{
                                ws.ln_ff_fp8[lu] + row_off,
                                sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                                fb.ff0_w,
                                fb.s_ff0_w,
                                params.bf16(b.ff0_b),
                                ws.ff0_act_fp8[lu] + ff_off,
                                ws.ff0_pre_i8[lu] + ff_off,
                                sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                                sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                                bs_ch,
                                W,
                                F,
                            };
                            kernels::launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4(fp, stream);
                        } else {
                            kernels::launch_mxfp8_ff0_fwd_gelu_fp8_sm120a(
                                ws.ln_ff_fp8[lu] + row_off,
                                sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                                fb.ff0_w,
                                fb.s_ff0_w,
                                params.bf16(b.ff0_b),
                                ws.ff0_act_fp8[lu] + ff_off,
                                ws.ff0_pre_i8[lu] + ff_off,
                                sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                                sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                                bs_ch,
                                W,
                                F,
                                stream
                            );
                        }
                    } else {
                        __nv_bfloat16* ff0_pre_dst = use_ff0_pre_i8
                            ? ((enc_chunks == 1) ? ws.buf_3d_a : ws.ff0_pre_scratch)
                            : (ws.ff0_pre[lu] + ff_off);
                        cublas.linear_fp8_e4m3(
                            bs_ch,
                            F,
                            W,
                            ws.ln_ff_fp8[lu] + row_off,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                            fb.ff0_w,
                            fb.s_ff0_w,
                            params.bf16(b.ff0_b),
                            ff0_pre_dst,
                            GemmEpilogue::Bias,
                            stream
                        );
                        kernels::launch_gelu_bf16_to_fp8_e4m3_delayed(
                            ff0_pre_dst,
                            ws.ff0_act_fp8[lu] + ff_off,
                            sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            bs_f_elems,
                            stream,
                            use_ff0_pre_i8 ? (ws.ff0_pre_i8[lu] + ff_off) : nullptr
                        );
                    }
                }
                if (run_mxfp8_fused && F == 384) {
                    if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_mxfp8_ff2_fwd_add_ln_fp8(
                            ws.ff0_act_fp8[lu] + ff_off,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            fb.ff2_w,
                            fb.s_ff2_w,
                            params.bf16(b.ff2_b),
                            ws.x_mid_blk[lu] + row_off,
                            ws.x_in_blk[lu + 1U] + row_off,
                            params.bf16(nb.norm_attn_w),
                            params.bf16(nb.norm_attn_b),
                            ws.ln_attn_fp8[lu + 1U] + row_off,
                            ws.ln_attn_mean[lu + 1U] + stat_off,
                            ws.ln_attn_rstd[lu + 1U] + stat_off,
                            sc.inv_scale + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            sc.amax_cur + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            bs_ch,
                            stream
                        );
                    } else {
                        kernels::launch_mxfp8_ff2_fwd_add_ln_bf16(
                            ws.ff0_act_fp8[lu] + ff_off,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            fb.ff2_w,
                            fb.s_ff2_w,
                            params.bf16(b.ff2_b),
                            ws.x_mid_blk[lu] + row_off,
                            ws.x_final + row_off,
                            params.bf16(ids.norm_out_w),
                            params.bf16(ids.norm_out_b),
                            ws.encoded + row_off,
                            ws.norm_out_mean + stat_off,
                            ws.norm_out_rstd + stat_off,
                            bs_ch,
                            stream
                        );
                    }
                } else {
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        F,
                        ws.ff0_act_fp8[lu] + ff_off,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        fb.ff2_w,
                        fb.s_ff2_w,
                        nullptr,
                        ws.d_branch,
                        GemmEpilogue::Default,
                        stream
                    );
                    if (cfg.attn_res) {
                        pending_delta = {
                            true,
                            r_seg_start ? nullptr : (ws.res_partial[lu - 1U] + row_off),
                            use_g4_opt1a ? ws.d_aux : x_in_l,
                            use_g4_opt1a ? nullptr : (ws.x_mid_blk[lu] + row_off),
                            ws.d_branch,
                            params.bf16(b.ff2_b),
                            ws.res_partial[lu] + row_off,
                        };
                    } else if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                            ws.x_mid_blk[lu] + row_off,
                            ws.d_branch,
                            ws.x_in_blk[lu + 1U] + row_off,
                            params.bf16(nb.norm_attn_w),
                            params.bf16(nb.norm_attn_b),
                            ws.ln_attn_fp8[lu + 1U] + row_off,
                            ws.ln_attn_mean[lu + 1U] + stat_off,
                            ws.ln_attn_rstd[lu + 1U] + stat_off,
                            sc.inv_scale + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            sc.amax_cur + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            bs_ch,
                            W,
                            stream,
                            params.bf16(b.ff2_b)
                        );
                    } else {
                        kernels::launch_add_ln_fwd_bf16(
                            ws.x_mid_blk[lu] + row_off,
                            ws.d_branch,
                            ws.x_final + row_off,
                            params.bf16(ids.norm_out_w),
                            params.bf16(ids.norm_out_b),
                            ws.encoded + row_off,
                            ws.norm_out_mean + stat_off,
                            ws.norm_out_rstd + stat_off,
                            bs_ch,
                            W,
                            stream,
                            params.bf16(b.ff2_b)
                        );
                    }
                }
            } else {
                cublas.linear_bf16(
                    bs_ch,
                    3 * W,
                    W,
                    ws.ln_attn_out[lu] + row_off,
                    params.bf16(b.qkv_w),
                    nullptr,
                    qkv_dst,
                    GemmEpilogue::Default,
                    nullptr,
                    stream
                );
                kernels::launch_attn_fwd_qkv_bf16(
                    qkv_dst,
                    ws.attn_o[lu] + row_off,
                    ws.attn_lse[lu] + lse_off,
                    b_ch,
                    kTokenCount,
                    cfg.heads,
                    cfg.head_dim(),
                    stream,
                    params.bf16(b.qkv_b)
                );
                const __nv_bfloat16* attn_out_in = ws.attn_o[lu] + row_off;
                if (cfg.gated_attn) {
                    kernels::launch_g1_attn_gate_fwd_bf16(
                        ws.attn_o[lu] + row_off,
                        ws.x_in_blk[lu] + row_off,
                        params.bf16(b.attn_gate_w),
                        params.bf16(b.attn_gate_b),
                        ws.d_aux,
                        ws.attn_gate_probs[lu] + gate_off,
                        nullptr,
                        nullptr,
                        nullptr,
                        bs_ch,
                        W,
                        cfg.heads,
                        stream
                    );
                    attn_out_in = ws.d_aux;
                }
                cublas.linear_bf16(
                    bs_ch,
                    W,
                    W,
                    attn_out_in,
                    params.bf16(b.attn_out_w),
                    nullptr,
                    ws.d_branch,
                    GemmEpilogue::Default,
                    nullptr,
                    stream
                );
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_in_blk[lu] + row_off,
                    ws.d_branch,
                    ws.x_mid_blk[lu] + row_off,
                    params.bf16(b.norm_ff_w),
                    params.bf16(b.norm_ff_b),
                    ws.ln_ff_out[lu] + row_off,
                    ws.ln_ff_mean[lu] + stat_off,
                    ws.ln_ff_rstd[lu] + stat_off,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.attn_out_b)
                );
                cublas.linear_bf16(
                    bs_ch,
                    F,
                    W,
                    ws.ln_ff_out[lu] + row_off,
                    params.bf16(b.ff0_w),
                    params.bf16(b.ff0_b),
                    ws.ff0_act[lu] + ff_off,
                    GemmEpilogue::GeluAuxBias,
                    ws.ff0_pre[lu] + ff_off,
                    stream
                );
                cublas.linear_bf16(
                    bs_ch,
                    W,
                    F,
                    ws.ff0_act[lu] + ff_off,
                    params.bf16(b.ff2_w),
                    nullptr,
                    ws.d_branch,
                    GemmEpilogue::Default,
                    nullptr,
                    stream
                );
                if (cfg.attn_res) {
                    pending_delta = {
                        true,
                        r_seg_start ? nullptr : (ws.res_partial[lu - 1U] + row_off),
                        ws.x_in_blk[lu] + row_off,
                        ws.x_mid_blk[lu] + row_off,
                        ws.d_branch,
                        params.bf16(b.ff2_b),
                        ws.res_partial[lu] + row_off,
                    };
                } else if (l + 1 < cfg.depth) {
                    const auto& nb = ids.blocks[lu + 1U];
                    kernels::launch_add_ln_fwd_bf16(
                        ws.x_mid_blk[lu] + row_off,
                        ws.d_branch,
                        ws.x_in_blk[lu + 1U] + row_off,
                        params.bf16(nb.norm_attn_w),
                        params.bf16(nb.norm_attn_b),
                        ws.ln_attn_out[lu + 1U] + row_off,
                        ws.ln_attn_mean[lu + 1U] + stat_off,
                        ws.ln_attn_rstd[lu + 1U] + stat_off,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.ff2_b)
                    );
                } else {
                    kernels::launch_add_ln_fwd_bf16(
                        ws.x_mid_blk[lu] + row_off,
                        ws.d_branch,
                        ws.x_final + row_off,
                        params.bf16(ids.norm_out_w),
                        params.bf16(ids.norm_out_b),
                        ws.encoded + row_off,
                        ws.norm_out_mean + stat_off,
                        ws.norm_out_rstd + stat_off,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.ff2_b)
                    );
                }
            }
        }
        if (cfg.attn_res) {
            kernels::AttnResPtrs<__nv_bfloat16> final_ptrs{};
            for (int i = 0; i <= num_segs; ++i) {
                final_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
            }
            __nv_bfloat16* const final_res_out =
                query_device_profile().is_g4 ? nullptr : (ws.x_final + row_off);
            if (pending_delta.active) {
                kernels::launch_block_attnres_delta_fwd_ln_bf16(
                    final_ptrs,
                    num_segs + 1,
                    pending_delta.partial_in,
                    pending_delta.x_in,
                    pending_delta.x_mid,
                    pending_delta.ff2_out,
                    pending_delta.ff2_bias,
                    pending_delta.delta_dst,
                    params.bf16(ids.attn_res_q) +
                        static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                    final_res_out,
                    ws.res_alpha[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                    ws.res_rms_inv[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                    params.bf16(ids.norm_out_w),
                    params.bf16(ids.norm_out_b),
                    ws.encoded + row_off,
                    nullptr,
                    ws.norm_out_mean + stat_off,
                    ws.norm_out_rstd + stat_off,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    stream
                );
            } else {
                kernels::launch_block_attnres_fwd_ln_bf16(
                    final_ptrs,
                    num_segs + 1,
                    params.bf16(ids.attn_res_q) +
                        static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                    final_res_out,
                    ws.res_alpha[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                    ws.res_rms_inv[static_cast<std::size_t>(cfg.depth)] + stat5_off,
                    params.bf16(ids.norm_out_w),
                    params.bf16(ids.norm_out_b),
                    ws.encoded + row_off,
                    nullptr,
                    ws.norm_out_mean + stat_off,
                    ws.norm_out_rstd + stat_off,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    stream
                );
            }
        }
    }
}

}  // namespace hydra3::detail
