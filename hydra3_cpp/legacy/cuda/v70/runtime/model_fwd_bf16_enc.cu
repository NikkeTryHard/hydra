#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/model_debug.hpp"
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

void forward_bf16_model_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    int batch,
    bool run_fp8,
    cudaStream_t stream,
    ForwardDebugCapture* debug
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const int enc_chunks = (debug == nullptr) ? encoder_chunk_count(cfg, batch, run_fp8, false) : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    __nv_bfloat16* ff_h1_buf = (F <= 3 * W) ? ws.qkv : ws.ff_h1;
    const auto& sc = ws.fp8_scales;
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;
    const bool run_mxfp8_fused = run_fp8 && (W == 128) && (F > 0) && ((F % 128) == 0) &&
        (cfg.heads == 4) && (cfg.head_dim() == 32) && !cfg.gated_attn && !cfg.attn_res &&
        kernels::mxfp8_fused_gemm_available();
    const bool run_qkv_fp8 = should_use_qkv_fp8(cfg, run_fp8);
    const bool use_sm120a_ffn =
        run_fp8 && !run_mxfp8_fused && kernels::sm120a_ffn_fused_supported(bs_ch, W, F);
    const bool use_opt1a =
        run_fp8 && !run_mxfp8_fused && cfg.attn_res && (debug == nullptr) && (W == 256 || W == 512);
    const bool fused_l0 = cfg.attn_res && (cfg.depth > 0) && (debug == nullptr);
    const bool is_g4 = query_device_profile().is_g4;
    const bool alias_l0_xin =
        is_g4 && fused_l0 && run_fp8 && !run_mxfp8_fused && run_qkv_fp8 && use_opt1a;
    const bool emit_g1_probs = run_fp8 && !run_mxfp8_fused && run_qkv_fp8 && cfg.gated_attn;
    // ws.ln_buf ([bs_ch, W] BF16) is unused across the encoder loop in run_fp8;
    // reuse it for [bs_ch, cfg.heads] FP32 G1 gate probabilities.
    auto* const gate_probs_buf = emit_g1_probs ? reinterpret_cast<float*>(ws.ln_buf) : nullptr;
    const bool fold_amax = (enc_chunks > 1) && (ws.fp8_chunk_amax != nullptr);
    auto e4m3_amax = [&](int c_idx, int slot) -> float* {
        return fold_amax ? ws.fp8_chunk_amax
                         : ((enc_chunks == 1 || c_idx == enc_chunks - 1)
                                ? reinterpret_cast<float*>(sc.amax_cur + slot)
                                : nullptr);
    };
    auto finish_amax = [&](int slot) {
        if (fold_amax) {
            auto* cur = sc.amax_cur + slot;
            fold_fp8_chunk_amax_kernel<<<1U, 1U, 0, stream>>>(ws.fp8_chunk_amax, cur);
        }
    };

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        auto capture_xin = [&](const __nv_bfloat16* p) {
            if (debug != nullptr) {
                download_bf16_as_f32(
                    p,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->x_in,
                    stream
                );
                debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
            }
        };
        auto add_ln_bf16 = [&](__nv_bfloat16* res_out, int nw, int nb, __nv_bfloat16* out, int bb) {
            kernels::launch_add_ln_fwd_bf16(
                ws.x_a,
                ws.x_b,
                res_out,
                params.bf16(nw),
                params.bf16(nb),
                out,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream,
                params.bf16(bb)
            );
        };
        auto add_ln_fp8 = [&](const __nv_bfloat16* x_a,
                              __nv_bfloat16* res_out,
                              int nw,
                              int nb,
                              int slot,
                              const __nv_bfloat16* bb) {
            kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                x_a,
                ws.x_b,
                res_out,
                params.bf16(nw),
                params.bf16(nb),
                ws.fp8_a,
                nullptr,
                nullptr,
                sc.inv_scale + slot,
                sc.amax_cur + slot,
                bs_ch,
                W,
                stream,
                bb
            );
        };

        // 1. Token embedding, role bias, norm_in, and (when !attn_res) Layer-0 norm_attn.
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
                    nullptr,
                    ws.x_a,
                    nullptr,
                    nullptr,
                    ws.fp8_a,
                    nullptr,
                    nullptr,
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
                    nullptr,
                    ws.x_a,
                    nullptr,
                    nullptr,
                    ws.ln_buf,
                    nullptr,
                    nullptr,
                    bs_ch,
                    stream
                );
            }
            capture_xin(ws.x_a);
        } else {
            cublas.linear_bf16(
                bs_ch,
                W,
                kTokenWidth,
                tokens_bf16 + tok_off,
                params.bf16(ids.features_w),
                params.bf16(ids.features_b),
                ws.x_b,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            if (fused_l0) {
                const auto& b0 = ids.blocks[0];
                kernels::launch_add_role_ln_attnres1_fwd_bf16(
                    ws.x_b,
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    nullptr,
                    ws.res_summaries[0],
                    alias_l0_xin ? nullptr : ws.x_a,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    params.bf16(b0.norm_attn_w),
                    params.bf16(b0.norm_attn_b),
                    run_fp8 ? nullptr : ws.ln_buf,
                    run_fp8 ? ws.fp8_a : nullptr,
                    nullptr,
                    nullptr,
                    run_fp8 ? (sc.inv_scale + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn)) : nullptr,
                    run_fp8 ? (sc.amax_cur + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn)) : nullptr,
                    b_ch,
                    kTokenCount,
                    W,
                    stream,
                    emit_g1_probs ? params.bf16(b0.attn_gate_w) : nullptr,
                    emit_g1_probs ? params.bf16(b0.attn_gate_b) : nullptr,
                    gate_probs_buf,
                    emit_g1_probs ? cfg.heads : 0
                );
            } else {
                kernels::launch_add_role_ln_fwd_bf16(
                    ws.x_b,
                    params.role_table_bf16(),
                    params.bf16(ids.norm_in_w),
                    params.bf16(ids.norm_in_b),
                    nullptr,
                    cfg.attn_res ? ws.res_summaries[0] : ws.x_a,
                    nullptr,
                    nullptr,
                    b_ch,
                    kTokenCount,
                    W,
                    stream
                );
                capture_xin(cfg.attn_res ? ws.res_summaries[0] : ws.x_a);

                if (!cfg.attn_res) {
                    if (run_fp8) {
                        kernels::launch_ln_fwd_bf16_to_fp8_e4m3(
                            ws.x_a,
                            params.bf16(ids.blocks[0].norm_attn_w),
                            params.bf16(ids.blocks[0].norm_attn_b),
                            ws.fp8_a,
                            nullptr,
                            nullptr,
                            sc.inv_scale + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                            sc.amax_cur + fp8_fwd_slot(0, Fp8FwdSlot::LnAttn),
                            bs_ch,
                            W,
                            stream
                        );
                    } else {
                        kernels::launch_ln_fwd_bf16(
                            ws.x_a,
                            params.bf16(ids.blocks[0].norm_attn_w),
                            params.bf16(ids.blocks[0].norm_attn_b),
                            ws.ln_buf,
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

        struct PendingModelDelta {
            bool active = false;
            const __nv_bfloat16* partial_in = nullptr;
            const __nv_bfloat16* x_in = nullptr;
            const __nv_bfloat16* x_mid = nullptr;
            const __nv_bfloat16* ff2_out = nullptr;
            const __nv_bfloat16* ff2_bias = nullptr;
            __nv_bfloat16* delta_dst = nullptr;
        } pending_delta;

        auto run_attnres_ln = [&](const kernels::AttnResPtrs<__nv_bfloat16>& ptrs,
                                  int n_src,
                                  const __nv_bfloat16* q_ptr,
                                  __nv_bfloat16* x_out,
                                  const __nv_bfloat16* nw,
                                  const __nv_bfloat16* nb,
                                  __nv_bfloat16* ln_bf16,
                                  std::uint8_t* ln_fp8 = nullptr,
                                  const float* inv_sc = nullptr,
                                  std::uint32_t* amax_cur = nullptr,
                                  const __nv_bfloat16* g1_w = nullptr,
                                  const __nv_bfloat16* g1_b = nullptr,
                                  float* g1_probs = nullptr,
                                  int g1_h = 0) {
            if (pending_delta.active) {
                const auto& pd = pending_delta;
                kernels::launch_block_attnres_delta_fwd_ln_bf16(
                    ptrs,
                    n_src,
                    pd.partial_in,
                    pd.x_in,
                    pd.x_mid,
                    pd.ff2_out,
                    pd.ff2_bias,
                    pd.delta_dst,
                    q_ptr,
                    x_out,
                    nullptr,
                    nullptr,
                    nw,
                    nb,
                    ln_bf16,
                    ln_fp8,
                    nullptr,
                    nullptr,
                    inv_sc,
                    amax_cur,
                    bs_ch,
                    W,
                    stream,
                    g1_w,
                    g1_b,
                    g1_probs,
                    g1_h
                );
                pending_delta.active = false;
            } else {
                kernels::launch_block_attnres_fwd_ln_bf16(
                    ptrs,
                    n_src,
                    q_ptr,
                    x_out,
                    nullptr,
                    nullptr,
                    nw,
                    nb,
                    ln_bf16,
                    ln_fp8,
                    nullptr,
                    nullptr,
                    inv_sc,
                    amax_cur,
                    bs_ch,
                    W,
                    stream,
                    g1_w,
                    g1_b,
                    g1_probs,
                    g1_h
                );
            }
        };

        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
            if (cfg.attn_res && !(l == 0 && fused_l0)) {
                kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)];
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src++] = ws.res_seg_acc;
                }
                run_attnres_ln(
                    res_ptrs,
                    n_src,
                    params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                    ws.x_a,
                    params.bf16(b.norm_attn_w),
                    params.bf16(b.norm_attn_b),
                    run_fp8 ? nullptr : ws.ln_buf,
                    run_fp8 ? ws.fp8_a : nullptr,
                    run_fp8 ? (sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                    run_fp8 ? (sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn)) : nullptr,
                    emit_g1_probs ? params.bf16(b.attn_gate_w) : nullptr,
                    emit_g1_probs ? params.bf16(b.attn_gate_b) : nullptr,
                    gate_probs_buf,
                    emit_g1_probs ? cfg.heads : 0
                );
            }
            if (run_fp8) {
                const auto& fb = params.fp8().blocks[lu];
                auto* ff_act_fp8 = reinterpret_cast<std::uint8_t*>(ff_h1_buf);
                if (run_mxfp8_fused) {
                    const int s_qkv = fp8_qkv_slot(cfg.depth, l);
                    auto* qkv_fp8_buf = reinterpret_cast<std::uint8_t*>(ws.qkv);
                    auto* attn_o_fp8_buf = reinterpret_cast<std::uint8_t*>(ws.attn_o);
                    kernels::launch_mxfp8_qkv_fwd_fp8(
                        ws.fp8_a,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                        fb.qkv_w,
                        fb.s_qkv_w,
                        params.bf16(b.qkv_b),
                        qkv_fp8_buf,
                        sc.inv_scale + s_qkv,
                        sc.amax_cur + s_qkv,
                        bs_ch,
                        stream
                    );
                    kernels::launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
                        qkv_fp8_buf,
                        sc.scale + s_qkv,
                        attn_o_fp8_buf,
                        nullptr,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        b_ch,
                        kTokenCount,
                        cfg.heads,
                        cfg.head_dim(),
                        stream
                    );
                    kernels::launch_mxfp8_attn_o_fwd_add_ln_fp8(
                        attn_o_fp8_buf,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        params.bf16(b.attn_out_b),
                        ws.x_a,
                        ws.x_a,
                        params.bf16(b.norm_ff_w),
                        params.bf16(b.norm_ff_b),
                        ws.fp8_a,
                        nullptr,
                        nullptr,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        bs_ch,
                        stream
                    );
                    kernels::launch_mxfp8_ff0_fwd_gelu_fp8(
                        ws.fp8_a,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        fb.ff0_w,
                        fb.s_ff0_w,
                        params.bf16(b.ff0_b),
                        ff_act_fp8,
                        nullptr,
                        sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        bs_ch,
                        F,
                        stream
                    );
                } else {
                    if (run_qkv_fp8) {
                        const int s_qkv = fp8_qkv_slot(cfg.depth, l);
                        auto* qkv_fp8_buf = reinterpret_cast<std::uint8_t*>(ws.qkv);
                        const int s_la = fp8_fwd_slot(l, Fp8FwdSlot::LnAttn);
                        const kernels::Mxfp8GemmG4Params qkv_gp{
                            ws.fp8_a,
                            fb.qkv_w,
                            sc.scale + s_la,
                            fb.s_qkv_w,
                            params.bf16(b.qkv_b),
                            qkv_fp8_buf,
                            sc.inv_scale + s_qkv,
                            sc.amax_cur + s_qkv,
                            bs_ch,
                            3 * W,
                            W,
                            false,
                            true
                        };
                        if (is_g4 && kernels::mxfp8_gemm_g4_supported(qkv_gp)) {
                            kernels::launch_mxfp8_gemm_g4(qkv_gp, stream);
                        } else {
                            cublas.linear_fp8_e4m3_to_e4m3(
                                bs_ch,
                                3 * W,
                                W,
                                ws.fp8_a,
                                sc.scale + s_la,
                                fb.qkv_w,
                                fb.s_qkv_w,
                                params.bf16(b.qkv_b),
                                qkv_fp8_buf,
                                sc.inv_scale + s_qkv,
                                e4m3_amax(c, s_qkv),
                                GemmEpilogue::Bias,
                                stream
                            );
                            finish_amax(s_qkv);
                        }
                        kernels::launch_attn_fwd_qkv_fp8_e4m3_g1_to_fp8_e4m3(
                            qkv_fp8_buf,
                            sc.scale + s_qkv,
                            gate_probs_buf,
                            ws.fp8_a,
                            nullptr,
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
                            ws.fp8_a,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnAttn),
                            fb.qkv_w,
                            fb.s_qkv_w,
                            nullptr,
                            ws.qkv,
                            GemmEpilogue::Default,
                            stream
                        );
                        if (cfg.gated_attn) {
                            kernels::launch_attn_fwd_qkv_bf16(
                                ws.qkv,
                                ws.attn_o,
                                nullptr,
                                b_ch,
                                kTokenCount,
                                cfg.heads,
                                cfg.head_dim(),
                                stream,
                                params.bf16(b.qkv_b)
                            );
                            kernels::launch_g1_attn_gate_fwd_bf16(
                                ws.attn_o,
                                ws.x_a,
                                params.bf16(b.attn_gate_w),
                                params.bf16(b.attn_gate_b),
                                nullptr,
                                nullptr,
                                ws.fp8_a,
                                sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                                sc.amax_cur + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                                bs_ch,
                                W,
                                cfg.heads,
                                stream
                            );
                        } else {
                            kernels::launch_attn_fwd_qkv_bf16_to_fp8_e4m3(
                                ws.qkv,
                                ws.fp8_a,
                                nullptr,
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
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        W,
                        ws.fp8_a,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::AttnOut),
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        use_opt1a ? params.bf16(b.attn_out_b) : nullptr,
                        ws.x_b,
                        use_opt1a ? GemmEpilogue::Bias : GemmEpilogue::Default,
                        stream
                    );
                    add_ln_fp8(
                        (l == 0 && alias_l0_xin) ? ws.res_summaries[0] : ws.x_a,
                        use_opt1a ? nullptr : (cfg.attn_res ? (ws.encoded + row_off) : ws.x_a),
                        b.norm_ff_w,
                        b.norm_ff_b,
                        fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                        use_opt1a ? nullptr : params.bf16(b.attn_out_b)
                    );
                    if (use_sm120a_ffn) {
                        const int s_ff0 = fp8_fwd_slot(l, Fp8FwdSlot::LnFf);
                        const int s_ffa = fp8_fwd_slot(l, Fp8FwdSlot::FfAct);
                        if (is_g4 && (W % 128 == 0)) {
                            const kernels::Mxfp8FfnFwdG4Params ffn_gp{
                                ws.fp8_a,
                                sc.scale + s_ff0,
                                fb.ff0_w,
                                fb.s_ff0_w,
                                params.bf16(b.ff0_b),
                                ff_act_fp8,
                                nullptr,
                                sc.inv_scale + s_ffa,
                                sc.amax_cur + s_ffa,
                                bs_ch,
                                W,
                                F
                            };
                            kernels::launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4(ffn_gp, stream);
                        } else {
                            kernels::launch_mxfp8_ff0_fwd_gelu_fp8_sm120a(
                                ws.fp8_a,
                                sc.scale + s_ff0,
                                fb.ff0_w,
                                fb.s_ff0_w,
                                params.bf16(b.ff0_b),
                                ff_act_fp8,
                                nullptr,
                                sc.inv_scale + s_ffa,
                                sc.amax_cur + s_ffa,
                                bs_ch,
                                W,
                                F,
                                stream
                            );
                        }
                    } else {
                        cublas.linear_fp8_e4m3_to_e4m3(
                            bs_ch,
                            F,
                            W,
                            ws.fp8_a,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::LnFf),
                            fb.ff0_w,
                            fb.s_ff0_w,
                            params.bf16(b.ff0_b),
                            ff_act_fp8,
                            sc.inv_scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            e4m3_amax(c, fp8_fwd_slot(l, Fp8FwdSlot::FfAct)),
                            GemmEpilogue::GeluBias,
                            stream
                        );
                        finish_amax(fp8_fwd_slot(l, Fp8FwdSlot::FfAct));
                    }
                }
                if (run_mxfp8_fused && F == 384) {
                    if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_mxfp8_ff2_fwd_add_ln_fp8(
                            ff_act_fp8,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            fb.ff2_w,
                            fb.s_ff2_w,
                            params.bf16(b.ff2_b),
                            ws.x_a,
                            ws.x_a,
                            params.bf16(nb.norm_attn_w),
                            params.bf16(nb.norm_attn_b),
                            ws.fp8_a,
                            nullptr,
                            nullptr,
                            sc.inv_scale + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            sc.amax_cur + fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            bs_ch,
                            stream
                        );
                    } else {
                        kernels::launch_mxfp8_ff2_fwd_add_ln_bf16(
                            ff_act_fp8,
                            sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                            fb.ff2_w,
                            fb.s_ff2_w,
                            params.bf16(b.ff2_b),
                            ws.x_a,
                            (debug != nullptr) ? ws.x_a : nullptr,
                            params.bf16(ids.norm_out_w),
                            params.bf16(ids.norm_out_b),
                            ws.encoded + row_off,
                            nullptr,
                            nullptr,
                            bs_ch,
                            stream
                        );
                    }
                } else {
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        F,
                        ff_act_fp8,
                        sc.scale + fp8_fwd_slot(l, Fp8FwdSlot::FfAct),
                        fb.ff2_w,
                        fb.s_ff2_w,
                        nullptr,
                        use_opt1a ? ws.attn_o : ws.x_b,
                        GemmEpilogue::Default,
                        stream
                    );
                    if (cfg.attn_res) {
                        __nv_bfloat16* p_dst = r_seg_end
                            ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                            : ws.res_seg_acc;
                        if (use_opt1a) {
                            pending_delta = {
                                true,
                                r_seg_start ? nullptr : ws.res_seg_acc,
                                ws.x_b,
                                nullptr,
                                ws.attn_o,
                                params.bf16(b.ff2_b),
                                (l == cfg.depth - 1) ? nullptr : p_dst,
                            };
                        } else if (debug == nullptr) {
                            pending_delta = {
                                true,
                                r_seg_start ? nullptr : ws.res_seg_acc,
                                ws.x_a,
                                ws.encoded + row_off,
                                ws.x_b,
                                params.bf16(b.ff2_b),
                                p_dst,
                            };
                        } else {
                            kernels::launch_accum_block_delta_bf16(
                                r_seg_start ? nullptr : ws.res_seg_acc,
                                ws.x_a,
                                ws.encoded + row_off,
                                ws.x_b,
                                params.bf16(b.ff2_b),
                                p_dst,
                                bs_ch,
                                W,
                                stream
                            );
                        }
                    } else if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        add_ln_fp8(
                            ws.x_a,
                            ws.x_a,
                            nb.norm_attn_w,
                            nb.norm_attn_b,
                            fp8_fwd_slot(l + 1, Fp8FwdSlot::LnAttn),
                            params.bf16(b.ff2_b)
                        );
                    } else {
                        add_ln_bf16(
                            (debug != nullptr) ? ws.x_a : nullptr,
                            ids.norm_out_w,
                            ids.norm_out_b,
                            ws.encoded + row_off,
                            b.ff2_b
                        );
                    }
                }
            } else {
                auto lin_bf16 = [&](int n_out,
                                    int k_in,
                                    const __nv_bfloat16* x,
                                    int wid,
                                    int bid,
                                    __nv_bfloat16* y,
                                    GemmEpilogue epi) {
                    cublas.linear_bf16(
                        bs_ch,
                        n_out,
                        k_in,
                        x,
                        params.bf16(wid),
                        (bid >= 0) ? params.bf16(bid) : nullptr,
                        y,
                        epi,
                        nullptr,
                        stream
                    );
                };
                lin_bf16(3 * W, W, ws.ln_buf, b.qkv_w, b.qkv_b, ws.qkv, GemmEpilogue::Bias);
                kernels::launch_attn_fwd_qkv_bf16(
                    ws.qkv,
                    ws.attn_o,
                    nullptr,
                    b_ch,
                    kTokenCount,
                    cfg.heads,
                    cfg.head_dim(),
                    stream
                );
                if (cfg.gated_attn) {
                    kernels::launch_g1_attn_gate_fwd_bf16(
                        ws.attn_o,
                        ws.x_a,
                        params.bf16(b.attn_gate_w),
                        params.bf16(b.attn_gate_b),
                        ws.attn_o,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        bs_ch,
                        W,
                        cfg.heads,
                        stream
                    );
                }
                lin_bf16(W, W, ws.attn_o, b.attn_out_w, -1, ws.x_b, GemmEpilogue::Default);
                add_ln_bf16(
                    cfg.attn_res ? (ws.encoded + row_off) : ws.x_a,
                    b.norm_ff_w,
                    b.norm_ff_b,
                    ws.ln_buf,
                    b.attn_out_b
                );
                lin_bf16(F, W, ws.ln_buf, b.ff0_w, b.ff0_b, ff_h1_buf, GemmEpilogue::GeluBias);
                lin_bf16(W, F, ff_h1_buf, b.ff2_w, -1, ws.x_b, GemmEpilogue::Default);
                if (cfg.attn_res) {
                    __nv_bfloat16* p_dst = r_seg_end
                        ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                        : ws.res_seg_acc;
                    if (debug == nullptr) {
                        pending_delta = {
                            true,
                            r_seg_start ? nullptr : ws.res_seg_acc,
                            ws.x_a,
                            ws.encoded + row_off,
                            ws.x_b,
                            params.bf16(b.ff2_b),
                            (l == cfg.depth - 1 && (W == 256 || W == 512)) ? nullptr : p_dst,
                        };
                    } else {
                        kernels::launch_accum_block_delta_bf16(
                            r_seg_start ? nullptr : ws.res_seg_acc,
                            ws.x_a,
                            ws.encoded + row_off,
                            ws.x_b,
                            params.bf16(b.ff2_b),
                            p_dst,
                            bs_ch,
                            W,
                            stream
                        );
                    }
                } else if (l + 1 < cfg.depth) {
                    const auto& nb = ids.blocks[lu + 1U];
                    add_ln_bf16(ws.x_a, nb.norm_attn_w, nb.norm_attn_b, ws.ln_buf, b.ff2_b);
                } else {
                    add_ln_bf16(
                        (debug != nullptr) ? ws.x_a : nullptr,
                        ids.norm_out_w,
                        ids.norm_out_b,
                        ws.encoded + row_off,
                        b.ff2_b
                    );
                }
            }
            if (debug != nullptr) {
                download_bf16_as_f32(
                    cfg.attn_res ? (r_seg_end ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                                              : ws.res_seg_acc)
                                 : ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->block_out[lu],
                    stream
                );
            }
        }
        if (cfg.attn_res) {
            kernels::AttnResPtrs<__nv_bfloat16> final_ptrs{};
            for (int i = 0; i <= num_segs; ++i) {
                final_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)];
            }
            run_attnres_ln(
                final_ptrs,
                num_segs + 1,
                params.bf16(ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                (debug != nullptr) ? ws.x_a : nullptr,
                params.bf16(ids.norm_out_w),
                params.bf16(ids.norm_out_b),
                ws.encoded + row_off
            );
        }
    }
    if (debug != nullptr) {
        download_bf16_as_f32(
            ws.encoded,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->encoded,
            stream
        );
    }
}

}  // namespace hydra3::detail
