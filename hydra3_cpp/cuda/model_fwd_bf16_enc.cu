#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/model_debug.hpp"
#include "detail/trainer_internal.hpp"

namespace hydra3::detail {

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
    const int enc_chunks =
        (!run_fp8 && debug == nullptr && batch >= 768 && (batch % 32) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    __nv_bfloat16* ff_h1_buf = (F <= 3 * W) ? ws.qkv : ws.ff_h1;
    const auto& sc = ws.fp8_scales;
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);

        // 1. Token embedding, role bias, norm_in, and (when !attn_res) Layer-0 norm_attn.
        const bool use_fused_embed = (W == 128) && !cfg.attn_res && (cfg.depth > 0) &&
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
                    sc.inv_scale + 0,
                    sc.amax_cur + 0,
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
            if (debug != nullptr) {
                download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->x_in,
                    stream
                );
                debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
            }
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
            kernels::launch_add_role_ln_fwd_bf16(
                ws.x_b,
                params.role_table_bf16(),
                params.bf16(ids.norm_in_w),
                params.bf16(ids.norm_in_b),
                nullptr,
                ws.x_a,
                nullptr,
                nullptr,
                b_ch,
                kTokenCount,
                W,
                stream
            );
            if (debug != nullptr) {
                download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->x_in,
                    stream
                );
                debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
            }

            if (cfg.attn_res) {
                cuda_check(
                    cudaMemcpyAsync(
                        ws.res_summaries[0],
                        ws.x_a,
                        static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(W) *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ),
                    "attnres copy b0"
                );
            } else if (run_fp8) {
                kernels::launch_ln_fwd_bf16_to_fp8_e4m3(
                    ws.x_a,
                    params.bf16(ids.blocks[0].norm_attn_w),
                    params.bf16(ids.blocks[0].norm_attn_b),
                    ws.fp8_a,
                    nullptr,
                    nullptr,
                    sc.inv_scale + 0,
                    sc.amax_cur + 0,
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

        const bool run_mxfp8_fused = run_fp8 && (W == 128) && (F > 0) && ((F % 128) == 0) &&
            (cfg.heads == 4) && (cfg.head_dim() == 32) && !cfg.gated_attn && !cfg.attn_res &&
            kernels::mxfp8_fused_gemm_available();
        const int s_qkv_base = cfg.depth * 4 + 5;
        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
            if (cfg.attn_res) {
                kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)];
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src++] = ws.res_seg_acc;
                }
                kernels::launch_block_attnres_fwd_ln_bf16(
                    res_ptrs,
                    n_src,
                    params.bf16(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                    ws.x_a,
                    nullptr,
                    nullptr,
                    params.bf16(b.norm_attn_w),
                    params.bf16(b.norm_attn_b),
                    run_fp8 ? nullptr : ws.ln_buf,
                    run_fp8 ? ws.fp8_a : nullptr,
                    nullptr,
                    nullptr,
                    run_fp8 ? (sc.inv_scale + l * 4 + 0) : nullptr,
                    run_fp8 ? (sc.amax_cur + l * 4 + 0) : nullptr,
                    bs_ch,
                    W,
                    stream
                );
            }
            if (run_fp8) {
                const auto& fb = params.fp8().blocks[lu];
                const int s0 = l * 4;
                auto* ff_act_fp8 = reinterpret_cast<std::uint8_t*>(ff_h1_buf);
                if (run_mxfp8_fused) {
                    const int s_qkv = s_qkv_base + l;
                    auto* qkv_fp8_buf = reinterpret_cast<std::uint8_t*>(ws.qkv);
                    auto* attn_o_fp8_buf = reinterpret_cast<std::uint8_t*>(ws.attn_o);
                    kernels::launch_mxfp8_qkv_fwd_fp8(
                        ws.fp8_a,
                        sc.scale + s0 + 0,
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
                        sc.inv_scale + s0 + 1,
                        sc.amax_cur + s0 + 1,
                        b_ch,
                        kTokenCount,
                        cfg.heads,
                        cfg.head_dim(),
                        stream
                    );
                    kernels::launch_mxfp8_attn_o_fwd_add_ln_fp8(
                        attn_o_fp8_buf,
                        sc.scale + s0 + 1,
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
                        sc.inv_scale + s0 + 2,
                        sc.amax_cur + s0 + 2,
                        bs_ch,
                        stream
                    );
                    kernels::launch_mxfp8_ff0_fwd_gelu_fp8(
                        ws.fp8_a,
                        sc.scale + s0 + 2,
                        fb.ff0_w,
                        fb.s_ff0_w,
                        params.bf16(b.ff0_b),
                        ff_act_fp8,
                        nullptr,
                        sc.inv_scale + s0 + 3,
                        sc.amax_cur + s0 + 3,
                        bs_ch,
                        F,
                        stream
                    );
                } else {
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        3 * W,
                        W,
                        ws.fp8_a,
                        sc.scale + s0 + 0,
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
                            sc.inv_scale + s0 + 1,
                            sc.amax_cur + s0 + 1,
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
                            sc.inv_scale + s0 + 1,
                            sc.amax_cur + s0 + 1,
                            b_ch,
                            kTokenCount,
                            cfg.heads,
                            cfg.head_dim(),
                            stream,
                            params.bf16(b.qkv_b)
                        );
                    }
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        W,
                        ws.fp8_a,
                        sc.scale + s0 + 1,
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        nullptr,
                        ws.x_b,
                        GemmEpilogue::Default,
                        stream
                    );
                    kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                        ws.x_a,
                        ws.x_b,
                        cfg.attn_res ? (ws.encoded + row_off) : ws.x_a,
                        params.bf16(b.norm_ff_w),
                        params.bf16(b.norm_ff_b),
                        ws.fp8_a,
                        nullptr,
                        nullptr,
                        sc.inv_scale + s0 + 2,
                        sc.amax_cur + s0 + 2,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.attn_out_b)
                    );
                    cublas.linear_fp8_e4m3_to_e4m3(
                        bs_ch,
                        F,
                        W,
                        ws.fp8_a,
                        sc.scale + s0 + 2,
                        fb.ff0_w,
                        fb.s_ff0_w,
                        params.bf16(b.ff0_b),
                        ff_act_fp8,
                        sc.inv_scale + s0 + 3,
                        reinterpret_cast<float*>(sc.amax_cur + s0 + 3),
                        GemmEpilogue::GeluBias,
                        stream
                    );
                }
                if (run_mxfp8_fused && F == 384) {
                    if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_mxfp8_ff2_fwd_add_ln_fp8(
                            ff_act_fp8,
                            sc.scale + s0 + 3,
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
                            sc.inv_scale + (l + 1) * 4 + 0,
                            sc.amax_cur + (l + 1) * 4 + 0,
                            bs_ch,
                            stream
                        );
                    } else {
                        kernels::launch_mxfp8_ff2_fwd_add_ln_bf16(
                            ff_act_fp8,
                            sc.scale + s0 + 3,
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
                        sc.scale + s0 + 3,
                        fb.ff2_w,
                        fb.s_ff2_w,
                        nullptr,
                        ws.x_b,
                        GemmEpilogue::Default,
                        stream
                    );
                    if (cfg.attn_res) {
                        __nv_bfloat16* p_dst = r_seg_end
                            ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                            : ws.res_seg_acc;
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
                    } else if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                            ws.x_a,
                            ws.x_b,
                            ws.x_a,
                            params.bf16(nb.norm_attn_w),
                            params.bf16(nb.norm_attn_b),
                            ws.fp8_a,
                            nullptr,
                            nullptr,
                            sc.inv_scale + (l + 1) * 4 + 0,
                            sc.amax_cur + (l + 1) * 4 + 0,
                            bs_ch,
                            W,
                            stream,
                            params.bf16(b.ff2_b)
                        );
                    } else {
                        kernels::launch_add_ln_fwd_bf16(
                            ws.x_a,
                            ws.x_b,
                            (debug != nullptr) ? ws.x_a : nullptr,
                            params.bf16(ids.norm_out_w),
                            params.bf16(ids.norm_out_b),
                            ws.encoded + row_off,
                            nullptr,
                            nullptr,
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
                    ws.ln_buf,
                    params.bf16(b.qkv_w),
                    params.bf16(b.qkv_b),
                    ws.qkv,
                    GemmEpilogue::Bias,
                    nullptr,
                    stream
                );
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
                cublas.linear_bf16(
                    bs_ch,
                    W,
                    W,
                    ws.attn_o,
                    params.bf16(b.attn_out_w),
                    nullptr,
                    ws.x_b,
                    GemmEpilogue::Default,
                    nullptr,
                    stream
                );
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_a,
                    ws.x_b,
                    cfg.attn_res ? (ws.encoded + row_off) : ws.x_a,
                    params.bf16(b.norm_ff_w),
                    params.bf16(b.norm_ff_b),
                    ws.ln_buf,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.attn_out_b)
                );
                cublas.linear_bf16(
                    bs_ch,
                    F,
                    W,
                    ws.ln_buf,
                    params.bf16(b.ff0_w),
                    params.bf16(b.ff0_b),
                    ff_h1_buf,
                    GemmEpilogue::GeluBias,
                    nullptr,
                    stream
                );
                cublas.linear_bf16(
                    bs_ch,
                    W,
                    F,
                    ff_h1_buf,
                    params.bf16(b.ff2_w),
                    nullptr,
                    ws.x_b,
                    GemmEpilogue::Default,
                    nullptr,
                    stream
                );
                if (cfg.attn_res) {
                    __nv_bfloat16* p_dst = r_seg_end
                        ? ws.res_summaries[static_cast<std::size_t>(r_s + 1)]
                        : ws.res_seg_acc;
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
                } else if (l + 1 < cfg.depth) {
                    const auto& nb = ids.blocks[lu + 1U];
                    kernels::launch_add_ln_fwd_bf16(
                        ws.x_a,
                        ws.x_b,
                        ws.x_a,
                        params.bf16(nb.norm_attn_w),
                        params.bf16(nb.norm_attn_b),
                        ws.ln_buf,
                        nullptr,
                        nullptr,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.ff2_b)
                    );
                } else {
                    kernels::launch_add_ln_fwd_bf16(
                        ws.x_a,
                        ws.x_b,
                        (debug != nullptr) ? ws.x_a : nullptr,
                        params.bf16(ids.norm_out_w),
                        params.bf16(ids.norm_out_b),
                        ws.encoded + row_off,
                        nullptr,
                        nullptr,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.ff2_b)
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
            kernels::launch_block_attnres_fwd_ln_bf16(
                final_ptrs,
                num_segs + 1,
                params.bf16(ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                (debug != nullptr) ? ws.x_a : nullptr,
                nullptr,
                nullptr,
                params.bf16(ids.norm_out_w),
                params.bf16(ids.norm_out_b),
                ws.encoded + row_off,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream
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
