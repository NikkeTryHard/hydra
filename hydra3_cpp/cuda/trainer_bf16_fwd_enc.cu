#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/trainer_internal.hpp"

namespace hydra3::detail {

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
    const int enc_chunks = (batch >= 768 && (batch % 32) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    const bool use_ff0_pre_i8 = run_fp8 && (ws.ff0_pre_scratch != nullptr) &&
        (run_mxfp8_fused || (enc_chunks == 1) || (b_ch * 2 <= ws.max_batch()));
    const std::size_t bs_f_elems = static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(F);
    const auto& sc = ws.fp8_scales;
    const int s_qkv_base = cfg.depth * 4 + 5;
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
                    ws.x_pre_in + row_off,
                    ws.x_in_blk[0] + row_off,
                    ws.norm_in_mean + stat_off,
                    ws.norm_in_rstd + stat_off,
                    ws.ln_attn_fp8[0] + row_off,
                    ws.ln_attn_mean[0] + stat_off,
                    ws.ln_attn_rstd[0] + stat_off,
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
            kernels::launch_add_role_ln_fwd_bf16(
                ws.d_branch,
                params.role_table_bf16(),
                params.bf16(ids.norm_in_w),
                params.bf16(ids.norm_in_b),
                ws.x_pre_in + row_off,
                ws.x_in_blk[0] + row_off,
                ws.norm_in_mean + stat_off,
                ws.norm_in_rstd + stat_off,
                b_ch,
                kTokenCount,
                W,
                stream
            );
            if (cfg.attn_res) {
                cuda_check(
                    cudaMemcpyAsync(
                        ws.res_summaries[0] + row_off,
                        ws.x_in_blk[0] + row_off,
                        static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(W) *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ),
                    "attnres train copy b0"
                );
            } else if (run_fp8) {
                kernels::launch_ln_fwd_bf16_to_fp8_e4m3(
                    ws.x_in_blk[0] + row_off,
                    params.bf16(ids.blocks[0].norm_attn_w),
                    params.bf16(ids.blocks[0].norm_attn_b),
                    ws.ln_attn_fp8[0] + row_off,
                    ws.ln_attn_mean[0] + stat_off,
                    ws.ln_attn_rstd[0] + stat_off,
                    sc.inv_scale + 0,
                    sc.amax_cur + 0,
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

        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
            const int r_s = l / r_seglen;
            const bool r_seg_start = (l % r_seglen) == 0;
            const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
            if (cfg.attn_res) {
                kernels::AttnResPtrs<__nv_bfloat16> res_ptrs{};
                for (int i = 0; i <= r_s; ++i) {
                    res_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
                }
                int n_src = r_s + 1;
                if (!r_seg_start) {
                    res_ptrs.ptr[n_src++] = ws.res_partial[lu - 1U] + row_off;
                }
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
                    run_fp8 ? (sc.inv_scale + l * 4 + 0) : nullptr,
                    run_fp8 ? (sc.amax_cur + l * 4 + 0) : nullptr,
                    bs_ch,
                    W,
                    stream
                );
            }
            __nv_bfloat16* qkv_dst = ws.qkv_saved[lu] + qkv_off;
            if (run_fp8) {
                const auto& fb = params.fp8().blocks[lu];
                const int s0 = l * 4;
                if (run_qkv_fp8) {
                    const int s_qkv = s_qkv_base + l;
                    std::uint8_t* qkv_fp8_dst = ws.qkv_fp8[lu] + qkv_off;
                    if (run_mxfp8_fused) {
                        kernels::launch_mxfp8_qkv_fwd_fp8(
                            ws.ln_attn_fp8[lu] + row_off,
                            sc.scale + s0 + 0,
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
                        cublas.linear_fp8_e4m3_to_e4m3(
                            bs_ch,
                            3 * W,
                            W,
                            ws.ln_attn_fp8[lu] + row_off,
                            sc.scale + s0 + 0,
                            fb.qkv_w,
                            fb.s_qkv_w,
                            params.bf16(b.qkv_b),
                            qkv_fp8_dst,
                            sc.inv_scale + s_qkv,
                            (c == enc_chunks - 1) ? reinterpret_cast<float*>(sc.amax_cur + s_qkv)
                                                  : nullptr,
                            GemmEpilogue::Bias,
                            stream
                        );
                    }
                    kernels::launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
                        qkv_fp8_dst,
                        sc.scale + s_qkv,
                        ws.attn_o_fp8[lu] + row_off,
                        ws.attn_lse[lu] + lse_off,
                        sc.inv_scale + s0 + 1,
                        sc.amax_cur + s0 + 1,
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
                        sc.scale + s0 + 0,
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
                            ws.x_in_blk[lu] + row_off,
                            params.bf16(b.attn_gate_w),
                            params.bf16(b.attn_gate_b),
                            nullptr,
                            ws.attn_gate_probs[lu] + gate_off,
                            ws.attn_o_fp8[lu] + row_off,
                            sc.inv_scale + s0 + 1,
                            sc.amax_cur + s0 + 1,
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
                }
                if (run_mxfp8_fused) {
                    kernels::launch_mxfp8_attn_o_fwd_add_ln_fp8(
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + s0 + 1,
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
                        sc.inv_scale + s0 + 2,
                        sc.amax_cur + s0 + 2,
                        bs_ch,
                        stream
                    );
                    kernels::launch_mxfp8_ff0_fwd_gelu_fp8(
                        ws.ln_ff_fp8[lu] + row_off,
                        sc.scale + s0 + 2,
                        fb.ff0_w,
                        fb.s_ff0_w,
                        params.bf16(b.ff0_b),
                        ws.ff0_act_fp8[lu] + ff_off,
                        ws.ff0_pre_i8[lu] + ff_off,
                        sc.inv_scale + s0 + 3,
                        sc.amax_cur + s0 + 3,
                        bs_ch,
                        F,
                        stream
                    );
                } else {
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        W,
                        W,
                        ws.attn_o_fp8[lu] + row_off,
                        sc.scale + s0 + 1,
                        fb.attn_out_w,
                        fb.s_attn_out_w,
                        nullptr,
                        ws.d_branch,
                        GemmEpilogue::Default,
                        stream
                    );
                    kernels::launch_add_ln_fwd_bf16_to_fp8_e4m3(
                        ws.x_in_blk[lu] + row_off,
                        ws.d_branch,
                        ws.x_mid_blk[lu] + row_off,
                        params.bf16(b.norm_ff_w),
                        params.bf16(b.norm_ff_b),
                        ws.ln_ff_fp8[lu] + row_off,
                        ws.ln_ff_mean[lu] + stat_off,
                        ws.ln_ff_rstd[lu] + stat_off,
                        sc.inv_scale + s0 + 2,
                        sc.amax_cur + s0 + 2,
                        bs_ch,
                        W,
                        stream,
                        params.bf16(b.attn_out_b)
                    );
                    __nv_bfloat16* ff0_pre_dst = use_ff0_pre_i8
                        ? ((enc_chunks == 1) ? ws.buf_3d_a : ws.ff0_pre_scratch)
                        : (ws.ff0_pre[lu] + ff_off);
                    cublas.linear_fp8_e4m3(
                        bs_ch,
                        F,
                        W,
                        ws.ln_ff_fp8[lu] + row_off,
                        sc.scale + s0 + 2,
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
                        sc.inv_scale + s0 + 3,
                        sc.amax_cur + s0 + 3,
                        bs_f_elems,
                        stream,
                        use_ff0_pre_i8 ? (ws.ff0_pre_i8[lu] + ff_off) : nullptr
                    );
                }
                if (run_mxfp8_fused && F == 384) {
                    if (l + 1 < cfg.depth) {
                        const auto& nb = ids.blocks[lu + 1U];
                        kernels::launch_mxfp8_ff2_fwd_add_ln_fp8(
                            ws.ff0_act_fp8[lu] + ff_off,
                            sc.scale + s0 + 3,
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
                            sc.inv_scale + (l + 1) * 4 + 0,
                            sc.amax_cur + (l + 1) * 4 + 0,
                            bs_ch,
                            stream
                        );
                    } else {
                        kernels::launch_mxfp8_ff2_fwd_add_ln_bf16(
                            ws.ff0_act_fp8[lu] + ff_off,
                            sc.scale + s0 + 3,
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
                        sc.scale + s0 + 3,
                        fb.ff2_w,
                        fb.s_ff2_w,
                        nullptr,
                        ws.d_branch,
                        GemmEpilogue::Default,
                        stream
                    );
                    if (cfg.attn_res) {
                        kernels::launch_accum_block_delta_bf16(
                            r_seg_start ? nullptr : (ws.res_partial[lu - 1U] + row_off),
                            ws.x_in_blk[lu] + row_off,
                            ws.x_mid_blk[lu] + row_off,
                            ws.d_branch,
                            params.bf16(b.ff2_b),
                            ws.res_partial[lu] + row_off,
                            bs_ch,
                            W,
                            stream
                        );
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
                            sc.inv_scale + (l + 1) * 4 + 0,
                            sc.amax_cur + (l + 1) * 4 + 0,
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
                    kernels::launch_accum_block_delta_bf16(
                        r_seg_start ? nullptr : (ws.res_partial[lu - 1U] + row_off),
                        ws.x_in_blk[lu] + row_off,
                        ws.x_mid_blk[lu] + row_off,
                        ws.d_branch,
                        params.bf16(b.ff2_b),
                        ws.res_partial[lu] + row_off,
                        bs_ch,
                        W,
                        stream
                    );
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
            (void)r_seg_end;
        }
        if (cfg.attn_res) {
            kernels::AttnResPtrs<__nv_bfloat16> final_ptrs{};
            for (int i = 0; i <= num_segs; ++i) {
                final_ptrs.ptr[i] = ws.res_summaries[static_cast<std::size_t>(i)] + row_off;
            }
            kernels::launch_block_attnres_fwd_ln_bf16(
                final_ptrs,
                num_segs + 1,
                params.bf16(ids.attn_res_q) +
                    static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
                ws.x_final + row_off,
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

}  // namespace hydra3::detail
