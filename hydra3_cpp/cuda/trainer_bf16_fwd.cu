#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/trainer.hpp"

namespace hydra3 {

void PolicyTrainer::forward_bf16_impl(
    const PolicyParams& params,
    PolicyTrainWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    int batch,
    int cand_rows,
    const PpoConfig& ppo_cfg,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyTrainer::forward_bf16_impl exceeds workspace");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int tile_cols = is_edit ? (3 * W) : (2 * W);

    // 1. Forward pass with full activation caching. Large batches split into two
    //    L2-resident chunks so layer scratch stays inside the 48 MiB L2 cache.
    const bool run_fp8 = use_fp8_ && (W == 128) && ((batch % 16) == 0) && ((F % 16) == 0);
    if (run_fp8 && ws.fp8_grad_a == nullptr) {
        throw std::runtime_error("PolicyTrainWorkspace was constructed without enable_fp8=true");
    }
    const int enc_chunks = (batch >= 768 && (batch % 32) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    const bool run_qkv_fp8 = run_fp8 && (cfg.heads == 4) && (cfg.head_dim() == 32);
    const bool run_mxfp8_fused = run_qkv_fp8 && (W == 128) && (F > 0) && ((F % 128) == 0) &&
        kernels::mxfp8_fused_gemm_available();
    const bool use_ff0_pre_i8 = run_fp8 &&
        (run_mxfp8_fused || ((ws.ff0_pre_scratch != nullptr) && (b_ch * 2 <= ws.max_batch())));
    const std::size_t bs_f_elems = static_cast<std::size_t>(bs_ch) * static_cast<std::size_t>(F);
    const auto& sc = ws.fp8_scales;
    const int s_qkv_base = cfg.depth * 4 + 5;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);
        const std::size_t stat_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch);
        const std::size_t qkv_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(3 * W);
        const std::size_t ff_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(F);
        const std::size_t lse_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(b_ch) *
            static_cast<std::size_t>(cfg.heads * kTokenCount);

        const bool use_fused_embed = (W == 128) && (cfg.depth > 0) &&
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
            cublas_.linear_bf16(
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
            if (run_fp8) {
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
                        cublas_.linear_fp8_e4m3_to_e4m3(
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
                    cublas_.linear_fp8_e4m3(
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
                    cublas_.linear_fp8_e4m3(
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
                    __nv_bfloat16* ff0_pre_dst =
                        use_ff0_pre_i8 ? ws.ff0_pre_scratch : (ws.ff0_pre[lu] + ff_off);
                    cublas_.linear_fp8_e4m3(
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
                    cublas_.linear_fp8_e4m3(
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
                    if (l + 1 < cfg.depth) {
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
                cublas_.linear_bf16(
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
                cublas_.linear_bf16(
                    bs_ch,
                    W,
                    W,
                    ws.attn_o[lu] + row_off,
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
                cublas_.linear_bf16(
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
                cublas_.linear_bf16(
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
                if (l + 1 < cfg.depth) {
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
    }

    // Critic forward (always run in PPO mode; skip or zero in BC mode)
    if (!ppo_cfg.bc_mode) {
        if (W == 128) {
            kernels::launch_critic_fwd_bf16(
                {ws.encoded,
                 params.bf16(ids.critic_ln_w),
                 params.bf16(ids.critic_ln_b),
                 params.bf16(ids.critic1_w),
                 params.bf16(ids.critic1_b),
                 params.bf16(ids.critic3_w),
                 params.bf16(ids.critic3_b),
                 ws.critic_ln,
                 ws.critic_mean,
                 ws.critic_rstd,
                 ws.critic_h1_pre,
                 ws.critic_h1,
                 ws.values_f32,
                 kMatchToken,
                 kSelfSeatToken},
                batch,
                true,
                stream
            );
        } else {
            kernels::launch_gather_pair_ln_fwd_bf16(
                ws.encoded,
                params.bf16(ids.critic_ln_w),
                params.bf16(ids.critic_ln_b),
                ws.critic_ln,
                ws.critic_mean,
                ws.critic_rstd,
                batch,
                kTokenCount,
                kMatchToken,
                kSelfSeatToken,
                W,
                stream
            );
            cublas_.linear_bf16(
                batch,
                W,
                2 * W,
                ws.critic_ln,
                params.bf16(ids.critic1_w),
                params.bf16(ids.critic1_b),
                ws.critic_h1,
                GemmEpilogue::GeluAuxBias,
                ws.critic_h1_pre,
                stream
            );
            kernels::launch_dot1_bias_bf16(
                ws.critic_h1,
                params.bf16(ids.critic3_w),
                params.bf16(ids.critic3_b),
                ws.values_f32,
                batch,
                W,
                stream
            );
        }
    }

    // Scorer forward. The tiles_in, seats_in, and global_in buffers live in ws.d_res;
    // tile_all, seat_proj, and global_term live in ws.tile_all_buf.
    const std::size_t tiles_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(W);
    const std::size_t seats_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kSeatTokens) * static_cast<std::size_t>(W);
    __nv_bfloat16* tiles_in = ws.d_res;
    __nv_bfloat16* seats_in = tiles_in + tiles_elems;
    __nv_bfloat16* global_in = seats_in + seats_elems;

    const std::size_t tile_all_elems = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTileFaces) * static_cast<std::size_t>(tile_cols);
    __nv_bfloat16* tile_all = ws.tile_all_buf;
    __nv_bfloat16* seat_proj = tile_all + tile_all_elems;
    __nv_bfloat16* global_term = seat_proj + seats_elems;

    const auto& pk = params.packed_bf16();
    const int s_tile = cfg.depth * 4;
    if (run_fp8) {
        kernels::launch_extract_tiles_fp8_and_seats_bf16(
            ws.encoded,
            ws.tiles_in_fp8,
            seats_in,
            sc.inv_scale + s_tile,
            sc.amax_cur + s_tile,
            batch,
            W,
            stream,
            global_in
        );
        if (run_mxfp8_fused && (tile_cols % 128) == 0) {
            kernels::launch_mxfp8_k128_fwd_bf16(
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                tile_all,
                batch * kTileFaces,
                tile_cols,
                stream
            );
        } else {
            cublas_.linear_fp8_e4m3(
                batch * kTileFaces,
                tile_cols,
                W,
                ws.tiles_in_fp8,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                nullptr,
                tile_all,
                GemmEpilogue::Default,
                stream
            );
        }
    } else {
        kernels::launch_extract_tiles_and_seats_bf16(
            ws.encoded,
            tiles_in,
            seats_in,
            batch,
            W,
            stream
        );
        kernels::launch_gather_pair_bf16(
            ws.encoded,
            global_in,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_bf16(
            batch * kTileFaces,
            tile_cols,
            W,
            tiles_in,
            pk.w_tile_all,
            nullptr,
            tile_all,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
    }
    cublas_.linear_bf16(
        batch * kSeatTokens,
        W,
        W,
        seats_in,
        pk.w_seat,
        nullptr,
        seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch,
        W,
        2 * W,
        global_in,
        pk.w_global,
        params.bf16(ids.desc_p0_b),
        global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::launch_fused_desc_edit_fwd_bf16(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        pk.kind_table,
        seat_proj,
        pk.null_seat_proj,
        tile_all,
        pk.null_prim,
        global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        ws.desc_pre,
        ws.desc_hid,
        ws.delta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    if (is_edit && W == 128) {
        kernels::launch_scorer_edit_mlp_fwd_bf16(
            {ws.desc_hid,
             ws.delta_hid,
             params.bf16(ids.desc_p2_w),
             params.bf16(ids.desc_p2_b),
             params.bf16(ids.edit2_w),
             params.bf16(ids.fuse_ln_w),
             params.bf16(ids.fuse_ln_b),
             params.bf16(ids.fuse1_w),
             params.bf16(ids.fuse1_b),
             params.bf16(ids.fuse3_w),
             params.bf16(ids.fuse3_b),
             params.bf16(ids.score_ln_w),
             params.bf16(ids.score_ln_b),
             params.bf16(ids.score1_w),
             params.bf16(ids.score1_b),
             params.bf16(ids.score3_w),
             params.bf16(ids.score3_b),
             ws.priv_out,
             ws.pub_out,
             ws.fuse_ln,
             ws.fuse_mean,
             ws.fuse_rstd,
             ws.fuse_h1_pre,
             ws.fuse_h1,
             ws.fuse_out,
             ws.score_ln,
             ws.score_mean,
             ws.score_rstd,
             ws.score_h1_pre,
             ws.score_h1,
             ws.logits_f32},
            cand_rows,
            true,
            stream
        );
    } else {
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.desc_hid,
            params.bf16(ids.desc_p2_w),
            params.bf16(ids.desc_p2_b),
            ws.pub_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        const __nv_bfloat16* rep = ws.pub_out;
        if (is_edit) {
            cublas_.linear_bf16(
                cand_rows,
                W,
                W,
                ws.delta_hid,
                params.bf16(ids.edit2_w),
                nullptr,
                ws.priv_out,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            kernels::launch_cat2_ln_fwd_bf16(
                ws.priv_out,
                ws.pub_out,
                params.bf16(ids.fuse_ln_w),
                params.bf16(ids.fuse_ln_b),
                ws.fuse_ln,
                ws.fuse_mean,
                ws.fuse_rstd,
                cand_rows,
                W,
                stream
            );
            cublas_.linear_bf16(
                cand_rows,
                W,
                2 * W,
                ws.fuse_ln,
                params.bf16(ids.fuse1_w),
                params.bf16(ids.fuse1_b),
                ws.fuse_h1,
                GemmEpilogue::GeluAuxBias,
                ws.fuse_h1_pre,
                stream
            );
            cublas_.linear_bf16(
                cand_rows,
                W,
                W,
                ws.fuse_h1,
                params.bf16(ids.fuse3_w),
                params.bf16(ids.fuse3_b),
                ws.fuse_out,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            rep = ws.fuse_out;
        }
        kernels::launch_ln_fwd_bf16(
            rep,
            params.bf16(ids.score_ln_w),
            params.bf16(ids.score_ln_b),
            ws.score_ln,
            ws.score_mean,
            ws.score_rstd,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.score_ln,
            params.bf16(ids.score1_w),
            params.bf16(ids.score1_b),
            ws.score_h1,
            GemmEpilogue::GeluAuxBias,
            ws.score_h1_pre,
            stream
        );
        kernels::launch_dot1_bias_bf16(
            ws.score_h1,
            params.bf16(ids.score3_w),
            params.bf16(ids.score3_b),
            ws.logits_f32,
            cand_rows,
            W,
            stream
        );
    }

    // 2. PPO or BC loss and output gradients.
    kernels::launch_ppo_or_bc_loss_bwd(
        ws.logits_f32,
        ppo_cfg.bc_mode ? nullptr : ws.values_f32,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        ws.d_logits_f32,
        ws.d_values_f32,
        ws.d_metrics6,
        ws.d_actor_rows,
        batch,
        cand_rows,
        ppo_cfg.bc_mode,
        ppo_cfg.clip,
        ppo_cfg.value_coef,
        ppo_cfg.entropy_coef,
        stream
    );
}

}  // namespace hydra3
