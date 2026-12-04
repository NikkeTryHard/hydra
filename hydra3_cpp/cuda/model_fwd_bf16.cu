#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/model_debug.hpp"
#include "hydra3/model.hpp"

namespace hydra3 {

void PolicyRunner::forward_ragged_bf16(
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream,
    ForwardDebugCapture* debug
) {
    if (batch <= 0) {
        return;
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyRunner::forward_ragged_bf16 exceeds workspace capacity");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);

    // Tile large batches across the four-layer encoder so activations stay
    // resident in the 48 MiB L2 cache with minimal DRAM round trips.
    const bool run_fp8 = use_fp8_ && (W == 128) && ((batch % 16) == 0) && ((F % 16) == 0);
    const int enc_chunks =
        (!run_fp8 && debug == nullptr && batch >= 768 && (batch % 32) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    __nv_bfloat16* ff_h1_buf = (F <= 3 * W) ? ws.qkv : ws.ff_h1;
    const auto& sc = ws.fp8_scales;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);

        // 1. Token embedding, role bias, norm_in, and Layer-0 norm_attn.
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
                detail::download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->x_in,
                    stream
                );
                debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
            }
        } else {
            cublas_.linear_bf16(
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
                detail::download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->x_in,
                    stream
                );
                debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
            }

            // 2. Encoder residual blocks: pre-norm attention and a pre-norm FFN with a
            //    fused residual add and LayerNorm.
            if (run_fp8) {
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
            (cfg.heads == 4) && (cfg.head_dim() == 32) && kernels::mxfp8_fused_gemm_available();
        const int s_qkv_base = cfg.depth * 4 + 5;
        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& b = ids.blocks[lu];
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
                    cublas_.linear_fp8_e4m3(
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
                    cublas_.linear_fp8_e4m3(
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
                        ws.x_a,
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
                    cublas_.linear_fp8_e4m3_to_e4m3(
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
                    cublas_.linear_fp8_e4m3(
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
                    if (l + 1 < cfg.depth) {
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
                cublas_.linear_bf16(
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
                cublas_.linear_bf16(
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
                    ws.x_a,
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
                cublas_.linear_bf16(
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
                cublas_.linear_bf16(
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
                if (l + 1 < cfg.depth) {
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
                detail::download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->block_out[static_cast<std::size_t>(l)],
                    stream
                );
            }
        }
    }
    if (debug != nullptr) {
        detail::download_bf16_as_f32(
            ws.encoded,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->encoded,
            stream
        );
    }

    // 3. Critic head. It only runs when the caller asks for values.
    if (out_values_f32 != nullptr) {
        if (W == 128) {
            kernels::CriticFwdParams cp{};
            cp.encoded = ws.encoded;
            cp.critic_ln_w = params.bf16(ids.critic_ln_w);
            cp.critic_ln_b = params.bf16(ids.critic_ln_b);
            cp.critic1_w = params.bf16(ids.critic1_w);
            cp.critic1_b = params.bf16(ids.critic1_b);
            cp.critic3_w = params.bf16(ids.critic3_w);
            cp.critic3_b = params.bf16(ids.critic3_b);
            cp.values_f32 = out_values_f32;
            cp.idx0 = kMatchToken;
            cp.idx1 = kSelfSeatToken;
            kernels::launch_critic_fwd_bf16(cp, batch, false, stream);
        } else {
            kernels::launch_gather_pair_ln_fwd_bf16(
                ws.encoded,
                params.bf16(ids.critic_ln_w),
                params.bf16(ids.critic_ln_b),
                ws.critic_ln,
                nullptr,
                nullptr,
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
                GemmEpilogue::GeluBias,
                nullptr,
                stream
            );
            kernels::launch_dot1_bias_bf16(
                ws.critic_h1,
                params.bf16(ids.critic3_w),
                params.bf16(ids.critic3_b),
                out_values_f32,
                batch,
                W,
                stream
            );
        }
    }

    if (cand_rows <= 0 || out_logits_f32 == nullptr) {
        if (run_fp8) {
            kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
        }
        return;
    }

    // 4. Factored descriptor and sparse private edit scorer.
    const auto& pk = params.packed_bf16();
    const int tile_cols = is_edit ? (3 * W) : (2 * W);
    if (run_fp8) {
        const int s_tile = cfg.depth * 4;
        kernels::launch_extract_tiles_fp8_and_seats_bf16(
            ws.encoded,
            ws.fp8_a,
            ws.seats_in,
            sc.inv_scale + s_tile,
            sc.amax_cur + s_tile,
            batch,
            W,
            stream,
            ws.global_in
        );
        if (W == 128 && (F > 0) && ((F % 128) == 0) && (cfg.heads == 4) && (cfg.head_dim() == 32) &&
            (tile_cols % 128) == 0 && kernels::mxfp8_fused_gemm_available()) {
            kernels::launch_mxfp8_k128_fwd_bf16(
                ws.fp8_a,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                ws.tile_all,
                batch * kTileFaces,
                tile_cols,
                stream
            );
        } else {
            cublas_.linear_fp8_e4m3(
                batch * kTileFaces,
                tile_cols,
                W,
                ws.fp8_a,
                sc.scale + s_tile,
                params.fp8().w_tile_all,
                params.fp8().s_w_tile_all,
                nullptr,
                ws.tile_all,
                GemmEpilogue::Default,
                stream
            );
        }
    } else {
        kernels::launch_extract_tiles_and_seats_bf16(
            ws.encoded,
            ws.tiles_in,
            ws.seats_in,
            batch,
            W,
            stream
        );
        kernels::launch_gather_pair_bf16(
            ws.encoded,
            ws.global_in,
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
            ws.tiles_in,
            pk.w_tile_all,
            nullptr,
            ws.tile_all,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
    }
    cublas_.linear_bf16(
        batch * kSeatTokens,
        W,
        W,
        ws.seats_in,
        pk.w_seat,
        nullptr,
        ws.seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch,
        W,
        2 * W,
        ws.global_in,
        pk.w_global,
        params.bf16(ids.desc_p0_b),
        ws.global_term,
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
        ws.seat_proj,
        pk.null_seat_proj,
        ws.tile_all,
        pk.null_prim,
        ws.global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        nullptr,
        ws.desc_hid,
        ws.delta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    if (is_edit && W == 128 && debug == nullptr) {
        if (run_fp8) {
            kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
        }
        kernels::ScorerEditMlpFwdParams sp{};
        sp.desc_hid = ws.desc_hid;
        sp.delta_hid = ws.delta_hid;
        sp.desc_p2_w = params.bf16(ids.desc_p2_w);
        sp.desc_p2_b = params.bf16(ids.desc_p2_b);
        sp.edit2_w = params.bf16(ids.edit2_w);
        sp.fuse_ln_w = params.bf16(ids.fuse_ln_w);
        sp.fuse_ln_b = params.bf16(ids.fuse_ln_b);
        sp.fuse1_w = params.bf16(ids.fuse1_w);
        sp.fuse1_b = params.bf16(ids.fuse1_b);
        sp.fuse3_w = params.bf16(ids.fuse3_w);
        sp.fuse3_b = params.bf16(ids.fuse3_b);
        sp.score_ln_w = params.bf16(ids.score_ln_w);
        sp.score_ln_b = params.bf16(ids.score_ln_b);
        sp.score1_w = params.bf16(ids.score1_w);
        sp.score1_b = params.bf16(ids.score1_b);
        sp.score3_w = params.bf16(ids.score3_w);
        sp.score3_b = params.bf16(ids.score3_b);
        sp.logits_f32 = out_logits_f32;
        kernels::launch_scorer_edit_mlp_fwd_bf16(sp, cand_rows, false, stream);
        return;
    }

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
    if (debug != nullptr) {
        detail::download_bf16_as_f32(
            ws.pub_out,
            static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
            debug->public_out,
            stream
        );
    }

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
            nullptr,
            nullptr,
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
            GemmEpilogue::GeluBias,
            nullptr,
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
        if (debug != nullptr) {
            detail::download_bf16_as_f32(
                ws.priv_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->private_out,
                stream
            );
            detail::download_bf16_as_f32(
                ws.fuse_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->fused_out,
                stream
            );
        }
    }
    if (run_fp8) {
        kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
    }

    // 5. Score head, producing FP32 ragged logits.
    kernels::launch_ln_fwd_bf16(
        rep,
        params.bf16(ids.score_ln_w),
        params.bf16(ids.score_ln_b),
        ws.score_ln,
        nullptr,
        nullptr,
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
        GemmEpilogue::GeluBias,
        nullptr,
        stream
    );
    kernels::launch_dot1_bias_bf16(
        ws.score_h1,
        params.bf16(ids.score3_w),
        params.bf16(ids.score3_b),
        out_logits_f32,
        cand_rows,
        W,
        stream
    );
}

}  // namespace hydra3
