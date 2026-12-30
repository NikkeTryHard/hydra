#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/model_debug.hpp"
#include "detail/trainer_internal.hpp"
#include "hydra3/kernels/nvfp4_opp.cuh"
#include "hydra3/model.hpp"

namespace hydra3 {

namespace detail {

void forward_bf16_model_post_encoder(
    CublasLtContext& cublas,
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    bool run_fp8,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream,
    ForwardDebugCapture* debug
) {
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const auto& sc = ws.fp8_scales;

    // 3. Critic head. It only runs when the caller asks for values.
    if (out_values_f32 != nullptr) {
        detail::forward_bf16_critic(
            cublas,
            params,
            ws.encoded,
            ws.critic_ln,
            nullptr,
            nullptr,
            nullptr,
            ws.critic_h1,
            out_values_f32,
            batch,
            false,
            stream
        );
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
        const int s_tile = fp8_tile_slot(cfg.depth);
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
            cublas.linear_fp8_e4m3(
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
        kernels::launch_fp8_update_delayed_scales(ws.fp8_scales, stream);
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
        cublas.linear_bf16(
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
    cublas.linear_bf16(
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
    cublas.linear_bf16(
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

    const std::size_t cand_w = static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
    cublas.linear_bf16(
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
        detail::download_bf16_as_f32(ws.pub_out, cand_w, debug->public_out, stream);
    }

    const __nv_bfloat16* rep = ws.pub_out;
    if (is_edit) {
        cublas.linear_bf16(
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
        cublas.linear_bf16(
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
        cublas.linear_bf16(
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
            detail::download_bf16_as_f32(ws.priv_out, cand_w, debug->private_out, stream);
            detail::download_bf16_as_f32(ws.fuse_out, cand_w, debug->fused_out, stream);
        }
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
    cublas.linear_bf16(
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

}  // namespace detail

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
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool run_fp8 = use_fp8_ && ((W % 16) == 0) && ((batch % 16) == 0) && ((F % 16) == 0);

    detail::forward_bf16_model_encoder(
        cublas_,
        params,
        ws,
        tokens_bf16,
        batch,
        run_fp8,
        stream,
        debug
    );
    detail::forward_bf16_model_post_encoder(
        cublas_,
        params,
        ws,
        tokens_bf16,
        desc_i8,
        offsets,
        legal_count,
        batch,
        cand_rows,
        run_fp8,
        out_logits_f32,
        out_values_f32,
        stream,
        debug
    );
}

}  // namespace hydra3
