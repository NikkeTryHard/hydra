#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_fwd_event_gru(V72FwdContext& ctx) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& in = ctx.in;
    const auto& cfg = ctx.cfg;
    const int B = ctx.B;
    const int R = ctx.R;
    const int W = ctx.W;
    const bool use_sm120 = ctx.use_sm120;
    const bool use_gh200 = ctx.use_gh200;
    const bool save_bwd = ctx.save_bwd;
    cudaStream_t stream = ctx.stream;
    const Bf16*& eg_proj_base = ctx.eg_proj_base;
    eg_proj_base = nullptr;
    // 1. Optional Event-GRU at full batch B (keeps recurrence SMs saturated; output [B*39, W] is
    //    contiguous by batch so downstream backbone chunks read direct slices with zero copy).
    if (cfg.enable_event_gru && in.events_u32 != nullptr && in.event_lens != nullptr &&
        in.event_seq_len > 0) {
        const int max_ev = cfg.effective_max_events();
        if (in.event_seq_len > max_ev) {
            throw std::invalid_argument(
                "v72_model_forward: event_seq_len exceeds cfg.effective_max_events()"
            );
        }
        EventGruConfig
            ecfg{B, in.event_seq_len, cfg.event_dim, cfg.event_conv_k, false, in.event_stride};
        const EventGruWorkspace eg_ws =
            bind_event_gru_workspace(ws.eg_ws_buf, ecfg, !ws.inference_only);
        EventGruFwdViews efv{};
        efv.events_u32 = in.events_u32;
        efv.event_lens = in.event_lens;
        efv.out_tokens_2d = ws.eg_tokens_2d_f32;
        efv.cache_x0 = save_bwd ? ws.eg_cache_x0 : nullptr;
        efv.cache_c1 = save_bwd ? ws.eg_cache_c1 : nullptr;
        efv.cache_c2 = save_bwd ? ws.eg_cache_c2 : nullptr;
        efv.cache_h = save_bwd ? ws.eg_cache_h : nullptr;
        efv.cache_gates = save_bwd ? ws.eg_cache_gates : nullptr;
        if (use_sm120) {
            sm120::launch_v72_event_gru_fwd_sm120(
                ws.cublas,
                ecfg,
                make_eg_weights(params),
                efv,
                eg_ws,
                stream
            );
        } else if (use_gh200) {
            gh200::launch_v72_event_gru_fwd_gh200(
                ws.cublas,
                ecfg,
                make_eg_weights(params),
                efv,
                eg_ws,
                stream
            );
            ws.last_fwd_used_gh200_eg_bf16 = true;
        } else {
            launch_v72_event_gru_fwd(ws.cublas, ecfg, make_eg_weights(params), efv, eg_ws, stream);
        }
        if (!(use_gh200 &&
              gh200::try_launch_v72_f32_to_bf16_gh200(
                  ws.eg_tokens_2d_f32,
                  ws.eg_tokens_2d_bf16,
                  static_cast<Sz>(R) * static_cast<Sz>(2 * cfg.event_dim),
                  stream
              ))) {
            launch_v72_f32_to_bf16(
                ws.eg_tokens_2d_f32,
                ws.eg_tokens_2d_bf16,
                static_cast<Sz>(R) * static_cast<Sz>(2 * cfg.event_dim),
                stream
            );
        }
        detail::gemm_fwd_bf16(
            ws,
            R,
            W,
            2 * cfg.event_dim,
            ws.eg_tokens_2d_bf16,
            params.bf16.eg_w_out_proj,
            ws.eg_proj_bf16
        );
        eg_proj_base = ws.eg_proj_bf16;
    }
}

void v72_fwd_stem_norm(
    V72FwdContext& ctx,
    int b0,
    int bc,
    const Bf16* stem_sp_c,
    const Bf16* ext_proj_c
) {
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const auto& cfg = ctx.cfg;
    const int S = ctx.S;
    const int W = ctx.W;
    const int rc = bc * S;
    const Sz wu = ctx.wu;
    const Sz rw_elems = static_cast<Sz>(rc) * wu;
    const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
    const bool save_bwd = ctx.save_bwd;
    const bool use_gh200 = ctx.use_gh200;
    const Sz ar0 = save_bwd ? r0 : 0U;
    const Bf16* eg_proj_c = (ctx.eg_proj_base != nullptr) ? (ctx.eg_proj_base + r0 * wu) : nullptr;
    Bf16* stem_pre_c = ws.stem_pre + ar0 * wu;
    float* stem_rstd_c = save_bwd ? (ws.stem_rstd + r0) : nullptr;
    cudaStream_t stream = ctx.stream;
    if (!(use_gh200 &&
          gh200::try_launch_v72_stem_fuse_rmsnorm_fwd_gh200(
              {bc, S, W, cfg.rms_eps},
              {stem_sp_c,
               eg_proj_c,
               params.bf16.pos_emb,
               params.bf16.gamma_stem,
               save_bwd ? stem_pre_c : nullptr,
               ws.res_hist[0] + ar0 * wu,
               stem_rstd_c,
               ext_proj_c},
              stream
          ))) {
        launch_v72_stem_fuse_add(
            {bc, S, W},
            {stem_sp_c, eg_proj_c, params.bf16.pos_emb, stem_pre_c},
            stream
        );
        if (ext_proj_c != nullptr) {
            launch_v72_bf16_add(stem_pre_c, ext_proj_c, stem_pre_c, rw_elems, stream);
        }
        launch_v72_rmsnorm_fwd(
            {rc, W, cfg.rms_eps},
            {stem_pre_c, params.bf16.gamma_stem, ws.res_hist[0] + ar0 * wu, stem_rstd_c},
            stream
        );
    }
}

}  // namespace hydra3::v72
