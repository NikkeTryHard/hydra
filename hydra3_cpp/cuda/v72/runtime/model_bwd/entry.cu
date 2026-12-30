#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_model_backward_and_loss(
    V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    const V72LossTargets& tgt,
    float* d_loss_slots7,
    cudaStream_t stream
) {
    if (ws.inference_only) {
        throw std::logic_error("v72_model_backward_and_loss called on inference_only workspace");
    }
    const auto& cfg = params.cfg;
    const int B = in.batch;
    const int TC = in.total_cands;
    const int S = kV72SeqLen;
    const int R = B * S;
    const int W = cfg.width;
    const Sz wu = static_cast<Sz>(W);
    const int H = cfg.heads;
    const int F = cfg.swiglu_ff;
    const Sz rw_elems = static_cast<Sz>(R) * static_cast<Sz>(W);
    detail::ck_blas(cublasSetStream(ws.cublas, stream), "v72_model_bwd setStream");
    if (stream != ws.active_stream && ws.cublas_ws != nullptr && ws.cublas_ws_bytes > 0U) {
        (void)cublasSetWorkspace(ws.cublas, ws.cublas_ws, ws.cublas_ws_bytes);
    }
    ws.active_stream = stream;

    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool use_gh200 = gh200::v72_use_gh200_opt();
    int cur_dev = 0;
    if (use_gh200) {
        ws.gh200_exec.ensure_bound(
            ws.arena,
            ws.arena_bytes,
            ws.cublas_ws,
            reinterpret_cast<std::uintptr_t>(ws.cublas_lt)
        );
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            cur_dev = 0;
        }
    }
    const bool use_stream_dw =
        use_gh200 && gh200_stream_dw_enabled() && ensure_gh200_dw_stream(ws, cur_dev, stream);
    cudaStream_t dw_stream = use_stream_dw ? ws.gh200_exec.stream_dw : stream;
    V72BwdContext ctx{params, ws, in, tgt, d_loss_slots7, stream, cfg};
    ctx.B = B;
    ctx.TC = TC;
    ctx.S = S;
    ctx.R = R;
    ctx.W = W;
    ctx.H = H;
    ctx.F = F;
    ctx.wu = wu;
    ctx.rw_elems = rw_elems;
    ctx.use_sm120 = use_sm120;
    ctx.use_gh200 = use_gh200;
    ctx.cur_dev = cur_dev;
    ctx.use_stream_dw = use_stream_dw;
    ctx.dw_stream = dw_stream;
    ctx.dw_join_guard.s = use_stream_dw ? dw_stream : nullptr;
    ctx.dw_join_guard.pending = false;
    v72_bwd_heads(ctx);
    v72_bwd_backbone_and_stem(ctx);
}

}  // namespace hydra3::v72
