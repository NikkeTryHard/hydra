#include "bwd_context.cuh"

namespace hydra3::v72 {

void v72_bwd_run_or_capture_graph(
    V72BwdContext& ctx,
    const V72Gh200ChunkGraphKey& gkey,
    int warmup_target,
    bool multi_subchunk,
    int b0,
    int bc
) {
    auto& ws = ctx.ws;
    cudaStream_t stream = ctx.stream;
    const bool allow_gh200_graph = ctx.bb.allow_gh200_graph;
    const int S = ctx.S;
    const Sz wu = ctx.wu;
    auto body_fn = [&]() {
        if (multi_subchunk) {
            for (int bb0 = 0; bb0 < ctx.B; bb0 += ctx.bb.chunk_b) {
                const int bbc = (bb0 + ctx.bb.chunk_b <= ctx.B) ? ctx.bb.chunk_b : (ctx.B - bb0);
                const Sz r0 = static_cast<Sz>(bb0) * static_cast<Sz>(S);
                v72_bwd_run_subchunk(ctx, bb0, bbc, ws.stem_spatial + r0 * wu);
            }
        } else {
            v72_bwd_run_subchunk(ctx, b0, bc, ws.d_tmp_w0);
        }
    };
    bool executed = false;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (allow_gh200_graph && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st == cudaStreamCaptureStatusNone) {
        V72Gh200ChunkGraphEntry* entry = nullptr;
        for (auto& g : ws.gh200_exec.graphs) {
            if (g.key == gkey) {
                entry = &g;
                break;
            }
        }
        if (entry == nullptr && ws.gh200_exec.graphs.size() < V72Gh200ExecState::kMaxGraphs) {
            V72Gh200ChunkGraphEntry new_ent{};
            new_ent.key = gkey;
            ws.gh200_exec.graphs.push_back(new_ent);
            entry = &ws.gh200_exec.graphs.back();
        }
        if (entry != nullptr) {
            if (entry->exec != nullptr) {
                detail::ck_cuda(
                    cudaGraphLaunch(entry->exec, stream),
                    "v72 gh200 bwd chunk graph launch"
                );
                executed = true;
            } else if (!entry->capture_failed) {
                if (entry->warmup_hits < warmup_target) {
                    ++entry->warmup_hits;
                } else {
                    ScopedBwdGraphCapture cap_guard(stream);
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) ==
                        cudaSuccess) {
                        cap_guard.active = true;
                        body_fn();
                        cudaGraph_t graph = nullptr;
                        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                        cap_guard.active = false;
                        if (end_err == cudaSuccess && graph != nullptr) {
                            cudaGraphExec_t exec = nullptr;
                            cudaError_t inst_err = cudaGraphInstantiate(
                                &exec,
                                graph,
                                cudaGraphInstantiateFlagUseNodePriority
                            );
                            if (inst_err != cudaSuccess) {
                                (void)cudaGetLastError();
                                inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
                            }
                            (void)cudaGraphDestroy(graph);
                            if (inst_err == cudaSuccess && exec != nullptr) {
                                entry->exec = exec;
                                detail::ck_cuda(
                                    cudaGraphLaunch(entry->exec, stream),
                                    "v72 gh200 bwd chunk graph first launch"
                                );
                                executed = true;
                            } else {
                                (void)cudaGetLastError();
                                entry->capture_failed = true;
                            }
                        } else {
                            if (graph != nullptr) {
                                (void)cudaGraphDestroy(graph);
                            }
                            (void)cudaGetLastError();
                            entry->capture_failed = true;
                        }
                    } else {
                        (void)cudaGetLastError();
                        entry->capture_failed = true;
                    }
                }
            }
        }
    }
    if (!executed) {
        body_fn();
    }
}

V72Gh200ChunkGraphKey v72_bwd_make_graph_key(
    V72BwdContext& ctx,
    int kb0,
    int kbc,
    int kchunk_b,
    std::uint16_t extra_flags
) {
    const auto& cfg = ctx.cfg;
    const auto& params = ctx.params;
    auto& ws = ctx.ws;
    const int W = ctx.W;
    const int H = ctx.H;
    const int F = ctx.F;
    const bool use_stream_dw = ctx.use_stream_dw;
    const int cur_dev = ctx.cur_dev;
    const int eff_d = ctx.bb.eff_d;
    const bool has_eg = ctx.bb.has_eg;
    const bool fast_ar_bwd = ctx.bb.fast_ar_bwd;
    V72Gh200ChunkGraphKey gkey{};
    gkey.arena = ws.arena;
    gkey.arena_bytes = ws.arena_bytes;
    gkey.cublas_ws = ws.cublas_ws;
    gkey.cublas_ws_bytes = ws.cublas_ws_bytes;
    gkey.dw_cublas_ws = use_stream_dw ? ws.gh200_exec.dw_cublas_ws : nullptr;
    gkey.weight_bf16 = params.weight_bf16;
    gkey.grad_f32 = params.grad_f32;
    gkey.cublas_lt_handle = reinterpret_cast<std::uintptr_t>(ws.cublas_lt);
    gkey.dev = cur_dev;
    gkey.b0 = kb0;
    gkey.bc = kbc;
    gkey.chunk_b = kchunk_b;
    gkey.max_batch = ws.max_batch;
    gkey.wire_width = cfg.wire_width;
    gkey.width = W;
    gkey.depth = cfg.depth;
    gkey.eff_depth = eff_d;
    gkey.heads = H;
    gkey.swiglu_ff = F;
    gkey.event_dim = cfg.event_dim;
    gkey.rec_core_start = cfg.rec_core_start;
    gkey.rec_core_len = cfg.rec_core_len;
    gkey.rec_loops = cfg.rec_loops;
    gkey.rms_eps_bits = float_bits_u32(cfg.rms_eps);
    gkey.flags = static_cast<std::uint16_t>(
        1U | (has_eg ? (1U << 2U) : 0U) | (cfg.enable_attn_res ? (1U << 3U) : 0U) |
        (cfg.enable_graph_bias ? (1U << 4U) : 0U) | (fast_ar_bwd ? (1U << 5U) : 0U) |
        (use_stream_dw ? (1U << 6U) : 0U) | (ws.last_fwd_used_gh200_df1b ? (1U << 8U) : 0U) |
        (ws.last_fwd_used_gh200_zero_ar ? (1U << 9U) : 0U) | extra_flags
    );
    gkey.is_priv_qcritic = cfg.is_priv_qcritic;
    gkey.enable_event_gru = cfg.enable_event_gru;
    gkey.wire_version = cfg.wire_version;
    gkey.directed_graph_bias = cfg.directed_graph_bias;
    return gkey;
}

}  // namespace hydra3::v72
