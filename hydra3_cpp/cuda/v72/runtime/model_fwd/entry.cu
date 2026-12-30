#include "fwd_context.cuh"

namespace hydra3::v72 {

void v72_model_forward(
    const V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    V72ForwardOutput& out,
    bool train_mode,
    cudaStream_t stream
) {
    const bool use_sm120 = sm120::v72_use_sm120_opt();
    const bool use_gh200 = gh200::v72_use_gh200_opt();
    const bool save_bwd = train_mode && !ws.inference_only;
    const auto& cfg = params.cfg;
    const int B = in.batch;
    const int TC = in.total_cands;
    if (B <= 0 || B > ws.max_batch || TC < 0 || TC > ws.max_cands || in.tokens_bf16 == nullptr) {
        throw std::invalid_argument("v72_model_forward: invalid batch/cands/tokens");
    }
    detail::ck_blas(cublasSetStream(ws.cublas, stream), "v72_model_forward setStream");
    if (stream != ws.active_stream && ws.cublas_ws != nullptr && ws.cublas_ws_bytes > 0U) {
        (void)cublasSetWorkspace(ws.cublas, ws.cublas_ws, ws.cublas_ws_bytes);
    }
    ws.active_stream = stream;
    ws.last_fwd_used_gh200_df1b = false;
    ws.last_fwd_used_gh200_eg_bf16 = false;
    ws.last_fwd_used_gh200_zero_ar = false;
    if (use_gh200) {
        ws.gh200_exec.ensure_bound(
            ws.arena,
            ws.arena_bytes,
            ws.cublas_ws,
            reinterpret_cast<std::uintptr_t>(ws.cublas_lt)
        );
    }

    const int S = kV72SeqLen;
    const int R = B * S;
    const int W = cfg.width;
    const Sz wu = static_cast<Sz>(W);
    const int H = cfg.heads;
    const Sz hu = static_cast<Sz>(H);
    const int F = cfg.swiglu_ff;
    const Sz fu = static_cast<Sz>(F);

    V72FwdContext ctx{params, ws, in, out, train_mode, stream, params.cfg};
    ctx.B = B;
    ctx.TC = TC;
    ctx.S = S;
    ctx.R = R;
    ctx.W = W;
    ctx.H = H;
    ctx.F = F;
    ctx.wu = wu;
    ctx.hu = hu;
    ctx.fu = fu;
    ctx.use_sm120 = use_sm120;
    ctx.use_gh200 = use_gh200;
    ctx.save_bwd = save_bwd;
    v72_fwd_event_gru(ctx);
    const Bf16* eg_proj_base = ctx.eg_proj_base;

    // 2-4. Stem + Transformer Backbone + Final Norm.
    // On sm_120, process contiguous L2-resident batch chunks so ffn_gu/ffn_act/qgkv stay inside
    // RTX 5070's 48 MB L2 cache; on GH200, cap at 1024 (train) / 256 (infer) to stay within 50 MB
    // L2 while saturating all 132 Hopper SMs; on other GPUs, chunk_b == B.
    const int chunk_b = use_sm120
        ? sm120::v72_sm120_backbone_chunk_batch(B, F)
        : (use_gh200 ? (save_bwd ? gh200::v72_gh200_backbone_chunk_batch(B, F)
                                 : gh200::v72_gh200_infer_chunk_batch(B, F))
                     : B);
    const int eff_d = cfg.effective_depth();
    const int sub_fin = 2 * eff_d;
    int cur_dev = 0;
    if (use_gh200 && cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cur_dev = 0;
    }
    const bool allow_gh200_graph = use_gh200 && gh200_backbone_graph_enabled() &&
        stream != nullptr && params.weight_bf16 != nullptr && ws.arena != nullptr;
    const int min_wo_reps = cfg.enable_attn_res ? std::max(1, eff_d / 2) : std::max(1, eff_d);
    const int min_graph_warmup = (12 + min_wo_reps - 1) / min_wo_reps;
    const bool has_ext =
        (cfg.is_v73_wire() && in.tok_ext_bf16 != nullptr && params.bf16.w_stem_ext != nullptr);
    const bool run_scorer =
        (TC > 0 && in.desc_i8 != nullptr && in.offsets != nullptr && in.legal_count != nullptr);
    const bool run_belief = (!cfg.is_priv_qcritic && !in.skip_belief_heads);
    const bool has_hero =
        (cfg.is_v73_wire() && params.bf16.w_hero_seat != nullptr && ws.hero_seat_proj != nullptr);
    // GH200 W==256 multi-subchunk single-graph path: captures all B/chunk_b subchunks inside 1
    // single CUDA Graph (1 cudaGraphLaunch per batch) while each B_chunk=256 subchunk stays 100%
    // L2-resident (<50 MB L2). sm_120, W=384, and W=512 stay strictly on the original loop.
    const bool gh200_multi_subchunk = (use_gh200 && W == 256);
    const bool extract_in_graph = gh200_multi_subchunk && (run_scorer || run_belief);
    const bool extract_hero_in_graph = extract_in_graph && run_scorer && has_hero;

    ctx.run_scorer = run_scorer;
    ctx.run_belief = run_belief;
    ctx.has_ext = has_ext;
    ctx.has_hero = has_hero;
    ctx.gh200_multi_subchunk = gh200_multi_subchunk;
    ctx.extract_in_graph = extract_in_graph;
    ctx.extract_hero_in_graph = extract_hero_in_graph;
    ctx.eff_d = eff_d;
    ctx.sub_fin = sub_fin;
    ctx.chunk_b = chunk_b;
    ctx.cur_dev = cur_dev;
    ctx.allow_gh200_graph = allow_gh200_graph;
    ctx.min_wo_reps = min_wo_reps;
    ctx.min_graph_warmup = min_graph_warmup;

    auto run_one_subchunk = [&](int b0,
                                int bc,
                                const Bf16* stem_sp_c,
                                const Bf16* ext_proj_c,
                                bool& chunk_used_df1b,
                                bool& chunk_used_zero_ar) {
        V72FwdSubchunkArgs a{};
        a.b0 = b0;
        a.bc = bc;
        a.stem_sp_c = stem_sp_c;
        a.ext_proj_c = ext_proj_c;
        a.chunk_used_df1b = &chunk_used_df1b;
        a.chunk_used_zero_ar = &chunk_used_zero_ar;
        v72_fwd_run_subchunk(ctx, a);
    };

    auto run_or_capture_gh200_fwd_graph = [&](const V72Gh200ChunkGraphKey& gkey,
                                              int warmup_target,
                                              auto&& body_fn) {
        bool executed = false;
        bool used_df1b = false;
        bool used_zero_ar = false;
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
                        "v72 gh200 fwd chunk graph launch"
                    );
                    used_df1b = entry->used_df1b;
                    used_zero_ar = entry->used_zero_ar;
                    executed = true;
                } else if (!entry->capture_failed) {
                    if (entry->warmup_hits < warmup_target) {
                        ++entry->warmup_hits;
                    } else {
                        ScopedFwdGraphCapture cap_guard(stream);
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) ==
                            cudaSuccess) {
                            cap_guard.active = true;
                            bool rec_df1b = false;
                            bool rec_zero_ar = false;
                            body_fn(rec_df1b, rec_zero_ar);
                            cudaGraph_t graph = nullptr;
                            const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
                            cap_guard.active = false;
                            if (end_err == cudaSuccess && graph != nullptr) {
                                cudaGraphExec_t exec = nullptr;
                                const cudaError_t inst_err =
                                    cudaGraphInstantiate(&exec, graph, 0ULL);
                                (void)cudaGraphDestroy(graph);
                                if (inst_err == cudaSuccess && exec != nullptr) {
                                    entry->exec = exec;
                                    entry->used_df1b = rec_df1b;
                                    entry->used_zero_ar = rec_zero_ar;
                                    detail::ck_cuda(
                                        cudaGraphLaunch(entry->exec, stream),
                                        "v72 gh200 fwd chunk graph first launch"
                                    );
                                    used_df1b = rec_df1b;
                                    used_zero_ar = rec_zero_ar;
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
            body_fn(used_df1b, used_zero_ar);
        }
        if (used_df1b) {
            ws.last_fwd_used_gh200_df1b = true;
        }
        if (used_zero_ar) {
            ws.last_fwd_used_gh200_zero_ar = true;
        }
    };

    auto make_fwd_graph_key = [&](int kb0, int kbc, int kchunk_b, std::uint16_t extra_flags) {
        V72Gh200ChunkGraphKey gkey{};
        gkey.arena = ws.arena;
        gkey.arena_bytes = ws.arena_bytes;
        gkey.cublas_ws = ws.cublas_ws;
        gkey.cublas_ws_bytes = ws.cublas_ws_bytes;
        gkey.weight_bf16 = params.weight_bf16;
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
            (save_bwd ? (1U << 1U) : 0U) | ((eg_proj_base != nullptr) ? (1U << 2U) : 0U) |
            (cfg.enable_attn_res ? (1U << 3U) : 0U) | (cfg.enable_graph_bias ? (1U << 4U) : 0U) |
            (ws.inference_only ? (1U << 7U) : 0U) | (has_ext ? (1U << 10U) : 0U) | extra_flags
        );
        gkey.is_priv_qcritic = cfg.is_priv_qcritic;
        gkey.enable_event_gru = cfg.enable_event_gru;
        gkey.wire_version = cfg.wire_version;
        gkey.directed_graph_bias = cfg.directed_graph_bias;
        return gkey;
    };

    if (gh200_multi_subchunk) {
        // Full-batch stem projection runs once outside the multi-subchunk graph so varying
        // rollout/minibatch in.tokens_bf16 pointers reuse 1 single cached graph (100% hit rate).
        detail::gemm_fwd_bf16(
            ws,
            R,
            W,
            cfg.wire_width,
            in.tokens_bf16,
            params.bf16.w_stem,
            ws.stem_spatial
        );
        if (has_ext) {
            detail::gemm_fwd_bf16(
                ws,
                R,
                W,
                cfg.tok_ext_cols(),
                in.tok_ext_bf16,
                params.bf16.w_stem_ext,
                ws.stem_norm
            );
        }
        auto run_all_subchunks = [&](bool& any_df1b, bool& any_zero_ar) {
            for (int b0 = 0; b0 < B; b0 += chunk_b) {
                const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
                const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
                run_one_subchunk(
                    b0,
                    bc,
                    ws.stem_spatial + r0 * wu,
                    has_ext ? (ws.stem_norm + r0 * wu) : nullptr,
                    any_df1b,
                    any_zero_ar
                );
                if (extract_in_graph) {
                    v72_extract_slices_w256_gh200_kernel<<<
                        dim3(static_cast<unsigned int>(bc), 5U),
                        256U,
                        0U,
                        stream>>>(
                        {ws.encoded,
                         ws.tiles,
                         ws.seats,
                         ws.glob,
                         extract_hero_in_graph ? ws.d_tmp_w0 : nullptr,
                         b0,
                         bc}
                    );
                    detail::ck_cuda(cudaGetLastError(), "v72_extract_slices_w256_gh200");
                }
            }
        };
        if (B >= 256) {
            const int full_reps =
                ((B % chunk_b) == 0) ? (min_wo_reps * std::max(1, B / chunk_b)) : min_wo_reps;
            const int min_multi_warmup = (12 + full_reps - 1) / full_reps;
            const std::uint16_t multi_flags = static_cast<std::uint16_t>(
                (1U << 11U) | (extract_in_graph ? (1U << 12U) : 0U) |
                (extract_hero_in_graph ? (1U << 13U) : 0U)
            );
            run_or_capture_gh200_fwd_graph(
                make_fwd_graph_key(0, B, chunk_b, multi_flags),
                min_multi_warmup,
                run_all_subchunks
            );
        } else {
            bool used_df1b = false;
            bool used_zero_ar = false;
            run_all_subchunks(used_df1b, used_zero_ar);
            if (used_df1b) {
                ws.last_fwd_used_gh200_df1b = true;
            }
            if (used_zero_ar) {
                ws.last_fwd_used_gh200_zero_ar = true;
            }
        }
    } else {
        for (int b0 = 0; b0 < B; b0 += chunk_b) {
            const int bc = (b0 + chunk_b <= B) ? chunk_b : (B - b0);
            const int rc = bc * S;
            const Sz r0 = static_cast<Sz>(b0) * static_cast<Sz>(S);
            const Bf16* tok_c = in.tokens_bf16 + r0 * static_cast<Sz>(cfg.wire_width);
            // Stem linear [bc*39, wire_width] @ w_stem[W, wire_width]^T -> stem_spatial [bc*39, W].
            // Runs outside the GH200 backbone chunk graph so varying rollout/minibatch
            // in.tokens_bf16 pointers reuse the same cached backbone chunk graphs.
            detail::gemm_fwd_bf16(
                ws,
                rc,
                W,
                cfg.wire_width,
                tok_c,
                params.bf16.w_stem,
                ws.stem_spatial
            );
            const Bf16* ext_proj_c = nullptr;
            if (has_ext) {
                const Bf16* tok_ext_c = in.tok_ext_bf16 + r0 * static_cast<Sz>(cfg.tok_ext_cols());
                detail::gemm_fwd_bf16(
                    ws,
                    rc,
                    W,
                    cfg.tok_ext_cols(),
                    tok_ext_c,
                    params.bf16.w_stem_ext,
                    ws.d_tmp_w0
                );
                ext_proj_c = ws.d_tmp_w0;
            }
            auto run_chunk_body = [&](bool& chunk_used_df1b, bool& chunk_used_zero_ar) {
                run_one_subchunk(
                    b0,
                    bc,
                    ws.stem_spatial,
                    ext_proj_c,
                    chunk_used_df1b,
                    chunk_used_zero_ar
                );
            };
            if (bc >= 256) {
                run_or_capture_gh200_fwd_graph(
                    make_fwd_graph_key(b0, bc, 0, 0U),
                    min_graph_warmup,
                    run_chunk_body
                );
            } else {
                bool chunk_used_df1b = false;
                bool chunk_used_zero_ar = false;
                run_chunk_body(chunk_used_df1b, chunk_used_zero_ar);
                if (chunk_used_df1b) {
                    ws.last_fwd_used_gh200_df1b = true;
                }
                if (chunk_used_zero_ar) {
                    ws.last_fwd_used_gh200_zero_ar = true;
                }
            }
        }
    }
    out.encoded_bf16 = ws.encoded;

    // 5. Extract tile/seat/global slices for Heads (skipped when already extracted L2-hot in graph)
    if ((run_scorer || run_belief) && !extract_in_graph) {
        launch_v72_extract_slices(B, W, {ws.encoded, ws.tiles, ws.seats, ws.glob}, stream);
    }

    // 6. Cleaned Edit Scorer Head (Actor policy logits OR PrivQCritic Q-values)
    out.cand_target_logits = nullptr;

    v72_fwd_scorer_heads(ctx);
    v72_fwd_value_head(ctx);
    v72_fwd_belief_heads(ctx);
}

}  // namespace hydra3::v72
