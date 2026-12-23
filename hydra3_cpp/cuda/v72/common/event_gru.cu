#include "event_gru_detail.cuh"

namespace hydra3::v72 {
namespace {

using namespace detail;

// Stage 1 (Fwd): Factored embeddings + 2-layer causal DWConv1d(k=5, SiLU) -> time-major [T, B, D].
// Also zeros out_tokens_2d, ws.h_cur, and ws.tok_cnt in the same pass (zero extra memset kernels!).
__global__ void __launch_bounds__(kDim, 4) v72_event_conv_fwd_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    const int len_raw = (v.event_lens != nullptr) ? v.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const std::size_t ev_stride =
        static_cast<std::size_t>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const std::size_t ev_base = static_cast<std::size_t>(b) * ev_stride;
    const std::size_t b_stride = static_cast<std::size_t>(cfg.batch) * kDim;
    const std::size_t bd = static_cast<std::size_t>(b) * kDim + d;

    ws.h_cur[bd] = 0.0F;
    if (d < kToks) {
        ws.tok_cnt[static_cast<std::size_t>(b) * kToks + d] = 0;
    }
    float* out_b = v.out_tokens_2d + static_cast<std::size_t>(b) * kToks * 2U * kDim;
    for (int tok = 0; tok < kToks; ++tok) {
        out_b[tok * 2 * kDim + d] = 0.0F;
        out_b[tok * 2 * kDim + kDim + d] = 0.0F;
    }

    const float dw1_w0 = w.dw1_w[0 * kDim + d];
    const float dw1_w1 = w.dw1_w[1 * kDim + d];
    const float dw1_w2 = w.dw1_w[2 * kDim + d];
    const float dw1_w3 = w.dw1_w[3 * kDim + d];
    const float dw1_w4 = w.dw1_w[4 * kDim + d];
    const float dw1_b = w.dw1_b[d];

    const float dw2_w0 = w.dw2_w[0 * kDim + d];
    const float dw2_w1 = w.dw2_w[1 * kDim + d];
    const float dw2_w2 = w.dw2_w[2 * kDim + d];
    const float dw2_w3 = w.dw2_w[3 * kDim + d];
    const float dw2_w4 = w.dw2_w[4 * kDim + d];
    const float dw2_b = w.dw2_b[d];

    float r1_0 = 0.0F;
    float r1_1 = 0.0F;
    float r1_2 = 0.0F;
    float r1_3 = 0.0F;
    float r2_0 = 0.0F;
    float r2_1 = 0.0F;
    float r2_2 = 0.0F;
    float r2_3 = 0.0F;

    const bool save_cache = (v.cache_x0 != nullptr);
    for (int t = 0; t < cfg.max_len; ++t) {
        const std::size_t dst = static_cast<std::size_t>(t) * b_stride + bd;
        if (t >= len) {
            ws.c2_act[dst] = 0.0F;
            continue;
        }
        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(v.events_u32[ev_base + static_cast<std::size_t>(t)], rs, kd, t37, pr, tb, cg);
        const float x0 = load_event_emb(w.emb_table, rs, kd, t37, pr, tb, cg, d);
        const float p1 =
            dw1_b + dw1_w0 * r1_0 + dw1_w1 * r1_1 + dw1_w2 * r1_2 + dw1_w3 * r1_3 + dw1_w4 * x0;
        r1_0 = r1_1;
        r1_1 = r1_2;
        r1_2 = r1_3;
        r1_3 = x0;

        const float c1 = siluf_fast(p1);
        const float p2 =
            dw2_b + dw2_w0 * r2_0 + dw2_w1 * r2_1 + dw2_w2 * r2_2 + dw2_w3 * r2_3 + dw2_w4 * c1;
        r2_0 = r2_1;
        r2_1 = r2_2;
        r2_2 = r2_3;
        r2_3 = c1;

        const float c2 = siluf_fast(p2);
        ws.c2_act[dst] = c2;
        if (save_cache) {
            v.cache_x0[dst] = x0;
            v.cache_c1[dst] = p1;
            v.cache_c2[dst] = p2;
        }
    }
}

// Per-timestep GRU nonlinearity + cache + scatter after cuBLAS TensorCore H@W_h GEMM (~5 us!).
__global__ void __launch_bounds__(kDim, 4) v72_event_gru_tstep_fwd_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    int t
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }
    const int len_raw = (v.event_lens != nullptr) ? v.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const std::size_t bd = static_cast<std::size_t>(b) * kDim + d;
    if (t >= len) {
        ws.h_cur[bd] = 0.0F;
        if (v.cache_h != nullptr) {
            const std::size_t tbd =
                (static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.batch) +
                 static_cast<std::size_t>(b)) *
                    kDim +
                d;
            v.cache_h[tbd] = 0.0F;
        }
        return;
    }

    const std::size_t b3 = static_cast<std::size_t>(b) * 3U * kDim;
    const std::size_t tb3 = (static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.batch) +
                             static_cast<std::size_t>(b)) *
        3U * kDim;
    const float r_v =
        sigmoidf_fast(w.gru_bx[d] + w.gru_bh[d] + ws.x_gates[tb3 + d] + ws.h_gates[b3 + d]);
    const float z_v = sigmoidf_fast(
        w.gru_bx[kDim + d] + w.gru_bh[kDim + d] + ws.x_gates[tb3 + kDim + d] +
        ws.h_gates[b3 + kDim + d]
    );
    const float n_v = tanhf(
        w.gru_bx[2 * kDim + d] + ws.x_gates[tb3 + 2 * kDim + d] +
        r_v * (w.gru_bh[2 * kDim + d] + ws.h_gates[b3 + 2 * kDim + d])
    );
    const float h_old = ws.h_cur[bd];
    const float h_new = (1.0F - z_v) * n_v + z_v * h_old;
    ws.h_cur[bd] = h_new;

    if (v.cache_h != nullptr) {
        const std::size_t tbd = (static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.batch) +
                                 static_cast<std::size_t>(b)) *
                kDim +
            d;
        v.cache_h[tbd] = h_new;
        v.cache_gates[tb3 + d] = r_v;
        v.cache_gates[tb3 + kDim + d] = z_v;
        v.cache_gates[tb3 + 2 * kDim + d] = n_v;
    }

    int rs = 0;
    int kd = 0;
    int t37 = 37;
    int pr = 0;
    int tb = 0;
    int cg = 0;
    const std::size_t ev_stride =
        static_cast<std::size_t>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    unpack_event(
        v.events_u32[static_cast<std::size_t>(b) * ev_stride + static_cast<std::size_t>(t)],
        rs,
        kd,
        t37,
        pr,
        tb,
        cg
    );
    if (kd != 0) {
        float* out_b = v.out_tokens_2d + static_cast<std::size_t>(b) * kToks * 2U * kDim;
        std::int32_t* cnt_b = ws.tok_cnt + static_cast<std::size_t>(b) * kToks;
        const int face = tile37_to_face(static_cast<std::uint32_t>(t37));
        if (face >= 0) {
            out_b[face * 2 * kDim + d] += h_new;
            out_b[face * 2 * kDim + kDim + d] = h_new;
            if (d == 0) {
                cnt_b[face] += 1;
            }
        }
        if (kd <= 8) {
            const int stok = 34 + rs;
            out_b[stok * 2 * kDim + d] += h_new;
            out_b[stok * 2 * kDim + kDim + d] = h_new;
            if (d == 0) {
                cnt_b[stok] += 1;
            }
        }
        out_b[38 * 2 * kDim + d] += h_new;
        out_b[38 * 2 * kDim + kDim + d] = h_new;
        if (d == 0) {
            cnt_b[38] += 1;
        }
    }
}

__global__ void __launch_bounds__(kDim, 4) v72_event_mean_finalize_kernel(
    EventGruConfig cfg,
    const std::int32_t* __restrict__ tok_cnt,
    float* __restrict__ out_tokens_2d
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }
    float* out_b = out_tokens_2d + static_cast<std::size_t>(b) * kToks * 2U * kDim;
    const std::int32_t* cnt_b = tok_cnt + static_cast<std::size_t>(b) * kToks;
    for (int tok = 0; tok < kToks; ++tok) {
        const int c = cnt_b[tok];
        if (c > 1) {
            out_b[tok * 2 * kDim + d] /= static_cast<float>(c);
        }
    }
}

// Step Stage 1: O(1) incremental causal conv update -> ws.c2_act[B, 128].
__global__ void __launch_bounds__(kDim, 4) v72_event_step_conv_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruStepViews v,
    float* __restrict__ c2_out
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }
    if (v.active_mask != nullptr && v.active_mask[b] == 0U) {
        c2_out[static_cast<std::size_t>(b) * kDim + d] = 0.0F;
        return;
    }

    const int t = v.step_idx[b];
    int rs = 0;
    int kd = 0;
    int t37 = 37;
    int pr = 0;
    int tb = 0;
    int cg = 0;
    unpack_event(v.new_event_u32[b], rs, kd, t37, pr, tb, cg);

    float* r1 = v.ring_x0 + static_cast<std::size_t>(b) * kConvK * kDim;
    float* r2 = v.ring_c1 + static_cast<std::size_t>(b) * kConvK * kDim;
    const int slot = t % kConvK;

    const float x0 = load_event_emb(w.emb_table, rs, kd, t37, pr, tb, cg, d);
    r1[slot * kDim + d] = x0;
    const float p1 = w.dw1_b[d] + w.dw1_w[0 * kDim + d] * r1[((t + 1) % kConvK) * kDim + d] +
        w.dw1_w[1 * kDim + d] * r1[((t + 2) % kConvK) * kDim + d] +
        w.dw1_w[2 * kDim + d] * r1[((t + 3) % kConvK) * kDim + d] +
        w.dw1_w[3 * kDim + d] * r1[((t + 4) % kConvK) * kDim + d] + w.dw1_w[4 * kDim + d] * x0;
    const float c1 = siluf_fast(p1);
    r2[slot * kDim + d] = c1;
    const float p2 = w.dw2_b[d] + w.dw2_w[0 * kDim + d] * r2[((t + 1) % kConvK) * kDim + d] +
        w.dw2_w[1 * kDim + d] * r2[((t + 2) % kConvK) * kDim + d] +
        w.dw2_w[2 * kDim + d] * r2[((t + 3) % kConvK) * kDim + d] +
        w.dw2_w[3 * kDim + d] * r2[((t + 4) % kConvK) * kDim + d] + w.dw2_w[4 * kDim + d] * c1;
    c2_out[static_cast<std::size_t>(b) * kDim + d] = siluf_fast(p2);
}

// Step Stage 3: Fused GRU gate nonlinearity + h_state + scatter update (after cuBLAS [B, 384] GEMMs).
__global__ void __launch_bounds__(kDim, 4) v72_event_step_epilogue_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruStepViews v,
    const float* __restrict__ x_gates,
    const float* __restrict__ h_gates
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }
    if (v.active_mask != nullptr && v.active_mask[b] == 0U) {
        return;
    }

    const std::size_t bd = static_cast<std::size_t>(b) * kDim + d;
    const std::size_t b3 = static_cast<std::size_t>(b) * 3U * kDim;
    const float r_v = sigmoidf_fast(w.gru_bx[d] + w.gru_bh[d] + x_gates[b3 + d] + h_gates[b3 + d]);
    const float z_v = sigmoidf_fast(
        w.gru_bx[kDim + d] + w.gru_bh[kDim + d] + x_gates[b3 + kDim + d] + h_gates[b3 + kDim + d]
    );
    const float n_v = tanhf(
        w.gru_bx[2 * kDim + d] + x_gates[b3 + 2 * kDim + d] +
        r_v * (w.gru_bh[2 * kDim + d] + h_gates[b3 + 2 * kDim + d])
    );
    const float h_old = v.h_state[bd];
    const float h_new = (1.0F - z_v) * n_v + z_v * h_old;
    v.h_state[bd] = h_new;

    int rs = 0;
    int kd = 0;
    int t37 = 37;
    int pr = 0;
    int tb = 0;
    int cg = 0;
    unpack_event(v.new_event_u32[b], rs, kd, t37, pr, tb, cg);
    if (kd != 0) {
        float* tsum = v.tok_sum + static_cast<std::size_t>(b) * kToks * kDim;
        float* tlast = v.tok_last + static_cast<std::size_t>(b) * kToks * kDim;
        std::int32_t* tcnt = v.tok_cnt + static_cast<std::size_t>(b) * kToks;
        const int face = tile37_to_face(static_cast<std::uint32_t>(t37));
        if (face >= 0) {
            tsum[face * kDim + d] += h_new;
            tlast[face * kDim + d] = h_new;
            if (d == 0) {
                tcnt[face] += 1;
            }
        }
        if (kd <= 8) {
            const int stok = 34 + rs;
            tsum[stok * kDim + d] += h_new;
            tlast[stok * kDim + d] = h_new;
            if (d == 0) {
                tcnt[stok] += 1;
            }
        }
        tsum[38 * kDim + d] += h_new;
        tlast[38 * kDim + d] = h_new;
        if (d == 0) {
            tcnt[38] += 1;
        }
    }
    if (d == 0) {
        v.step_idx[b] += 1;
    }
}

}  // namespace

void launch_v72_event_gru_fwd(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_fwd requires dim=128, conv_k=5, 1<=max_len<=96");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_fwd_stream");

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_fwd_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_conv_fwd");

    const int m = cfg.batch * cfg.max_len;
    const int k3 = 3 * kDim;
    const float alpha = 1.0F;
    const float beta = 0.0F;
    const cublasComputeType_t ct = gru_compute_type(cfg.allow_tf32);

    // 1. Single big TensorCore GEMM: X_gates[M, 384] = C2_act[M, 128] @ W_x[128, 384].
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k3,
            m,
            kDim,
            &alpha,
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ct,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_fwd_wx_gemm"
    );

    // 2. Time-major TensorCore recurrence: at t=0, H_old=0 so skip GEMM and zero h_gates!
    check_cuda(
        cudaMemsetAsync(
            ws.h_gates,
            0,
            static_cast<std::size_t>(cfg.batch) * k3 * sizeof(float),
            stream
        ),
        "v72_event_gru_fwd_h0_zero"
    );
    for (int t = 0; t < cfg.max_len; ++t) {
        if (t > 0) {
            check_cublas(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    k3,
                    cfg.batch,
                    kDim,
                    &alpha,
                    w.gru_wh,
                    CUDA_R_32F,
                    k3,
                    ws.h_cur,
                    CUDA_R_32F,
                    kDim,
                    &beta,
                    ws.h_gates,
                    CUDA_R_32F,
                    k3,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_event_gru_fwd_wh_step_gemm"
            );
        }
        v72_event_gru_tstep_fwd_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws, t);
    }
    check_cuda(cudaGetLastError(), "v72_event_gru_tstep_fwd");

    v72_event_mean_finalize_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, ws.tok_cnt, v.out_tokens_2d);
    check_cuda(cudaGetLastError(), "v72_event_mean_finalize");
}

void launch_v72_event_gru_step(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruStepViews& v,
    const EventGruStepWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK) {
        throw std::invalid_argument("event_gru_step requires dim=128, conv_k=5");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_step_stream");

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_step_conv_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.c2_act);
    check_cuda(cudaGetLastError(), "v72_event_step_conv");

    const int k3 = 3 * kDim;
    const float alpha = 1.0F;
    const float beta = 0.0F;
    const cublasComputeType_t ct = gru_compute_type(cfg.allow_tf32);
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k3,
            cfg.batch,
            kDim,
            &alpha,
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ct,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_step_wx_gemm"
    );
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k3,
            cfg.batch,
            kDim,
            &alpha,
            w.gru_wh,
            CUDA_R_32F,
            k3,
            v.h_state,
            CUDA_R_32F,
            kDim,
            &beta,
            ws.h_gates,
            CUDA_R_32F,
            k3,
            ct,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_step_wh_gemm"
    );

    v72_event_step_epilogue_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.x_gates, ws.h_gates);
    check_cuda(cudaGetLastError(), "v72_event_step_epilogue");
}

}  // namespace hydra3::v72
