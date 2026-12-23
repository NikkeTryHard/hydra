#include "event_gru_detail.cuh"

namespace hydra3::v72 {
namespace {

using namespace detail;

// Stage 0 (Bwd): Pre-scan scatter counts & last_t per sample + zero dh_next & bias_acc.
__global__ void __launch_bounds__(
    128,
    4
) v72_event_prescan_bwd_kernel(EventGruConfig cfg, EventGruGradViews g, EventGruWorkspace ws) {
    const int b = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int len_raw = (g.event_lens != nullptr) ? g.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    std::int32_t* cnt_b = ws.tok_cnt + static_cast<std::size_t>(b) * kToks;
    std::int32_t* last_b = ws.tok_last_t + static_cast<std::size_t>(b) * kToks;
    for (int tok = 0; tok < kToks; ++tok) {
        cnt_b[tok] = 0;
        last_b[tok] = -1;
    }
    const std::size_t ev_stride =
        static_cast<std::size_t>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const std::size_t ev_base = static_cast<std::size_t>(b) * ev_stride;
    for (int t = 0; t < len; ++t) {
        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(g.events_u32[ev_base + static_cast<std::size_t>(t)], rs, kd, t37, pr, tb, cg);
        if (kd == 0) {
            continue;
        }
        const int face = tile37_to_face(static_cast<std::uint32_t>(t37));
        if (face >= 0) {
            cnt_b[face] += 1;
            last_b[face] = t;
        }
        if (kd <= 8) {
            cnt_b[34 + rs] += 1;
            last_b[34 + rs] = t;
        }
        cnt_b[38] += 1;
        last_b[38] = t;
    }
}

// Per-timestep GRU gate backward (~5 us): writes d_pre_x[t], d_pre_h[t], sets dh_next = dh * z_g.
__global__ void __launch_bounds__(kDim, 4) v72_event_gru_tstep_bwd_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws,
    int t
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }
    const int len_raw = (g.event_lens != nullptr) ? g.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const std::size_t tb_idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.batch) +
        static_cast<std::size_t>(b);
    const std::size_t tb3 = tb_idx * 3U * kDim;
    const std::size_t bd = static_cast<std::size_t>(b) * kDim + d;

    if (t >= len) {
        ws.x_gates[tb3 + d] = 0.0F;
        ws.x_gates[tb3 + kDim + d] = 0.0F;
        ws.x_gates[tb3 + 2 * kDim + d] = 0.0F;
        ws.d_pre_h[tb3 + d] = 0.0F;
        ws.d_pre_h[tb3 + kDim + d] = 0.0F;
        ws.d_pre_h[tb3 + 2 * kDim + d] = 0.0F;
        ws.h_cur[bd] = 0.0F;
        return;
    }

    float dh = ws.h_cur[bd];
    int rs = 0;
    int kd = 0;
    int t37 = 37;
    int pr = 0;
    int tb = 0;
    int cg = 0;
    const std::size_t ev_stride =
        static_cast<std::size_t>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    unpack_event(
        g.events_u32[static_cast<std::size_t>(b) * ev_stride + static_cast<std::size_t>(t)],
        rs,
        kd,
        t37,
        pr,
        tb,
        cg
    );
    if (kd != 0) {
        const float* dout_b = g.d_out_tokens_2d + static_cast<std::size_t>(b) * kToks * 2U * kDim;
        const std::int32_t* cnt_b = ws.tok_cnt + static_cast<std::size_t>(b) * kToks;
        const std::int32_t* last_b = ws.tok_last_t + static_cast<std::size_t>(b) * kToks;
        const int face = tile37_to_face(static_cast<std::uint32_t>(t37));
        if (face >= 0) {
            dh += dout_b[face * 2 * kDim + d] / static_cast<float>(cnt_b[face]);
            if (last_b[face] == t) {
                dh += dout_b[face * 2 * kDim + kDim + d];
            }
        }
        if (kd <= 8) {
            const int stok = 34 + rs;
            dh += dout_b[stok * 2 * kDim + d] / static_cast<float>(cnt_b[stok]);
            if (last_b[stok] == t) {
                dh += dout_b[stok * 2 * kDim + kDim + d];
            }
        }
        dh += dout_b[38 * 2 * kDim + d] / static_cast<float>(cnt_b[38]);
        if (last_b[38] == t) {
            dh += dout_b[38 * 2 * kDim + kDim + d];
        }
    }

    const float r_g = g.cache_gates[tb3 + d];
    const float z_g = g.cache_gates[tb3 + kDim + d];
    const float n_g = g.cache_gates[tb3 + 2 * kDim + d];
    const float h_prev = (t > 0)
        ? g.cache_h
              [(static_cast<std::size_t>(t - 1) * static_cast<std::size_t>(cfg.batch) +
                static_cast<std::size_t>(b)) *
                   kDim +
               d]
        : 0.0F;
    const float nh = w.gru_bh[2 * kDim + d] + ((t > 0) ? ws.nh_or_dc2[tb_idx * kDim + d] : 0.0F);

    const float dn = dh * (1.0F - z_g);
    const float dz = dh * (h_prev - n_g);
    const float dp_n = dn * (1.0F - n_g * n_g);
    const float dr = dp_n * nh;
    const float dp_r = dr * r_g * (1.0F - r_g);
    const float dp_z = dz * z_g * (1.0F - z_g);
    const float dp_nh = dp_n * r_g;

    ws.x_gates[tb3 + d] = dp_r;
    ws.x_gates[tb3 + kDim + d] = dp_z;
    ws.x_gates[tb3 + 2 * kDim + d] = dp_n;
    ws.d_pre_h[tb3 + d] = dp_r;
    ws.d_pre_h[tb3 + kDim + d] = dp_z;
    ws.d_pre_h[tb3 + 2 * kDim + d] = dp_nh;
    ws.h_cur[bd] = dh * z_g;

    float* ba = ws.bias_acc + static_cast<std::size_t>(b) * 4U * kDim;
    ba[d] += dp_r;
    ba[kDim + d] += dp_z;
    ba[2 * kDim + d] += dp_n;
    ba[3 * kDim + d] += dp_nh;
}

// Atomic-free column sum of ws.bias_acc[B, 4*D] -> d_gru_bx[3*D], d_gru_bh[3*D].
__global__ void __launch_bounds__(256, 4) v72_event_bias_reduce_bwd_kernel(
    EventGruConfig cfg,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= 4 * kDim) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    float sum = 0.0F;
    for (int b = tid; b < cfg.batch; b += 256) {
        sum += bias_acc[static_cast<std::size_t>(b) * 4U * kDim + col];
    }
    __shared__ float s_red[256];
    s_red[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (col < 2 * kDim) {
            d_gru_bx[col] += s_red[0];
            d_gru_bh[col] += s_red[0];
        } else if (col < 3 * kDim) {
            d_gru_bx[col] += s_red[0];
        } else {
            d_gru_bh[col - kDim] += s_red[0];
        }
    }
}

// Stage 3 (Bwd): Time-major DWConv2 + DWConv1 + SMEM-buffered hot embeddings (28 rows -> 6 CTAs/SM).
__global__ void __launch_bounds__(kDim, 4) v72_event_conv_bwd_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const float* __restrict__ d_c2_act
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    constexpr int kHotRows =
        kEventEmbSeat + kEventEmbKind + kEventEmbTurn + kEventEmbPostRii + kEventEmbChiGeom;
    __shared__ float s_hot[kHotRows][kDim];
    for (int row = 0; row < kHotRows; ++row) {
        s_hot[row][d] = 0.0F;
    }

    const int len_raw = (g.event_lens != nullptr) ? g.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const std::size_t ev_stride =
        static_cast<std::size_t>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const std::size_t ev_base = static_cast<std::size_t>(b) * ev_stride;
    const std::size_t b_stride = static_cast<std::size_t>(cfg.batch) * kDim;
    const std::size_t bd = static_cast<std::size_t>(b) * kDim + d;

    const float dw1_w0 = w.dw1_w[0 * kDim + d];
    const float dw1_w1 = w.dw1_w[1 * kDim + d];
    const float dw1_w2 = w.dw1_w[2 * kDim + d];
    const float dw1_w3 = w.dw1_w[3 * kDim + d];
    const float dw1_w4 = w.dw1_w[4 * kDim + d];
    const float dw2_w0 = w.dw2_w[0 * kDim + d];
    const float dw2_w1 = w.dw2_w[1 * kDim + d];
    const float dw2_w2 = w.dw2_w[2 * kDim + d];
    const float dw2_w3 = w.dw2_w[3 * kDim + d];
    const float dw2_w4 = w.dw2_w[4 * kDim + d];

    float dp2_0 = 0.0F;
    float dp2_1 = 0.0F;
    float dp2_2 = 0.0F;
    float dp2_3 = 0.0F;
    float dp2_4 = 0.0F;
    float dp1_0 = 0.0F;
    float dp1_1 = 0.0F;
    float dp1_2 = 0.0F;
    float dp1_3 = 0.0F;
    float dp1_4 = 0.0F;

    float acc_dw1_w0 = 0.0F;
    float acc_dw1_w1 = 0.0F;
    float acc_dw1_w2 = 0.0F;
    float acc_dw1_w3 = 0.0F;
    float acc_dw1_w4 = 0.0F;
    float acc_dw2_w0 = 0.0F;
    float acc_dw2_w1 = 0.0F;
    float acc_dw2_w2 = 0.0F;
    float acc_dw2_w3 = 0.0F;
    float acc_dw2_w4 = 0.0F;
    float acc_dw1_b = 0.0F;
    float acc_dw2_b = 0.0F;

    for (int t = len - 1; t >= 0; --t) {
        const std::size_t td = static_cast<std::size_t>(t) * b_stride + bd;
        const float p2 = g.cache_c2[td];
        const float p1 = g.cache_c1[td];
        const float x0 = g.cache_x0[td];
        const float dc2 = d_c2_act[td];

        const float dp2 = dc2 * dsilu_from_x(p2);
        acc_dw2_b += dp2;
        dp2_4 = dp2_3;
        dp2_3 = dp2_2;
        dp2_2 = dp2_1;
        dp2_1 = dp2_0;
        dp2_0 = dp2;

        const float c1 = siluf_fast(p1);
        acc_dw2_w4 += c1 * dp2_0;
        acc_dw2_w3 += c1 * dp2_1;
        acc_dw2_w2 += c1 * dp2_2;
        acc_dw2_w1 += c1 * dp2_3;
        acc_dw2_w0 += c1 * dp2_4;

        const float dc1 =
            dw2_w4 * dp2_0 + dw2_w3 * dp2_1 + dw2_w2 * dp2_2 + dw2_w1 * dp2_3 + dw2_w0 * dp2_4;
        const float dp1 = dc1 * dsilu_from_x(p1);
        acc_dw1_b += dp1;
        dp1_4 = dp1_3;
        dp1_3 = dp1_2;
        dp1_2 = dp1_1;
        dp1_1 = dp1_0;
        dp1_0 = dp1;

        acc_dw1_w4 += x0 * dp1_0;
        acc_dw1_w3 += x0 * dp1_1;
        acc_dw1_w2 += x0 * dp1_2;
        acc_dw1_w1 += x0 * dp1_3;
        acc_dw1_w0 += x0 * dp1_4;

        const float dx0 =
            dw1_w4 * dp1_0 + dw1_w3 * dp1_1 + dw1_w2 * dp1_2 + dw1_w1 * dp1_3 + dw1_w0 * dp1_4;

        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(g.events_u32[ev_base + static_cast<std::size_t>(t)], rs, kd, t37, pr, tb, cg);
        if (kd != 0) {
            s_hot[rs][d] += dx0;
            s_hot[4 + kd][d] += dx0;
            s_hot[14 + tb][d] += dx0;
            s_hot[22 + pr][d] += dx0;
            s_hot[24 + cg][d] += dx0;
            atomicAdd(&g.d_emb_table[(kOffTile + t37) * kDim + d], dx0);
        }
    }

    atomicAdd(&g.d_dw1_w[0 * kDim + d], acc_dw1_w0);
    atomicAdd(&g.d_dw1_w[1 * kDim + d], acc_dw1_w1);
    atomicAdd(&g.d_dw1_w[2 * kDim + d], acc_dw1_w2);
    atomicAdd(&g.d_dw1_w[3 * kDim + d], acc_dw1_w3);
    atomicAdd(&g.d_dw1_w[4 * kDim + d], acc_dw1_w4);
    atomicAdd(&g.d_dw2_w[0 * kDim + d], acc_dw2_w0);
    atomicAdd(&g.d_dw2_w[1 * kDim + d], acc_dw2_w1);
    atomicAdd(&g.d_dw2_w[2 * kDim + d], acc_dw2_w2);
    atomicAdd(&g.d_dw2_w[3 * kDim + d], acc_dw2_w3);
    atomicAdd(&g.d_dw2_w[4 * kDim + d], acc_dw2_w4);
    atomicAdd(&g.d_dw1_b[d], acc_dw1_b);
    atomicAdd(&g.d_dw2_b[d], acc_dw2_b);

    for (int r = 0; r < 14; ++r) {
        if (s_hot[r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[r * kDim + d], s_hot[r][d]);
        }
    }
    for (int r = 0; r < 14; ++r) {
        if (s_hot[14 + r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[(kOffTurn + r) * kDim + d], s_hot[14 + r][d]);
        }
    }
}

}  // namespace

void launch_v72_event_gru_bwd(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_bwd requires dim=128, conv_k=5, 1<=max_len<=96");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_stream");

    const int k3 = 3 * kDim;
    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const std::size_t bd = static_cast<std::size_t>(cfg.batch) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;
    const cublasComputeType_t ct = gru_compute_type(cfg.allow_tf32);

    // 0. Pre-scan scatter counts/last_t + zero dh_next & bias_acc.
    const unsigned int prescan_blocks = static_cast<unsigned int>((cfg.batch + 127) / 128);
    v72_event_prescan_bwd_kernel<<<prescan_blocks, 128U, 0U, stream>>>(cfg, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_prescan_bwd");
    check_cuda(
        cudaMemsetAsync(ws.h_cur, 0, bd * sizeof(float), stream),
        "v72_event_gru_bwd_dh0_zero"
    );
    check_cuda(
        cudaMemsetAsync(ws.bias_acc, 0, bd * 4U * sizeof(float), stream),
        "v72_event_gru_bwd_bias_zero"
    );

    // 1. Precompute NH_all[1..T-1, B, 128] = cache_h[0..T-2, B, 128] @ W_h[:, 256:384] in 1 GEMM!
    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                kDim,
                m_prev,
                kDim,
                &alpha,
                w.gru_wh + 2 * kDim,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_zero,
                ws.nh_or_dc2 + bd,
                CUDA_R_32F,
                kDim,
                ct,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_nh_gemm"
        );
    }

    // 2. Time-major TensorCore BPTT recurrence (t = T-1 down to 0).
    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    for (int t = cfg.max_len - 1; t >= 0; --t) {
        v72_event_gru_tstep_bwd_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws, t);
        if (t > 0) {
            const float* dph_t =
                ws.d_pre_h + static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.batch) * k3;
            // dh_next[B, 128] += d_pre_h[t, B, 384] @ W_h^T[384, 128]
            check_cublas(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    kDim,
                    cfg.batch,
                    k3,
                    &alpha,
                    w.gru_wh,
                    CUDA_R_32F,
                    k3,
                    dph_t,
                    CUDA_R_32F,
                    k3,
                    &beta_one,
                    ws.h_cur,
                    CUDA_R_32F,
                    kDim,
                    ct,
                    CUBLAS_GEMM_DEFAULT
                ),
                "v72_event_gru_bwd_dh_step_gemm"
            );
        }
    }
    check_cuda(cudaGetLastError(), "v72_event_gru_tstep_bwd");

    // 3. Atomic-free bias reduction + 3 single-call TensorCore GEMMs (zero weight atomics!).
    v72_event_bias_reduce_bwd_kernel<<<static_cast<unsigned int>(4 * kDim), 256U, 0U, stream>>>(
        cfg,
        ws.bias_acc,
        v.d_gru_bx,
        v.d_gru_bh
    );
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd");

    // 3a. d_gru_wx[128, 384] += C2_act^T[128, M] @ d_pre_x[M, 384]
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            ct,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_dwx_gemm"
    );

    // 3b. d_gru_wh[128, 384] += cache_h[0..T-2]^T @ d_pre_h[1..T-1] (zero h_prev copy!)
    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k3,
                kDim,
                m_prev,
                &alpha,
                ws.d_pre_h + static_cast<std::size_t>(cfg.batch) * k3,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                ct,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_dwh_gemm"
        );
    }

    // 3c. d_c2_act[M, 128] = d_pre_x[M, 384] @ W_x^T[384, 128] (reuses ws.nh_or_dc2!)
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kDim,
            m,
            k3,
            &alpha,
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            &beta_zero,
            ws.nh_or_dc2,
            CUDA_R_32F,
            kDim,
            ct,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_dc2_gemm"
    );

    // 4. DWConv2 + DWConv1 + Factored Embeddings backward.
    v72_event_conv_bwd_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.nh_or_dc2);
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd");
}

}  // namespace hydra3::v72
