#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../../common/v72_heads_detail.cuh"
#include "../v72_gemm_detail.cuh"
#include "hydra3/shared/cd1_belief.cuh"
#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/shared/smolgen_bias.cuh"
#include "hydra3/v72/arch/gh200_evt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

[[nodiscard]] inline bool al16_bwd(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

struct ScopedDwStreamJoin {
    cudaStream_t s = nullptr;
    bool pending = false;

    ~ScopedDwStreamJoin() noexcept {
        if (pending && s != nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess ||
                cap == cudaStreamCaptureStatusNone) {
                (void)cudaStreamSynchronize(s);
            }
        }
    }
};

// Gap #4: Exact match to v72_model_fwd.cu coarse 2048-aligned candidate bucketing on GH200.
[[nodiscard]] inline int gh200_bucket_tc(int tc, int max_cands) noexcept {
    const int step = (tc > 2048) ? 2048 : ((tc > 512) ? 256 : 64);
    const int pad = ((tc + step - 1) / step) * step;
    if (pad <= max_cands) {
        return pad;
    }
    const int pad64 = ((tc + 63) / 64) * 64;
    return (pad64 <= max_cands) ? pad64 : max_cands;
}

[[nodiscard]] inline bool gh200_stream_dw_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_STREAM_DW");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] inline bool gh200_backbone_graph_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_GH200_BACKBONE_GRAPH");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

[[nodiscard]] inline std::uint32_t float_bits_u32(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

[[nodiscard]] inline int query_cur_sm_count_bwd(int dev) noexcept {
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sm <= 0) {
        (void)cudaGetLastError();
        return 132;
    }
    return sm;
}

// Lazily initializes GH200 secondary dW stream, isolated cuBLASLt handle/workspace, and
// zero-timing events inside V72ModelWorkspace::gh200_exec (RAII destroyed with workspace).
inline bool ensure_gh200_dw_stream(
    V72ModelWorkspace& ws,
    int cur_dev,
    cudaStream_t main_stream
) noexcept {
    auto& gx = ws.gh200_exec;
    if (gx.stream_dw != nullptr) {
        return gx.dev == cur_dev && gx.dw_cublas_lt != nullptr && gx.dw_cublas_ws != nullptr;
    }
    if (gx.stream_init_attempted) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (main_stream != nullptr && cudaStreamIsCapturing(main_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    gx.stream_init_attempted = true;
    gx.dev = cur_dev;

    int least_prio = 0;
    int greatest_prio = 0;
    cudaError_t serr = cudaErrorUnknown;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
        least_prio > greatest_prio) {
        serr = cudaStreamCreateWithPriority(&gx.stream_dw, cudaStreamNonBlocking, least_prio);
    } else {
        (void)cudaGetLastError();
        serr = cudaStreamCreateWithFlags(&gx.stream_dw, cudaStreamNonBlocking);
    }
    if (serr != cudaSuccess || gx.stream_dw == nullptr) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    if (cublasLtCreate(&gx.dw_cublas_lt) != CUBLAS_STATUS_SUCCESS || gx.dw_cublas_lt == nullptr) {
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    const Sz ws_bytes = (ws.cublas_ws_bytes > 0U) ? ws.cublas_ws_bytes : (std::size_t{32U} << 20U);
    if (cudaMalloc(&gx.dw_cublas_ws, ws_bytes) != cudaSuccess || gx.dw_cublas_ws == nullptr) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    if (cudaMemset(gx.dw_cublas_ws, 0, ws_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    gx.dw_cublas_ws_bytes = ws_bytes;

    auto mk_ev = [](cudaEvent_t& ev) noexcept -> bool {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            ev = nullptr;
            return false;
        }
        return true;
    };
    bool ok = mk_ev(gx.ev_aux_ready) && mk_ev(gx.ev_dw_chunk_done);
    for (int l = 0; l < kV72MaxDepth && ok; ++l) {
        ok = mk_ev(gx.ev_ffn_ready[l]) && mk_ev(gx.ev_d2f_ready[l]) && mk_ev(gx.ev_d2f_done[l]) &&
            mk_ev(gx.ev_attn_ready[l]) && mk_ev(gx.ev_d4w_ready[l]) && mk_ev(gx.ev_d4w_done[l]);
    }
    if (!ok) {
        gx.reset();
        gx.stream_init_attempted = true;
        return false;
    }
    return true;
}

struct ScopedBwdGraphCapture {
    cudaStream_t s = nullptr;
    bool active = false;

    explicit ScopedBwdGraphCapture(cudaStream_t stream) noexcept : s(stream) {}

    ~ScopedBwdGraphCapture() {
        if (active && s != nullptr) {
            cudaGraph_t dummy = nullptr;
            (void)cudaStreamEndCapture(s, &dummy);
            if (dummy != nullptr) {
                (void)cudaGraphDestroy(dummy);
            }
            (void)cudaGetLastError();
        }
    }

    ScopedBwdGraphCapture(const ScopedBwdGraphCapture&) = delete;
    ScopedBwdGraphCapture& operator=(const ScopedBwdGraphCapture&) = delete;
};

inline EventGruWeights make_eg_weights_bwd(const V72ModelParams& p) noexcept {
    EventGruWeights eg{};
    eg.emb_table = p.f32.eg_emb_table;
    eg.dw1_w = p.f32.eg_dw1_w;
    eg.dw1_b = p.f32.eg_dw1_b;
    eg.dw2_w = p.f32.eg_dw2_w;
    eg.dw2_b = p.f32.eg_dw2_b;
    eg.gru_wx = p.f32.eg_gru_wx;
    eg.gru_wh = p.f32.eg_gru_wh;
    eg.gru_bx = p.f32.eg_gru_bx;
    eg.gru_bh = p.f32.eg_gru_bh;
    return eg;
}

inline EventGruGradViews make_eg_grad_views(
    V72ModelParams& p,
    const V72ModelWorkspace& ws,
    const V72ForwardInput& in
) noexcept {
    EventGruGradViews gv{};
    gv.events_u32 = in.events_u32;
    gv.event_lens = in.event_lens;
    gv.d_out_tokens_2d = ws.d_eg_tokens_2d_f32;
    gv.cache_x0 = ws.eg_cache_x0;
    gv.cache_c1 = ws.eg_cache_c1;
    gv.cache_c2 = ws.eg_cache_c2;
    gv.cache_h = ws.eg_cache_h;
    gv.cache_gates = ws.eg_cache_gates;
    gv.d_emb_table = p.grad.eg_emb_table;
    gv.d_dw1_w = p.grad.eg_dw1_w;
    gv.d_dw1_b = p.grad.eg_dw1_b;
    gv.d_dw2_w = p.grad.eg_dw2_w;
    gv.d_dw2_b = p.grad.eg_dw2_b;
    gv.d_gru_wx = p.grad.eg_gru_wx;
    gv.d_gru_wh = p.grad.eg_gru_wh;
    gv.d_gru_bx = p.grad.eg_gru_bx;
    gv.d_gru_bh = p.grad.eg_gru_bh;
    return gv;
}

}  // namespace hydra3::v72
