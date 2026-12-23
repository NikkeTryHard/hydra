#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v72 {

// 0.35M Strictly Public Event Temporal Front-End (§2.1 / §2.2):
//   PublicEventV72[<=72] -> Additive Factored Embeddings (d=128)
//   -> 2-Layer Causal Depthwise-Conv1d(k=5, d=128, SiLU)
//   -> GRU(d=128) (All-cuBLAS TensorCore [128, 384] GEMMs + time-major [T, B, D] zero-copy recurrence)
//   -> Scatter-Mean + Last-State Pool into 39 Stem Tokens [B, 39, 256]
//
// Zero hidden-hand PASS_call events. Supports O(1) incremental rollout steps.

inline constexpr int kEventEmbSeat = 4;
inline constexpr int kEventEmbKind = 10;
inline constexpr int kEventEmbTile = 38;  // 0..36 + 37=none
inline constexpr int kEventEmbTurn = 8;
inline constexpr int kEventEmbPostRii = 2;
inline constexpr int kEventEmbChiGeom = 4;  // 0=non-chi, 1=lo(567), 2=mid(456), 3=hi(345)
inline constexpr int kEventEmbTotalRows = kEventEmbSeat + kEventEmbKind + kEventEmbTile +
    kEventEmbTurn + kEventEmbPostRii + kEventEmbChiGeom;  // 66

struct EventGruConfig {
    int batch = 0;
    int max_len = 72;
    int dim = 128;
    int conv_k = 5;
    bool allow_tf32 = false;
    int event_stride = 0;  // 0 => max_len; set to 72 when events_u32 has fixed [B, 72] rows
};

struct EventGruWeights {
    const float* emb_table = nullptr;  // [66, D]
    const float* dw1_w = nullptr;  // [K, D]
    const float* dw1_b = nullptr;  // [D]
    const float* dw2_w = nullptr;  // [K, D]
    const float* dw2_b = nullptr;  // [D]
    // Row-major [D, 3*D]: W[k * 3*D + gate * D + d], gate in {0=r, 1=z, 2=n}.
    const float* gru_wx = nullptr;  // [D, 3*D]
    const float* gru_wh = nullptr;  // [D, 3*D]
    const float* gru_bx = nullptr;  // [3*D]
    const float* gru_bh = nullptr;  // [3*D]
};

// Pre-allocated workspace for zero-allocation CUDA-Graph-safe fwd/bwd execution.
struct EventGruWorkspace {
    float* c2_act = nullptr;  // [T, B, D]
    float* x_gates = nullptr;  // [T, B, 3*D] (fwd X@W_x; reused as d_pre_x in bwd)
    float* h_cur = nullptr;  // [B, D] (ping-pong / active hidden state; reused as dh_next in bwd)
    float* h_gates = nullptr;  // [B, 3*D] (single-step H@W_h in fwd)
    std::int32_t* tok_cnt = nullptr;  // [B, 39]
    std::int32_t* tok_last_t = nullptr;  // [B, 39] (bwd only)
    float* d_pre_h = nullptr;  // [T, B, 3*D] (bwd only)
    float* nh_or_dc2 = nullptr;  // [T, B, D] (bwd only: NH_all during recur, then d_c2_act)
    float* bias_acc = nullptr;  // [B, 4*D] (bwd only: bx_r/z/n + bh_n; bh_r/z == bx_r/z)
    // Pre-allocated CUDA-Graph-safe length-bucketing buffers for GH200 T<=96 Event-GRU:
    std::int32_t* len_perm = nullptr;  // [B] descending length-sorted game indices
    std::int32_t* len_hist = nullptr;  // [128] counting-sort histogram scratch (T_max <= 96 < 128)
};

// Pre-allocated scratch for batched O(1) incremental step GEMMs: 7 * B * D floats.
struct EventGruStepWorkspace {
    float* c2_act = nullptr;  // [B, D]
    float* x_gates = nullptr;  // [B, 3*D]
    float* h_gates = nullptr;  // [B, 3*D]
};

inline std::size_t v72_event_gru_workspace_floats(const EventGruConfig& cfg, bool for_training) {
    const auto b = static_cast<std::size_t>(cfg.batch);
    const std::size_t m = b * static_cast<std::size_t>(cfg.max_len);
    const auto d = static_cast<std::size_t>(cfg.dim);
    // Pad metadata regions to 64 floats (256 bytes) so downstream float4/uint2/BF16 TensorCore
    // views (d_pre_h, nh_or_dc2, bias_acc) stay strictly 256B-aligned even for odd batch sizes.
    const std::size_t tok_meta = ((b * 40U) + 63U) & ~std::size_t{63U};
    const std::size_t b_aligned = (b + 63U) & ~std::size_t{63U};
    const std::size_t perm_meta = b_aligned + 128U;  // len_perm[B] (padded) + len_hist[128]
    if (!for_training) {
        return 4U * m * d + 4U * b * d + tok_meta + perm_meta;
    }
    return 8U * m * d + 8U * b * d + 2U * tok_meta + perm_meta;
}

inline EventGruWorkspace bind_event_gru_workspace(
    float* base,
    const EventGruConfig& cfg,
    bool for_training
) {
    const auto b = static_cast<std::size_t>(cfg.batch);
    const auto d = static_cast<std::size_t>(cfg.dim);
    const std::size_t bd = b * d;
    const std::size_t md = bd * static_cast<std::size_t>(cfg.max_len);
    const std::size_t tok_meta = ((b * 40U) + 63U) & ~std::size_t{63U};
    const std::size_t b_aligned = (b + 63U) & ~std::size_t{63U};

    EventGruWorkspace ws{};
    float* p = base;
    ws.c2_act = p;
    p += md;
    ws.x_gates = p;
    p += 3U * md;
    ws.h_cur = p;
    p += bd;
    ws.h_gates = p;
    p += 3U * bd;
    ws.tok_cnt = reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(p));
    p += tok_meta;
    ws.len_perm = reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(p));
    p += b_aligned;
    ws.len_hist = reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(p));
    p += 128U;
    if (for_training) {
        ws.tok_last_t = reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(p));
        p += tok_meta;
        ws.d_pre_h = p;
        p += 3U * md;
        ws.nh_or_dc2 = p;
        p += md;
        ws.bias_acc = p;
    }
    return ws;
}

inline std::size_t v72_event_gru_step_workspace_floats(const EventGruConfig& cfg) {
    return 7U * static_cast<std::size_t>(cfg.batch) * static_cast<std::size_t>(cfg.dim);
}

inline EventGruStepWorkspace bind_event_gru_step_workspace(float* base, const EventGruConfig& cfg) {
    const std::size_t bd = static_cast<std::size_t>(cfg.batch) * static_cast<std::size_t>(cfg.dim);
    return EventGruStepWorkspace{base, base + bd, base + 4U * bd};
}

struct EventGruFwdViews {
    const std::uint32_t* events_u32 = nullptr;  // [B, max_len] packed PublicEventV72
    const std::int32_t* event_lens = nullptr;  // [B] valid event count in [0..max_len]
    float* out_tokens_2d = nullptr;  // [B, 39, 2*D] (mean_pool || last_pool per token)
    // Optional training cache (time-major [max_len, B, D] / [max_len, B, 3*D]):
    float* cache_x0 = nullptr;  // [max_len, B, D]
    float* cache_c1 = nullptr;  // [max_len, B, D]
    float* cache_c2 = nullptr;  // [max_len, B, D]
    float* cache_h = nullptr;  // [max_len, B, D]
    float* cache_gates = nullptr;  // [max_len, B, 3*D] (r, z, n_tilde)
};

struct EventGruGradViews {
    const std::uint32_t* events_u32 = nullptr;  // [B, max_len]
    const std::int32_t* event_lens = nullptr;  // [B]
    const float* d_out_tokens_2d = nullptr;  // [B, 39, 2*D]
    const float* cache_x0 = nullptr;
    const float* cache_c1 = nullptr;
    const float* cache_c2 = nullptr;
    const float* cache_h = nullptr;
    const float* cache_gates = nullptr;
    float* d_emb_table = nullptr;  // [66, D]
    float* d_dw1_w = nullptr;  // [K, D]
    float* d_dw1_b = nullptr;  // [D]
    float* d_dw2_w = nullptr;  // [K, D]
    float* d_dw2_b = nullptr;  // [D]
    float* d_gru_wx = nullptr;  // [D, 3*D]
    float* d_gru_wh = nullptr;  // [D, 3*D]
    float* d_gru_bx = nullptr;  // [3*D]
    float* d_gru_bh = nullptr;  // [3*D]
};

// O(1) incremental rollout state per active game (no history re-scan!).
struct EventGruStepViews {
    const std::uint32_t* new_event_u32 = nullptr;  // [B] single packed PublicEventV72
    const std::uint8_t* active_mask = nullptr;  // [B] 1=advance, 0=skip
    float* ring_x0 = nullptr;  // [B, 5, D] causal ring buffer for DW1
    float* ring_c1 = nullptr;  // [B, 5, D] causal ring buffer for DW2
    std::int32_t* step_idx = nullptr;  // [B] monotonic step counter
    float* h_state = nullptr;  // [B, D] GRU hidden state
    float* tok_sum = nullptr;  // [B, 39, D] running scatter-sum
    std::int32_t* tok_cnt = nullptr;  // [B, 39] running scatter-count
    float* tok_last = nullptr;  // [B, 39, D] latest event state per token
};

void launch_v72_event_gru_fwd(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

void launch_v72_event_gru_bwd(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

void launch_v72_event_gru_step(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruStepViews& v,
    const EventGruStepWorkspace& ws,
    cudaStream_t stream
);

}  // namespace hydra3::v72
