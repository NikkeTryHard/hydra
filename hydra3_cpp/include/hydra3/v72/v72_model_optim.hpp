
#pragma once

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model_types.hpp"

namespace hydra3::v72 {

struct V72OptState {
    float* muon_m_f32 = nullptr;  // [muon_numel]
    float* adam_m_f32 = nullptr;  // [adamw_numel]
    float* adam_v_f32 = nullptr;  // [adamw_numel]
    float* grad_norm_sq_dev = nullptr;  // [5]: [0..3] step norm^2, [4] per-gen max norm^2
    std::uint32_t* nonfinite_dev = nullptr;  // [2]: [0] step flag, [1] per-gen nonfinite count
    float* muon_scratch_f32 = nullptr;
    std::size_t muon_scratch_floats = 0U;

    std::size_t muon_numel = 0U;
    std::size_t adamw_numel = 0U;

    V72OptState() = default;
    ~V72OptState();
    V72OptState(const V72OptState&) = delete;
    V72OptState& operator=(const V72OptState&) = delete;
    V72OptState(V72OptState&&) = delete;
    V72OptState& operator=(V72OptState&&) = delete;

    void allocate(const V72ModelParams& params);
    void free_all() noexcept;
    void reset_gen_stats(cudaStream_t stream) const;
};

void v72_accum_opt_gen_stats(
    float* grad_norm_sq5_dev,
    std::uint32_t* nonfinite2_dev,
    cudaStream_t stream
);

struct V72OptConfig {
    float lr_muon = 1.0e-3F;
    float lr_adamw = 3.0e-4F;
    float muon_momentum = 0.95F;
    float muon_wd = 0.01F;
    float adam_beta1 = 0.9F;
    float adam_beta2 = 0.95F;
    float adam_wd = 0.01F;
    float max_grad_norm = 1.0F;
    bool bf16_ns = false;
    V72NsMode ns_mode = V72NsMode::PolarExpress5;
    bool per_head_pion = false;  // true => w_qgkv/w_o per-head Pion23, FFN/scorer Pion32
    bool enable_hyperball = false;  // Frobenius-sphere Hyperball (wd=0) + Muown on w_sb1/2
    bool cautious_mask = false;  // Opt-in Cautious-AdamW masking in Region B
    bool cautious_wd = false;  // Opt-in Cautious WD in Region A (non-hyperball) & Region B
    bool skip_simbav2_proj = false;  // Defer w_sb1/2 L2 proj to Smooth-GPA eq. 12 step
    float event_gru_dw_lr_mult = 5.0F;  // Fan-in-matched LR mult on Event-GRU dw1_w/dw2_w
    float v73_new_layer_lr_mult = 1.0F;  // LR boost on zero-init v7.3 layers (stem.w_ext, etc.)
    float l2_init_wd = 0.0F;  // >0 => L2-Init decay toward params.init_f32 (w_sb1/2 exempt)
    int step_idx = 1;
};

struct V72Gh200ChunkGraphKey {
    const void* arena = nullptr;
    std::size_t arena_bytes = 0U;
    const void* cublas_ws = nullptr;
    std::size_t cublas_ws_bytes = 0U;
    const void* dw_cublas_ws = nullptr;
    const void* weight_bf16 = nullptr;
    const void* grad_f32 = nullptr;  // nullptr for forward graphs
    std::uintptr_t cublas_lt_handle = 0U;
    int dev = 0;
    int b0 = 0;
    int bc = 0;
    int chunk_b = 0;
    int max_batch = 0;
    int wire_width = 0;
    int width = 0;
    int depth = 0;
    int eff_depth = 0;
    int heads = 0;
    int swiglu_ff = 0;
    int event_dim = 0;
    int rec_core_start = 0;
    int rec_core_len = 0;
    int rec_loops = 0;
    std::uint32_t rms_eps_bits = 0U;
    std::uint16_t flags = 0U;
    bool is_priv_qcritic = false;
    bool enable_event_gru = false;
    int wire_version = 6;
    bool directed_graph_bias = false;

    bool operator==(const V72Gh200ChunkGraphKey& o) const noexcept {
        return arena == o.arena && arena_bytes == o.arena_bytes && cublas_ws == o.cublas_ws &&
            cublas_ws_bytes == o.cublas_ws_bytes && dw_cublas_ws == o.dw_cublas_ws &&
            weight_bf16 == o.weight_bf16 && grad_f32 == o.grad_f32 &&
            cublas_lt_handle == o.cublas_lt_handle && dev == o.dev && b0 == o.b0 && bc == o.bc &&
            chunk_b == o.chunk_b && max_batch == o.max_batch && wire_width == o.wire_width &&
            width == o.width && depth == o.depth && eff_depth == o.eff_depth && heads == o.heads &&
            swiglu_ff == o.swiglu_ff && event_dim == o.event_dim &&
            rec_core_start == o.rec_core_start && rec_core_len == o.rec_core_len &&
            rec_loops == o.rec_loops && rms_eps_bits == o.rms_eps_bits && flags == o.flags &&
            is_priv_qcritic == o.is_priv_qcritic && enable_event_gru == o.enable_event_gru &&
            wire_version == o.wire_version && directed_graph_bias == o.directed_graph_bias;
    }
};

struct V72Gh200ChunkGraphEntry {
    V72Gh200ChunkGraphKey key{};
    cudaGraphExec_t exec = nullptr;
    int warmup_hits = 0;
    bool capture_failed = false;
    bool used_df1b = false;
    bool used_zero_ar = false;
};

struct V72Gh200ExecState {
    static constexpr std::size_t kMaxGraphs = 32U;

    int dev = -1;
    bool stream_init_attempted = false;
    cudaStream_t stream_dw = nullptr;
    cublasLtHandle_t dw_cublas_lt = nullptr;
    void* dw_cublas_ws = nullptr;
    std::size_t dw_cublas_ws_bytes = 0U;
    cudaEvent_t ev_ffn_ready[kV72MaxDepth]{};
    cudaEvent_t ev_d2f_ready[kV72MaxDepth]{};
    cudaEvent_t ev_d2f_done[kV72MaxDepth]{};
    cudaEvent_t ev_attn_ready[kV72MaxDepth]{};
    cudaEvent_t ev_d4w_ready[kV72MaxDepth]{};
    cudaEvent_t ev_d4w_done[kV72MaxDepth]{};
    cudaEvent_t ev_aux_ready = nullptr;
    cudaEvent_t ev_dw_chunk_done = nullptr;

    const void* bound_arena = nullptr;
    std::size_t bound_arena_bytes = 0U;
    const void* bound_cublas_ws = nullptr;
    std::uintptr_t bound_cublas_lt = 0U;
    std::vector<V72Gh200ChunkGraphEntry> graphs;

    V72Gh200ExecState() = default;

    ~V72Gh200ExecState() {
        reset();
    }

    V72Gh200ExecState(const V72Gh200ExecState&) = delete;
    V72Gh200ExecState& operator=(const V72Gh200ExecState&) = delete;
    V72Gh200ExecState(V72Gh200ExecState&&) = delete;
    V72Gh200ExecState& operator=(V72Gh200ExecState&&) = delete;

    void clear_graphs() noexcept {
        for (auto& g : graphs) {
            if (g.exec != nullptr) {
                (void)cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
        }
        graphs.clear();
    }

    void ensure_bound(
        const void* cur_arena,
        std::size_t cur_arena_bytes,
        const void* cur_cublas_ws,
        std::uintptr_t cur_cublas_lt = 0U
    ) noexcept {
        if (bound_arena != cur_arena || bound_arena_bytes != cur_arena_bytes ||
            bound_cublas_ws != cur_cublas_ws || bound_cublas_lt != cur_cublas_lt) {
            if (stream_dw != nullptr) {
                (void)cudaStreamSynchronize(stream_dw);
            }
            clear_graphs();
            bound_arena = cur_arena;
            bound_arena_bytes = cur_arena_bytes;
            bound_cublas_ws = cur_cublas_ws;
            bound_cublas_lt = cur_cublas_lt;
        }
    }

    void reset() noexcept {
        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!had_prev) {
            (void)cudaGetLastError();
        }
        const bool need_switch = (dev >= 0 && (!had_prev || prev_dev != dev));
        bool switched = false;
        if (need_switch) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                switched = true;
            } else {
                (void)cudaGetLastError();
            }
        }
        // Drain async dW work before destroying graphs, events, workspace, handle, and stream_dw.
        if (stream_dw != nullptr) {
            (void)cudaStreamSynchronize(stream_dw);
        }
        clear_graphs();
        auto destroy_ev = [](cudaEvent_t& e) noexcept {
            if (e != nullptr) {
                (void)cudaEventDestroy(e);
                e = nullptr;
            }
        };
        for (int l = 0; l < kV72MaxDepth; ++l) {
            destroy_ev(ev_ffn_ready[l]);
            destroy_ev(ev_d2f_ready[l]);
            destroy_ev(ev_d2f_done[l]);
            destroy_ev(ev_attn_ready[l]);
            destroy_ev(ev_d4w_ready[l]);
            destroy_ev(ev_d4w_done[l]);
        }
        destroy_ev(ev_aux_ready);
        destroy_ev(ev_dw_chunk_done);
        if (dw_cublas_ws != nullptr) {
            (void)cudaFree(dw_cublas_ws);
            dw_cublas_ws = nullptr;
        }
        dw_cublas_ws_bytes = 0U;
        if (dw_cublas_lt != nullptr) {
            (void)cublasLtDestroy(dw_cublas_lt);
            dw_cublas_lt = nullptr;
        }
        if (stream_dw != nullptr) {
            (void)cudaStreamDestroy(stream_dw);
            stream_dw = nullptr;
        }
        dev = -1;
        stream_init_attempted = false;
        bound_arena = nullptr;
        bound_arena_bytes = 0U;
        bound_cublas_ws = nullptr;
        bound_cublas_lt = 0U;
        if (switched && had_prev && prev_dev >= 0 && cudaSetDevice(prev_dev) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
};

}  // namespace hydra3::v72
