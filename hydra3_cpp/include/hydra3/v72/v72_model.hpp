#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/opt_muon_v72.hpp"
#include "hydra3/v72/v72_config.hpp"

namespace hydra3::v72 {

inline constexpr int kV72MaxDepth = 16;
inline constexpr int kV72MaxAttnResQueries = 2 * kV72MaxDepth + 1;
inline constexpr int kV72BeliefRank = 128;
inline constexpr int kV72LayersPerAttnResBlock = 2;

struct V72TensorSlice {
    std::string name;
    std::size_t offset = 0U;  // element offset in master_f32 / weight_bf16 / grad_f32
    std::size_t numel = 0U;
    std::vector<std::size_t> shape;
};

struct V72MuonMatrixSpec {
    std::size_t offset = 0U;
    int rows = 0;
    int cols = 0;
    int num_slices = 1;
    bool col_slices = false;  // true for column-sliced per-head w_o [W, H * d_head]
    bool is_attn_head = false;  // true for w_qgkv & w_o (per-head Pion23 when Pion enabled)
    bool is_row_sphere = false;  // true for critic.w_sb1 & critic.w_sb2 (SimBaV2 unit-sphere rows)
    bool is_v73_new_layer = false;  // true for zero-init v7.3 scorer.w_hero_seat
    std::size_t radius_off_whole = 0U;  // offset in hyperball_radii_f32 for whole-matrix slices
    std::size_t radius_off_perhead = 0U;  // offset in hyperball_radii_f32 for per-head slices
};

template <typename T>
struct V72LayerPtrs {
    T* gamma_pre_attn = nullptr;  // [W]
    T* w_qgkv = nullptr;  // [4*W, W] (Muon 4-slice: Q, G, K, V)
    T* gamma_q = nullptr;  // [W]
    T* gamma_k = nullptr;  // [W]
    T* b_graph = nullptr;  // [H, 16] (nullable if !enable_graph_bias)
    T* w_o = nullptr;  // [W, W] (Muon 1-slice)
    T* gamma_pre_ffn = nullptr;  // [W]
    T* w_gate_up = nullptr;  // [2*F, W] (Muon 2-slice: Gate, Up)
    T* w_down = nullptr;  // [W, F] (Muon 1-slice)
};

template <typename T>
struct V72ParamPtrs {
    // Stem
    T* w_stem = nullptr;  // [W, wire_width]
    T* w_stem_ext = nullptr;  // optional [W, 16] (wire_version >= 7)
    T* pos_emb = nullptr;  // [39, W]
    T* gamma_stem = nullptr;  // [W]

    // Event-GRU (FP32 master & BF16 mirror; Event-GRU kernels read FP32 params directly)
    T* eg_emb_table = nullptr;  // [66, D_e]
    T* eg_dw1_w = nullptr;  // [5, D_e]
    T* eg_dw1_b = nullptr;  // [D_e]
    T* eg_dw2_w = nullptr;  // [5, D_e]
    T* eg_dw2_b = nullptr;  // [D_e]
    T* eg_gru_wx = nullptr;  // [D_e, 3*D_e]
    T* eg_gru_wh = nullptr;  // [D_e, 3*D_e]
    T* eg_gru_bx = nullptr;  // [3*D_e]
    T* eg_gru_bh = nullptr;  // [3*D_e]
    T* eg_w_out_proj = nullptr;  // [W, 2*D_e] (projects [B, 39, 2*D_e] -> [B, 39, W])

    // Backbone layers, loop embeddings & AttnRes
    V72LayerPtrs<T> layers[kV72MaxDepth]{};
    T* attnres_q[kV72MaxAttnResQueries]{};  // [W] each
    T* loop_emb[kV72MaxRecLoops]{};  // [W] each (for loop pass p >= 1)
    T* gamma_final = nullptr;  // [W]

    // Cleaned Edit Scorer (Policy Head for Actor; Deep Action-Value Q-Head for PrivQCritic)
    T* w_tile_prim = nullptr;  // [W, W] (Muon)
    T* w_tile_edit = nullptr;  // [W, W] (Muon)
    T* w_seat = nullptr;  // [W, W] (Muon)
    T* w_glob = nullptr;  // [W, W] (Muon)
    T* w_hero_seat = nullptr;  // optional [W, W] (Muon, wire_version >= 7)
    T* kind_emb = nullptr;  // [13, W]
    T* scal_emb = nullptr;  // [14, W]
    T* null_prim = nullptr;  // [W]
    T* null_seat = nullptr;  // [W]
    T* edit_cnt_emb = nullptr;  // [4, W]
    T* edit_red_emb = nullptr;  // [W]
    T* chi_geom_emb = nullptr;  // optional [3, W] (wire_version >= 7)
    T* w_cand_feat = nullptr;  // optional [W, 16] (wire_version >= 7)
    T* w_cand_direct = nullptr;  // optional [13, 16] FP32 uncapped (Actor M4b)
    T* b_scorer = nullptr;  // [W]
    T* w_scorer_mid = nullptr;  // [W, W] (Muon)
    T* b_scorer_mid = nullptr;  // [W]
    T* w_scorer_out = nullptr;  // [W]
    T* b_scorer_out = nullptr;  // [1]
    T* w_q_rank4 = nullptr;  // [4, W] (PrivQCritic distributional per-action 4-rank head)
    T* b_q_rank4 = nullptr;  // [4]
    // ADR-V72-038 (VR-1C): optional 3-opponent relative-seat Q-rank4 head (r in {1,2,3} x 4 ranks)
    T* w_q_rank4_opp = nullptr;  // [12, W] (allocated iff enable_qboost_4seat)
    T* b_q_rank4_opp = nullptr;  // [12]
    // ABC-1b: optional Actor on-policy Q_pub rank4 auxiliary head (train-only; 0.0 ms eval/rollout)
    T* w_q_pub_rank4 =
        nullptr;  // [4, W] (allocated iff !is_priv_qcritic && enable_actor_q_pub_rank4)
    T* b_q_pub_rank4 = nullptr;  // [4]

    // PMA-4 + 2-block SimBaV2 4-Seat Critic (+ HL-Gauss 21-bin margin head)
    T* pma_seeds = nullptr;  // [4, W]
    T* w_critic_in = nullptr;  // [W, 4*W] (Muon)
    T* b_critic_in = nullptr;  // [W]
    T* w_sb1 = nullptr;  // [W, W] (Muon, L2-projected)
    T* alpha_sb1 = nullptr;  // [1]
    T* w_sb2 = nullptr;  // [W, W] (Muon, L2-projected)
    T* alpha_sb2 = nullptr;  // [1]
    T* w_rank4 = nullptr;  // [16, W]
    T* b_rank4 = nullptr;  // [16]
    T* w_hlgauss = nullptr;  // [21, W]
    T* b_hlgauss = nullptr;  // [21]

    // Belief Heads (Actor only: B1_CD1 [4, 37] + B2a wait [3, 34] + B2b danger [3, 34])
    T* w_b1_seat = nullptr;  // [128, W]
    T* w_b1_tile = nullptr;  // [128, W]
    T* w_b1_red5 = nullptr;  // [3*128, W]
    T* b1_bias = nullptr;  // [4, 37]
    T* w_b2_wait = nullptr;  // [3, W]
    T* b_b2_wait = nullptr;  // [3]
    T* w_b2_danger = nullptr;  // [3, W]
    T* b_b2_danger = nullptr;  // [3]
    // Optional Actor v7.3/7.4 auxiliary heads (zero inference cost; M4c CandTarget + ReadingTarget)
    T* w_cand_target = nullptr;  // optional [4, W] (cand_target.w)
    T* b_cand_target = nullptr;  // optional [4] (cand_target.b)
    T* w_read_opp = nullptr;  // optional [8, W] (reading.w_opp_seat)
    T* b_read_opp = nullptr;  // optional [8] (reading.b_opp_seat)
    T* w_read_tile = nullptr;  // optional [3, W] (reading.w_tile_dpts)
    T* b_read_tile = nullptr;  // optional [3] (reading.b_tile_dpts)
};

struct V72ModelParams {
    V72ModelConfig cfg{};
    bool enable_qboost_4seat =
        false;  // VR-1C: optional [12, W] opp Q-rank4 head (zero-init compat)
    std::size_t muon_numel = 0U;  // Region A: [0 .. muon_numel)
    std::size_t adamw_numel = 0U;  // Region B: [muon_numel .. total_numel), padded to multiple of 4
    std::size_t total_numel = 0U;

    float* master_f32 = nullptr;
    __nv_bfloat16* weight_bf16 = nullptr;
    float* grad_f32 = nullptr;
    float* ema_f32 = nullptr;  // optional, allocated when init_ema=true
    float* init_f32 = nullptr;  // optional frozen W_0 snapshot for 48h L2-Init (arXiv:2308.11958)
    std::uint8_t* adam_live_lane_mask4 = nullptr;  // [adamw_numel / 4] bits 0..3 = live param lanes
    std::uint8_t* adam_wd_lane_mask4 = nullptr;  // [adamw_numel / 4] bits 0..3 = WD-eligible lanes
    std::uint8_t* adam_v73_lane_mask4 =
        nullptr;  // [adamw_numel / 4] bits 0..3 = v7.3 zero-init new-layer lanes
    float* hyperball_radii_f32 = nullptr;  // [hyperball_radii_count] initial per-slice ||W_0||_F
    std::size_t hyperball_radii_count = 0U;

    V72ParamPtrs<float> f32{};
    V72ParamPtrs<__nv_bfloat16> bf16{};
    V72ParamPtrs<float> grad{};
    V72ParamPtrs<float> ema{};

    std::vector<V72TensorSlice> slices;
    std::vector<V72MuonMatrixSpec> muon_specs;

    V72ModelParams() = default;
    ~V72ModelParams();
    V72ModelParams(const V72ModelParams&) = delete;
    V72ModelParams& operator=(const V72ModelParams&) = delete;
    V72ModelParams(V72ModelParams&&) noexcept;
    V72ModelParams& operator=(V72ModelParams&&) noexcept;

    void allocate_and_init(
        const V72ModelConfig& config,
        std::uint64_t seed = 42ULL,
        bool init_ema = true,
        bool enable_qboost_4seat_opt = false
    );
    void free_all() noexcept;
    void zero_grad(cudaStream_t stream) const;
    void sync_bf16_from_f32(cudaStream_t stream) const;
    void sync_bf16_from_ema(cudaStream_t stream) const;
    void update_ema(float beta, cudaStream_t stream) const;
    void refresh_hyperball_radii(cudaStream_t stream = nullptr) const;
    void snapshot_init_f32(cudaStream_t stream = nullptr);
    void save_init_safetensors(
        const std::string& path,
        const std::map<std::string, std::string>* metadata = nullptr
    ) const;
    void load_init_safetensors(const std::string& path);

    void save_safetensors(
        const std::string& path,
        bool use_ema = false,
        const std::map<std::string, std::string>* metadata = nullptr
    ) const;
    void load_safetensors(const std::string& path, bool load_into_ema = false) const;
    // Warm-starts a PrivQCritic from a pretrained Actor with identical backbone geometry:
    // copies all matching trunk/Event-GRU/scorer/critic tensors, copies actor.stem.w[:, 0..111]
    // with zero-init on privileged cols 112..127, and keeps Q-output weights zero-initialized.
    void init_privq_from_actor(const V72ModelParams& actor, cudaStream_t stream = nullptr) const;
};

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

struct V72ModelWorkspace {
    V72ModelConfig cfg{};
    bool enable_qboost_4seat = false;
    int max_batch = 0;
    int max_cands = 0;
    bool inference_only = false;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* cublas_ws = nullptr;
    std::size_t cublas_ws_bytes = 0U;
    cudaStream_t active_stream = nullptr;
    float* eg_ws_buf = nullptr;
    std::size_t eg_ws_floats = 0U;

    // Saved activations for backward (flat device arena)
    void* arena = nullptr;
    std::size_t arena_bytes = 0U;

    // Pointers carved inside arena
    __nv_bfloat16* x_wire_bf16 = nullptr;  // [B*39, wire_width]
    __nv_bfloat16* x_ext_bf16 = nullptr;  // optional [B*39, 16] (wire_version >= 7)
    __nv_bfloat16* stem_spatial = nullptr;  // [B*39, W]
    __nv_bfloat16* stem_pre = nullptr;  // [B*39, W]
    __nv_bfloat16* stem_norm = nullptr;  // [B*39, W]
    float* stem_rstd = nullptr;  // [B*39]
    float* eg_tokens_2d_f32 = nullptr;  // [B*39, 2*D_e]
    __nv_bfloat16* eg_tokens_2d_bf16 = nullptr;  // [B*39, 2*D_e]
    __nv_bfloat16* eg_proj_bf16 = nullptr;  // [B*39, W]
    float* eg_cache_x0 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_c1 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_c2 = nullptr;  // [T_max, B, D_e]
    float* eg_cache_h = nullptr;  // [T_max, B, D_e]
    float* eg_cache_gates = nullptr;  // [T_max, B, 3*D_e]

    // Residual / BlockAttnRes snapshots: [2*D + 1] buffers of [B*39, W] BF16
    // slot 0 = stem_norm, slot 2*l+1 = after attn l, slot 2*l+2 = after ffn l
    __nv_bfloat16* res_hist[2 * kV72MaxDepth + 1]{};
    __nv_bfloat16* ar_out[2 * kV72MaxDepth + 1]{};  // [B*39, W]
    float* ar_alpha[2 * kV72MaxDepth + 1]{};  // [B*39, 8]
    float* ar_rstd[2 * kV72MaxDepth + 1]{};  // [B*39, 8]

    // Per-layer saved intermediates
    __nv_bfloat16* ln_attn_out[kV72MaxDepth]{};  // [B*39, W]
    float* ln_attn_rstd[kV72MaxDepth]{};  // [B*39]
    __nv_bfloat16* qgkv[kV72MaxDepth]{};  // [B*39, 4*W]
    __nv_bfloat16* q_norm[kV72MaxDepth]{};  // [B*39, W]
    __nv_bfloat16* k_norm[kV72MaxDepth]{};  // [B*39, W]
    float* rstd_q[kV72MaxDepth]{};  // [B*39, H]
    float* rstd_k[kV72MaxDepth]{};  // [B*39, H]
    __nv_bfloat16* attn_raw[kV72MaxDepth]{};  // [B*39, W]
    __nv_bfloat16* attn_gated[kV72MaxDepth]{};  // [B*39, W]
    float* attn_lse[kV72MaxDepth]{};  // [B*39, H]
    __nv_bfloat16* b_shared[kV72MaxDepth]{};  // [B*H*39*39]

    __nv_bfloat16* ln_ffn_out[kV72MaxDepth]{};  // [B*39, W]
    float* ln_ffn_rstd[kV72MaxDepth]{};  // [B*39]
    __nv_bfloat16* ffn_gu[kV72MaxDepth]{};  // [B*39, 2*F]
    __nv_bfloat16* ffn_act[kV72MaxDepth]{};  // [B*39, F]

    // Final norm & head activations
    __nv_bfloat16* encoded = nullptr;  // [B*39, W]
    float* final_rstd = nullptr;  // [B*39]
    __nv_bfloat16* tiles = nullptr;  // [B*34, W]
    __nv_bfloat16* seats = nullptr;  // [B*4, W]
    __nv_bfloat16* glob = nullptr;  // [B, W]

    // Edit scorer activations
    __nv_bfloat16* tile_prim = nullptr;  // [B*34, W]
    __nv_bfloat16* tile_edit = nullptr;  // [B*34, W]
    __nv_bfloat16* seat_proj = nullptr;  // [B*4, W]
    __nv_bfloat16* glob_proj = nullptr;  // [B, W]
    __nv_bfloat16* hero_seat_proj = nullptr;  // optional [B, W] (wire_version >= 7)
    __nv_bfloat16* sc_hpre = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_hact = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_mid_pre = nullptr;  // [max_cands, W]
    __nv_bfloat16* sc_mid_act = nullptr;  // [max_cands, W]
    float* logits_raw = nullptr;  // [max_cands]
    float* logits_out = nullptr;  // [max_cands]
    float* cand_target_logits = nullptr;  // optional [max_cands, 4] (M4c Actor aux)
    float* actor_q_pub_rank4_logits = nullptr;  // optional [max_cands, 4] (ABC-1b Actor aux)
    float* q_rank4_logits = nullptr;  // [max_cands, 4] (distributional PrivQCritic)
    float* q_rank4_opp_logits = nullptr;  // [max_cands, 12] (VR-1C 3 opp relative seats x 4 ranks)
    float* action_q4_rel = nullptr;  // [max_cands, 4] (VR-1C repriced Q for rel=0..3)

    // Critic activations
    __nv_bfloat16* pma_pooled = nullptr;  // [B*4, W]
    float* pma_attn_w = nullptr;  // [B*4*39]
    __nv_bfloat16* cr_h0 = nullptr;  // [B, W]
    __nv_bfloat16* cr_sb1_res = nullptr;  // [B, W]
    __nv_bfloat16* cr_h1 = nullptr;  // [B, W]
    float* cr_sb1_rstd = nullptr;  // [B]
    __nv_bfloat16* cr_sb2_res = nullptr;  // [B, W]
    __nv_bfloat16* cr_h2 = nullptr;  // [B, W]
    float* cr_sb2_rstd = nullptr;  // [B]
    float* rank4_logits = nullptr;  // [B*16]
    float* hlgauss_logits = nullptr;  // [B*21]

    // Belief activations (Actor)
    float* b1_seat_p = nullptr;  // [B*4*128]
    float* b1_tile_p = nullptr;  // [B*37*128]
    float* b1_logits = nullptr;  // [B*4*37]
    float* b1_probs = nullptr;  // [B*4*37]
    float* b2_wait_logits = nullptr;  // [B*3*34]
    float* b2_danger_logits = nullptr;  // [B*3*34]
    float* read_opp_logits = nullptr;  // optional [B*3*8] (ReadingTarget opp-seat)
    float* read_tile_logits = nullptr;  // optional [B*34*3] (ReadingTarget tile-dpts)

    // Backward scratch buffers (reused layer-by-layer; d_res_hist_base is contiguous)
    __nv_bfloat16* d_res_hist_base = nullptr;
    __nv_bfloat16* d_res_hist[2 * kV72MaxDepth + 1]{};  // [B*39, W] BF16
    float* d_encoded_f32 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_w0 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_w1 = nullptr;  // [B*39, W]
    __nv_bfloat16* d_tmp_4w = nullptr;  // [B*39, 4*W]
    __nv_bfloat16* d_tmp_2f = nullptr;  // [B*39, 2*F]
    __nv_bfloat16* d_tmp_f = nullptr;  // [B*39, F]
    float* d_b_shared_f32 = nullptr;  // [B*H*39*39]

    // Backward scratch for heads
    float* d_logits_f32 = nullptr;  // [max_cands]
    float* d_logits_raw_f32 = nullptr;  // [max_cands]
    float* d_q_rank4_f32 = nullptr;  // [max_cands, 4]
    float* d_q_rank4_opp_f32 = nullptr;  // [max_cands, 12] (VR-1C)
    __nv_bfloat16* d_sc_mid_act = nullptr;  // [max_cands, W]
    __nv_bfloat16* d_sc_mid_pre = nullptr;  // [max_cands, W]
    __nv_bfloat16* d_sc_hact = nullptr;  // [max_cands, W]
    float* d_tile_prim_f32 = nullptr;  // [B*34, W]
    float* d_tile_edit_f32 = nullptr;  // [B*34, W]
    float* d_seat_proj_f32 = nullptr;  // [B*4, W]
    float* d_glob_proj_f32 = nullptr;  // [B, W]
    float* d_hero_seat_proj_f32 = nullptr;  // optional [B, W] (wire_version >= 7)
    __nv_bfloat16* d_tile_prim_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_tile_edit_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_seat_proj_bf16 = nullptr;  // [B*4, W]
    __nv_bfloat16* d_glob_proj_bf16 = nullptr;  // [B, W]
    __nv_bfloat16* d_hero_seat_proj_bf16 = nullptr;  // optional [B, W] (wire_version >= 7)
    float* d_cand_target_f32 = nullptr;  // optional [max_cands, 4]
    float* d_actor_q_pub_rank4_f32 = nullptr;  // optional [max_cands, 4] (ABC-1b)
    float* d_read_opp_f32 = nullptr;  // optional [B*3*8]
    float* d_read_tile_f32 = nullptr;  // optional [B*34*3]
    __nv_bfloat16* d_tiles_bf16 = nullptr;  // [B*34, W]
    __nv_bfloat16* d_seats_bf16 = nullptr;  // [B*4, W]
    __nv_bfloat16* d_glob_bf16 = nullptr;  // [B, W]

    float* d_rank4_f32 = nullptr;  // [B*16]
    float* d_hlgauss_f32 = nullptr;  // [B*21]
    __nv_bfloat16* d_cr_h2 = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_h1 = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_sb_res = nullptr;  // [B, W]
    __nv_bfloat16* d_cr_h0 = nullptr;  // [B, W]
    __nv_bfloat16* d_pma_pooled = nullptr;  // [B*4, W]

    float* d_b1_logits_f32 = nullptr;  // [B*4*37]
    float* d_b1_seat_p_f32 = nullptr;  // [B*4*128]
    float* d_b1_tile_p_f32 = nullptr;  // [B*37*128]
    float* d_b2_wait_f32 = nullptr;  // [B*3*34]
    float* d_b2_danger_f32 = nullptr;  // [B*3*34]
    float* d_eg_tokens_2d_f32 = nullptr;  // [B*39, 2*D_e]
    float* bwd_scalar_scratch = nullptr;  // [8] device-side active mask / B1 scale scratch

    // ARCH-U3: Forward -> backward GH200 layout provenance (prevents silent fallback mismatch).
    bool last_fwd_used_gh200_df1b = false;
    bool last_fwd_used_gh200_eg_bf16 = false;
    bool last_fwd_used_gh200_zero_ar = false;

    // GH200-isolated secondary dW stream + captured backbone chunk graphs (unused on sm_120).
    V72Gh200ExecState gh200_exec;

    V72ModelWorkspace() = default;
    ~V72ModelWorkspace();
    V72ModelWorkspace(const V72ModelWorkspace&) = delete;
    V72ModelWorkspace& operator=(const V72ModelWorkspace&) = delete;
    V72ModelWorkspace(V72ModelWorkspace&&) = delete;
    V72ModelWorkspace& operator=(V72ModelWorkspace&&) = delete;

    void allocate(
        const V72ModelConfig& config,
        int max_b,
        int max_c,
        bool infer_only = false,
        bool enable_qboost_4seat_opt = false
    );
    void free_all() noexcept;
};

struct V72ForwardInput {
    int batch = 0;
    int total_cands = 0;
    const __nv_bfloat16* tokens_bf16 = nullptr;  // [B, 39, wire_width]
    const __nv_bfloat16* tok_ext_bf16 = nullptr;  // optional [B, 39, 16] (wire_version >= 7)
    const __nv_bfloat16* cand_feat_bf16 =
        nullptr;  // optional [total_cands, 16] (wire_version >= 7)
    const std::int8_t* desc_i8 = nullptr;  // [total_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    // Optional Event-GRU stream (when cfg.enable_event_gru && events != nullptr)
    const std::uint32_t* events_u32 =
        nullptr;  // [B, event_stride] (default stride = event_seq_len)
    const std::int32_t* event_lens = nullptr;  // [B]
    int event_seq_len = 0;
    int event_stride =
        0;  // 0 => event_seq_len; set kV72MaxEvents (72) for MahCu packet_v72 buffers
    // Optional CD1 conservation row/col sums (Actor only)
    const float* cd1_row_sums_4 = nullptr;  // [B, 4]
    const float* cd1_col_sums_37 = nullptr;  // [B, 37]
    // Inference-only head-skip flags (default false: zero effect on training/existing callers)
    bool skip_value_head = false;
    bool skip_belief_heads = false;
    bool skip_q_pub_head = false;  // ABC-1b: skip Q_pub_rank4 head during rollout/eval (0.0 ms)
    // Optional dedicated Decision-Regret head output D(w, a) via scorer.w_out when dist_q_rank4
    bool emit_regret_head = false;
    // Payoff vector for distributional PrivQCritic repricing (P(rank | w, a) . q_payoff.u)
    V72PayoffVec q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);
    // R-01: optional per-lane lambda [B] for --multi-lambda + --dist-q-rank4 repricing
    const float* q_lane_lambda_opt = nullptr;
    V72UtilityMode q_utility_mode = V72UtilityMode::TenhouUma;
};

struct V72ForwardOutput {
    const __nv_bfloat16* encoded_bf16 = nullptr;  // [B, 39, W] detached post-final-RMSNorm
    const float* action_logits = nullptr;  // [total_cands] (softcapped policy or linear/repriced Q)
    const float* q_rank4_logits = nullptr;  // [total_cands, 4] (when enable_dist_q_rank4)
    const float* q_rank4_opp_logits = nullptr;  // [total_cands, 12] (when enable_qboost_4seat)
    const float* action_q4_rel = nullptr;  // [total_cands, 4] (when enable_qboost_4seat)
    const float* regret_logits = nullptr;  // [total_cands] (when dist_q_rank4 && emit_regret_head)
    const float* rank4_logits = nullptr;  // [B, 4, 4]
    const float* hlgauss_logits = nullptr;  // [B, 21]
    const float* b1_probs = nullptr;  // [B, 4, 37] (Actor only, if cd1 sums given)
    const float* b1_logits = nullptr;  // [B, 4, 37]
    const float* b2_wait_logits = nullptr;  // [B, 3, 34]
    const float* b2_danger_logits = nullptr;  // [B, 3, 34]
    const float* cand_target_logits = nullptr;  // optional [total_cands, 4] (M4c)
    const float* actor_q_pub_rank4_logits = nullptr;  // optional [total_cands, 4] (ABC-1b)
    const float* read_opp_logits = nullptr;  // optional [B, 3, 8]
    const float* read_tile_logits = nullptr;  // optional [B, 34, 3]
};

struct V72LossTargets {
    // Policy distillation / external policy gradient (Stage-2A All-Actions QPriv + DAPO)
    const float* teacher_logits = nullptr;  // [total_cands]
    const float* external_d_logits_f32 = nullptr;  // [total_cands]
    // Privileged Q-critic candidate regression & distributional 4-rank soft-CE targets
    const float* q_targets = nullptr;  // [total_cands]
    const float* q_mask = nullptr;  // [total_cands] (nullable)
    const float* q_rank4_soft_targets = nullptr;  // [total_cands, 4]
    const float* q_rank4_mask = nullptr;  // [total_cands] (nullable; falls back to q_mask)
    // VR-1C: optional 3-opponent relative-seat (rel=1..3) 4-rank soft-CE targets [total_cands, 12]
    const float* q_rank4_opp_soft_targets = nullptr;  // [total_cands, 12]
    const float* q_rank4_opp_mask = nullptr;  // [total_cands] (chosen-only; nullable)
    // Optional external dL/dQ_u (fork pair-contrast) and dL/dD_regret (G1-DR)
    const float* q_pair_grad_in = nullptr;  // [total_cands]
    const float* regret_grad_in = nullptr;  // [total_cands]
    // 4-seat simultaneous rank targets: hard (0..3, 255=ignore) OR soft [B, 4, 4] probs
    const std::uint8_t* rank4_targets = nullptr;  // [B, 4]
    const float* rank4_soft_targets = nullptr;  // optional [B, 4, 4] (takes precedence if non-null)
    // HL-Gauss 21-bin kyoku point delta target (symmetric [-24000, +24000] pts)
    const float* hlgauss_targets = nullptr;  // [B]
    const float* hlgauss_mask = nullptr;  // optional [B] (1.0=supervise, 0.0=ignore)
    // Belief B1_CD1 true hidden-tile counts [B, 4, 37] and B2 wait/danger [B, 3, 34]
    const float* b1_target_counts = nullptr;  // [B, 4, 37]
    const float* b2_wait_targets = nullptr;
    const float* b2_danger_targets = nullptr;
    // Optional M4c CandTarget [total_cands, 4], ABC-1b Q_pub [total_cands, 4], & ReadingTarget
    const float* cand_target_targets = nullptr;  // [total_cands, 4]
    const float* cand_target_mask = nullptr;  // optional [total_cands]
    const float* d_actor_q_pub_rank4_logits = nullptr;  // optional [total_cands, 4] (ABC-1b)
    const __nv_bfloat16* hlgauss_soft_blend_bf16 = nullptr;  // optional [B, hl_bins] (ABC-2)
    float hlgauss_soft_blend_beta = 0.0F;  // ABC-2: 0 => exact standard HL-Gauss path
    const float* read_opp_targets = nullptr;  // [B, 3, 8]
    const float* read_tile_targets = nullptr;  // [B, 34, 3]
    // Scalar loss weights & hyperparameters (grouped after pointers for minimal padding)
    float distill_temp = 1.5F;
    float distill_weight = 1.0F;
    float q_weight = 0.0F;
    float q_rank4_weight = 0.0F;
    float q_huber_delta = 0.0F;  // >0 => Huber(delta) on primary q_mse (Tier-A VRPO)
    float rank4_weight = 0.5F;
    float hlgauss_weight = 0.25F;
    float b1_weight = 0.2F;
    float b2_wait_weight = 0.1F;
    float b2_danger_weight = 0.1F;
    float b2_pos_weight = 1.0F;  // positive-class BCE weight on sparse B2 targets
    float cand_target_weight = 0.0F;  // M4c CandTarget aux weight
    float read_target_weight = 0.0F;  // ReadingTarget aux weight
    bool cand_target_stop_grad = false;  // true => stop-grad into EditScorer sc_mid_act
    // VR-1D: fix softmax Jacobian vanishing on scalar q_mse / q_pair_grad_in
    bool fix_qmse_jacobian = false;
    // R-01: optional per-lane lambda [B] override for --multi-lambda + --dist-q-rank4
    const float* q_lane_lambda_opt = nullptr;
    V72UtilityMode q_utility_mode = V72UtilityMode::TenhouUma;
};

struct V72StepMetrics {
    float distill_kl_loss = 0.0F;
    float q_mse_loss = 0.0F;
    float rank4_ce_loss = 0.0F;
    float hlgauss_loss = 0.0F;
    float b1_kl_loss = 0.0F;
    float b2_wait_loss = 0.0F;
    float b2_danger_loss = 0.0F;
    float grad_norm = 0.0F;
    bool nonfinite_skipped = false;
};

void v72_model_forward(
    const V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    V72ForwardOutput& out,
    bool train_mode,
    cudaStream_t stream
);

void v72_model_backward_and_loss(
    V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    const V72LossTargets& tgt,
    float* d_loss_slots7,  // [7] device FP32 accumulators (caller zeroes)
    cudaStream_t stream
);

void v72_model_optimizer_step(
    V72ModelParams& params,
    V72OptState& opt,
    V72ModelWorkspace& ws,
    const V72OptConfig& ocfg,
    cudaStream_t stream
);

// Option S3-C: exact 6x suit-symmetry parameter projection across the 4 Region-B suit tensors
// (stem.pos_emb[0..26], stem.w[:, 45..47], event_gru.emb_table[14..40], b_graph).
void v72_project_s3_equiv(V72ModelParams& params, cudaStream_t stream);

// Option S3-C projection applied directly to an auxiliary flat FP32 parameter buffer
// (e.g., Smooth GPA z or recovered primal x) sharing `ref_params.cfg` layout.
void v72_project_s3_equiv_flat(
    const V72ModelParams& ref_params,
    float* flat_f32,
    cudaStream_t stream
);

}  // namespace hydra3::v72
