#pragma once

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

}  // namespace hydra3::v72
