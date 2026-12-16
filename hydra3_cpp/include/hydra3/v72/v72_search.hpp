#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3::v72 {

// Hydra3 v7.2 Rung-0 / Rung-1 / Rung-2 GPU Test-Time Search Engine.
//   - Rung 0: 0-ply v7.2-54M Actor policy logits (~1.0 ms).
//   - Rung 1: 1-ply 4-seat PrivQCritic over K conservation-exact worlds sampled from B1_CD1.
//   - Rung 2: 1-ply 4-seat PrivQCritic over K correlated worlds from CUDA-Graphed B-Net v7.2.
// Combines world-averaged Q_bar(I_t, a) = (1/K) sum_k Q_priv(w_k, a) (anti-strategy-fusion,
// Lean Theorem G4) with Actor prior & optional equilibrium anchor via the exact machine-verified
// Variational God Equation (GodEquation.lean Theorems G0-G5):
//   sigma*(a | I_t) = softmax_a( (tau/(tau+beta))*log pi(a)
//                              + (beta/(tau+beta))*log sigma_eq(a)
//                              + Q_bar(a) / (tau+beta) )

enum class V72SearchMode : std::uint8_t {
    Rung0 = 0,
    Rung1B1 = 1,
    Rung2BNet = 2,
};

struct V72SearchConfig {
    V72SearchMode mode = V72SearchMode::Rung2BNet;
    int num_worlds = 256;
    float tau = 0.25F;  // prior KL regularization (> 0)
    float beta = 0.0F;  // optional equilibrium anchor KL regularization (>= 0)
    float world_temp = 1.0F;  // B-Net / B1 sampling temperature
    std::uint64_t rng_seed = 72600ULL;
    V72PayoffVec q_payoff{};  // payoff vector for distributional 4-rank PrivQCritic repricing
};

struct V72SearchStateInput {
    const __nv_bfloat16* tok_v72_pub_bf16 = nullptr;  // [39, 112] on device
    const std::int8_t* desc_i8 = nullptr;  // [legal_count, 16] on device
    int legal_count = 0;  // 1..125
    const std::uint32_t* events_u32 = nullptr;  // optional [event_len] on device
    int event_len = 0;
    const float* row_sums_4 = nullptr;  // [4] on device (hidden zone counts)
    const float* col_sums_37 = nullptr;  // [37] on device (hidden tile counts)
    const std::uint8_t* forbid_4x37_opt = nullptr;  // optional [4, 37] on device
    const float* eq_logits_opt = nullptr;  // optional [legal_count] on device
};

struct V72SearchResult {
    int num_actions = 0;
    int best_idx = 0;
    int best_mahcu_action = 0;
    float v_god = 0.0F;  // V_{tau,beta}^*(E_w[Q_w])
    float v_clairvoyant = 0.0F;  // E_w[V_{tau,beta}^*(Q_w)] >= v_god (Theorem G4)
    float jensen_gap = 0.0F;  // v_clairvoyant - v_god >= 0
    int riichi_invalid_worlds = 0;  // worlds failing declared-riichi tenpai validation gate
    float sigma_star[125]{};
    float q_bar[125]{};
    float actor_logits[125]{};
};

class V72SearchEngine {
public:
    V72SearchEngine() = default;

    ~V72SearchEngine() {
        free_all();
    }

    V72SearchEngine(const V72SearchEngine&) = delete;
    V72SearchEngine& operator=(const V72SearchEngine&) = delete;
    V72SearchEngine(V72SearchEngine&&) = delete;
    V72SearchEngine& operator=(V72SearchEngine&&) = delete;

    void init(
        const V72ModelConfig& actor_cfg,
        const V72ModelConfig& privq_cfg,
        const BNetV72Config& bnet_cfg,
        const mahcu::TableSet& host_tables,
        int max_worlds = 256
    );
    void free_all() noexcept;

    // Full synchronous search for 1 live decision state (returns exact God-Equation policy).
    V72SearchResult search_decision(
        const V72ModelParams& actor,
        const V72ModelParams* privq_opt,
        const BNetV72Params* bnet_opt,
        const V72SearchStateInput& state,
        const V72SearchConfig& cfg,
        cudaStream_t stream = nullptr
    );

    // Sample K conserved hidden worlds (Rung-1 B1_CD1 or Rung-2 B-Net) + enforce declared-riichi
    // tenpai legality into last_worlds_dev() / last_world_valid_dev(), skipping world injection,
    // descriptor tiling, PrivQCritic forward, and God-Equation reduction.
    // Returns `riichi_invalid_worlds` matching V72SearchResult::riichi_invalid_worlds bit-for-bit.
    int sample_worlds_only(
        const V72ModelParams& actor,
        const BNetV72Params* bnet_opt,
        const V72SearchStateInput& state,
        const V72SearchConfig& cfg,
        cudaStream_t stream = nullptr
    );

    // Direct GPU God-Equation reduction over an externally supplied [K, A] Q-matrix
    // (used for Lean-to-C++ differential contract verification).
    V72SearchResult eval_god_equation_from_q(
        const float* d_q_kxa,
        const float* d_actor_logits,
        const float* d_eq_logits_opt,
        const std::int8_t* d_desc_i8,
        int num_worlds,
        int num_actions,
        float tau,
        float beta,
        cudaStream_t stream = nullptr
    );

    [[nodiscard]] const std::uint8_t* last_worlds_dev() const noexcept {
        return d_worlds_4x37_;
    }

    [[nodiscard]] const std::uint8_t* last_world_valid_dev() const noexcept {
        return d_world_valid_;
    }

    [[nodiscard]] const float* last_q_kxa_dev() const noexcept {
        return last_q_kxa_;
    }

    [[nodiscard]] const __nv_bfloat16* last_tok_priv_dev() const noexcept {
        return d_tok_priv_k_;
    }

private:
    V72ForwardOutput run_actor_forward_single_(
        const V72ModelParams& actor,
        const BNetV72Params* bnet_opt,
        const V72SearchStateInput& state,
        const V72SearchConfig& cfg,
        int num_actions,
        int evlen,
        cudaStream_t stream
    );
    void sample_and_validate_worlds_impl_(
        const V72ForwardOutput& fout_a,
        const BNetV72Params* bnet_opt,
        const V72SearchStateInput& state,
        const V72SearchConfig& cfg,
        int num_worlds,
        cudaStream_t stream
    );

    int max_worlds_ = 0;
    V72ModelConfig actor_cfg_{};
    V72ModelConfig privq_cfg_{};
    BNetV72Config bnet_cfg_{};

    V72ModelWorkspace ws_actor_;
    V72ModelWorkspace ws_privq_;
    BNetV72Workspace ws_bnet_;

    // Device-resident MahCu lookup tables for exact fast_can_win_mask & opp_shanten
    std::uint32_t* d_hand_bits_ = nullptr;
    std::uint32_t* d_shanten_words_ = nullptr;
    std::uint8_t* d_suit_flags_ = nullptr;
    mahcu::Tables d_tables_{};

    // Preallocated zero-malloc search scratch buffers
    std::uint32_t* d_off1_ = nullptr;
    std::uint8_t* d_lc1_ = nullptr;
    std::int32_t* d_evlen1_ = nullptr;
    std::uint8_t* d_worlds_4x37_ = nullptr;  // [max_K, 4, 37]
    std::uint8_t* d_world_valid_ = nullptr;  // [max_K] 1 iff all declared-riichi opps are tenpai
    __nv_bfloat16* d_tok_priv_k_ = nullptr;  // [max_K, 39, 128]
    std::int8_t* d_desc_k_ = nullptr;  // [max_K * 125, 16]
    std::uint32_t* d_offs_k_ = nullptr;  // [max_K]
    std::uint8_t* d_lc_k_ = nullptr;  // [max_K]
    std::uint32_t* d_events_k_ = nullptr;  // [max_K, 72]
    std::int32_t* d_evlens_k_ = nullptr;  // [max_K]
    float* d_out_buf_ = nullptr;  // packed host-readback scratch: 3*125 + 8 floats
    float* h_out_pin_ = nullptr;
    std::uint8_t* h_world_valid_pin_ = nullptr;  // pinned [max_K] world-valid readback scratch
    const float* last_q_kxa_ = nullptr;  // non-owning pointer into ws_privq_.logits_out [K, A]
};

}  // namespace hydra3::v72
