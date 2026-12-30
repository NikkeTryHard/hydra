#pragma once

namespace hydra3::tpu::v8 {

inline constexpr int kRootGateMaxActions = 32;
inline constexpr int kRootGateDescStride = 16;
inline constexpr int kRootGateTokRows = 39;
inline constexpr int kRootGateTokCols = 128;
inline constexpr std::size_t kRootGateTokStride =
    static_cast<std::size_t>(kRootGateTokRows) * static_cast<std::size_t>(kRootGateTokCols);

struct RootGateConfig {
    float margin_thr = 2.0F;
    float threat_margin_thr = -1.0F;
    float hard_gate_b2_danger_thr = 0.0F;
    float min_prior = 0.01F;
    double prior_kl_floor = 0.0;
    int shortlist_m = 4;
    bool agari_certified = true;
    bool collapse_red5_dominated = false;
    bool hard_gate_threat_only = false;
    bool hard_gate_exclude_calm_hero_rc = false;
    bool inject_safe_shortlist = false;
    bool stratify_defensive = false;
    bool oorasu_4th_kl_guard = false;
};

struct RootGateInputs {
    const float* logits = nullptr;  // [B, 32]
    const std::int8_t* desc_bk = nullptr;  // [B, 32, 16]
    const std::int32_t* legal_counts = nullptr;  // [B]
    const std::uint16_t* tok_pub_128 = nullptr;  // [B, 39, 128] BF16 bits
    const float* b2_danger = nullptr;  // optional [B, 3, 34]
    int B = 0;
};

struct RootGateOutputs {
    std::int32_t* chosen = nullptr;  // [B]
    std::int32_t* hard_slots = nullptr;  // [B] prefix [0..n_hard)
    std::int32_t* cands = nullptr;  // [B, shortlist_m] (-1 padded)
    std::int32_t* cand_cnt = nullptr;  // [B]
    double* log_pis = nullptr;  // [B, shortlist_m]
    std::uint8_t* genbutsu_hard = nullptr;  // [B, 3, 34]
    float* cand_tile_mask = nullptr;  // [B, 34]
    std::int32_t* sl_faces = nullptr;  // [B, shortlist_m] (-1 non-discard)
    std::uint8_t* sl_has_non_discard = nullptr;  // [B]
    std::uint8_t* is_s4w_hard = nullptr;  // [B]
    std::int32_t* hero_seats = nullptr;  // [B]
    int n_hard = 0;
    int n_forced = 0;
    int n_injected = 0;
};
}  // namespace hydra3::tpu::v8
