#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels::v8 {

// Slice 4: 48 B/particle 37-id SWAR, 161-bit / 199-vocab Easy-First MB-GFN,
// canonicalized ReMDM-MH, 8.0 KiB Warp-Slab Gumbel-PiKL, PDL-split MEL-Leaf
// hot/cold queue, 8x8 SH-OPMMD-VR / No-Swap-CE, Blahut-Arimoto MI, and
// Vector JS ponder blend. All 10 kernels are dual-arch portable (STACK: 0).

inline constexpr int kMbgfnStructBlocks = 161;  // 30 shuntsu + 37 koutsu + 37 pairs + 57 taatsu
inline constexpr int kMbgfnSingletons = 37;  // ids 162..198
inline constexpr int kMbgfnVocabSize = 199;  // id 0=EMPTY + 1..161 struct + 162..198 singletons
inline constexpr int kMbgfnMacroSteps = 5;
inline constexpr int kShOpmmdMaxActions = 8;

static_assert(kMbgfnVocabSize == 1 + kMbgfnStructBlocks + kMbgfnSingletons);

// Compact 48-byte 3-opponent particle (3 x 4 u32 SWAR; red-5 flags in kHandZ
// bits 21..23 matching mahcu/cuda/fast_state.hpp).
struct alignas(16) Particle48B {
    std::uint32_t opp_swar[12]{};
};

static_assert(sizeof(Particle48B) == 48U);

// Compact 16-byte SWAR tile multiset for u_rem and WallBag (4 registers).
struct alignas(16) SwarPool16B {
    std::uint32_t words[4]{};
};

static_assert(sizeof(SwarPool16B) == 16U);

// 192-bit mask covering the 161 structured MB-GFN blocks (3 x u64 registers).
struct StructMask161 {
    std::uint64_t w[3]{};
};

static_assert(sizeof(StructMask161) == 24U);

struct RbLsmcConfig {
    int num_tables = 0;
    int num_particles = 128;
    float ess_threshold = 0.5f;
    float defensive_mix = 0.05f;
};

struct RbLsmcViews {
    const Particle48B* particles_in = nullptr;
    const float* log_weights_in = nullptr;
    const float* obs_log_lik = nullptr;
    float* log_weights_out = nullptr;
    float* ess_out = nullptr;
    std::uint8_t* shock_flags_out = nullptr;
};

struct SmcResampleConfig {
    int num_tables = 0;
    int num_particles = 128;
    std::uint64_t rng_seed = 0U;
    float defensive_weight = 0.05f;
};

struct SmcResampleViews {
    const Particle48B* particles_in = nullptr;
    const float* weights_in = nullptr;
    const Particle48B* defensive_particles_opt = nullptr;
    Particle48B* particles_out = nullptr;
    float* weights_out = nullptr;
    std::int32_t* ancestor_idx_out = nullptr;
};

struct MbGfnStepConfig {
    int num_tables = 0;
    int num_particles = 128;
    int macro_step = 0;
    std::uint64_t rng_seed = 0U;
    float temperature = 1.0f;
    bool riichi_factorized_pb = true;
};

struct MbGfnStepViews {
    const float* logits_199 = nullptr;
    const SwarPool16B* u_rem_in = nullptr;
    const std::uint8_t* seat_riichi_mask = nullptr;
    const std::uint8_t* seat_need_tiles = nullptr;
    Particle48B* particles_io = nullptr;
    SwarPool16B* u_rem_out = nullptr;
    StructMask161* active_mask_out = nullptr;
    float* log_pf_pb_out = nullptr;
    std::uint8_t* chosen_block_out = nullptr;
};

struct ReMdmMhConfig {
    int num_tables = 0;
    int num_particles = 128;
    int num_sweeps = 1;
    float remdm_prob = 0.75f;
    std::uint64_t rng_seed = 0U;
};

struct ReMdmMhViews {
    const float* logits_199 = nullptr;
    const SwarPool16B* wall_pool_in = nullptr;
    const std::uint8_t* seat_riichi_mask = nullptr;
    Particle48B* particles_io = nullptr;
    SwarPool16B* wall_pool_io = nullptr;
    float* log_weight_io = nullptr;
    std::uint32_t* accept_count_out = nullptr;
};

struct WarpSlabConfig {
    int num_nodes = 0;
    int num_particles = 128;
    int num_actions = kShOpmmdMaxActions;
    int num_sims = 64;
    float c_pikl = 1.0f;
    float gumbel_scale = 1.0f;
    std::uint64_t rng_seed = 0U;
};

struct WarpSlabViews {
    const Particle48B* particles = nullptr;
    const float* particle_weights = nullptr;
    const float* prior_logits = nullptr;
    const float* leaf_values = nullptr;
    float* q_values_out = nullptr;
    float* policy_out = nullptr;
    std::int32_t* visit_counts_out = nullptr;
    std::uint32_t* cold_queue_idx_out = nullptr;
    std::uint32_t* cold_queue_count_out = nullptr;
};

struct MelRolloutConfig {
    int num_nodes = 0;
    int num_particles = 128;
    int max_ply = 8;
    std::uint64_t rng_seed = 0U;
    float lam_cap_0 = 0.22f;
    float lam_cap_1 = 0.45f;
    float lam_cap_2p = 0.95f;
};

struct MelRolloutViews {
    const Particle48B* particles_in = nullptr;
    const SwarPool16B* wall_in = nullptr;
    const std::uint8_t* n_riichi_locked = nullptr;
    float* hot_ev_out = nullptr;
    std::uint32_t* cold_queue_idx_out = nullptr;
    std::uint32_t* cold_queue_count_out = nullptr;
};

struct MelColdConfig {
    int max_cold_items = 0;
    float lam_cap_0 = 0.22f;
    float lam_cap_1 = 0.45f;
    float lam_cap_2p = 0.95f;
};

struct MelColdViews {
    const std::uint32_t* cold_queue_idx = nullptr;
    const std::uint32_t* cold_queue_count = nullptr;
    const Particle48B* particles = nullptr;
    const float* base_ev = nullptr;
    float* terminal_ev_out = nullptr;
};

struct PonderJsConfig {
    int num_nodes = 0;
    int num_actions = kShOpmmdMaxActions;
    float js_beta = 1.0f;
    float shock_flush_thresh = 0.5f;
};

struct PonderJsViews {
    const float* old_policy = nullptr;
    const float* new_policy = nullptr;
    const std::uint8_t* shock_flags = nullptr;
    float* blended_policy_out = nullptr;
    float* js_div_out = nullptr;
};

struct ShOpmmdConfig {
    int num_subgames = 0;
    int num_actions_a = kShOpmmdMaxActions;
    int num_actions_c = kShOpmmdMaxActions;
    int num_iters = 16;
    float eta = 0.25f;
    float kl_reg = 0.1f;
    bool cross_fit_2fold = true;
};

struct ShOpmmdViews {
    const float* payoff_ac = nullptr;
    const float* prior_a = nullptr;
    const float* prior_c = nullptr;
    const float* control_variate_opt = nullptr;
    float* policy_a_out = nullptr;
    float* policy_c_out = nullptr;
    float* value_out = nullptr;
    float* swap_regret_out = nullptr;
    const float* payoff_fold1_ac_opt = nullptr;
};

struct BlahutMiConfig {
    int num_nodes = 0;
    int num_models = 4;
    int num_actions = kShOpmmdMaxActions;
    int num_iters = 16;
    float eps = 1.0e-7f;
};

struct BlahutMiViews {
    const float* model_policies_ma = nullptr;
    const float* model_weights_m = nullptr;
    float* pooled_policy_out = nullptr;
    float* mi_nats_out = nullptr;
};

void launch_v8_rblsmc_quiet_update(const RbLsmcConfig& c, const RbLsmcViews& v, cudaStream_t s);
void launch_v8_smc_seatwise_resample_rsmc(
    const SmcResampleConfig& cfg,
    const SmcResampleViews& v,
    cudaStream_t stream
);
void launch_v8_mbgfn_easy_first_step(
    const MbGfnStepConfig& c,
    const MbGfnStepViews& v,
    cudaStream_t s
);
void launch_v8_mbgfn_remdm_cross_seat_mh(
    const ReMdmMhConfig& cfg,
    const ReMdmMhViews& v,
    cudaStream_t stream
);
void launch_v8_warp_slab_gumbel_pikl(
    const WarpSlabConfig& c,
    const WarpSlabViews& v,
    cudaStream_t s
);
void launch_v8_warp_slab_mel_rollout_hot(
    const MelRolloutConfig& cfg,
    const MelRolloutViews& v,
    cudaStream_t stream
);
void launch_v8_warp_slab_mel_cold_score(
    const MelColdConfig& cfg,
    const MelColdViews& v,
    cudaStream_t stream
);
void launch_v8_ponder_vector_js_blend(
    const PonderJsConfig& c,
    const PonderJsViews& v,
    cudaStream_t s
);
void launch_v8_sh_opmmd_vr_noswap_ce(const ShOpmmdConfig& c, const ShOpmmdViews& v, cudaStream_t s);
void launch_v8_blahut_arimoto_mi_pool(
    const BlahutMiConfig& c,
    const BlahutMiViews& v,
    cudaStream_t s
);

}  // namespace hydra3::kernels::v8
