#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_search.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3::v72 {

// Hydra3 v7.2 Complete Rung-0 .. Rung-4 GPU Test-Time Search Engine.
//   - Rung 0: 0-ply v7.2-54M Actor (~1.0 ms).
//   - Rung 1: 1-ply 4-seat PrivQCritic over K B1_CD1 conserved worlds.
//   - Rung 2: 1-ply 4-seat PrivQCritic over K CUDA-Graphed B-Net v7.2 correlated worlds.
//   - Rung 3: + <0.1 ms Exact Rao-Blackwellized 34-Tile Deal-In Table + Full South-4/West
//             Oorasu Exact pMCPA (Minogashi + Sashikomi + Agariyame/Tobi + liveWall<=3 Keiten).
//   - Rung 4: + Depth-Sweep (D in {1,4,8,12}) v7.2-Fast (13.7M AttnRes-free) Paired-CRN
//             Sequential Gumbel Halving + 4-Seat PrivQCritic Leaf Eval + SPARTA + VoI Allocator.

enum class V72Rung : std::uint8_t {
    Rung0 = 0,
    Rung1B1 = 1,
    Rung2BNet = 2,
    Rung3DealInOorasu = 3,
    Rung4FastHalving = 4,
};

struct V72OorasuState {
    std::int32_t scores[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    std::uint8_t hero_seat = 0U;
    std::uint8_t dealer = 3U;
    std::uint8_t round_num = 7U;  // >= 7 => South-4 / West Oorasu
    std::uint8_t kyotaku = 0U;
    std::uint8_t honba = 0U;
    std::uint8_t live_wall = 20U;
    std::uint8_t can_ron = 0U;
    std::uint8_t can_tsumo = 0U;
    std::uint8_t ron_target_seat = 255U;
    std::int32_t ron_pts = 0;  // exact Ron total points (incl. honba handled explicitly)
    std::int32_t tsumo_basic_pts = 0;  // exact Tsumo basic points (ceil100(1x/2x))
    std::uint8_t disc_keeps_tenpai[34]{};  // 1 if discarding face f leaves hero tenpai
    std::uint8_t is_currently_tenpai = 0U;
    // Exact unrevealed ura-dora generating-function DP (Frontier §2.2, zero leakage!)
    std::uint8_t hero_riichi = 0U;
    std::uint8_t num_ura_slots = 0U;  // revealed omote dora indicator count (1..5)
    float ura_hit_probs[9]{};  // P(H = k) for k=0..7 and tail k>=8 (ura_hit_probs[0]=1 if !riichi)
    std::int32_t ron_pts_by_ura[9]{};  // exact Ron total points (excl. honba) for +k ura-dora
    std::int32_t tsumo_bp_by_ura[9]{};  // exact Tsumo basic points for +k ura-dora
    // Exact 32-bit reachable-ura bitmask DP & AgariOrder.CERTIFIED flags (zero FP rounding)
    std::uint32_t reachable_ura_mask = 1U;
    std::uint8_t ron_cert = 0U;  // AgariCert
    std::uint8_t tsumo_cert = 0U;  // AgariCert
};

inline constexpr float kV72DefaultSearchTau = 0.25F;

struct V72SearchR34Config {
    V72Rung rung = V72Rung::Rung4FastHalving;
    int num_worlds = 256;
    int max_rollout_lanes = 512;  // M_r * K_r Paired-CRN wave size
    int init_shortlist = 8;  // initial candidate actions for Gumbel Sequential Halving
    int rollout_depth = 4;  // D in {1, 4, 8, 12}
    float tau = kV72DefaultSearchTau;  // God-Equation prior KL weight
    float beta = 0.0F;  // God-Equation equilibrium KL weight
    float uma_lambda = 8.5F;  // Tenhou Houou utility U = [+90, +45, 0, -15*lambda] / 90
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;  // tenhou | arena | mean_rank
    float dealin_blend = 0.35F;  // Rao-Blackwellized immediate deal-in risk adjustment weight
    float oorasu_tau = -1.0F;  // Oorasu exact pMCPA tau (<0 => inherit tau, 0 => exact argmax)
    float voi_skip_prob = 0.985F;  // VoI early-exit when top-1 prior >= threshold (non-Oorasu)
    float sparta_z = 2.0F;  // Paired-CRN Welch z threshold for early stopping
    bool use_sparta_guard = false;  // require signed z(best, prior) >= sparta_z before overriding
    bool use_control_variate = true;  // Sec 10 unbiased Q_cheap control variate on Rung-4 rollouts
    // Frontier §1 & §2: Two-phase stratified lethal-tail paired residual, independent Maurer-Pontil
    // empirical Bernstein confirmation, and executable continuation policy portfolio.
    int screen_worlds =
        0;  // > 0 => two-phase lethal-tail stratified Neyman allocation (Theorem F6)
    int confirm_worlds = 0;  // > 0 => independent confirmation batch + empirical Bernstein LCB
    float confirm_delta = 0.05F;  // Maurer-Pontil confidence failure probability delta
    bool enable_policy_portfolio =
        false;  // evaluate {neutral, safety, value} bounded continuations
    bool ataraxos_core = false;  // Clean Ataraxos-Core Rung-4 mode (direct actor, flat CRN wave)
    bool rollout_to_kyoku_end = false;  // Latch rollout lanes on kyoku settlement
    float world_temp = 1.0F;
    float fast_rollout_temp = 0.0F;  // 0.0 => greedy v7.2-Fast continuation
    std::uint64_t rng_seed = 72700ULL;
    bool privq_factorization_a = false;  // VR-1B: strip ura-dora & unify live+dead wall U
    bool enable_agari_certified = true;  // Exact reachable-ura DP CERT_TOP & Tsumo-only CERT_BOTTOM
    bool enable_bayes_reweight = false;  // ESS-tempered Bayesian opponent-action reweighting
    float bayes_ess_floor = 0.45F;  // Auto-tempering ESS floor ratio in (0, 1]
    float bayes_eps_opp = 0.05F;  // OOD uniform mixture smoothing epsilon in [0, 1)
    int bayes_max_events = 3;  // Max critical causal opponent events (1..3)
    const float* eq_logits_host_opt = nullptr;  // Optional host [A] equilibrium anchor for beta > 0
};

inline void v72_apply_ataraxos_core_defaults(V72SearchR34Config& cfg) noexcept {
    cfg.ataraxos_core = true;
    cfg.tau = 0.03F;
    cfg.oorasu_tau = -1.0F;
    cfg.dealin_blend = 0.0F;
    cfg.voi_skip_prob = 1.01F;
    cfg.use_sparta_guard = false;
    cfg.sparta_z = 0.0F;
    cfg.use_control_variate = false;
    cfg.screen_worlds = 0;
    cfg.confirm_worlds = 0;
    cfg.enable_policy_portfolio = false;
    cfg.init_shortlist = 4;
    cfg.rollout_depth = 12;
}

struct V72OverrideGateRecord {
    int prior_idx = 0;
    int prior_mahcu_action = 0;
    int challenger_idx = 0;
    int challenger_mahcu_action = 0;
    int final_mahcu_action = 0;
    int action_kind_prior = 0;
    int action_kind_challenger = 0;
    bool would_override = false;
    bool did_override = false;
    float prior_top1_prob = 0.0F;
    float prior_top2_prob = 0.0F;
    float prior_entropy = 0.0F;
    float prior_log_gap = 0.0F;
    int num_legal_actions = 0;
    float q_r3_gap = 0.0F;
    float q_r4_gap = 0.0F;
    float god_score_gap = 0.0F;
    float paired_se = 0.0F;
    float paired_z_raw = 0.0F;
    float sparta_z_vs_prior = 0.0F;
    float jensen_gap = 0.0F;
    int worlds_valid = 0;
    int worlds_total = 0;
    int rollout_depth = 0;
    int rollout_plies = 0;
    float tau_used = 0.0F;
    int round_num = 0;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    int hero_rank = 0;
    bool is_oorasu = false;
    int opp_riichi_count = 0;
    bool hero_riichi = false;
    float dealin_prob_prior = 0.0F;
    float dealin_prob_challenger = 0.0F;
    std::uint8_t agari_cert_applied = 0U;  // 0=none, 1=CERT_TOP, 2=CERT_BOTTOM
    float bayes_beta_star = 0.0F;
    float bayes_ess_ratio = 1.0F;
    int bayes_n_events = 0;
    float bayes_ms = 0.0F;
};

struct V72SearchR34Result {
    V72SearchResult base{};
    mahcu::DealInTable34 dealin34{};
    V72OverrideGateRecord override_diag{};
    bool voi_skipped = false;
    bool oorasu_active = false;
    bool stratified_used = false;
    int rounds_run = 0;
    int total_rollout_plies = 0;
    int confirm_worlds_run = 0;
    int best_continuation_policy = 0;  // 0=neutral, 1=safety-tilt, 2=value-tilt
    float sparta_z_top2 = 0.0F;
    float sparta_z_vs_prior = 0.0F;  // signed challenger z vs prior (0 when prior_best wins)
    float confirm_eb_lower = 0.0F;  // paired one-sided Student-t confirmation LCB on (best - prior)
    std::uint8_t agari_cert_applied = 0U;  // 0=none, 1=CERT_TOP, 2=CERT_BOTTOM
    float bayes_beta_star = 0.0F;
    float bayes_ess_ratio = 1.0F;
    int bayes_n_events = 0;
    float bayes_ms = 0.0F;
    float q_r3[125]{};
    float q_r4[125]{};
};

// Compute exact Tenhou normalized rank utility U_lambda(r) in [-lambda/6, +1] for rank r in {0..3}.
float v72_tenhou_rank_util(int rank, float uma_lambda) noexcept;

// Compute placement utility for any V72UtilityMode (TenhouUma, ArenaPlackettLuce, MeanRank).
float v72_rank_util(int rank, V72UtilityMode mode, float uma_lambda) noexcept;

// Exact unrevealed ura-dora generating-function DP (Frontier §2.2, zero leakage):
// computes P(H = h) for h in [0..20] when `num_ura_slots` indicators are drawn without replacement
// from `unseen_face34[34]` and scored against `hero_hand_face34[34]`.
void v72_exact_uradora_hit_dist(
    const int unseen_face34[34],
    const int hero_hand_face34[34],
    int num_ura_slots,
    double out_probs[21]
) noexcept;

// Maurer-Pontil empirical Bernstein lower confidence bound for bounded differences in [-R/2, +R/2]
// (total range R_range > 0, failure probability delta in (0, 1)).
double v72_maurer_pontil_eb_lower(
    const double* diffs,
    int n,
    double range_r,
    double delta = 0.05
) noexcept;

// Finite-population two-phase stratified paired-residual estimator (Frontier Theorem F6):
//   mean_N(c_all) + sum_{h in strata} (N_h / N) * mean_{S_h}(g - c)
double v72_stratified_residual_mean(
    const double* c_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g,
    int n_sampled
) noexcept;

// Matching superpopulation + finite-stratum subsampling standard error for the two-phase
// stratified paired-residual difference estimator:
//   Var(Delta_hat) = sum_h (N_h / N)^2 * [ s^2_{g,h} / N_h + (1 - n_h / N_h) * s^2_{g-c,h} / n_h ]
double v72_stratified_paired_se(
    const double* c_diff_all,
    int n_total,
    const int* stratum_of,
    int num_strata,
    const int* sampled_idx,
    const double* sampled_g_diff,
    int n_sampled
) noexcept;

// Extract public-only V72OorasuState + exact unseen row_sums[4] & col_sums[37] from a MahCu State
// (reads ZERO hidden opponent hands or unseen deck tiles!).
void v72_extract_public_search_state(
    const mahcu::State& st,
    const mahcu::Tables& host_tables,
    V72OorasuState& oorasu_out,
    float row_sums_4_out[4],
    float col_sums_37_out[37]
);

// 1-warp 6-step bisection GPU ESS auto-tempering kernel entry point (STACK: 0):
// finds beta* in [0, 1] maximizing beta subject to ESS(beta*) >= ess_floor_ratio * k_pool.
void v72_bayes_auto_temper_gpu(
    const float* d_log_lik,
    int k_pool,
    float ess_floor_ratio,
    float* d_weights_out,
    float* d_meta2_out,
    cudaStream_t stream = nullptr
);

struct V72R4CompactDescParams {
    const std::int8_t* dense_desc = nullptr;
    const std::int32_t* ev_lens = nullptr;
    const std::uint8_t* latch_done = nullptr;
    const std::uint8_t* roll_done = nullptr;
    std::int8_t* compact_desc = nullptr;
    std::uint32_t* offsets_out = nullptr;
    std::uint8_t* lc_out = nullptr;
    std::uint32_t* d_tc2 = nullptr;
    int lanes = 0;
    std::uint32_t cap_cands = 0U;
};

void v72_r4_compact_desc_run(const V72R4CompactDescParams& params, cudaStream_t stream = nullptr);

class V72SearchR34Engine {
public:
    V72SearchR34Engine() = default;

    ~V72SearchR34Engine() {
        free_all();
    }

    V72SearchR34Engine(const V72SearchR34Engine&) = delete;
    V72SearchR34Engine& operator=(const V72SearchR34Engine&) = delete;
    V72SearchR34Engine(V72SearchR34Engine&&) = delete;
    V72SearchR34Engine& operator=(V72SearchR34Engine&&) = delete;

    void init(
        const V72ModelConfig& actor_cfg,
        const V72ModelConfig& privq_cfg,
        const BNetV72Config& bnet_cfg,
        const V72ModelConfig& fast_cfg,
        const mahcu::TableSet& host_tables,
        int max_worlds = 256,
        int max_rollout_lanes = 512
    );
    void free_all() noexcept;

    // Full end-to-end Rung 0..4 search on a live MahCu State (public view only — zero leakage!).
    V72SearchR34Result search_state(
        const V72ModelParams& actor,
        const V72ModelParams* privq_opt,
        const BNetV72Params* bnet_opt,
        const V72ModelParams* fast_opt,
        const mahcu::State& root_state,
        const V72SearchR34Config& cfg,
        cudaStream_t stream = nullptr
    );

    // Direct GPU Rung-3 Oorasu + Analytical Deal-In evaluation (used for exact Lean-to-C++
    // differential contracts: Minogashi, Sashikomi, Agariyame, Tobi, Tiebreak, Keiten).
    V72SearchR34Result eval_rung3_oorasu_direct(
        const V72OorasuState& oorasu,
        const mahcu::DealInTable34& dealin34,
        const float* h_q_base,
        const float* h_actor_logits,
        const std::int8_t* h_desc_i8,
        int num_actions,
        const V72SearchR34Config& cfg,
        cudaStream_t stream = nullptr
    );

    [[nodiscard]] const std::uint8_t* last_worlds_dev() const noexcept {
        return base_.last_worlds_dev();
    }

private:
    int max_worlds_ = 0;
    int max_roll_lanes_ = 0;
    mahcu::Tables host_tables_view_{};
    V72ModelConfig fast_cfg_{};
    V72ModelConfig privq_cfg_{};

    V72SearchEngine base_;
    std::unique_ptr<mahcu::CudaBatch> batch_root1_;
    std::unique_ptr<mahcu::CudaBatch> batch_worlds_;
    std::unique_ptr<mahcu::CudaBatch> batch_roll_;
    V72ModelWorkspace ws_fast_;
    V72ModelWorkspace ws_leaf_q_;

    // Root-state GPU buffers
    std::uint16_t* d_root_tok71_ = nullptr;
    std::uint16_t* d_root_tok72_ = nullptr;
    std::int8_t* d_root_desc_d_ = nullptr;
    std::int8_t* d_root_desc_c_ = nullptr;
    std::uint32_t* d_root_ev_ = nullptr;
    std::int32_t* d_root_evl_ = nullptr;
    float* d_root_rows4_ = nullptr;
    float* d_root_cols37_ = nullptr;
    std::uint8_t* d_root_forbid_ = nullptr;  // [4 * 37]
    float* d_root_eq_logits_ = nullptr;  // [125]

    // Rung-3 Deal-In + Oorasu buffers
    std::uint8_t* d_opp_hands_ = nullptr;  // [max_K, 3, 34]
    std::uint8_t* d_opp_aka_ = nullptr;  // [max_K, 3, 3]
    std::uint8_t* d_wall_bag_ = nullptr;  // [max_K, 34]
    std::uint8_t* d_wall_aka_ = nullptr;  // [max_K, 3]
    std::uint64_t* d_world_seeds_ = nullptr;  // [max_K]
    int* d_world_perm_ = nullptr;  // [max_K] preallocated valid-world / stratified permutation
    std::uint8_t* h_world_valid_pin_ = nullptr;  // [max_K] pinned host validity flags
    mahcu::DealInTable34* d_dealin34_ = nullptr;
    V72OorasuState* d_oorasu_ = nullptr;
    float* d_r3_q_in_ = nullptr;  // [125]
    float* d_r3_actor_in_ = nullptr;  // [125]
    std::int8_t* d_r3_desc_in_ = nullptr;  // [125 * 16]
    float* d_r3_q_out_ = nullptr;  // [125]
    float* d_r3_sigma_out_ = nullptr;  // [125]
    float* d_r3_meta_out_ = nullptr;  // [4]

    // Rung-4 Paired-CRN Rollout buffers ([max_roll_lanes, ...])
    std::uint16_t* d_roll_tok71_ = nullptr;
    std::uint16_t* d_roll_tok72_ = nullptr;
    std::uint16_t* d_roll_priv_ = nullptr;
    std::int8_t* d_roll_desc_d_ = nullptr;
    std::int8_t* d_roll_desc_c_ = nullptr;
    std::uint32_t* d_roll_offs_ = nullptr;
    std::uint8_t* d_roll_lc_ = nullptr;
    std::uint32_t* d_roll_tc2_ = nullptr;  // [2] {total_cands, max_evlen}
    std::uint32_t* d_roll_ev_ = nullptr;
    std::int32_t* d_roll_evl_ = nullptr;
    std::int32_t* d_roll_acts_ = nullptr;
    std::int32_t* d_cand_mahcu_ = nullptr;  // [16] surviving action codes
    mahcu::LaneRolloutMeta* d_roll_meta_ = nullptr;
    std::uint16_t* d_latched_priv_ = nullptr;  // [max_roll_lanes, 39 * 104]
    mahcu::LaneRolloutMeta* d_latched_meta_ = nullptr;  // [max_roll_lanes]
    std::uint32_t* d_latched_ev_ = nullptr;  // [max_roll_lanes, 72]
    std::int32_t* d_latched_evl_ = nullptr;  // [max_roll_lanes]
    std::uint8_t* d_lane_latched_ = nullptr;  // [max_roll_lanes]
    std::uint8_t* d_roll_done_ = nullptr;  // [max_roll_lanes]
    int* d_roll_world_orig_ = nullptr;  // [max_worlds] canonical original world indices for CRN RNG
    std::uint32_t* d_latch_cnt_ = nullptr;  // [2]: {latched_cnt, max_latched_evlen}
    float* d_leaf_util_ = nullptr;  // [max_roll_lanes]
    // ESS-tempered Bayesian opponent-action reweighting buffers
    float* d_bayes_ll_ = nullptr;  // [max_worlds]
    float* d_bayes_w_ = nullptr;  // [max_worlds]
    float* d_bayes_meta2_ = nullptr;  // [2]: {beta_star, ess_ratio}
    std::int32_t* d_bayes_tgt_act_ = nullptr;  // [max_roll_lanes]
    int* d_bayes_world_idx_ = nullptr;  // [max_roll_lanes]
    std::uint32_t* h_tc2_pin_ = nullptr;
    std::uint32_t* h_latch_cnt_pin_ = nullptr;
    float* h_leaf_util_pin_ = nullptr;
    float* h_q_kxa_pin_ =
        nullptr;  // [max_worlds_ * 125] pinned host slab for Sec 10 control variate
    float* h_bayes_w_pin_ = nullptr;  // [max_worlds_]
    float* h_bayes_meta2_pin_ = nullptr;  // [2]
    std::uint8_t* h_worlds_pin_ = nullptr;  // [max_worlds_ * 148]
    void* h_stage_pin_ = nullptr;  // Pinned host staging for zero-stall async H2D/D2H
};

}  // namespace hydra3::v72
