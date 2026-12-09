#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

inline constexpr int kVrpoDiagCount = 4;
inline constexpr int kVrpoDiagSumAdv = 0;
inline constexpr int kVrpoDiagSumAdvSq = 1;
inline constexpr int kVrpoDiagSumQAdv = 2;
inline constexpr int kVrpoDiagCountIdx = 3;
inline constexpr int kVrpoMaxRank = 64;

// Candidate win settlement kind for V71AllLastPmcpaViews::win_kind[cand]
inline constexpr std::uint8_t kAllLastWinSelfOnly = 0U;  // legacy: self += win_delta_pts
inline constexpr std::uint8_t kAllLastWinRon = 1U;  // Ron: self += W+300b+1000K, target -= W+300b
inline constexpr std::uint8_t kAllLastWinTsumo = 2U;  // Tsumo split using win_delta_pts=basic_pts
inline constexpr std::uint8_t kAllLastNoSeat = 255U;  // sentinel: no opponent seat / fallback

// ============================================================================
// 1. VRPO / Q-Boosting (arXiv:2605.19235, Expected SARSA(lambda) + 4-Rank Q)
// ============================================================================
namespace kernels {

struct V71VrpoAdvConfig {
    int num_games = 0;
    int num_decs = 0;
    int cand_cap = 0;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    float ppo_lambda = 12.0F;
    float grp_blend = 0.5F;
    float td_scale = 1.0F;
    bool use_sigma_sp_centered = true;  // true: unit-SP-std w_tilde(lambda); false: raw Tenhou 10d
    float ppo_lambda_lg = -1.0F;  // >= 0 overrides ppo_lambda when kStepFlagIsLeague is set
};

struct V71VrpoAdvViews {
    const std::int32_t* traj_head = nullptr;  // [num_games * 4]
    const std::int32_t* prev_dec = nullptr;  // [num_decs]
    const std::uint32_t* offsets = nullptr;  // [num_decs]
    const std::uint8_t* legal_count = nullptr;  // [num_decs]
    const std::uint8_t* chosen_idx = nullptr;  // [num_decs]
    const std::uint8_t* round_id = nullptr;  // [num_decs]
    const std::uint8_t* step_flags = nullptr;  // [num_decs]
    const float* actor_cand_logp = nullptr;  // [cand_cap] normalized log pi(k|s)
    const float* q_priv_cand = nullptr;  // [cand_cap] privileged Q_priv(s, k)
    const float* kyoku_term_p4 = nullptr;  // optional [num_decs, 4]
    const std::uint8_t* ranks4 = nullptr;  // [num_games, 4] canonical 1-based {1..4}
    float* v_exp_out = nullptr;  // [num_decs]
    float* adv_vrpo_out = nullptr;  // [num_decs]
    float* q_target_out = nullptr;  // [num_decs]
    float* actor_weight_out = nullptr;  // [num_decs]
    float* d_diag_out = nullptr;  // optional [4]: sum_adv, sum_adv_sq, sum_q_adv, count
    const std::uint8_t* honba_id = nullptr;  // optional [num_decs] for renchan resets
};

void launch_v71_vrpo_expected_sarsa_adv(
    const V71VrpoAdvConfig& cfg,
    const V71VrpoAdvViews& views,
    cudaStream_t stream = nullptr
);

struct V71VrpoQHeadConfig {
    int batch = 0;
    int cand_cap = 0;
    int priv_dim = kPrivFeatDim;
    int act_dim = kActionWidth;
    int rank = 32;  // bilinear low-rank factor R (1..64); 0 disables bilinear term
    float ppo_lambda = 12.0F;
    float huber_delta = 10.0F;
    float loss_scale = 1.0F;
    bool use_sigma_sp_centered = true;  // true: w_tilde(lambda); false: raw Tenhou 10d
    float ppo_lambda_lg = -1.0F;  // >= 0 overrides ppo_lambda when kStepFlagIsLeague is set
};

// Bilinear low-rank 4-rank privileged action-value head:
//   z_r(s, a) = b_r + w_priv[r].s + w_act[r].a + (1/sqrt(R)) * (U_priv[r] s) . (U_act[r] a)
//   p_v4(s, a) = softmax_r(z(s, a)),   q_pred(s, a) = p_v4(s, a) . u(ppo_lambda)
// Backward uses 4-class soft-CE when q_target_v4 != nullptr, else Huber loss on q_target.
struct V71VrpoQHeadViews {
    const float* priv_f32 = nullptr;  // [batch, priv_dim]
    const std::int8_t* desc_i8 = nullptr;  // [cand_cap, act_dim] (scaled by 1/32)
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const std::uint8_t* chosen_idx = nullptr;  // [batch]
    const float* w_priv = nullptr;  // [4, priv_dim]
    const float* w_act = nullptr;  // [4, act_dim]
    const float* u_priv = nullptr;  // optional [4, rank, priv_dim]
    const float* u_act = nullptr;  // optional [4, rank, act_dim]
    const float* bias = nullptr;  // [4]
    const float* q_target_v4 = nullptr;  // optional [batch, 4] soft-4-class target
    const float* q_target = nullptr;  // optional [batch] scalar fallback target
    const float* weight = nullptr;  // optional [batch]
    float* q_logits_v4_out = nullptr;  // optional [cand_cap, 4]
    float* q_probs_v4_out = nullptr;  // optional [cand_cap, 4]
    float* q_pred_out = nullptr;  // [cand_cap] scalar linearized Q_lambda(s, a)
    float* d_w_priv = nullptr;  // [4, priv_dim]
    float* d_w_act = nullptr;  // [4, act_dim]
    float* d_u_priv = nullptr;  // optional [4, rank, priv_dim]
    float* d_u_act = nullptr;  // optional [4, rank, act_dim]
    float* d_bias = nullptr;  // [4]
    float* d_loss_out = nullptr;  // optional [1]
    const float* base_logits_v4 = nullptr;  // optional [batch, 4] state residual base logits
    const std::uint8_t* step_flags = nullptr;  // optional [batch] for ppo_lambda_lg dispatch
};

void launch_v71_vrpo_q_head_fwd(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_vrpo_q_head_bwd(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream = nullptr
);

// Zero-overhead actor-epoch recomputation of V_exp(s) = sum_k pi(k|s) * Q_frozen(s, k)
// (Fan & Farina arXiv:2605.19235 Section 4.2).
struct V71VrpoRecomputeConfig {
    int batch = 0;
    int cand_cap = 0;
};

struct V71VrpoRecomputeViews {
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const float* actor_cand_logp = nullptr;  // [cand_cap] updated policy logits/log-probs
    const float* q_priv_cand = nullptr;  // [cand_cap] frozen Q_priv(s, k)
    float* v_exp_out = nullptr;  // [batch]
};

void launch_v71_vrpo_recompute_v_exp(
    const V71VrpoRecomputeConfig& cfg,
    const V71VrpoRecomputeViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_vrpo_build_base_logits(
    const float* kyoku_start_p4,
    const float* old_value4_logits,
    const float* old_value4,
    float* base_logits_out,
    int batch,
    cudaStream_t stream = nullptr
);

void launch_v71_vrpo_blend_adv(
    float* adv_io,
    const float* adv_vrpo,
    const std::uint8_t* legal_count,
    float blend_weight,
    int batch,
    cudaStream_t stream = nullptr
);

// ============================================================================
// 3. Eval-Only GPU-Batched 1-Ply piKL Reranker & Exact MahCu All-Last pMCPA
// ============================================================================
struct V71PiklRerankConfig {
    int batch = 0;
    int cand_cap = 0;
    float tau_pikl = 5.0F;
    float ppo_lambda = 12.0F;
    int top_k = 0;  // <= 0 evaluates all legal candidates
    float gift_relax_scale = 0.0F;  // > 0 relaxes tau_eff via Ganzfried-Sandholm gift margin
    float min_tau_floor = 0.5F;  // minimum tau_eff floor when gift_margin > 0
    float risk_var_coef = 0.0F;  // > 0 penalizes utility variance Var(u | q_1ply_v4)
};

struct V71PiklRerankViews {
    const float* prior_logits = nullptr;  // [cand_cap]
    const float* q_1ply_v4 = nullptr;  // [cand_cap, 4]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const std::uint8_t* cand_mask = nullptr;  // optional [cand_cap] (1=eligible, 0=skip)
    const float* tau_per_dec = nullptr;  // optional [batch] overrides cfg.tau_pikl
    const float* gift_margin = nullptr;  // optional [batch] non-negative gift margin
    float* pikl_logits_out = nullptr;  // optional [cand_cap]
    float* pikl_probs_out = nullptr;  // optional [cand_cap]
    std::uint8_t* chosen_idx_out = nullptr;  // [batch] guaranteed < legal_count[b]
    float* ev_gain_out = nullptr;  // optional [batch] E_pikl[u] - E_prior[u]
    float* kl_out = nullptr;  // optional [batch] D_KL(pi_pikl || pi_prior)
};

void launch_v71_pikl_rerank(
    const V71PiklRerankConfig& cfg,
    const V71PiklRerankViews& views,
    cudaStream_t stream = nullptr
);

struct V71AllLastPmcpaConfig {
    int batch = 0;
    int cand_cap = 0;
    float ppo_lambda = 12.0F;
    float tau_al = 2.0F;  // <= 0 selects pure utility argmax
    int target_score = 30000;  // mahcu::kTargetScore * 100
    int round_limit = 7;  // South 4 (0..7); West 1..4 = 8..11
    int sudden_death_rounds = 4;  // mahcu::kSuddenDeathRounds
    bool enable_tobi = true;
    bool enable_west_round = true;
    bool enable_agariyame = true;
};

struct V71AllLastPmcpaViews {
    const std::int32_t* scores4 = nullptr;  // [batch, 4] in points (e.g. 25000)
    const std::uint8_t* seat = nullptr;  // [batch] acting seat 0..3
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const float* prior_logits = nullptr;  // optional [cand_cap]
    const float* win_prob = nullptr;  // [cand_cap]
    const std::int32_t* win_delta_pts =
        nullptr;  // [cand_cap] (SelfOnly delta, Ron W, or Tsumo basic_pts)
    const float* deal_in_prob = nullptr;  // [cand_cap]
    const std::int32_t* deal_in_delta_pts = nullptr;  // [cand_cap] (negative pts lost, e.g. -8000)
    const float* ryukyoku_p4 = nullptr;  // [cand_cap, 4] (also continuation fallback)
    // Optional exact MahCu Oorasu game-state & 4-seat transfer fields (nullptr = legacy behavior):
    const std::uint8_t* init_wind4 = nullptr;  // optional [batch, 4] (default {0,1,2,3})
    const std::uint8_t* dealer = nullptr;  // optional [batch] (0..3; default 3)
    const std::uint8_t* round_num = nullptr;  // optional [batch] (7=South4, 8..11=West1..4)
    const std::uint8_t* kyotaku = nullptr;  // optional [batch] (riichi sticks, 1000 pts each)
    const std::uint8_t* honba = nullptr;  // optional [batch] (300 Ron / 100 per payer Tsumo)
    const std::uint8_t* win_kind = nullptr;  // optional [cand_cap] (kAllLastWin*)
    const std::uint8_t* win_target_seat = nullptr;  // optional [cand_cap] (0..3 Ron payer)
    const std::uint8_t* deal_in_winner_seat =
        nullptr;  // optional [cand_cap] (0..3 Ron recipient; 255=none)
    const std::uint8_t* ryukyoku_tenpai_mask = nullptr;  // optional [cand_cap] (4-bit mask < 16)
    const float* cont_p4 = nullptr;  // optional [cand_cap, 4] (continuation EV if !game_end)
    // Outputs:
    float* pmcpa_util_out = nullptr;  // optional [cand_cap]
    float* pmcpa_logits_out = nullptr;  // optional [cand_cap]
    std::uint8_t* chosen_idx_out = nullptr;  // [batch] guaranteed < legal_count[b]
};

void launch_v71_all_last_pmcpa(
    const V71AllLastPmcpaConfig& cfg,
    const V71AllLastPmcpaViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_belief_bregman_project(
    const hydra3::kernels::v8::Cd1BregmanConfig& cfg,
    const hydra3::kernels::v8::Cd1FwdViews& views,
    cudaStream_t stream = nullptr
);

}  // namespace kernels

// ============================================================================
// 2. Style Specialists, Main Exploiters & HBR-PSRO(k)-deltaT (`ppo_exploiters.cpp`)
// ============================================================================
enum class ExploiterRole : std::uint8_t {
    MainExploiter = 0,
    StyleMenzen = 1,
    StyleAggro = 2,
    StyleDefense = 3,
};

enum class ExploiterScheduleMode : std::uint8_t {
    JointSharedBuffer = 0,
    IndependentBr = 1,
};

enum class ExploiterInitSource : std::uint8_t {
    BcAnchor = 0,
    MainBest = 1,
};

[[nodiscard]] const char* exploiter_role_name(ExploiterRole role) noexcept;

struct V71StyleShapingConfig {
    ExploiterRole role = ExploiterRole::MainExploiter;
    float call_bonus = 0.0F;
    float riichi_bonus = 0.0F;
    float opp_riichi_call_penalty = 0.0F;
    float deal_in_penalty = 0.0F;
    float clip_abs = 0.25F;
    float target_ppo_lambda = 12.0F;
};

struct V71HbrPsroConfig {
    std::uint64_t independent_br_every_k = 5U;
    double target_delta = 0.15;
    double payoff_range_r = 270.0;
};

[[nodiscard]] V71StyleShapingConfig canonical_style_shaping(ExploiterRole role) noexcept;

[[nodiscard]] float compute_style_shaping_delta(
    const V71StyleShapingConfig& cfg,
    std::uint8_t ent_category,
    std::uint8_t step_flags,
    bool dealt_in
) noexcept;

[[nodiscard]] float compute_style_shaping_for_action_kind(
    const V71StyleShapingConfig& cfg,
    std::int8_t chosen_kind,
    std::uint8_t step_flags,
    bool dealt_in
) noexcept;

struct V71ExploiterSlot {
    std::string id;
    ExploiterRole role = ExploiterRole::MainExploiter;
    std::filesystem::path ckpt_path;
    std::uint64_t cycle = 0U;
    std::uint64_t gens_trained = 0U;
    double eval_delta_pt = 0.0;
    bool promoted = false;
    float target_ppo_lambda = 12.0F;
    float rnr_mix_p = 0.0F;
    std::uint64_t reset_every_gens = 0U;  // 0 => use manager default
    ExploiterInitSource init_source = ExploiterInitSource::BcAnchor;
    double eval_delta_pt_vs_anchor = 0.0;
};

struct V71MatchupStat {
    double ema_delta_pt = 0.0;
    std::uint64_t games = 0U;
};

class V71ExploiterManager {
public:
    V71ExploiterManager(
        std::filesystem::path exploiter_dir,
        std::filesystem::path protected_anchor_path,
        std::filesystem::path protected_main_best_path,
        std::uint64_t reset_every_gens = 40U,
        double promote_min_delta_pt = 0.05,
        V71HbrPsroConfig hbr_cfg = {}
    );

    void register_slot(std::string id, ExploiterRole role);

    [[nodiscard]] std::filesystem::path next_ckpt_path(
        std::string_view id,
        std::uint64_t gen
    ) const;

    [[nodiscard]] bool should_reset(std::string_view id) const;

    void record_step(std::string_view id, double eval_delta_pt);
    void record_anchor_eval(std::string_view id, double eval_delta_pt_vs_anchor);

    std::size_t promote_ready_to_pool(
        V71PfspPool& pool,
        std::uint64_t gen,
        const std::filesystem::path& copy_to_league_dir = {},
        double min_vs_anchor_delta_pt = -1.0e30
    );

    void reset_slot(std::string_view id);

    [[nodiscard]] ExploiterScheduleMode schedule_mode_for_cycle(std::uint64_t cycle) const noexcept;

    [[nodiscard]] std::vector<double> perturbed_meta_weights(
        std::string_view br_slot_id,
        const std::vector<double>& base_sigma
    ) const;

    void record_matchup_payoff(
        std::string_view slot_id,
        std::string_view opp_id,
        double delta_pt,
        int games
    );

    [[nodiscard]] std::vector<double> solve_pm_psro_meta(std::size_t iters = 64U) const;

    [[nodiscard]] const V71HbrPsroConfig& hbr_config() const noexcept {
        return hbr_cfg_;
    }

    [[nodiscard]] const std::vector<V71ExploiterSlot>& slots() const noexcept {
        return slots_;
    }

    [[nodiscard]] const std::filesystem::path& exploiter_dir() const noexcept {
        return exploiter_dir_;
    }

    void save_state_json(const std::filesystem::path& path) const;
    void load_state_json(const std::filesystem::path& path);

private:
    std::filesystem::path exploiter_dir_;
    std::filesystem::path protected_anchor_path_;
    std::filesystem::path protected_main_best_path_;
    std::uint64_t reset_every_gens_ = 40U;
    double promote_min_delta_pt_ = 0.05;
    V71HbrPsroConfig hbr_cfg_{};
    std::vector<V71ExploiterSlot> slots_;
    std::unordered_map<std::string, V71MatchupStat> matchups_;  // key: slot_id + "\n" + opp_id

    void validate_isolated_path(const std::filesystem::path& candidate) const;
    [[nodiscard]] V71ExploiterSlot& find_slot_mut(std::string_view id);
    [[nodiscard]] const V71ExploiterSlot& find_slot(std::string_view id) const;
};

}  // namespace hydra3::v71
