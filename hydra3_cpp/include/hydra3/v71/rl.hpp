#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v71 {

// Constants & Safe Sizing Helpers
inline constexpr std::size_t kPackedTokenBytesV71 = 2080U;
inline constexpr int kGrpInputDim = 7;
inline constexpr int kGrpPermCount = 24;
inline constexpr int kRlLossMetricCount = 28;
inline constexpr int kPfspMaxSubCohorts = 4;

// Slot layout of `d_metrics[kRlLossMetricCount]` from `v71_rl_dapo_cispo_kl_loss_kernel`:
inline constexpr int kRlMetPolLoss = 0, kRlMetValLoss = 1, kRlMetExactAnchorKl = 2;
inline constexpr int kRlMetExactAnchorKlGt05 = 3, kRlMetExactEmaKl = 4, kRlMetEp0InitKl = 5;
inline constexpr int kRlMetClipFrac = 6, kRlMetClipHiFrac = 7, kRlMetClipLoFrac = 8;
inline constexpr int kRlMetRatioMin = 9, kRlMetRatioMax = 10;
inline constexpr int kRlMetEntDiscSum = 11, kRlMetEntDiscCnt = 12;
inline constexpr int kRlMetEntCallSum = 13, kRlMetEntCallCnt = 14;
inline constexpr int kRlMetEntRiiSum = 15, kRlMetEntRiiCnt = 16;
inline constexpr int kRlMetWinProbSum = 17, kRlMetWinChoiceCnt = 18;
inline constexpr int kRlMetActorRows = 19, kRlMetCriticRows = 20, kRlMetChordLoss = 21;
inline constexpr int kRlMetPredValSum = 22, kRlMetTgtValSum = 23, kRlMetValSqErr = 24;
inline constexpr int kRlMetTgtSqSum = 25, kRlMetActiveWeight = 26, kRlMetCriticWeight = 27;

// Step flags (`step_flags[d]`) and action entropy categories:
inline constexpr std::uint8_t kStepFlagRoundStart = 1U << 0U, kStepFlagRiichiDeclared = 1U << 1U;
inline constexpr std::uint8_t kStepFlagOppRiichi = 1U << 2U, kStepFlagIsLeague = 1U << 3U;
inline constexpr std::uint8_t kEntCatDiscard = 0U, kEntCatCall = 1U, kEntCatRiichi = 2U;

[[nodiscard]] constexpr int compute_safe_cand_cap(int max_batch) noexcept {
    return (max_batch > 0) ? (max_batch * kMaxLegalCandsV71) : kMaxLegalCandsV71;
}

// 1. Semi-MDP GPU Rollout Archive (Lossless 2,080 B Tokens + Priv + Beliefs)
struct V71SemiMdpArchive {
    GpuArena arena;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
    int max_games = 0;

    // Decision-level packed observation & metadata:
    std::uint8_t* packed_tokens = nullptr;  // [cap_dec, 2080] lossless packed BF16
    std::int8_t* desc_i8 = nullptr;  // [cap_act, 16] compacted legal descriptors
    std::uint32_t* offsets = nullptr;  // [cap_dec] start row in desc_i8
    std::uint8_t* legal_count = nullptr;  // [cap_dec] 1..40
    std::uint8_t* chosen_idx = nullptr;  // [cap_dec] 0..lc-1
    std::uint16_t* slot = nullptr;  // [cap_dec] game lane index
    std::uint8_t* seat = nullptr;  // [cap_dec] acting seat 0..3
    std::uint8_t* round_id = nullptr;  // [cap_dec] round ordinal (0..15)
    std::uint8_t* step_flags = nullptr;  // [cap_dec] kStepFlag* bitmask
    std::uint8_t* is_win_choice = nullptr;  // [cap_dec] 1 if Ron/Tsumo legal
    std::uint8_t* ent_category = nullptr;  // [cap_dec] 0=disc, 1=call, 2=riichi

    // Behaviour-policy & critic rollout caches:
    float* old_logp = nullptr;  // [cap_dec] behaviour log pi(a|s)
    float* old_value4 = nullptr;  // [cap_dec, 4] behaviour/priv value4 probs
    float* kyoku_term_p4 = nullptr;  // [cap_dec, 4] GRP target at kyoku end

    // Privileged critic + live B1/B2 belief ground-truth targets:
    float* priv_f32 = nullptr;  // [cap_dec, 160] order-invariant priv feats
    std::uint8_t* b1_owner_u8 = nullptr;  // [cap_dec, 34]
    std::uint8_t* b2a_tenpai_u8 = nullptr;  // [cap_dec, 3]
    std::uint64_t* b2b_waits_u64 = nullptr;  // [cap_dec, 3]

    // Trajectory linked-list & computed advantage/return/weight outputs:
    std::int32_t* prev_dec = nullptr;  // [cap_dec] previous dec of same (slot, seat)
    std::int32_t* traj_head = nullptr;  // [max_games * 4] tail dec per (slot, seat)
    float* adv = nullptr;  // [cap_dec] final normalized advantage
    float* ret_v4 = nullptr;  // [cap_dec, 4] critic soft-4-class target
    float* actor_weight = nullptr;  // [cap_dec] 0 for lc==1, >0 for lc>1
    float* critic_weight = nullptr;  // [cap_dec]

    // Dual-anchor per-candidate log-prob caches (exact full-support KL):
    float* anchor_cand_logp = nullptr;  // [cap_act] log pi_bc(k|s)
    float* ema_cand_logp = nullptr;  // [cap_act] log pi_ema(k|s)

    // Episode-level outcomes & device atomic cursors:
    std::int32_t* d_scores4 = nullptr;  // [max_games, 4]
    std::uint8_t* d_ranks4 = nullptr;  // [max_games, 4] 1-based {1..4} from MahCu
    std::uint32_t* d_cursors = nullptr;  // [4]: dec_cur, act_cur, active, overflow
    float* d_sigma_sp = nullptr;  // [2]: sum_sq_sp, count_sp -> sigma_sp

    V71SemiMdpArchive() = default;
    V71SemiMdpArchive(std::uint32_t cap_dec_in, std::uint32_t cap_act_in, int max_games_in);

    void reset_cursors(cudaStream_t stream = nullptr);
};

// 2. Online-Refreshed 24-Perm Markov GRP Table (`v71_grp_markov.cpp`)
struct V71KyokuState {
    std::uint8_t grand_kyoku = 0U;  // 0..15 (round_wind * 4 + kyoku)
    std::uint8_t honba = 0U;
    std::uint8_t kyotaku = 0U;
    std::array<std::int32_t, 4> scores{25000, 25000, 25000, 25000};
};

struct V71KyokuTransition {
    V71KyokuState state{};
    std::array<std::uint8_t, 4> final_ranks{0U, 1U, 2U, 3U};
};

class V71GrpMarkovTable {
public:
    V71GrpMarkovTable() = default;

    // Loads offline H3GRP1\0\0 binary (exact PyTorch/Rust parity with grp_v71.bin).
    void load_h3grp1(const std::filesystem::path& path);
    [[nodiscard]] bool has_offline_model() const noexcept;

    // Evaluates exact 24-perm GRU probabilities (1-step or full kyoku sequence)
    // and reduces to marginal [seat][rank] placement matrix.
    [[nodiscard]] std::array<float, kGrpPermCount> predict_perms_seq(
        const std::vector<V71KyokuState>& seq
    ) const;
    [[nodiscard]] std::array<std::array<float, 4>, 4> predict_marginals(
        const V71KyokuState& st
    ) const;

    // Accumulates self-play kyoku states + final ranks and updates online Markov
    // empirical bucket table (blended with offline GRU via shrinkage prior N0).
    void record_transitions(const std::vector<V71KyokuTransition>& transitions);
    void refresh_online_table(float prior_strength = 64.0F);

    [[nodiscard]] std::size_t online_sample_count() const noexcept {
        return total_samples_;
    }

    // Blended offline + online 4-class placement distribution for seat `s` (0..3).
    [[nodiscard]] std::array<float, 4> seat_placement_probs(
        const V71KyokuState& st,
        int seat
    ) const;

    // Utility scalar u(p4, lambda) = 90*p0 + 45*p1 - 15*lambda*p3 (Tenhou 10d).
    [[nodiscard]] static float placement_utility(
        const std::array<float, 4>& p4,
        float ppo_lambda
    ) noexcept;

private:
    struct GruLayer {
        int in_dim = 0;
        std::vector<double> w_ih;
        std::vector<double> w_hh;
        std::vector<double> b_ih;
        std::vector<double> b_hh;
    };

    static constexpr int kRoundBuckets = 16;
    static constexpr int kDiffBuckets = 25;  // [-24k, +24k] in 2k steps
    static constexpr std::size_t kTableSlots =
        static_cast<std::size_t>(kRoundBuckets) * static_cast<std::size_t>(kDiffBuckets);

    int hidden_ = 0;
    std::vector<GruLayer> layers_;
    std::vector<double> head_w_;
    std::vector<double> head_b_;

    // Empirical counts per (round_bucket, score_diff_bucket) -> [4] rank counts
    std::array<std::array<double, 4>, kTableSlots> bucket_counts_{};
    std::array<double, kTableSlots> bucket_totals_{};
    std::array<std::array<float, 4>, kTableSlots> cached_online_{};
    float online_prior_ = 64.0F;
    std::size_t total_samples_ = 0U;
    bool online_ready_ = false;

    [[nodiscard]] static int bucket_index(const V71KyokuState& st, int seat) noexcept;
};

// 3. RL Advantage, CRN LOO, Dr. GRPO & Loss Kernels (`v71_rl_{adv,loss}.cu`)
namespace kernels {

struct V71RlAdvConfig {
    int num_games = 0;
    int num_decs = 0;
    int crn_group = 1;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    float ppo_lambda = 12.0F;
    float grp_blend = 0.5F;  // blend weight of kyoku-end GRP vs game-end one-hot
    float sigma_floor = 1.0e-4F;
};

struct V71RlAdvViews {
    const std::int32_t* traj_head = nullptr;  // [num_games * 4]
    const std::int32_t* prev_dec = nullptr;  // [num_decs]
    const std::uint8_t* legal_count = nullptr;  // [num_decs]
    const std::uint8_t* round_id = nullptr;  // [num_decs]
    const std::uint8_t* step_flags = nullptr;  // [num_decs]
    const std::uint16_t* slot = nullptr;  // [num_decs]
    const std::uint8_t* seat = nullptr;  // [num_decs]
    const float* old_value4 = nullptr;  // [num_decs, 4]
    const float* kyoku_term_p4 = nullptr;  // optional [num_decs, 4]
    const std::uint8_t* ranks4 = nullptr;  // [num_games, 4] 1-based {1..4} from MahCu
    float* adv_out = nullptr;  // [num_decs]
    float* ret_v4_out = nullptr;  // [num_decs, 4]
    float* actor_weight_out = nullptr;  // [num_decs]
    float* critic_weight_out = nullptr;  // [num_decs]
    float* sigma_sp_buf = nullptr;  // [2]: sum_sq_sp, count_sp
};

void launch_v71_semi_mdp_gae_grp(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_kyoku_crn_loo_shrink(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_dr_grpo_norm(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

struct V71RlLossConfig {
    int batch = 0;
    int cand_cap = 0;
    float clip_lo = 0.20F;  // DAPO Clip-Higher lower eps
    float clip_hi = 0.28F;  // DAPO Clip-Higher upper eps
    bool use_cispo = false;  // CISPO soft-IS mode
    float kl_bc_coef = 0.0F;
    float kl_ema_coef = 0.0F;
    float ent_disc_coef = 0.005F;
    float ent_call_coef = 0.005F;
    float ent_riichi_coef = 0.005F;
    float value_coef = 0.5F;
    float chord_coef = 0.0F;  // policy-only CHORD BC weight (0 by default)
    bool critic_only = false;  // critic warmup: zero actor d_logits
};

struct V71RlLossViews {
    const float* logits = nullptr;  // [cand_cap]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const std::uint8_t* chosen_idx = nullptr;  // [batch]
    const std::uint8_t* is_win_choice = nullptr;  // [batch] 1 => mask entropy to 0
    const std::uint8_t* ent_category = nullptr;  // [batch] 0/1/2
    const float* old_logp = nullptr;  // [batch]
    const float* adv = nullptr;  // [batch]
    const float* actor_weight = nullptr;  // [batch]
    const float* anchor_cand_logp = nullptr;  // optional [cand_cap]
    const float* ema_cand_logp = nullptr;  // optional [cand_cap]
    const float* value_4c = nullptr;  // optional [batch, 4]
    const float* ret_v4 = nullptr;  // optional [batch, 4]
    const float* critic_weight = nullptr;  // optional [batch]
    float* d_logits = nullptr;  // [cand_cap]
    float* d_value_4c = nullptr;  // optional [batch, 4]
    float* d_metrics = nullptr;  // [kRlLossMetricCount]
};

void launch_v71_rl_dapo_cispo_kl_loss(
    const V71RlLossConfig& cfg,
    const V71RlLossViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_ema_update(
    float* d_ema_f32,
    const float* d_src_f32,
    std::size_t numel,
    float decay,
    cudaStream_t stream = nullptr
);

// Unpacks & gathers a minibatch from V71SemiMdpArchive into contiguous trainer buffers.
struct V71MbGatherConfig {
    int batch = 0;
    int cand_cap = 0;
};

struct V71MbGatherViews {
    const std::uint32_t* row_idx = nullptr;  // [batch]
    const std::uint8_t* src_packed_tok = nullptr;  // [cap_dec, 2080]
    const std::int8_t* src_desc = nullptr;  // [cap_act, 16]
    const std::uint32_t* src_off = nullptr;
    const std::uint8_t* src_lc = nullptr;
    const std::uint8_t* src_ch = nullptr;
    const std::uint8_t* src_win = nullptr;
    const std::uint8_t* src_cat = nullptr;
    const float* src_old_logp = nullptr;
    const float* src_adv = nullptr;
    const float* src_aw = nullptr;
    const float* src_cw = nullptr;
    const float* src_ret_v4 = nullptr;
    const float* src_anchor_lp = nullptr;  // optional [cap_act]
    const float* src_ema_lp = nullptr;  // optional [cap_act]
    const float* src_priv = nullptr;  // optional [cap_dec, 160]
    const std::uint8_t* src_b1 = nullptr;  // optional [cap_dec, 34]
    const std::uint8_t* src_b2a = nullptr;  // optional [cap_dec, 3]
    const std::uint64_t* src_b2b = nullptr;  // optional [cap_dec, 3]
    float* dst_tok_f32 = nullptr;  // [batch, 2496]
    std::int8_t* dst_desc = nullptr;  // [cand_cap, 16]
    std::uint32_t* dst_off = nullptr;  // [batch]
    std::uint8_t* dst_lc = nullptr;  // [batch]
    std::uint8_t* dst_ch = nullptr;  // [batch]
    std::uint8_t* dst_win = nullptr;  // [batch]
    std::uint8_t* dst_cat = nullptr;  // [batch]
    float* dst_old_logp = nullptr;  // [batch]
    float* dst_adv = nullptr;  // [batch]
    float* dst_aw = nullptr;  // [batch]
    float* dst_cw = nullptr;  // [batch]
    float* dst_ret_v4 = nullptr;  // [batch, 4]
    float* dst_anchor_lp = nullptr;  // optional [cand_cap]
    float* dst_ema_lp = nullptr;  // optional [cand_cap]
    float* dst_priv = nullptr;  // optional [batch, 160]
    std::uint8_t* dst_b1 = nullptr;  // optional [batch, 34]
    std::uint8_t* dst_b2a = nullptr;  // optional [batch, 3]
    std::uint64_t* dst_b2b = nullptr;  // optional [batch, 3]
    std::uint32_t* dst_total_cands = nullptr;  // [1]
    std::uint32_t* dst_overflow_cnt = nullptr;  // [1]
};

void launch_v71_gather_unpack_mb(
    const V71MbGatherConfig& cfg,
    const V71MbGatherViews& views,
    cudaStream_t stream = nullptr
);

}  // namespace kernels

// 4. Self-Play & M=4 PFSP Multi-Opponent Rollout Collectors
struct V71RolloutStats {
    std::uint32_t decisions = 0U;
    std::uint32_t candidates = 0U;
    std::uint32_t cand_overflows = 0U;
    int games_completed = 0;
    double elapsed_ms = 0.0;
};

class V71RolloutCollector {
public:
    V71RolloutCollector(
        V71ModelConfig actor_cfg,
        int max_games,
        PrecisionMode precision = PrecisionMode::Tf32,
        const V71ModelConfig* priv_critic_cfg = nullptr
    );
    ~V71RolloutCollector();
    V71RolloutCollector(const V71RolloutCollector&) = delete;
    V71RolloutCollector& operator=(const V71RolloutCollector&) = delete;
    V71RolloutCollector(V71RolloutCollector&&) = delete;
    V71RolloutCollector& operator=(V71RolloutCollector&&) = delete;

    V71RolloutStats collect_self_play(
        mahcu::CudaBatch& batch,
        const V71PolicyParams& actor,
        V71PolicyRunner& runner,
        V71SemiMdpArchive& archive,
        const std::uint64_t* h_lane_seeds,
        std::uint64_t sample_seed,
        float temperature,
        const V71PolicyParams* priv_critic = nullptr,
        cudaStream_t stream = nullptr
    );

    // Populates per-candidate log-probs for an anchor/EMA policy over archived decisions.
    void compute_ref_cand_logp(
        const V71PolicyParams& ref_params,
        V71PolicyRunner& runner,
        const V71SemiMdpArchive& archive,
        std::uint32_t num_decs,
        float* d_out_cand_logp,
        cudaStream_t stream = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct V71LeagueSubCohort {
    const V71PolicyParams* opponent = nullptr;
    std::string opp_name;
    int games = 0;
    int focal_seat_offset = 0;
};

struct V71LeagueRolloutStats {
    std::uint32_t focal_decisions = 0U;
    std::uint32_t focal_candidates = 0U;
    std::uint32_t cand_overflows = 0U;
    int total_games = 0;
    std::array<double, kPfspMaxSubCohorts> sub_focal_mean_rank{};
    std::array<int, kPfspMaxSubCohorts> sub_games{};
    double elapsed_ms = 0.0;
};

class V71LeagueRolloutCollector {
public:
    V71LeagueRolloutCollector(
        V71ModelConfig actor_cfg,
        int max_games_per_cohort,
        PrecisionMode precision = PrecisionMode::Tf32,
        const V71ModelConfig* priv_critic_cfg = nullptr
    );
    ~V71LeagueRolloutCollector();
    V71LeagueRolloutCollector(const V71LeagueRolloutCollector&) = delete;
    V71LeagueRolloutCollector& operator=(const V71LeagueRolloutCollector&) = delete;
    V71LeagueRolloutCollector(V71LeagueRolloutCollector&&) = delete;
    V71LeagueRolloutCollector& operator=(V71LeagueRolloutCollector&&) = delete;

    // Runs up to M=4 PFSP sub-cohorts with STRICT symmetric T_opp == T_cand and
    // focal-seat-only archiving (zero opponent decisions written to archive).
    V71LeagueRolloutStats collect_pfsp_cohorts(
        const mahcu::Tables& tables,
        const V71PolicyParams& candidate,
        V71PolicyRunner& runner,
        V71SemiMdpArchive& archive,
        const std::vector<V71LeagueSubCohort>& cohorts,
        std::uint64_t sample_seed,
        float temperature,
        int game_slot_offset,
        const V71PolicyParams* priv_critic = nullptr,
        cudaStream_t stream = nullptr
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 5. 4-Tier PFSP League Pool & Two-Tier Fresh-Seed Evaluator
enum class PfspTier : std::uint8_t {
    Anchor = 0,
    Recent = 1,
    Milestone = 2,
    HardPfsp = 3,
};

struct V71PfspEntry {
    std::string name;
    std::filesystem::path path;
    PfspTier tier = PfspTier::Recent;
    std::uint64_t gen_added = 0U;
    double games_played = 0.0;
    double sum_focal_rank = 0.0;  // lower is better for candidate -> higher is harder opp
    std::unique_ptr<V71PolicyParams> cached;
};

class V71PfspPool {
public:
    explicit V71PfspPool(
        std::filesystem::path league_dir,
        PrecisionMode precision = PrecisionMode::Tf32,
        int max_recent = 12,
        int max_milestone = 16
    );

    void register_anchor(const std::filesystem::path& path, const V71PolicyParams* already_loaded);
    void register_snapshot(const std::filesystem::path& path, std::uint64_t gen, bool is_milestone);
    void scan_directory();

    // Selects up to M=4 diverse opponents (Anchor / Recent / Milestone / Hard-PFSP via Wilson-LCB).
    [[nodiscard]] std::vector<V71LeagueSubCohort> sample_sub_cohorts(
        int total_league_games,
        int num_cohorts,
        std::uint64_t seed,
        cudaStream_t stream = nullptr
    );

    void record_cohort_result(const std::string& opp_name, int games, double focal_mean_rank);

    [[nodiscard]] std::size_t size() const noexcept {
        return entries_.size();
    }

private:
    std::filesystem::path league_dir_;
    PrecisionMode precision_ = PrecisionMode::Tf32;
    int max_recent_ = 12;
    int max_milestone_ = 16;
    const V71PolicyParams* anchor_ptr_ = nullptr;
    std::vector<V71PfspEntry> entries_;

    [[nodiscard]] const V71PolicyParams* ensure_loaded(V71PfspEntry& e, cudaStream_t stream);
    [[nodiscard]] static double wilson_lcb_hardness(double games, double sum_rank) noexcept;
};

struct V71EvalResult {
    EvalResult core{};
    double cand_win_per_game = 0.0;
    double ref_win_per_game = 0.0;
    double d_win = 0.0;
    double d_houjuu = 0.0;
    double cand_opp_riichi_call_rate = 0.0;
    double ref_opp_riichi_call_rate = 0.0;
};

[[nodiscard]] V71EvalResult evaluate_v71_paired_gpu(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision = PrecisionMode::Fp32,
    int cohort_blocks = 64,
    cudaStream_t stream = nullptr
);

// 6. Stage-2 PPO v7.1 CLI Options & Entry Points
struct V71PpoOptions {
    std::filesystem::path init_path, out_path, best_out, anchor_ckpt, grp_path, league_dir;
    std::filesystem::path chord_bc_dir, chord_manifest, val_bc_dir, val_bc_manifest;
    std::string tables_dir = "mahcu/assets";
    PrecisionMode precision = PrecisionMode::Tf32;
    PrecisionMode eval_precision = PrecisionMode::Fp32;
    OptimizerKind optimizer = OptimizerKind::CautiousAdamW;
    std::uint64_t seed = 1ULL;
    int games = 1024, generations = 20, epochs = 1, minibatch = 1024, grad_accum = 2;
    int crn_group = 4, critic_warmup_gens = 2, league_sub_cohorts = 4, grp_refresh_every = 10;
    int snapshot_every = 10, save_every = 5, eval_every = 10;
    int eval_tier1_blocks = 256, eval_tier2_blocks = 1024, eval_tier2_every = 50;
    int eval_cohort_blocks = 64;
    float lr = 1.5e-4F, min_lr = 1.5e-5F, enc_lr_scale = 0.5F, critic_lr_scale = 2.0F;
    float beta1 = 0.9F, beta2 = 0.95F, weight_decay = 0.01F, max_grad_norm = 1.0F;
    float temperature = 1.0F, clip_lo = 0.20F, clip_hi = 0.28F, gamma = 1.0F, gae_lambda = 0.95F;
    float ppo_lambda_p1 = 10.0F, ppo_lambda_p2 = 12.0F, ppo_lambda_p3 = 14.0F;
    float grp_blend = 0.5F, league_frac = 0.45F, kl_bc_coef = 0.04F, kl_ema_coef = 0.02F;
    float ema_decay = 0.995F, ent_disc_coef = 0.004F, ent_call_coef = 0.004F;
    float ent_riichi_coef = 0.004F, value_coef = 0.5F;
    float w_b1_rl = 0.05F, w_b2a_rl = 0.05F, w_b2b_rl = 0.05F, chord_coef = 0.0F;
    bool use_cispo = false, enable_priv_critic = true, reset_opt = false;
    bool eval_at_start = false, telemetry = true;
    std::string run_id;
    std::uint32_t phase_idx = 0U;
    std::vector<std::string> raw_argv;
};

[[nodiscard]] bool should_dispatch_v71_ppo(const std::vector<std::string>& args);
[[nodiscard]] bool should_dispatch_v71_eval(const std::vector<std::string>& args);
[[nodiscard]] V71PpoOptions parse_v71_ppo_options(const std::vector<std::string>& args);
[[nodiscard]] int cmd_ppo_v71(const std::vector<std::string>& args);
[[nodiscard]] int cmd_eval_v71(const std::vector<std::string>& args);

}  // namespace hydra3::v71
