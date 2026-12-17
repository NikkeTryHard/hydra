#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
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
inline constexpr int kRlLossMetricCount = 32;
inline constexpr int kPfspMaxSubCohorts = 4;
inline constexpr int kCrnKeyRounds = 16;
inline constexpr int kCrnKeyHonba = 8;
inline constexpr int kCrnKeyCount = kCrnKeyRounds * kCrnKeyHonba;  // 128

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
inline constexpr int kRlMetEntKanSum = 28, kRlMetEntKanCnt = 29;
inline constexpr int kRlMetAnchorKlFwd = 30, kRlMetAnchorKlJsd = 31;

// Step flags (`step_flags[d]`) and 4-category action entropy buckets:
inline constexpr std::uint8_t kStepFlagRoundStart = 1U << 0U, kStepFlagRiichiDeclared = 1U << 1U;
inline constexpr std::uint8_t kStepFlagOppRiichi = 1U << 2U, kStepFlagIsLeague = 1U << 3U;
inline constexpr std::uint8_t kStepFlagDealtIn = 1U << 4U;
inline constexpr std::uint8_t kEntCatDiscard = 0U, kEntCatCall = 1U;
inline constexpr std::uint8_t kEntCatRiichi = 2U, kEntCatKan = 3U;

[[nodiscard]] constexpr int compute_safe_cand_cap(int max_batch) noexcept {
    return (max_batch > 0) ? (max_batch * kMaxLegalCandsV71) : kMaxLegalCandsV71;
}

// 1. Semi-MDP GPU Rollout Archive (Lossless 2,080 B Tokens + Priv + Beliefs)
struct V71SemiMdpArchive {
    GpuArena arena;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
    int max_games = 0;

    std::uint8_t *packed_tokens = nullptr, *legal_count = nullptr, *chosen_idx = nullptr;
    std::uint8_t *seat = nullptr, *round_id = nullptr, *honba_id = nullptr;
    std::uint8_t *step_flags = nullptr, *is_win_choice = nullptr, *ent_category = nullptr;
    std::int8_t* desc_i8 = nullptr;  // [cap_act, 16] compacted legal descriptors
    std::uint32_t* offsets = nullptr;  // [cap_dec] start row in desc_i8
    std::uint16_t* slot = nullptr;  // [cap_dec] game lane index

    // Behaviour-policy, critic, GRP & score-delta rollout caches:
    float *old_logp = nullptr, *old_value4 = nullptr, *old_value4_logits = nullptr;
    float *kyoku_start_p4 = nullptr, *kyoku_term_p4 = nullptr, *kyoku_score_delta = nullptr;

    // Privileged critic + live B1/B2 belief ground-truth targets:
    float* priv_f32 = nullptr;  // [cap_dec, 160] order-invariant priv feats
    std::uint8_t *b1_owner_u8 = nullptr, *b2a_tenpai_u8 = nullptr;
    std::uint64_t* b2b_waits_u64 = nullptr;  // [cap_dec, 3]

    // Trajectory linked-list & computed advantage/return/weight outputs:
    std::int32_t *prev_dec = nullptr, *traj_head = nullptr;
    float *adv = nullptr, *ret_v4 = nullptr, *actor_weight = nullptr, *critic_weight = nullptr;

    // Dual-anchor per-candidate log-prob caches (exact full-support KL) & optional Phase-5A VRPO
    // behaviour-policy per-candidate log-probs (allocated only when alloc_vrpo_cand_logp=true):
    float *anchor_cand_logp = nullptr, *ema_cand_logp = nullptr, *actor_cand_logp = nullptr;

    // Episode-level outcomes, cursors & all-4-seat CRN kyoku-residual caches:
    std::int32_t* d_scores4 = nullptr;  // [max_games, 4]
    std::uint8_t *d_ranks4 = nullptr, *crn_opp_seen = nullptr;
    std::uint32_t* d_cursors = nullptr;  // [4]: dec_cur, act_cur, active, overflow
    float *d_sigma_sp = nullptr, *crn_kyoku_z = nullptr;
    float *crn_opp_v4_logits = nullptr, *d_crn_stats = nullptr;

    V71SemiMdpArchive() = default;
    V71SemiMdpArchive(
        std::uint32_t cap_dec_in,
        std::uint32_t cap_act_in,
        int max_games_in,
        bool alloc_vrpo_cand_logp = false
    );

    void reset_cursors(cudaStream_t stream = nullptr);
};

// 2. Online-Refreshed 24-Perm Markov GRP Table (`v71_grp_markov.cpp`)
struct V71KyokuState {
    std::uint8_t grand_kyoku = 0U;  // 0..15 (round_wind * 4 + kyoku)
    std::uint8_t honba = 0U;
    std::uint8_t kyotaku = 0U;
    std::array<std::int32_t, 4> scores{25000, 25000, 25000, 25000};
    // init_wind[phys_seat] = initial East-1 wind (0=E, 1=S, 2=W, 3=N) for H3GRP1 seat alignment.
    std::array<std::uint8_t, 4> init_wind{0U, 1U, 2U, 3U};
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
    [[nodiscard]] std::vector<std::array<std::array<float, 4>, 4>> predict_marginals_seq(
        const std::vector<V71KyokuState>& seq
    ) const;

    // Accumulates self-play kyoku states + final ranks and updates online Markov
    // empirical bucket table (blended with offline GRU via shrinkage prior N0).
    void record_transitions(const std::vector<V71KyokuTransition>& transitions);
    void refresh_online_table(float prior_strength = 64.0F);

    [[nodiscard]] std::size_t online_sample_count() const noexcept {
        return total_samples_;
    }

    // Blended doubly-stochastic (sum_r = sum_s = 1) offline+online placement matrix.
    [[nodiscard]] std::array<std::array<float, 4>, 4> predict_blended_marginals(
        const V71KyokuState& st
    ) const;
    [[nodiscard]] std::vector<std::array<std::array<float, 4>, 4>> predict_blended_marginals_seq(
        const std::vector<V71KyokuState>& seq
    ) const;

    // Blended offline + online 4-class placement distribution for seat `s` (0..3).
    [[nodiscard]] std::array<float, 4> seat_placement_probs(
        const V71KyokuState& st,
        int seat
    ) const;

    // Deterministic sigma_SP(lambda)-normalized centered utility w_tilde(lambda).
    [[nodiscard]] static float sigma_sp(float ppo_lambda) noexcept;
    [[nodiscard]] static std::array<float, 4> w_tilde(float ppo_lambda) noexcept;
    [[nodiscard]] static float centered_utility(
        const std::array<float, 4>& p4,
        float ppo_lambda
    ) noexcept;

    // Legacy raw Tenhou 10d utility u(p4, lambda) = 90*p0 + 45*p1 - 15*lambda*p3.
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
    float ppo_lambda = 9.0F;
    float grp_blend = 1.0F;  // 1.0 = pure kyoku-truncated GRP on non-terminal kyokus
    float sigma_floor = 1.0e-4F;
    float ppo_lambda_lg = -1.0F;  // < 0 => same as ppo_lambda; else league-specific lambda
    bool use_sigma_sp_centered = true;  // deterministic sigma_SP(lambda) centered w_tilde
    bool form_b_delta = true;  // Form B: Delta_V=(p-q_k).w_tilde, lc==1 => critic_weight=0
    bool crn_use_ema_beta = false;  // true => cross-gen EMA beta_m (zero finite-sample bias)
    std::array<float, 4> crn_beta_sp{};  // [1..3] = beta_hat_m for m=1,2,3 siblings (SP)
    std::array<float, 4> crn_beta_lg{};  // [1..3] = beta_hat_m for m=1,2,3 siblings (LG)
    float crn_mu_sp = 0.0F;
    float crn_mu_lg = 0.0F;
    // Optional Phase-5B actor-only style shaping (never alters ret_v4_out or crn_kyoku_z):
    float style_call_bonus = 0.0F;
    float style_riichi_bonus = 0.0F;
    float style_opp_riichi_call_penalty = 0.0F;
    float style_deal_in_penalty = 0.0F;
    float style_clip_abs = 0.25F;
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
    float* sigma_sp_buf = nullptr;  // [2]: diagnostic sum_sq_sp, count_sp
    const std::uint8_t* honba_id = nullptr;  // optional [num_decs] for renchan resets
    const float* kyoku_start_p4 = nullptr;  // optional [num_decs, 4] prior q_k
    const float* old_value4_logits = nullptr;  // optional [num_decs, 4] raw delta_z_psi
    float* crn_kyoku_z = nullptr;  // optional [num_games * 4 * kCrnKeyCount] residual E_j
    float* crn_stats_out = nullptr;  // optional [16] sufficient stats for cross-gen EMA
    const std::uint32_t* offsets = nullptr;  // optional [num_decs] for Phase-5B style shaping
    const std::int8_t* desc_i8 = nullptr;  // optional [cand_cap, 16] for Phase-5B style shaping
    const std::uint8_t* chosen_idx = nullptr;  // optional [num_decs] for Phase-5B style shaping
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
    float ent_disc_coef = 0.0008F;
    float ent_call_coef = 0.0012F;
    float ent_riichi_coef = 0.0015F;
    float value_coef = 0.5F;
    float chord_coef = 0.0F;  // strictly off-policy CHORD BC weight (never on-policy)
    bool critic_only = false;  // critic warmup: zero actor d_logits
    float dual_clip = 2.0F;  // DAPO dual-clip floor for adv < 0 (<=0 disables)
    float ent_kan_coef = 0.0010F;  // 4th entropy category (Ankan/Kakan)
    bool residual_critic = false;  // true => softmax(log(q_k + 1e-5) + value_4c)
    float ppo_lambda = 9.0F;  // lambda for critic EV/bias metric projection
    bool chord_off_policy = false;  // true on off-policy human BC minibatch: sg(p*(1-p))
};

struct V71RlLossViews {
    const float* logits = nullptr;  // [cand_cap]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const std::uint8_t* chosen_idx = nullptr;  // [batch]
    const std::uint8_t* is_win_choice = nullptr;  // [batch] 1 => mask entropy to 0
    const std::uint8_t* ent_category = nullptr;  // [batch] 0/1/2/3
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
    const float* kyoku_start_p4 = nullptr;  // optional [batch, 4] prior q_k (residual critic)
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
    const std::uint8_t *src_lc = nullptr, *src_ch = nullptr, *src_win = nullptr, *src_cat = nullptr;
    const float *src_old_logp = nullptr, *src_adv = nullptr, *src_aw = nullptr, *src_cw = nullptr;
    const float *src_ret_v4 = nullptr, *src_anchor_lp = nullptr, *src_ema_lp = nullptr;
    const float* src_priv = nullptr;  // optional [cap_dec, 160]
    const std::uint8_t *src_b1 = nullptr, *src_b2a = nullptr;
    const std::uint64_t* src_b2b = nullptr;  // optional [cap_dec, 3]
    float* dst_tok_f32 = nullptr;  // [batch, 2496]
    std::int8_t* dst_desc = nullptr;  // [cand_cap, 16]
    std::uint32_t* dst_off = nullptr;  // [batch]
    std::uint8_t *dst_lc = nullptr, *dst_ch = nullptr, *dst_win = nullptr, *dst_cat = nullptr;
    float *dst_old_logp = nullptr, *dst_adv = nullptr, *dst_aw = nullptr, *dst_cw = nullptr;
    float *dst_ret_v4 = nullptr, *dst_anchor_lp = nullptr, *dst_ema_lp = nullptr;
    float* dst_priv = nullptr;  // optional [batch, 160]
    std::uint8_t *dst_b1 = nullptr, *dst_b2a = nullptr;
    std::uint64_t* dst_b2b = nullptr;  // optional [batch, 3]
    std::uint32_t *dst_total_cands = nullptr, *dst_overflow_cnt = nullptr;
    const float *src_kyoku_start_p4 = nullptr, *src_score_delta = nullptr;
    float *dst_kyoku_start_p4 = nullptr, *dst_score_delta = nullptr;
};

void launch_v71_gather_unpack_mb(
    const V71MbGatherConfig& cfg,
    const V71MbGatherViews& views,
    cudaStream_t stream = nullptr
);

// Compact 28-byte kyoku summary extracted directly from raw tail BF16 bytes (offset 1440)
// inside packed 2080-byte v7.1 tokens — avoids unpacking full [39, 64] tiles for GRP.
struct V71KyokuTokenSummary {
    float honba_raw = 0.0F;
    float kyotaku_raw = 0.0F;
    float score_raw[4] = {};
    std::uint8_t init_wind_code[4] = {4U, 4U, 4U, 4U};  // 0..3 if matched, 4 => fallback to pseat
};

void launch_v71_extract_kyoku_summary(
    const std::uint8_t* d_src_packed_tok,
    const std::uint32_t* d_row_idx,
    V71KyokuTokenSummary* d_dst_summary,
    int count,
    cudaStream_t stream = nullptr
);

inline constexpr int kMaxGpuCriticSlices = 8;

struct V71CriticFifoPackViews {
    const std::uint32_t* active_idx = nullptr;
    const float* active_weight = nullptr;
    const std::uint8_t* src_packed_tok = nullptr;
    const float* src_priv_f32 = nullptr;
    const float* src_ret_v4 = nullptr;
    const float* src_kyoku_start_p4 = nullptr;
    const float* src_score_delta = nullptr;
    std::uint8_t* dst_packed_tok = nullptr;
    float* dst_priv_f32 = nullptr;
    float* dst_ret_v4 = nullptr;
    float* dst_kyoku_start_p4 = nullptr;
    float* dst_score_delta = nullptr;
    float* dst_weight = nullptr;
};

struct V71CriticFifoSliceTable {
    const std::uint8_t* packed_tok[kMaxGpuCriticSlices]{};
    const float* priv_f32[kMaxGpuCriticSlices]{};
    const float* ret_v4[kMaxGpuCriticSlices]{};
    const float* kyoku_start_p4[kMaxGpuCriticSlices]{};
    const float* score_delta[kMaxGpuCriticSlices]{};
    const float* weight[kMaxGpuCriticSlices]{};
};

struct V71CriticFifoGatherViews {
    const std::uint32_t* sample_keys = nullptr;  // (slice_idx << 29) | row_idx
    float* dst_tok_f32 = nullptr;
    float* dst_priv_f32 = nullptr;
    float* dst_ret_v4 = nullptr;
    float* dst_kyoku_start_p4 = nullptr;
    float* dst_score_delta = nullptr;
    float* dst_weight = nullptr;
};

void launch_v71_critic_fifo_pack(
    const V71CriticFifoPackViews& views,
    int count,
    cudaStream_t stream = nullptr
);

void launch_v71_critic_fifo_gather(
    const V71CriticFifoSliceTable& slices,
    const V71CriticFifoGatherViews& dst,
    int batch,
    cudaStream_t stream = nullptr
);

inline constexpr int kEvalSideCombatSlots = 19;

struct V71EvalGpuViews {
    const std::uint32_t* d_dec_cursor = nullptr;
    const std::uint16_t* slot = nullptr;
    const std::uint8_t* seat = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint8_t* step_flags = nullptr;
    const std::uint8_t* round_id = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    std::int32_t* ext_actions = nullptr;
    std::uint32_t* d_cand_rows = nullptr;
    std::uint32_t* d_ref_rows = nullptr;
    std::uint32_t* d_counts = nullptr;  // [4]: cand_cnt, cand_acts, ref_cnt, ref_acts
    unsigned long long* d_combat_u64 = nullptr;  // [2 * kEvalSideCombatSlots]
};

void launch_v71_eval_partition(
    const V71EvalGpuViews& v,
    int cap_dec,
    cudaStream_t stream = nullptr
);

void launch_v71_eval_argmax_combat(
    const V71EvalGpuViews& v,
    const std::uint32_t* rows,
    const std::uint32_t* sub_off,
    const std::uint8_t* sub_lc,
    const float* logits,
    int ns,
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
    // Optional `h_legal_count` (length >= num_decs) avoids per-chunk GPU->host candidate syncs.
    void compute_ref_cand_logp(
        const V71PolicyParams& ref_params,
        V71PolicyRunner& runner,
        const V71SemiMdpArchive& archive,
        std::uint32_t num_decs,
        float* d_out_cand_logp,
        cudaStream_t stream = nullptr,
        const std::uint8_t* h_legal_count = nullptr
    );

    // Dual-reference overload: unpacks each archive chunk once and evaluates both anchor and EMA
    // policies over the shared unpacked token/descriptor chunk (bit-exact with two single calls).
    void compute_ref_cand_logp_pair(
        const V71PolicyParams& ref0,
        float* d_out_cand_logp0,
        const V71PolicyParams& ref1,
        float* d_out_cand_logp1,
        V71PolicyRunner& runner,
        const V71SemiMdpArchive& archive,
        std::uint32_t num_decs,
        cudaStream_t stream = nullptr,
        const std::uint8_t* h_legal_count = nullptr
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

    void set_crn_group(int crn_group) noexcept;
    // -1: auto (enabled on Hopper H100), 0: force sequential, 1: force unified cohort.
    void set_unified_cohorts(int mode) noexcept;
    // 0: unlimited full hanchan (default); >0: bound turn loop for bounded smoke tests.
    void set_max_turns(int max_turns) noexcept;

    // Runs up to M=4 PFSP sub-cohorts with STRICT symmetric T_opp == T_cand, CRN shared wall
    // blocks, all-4-seat kyoku-start value logit capture, and focal-seat-only archiving.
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

// 5. 5-Tier PFSP League Pool & Two-Tier Fresh-Seed Evaluator
enum class PfspTier : std::uint8_t {
    Anchor = 0,
    Recent = 1,
    Milestone = 2,
    HardPfsp = 3,
    Exploiter = 4,
};

struct V71PfspEntry {
    std::string name;
    std::filesystem::path path;
    PfspTier tier = PfspTier::Recent;
    std::uint64_t gen_added = 0U;
    double games_played = 0.0;
    double sum_focal_rank = 0.0;  // lower is better for candidate -> higher is harder opp
    double ema_focal_rank = 2.5;  // EMA (beta = 0.25) persisted in league_stats.json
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
    void register_exploiter(const std::filesystem::path& path, std::uint64_t gen);
    void scan_directory();
    void save_stats_json(const std::filesystem::path& path) const;
    void load_stats_json(const std::filesystem::path& path);

    void set_no_anchor_slot(bool v) noexcept {
        no_anchor_slot_ = v;
    }

    void set_opponent_weights(std::vector<std::pair<std::string, double>> weights);
    void load_opponent_weights_json(const std::filesystem::path& path);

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
    bool no_anchor_slot_ = false;
    std::vector<std::pair<std::string, double>> custom_weights_;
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
    std::array<double, 4> cand_fuuro_by_round{};  // East1-2, East3-4, South1-2, South3-4+
    std::array<double, 4> ref_fuuro_by_round{};
};

struct V71OorasuOptions;

[[nodiscard]] V71EvalResult evaluate_v71_paired_gpu(
    const mahcu::Tables& tables,
    const V71PolicyParams& candidate,
    const V71PolicyParams& reference,
    V71PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision = PrecisionMode::Fp32,
    int cohort_blocks = 64,
    cudaStream_t stream = nullptr,
    const V71OorasuOptions* cand_oorasu = nullptr
);

// Bit-exact multi-GPU paired evaluation: shards wall blocks [0, blocks) contiguously across
// `device_ids` (one thread per GPU) and merges partial results in exact block order.
[[nodiscard]] V71EvalResult evaluate_v71_paired_multi_gpu(
    const mahcu::Tables& tables,
    std::span<const V71PolicyParams* const> candidates,
    std::span<const V71PolicyParams* const> references,
    std::span<V71PolicyRunner* const> runners,
    std::span<const int> device_ids,
    int blocks,
    std::uint64_t seed,
    PrecisionMode eval_precision = PrecisionMode::Fp32,
    int cohort_blocks = 64,
    std::span<const cudaStream_t> streams = {},
    const V71OorasuOptions* cand_oorasu = nullptr
);

// 6. Stage-2 PPO v7.1 CLI Options & Entry Points
struct V71PpoOptions {
    std::filesystem::path init_path, out_path, best_out, anchor_ckpt, grp_path, league_dir;
    std::filesystem::path chord_bc_dir, chord_manifest, val_bc_dir, val_bc_manifest;
    std::string val_bc_dirs_csv;
    std::string tables_dir = "mahcu/assets";
    PrecisionMode precision = PrecisionMode::Tf32;
    PrecisionMode eval_precision = PrecisionMode::Fp32;
    OptimizerKind optimizer = OptimizerKind::CautiousAdamW;
    std::uint64_t seed = 1ULL;
    int games = 2048, generations = 20, total_generations = 0, epochs = 1, minibatch = 1024;
    int grad_accum = 32, num_gpus = 1;
    int warmup_steps = 100, crn_group = 4, critic_warmup_gens = 2, league_sub_cohorts = 4;
    int grp_refresh_every = 10, snapshot_every = 10, save_every = 5, eval_every = 10;
    int eval_tier1_blocks = 256, eval_tier2_blocks = 1024, eval_tier2_every = 50;
    int eval_cohort_blocks = 64, val_bc_every = 25;
    int critic_replay_gens = 3, critic_steps_per_gen = 144;
    int phase_a_gens = 150, phase_b_gens = 200;
    float lr = 2.0e-5F, min_lr = 5.0e-6F, enc_lr_scale = 1.25F, critic_lr_scale = 6.0F;
    float critic_lr = 1.2e-4F, critic_min_lr = 6.0e-5F, critic_beta2 = 0.98F, critic_wd = 0.01F;
    float critic_ema_decay = 0.993F, w_hl21 = 0.35F;
    float beta1 = 0.90F, beta2 = 0.95F, weight_decay = 0.005F, max_grad_norm = 0.5F;
    float temperature = 1.0F, clip_lo = 0.20F, clip_hi = 0.28F, dual_clip = 2.0F;
    float gamma = 1.0F, gae_lambda = 0.95F;
    float ppo_lambda_p1 = 3.0F, ppo_lambda_p2 = 9.0F, ppo_lambda_p3 = 9.0F;
    float ppo_lambda_lg_p3 = 11.0F;
    float grp_blend = 1.0F, league_frac = 0.75F, kl_bc_coef = 0.0020F, kl_ema_coef = 0.020F;
    float ema_decay = 0.94F;  // per-generation actor EMA decay (half-life 11.20 gens)
    float ent_disc_coef = 0.0008F, ent_call_coef = 0.0012F;
    float ent_riichi_coef = 0.0015F, ent_kan_coef = 0.0010F, value_coef = 1.0F;
    float w_b1_rl = 0.04F, w_b2a_rl = 0.025F, w_b2b_rl = 0.025F, chord_coef = 0.0F;
    bool use_cispo = false, enable_priv_critic = true, reset_opt = false;
    bool eval_at_start = false, telemetry = true, adaptive_entropy = true, drop_small_tail = true;
    // Phase-5A VRPO / Q-Boosting options (off by default):
    bool enable_vrpo = false, vrpo_use_huber = false;
    int vrpo_rank = 32, vrpo_warmup_gens = 10, vrpo_steps_per_gen = 4;
    float vrpo_blend = 0.5F, vrpo_lr = 3.0e-4F, vrpo_huber_delta = 2.0F;
    // Phase-5B HBR-PSRO Style Specialists & Exploiters options (off by default):
    std::filesystem::path eval_ref_ckpt, opponent_weights_json;
    std::string exploiter_role;
    float style_call_bonus = 0.0F, style_riichi_bonus = 0.0F;
    float style_opp_riichi_call_penalty = 0.0F, style_deal_in_penalty = 0.0F;
    float style_clip_abs = 0.25F;
    bool no_lambda_sp_cap = false, league_readonly = false, pfsp_no_anchor_slot = false;
    int league_rescan_every = 0;
    std::string run_id;
    std::uint32_t phase_idx = 0U;
    std::vector<std::string> raw_argv;
};

[[nodiscard]] bool should_dispatch_v71_ppo(const std::vector<std::string>& args);
[[nodiscard]] bool should_dispatch_v71_eval(const std::vector<std::string>& args);
[[nodiscard]] V71PpoOptions parse_v71_ppo_options(const std::vector<std::string>& args);
[[nodiscard]] int cmd_ppo_v71(const std::vector<std::string>& args);
[[nodiscard]] int cmd_eval_v71(const std::vector<std::string>& args);

struct V71PpoDdpTestSummary {
    std::uint64_t decisions = 0U;
    std::uint64_t updates = 0U;
    std::uint64_t critic_steps = 0U;
    float max_actor_weight_diff = 0.0F;
    float max_ema_weight_diff = 0.0F;
    float max_priv_weight_diff = 0.0F;
    float max_priv_ema_weight_diff = 0.0F;
};

[[nodiscard]] V71PpoDdpTestSummary run_v71_ppo_ddp_test_generation(
    const V71PpoOptions& opt,
    const mahcu::Tables& tables,
    const V71ModelConfig& cfg,
    int world_size,
    bool use_host_only_comm = true
);

}  // namespace hydra3::v71
