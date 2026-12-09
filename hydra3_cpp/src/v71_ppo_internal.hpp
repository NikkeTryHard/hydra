#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "hydra3/v71/vrpo_trainer.hpp"

namespace hydra3::v71::ppo_detail {

struct V71PpoStepRefs {
    V71PolicyParams* actor = nullptr;
    V71PolicyParams* anchor = nullptr;
    V71PolicyParams* actor_ema = nullptr;
    V71PolicyParams* priv_critic = nullptr;
    V71PolicyParams* priv_ema = nullptr;
    V71OptimState* actor_opt = nullptr;
    V71OptimState* priv_opt = nullptr;
    V71GrpMarkovTable* grp = nullptr;
    V71PfspPool* pool = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71CrnEmaState* crn_ema = nullptr;
    V71AdaptiveEntropyState* ent_state = nullptr;
    V71CriticReplayFifo* critic_fifo = nullptr;
    V71VrpoQHeadTrainer* vrpo = nullptr;
};

struct V71PpoGenMetrics {
    std::array<double, static_cast<std::size_t>(kRlLossMetricCount)> rl_loss{};
    double b1_loss_sum = 0.0, b2a_loss_sum = 0.0, b2b_loss_sum = 0.0;
    double lambda_sp = 0.0, lambda_lg = 0.0, eff_lr = 0.0, ep0_init_kl = 0.0;
    double ratio_min = 1.0, ratio_max = 1.0;
    double grad_norm_last = 0.0, grad_norm_sum = 0.0, grad_norm_max = 0.0;
    double critic_ev = 0.0, critic_ev_east = 0.0, critic_ev_s4 = 0.0;
    double critic_bias = 0.0, sp_critic_bias = 0.0, lg_critic_bias = 0.0;
    double g1_min_head_std = 0.0, critic_ce_loss = 0.0, critic_hl_loss = 0.0;
    double crn_beta_sp = 0.0, crn_beta_lg = 0.0;
    double adamw_l2_snr = 0.0, elapsed_ms = 0.0;
    std::array<double, 4> ent_alpha{};

    std::uint64_t grad_clipped_steps = 0U, belief_mbs = 0U, updates = 0U;
    std::uint64_t g1_dead_heads = 0U, sp_games = 0U, lg_games = 0U;
    std::uint64_t decisions = 0U, nonfinite_skips = 0U;
    std::uint64_t cand_cap_overflow_dec = 0U, cand_cap_max_cands = 0U;
    std::uint64_t opt_step = 0U, pfsp_pool_size = 0U, grp_samples = 0U;
    std::uint64_t critic_steps = 0U, critic_skips = 0U, archive_overflow = 0U;
    bool critic_only = false;
    bool vrpo_enabled = false;
    double vrpo_q_loss = 0.0, vrpo_q_grad_norm = 0.0, vrpo_blend = 0.0;
    double vrpo_adv_std = 0.0, vrpo_q_adv_mean = 0.0;
    std::uint64_t vrpo_q_steps = 0U;
};

struct V71PpoWeightDiag {
    double enc_l2_snr = 1.0, enc_win_cos = 0.0, enc_rel_drift = 0.0, enc_win_step = 0.0;
    double score_net_win_cos = 0.0, score3_w_norm = 0.0;
    double ln_gamma_min = 0.0, ln_gamma_max = 0.0, attnres_q_max_abs = 0.0;
    double w2d_rms = 0.0, w2d_max_rms = 0.0;
    double w2d_enc_l2 = 0.0, w2d_scorer_l2 = 0.0, w2d_critic_l2 = 0.0, w2d_belief_l2 = 0.0;
};

struct V71PpoGrpScratch {
    std::vector<std::uint8_t> kyoku_seen;
    std::vector<std::int16_t> next_kyoku;
    std::vector<std::array<std::array<float, 4>, 4>> kyoku_marginals;
    std::vector<float> h_kyoku_start_p4;
};

struct V71PpoGrpContext {
    const V71PpoOptions* opt = nullptr;
    V71GrpMarkovTable* grp = nullptr;
    V71SemiMdpArchive* arch = nullptr;
    kernels::V71MbGatherViews* gather_views = nullptr;
    std::uint32_t* d_perm = nullptr;
    V71PpoGrpScratch* scratch = nullptr;
    cudaStream_t stream = nullptr;
    int sp_games = 0, lg_games = 0, cand_cap = 0;
};

class V71PpoStepRunner {
public:
    V71PpoStepRunner(
        const V71PpoOptions& opt,
        const mahcu::Tables& tables,
        cudaStream_t stream,
        int sp_games,
        int lg_games,
        const V71PpoStepRefs& refs
    );
    ~V71PpoStepRunner() noexcept;

    V71PpoStepRunner(const V71PpoStepRunner&) = delete;
    V71PpoStepRunner& operator=(const V71PpoStepRunner&) = delete;
    V71PpoStepRunner(V71PpoStepRunner&&) noexcept;
    V71PpoStepRunner& operator=(V71PpoStepRunner&&) noexcept;

    void run_generation(
        int local_gen_idx,
        std::uint64_t done_gen,
        std::uint64_t total_gens,
        V71PpoGenMetrics& out
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct V71PpoAdvRankStats {
    std::vector<V71KyokuTransition> grp_transitions;
    std::array<float, 16> crn_stats{};
    std::array<std::array<double, 5>, 6> critic_diag_acc{};
    bool has_crn_stats = false;
};

// GRP kyoku extraction, CRN LOO shrinkage, critic diagnostics, G1 probe, and eval JSON
// (v71_ppo_grp.cpp).
[[nodiscard]] bool run_ppo_adv_and_critic_diag(
    const V71PpoGrpContext& ctx,
    std::size_t num_decs,
    std::uint64_t done_gen,
    const V71RlPhaseValues& ph,
    V71CrnEmaState* crn_ema,
    std::vector<std::uint8_t>& h_u8,
    std::vector<float>& h_f,
    V71PpoGenMetrics& out
);

// Thread-safe read-only rank-local variant for multi-GPU DDP: reads `ctx.grp` and `crn_ema_ro`
// without mutating them, returning additive transitions, CRN sufficient stats, and critic diag.
[[nodiscard]] bool run_ppo_adv_and_critic_diag_rank(
    const V71PpoGrpContext& ctx,
    std::size_t num_decs,
    std::uint64_t done_gen,
    const V71RlPhaseValues& ph,
    const V71CrnEmaState* crn_ema_ro,
    std::vector<std::uint8_t>& h_u8,
    std::vector<float>& h_f,
    V71PpoAdvRankStats& stats_out
);

void finalize_ppo_adv_ddp_stats(
    V71GrpMarkovTable& grp,
    std::uint64_t done_gen,
    int grp_refresh_every,
    V71CrnEmaState* crn_ema,
    std::span<const V71PpoAdvRankStats> rank_stats,
    V71PpoGenMetrics& out
);

[[nodiscard]] int cmd_ppo_v71_ddp(const V71PpoOptions& opt);

void probe_v71_g1_heads(
    const V71PolicyParams& actor,
    V71TrainWorkspace& tws,
    float* d_g1,
    int last_batch,
    cudaStream_t stream,
    V71PpoGenMetrics& out
);

void emit_ppo_eval_json(
    std::string_view tier,
    std::uint64_t done_gen,
    std::uint64_t opt_step,
    const V71EvalResult& ev,
    bool is_best,
    bool has_best,
    const std::array<double, 3>& best_metrics
);

// PPO start & generation JSON printers (v71_ppo_parse.cpp).
void emit_ppo_start_json(
    const V71PpoOptions& opt,
    const V71CheckpointMeta& meta,
    std::size_t num_params,
    double score3_w_norm_init,
    std::uint64_t start_gen,
    std::uint64_t start_opt_step
);

void emit_ppo_gen_json(
    const V71PpoGenMetrics& m,
    const V71PpoWeightDiag& w,
    std::uint64_t done_gen,
    bool saved_ckpt
);

void install_v71_ppo_signal_handlers() noexcept;
void reset_v71_ppo_stop_flag() noexcept;
[[nodiscard]] bool v71_ppo_stop_requested() noexcept;
[[nodiscard]] int v71_ppo_stop_signal() noexcept;

void emit_ppo_done_json(
    std::uint64_t done_gen,
    std::uint64_t opt_step,
    std::string_view reason,
    int signal_num
);

[[nodiscard]] inline float compute_vrpo_blend_weight(
    const V71PpoOptions& opt,
    std::uint64_t done_gen,
    bool critic_only
) noexcept {
    if (!opt.enable_vrpo || critic_only || opt.vrpo_blend <= 0.0F) {
        return 0.0F;
    }
    const auto warm = static_cast<std::uint64_t>(std::max(0, opt.vrpo_warmup_gens));
    if (done_gen < warm) {
        return 0.0F;
    }
    const float target = std::clamp(opt.vrpo_blend, 0.0F, 1.0F);
    if (warm == 0U) {
        return target;
    }
    const std::uint64_t past = done_gen - warm;
    constexpr std::uint64_t kRampGens = 5U;
    if (past + 1U < kRampGens) {
        return target * (static_cast<float>(past + 1U) / static_cast<float>(kRampGens));
    }
    return target;
}

}  // namespace hydra3::v71::ppo_detail
