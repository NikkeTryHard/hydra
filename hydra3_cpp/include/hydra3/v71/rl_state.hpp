#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"

namespace hydra3::v71 {

// Cross-generation EMA estimator for CRN LOO shrinkage weights beta_m (m in {1, 2, 3}),
// tracked independently for Self-Play (SP) and 1v3 League (LG) so finite-sample bias is
// strictly zero (previous generation EMAs only).
struct V71CrnEmaChannel {
    double c_ema = 0.0;  // Cov(A_i, Z_loo)
    double v1_ema = 0.0;  // Var(Z_j)
    double v12_ema = 0.0;  // Cov(Z_j, Z_k) for j != k in same block
    double mu_ema = 0.0;  // E[Z_j]
    std::uint64_t updates = 0U;

    [[nodiscard]] std::array<float, 4> beta_weights(double tau = 1.0e-3) const noexcept {
        std::array<float, 4> out{};
        if (updates == 0U || c_ema <= 0.0) {
            return out;
        }
        const double c_pos = std::max(c_ema, 0.0);
        const double v1_pos = std::max(v1_ema, 0.0);
        const double v12_pos = std::max(v12_ema, 0.0);
        for (int m = 1; m <= 3; ++m) {
            const auto md = static_cast<double>(m);
            const double num = md * c_pos;
            const double den = v1_pos + (md - 1.0) * v12_pos + md * tau;
            const double b = (den > 1.0e-12) ? std::clamp(num / den, 0.0, 1.0) : 0.0;
            out[static_cast<std::size_t>(m)] = static_cast<float>(b);
        }
        return out;
    }

    // Updates channel EMAs from 8 sufficient stats emitted by `v71_kyoku_crn_loo_shrink_kernel`:
    // [0]=sum_z, [1]=cnt_z, [2]=sum_z2, [3]=sum_zi_zj, [4]=cnt_pairs,
    // [5]=sum_ai_zloo, [6]=sum_zloo2, [7]=cnt_applied.
    void update_from_stats(const float* s8, double decay = 0.85) noexcept {
        if (s8 == nullptr) {
            return;
        }
        const auto cnt_z = static_cast<double>(s8[1]);
        if (cnt_z < 2.0) {
            return;
        }
        const double mu = static_cast<double>(s8[0]) / cnt_z;
        const double v1 = std::max(0.0, static_cast<double>(s8[2]) / cnt_z - mu * mu);
        const auto cnt_p = static_cast<double>(s8[4]);
        const double v12 = (cnt_p > 0.0) ? (static_cast<double>(s8[3]) / cnt_p - mu * mu) : 0.0;
        const auto cnt_a = static_cast<double>(s8[7]);
        const double cov = (cnt_a > 0.0) ? (static_cast<double>(s8[5]) / cnt_a) : 0.0;
        if (updates == 0U) {
            mu_ema = mu;
            v1_ema = v1;
            v12_ema = v12;
            c_ema = cov;
        } else {
            const double a = std::clamp(1.0 - decay, 0.01, 1.0);
            mu_ema += a * (mu - mu_ema);
            v1_ema += a * (v1 - v1_ema);
            v12_ema += a * (v12 - v12_ema);
            c_ema += a * (cov - c_ema);
        }
        ++updates;
    }
};

struct V71CrnEmaState {
    V71CrnEmaChannel sp{};
    V71CrnEmaChannel lg{};
};

// 4-category (disc / call / riichi / kan) win-masked adaptive dual entropy controller.
struct V71AdaptiveEntropyState {
    std::array<float, 4> alpha{0.0008F, 0.0012F, 0.0015F, 0.0010F};
    float step_size = 0.004F;
    float alpha_min = 1.0e-4F;

    void init_from_options(const V71PpoOptions& o) noexcept {
        alpha = {o.ent_disc_coef, o.ent_call_coef, o.ent_riichi_coef, o.ent_kan_coef};
    }

    [[nodiscard]] static std::array<float, 4> targets_for_gen(std::uint64_t gen) noexcept {
        if (gen < 150U) {
            return {0.46F, 0.100F, 0.36F, 0.18F};
        }
        if (gen < 350U) {
            return {0.40F, 0.090F, 0.32F, 0.14F};
        }
        return {0.34F, 0.080F, 0.28F, 0.10F};
    }

    [[nodiscard]] static std::array<float, 4> caps_for_gen(std::uint64_t gen) noexcept {
        if (gen < 150U) {
            return {0.0025F, 0.0025F, 0.0030F, 0.0020F};
        }
        if (gen < 350U) {
            return {0.0020F, 0.0020F, 0.0025F, 0.0015F};
        }
        return {0.0015F, 0.0015F, 0.0020F, 0.0010F};
    }

    void update_after_gen(
        std::uint64_t gen,
        const std::array<double, 4>& mean_ent,
        const std::array<double, 4>& counts
    ) noexcept {
        const auto tgt = targets_for_gen(gen);
        const auto cap = caps_for_gen(gen);
        for (std::size_t c = 0U; c < 4U; ++c) {
            if (counts[c] > 0.0 && std::isfinite(mean_ent[c])) {
                const float err = tgt[c] - static_cast<float>(mean_ent[c]);
                alpha[c] = std::clamp(alpha[c] + step_size * err, alpha_min, cap[c]);
            }
        }
    }
};

// 3-phase Stage-2 RL curriculum schedule (Phase A: g<150, B: 150..349, C: >=350).
struct V71RlPhaseValues {
    float lambda_sp = 3.0F;
    float lambda_lg = 3.0F;
    float kl_ema = 0.020F;
    float kl_bc = 0.0020F;
    float w_b1 = 0.04F;
    float w_b2a = 0.025F;
    float w_b2b = 0.025F;
    float w_hl21 = 0.35F;
    float critic_ema_decay = 0.993F;
};

[[nodiscard]] inline V71RlPhaseValues compute_v71_rl_phase(
    const V71PpoOptions& o,
    std::uint64_t done_gen,
    int local_gi,
    std::uint64_t total_gens = 0U
) noexcept {
    (void)local_gi;
    V71RlPhaseValues v{};
    const std::uint64_t tg = (total_gens > 0U)
        ? total_gens
        : static_cast<std::uint64_t>(
              std::max(1, (o.total_generations > 0) ? o.total_generations : o.generations)
          );
    const auto pa = static_cast<std::uint64_t>(std::max(1, o.phase_a_gens));
    const auto pb = static_cast<std::uint64_t>(std::max(1, o.phase_b_gens));
    const std::uint64_t p_end_b = pa + pb;
    const bool long_run = (tg >= pa || done_gen >= pa);
    if (!long_run) {
        const float lam = (done_gen * 3U < tg)
            ? o.ppo_lambda_p1
            : ((done_gen * 3U < 2U * tg) ? o.ppo_lambda_p2 : o.ppo_lambda_p3);
        const float lam_lg = (done_gen * 3U >= 2U * tg) ? o.ppo_lambda_lg_p3 : lam;
        v.lambda_sp = o.no_lambda_sp_cap ? lam : std::min(lam, 9.0F);
        v.lambda_lg = lam_lg;
        v.kl_ema = o.kl_ema_coef;
        v.kl_bc = o.kl_bc_coef;
        v.w_b1 = o.w_b1_rl;
        v.w_b2a = o.w_b2a_rl;
        v.w_b2b = o.w_b2b_rl;
        v.w_hl21 = o.w_hl21;
        v.critic_ema_decay = o.critic_ema_decay;
        return v;
    }
    if (done_gen < pa) {
        v.lambda_sp = o.ppo_lambda_p1;
        v.lambda_lg = o.ppo_lambda_p1;
        v.kl_ema = o.kl_ema_coef;
        v.kl_bc = o.kl_bc_coef;
        v.w_b1 = o.w_b1_rl;
        v.w_b2a = o.w_b2a_rl;
        v.w_b2b = o.w_b2b_rl;
        v.w_hl21 = o.w_hl21;
        v.critic_ema_decay = o.critic_ema_decay;
    } else if (done_gen < p_end_b) {
        const float t = static_cast<float>(done_gen - pa) / static_cast<float>(pb);
        v.lambda_sp = o.ppo_lambda_p1 + t * (o.ppo_lambda_p2 - o.ppo_lambda_p1);
        v.lambda_lg = v.lambda_sp;
        v.kl_ema = o.kl_ema_coef;
        v.kl_bc = o.kl_bc_coef * (0.75F - 0.25F * t);
        v.w_b1 = o.w_b1_rl * (1.0F - 0.25F * t);
        v.w_b2a = o.w_b2a_rl * (1.0F - 0.2F * t);
        v.w_b2b = o.w_b2b_rl * (1.0F - 0.2F * t);
        v.w_hl21 = o.w_hl21 * (1.0F - 0.15F * t);
        v.critic_ema_decay = std::min(0.995F, o.critic_ema_decay + 0.002F * t);
    } else {
        const float t = std::min(1.0F, static_cast<float>(done_gen - p_end_b) / 150.0F);
        v.lambda_sp = o.no_lambda_sp_cap ? o.ppo_lambda_p3 : std::min(o.ppo_lambda_p3, 9.0F);
        v.lambda_lg = o.ppo_lambda_p2 + t * (o.ppo_lambda_lg_p3 - o.ppo_lambda_p2);
        v.kl_ema = o.kl_ema_coef * 1.25F;
        v.kl_bc = o.kl_bc_coef * (0.40F - 0.15F * t);
        v.w_b1 = o.w_b1_rl * 0.5F;
        v.w_b2a = o.w_b2a_rl * 0.6F;
        v.w_b2b = o.w_b2b_rl * 0.6F;
        v.w_hl21 = o.w_hl21 * (0.25F / 0.35F);
        v.critic_ema_decay = 0.995F;
    }
    return v;
}

// Host-staged 3-gen FIFO replay entry for C1 privileged critic training (50% cur / 50% old).
struct V71CriticGenSlice {
    std::uint32_t count = 0U;
    std::vector<std::uint8_t> packed_tok;  // [count * 2080]
    std::vector<float> priv_f32;  // [count * 160]
    std::vector<float> ret_v4;  // [count * 4]
    std::vector<float> kyoku_start_p4;  // [count * 4]
    std::vector<float> score_delta;  // [count]
    std::vector<float> weight;  // [count]
};

struct V71CriticTrainDiag {
    int steps_completed = 0;
    int nonfinite_skips = 0;
    double mean_ce_loss = 0.0;
    double mean_hl_loss = 0.0;
    double last_grad_norm = 0.0;
};

struct V71DdpStagePlan;

struct V71CriticDdpHook {
    int world_size = 1;
    int rank = 0;
    std::size_t global_total_samples = 0U;
    int forced_steps = -1;
    int forced_pb = -1;
    int forced_ga = 0;
    void* ctx = nullptr;
    void (*allreduce_grads)(void* ctx, float* grad_base, std::size_t numel, cudaStream_t stream) =
        nullptr;
    bool (*any_nonfinite)(void* ctx, bool local_nf) = nullptr;
    const V71DdpStagePlan* stage_plan = nullptr;
    const cudaEvent_t* ev_stage = nullptr;
    cudaEvent_t ev_ar_done = nullptr;
    void (*enqueue_split_allreduce)(void* ctx, bool detached_only) = nullptr;
};

enum class V71CriticFifoMode : std::uint8_t {
    Auto = 0U,
    Cpu = 1U,
    Gpu = 2U,
};

class V71CriticReplayFifo {
public:
    explicit V71CriticReplayFifo(
        int max_gens = 3,
        V71CriticFifoMode mode = V71CriticFifoMode::Auto
    );
    ~V71CriticReplayFifo() noexcept;
    V71CriticReplayFifo(const V71CriticReplayFifo&) = delete;
    V71CriticReplayFifo& operator=(const V71CriticReplayFifo&) = delete;
    V71CriticReplayFifo(V71CriticReplayFifo&&) noexcept;
    V71CriticReplayFifo& operator=(V71CriticReplayFifo&&) noexcept;

    void push_from_archive(
        const V71SemiMdpArchive& arch,
        std::uint32_t num_decs,
        const std::uint8_t* h_lc,
        const float* h_cw,
        cudaStream_t stream
    );

    [[nodiscard]] std::size_t num_slices() const noexcept;
    [[nodiscard]] std::size_t total_samples() const noexcept;
    [[nodiscard]] bool is_gpu_resident() const noexcept;

    // Runs C1 privileged critic updates reusing the actor `tws` sequentially,
    // supporting 2-stage warmup (g 0-1 frozen encoder, g 2 unfrozen), residual Form B CE,
    // HL-21 aux head, and per-step Polyak EMA update into `priv_ema`.
    V71CriticTrainDiag train_generation(
        const V71PpoOptions& opt,
        const V71RlPhaseValues& ph,
        std::uint64_t done_gen,
        std::uint64_t total_gens,
        std::uint64_t gen_seed,
        V71PolicyParams& priv_params,
        V71PolicyParams& priv_ema,
        V71OptimState& priv_opt,
        V71PolicyTrainer& trainer,
        V71TrainWorkspace& shared_tws,
        cudaStream_t stream,
        const V71CriticDdpHook* ddp_hook = nullptr
    );

private:
    struct GpuReplayState;
    int max_gens_ = 3;
    bool gpu_resident_ = false;
    std::deque<V71CriticGenSlice> slices_;
    std::unique_ptr<GpuReplayState> gpu_state_;
};

class V71VrpoQHeadTrainer;

// Companion checkpoint save/load for Stage-2 RL resume fidelity (EMA, priv critic,
// priv Polyak EMA, optional Phase-5A VRPO Q-head, CRN EMAs, adaptive entropy state).
struct V71PpoCompanionRefs {
    V71PolicyParams* actor_ema = nullptr;
    V71PolicyParams* priv_critic = nullptr;
    V71PolicyParams* priv_ema = nullptr;
    V71OptimState* priv_opt = nullptr;
    V71CrnEmaState* crn_ema = nullptr;
    V71AdaptiveEntropyState* ent_state = nullptr;
    V71VrpoQHeadTrainer* vrpo = nullptr;
};

void save_v71_ppo_companions(
    const std::filesystem::path& main_ckpt_path,
    const V71PpoCompanionRefs& refs,
    const V71CheckpointMeta& base_meta,
    cudaStream_t stream
);

bool load_v71_ppo_companions(
    const std::filesystem::path& init_ckpt_path,
    const V71PpoCompanionRefs& refs,
    bool reset_opt,
    cudaStream_t stream,
    std::uint64_t expected_updates = 0U
);

// Computes AdamW momentum L2 SNR = ||m||_2 / sqrt(sum(v) + 1e-12) over encoder params.
[[nodiscard]] double compute_v71_adamw_momentum_snr(
    const V71PolicyParams& params,
    const V71OptimState& opt,
    cudaStream_t stream
);

}  // namespace hydra3::v71
