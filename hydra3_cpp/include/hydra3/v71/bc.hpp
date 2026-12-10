#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "hydra3/v71/config.hpp"

struct H3BcManifest;

namespace hydra3::v71 {

class V71PolicyParams;
class V71PolicyRunner;

enum class LrScheduleKind : std::uint8_t {
    Cosine = 0,
    Wsd = 1,
};

struct V71LrScheduleConfig {
    LrScheduleKind kind = LrScheduleKind::Wsd;
    float peak_lr = 4.0e-4F;
    float min_lr = 1.5e-5F;
    std::uint32_t warmup_steps = 4000U;
    std::uint32_t stable_steps = 0U;  // For Wsd: steps at peak_lr after warmup before decay.
    std::uint32_t total_steps = 0U;
};

[[nodiscard]] inline double compute_v71_lr(
    const V71LrScheduleConfig& cfg,
    std::uint32_t step
) noexcept {
    const auto peak = static_cast<double>(cfg.peak_lr);
    const auto min_l = static_cast<double>(cfg.min_lr);
    const std::uint32_t s = (step > 0U) ? step : 1U;
    if (cfg.warmup_steps > 0U && s <= cfg.warmup_steps) {
        return peak * (static_cast<double>(s) / static_cast<double>(cfg.warmup_steps));
    }
    if (cfg.kind == LrScheduleKind::Wsd) {
        const std::uint64_t decay_start = static_cast<std::uint64_t>(cfg.warmup_steps) +
            static_cast<std::uint64_t>(cfg.stable_steps);
        if (static_cast<std::uint64_t>(s) <= decay_start) {
            return peak;
        }
        if (cfg.total_steps <= decay_start) {
            return peak;
        }
        const double prog = std::clamp(
            static_cast<double>(static_cast<std::uint64_t>(s) - decay_start) /
                static_cast<double>(static_cast<std::uint64_t>(cfg.total_steps) - decay_start),
            0.0,
            1.0
        );
        return min_l + 0.5 * (peak - min_l) * (1.0 + std::cos(std::numbers::pi * prog));
    }
    if (cfg.total_steps > cfg.warmup_steps) {
        const double prog = std::clamp(
            static_cast<double>(s - cfg.warmup_steps) /
                static_cast<double>(cfg.total_steps - cfg.warmup_steps),
            0.0,
            1.0
        );
        return min_l + 0.5 * (peak - min_l) * (1.0 + std::cos(std::numbers::pi * prog));
    }
    return peak;
}

[[nodiscard]] inline float compute_v71_label_smoothing(
    float eps_start,
    float eps_end,
    std::uint32_t step,
    std::uint32_t warmup_steps,
    std::uint32_t stable_steps,
    std::uint32_t total_steps
) noexcept {
    if (eps_start <= 0.0F && eps_end <= 0.0F) {
        return 0.0F;
    }
    const std::uint64_t decay_start =
        static_cast<std::uint64_t>(warmup_steps) + static_cast<std::uint64_t>(stable_steps);
    if (total_steps <= decay_start || static_cast<std::uint64_t>(step) <= decay_start) {
        return std::max(0.0F, eps_start);
    }
    const double prog = std::clamp(
        static_cast<double>(static_cast<std::uint64_t>(step) - decay_start) /
            static_cast<double>(static_cast<std::uint64_t>(total_steps) - decay_start),
        0.0,
        1.0
    );
    const double val = static_cast<double>(eps_start) +
        (static_cast<double>(eps_end) - static_cast<double>(eps_start)) * prog;
    return static_cast<float>(std::max(0.0, val));
}

namespace kernels {

inline constexpr int kBcV71MetricsFloats = 32;

struct BcV71LossConfig {
    int batch = 0;
    int total_cands = 0;
    int cand_cap = 0;
    float value_coef = 0.5F;
    float label_smoothing = 0.015F;
    float w_b1 = 0.10F;
    float w_b2a = 0.05F;
    float w_b2b = 0.10F;
    float w_b3_hl = 0.15F;
    float w_b3_cls = 0.10F;
    int hl_bins = kHlGaussBins;
    int b3_classes = 4;
    float hl_vmin = -1.0F;
    float hl_vmax = 1.0F;
    float hl_sigma = 0.075F;
};

struct BcV71LossViews {
    const float* logits = nullptr;  // [cand_cap]
    const std::int8_t* desc_i8 = nullptr;  // [cand_cap, 16]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_cnt = nullptr;  // [batch]
    const std::uint8_t* chosen = nullptr;  // [batch]
    const float* actor_weight = nullptr;  // [batch], optional (default 1.0)
    const float* value_4c = nullptr;  // [batch, 4]
    const float* soft_target4 = nullptr;  // [batch, 4]
    const float* b3_cls_logits = nullptr;  // [batch, b3_classes], optional
    const std::uint8_t* b3_outcome = nullptr;  // [batch], optional
    float* d_logits = nullptr;  // [cand_cap]
    float* d_value_4c = nullptr;  // [batch, 4]
    float* d_b3_cls = nullptr;  // [batch, b3_classes], optional
    float* d_losses_out =
        nullptr;  // [6]: actor_ce, actor_ent, val_ce, b3_cls, trainable_w, total_b
    const float* d_label_smoothing =
        nullptr;  // optional [1] device scalar override (avoids CUDA Graph cache thrash)
};

struct BcV71EvalViews {
    const float* logits = nullptr;  // [cand_cap]
    const std::int8_t* desc_i8 = nullptr;  // [cand_cap, 16]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_cnt = nullptr;  // [batch]
    const std::uint8_t* chosen = nullptr;  // [batch]
    const float* value_4c = nullptr;  // [batch, 4]
    const std::uint8_t* final_rank = nullptr;  // [batch] (0..3)
    double* d_accum_f64 = nullptr;  // [kBcV71MetricsFloats]
};

struct BcV71GatherConfig {
    int batch = 0;
    int token_elems = kTokenCount * kTokenWidth;
    int cand_cap = 0;
};

struct BcV71GatherViews {
    const std::uint32_t* row_idx = nullptr;  // [batch] indices into chunk
    const std::uint16_t* src_tok = nullptr;  // [chunk_decs, 2496] bf16 bits
    const std::int8_t* src_desc = nullptr;  // [chunk_acts, 16]
    const std::uint32_t* src_off = nullptr;  // [chunk_decs]
    const std::uint8_t* src_lc = nullptr;  // [chunk_decs]
    const std::uint8_t* src_ch = nullptr;  // [chunk_decs]
    const float* src_st4 = nullptr;  // [chunk_decs, 4]
    const float* src_aw = nullptr;  // [chunk_decs]
    const std::uint8_t* src_b1 = nullptr;  // [chunk_decs, 34]
    const std::uint8_t* src_b2a = nullptr;  // [chunk_decs, 3]
    const std::uint64_t* src_b2b = nullptr;  // [chunk_decs, 3]
    const float* src_b3d = nullptr;  // [chunk_decs]
    const std::uint8_t* src_b3c = nullptr;  // [chunk_decs]
    float* dst_tok_f32 = nullptr;  // [batch, 2496]
    std::int8_t* dst_desc = nullptr;  // [cand_cap, 16]
    std::uint32_t* dst_off = nullptr;  // [batch]
    std::uint8_t* dst_lc = nullptr;  // [batch]
    std::uint8_t* dst_ch = nullptr;  // [batch]
    float* dst_st4 = nullptr;  // [batch, 4]
    float* dst_aw = nullptr;  // [batch]
    std::uint8_t* dst_b1 = nullptr;  // [batch, 34]
    std::uint8_t* dst_b2a = nullptr;  // [batch, 3]
    std::uint64_t* dst_b2b = nullptr;  // [batch, 3]
    float* dst_b3d = nullptr;  // [batch]
    std::uint8_t* dst_b3c = nullptr;  // [batch]
    std::uint32_t* dst_total_cands = nullptr;  // [1]
    std::uint32_t* dst_overflow_cnt = nullptr;  // [1]
};

void launch_v71_bc_loss_bwd(
    const BcV71LossConfig& cfg,
    const BcV71LossViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_bc_eval_metrics(
    int batch,
    int cand_cap,
    const BcV71EvalViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_bc_gather_minibatch(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& views,
    cudaStream_t stream = nullptr
);

struct V71StagePrivLeavesViews {
    const int* src_r = nullptr;  // [n_ready] row indices into src_tok
    const int* src_sl = nullptr;  // [n_ready] lane indices into src_priv
    const float* src_tok = nullptr;  // [*, tok_floats]
    const float* src_priv = nullptr;  // [*, priv_dim]
    float* dst_tok = nullptr;  // [dst_offset + n_ready, tok_floats]
    float* dst_priv = nullptr;  // [dst_offset + n_ready, priv_dim]
    int n_ready = 0;
    int dst_offset = 0;
    int tok_floats = 0;
    int priv_dim = 0;
};

void launch_v71_stage_priv_leaves(
    const V71StagePrivLeavesViews& views,
    cudaStream_t stream = nullptr
);

}  // namespace kernels

struct V71BcEvalResult {
    double ce_loss = 0.0;
    double top1_acc = 0.0;
    double top3_acc = 0.0;
    double entropy = 0.0;
    double discard_ce = 0.0;
    double discard_top1 = 0.0;
    double discard_top3 = 0.0;
    double call_ce = 0.0;
    double call_top1 = 0.0;
    double call_prec = 0.0;
    double call_rec = 0.0;
    double call_f1 = 0.0;
    double riichi_ce = 0.0;
    double riichi_top1 = 0.0;
    double riichi_prec = 0.0;
    double riichi_rec = 0.0;
    double riichi_f1 = 0.0;
    double value_loss = 0.0;
    double value_brier = 0.0;
    double value_top1 = 0.0;
    std::array<double, 4> value_p_mean{};
    double mean_conf = 0.0;
    double logit_std = 0.0;
    double logit_max_abs = 0.0;
    double overconf = 0.0;
    double b1_loss = 0.0;
    double b2a_loss = 0.0;
    double b2b_loss = 0.0;
    double b3_hl_loss = 0.0;
    double b3_cls_loss = 0.0;
    double g1_min_head_std = 0.0;
    double g1_min_head_mean = 0.0;
    double g1_max_head_mean = 0.0;
    int g1_dead_heads = 0;
    double ln_gamma_min = 0.0;
    double ln_gamma_max = 0.0;
    double attnres_q_max_abs = 0.0;
    double w2d_rms = 0.0;
    double w2d_max_rms = 0.0;
    double w2d_enc_l2 = 0.0;
    double w2d_scorer_l2 = 0.0;
    double w2d_critic_l2 = 0.0;
    double w2d_belief_l2 = 0.0;
    double b2_tenpai_auroc = 0.0;
    double b3_hlgauss_ev = 0.0;
    double elapsed_ms = 0.0;
    std::uint64_t decisions = 0U;
    std::uint64_t trainable = 0U;
    std::uint64_t discard_n = 0U;
    std::uint64_t call_n = 0U;
    std::uint64_t riichi_n = 0U;
};

struct V71BcOptions {
    std::filesystem::path source_path;
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path best_out_path;
    std::filesystem::path snapshot_dir;
    std::filesystem::path manifest_path;
    std::filesystem::path assets_dir = "mahcu/assets";
    std::filesystem::path grp_weights_path;
    std::filesystem::path player_weights_path;
    std::string dirs_csv;
    std::string val_dirs_csv;
    PrecisionMode precision = PrecisionMode::Bf16Sr;
    PrecisionMode eval_precision = PrecisionMode::Fp32;
    OptimizerKind optimizer = OptimizerKind::CautiousAdamW;
    LrScheduleKind lr_schedule = LrScheduleKind::Wsd;
    std::uint64_t seed = 1ULL;
    std::size_t chunk_decisions = 65536U;
    std::size_t reservoir_decisions = 2097152U;
    std::size_t num_workers = 0U;
    std::size_t start_game = 0U;
    std::size_t start_decision = 0U;
    std::size_t val_games = 0U;
    std::size_t val_decisions = 262144U;
    std::size_t eval_every_chunks = 25U;
    std::size_t save_every_chunks = 25U;
    std::size_t snapshot_every_steps = 0U;
    std::size_t max_chunks = 0U;
    std::uint32_t max_steps = 0U;
    int epochs = 1;
    int minibatch = 512;
    int grad_accum = 4;
    int num_gpus = 1;  // 0 = auto all visible CUDA devices, >= 1 = explicit GPU count
    int augment_mode = 2;  // 0=none, 1=det m<->p, 2=50% seeded m<->p
    float lr = 4.0e-4F;
    float min_lr = 1.5e-5F;
    float beta1 = 0.9F;
    float beta2 = 0.98F;
    float eps = 1.0e-8F;
    float weight_decay = 0.01F;
    float max_grad_norm = 1.0F;
    float value_coef = 0.5F;
    float grp_lambda_mc = 0.20F;
    float actor_weight_min = 0.5F;
    float actor_weight_max = 2.0F;
    float label_smoothing = 0.015F;
    float label_smoothing_end = 0.005F;
    float w_b1 = 0.10F;
    float w_b2a = 0.05F;
    float w_b2b = 0.10F;
    float w_b3_hl = 0.15F;
    float w_b3_cls = 0.10F;
    std::uint32_t warmup_steps = 4000U;
    std::uint32_t stable_steps = 0U;
    std::uint32_t total_steps = 0U;
    bool cautious = true;
    bool start_game_set = false;
    bool start_decision_set = false;
    bool resume = false;
    bool reset_cursor = false;
    bool allow_cold_opt = false;
    bool reset_best = false;
    bool eval_at_start = false;
    bool eval_only = false;
    bool tenhou_00a9_only = false;
    bool telemetry = false;
    bool verbose = false;
    float critic_lr_scale = 1.0F;
    float critic_wd = -1.0F;
    float norm_wd = 0.0F;
    bool cautious_wd = false;
    bool detach_critic_enc = false;
    bool critic_subsample_kyoku = false;
};

[[nodiscard]] V71BcOptions parse_v71_bc_options(const std::vector<std::string>& args);
[[nodiscard]] int cmd_bc_v71(const std::vector<std::string>& args);

[[nodiscard]] V71BcEvalResult run_v71_bc_validation_mjai(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
);

[[nodiscard]] V71BcEvalResult run_v71_bc_validation_mjai_h100_multi_gpu(
    const H3BcManifest* manifest,
    std::span<const V71PolicyParams* const> params_per_rank,
    std::span<V71PolicyRunner* const> runners_per_rank,
    std::span<const int> device_ids,
    const V71BcOptions& opt,
    std::span<const cudaStream_t> streams = {}
);

void print_v71_bc_val_json(
    const V71BcEvalResult& val,
    std::uint32_t opt_step,
    std::size_t chunk_idx,
    std::uint64_t decisions_seen,
    bool is_best
);

void probe_v71_weight_canaries(
    const V71PolicyParams& params,
    cudaStream_t stream,
    V71BcEvalResult& res
);

}  // namespace hydra3::v71
