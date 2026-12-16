#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace hydra3::v72 {

struct V72DistillConfig {
    std::string teacher_ckpt;
    std::string teacher_type = "v71";  // "v71" (Stage 1) or "v72" (Phase 4 v7.2->v7.2-Fast)
    std::string teacher_arch = "54m";  // when teacher_type=="v72": 14m|mvp|18m|21m|27m|54m|fast12m
    std::string assets_dir = "mahcu/assets";
    std::string out_dir = "v7/v7.2/runs/stage1_distill_dev";
    std::string resume_ckpt;
    std::string arch = "54m";  // 14m|mvp|18m|21m|27m|54m|fast12m|privq|privq14m

    // Phase-0 ablation toggles (Gate 0A..0E)
    bool enable_event_gru = true;
    bool enable_graph_bias = true;
    bool enable_attn_res = true;

    // Training / Rollout hyperparameters
    int steps = 1000;
    int games = 256;
    int grad_accum = 4;
    int rollout_stride = 2;
    int warmup_ticks = 16;
    int reset_every_ticks = 96;
    float distill_temp = 1.5F;
    float rollout_temp = 0.85F;
    float lr_muon = 1.5e-3F;
    float lr_adamw = 4.0e-4F;
    float min_lr_ratio = 0.05F;
    int warmup_steps = 50;
    float max_grad_norm = 1.0F;
    float ema_beta = 0.999F;
    float b1_weight = 0.20F;
    float b2_weight = 0.10F;
    float rank4_weight = 0.25F;
    float hlgauss_weight = 0.15F;
    bool teacher_fp32 = false;  // false => fast Bf16Sr teacher inference
    bool bf16_ns = false;  // FP32 NS default (arXiv:2612.08388v1); true => BF16 TensorCore NS
    int log_every = 10;
    int save_every = 200;
    int gpus = 1;  // > 1 => multi-GPU NCCL DDP via V71DdpCollective
    std::uint64_t seed = 72001ULL;
};

struct V72DistillSummary {
    int steps_done = 0;
    std::uint64_t total_states = 0ULL;
    float first_kl = 0.0F;
    float last_kl = 0.0F;
    float first_agree = 0.0F;
    float last_agree = 0.0F;
    double states_per_sec = 0.0;
};

V72DistillSummary run_v72_stage1_distill(const V72DistillConfig& cfg);

int cmd_distill_v72(const std::vector<std::string>& args);

}  // namespace hydra3::v72
