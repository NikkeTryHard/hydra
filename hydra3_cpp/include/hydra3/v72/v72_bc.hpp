#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72 {

struct V72BcConfig {
    std::string assets_dir;
    std::string out_dir;
    std::vector<std::string> dirs;
    std::vector<std::string> val_dirs;
    std::string manifest_cache;
    std::string player_weights_path;
    std::string init_actor_ckpt;
    std::string init_privq_ckpt;

    V72ModelConfig actor_cfg{};
    V72ModelConfig privq_cfg{};
    bool train_privq = true;
    bool qboost_4seat = false;
    bool tenhou_00a9_only = true;
    bool critic_subsample_kyoku = true;
    bool cand_target_stop_grad = true;

    int gpus = 1;
    int batch_size = 2048;  // per-GPU microbatch (must be >0, prefer 2048 for GH200 SOL)
    int grad_accum = 1;
    int chunk_decisions = 65536;
    int reservoir_decisions = 2097152;
    int num_workers = 0;  // 0 => auto
    int epochs = 2;
    std::uint64_t max_steps = 0;  // 0 => run full epochs
    std::uint64_t val_max_decisions = 262144;
    std::uint64_t log_every = 25;
    std::uint64_t val_every = 500;
    std::uint64_t save_every = 1000;
    std::uint64_t seed = 742026ULL;

    float actor_lr = 3.0e-4F;
    float critic_lr = 3.0e-4F;
    float lr_min_ratio = 0.10F;
    float warmup_frac = 0.05F;
    float wsd_stable_frac = 0.80F;
    float muon_lr_ratio = 2.0F;
    float muon_wd = 0.01F;
    float adam_wd = 0.01F;
    float adam_beta2 = 0.95F;
    float critic_muon_wd = 0.02F;
    float critic_wd = 0.02F;
    float max_grad_norm = 1.0F;
    float label_smoothing = 0.015F;
    float actor_weight_min = 0.25F;
    float actor_weight_max = 4.0F;
    float ema_beta = 0.995F;
    float privq_ema_beta = 0.99F;

    float b1_weight = 0.08F;
    float b2_weight = 0.04F;
    float b2_pos_weight = 4.0F;
    float actor_rank4_weight = 0.0F;  // 0 => skip Actor ValueHead
    float actor_hlgauss_weight = 0.0F;
    float cand_target_weight = 0.03F;
    float read_target_weight = 0.0F;

    float q_rk4_weight = 1.0F;
    float q_mse_weight = 0.50F;
    float q_huber_delta = 0.0F;
    float critic_rank4_weight = 0.50F;
    float critic_hlgauss_weight = 0.15F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::ArenaPlackettLuce;
    V72NsMode ns_mode = V72NsMode::PolarExpress5;
    bool use_muon = true;
    bool bf16_ns = false;
    bool test_same_gpu = false;  // unit-test DDP lockstep on 1 GPU
};

struct V72BcSummary {
    std::uint64_t steps_done = 0;
    std::uint64_t decisions_seen = 0;
    std::uint64_t action_mismatches = 0;
    double last_train_ce = 0.0;
    double last_train_top1 = 0.0;
    double last_train_q_ce = 0.0;
    double best_val_ce = 0.0;
    double best_val_top1 = 0.0;
    double best_val_q_ce = 0.0;
    double decisions_per_sec = 0.0;
    std::string final_actor_ckpt;
    std::string final_privq_ckpt;
    std::string best_actor_ckpt;
    std::string best_privq_ckpt;
};

V72BcSummary run_v72_bc_ddp(const V72BcConfig& cfg);

}  // namespace hydra3::v72
