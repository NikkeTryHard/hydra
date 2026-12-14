#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hydra3::v72 {

// Phase-2 Detached B-Net v7.2 GPU Trainer (`hydra3 bnet-v72`).
// Generates live MahCu GPU trajectories using a frozen v7.2 Actor with Ataraxos-style
// OOD action-prefix perturbation (`ood_eps` uniform legal action probability) and trains
// the 12-Step Suit-Block Autoregressive B-Net on detached `enc_final` with `0.2` dropout
// against exact ground-truth hidden tile ownership `[4, 37]`.
struct V72BNetTrainConfig {
    std::string actor_ckpt = "__synthetic__";
    std::string resume_bnet;
    std::string assets_dir = "mahcu/assets";
    std::string out_dir = "v7/v7.2/runs/bnet_smoke";
    std::string arch = "54m";  // "14m"|"mvp"|"18m"|"21m"|"27m"|"54m"|"fast12m"
    int games = 256;
    int steps = 2000;
    int warmup_ticks = 8;
    int rollout_stride = 2;  // 1..4 turns between B-Net training batches (reduces kyoku echo)
    int reset_every_ticks = 0;  // natural per-lane reset_done_lanes avoids 128-step NLL sawtooth
    float rollout_temp = 1.0F;
    float ood_eps = 0.12F;  // Ataraxos 1-3-ply OOD random-legal perturbation probability
    float cond_dropout = 0.20F;
    float lr = 4.0e-4F;
    float min_lr_ratio = 0.05F;
    float weight_decay = 1.0e-2F;
    int warmup_steps = 100;
    int log_every = 25;
    int save_every = 500;
    std::uint64_t seed = 72400ULL;
};

struct V72BNetTrainSummary {
    int steps_done = 0;
    std::uint64_t total_states = 0ULL;
    float first_nll = 0.0F;
    float last_nll = 0.0F;
    double states_per_sec = 0.0;
};

V72BNetTrainSummary run_v72_bnet_train(const V72BNetTrainConfig& cfg);
int cmd_bnet_v72(const std::vector<std::string>& args);

}  // namespace hydra3::v72
