#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v71 {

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
