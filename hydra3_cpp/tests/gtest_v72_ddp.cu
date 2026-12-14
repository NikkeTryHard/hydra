#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "hydra3/v72/v72_ddp.hpp"
#include "v72_test_tmp.hpp"

namespace {

TEST(V72Ddp, TwoRankStage1DistillAndStage2aPpoParitySmoke) {
    // 1. 2-rank DDP Stage 1-Distill on single GPU (host collective verifies exact gradient averaging)
    hydra3::v72::V72DistillConfig dc{};
    dc.teacher_ckpt = "__synthetic__";
    dc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    dc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_distill");
    dc.arch = "fast12m";
    dc.gpus = 2;
    dc.steps = 3;
    dc.games = 16;
    dc.grad_accum = 2;
    dc.rollout_stride = 1;
    dc.warmup_ticks = 4;
    dc.warmup_steps = 1;
    dc.log_every = 1;
    dc.save_every = 3;
    dc.seed = 72801ULL;

    std::filesystem::remove_all(dc.out_dir);
    const auto ds = hydra3::v72::run_v72_stage1_distill_ddp(dc, true);
    EXPECT_EQ(ds.steps_done, 3);
    EXPECT_EQ(ds.total_states, 2ULL * 16ULL * 2ULL * 3ULL);
    EXPECT_TRUE(std::isfinite(ds.last_kl));
    EXPECT_TRUE(std::filesystem::exists(dc.out_dir + "/latest.ema.safetensors"));
    std::filesystem::remove_all(dc.out_dir);

    // 2. 2-rank DDP Stage 2A PPO with zero ep0_init_kl invariant
    hydra3::v72::V72RlConfig rc{};
    rc.init_actor_ckpt = "__synthetic__";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_ppo");
    rc.arch = "fast12m";
    rc.gpus = 2;
    rc.gens = 2;
    rc.games = 16;
    rc.horizon = 4;
    rc.ppo_epochs = 2;
    rc.critic_epochs = 2;
    rc.minibatch_steps = 2;
    rc.seed = 72802ULL;

    std::filesystem::remove_all(rc.out_dir);
    const auto rs = hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true);
    EXPECT_EQ(rs.gens_done, 2);
    EXPECT_EQ(rs.total_decisions, 2ULL * 16ULL * 4ULL * 2ULL);
    EXPECT_LT(rs.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/privq.ema.safetensors"));
    std::filesystem::remove_all(rc.out_dir);
}

TEST(V72Ddp, RejectsUnsupportedMultiGpuStage2bcLeagueAndV72Teacher) {
    hydra3::v72::V72DistillConfig dc{};
    dc.teacher_ckpt = "__synthetic__";
    dc.teacher_type = "v72";
    dc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    dc.arch = "fast12m";
    dc.gpus = 2;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage1_distill_ddp(dc, true), std::invalid_argument);

    hydra3::v72::V72RlConfig rc{};
    rc.init_actor_ckpt = "__synthetic__";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.arch = "fast12m";
    rc.gpus = 2;
    rc.search_distill_every = 1;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true), std::invalid_argument);

    rc.search_distill_every = 0;
    rc.multi_lambda = true;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true), std::invalid_argument);

    rc.multi_lambda = false;
    rc.rollout_accum = 2;
    rc.ppo_epochs = 2;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true), std::invalid_argument);
}

TEST(V72Ddp, UnshackledBcDecayToZeroAndNashPgRefReset) {
    hydra3::v72::V72RlConfig rc{};
    rc.init_actor_ckpt = "__synthetic__";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_unshackled");
    rc.arch = "fast12m";
    rc.gpus = 2;
    rc.gens = 2;
    rc.games = 16;
    rc.horizon = 4;
    rc.ppo_epochs = 1;
    rc.critic_epochs = 1;
    rc.minibatch_steps = 2;
    rc.actor_anchor_wd = 0.0F;
    rc.kl_ema_beta = 0.04F;
    rc.kl_bc_beta = 0.01F;
    rc.bc_transfer_max = 1.0F;
    rc.kl_bc_decay_gens = 2;
    rc.ema_beta = 0.94F;
    rc.ref_reset_every = 2;
    rc.ent_scale = 2.0F;
    rc.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    rc.dist_q_rank4 = true;
    rc.score_shaping_weight = 0.0F;
    rc.seed = 72803ULL;

    std::filesystem::remove_all(rc.out_dir);
    const auto rs = hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true);
    EXPECT_EQ(rs.gens_done, 2);
    EXPECT_NEAR(rs.last_eff_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(rs.max_ep0_init_kl, 1.0e-6F);
    std::filesystem::remove_all(rc.out_dir);
}

TEST(V72Ddp, PureZeroRlFromScratchSkipsBcAnchorAndWritesMetrics) {
    hydra3::v72::V72RlConfig rc{};
    rc.from_scratch = true;
    rc.init_actor_ckpt = "";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_pure_zero");
    rc.arch = "fast12m";
    rc.gpus = 2;
    rc.gens = 2;
    rc.games = 16;
    rc.horizon = 4;
    rc.ppo_epochs = 1;
    rc.critic_epochs = 1;
    rc.minibatch_steps = 2;
    rc.actor_lr = 2.0e-4F;
    rc.critic_lr = 2.0e-4F;
    rc.lr_warmup_gens = 2;
    rc.lr_min_ratio = 0.1F;
    rc.actor_anchor_wd = 0.0F;
    rc.kl_ema_beta = 0.04F;
    rc.kl_bc_beta = 0.0F;
    rc.ent_scale = 3.0F;
    rc.ent_scale_end = 1.0F;
    rc.ema_beta = 0.94F;
    rc.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    rc.dist_q_rank4 = true;
    rc.score_shaping_weight = 0.0F;
    rc.log_every = 1;
    rc.save_every = 1;
    rc.seed = 72804ULL;

    std::filesystem::remove_all(rc.out_dir);
    const auto rs = hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true);
    EXPECT_EQ(rs.gens_done, 2);
    EXPECT_FALSE(rs.bc_anchor_allocated);
    EXPECT_EQ(rs.nonfinite_steps, 0ULL);
    EXPECT_NEAR(rs.last_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(rs.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/metrics.jsonl"));
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/actor.ema.safetensors"));
    std::filesystem::remove_all(rc.out_dir);
}

TEST(V72Ddp, DdpLeagueRolloutAccumCriticReplayAndMuonParity) {
    hydra3::v72::V72RlConfig rc{};
    rc.from_scratch = true;
    rc.init_actor_ckpt = "";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_league_accum_replay");
    rc.arch = "fast12m";
    rc.critic_arch = "fast12m";
    rc.gpus = 2;
    rc.gens = 4;
    rc.games = 16;
    rc.horizon = 4;
    rc.ppo_epochs = 1;
    rc.critic_epochs = 1;
    rc.minibatch_steps = 4;
    rc.rollout_accum = 2;
    rc.critic_replay_gens = 3;
    rc.critic_replay_passes = 2;
    rc.use_muon = true;
    rc.muon_lr_ratio = 3.0F;
    rc.clip_lo = 0.04F;
    rc.clip_hi = 0.06F;
    rc.kl_old_beta = 0.15F;
    rc.kl_unif_beta = 0.015F;
    rc.kl_ema_beta = 0.02F;
    rc.kl_bc_beta = 0.0F;
    rc.actor_anchor_wd = 0.0F;
    rc.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    rc.dist_q_rank4 = true;
    rc.gamma = 1.0F;
    rc.gae_lambda = 0.98F;
    rc.dr_control_variate = true;
    rc.score_shaping_weight = 0.0F;
    rc.league_ckpts = {"__self__", "__self__", "__self__", "__synthetic__"};
    rc.fork_audit_prob = 0.05F;
    rc.fork_horizon = 4;
    rc.fork_pair_weight = 1.0F;
    rc.gate_alpha_q_on_calib = true;
    rc.seed = 72805ULL;

    std::filesystem::remove_all(rc.out_dir);
    const auto rs = hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true);
    EXPECT_EQ(rs.gens_done, 4);
    EXPECT_EQ(rs.league_models_loaded, 1);
    EXPECT_GT(rs.fork_pairs_run, 0ULL);
    EXPECT_EQ(rs.nonfinite_steps, 0ULL);
    EXPECT_LT(rs.max_ep0_init_kl, 1.0e-5F);
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/actor.latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(rc.out_dir + "/privq.latest.safetensors"));
    std::filesystem::remove_all(rc.out_dir);
}

TEST(V72Ddp, DdpFrontierRegretHeadAndTerminalVerifiedSmoke) {
    hydra3::v72::V72RlConfig rc{};
    rc.from_scratch = true;
    rc.init_actor_ckpt = "";
    rc.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc.out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_g1_dr_tv");
    rc.arch = "fast12m";
    rc.critic_arch = "fast12m";
    rc.gpus = 2;
    rc.gens = 2;
    rc.games = 16;
    rc.horizon = 8;
    rc.ppo_epochs = 1;
    rc.critic_epochs = 1;
    rc.minibatch_steps = 4;
    rc.use_muon = true;
    rc.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    rc.dist_q_rank4 = true;
    rc.gamma = 1.0F;
    rc.dr_control_variate = true;
    rc.fork_audit_prob = 0.08F;
    rc.fork_max_count = 8;
    rc.fork_horizon = 4;
    rc.regret_head = true;
    rc.regret_use_for_dr = true;
    rc.regret_dr_blend = 1.0F;
    rc.tv_critic_slots = 4;
    rc.tv_critic_cap = 128;
    rc.tv_critic_passes = 1;
    rc.seed = 72809ULL;

    std::filesystem::remove_all(rc.out_dir);
    const auto rs = hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true);
    EXPECT_EQ(rs.gens_done, 2);
    EXPECT_EQ(rs.nonfinite_steps, 0ULL);
    EXPECT_LT(rs.max_ep0_init_kl, 1.0e-5F);
    EXPECT_GT(rs.fork_pairs_run, 0ULL);
    EXPECT_TRUE(std::isfinite(rs.last_regret_pair_mse));
    std::filesystem::remove_all(rc.out_dir);
}

}  // namespace
