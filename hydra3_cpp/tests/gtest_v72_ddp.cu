#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_ddp.hpp"
#include "hydra3/v72/v72_model.hpp"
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
    rc.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    rc.multi_lambda = true;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo_ddp(rc, true), std::invalid_argument);

    rc.utility_mode = hydra3::v72::V72UtilityMode::TenhouUma;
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

TEST(V72Ddp, StageS0CheckpointMetaScratchResumeEvalEmaAndActionQMaskScaling) {
    using hydra3::v72::V72ForwardInput;
    using hydra3::v72::V72ForwardOutput;
    using hydra3::v72::V72LossTargets;
    using hydra3::v72::V72ModelConfig;
    using hydra3::v72::V72ModelParams;
    using hydra3::v72::V72ModelWorkspace;
    using hydra3::v72::V72RlConfig;

    auto read_all = [](const std::string& p) -> std::string {
        std::ifstream ifs(p);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    };
    auto param_l2_diff = [](const V72ModelParams& a, const V72ModelParams& b) -> double {
        std::vector<float> ha(a.total_numel), hb(b.total_numel);
        EXPECT_EQ(
            cudaMemcpy(ha.data(), a.master_f32, ha.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(
            cudaMemcpy(hb.data(), b.master_f32, hb.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double sq = 0.0;
        for (std::size_t i = 0U; i < ha.size(); ++i) {
            const double d = static_cast<double>(ha[i]) - static_cast<double>(hb[i]);
            sq += d * d;
        }
        return std::sqrt(sq);
    };

    // 1. Atomic checkpoint_meta.json + --from-scratch resume decoupling + --init-actor-eval-ema
    const std::string out_dir = hydra3::v72::test_util::tmp_path("test_v72_ddp_stage_s0_resume");
    std::filesystem::remove_all(out_dir);

    V72RlConfig rc1{};
    rc1.from_scratch = true;
    rc1.init_actor_ckpt = "";
    rc1.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    rc1.out_dir = out_dir;
    rc1.arch = "fast12m";
    rc1.critic_arch = "fast12m";
    rc1.gpus = 2;
    rc1.gens = 2;
    rc1.games = 16;
    rc1.horizon = 4;
    rc1.ppo_epochs = 1;
    rc1.critic_epochs = 1;
    rc1.minibatch_steps = 4;
    rc1.dist_q_rank4 = true;
    rc1.eval_ema_beta = 0.99F;
    rc1.kl_bc_beta = 0.0F;
    rc1.actor_anchor_wd = 0.0F;
    rc1.save_every = 2;
    rc1.seed = 72821ULL;

    const auto s1 = hydra3::v72::run_v72_stage2a_ppo_ddp(rc1, true);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_FALSE(s1.bc_anchor_allocated);
    ASSERT_TRUE(std::filesystem::exists(out_dir + "/checkpoint_meta.json"));
    const std::string meta1 = read_all(out_dir + "/checkpoint_meta.json");
    EXPECT_NE(meta1.find("\"gen\": 2"), std::string::npos);
    EXPECT_NE(meta1.find("\"total_decisions\": "), std::string::npos);
    EXPECT_NE(meta1.find("\"actor_opt_step\": "), std::string::npos);
    EXPECT_NE(meta1.find("\"privq_opt_step\": "), std::string::npos);
    EXPECT_NE(meta1.find("\"use_muon\": false"), std::string::npos);
    EXPECT_NE(meta1.find("\"from_scratch\": true"), std::string::npos);

    // Snapshot gen-2 actor.latest and craft a distinct alt_eval_ema checkpoint.
    const V72ModelConfig acfg = hydra3::v72::v72_actor_config_from_name("fast12m");
    V72ModelParams gen2_actor, alt_eval_ema, gen2_fast_ema;
    gen2_actor.allocate_and_init(acfg, 1ULL, false);
    gen2_actor.load_safetensors(out_dir + "/actor.latest.safetensors", false);
    gen2_fast_ema.allocate_and_init(acfg, 2ULL, false);
    gen2_fast_ema.load_safetensors(out_dir + "/actor.ema.safetensors", false);
    alt_eval_ema.allocate_and_init(acfg, 99991ULL, false);
    const std::string alt_eval_ema_path = out_dir + "/alt_eval_ema.safetensors";
    alt_eval_ema.save_safetensors(alt_eval_ema_path, false, nullptr);

    V72RlConfig rc2 = rc1;
    rc2.from_scratch = true;
    rc2.init_actor_ckpt = out_dir + "/actor.latest.safetensors";
    rc2.init_actor_ema_ckpt = out_dir + "/actor.ema.safetensors";
    rc2.init_actor_eval_ema_ckpt = alt_eval_ema_path;
    rc2.init_privq_ckpt = out_dir + "/privq.latest.safetensors";
    rc2.init_privq_ema_ckpt = out_dir + "/privq.ema.safetensors";
    rc2.resume_opt_state_path = out_dir + "/opt_state.bin";
    rc2.actor_lr = 1.0e-6F;
    rc2.critic_lr = 1.0e-6F;
    rc2.start_gen = 3;
    rc2.gens = 3;
    rc2.save_every = 1;
    const auto s2 = hydra3::v72::run_v72_stage2a_ppo_ddp(rc2, true);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_FALSE(s2.bc_anchor_allocated);
    EXPECT_EQ(s2.total_decisions, s1.total_decisions + 2ULL * 16ULL * 4ULL);
    const std::string meta2 = read_all(out_dir + "/checkpoint_meta.json");
    EXPECT_NE(meta2.find("\"gen\": 3"), std::string::npos);
    EXPECT_NE(meta2.find("\"from_scratch\": true"), std::string::npos);

    V72ModelParams gen3_actor, gen3_eval_ema;
    gen3_actor.allocate_and_init(acfg, 3ULL, false);
    gen3_actor.load_safetensors(out_dir + "/actor.latest.safetensors", false);
    gen3_eval_ema.allocate_and_init(acfg, 4ULL, false);
    gen3_eval_ema.load_safetensors(out_dir + "/actor.eval_ema.safetensors", false);

    // Resumed actor with --from-scratch + --init-actor must stay close to gen2_actor (NOT random!)
    EXPECT_LT(param_l2_diff(gen3_actor, gen2_actor), 1.0);
    // Resumed slow eval_ema must stay close to alt_eval_ema (NOT overwritten by gen2_fast_ema!)
    EXPECT_LT(
        param_l2_diff(gen3_eval_ema, alt_eval_ema),
        param_l2_diff(gen3_eval_ema, gen2_fast_ema) * 0.25
    );

    // Mismatched start_gen vs opt_state.bin gen must fail fast.
    V72RlConfig rc_bad = rc2;
    rc_bad.start_gen = 6;
    rc_bad.gens = 6;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo_ddp(rc_bad, true), std::runtime_error);
    std::filesystem::remove_all(out_dir);

    // 2. Action-Q exact active-mask normalization (1.000x across 8/8 vs 4/8 + NaN-safe masked slots)
    V72ModelConfig qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    V72ModelParams qm;
    qm.allocate_and_init(qcfg, 72831ULL, false);
    constexpr int kB = 8;
    constexpr int kLc = 4;
    constexpr int kTc = kB * kLc;
    V72ModelWorkspace ws;
    ws.allocate(qcfg, kB, kTc);

    const std::size_t one_tok_n = static_cast<std::size_t>(hydra3::v72::kV72SeqLen) *
        static_cast<std::size_t>(qcfg.wire_width);
    std::vector<__nv_bfloat16> h_tok(static_cast<std::size_t>(kB) * one_tok_n);
    for (int b = 0; b < kB; ++b) {
        for (std::size_t j = 0U; j < one_tok_n; ++j) {
            h_tok[static_cast<std::size_t>(b) * one_tok_n + j] =
                __float2bfloat16(0.1F * std::sin(static_cast<float>(j + 1U) * 0.13F));
        }
    }
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(kTc) * 16U, 0);
    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB, kLc);
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(b * kLc);
        for (int k = 0; k < kLc; ++k) {
            const std::size_t row = static_cast<std::size_t>(b * kLc + k) * 16U;
            h_desc[row + 0U] = static_cast<std::int8_t>(k % 3);
            h_desc[row + 1U] = static_cast<std::int8_t>(k + 1);
            h_desc[row + 15U] = 1;
        }
    }

    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint32_t* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_qt = nullptr, *d_qm = nullptr, *d_qrk4 = nullptr, *d_loss7 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(std::uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qt, static_cast<std::size_t>(kTc) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qm, static_cast<std::size_t>(kTc) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qrk4, static_cast<std::size_t>(kTc) * 4U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_loss7, 7U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off, h_off.data(), h_off.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    auto run_masked = [&](bool half_mask,
                          std::vector<float>& out_loss,
                          std::vector<float>& out_gw) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_qt(kTc, qnan), h_qm(kTc, 0.0F), h_qrk4(kTc * 4, qnan);
        for (int b = 0; b < kB; ++b) {
            if (half_mask && ((b & 1) != 0)) {
                continue;
            }
            const int c = b * kLc + 1;
            h_qm[static_cast<std::size_t>(c)] = 1.0F;
            h_qt[static_cast<std::size_t>(c)] = 0.35F;
            h_qrk4[static_cast<std::size_t>(c) * 4U + 0U] = 0.45F;
            h_qrk4[static_cast<std::size_t>(c) * 4U + 1U] = 0.25F;
            h_qrk4[static_cast<std::size_t>(c) * 4U + 2U] = 0.20F;
            h_qrk4[static_cast<std::size_t>(c) * 4U + 3U] = 0.10F;
        }
        ASSERT_EQ(
            cudaMemcpy(d_qt, h_qt.data(), h_qt.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qm, h_qm.data(), h_qm.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qrk4, h_qrk4.data(), h_qrk4.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_loss7, 0, 7U * sizeof(float)), cudaSuccess);
        qm.zero_grad(nullptr);

        V72ForwardInput fin{};
        fin.batch = kB;
        fin.total_cands = kTc;
        fin.tokens_bf16 = d_tok;
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        fin.q_payoff = hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::TenhouUma, 8.5F);
        V72ForwardOutput fout{};
        hydra3::v72::v72_model_forward(qm, ws, fin, fout, true, nullptr);

        V72LossTargets tgt{};
        tgt.q_targets = d_qt;
        tgt.q_mask = d_qm;
        tgt.q_weight = 1.5F;
        tgt.q_rank4_soft_targets = d_qrk4;
        tgt.q_rank4_mask = d_qm;
        tgt.q_rank4_weight = 0.25F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        hydra3::v72::v72_model_backward_and_loss(qm, ws, fin, tgt, d_loss7, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        out_loss.assign(7U, 0.0F);
        ASSERT_EQ(
            cudaMemcpy(out_loss.data(), d_loss7, 7U * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        out_gw.assign(static_cast<std::size_t>(4 * qcfg.width), 0.0F);
        ASSERT_EQ(
            cudaMemcpy(
                out_gw.data(),
                qm.grad.w_q_rank4,
                out_gw.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
    };

    std::vector<float> loss_full, gw_full, loss_half, gw_half;
    run_masked(false, loss_full, gw_full);
    run_masked(true, loss_half, gw_half);
    EXPECT_GT(loss_full[4], 0.0F);
    EXPECT_GT(loss_full[5], 0.0F);
    EXPECT_NEAR(loss_half[4], loss_full[4], 1.0e-5F);
    EXPECT_NEAR(loss_half[5], loss_full[5], 1.0e-5F);
    for (std::size_t i = 0U; i < gw_full.size(); ++i) {
        ASSERT_TRUE(std::isfinite(gw_half[i]));
        EXPECT_NEAR(gw_half[i], gw_full[i], 1.0e-4F);
    }

    (void)cudaFree(d_tok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_qt);
    (void)cudaFree(d_qm);
    (void)cudaFree(d_qrk4);
    (void)cudaFree(d_loss7);
}

}  // namespace
