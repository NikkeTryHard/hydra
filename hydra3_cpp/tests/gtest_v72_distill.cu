#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>

#include "hydra3/v72/v72_distill.hpp"
#include "v72_test_tmp.hpp"

namespace {

TEST(V72Distill, EndToEndGpuSelfPlayDistillationSmokeAndCheckpoint) {
    hydra3::v72::V72DistillConfig cfg{};
    cfg.teacher_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_distill_smoke");
    cfg.arch = "fast12m";
    cfg.steps = 8;
    cfg.games = 32;
    cfg.grad_accum = 2;
    cfg.rollout_stride = 1;
    cfg.warmup_ticks = 6;
    cfg.warmup_steps = 2;
    cfg.lr_muon = 3.0e-3F;
    cfg.lr_adamw = 1.0e-3F;
    cfg.log_every = 4;
    cfg.save_every = 8;
    cfg.seed = 72777ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage1_distill(cfg);
    EXPECT_EQ(sum.steps_done, 8);
    EXPECT_EQ(sum.total_states, 32ULL * 2ULL * 8ULL);
    EXPECT_TRUE(std::isfinite(sum.first_kl));
    EXPECT_TRUE(std::isfinite(sum.last_kl));
    // Verify finite positive throughput without flaking under racecheck (~2 states/s).
    EXPECT_TRUE(std::isfinite(sum.states_per_sec));
    EXPECT_GT(sum.states_per_sec, 0.0);
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/latest.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/latest.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/metrics.jsonl"));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Distill, V72TeacherSoftTargetsSanitizerSmoke) {
    // Minimal 1-step teacher_type="v72" smoke so v72_teacher_v72_soft_targets_kernel stays covered
    // under default uncapped racecheck without paying the 8-step 54M teacher benchmark cost.
    hydra3::v72::V72DistillConfig cfg{};
    cfg.teacher_ckpt = "__synthetic__";
    cfg.teacher_type = "v72";
    cfg.teacher_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_distill_v72teacher_smoke");
    cfg.arch = "fast12m";
    cfg.steps = 1;
    cfg.games = 8;
    cfg.grad_accum = 1;
    cfg.rollout_stride = 1;
    cfg.warmup_ticks = 1;
    cfg.warmup_steps = 0;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72779ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage1_distill(cfg);
    EXPECT_EQ(sum.steps_done, 1);
    EXPECT_EQ(sum.total_states, 8ULL);
    EXPECT_TRUE(std::isfinite(sum.first_kl));
    EXPECT_TRUE(std::isfinite(sum.last_kl));
    std::filesystem::remove_all(cfg.out_dir);
}

}  // namespace
