#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <numbers>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "../src/v71_bc_buffers.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/config.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace {

using namespace hydra3::v71;

std::vector<std::string> split_ws(std::string_view text) {
    std::istringstream iss{std::string(text)};
    std::vector<std::string> out;
    for (std::string tok; iss >> tok;) {
        out.push_back(std::move(tok));
    }
    return out;
}

#ifdef HYDRA3_HAS_BC_RUST
using i8 = std::int8_t;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u64 = std::uint64_t;

[[nodiscard]] constexpr i8 swap_face_ref(i8 f) noexcept {
    return (f >= 0 && f < 9) ? static_cast<i8>(f + 9)
                             : ((f >= 9 && f < 18) ? static_cast<i8>(f - 9) : f);
}

[[nodiscard]] constexpr i8 swap_action_ref(i8 a) noexcept {
    if ((a >= 0 && a <= 8) || (a >= 37 && a <= 45) || (a >= 87 && a <= 95)) {
        return static_cast<i8>(a + 9);
    }
    if ((a >= 9 && a <= 17) || (a >= 46 && a <= 54) || (a >= 96 && a <= 104)) {
        return static_cast<i8>(a - 9);
    }
    return (a == 34 || a == 121) ? static_cast<i8>(a + 1)
                                 : ((a == 35 || a == 122) ? static_cast<i8>(a - 1) : a);
}

void push_desc(
    std::vector<i8>& d,
    i8 aid,
    i8 kind,
    i8 src,
    i8 face,
    i8 red,
    i8 draw,
    i8 rii,
    i8 r0,
    i8 r1 = -1,
    i8 r2 = -1,
    i8 r3 = -1
) {
    const std::array<i8, 16>
        row{aid, kind, src, face, red, draw, rii, r0, r1, r2, r3, red, 0, 0, 0, 0};
    d.insert(d.end(), row.begin(), row.end());
}

[[nodiscard]] std::vector<i8> make_mp_test_descriptors() {
    std::vector<i8> d;
    for (int f = 0; f < 18; ++f) {
        const auto fi = static_cast<i8>(f);
        push_desc(d, static_cast<i8>(87 + f), 3, 4, fi, 0, 0, 1, fi);
    }
    push_desc(d, 121, 3, 4, 4, 1, 0, 1, 4);
    push_desc(d, 122, 3, 4, 13, 1, 0, 1, 13);
    push_desc(d, 123, 3, 4, 22, 1, 0, 1, 22);
    push_desc(d, 124, 3, 4, 27, 0, 1, 1, 27);
    for (const i8 a : std::array<i8, 6>{0, 8, 9, 17, 18, 33}) {
        push_desc(d, a, 1, 4, a, 0, 0, 0, a);
    }
    push_desc(d, 34, 1, 4, 4, 1, 0, 0, 4);
    push_desc(d, 35, 1, 4, 13, 1, 0, 0, 13);
    push_desc(d, 36, 1, 4, 22, 1, 0, 0, 22);
    for (const i8 f : std::array<i8, 6>{0, 8, 9, 17, 20, 31}) {
        push_desc(d, static_cast<i8>(37 + f), 7, 4, f, 0, 0, 0, f, f, f, f);
    }
    push_desc(d, 78, 4, 3, 1, 0, 0, 0, 0, 2);
    push_desc(d, 80, 4, 3, 13, 0, 0, 0, 12, 14);
    push_desc(d, 82, 4, 3, 20, 0, 0, 0, 18, 19);
    push_desc(d, 84, 0, 4, -1, 0, 0, 0, -1);
    return d;
}
#endif

TEST(V71BcCpu, WsdAndCosineLrSchedule) {
    const V71LrScheduleConfig wsd{LrScheduleKind::Wsd, 4.0e-4F, 1.5e-5F, 100U, 400U, 900U};
    const double peak = static_cast<double>(wsd.peak_lr);
    const double min_l = static_cast<double>(wsd.min_lr);

    EXPECT_NEAR(compute_v71_lr(wsd, 0U), peak * 0.01, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 1U), peak * 0.01, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 50U), peak * 0.5, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 100U), peak, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 101U), peak, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 300U), peak, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 500U), peak, 1.0e-12);

    const double qtr = min_l + 0.5 * (peak - min_l) * (1.0 + std::cos(std::numbers::pi * 0.25));
    EXPECT_NEAR(compute_v71_lr(wsd, 600U), qtr, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 700U), 0.5 * (peak + min_l), 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 900U), min_l, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(wsd, 1200U), min_l, 1.0e-12);

    V71LrScheduleConfig stable_only = wsd;
    stable_only.total_steps = 0U;
    EXPECT_NEAR(compute_v71_lr(stable_only, 5000U), peak, 1.0e-12);

    const V71LrScheduleConfig cos_cfg{LrScheduleKind::Cosine, 4.0e-4F, 1.5e-5F, 100U, 0U, 500U};
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 0U), peak * 0.01, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 50U), peak * 0.5, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 100U), peak, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 300U), 0.5 * (peak + min_l), 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 500U), min_l, 1.0e-12);
    EXPECT_NEAR(compute_v71_lr(cos_cfg, 900U), min_l, 1.0e-12);

    const V71LrScheduleConfig flat{LrScheduleKind::Cosine, 4.0e-4F, 1.5e-5F, 0U, 0U, 0U};
    EXPECT_NEAR(compute_v71_lr(flat, 10U), peak, 1.0e-12);
}

TEST(V71BcCpu, LabelSmoothingAnnealing) {
    constexpr float kS = 0.015F;
    constexpr float kE = 0.005F;
    auto eval = [](std::uint32_t step, std::uint32_t total = 900U) {
        return compute_v71_label_smoothing(kS, kE, step, 100U, 400U, total);
    };
    EXPECT_FLOAT_EQ(eval(0U), kS);
    EXPECT_FLOAT_EQ(eval(50U), kS);
    EXPECT_FLOAT_EQ(eval(500U), kS);
    EXPECT_NEAR(static_cast<double>(eval(600U)), 0.0125, 1.0e-7);
    EXPECT_NEAR(static_cast<double>(eval(700U)), 0.0100, 1.0e-7);
    EXPECT_NEAR(static_cast<double>(eval(800U)), 0.0075, 1.0e-7);
    EXPECT_NEAR(static_cast<double>(eval(900U)), static_cast<double>(kE), 1.0e-7);
    EXPECT_NEAR(static_cast<double>(eval(1500U)), static_cast<double>(kE), 1.0e-7);
    EXPECT_FLOAT_EQ(eval(999U, 0U), kS);
    EXPECT_EQ(compute_v71_label_smoothing(0.0F, 0.0F, 0U, 100U, 400U, 900U), 0.0F);
    EXPECT_EQ(compute_v71_label_smoothing(0.0F, 0.0F, 700U, 100U, 400U, 900U), 0.0F);
    EXPECT_EQ(compute_v71_label_smoothing(-0.01F, -0.02F, 700U, 100U, 400U, 900U), 0.0F);
}

TEST(V71BcCpu, BcStateJsonRoundtripAndDefaults) {
    const V71BcStateJson full{2U, 137U, 987654U, 4321U, 1234567890ULL, 0.43215678, true};
    const V71BcStateJson dec = parse_v71_bc_state_json(format_v71_bc_state_json(full));
    EXPECT_EQ(dec.epoch, full.epoch);
    EXPECT_EQ(dec.chunk_idx, full.chunk_idx);
    EXPECT_EQ(dec.next_game_cursor, full.next_game_cursor);
    EXPECT_EQ(dec.next_decision_offset, full.next_decision_offset);
    EXPECT_EQ(dec.decisions_seen, full.decisions_seen);
    EXPECT_TRUE(dec.has_best_val_ce);
    EXPECT_NEAR(dec.best_val_ce, full.best_val_ce, 1.0e-7);

    V71BcStateJson no_best = full;
    no_best.has_best_val_ce = false;
    const V71BcStateJson dec_nb = parse_v71_bc_state_json(format_v71_bc_state_json(no_best));
    EXPECT_EQ(dec_nb.epoch, full.epoch);
    EXPECT_EQ(dec_nb.decisions_seen, full.decisions_seen);
    EXPECT_FALSE(dec_nb.has_best_val_ce);

    for (const std::string_view raw : std::array<std::string_view, 3>{"", "null", "{}"}) {
        const V71BcStateJson def = parse_v71_bc_state_json(raw);
        EXPECT_EQ(def.epoch + def.chunk_idx + def.next_game_cursor + def.next_decision_offset, 0U);
        EXPECT_EQ(def.decisions_seen, 0U);
        EXPECT_FALSE(def.has_best_val_ce);
    }

    const V71BcStateJson part = parse_v71_bc_state_json(R"({"epoch":3,"decisions_seen":42000})");
    EXPECT_EQ(part.epoch, 3U);
    EXPECT_EQ(part.decisions_seen, 42000U);
    EXPECT_EQ(part.chunk_idx, 0U);
    EXPECT_FALSE(part.has_best_val_ce);
}

TEST(V71BcCpu, CheckpointMetadataMapRoundtripAndValidation) {
    const V71ModelConfig actor_cfg = V71ModelConfig::v71_tiny_test(/*priv_critic=*/false);
    ASSERT_TRUE(actor_cfg.enable_belief_heads && !actor_cfg.is_priv_critic);

    const V71BcStateJson st{1U, 50U, 0U, 0U, 3276800ULL, 0.4512, true};
    V71CheckpointMeta meta{};
    meta.config = actor_cfg;
    meta.updates = 17U;
    meta.opt_step = 4096U;
    meta.has_optimizer = true;
    meta.has_rng = true;
    meta.rng_seed = 0xCAFEBABEULL;
    meta.bc_state_json = format_v71_bc_state_json(st);
    meta.provenance_json = R"({"stage":"bc_v71_unit"})";
    meta.lineage_json = R"([{"phase_idx":1,"updates":17}])";
    meta.run_id = "v71-bc-test-run";
    meta.phase_idx = 1U;
    meta.parent_ckpt_path = "/ckpts/parent.safetensors";
    meta.parent_ckpt_sha256 = std::string(64U, 'a');
    meta.anchor_ckpt_sha256 = std::string(64U, 'b');
    meta.cli_argv_json = R"(["bc","--arch","v7.1"])";
    meta.arch_version = "v7.1";
    meta.precision = "bf16_sr";
    meta.soup_sources_json = R"([{"path":"step_1.safetensors","weight":0.5,"opt_step":100}])";

    const auto md = build_v71_checkpoint_metadata_map(
        actor_cfg,
        actor_cfg.parameter_count(),
        true,
        meta.opt_step,
        meta
    );
    EXPECT_EQ(md.at("format"), std::string(kCheckpointFormatV71));
    EXPECT_EQ(md.at("arch_version"), std::string(kArchVersionV71));
    EXPECT_EQ(md.at("wire_version"), std::to_string(kWireVersionV71));
    EXPECT_EQ(md.at("git_sha"), std::string(hydra3::get_build_info().git_sha));
    EXPECT_EQ(md.at("binary_sha256"), hydra3::compute_self_binary_sha256());

    const V71CheckpointMeta p = parse_v71_checkpoint_metadata_map(md);
    EXPECT_EQ(p.config.width, actor_cfg.width);
    EXPECT_EQ(p.config.depth, actor_cfg.depth);
    EXPECT_EQ(p.config.heads, actor_cfg.heads);
    EXPECT_EQ(p.config.ff, actor_cfg.ff);
    EXPECT_EQ(p.config.token_width, actor_cfg.token_width);
    EXPECT_EQ(p.config.num_actions, actor_cfg.num_actions);
    EXPECT_EQ(p.config.critic_classes, actor_cfg.critic_classes);
    EXPECT_EQ(p.config.pma_seeds, actor_cfg.pma_seeds);
    EXPECT_EQ(p.config.hl_gauss_bins, actor_cfg.hl_gauss_bins);
    EXPECT_EQ(p.config.belief_rank, actor_cfg.belief_rank);
    EXPECT_FLOAT_EQ(p.config.logit_softcap, actor_cfg.logit_softcap);
    EXPECT_FLOAT_EQ(p.config.rms_eps, actor_cfg.rms_eps);
    EXPECT_TRUE(p.config.enable_belief_heads && !p.config.is_priv_critic);
    EXPECT_EQ(p.updates, meta.updates);
    EXPECT_EQ(p.opt_step, meta.opt_step);
    EXPECT_TRUE(p.has_optimizer && p.has_rng);
    EXPECT_EQ(p.rng_seed, meta.rng_seed);
    EXPECT_EQ(p.run_id, meta.run_id);
    EXPECT_EQ(p.phase_idx, meta.phase_idx);
    EXPECT_EQ(p.parent_ckpt_path, meta.parent_ckpt_path);
    EXPECT_EQ(p.parent_ckpt_sha256, meta.parent_ckpt_sha256);
    EXPECT_EQ(p.anchor_ckpt_sha256, meta.anchor_ckpt_sha256);
    EXPECT_EQ(p.cli_argv_json, meta.cli_argv_json);
    EXPECT_EQ(p.provenance_json, meta.provenance_json);
    EXPECT_EQ(p.lineage_json, meta.lineage_json);
    EXPECT_EQ(p.arch_version, "v7.1");
    EXPECT_EQ(p.precision, "bf16_sr");
    EXPECT_EQ(p.soup_sources_json, meta.soup_sources_json);
    EXPECT_EQ(parse_v71_bc_state_json(p.bc_state_json).decisions_seen, st.decisions_seen);

    const V71ModelConfig priv_cfg = V71ModelConfig::v71_tiny_test(/*priv_critic=*/true);
    V71CheckpointMeta priv_meta{};
    priv_meta.config = priv_cfg;
    const auto priv_md = build_v71_checkpoint_metadata_map(
        priv_cfg,
        priv_cfg.parameter_count(),
        false,
        0U,
        priv_meta
    );
    const V71CheckpointMeta pp = parse_v71_checkpoint_metadata_map(priv_md);
    EXPECT_TRUE(pp.config.is_priv_critic && !pp.config.enable_belief_heads && !pp.has_optimizer);
    EXPECT_EQ(pp.config.priv_feat_dim, priv_cfg.priv_feat_dim);

    auto bad_fmt = md;
    bad_fmt["format"] = "hydra3.policy.v2";
    EXPECT_THROW((void)parse_v71_checkpoint_metadata_map(bad_fmt), std::exception);

    auto bad_wire = md;
    bad_wire["wire_version"] = "1";
    bad_wire["wire"] = "1";
    EXPECT_THROW((void)parse_v71_checkpoint_metadata_map(bad_wire), std::exception);

    auto missing_fmt = md;
    missing_fmt.erase("format");
    EXPECT_THROW((void)parse_v71_checkpoint_metadata_map(missing_fmt), std::exception);
}

TEST(V71BcCpu, ParseV71BcOptionsFlags) {
    const V71BcOptions opt = parse_v71_bc_options(split_ws(
        "bc /data/mjai /ckpts/init.safetensors /ckpts/out.safetensors "
        "--precision bf16_sr --lr-schedule wsd --reservoir-decisions 1048576 --augment 1 "
        "--grp-weights /tmp/grp.bin --player-weights /tmp/eb.tsv --label-smoothing 0.02 "
        "--snapshot-every-steps 25000 --snapshot-dir /tmp/snaps --epochs 2 --minibatch 256 "
        "--grad-accum 8 --lr 3e-4 --min-lr 1e-5 --warmup-steps 2000 --total-steps 50000 "
        "--value-coef 0.4 --chunk-decisions 32768 --val-decisions 65536 "
        "--dirs tenhou-houou-2020,tenhou-houou-2021 --val-dirs tenhou-houou-2026 "
        "--manifest /tmp/v71.manifest --best-out /tmp/best.safetensors --seed 77 "
        "--resume --eval-at-start --eval-only --telemetry"
    ));
    EXPECT_EQ(opt.source_path, std::filesystem::path("/data/mjai"));
    EXPECT_EQ(opt.init_path, std::filesystem::path("/ckpts/init.safetensors"));
    EXPECT_EQ(opt.out_path, std::filesystem::path("/ckpts/out.safetensors"));
    EXPECT_EQ(opt.precision, PrecisionMode::Bf16Sr);
    EXPECT_EQ(opt.lr_schedule, LrScheduleKind::Wsd);
    EXPECT_EQ(opt.reservoir_decisions, 1048576U);
    EXPECT_EQ(opt.augment_mode, 1);
    EXPECT_EQ(opt.grp_weights_path, std::filesystem::path("/tmp/grp.bin"));
    EXPECT_EQ(opt.player_weights_path, std::filesystem::path("/tmp/eb.tsv"));
    EXPECT_NEAR(static_cast<double>(opt.label_smoothing), 0.02, 1.0e-6);
    EXPECT_EQ(opt.snapshot_every_steps, 25000U);
    EXPECT_EQ(opt.snapshot_dir, std::filesystem::path("/tmp/snaps"));
    EXPECT_EQ(opt.epochs, 2);
    EXPECT_EQ(opt.minibatch, 256);
    EXPECT_EQ(opt.grad_accum, 8);
    EXPECT_NEAR(static_cast<double>(opt.lr), 3.0e-4, 1.0e-7);
    EXPECT_NEAR(static_cast<double>(opt.min_lr), 1.0e-5, 1.0e-8);
    EXPECT_EQ(opt.warmup_steps, 2000U);
    EXPECT_EQ(opt.total_steps, 50000U);
    EXPECT_NEAR(static_cast<double>(opt.value_coef), 0.4, 1.0e-6);
    EXPECT_EQ(opt.chunk_decisions, 32768U);
    EXPECT_EQ(opt.val_decisions, 65536U);
    EXPECT_EQ(opt.dirs_csv, "tenhou-houou-2020,tenhou-houou-2021");
    EXPECT_EQ(opt.val_dirs_csv, "tenhou-houou-2026");
    EXPECT_EQ(opt.manifest_path, std::filesystem::path("/tmp/v71.manifest"));
    EXPECT_EQ(opt.best_out_path, std::filesystem::path("/tmp/best.safetensors"));
    EXPECT_EQ(opt.seed, 77ULL);
    EXPECT_TRUE(opt.resume && opt.eval_at_start && opt.eval_only && opt.telemetry);

    const V71BcOptions tf32_cos =
        parse_v71_bc_options(split_ws("bc s i.st o.st --precision tf32 --lr-schedule cosine"));
    EXPECT_EQ(tf32_cos.precision, PrecisionMode::Tf32);
    EXPECT_EQ(tf32_cos.lr_schedule, LrScheduleKind::Cosine);
    EXPECT_EQ(
        parse_v71_bc_options(split_ws("bc s i.st o.st --precision fp32")).precision,
        PrecisionMode::Fp32
    );

    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --unknown-v71-flag")),
        std::exception
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --precision int4")),
        std::exception
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --lr-schedule poly")),
        std::exception
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --lr-schedule wsd --total-steps 1000")),
        std::invalid_argument
    );
    const V71BcOptions rc = parse_v71_bc_options(
        split_ws("bc s i.st o.st --resume --reset-cursor --allow-cold-opt --stable-steps 500")
    );
    EXPECT_TRUE(rc.resume && rc.reset_cursor && rc.allow_cold_opt);
    EXPECT_EQ(rc.stable_steps, 500U);
    EXPECT_EQ(rc.num_gpus, 1);

    EXPECT_EQ(parse_v71_bc_options(split_ws("bc s i.st o.st --gpus 0")).num_gpus, 0);
    EXPECT_EQ(parse_v71_bc_options(split_ws("bc s i.st o.st --gpus 4")).num_gpus, 4);
    EXPECT_THROW((void)parse_v71_bc_options(split_ws("bc s i.st o.st --gpus -1")), std::exception);
    EXPECT_THROW((void)parse_v71_bc_options(split_ws("bc s i.st o.st --gpus 65")), std::exception);
    EXPECT_THROW((void)parse_v71_bc_options(split_ws("bc s i.st o.st --gpus two")), std::exception);
}

TEST(V71BcCpu, ParseV711RootCauseFlagsAndValidation) {
    const V71BcOptions def = parse_v71_bc_options(split_ws("bc s i.st o.st"));
    EXPECT_FLOAT_EQ(def.critic_lr_scale, 1.0F);
    EXPECT_FLOAT_EQ(def.critic_wd, -1.0F);
    EXPECT_FLOAT_EQ(def.norm_wd, 0.0F);
    EXPECT_FALSE(def.cautious_wd);
    EXPECT_FALSE(def.detach_critic_enc);
    EXPECT_FALSE(def.critic_subsample_kyoku);

    const V71BcOptions on = parse_v71_bc_options(split_ws(
        "bc s i.st o.st --critic-lr-scale 0.25 --critic-wd 0.05 --norm-wd 0.002 "
        "--cautious-wd --detach-critic-enc --critic-subsample-kyoku"
    ));
    EXPECT_NEAR(static_cast<double>(on.critic_lr_scale), 0.25, 1.0e-6);
    EXPECT_NEAR(static_cast<double>(on.critic_wd), 0.05, 1.0e-6);
    EXPECT_NEAR(static_cast<double>(on.norm_wd), 0.002, 1.0e-6);
    EXPECT_TRUE(on.cautious_wd);
    EXPECT_TRUE(on.detach_critic_enc);
    EXPECT_TRUE(on.critic_subsample_kyoku);

    const V71BcOptions zero = parse_v71_bc_options(split_ws(
        "bc s i.st o.st --critic-lr-scale 0.0 --critic-wd 0.0 --norm-wd 0.0 "
        "--cautious-wd --no-cautious-wd"
    ));
    EXPECT_FLOAT_EQ(zero.critic_lr_scale, 0.0F);
    EXPECT_FLOAT_EQ(zero.critic_wd, 0.0F);
    EXPECT_FLOAT_EQ(zero.norm_wd, 0.0F);
    EXPECT_FALSE(zero.cautious_wd);

    EXPECT_FLOAT_EQ(
        parse_v71_bc_options(split_ws("bc s i.st o.st --critic-lr-scale 10.0")).critic_lr_scale,
        10.0F
    );

    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --critic-lr-scale 99.0")),
        std::invalid_argument
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --critic-lr-scale 10.01")),
        std::invalid_argument
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --critic-lr-scale -0.1")),
        std::invalid_argument
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --critic-wd -0.01")),
        std::invalid_argument
    );
    EXPECT_THROW(
        (void)parse_v71_bc_options(split_ws("bc s i.st o.st --norm-wd -0.01")),
        std::invalid_argument
    );
}

TEST(V71BcCpu, ShouldDispatchV71BcNewBoolFlags) {
    struct TempFileGuard {
        std::filesystem::path path;

        explicit TempFileGuard(std::string_view tag) {
            static std::atomic<std::uint64_t> seq{0U};
            const std::uint64_t id = seq.fetch_add(1U, std::memory_order_relaxed);
            path = std::filesystem::temp_directory_path() /
                ("hydra3_v71_bc_cpu_" + std::to_string(::getpid()) + "_" + std::string(tag) + "_" +
                 std::to_string(id) + ".safetensors");
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }

        ~TempFileGuard() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }

        TempFileGuard(const TempFileGuard&) = delete;
        TempFileGuard& operator=(const TempFileGuard&) = delete;
        TempFileGuard(TempFileGuard&&) = delete;
        TempFileGuard& operator=(TempFileGuard&&) = delete;
    };

    const TempFileGuard ckpt("dispatch");
    const std::array<float, 1> dummy_w{1.0F};
    const std::array<hydra3::StWriteTensor, 1> items{{
        {"dummy", hydra3::StDtype::F32, {1U}, std::as_bytes(std::span<const float>(dummy_w))},
    }};
    const std::map<std::string, std::string> meta{{"format", std::string(kCheckpointFormatV71)}};
    hydra3::write_safetensors_atomic(ckpt.path, items, meta);
    ASSERT_TRUE(is_v71_checkpoint(ckpt.path));

    const std::string p = ckpt.path.string();
    EXPECT_TRUE(bc_detail::should_dispatch_v71_bc({"bc", "--cautious-wd", "src", p, "out.st"}));
    EXPECT_TRUE(bc_detail::should_dispatch_v71_bc({"bc", "--no-cautious-wd", "src", p, "out.st"}));
    EXPECT_TRUE(
        bc_detail::should_dispatch_v71_bc({"bc", "--detach-critic-enc", "src", p, "out.st"})
    );
    EXPECT_TRUE(
        bc_detail::should_dispatch_v71_bc({"bc", "--critic-subsample-kyoku", "src", p, "out.st"})
    );
    EXPECT_TRUE(
        bc_detail::should_dispatch_v71_bc(
            {"bc",
             "--cautious-wd",
             "--detach-critic-enc",
             "--critic-subsample-kyoku",
             "--critic-lr-scale",
             "0.25",
             "--critic-wd",
             "0.05",
             "--norm-wd",
             "0.0",
             "src",
             p,
             "out.st"}
        )
    );
    EXPECT_FALSE(
        bc_detail::should_dispatch_v71_bc(
            {"bc", "--detach-critic-enc", "src", "nonexistent_v2.safetensors", "out.st"}
        )
    );
}

#ifdef HYDRA3_HAS_BC_RUST
TEST(V71BcCpu, RustMpSwapExactInvolution) {
    constexpr std::size_t kTokElems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);
    std::vector<u16> orig_tok(kTokElems, 0U);
    for (int r = 0; r < kTokenCount; ++r) {
        for (int c = 0; c < kTokenWidth; ++c) {
            const unsigned int pat = static_cast<unsigned int>((r * 73 + c * 17) & 0x07FF);
            orig_tok[static_cast<std::size_t>(r * kTokenWidth + c)] =
                static_cast<u16>(0x3800U + pat);
        }
    }
    const std::vector<i8> orig_desc = make_mp_test_descriptors();
    const std::size_t lc = orig_desc.size() / static_cast<std::size_t>(kActionWidth);
    std::array<u8, 34> orig_b1{};
    for (std::size_t f = 0U; f < 34U; ++f) {
        orig_b1[f] = (f % 5U == 4U) ? 255U : static_cast<u8>((f * 3U + 1U) % 4U);
    }
    const std::array<u64, 3> orig_b2b{
        0x0000'0003'152A'8413ULL,
        0x0000'0002'AA55'01FFULL,
        0x0000'0001'4000'0201ULL
    };

    std::vector<u16> tok = orig_tok;
    std::vector<i8> desc = orig_desc;
    std::array<u8, 34> b1 = orig_b1;
    std::array<u64, 3> b2b = orig_b2b;

    ASSERT_EQ(
        h3_bc_v71_augment_mp_swap_test(tok.data(), desc.data(), lc, b1.data(), b2b.data()),
        0
    );

    for (int f = 0; f < 9; ++f) {
        for (int c = 0; c < kTokenWidth; ++c) {
            const std::size_t m = static_cast<std::size_t>(f * kTokenWidth + c);
            const std::size_t p = static_cast<std::size_t>((f + 9) * kTokenWidth + c);
            EXPECT_EQ(tok[m], orig_tok[p]);
            EXPECT_EQ(tok[p], orig_tok[m]);
        }
        EXPECT_EQ(b1[static_cast<std::size_t>(f)], orig_b1[static_cast<std::size_t>(f + 9)]);
        EXPECT_EQ(b1[static_cast<std::size_t>(f + 9)], orig_b1[static_cast<std::size_t>(f)]);
    }
    for (int f = 18; f < 34; ++f) {
        for (int c = 0; c < kTokenWidth; ++c) {
            const std::size_t idx = static_cast<std::size_t>(f * kTokenWidth + c);
            EXPECT_EQ(tok[idx], orig_tok[idx]);
        }
        EXPECT_EQ(b1[static_cast<std::size_t>(f)], orig_b1[static_cast<std::size_t>(f)]);
    }
    for (int rel = 0; rel < 4; ++rel) {
        const std::size_t base = static_cast<std::size_t>((34 + rel) * kTokenWidth);
        EXPECT_EQ(tok[base + 45U], orig_tok[base + 46U]);
        EXPECT_EQ(tok[base + 46U], orig_tok[base + 45U]);
        for (std::size_t c = 0U; c < static_cast<std::size_t>(kTokenWidth); ++c) {
            if (c != 45U && c != 46U) {
                EXPECT_EQ(tok[base + c], orig_tok[base + c]);
            }
        }
    }
    for (std::size_t c = 0U; c < static_cast<std::size_t>(kTokenWidth); ++c) {
        EXPECT_EQ(
            tok[static_cast<std::size_t>(38 * kTokenWidth) + c],
            orig_tok[static_cast<std::size_t>(38 * kTokenWidth) + c]
        );
    }
    for (std::size_t r = 0U; r < lc; ++r) {
        const std::size_t off = r * static_cast<std::size_t>(kActionWidth);
        EXPECT_EQ(desc[off + 0U], swap_action_ref(orig_desc[off + 0U]));
        EXPECT_EQ(desc[off + 3U], swap_face_ref(orig_desc[off + 3U]));
        for (std::size_t col = 7U; col <= 10U; ++col) {
            EXPECT_EQ(desc[off + col], swap_face_ref(orig_desc[off + col]));
        }
        for (std::size_t col = 1U; col < 16U; ++col) {
            if (col != 3U && (col < 7U || col > 10U)) {
                EXPECT_EQ(desc[off + col], orig_desc[off + col]);
            }
        }
    }
    for (std::size_t o = 0U; o < 3U; ++o) {
        const u64 m = orig_b2b[o] & 0x1FFULL;
        const u64 p = (orig_b2b[o] >> 9U) & 0x1FFULL;
        EXPECT_EQ(b2b[o], (orig_b2b[o] & ~0x3FFFFULL) | (m << 9U) | p);
    }

    ASSERT_EQ(
        h3_bc_v71_augment_mp_swap_test(tok.data(), desc.data(), lc, b1.data(), b2b.data()),
        0
    );
    EXPECT_EQ(tok, orig_tok);
    EXPECT_EQ(desc, orig_desc);
    EXPECT_EQ(b1, orig_b1);
    EXPECT_EQ(b2b, orig_b2b);
}
#endif

}  // namespace
