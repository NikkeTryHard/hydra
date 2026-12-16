#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "mahcu/cuda_batch.hpp"

namespace hydra3::cli {

namespace {

struct BenchOptions {
    hydra3::ModelConfig cfg{};
    std::string tables_dir = "mahcu/assets";
    std::uint64_t seed = 1ULL;
    int games = 1024;
    int generations = 2;
    int epochs = 1;
    int minibatch = 1024;
    bool use_fp8 = false;
};

BenchOptions parse_bench_options(const std::vector<std::string>& args) {
    BenchOptions bopt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--games") {
            bopt.games = parse_pos_int(require_arg(args, i, "--games"), "--games");
        } else if (a == "--generations") {
            bopt.generations =
                parse_pos_int(require_arg(args, i, "--generations"), "--generations");
        } else if (a == "--epochs") {
            bopt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            bopt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--seed") {
            bopt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            bopt.tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a == "--scorer") {
            const auto sc = require_arg(args, i, "--scorer");
            if (sc == "edit") {
                bopt.cfg.scorer = hydra3::ScorerKind::Edit;
            } else if (sc == "plain") {
                bopt.cfg.scorer = hydra3::ScorerKind::Plain;
            } else {
                throw std::invalid_argument("invalid --scorer: must be edit or plain");
            }
        } else if (a == "--width") {
            bopt.cfg.width = parse_pos_int(require_arg(args, i, "--width"), "--width");
        } else if (a == "--depth") {
            bopt.cfg.depth = parse_pos_int(require_arg(args, i, "--depth"), "--depth");
        } else if (a == "--heads") {
            bopt.cfg.heads = parse_pos_int(require_arg(args, i, "--heads"), "--heads");
        } else if (a == "--ff") {
            bopt.cfg.ff = parse_pos_int(require_arg(args, i, "--ff"), "--ff");
        } else if (a == "--critic-classes") {
            bopt.cfg.critic_classes =
                parse_pos_int(require_arg(args, i, "--critic-classes"), "--critic-classes");
        } else if (a == "--gated-attn") {
            bopt.cfg.gated_attn = true;
        } else if (a == "--attn-res") {
            bopt.cfg.attn_res = true;
        } else if (a == "--v7") {
            bopt.cfg.critic_classes = 4;
            bopt.cfg.gated_attn = true;
            bopt.cfg.attn_res = true;
        } else if (a == "--precision") {
            bopt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else {
            throw std::invalid_argument("unknown bench option: " + std::string(a));
        }
    }
    bopt.cfg.validate();
    return bopt;
}

int run_init_v71(const std::vector<std::string>& args) {
    hydra3::v71::V71ModelConfig cfg{};
    std::uint64_t seed = 1ULL;
    std::filesystem::path output;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--v71") {
            continue;
        }
        if (a == "--width") {
            cfg.width = parse_pos_int(require_arg(args, i, "--width"), "--width");
        } else if (a == "--depth") {
            cfg.depth = parse_pos_int(require_arg(args, i, "--depth"), "--depth");
        } else if (a == "--heads") {
            cfg.heads = parse_pos_int(require_arg(args, i, "--heads"), "--heads");
        } else if (a == "--ff") {
            cfg.ff = parse_pos_int(require_arg(args, i, "--ff"), "--ff");
        } else if (a == "--belief-rank") {
            cfg.belief_rank = parse_pos_int(require_arg(args, i, "--belief-rank"), "--belief-rank");
        } else if (a == "--priv-critic") {
            cfg.is_priv_critic = true;
            cfg.enable_belief_heads = false;
        } else if (a == "--no-belief-heads") {
            cfg.enable_belief_heads = false;
        } else if (a == "--seed") {
            seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown v7.1 init option: " + std::string(a));
        } else if (output.empty()) {
            output = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (output.empty()) {
        throw std::invalid_argument("init --v71 requires <out.safetensors>");
    }

    cfg.validate();
    hydra3::v71::V71PolicyParams params(cfg, hydra3::v71::PrecisionMode::Fp32);
    params.init_seeded(seed);
    hydra3::v71::V71CheckpointMeta meta{};
    meta.config = cfg;
    meta.updates = 0U;
    meta.opt_step = 0U;
    meta.has_rng = true;
    meta.rng_seed = seed;
    meta.precision = "fp32";
    hydra3::v71::save_v71_checkpoint(output, params, nullptr, meta);

    std::println(
        R"({{"checkpoint":{},"arch":"v7.1","trainable_parameters":{},"trained":false}})",
        json_escape(output.string()),
        params.total_numel()
    );
    return 0;
}

}  // namespace

int cmd_init(const std::vector<std::string>& args) {
    if (std::ranges::find(args, std::string_view("--v71")) != args.end()) {
        return run_init_v71(args);
    }
    hydra3::ModelConfig cfg{};
    std::uint64_t seed = 1ULL;
    std::filesystem::path output;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--scorer") {
            const auto sc = require_arg(args, i, "--scorer");
            if (sc == "edit") {
                cfg.scorer = hydra3::ScorerKind::Edit;
            } else if (sc == "plain") {
                cfg.scorer = hydra3::ScorerKind::Plain;
            } else {
                throw std::invalid_argument("invalid --scorer: must be edit or plain");
            }
        } else if (a == "--width") {
            cfg.width = parse_pos_int(require_arg(args, i, "--width"), "--width");
        } else if (a == "--depth") {
            cfg.depth = parse_pos_int(require_arg(args, i, "--depth"), "--depth");
        } else if (a == "--heads") {
            cfg.heads = parse_pos_int(require_arg(args, i, "--heads"), "--heads");
        } else if (a == "--ff") {
            cfg.ff = parse_pos_int(require_arg(args, i, "--ff"), "--ff");
        } else if (a == "--critic-classes") {
            cfg.critic_classes =
                parse_pos_int(require_arg(args, i, "--critic-classes"), "--critic-classes");
        } else if (a == "--gated-attn") {
            cfg.gated_attn = true;
        } else if (a == "--attn-res") {
            cfg.attn_res = true;
        } else if (a == "--v7") {
            cfg.critic_classes = 4;
            cfg.gated_attn = true;
            cfg.attn_res = true;
        } else if (a == "--seed") {
            seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown init option: " + std::string(a));
        } else if (output.empty()) {
            output = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (output.empty()) {
        throw std::invalid_argument("init requires <out.safetensors>");
    }

    cfg.validate();
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::CheckpointMeta meta{};
    meta.config = cfg;
    meta.updates = 0U;
    meta.has_rng = true;
    meta.rng_seed = seed;
    hydra3::save_checkpoint_v2(output, params, nullptr, meta);

    std::println(
        R"({{"checkpoint":{},"trainable_parameters":{},"trained":false}})",
        json_escape(output.string()),
        params.total_numel()
    );
    return 0;
}

int cmd_bench(const std::vector<std::string>& args) {
    const BenchOptions bopt = parse_bench_options(args);
    const hydra3::ModelConfig& cfg = bopt.cfg;
    const std::string& tables_dir = bopt.tables_dir;
    const int games = bopt.games;
    const int generations = bopt.generations;
    const int epochs = bopt.epochs;
    const int minibatch = bopt.minibatch;
    const std::uint64_t seed = bopt.seed;
    const bool use_fp8 = bopt.use_fp8;

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::PolicyOptimState optim(params);

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(games, cap_dec, cap_act);

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, seed);
    const std::size_t cublas_ws = hydra3::query_device_profile().cublas_ws_bytes;
    hydra3::PolicyRunner runner(cublas_ws, /*allow_inplace_reduction=*/true, use_fp8);
    hydra3::GraphedRolloutCollector collector(cfg, games, 16);
    hydra3::PolicyTrainer trainer(cublas_ws, use_fp8);
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, minibatch, cand_cap, use_fp8);

    cudaStream_t train_stream = nullptr;
    int least_pri = 0;
    int greatest_pri = 0;
    hydra3::cuda_check(
        cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
        "bench stream priority range"
    );
    const int train_pri = hydra3::main_train_stream_priority(least_pri, greatest_pri);
    hydra3::cuda_check(
        cudaStreamCreateWithPriority(&train_stream, cudaStreamNonBlocking, train_pri),
        "bench stream"
    );
    auto stream_cleanup = [&] noexcept {
        if (train_stream != nullptr) {
            (void)cudaStreamDestroy(train_stream);
            train_stream = nullptr;
        }
    };

    double total_roll_ms = 0.0;
    double total_learn_ms = 0.0;
    std::uint64_t total_dec = 0U;
    std::uint32_t total_skips = 0U;

    try {
        const hydra3::OptimizerConfig opt_cfg{};
        const hydra3::PpoConfig ppo_cfg{};
        PinnedBuffer<std::uint8_t> h_legal_count(cap_dec);
        PinnedBuffer<std::uint32_t> h_perm(cap_dec);
        std::vector<std::uint64_t> lane_seeds(static_cast<std::size_t>(games));

        auto run_one = [&](std::uint64_t gen_idx,
                           double& roll_ms_out,
                           double& learn_ms_out,
                           std::uint64_t& dec_out,
                           std::uint32_t& skips_out) {
            const std::uint64_t gen_seed = hydra3::derive_seed(seed, "bench/generation", gen_idx);
            const auto t0 = Clock::now();
            for (int g = 0; g < games; ++g) {
                lane_seeds[static_cast<std::size_t>(g)] =
                    hydra3::derive_seed(gen_seed, "rollout/game", static_cast<std::uint64_t>(g));
            }
            cudaStream_t bstream = static_cast<cudaStream_t>(batch.device_views().stream);
            arch.reset_cursors_async(bstream);
            batch.reset_with_host_seeds(lane_seeds.data());
            const auto roll = collector.collect_cohort(
                batch,
                params,
                runner,
                hydra3::derive_seed(gen_seed, "rollout/policy", 0ULL),
                false,
                &arch.ep
            );
            const int n_dec = static_cast<int>(roll.total_decisions);
            batch.extract_outcomes_async(arch.d_scores4, arch.d_ranks4, bstream);
            hydra3::kernels::launch_fill_terminal_targets_f32(
                arch.ep.slot,
                arch.ep.seat,
                arch.d_ranks4,
                arch.d_target,
                n_dec,
                bstream
            );
            hydra3::cuda_check(
                cudaMemcpyAsync(
                    h_legal_count.data(),
                    arch.ep.legal_count,
                    static_cast<std::size_t>(n_dec),
                    cudaMemcpyDeviceToHost,
                    bstream
                ),
                "bench D2H legal"
            );
            hydra3::cuda_check(cudaStreamSynchronize(bstream), "bench rollout sync");
            const auto t1 = Clock::now();

            std::iota(h_perm.data(), h_perm.data() + static_cast<std::size_t>(n_dec), 0U);
            std::uint32_t skips = 0U;
            for (int ep = 0; ep < epochs; ++ep) {
                fast_shuffle_u32(
                    h_perm.data(),
                    static_cast<std::size_t>(n_dec),
                    hydra3::derive_seed(gen_seed, "train/minibatch", static_cast<std::uint64_t>(ep))
                );
                const auto st = mb_trainer.run_epoch_bf16(
                    params,
                    optim,
                    trainer,
                    arch.gather,
                    h_perm.data(),
                    n_dec,
                    ppo_cfg,
                    opt_cfg,
                    train_stream,
                    h_legal_count.data(),
                    /*include_tail=*/true
                );
                skips += st.nonfinite_skips;
            }
            const auto t2 = Clock::now();
            roll_ms_out = elapsed_ms(t0, t1);
            learn_ms_out = elapsed_ms(t1, t2);
            dec_out = roll.total_decisions;
            skips_out = skips;
        };

        // Warmup generation, which captures the rollout and three-tier training graphs
        // and probes the cuBLASLt plans.
        double w_rm = 0.0;
        double w_lm = 0.0;
        std::uint64_t w_dec = 0U;
        std::uint32_t w_sk = 0U;
        run_one(std::uint64_t{0U}, w_rm, w_lm, w_dec, w_sk);

        for (int g = 0; g < generations; ++g) {
            double rm = 0.0;
            double lm = 0.0;
            std::uint64_t dec = 0U;
            std::uint32_t sk = 0U;
            run_one(static_cast<std::uint64_t>(g) + std::uint64_t{1U}, rm, lm, dec, sk);
            total_roll_ms += rm;
            total_learn_ms += lm;
            total_dec += dec;
            total_skips += sk;
        }
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();

    const double roll_dps = static_cast<double>(total_dec) / (total_roll_ms * 1e-3);
    const double learn_dps = static_cast<double>(total_dec * static_cast<std::uint64_t>(epochs)) /
        (total_learn_ms * 1e-3);
    const double e2e_dps =
        static_cast<double>(total_dec) / ((total_roll_ms + total_learn_ms) * 1e-3);
    const double ws_mib = static_cast<double>(mb_trainer.workspace_bytes()) / (1024.0 * 1024.0);

    std::println(
        R"({{"precision":"{}","games":{},"generations":{},"epochs":{},"minibatch":{},"decisions":{},"nonfinite_skips":{},"rollout_ms":{:.2f},"learner_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f},"train_ws_mib":{:.2f}}})",
        use_fp8 ? "fp8" : "bf16",
        games,
        generations,
        epochs,
        minibatch,
        total_dec,
        total_skips,
        total_roll_ms,
        total_learn_ms,
        total_roll_ms + total_learn_ms,
        roll_dps,
        learn_dps,
        e2e_dps,
        ws_mib
    );
    return 0;
}

}  // namespace hydra3::cli
