#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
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
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/cuda_batch.hpp"

namespace hydra3::cli {

namespace {

struct PpoOptions {
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path record_path;
    std::string tables_dir = "mahcu/assets";
    int games = 1024;
    int generations = 1;
    int epochs = 1;
    int minibatch = 1024;
    float lr = 3e-4F;
    std::uint64_t seed = 1ULL;
    bool use_fp8 = false;
    bool telemetry = false;
    bool verbose = false;
};

PpoOptions parse_ppo_options(const std::vector<std::string>& args) {
    PpoOptions opt{};
    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--games") {
            opt.games = parse_pos_int(require_arg(args, i, "--games"), "--games");
        } else if (a == "--generations") {
            opt.generations = parse_pos_int(require_arg(args, i, "--generations"), "--generations");
        } else if (a == "--epochs") {
            opt.epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            opt.minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--lr") {
            opt.lr = parse_pos_float(require_arg(args, i, "--lr"), "--lr");
        } else if (a == "--precision") {
            opt.use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else if (a == "--seed") {
            opt.seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            opt.tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a == "--record") {
            opt.record_path = require_arg(args, i, "--record");
        } else if (a == "--telemetry") {
            opt.telemetry = true;
        } else if (a == "-v" || a == "--verbose") {
            opt.verbose = true;
            opt.telemetry = true;
        } else if (a.starts_with('-')) {
            throw std::invalid_argument("unknown ppo option: " + std::string(a));
        } else if (opt.init_path.empty()) {
            opt.init_path = a;
        } else if (opt.out_path.empty()) {
            opt.out_path = a;
        } else {
            throw std::invalid_argument("unexpected positional argument: " + std::string(a));
        }
    }
    if (opt.init_path.empty() || opt.out_path.empty()) {
        throw std::invalid_argument("ppo requires <init.safetensors> <out.safetensors>");
    }
    return opt;
}

void record_ppo_generation(
    const std::filesystem::path& record_path,
    std::uint64_t generation,
    int total_generations,
    int games,
    const std::vector<std::uint64_t>& lane_seeds,
    mahcu::CudaBatch& batch,
    const RolloutArchiveBuffers& arch,
    std::uint64_t total_decisions,
    std::uint64_t total_candidates,
    cudaStream_t train_stream
) {
    std::vector<std::int32_t> h_sc(static_cast<std::size_t>(games) * 4U);
    std::vector<std::uint8_t> h_rk(static_cast<std::size_t>(games) * 4U);
    batch.download_outcomes(h_sc.data(), h_rk.data());
    std::vector<hydra3::H3CorpGameRecord> recs(static_cast<std::size_t>(games));
    for (int g = 0; g < games; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        recs[gu].seed = lane_seeds[gu];
        for (int s = 0; s < 4; ++s) {
            recs[gu].scores[s] = h_sc[gu * 4U + static_cast<std::size_t>(s)];
            recs[gu].ranks[s] = h_rk[gu * 4U + static_cast<std::size_t>(s)];
        }
    }
    const auto rec_dst = generation_record_path(record_path, generation, total_generations);
    hydra3::write_h3corp_from_gpu(
        rec_dst,
        arch.corp,
        total_decisions,
        total_candidates,
        recs,
        train_stream
    );
}

struct PpoGenMetrics {
    double sum_pol = 0.0;
    double sum_ent = 0.0;
    double sum_kl = 0.0;
    double sum_clip = 0.0;
    double sum_val = 0.0;
    std::uint64_t total_actor_rows = 0U;
    std::uint64_t total_val_rows = 0U;
    int total_updates = 0;
    std::uint32_t total_skips = 0U;
};

void print_ppo_generation_json(
    std::uint64_t generation,
    const PpoOptions& opt,
    int n_dec,
    const PpoGenMetrics& m,
    Clock::time_point t_gen0,
    Clock::time_point t_roll1,
    Clock::time_point t_learn0,
    Clock::time_point t_learn1,
    Clock::time_point t_save0,
    Clock::time_point t_save1
) {
    const double pol_loss =
        (m.total_actor_rows > 0U) ? (m.sum_pol / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double ent =
        (m.total_actor_rows > 0U) ? (m.sum_ent / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double kl =
        (m.total_actor_rows > 0U) ? (m.sum_kl / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double clip_frac =
        (m.total_actor_rows > 0U) ? (m.sum_clip / static_cast<double>(m.total_actor_rows)) : 0.0;
    const double val_loss =
        (m.total_val_rows > 0U) ? (m.sum_val / static_cast<double>(m.total_val_rows)) : 0.0;
    const std::uint64_t trainable_one_epoch =
        (opt.epochs > 0) ? (m.total_actor_rows / static_cast<std::uint64_t>(opt.epochs)) : 0U;

    std::print(
        R"({{"generation":{},"checkpoint":{},"games":{},"decisions":{},"trainable_decisions":{},"updates":{},"policy_loss":{:.6f},"value_loss":{:.6f},"entropy":{:.6f},"approx_kl":{:.6f},"clip_fraction":{:.6f},"nonfinite_skips":{})",
        generation,
        json_escape(opt.out_path.string()),
        opt.games,
        n_dec,
        trainable_one_epoch,
        m.total_updates,
        pol_loss,
        val_loss,
        ent,
        kl,
        clip_frac,
        m.total_skips
    );
    if (opt.telemetry) {
        const double roll_ms = elapsed_ms(t_gen0, t_roll1);
        const double learn_ms = elapsed_ms(t_learn0, t_learn1);
        const double save_ms = elapsed_ms(t_save0, t_save1);
        const double total_ms = elapsed_ms(t_gen0, t_save1);
        const double roll_dps = static_cast<double>(n_dec) / (roll_ms * 1e-3);
        const double learn_dps = static_cast<double>(m.total_val_rows) / (learn_ms * 1e-3);
        const double e2e_dps = static_cast<double>(n_dec) / ((roll_ms + learn_ms) * 1e-3);
        std::print(
            R"(,"telemetry":{{"rollout_ms":{:.2f},"learner_ms":{:.2f},"checkpoint_ms":{:.2f},"total_ms":{:.2f},"rollout_dec_per_s":{:.0f},"learner_dec_per_s":{:.0f},"e2e_dec_per_s":{:.0f}}})",
            roll_ms,
            learn_ms,
            save_ms,
            total_ms,
            roll_dps,
            learn_dps,
            e2e_dps
        );
    }
    std::println("}}");
    (void)std::fflush(stdout);
}

}  // namespace

int cmd_ppo(const std::vector<std::string>& args) {
    const PpoOptions opt = parse_ppo_options(args);

    const mahcu::TableSet tables = load_mahcu_tables(opt.tables_dir);
    const hydra3::CheckpointMeta init_meta = hydra3::read_checkpoint_meta(opt.init_path);
    hydra3::PolicyParams params(init_meta.config);
    hydra3::PolicyOptimState optim(params);
    hydra3::CheckpointMeta loaded_meta{};
    hydra3::load_checkpoint_v2(opt.init_path, params, &optim, &loaded_meta);

    hydra3::OptimizerConfig opt_cfg =
        loaded_meta.has_optimizer ? loaded_meta.opt_cfg : hydra3::OptimizerConfig{};
    opt_cfg.lr = opt.lr;
    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(opt.games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(opt.games, cap_dec, cap_act, opt.record_path.empty());

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, opt.games, opt.seed);
    hydra3::PolicyRunner runner(
        32U * 1024U * 1024U,
        /*allow_inplace_reduction=*/true,
        opt.use_fp8
    );
    hydra3::GraphedRolloutCollector collector(init_meta.config, opt.games, 16);
    hydra3::PolicyTrainer trainer(32U * 1024U * 1024U, opt.use_fp8);
    const int cand_cap = std::max(opt.minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer
        mb_trainer(init_meta.config, opt.minibatch, cand_cap, opt.use_fp8);

    cudaStream_t train_stream = nullptr;
    hydra3::cuda_check(
        cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking),
        "ppo train stream"
    );
    auto stream_cleanup = [&] noexcept {
        if (train_stream != nullptr) {
            (void)cudaStreamDestroy(train_stream);
            train_stream = nullptr;
        }
    };

    try {
        PinnedBuffer<std::uint8_t> h_legal_count(cap_dec);
        PinnedBuffer<std::uint32_t> h_perm(cap_dec);
        std::vector<std::uint64_t> lane_seeds(static_cast<std::size_t>(opt.games));

        const std::uint64_t start_gen = loaded_meta.updates;
        for (int gi = 0; gi < opt.generations; ++gi) {
            const std::uint64_t generation = start_gen + static_cast<std::uint64_t>(gi);
            const std::uint64_t gen_seed =
                hydra3::derive_seed(opt.seed, "ppo/generation", generation);

            hydra3::HardwareSampler hw_sampler(generation, opt.verbose);
            const auto t_gen0 = Clock::now();

            for (int g = 0; g < opt.games; ++g) {
                lane_seeds[static_cast<std::size_t>(g)] =
                    hydra3::derive_seed(gen_seed, "rollout/game", static_cast<std::uint64_t>(g));
            }
            cudaStream_t bstream = static_cast<cudaStream_t>(batch.device_views().stream);
            arch.reset_cursors_async(bstream);
            batch.reset_with_host_seeds(lane_seeds.data());

            const std::uint64_t policy_seed = hydra3::derive_seed(gen_seed, "rollout/policy", 0ULL);
            const auto roll =
                collector.collect_cohort(batch, params, runner, policy_seed, false, &arch.ep);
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
                "ppo D2H legal_count"
            );
            hydra3::cuda_check(cudaStreamSynchronize(bstream), "ppo post-rollout sync");
            const auto t_roll1 = Clock::now();

            if (!opt.record_path.empty()) {
                record_ppo_generation(
                    opt.record_path,
                    generation,
                    opt.generations,
                    opt.games,
                    lane_seeds,
                    batch,
                    arch,
                    roll.total_decisions,
                    roll.total_candidates,
                    train_stream
                );
            }

            const auto t_learn0 = Clock::now();
            std::iota(h_perm.data(), h_perm.data() + static_cast<std::size_t>(n_dec), 0U);

            PpoGenMetrics m{};
            for (int ep = 0; ep < opt.epochs; ++ep) {
                const std::uint64_t shuf_seed = hydra3::derive_seed(
                    gen_seed,
                    "train/minibatch",
                    static_cast<std::uint64_t>(ep)
                );
                fast_shuffle_u32(h_perm.data(), static_cast<std::size_t>(n_dec), shuf_seed);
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
                m.sum_pol += st.policy_loss * static_cast<double>(st.trainable_decisions);
                m.sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
                m.sum_kl += st.approx_kl * static_cast<double>(st.trainable_decisions);
                m.sum_clip += st.clip_fraction * static_cast<double>(st.trainable_decisions);
                m.sum_val += st.value_loss * static_cast<double>(st.decisions_processed);
                m.total_actor_rows += st.trainable_decisions;
                m.total_val_rows += st.decisions_processed;
                m.total_updates += st.minibatches;
                m.total_skips += st.nonfinite_skips;
            }
            const auto t_learn1 = Clock::now();

            const auto t_save0 = Clock::now();
            hydra3::CheckpointMeta save_meta{};
            save_meta.config = init_meta.config;
            save_meta.updates = generation + 1U;
            save_meta.has_optimizer = true;
            save_meta.opt_cfg = opt_cfg;
            save_meta.has_rng = true;
            save_meta.rng_seed = gen_seed;
            hydra3::save_checkpoint_v2(opt.out_path, params, &optim, save_meta, train_stream);
            const auto t_save1 = Clock::now();
            hw_sampler.stop();

            print_ppo_generation_json(
                generation,
                opt,
                n_dec,
                m,
                t_gen0,
                t_roll1,
                t_learn0,
                t_learn1,
                t_save0,
                t_save1
            );
        }
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();
    return 0;
}

int cmd_bench(const std::vector<std::string>& args) {
    hydra3::ModelConfig cfg{};
    std::string tables_dir = "mahcu/assets";
    int games = 1024;
    int generations = 2;
    int epochs = 1;
    int minibatch = 1024;
    std::uint64_t seed = 1ULL;
    bool use_fp8 = false;

    for (std::size_t i = 1U; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--games") {
            games = parse_pos_int(require_arg(args, i, "--games"), "--games");
        } else if (a == "--generations") {
            generations = parse_pos_int(require_arg(args, i, "--generations"), "--generations");
        } else if (a == "--epochs") {
            epochs = parse_pos_int(require_arg(args, i, "--epochs"), "--epochs");
        } else if (a == "--minibatch") {
            minibatch = parse_pos_int(require_arg(args, i, "--minibatch"), "--minibatch");
        } else if (a == "--seed") {
            seed = parse_u64(require_arg(args, i, "--seed"), "--seed");
        } else if (a == "--tables") {
            tables_dir = std::string(require_arg(args, i, "--tables"));
        } else if (a == "--scorer") {
            const auto sc = require_arg(args, i, "--scorer");
            cfg.scorer = (sc == "plain") ? hydra3::ScorerKind::Plain : hydra3::ScorerKind::Edit;
        } else if (a == "--precision") {
            use_fp8 = parse_precision_fp8(require_arg(args, i, "--precision"));
        } else {
            throw std::invalid_argument("unknown bench option: " + std::string(a));
        }
    }

    const mahcu::TableSet tables = load_mahcu_tables(tables_dir);
    hydra3::PolicyParams params(cfg);
    hydra3::init_policy_seeded(params, seed);
    hydra3::PolicyOptimState optim(params);

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(games, cap_dec, cap_act);

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, seed);
    hydra3::PolicyRunner runner(32U * 1024U * 1024U, /*allow_inplace_reduction=*/true, use_fp8);
    hydra3::GraphedRolloutCollector collector(cfg, games, 16);
    hydra3::PolicyTrainer trainer(32U * 1024U * 1024U, use_fp8);
    const int cand_cap = std::max(minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, minibatch, cand_cap, use_fp8);

    cudaStream_t train_stream = nullptr;
    hydra3::cuda_check(
        cudaStreamCreateWithFlags(&train_stream, cudaStreamNonBlocking),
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
        run_one(0ULL, w_rm, w_lm, w_dec, w_sk);

        for (int g = 0; g < generations; ++g) {
            double rm = 0.0;
            double lm = 0.0;
            std::uint64_t dec = 0U;
            std::uint32_t sk = 0U;
            run_one(static_cast<std::uint64_t>(g) + 1ULL, rm, lm, dec, sk);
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
