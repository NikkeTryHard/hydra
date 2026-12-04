#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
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
#include "hydra3/league.hpp"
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
    std::filesystem::path anchor_ckpt;
    std::filesystem::path league_dir;
    std::filesystem::path chord_bc_dir;
    std::string tables_dir = "mahcu/assets";
    std::string chord_dirs_csv;
    std::uint64_t seed = 1ULL;
    std::size_t chord_decisions = 8192U;
    int games = 1024;
    int generations = 1;
    int epochs = 1;
    int minibatch = 1024;
    int crn_group = 1;
    int critic_warmup_gens = 0;
    int snapshot_every = 0;
    float lr = 3e-4F;
    float min_lr = 0.0F;
    float ppo_lambda = 12.0F;
    float gae_lambda = 1.0F;
    float gamma = 1.0F;
    float actor_keep_frac = 1.0F;
    float kl_coef = 0.0F;
    float kl_min_coef = 0.0F;
    float league_frac = 0.0F;
    float lambda_min = 9.0F;
    float lambda_max = 14.0F;
    float lambda_ema = 0.1F;
    float chord_coef = 0.0F;
    float chord_min_coef = 0.0F;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;
    bool adv_norm = false;
    bool easyppo_norm = false;
    bool opp_greedy = false;
    bool dinkelbach_adaptive = false;
    bool chord_tenhou_00a9_only = false;
    bool use_fp8 = false;
    bool telemetry = false;
    bool verbose = false;
};

bool try_parse_ppo_v7_opt(
    const std::vector<std::string>& args,
    std::size_t& i,
    std::string_view a,
    PpoOptions& opt
) {
    if (a == "--min-lr") {
        opt.min_lr = parse_nonneg_float(require_arg(args, i, "--min-lr"), "--min-lr");
    } else if (a == "--warmup-steps") {
        opt.warmup_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--warmup-steps"), "--warmup-steps")
        );
    } else if (a == "--total-steps") {
        opt.total_steps = static_cast<std::uint32_t>(
            parse_u64(require_arg(args, i, "--total-steps"), "--total-steps")
        );
    } else if (a == "--crn-group") {
        opt.crn_group = parse_pos_int(require_arg(args, i, "--crn-group"), "--crn-group");
        if (opt.crn_group != 1 && opt.crn_group != 4) {
            throw std::invalid_argument("--crn-group must be 1 or 4");
        }
    } else if (a == "--gae-lambda") {
        opt.gae_lambda = parse_nonneg_float(require_arg(args, i, "--gae-lambda"), "--gae-lambda");
    } else if (a == "--gamma") {
        opt.gamma = parse_pos_float(require_arg(args, i, "--gamma"), "--gamma");
    } else if (a == "--adv-norm") {
        opt.adv_norm = true;
    } else if (a == "--easyppo-norm") {
        opt.easyppo_norm = true;
    } else if (a == "--actor-keep-frac") {
        opt.actor_keep_frac =
            parse_pos_float(require_arg(args, i, "--actor-keep-frac"), "--actor-keep-frac");
    } else if (a == "--critic-warmup-gens") {
        opt.critic_warmup_gens = static_cast<int>(
            parse_u64(require_arg(args, i, "--critic-warmup-gens"), "--critic-warmup-gens")
        );
    } else if (a == "--anchor-ckpt") {
        opt.anchor_ckpt = require_arg(args, i, "--anchor-ckpt");
    } else if (a == "--kl-coef") {
        opt.kl_coef = parse_nonneg_float(require_arg(args, i, "--kl-coef"), "--kl-coef");
    } else if (a == "--kl-min-coef") {
        opt.kl_min_coef =
            parse_nonneg_float(require_arg(args, i, "--kl-min-coef"), "--kl-min-coef");
    } else if (a == "--league-dir") {
        opt.league_dir = require_arg(args, i, "--league-dir");
    } else if (a == "--league-frac") {
        opt.league_frac =
            parse_nonneg_float(require_arg(args, i, "--league-frac"), "--league-frac");
    } else if (a == "--snapshot-every") {
        opt.snapshot_every = static_cast<int>(
            parse_u64(require_arg(args, i, "--snapshot-every"), "--snapshot-every")
        );
    } else if (a == "--opp-greedy") {
        opt.opp_greedy = true;
    } else if (a == "--dinkelbach-adaptive") {
        opt.dinkelbach_adaptive = true;
    } else if (a == "--lambda-min") {
        opt.lambda_min = parse_pos_float(require_arg(args, i, "--lambda-min"), "--lambda-min");
    } else if (a == "--lambda-max") {
        opt.lambda_max = parse_pos_float(require_arg(args, i, "--lambda-max"), "--lambda-max");
    } else if (a == "--lambda-ema") {
        opt.lambda_ema = parse_pos_float(require_arg(args, i, "--lambda-ema"), "--lambda-ema");
    } else if (a == "--chord-bc-dir") {
        opt.chord_bc_dir = require_arg(args, i, "--chord-bc-dir");
    } else if (a == "--chord-dirs") {
        opt.chord_dirs_csv = std::string(require_arg(args, i, "--chord-dirs"));
    } else if (a == "--chord-tenhou-00a9-only") {
        opt.chord_tenhou_00a9_only = true;
    } else if (a == "--chord-coef") {
        opt.chord_coef = parse_nonneg_float(require_arg(args, i, "--chord-coef"), "--chord-coef");
    } else if (a == "--chord-min-coef") {
        opt.chord_min_coef =
            parse_nonneg_float(require_arg(args, i, "--chord-min-coef"), "--chord-min-coef");
    } else if (a == "--chord-decisions") {
        opt.chord_decisions = static_cast<std::size_t>(
            parse_pos_int(require_arg(args, i, "--chord-decisions"), "--chord-decisions")
        );
    } else {
        return false;
    }
    return true;
}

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
        } else if (a == "--lambda") {
            opt.ppo_lambda = parse_pos_float(require_arg(args, i, "--lambda"), "--lambda");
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
        } else if (try_parse_ppo_v7_opt(args, i, a, opt)) {
            continue;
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
    if (opt.crn_group == 4 && (opt.games % 4) != 0) {
        throw std::invalid_argument("ppo --crn-group 4 requires --games divisible by 4");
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

struct PpoRunContext {
    const PpoOptions* opt = nullptr;
    const mahcu::TableSet* tables = nullptr;
    hydra3::PolicyParams* params = nullptr;
    hydra3::PolicyOptimState* optim = nullptr;
    hydra3::PolicyRunner* runner = nullptr;
    hydra3::PolicyTrainer* trainer = nullptr;
    hydra3::GraphedMinibatchTrainer* mb_trainer = nullptr;
    RolloutArchiveBuffers* arch = nullptr;
    PinnedBuffer<std::uint8_t>* h_legal_count = nullptr;
    PinnedBuffer<std::uint32_t>* h_perm = nullptr;
    hydra3::OptimizerConfig* opt_cfg = nullptr;
    const hydra3::PolicyParams* anchor_params = nullptr;
    AnchorLogpCache* anchor_cache = nullptr;
    LeaguePool* league_pool = nullptr;
    hydra3::LeagueRolloutCollector* league_collector = nullptr;
    ChordBcRunner* chord_runner = nullptr;
    cudaStream_t train_stream = nullptr;
    std::unique_ptr<mahcu::CudaBatch> sp_batch;
    std::unique_ptr<hydra3::GraphedRolloutCollector> sp_collector;
    std::unique_ptr<mahcu::CudaBatch> lg_batch;
    int cur_sp_games = -1;
    int cur_lg_games = -1;
    float cur_lambda = 12.0F;
};

void ensure_rollout_batches(PpoRunContext& ctx, int sp_games, int lg_games, std::uint64_t seed) {
    const mahcu::EngineConfig ecfg{};
    if (sp_games != ctx.cur_sp_games) {
        ctx.sp_batch = nullptr;
        ctx.sp_collector = nullptr;
        if (sp_games > 0) {
            ctx.sp_batch =
                std::make_unique<mahcu::CudaBatch>(ctx.tables->view, ecfg, sp_games, seed);
            ctx.sp_collector = std::make_unique<hydra3::GraphedRolloutCollector>(
                ctx.params->config(),
                sp_games,
                16
            );
        }
        ctx.cur_sp_games = sp_games;
    }
    if (lg_games != ctx.cur_lg_games) {
        ctx.lg_batch = nullptr;
        if (lg_games > 0) {
            ctx.lg_batch =
                std::make_unique<mahcu::CudaBatch>(ctx.tables->view, ecfg, lg_games, seed);
        }
        ctx.cur_lg_games = lg_games;
    }
}

int collect_ppo_rollouts(
    PpoRunContext& ctx,
    std::uint64_t gen_seed,
    int sp_games,
    int lg_games,
    const hydra3::PolicyParams* opp_params,
    const std::string& opp_name,
    std::vector<std::uint64_t>& all_seeds,
    PpoGenMetrics& m,
    std::uint64_t& n_cand_out
) {
    const PpoOptions& opt = *ctx.opt;
    int n_dec = 0;
    n_cand_out = 0U;
    if (sp_games > 0) {
        std::vector<std::uint64_t> sp_seeds(static_cast<std::size_t>(sp_games));
        fill_generation_seeds(sp_seeds, gen_seed, "rollout/sp_crn", opt.crn_group);
        std::ranges::copy(sp_seeds, all_seeds.begin());
        cudaStream_t bstream = static_cast<cudaStream_t>(ctx.sp_batch->device_views().stream);
        ctx.sp_batch->reset_with_host_seeds(sp_seeds.data());
        ctx.arch->ep.slot_offset = 0U;
        const auto roll = ctx.sp_collector->collect_cohort(
            *ctx.sp_batch,
            *ctx.params,
            *ctx.runner,
            hydra3::derive_seed(gen_seed, "rollout/policy", 0ULL),
            false,
            &ctx.arch->ep,
            ctx.cur_lambda
        );
        n_dec += static_cast<int>(roll.total_decisions);
        n_cand_out += roll.total_candidates;
        ctx.sp_batch->extract_outcomes_async(ctx.arch->d_scores4, ctx.arch->d_ranks4, bstream);
        hydra3::cuda_check(cudaStreamSynchronize(bstream), "ppo sp rollout sync");
    }

    m.effective_lambda = ctx.cur_lambda;
    if (lg_games > 0 && opp_params != nullptr) {
        std::vector<std::uint64_t> lg_seeds(static_cast<std::size_t>(lg_games));
        fill_generation_seeds(lg_seeds, gen_seed, "rollout/lg_crn", 4);
        std::ranges::copy(lg_seeds, all_seeds.begin() + sp_games);
        ctx.lg_batch->reset_with_host_seeds(lg_seeds.data());
        ctx.arch->ep.slot_offset = static_cast<std::uint16_t>(sp_games);
        const auto lstats = ctx.league_collector->collect_cohort(
            *ctx.lg_batch,
            *ctx.params,
            *opp_params,
            *ctx.runner,
            hydra3::derive_seed(gen_seed, "rollout/league", 0ULL),
            &ctx.arch->ep,
            ctx.arch->d_scores4 + static_cast<std::size_t>(sp_games) * 4U,
            ctx.arch->d_ranks4 + static_cast<std::size_t>(sp_games) * 4U,
            ctx.cur_lambda,
            opt.opp_greedy
        );
        n_dec += static_cast<int>(lstats.candidate_decisions);
        n_cand_out += lstats.candidate_candidates;
        m.has_league = true;
        m.league_opp = opp_name;
        m.league_delta_pt_10d = lstats.delta_pt_10d;
        m.has_league_dstar = lstats.has_d_star;
        m.league_d_star = lstats.d_star_phoenix;
    }
    ctx.arch->ep.slot_offset = 0U;

    if (n_dec > 0) {
        hydra3::cuda_check(
            cudaMemcpyAsync(
                ctx.h_legal_count->data(),
                ctx.arch->ep.legal_count,
                static_cast<std::size_t>(n_dec),
                cudaMemcpyDeviceToHost,
                ctx.train_stream
            ),
            "ppo D2H legal_count"
        );
        hydra3::cuda_check(cudaStreamSynchronize(ctx.train_stream), "ppo sync lc");
    }
    return n_dec;
}

void run_one_ppo_generation(PpoRunContext& ctx, int gi, std::uint64_t start_gen) {
    const PpoOptions& opt = *ctx.opt;
    const std::uint64_t generation = start_gen + static_cast<std::uint64_t>(gi);
    const std::uint64_t gen_seed = hydra3::derive_seed(opt.seed, "ppo/generation", generation);

    hydra3::HardwareSampler hw_sampler(generation, opt.verbose);
    const auto t_gen0 = Clock::now();

    int lg_games = 0;
    std::string opp_name;
    const hydra3::PolicyParams* opp_params = nullptr;
    if (ctx.league_pool != nullptr && ctx.league_collector != nullptr && opt.league_frac > 0.0F &&
        !ctx.league_pool->empty()) {
        opp_params = ctx.league_pool->pick_opponent(gen_seed, opp_name);
        if (opp_params != nullptr) {
            const int want = static_cast<int>(
                std::lround(static_cast<double>(opt.games) * static_cast<double>(opt.league_frac))
            );
            const int max_b = std::max(1, opt.games / 4);
            const int lg_b = std::clamp((want + 2) / 4, 1, max_b);
            lg_games = lg_b * 4;
        }
    }
    const int sp_games = opt.games - lg_games;
    ensure_rollout_batches(ctx, sp_games, lg_games, opt.seed);

    ctx.arch->reset_cursors_async(ctx.train_stream);
    hydra3::cuda_check(cudaStreamSynchronize(ctx.train_stream), "ppo reset sync");

    std::vector<std::uint64_t> all_seeds(static_cast<std::size_t>(opt.games));
    PpoGenMetrics m{};
    std::uint64_t n_cand = 0U;
    const int n_dec = collect_ppo_rollouts(
        ctx,
        gen_seed,
        sp_games,
        lg_games,
        opp_params,
        opp_name,
        all_seeds,
        m,
        n_cand
    );

    const float cur_kl = cosine_decay_scalar(opt.kl_coef, opt.kl_min_coef, gi, opt.generations);
    const bool critic_only = (gi < opt.critic_warmup_gens);
    m.critic_only = critic_only;

    PpoAdvStageArgs acfg{};
    acfg.anchor_params = ctx.anchor_params;
    acfg.anchor_cache = ctx.anchor_cache;
    acfg.h_legal_count = ctx.h_legal_count->data();
    acfg.total_games = opt.games;
    acfg.sp_games = sp_games;
    acfg.lg_games = lg_games;
    acfg.n_dec = n_dec;
    acfg.critic_classes = ctx.params->config().critic_classes;
    acfg.crn_group = opt.crn_group;
    acfg.critic_warmup_gens = opt.critic_warmup_gens;
    acfg.cur_lambda = ctx.cur_lambda;
    acfg.cur_kl = cur_kl;
    acfg.gamma = opt.gamma;
    acfg.gae_lambda = opt.gae_lambda;
    acfg.actor_keep_frac = opt.actor_keep_frac;
    acfg.adv_norm = opt.adv_norm;
    acfg.easyppo_norm = opt.easyppo_norm;
    prepare_ppo_adv_stage(acfg, *ctx.runner, *ctx.arch, ctx.train_stream, m);
    const auto t_roll1 = Clock::now();

    if (!opt.record_path.empty() && ctx.sp_batch != nullptr && lg_games == 0) {
        record_ppo_generation(
            opt.record_path,
            generation,
            opt.generations,
            opt.games,
            all_seeds,
            *ctx.sp_batch,
            *ctx.arch,
            static_cast<std::uint64_t>(n_dec),
            n_cand,
            ctx.train_stream
        );
    }

    const auto t_learn0 = Clock::now();
    std::iota(ctx.h_perm->data(), ctx.h_perm->data() + static_cast<std::size_t>(n_dec), 0U);

    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;
    ppo_cfg.critic_only = critic_only;
    ppo_cfg.ppo_lambda = ctx.cur_lambda;

    for (int ep = 0; ep < opt.epochs; ++ep) {
        const std::uint64_t shuf_seed =
            hydra3::derive_seed(gen_seed, "train/minibatch", static_cast<std::uint64_t>(ep));
        fast_shuffle_u32(ctx.h_perm->data(), static_cast<std::size_t>(n_dec), shuf_seed);
        const auto st = ctx.mb_trainer->run_epoch_bf16(
            *ctx.params,
            *ctx.optim,
            *ctx.trainer,
            ctx.arch->gather,
            ctx.h_perm->data(),
            n_dec,
            ppo_cfg,
            *ctx.opt_cfg,
            ctx.train_stream,
            ctx.h_legal_count->data(),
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
    if (!critic_only && ctx.chord_runner != nullptr) {
        const float mu_chord =
            cosine_decay_scalar(opt.chord_coef, opt.chord_min_coef, gi, opt.generations);
        m.chord_ce = ctx.chord_runner->run_step(
            *ctx.params,
            *ctx.optim,
            *ctx.trainer,
            *ctx.mb_trainer,
            *ctx.opt_cfg,
            mu_chord,
            ctx.train_stream
        );
    }
    const auto t_learn1 = Clock::now();

    if (opt.dinkelbach_adaptive && m.has_league_dstar) {
        const auto target_lam = static_cast<float>(m.league_d_star + 2.0);
        ctx.cur_lambda = std::clamp(
            (1.0F - opt.lambda_ema) * ctx.cur_lambda + opt.lambda_ema * target_lam,
            opt.lambda_min,
            opt.lambda_max
        );
    }

    const auto t_save0 = Clock::now();
    hydra3::CheckpointMeta save_meta{};
    save_meta.config = ctx.params->config();
    save_meta.updates = generation + 1U;
    save_meta.has_optimizer = true;
    save_meta.opt_cfg = *ctx.opt_cfg;
    save_meta.has_rng = true;
    save_meta.rng_seed = gen_seed;
    hydra3::save_checkpoint_v2(opt.out_path, *ctx.params, ctx.optim, save_meta, ctx.train_stream);
    if (ctx.league_pool != nullptr && opt.snapshot_every > 0 &&
        ((gi + 1) % opt.snapshot_every) == 0) {
        const std::filesystem::path snap_path =
            opt.league_dir / std::format("gen_{:06}.safetensors", generation + 1U);
        hydra3::save_checkpoint_v2(snap_path, *ctx.params, nullptr, save_meta, ctx.train_stream);
        ctx.league_pool->rescan();
    }
    const auto t_save1 = Clock::now();
    hw_sampler.stop();

    print_ppo_generation_json(
        generation,
        opt.out_path,
        opt.games,
        opt.epochs,
        n_dec,
        m,
        opt.telemetry,
        t_gen0,
        t_roll1,
        t_learn0,
        t_learn1,
        t_save0,
        t_save1
    );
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
    opt_cfg.min_lr = opt.min_lr;
    opt_cfg.warmup_steps = opt.warmup_steps;
    opt_cfg.total_steps = opt.total_steps;

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(std::max(opt.games * 1450, 262144));
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(opt.games, cap_dec, cap_act, opt.record_path.empty());

    hydra3::PolicyRunner runner(
        32U * 1024U * 1024U,
        /*allow_inplace_reduction=*/true,
        opt.use_fp8
    );
    hydra3::PolicyTrainer trainer(32U * 1024U * 1024U, opt.use_fp8);
    const int cand_cap = std::max(opt.minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer
        mb_trainer(init_meta.config, opt.minibatch, cand_cap, opt.use_fp8);

    std::unique_ptr<hydra3::PolicyParams> anchor_params;
    std::unique_ptr<AnchorLogpCache> anchor_cache;
    if (!opt.anchor_ckpt.empty()) {
        anchor_params = hydra3::load_checkpoint_v2_new(opt.anchor_ckpt);
        anchor_cache = std::make_unique<AnchorLogpCache>();
    }
    std::unique_ptr<LeaguePool> league_pool;
    std::unique_ptr<hydra3::LeagueRolloutCollector> league_collector;
    if (!opt.league_dir.empty()) {
        std::filesystem::create_directories(opt.league_dir);
        league_pool = std::make_unique<LeaguePool>(opt.league_dir);
        if (opt.league_frac > 0.0F) {
            league_collector =
                std::make_unique<hydra3::LeagueRolloutCollector>(init_meta.config, opt.games, 16);
        }
    }
    std::unique_ptr<ChordBcRunner> chord_runner;
    if (!opt.chord_bc_dir.empty() && opt.chord_coef > 0.0F) {
        chord_runner = std::make_unique<ChordBcRunner>(
            opt.chord_bc_dir,
            opt.chord_dirs_csv,
            opt.chord_tenhou_00a9_only,
            opt.chord_decisions,
            opt.minibatch,
            opt.lr,
            0.5F,
            opt.use_fp8,
            opt.seed,
            init_meta.config
        );
    }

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
        PpoRunContext ctx{
            &opt,
            &tables,
            &params,
            &optim,
            &runner,
            &trainer,
            &mb_trainer,
            &arch,
            &h_legal_count,
            &h_perm,
            &opt_cfg,
            anchor_params.get(),
            anchor_cache.get(),
            league_pool.get(),
            league_collector.get(),
            chord_runner.get(),
            train_stream,
            nullptr,
            nullptr,
            nullptr,
            -1,
            -1,
            opt.ppo_lambda,
        };

        const std::uint64_t start_gen = loaded_meta.updates;
        for (int gi = 0; gi < opt.generations; ++gi) {
            run_one_ppo_generation(ctx, gi, start_gen);
        }
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();
    return 0;
}

}  // namespace hydra3::cli
