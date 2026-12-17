#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/league.hpp"
#include "hydra3/model.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/cuda_batch.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::cli {

namespace {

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
    std::array<PinnedBuffer<std::uint32_t>*, 2> h_perm{nullptr, nullptr};
    PinnedBuffer<double>* h_adv_scratch = nullptr;
    hydra3::OptimizerConfig* opt_cfg = nullptr;
    const hydra3::PolicyParams* anchor_params = nullptr;
    AnchorLogpCache* anchor_cache = nullptr;
    LeaguePool* league_pool = nullptr;
    hydra3::LeagueRolloutCollector* league_collector = nullptr;
    ChordBcRunner* chord_runner = nullptr;
    const H3BcManifest* val_bc_manifest = nullptr;
    BcValCache* val_bc_cache = nullptr;
    hydra3::AsyncCheckpointWriter* ckpt_writer = nullptr;
    PpoWeightDiagTracker* weight_diag = nullptr;
    cudaStream_t train_stream = nullptr;
    std::unique_ptr<mahcu::CudaBatch> sp_batch;
    std::unique_ptr<hydra3::GraphedRolloutCollector> sp_collector;
    std::unique_ptr<mahcu::CudaBatch> lg_batch;
    const hydra3::PolicyParams* cached_opp_params = nullptr;
    std::string cached_opp_name;
    double best_eval_pt10 = -1e30;
    std::uint64_t total_gens = 0U;
    int cur_sp_games = -1;
    int cur_lg_games = -1;
    float cur_lambda = 12.0F;
    float cur_kl_loss_coef = 0.0F;
    bool pending_snap_rescan = false;
    bool trainer_fp8_scales_ready = false;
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
    PpoPhaseTimings& timings,
    std::uint64_t& n_cand_out
) {
    const PpoOptions& opt = *ctx.opt;
    std::uint64_t raw_dec = 0U;
    n_cand_out = 0U;
    m.sp_games = sp_games;
    m.lg_games = lg_games;
    if (sp_games > 0) {
        const auto t_sp0 = Clock::now();
        std::vector<std::uint64_t> sp_seeds(static_cast<std::size_t>(sp_games));
        fill_generation_seeds(sp_seeds, gen_seed, "rollout/sp_crn", opt.crn_group);
        std::ranges::copy(sp_seeds, all_seeds.begin());
        cudaStream_t bstream = static_cast<cudaStream_t>(ctx.sp_batch->device_views().stream);
        if (opt.use_fp8 && ctx.trainer_fp8_scales_ready) {
            hydra3::kernels::launch_copy_fp8_e4m3_scales(
                ctx.mb_trainer->fp8_scales(),
                ctx.sp_collector->fp8_scales(),
                true,
                bstream
            );
        }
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
        raw_dec += roll.total_decisions;
        n_cand_out += roll.total_candidates;
        ctx.sp_batch->extract_outcomes_async(ctx.arch->d_scores4, ctx.arch->d_ranks4, bstream);
        hydra3::cuda_check(cudaStreamSynchronize(bstream), "ppo sp rollout sync");
        timings.sp_rollout_ms = elapsed_ms(t_sp0, Clock::now());
    }

    m.effective_lambda = ctx.cur_lambda;
    if (lg_games > 0 && opp_params != nullptr) {
        const auto t_lg0 = Clock::now();
        std::vector<std::uint64_t> lg_seeds(static_cast<std::size_t>(lg_games));
        fill_generation_seeds(lg_seeds, gen_seed, "rollout/lg_crn", 4);
        std::ranges::copy(lg_seeds, all_seeds.begin() + sp_games);
        cudaStream_t lg_stream = static_cast<cudaStream_t>(ctx.lg_batch->device_views().stream);
        if (opt.use_fp8 && ctx.trainer_fp8_scales_ready) {
            hydra3::kernels::launch_copy_fp8_e4m3_scales(
                ctx.mb_trainer->fp8_scales(),
                ctx.league_collector->cand_fp8_scales(),
                true,
                lg_stream
            );
        }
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
            opt.opp_greedy,
            opt.league_opp_fp8
        );
        raw_dec += lstats.candidate_decisions;
        n_cand_out += lstats.candidate_candidates;
        m.has_league = true;
        m.league_opp = opp_name;
        m.league_delta_pt_10d = lstats.delta_pt_10d;
        const auto& lp = lstats.placements_first_to_fourth;
        const auto ltot = static_cast<double>(lp[0] + lp[1] + lp[2] + lp[3]);
        m.league_delta_pt_7d =
            (ltot > 0.0) ? ((90.0 * lp[0] + 45.0 * lp[1] - 135.0 * lp[3]) / ltot) : 0.0;
        m.league_mean_rank = lstats.candidate_mean_rank;
        m.league_placements = lstats.placements_first_to_fourth;
        m.league_turns = lstats.turns_executed;
        m.league_decisions = lstats.candidate_decisions;
        m.has_league_dstar = lstats.has_d_star;
        m.league_d_star = lstats.d_star_phoenix;
        timings.league_rollout_ms = elapsed_ms(t_lg0, Clock::now());
    }
    ctx.arch->ep.slot_offset = 0U;

    if (raw_dec > ctx.arch->cap_dec || n_cand_out > ctx.arch->cap_act) {
        std::println(
            stderr,
            "WARN: rollout archive overflow (dec={}/{}, cand={}/{}); clamping to cap_dec",
            raw_dec,
            ctx.arch->cap_dec,
            n_cand_out,
            ctx.arch->cap_act
        );
    }
    const int n_dec = static_cast<int>(
        std::min<std::uint64_t>(raw_dec, static_cast<std::uint64_t>(ctx.arch->cap_dec))
    );
    n_cand_out = std::min<std::uint64_t>(n_cand_out, static_cast<std::uint64_t>(ctx.arch->cap_act));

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

hydra3::CheckpointMeta make_ppo_ckpt_meta(
    const PpoRunContext& ctx,
    std::uint64_t updates,
    std::uint64_t rng_seed
) {
    hydra3::CheckpointMeta meta{};
    meta.config = ctx.params->config();
    meta.updates = updates;
    meta.has_optimizer = true;
    meta.opt_cfg = *ctx.opt_cfg;
    meta.has_rng = true;
    meta.rng_seed = rng_seed;
    meta.has_ppo_lambda = true;
    meta.ppo_lambda = ctx.cur_lambda;
    if (std::isfinite(ctx.best_eval_pt10) && ctx.best_eval_pt10 > -1e29) {
        meta.has_ppo_best_eval_pt10 = true;
        meta.ppo_best_eval_pt10 = ctx.best_eval_pt10;
    }
    return meta;
}

void maybe_run_periodic_evals(
    PpoRunContext& ctx,
    std::uint64_t done_gens,
    std::uint32_t opt_step,
    bool at_start
) {
    const PpoOptions& opt = *ctx.opt;
    const bool do_anchor_eval = (ctx.anchor_params != nullptr) &&
        (at_start ? opt.eval_at_start
                  : (opt.eval_every > 0 && done_gens > 0U &&
                     (done_gens % static_cast<std::uint64_t>(opt.eval_every)) == 0U));
    if (do_anchor_eval) {
        hydra3::cuda_check(cudaStreamSynchronize(ctx.train_stream), "ppo pre-eval sync");
        const std::uint64_t eval_seed = hydra3::derive_seed(opt.seed, "ppo/eval", 0ULL);
        const hydra3::EvalResult res = hydra3::evaluate_paired_gpu(
            ctx.tables->view,
            *ctx.params,
            *ctx.anchor_params,
            *ctx.runner,
            opt.eval_blocks,
            eval_seed,
            opt.eval_cohort
        );
        const bool is_best = (res.delta_pt_10d > ctx.best_eval_pt10);
        if (is_best) {
            ctx.best_eval_pt10 = res.delta_pt_10d;
            if (!opt.best_out.empty()) {
                const hydra3::CheckpointMeta best_meta =
                    make_ppo_ckpt_meta(ctx, done_gens, eval_seed);
                ctx.ckpt_writer->enqueue_save(
                    opt.best_out,
                    {},
                    *ctx.params,
                    ctx.optim,
                    best_meta,
                    ctx.train_stream
                );
            }
        }
        print_ppo_anchor_eval_json(
            done_gens,
            opt_step,
            opt.anchor_ckpt,
            res,
            is_best,
            ctx.best_eval_pt10
        );
    }

#ifdef HYDRA3_HAS_BC_RUST
    const bool do_val_bc = (ctx.val_bc_manifest != nullptr) && (opt.val_bc_decisions > 0U) &&
        (at_start ? opt.eval_at_start
                  : (opt.val_bc_every > 0 && done_gens > 0U &&
                     (done_gens % static_cast<std::uint64_t>(opt.val_bc_every)) == 0U));
    if (do_val_bc) {
        const hydra3::ScopedRunnerBf16 val_bf16_guard(*ctx.runner);
        const BcEvalResult ev = run_bc_validation_mjai(
            ctx.val_bc_manifest,
            *ctx.params,
            *ctx.runner,
            opt.minibatch,
            opt.val_bc_decisions,
            static_cast<std::size_t>(opt.val_bc_workers),
            hydra3::derive_seed(opt.seed, "ppo/val_bc", 0ULL),
            ctx.train_stream,
            ctx.val_bc_cache
        );
        print_ppo_val_bc_json(done_gens, opt_step, ev);
    }
    const bool ran_eval = do_anchor_eval || do_val_bc;
#else
    const bool ran_eval = do_anchor_eval;
    (void)opt_step;
#endif
    if (!at_start && ctx.weight_diag != nullptr &&
        (ran_eval ||
         (opt.save_every > 0 && done_gens > 0U &&
          (done_gens % static_cast<std::uint64_t>(opt.save_every)) == 0U))) {
        hydra3::cuda_check(cudaStreamSynchronize(ctx.train_stream), "ppo pre-weight-diag sync");
        ctx.weight_diag->report(*ctx.params, done_gens, opt_step, ctx.train_stream);
    }
}

void run_ppo_learn_and_chord(
    PpoRunContext& ctx,
    std::uint64_t generation,
    std::uint64_t gen_seed,
    int n_dec,
    bool critic_only,
    PpoGenMetrics& m,
    PpoPhaseTimings& timings
) {
    const PpoOptions& opt = *ctx.opt;
    ctx.ckpt_writer->wait_for_copy(ctx.train_stream);
    if (opt.critic_warmup_gens > 0 && std::cmp_equal(generation, opt.critic_warmup_gens)) {
        ctx.optim->reset_optimizer_async(ctx.train_stream);
    }

    const auto t_learn0 = Clock::now();
    const auto n_dec_u = static_cast<std::size_t>(std::max(n_dec, 0));
    auto prep_perm = [&](std::uint32_t* buf, int ep) noexcept {
        std::iota(buf, buf + n_dec_u, 0U);
        const std::uint64_t shuf_seed =
            hydra3::derive_seed(gen_seed, "train/minibatch", static_cast<std::uint64_t>(ep));
        fast_shuffle_u32(buf, n_dec_u, shuf_seed);
    };
    if (opt.epochs > 0 && n_dec > 0) {
        prep_perm(ctx.h_perm[0]->data(), 0);
    }

    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = false;
    ppo_cfg.critic_only = critic_only;
    ppo_cfg.ppo_lambda = ctx.cur_lambda;
    ppo_cfg.clip = opt.ppo_clip;
    ppo_cfg.value_coef = opt.value_coef;
    ppo_cfg.entropy_coef = opt.entropy_coef;
    ppo_cfg.anchor_kl_coef = ctx.cur_kl_loss_coef;
    ppo_cfg.anchor_kl_mode = opt.kl_loss_mode;
    ppo_cfg.detach_critic_encoder = opt.critic_detach_enc;

    hydra3::OptimizerConfig step_opt_cfg = *ctx.opt_cfg;
    if (critic_only && opt.critic_warmup_lr > 0.0F) {
        step_opt_cfg.lr = opt.critic_warmup_lr;
        step_opt_cfg.min_lr = opt.critic_warmup_lr;
        step_opt_cfg.warmup_steps = 0U;
        step_opt_cfg.total_steps = 0U;
    }

    double sum_gn_mean = 0.0;
    double sum_gn_clip = 0.0;
    double sum_gn_enc = 0.0;
    double sum_gn_act = 0.0;
    double sum_gn_crit = 0.0;
    double max_gn = 0.0;
    int gn_weight_mb = 0;
    for (int ep = 0; ep < opt.epochs; ++ep) {
        std::jthread next_shuf;
        if (ep + 1 < opt.epochs && n_dec > 0) {
            std::uint32_t* next_buf = ctx.h_perm[static_cast<std::size_t>((ep + 1) & 1)]->data();
            const int next_ep = ep + 1;
            next_shuf = std::jthread([&prep_perm, next_buf, next_ep] noexcept {
                prep_perm(next_buf, next_ep);
            });
        }

        const auto st = ctx.mb_trainer->run_epoch_bf16(
            *ctx.params,
            *ctx.optim,
            *ctx.trainer,
            ctx.arch->gather,
            ctx.h_perm[static_cast<std::size_t>(ep & 1)]->data(),
            n_dec,
            ppo_cfg,
            step_opt_cfg,
            ctx.train_stream,
            ctx.h_legal_count->data(),
            /*include_tail=*/true
        );
        if (next_shuf.joinable()) {
            next_shuf.join();
        }
        m.sum_pol += st.policy_loss * static_cast<double>(st.trainable_decisions);
        m.sum_ent += st.entropy * static_cast<double>(st.trainable_decisions);
        m.sum_kl += st.approx_kl * static_cast<double>(st.trainable_decisions);
        m.sum_clip += st.clip_fraction * static_cast<double>(st.trainable_decisions);
        m.sum_clip_hi += st.clip_hi_fraction * static_cast<double>(st.trainable_decisions);
        m.sum_clip_lo += st.clip_lo_fraction * static_cast<double>(st.trainable_decisions);
        if (!critic_only && st.trainable_decisions > 0U && st.ratio_max > 0.0) {
            m.ratio_max = m.has_ratio_bounds ? std::max(m.ratio_max, st.ratio_max) : st.ratio_max;
            m.ratio_min = m.has_ratio_bounds ? std::min(m.ratio_min, st.ratio_min) : st.ratio_min;
            m.has_ratio_bounds = true;
        }
        if (!critic_only && ctx.arch->gather.anchor_cand_logp != nullptr) {
            m.sum_exact_kl += st.exact_anchor_kl * static_cast<double>(st.trainable_decisions);
            m.sum_exact_kl_gt01 +=
                st.exact_anchor_kl_gt01 * static_cast<double>(st.trainable_decisions);
            m.sum_exact_kl_gt05 +=
                st.exact_anchor_kl_gt05 * static_cast<double>(st.trainable_decisions);
            m.max_exact_kl = std::max(m.max_exact_kl, st.exact_anchor_kl_max);
            m.has_exact_anchor_kl = true;
        }
        m.sum_val += st.value_loss * static_cast<double>(st.decisions_processed);
        m.total_actor_rows += st.trainable_decisions;
        m.total_val_rows += st.decisions_processed;
        m.total_updates += st.minibatches;
        m.total_skips += st.nonfinite_skips;
        m.opt_step = st.opt_step;
        m.grad_norm = static_cast<double>(st.last_grad_norm);
        if (st.minibatches > 0) {
            const auto wmb = static_cast<double>(st.minibatches);
            sum_gn_mean += st.grad_norm_mean * wmb;
            sum_gn_clip += st.grad_clip_frac * wmb;
            sum_gn_enc += st.grad_norm_enc_mean * wmb;
            sum_gn_act += st.grad_norm_actor_mean * wmb;
            sum_gn_crit += st.grad_norm_critic_mean * wmb;
            max_gn = std::max(max_gn, st.grad_norm_max);
            gn_weight_mb += st.minibatches;
        }
        if (ep == 0) {
            m.has_ep0_stats = true;
            m.ep0_init_kl = st.first_mb_kl;
            m.ep0_approx_kl = st.approx_kl;
            m.ep0_clip_frac = st.clip_fraction;
        } else if (ep == 1) {
            m.has_ep1_stats = true;
            m.ep1_approx_kl = st.approx_kl;
            m.ep1_clip_frac = st.clip_fraction;
        }
    }
    if (gn_weight_mb > 0) {
        const double inv_w = 1.0 / static_cast<double>(gn_weight_mb);
        m.grad_norm_mean = sum_gn_mean * inv_w;
        m.grad_clip_frac = sum_gn_clip * inv_w;
        m.grad_norm_enc_mean = sum_gn_enc * inv_w;
        m.grad_norm_actor_mean = sum_gn_act * inv_w;
        m.grad_norm_critic_mean = sum_gn_crit * inv_w;
        m.grad_norm_max = max_gn;
    }
    m.eff_lr = compute_effective_lr(step_opt_cfg, m.opt_step);
    timings.ppo_learn_ms = elapsed_ms(t_learn0, Clock::now());

    if (!critic_only && ctx.chord_runner != nullptr) {
        const auto t_ch0 = Clock::now();
        const float mu_raw =
            cosine_decay_scalar(opt.chord_coef, opt.chord_min_coef, generation, ctx.total_gens);
        const float mu_chord = std::max(opt.chord_min_coef, std::round(mu_raw * 200.0F) / 200.0F);
        m.cur_chord_coef = mu_chord;
        hydra3::OptimizerConfig chord_opt_cfg = *ctx.opt_cfg;
        chord_opt_cfg.anchor_wd = 0.0F;
        chord_opt_cfg.d_anchor_fp32 = nullptr;
        const ChordStepStats ch = ctx.chord_runner->run_step(
            *ctx.params,
            m.opt_step,
            *ctx.trainer,
            *ctx.mb_trainer,
            chord_opt_cfg,
            mu_chord,
            ctx.train_stream,
            opt.chord_parabolic,
            opt.critic_detach_enc,
            ctx.cur_lambda
        );
        if (ch.ran) {
            m.chord_ce = ch.ce;
            m.chord_value_loss = ch.value_loss;
            m.chord_skips = ch.skips;
            m.chord_grad_norm = static_cast<double>(ch.last_grad_norm);
            m.total_skips += ch.skips;
        }
        timings.chord_ms = elapsed_ms(t_ch0, Clock::now());
    }
}

void save_ppo_generation_ckpts(
    PpoRunContext& ctx,
    int gi,
    std::uint64_t generation,
    std::uint64_t gen_seed,
    PpoGenMetrics& m,
    PpoPhaseTimings& timings
) {
    const PpoOptions& opt = *ctx.opt;
    const auto t_save0 = Clock::now();
    const std::uint64_t done_gens = generation + 1U;
    const bool do_save_out = (done_gens % static_cast<std::uint64_t>(opt.save_every)) == 0U ||
        (gi + 1) == opt.generations;
    const bool do_snap =
        (ctx.league_pool != nullptr && opt.snapshot_every > 0 &&
         (done_gens % static_cast<std::uint64_t>(opt.snapshot_every)) == 0U);
    if (do_save_out || do_snap) {
        const hydra3::CheckpointMeta save_meta = make_ppo_ckpt_meta(ctx, done_gens, gen_seed);
        const std::filesystem::path out_p = do_save_out ? opt.out_path : std::filesystem::path{};
        const std::filesystem::path snap_p = do_snap
            ? (opt.league_dir / std::format("gen_{:06}.safetensors", done_gens))
            : std::filesystem::path{};
        ctx.ckpt_writer->enqueue_save(
            out_p,
            snap_p,
            *ctx.params,
            do_save_out ? ctx.optim : nullptr,
            save_meta,
            ctx.train_stream
        );
        m.saved_ckpt = do_save_out;
        if (do_snap) {
            ctx.pending_snap_rescan = true;
        }
    }
    timings.checkpoint_ms = elapsed_ms(t_save0, Clock::now());
}

void run_one_ppo_generation(PpoRunContext& ctx, int gi, std::uint64_t start_gen) {
    const PpoOptions& opt = *ctx.opt;
    const std::uint64_t generation = start_gen + static_cast<std::uint64_t>(gi);
    const std::uint64_t gen_seed = hydra3::derive_seed(opt.seed, "ppo/generation", generation);

    if (ctx.pending_snap_rescan && ctx.ckpt_writer->is_idle()) {
        ctx.ckpt_writer->wait();
        ctx.league_pool->rescan();
        ctx.pending_snap_rescan = false;
    }

    hydra3::HardwareSampler hw_sampler(generation, opt.verbose);
    const auto t_gen0 = Clock::now();
    PpoPhaseTimings timings{};

    int lg_games = 0;
    std::string opp_name;
    const hydra3::PolicyParams* opp_params = nullptr;
    if (ctx.league_pool != nullptr && ctx.league_collector != nullptr && opt.league_frac > 0.0F &&
        !ctx.league_pool->empty()) {
        if (ctx.cached_opp_params == nullptr ||
            (generation % static_cast<std::uint64_t>(opt.league_rotate_every)) == 0U) {
            const std::uint64_t rot_idx =
                generation / static_cast<std::uint64_t>(std::max(opt.league_rotate_every, 1));
            ctx.cached_opp_params =
                ctx.league_pool->pick_opponent(gen_seed, ctx.cached_opp_name, rot_idx);
        }
        opp_params = ctx.cached_opp_params;
        opp_name = ctx.cached_opp_name;
        if (opp_params != nullptr) {
            lg_games = compute_league_games(opt.games, opt.league_frac);
        }
    }
    const int sp_games = opt.games - lg_games;
    ensure_rollout_batches(ctx, sp_games, lg_games, opt.seed);

    cudaStream_t reset_stream = ctx.train_stream;
    if (sp_games > 0) {
        reset_stream = static_cast<cudaStream_t>(ctx.sp_batch->device_views().stream);
    } else if (lg_games > 0) {
        reset_stream = static_cast<cudaStream_t>(ctx.lg_batch->device_views().stream);
    }
    ctx.arch->reset_cursors_async(reset_stream);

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
        timings,
        n_cand
    );

    const float cur_kl =
        cosine_decay_scalar(opt.kl_coef, opt.kl_min_coef, generation, ctx.total_gens);
    const float kl_loss_raw =
        cosine_decay_scalar(opt.kl_loss_coef, opt.kl_loss_min_coef, generation, ctx.total_gens);
    const float cur_kl_loss = (opt.kl_loss_coef > 0.0F) ? kl_loss_raw : 0.0F;
    const bool critic_only = std::cmp_less(generation, opt.critic_warmup_gens);
    ctx.cur_kl_loss_coef = cur_kl_loss;
    m.critic_only = critic_only;
    m.cur_kl_coef = cur_kl;
    m.cur_kl_loss_coef = cur_kl_loss;

    PpoAdvStageArgs acfg{};
    acfg.anchor_params = ctx.anchor_params;
    acfg.anchor_cache = ctx.anchor_cache;
    acfg.h_legal_count = ctx.h_legal_count->data();
    acfg.h_pinned_adv_scratch = ctx.h_adv_scratch->data();
    acfg.total_games = opt.games;
    acfg.sp_games = sp_games;
    acfg.lg_games = lg_games;
    acfg.n_dec = n_dec;
    acfg.critic_classes = ctx.params->config().critic_classes;
    acfg.crn_group = opt.crn_group;
    acfg.critic_warmup_gens = opt.critic_warmup_gens;
    acfg.cur_lambda = ctx.cur_lambda;
    acfg.cur_kl = cur_kl;
    acfg.cur_kl_loss = cur_kl_loss;
    acfg.gamma = opt.gamma;
    acfg.gae_lambda = opt.gae_lambda;
    acfg.actor_keep_frac = opt.actor_keep_frac;
    acfg.critic_only = critic_only;
    acfg.adv_norm = opt.adv_norm;
    acfg.easyppo_norm = opt.easyppo_norm;
    prepare_ppo_adv_stage(acfg, *ctx.runner, *ctx.arch, ctx.train_stream, m, timings);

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

    run_ppo_learn_and_chord(ctx, generation, gen_seed, n_dec, critic_only, m, timings);
    if (opt.epochs > 0 && n_dec > 0) {
        ctx.trainer_fp8_scales_ready = true;
    }
    if (opt.use_fp8 && ctx.trainer_fp8_scales_ready) {
        const hydra3::kernels::Fp8DelayedScaleState* r_sc =
            (ctx.sp_collector != nullptr && sp_games > 0)
            ? &ctx.sp_collector->fp8_scales()
            : ((ctx.league_collector != nullptr && lg_games > 0)
                   ? &ctx.league_collector->cand_fp8_scales()
                   : nullptr);
        m.fp8_diag = collect_fp8_diag(ctx.mb_trainer->fp8_scales(), r_sc, ctx.train_stream);
    }

    if (opt.dinkelbach_adaptive && !critic_only && m.has_league_dstar) {
        const auto target_lam = static_cast<float>(m.league_d_star + 2.0);
        ctx.cur_lambda = std::clamp(
            (1.0F - opt.lambda_ema) * ctx.cur_lambda + opt.lambda_ema * target_lam,
            opt.lambda_min,
            opt.lambda_max
        );
    }

    save_ppo_generation_ckpts(ctx, gi, generation, gen_seed, m, timings);

    const auto t_eval0 = Clock::now();
    maybe_run_periodic_evals(ctx, generation + 1U, m.opt_step, false);
    timings.eval_ms = elapsed_ms(t_eval0, Clock::now());

    hw_sampler.stop();
    timings.total_ms = elapsed_ms(t_gen0, Clock::now());

    print_ppo_generation_json(
        generation,
        opt.out_path,
        opt.games,
        opt.epochs,
        n_dec,
        m,
        opt.telemetry,
        timings
    );
}

double restore_best_eval_pt10(const PpoOptions& opt, const hydra3::CheckpointMeta& loaded_meta) {
    double best = -1e30;
    auto take = [&](const hydra3::CheckpointMeta& m) noexcept {
        if (m.has_ppo_best_eval_pt10 && std::isfinite(m.ppo_best_eval_pt10)) {
            best = std::max(best, m.ppo_best_eval_pt10);
        }
    };
    if (!opt.reset_opt) {
        take(loaded_meta);
        if (!opt.best_out.empty() && std::filesystem::is_regular_file(opt.best_out)) {
            try {
                take(hydra3::read_checkpoint_meta(opt.best_out));
            } catch (const std::exception& err) {
                std::println(stderr, "WARN: ignoring unreadable best_out metadata: {}", err.what());
            }
        }
    }
    return best;
}

cudaStream_t create_high_priority_stream() {
    int least_pri = 0;
    int greatest_pri = 0;
    hydra3::cuda_check(
        cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri),
        "ppo train stream priority range"
    );
    const int train_pri = hydra3::main_train_stream_priority(least_pri, greatest_pri);
    cudaStream_t stream = nullptr;
    hydra3::cuda_check(
        cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, train_pri),
        "ppo train stream"
    );
    return stream;
}

}  // namespace

int cmd_ppo(const std::vector<std::string>& args) {
    const PpoOptions opt = parse_ppo_options(args);

    const mahcu::TableSet tables = load_mahcu_tables(opt.tables_dir);
    const hydra3::CheckpointMeta init_meta = hydra3::read_checkpoint_meta(opt.init_path);
    hydra3::PolicyParams params(init_meta.config);
    hydra3::PolicyOptimState optim(params);
    hydra3::CheckpointMeta loaded_meta{};
    hydra3::load_checkpoint_v2(
        opt.init_path,
        params,
        opt.reset_opt ? nullptr : &optim,
        &loaded_meta
    );

    hydra3::OptimizerConfig opt_cfg = (loaded_meta.has_optimizer && !opt.reset_opt)
        ? loaded_meta.opt_cfg
        : hydra3::OptimizerConfig{};
    opt_cfg.lr = opt.lr;
    opt_cfg.min_lr = opt.min_lr;
    opt_cfg.beta2 = opt.beta2;
    opt_cfg.weight_decay = opt.weight_decay;
    opt_cfg.max_grad_norm = opt.max_grad_norm;
    opt_cfg.warmup_steps = opt.warmup_steps;
    opt_cfg.total_steps = opt.total_steps;
    opt_cfg.grad_accum = opt.grad_accum;
    opt_cfg.enc_lr_scale = opt.enc_lr_scale;
    opt_cfg.anchor_wd = opt.anchor_wd;

    if (opt.games <= 0) {
        throw std::invalid_argument("ppo --games must be positive");
    }
    const std::uint64_t cap_dec64 = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(opt.games) * std::uint64_t{1450U},
        std::uint64_t{262144U}
    );
    if (cap_dec64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) /
            std::uint64_t{10U}) {
        throw std::invalid_argument(
            std::format(
                "ppo --games={} exceeds uint32 RolloutArchiveBuffers action capacity",
                opt.games
            )
        );
    }
    const auto cap_dec = static_cast<std::uint32_t>(cap_dec64);
    const std::uint32_t cap_act = cap_dec * 10U;
    RolloutArchiveBuffers arch(opt.games, cap_dec, cap_act, opt.record_path.empty());

    const std::size_t cublas_ws = hydra3::query_device_profile().cublas_ws_bytes;
    hydra3::PolicyRunner runner(cublas_ws, /*allow_inplace_reduction=*/true, opt.use_fp8);
    hydra3::PolicyTrainer trainer(cublas_ws, opt.use_fp8);
    const int cand_cap = std::max(opt.minibatch * 12, 2048);
    hydra3::GraphedMinibatchTrainer
        mb_trainer(init_meta.config, opt.minibatch, cand_cap, opt.use_fp8);

    std::unique_ptr<hydra3::PolicyParams> anchor_params;
    std::unique_ptr<AnchorLogpCache> anchor_cache;
    if (!opt.anchor_ckpt.empty()) {
        anchor_params = hydra3::load_checkpoint_v2_new(opt.anchor_ckpt);
        anchor_cache = std::make_unique<AnchorLogpCache>();
        if (opt.anchor_wd > 0.0F) {
            opt_cfg.d_anchor_fp32 = anchor_params->fp32_base();
        }
    }
    std::unique_ptr<LeaguePool> league_pool;
    std::unique_ptr<hydra3::LeagueRolloutCollector> league_collector;
    if (!opt.league_dir.empty()) {
        std::filesystem::create_directories(opt.league_dir);
        league_pool = std::make_unique<LeaguePool>(
            opt.league_dir,
            anchor_params.get(),
            opt.league_anchor_prob
        );
        const int max_lg_games = compute_league_games(opt.games, opt.league_frac);
        if (max_lg_games > 0) {
            league_collector = std::make_unique<hydra3::LeagueRolloutCollector>(
                init_meta.config,
                max_lg_games,
                16
            );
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
            opt.chord_value_coef,
            opt.use_fp8,
            opt.seed,
            init_meta.config,
            opt.chord_manifest,
            opt.chord_workers
        );
    }

#ifdef HYDRA3_HAS_BC_RUST
    PpoValManifestPtr val_bc_guard = open_ppo_val_manifest(opt);
#endif

    cudaStream_t train_stream = create_high_priority_stream();
    auto stream_cleanup = [&] noexcept {
        if (train_stream != nullptr) {
            (void)cudaStreamDestroy(train_stream);
            train_stream = nullptr;
        }
    };

    try {
        PinnedBuffer<std::uint8_t> h_legal_count(cap_dec);
        PinnedBuffer<std::uint32_t> h_perm0(cap_dec);
        PinnedBuffer<std::uint32_t> h_perm1(cap_dec);
        PinnedBuffer<double> h_adv_scratch(hydra3::kernels::kAdvScratchDoubles);
        BcValCache val_bc_cache;
        hydra3::AsyncCheckpointWriter ckpt_writer;
        PpoWeightDiagTracker weight_diag(
            params,
            (anchor_params != nullptr) ? *anchor_params : params,
            train_stream
        );

        const std::uint64_t start_gen = opt.reset_opt ? 0ULL : loaded_meta.updates;
        const std::uint64_t total_gens = start_gen + static_cast<std::uint64_t>(opt.generations);
        const std::uint32_t start_opt_step = opt.reset_opt ? 0U : loaded_meta.opt_step;
        float init_lambda = opt.ppo_lambda;
        if (!opt.reset_opt && opt.dinkelbach_adaptive && loaded_meta.has_ppo_lambda) {
            init_lambda = std::clamp(loaded_meta.ppo_lambda, opt.lambda_min, opt.lambda_max);
        }

        PpoRunContext ctx{};
        ctx.opt = &opt;
        ctx.tables = &tables;
        ctx.params = &params;
        ctx.optim = &optim;
        ctx.runner = &runner;
        ctx.trainer = &trainer;
        ctx.mb_trainer = &mb_trainer;
        ctx.arch = &arch;
        ctx.h_legal_count = &h_legal_count;
        ctx.h_perm = {&h_perm0, &h_perm1};
        ctx.h_adv_scratch = &h_adv_scratch;
        ctx.opt_cfg = &opt_cfg;
        ctx.anchor_params = anchor_params.get();
        ctx.anchor_cache = anchor_cache.get();
        ctx.league_pool = league_pool.get();
        ctx.league_collector = league_collector.get();
        ctx.chord_runner = chord_runner.get();
#ifdef HYDRA3_HAS_BC_RUST
        ctx.val_bc_manifest = val_bc_guard.get();
#endif
        ctx.val_bc_cache = &val_bc_cache;
        ctx.ckpt_writer = &ckpt_writer;
        ctx.weight_diag = &weight_diag;
        ctx.train_stream = train_stream;
        ctx.best_eval_pt10 = restore_best_eval_pt10(opt, loaded_meta);
        ctx.total_gens = total_gens;
        ctx.cur_lambda = init_lambda;

        print_ppo_start_json(opt, opt_cfg, start_gen, start_opt_step, params.total_numel());
        maybe_run_periodic_evals(ctx, start_gen, start_opt_step, true);
        for (int gi = 0; gi < opt.generations; ++gi) {
            run_one_ppo_generation(ctx, gi, start_gen);
        }
        ckpt_writer.wait();
    } catch (...) {
        stream_cleanup();
        throw;
    }
    stream_cleanup();
    return 0;
}

}  // namespace hydra3::cli
