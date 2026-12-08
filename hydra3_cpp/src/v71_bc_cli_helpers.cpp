#include <cuda_runtime.h>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

namespace {

[[nodiscard]] const char* cstr_or_null(const std::string& x) noexcept {
    return x.empty() ? nullptr : x.c_str();
}

}  // namespace

std::string format_argv_json(const std::vector<std::string>& args) {
    std::string out = "[";
    for (std::size_t i = 0U; i < args.size(); ++i) {
        if (i > 0U) {
            out.push_back(',');
        }
        out += cli::json_escape(args[i]);
    }
    out.push_back(']');
    return out;
}

V71CheckpointMeta make_save_meta(
    const BcRunState& rs,
    const V71PolicyParams& params,
    const V71OptimState* optim,
    bool save_opt
) {
    V71CheckpointMeta m = rs.base_meta;
    m.config = params.config();
    m.updates =
        (optim != nullptr) ? static_cast<std::uint64_t>(optim->step()) : rs.base_meta.updates;
    m.opt_step = (optim != nullptr) ? optim->step() : rs.base_meta.opt_step;
    m.has_optimizer = save_opt;
    m.bc_state_json = format_v71_bc_state_json(rs.cursor);
    return m;
}

BcRunState init_bc_run_state(
    V71BcOptions& opt,
    const std::vector<std::string>& args,
    const V71CheckpointMeta& loaded_meta
) {
    BcRunState rs{};
    rs.base_meta = loaded_meta;
    rs.base_meta.has_rng = true;
    rs.base_meta.rng_seed = opt.seed;
    rs.base_meta.precision = precision_mode_name(opt.precision);
    rs.base_meta.parent_ckpt_path = opt.init_path.string();
    rs.base_meta.parent_ckpt_sha256 = compute_file_sha256(opt.init_path);
    rs.base_meta.cli_argv_json = format_argv_json(args);
    rs.base_meta.phase_idx = opt.resume ? (loaded_meta.phase_idx + 1U) : 0U;
    rs.base_meta.lineage_json = append_resume_lineage_json(
        loaded_meta.lineage_json,
        rs.base_meta.phase_idx,
        loaded_meta.updates,
        rs.base_meta.parent_ckpt_sha256
    );
    if (opt.resume && !loaded_meta.bc_state_json.empty()) {
        rs.cursor = parse_v71_bc_state_json(loaded_meta.bc_state_json);
        if (opt.reset_cursor) {
            rs.cursor.epoch = 0U;
            rs.cursor.next_game_cursor = 0U;
            rs.cursor.next_decision_offset = 0U;
        } else {
            if (!opt.start_game_set) {
                opt.start_game = rs.cursor.next_game_cursor;
            }
            if (!opt.start_decision_set) {
                opt.start_decision = rs.cursor.next_decision_offset;
            }
        }
        if (opt.reset_best) {
            rs.cursor.has_best_val_ce = false;
            rs.cursor.best_val_ce = 1e30;
        }
    }
    rs.lr_cfg = {
        opt.lr_schedule,
        opt.lr,
        opt.min_lr,
        opt.warmup_steps,
        opt.stable_steps,
        (opt.total_steps > 0U) ? opt.total_steps : opt.max_steps
    };
    rs.opt_cfg.kind = opt.optimizer;
    rs.opt_cfg.beta1 = opt.beta1;
    rs.opt_cfg.beta2 = opt.beta2;
    rs.opt_cfg.eps = opt.eps;
    rs.opt_cfg.weight_decay = opt.weight_decay;
    rs.opt_cfg.weight_decay_critic = opt.critic_wd;
    rs.opt_cfg.norm_wd = opt.norm_wd;
    rs.opt_cfg.max_grad_norm = opt.max_grad_norm;
    rs.opt_cfg.grad_accum = opt.grad_accum;
    rs.opt_cfg.cautious = opt.cautious;
    rs.opt_cfg.cautious_wd = opt.cautious_wd;
    rs.opt_cfg.sr_seed = derive_seed(opt.seed, "bc_v71/sr", 0ULL);
    return rs;
}

std::unique_ptr<H3BcManifest, ManifestDel> open_bc_manifest_and_validate(
    V71BcOptions& opt,
    const BcRunState& rs,
    H3BcManifestSummary& msum
) {
    const std::string src_s = opt.source_path.string();
    const std::string man_s = opt.manifest_path.string();
    std::unique_ptr<H3BcManifest, ManifestDel> manifest(h3_bc_index_corpus_filtered(
        src_s.c_str(),
        opt.seed,
        opt.val_games,
        cstr_or_null(man_s),
        cstr_or_null(opt.dirs_csv),
        cstr_or_null(opt.val_dirs_csv),
        opt.tenhou_00a9_only ? 1 : 0,
        &msum
    ));
    if (!manifest) {
        throw std::runtime_error(std::string("h3_bc_index_corpus_filtered: ") + h3_bc_last_error());
    }
    if (!opt.eval_only && std::cmp_greater_equal(rs.cursor.epoch, opt.epochs)) {
        throw std::invalid_argument(
            std::format(
                "resumed epoch ({}) >= --epochs ({}); pass --reset-cursor for a new phase/corpus "
                "or raise --epochs",
                rs.cursor.epoch,
                opt.epochs
            )
        );
    }
    if (!opt.eval_only && msum.train_count > 0U && opt.start_game >= msum.train_count) {
        throw std::invalid_argument(
            std::format(
                "start_game ({}) >= train_count ({}); pass --reset-cursor to restart from game 0",
                opt.start_game,
                msum.train_count
            )
        );
    }
    int visible_gpus = 0;
    cuda_check(cudaGetDeviceCount(&visible_gpus), "v71 bc get device count");
    if (visible_gpus <= 0) {
        throw std::runtime_error("v7.1 BC requires at least 1 visible CUDA GPU");
    }
    const bool allow_multi_eval = opt.eval_only && query_device_profile().is_h100;
    if (opt.eval_only && !allow_multi_eval) {
        opt.num_gpus = 1;
    } else if (opt.num_gpus == 0) {
        opt.num_gpus = visible_gpus;
    } else if (opt.num_gpus > visible_gpus) {
        throw std::invalid_argument(
            std::format(
                "--gpus {} requested, but only {} CUDA device(s) visible",
                opt.num_gpus,
                visible_gpus
            )
        );
    }
    return manifest;
}

H3BcV71StreamOpts make_bc_v71_stream_opts(
    const V71BcOptions& opt,
    const BcStreamStrings& strs,
    std::size_t chunk_decs,
    std::size_t act_cap,
    std::size_t ep,
    bool is_resume_ep
) noexcept {
    H3BcV71StreamOpts so{};
    so.chunk_decisions = chunk_decs;
    so.max_action_rows = act_cap;
    so.num_workers = opt.num_workers;
    so.start_game = is_resume_ep ? opt.start_game : 0U;
    so.start_decision = is_resume_ep ? opt.start_decision : 0U;
    so.has_shuffle_seed = 1;
    so.shuffle_seed = derive_seed(opt.seed, "bc_v71/epoch", static_cast<std::uint64_t>(ep));
    so.reservoir_decisions = opt.reservoir_decisions;
    so.augment_mode = opt.augment_mode;
    so.grp_lambda_mc = opt.grp_lambda_mc;
    so.assets_dir_or_null = cstr_or_null(strs.assets);
    so.grp_weights_path_or_null = cstr_or_null(strs.grp);
    so.player_weights_path_or_null = cstr_or_null(strs.player_weights);
    so.actor_weight_min = opt.actor_weight_min;
    so.actor_weight_max = opt.actor_weight_max;
    so.critic_subsample_kyoku = opt.critic_subsample_kyoku ? 1 : 0;
    return so;
}

V71BcGraphMicroArgs make_bc_graph_micro_args(
    V71PolicyParams* params,
    V71PolicyTrainer* trainer,
    V71TrainWorkspace* tws,
    V71OptimState* optim,
    const MbGpuBufs& mb,
    const V71BcOptions& opt,
    const BcMicroStepMeta& meta
) noexcept {
    return V71BcGraphMicroArgs{
        params,
        trainer,
        tws,
        optim,
        mb.tok,
        mb.desc,
        mb.off,
        mb.lc,
        mb.ch,
        mb.st4,
        mb.aw,
        mb.b1,
        mb.b2a,
        mb.b2b,
        mb.b3d,
        mb.b3c,
        mb.d_logits,
        mb.d_val4,
        mb.d_b1,
        mb.d_b2a,
        mb.d_b2b,
        mb.d_b3_hl,
        mb.d_b3_cls,
        mb.d_losses,
        meta.batch,
        meta.total_cands,
        meta.cand_cap,
        mb.has_belief,
        meta.zero_grad_first,
        opt.value_coef,
        meta.label_smoothing,
        opt.w_b1,
        opt.w_b2a,
        opt.w_b2b,
        opt.w_b3_hl,
        opt.w_b3_cls,
        opt.detach_critic_enc,
        meta.d_crit_idx,
        meta.crit_active_count,
        meta.crit_batch_cap,
    };
}

void print_bc_start_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    const H3BcManifestSummary& msum
) {
    const BuildInfo& bi = get_build_info();
    std::print(
        R"({{"event":"bc_start","arch":"v7.1","precision":"{}","eval_precision":"{}","optimizer":"{}","lr_schedule":"{}","init":{},"out":{},"resume":{},"eval_only":{},"opt_step":{},"epoch":{},"chunk_idx":{},"start_game":{},"start_decision":{},"train_files":{},"val_files":{},"minibatch":{},"grad_accum":{},"num_gpus":{})",
        precision_mode_name(opt.precision),
        precision_mode_name(opt.eval_precision),
        opt_name(opt.optimizer),
        sched_name(opt.lr_schedule),
        cli::json_escape(opt.init_path.string()),
        cli::json_escape(opt.out_path.string()),
        opt.resume,
        opt.eval_only,
        opt_step,
        rs.cursor.epoch,
        rs.cursor.chunk_idx,
        opt.start_game,
        opt.start_decision,
        msum.train_count,
        msum.val_count,
        opt.minibatch,
        opt.grad_accum,
        opt.num_gpus
    );
    std::print(
        R"(,"lr":{:.8g},"min_lr":{:.8g},"beta1":{:.4f},"beta2":{:.4f},"eps":{:.3e},"weight_decay":{:.5f},"max_grad_norm":{:.3f},"cautious":{},"warmup_steps":{},"stable_steps":{},"total_steps":{},"snapshot_every_steps":{},"label_smoothing":{:.5f},"label_smoothing_end":{:.5f},"value_coef":{:.4f})",
        opt.lr,
        opt.min_lr,
        opt.beta1,
        opt.beta2,
        opt.eps,
        opt.weight_decay,
        opt.max_grad_norm,
        opt.cautious,
        opt.warmup_steps,
        opt.stable_steps,
        rs.lr_cfg.total_steps,
        opt.snapshot_every_steps,
        opt.label_smoothing,
        opt.label_smoothing_end,
        opt.value_coef
    );
    std::print(
        R"(,"critic_lr_scale":{:.4f},"critic_wd":{:.5f},"norm_wd":{:.5f},"cautious_wd":{},"detach_critic_enc":{},"critic_subsample_kyoku":{})",
        opt.critic_lr_scale,
        opt.critic_wd,
        opt.norm_wd,
        opt.cautious_wd,
        opt.detach_critic_enc,
        opt.critic_subsample_kyoku
    );
    std::println(
        R"(,"grp_lambda_mc":{:.3f},"actor_weight_min":{:.3f},"actor_weight_max":{:.3f},"w_b1":{:.3f},"w_b2a":{:.3f},"w_b2b":{:.3f},"w_b3_hl":{:.3f},"w_b3_cls":{:.3f},"augment":{},"reservoir_decisions":{},"git_sha":{},"git_dirty":{},"binary_sha256":{},"parent_ckpt_sha256":{}}})",
        opt.grp_lambda_mc,
        opt.actor_weight_min,
        opt.actor_weight_max,
        opt.w_b1,
        opt.w_b2a,
        opt.w_b2b,
        opt.w_b3_hl,
        opt.w_b3_cls,
        opt.augment_mode,
        opt.reservoir_decisions,
        cli::json_escape(bi.git_sha != nullptr ? bi.git_sha : "unknown"),
        bi.git_dirty,
        cli::json_escape(compute_self_binary_sha256()),
        cli::json_escape(rs.base_meta.parent_ckpt_sha256)
    );
    (void)std::fflush(stdout);
}

void print_bc_chunk_json(
    const BcRunState& rs,
    const ChunkMetrics& m,
    std::uint32_t opt_step,
    std::size_t decs,
    double ms
) {
    const auto div = [](double n, double d) noexcept {
        return (d > 0.0) ? (n / d) : 0.0;
    };
    const double dps = (ms > 0.0) ? (static_cast<double>(decs) / (ms * 1e-3)) : 0.0;
    const auto st = static_cast<double>(m.steps);
    std::println(
        R"({{"event":"bc_chunk","epoch":{},"chunk":{},"opt_step":{},"decisions":{},"decisions_seen":{},"games_skipped":{},"steps":{},"skips":{},"overflows":{},"lr":{:.8g},"grad_norm":{:.5f},"grad_norm_max":{:.5f},"grad_clip_frac":{:.4f},"ce":{:.6f},"entropy":{:.6f},"val_loss":{:.6f},"b1_loss":{:.6f},"b2a_loss":{:.6f},"b2b_loss":{:.6f},"b3_hl_loss":{:.6f},"b3_cls_loss":{:.6f},"chunk_ms":{:.2f},"dec_per_s":{:.0f}}})",
        rs.cursor.epoch,
        rs.cursor.chunk_idx,
        opt_step,
        decs,
        rs.cursor.decisions_seen,
        m.games_skipped,
        m.steps,
        m.skips,
        m.overflows,
        m.last_lr,
        div(m.gn_sum, st),
        m.gn_max,
        div(static_cast<double>(m.clipped_steps), st),
        div(m.ce_sum, m.aw_sum),
        div(m.ent_sum, m.aw_sum),
        div(m.val_sum, m.b_sum),
        div(m.b1_sum, m.b_sum),
        div(m.b2a_sum, m.b_sum),
        div(m.b2b_sum, m.b_sum),
        div(m.b3_hl_sum, m.b_sum),
        div(m.b3_cls_sum, m.b_sum),
        ms,
        dps
    );
    (void)std::fflush(stdout);
}

void print_bc_done_json(
    const V71BcOptions& opt,
    const BcRunState& rs,
    std::uint32_t opt_step,
    double ms
) {
    std::println(
        R"({{"event":"bc_done","checkpoint":{},"opt_step":{},"chunks":{},"decisions_seen":{},"steps_this_run":{},"skips":{},"overflows":{},"best_val_ce":{:.6f},"elapsed_ms":{:.2f}}})",
        cli::json_escape(opt.out_path.string()),
        opt_step,
        rs.cursor.chunk_idx,
        rs.cursor.decisions_seen,
        rs.total_steps,
        rs.total_skips,
        rs.total_overflows,
        rs.cursor.has_best_val_ce ? rs.cursor.best_val_ce : 0.0,
        ms
    );
    (void)std::fflush(stdout);
}

void save_bc_ckpt(const TrainCtx& ctx, const std::filesystem::path& path, bool with_opt) {
    V71OptimState* opt_arg = with_opt ? ctx.optim : nullptr;
    const V71CheckpointMeta meta = make_save_meta(*ctx.rs, *ctx.params, ctx.optim, with_opt);
    save_v71_checkpoint(path, *ctx.params, opt_arg, meta, ctx.train_s);
}

void save_bc_step_snapshot(const TrainCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    const std::uint32_t step = ctx.optim->step();
    if (opt.snapshot_every_steps == 0U || opt.snapshot_dir.empty() || step == 0U ||
        (step % opt.snapshot_every_steps) != 0U) {
        return;
    }
    std::filesystem::create_directories(opt.snapshot_dir);
    save_bc_ckpt(ctx, opt.snapshot_dir / std::format("step_{:06d}.safetensors", step), false);
}

void run_and_record_bc_eval(const TrainCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    const V71BcEvalResult val =
        run_v71_bc_validation_mjai(ctx.manifest, *ctx.params, *ctx.runner, opt, ctx.train_s);
    const bool is_best = (!rs.cursor.has_best_val_ce || val.ce_loss < rs.cursor.best_val_ce);
    if (is_best) {
        rs.cursor.best_val_ce = val.ce_loss;
        rs.cursor.has_best_val_ce = true;
    }
    rs.has_eval = true;
    rs.last_eval_chunk = rs.cursor.chunk_idx;
    const std::uint32_t step = ctx.optim->step();
    print_v71_bc_val_json(val, step, rs.cursor.chunk_idx, rs.cursor.decisions_seen, is_best);
    if (is_best && !opt.best_out_path.empty()) {
        save_bc_ckpt(ctx, opt.best_out_path, true);
    }
}

void run_prefetch_and_h2d(
    H3BcV71Stream* st,
    H3BcV71ChunkDst* h_dst,
    const GpuChunkSlot* g_slot,
    cudaStream_t h2d_s,
    cudaEvent_t wait_chunk_done,
    cudaEvent_t rec_h2d_done,
    int dev_id,
    PrefetchOutcome& out
) noexcept {
    out.rc = h3_bc_v71_stream_next(st, h_dst, &out.cm);
    if (out.rc < 0) {
        out.err = h3_bc_last_error();
        return;
    }
    if (g_slot == nullptr || out.rc == 0 || out.cm.decisions == 0U) {
        return;
    }
    try {
        cuda_check(cudaSetDevice(dev_id), "v71 bc h2d set device");
        if (wait_chunk_done != nullptr) {
            cuda_check(cudaStreamWaitEvent(h2d_s, wait_chunk_done, 0U), "wait chunk nxt");
        }
        g_slot->upload_async(*h_dst, out.cm, h2d_s);
        cuda_check(cudaEventRecord(rec_h2d_done, h2d_s), "rec h2d nxt");
        out.uploaded = true;
    } catch (const std::exception& e) {
        out.err = e.what();
        out.cuda_err = true;
    } catch (...) {
        out.err = "unknown async h2d error";
        out.cuda_err = true;
    }
}

int parse_env_int_clamped(const char* name, int lo, int hi, int fallback) noexcept {
    const char* const val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    int parsed = fallback;
    const char* const end = val + std::strlen(val);
    const auto [ptr, ec] = std::from_chars(val, end, parsed);
    if (ec == std::errc{} && ptr == end && parsed >= lo && parsed <= hi) {
        return parsed;
    }
    return fallback;
}

}  // namespace hydra3::v71::bc_detail

#endif
