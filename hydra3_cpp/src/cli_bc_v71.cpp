#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

namespace hydra3::v71 {

namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}  // namespace detail

namespace {

#ifdef HYDRA3_HAS_BC_RUST

using namespace bc_detail;
using cli::Clock;
using cli::PinnedBuffer;

struct BcRunCtx : TrainCtx {
    V71BcGraphRunnerG4* graph_g4 = nullptr;
};

void save_step_snapshot(const TrainCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    const std::uint32_t step = ctx.optim->step();
    if (opt.snapshot_every_steps == 0U || opt.snapshot_dir.empty() || step == 0U ||
        (step % opt.snapshot_every_steps) != 0U) {
        return;
    }
    std::filesystem::create_directories(opt.snapshot_dir);
    const std::filesystem::path sp =
        opt.snapshot_dir / std::format("step_{:06d}.safetensors", step);
    save_v71_checkpoint(
        sp,
        *ctx.params,
        nullptr,
        make_save_meta(*ctx.rs, *ctx.params, ctx.optim, false),
        ctx.train_s
    );
}

void run_and_record_eval(const TrainCtx& ctx) {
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
    print_v71_bc_val_json(
        val,
        ctx.optim->step(),
        rs.cursor.chunk_idx,
        rs.cursor.decisions_seen,
        is_best
    );
    if (is_best && !opt.best_out_path.empty()) {
        save_v71_checkpoint(
            opt.best_out_path,
            *ctx.params,
            ctx.optim,
            make_save_meta(rs, *ctx.params, ctx.optim, true),
            ctx.train_s
        );
    }
}

void run_microbatch_v71(
    const BcRunCtx& ctx,
    const GpuChunkSlot& gpu,
    std::size_t pos,
    int b,
    int tc,
    int accum
) {
    const V71BcOptions& opt = *ctx.opt;
    const MbGpuBufs& mb = *ctx.mb;
    const V71ModelConfig& cfg = ctx.params->config();
    const int cand_cap = ctx.tws->max_cands;
    cudaStream_t s = ctx.train_s;

    const kernels::BcV71GatherViews gv{
        mb.perm + pos, gpu.tok, gpu.act, gpu.off, gpu.lc, gpu.ch,  gpu.st4, gpu.aw,  gpu.b1,
        gpu.b2a,       gpu.b2b, gpu.b3d, gpu.b3c, mb.tok, mb.desc, mb.off,  mb.lc,   mb.ch,
        mb.st4,        mb.aw,   mb.b1,   mb.b2a,  mb.b2b, mb.b3d,  mb.b3c,  mb.meta, mb.meta + 1
    };
    kernels::launch_v71_bc_gather_minibatch({b, static_cast<int>(kTokElemsV71), cand_cap}, gv, s);

    const float ls = compute_v71_label_smoothing(
        opt.label_smoothing,
        opt.label_smoothing_end,
        ctx.optim->step() + 1U,
        opt.warmup_steps,
        opt.stable_steps,
        ctx.rs->lr_cfg.total_steps
    );
    if (ctx.graph_g4 != nullptr) {
        const V71BcGraphMicroArgs ga{
            ctx.params, ctx.trainer, ctx.tws,   ctx.optim,     mb.tok,      mb.desc,
            mb.off,     mb.lc,       mb.ch,     mb.st4,        mb.aw,       mb.b1,
            mb.b2a,     mb.b2b,      mb.b3d,    mb.b3c,        mb.d_logits, mb.d_val4,
            mb.d_b1,    mb.d_b2a,    mb.d_b2b,  mb.d_b3_hl,    mb.d_b3_cls, mb.d_losses,
            b,          tc,          cand_cap,  mb.has_belief, accum == 0,  opt.value_coef,
            ls,         opt.w_b1,    opt.w_b2a, opt.w_b2b,     opt.w_b3_hl, opt.w_b3_cls
        };
        ctx.graph_g4->run_microbatch(ga, s);
    } else {
        const V71ForwardInputs fi{mb.tok, mb.desc, mb.off, mb.lc, nullptr, b, tc, cand_cap};
        ctx.trainer->forward(*ctx.params, *ctx.tws, fi, s);

        const bool use_b12 =
            mb.has_belief && (opt.w_b1 > 0.0F || opt.w_b2a > 0.0F || opt.w_b2b > 0.0F);
        const bool use_hl = mb.has_belief && (opt.w_b3_hl > 0.0F);
        const bool use_b3c = mb.has_belief && (opt.w_b3_cls > 0.0F);

        kernels::BcV71LossConfig lcfg{};
        lcfg.batch = b;
        lcfg.total_cands = tc;
        lcfg.cand_cap = cand_cap;
        lcfg.value_coef = opt.value_coef;
        lcfg.label_smoothing = ls;
        lcfg.w_b3_cls = opt.w_b3_cls;
        lcfg.b3_classes = cfg.b3_outcome_classes;
        const kernels::BcV71LossViews lv{
            ctx.tws->logits,
            mb.desc,
            mb.off,
            mb.lc,
            mb.ch,
            mb.aw,
            ctx.tws->value_4c,
            mb.st4,
            use_b3c ? ctx.tws->b3_cls_logits : nullptr,
            use_b3c ? mb.b3c : nullptr,
            mb.d_logits,
            (opt.value_coef > 0.0F) ? mb.d_val4 : nullptr,
            use_b3c ? mb.d_b3_cls : nullptr,
            mb.d_losses
        };
        kernels::launch_v71_bc_loss_bwd(lcfg, lv, s);

        if (use_b12) {
            const kernels::BeliefV71Config bcfg{
                b,
                cfg.belief_rank,
                opt.w_b1,
                opt.w_b2a,
                opt.w_b2b,
                opt.w_b3_hl,
                opt.w_b3_cls,
                cfg.hl_gauss_bins,
                cfg.b3_outcome_classes
            };
            const kernels::BeliefV71LossViews blv{
                ctx.tws->b1_logits,
                mb.b1,
                ctx.tws->b2a_logits,
                mb.b2a,
                ctx.tws->b2b_logits,
                mb.b2b,
                nullptr,
                (opt.w_b1 > 0.0F) ? mb.d_b1 : nullptr,
                (opt.w_b2a > 0.0F) ? mb.d_b2a : nullptr,
                (opt.w_b2b > 0.0F) ? mb.d_b2b : nullptr,
                mb.d_losses + 6
            };
            kernels::launch_v71_belief_loss_bwd(bcfg, blv, s);
        } else {
            cuda_check(cudaMemsetAsync(mb.d_losses + 6, 0, 12U, s), "zero b12");
        }
        cuda_check(cudaMemsetAsync(mb.d_losses + 9, 0, 4U, s), "zero hl");
        if (use_hl) {
            kernels::launch_v71_hl_gauss_loss_bwd(
                {b, cfg.hl_gauss_bins, -1.0F, 1.0F, 0.075F, opt.w_b3_hl},
                {ctx.tws->b3_hl_logits, mb.b3d, nullptr, mb.d_b3_hl, mb.d_losses + 9, nullptr},
                s
            );
        }
        const V71BackwardGrads bg{
            mb.d_logits,
            (opt.value_coef > 0.0F) ? mb.d_val4 : nullptr,
            nullptr,
            (mb.has_belief && opt.w_b1 > 0.0F) ? mb.d_b1 : nullptr,
            (mb.has_belief && opt.w_b2a > 0.0F) ? mb.d_b2a : nullptr,
            (mb.has_belief && opt.w_b2b > 0.0F) ? mb.d_b2b : nullptr,
            use_hl ? mb.d_b3_hl : nullptr,
            use_b3c ? mb.d_b3_cls : nullptr,
            false,
            accum == 0
        };
        ctx.trainer->backward(*ctx.params, *ctx.tws, *ctx.optim, fi, bg, s);
    }
    cp_async(
        ctx.h_lring->data() + static_cast<std::size_t>(accum) * 10U,
        mb.d_losses,
        40U,
        cudaMemcpyDeviceToHost,
        s
    );
}

void finish_opt_step_v71(const TrainCtx& ctx, int accum, ChunkMetrics& out) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    cudaStream_t s = ctx.train_s;
    if (accum > 1) {
        detail::v71_bc_scale_f32_inplace(
            ctx.optim->grad_base(),
            ctx.params->total_numel(),
            1.0F / static_cast<float>(accum),
            s
        );
    }
    const std::uint32_t prev_step = ctx.optim->step();
    const double lr_now = compute_v71_lr(rs.lr_cfg, prev_step + 1U);
    rs.opt_cfg.lr_enc = static_cast<float>(lr_now);
    rs.opt_cfg.lr_scorer = static_cast<float>(lr_now);
    rs.opt_cfg.lr_critic = static_cast<float>(lr_now);
    ctx.trainer->optimizer_step(*ctx.params, *ctx.optim, rs.opt_cfg, nullptr, s);

    cp_async(ctx.h_gn_sq->data(), ctx.optim->grad_norm_sq(), 4U, cudaMemcpyDeviceToHost, s);
    cp_async(ctx.h_nf->data(), ctx.optim->nonfinite_flag(), 4U, cudaMemcpyDeviceToHost, s);
    cuda_check(cudaStreamSynchronize(s), "v71 bc step sync");
    const float gn_sq = ctx.h_gn_sq->data()[0];
    const std::uint32_t nf = ctx.h_nf->data()[0];

    if (nf != 0U || !std::isfinite(gn_sq)) {
        ctx.optim->set_step(prev_step);
        ctx.optim->zero_grad(s);
        ++out.skips;
        ++rs.total_skips;
        return;
    }
    out.gn_sum += std::sqrt(std::max(0.0, static_cast<double>(gn_sq)));
    out.last_lr = lr_now;
    ++out.steps;
    ++rs.total_steps;
    const bool use_hl = ctx.mb->has_belief && (opt.w_b3_hl > 0.0F);
    for (int k = 0; k < accum; ++k) {
        const float* row = ctx.h_lring->data() + static_cast<std::size_t>(k) * 10U;
        const auto bw = static_cast<double>(row[5]);
        out.ce_sum += static_cast<double>(row[0]);
        out.ent_sum += static_cast<double>(row[1]);
        out.aw_sum += static_cast<double>(row[4]);
        out.val_sum += bw * static_cast<double>(row[2]);
        out.b3_cls_sum += bw * static_cast<double>(row[3]);
        out.b1_sum += bw * static_cast<double>(row[6]);
        out.b2a_sum += bw * static_cast<double>(row[7]);
        out.b2b_sum += bw * static_cast<double>(row[8]);
        if (use_hl) {
            out.b3_hl_sum += bw * (static_cast<double>(row[9]) / static_cast<double>(opt.w_b3_hl));
        }
        out.b_sum += bw;
    }
    save_step_snapshot(ctx);
}

void train_chunk_v71(
    const BcRunCtx& ctx,
    const H3BcV71ChunkDst& host,
    const H3BcChunkMeta& cm,
    const GpuChunkSlot& gpu,
    ChunkMetrics& out
) {
    const V71BcOptions& opt = *ctx.opt;
    const int cand_cap = ctx.tws->max_cands;
    const std::size_t n_dec = cm.decisions;
    cudaStream_t s = ctx.train_s;
    std::iota(ctx.h_perm->data(), ctx.h_perm->data() + n_dec, 0U);
    cli::fast_shuffle_u32(
        ctx.h_perm->data(),
        n_dec,
        derive_seed(opt.seed, "bc_v71/perm", static_cast<std::uint64_t>(ctx.rs->cursor.chunk_idx))
    );
    cp_async(ctx.mb->perm, ctx.h_perm->data(), n_dec * 4U, cudaMemcpyHostToDevice, s);
    cuda_check(cudaMemsetAsync(ctx.mb->meta + 1, 0, sizeof(std::uint32_t), s), "zero ov");

    int accum = 0;
    const auto mb_u = static_cast<std::size_t>(opt.minibatch);
    for (std::size_t pos = 0U; pos < n_dec; pos += mb_u) {
        const std::size_t b_sz = std::min(mb_u, n_dec - pos);
        std::size_t sum_a = 0U;
        for (std::size_t i = 0U; i < b_sz; ++i) {
            sum_a += static_cast<std::size_t>(host.legal_u8[ctx.h_perm->data()[pos + i]]);
        }
        const int tc =
            static_cast<int>(std::min<std::size_t>(sum_a, static_cast<std::size_t>(cand_cap)));
        run_microbatch_v71(ctx, gpu, pos, static_cast<int>(b_sz), tc, accum);
        ++accum;
        if (accum < opt.grad_accum && (pos + b_sz) < n_dec) {
            continue;
        }
        finish_opt_step_v71(ctx, accum, out);
        accum = 0;
        if (opt.max_steps > 0U && ctx.optim->step() >= opt.max_steps) {
            ctx.rs->hit_limit = true;
            break;
        }
    }
    cp_async(ctx.h_ov->data(), ctx.mb->meta + 1, 4U, cudaMemcpyDeviceToHost, s);
    cuda_check(cudaStreamSynchronize(s), "v71 bc ov sync");
    out.overflows = ctx.h_ov->data()[0];
    ctx.rs->total_overflows += out.overflows;
    if (out.overflows > 0U) {
        std::println(
            stderr,
            "WARNING: v7.1 BC chunk {} had {} candidate-cap overflows (cand_cap={})",
            ctx.rs->cursor.chunk_idx + 1U,
            out.overflows,
            cand_cap
        );
        (void)std::fflush(stderr);
    }
}

void run_bc_epochs_v71(const BcRunCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    const std::size_t cc = opt.chunk_decisions;
    const std::size_t ac = cc * 16U;
    std::array<V71PinnedChunk, 2> h_chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)};
    std::array<GpuChunkSlot, 2> g_chunks{};
    g_chunks[0].init(cc, ac, ctx.mb->has_belief);
    g_chunks[1].init(cc, ac, ctx.mb->has_belief);
    std::array<CudaEventGuard, 2> h2d_done{};
    std::array<CudaEventGuard, 2> gpu_done{};
    std::array<bool, 2> slot_used{false, false};

    const std::string assets_s = opt.assets_dir.string();
    const std::string grp_s = opt.grp_weights_path.string();
    const std::string pw_s = opt.player_weights_path.string();

    for (std::size_t ep = rs.cursor.epoch; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        H3BcV71StreamOpts so{};
        so.chunk_decisions = cc;
        so.max_action_rows = ac;
        so.num_workers = opt.num_workers;
        so.start_game = (rs.chunks_this_run == 0U) ? opt.start_game : 0U;
        so.start_decision = (rs.chunks_this_run == 0U) ? opt.start_decision : 0U;
        so.has_shuffle_seed = 1;
        so.shuffle_seed = derive_seed(opt.seed, "bc_v71/epoch", static_cast<std::uint64_t>(ep));
        so.reservoir_decisions = opt.reservoir_decisions;
        so.augment_mode = opt.augment_mode;
        so.grp_lambda_mc = opt.grp_lambda_mc;
        so.assets_dir_or_null = assets_s.empty() ? nullptr : assets_s.c_str();
        so.grp_weights_path_or_null = grp_s.empty() ? nullptr : grp_s.c_str();
        so.player_weights_path_or_null = pw_s.empty() ? nullptr : pw_s.c_str();
        so.actor_weight_min = opt.actor_weight_min;
        so.actor_weight_max = opt.actor_weight_max;

        std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(ctx.manifest, &so));
        if (!st) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_open: ") + h3_bc_last_error());
        }
        std::size_t cur = 0U;
        H3BcChunkMeta cur_cm{};
        int cur_rc = h3_bc_v71_stream_next(st.get(), &h_chunks[cur].dst, &cur_cm);
        if (cur_rc < 0) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_next: ") + h3_bc_last_error());
        }
        if (cur_rc > 0 && cur_cm.decisions > 0U) {
            g_chunks[cur].upload_async(h_chunks[cur].dst, cur_cm, ctx.h2d_s);
            cuda_check(cudaEventRecord(h2d_done[cur].ev, ctx.h2d_s), "rec h2d0");
        }

        while (cur_rc > 0 && cur_cm.decisions > 0U && !rs.hit_limit) {
            const auto ct0 = Clock::now();
            const std::size_t nxt = 1U - cur;
            const bool want_nxt =
                (opt.max_chunks == 0U || (rs.chunks_this_run + 1U) < opt.max_chunks);
            H3BcChunkMeta nxt_cm{};
            int nxt_rc = 0;
            std::string nxt_err;
            std::jthread pf;
            if (want_nxt) {
                if (slot_used[nxt]) {
                    cuda_check(cudaEventSynchronize(h2d_done[nxt].ev), "wait h2d nxt");
                }
                pf = std::jthread([&] {
                    nxt_rc = h3_bc_v71_stream_next(st.get(), &h_chunks[nxt].dst, &nxt_cm);
                    if (nxt_rc < 0) {
                        nxt_err = h3_bc_last_error();
                    }
                });
            }
            cuda_check(cudaStreamWaitEvent(ctx.train_s, h2d_done[cur].ev, 0U), "wait h2d cur");
            ChunkMetrics cm_m{};
            train_chunk_v71(ctx, h_chunks[cur].dst, cur_cm, g_chunks[cur], cm_m);
            cuda_check(cudaEventRecord(gpu_done[cur].ev, ctx.train_s), "rec gpu cur");
            slot_used[cur] = true;
            if (pf.joinable()) {
                pf.join();
            }
            ++rs.cursor.chunk_idx;
            ++rs.chunks_this_run;
            rs.cursor.decisions_seen += static_cast<std::uint64_t>(cur_cm.decisions);
            rs.cursor.next_game_cursor = cur_cm.next_game_cursor;
            rs.cursor.next_decision_offset = cur_cm.next_decision_offset;
            print_bc_chunk_json(
                rs,
                cm_m,
                ctx.optim->step(),
                cur_cm.decisions,
                cli::elapsed_ms(ct0, Clock::now())
            );
            if (opt.max_chunks > 0U && rs.chunks_this_run >= opt.max_chunks) {
                rs.hit_limit = true;
            }
            if (!rs.hit_limit && want_nxt && nxt_rc < 0) {
                throw std::runtime_error("h3_bc_v71_stream_next: " + nxt_err);
            }
            if (!rs.hit_limit && want_nxt && nxt_rc > 0 && nxt_cm.decisions > 0U) {
                if (slot_used[nxt]) {
                    cuda_check(
                        cudaStreamWaitEvent(ctx.h2d_s, gpu_done[nxt].ev, 0U),
                        "wait gpu nxt"
                    );
                }
                g_chunks[nxt].upload_async(h_chunks[nxt].dst, nxt_cm, ctx.h2d_s);
                cuda_check(cudaEventRecord(h2d_done[nxt].ev, ctx.h2d_s), "rec h2d nxt");
            }
            if (ctx.has_val && opt.eval_every_chunks > 0U &&
                (rs.cursor.chunk_idx % opt.eval_every_chunks) == 0U) {
                run_and_record_eval(ctx);
            }
            if (opt.save_every_chunks > 0U && (rs.cursor.chunk_idx % opt.save_every_chunks) == 0U) {
                save_v71_checkpoint(
                    opt.out_path,
                    *ctx.params,
                    ctx.optim,
                    make_save_meta(rs, *ctx.params, ctx.optim, true),
                    ctx.train_s
                );
            }
            cur = nxt;
            cur_cm = nxt_cm;
            cur_rc = nxt_rc;
        }
        cuda_check(cudaStreamSynchronize(ctx.h2d_s), "v71 bc h2d epoch sync");
        slot_used = {false, false};
        if (!rs.hit_limit) {
            rs.cursor.epoch = ep + 1U;
            rs.cursor.next_game_cursor = 0U;
            rs.cursor.next_decision_offset = 0U;
        }
    }
}

#endif

}  // namespace

int cmd_bc_v71(const std::vector<std::string>& args) {
    V71BcOptions opt = parse_v71_bc_options(args);
#ifndef HYDRA3_HAS_BC_RUST
    throw std::runtime_error("v7.1 BC requires HYDRA3_ENABLE_BC_RUST=ON (libhydra3_bc.a)");
#else
    if (!std::filesystem::is_directory(opt.source_path)) {
        throw std::runtime_error(
            "v7.1 BC source must be an MJAI directory: " + opt.source_path.string()
        );
    }
    const V71CheckpointMeta init_meta = read_v71_checkpoint_meta(opt.init_path);
    V71PolicyParams params(init_meta.config, opt.precision);
    V71OptimState optim(params);
    V71CheckpointMeta loaded_meta{};
    load_v71_checkpoint(opt.init_path, params, opt.resume ? &optim : nullptr, &loaded_meta);

    BcRunState rs = init_bc_run_state(opt, args, loaded_meta);

    const std::string src_s = opt.source_path.string();
    const std::string man_s = opt.manifest_path.string();
    H3BcManifestSummary msum{};
    std::unique_ptr<H3BcManifest, ManifestDel> manifest(h3_bc_index_corpus_filtered(
        src_s.c_str(),
        opt.seed,
        opt.val_games,
        man_s.empty() ? nullptr : man_s.c_str(),
        opt.dirs_csv.empty() ? nullptr : opt.dirs_csv.c_str(),
        opt.val_dirs_csv.empty() ? nullptr : opt.val_dirs_csv.c_str(),
        opt.tenhou_00a9_only ? 1 : 0,
        &msum
    ));
    if (!manifest) {
        throw std::runtime_error(std::string("h3_bc_index_corpus_filtered: ") + h3_bc_last_error());
    }
    print_bc_start_json(opt, rs, optim.step(), msum);

    int lp = 0;
    int gp = 0;
    cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc pri");
    const CudaStreamGuard train_st(main_train_stream_priority(lp, gp));
    const CudaStreamGuard h2d_st(lp);
    const DeviceProfile& dev_prof = query_device_profile();
    const std::size_t cublas_ws = dev_prof.cublas_ws_bytes;
    V71PolicyRunner runner(cublas_ws, false);
    const bool has_val = (msum.val_count > 0U && opt.val_decisions > 0U);
    BcRunCtx ctx{};
    ctx.opt = &opt;
    ctx.manifest = manifest.get();
    ctx.params = &params;
    ctx.optim = &optim;
    ctx.runner = &runner;
    ctx.rs = &rs;
    ctx.train_s = train_st.s;
    ctx.h2d_s = h2d_st.s;
    ctx.has_val = has_val;

    if (opt.eval_only) {
        if (!has_val) {
            throw std::runtime_error("--eval-only requires non-empty validation split");
        }
        run_and_record_eval(ctx);
        return 0;
    }

    const auto t0 = Clock::now();
    HardwareSampler hw_sampler(loaded_meta.updates, opt.verbose);
    if (opt.eval_at_start && has_val) {
        run_and_record_eval(ctx);
    }

    const int cand_cap = std::max(opt.minibatch * 16, 4096);
    V71TrainWorkspace tws(init_meta.config, opt.minibatch, cand_cap, opt.precision);
    V71PolicyTrainer trainer(cublas_ws, true);
    MbGpuBufs mb{};
    mb.init(init_meta.config, opt.chunk_decisions, opt.minibatch, cand_cap, train_st.s);
    PinnedBuffer<std::uint32_t> h_perm(opt.chunk_decisions);
    PinnedBuffer<float> h_lring(static_cast<std::size_t>(opt.grad_accum) * 10U);
    PinnedBuffer<float> h_gn_sq(1U);
    PinnedBuffer<std::uint32_t> h_nf(1U);
    PinnedBuffer<std::uint32_t> h_ov(1U);
    ctx.tws = &tws;
    ctx.trainer = &trainer;
    ctx.mb = &mb;
    ctx.h_perm = &h_perm;
    ctx.h_lring = &h_lring;
    ctx.h_gn_sq = &h_gn_sq;
    ctx.h_nf = &h_nf;
    ctx.h_ov = &h_ov;
    V71BcGraphRunnerG4 graph_g4;
    ctx.graph_g4 = (dev_prof.is_g4 && opt.precision == PrecisionMode::Bf16Sr) ? &graph_g4 : nullptr;

    run_bc_epochs_v71(ctx);
    if (has_val && (!rs.has_eval || rs.last_eval_chunk != rs.cursor.chunk_idx)) {
        run_and_record_eval(ctx);
    }
    save_v71_checkpoint(
        opt.out_path,
        params,
        &optim,
        make_save_meta(rs, params, &optim, true),
        train_st.s
    );
    hw_sampler.stop();
    print_bc_done_json(opt, rs, optim.step(), cli::elapsed_ms(t0, Clock::now()));
    return 0;
#endif
}

}  // namespace hydra3::v71
