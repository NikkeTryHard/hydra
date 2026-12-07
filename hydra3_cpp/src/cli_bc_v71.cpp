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

void save_ckpt(const TrainCtx& ctx, const std::filesystem::path& path, bool with_opt) {
    V71OptimState* opt_arg = with_opt ? ctx.optim : nullptr;
    const V71CheckpointMeta meta = make_save_meta(*ctx.rs, *ctx.params, ctx.optim, with_opt);
    save_v71_checkpoint(path, *ctx.params, opt_arg, meta, ctx.train_s);
}

void save_step_snapshot(const TrainCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    const std::uint32_t step = ctx.optim->step();
    if (opt.snapshot_every_steps == 0U || opt.snapshot_dir.empty() || step == 0U ||
        (step % opt.snapshot_every_steps) != 0U) {
        return;
    }
    std::filesystem::create_directories(opt.snapshot_dir);
    save_ckpt(ctx, opt.snapshot_dir / std::format("step_{:06d}.safetensors", step), false);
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
    const std::uint32_t step = ctx.optim->step();
    print_v71_bc_val_json(val, step, rs.cursor.chunk_idx, rs.cursor.decisions_seen, is_best);
    if (is_best && !opt.best_out_path.empty()) {
        save_ckpt(ctx, opt.best_out_path, true);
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

        const V71TrainWorkspace& tw = *ctx.tws;
        const bool use_b12 =
            mb.has_belief && (opt.w_b1 > 0.0F || opt.w_b2a > 0.0F || opt.w_b2b > 0.0F);
        const bool use_hl = mb.has_belief && (opt.w_b3_hl > 0.0F);
        const bool use_b3c = mb.has_belief && (opt.w_b3_cls > 0.0F);
        float* dv4 = (opt.value_coef > 0.0F) ? mb.d_val4 : nullptr;
        float* db1 = (mb.has_belief && opt.w_b1 > 0.0F) ? mb.d_b1 : nullptr;
        float* db2a = (mb.has_belief && opt.w_b2a > 0.0F) ? mb.d_b2a : nullptr;
        float* db2b = (mb.has_belief && opt.w_b2b > 0.0F) ? mb.d_b2b : nullptr;
        float* dhl = use_hl ? mb.d_b3_hl : nullptr;
        float* db3 = use_b3c ? mb.d_b3_cls : nullptr;
        const float* b3l = use_b3c ? tw.b3_cls_logits : nullptr;
        const std::uint8_t* b3t = use_b3c ? mb.b3c : nullptr;

        kernels::BcV71LossConfig lcfg{b, tc, cand_cap, opt.value_coef, ls};
        lcfg.w_b3_cls = opt.w_b3_cls;
        lcfg.b3_classes = cfg.b3_outcome_classes;
        kernels::BcV71LossViews lv{tw.logits, mb.desc, mb.off, mb.lc, mb.ch, mb.aw, tw.value_4c};
        lv.soft_target4 = mb.st4;
        lv.b3_cls_logits = b3l;
        lv.b3_outcome = b3t;
        lv.d_logits = mb.d_logits;
        lv.d_value_4c = dv4;
        lv.d_b3_cls = db3;
        lv.d_losses_out = mb.d_losses;
        kernels::launch_v71_bc_loss_bwd(lcfg, lv, s);

        if (use_b12) {
            kernels::BeliefV71Config bcfg{b, cfg.belief_rank, opt.w_b1, opt.w_b2a, opt.w_b2b};
            bcfg.w_b3_hl = opt.w_b3_hl;
            bcfg.w_b3_cls = opt.w_b3_cls;
            bcfg.b3_bins = cfg.hl_gauss_bins;
            bcfg.b3_classes = cfg.b3_outcome_classes;
            kernels::BeliefV71LossViews blv{tw.b1_logits, mb.b1, tw.b2a_logits, mb.b2a};
            blv.b2b_logits = tw.b2b_logits;
            blv.b2b_wait_mask = mb.b2b;
            blv.db1_logits = db1;
            blv.db2a_logits = db2a;
            blv.db2b_logits = db2b;
            blv.d_losses_out = mb.d_losses + 6;
            kernels::launch_v71_belief_loss_bwd(bcfg, blv, s);
        } else {
            cuda_check(cudaMemsetAsync(mb.d_losses + 6, 0, 12U, s), "zero b12");
        }
        cuda_check(cudaMemsetAsync(mb.d_losses + 9, 0, 4U, s), "zero hl");
        if (use_hl) {
            kernels::launch_v71_hl_gauss_loss_bwd(
                {b, cfg.hl_gauss_bins, -1.0F, 1.0F, 0.075F, opt.w_b3_hl},
                {tw.b3_hl_logits, mb.b3d, nullptr, dhl, mb.d_losses + 9, nullptr},
                s
            );
        }
        const V71BackwardGrads
            bg{mb.d_logits, dv4, nullptr, db1, db2a, db2b, dhl, db3, false, accum == 0};
        ctx.trainer->backward(*ctx.params, *ctx.tws, *ctx.optim, fi, bg, s);
    }
    float* ldst = ctx.h_lring->data() + static_cast<std::size_t>(accum) * 10U;
    cp_async(ldst, mb.d_losses, 40U, cudaMemcpyDeviceToHost, s);
}

void finish_opt_step_v71(const TrainCtx& ctx, int accum, ChunkMetrics& out) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    cudaStream_t s = ctx.train_s;
    if (accum > 1) {
        const float inv = 1.0F / static_cast<float>(accum);
        detail::v71_bc_scale_f32_inplace(ctx.optim->grad_base(), ctx.params->total_numel(), inv, s);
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
    const double gn = std::sqrt(std::max(0.0, static_cast<double>(gn_sq)));
    const auto mg = static_cast<double>(opt.max_grad_norm);
    out.gn_sum += gn;
    out.gn_max = std::max(out.gn_max, gn);
    out.clipped_steps += (mg > 0.0 && gn > mg) ? 1U : 0U;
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
    const std::uint64_t pseed =
        derive_seed(opt.seed, "bc_v71/perm", static_cast<std::uint64_t>(ctx.rs->cursor.chunk_idx));
    cli::fast_shuffle_u32(ctx.h_perm->data(), n_dec, pseed);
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
    out.games_skipped = cm.games_skipped;
    ctx.rs->total_overflows += out.overflows;
    if (out.overflows > 0U) {
        const std::size_t cid = ctx.rs->cursor.chunk_idx + 1U;
        const std::uint32_t ov = out.overflows;
        std::println(stderr, "WARN: v7.1 BC chunk {} overflows={} cap={}", cid, ov, cand_cap);
        (void)std::fflush(stderr);
    }
}

struct PrefetchOutcome {
    H3BcChunkMeta cm{};
    int rc = 0;
    bool uploaded = false;
    bool cuda_err = false;
    std::string err;
};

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

void run_bc_epochs_v71(const BcRunCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    const std::size_t cc = opt.chunk_decisions;
    const std::size_t ac = cc * 16U;
    int dev_id = 0;
    cuda_check(cudaGetDevice(&dev_id), "v71 bc get device");

    std::array<V71PinnedChunk, 2> h_chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)};
    std::array<GpuChunkSlot, 2> g_chunks{};
    g_chunks[0].init(cc, ac, ctx.mb->has_belief);
    if (ctx.async_h2d_ring) {
        g_chunks[1].init(cc, ac, ctx.mb->has_belief);
    }
    std::array<CudaEventGuard, 2> ev_h2d_done{};
    std::array<CudaEventGuard, 2> ev_chunk_done{};
    const StreamSyncGuard sync_guard(ctx.train_s, ctx.h2d_s);
    std::array<bool, 2> h2d_pending{false, false};
    std::array<bool, 2> gpu_pending{false, false};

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
            const std::size_t g_idx = ctx.async_h2d_ring ? cur : 0U;
            g_chunks[g_idx].upload_async(h_chunks[cur].dst, cur_cm, ctx.h2d_s);
            if (ctx.async_h2d_ring) {
                cuda_check(cudaEventRecord(ev_h2d_done[cur].ev, ctx.h2d_s), "rec h2d0");
                h2d_pending[cur] = true;
            }
        }

        while (cur_rc > 0 && cur_cm.decisions > 0U && !rs.hit_limit) {
            const auto ct0 = Clock::now();
            const std::size_t nxt = 1U - cur;
            const bool want_nxt =
                (opt.max_chunks == 0U || (rs.chunks_this_run + 1U) < opt.max_chunks);
            PrefetchOutcome nxt_out{};
            std::jthread pf;
            if (want_nxt) {
                if (ctx.async_h2d_ring && h2d_pending[nxt]) {
                    cuda_check(cudaEventSynchronize(ev_h2d_done[nxt].ev), "wait h2d nxt");
                    h2d_pending[nxt] = false;
                }
                const GpuChunkSlot* g_nxt = ctx.async_h2d_ring ? &g_chunks[nxt] : nullptr;
                cudaEvent_t w_ev =
                    (ctx.async_h2d_ring && gpu_pending[nxt]) ? ev_chunk_done[nxt].ev : nullptr;
                cudaEvent_t r_ev = ctx.async_h2d_ring ? ev_h2d_done[nxt].ev : nullptr;
                pf = std::jthread([&, g_nxt, w_ev, r_ev, nxt, dev_id] {
                    auto* dst = &h_chunks[nxt].dst;
                    cudaStream_t hs = ctx.h2d_s;
                    run_prefetch_and_h2d(st.get(), dst, g_nxt, hs, w_ev, r_ev, dev_id, nxt_out);
                });
            }
            if (ctx.async_h2d_ring && h2d_pending[cur]) {
                cuda_check(cudaStreamWaitEvent(ctx.train_s, ev_h2d_done[cur].ev, 0U), "wait h2d");
            }
            ChunkMetrics cm_m{};
            const GpuChunkSlot& g_cur = g_chunks[ctx.async_h2d_ring ? cur : 0U];
            train_chunk_v71(ctx, h_chunks[cur].dst, cur_cm, g_cur, cm_m);
            if (ctx.async_h2d_ring) {
                cuda_check(cudaEventRecord(ev_chunk_done[cur].ev, ctx.train_s), "rec chunk cur");
                gpu_pending[cur] = true;
            }
            if (pf.joinable()) {
                pf.join();
            }
            if (nxt_out.uploaded) {
                h2d_pending[nxt] = true;
            }
            ++rs.cursor.chunk_idx;
            ++rs.chunks_this_run;
            rs.cursor.decisions_seen += static_cast<std::uint64_t>(cur_cm.decisions);
            rs.cursor.next_game_cursor = cur_cm.next_game_cursor;
            rs.cursor.next_decision_offset = cur_cm.next_decision_offset;
            const double ms = cli::elapsed_ms(ct0, Clock::now());
            print_bc_chunk_json(rs, cm_m, ctx.optim->step(), cur_cm.decisions, ms);
            if (opt.max_chunks > 0U && rs.chunks_this_run >= opt.max_chunks) {
                rs.hit_limit = true;
            }
            if (nxt_out.cuda_err) {
                throw std::runtime_error("v71 bc async h2d: " + nxt_out.err);
            }
            if (!rs.hit_limit && want_nxt && nxt_out.rc < 0) {
                throw std::runtime_error("h3_bc_v71_stream_next: " + nxt_out.err);
            }
            if (!ctx.async_h2d_ring && !rs.hit_limit && want_nxt && nxt_out.rc > 0 &&
                nxt_out.cm.decisions > 0U) {
                g_chunks[0].upload_async(h_chunks[nxt].dst, nxt_out.cm, ctx.train_s);
            }
            if (ctx.has_val && opt.eval_every_chunks > 0U &&
                (rs.cursor.chunk_idx % opt.eval_every_chunks) == 0U) {
                run_and_record_eval(ctx);
            }
            if (opt.save_every_chunks > 0U && (rs.cursor.chunk_idx % opt.save_every_chunks) == 0U) {
                save_ckpt(ctx, opt.out_path, true);
            }
            cur = nxt;
            cur_cm = nxt_out.cm;
            cur_rc = nxt_out.rc;
        }
        if (ctx.async_h2d_ring) {
            cuda_check(cudaStreamSynchronize(ctx.h2d_s), "v71 bc h2d epoch sync");
        }
        h2d_pending = {false, false};
        gpu_pending = {false, false};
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
    const char* man_p = man_s.empty() ? nullptr : man_s.c_str();
    const char* dirs_p = opt.dirs_csv.empty() ? nullptr : opt.dirs_csv.c_str();
    const char* vdirs_p = opt.val_dirs_csv.empty() ? nullptr : opt.val_dirs_csv.c_str();
    const int t00a9 = opt.tenhou_00a9_only ? 1 : 0;
    H3BcManifestSummary msum{};
    std::unique_ptr<H3BcManifest, ManifestDel> manifest(h3_bc_index_corpus_filtered(
        src_s.c_str(),
        opt.seed,
        opt.val_games,
        man_p,
        dirs_p,
        vdirs_p,
        t00a9,
        &msum
    ));
    if (!manifest) {
        throw std::runtime_error(std::string("h3_bc_index_corpus_filtered: ") + h3_bc_last_error());
    }
    print_bc_start_json(opt, rs, optim.step(), msum);

    int lp = 0;
    int gp = 0;
    cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc pri");
    const DeviceProfile& dev_prof = query_device_profile();
    const bool async_h2d_ring =
        dev_prof.is_g4 && (dev_prof.total_vram_bytes >= (std::size_t{32U} << 30U));
    const CudaStreamGuard train_st(main_train_stream_priority(lp, gp));
    CudaStreamGuard h2d_st;
    if (async_h2d_ring) {
        h2d_st.create(lp);
    }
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
    ctx.h2d_s = async_h2d_ring ? h2d_st.s : train_st.s;
    ctx.has_val = has_val;
    ctx.async_h2d_ring = async_h2d_ring;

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
    save_ckpt(ctx, opt.out_path, true);
    hw_sampler.stop();
    print_bc_done_json(opt, rs, optim.step(), cli::elapsed_ms(t0, Clock::now()));
    return 0;
#endif
}

}  // namespace hydra3::v71
