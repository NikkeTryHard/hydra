#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"
#include "v71_bc_crit_bucket.hpp"

namespace hydra3::v71 {

namespace detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
void run_v71_bc_microbatch_eager(const V71BcGraphMicroArgs& args, cudaStream_t s);
}  // namespace detail

namespace {

#ifdef HYDRA3_HAS_BC_RUST

using namespace bc_detail;
using cli::Clock;
using cli::PinnedBuffer;

struct BcRunCtx : TrainCtx {
    V71BcGraphRunnerG4* graph_g4 = nullptr;
    V71BcGraphRunnerH100* graph_h100 = nullptr;
    PinnedBuffer<std::uint16_t>* h_crit_idx = nullptr;
    std::uint16_t* d_crit_idx = nullptr;
    int crit_idx_stride = 0;
    bool is_h100 = false;
    bool use_crit_compact = false;
};

struct CritCompactSlice {
    const std::uint16_t* h_idx = nullptr;
    int active_count = 0;
    int batch_cap = 0;
};

[[nodiscard]] CritCompactSlice prepare_crit_compact_mb(
    const BcRunCtx& ctx,
    const H3BcV71ChunkDst& host,
    const std::uint32_t* perm,
    int b,
    int accum
) noexcept {
    if (!ctx.use_crit_compact || ctx.h_crit_idx == nullptr || ctx.d_crit_idx == nullptr ||
        ctx.crit_idx_stride <= 0) {
        return {};
    }
    const int lim = ctx.crit_idx_stride;
    std::uint16_t* const dst =
        ctx.h_crit_idx->data() + static_cast<std::size_t>(accum) * static_cast<std::size_t>(lim);
    int n_active = 0;
    for (int i = 0; i < b; ++i) {
        const auto row = static_cast<std::size_t>(perm[static_cast<std::size_t>(i)]);
        if (host.soft_target4_f32[row * 4U] >= 0.0F) {
            if (n_active < lim) {
                dst[static_cast<std::size_t>(n_active)] = static_cast<std::uint16_t>(i);
            }
            ++n_active;
        }
    }
    const int cap = select_crit_bucket_h100(n_active, b, lim);
    if (cap <= 0) {
        return {};
    }
    for (int j = n_active; j < cap; ++j) {
        dst[static_cast<std::size_t>(j)] = 0xFFFFU;
    }
    return {dst, n_active, cap};
}

void run_microbatch_v71(
    const BcRunCtx& ctx,
    const GpuChunkSlot& gpu,
    std::size_t pos,
    int b,
    int tc,
    int accum,
    const CritCompactSlice& crit
) {
    const V71BcOptions& opt = *ctx.opt;
    const MbGpuBufs& mb = *ctx.mb;
    const int cand_cap = ctx.tws->max_cands;
    cudaStream_t s = ctx.train_s;

    const kernels::BcV71GatherViews gv = make_bc_gather_views(mb, gpu, pos);
    kernels::launch_v71_bc_gather_minibatch({b, static_cast<int>(kTokElemsV71), cand_cap}, gv, s);

    const bool use_crit =
        (crit.batch_cap > 0) && (crit.h_idx != nullptr) && (ctx.d_crit_idx != nullptr);
    if (use_crit) {
        cp_async(
            ctx.d_crit_idx,
            crit.h_idx,
            static_cast<std::size_t>(crit.batch_cap) * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            s
        );
    }

    const float ls = compute_v71_label_smoothing(
        opt.label_smoothing,
        opt.label_smoothing_end,
        ctx.optim->step() + 1U,
        opt.warmup_steps,
        opt.stable_steps,
        ctx.rs->lr_cfg.total_steps
    );
    const BcMicroStepMeta step_meta{
        b,
        tc,
        cand_cap,
        ls,
        accum == 0,
        use_crit ? ctx.d_crit_idx : nullptr,
        use_crit ? crit.active_count : 0,
        use_crit ? crit.batch_cap : 0,
    };
    const V71BcGraphMicroArgs ga =
        make_bc_graph_micro_args(ctx.params, ctx.trainer, ctx.tws, ctx.optim, mb, opt, step_meta);
    if (ctx.graph_h100 != nullptr) {
        ctx.graph_h100->run_microbatch(ga, s);
    } else if (ctx.graph_g4 != nullptr) {
        ctx.graph_g4->run_microbatch(ga, s);
    } else {
        detail::run_v71_bc_microbatch_eager(ga, s);
    }
    float* ldst = ctx.h_lring->data() + static_cast<std::size_t>(accum) * 10U;
    cp_async(ldst, mb.d_losses, 40U, cudaMemcpyDeviceToHost, s);
}

void finish_opt_step_v71(const BcRunCtx& ctx, int accum, ChunkMetrics& out) {
    const V71BcOptions& opt = *ctx.opt;
    BcRunState& rs = *ctx.rs;
    cudaStream_t s = ctx.train_s;
    V71OptimConfig local_opt = rs.opt_cfg;
    if (ctx.is_h100) {
        local_opt.grad_scale = (accum > 1) ? (1.0F / static_cast<float>(accum)) : 1.0F;
    } else {
        local_opt.grad_scale = 1.0F;
        if (accum > 1) {
            const float inv = 1.0F / static_cast<float>(accum);
            detail::v71_bc_scale_f32_inplace(
                ctx.optim->grad_base(),
                ctx.params->total_numel(),
                inv,
                s
            );
        }
    }
    const std::uint32_t prev_step = ctx.optim->step();
    const double lr_now = compute_v71_lr(rs.lr_cfg, prev_step + 1U);
    local_opt.lr_enc = static_cast<float>(lr_now);
    local_opt.lr_scorer = static_cast<float>(lr_now);
    local_opt.lr_critic = static_cast<float>(lr_now * static_cast<double>(opt.critic_lr_scale));
    ctx.trainer->optimizer_step(*ctx.params, *ctx.optim, local_opt, nullptr, s);

    cp_async(ctx.h_gn_sq->data(), ctx.optim->grad_norm_sq(), 4U, cudaMemcpyDeviceToHost, s);
    cp_async(ctx.h_nf->data(), ctx.optim->nonfinite_flag(), 4U, cudaMemcpyDeviceToHost, s);
    cuda_check(cudaStreamSynchronize(s), "v71 bc step sync");
    const float gn_sq = ctx.h_gn_sq->data()[0];
    const std::uint32_t nf = ctx.h_nf->data()[0];
    if (nf != 0U || !std::isfinite(gn_sq)) {
        ctx.optim->set_step(prev_step);
        ctx.optim->zero_grad(s);
        if (ctx.graph_h100 != nullptr) {
            ctx.graph_h100->reset_scorer_zeroed();
        } else if (ctx.graph_g4 != nullptr) {
            ctx.graph_g4->reset_scorer_zeroed();
        }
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
    save_bc_step_snapshot(ctx);
}

[[nodiscard]] std::size_t train_chunk_v71(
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
    std::size_t trained_decs = 0U;
    const auto mb_u = static_cast<std::size_t>(opt.minibatch);
    for (std::size_t pos = 0U; pos < n_dec; pos += mb_u) {
        const std::size_t b_sz = std::min(mb_u, n_dec - pos);
        const int b_i = static_cast<int>(b_sz);
        const std::uint32_t* const perm_slice = ctx.h_perm->data() + pos;
        std::size_t sum_a = 0U;
        for (std::size_t i = 0U; i < b_sz; ++i) {
            sum_a += static_cast<std::size_t>(host.legal_u8[perm_slice[i]]);
        }
        const int tc =
            static_cast<int>(std::min<std::size_t>(sum_a, static_cast<std::size_t>(cand_cap)));
        const CritCompactSlice crit = prepare_crit_compact_mb(ctx, host, perm_slice, b_i, accum);
        run_microbatch_v71(ctx, gpu, pos, b_i, tc, accum, crit);
        trained_decs += b_sz;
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
    return trained_decs;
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

    const BcStreamStrings stream_strs(opt);
    const std::size_t start_ep = rs.cursor.epoch;
    for (std::size_t ep = start_ep; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        const H3BcV71StreamOpts so =
            make_bc_v71_stream_opts(opt, stream_strs, cc, ac, ep, ep == start_ep);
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
            const std::size_t trained_decs =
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
            rs.cursor.decisions_seen += static_cast<std::uint64_t>(trained_decs);
            rs.cursor.next_game_cursor = cur_cm.next_game_cursor;
            rs.cursor.next_decision_offset = cur_cm.next_decision_offset;
            const double ms = cli::elapsed_ms(ct0, Clock::now());
            print_bc_chunk_json(rs, cm_m, ctx.optim->step(), trained_decs, ms);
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
                run_and_record_bc_eval(ctx);
            }
            if (opt.save_every_chunks > 0U && (rs.cursor.chunk_idx % opt.save_every_chunks) == 0U) {
                save_bc_ckpt(ctx, opt.out_path, true);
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

void run_single_gpu_bc_v71(
    const BcRunCtx& base_ctx,
    const V71ModelConfig& cfg,
    const DeviceProfile& dev_prof,
    int lp,
    int gp
) {
    const V71BcOptions& opt = *base_ctx.opt;
    const CudaStreamGuard train_st(main_train_stream_priority(lp, gp));
    CudaStreamGuard h2d_st;
    if (base_ctx.async_h2d_ring) {
        h2d_st.create(lp);
    }
    const int cand_cap = std::max(opt.minibatch * 16, 4096);
    V71TrainWorkspace tws(cfg, opt.minibatch, cand_cap, opt.precision);
    V71PolicyTrainer trainer(dev_prof.cublas_ws_bytes, true);
    MbGpuBufs mb{};
    mb.init(cfg, opt.chunk_decisions, opt.minibatch, cand_cap, train_st.s);
    PinnedBuffer<std::uint32_t> h_perm(opt.chunk_decisions);
    PinnedBuffer<float> h_lring(static_cast<std::size_t>(opt.grad_accum) * 10U);
    PinnedBuffer<float> h_gn_sq(1U);
    PinnedBuffer<std::uint32_t> h_nf(1U);
    PinnedBuffer<std::uint32_t> h_ov(1U);
    BcRunCtx train_ctx = base_ctx;
    train_ctx.train_s = train_st.s;
    train_ctx.h2d_s = base_ctx.async_h2d_ring ? h2d_st.s : train_st.s;
    train_ctx.tws = &tws;
    train_ctx.trainer = &trainer;
    train_ctx.mb = &mb;
    train_ctx.h_perm = &h_perm;
    train_ctx.h_lring = &h_lring;
    train_ctx.h_gn_sq = &h_gn_sq;
    train_ctx.h_nf = &h_nf;
    train_ctx.h_ov = &h_ov;
    V71BcGraphRunnerG4 graph_g4;
    V71BcGraphRunnerH100 graph_h100;
    GpuArena crit_idx_arena;
    std::unique_ptr<PinnedBuffer<std::uint16_t>> h_crit_idx;
    if (dev_prof.is_h100 && opt.precision == PrecisionMode::Bf16Sr) {
        train_ctx.graph_h100 = &graph_h100;
        if (opt.critic_subsample_kyoku && !cfg.is_priv_critic && tws.crit_compact_cap > 0) {
            const auto cap_u = static_cast<std::size_t>(tws.crit_compact_cap);
            const auto ga_u = static_cast<std::size_t>(std::max(opt.grad_accum, 1));
            crit_idx_arena.allocate(align_up(cap_u * sizeof(std::uint16_t), 256U));
            crit_idx_arena.zero_async(train_st.s);
            h_crit_idx = std::make_unique<PinnedBuffer<std::uint16_t>>(ga_u * cap_u);
            train_ctx.h_crit_idx = h_crit_idx.get();
            train_ctx.d_crit_idx = crit_idx_arena.at<std::uint16_t>(0U);
            train_ctx.crit_idx_stride = tws.crit_compact_cap;
            train_ctx.use_crit_compact = true;
        }
    } else if (dev_prof.is_g4 && opt.precision == PrecisionMode::Bf16Sr) {
        train_ctx.graph_g4 = &graph_g4;
    }

    run_bc_epochs_v71(train_ctx);
}

struct ReplicaParamsGuard {
    std::vector<int> devs;
    std::vector<std::unique_ptr<V71PolicyParams>> owned;

    ~ReplicaParamsGuard() noexcept {
        for (std::size_t r = 1U; r < owned.size() && r < devs.size(); ++r) {
            if (owned[r] != nullptr) {
                (void)cudaSetDevice(devs[r]);
                owned[r].reset();
            }
        }
        if (!devs.empty()) {
            (void)cudaSetDevice(devs[0]);
        }
    }

    ReplicaParamsGuard() = default;
    ReplicaParamsGuard(const ReplicaParamsGuard&) = delete;
    ReplicaParamsGuard& operator=(const ReplicaParamsGuard&) = delete;
    ReplicaParamsGuard(ReplicaParamsGuard&&) = delete;
    ReplicaParamsGuard& operator=(ReplicaParamsGuard&&) = delete;
};

void run_bc_eval_maybe_multi_h100(const BcRunCtx& ctx) {
    const V71BcOptions& opt = *ctx.opt;
    if (opt.num_gpus <= 1 || !ctx.is_h100 || !h100_bc_eval_fast_enabled()) {
        run_and_record_bc_eval(ctx);
        return;
    }
    const auto world = static_cast<std::size_t>(opt.num_gpus);
    ReplicaParamsGuard guard;
    guard.devs.resize(world);
    std::ranges::iota(guard.devs, 0);
    guard.owned.resize(world);

    std::vector<float> h_f32;
    cuda_check(cudaSetDevice(guard.devs[0]), "v71 bc multi eval dev 0");
    ctx.params->copy_f32_to_host(h_f32, ctx.train_s);

    std::vector<const V71PolicyParams*> param_ptrs;
    std::vector<V71PolicyRunner*> runner_ptrs;
    param_ptrs.reserve(world);
    runner_ptrs.reserve(world);
    param_ptrs.push_back(ctx.params);
    runner_ptrs.push_back(ctx.runner);
    for (std::size_t r = 1U; r < world; ++r) {
        cuda_check(cudaSetDevice(guard.devs[r]), "v71 bc multi eval replica dev");
        guard.owned[r] =
            std::make_unique<V71PolicyParams>(ctx.params->config(), opt.eval_precision);
        guard.owned[r]->copy_f32_from_host(h_f32, nullptr);
        if (opt.eval_precision == PrecisionMode::Bf16Sr) {
            guard.owned[r]->sync_bf16_from_f32(false, 0ULL, 0U, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "v71 bc multi eval replica sync");
        param_ptrs.push_back(guard.owned[r].get());
        runner_ptrs.push_back(nullptr);
    }
    cuda_check(cudaSetDevice(guard.devs[0]), "v71 bc multi eval restore dev 0");
    const V71BcEvalResult val = run_v71_bc_validation_mjai_h100_multi_gpu(
        ctx.manifest,
        param_ptrs,
        runner_ptrs,
        guard.devs,
        opt
    );
    BcRunState& rs = *ctx.rs;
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
        save_bc_ckpt(ctx, opt.best_out_path, true);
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
    load_v71_checkpoint(
        opt.init_path,
        params,
        opt.resume ? &optim : nullptr,
        &loaded_meta,
        nullptr,
        opt.resume && !opt.eval_only && !opt.allow_cold_opt
    );

    BcRunState rs = init_bc_run_state(opt, args, loaded_meta);
    if (opt.resume && opt.reset_cursor) {
        rs.cursor.epoch = 0U;
        rs.cursor.next_game_cursor = 0U;
        rs.cursor.next_decision_offset = 0U;
        opt.start_game = opt.start_game_set ? opt.start_game : 0U;
        opt.start_decision = opt.start_decision_set ? opt.start_decision : 0U;
    }

    H3BcManifestSummary msum{};
    const auto manifest = open_bc_manifest_and_validate(opt, rs, msum);
    print_bc_start_json(opt, rs, optim.step(), msum);

    int lp = 0;
    int gp = 0;
    cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc pri");
    const DeviceProfile& dev_prof = query_device_profile();
    const bool async_h2d_ring =
        dev_prof.is_g4 && (dev_prof.total_vram_bytes >= (std::size_t{32U} << 30U));
    V71PolicyRunner runner(dev_prof.cublas_ws_bytes, false);
    const bool has_val = (msum.val_count > 0U && opt.val_decisions > 0U);
    BcRunCtx ctx{};
    ctx.opt = &opt;
    ctx.manifest = manifest.get();
    ctx.params = &params;
    ctx.optim = &optim;
    ctx.runner = &runner;
    ctx.rs = &rs;
    ctx.has_val = has_val;
    ctx.async_h2d_ring = async_h2d_ring;
    ctx.is_h100 = dev_prof.is_h100;

    if (opt.eval_only) {
        if (!has_val) {
            throw std::runtime_error("--eval-only requires non-empty validation split");
        }
        const CudaStreamGuard eval_st(main_train_stream_priority(lp, gp));
        ctx.train_s = eval_st.s;
        ctx.h2d_s = eval_st.s;
        run_bc_eval_maybe_multi_h100(ctx);
        return 0;
    }

    const auto t0 = Clock::now();
    HardwareSampler hw_sampler(loaded_meta.updates, opt.verbose);
    if (opt.eval_at_start && has_val) {
        const CudaStreamGuard eval_st(main_train_stream_priority(lp, gp));
        ctx.train_s = eval_st.s;
        ctx.h2d_s = eval_st.s;
        run_bc_eval_maybe_multi_h100(ctx);
        ctx.train_s = nullptr;
        ctx.h2d_s = nullptr;
    }

    if (opt.num_gpus > 1) {
        std::vector<int> device_ids;
        device_ids.reserve(static_cast<std::size_t>(opt.num_gpus));
        for (int dev = 0; dev < opt.num_gpus; ++dev) {
            device_ids.push_back(dev);
        }
        run_bc_v71_ddp(opt, manifest.get(), params, optim, runner, rs, device_ids, has_val);
    } else {
        run_single_gpu_bc_v71(ctx, init_meta.config, dev_prof, lp, gp);
    }
    const CudaStreamGuard post_st(main_train_stream_priority(lp, gp));
    ctx.train_s = post_st.s;
    ctx.h2d_s = post_st.s;
    if (has_val && (!rs.has_eval || rs.last_eval_chunk != rs.cursor.chunk_idx)) {
        run_bc_eval_maybe_multi_h100(ctx);
    }
    save_bc_ckpt(ctx, opt.out_path, true);
    hw_sampler.stop();
    print_bc_done_json(opt, rs, optim.step(), cli::elapsed_ms(t0, Clock::now()));
    return 0;
#endif
}

}  // namespace hydra3::v71
