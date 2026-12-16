#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bc_eval_v71_h100_internal.hpp"
#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "v71_bc_buffers.hpp"
#include "v71_bc_eval_metrics.hpp"
#include "v71_host_common.hpp"

namespace hydra3::v71 {

#ifdef HYDRA3_HAS_BC_RUST

namespace bc_detail {

V71BcEvalResult run_v71_bc_validation_mjai_h100(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
) {
    V71BcEvalResult res{};
    if (manifest == nullptr || opt.val_decisions == 0U) {
        return res;
    }
    const auto t0 = cli::Clock::now();
    const std::size_t cc_cap =
        (opt.chunk_decisions > 0U && opt.chunk_decisions < 16384U) ? opt.chunk_decisions : 16384U;
    const std::size_t cc = std::min<std::size_t>(opt.val_decisions, cc_cap);
    const std::size_t ac = cc * 16U;

    // Start Rust validation workers and chunk 0 prefetch FIRST so CPU game replay overlaps with
    // CUDA parameter copy, workspace allocation, and index setup.
    const std::string assets_s = opt.assets_dir.string();
    const H3BcV71StreamOpts so = make_val_stream_opts(opt, cc, ac, assets_s);

    std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(manifest, &so));
    if (!st) {
        throw std::runtime_error(std::string("h3_bc_v71_stream_open (val): ") + h3_bc_last_error());
    }
    std::array<V71PinnedChunk, 2> chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)};

    H3BcChunkMeta cur_cm{};
    int cur_rc = 0;
    std::string cur_err;
    std::jthread first_pf([&] {
        cur_rc = h3_bc_v71_stream_next(st.get(), &chunks[0].dst, &cur_cm);
        if (cur_rc < 0) {
            cur_err = h3_bc_last_error();
        }
    });

    H100ValStreams vs(stream);
    cudaStream_t comp_s = vs.comp_s;

    std::unique_ptr<V71PolicyParams> eval_copy;
    const V71PolicyParams* ep =
        prepare_eval_params_precision(params, opt.eval_precision, comp_s, eval_copy);
    cuda_check(cudaEventRecord(vs.eval_copy_done.ev, comp_s), "h100 val rec eval_copy");
    cuda_check(
        cudaStreamWaitEvent(vs.canary_s.s, vs.eval_copy_done.ev, 0U),
        "h100 val canary wait"
    );

    // Overlap immutable weight canary scan (112 MB D2H + 28M-float CPU pass = ~165 ms) across
    // the GPU validation chunks on a dedicated non-blocking stream and worker thread.
    V71BcEvalResult canary_res{};
    std::string canary_err;
    int dev_id = 0;
    cuda_check(cudaGetDevice(&dev_id), "h100 val get dev");
    std::jthread canary_thr([&] {
        try {
            cuda_check(cudaSetDevice(dev_id), "h100 val canary set dev");
            probe_v71_weight_canaries(*ep, vs.canary_s.s, canary_res);
        } catch (const std::exception& ex) {
            canary_err = ex.what();
        }
    });

    H100ValRuntime rt(ep->config(), ep->precision(), cc, ac, comp_s);
    const auto dh =
        static_cast<std::size_t>(ep->config().depth) * static_cast<std::size_t>(ep->config().heads);
    ProbeAccum acc{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};
    const H100ValContext ctx = rt.make_context(ep, &runner, &acc, comp_s);

    first_pf.join();
    if (cur_rc < 0) {
        throw std::runtime_error("h3_bc_v71_stream_next (val): " + cur_err);
    }

    std::size_t cur = 0U;
    std::size_t seen = 0U;
    std::array<bool, 2> slot_used{false, false};
    if (cur_rc > 0 && cur_cm.decisions > 0U && seen < opt.val_decisions) {
        vs.upload_slot(rt.g, cur, chunks[cur].dst, cur_cm);
    }

    while (cur_rc > 0 && cur_cm.decisions > 0U && seen < opt.val_decisions) {
        const std::size_t nxt = 1U - cur;
        H3BcChunkMeta nxt_cm{};
        int nxt_rc = 0;
        std::string nxt_err;
        std::jthread pf;
        const bool want = (seen + cur_cm.decisions) < opt.val_decisions;
        if (want) {
            if (slot_used[nxt]) {
                cuda_check(
                    cudaEventSynchronize(vs.h2d_done[nxt].ev),
                    "h100 val host chunk reuse sync"
                );
            }
            pf = std::jthread([&] {
                nxt_rc = h3_bc_v71_stream_next(st.get(), &chunks[nxt].dst, &nxt_cm);
                if (nxt_rc < 0) {
                    nxt_err = h3_bc_last_error();
                }
            });
        }

        cuda_check(cudaStreamWaitEvent(comp_s, vs.h2d_done[cur].ev, 0U), "h100 val wait h2d");
        eval_chunk_v71_h100(chunks[cur].dst, cur_cm, cur, opt.val_decisions, ctx, seen);
        cuda_check(cudaEventRecord(vs.comp_done[cur].ev, comp_s), "h100 val rec comp");
        slot_used[cur] = true;

        if (pf.joinable()) {
            pf.join();
        }
        if (!want) {
            break;
        }
        if (nxt_rc < 0) {
            throw std::runtime_error("h3_bc_v71_stream_next (val): " + nxt_err);
        }
        if (nxt_rc > 0 && nxt_cm.decisions > 0U && seen < opt.val_decisions) {
            if (slot_used[nxt]) {
                cuda_check(
                    cudaStreamWaitEvent(vs.h2d_s.s, vs.comp_done[nxt].ev, 0U),
                    "h100 val h2d wait comp"
                );
            }
            vs.upload_slot(rt.g, nxt, chunks[nxt].dst, nxt_cm);
        }
        cur = nxt;
        cur_cm = nxt_cm;
        cur_rc = nxt_rc;
    }

    const auto h_acc = vs.download_metrics(rt.g, "h100 v71 val sync");
    finalize_bc_eval(h_acc, acc, ep->config(), res);
    if (canary_thr.joinable()) {
        canary_thr.join();
    }
    if (!canary_err.empty()) {
        throw std::runtime_error("probe_v71_weight_canaries (h100): " + canary_err);
    }
    copy_weight_canaries(canary_res, res);
    if (res.decisions == 0U) {
        throw std::runtime_error("run_v71_bc_validation_mjai_h100 produced 0 validation decisions");
    }
    res.elapsed_ms = cli::elapsed_ms(t0, cli::Clock::now());
    return res;
}

}  // namespace bc_detail

namespace {

using namespace bc_detail;
using cli::Clock;

struct MultiValChunkJob {
    H3BcChunkMeta cm{};
    std::size_t use_n = 0U;
    std::vector<ProbeSpan> spans;
    std::size_t g1_start = std::numeric_limits<std::size_t>::max();
};

struct MultiValRankQueue {
    std::array<V71PinnedChunk, 2> h_chunks;
    std::array<MultiValChunkJob, 2> jobs{};
    std::array<bool, 2> slot_busy{false, false};
    std::deque<std::size_t> ready_slots;
    bool producer_done = false;
    bool aborted = false;
    std::mutex mu;
    std::condition_variable cv;

    MultiValRankQueue(std::size_t cc, std::size_t ac)
        : h_chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)} {}
};

struct MultiValRankResult {
    std::array<double, kernels::kBcV71MetricsFloats> h_acc{};
    ProbeAccum probe{};
    V71BcEvalResult canary{};
    std::exception_ptr err;
};

void run_multi_val_worker(
    std::size_t r_idx,
    int dev_id,
    const V71PolicyParams& params,
    V71PolicyRunner* external_runner,
    const V71BcOptions& opt,
    std::size_t cc,
    std::size_t ac,
    cudaStream_t ext_stream,
    MultiValRankQueue& q,
    MultiValRankResult& out
) {
    try {
        cuda_check(cudaSetDevice(dev_id), "h100 multi val set dev");
        H100ValStreams vs(ext_stream);
        cudaStream_t comp_s = vs.comp_s;

        std::unique_ptr<V71PolicyParams> eval_copy;
        const V71PolicyParams* ep =
            prepare_eval_params_precision(params, opt.eval_precision, comp_s, eval_copy);
        std::string canary_err;
        std::jthread canary_thr;
        if (r_idx == 0U) {
            cuda_check(cudaEventRecord(vs.eval_copy_done.ev, comp_s), "h100 mval rec copy");
            cuda_check(
                cudaStreamWaitEvent(vs.canary_s.s, vs.eval_copy_done.ev, 0U),
                "h100 mval canary"
            );
            canary_thr = std::jthread([&, dev_id, ep] {
                try {
                    cuda_check(cudaSetDevice(dev_id), "h100 mval canary dev");
                    probe_v71_weight_canaries(*ep, vs.canary_s.s, out.canary);
                } catch (const std::exception& ex) {
                    canary_err = ex.what();
                }
            });
        }

        std::unique_ptr<V71PolicyRunner> own_runner;
        V71PolicyRunner* run_ptr = external_runner;
        if (run_ptr == nullptr) {
            own_runner =
                std::make_unique<V71PolicyRunner>(query_device_profile().cublas_ws_bytes, false);
            run_ptr = own_runner.get();
        }
        H100ValRuntime rt(ep->config(), ep->precision(), cc, ac, comp_s);
        const auto dh = static_cast<std::size_t>(ep->config().depth) *
            static_cast<std::size_t>(ep->config().heads);
        out.probe =
            ProbeAccum{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};
        const H100ValContext ctx = rt.make_context(ep, run_ptr, &out.probe, comp_s);

        std::array<bool, 2> slot_used{false, false};
        std::size_t local_seen = 0U;
        for (;;) {
            std::size_t s_idx = 0U;
            {
                std::unique_lock lk(q.mu);
                q.cv.wait(lk, [&] {
                    return q.aborted || !q.ready_slots.empty() || q.producer_done;
                });
                if (q.aborted || (q.ready_slots.empty() && q.producer_done)) {
                    break;
                }
                s_idx = q.ready_slots.front();
                q.ready_slots.pop_front();
            }
            const MultiValChunkJob& job = q.jobs[s_idx];
            const H3BcV71ChunkDst& dst = q.h_chunks[s_idx].dst;
            if (slot_used[s_idx]) {
                cuda_check(
                    cudaStreamWaitEvent(vs.h2d_s.s, vs.comp_done[s_idx].ev, 0U),
                    "h100 mval wait comp"
                );
            }
            vs.upload_slot(rt.g, s_idx, dst, job.cm);
            cuda_check(
                cudaStreamWaitEvent(comp_s, vs.h2d_done[s_idx].ev, 0U),
                "h100 mval comp wait h2d"
            );
            eval_chunk_v71_h100(
                dst,
                job.cm,
                s_idx,
                opt.val_decisions,
                ctx,
                local_seen,
                &job.spans,
                job.use_n,
                job.g1_start
            );
            cuda_check(cudaEventRecord(vs.comp_done[s_idx].ev, comp_s), "h100 mval rec comp");
            cuda_check(cudaEventSynchronize(vs.h2d_done[s_idx].ev), "h100 mval h2d host sync");
            slot_used[s_idx] = true;
            {
                const std::scoped_lock lk(q.mu);
                q.slot_busy[s_idx] = false;
            }
            q.cv.notify_all();
        }

        out.h_acc = vs.download_metrics(rt.g, "h100 mval comp sync");
        if (canary_thr.joinable()) {
            canary_thr.join();
        }
        if (!canary_err.empty()) {
            throw std::runtime_error("probe_v71_weight_canaries (h100 multi): " + canary_err);
        }
    } catch (...) {
        out.err = std::current_exception();
        {
            const std::scoped_lock lk(q.mu);
            q.aborted = true;
        }
        q.cv.notify_all();
    }
}

void abort_all_multi_val_queues(
    const std::vector<std::unique_ptr<MultiValRankQueue>>& queues
) noexcept {
    for (const auto& qp : queues) {
        const std::scoped_lock lk(qp->mu);
        qp->aborted = true;
        qp->cv.notify_all();
    }
}

void produce_multi_val_chunks(
    H3BcV71Stream* st,
    const V71BcOptions& opt,
    const std::vector<std::unique_ptr<MultiValRankQueue>>& queues
) {
    const std::size_t world = queues.size();
    std::size_t total_seen = 0U;
    std::size_t total_probed = 0U;
    std::size_t total_g1 = 0U;
    std::size_t chunk_idx = 0U;
    while (total_seen < opt.val_decisions) {
        const std::size_t r = chunk_idx % world;
        MultiValRankQueue& q = *queues[r];
        std::size_t s_idx = 0U;
        {
            std::unique_lock lk(q.mu);
            q.cv.wait(lk, [&] {
                return q.aborted || !q.slot_busy[0] || !q.slot_busy[1];
            });
            if (q.aborted) {
                abort_all_multi_val_queues(queues);
                break;
            }
            s_idx = q.slot_busy[0] ? 1U : 0U;
        }
        H3BcChunkMeta cm{};
        const int rc = h3_bc_v71_stream_next(st, &q.h_chunks[s_idx].dst, &cm);
        if (rc < 0) {
            throw std::runtime_error(
                std::string("h3_bc_v71_stream_next (multi val): ") + h3_bc_last_error()
            );
        }
        if (rc == 0 || cm.decisions == 0U) {
            break;
        }
        const std::size_t use_n = std::min(cm.decisions, opt.val_decisions - total_seen);
        std::vector<ProbeSpan> spans = build_probe_spans(use_n, opt.val_decisions, total_probed);
        const std::size_t g1_start = total_g1;
        std::size_t span_rows = 0U;
        std::size_t sim_g1 = g1_start;
        for (const ProbeSpan& sp : spans) {
            span_rows += sp.np;
            if (sim_g1 < kG1MaxDecs) {
                const std::size_t take = std::min(sp.np, kG1MaxDecs - sim_g1);
                total_g1 += take;
                sim_g1 += sp.np;
            }
        }
        total_seen += use_n;
        total_probed += span_rows;
        q.jobs[s_idx] = MultiValChunkJob{cm, use_n, std::move(spans), g1_start};
        {
            const std::scoped_lock lk(q.mu);
            q.slot_busy[s_idx] = true;
            q.ready_slots.push_back(s_idx);
        }
        q.cv.notify_all();
        ++chunk_idx;
    }
}

void merge_multi_val_results(
    const std::vector<MultiValRankResult>& results,
    const V71ModelConfig& cfg,
    V71BcEvalResult& res
) {
    const auto dh = static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads);
    std::array<double, kernels::kBcV71MetricsFloats> merged_acc{};
    ProbeAccum
        merged_probe{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};
    for (const auto& rr : results) {
        for (std::size_t k = 0U; k + 1U < merged_acc.size(); ++k) {
            merged_acc[k] += rr.h_acc[k];
        }
        merged_acc.back() = std::max(merged_acc.back(), rr.h_acc.back());
        merge_probe_accum(merged_probe, rr.probe);
    }
    finalize_bc_eval(merged_acc, merged_probe, cfg, res);
    copy_weight_canaries(results[0].canary, res);
    if (res.decisions == 0U) {
        throw std::runtime_error(
            "run_v71_bc_validation_mjai_h100_multi_gpu produced 0 validation decisions"
        );
    }
}

}  // namespace

V71BcEvalResult run_v71_bc_validation_mjai_h100_multi_gpu(
    const H3BcManifest* manifest,
    std::span<const V71PolicyParams* const> params_per_rank,
    std::span<V71PolicyRunner* const> runners_per_rank,
    std::span<const int> device_ids,
    const V71BcOptions& opt,
    std::span<const cudaStream_t> streams
) {
    V71BcEvalResult res{};
    if (manifest == nullptr || opt.val_decisions == 0U) {
        return res;
    }
    const std::size_t world = device_ids.size();
    if (world == 0U || params_per_rank.size() != world ||
        (!runners_per_rank.empty() && runners_per_rank.size() != world) ||
        (!streams.empty() && streams.size() != world)) {
        throw std::invalid_argument("run_v71_bc_validation_mjai_h100_multi_gpu bad span sizes");
    }
    if (world == 1U) {
        const ScopedCudaDevice dev_guard(device_ids[0], "h100 multi val set dev 0");
        std::optional<V71PolicyRunner> local_run;
        V71PolicyRunner* r0 = (!runners_per_rank.empty() && runners_per_rank[0] != nullptr)
            ? runners_per_rank[0]
            : nullptr;
        if (r0 == nullptr) {
            local_run.emplace(query_device_profile().cublas_ws_bytes, false);
            r0 = &*local_run;
        }
        return bc_detail::run_v71_bc_validation_mjai_h100(
            manifest,
            *params_per_rank[0],
            *r0,
            opt,
            streams.empty() ? nullptr : streams[0]
        );
    }

    const auto t0 = Clock::now();
    const ScopedCudaDevice restore_dev;
    const std::size_t cc_cap =
        (opt.chunk_decisions > 0U && opt.chunk_decisions < 16384U) ? opt.chunk_decisions : 16384U;
    const std::size_t cc = std::min<std::size_t>(opt.val_decisions, cc_cap);
    const std::size_t ac = cc * 16U;
    const std::string assets_s = opt.assets_dir.string();
    const H3BcV71StreamOpts so = make_val_stream_opts(opt, cc, ac, assets_s);
    std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(manifest, &so));
    if (!st) {
        throw std::runtime_error(
            std::string("h3_bc_v71_stream_open (multi val): ") + h3_bc_last_error()
        );
    }

    std::vector<std::unique_ptr<MultiValRankQueue>> queues;
    queues.reserve(world);
    for (std::size_t r = 0U; r < world; ++r) {
        queues.push_back(std::make_unique<MultiValRankQueue>(cc, ac));
    }
    std::vector<MultiValRankResult> results(world);
    std::exception_ptr prod_err;
    {
        std::vector<std::jthread> workers;
        workers.reserve(world);
        for (std::size_t r = 0U; r < world; ++r) {
            cudaStream_t st_r = streams.empty() ? nullptr : streams[r];
            V71PolicyRunner* run_r = runners_per_rank.empty() ? nullptr : runners_per_rank[r];
            workers.emplace_back([&, r, st_r, run_r] {
                run_multi_val_worker(
                    r,
                    device_ids[r],
                    *params_per_rank[r],
                    run_r,
                    opt,
                    cc,
                    ac,
                    st_r,
                    *queues[r],
                    results[r]
                );
            });
        }

        try {
            produce_multi_val_chunks(st.get(), opt, queues);
        } catch (...) {
            prod_err = std::current_exception();
            abort_all_multi_val_queues(queues);
        }
        for (const auto& qp : queues) {
            const std::scoped_lock lk(qp->mu);
            qp->producer_done = true;
            qp->cv.notify_all();
        }
    }
    if (prod_err) {
        std::rethrow_exception(prod_err);
    }
    for (const auto& rr : results) {
        if (rr.err) {
            std::rethrow_exception(rr.err);
        }
    }

    merge_multi_val_results(results, params_per_rank[0]->config(), res);
    res.elapsed_ms = cli::elapsed_ms(t0, Clock::now());
    return res;
}

#else

namespace bc_detail {

V71BcEvalResult run_v71_bc_validation_mjai_h100(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
) {
    (void)manifest;
    (void)params;
    (void)runner;
    (void)opt;
    (void)stream;
    throw std::runtime_error("run_v71_bc_validation_mjai_h100 requires HYDRA3_HAS_BC_RUST=1");
}

}  // namespace bc_detail

V71BcEvalResult run_v71_bc_validation_mjai_h100_multi_gpu(
    const H3BcManifest* manifest,
    std::span<const V71PolicyParams* const> params_per_rank,
    std::span<V71PolicyRunner* const> runners_per_rank,
    std::span<const int> device_ids,
    const V71BcOptions& opt,
    std::span<const cudaStream_t> streams
) {
    (void)manifest;
    (void)params_per_rank;
    (void)runners_per_rank;
    (void)device_ids;
    (void)opt;
    (void)streams;
    throw std::runtime_error(
        "run_v71_bc_validation_mjai_h100_multi_gpu requires HYDRA3_HAS_BC_RUST=1"
    );
}

#endif

}  // namespace hydra3::v71
