#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"
#include "v71_bc_ddp_state.hpp"

namespace hydra3::v71 {

namespace detail {
void run_v71_bc_microbatch_eager(const V71BcGraphMicroArgs& args, cudaStream_t s);
}  // namespace detail

#ifdef HYDRA3_HAS_BC_RUST

namespace bc_detail {

namespace {

using cli::Clock;
using cli::PinnedBuffer;

[[nodiscard]] bool all_ranks_nonempty(const DdpStepPlan& sp) noexcept {
    return !sp.per_rank.empty() && std::ranges::all_of(sp.per_rank, [](const auto& mbs) noexcept {
        return !mbs.empty();
    });
}

void run_rank_microbatch(
    RankState& rs_dev,
    const DdpShared& sh,
    const GpuChunkSlot& gpu,
    const MicroSlice& sl,
    int accum,
    std::size_t slot,
    const cudaEvent_t* split_evs
) {
    const V71BcOptions& opt = *sh.opt;
    const MbGpuBufs& mb = rs_dev.mb;
    const int cand_cap = sh.cand_cap;
    cudaStream_t s = rs_dev.train_s;

    const kernels::BcV71GatherViews gv = make_bc_gather_views(mb, gpu, sl.pos);
    kernels::launch_v71_bc_gather_minibatch(
        {sl.batch, static_cast<int>(kTokElemsV71), cand_cap},
        gv,
        s
    );

    const std::size_t g_idx = sh.async_h2d_ring ? sh.work.cur_slot : 0U;
    const bool use_crit = rs_dev.crit_compact_enabled && (sl.crit_batch_cap > 0) &&
        (rs_dev.d_crit_idx != nullptr) && (rs_dev.d_chunk_crit_idx[g_idx] != nullptr);
    if (use_crit) {
        const std::uint16_t* const d_crit_src = rs_dev.d_chunk_crit_idx[g_idx] + sl.crit_idx_off;
        cp_async(
            rs_dev.d_crit_idx,
            d_crit_src,
            static_cast<std::size_t>(sl.crit_batch_cap) * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice,
            s
        );
    }

    const float ls = compute_v71_label_smoothing(
        opt.label_smoothing,
        opt.label_smoothing_end,
        rs_dev.optim->step() + 1U,
        opt.warmup_steps,
        opt.stable_steps,
        sh.rs->lr_cfg.total_steps
    );
    const V71BcGraphMicroArgs ga = make_bc_graph_micro_args(
        rs_dev.params,
        rs_dev.trainer.get(),
        rs_dev.tws.get(),
        rs_dev.optim,
        mb,
        opt,
        {sl.batch,
         sl.total_cands,
         cand_cap,
         ls,
         accum == 0,
         use_crit ? rs_dev.d_crit_idx : nullptr,
         use_crit ? sl.crit_active_count : 0,
         use_crit ? sl.crit_batch_cap : 0}
    );
    if (split_evs != nullptr && rs_dev.graph_h100 != nullptr) {
        rs_dev.graph_h100->run_microbatch_split(ga, sh.stage_plan, split_evs, s);
    } else if (rs_dev.graph_h100 != nullptr) {
        rs_dev.graph_h100->run_microbatch(ga, s);
    } else if (rs_dev.graph_g4 != nullptr) {
        rs_dev.graph_g4->run_microbatch(ga, s);
    } else {
        detail::run_v71_bc_microbatch_eager(ga, s);
    }
    float* ldst = rs_dev.h_lring[slot]->data() + static_cast<std::size_t>(accum) * 10U;
    cp_async(ldst, mb.d_losses, 40U, cudaMemcpyDeviceToHost, s);
}

void rank_execute_chunk(DdpShared& sh, std::size_t r_idx) {
    RankState& me = sh.ranks[r_idx];
    const DdpChunkWork& w = sh.work;
    const std::size_t g_idx = sh.async_h2d_ring ? w.cur_slot : 0U;
    const GpuChunkSlot& gpu = me.g_chunks[g_idx];
    cudaStream_t s = me.train_s;
    cuda_check(cudaSetDevice(me.dev_id), "v71 bc ddp chunk set dev");

    if (w.need_upload_cur) {
        gpu.upload_async(sh.h_chunks[w.cur_slot]->dst, w.cm, s);
        if (me.crit_compact_enabled && me.crit_idx_used[w.cur_slot] > 0U &&
            me.d_chunk_crit_idx[g_idx] != nullptr && me.h_crit_idx[w.cur_slot] != nullptr) {
            cp_async(
                me.d_chunk_crit_idx[g_idx],
                me.h_crit_idx[w.cur_slot]->data(),
                me.crit_idx_used[w.cur_slot] * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice,
                s
            );
        }
    } else if (sh.async_h2d_ring) {
        cuda_check(cudaStreamWaitEvent(s, me.ev_h2d_done[w.cur_slot]->ev, 0U), "ddp wait h2d");
    }
    if (!sh.sharded_h2d) {
        cp_async(
            me.mb.perm,
            sh.h_perm[w.cur_slot]->data(),
            w.n_dec * 4U,
            cudaMemcpyHostToDevice,
            s
        );
    }
    cuda_check(cudaMemsetAsync(me.mb.meta + 1, 0, sizeof(std::uint32_t), s), "ddp zero ov");

    V71OptimConfig local_opt = sh.rs->opt_cfg;
    const bool use_hl = me.mb.has_belief && (sh.opt->w_b3_hl > 0.0F);
    const bool can_split = (me.graph_h100 != nullptr) && (sh.stage_plan.num_stages > 1);
    bool ov_enqueued = false;

    for (std::size_t si = 0U; si < w.steps.size(); ++si) {
        const DdpStepPlan& sp = w.steps[si];
        const std::size_t cur = me.pipe.next_slot;
        me.pipe.next_slot ^= 1U;
        const bool is_last_step = (si + 1U) == w.steps.size();
        const std::uint32_t step_before = me.optim->step();
        const double lr_now = compute_v71_lr(sh.rs->lr_cfg, step_before + 1U);
        const auto& my_mbs = sp.per_rank[r_idx];
        const bool use_split = can_split && all_ranks_nonempty(sp);

        if (my_mbs.empty()) {
            me.optim->zero_grad(s);
        } else {
            std::array<cudaEvent_t, kMaxDdpSplitStages> stage_evs{};
            if (use_split) {
                for (int k = 0; k < sh.stage_plan.num_stages; ++k) {
                    const auto ku = static_cast<std::size_t>(k);
                    stage_evs[ku] = me.ev_stage[cur][ku]->ev;
                }
            }
            const std::size_t last_a = my_mbs.size() - 1U;
            for (std::size_t a = 0U; a < my_mbs.size(); ++a) {
                const cudaEvent_t* evs = (use_split && a == last_a) ? stage_evs.data() : nullptr;
                run_rank_microbatch(me, sh, gpu, my_mbs[a], static_cast<int>(a), cur, evs);
            }
        }

        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (r_idx == 0U) {
            enqueue_overlapped_allreduce_all_ranks(sh, cur, use_split);
        }

        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        if (use_split) {
            cuda_check(cudaStreamWaitEvent(s, me.ev_ar_done[cur]->ev, 0U), "ddp wait ar_done");
        }
        local_opt.grad_scale =
            (sp.total_mbs > 1) ? (1.0F / static_cast<float>(sp.total_mbs)) : 1.0F;
        local_opt.lr_enc = static_cast<float>(lr_now);
        local_opt.lr_scorer = static_cast<float>(lr_now);
        local_opt.lr_critic =
            static_cast<float>(lr_now * static_cast<double>(sh.opt->critic_lr_scale));
        me.trainer->optimizer_step(*me.params, *me.optim, local_opt, nullptr, s);

        cp_async(me.h_gn_sq[cur]->data(), me.optim->grad_norm_sq(), 4U, cudaMemcpyDeviceToHost, s);
        cp_async(me.h_nf[cur]->data(), me.optim->nonfinite_flag(), 4U, cudaMemcpyDeviceToHost, s);
        if (is_last_step) {
            cp_async(me.h_ov[cur]->data(), me.mb.meta + 1, 4U, cudaMemcpyDeviceToHost, s);
            if (sh.async_h2d_ring) {
                cuda_check(
                    cudaEventRecord(me.ev_chunk_done[w.cur_slot]->ev, s),
                    "ddp rec chunk done"
                );
            }
            ov_enqueued = true;
        }
        cuda_check(cudaEventRecord(me.ev_step_done[cur]->ev, s), "ddp rec step_done");

        // Retire previous step (including cross-chunk final step) while GPUs execute step `si`.
        const DdpStepExecCtx sc{&sp, cur, step_before, lr_now, is_last_step, use_hl};
        if (me.pipe.has_prev) {
            const PrevStepOutcome prev_out = retire_prev_step_in_chunk(sh, me, r_idx, sc);
            if (prev_out == PrevStepOutcome::Failed) {
                return;
            }
            if (prev_out == PrevStepOutcome::BreakChunk) {
                break;
            }
            if (prev_out == PrevStepOutcome::ContinueNextIter) {
                continue;
            }
        }

        const PrevStepOutcome cur_out = finalize_or_pipeline_cur_step(sh, me, r_idx, sc);
        if (cur_out == PrevStepOutcome::Failed) {
            return;
        }
        if (cur_out == PrevStepOutcome::BreakChunk) {
            break;
        }
    }

    if (!ov_enqueued) {
        if (sh.async_h2d_ring) {
            cuda_check(cudaEventRecord(me.ev_chunk_done[w.cur_slot]->ev, s), "ddp rec chunk done");
        }
        cp_async(me.h_ov[0]->data(), me.mb.meta + 1, 4U, cudaMemcpyDeviceToHost, s);
        cuda_check(cudaStreamSynchronize(s), "v71 bc ddp chunk ov sync");
        if (r_idx == 0U) {
            sh.r0_closed_ov_slot = 0U;
        }
        sh.spin_bar->arrive_and_wait();
    }
}

void worker_rank_main(DdpShared& sh, std::size_t r_idx, const V71ModelConfig& cfg) {
    SpinBarrierDropGuard drop_guard(*sh.spin_bar);
    try {
        sh.ranks[r_idx].init(sh, static_cast<int>(r_idx), cfg, nullptr, nullptr);
        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        for (;;) {
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed() || sh.work.stop) {
                break;
            }
            if (sh.work.drain_only) {
                rank_drain_pending_step(sh, r_idx);
            } else {
                rank_execute_chunk(sh, r_idx);
            }
            if (sh.has_failed()) {
                break;
            }
        }
        drop_guard.disarm();
    } catch (...) {
        sh.record_exception(std::current_exception());
    }
}

void run_rank0_epochs(DdpShared& sh) {
    const V71BcOptions& opt = *sh.opt;
    BcRunState& rs = *sh.rs;
    const BcStreamStrings stream_strs(opt);

    bool cublas_plans_warmed = false;
    std::size_t dispatched_chunk_idx = rs.cursor.chunk_idx;
    std::size_t dispatched_chunks_this_run = rs.chunks_this_run;

    const std::size_t start_ep = rs.cursor.epoch;
    for (std::size_t ep = start_ep; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        const H3BcV71StreamOpts so = make_bc_v71_stream_opts(
            opt,
            stream_strs,
            sh.chunk_decs,
            sh.act_cap,
            ep,
            ep == start_ep
        );
        std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(sh.manifest, &so));
        if (!st) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_open: ") + h3_bc_last_error());
        }
        std::size_t cur = 0U;
        H3BcChunkMeta cur_cm{};
        int cur_rc = h3_bc_v71_stream_next(st.get(), &sh.h_chunks[cur]->dst, &cur_cm);
        if (cur_rc < 0) {
            throw std::runtime_error(std::string("h3_bc_v71_stream_next: ") + h3_bc_last_error());
        }
        sh.h2d_pending = {false, false};
        sh.gpu_pending = {false, false};
        if (cur_rc > 0 && cur_cm.decisions > 0U) {
            const bool up0 =
                prepare_chunk_slot(sh, cur, dispatched_chunk_idx, cur_cm, false, sh.async_h2d_ring);
            sh.h2d_pending[cur] = up0;
            if (!cublas_plans_warmed) {
                prewarm_and_broadcast_cublas_plans(sh, cur, cur_cm);
                cublas_plans_warmed = true;
            }
            cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after prep0");
        }

        while (cur_rc > 0 && cur_cm.decisions > 0U && !rs.hit_limit) {
            const auto ct0 = Clock::now();
            const std::size_t nxt = 1U - cur;
            const std::size_t next_cid = dispatched_chunk_idx + 1U;
            const bool need_eval_after = sh.has_val && opt.eval_every_chunks > 0U &&
                ((next_cid % opt.eval_every_chunks) == 0U);
            const bool need_save_after =
                opt.save_every_chunks > 0U && ((next_cid % opt.save_every_chunks) == 0U);
            const bool hit_max_chunks_after =
                opt.max_chunks > 0U && (dispatched_chunks_this_run + 1U) >= opt.max_chunks;
            const bool want_nxt = !hit_max_chunks_after;

            DdpPrefetchOutcome nxt_out{};
            std::jthread pf;
            if (want_nxt) {
                wait_prefetch_slot_ready_r0(sh, nxt);
                const bool wait_gpu = sh.async_h2d_ring && sh.gpu_pending[nxt];
                pf = std::jthread([&, nxt, next_cid, wait_gpu] {
                    run_prefetch_all_ranks(st.get(), sh, nxt, next_cid, wait_gpu, nxt_out);
                });
            }

            sh.work = DdpChunkWork{
                false,
                false,
                !sh.async_h2d_ring || need_eval_after || need_save_after || hit_max_chunks_after,
                !sh.async_h2d_ring || !sh.h2d_pending[cur],
                cur,
                cur_cm.decisions,
                cur_cm,
                {},
                ct0,
            };
            sh.work.steps.swap(sh.prep[cur].steps);
            sh.prep[cur].ready = false;
            sh.chunk_metrics = ChunkMetrics{};
            sh.chunk_trained_decs = 0U;

            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            rank_execute_chunk(sh, 0U);
            if (sh.has_failed()) {
                return;
            }
            ++dispatched_chunk_idx;
            ++dispatched_chunks_this_run;
            if (sh.async_h2d_ring) {
                sh.gpu_pending[cur] = true;
            }
            if (pf.joinable()) {
                pf.join();
            }
            if (nxt_out.uploaded) {
                sh.h2d_pending[nxt] = true;
            }

            const bool have_next_chunk = !rs.hit_limit && !nxt_out.cuda_err && want_nxt &&
                (nxt_out.rc > 0) && (nxt_out.cm.decisions > 0U);
            if (sh.ranks[0].pipe.has_prev && !have_next_chunk) {
                // EOF, epoch end, limit hit, or prefetch error: drain final in-flight step now.
                sh.work.stop = false;
                sh.work.drain_only = true;
                sh.spin_bar->arrive_and_wait();
                if (sh.has_failed()) {
                    return;
                }
                rank_drain_pending_step(sh, 0U);
                if (sh.has_failed()) {
                    return;
                }
            } else if (!sh.r0_pending_chunk.active) {
                PendingChunkClose done{
                    true,
                    sh.r0_closed_ov_slot,
                    cur_cm,
                    sh.chunk_metrics,
                    sh.chunk_trained_decs,
                    ct0
                };
                finalize_chunk_r0(sh, done, sh.ranks[0].optim->step());
            }

            if (nxt_out.cuda_err) {
                throw std::runtime_error("v71 bc ddp async h2d: " + nxt_out.err);
            }
            if (!rs.hit_limit && want_nxt && nxt_out.rc < 0) {
                throw std::runtime_error("h3_bc_v71_stream_next: " + nxt_out.err);
            }
            if (need_eval_after) {
                run_and_record_eval_r0(sh);
            }
            if (need_save_after) {
                save_ckpt_r0(sh, opt.out_path, true);
            }
            cur = nxt;
            cur_cm = nxt_out.cm;
            cur_rc = nxt_out.rc;
        }
        if (sh.async_h2d_ring) {
            for (const RankState& r : sh.ranks) {
                cuda_check(cudaSetDevice(r.dev_id), "ddp epoch h2d sync dev");
                cuda_check(cudaStreamSynchronize(r.h2d_s), "ddp epoch h2d sync");
            }
            cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp epoch restore dev");
        }
        if (!rs.hit_limit) {
            rs.cursor.epoch = ep + 1U;
            rs.cursor.next_game_cursor = 0U;
            rs.cursor.next_decision_offset = 0U;
        }
    }
}

}  // namespace

void run_bc_v71_ddp(
    const V71BcOptions& opt,
    const H3BcManifest* manifest,
    V71PolicyParams& rank0_params,
    V71OptimState& rank0_optim,
    V71PolicyRunner& rank0_runner,
    BcRunState& rs,
    const std::vector<int>& device_ids,
    bool has_val
) {
    if (device_ids.size() < 2U) {
        throw std::invalid_argument("run_bc_v71_ddp requires >= 2 devices");
    }
    const DeviceProfile& prof = query_device_profile();
    const V71ModelConfig& cfg = rank0_params.config();
    const std::size_t world = device_ids.size();

    DdpShared sh{};
    sh.opt = &opt;
    sh.manifest = manifest;
    sh.r0_runner = &rank0_runner;
    sh.rs = &rs;
    sh.dev_prof = &prof;
    sh.devs = device_ids;
    sh.cand_cap = std::max(opt.minibatch * 16, 4096);
    sh.chunk_decs = opt.chunk_decisions;
    sh.act_cap = sh.chunk_decs * 16U;
    sh.has_val = has_val;
    sh.async_h2d_ring = prof.is_g4 && (prof.total_vram_bytes >= (std::size_t{32U} << 30U));
    sh.sharded_h2d = sh.async_h2d_ring && prof.is_h100;
    const std::size_t shard_decs =
        (sh.chunk_decs + world - 1U) / world + static_cast<std::size_t>(opt.minibatch);
    sh.rank_chunk_decs = sh.sharded_h2d ? std::min(sh.chunk_decs, shard_decs) : sh.chunk_decs;
    sh.stage_plan = make_v71_ddp_stage_plan(rank0_params);
    sh.ranks.resize(world);
    sh.spin_bar = std::make_unique<SpinBarrier>(static_cast<std::uint32_t>(world));

    for (std::size_t s = 0U; s < 2U; ++s) {
        sh.h_chunks[s] = std::make_unique<V71PinnedChunk>(sh.chunk_decs, sh.act_cap);
        sh.h_perm[s] = std::make_unique<PinnedBuffer<std::uint32_t>>(sh.chunk_decs);
    }

    const int nccl_max_ctas = prof.is_h100 ? ((world >= 4U) ? 2 : 4) : 0;
    const int eff_nccl_ctas = parse_env_int_clamped("HYDRA3_NCCL_CTAS", 0, 32, nccl_max_ctas);
    sh.coll.init(device_ids, {}, nccl_max_ctas);
    const int default_reserve_sms =
        (prof.is_h100 && sh.coll.uses_nccl() && eff_nccl_ctas > 0) ? eff_nccl_ctas : 0;
    const int reserve_sms =
        parse_env_int_clamped("HYDRA3_H100_DDP_RESERVE_SMS", 0, 32, default_reserve_sms);
    const ScopedH100DdpReservedSms ddp_sm_reserve_guard(reserve_sms);
    print_ddp_init_json(sh.coll);

    std::vector<std::jthread> workers;
    workers.reserve(world - 1U);
    for (std::size_t r = 1U; r < world; ++r) {
        workers.emplace_back(worker_rank_main, std::ref(sh), r, cfg);
    }

    {
        SpinBarrierDropGuard drop_guard(*sh.spin_bar);
        try {
            sh.ranks[0].init(sh, 0, cfg, &rank0_params, &rank0_optim);
            sh.spin_bar->arrive_and_wait();
            if (!sh.has_failed()) {
                init_ddp_shared_streams_and_bcast(sh, rank0_optim.step());
                sh.spin_bar->arrive_and_wait();
            }
            if (!sh.has_failed()) {
                run_rank0_epochs(sh);
            }
            if (!sh.has_failed()) {
                sh.work.stop = true;
                sh.spin_bar->arrive_and_wait();
                drop_guard.disarm();
            }
        } catch (...) {
            sh.record_exception(std::current_exception());
        }
    }

    workers.clear();
    for (std::size_t r = 0U; r < world; ++r) {
        sh.ranks[r].teardown();
    }
    (void)cudaSetDevice(device_ids[0]);

    if (sh.first_err != nullptr) {
        std::rethrow_exception(sh.first_err);
    }
}

}  // namespace bc_detail

#endif

}  // namespace hydra3::v71
