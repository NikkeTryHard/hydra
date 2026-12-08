#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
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

constexpr std::uint32_t kWeightSyncEverySteps = 128U;
constexpr std::uint32_t kMomentSyncEverySteps = 512U;

[[nodiscard]] bool all_ranks_nonempty(const DdpStepPlan& sp) noexcept {
    if (sp.per_rank.empty()) {
        return false;
    }
    for (const auto& mbs : sp.per_rank) {
        if (mbs.empty()) {
            return false;
        }
    }
    return true;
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

    const kernels::BcV71GatherViews gv{
        mb.perm + sl.pos, gpu.tok, gpu.act, gpu.off, gpu.lc,  gpu.ch,     gpu.st4,
        gpu.aw,           gpu.b1,  gpu.b2a, gpu.b2b, gpu.b3d, gpu.b3c,    mb.tok,
        mb.desc,          mb.off,  mb.lc,   mb.ch,   mb.st4,  mb.aw,      mb.b1,
        mb.b2a,           mb.b2b,  mb.b3d,  mb.b3c,  mb.meta, mb.meta + 1
    };
    kernels::launch_v71_bc_gather_minibatch(
        {sl.batch, static_cast<int>(kTokElemsV71), cand_cap},
        gv,
        s
    );

    const bool use_crit = rs_dev.crit_compact_enabled && (sl.crit_batch_cap > 0) &&
        (rs_dev.d_crit_idx != nullptr) && (rs_dev.h_crit_idx[sh.work.cur_slot] != nullptr);
    if (use_crit) {
        const std::uint16_t* const h_crit =
            rs_dev.h_crit_idx[sh.work.cur_slot]->data() + sl.crit_idx_off;
        cp_async(
            rs_dev.d_crit_idx,
            h_crit,
            static_cast<std::size_t>(sl.crit_batch_cap) * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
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
    const V71BcGraphMicroArgs ga{
        rs_dev.params,
        rs_dev.trainer.get(),
        rs_dev.tws.get(),
        rs_dev.optim,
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
        sl.batch,
        sl.total_cands,
        cand_cap,
        mb.has_belief,
        accum == 0,
        opt.value_coef,
        ls,
        opt.w_b1,
        opt.w_b2a,
        opt.w_b2b,
        opt.w_b3_hl,
        opt.w_b3_cls,
        opt.detach_critic_enc,
        use_crit ? rs_dev.d_crit_idx : nullptr,
        use_crit ? sl.crit_active_count : 0,
        use_crit ? sl.crit_batch_cap : 0,
    };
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

void finish_step_coordinator_slot(
    DdpShared& sh,
    const DdpStepPlan& sp,
    std::size_t slot,
    double lr_now,
    std::uint32_t retired_step,
    bool use_hl,
    bool defer_nf_bcast
) {
    const V71BcOptions& opt = *sh.opt;
    const RankState& r0 = sh.ranks[0];
    bool any_nf = false;
    bool any_ok = false;
    int clean_root = -1;
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        const float gsq = sh.ranks[rk].h_gn_sq[slot]->data()[0];
        const std::uint32_t nf = sh.ranks[rk].h_nf[slot]->data()[0];
        if ((nf != 0U) || !std::isfinite(gsq)) {
            any_nf = true;
        } else {
            any_ok = true;
            if (clean_root < 0) {
                clean_root = static_cast<int>(rk);
            }
        }
    }
    sh.step_dec.any_nf = any_nf;
    sh.step_dec.stop_chunk = false;
    sh.step_dec.clean_root = any_ok ? clean_root : -1;
    sh.chunk_trained_decs += sp.step_decs;
    if (any_nf) {
        if (!defer_nf_bcast && any_ok && clean_root >= 0) {
            broadcast_model_state(sh, clean_root, true);
            cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after nf bcast");
        }
        ++sh.chunk_metrics.skips;
        ++sh.rs->total_skips;
        return;
    }

    const double gn = std::sqrt(std::max(0.0, static_cast<double>(r0.h_gn_sq[slot]->data()[0])));
    const auto mg = static_cast<double>(opt.max_grad_norm);
    sh.chunk_metrics.gn_sum += gn;
    sh.chunk_metrics.gn_max = std::max(sh.chunk_metrics.gn_max, gn);
    sh.chunk_metrics.clipped_steps += (mg > 0.0 && gn > mg) ? 1U : 0U;
    sh.chunk_metrics.last_lr = lr_now;
    ++sh.chunk_metrics.steps;
    ++sh.rs->total_steps;
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        const std::size_t n_mb = sp.per_rank[rk].size();
        for (std::size_t k = 0U; k < n_mb; ++k) {
            const float* row = sh.ranks[rk].h_lring[slot]->data() + k * 10U;
            const auto bw = static_cast<double>(row[5]);
            sh.chunk_metrics.ce_sum += static_cast<double>(row[0]);
            sh.chunk_metrics.ent_sum += static_cast<double>(row[1]);
            sh.chunk_metrics.aw_sum += static_cast<double>(row[4]);
            sh.chunk_metrics.val_sum += bw * static_cast<double>(row[2]);
            sh.chunk_metrics.b3_cls_sum += bw * static_cast<double>(row[3]);
            sh.chunk_metrics.b1_sum += bw * static_cast<double>(row[6]);
            sh.chunk_metrics.b2a_sum += bw * static_cast<double>(row[7]);
            sh.chunk_metrics.b2b_sum += bw * static_cast<double>(row[8]);
            if (use_hl) {
                sh.chunk_metrics.b3_hl_sum +=
                    bw * (static_cast<double>(row[9]) / static_cast<double>(opt.w_b3_hl));
            }
            sh.chunk_metrics.b_sum += bw;
        }
    }
    if ((retired_step % kWeightSyncEverySteps) == 0U) {
        broadcast_model_state(sh, 0, (retired_step % kMomentSyncEverySteps) == 0U);
        cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after sync");
    }
    save_step_snapshot_r0(sh, retired_step);
    if (opt.max_steps > 0U && retired_step >= opt.max_steps) {
        sh.rs->hit_limit = true;
        sh.step_dec.stop_chunk = true;
    }
}

void handle_pipelined_nonfinite_recovery(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepPlan& cur_sp,
    std::size_t cur_slot,
    double cur_lr,
    std::uint32_t prev_step_before,
    bool use_hl
) {
    // Drain the already-enqueued `cur` step before touching model state or step counters.
    cuda_check(cudaEventSynchronize(me.ev_step_done[cur_slot]->ev), "ddp nf drain cur");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_dec.clean_root >= 0) {
        if (r_idx == 0U) {
            broadcast_model_state(sh, sh.step_dec.clean_root, true);
            for (const RankState& r : sh.ranks) {
                cuda_check(cudaSetDevice(r.dev_id), "ddp nf bcast sync dev");
                cuda_check(cudaStreamSynchronize(r.train_s), "ddp nf bcast sync");
            }
            cuda_check(cudaSetDevice(me.dev_id), "ddp r0 restore dev after nf recovery");
            sh.chunk_trained_decs += cur_sp.step_decs;
            ++sh.chunk_metrics.skips;
            ++sh.rs->total_skips;
            sh.step_dec.stop_chunk = false;
        }
        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        reset_rank_after_nonfinite(me, prev_step_before);
        return;
    }

    // All ranks saw non-finite grads on `prev_slot` -> GPU skipped `prev_slot` updates and
    // executed `cur_slot` on the clean pre-`prev_slot` weights. Retire `cur_slot` cleanly.
    const std::uint32_t cur_effective_step = prev_step_before + 1U;
    if (r_idx == 0U) {
        finish_step_coordinator_slot(
            sh,
            cur_sp,
            cur_slot,
            cur_lr,
            cur_effective_step,
            use_hl,
            false
        );
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_dec.any_nf) {
        reset_rank_after_nonfinite(me, prev_step_before);
    } else {
        me.optim->set_step(cur_effective_step);
    }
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

    bool has_prev = false;
    bool ov_synced = false;
    std::size_t prev_slot = 0U;
    std::size_t prev_step_idx = 0U;
    double prev_lr = 0.0;
    std::uint32_t prev_step_before = 0U;

    for (std::size_t si = 0U; si < w.steps.size(); ++si) {
        const DdpStepPlan& sp = w.steps[si];
        const std::size_t cur = si & 1U;
        const bool is_last_step = (si + 1U) == w.steps.size();
        const std::uint32_t step_before = me.optim->step();
        const double lr_now = compute_v71_lr(sh.rs->lr_cfg, step_before + 1U);
        const auto& my_mbs = sp.per_rank[r_idx];
        const bool use_split = can_split && all_ranks_nonempty(sp);

        if (my_mbs.empty()) {
            me.optim->zero_grad(s);
        } else {
            std::array<cudaEvent_t, 5U> stage_evs{};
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
            cp_async(me.h_ov->data(), me.mb.meta + 1, 4U, cudaMemcpyDeviceToHost, s);
            if (sh.async_h2d_ring) {
                cuda_check(
                    cudaEventRecord(me.ev_chunk_done[w.cur_slot]->ev, s),
                    "ddp rec chunk done"
                );
            }
        }
        cuda_check(cudaEventRecord(me.ev_step_done[cur]->ev, s), "ddp rec step_done");

        // Retire previous step while the GPUs execute step `si` (zero GPU drain bubble).
        if (has_prev) {
            cuda_check(cudaEventSynchronize(me.ev_step_done[prev_slot]->ev), "ddp sync prev step");
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (r_idx == 0U) {
                finish_step_coordinator_slot(
                    sh,
                    w.steps[prev_step_idx],
                    prev_slot,
                    prev_lr,
                    prev_step_before + 1U,
                    use_hl,
                    true
                );
            }
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (sh.step_dec.any_nf) {
                handle_pipelined_nonfinite_recovery(
                    sh,
                    me,
                    r_idx,
                    sp,
                    cur,
                    lr_now,
                    prev_step_before,
                    use_hl
                );
                if (sh.has_failed()) {
                    return;
                }
                has_prev = false;
                ov_synced = is_last_step;
                if (sh.step_dec.stop_chunk) {
                    break;
                }
                continue;
            }
            if (sh.step_dec.stop_chunk) {
                break;
            }
        }

        const std::uint32_t next_step_num = step_before + 1U;
        const bool need_sync_now = is_last_step ||
            ((next_step_num % kWeightSyncEverySteps) == 0U) ||
            (sh.opt->snapshot_every_steps > 0U &&
             (next_step_num % sh.opt->snapshot_every_steps) == 0U) ||
            (sh.opt->max_steps > 0U && next_step_num >= sh.opt->max_steps);
        if (need_sync_now) {
            cuda_check(cudaEventSynchronize(me.ev_step_done[cur]->ev), "ddp sync boundary step");
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (r_idx == 0U) {
                finish_step_coordinator_slot(sh, sp, cur, lr_now, next_step_num, use_hl, false);
            }
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (sh.step_dec.any_nf) {
                reset_rank_after_nonfinite(me, step_before);
            }
            has_prev = false;
            ov_synced = is_last_step;
            if (sh.step_dec.stop_chunk) {
                break;
            }
        } else {
            has_prev = true;
            prev_slot = cur;
            prev_step_idx = si;
            prev_lr = lr_now;
            prev_step_before = step_before;
        }
    }

    if (!ov_synced) {
        if (sh.async_h2d_ring) {
            cuda_check(cudaEventRecord(me.ev_chunk_done[w.cur_slot]->ev, s), "ddp rec chunk done");
        }
        cp_async(me.h_ov->data(), me.mb.meta + 1, 4U, cudaMemcpyDeviceToHost, s);
        cuda_check(cudaStreamSynchronize(s), "v71 bc ddp chunk ov sync");
        sh.spin_bar->arrive_and_wait();
    }
}

void worker_rank_main(DdpShared& sh, std::size_t r_idx, const V71ModelConfig& cfg) {
    SpinBarrierDropGuard drop_guard(*sh.spin_bar);
    try {
        sh.ranks[r_idx].init(
            static_cast<int>(r_idx),
            sh.devs[r_idx],
            cfg,
            *sh.opt,
            *sh.dev_prof,
            sh.async_h2d_ring,
            sh.sharded_h2d,
            sh.cand_cap,
            sh.rank_chunk_decs,
            sh.act_cap,
            nullptr,
            nullptr
        );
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
            rank_execute_chunk(sh, r_idx);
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
    const std::string assets_s = opt.assets_dir.string();
    const std::string grp_s = opt.grp_weights_path.string();
    const std::string pw_s = opt.player_weights_path.string();
    const auto cstr = [](const std::string& x) noexcept {
        return x.empty() ? nullptr : x.c_str();
    };

    for (std::size_t ep = rs.cursor.epoch; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        H3BcV71StreamOpts so{};
        so.chunk_decisions = sh.chunk_decs;
        so.max_action_rows = sh.act_cap;
        so.num_workers = opt.num_workers;
        so.start_game = (rs.chunks_this_run == 0U) ? opt.start_game : 0U;
        so.start_decision = (rs.chunks_this_run == 0U) ? opt.start_decision : 0U;
        so.has_shuffle_seed = 1;
        so.shuffle_seed = derive_seed(opt.seed, "bc_v71/epoch", static_cast<std::uint64_t>(ep));
        so.reservoir_decisions = opt.reservoir_decisions;
        so.augment_mode = opt.augment_mode;
        so.grp_lambda_mc = opt.grp_lambda_mc;
        so.assets_dir_or_null = cstr(assets_s);
        so.grp_weights_path_or_null = cstr(grp_s);
        so.player_weights_path_or_null = cstr(pw_s);
        so.actor_weight_min = opt.actor_weight_min;
        so.actor_weight_max = opt.actor_weight_max;
        so.critic_subsample_kyoku = opt.critic_subsample_kyoku ? 1 : 0;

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
                prepare_chunk_slot(sh, cur, rs.cursor.chunk_idx, cur_cm, false, sh.async_h2d_ring);
            sh.h2d_pending[cur] = up0;
            cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after prep0");
        }

        while (cur_rc > 0 && cur_cm.decisions > 0U && !rs.hit_limit) {
            const auto ct0 = Clock::now();
            const std::size_t nxt = 1U - cur;
            const bool want_nxt =
                (opt.max_chunks == 0U || (rs.chunks_this_run + 1U) < opt.max_chunks);
            DdpPrefetchOutcome nxt_out{};
            std::jthread pf;
            if (want_nxt) {
                if (sh.async_h2d_ring && sh.h2d_pending[nxt]) {
                    for (const RankState& r : sh.ranks) {
                        cuda_check(cudaSetDevice(r.dev_id), "ddp wait h2d nxt dev");
                        cuda_check(cudaEventSynchronize(r.ev_h2d_done[nxt]->ev), "ddp wait h2d");
                    }
                    sh.h2d_pending[nxt] = false;
                }
                if (!sh.sharded_h2d && sh.async_h2d_ring && sh.gpu_pending[nxt]) {
                    for (const RankState& r : sh.ranks) {
                        cuda_check(cudaSetDevice(r.dev_id), "ddp wait chunk nxt dev");
                        cuda_check(
                            cudaEventSynchronize(r.ev_chunk_done[nxt]->ev),
                            "ddp wait chunk nxt perm"
                        );
                    }
                }
                cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev before pf");
                const bool wait_gpu = sh.async_h2d_ring && sh.gpu_pending[nxt];
                const std::size_t nxt_chunk_idx = rs.cursor.chunk_idx + 1U;
                pf = std::jthread([&, nxt, nxt_chunk_idx, wait_gpu] {
                    run_prefetch_all_ranks(st.get(), sh, nxt, nxt_chunk_idx, wait_gpu, nxt_out);
                });
            }

            sh.work.stop = false;
            sh.work.cur_slot = cur;
            sh.work.n_dec = cur_cm.decisions;
            sh.work.cm = cur_cm;
            sh.work.need_upload_cur = !sh.async_h2d_ring || !sh.h2d_pending[cur];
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
            if (sh.async_h2d_ring) {
                sh.gpu_pending[cur] = true;
            }
            if (pf.joinable()) {
                pf.join();
            }
            if (nxt_out.uploaded) {
                sh.h2d_pending[nxt] = true;
            }

            std::uint32_t total_ov = 0U;
            for (const RankState& r : sh.ranks) {
                total_ov += r.h_ov->data()[0];
            }
            sh.chunk_metrics.overflows = total_ov;
            sh.chunk_metrics.games_skipped = cur_cm.games_skipped;
            rs.total_overflows += total_ov;
            if (total_ov > 0U) {
                std::println(
                    stderr,
                    "WARN: v7.1 BC DDP chunk {} overflows={} cap={}",
                    rs.cursor.chunk_idx + 1U,
                    total_ov,
                    sh.cand_cap
                );
                (void)std::fflush(stderr);
            }

            ++rs.cursor.chunk_idx;
            ++rs.chunks_this_run;
            rs.cursor.decisions_seen += static_cast<std::uint64_t>(sh.chunk_trained_decs);
            rs.cursor.next_game_cursor = cur_cm.next_game_cursor;
            rs.cursor.next_decision_offset = cur_cm.next_decision_offset;
            const double ms = cli::elapsed_ms(ct0, Clock::now());
            print_bc_chunk_json(
                rs,
                sh.chunk_metrics,
                sh.ranks[0].optim->step(),
                sh.chunk_trained_decs,
                ms
            );

            if (opt.max_chunks > 0U && rs.chunks_this_run >= opt.max_chunks) {
                rs.hit_limit = true;
            }
            if (nxt_out.cuda_err) {
                throw std::runtime_error("v71 bc ddp async h2d: " + nxt_out.err);
            }
            if (!rs.hit_limit && want_nxt && nxt_out.rc < 0) {
                throw std::runtime_error("h3_bc_v71_stream_next: " + nxt_out.err);
            }
            if (sh.has_val && opt.eval_every_chunks > 0U &&
                (rs.cursor.chunk_idx % opt.eval_every_chunks) == 0U) {
                run_and_record_eval_r0(sh);
            }
            if (opt.save_every_chunks > 0U && (rs.cursor.chunk_idx % opt.save_every_chunks) == 0U) {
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
    sh.rank_chunk_decs = sh.sharded_h2d
        ? std::min(
              sh.chunk_decs,
              (sh.chunk_decs + world - 1U) / world + static_cast<std::size_t>(opt.minibatch)
          )
        : sh.chunk_decs;
    sh.stage_plan = make_v71_ddp_stage_plan(rank0_params);
    sh.ranks.resize(world);
    sh.spin_bar = std::make_unique<SpinBarrier>(static_cast<std::uint32_t>(world));

    sh.h_chunks[0] = std::make_unique<V71PinnedChunk>(sh.chunk_decs, sh.act_cap);
    sh.h_chunks[1] = std::make_unique<V71PinnedChunk>(sh.chunk_decs, sh.act_cap);
    sh.h_perm[0] = std::make_unique<PinnedBuffer<std::uint32_t>>(sh.chunk_decs);
    sh.h_perm[1] = std::make_unique<PinnedBuffer<std::uint32_t>>(sh.chunk_decs);

    const int nccl_max_ctas = prof.is_h100 ? 2 : 0;
    sh.coll.init(device_ids, {}, nccl_max_ctas);
    print_ddp_init_json(sh.coll);

    std::vector<std::jthread> workers;
    workers.reserve(world - 1U);
    for (std::size_t r = 1U; r < world; ++r) {
        workers.emplace_back(worker_rank_main, std::ref(sh), r, cfg);
    }

    {
        SpinBarrierDropGuard drop_guard(*sh.spin_bar);
        try {
            sh.ranks[0].init(
                0,
                device_ids[0],
                cfg,
                opt,
                prof,
                sh.async_h2d_ring,
                sh.sharded_h2d,
                sh.cand_cap,
                sh.rank_chunk_decs,
                sh.act_cap,
                &rank0_params,
                &rank0_optim
            );
            sh.spin_bar->arrive_and_wait();
            if (!sh.has_failed()) {
                sh.train_streams.resize(world);
                sh.nccl_streams.resize(world);
                sh.grad_ptrs.resize(world);
                sh.f32_ptrs.resize(world);
                sh.bf16_ptrs.resize(world);
                sh.m_ptrs.resize(world);
                sh.v_ptrs.resize(world);
                for (std::size_t r = 0U; r < world; ++r) {
                    sh.train_streams[r] = sh.ranks[r].train_s;
                    sh.nccl_streams[r] = sh.ranks[r].nccl_s;
                    sh.grad_ptrs[r] = sh.ranks[r].optim->grad_base();
                    sh.f32_ptrs[r] = sh.ranks[r].params->f32_base();
                    sh.bf16_ptrs[r] = sh.ranks[r].params->bf16_base();
                    sh.m_ptrs[r] = sh.ranks[r].optim->m_base();
                    sh.v_ptrs[r] = sh.ranks[r].optim->v_base();
                    if (r > 0U) {
                        sh.ranks[r].optim->set_step(rank0_optim.step());
                    }
                }
                broadcast_model_state(sh, 0, true);
                for (std::size_t r = 0U; r < world; ++r) {
                    cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp init bcast dev");
                    cuda_check(cudaStreamSynchronize(sh.ranks[r].train_s), "ddp init bcast sync");
                }
                cuda_check(cudaSetDevice(device_ids[0]), "ddp r0 restore dev");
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
