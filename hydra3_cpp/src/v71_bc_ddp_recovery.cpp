#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "v71_bc_ddp_state.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

namespace {

[[nodiscard]] bool rank_applied_slot(const DdpShared& sh, int rk, std::size_t slot) noexcept {
    const auto rku = static_cast<std::size_t>(rk);
    const float gsq = sh.ranks[rku].h_gn_sq[slot]->data()[0];
    const std::uint32_t nf = sh.ranks[rku].h_nf[slot]->data()[0];
    return (nf == 0U) && std::isfinite(gsq);
}

void record_applied_step_stats(
    const DdpShared& sh,
    int stats_rank,
    std::size_t slot,
    double lr_now,
    ChunkMetrics& target_metrics
) noexcept {
    const auto rku = static_cast<std::size_t>(stats_rank);
    const double gn =
        std::sqrt(std::max(0.0, static_cast<double>(sh.ranks[rku].h_gn_sq[slot]->data()[0])));
    const auto mg = static_cast<double>(sh.opt->max_grad_norm);
    target_metrics.gn_sum += gn;
    target_metrics.gn_max = std::max(target_metrics.gn_max, gn);
    target_metrics.clipped_steps += (mg > 0.0 && gn > mg) ? 1U : 0U;
    target_metrics.last_lr = lr_now;
    ++target_metrics.steps;
    ++sh.rs->total_steps;
}

void finish_step_coordinator_slot(
    DdpShared& sh,
    const DdpStepPlan& sp,
    std::size_t slot,
    double lr_now,
    std::uint32_t retired_step,
    bool use_hl,
    bool defer_nf_bcast,
    ChunkMetrics& target_metrics,
    std::size_t& target_decs
) {
    const V71BcOptions& opt = *sh.opt;
    const RankState& r0 = sh.ranks[0];
    bool any_nf = false;
    bool any_ok = false;
    int clean_root = -1;
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        if (!rank_applied_slot(sh, static_cast<int>(rk), slot)) {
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
    target_decs += sp.step_decs;
    if (any_nf) {
        if (any_ok && clean_root >= 0) {
            if (!defer_nf_bcast) {
                broadcast_model_state(sh, clean_root, true);
                for (const RankState& r : sh.ranks) {
                    cuda_check(cudaSetDevice(r.dev_id), "ddp nf bcast sync dev");
                    cuda_check(cudaStreamSynchronize(r.train_s), "ddp nf bcast sync");
                }
                cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after nf bcast");
            }
            // `clean_root` applied `retired_step` on GPU and its weights/moments are broadcast to
            // all ranks (now, or after draining the pipelined `cur_slot`), so this step is applied
            // on the surviving model state rather than skipped.
            record_applied_step_stats(sh, clean_root, slot, lr_now, target_metrics);
            if (!defer_nf_bcast) {
                sh.ranks[0].optim->set_step(retired_step);
                save_step_snapshot_r0(sh, retired_step);
                if (opt.max_steps > 0U && retired_step >= opt.max_steps) {
                    sh.rs->hit_limit = true;
                    sh.step_dec.stop_chunk = true;
                }
            }
            return;
        }
        ++target_metrics.skips;
        ++sh.rs->total_skips;
        return;
    }

    record_applied_step_stats(sh, 0, slot, lr_now, target_metrics);
    for (std::size_t rk = 0U; rk < sh.ranks.size(); ++rk) {
        const std::size_t n_mb = sp.per_rank[rk].size();
        for (std::size_t k = 0U; k < n_mb; ++k) {
            const float* row = sh.ranks[rk].h_lring[slot]->data() + k * 10U;
            const auto bw = static_cast<double>(row[5]);
            target_metrics.ce_sum += static_cast<double>(row[0]);
            target_metrics.ent_sum += static_cast<double>(row[1]);
            target_metrics.aw_sum += static_cast<double>(row[4]);
            target_metrics.val_sum += bw * static_cast<double>(row[2]);
            target_metrics.b3_cls_sum += bw * static_cast<double>(row[3]);
            target_metrics.b1_sum += bw * static_cast<double>(row[6]);
            target_metrics.b2a_sum += bw * static_cast<double>(row[7]);
            target_metrics.b2b_sum += bw * static_cast<double>(row[8]);
            if (use_hl) {
                target_metrics.b3_hl_sum +=
                    bw * (static_cast<double>(row[9]) / static_cast<double>(opt.w_b3_hl));
            }
            target_metrics.b_sum += bw;
        }
    }
    if ((retired_step % kWeightSyncEverySteps) == 0U) {
        broadcast_model_state(sh, 0, (retired_step % kMomentSyncEverySteps) == 0U);
        cuda_check(cudaSetDevice(r0.dev_id), "ddp r0 restore dev after sync");
    }
    if (!defer_nf_bcast) {
        sh.ranks[0].optim->set_step(retired_step);
    }
    save_step_snapshot_r0(sh, retired_step);
    if (opt.max_steps > 0U && retired_step >= opt.max_steps) {
        sh.rs->hit_limit = true;
        sh.step_dec.stop_chunk = true;
    }
}

void retire_coordinator_prev_slot(
    DdpShared& sh,
    const RankState& r0,
    bool use_hl,
    bool defer_nf_bcast
) {
    const bool closes = sh.r0_pending_chunk.active;
    finish_step_coordinator_slot(
        sh,
        sh.r0_prev_sp,
        r0.pipe.prev_slot,
        r0.pipe.prev_lr,
        r0.pipe.prev_step_before + 1U,
        use_hl,
        defer_nf_bcast,
        closes ? sh.r0_pending_chunk.metrics : sh.chunk_metrics,
        closes ? sh.r0_pending_chunk.trained_decs : sh.chunk_trained_decs
    );
    if (closes) {
        const std::uint32_t chunk_opt_step = (sh.step_dec.any_nf && sh.step_dec.clean_root < 0)
            ? r0.pipe.prev_step_before
            : (r0.pipe.prev_step_before + 1U);
        finalize_chunk_r0(sh, sh.r0_pending_chunk, chunk_opt_step);
        sh.r0_pending_chunk.active = false;
    }
}

void handle_pipelined_nonfinite_recovery(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepExecCtx& sc,
    std::uint32_t prev_step_before
) {
    const DdpStepPlan& cur_sp = *sc.sp;
    const std::size_t cur_slot = sc.cur;
    // Drain the already-enqueued `cur` step before touching model state or step counters.
    cuda_check(cudaEventSynchronize(me.ev_step_done[cur_slot]->ev), "ddp nf drain cur");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_dec.clean_root >= 0) {
        // Invariant: `clean_root` had finite grads on `prev_slot` and applied step
        // `prev_step_before + 1` on GPU. Because `cur_slot` was already pipelined before retiring
        // `prev_slot`, syncing `ev_step_done[cur_slot]` means `clean_root`'s GPU weights and AdamW
        // moments are now at:
        //   - `prev_step_before + 2` (matching `clean_root`'s current `optim->step()`) when
        //     `clean_root` also had finite grads on `cur_slot`, or
        //   - `prev_step_before + 1` when `clean_root`'s GPU optimizer skipped `cur_slot`.
        // Broadcast `clean_root`'s state and align every rank's `optim->step()` to that exact step
        // so AdamW bias correction, LR schedule, and weights remain consistent across all ranks.
        const bool root_applied_cur = rank_applied_slot(sh, sh.step_dec.clean_root, cur_slot);
        const std::uint32_t aligned_step = prev_step_before + (root_applied_cur ? 2U : 1U);
        if (r_idx == 0U) {
            broadcast_model_state(sh, sh.step_dec.clean_root, true);
            for (const RankState& r : sh.ranks) {
                cuda_check(cudaSetDevice(r.dev_id), "ddp nf bcast sync dev");
                cuda_check(cudaStreamSynchronize(r.train_s), "ddp nf bcast sync");
            }
            cuda_check(cudaSetDevice(me.dev_id), "ddp r0 restore dev after nf recovery");
            sh.chunk_trained_decs += cur_sp.step_decs;
            if (root_applied_cur) {
                record_applied_step_stats(
                    sh,
                    sh.step_dec.clean_root,
                    cur_slot,
                    sc.lr_now,
                    sh.chunk_metrics
                );
                me.optim->set_step(aligned_step);
                save_step_snapshot_r0(sh, aligned_step);
            } else {
                ++sh.chunk_metrics.skips;
                ++sh.rs->total_skips;
            }
            sh.step_dec.stop_chunk = false;
            if (sh.opt->max_steps > 0U && aligned_step >= sh.opt->max_steps) {
                sh.rs->hit_limit = true;
                sh.step_dec.stop_chunk = true;
            }
        }
        sh.spin_bar->arrive_and_wait();
        if (sh.has_failed()) {
            return;
        }
        reset_rank_after_nonfinite(me, aligned_step);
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
            sc.lr_now,
            cur_effective_step,
            sc.use_hl,
            false,
            sh.chunk_metrics,
            sh.chunk_trained_decs
        );
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_dec.any_nf) {
        const std::uint32_t aligned_step =
            (sh.step_dec.clean_root >= 0) ? cur_effective_step : prev_step_before;
        reset_rank_after_nonfinite(me, aligned_step);
    } else {
        me.optim->set_step(cur_effective_step);
    }
}

}  // namespace

void rank_drain_pending_step(DdpShared& sh, std::size_t r_idx) {
    RankState& me = sh.ranks[r_idx];
    if (!me.pipe.has_prev) {
        return;
    }
    cuda_check(cudaSetDevice(me.dev_id), "v71 bc ddp drain set dev");
    cuda_check(cudaEventSynchronize(me.ev_step_done[me.pipe.prev_slot]->ev), "ddp drain prev step");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    const bool use_hl = me.mb.has_belief && (sh.opt->w_b3_hl > 0.0F);
    if (r_idx == 0U) {
        retire_coordinator_prev_slot(sh, me, use_hl, false);
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_dec.any_nf) {
        const std::uint32_t aligned_step = (sh.step_dec.clean_root >= 0)
            ? (me.pipe.prev_step_before + 1U)
            : me.pipe.prev_step_before;
        reset_rank_after_nonfinite(me, aligned_step);
    }
    me.pipe.has_prev = false;
    me.pipe.prev_closes_chunk = false;
}

PrevStepOutcome retire_prev_step_in_chunk(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepExecCtx& sc
) {
    cuda_check(cudaEventSynchronize(me.ev_step_done[me.pipe.prev_slot]->ev), "ddp sync prev step");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    if (r_idx == 0U) {
        retire_coordinator_prev_slot(sh, me, sc.use_hl, true);
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    me.pipe.prev_closes_chunk = false;
    if (sh.step_dec.any_nf) {
        handle_pipelined_nonfinite_recovery(sh, me, r_idx, sc, me.pipe.prev_step_before);
        if (sh.has_failed()) {
            return PrevStepOutcome::Failed;
        }
        me.pipe.has_prev = false;
        if (sc.is_last_step && r_idx == 0U) {
            sh.r0_closed_ov_slot = sc.cur;
        }
        return sh.step_dec.stop_chunk ? PrevStepOutcome::BreakChunk
                                      : PrevStepOutcome::ContinueNextIter;
    }
    if (sh.step_dec.stop_chunk) {
        me.pipe.has_prev = false;
        return PrevStepOutcome::BreakChunk;
    }
    return PrevStepOutcome::ContinueNormal;
}

PrevStepOutcome finalize_or_pipeline_cur_step(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepExecCtx& sc
) {
    const DdpChunkWork& w = sh.work;
    const std::uint32_t next_step_num = sc.step_before + 1U;
    const bool need_sync_now = (sc.is_last_step && w.drain_at_end) ||
        ((next_step_num % kWeightSyncEverySteps) == 0U) ||
        (sh.opt->snapshot_every_steps > 0U &&
         (next_step_num % sh.opt->snapshot_every_steps) == 0U) ||
        (sh.opt->max_steps > 0U && next_step_num >= sh.opt->max_steps);
    if (!need_sync_now) {
        me.pipe.has_prev = true;
        me.pipe.prev_closes_chunk = sc.is_last_step;
        me.pipe.prev_slot = sc.cur;
        me.pipe.prev_lr = sc.lr_now;
        me.pipe.prev_step_before = sc.step_before;
        if (r_idx == 0U) {
            sh.r0_prev_sp = *sc.sp;
            if (sc.is_last_step) {
                sh.r0_pending_chunk = PendingChunkClose{
                    true,
                    sc.cur,
                    w.cm,
                    sh.chunk_metrics,
                    sh.chunk_trained_decs,
                    w.ct0
                };
            }
        }
        return PrevStepOutcome::ContinueNormal;
    }

    cuda_check(cudaEventSynchronize(me.ev_step_done[sc.cur]->ev), "ddp sync boundary step");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    if (r_idx == 0U) {
        finish_step_coordinator_slot(
            sh,
            *sc.sp,
            sc.cur,
            sc.lr_now,
            next_step_num,
            sc.use_hl,
            false,
            sh.chunk_metrics,
            sh.chunk_trained_decs
        );
        if (sc.is_last_step) {
            sh.r0_closed_ov_slot = sc.cur;
        }
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    if (sh.step_dec.any_nf) {
        const std::uint32_t aligned_step =
            (sh.step_dec.clean_root >= 0) ? next_step_num : sc.step_before;
        reset_rank_after_nonfinite(me, aligned_step);
    }
    me.pipe.has_prev = false;
    me.pipe.prev_closes_chunk = false;
    return sh.step_dec.stop_chunk ? PrevStepOutcome::BreakChunk : PrevStepOutcome::ContinueNormal;
}

}  // namespace hydra3::v71::bc_detail

#endif
