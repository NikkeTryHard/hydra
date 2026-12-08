#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr std::uint32_t kWeightSyncEverySteps = 2048U;
constexpr std::uint32_t kMomentSyncEverySteps = 4096U;

[[nodiscard]] bool same_gpu_arch(int dev_a, int dev_b) noexcept {
    int maj_a = 0;
    int min_a = 0;
    int sm_a = 0;
    int maj_b = 0;
    int min_b = 0;
    int sm_b = 0;
    const bool ok =
        (cudaDeviceGetAttribute(&maj_a, cudaDevAttrComputeCapabilityMajor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_a, cudaDevAttrComputeCapabilityMinor, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_a, cudaDevAttrMultiProcessorCount, dev_a) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&maj_b, cudaDevAttrComputeCapabilityMajor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&min_b, cudaDevAttrComputeCapabilityMinor, dev_b) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&sm_b, cudaDevAttrMultiProcessorCount, dev_b) == cudaSuccess);
    if (!ok) {
        (void)cudaGetLastError();
        return false;
    }
    return (maj_a == maj_b) && (min_a == min_b) && (sm_a == sm_b);
}

void prewarm_and_broadcast_cublas_plans(
    DdpShared& sh,
    std::size_t cur_slot,
    const H3BcChunkMeta& cur_cm
) {
    if (sh.ranks.empty() || sh.prep[cur_slot].steps.empty() ||
        sh.prep[cur_slot].steps[0].per_rank.empty() ||
        sh.prep[cur_slot].steps[0].per_rank[0].empty()) {
        return;
    }
    RankState& r0 = sh.ranks[0];
    const MicroSlice& sl = sh.prep[cur_slot].steps[0].per_rank[0][0];
    if (sl.batch <= 0 || r0.trainer == nullptr || r0.tws == nullptr || r0.params == nullptr ||
        r0.optim == nullptr) {
        return;
    }

    const V71BcOptions& opt = *sh.opt;
    const V71PolicyParams& params = *r0.params;
    const V71ModelConfig& cfg = params.config();
    cuda_check(cudaSetDevice(r0.dev_id), "ddp prewarm set dev");
    cudaStream_t s = r0.train_s;

    const std::size_t g_idx = sh.async_h2d_ring ? cur_slot : 0U;
    const GpuChunkSlot& gpu = r0.g_chunks[g_idx];
    if (!sh.async_h2d_ring || !sh.h2d_pending[cur_slot]) {
        gpu.upload_async(sh.h_chunks[cur_slot]->dst, cur_cm, s);
    } else {
        cuda_check(cudaStreamWaitEvent(s, r0.ev_h2d_done[cur_slot]->ev, 0U), "ddp prewarm h2d");
    }
    if (!sh.sharded_h2d) {
        cp_async(
            r0.mb.perm,
            sh.h_perm[cur_slot]->data(),
            cur_cm.decisions * 4U,
            cudaMemcpyHostToDevice,
            s
        );
    }
    cuda_check(
        cudaMemsetAsync(r0.mb.meta, 0, 2U * sizeof(std::uint32_t), s),
        "ddp prewarm zero meta"
    );

    const MbGpuBufs& mb = r0.mb;
    const kernels::BcV71GatherViews gv{
        mb.perm + sl.pos, gpu.tok, gpu.act, gpu.off, gpu.lc,  gpu.ch,     gpu.st4,
        gpu.aw,           gpu.b1,  gpu.b2a, gpu.b2b, gpu.b3d, gpu.b3c,    mb.tok,
        mb.desc,          mb.off,  mb.lc,   mb.ch,   mb.st4,  mb.aw,      mb.b1,
        mb.b2a,           mb.b2b,  mb.b3d,  mb.b3c,  mb.meta, mb.meta + 1
    };
    kernels::launch_v71_bc_gather_minibatch(
        {sl.batch, static_cast<int>(kTokElemsV71), sh.cand_cap},
        gv,
        s
    );

    const auto w_sz = static_cast<std::size_t>(cfg.width);
    const auto mc_sz = static_cast<std::size_t>(std::max(r0.tws->max_cands, 0));
    const std::array<std::pair<void*, std::size_t>, 4U> sc_bufs{{
        {r0.tws->edit_in, mc_sz * 6U * w_sz * sizeof(float)},
        {r0.tws->desc_in, mc_sz * 4U * w_sz * sizeof(float)},
        {r0.tws->edit_in_bf16, mc_sz * 6U * w_sz * sizeof(__nv_bfloat16)},
        {r0.tws->desc_in_bf16, mc_sz * 4U * w_sz * sizeof(__nv_bfloat16)},
    }};
    for (const auto& [ptr, bytes] : sc_bufs) {
        if (ptr != nullptr && bytes > 0U) {
            cuda_check(cudaMemsetAsync(ptr, 0, bytes, s), "ddp prewarm zero scorer");
        }
    }

    std::vector<int> crit_caps;
    crit_caps.push_back(0);
    if (r0.crit_compact_enabled && r0.d_crit_idx != nullptr && r0.tws->crit_compact_cap > 0) {
        constexpr std::array<int, 3U> kCritBuckets{64, 128, 256};
        for (const int cb : kCritBuckets) {
            if (cb < sl.batch && cb <= r0.tws->crit_compact_cap) {
                crit_caps.push_back(cb);
            }
        }
        std::vector<std::uint16_t> h_dummy_crit(
            static_cast<std::size_t>(r0.tws->crit_compact_cap),
            0xFFFFU
        );
        if (!h_dummy_crit.empty()) {
            h_dummy_crit.front() = 0U;
        }
        cp_async(
            r0.d_crit_idx,
            h_dummy_crit.data(),
            h_dummy_crit.size() * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice,
            s
        );
        cuda_check(cudaStreamSynchronize(s), "ddp prewarm dummy crit sync");
    }

    const int max_c = std::min(sh.cand_cap, r0.tws->max_cands);
    const auto b64 = static_cast<std::int64_t>(sl.batch);
    const auto cap64 = static_cast<std::int64_t>(std::max(max_c, 0));
    std::vector<int> cand_caps;
    constexpr std::array<int, 4U> kCandMults{8, 10, 12, 16};
    for (const int mult : kCandMults) {
        const int c = static_cast<int>(std::min<std::int64_t>(b64 * mult, cap64));
        if (c > 0 && std::ranges::find(cand_caps, c) == cand_caps.end()) {
            cand_caps.push_back(c);
        }
    }
    if (cand_caps.empty()) {
        cand_caps.push_back(std::max(max_c, 0));
    }

    const bool eff_belief = mb.has_belief && !cfg.is_priv_critic && cfg.enable_belief_heads;
    const bool use_b12 = eff_belief && (opt.w_b1 > 0.0F || opt.w_b2a > 0.0F || opt.w_b2b > 0.0F);
    const bool use_hl = eff_belief && (opt.w_b3_hl > 0.0F) && (mb.b3d != nullptr);
    const bool use_b3c = eff_belief && (opt.w_b3_cls > 0.0F) && (mb.b3c != nullptr);

    const std::size_t min_passes = (opt.grad_accum > 1) ? 2U : 1U;
    const std::size_t n_passes = std::max({cand_caps.size(), crit_caps.size(), min_passes});
    for (std::size_t pi = 0U; pi < n_passes; ++pi) {
        const int c_cap = cand_caps[std::min(pi, cand_caps.size() - 1U)];
        const int tc = std::min(sl.total_cands, c_cap);
        const int crit_cap = crit_caps[std::min(pi, crit_caps.size() - 1U)];
        const bool use_crit = (crit_cap > 0) && (r0.d_crit_idx != nullptr);
        const V71ForwardInputs fi{
            mb.tok,
            mb.desc,
            mb.off,
            mb.lc,
            nullptr,
            sl.batch,
            tc,
            c_cap,
            false,
            use_b12,
            use_hl || use_b3c,
            use_crit ? r0.d_crit_idx : nullptr,
            use_crit ? 1 : 0,
            use_crit ? crit_cap : 0,
        };
        const V71BackwardGrads bg{
            mb.d_logits,
            (opt.value_coef > 0.0F) ? mb.d_val4 : nullptr,
            nullptr,
            (eff_belief && opt.w_b1 > 0.0F) ? mb.d_b1 : nullptr,
            (eff_belief && opt.w_b2a > 0.0F) ? mb.d_b2a : nullptr,
            (eff_belief && opt.w_b2b > 0.0F) ? mb.d_b2b : nullptr,
            use_hl ? mb.d_b3_hl : nullptr,
            use_b3c ? mb.d_b3_cls : nullptr,
            opt.detach_critic_enc,
            pi == 0U,
        };
        r0.trainer->forward(params, *r0.tws, fi, s);
        const bool has_enc = r0.trainer->backward_heads(params, *r0.tws, *r0.optim, fi, bg, s);
        const bool need_enc = has_enc && (pi == 0U || (pi == 1U && opt.grad_accum > 1));
        if (need_enc) {
            r0.trainer->backward_encoder_range(
                params,
                *r0.tws,
                *r0.optim,
                fi,
                V71EncBwdRange{-1, 0, true, true},
                s
            );
        } else {
            r0.tws->h100_dw_overwrite_active = false;
        }
    }

    r0.tws->d_enc_h_prezeroed = false;
    r0.tws->h100_dw_overwrite_active = false;
    r0.optim->zero_grad(s);
    cuda_check(
        cudaMemsetAsync(r0.mb.meta, 0, 2U * sizeof(std::uint32_t), s),
        "ddp prewarm clr meta"
    );
    if (r0.graph_h100 != nullptr) {
        r0.graph_h100->reset_scorer_zeroed();
    } else if (r0.graph_g4 != nullptr) {
        r0.graph_g4->reset_scorer_zeroed();
    }
    cuda_check(cudaStreamSynchronize(s), "ddp prewarm r0 sync");
    if (r0.trainer->aux_stream() != nullptr) {
        cuda_check(cudaStreamSynchronize(r0.trainer->aux_stream()), "ddp prewarm r0 aux sync");
    }

    for (std::size_t r = 1U; r < sh.ranks.size(); ++r) {
        if (!same_gpu_arch(r0.dev_id, sh.ranks[r].dev_id)) {
            continue;
        }
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp copy plan set dev");
        sh.ranks[r].trainer->cublas().copy_plan_cache_from(r0.trainer->cublas());
        if (sh.ranks[r].trainer->aux_cublas() != nullptr && r0.trainer->aux_cublas() != nullptr) {
            sh.ranks[r].trainer->aux_cublas()->copy_plan_cache_from(*r0.trainer->aux_cublas());
        }
    }
    cuda_check(cudaSetDevice(r0.dev_id), "ddp prewarm restore r0 dev");
}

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

void finalize_chunk_r0(
    DdpShared& sh,
    ChunkMetrics& metrics,
    const H3BcChunkMeta& cm,
    std::size_t trained_decs,
    std::size_t ov_slot,
    std::uint32_t opt_step,
    Clock::time_point ct0
) {
    BcRunState& rs = *sh.rs;
    std::uint32_t total_ov = 0U;
    for (const RankState& r : sh.ranks) {
        total_ov += r.h_ov[ov_slot]->data()[0];
    }
    metrics.overflows = total_ov;
    metrics.games_skipped = cm.games_skipped;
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
    rs.cursor.decisions_seen += static_cast<std::uint64_t>(trained_decs);
    rs.cursor.next_game_cursor = cm.next_game_cursor;
    rs.cursor.next_decision_offset = cm.next_decision_offset;
    const double ms = cli::elapsed_ms(ct0, Clock::now());
    print_bc_chunk_json(rs, metrics, opt_step, trained_decs, ms);
    if (sh.opt->max_chunks > 0U && rs.chunks_this_run >= sh.opt->max_chunks) {
        rs.hit_limit = true;
    }
}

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
                    cur_lr,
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
            cur_lr,
            cur_effective_step,
            use_hl,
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
        const bool closes = sh.r0_pending_chunk.active;
        finish_step_coordinator_slot(
            sh,
            sh.r0_prev_sp,
            me.pipe.prev_slot,
            me.pipe.prev_lr,
            me.pipe.prev_step_before + 1U,
            use_hl,
            false,
            closes ? sh.r0_pending_chunk.metrics : sh.chunk_metrics,
            closes ? sh.r0_pending_chunk.trained_decs : sh.chunk_trained_decs
        );
        if (closes) {
            const std::uint32_t chunk_opt_step = (sh.step_dec.any_nf && sh.step_dec.clean_root < 0)
                ? me.pipe.prev_step_before
                : (me.pipe.prev_step_before + 1U);
            finalize_chunk_r0(
                sh,
                sh.r0_pending_chunk.metrics,
                sh.r0_pending_chunk.cm,
                sh.r0_pending_chunk.trained_decs,
                sh.r0_pending_chunk.ov_slot,
                chunk_opt_step,
                sh.r0_pending_chunk.ct0
            );
            sh.r0_pending_chunk.active = false;
        }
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

enum class PrevStepOutcome : std::uint8_t {
    ContinueNormal = 0,
    ContinueNextIter = 1,
    BreakChunk = 2,
    Failed = 3,
};

[[nodiscard]] PrevStepOutcome retire_prev_step_in_chunk(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepPlan& sp,
    std::size_t cur,
    double lr_now,
    bool is_last_step,
    bool use_hl
) {
    cuda_check(cudaEventSynchronize(me.ev_step_done[me.pipe.prev_slot]->ev), "ddp sync prev step");
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    if (r_idx == 0U) {
        const bool closes = sh.r0_pending_chunk.active;
        finish_step_coordinator_slot(
            sh,
            sh.r0_prev_sp,
            me.pipe.prev_slot,
            me.pipe.prev_lr,
            me.pipe.prev_step_before + 1U,
            use_hl,
            true,
            closes ? sh.r0_pending_chunk.metrics : sh.chunk_metrics,
            closes ? sh.r0_pending_chunk.trained_decs : sh.chunk_trained_decs
        );
        if (closes) {
            const std::uint32_t chunk_opt_step = (sh.step_dec.any_nf && sh.step_dec.clean_root < 0)
                ? me.pipe.prev_step_before
                : (me.pipe.prev_step_before + 1U);
            finalize_chunk_r0(
                sh,
                sh.r0_pending_chunk.metrics,
                sh.r0_pending_chunk.cm,
                sh.r0_pending_chunk.trained_decs,
                sh.r0_pending_chunk.ov_slot,
                chunk_opt_step,
                sh.r0_pending_chunk.ct0
            );
            sh.r0_pending_chunk.active = false;
        }
    }
    sh.spin_bar->arrive_and_wait();
    if (sh.has_failed()) {
        return PrevStepOutcome::Failed;
    }
    me.pipe.prev_closes_chunk = false;
    if (sh.step_dec.any_nf) {
        handle_pipelined_nonfinite_recovery(
            sh,
            me,
            r_idx,
            sp,
            cur,
            lr_now,
            me.pipe.prev_step_before,
            use_hl
        );
        if (sh.has_failed()) {
            return PrevStepOutcome::Failed;
        }
        me.pipe.has_prev = false;
        if (is_last_step && r_idx == 0U) {
            sh.r0_closed_ov_slot = cur;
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
        if (me.pipe.has_prev) {
            const PrevStepOutcome out =
                retire_prev_step_in_chunk(sh, me, r_idx, sp, cur, lr_now, is_last_step, use_hl);
            if (out == PrevStepOutcome::Failed) {
                return;
            }
            if (out == PrevStepOutcome::BreakChunk) {
                break;
            }
            if (out == PrevStepOutcome::ContinueNextIter) {
                continue;
            }
        }

        const std::uint32_t next_step_num = step_before + 1U;
        const bool need_sync_now = (is_last_step && w.drain_at_end) ||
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
                finish_step_coordinator_slot(
                    sh,
                    sp,
                    cur,
                    lr_now,
                    next_step_num,
                    use_hl,
                    false,
                    sh.chunk_metrics,
                    sh.chunk_trained_decs
                );
                if (is_last_step) {
                    sh.r0_closed_ov_slot = cur;
                }
            }
            sh.spin_bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (sh.step_dec.any_nf) {
                const std::uint32_t aligned_step =
                    (sh.step_dec.clean_root >= 0) ? next_step_num : step_before;
                reset_rank_after_nonfinite(me, aligned_step);
            }
            me.pipe.has_prev = false;
            me.pipe.prev_closes_chunk = false;
            if (sh.step_dec.stop_chunk) {
                break;
            }
        } else {
            me.pipe.has_prev = true;
            me.pipe.prev_closes_chunk = is_last_step;
            me.pipe.prev_slot = cur;
            me.pipe.prev_lr = lr_now;
            me.pipe.prev_step_before = step_before;
            if (r_idx == 0U) {
                sh.r0_prev_sp = sp;
                if (is_last_step) {
                    sh.r0_pending_chunk = PendingChunkClose{
                        true,
                        cur,
                        w.cm,
                        sh.chunk_metrics,
                        sh.chunk_trained_decs,
                        w.ct0
                    };
                }
            }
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
    const std::string assets_s = opt.assets_dir.string();
    const std::string grp_s = opt.grp_weights_path.string();
    const std::string pw_s = opt.player_weights_path.string();
    const auto cstr = [](const std::string& x) noexcept {
        return x.empty() ? nullptr : x.c_str();
    };

    bool cublas_plans_warmed = false;
    std::size_t dispatched_chunk_idx = rs.cursor.chunk_idx;
    std::size_t dispatched_chunks_this_run = rs.chunks_this_run;

    const std::size_t start_ep = rs.cursor.epoch;
    for (std::size_t ep = start_ep; std::cmp_less(ep, opt.epochs) && !rs.hit_limit; ++ep) {
        rs.cursor.epoch = ep;
        const bool is_resume_ep = (ep == start_ep);
        H3BcV71StreamOpts so{};
        so.chunk_decisions = sh.chunk_decs;
        so.max_action_rows = sh.act_cap;
        so.num_workers = opt.num_workers;
        so.start_game = is_resume_ep ? opt.start_game : 0U;
        so.start_decision = is_resume_ep ? opt.start_decision : 0U;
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
            const std::size_t next_completed_chunk_idx = dispatched_chunk_idx + 1U;
            const std::size_t next_completed_chunks_run = dispatched_chunks_this_run + 1U;
            const bool need_eval_after = sh.has_val && opt.eval_every_chunks > 0U &&
                ((next_completed_chunk_idx % opt.eval_every_chunks) == 0U);
            const bool need_save_after = opt.save_every_chunks > 0U &&
                ((next_completed_chunk_idx % opt.save_every_chunks) == 0U);
            const bool hit_max_chunks_after =
                opt.max_chunks > 0U && next_completed_chunks_run >= opt.max_chunks;
            const bool want_nxt = !hit_max_chunks_after;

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
                const std::size_t nxt_chunk_idx = dispatched_chunk_idx + 1U;
                pf = std::jthread([&, nxt, nxt_chunk_idx, wait_gpu] {
                    run_prefetch_all_ranks(st.get(), sh, nxt, nxt_chunk_idx, wait_gpu, nxt_out);
                });
            }

            sh.work.stop = false;
            sh.work.drain_only = false;
            sh.work.drain_at_end =
                !sh.async_h2d_ring || need_eval_after || need_save_after || hit_max_chunks_after;
            sh.work.cur_slot = cur;
            sh.work.n_dec = cur_cm.decisions;
            sh.work.cm = cur_cm;
            sh.work.ct0 = ct0;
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
                finalize_chunk_r0(
                    sh,
                    sh.chunk_metrics,
                    cur_cm,
                    sh.chunk_trained_decs,
                    sh.r0_closed_ov_slot,
                    sh.ranks[0].optim->step(),
                    ct0
                );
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

    const auto parse_env_int = [](const char* name, int lo, int hi, int fallback) noexcept -> int {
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
    };
    const int nccl_max_ctas = prof.is_h100 ? ((world >= 4U) ? 2 : 4) : 0;
    const int eff_nccl_ctas = parse_env_int("HYDRA3_NCCL_CTAS", 0, 32, nccl_max_ctas);
    const int default_reserve_sms = (prof.is_h100 && eff_nccl_ctas > 0) ? eff_nccl_ctas : 0;
    const int reserve_sms =
        parse_env_int("HYDRA3_H100_DDP_RESERVE_SMS", 0, 32, default_reserve_sms);
    const ScopedH100DdpReservedSms ddp_sm_reserve_guard(reserve_sms);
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
                sh.m_ptrs.resize(world);
                sh.v_ptrs.resize(world);
                for (std::size_t r = 0U; r < world; ++r) {
                    sh.train_streams[r] = sh.ranks[r].train_s;
                    sh.nccl_streams[r] = sh.ranks[r].nccl_s;
                    sh.grad_ptrs[r] = sh.ranks[r].optim->grad_base();
                    sh.f32_ptrs[r] = sh.ranks[r].params->f32_base();
                    sh.m_ptrs[r] = sh.ranks[r].optim->m_base();
                    sh.v_ptrs[r] = sh.ranks[r].optim->v_base();
                    if (r > 0U) {
                        sh.ranks[r].optim->set_step(rank0_optim.step());
                    }
                    cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp init aux dev");
                    sh.ranks[r].trainer->ensure_aux_ready();
                }
                cuda_check(cudaSetDevice(device_ids[0]), "ddp r0 restore dev before bcast");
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
