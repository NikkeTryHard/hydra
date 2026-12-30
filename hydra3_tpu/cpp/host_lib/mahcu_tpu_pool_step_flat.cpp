#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

int MahCuTpuPool::step_and_encode_two_phase_flat_part_impl(
    int cohort,
    const i32* actions_ext,
    const u8* seat_is_minor,
    const u8* replacement_seat_is_minor,
    bool per_seat_mask,
    FlatPartBuffer& fb,
    const StepEncodeOpts& opts,
    const RawKStageSpec& stage,
    i32* comb_out,
    const u8* hero_seat_mask,
    StepStatsOut* out_stats
) {
    if (actions_ext == nullptr) {
        throw std::invalid_argument("step_and_encode: actions_ext must not be null");
    }
    const bool skip_compact = opts.skip_compact;
    const bool stop_at_kyoku = opts.stop_at_kyoku;
    const bool compute_aivat = opts.compute_aivat;

    RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
    u32* rk_base = (rk != nullptr) ? rk->flat_u32.ptr : nullptr;
    const FlatRawKLayout* rk_layout = (rk != nullptr) ? &rk->layout : nullptr;
    const std::size_t tick_base_g = (rk != nullptr)
        ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
        : 0U;

    auto& bf = bufs_[cohort];
    const int b_maj = fb.layout.b_maj;
    const int b_min = fb.layout.b_min;

    StepLaneCtx ctx{};
    ctx.cohort = cohort;
    ctx.actions_ext = actions_ext;
    ctx.hero_seat_mask = hero_seat_mask;
    ctx.opts = opts;
    ctx.do_aivat20 = enable_aivat_vr2_ && compute_aivat;
    ctx.do_aivat28 = aivat_v28_ && compute_aivat;
    ctx.do_aivat = ctx.do_aivat20 || ctx.do_aivat28;
    ctx.do_draw37 = emit_draw_cv37_;

    int n_work = 0;
    int frozen_tc = 0;
    u32 skipped_ev_trunc = 0U;
    i32* work_gids = bf.work_gids.ptr;
    const u8* dead_clr = bf.dead_cleared.ptr;
    const u8* is_term = bf.is_terminated.ptr;
    const u8* f_froz = bf.fork_frozen.ptr;
    const i32* lc_ptr = bf.legal_counts.ptr;
    for (int g = 0; g < batch_; ++g) {
        if (dead_clr[g] != 0U) {
            if (is_term[g] != 0U) {
                if (bf.event_lens.ptr[g] >= max_events_) {
                    ++skipped_ev_trunc;
                }
                if (rk_base != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    stage_single_game_into_raw_k(
                        bf,
                        rk_base,
                        *rk_layout,
                        tick_base_g + gu,
                        gu,
                        stage.skip_belief_targets
                    );
                }
                continue;
            }
            if (stop_at_kyoku && f_froz[g] != 0U) {
                frozen_tc += lc_ptr[g];
                if (bf.event_lens.ptr[g] >= max_events_) {
                    ++skipped_ev_trunc;
                }
                if (rk_base != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    stage_single_game_into_raw_k(
                        bf,
                        rk_base,
                        *rk_layout,
                        tick_base_g + gu,
                        gu,
                        stage.skip_belief_targets
                    );
                }
                continue;
            }
        }
        work_gids[n_work++] = g;
    }

    auto run_prefix_sum = [&]() noexcept -> bool {
        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            const u8* active_mask =
                (replacement_seat_is_minor != nullptr && bf.term_done.ptr[g] != 0U)
                ? replacement_seat_is_minor
                : seat_is_minor;
            u8 is_min = 0U;
            if (active_mask != nullptr) {
                if (per_seat_mask) {
                    const int seat = static_cast<int>(bf.actor_seat.ptr[g]) & 3;
                    is_min = active_mask
                        [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
                } else {
                    is_min = active_mask[g];
                }
            }
            if (is_min == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = batch_;
        fb.last_overflow = overflow;
        if (!overflow && comb_out != nullptr) {
            for (int j = 0; j < n_maj; ++j) {
                comb_out[fb.maj_gids.ptr[j]] = static_cast<i32>(j);
            }
            for (int j = 0; j < n_min; ++j) {
                comb_out[fb.min_gids.ptr[j]] = static_cast<i32>(b_maj + j);
            }
        }
        return overflow;
    };

    if (n_work == 0) {
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.step_stats_ext_u32.ptr, 0, kStepStatsExtCount * sizeof(u32));
        bf.step_stats_ext_u32.ptr[kStepStatEvTrunc] = skipped_ev_trunc;
        if (out_stats != nullptr) {
            out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
        }
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = frozen_tc;
            bf.overflow_count = 0;
        }
        if (!run_prefix_sum()) {
            pack_flat_part_payload(bf, fb, fb.last_n_maj, fb.last_n_min);
        }
        return bf.actual_tc;
    }

    const int work_chunk_p1 =
        (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);
    const int n_chunks_p1 = (n_work + work_chunk_p1 - 1) / work_chunk_p1;
    const int est_pack_chunks = std::max(1, (b_maj + b_min + 3) / 4);
    const int n_thr = std::clamp(std::max(n_chunks_p1, est_pack_chunks), 1, pool_.num_threads());

    alignas(64) std::atomic<int> p1_next{0};
    alignas(64) std::atomic<int> p1_arrived{0};
    alignas(64) std::atomic<int> p2_go{0};  // 0: wait, 1: run Phase 2, -1: skip/abort
    alignas(64) std::atomic<int> p2_next{0};
    alignas(64) std::atomic<bool> p1_aborted{false};

    std::atomic<u32> sum_stats[kStepStatsExtCount];
    for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
        sum_stats[i].store(0U, std::memory_order_relaxed);
    }
    if (skipped_ev_trunc != 0U) {
        sum_stats[kStepStatEvTrunc].store(skipped_ev_trunc, std::memory_order_relaxed);
    }
    std::atomic<int> total_tc{frozen_tc};

    std::mutex err_mu;
    std::exception_ptr saved_exc = nullptr;
    int p2_n_maj = 0;
    int p2_n_min = 0;
    int p2_work_maj = 0;
    int p2_total_work = 0;
    int p2_chunk = 4;

    pool_.parallel_run_all(n_thr, [&](int tid, int active_thr) {
        u32 loc_stats[kStepStatsExtCount] = {};
        int chunk_tc = 0;
        try {
            while (true) {
                const int lo = p1_next.fetch_add(work_chunk_p1, std::memory_order_relaxed);
                if (lo >= n_work) {
                    break;
                }
                const int hi = std::min(lo + work_chunk_p1, n_work);
                for (int idx = lo; idx < hi; ++idx) {
                    const int g = work_gids[idx];
                    step_one_lane_impl(ctx, g, loc_stats, chunk_tc);
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++loc_stats[kStepStatEvTrunc];
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            stage.skip_belief_targets
                        );
                    }
                }
            }
            for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                if (loc_stats[i] != 0U) {
                    sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
                }
            }
            if (chunk_tc != 0) {
                total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
            }
        } catch (...) {
            p1_next.store(n_work, std::memory_order_relaxed);
            {
                const std::lock_guard<std::mutex> lock(err_mu);
                if (!saved_exc) {
                    saved_exc = std::current_exception();
                }
            }
            p1_aborted.store(true, std::memory_order_release);
        }

        // Guarantee EVERY active thread arrives before tid == 0 releases Phase 2.
        p1_arrived.fetch_add(1, std::memory_order_acq_rel);

        int go = 0;
        if (tid == 0) {
            int spin = 0;
            while (p1_arrived.load(std::memory_order_acquire) < active_thr) {
                WorkPool::spin_pause();
                if ((++spin & 4095) == 0) {
                    std::this_thread::yield();
                }
            }
            if (p1_aborted.load(std::memory_order_acquire)) {
                p2_go.store(-1, std::memory_order_release);
                return;
            }
            try {
                for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                    bf.step_stats_ext_u32.ptr[i] = sum_stats[i].load(std::memory_order_relaxed);
                }
                for (int i = 0; i < 10; ++i) {
                    bf.step_stats_u32.ptr[i] = bf.step_stats_ext_u32.ptr[i];
                }
                if (out_stats != nullptr) {
                    out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
                }
                if (!skip_compact) {
                    compact_descriptors(cohort);
                } else {
                    bf.actual_tc = total_tc.load(std::memory_order_relaxed);
                    bf.overflow_count = 0;
                }

                const bool overflow = run_prefix_sum();
                if (!overflow) {
                    const int n_maj = fb.last_n_maj;
                    const int n_min = fb.last_n_min;
                    for (int j = n_maj; j < b_maj; ++j) {
                        fb.maj_gids.ptr[j] = batch_;
                    }
                    for (int j = n_min; j < b_min; ++j) {
                        fb.min_gids.ptr[j] = batch_;
                    }
                    u32* flat = fb.flat_u32.ptr;
                    if (flat != nullptr) {
                        p2_n_maj = n_maj;
                        p2_n_min = n_min;
                        p2_work_maj = std::max(n_maj, fb.dirty_maj);
                        const int p2_work_min = std::max(n_min, fb.dirty_min);
                        p2_total_work = p2_work_maj + p2_work_min;
                        p2_chunk = mem_copy_chunk(p2_total_work);

                        // Pad tail metadata once on thread 0 (zero NaN on unused slots).
                        u32* meta = flat + fb.layout.meta_i32.start;
                        u32* maj_el = meta;
                        u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
                        u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
                        u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);
                        for (int j = n_maj; j < b_maj; ++j) {
                            maj_el[static_cast<std::size_t>(j)] = 0U;
                            maj_lc[static_cast<std::size_t>(j)] = 1U;
                        }
                        for (int j = n_min; j < b_min; ++j) {
                            min_el[static_cast<std::size_t>(j)] = 0U;
                            min_lc[static_cast<std::size_t>(j)] = 1U;
                        }
                        fb.dirty_maj = n_maj;
                        fb.dirty_min = n_min;
                        go = (p2_total_work > 0) ? 1 : -1;
                    } else {
                        fb.dirty_maj = 0;
                        fb.dirty_min = 0;
                        go = -1;
                    }
                } else {
                    go = -1;
                }
                p2_go.store(go, std::memory_order_release);
            } catch (...) {
                {
                    const std::lock_guard<std::mutex> lock(err_mu);
                    if (!saved_exc) {
                        saved_exc = std::current_exception();
                    }
                }
                p2_go.store(-1, std::memory_order_release);
                return;
            }
        } else {
            int spin = 0;
            while ((go = p2_go.load(std::memory_order_acquire)) == 0) {
                WorkPool::spin_pause();
                if ((++spin & 4095) == 0) {
                    std::this_thread::yield();
                }
            }
        }

        if (go <= 0) {
            return;
        }

        // Phase 2: same awake workers pack L2/L3-hot CohortBuffers into fb.flat_u32!
        while (true) {
            const int lo = p2_next.fetch_add(p2_chunk, std::memory_order_relaxed);
            if (lo >= p2_total_work) {
                break;
            }
            const int hi = std::min(lo + p2_chunk, p2_total_work);
            pack_flat_part_slot_range_no_stage(bf, fb, p2_n_maj, p2_n_min, p2_work_maj, lo, hi);
        }
    });

    if (saved_exc) {
        std::rethrow_exception(saved_exc);
    }
    return bf.actual_tc;
}

}  // namespace hydra3::tpu_host
