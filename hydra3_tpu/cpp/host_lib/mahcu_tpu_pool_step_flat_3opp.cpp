#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

int MahCuTpuPool::step_and_encode_two_phase_flat_part4_impl(
    int cohort,
    FlatPart4Buffer& fb,
    const StepPack3OppArgs& args,
    std::array<i32, 3>& out_b_slots,
    int& out_n_strag
) {
    if (args.actions_ext == nullptr) {
        throw std::invalid_argument("step_encode_and_pack_flat_3opp: actions_ext must not be null");
    }
    if (args.seat_opp_slot == nullptr) {
        throw std::invalid_argument(
            "step_encode_and_pack_flat_3opp: seat_opp_slot must not be null"
        );
    }
    const bool skip_compact = args.step_opts.skip_compact;
    const bool stop_at_kyoku = args.step_opts.stop_at_kyoku;
    const bool compute_aivat = args.step_opts.compute_aivat;

    RawKFlatBuffer* rk = (args.stage.buf_slot >= 0) ? prepare_raw_k_slot(args.stage) : nullptr;
    u32* rk_base = (rk != nullptr) ? rk->flat_u32.ptr : nullptr;
    const FlatRawKLayout* rk_layout = (rk != nullptr) ? &rk->layout : nullptr;
    const std::size_t tick_base_g = (rk != nullptr)
        ? static_cast<std::size_t>(args.stage.tick_in_k) * static_cast<std::size_t>(batch_)
        : 0U;

    auto& bf = bufs_[cohort];
    const int b_caps[4] = {fb.layout.b[0], fb.layout.b[1], fb.layout.b[2], fb.layout.b[3]};

    StepLaneCtx ctx{};
    ctx.cohort = cohort;
    ctx.actions_ext = args.actions_ext;
    ctx.hero_seat_mask = args.hero_seat_mask;
    ctx.opts = args.step_opts;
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
                        args.stage.skip_belief_targets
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
                        args.stage.skip_belief_targets
                    );
                }
                continue;
            }
        }
        work_gids[n_work++] = g;
    }

    constexpr int kStackBatchCap = 1024;
    i32 stack_seat_slot[kStackBatchCap];
    std::vector<i32> heap_seat_slot;
    i32* seat_slot_tmp = stack_seat_slot;
    if (batch_ > kStackBatchCap) {
        heap_seat_slot.resize(static_cast<std::size_t>(batch_));
        seat_slot_tmp = heap_seat_slot.data();
    }

    auto run_prefix_sum_4 = [&]() -> bool {
        struct OppSlotCount {
            i32 sk = 0;
            int cnt = 0;
        };
        constexpr int kStackDistinctCap = 32;
        OppSlotCount stack_slots[kStackDistinctCap];
        std::vector<OppSlotCount> heap_slots;
        int n_distinct = 0;

        for (int g = 0; g < batch_; ++g) {
            const i32* active_slots =
                (args.replacement_seat_opp_slot != nullptr && bf.term_done.ptr[g] != 0U)
                ? args.replacement_seat_opp_slot
                : args.seat_opp_slot;
            const int seat = static_cast<int>(bf.actor_seat.ptr[g]) & 3;
            const i32 sk =
                active_slots[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
            seat_slot_tmp[g] = sk;
            if (args.out_seat_slot_i32 != nullptr) {
                args.out_seat_slot_i32[g] = sk;
            }
            if (sk == -1) {
                continue;
            }
            bool found = false;
            if (heap_slots.empty()) {
                for (int i = 0; i < n_distinct; ++i) {
                    if (stack_slots[i].sk == sk) {
                        ++stack_slots[i].cnt;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (n_distinct < kStackDistinctCap) {
                        stack_slots[n_distinct++] = OppSlotCount{sk, 1};
                    } else {
                        heap_slots.assign(stack_slots, stack_slots + kStackDistinctCap);
                        heap_slots.push_back(OppSlotCount{sk, 1});
                        n_distinct = static_cast<int>(heap_slots.size());
                    }
                }
            } else {
                for (auto& e : heap_slots) {
                    if (e.sk == sk) {
                        ++e.cnt;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    heap_slots.push_back(OppSlotCount{sk, 1});
                    n_distinct = static_cast<int>(heap_slots.size());
                }
            }
        }

        OppSlotCount* slot_arr = heap_slots.empty() ? stack_slots : heap_slots.data();
        if (n_distinct > 1) {
            std::sort(
                slot_arr,
                slot_arr + n_distinct,
                [](const OppSlotCount& a, const OppSlotCount& b) noexcept {
                    return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.sk > b.sk);
                }
            );
        }

        std::array<i32, 3> b_slots = args.default_palette;
        if (n_distinct == 1) {
            b_slots = {slot_arr[0].sk, slot_arr[0].sk, slot_arr[0].sk};
        } else if (n_distinct == 2) {
            b_slots = {slot_arr[0].sk, slot_arr[1].sk, slot_arr[0].sk};
        } else if (n_distinct >= 3) {
            b_slots = {slot_arr[0].sk, slot_arr[1].sk, slot_arr[2].sk};
        }

        int n[4] = {0, 0, 0, 0};
        int n_strag = 0;
        int m0 = 0;
        for (int g = 0; g < batch_; ++g) {
            const i32 sk = seat_slot_tmp[g];
            u8 bid = 0U;
            if (sk == -1) {
                const int j = n[0]++;
                if (j < b_caps[0]) {
                    fb.gids[0].ptr[j] = g;
                }
                bid = 0U;
            } else if (n_distinct == 1) {
                int bk = 1 + (m0 % 3);
                ++m0;
                if (n[bk] >= b_caps[bk]) {
                    const int alt1 = (bk % 3) + 1;
                    const int alt2 = ((bk + 1) % 3) + 1;
                    if (n[alt1] < b_caps[alt1]) {
                        bk = alt1;
                    } else if (n[alt2] < b_caps[alt2]) {
                        bk = alt2;
                    }
                }
                if (n[bk] < b_caps[bk]) {
                    fb.gids[bk].ptr[n[bk]++] = g;
                    bid = static_cast<u8>(bk);
                } else {
                    bid = 255U;
                    ++n_strag;
                }
            } else if (n_distinct == 2) {
                if (sk == b_slots[0]) {
                    int bk = ((m0 & 1) == 0) ? 1 : 3;
                    ++m0;
                    if (n[bk] >= b_caps[bk]) {
                        bk = (bk == 1) ? 3 : 1;
                    }
                    if (n[bk] < b_caps[bk]) {
                        fb.gids[bk].ptr[n[bk]++] = g;
                        bid = static_cast<u8>(bk);
                    } else {
                        bid = 255U;
                        ++n_strag;
                    }
                } else {
                    if (n[2] < b_caps[2]) {
                        fb.gids[2].ptr[n[2]++] = g;
                        bid = 2U;
                    } else {
                        bid = 255U;
                        ++n_strag;
                    }
                }
            } else {
                int bk = -1;
                if (sk == b_slots[0]) {
                    bk = 1;
                } else if (sk == b_slots[1]) {
                    bk = 2;
                } else if (sk == b_slots[2]) {
                    bk = 3;
                }
                if (bk > 0 && n[bk] < b_caps[bk]) {
                    fb.gids[bk].ptr[n[bk]++] = g;
                    bid = static_cast<u8>(bk);
                } else {
                    bid = 255U;
                    ++n_strag;
                }
            }
            if (args.out_bucket_id_u8 != nullptr) {
                args.out_bucket_id_u8[g] = bid;
            }
        }

        const bool overflow =
            (n[0] > b_caps[0]) || (n[1] > b_caps[1]) || (n[2] > b_caps[2]) || (n[3] > b_caps[3]);
        for (int k = 0; k < 4; ++k) {
            fb.last_counts[k] = n[k];
            fb.counts.ptr[k] = static_cast<i32>(n[k]);
            const int fill_from = std::min(n[k], b_caps[k]);
            for (int j = fill_from; j < b_caps[k]; ++j) {
                fb.gids[k].ptr[j] = -1;
            }
        }
        fb.last_n_alive = batch_ - n_strag;
        fb.last_overflow = overflow;
        out_b_slots = b_slots;
        out_n_strag = n_strag;
        if (!overflow && args.comb_out != nullptr) {
            std::fill_n(args.comb_out, static_cast<std::size_t>(batch_), static_cast<i32>(0));
            const int base_off[4] =
                {0, b_caps[0], b_caps[0] + b_caps[1], b_caps[0] + b_caps[1] + b_caps[2]};
            for (int k = 0; k < 4; ++k) {
                for (int j = 0; j < n[k]; ++j) {
                    args.comb_out[fb.gids[k].ptr[j]] = static_cast<i32>(base_off[k] + j);
                }
            }
        }
        return overflow;
    };

    if (n_work == 0) {
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.step_stats_ext_u32.ptr, 0, kStepStatsExtCount * sizeof(u32));
        bf.step_stats_ext_u32.ptr[kStepStatEvTrunc] = skipped_ev_trunc;
        if (args.out_stats != nullptr) {
            args.out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
        }
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = frozen_tc;
            bf.overflow_count = 0;
        }
        if (!run_prefix_sum_4()) {
            pack_flat_part4_payload(bf, fb, fb.last_counts);
        }
        return bf.actual_tc;
    }

    const int work_chunk_p1 =
        (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);
    const int n_chunks_p1 = (n_work + work_chunk_p1 - 1) / work_chunk_p1;
    const int est_pack_chunks =
        std::max(1, (b_caps[0] + b_caps[1] + b_caps[2] + b_caps[3] + 3) / 4);
    const int n_thr = std::clamp(std::max(n_chunks_p1, est_pack_chunks), 1, pool_.num_threads());

    alignas(64) std::atomic<int> p1_next{0};
    alignas(64) std::atomic<int> p1_arrived{0};
    alignas(64) std::atomic<int> p2_go{0};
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
    int p2_n[4] = {0, 0, 0, 0};
    int p2_off[4] = {0, 0, 0, 0};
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
                            args.stage.skip_belief_targets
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
                if (args.out_stats != nullptr) {
                    args.out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
                }
                if (!skip_compact) {
                    compact_descriptors(cohort);
                } else {
                    bf.actual_tc = total_tc.load(std::memory_order_relaxed);
                    bf.overflow_count = 0;
                }

                const bool overflow = run_prefix_sum_4();
                if (!overflow) {
                    u32* flat = fb.flat_u32.ptr;
                    if (flat != nullptr) {
                        int total_pack = 0;
                        u32* meta = flat + fb.layout.meta_i32.start;
                        std::size_t moff = 0U;
                        for (int k = 0; k < 4; ++k) {
                            const int nk = fb.last_counts[k];
                            p2_n[k] = nk;
                            p2_off[k] = total_pack;
                            total_pack += std::max(nk, fb.dirty[k]);
                            const auto bk = static_cast<std::size_t>(b_caps[k]);
                            u32* el_k = meta + moff;
                            u32* lc_k = meta + moff + bk;
                            moff += 2U * bk;
                            for (int j = nk; j < b_caps[k]; ++j) {
                                const std::size_t ju = static_cast<std::size_t>(j);
                                el_k[ju] = 0U;
                                lc_k[ju] = 1U;
                            }
                            fb.dirty[k] = nk;
                        }
                        p2_total_work = total_pack;
                        p2_chunk = mem_copy_chunk(p2_total_work);
                        go = (p2_total_work > 0) ? 1 : -1;
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            fb.dirty[k] = 0;
                        }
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

        // Phase 2: same awake workers pack L2/L3-hot CohortBuffers into 4-bucket fb.flat_u32!
        while (true) {
            const int lo = p2_next.fetch_add(p2_chunk, std::memory_order_relaxed);
            if (lo >= p2_total_work) {
                break;
            }
            const int hi = std::min(lo + p2_chunk, p2_total_work);
            pack_flat_part4_slot_range_no_stage(bf, fb, p2_n, p2_off, lo, hi);
        }
    });

    if (saved_exc) {
        std::rethrow_exception(saved_exc);
    }
    return bf.actual_tc;
}

}  // namespace hydra3::tpu_host
