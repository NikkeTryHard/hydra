#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

int MahCuTpuPool::step_and_encode_impl(
    int cohort,
    const i32* actions_ext,
    const StepEncodeOpts& opts,
    const RawKStageSpec& stage,
    FlatPartBuffer* direct_maj_fb,
    const u8* hero_seat_mask,
    StepStatsOut* out_stats
) {
    check_cohort(cohort);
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
                if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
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
                if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
                }
                continue;
            }
        }
        work_gids[n_work++] = g;
    }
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
        if (direct_maj_fb != nullptr) {
            finalize_direct_maj_flat_part(*direct_maj_fb);
        }
        return bf.actual_tc;
    }

    std::atomic<u32> sum_stats[kStepStatsExtCount];
    for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
        sum_stats[i].store(0U, std::memory_order_relaxed);
    }
    if (skipped_ev_trunc != 0U) {
        sum_stats[kStepStatEvTrunc].store(skipped_ev_trunc, std::memory_order_relaxed);
    }
    std::atomic<int> total_tc{frozen_tc};
    const int work_chunk =
        (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);

    pool_.parallel_for_dynamic(n_work, work_chunk, [&](int lo, int hi) {
        u32 loc_stats[kStepStatsExtCount] = {};
        int chunk_tc = 0;
        for (int idx = lo; idx < hi; ++idx) {
            const int g = work_gids[idx];
            step_one_lane_impl(ctx, g, loc_stats, chunk_tc);
            if (bf.event_lens.ptr[g] >= max_events_) {
                ++loc_stats[kStepStatEvTrunc];
            }
            if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                const std::size_t gu = static_cast<std::size_t>(g);
                pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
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
        for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
            if (loc_stats[i] != 0U) {
                sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
            }
        }
        if (chunk_tc != 0) {
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        }
    });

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
    if (direct_maj_fb != nullptr) {
        finalize_direct_maj_flat_part(*direct_maj_fb);
    }
    return bf.actual_tc;
}

}  // namespace hydra3::tpu_host
