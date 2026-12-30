#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::encode_priv_only(int cohort, bool encode_belief) {
    check_cohort(cohort);
    const auto& st = states_[cohort];
    auto& bf = bufs_[cohort];
    int n_work = 0;
    i32* work_gids = bf.work_gids.ptr;
    const u8* is_term = bf.is_terminated.ptr;
    for (int g = 0; g < batch_; ++g) {
        if (is_term[g] != 0U) {
            continue;
        }
        work_gids[n_work++] = g;
    }
    if (n_work == 0) {
        return;
    }
    const int work_chunk = std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 1, 8);
    pool_.parallel_for_dynamic(n_work, work_chunk, [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            const int g = work_gids[idx];
            if (st[g].terminated) {
                continue;
            }
            if (bf.fork_frozen.ptr[g] != 0U) {
                zero_priv_lane_outputs(bf, g);
                continue;
            }
            encode_priv_extra_v72(
                tables_,
                st[g],
                bf.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                encode_belief ? (bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U)
                              : nullptr,
                encode_belief ? (bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
                encode_belief ? (bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
                &rules_,
                meta_.privq_factorization_a
            );
        }
    });
}

// Commit-E P0.1 Cross-Kyoku CRN Fork Clone:
// Copies `num_pairs` source games from `src_cohort` into `dst_cohort` as paired lanes
// `(2*p, 2*p+1)` sharing the EXACT SAME fresh continuation seed so future kyoku walls match!
// `per_seat_draw_queues`: <0 inherits `fork_per_seat_draw_queues_` (default true), 0=off, >0=on.
void MahCuTpuPool::clone_crn_pairs(
    int src_cohort,
    int dst_cohort,
    const i32* src_indices,
    int num_pairs,
    u64 pair_seed_base,
    bool skip_compact,
    int per_seat_draw_queues,
    bool resample_unseen_wall
) {
    check_cohort(src_cohort);
    check_cohort(dst_cohort);
    if (src_cohort == dst_cohort) {
        throw std::invalid_argument("clone_crn_pairs: src_cohort and dst_cohort must differ");
    }
    if (num_pairs < 0 || num_pairs > batch_ / 2) {
        throw std::invalid_argument(
            "clone_crn_pairs: num_pairs must be in [0, batch_per_cohort / 2]"
        );
    }
    if (num_pairs > 0 && src_indices == nullptr) {
        throw std::invalid_argument("clone_crn_pairs: src_indices must not be null");
    }
    for (int p = 0; p < num_pairs; ++p) {
        const int sg = src_indices[p];
        if (sg < 0 || sg >= batch_) {
            throw std::out_of_range("clone_crn_pairs: src_indices element out of range");
        }
    }
    const bool use_ps =
        (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);
    const auto& sst = states_[src_cohort];
    const auto& sdl = deals_[src_cohort];
    auto& dst = states_[dst_cohort];
    auto& dsd = seeds_[dst_cohort];
    auto& ddl = deals_[dst_cohort];
    auto& bf = bufs_[dst_cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
    std::atomic<int> total_tc{0};

    pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int p = lo; p < hi; ++p) {
            const int sg = src_indices[p];
            const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(p));
            const int d0 = 2 * p;
            const int d1 = 2 * p + 1;
            dst[d0] = sst[sg];
            if (use_ps) {
                vr2_detail::enable_per_seat_queues_on_state(tables_, rules_, dst[d0]);
            }
            if (resample_unseen_wall) {
                vr2_detail::resample_unseen_wall_on_state(tables_, rules_, dst[d0], pseed);
            }
            dst[d1] = dst[d0];
            dsd[d0] = pseed;
            dsd[d1] = pseed;
            ddl[d0] = sdl[sg];
            ddl[d1] = sdl[sg];
            bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
            bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
            bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
            bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
            bf.term_done.ptr[d0] = 0U;
            bf.term_done.ptr[d1] = 0U;
            bf.kyoku_done.ptr[d0] = 0U;
            bf.kyoku_done.ptr[d1] = 0U;
            bf.kyoku_open_mask.ptr[d0] = 0U;
            bf.kyoku_open_mask.ptr[d1] = 0U;
            for (int seat = 0; seat < 4; ++seat) {
                bf.kyoku_dama_win_mask.ptr[d0 * 4 + seat] = 0U;
                bf.kyoku_dama_win_mask.ptr[d1 * 4 + seat] = 0U;
                bf.kyoku_open_win_mask.ptr[d0 * 4 + seat] = 0U;
                bf.kyoku_open_win_mask.ptr[d1 * 4 + seat] = 0U;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                reset_aivat_lane(dst_cohort, d0);
                reset_aivat_lane(dst_cohort, d1);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, d0);
                zero_draw_cv37_lane(bf, d1);
            }
            encode_game_into_scratch(dst_cohort, d0, false);
            copy_encoded_lane(bf, d0, d1, false);
            bf.quad_gen.ptr[d1] = static_cast<i32>(game_gen_[dst_cohort][d1] & 0x7FFFFFFFULL);
            chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });
    // Zero unused lanes if 2*num_pairs < batch_
    for (int g = 2 * num_pairs; g < batch_; ++g) {
        bf.legal_counts.ptr[g] = 0;
        bf.call_opp_u8.ptr[g] = 0U;
        bf.riichi_opp_u8.ptr[g] = 0U;
        bf.win_opp_u8.ptr[g] = 0U;
        bf.term_done.ptr[g] = 0U;
        bf.kyoku_done.ptr[g] = 0U;
        bf.kyoku_open_mask.ptr[g] = 0U;
        bf.step_call_opp.ptr[g] = 0U;
        bf.step_call_chosen.ptr[g] = 0U;
        bf.step_riichi_opp.ptr[g] = 0U;
        bf.step_riichi_ch.ptr[g] = 0U;
        bf.step_win_legal.ptr[g] = 0U;
        bf.step_win_chosen.ptr[g] = 0U;
        bf.step_ron.ptr[g] = 0U;
        bf.step_tsumo.ptr[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
            bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
            bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
        }
        std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
        if (bf.cand_feat.ptr != nullptr) {
            std::memset(
                bf.cand_feat.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                0,
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
        bf.is_terminated.ptr[g] = 1U;
        bf.dead_cleared.ptr[g] = 1U;
        dst[g].terminated = true;
        if (enable_aivat_vr2_ || aivat_v28_) {
            zero_aivat_lane_outputs(bf, g);
        }
        if (emit_draw_cv37_) {
            zero_draw_cv37_lane(bf, g);
        }
    }
    if (!skip_compact) {
        compact_descriptors(dst_cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

// Rollout-wide multi-wave fork snapshot staging (Commit B + E + Wave-9 Bet #2 ASI):
// Captures `count` live game states from `src_cohort` into staging slots
// `[dst_offset, dst_offset + count)` across multiple rollout ticks, recording
// live-wall remaining counts + (src_cohort, game_idx, tick_meta, live_wall)
// metadata so Python ASI can compute exact cost c(x_i) in < 0.05 ms.
void MahCuTpuPool::clear_fork_snaps() noexcept {
    fork_snaps_.clear();
    fork_snap_deals_.clear();
    fork_snap_live_walls_.clear();
    fork_snap_meta_.clear();
}

int MahCuTpuPool::fork_snap_count() const noexcept {
    return static_cast<int>(fork_snaps_.size());
}

void MahCuTpuPool::save_fork_snaps(
    int src_cohort,
    const i32* src_indices,
    int dst_offset,
    int count,
    int tick_meta
) {
    check_cohort(src_cohort);
    if (dst_offset < 0 || count < 0) {
        throw std::invalid_argument("save_fork_snaps: dst_offset and count must be non-negative");
    }
    if (count > 0 && src_indices == nullptr) {
        throw std::invalid_argument("save_fork_snaps: null src_indices");
    }
    for (int i = 0; i < count; ++i) {
        const int sg = src_indices[i];
        if (sg < 0 || sg >= batch_) {
            throw std::out_of_range("save_fork_snaps: src_indices out of [0, batch_per_cohort)");
        }
    }
    const std::size_t need = static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(count);
    if (fork_snaps_.size() < need) {
        fork_snaps_.resize(need);
        fork_snap_deals_.resize(need);
        fork_snap_live_walls_.resize(need, 0);
        fork_snap_meta_.resize(need * 4U, 0);
    }
    const auto& sst = states_[src_cohort];
    const auto& sdl = deals_[src_cohort];
    for (int i = 0; i < count; ++i) {
        const int sg = src_indices[i];
        const std::size_t slot = static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(i);
        const State& s = sst[sg];
        fork_snaps_[slot] = s;
        fork_snap_deals_[slot] = sdl[sg];
        const i32 lw = static_cast<i32>(clamp_int(
            static_cast<int>(s.round.next_deck_ix) - static_cast<int>(s.round.last_deck_ix) + 1,
            0,
            70
        ));
        fork_snap_live_walls_[slot] = lw;
        fork_snap_meta_[slot * 4U + 0U] = static_cast<i32>(src_cohort);
        fork_snap_meta_[slot * 4U + 1U] = static_cast<i32>(sg);
        fork_snap_meta_[slot * 4U + 2U] = static_cast<i32>(tick_meta);
        fork_snap_meta_[slot * 4U + 3U] = lw;
    }
}

std::vector<i32> MahCuTpuPool::get_fork_snap_live_walls(int count) const {
    const std::size_t total = fork_snap_live_walls_.size();
    const std::size_t n = (count < 0) ? total : static_cast<std::size_t>(count);
    if (n > total) {
        throw std::out_of_range("get_fork_snap_live_walls: count exceeds buffered snapshot count");
    }
    return std::vector<i32>(
        fork_snap_live_walls_.begin(),
        fork_snap_live_walls_.begin() + static_cast<std::ptrdiff_t>(n)
    );
}

const std::vector<i32>& MahCuTpuPool::fork_snap_live_walls() const noexcept {
    return fork_snap_live_walls_;
}

const std::vector<i32>& MahCuTpuPool::fork_snap_meta() const noexcept {
    return fork_snap_meta_;
}

void MahCuTpuPool::materialize_crn_forks(
    int dst_cohort,
    int num_pairs,
    u64 pair_seed_base,
    bool encode_priv,
    int src_pair_offset,
    bool skip_compact,
    int per_seat_draw_queues,
    bool encode_belief,
    bool resample_unseen_wall
) {
    check_cohort(dst_cohort);
    if (src_pair_offset < 0 || num_pairs < 0 || num_pairs > batch_ / 2 ||
        fork_snaps_.size() <
            static_cast<std::size_t>(src_pair_offset) + static_cast<std::size_t>(num_pairs)) {
        throw std::invalid_argument("materialize_crn_forks: invalid num_pairs or src_pair_offset");
    }
    const bool use_ps =
        (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);
    auto& dst = states_[dst_cohort];
    auto& dsd = seeds_[dst_cohort];
    auto& ddl = deals_[dst_cohort];
    auto& bf = bufs_[dst_cohort];
    std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
    std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
    if (encode_priv && !encode_belief) {
        std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
        std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
        std::memset(bf.b2_danger_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
    }
    std::atomic<int> total_tc{0};

    pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
        int chunk_tc = 0;
        for (int p = lo; p < hi; ++p) {
            const int src_p = src_pair_offset + p;
            const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(src_p));
            const int d0 = 2 * p;
            const int d1 = 2 * p + 1;
            dst[d0] = fork_snaps_[static_cast<std::size_t>(src_p)];
            if (use_ps) {
                vr2_detail::enable_per_seat_queues_on_state(tables_, rules_, dst[d0]);
            }
            if (resample_unseen_wall) {
                vr2_detail::resample_unseen_wall_on_state(tables_, rules_, dst[d0], pseed);
            }
            dst[d1] = dst[d0];
            dsd[d0] = pseed;
            dsd[d1] = pseed;
            ddl[d0] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
            ddl[d1] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
            bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
            bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
            bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
            bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
            bf.term_done.ptr[d0] = 0U;
            bf.term_done.ptr[d1] = 0U;
            bf.kyoku_done.ptr[d0] = 0U;
            bf.kyoku_done.ptr[d1] = 0U;
            bf.kyoku_open_mask.ptr[d0] = 0U;
            bf.kyoku_open_mask.ptr[d1] = 0U;
            for (int seat = 0; seat < 4; ++seat) {
                bf.kyoku_dama_win_mask.ptr[d0 * 4 + seat] = 0U;
                bf.kyoku_dama_win_mask.ptr[d1 * 4 + seat] = 0U;
                bf.kyoku_open_win_mask.ptr[d0 * 4 + seat] = 0U;
                bf.kyoku_open_win_mask.ptr[d1 * 4 + seat] = 0U;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                reset_aivat_lane(dst_cohort, d0);
                reset_aivat_lane(dst_cohort, d1);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, d0);
                zero_draw_cv37_lane(bf, d1);
            }
            encode_game_into_scratch(dst_cohort, d0, encode_priv, nullptr, nullptr, encode_belief);
            copy_encoded_lane(bf, d0, d1, encode_priv, encode_belief);
            bf.quad_gen.ptr[d1] = static_cast<i32>(game_gen_[dst_cohort][d1] & 0x7FFFFFFFULL);
            chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
        }
        total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
    });
    for (int g = 2 * num_pairs; g < batch_; ++g) {
        bf.legal_counts.ptr[g] = 0;
        bf.call_opp_u8.ptr[g] = 0U;
        bf.riichi_opp_u8.ptr[g] = 0U;
        bf.win_opp_u8.ptr[g] = 0U;
        bf.term_done.ptr[g] = 0U;
        bf.kyoku_done.ptr[g] = 0U;
        bf.kyoku_open_mask.ptr[g] = 0U;
        bf.step_call_opp.ptr[g] = 0U;
        bf.step_call_chosen.ptr[g] = 0U;
        bf.step_riichi_opp.ptr[g] = 0U;
        bf.step_riichi_ch.ptr[g] = 0U;
        bf.step_win_legal.ptr[g] = 0U;
        bf.step_win_chosen.ptr[g] = 0U;
        bf.step_ron.ptr[g] = 0U;
        bf.step_tsumo.ptr[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
            bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
            bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
        }
        std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
        if (bf.cand_feat.ptr != nullptr) {
            std::memset(
                bf.cand_feat.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                0,
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
        bf.is_terminated.ptr[g] = 1U;
        bf.dead_cleared.ptr[g] = 1U;
        dst[g].terminated = true;
        if (enable_aivat_vr2_ || aivat_v28_) {
            zero_aivat_lane_outputs(bf, g);
        }
        if (emit_draw_cv37_) {
            zero_draw_cv37_lane(bf, g);
        }
    }
    if (!skip_compact) {
        compact_descriptors(dst_cohort);
    } else {
        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
        bf.overflow_count = 0;
    }
}

}  // namespace hydra3::tpu_host
