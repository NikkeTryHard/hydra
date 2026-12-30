#pragma once

#include "pool_step_pack.hpp"

namespace hydra3::tpu_host {

inline FusedStepGroupResult BeliefSearchPool::step_fused_group_and_pack_pub_fast(
    const int* slot_ids,
    int n_slots,
    const i32* actions_2d,
    int action_stride,
    bool actions_are_cand_idx,
    bool auto_step_forced,
    bool lock_unified_bucket
) {
    if (cached_step_buckets_.empty()) {
        throw std::logic_error(
            "BeliefSearchPool::step_fused_group_and_pack_pub_"
            "fast: step defaults not configured"
        );
    }
    if (n_slots < 1 || n_slots > 3) {
        throw std::invalid_argument(
            "BeliefSearchPool::step_fused_group_and_pack_"
            "pub_fast: n_slots must be in [1, 3]"
        );
    }
    if (slot_ids == nullptr) {
        throw std::invalid_argument(
            "BeliefSearchPool::step_fused_group_and_pack_pub_fast: null slot_ids"
        );
    }
    if (actions_2d == nullptr) {
        throw std::invalid_argument(
            "BeliefSearchPool::step_fused_group_and_pack_"
            "pub_fast: null actions_2d"
        );
    }
    if (action_stride < 0) {
        throw std::invalid_argument(
            "BeliefSearchPool::step_fused_group_and_pack_"
            "pub_fast: negative action_stride"
        );
    }

    SearchSlotBank* bks[3] = {nullptr, nullptr, nullptr};
    for (int k = 0; k < n_slots; ++k) {
        for (int j = 0; j < k; ++j) {
            if (slot_ids[j] == slot_ids[k]) {
                throw std::invalid_argument(
                    "BeliefSearchPool::step_fused_group_and_"
                    "pack_pub_fast: duplicate slot_id"
                );
            }
        }
        SearchSlotBank& bk = slot_bank(slot_ids[k]);
        if (bk.n_lanes <= 0) {
            throw std::logic_error(
                "BeliefSearchPool::step_fused_group_and_pack_pub_"
                "fast: slot is not loaded"
            );
        }
        const int req_cols = (bk.n_active > 0) ? bk.n_compacted : 0;
        if (action_stride < req_cols) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_fused_group_and_pack_"
                "pub_fast: action_stride < "
                "n_compacted"
            );
        }
        bks[k] = &bk;
    }

    // Phase 1: Collect steppable lanes across all n_slots and run ONE unified
    // parallel pass.
    PubBufPtrs cur_pubs[3]{};
    int work_off[3] = {0, 0, 0};
    int kept_cnt[3] = {0, 0, 0};
    int total_work = 0;
    for (int k = 0; k < n_slots; ++k) {
        SearchSlotBank& bk = *bks[k];
        FlatPartBuffer* cur_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
        bk.cur_pub_buf = cur_fb;
        cur_pubs[k] = PubBufPtrs::from(*cur_fb);

        const int n_comp = bk.n_compacted;
        const bool compact = bk.compact_mode;
        const i32* orig_map = bk.active_orig_idx.ptr;
        const u8* act_p = bk.active.ptr;
        const i32* mp_p = bk.max_ply.ptr;
        const i32* pd_p = bk.ply_done.ptr;
        int* wg = bk.work_gids.data();
        int nw = 0;
        int nk = 0;
        for (int i = 0; i < n_comp; ++i) {
            const int orig = compact ? orig_map[i] : i;
            if (act_p[orig] == 0U) {
                continue;
            }
            if (mp_p[orig] > 0 && pd_p[orig] >= mp_p[orig]) {
                ++nk;
            } else {
                wg[nw++] = i;
            }
        }
        work_off[k] = total_work;
        kept_cnt[k] = nk;
        total_work += nw;
    }

    std::atomic<int> act_cnt[3];
    for (int k = 0; k < 3; ++k) {
        act_cnt[k].store(0, std::memory_order_relaxed);
    }
    const float* pf = cached_step_payoff_;
    if (total_work > 0) {
        auto run_step = [&](int lo, int hi) {
            int loc[3] = {0, 0, 0};
            for (int gidx = lo; gidx < hi; ++gidx) {
                int k = 0;
                while (k + 1 < n_slots && gidx >= work_off[k + 1]) {
                    ++k;
                }
                const int wi = gidx - work_off[k];
                SearchSlotBank& bk = *bks[k];
                const int pub_slot = bk.work_gids[static_cast<std::size_t>(wi)];
                const int orig = bk.compact_mode ? bk.active_orig_idx.ptr[pub_slot] : pub_slot;
                const i32* row_acts = actions_2d +
                    static_cast<std::size_t>(k) * static_cast<std::size_t>(action_stride);
                int act = row_acts[pub_slot];
                if (actions_are_cand_idx) {
                    const i32* aids =
                        bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
                    const int lc = cur_pubs[k].lc[static_cast<std::size_t>(pub_slot)];
                    act =
                        (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act] : aids[0];
                }
                const int next_ply = bk.ply_done.ptr[orig] + 1;
                const bool final_leaf_ply =
                    (bk.max_ply.ptr[orig] > 0) && (next_ply >= bk.max_ply.ptr[orig]);
                const bool still_active = step_and_check_latch_into(
                    bk,
                    orig,
                    cur_pubs[k],
                    pub_slot,
                    act,
                    bk.root_seat.ptr[orig],
                    pf,
                    final_leaf_ply,
                    false,
                    auto_step_forced,
                    false,
                    true
                );
                bk.ply_done.ptr[orig] = next_ply;
                loc[k] += still_active ? 1 : 0;
            }
            for (int k = 0; k < n_slots; ++k) {
                if (loc[k] != 0) {
                    act_cnt[k].fetch_add(loc[k], std::memory_order_relaxed);
                }
            }
        };
        if (total_work <= kStepSerialMaxWork) {
            run_step(0, total_work);
        } else {
            const int step_chunk = compute_step_chunk(total_work);
            pool_.parallel_for_dynamic(total_work, step_chunk, run_step);
        }
    }

    // Phase 2: Select target buckets BEFORE compaction.
    FusedStepGroupResult res{};
    int max_act = 0;
    for (int k = 0; k < n_slots; ++k) {
        SearchSlotBank& bk = *bks[k];
        const int n_act = kept_cnt[k] + act_cnt[k].load(std::memory_order_relaxed);
        bk.n_active = n_act;
        res.n_active[k] = n_act;
        res.n_newly_done_roots[k] = collect_newly_done_roots(bk);
        if (n_act > max_act) {
            max_act = n_act;
        }
        if (n_act <= 0) {
            bk.n_compacted = 0;
        }
    }

    int target_b[3] = {0, 0, 0};
    if (lock_unified_bucket) {
        const int unified_b = select_cached_bucket(max_act);
        res.fused_bucket = unified_b;
        res.fused_ok = (max_act > 0);
        for (int k = 0; k < n_slots; ++k) {
            target_b[k] = (res.n_active[k] > 0) ? unified_b : 0;
        }
    } else {
        int common_b = -1;
        bool all_eq = true;
        int n_nonempty = 0;
        for (int k = 0; k < n_slots; ++k) {
            target_b[k] = select_cached_bucket(res.n_active[k]);
            if (res.n_active[k] > 0) {
                ++n_nonempty;
                if (common_b < 0) {
                    common_b = target_b[k];
                } else if (target_b[k] != common_b) {
                    all_eq = false;
                }
            }
        }
        res.fused_ok = (n_nonempty > 0) && all_eq;
        res.fused_bucket = res.fused_ok ? common_b : 0;
    }
    for (int k = 0; k < n_slots; ++k) {
        if (res.n_active[k] > 0) {
            const int bs = target_b[k];
            if (bs <= 0 || bs > bks[k]->capacity || res.n_active[k] > bs) {
                throw std::out_of_range(
                    "BeliefSearchPool::step_fused_group_and_pack_"
                    "pub_fast: selected bucket out "
                    "of range"
                );
            }
        }
        res.slot_bucket[k] = target_b[k];
    }

    // Phase 3: Unified single-pass parallel compaction + tail zeroing across
    // transitioning slots (slots staying on their existing active_pub_bucket
    // require zero copy!).
    FlatPartBuffer* dst_fbs[3] = {nullptr, nullptr, nullptr};
    PubBufPtrs dst_pubs[3]{};
    int pack_w[3] = {0, 0, 0};
    int pack_off[3] = {0, 0, 0};
    int pack_wh[3] = {0, 0, 0};
    int total_pack = 0;
    for (int k = 0; k < n_slots; ++k) {
        SearchSlotBank& bk = *bks[k];
        const int bs = target_b[k];
        if (res.n_active[k] <= 0 || bs == bk.active_pub_bucket) {
            pack_off[k] = total_pack;
            continue;
        }
        i32* src_slots = bk.scratch_act_ids.ptr;
        i32* orig_dst = bk.active_orig_idx.ptr;
        const u8* act_p = bk.active.ptr;
        const int n_comp = bk.n_compacted;
        const bool compact = bk.compact_mode;
        int w = 0;
        for (int i = 0; i < n_comp; ++i) {
            const int orig = compact ? orig_dst[i] : i;
            if (act_p[orig] != 0U) {
                src_slots[w] = i;
                orig_dst[w] = orig;
                ++w;
            }
        }
        FlatPartBuffer& dst = bk.get_bucket_pub_buf(bs);
        dst_fbs[k] = &dst;
        dst_pubs[k] = PubBufPtrs::from(dst);
        pack_w[k] = w;
        pack_wh[k] = std::max(w, dst.dirty_maj);
        pack_off[k] = total_pack;
        total_pack += pack_wh[k];
    }

    if (total_pack > 0) {
        auto pack_range = [&](int lo, int hi) {
            for (int k = 0; k < n_slots; ++k) {
                if (dst_fbs[k] == nullptr || pack_wh[k] <= 0) {
                    continue;
                }
                const int s_lo = std::max(lo, pack_off[k]);
                const int s_hi = std::min(hi, pack_off[k] + pack_wh[k]);
                if (s_lo >= s_hi) {
                    continue;
                }
                const int loc_lo = s_lo - pack_off[k];
                const int loc_hi = s_hi - pack_off[k];
                const int w = pack_w[k];
                const i32* src_slots = bks[k]->scratch_act_ids.ptr;
                const int copy_hi = std::min(loc_hi, w);
                for (int i = loc_lo; i < copy_hi; ++i) {
                    copy_pub_lane(dst_pubs[k], i, cur_pubs[k], src_slots[i]);
                }
                const int pad_lo = std::max(loc_lo, w);
                if (pad_lo < loc_hi) {
                    zero_pub_lanes(dst_pubs[k], pad_lo, loc_hi);
                }
            }
        };
        if (total_pack <= 128) {
            pack_range(0, total_pack);
        } else {
            const int max_chunk = (total_pack <= 1024) ? 16 : 32;
            const int chunk = std::max(
                8,
                belief_detail::compute_chunk(total_pack, pool_.num_threads(), max_chunk)
            );
            pool_.parallel_for_dynamic(total_pack, chunk, pack_range);
        }
    }

    for (int k = 0; k < n_slots; ++k) {
        if (dst_fbs[k] != nullptr) {
            SearchSlotBank& bk = *bks[k];
            dst_fbs[k]->dirty_maj = pack_w[k];
            bk.cur_pub_buf = dst_fbs[k];
            bk.active_pub_bucket = target_b[k];
            bk.n_compacted = pack_w[k];
            bk.compact_mode = true;
        }
    }
    return res;
}

inline FlatPartBuffer& BeliefSearchPool::coalesce_slots_flat_pub_u32(
    const int* slot_ids,
    int n_slots,
    int dst_bucket
) {
    if (n_slots < 1 || n_slots > kMaxSlots) {
        throw std::invalid_argument(
            "BeliefSearchPool::coalesce_slots_flat_pub_u32:"
            " n_slots must be in [1, kMaxSlots]"
        );
    }
    if (slot_ids == nullptr) {
        throw std::invalid_argument("BeliefSearchPool::coalesce_slots_flat_pub_u32: null slot_ids");
    }
    if (dst_bucket <= 0) {
        throw std::out_of_range(
            "BeliefSearchPool::coalesce_slots_flat_pub_u32: "
            "dst_bucket must be positive"
        );
    }

    PubBufPtrs src_pubs[kMaxSlots]{};
    int row_off[kMaxSlots]{};
    int row_cnt[kMaxSlots]{};
    int total_rows = 0;
    for (int k = 0; k < n_slots; ++k) {
        for (int j = 0; j < k; ++j) {
            if (slot_ids[j] == slot_ids[k]) {
                throw std::invalid_argument(
                    "BeliefSearchPool::coalesce_slots_flat_pub_u32: duplicate slot_id"
                );
            }
        }
        SearchSlotBank& bk = slot_bank(slot_ids[k]);
        if (bk.n_lanes <= 0) {
            throw std::logic_error(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: slot is not loaded"
            );
        }
        FlatPartBuffer* src_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
        const int n_rows = (bk.n_active > 0) ? bk.n_compacted : 0;
        if (n_rows < 0 || n_rows > src_fb->layout.b_maj) {
            throw std::logic_error(
                "BeliefSearchPool::coalesce_slots_flat_pub_u32: "
                "slot n_compacted exceeds "
                "source bucket"
            );
        }
        src_pubs[k] = PubBufPtrs::from(*src_fb);
        row_off[k] = total_rows;
        row_cnt[k] = n_rows;
        total_rows += n_rows;
    }
    if (total_rows > dst_bucket) {
        throw std::out_of_range(
            "BeliefSearchPool::coalesce_slots_flat_pub_u32: "
            "total rows exceed dst_bucket"
        );
    }

    FlatPartBuffer& dst = get_coalesce_pub_buf(dst_bucket);
    const PubBufPtrs dst_pub = PubBufPtrs::from(dst);
    const int work_hi = std::max(total_rows, dst.dirty_maj);
    if (work_hi > 0) {
        auto copy_range = [&](int lo, int hi) {
            const int copy_hi = std::min(hi, total_rows);
            if (lo < copy_hi) {
                for (int k = 0; k < n_slots; ++k) {
                    if (row_cnt[k] <= 0) {
                        continue;
                    }
                    const int seg_lo = std::max(lo, row_off[k]);
                    const int seg_hi = std::min(copy_hi, row_off[k] + row_cnt[k]);
                    if (seg_lo >= seg_hi) {
                        continue;
                    }
                    copy_pub_span(
                        dst_pub,
                        seg_lo,
                        src_pubs[k],
                        seg_lo - row_off[k],
                        seg_hi - seg_lo
                    );
                }
            }
            const int pad_lo = std::max(lo, total_rows);
            if (pad_lo < hi) {
                zero_pub_lanes(dst_pub, pad_lo, hi);
            }
        };
        if (work_hi <= 128) {
            copy_range(0, work_hi);
        } else {
            const int max_chunk = (work_hi <= 1024) ? 16 : 32;
            const int chunk =
                std::max(8, belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk));
            pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
        }
    }
    dst.dirty_maj = total_rows;
    return dst;
}

}  // namespace hydra3::tpu_host
