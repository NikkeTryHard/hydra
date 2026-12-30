#pragma once

#include "pool_pack_pub.hpp"

namespace hydra3::tpu_host {

inline StepAndPackResult BeliefSearchPool::step_wave_and_pack_pub(
    int slot,
    const i32* actions,
    int n_actions,
    bool actions_are_cand_idx,
    const int* buckets,
    int n_buckets,
    const float* payoff,
    bool auto_step_forced
) {
    auto& bk = slot_bank(slot);
    if (!actions) {
        throw std::invalid_argument("BeliefSearchPool::step_wave_and_pack_pub: null actions");
    }
    const int n_comp = bk.n_compacted;
    if (n_actions < n_comp) {
        throw std::invalid_argument(
            "BeliefSearchPool::step_wave_and_pack_pub: "
            "actions length < n_compacted"
        );
    }
    if (!buckets || n_buckets <= 0) {
        throw std::invalid_argument("BeliefSearchPool::step_wave_and_pack_pub: empty buckets");
    }
    for (int i = 0; i < n_buckets; ++i) {
        if (buckets[i] <= 0) {
            throw std::invalid_argument(
                "BeliefSearchPool::step_wave_and_pack_pub: bucket must be > 0"
            );
        }
    }
    const float* pf = payoff ? payoff : kDefaultPayoffPl120;
    FlatPartBuffer* cur_fb = (bk.cur_pub_buf != nullptr) ? bk.cur_pub_buf : &bk.flat_pub;
    bk.cur_pub_buf = cur_fb;
    const PubBufPtrs cur_pub = PubBufPtrs::from(*cur_fb);
    const bool compact = bk.compact_mode;
    const i32* orig_map = bk.active_orig_idx.ptr;
    const u8* act_p = bk.active.ptr;
    const i32* mp_p = bk.max_ply.ptr;
    const i32* pd_p = bk.ply_done.ptr;
    int* wg = bk.work_gids.data();
    int n_work = 0;
    int n_kept = 0;
    for (int i = 0; i < n_comp; ++i) {
        const int orig = compact ? orig_map[i] : i;
        if (act_p[orig] == 0U) {
            continue;
        }
        if (mp_p[orig] > 0 && pd_p[orig] >= mp_p[orig]) {
            ++n_kept;
        } else {
            wg[n_work++] = i;
        }
    }
    std::atomic<int> act_cnt{0};
    if (n_work > 0) {
        auto run_step = [&](int lo, int hi) {
            int loc = 0;
            for (int wi = lo; wi < hi; ++wi) {
                const int pub_slot = wg[wi];
                const int orig = compact ? orig_map[pub_slot] : pub_slot;
                int act = actions[pub_slot];
                if (actions_are_cand_idx) {
                    const i32* aids =
                        bk.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U;
                    const int lc = cur_pub.lc[static_cast<std::size_t>(pub_slot)];
                    act =
                        (act >= 0 && act < lc && act < 32 && aids[act] >= 0) ? aids[act] : aids[0];
                }
                const int next_ply = bk.ply_done.ptr[orig] + 1;
                const bool final_leaf_ply =
                    (bk.max_ply.ptr[orig] > 0) && (next_ply >= bk.max_ply.ptr[orig]);
                const bool still_active = step_and_check_latch_into(
                    bk,
                    orig,
                    cur_pub,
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
                loc += still_active ? 1 : 0;
            }
            if (loc != 0) {
                act_cnt.fetch_add(loc, std::memory_order_relaxed);
            }
        };
        if (n_work <= kStepSerialMaxWork) {
            run_step(0, n_work);
        } else {
            const int step_chunk = compute_step_chunk(n_work);
            pool_.parallel_for_dynamic(n_work, step_chunk, run_step);
        }
    }
    const int n_act = n_kept + act_cnt.load(std::memory_order_relaxed);
    bk.n_active = n_act;
    const int n_done_roots = collect_newly_done_roots(bk);
    if (n_act <= 0) {
        return StepAndPackResult{0, 0, false, nullptr, nullptr, n_done_roots};
    }
    int b_s = -1;
    int max_b = 0;
    for (int i = 0; i < n_buckets; ++i) {
        const int bi = buckets[i];
        if (bi > max_b) {
            max_b = bi;
        }
        if (bi >= n_act && (b_s < 0 || bi < b_s)) {
            b_s = bi;
        }
    }
    if (b_s < 0) {
        b_s = max_b;
    }
    if (b_s == bk.active_pub_bucket) {
        return StepAndPackResult{n_act, b_s, false, cur_fb, nullptr, n_done_roots};
    }
    if (b_s <= 0 || b_s > bk.capacity || n_act > b_s) {
        throw std::out_of_range(
            "BeliefSearchPool::step_wave_and_pack_pub: "
            "selected bucket out of range"
        );
    }
    // Bucket transition: compact surviving active slots [0..n_comp) -> dst[0..w).
    // Because w <= i at every iteration, updating active_orig_idx[w] = orig is
    // in-place safe.
    i32* src_slots = bk.scratch_act_ids.ptr;
    i32* orig_dst = bk.active_orig_idx.ptr;
    int w = 0;
    for (int i = 0; i < n_comp; ++i) {
        const int orig = compact ? orig_dst[i] : i;
        if (act_p[orig] != 0U) {
            src_slots[w] = i;
            orig_dst[w] = orig;
            ++w;
        }
    }
    // Guaranteed &dst != cur_fb because dst.layout.b_maj == b_s !=
    // bk.active_pub_bucket.
    FlatPartBuffer& dst = bk.get_bucket_pub_buf(b_s);
    const PubBufPtrs dst_pub = PubBufPtrs::from(dst);
    const auto evu = dst_pub.evu;
    const bool has_ext = dst_pub.has_ext;
    const bool has_cf = dst_pub.has_cf;
    const bool is_packed = dst_pub.packed_tok_pub;
    auto copy_range = [&](int lo, int hi) {
        const int copy_hi = std::min(hi, w);
        for (int i = lo; i < copy_hi; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const auto su = static_cast<std::size_t>(src_slots[i]);
            if (is_packed) {
                std::memcpy(
                    dst_pub.tok_meta + iu * static_cast<std::size_t>(kTokMetaU16Elems),
                    cur_pub.tok_meta + su * static_cast<std::size_t>(kTokMetaU16Elems),
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    dst_pub.tok_tile + iu * static_cast<std::size_t>(kTokTileU32Words),
                    cur_pub.tok_tile + su * static_cast<std::size_t>(kTokTileU32Words),
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    dst_pub.tok + iu * 39U * 128U,
                    cur_pub.tok + su * 39U * 128U,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    dst_pub.ext + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    cur_pub.ext + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    dst_pub.cf + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    cur_pub.cf + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(dst_pub.ev + iu * evu, cur_pub.ev + su * evu, evu * sizeof(u32));
            std::memcpy(dst_pub.db + iu * 32U * 16U, cur_pub.db + su * 32U * 16U, 32U * 16U);
            dst_pub.el[iu] = cur_pub.el[su];
            dst_pub.lc[iu] = std::max(cur_pub.lc[su], 1);
        }
        const int pad_lo = std::max(lo, w);
        if (pad_lo < hi) {
            const auto plo = static_cast<std::size_t>(pad_lo);
            const auto pcnt = static_cast<std::size_t>(hi - pad_lo);
            if (is_packed) {
                std::memset(
                    dst_pub.tok_meta + plo * static_cast<std::size_t>(kTokMetaU16Elems),
                    0,
                    pcnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    dst_pub.tok_tile + plo * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    pcnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(dst_pub.tok + plo * 39U * 128U, 0, pcnt * 39U * 128U * sizeof(u16));
            }
            if (has_ext) {
                std::memset(
                    dst_pub.ext + plo * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    dst_pub.cf + plo * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    pcnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(dst_pub.ev + plo * evu, 0, pcnt * evu * sizeof(u32));
            std::memset(dst_pub.db + plo * 32U * 16U, 0, pcnt * 32U * 16U);
            std::memset(dst_pub.el + plo, 0, pcnt * sizeof(i32));
            for (int i = pad_lo; i < hi; ++i) {
                dst_pub.lc[static_cast<std::size_t>(i)] = 1;
            }
        }
    };
    const int work_hi = std::max(w, dst.dirty_maj);
    if (work_hi > 0) {
        if (work_hi <= 128) {
            copy_range(0, work_hi);
        } else {
            const int max_chunk = (work_hi <= 1024) ? 16 : 32;
            const int chunk =
                std::max(8, belief_detail::compute_chunk(work_hi, pool_.num_threads(), max_chunk));
            pool_.parallel_for_dynamic(work_hi, chunk, copy_range);
        }
    }
    dst.dirty_maj = w;
    bk.cur_pub_buf = &dst;
    bk.active_pub_bucket = b_s;
    bk.n_compacted = w;
    bk.compact_mode = true;
    return StepAndPackResult{w, b_s, false, &dst, nullptr, n_done_roots};
}

inline StepAndPackResult BeliefSearchPool::step_wave_and_pack_pub_fast(
    int slot,
    const i32* actions,
    int n_actions,
    bool compact_mode,
    bool actions_are_cand_idx,
    bool auto_step_forced
) {
    if (cached_step_buckets_.empty()) {
        throw std::logic_error(
            "BeliefSearchPool::step_wave_and_pack_pub_fast: "
            "step defaults not configured"
        );
    }
    const int cur_b = slot_bank(slot).active_pub_bucket;
    const int* b_ptr = compact_mode ? cached_step_buckets_.data() : &cur_b;
    const int b_cnt = compact_mode ? static_cast<int>(cached_step_buckets_.size()) : 1;
    return step_wave_and_pack_pub(
        slot,
        actions,
        n_actions,
        actions_are_cand_idx,
        b_ptr,
        b_cnt,
        cached_step_payoff_,
        auto_step_forced
    );
}

}  // namespace hydra3::tpu_host
