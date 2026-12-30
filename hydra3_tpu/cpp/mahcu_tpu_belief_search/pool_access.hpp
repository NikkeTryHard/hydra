#pragma once

#include "pool_lifecycle.hpp"

namespace hydra3::tpu_host {

inline SearchSlotBank& BeliefSearchPool::slot_bank(int slot) {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
        throw std::out_of_range("BeliefSearchPool: slot out of range");
    }
    return slots_[static_cast<std::size_t>(slot)];
}

inline const SearchSlotBank& BeliefSearchPool::slot_bank(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
        throw std::out_of_range("BeliefSearchPool: slot out of range");
    }
    return slots_[static_cast<std::size_t>(slot)];
}

inline int BeliefSearchPool::num_slots() const noexcept {
    return static_cast<int>(slots_.size());
}

inline const Tables& BeliefSearchPool::tables() const noexcept {
    return tables_;
}

inline const RuleConfig& BeliefSearchPool::rules() const noexcept {
    return rules_;
}

inline const V72EncodeMeta& BeliefSearchPool::meta() const noexcept {
    return meta_;
}

inline int BeliefSearchPool::batch_size() const noexcept {
    return batch_size_;
}

inline int BeliefSearchPool::num_threads() const noexcept {
    return pool_.num_threads();
}

inline int BeliefSearchPool::wire_version() const noexcept {
    return wire_version_;
}

inline int BeliefSearchPool::max_events() const noexcept {
    return max_events_;
}

inline bool BeliefSearchPool::packed_tok_pub() const noexcept {
    return packed_tok_pub_;
}

inline WorkPool& BeliefSearchPool::pool() noexcept {
    return pool_;
}

inline int BeliefSearchPool::count_steppable_active(int slot) const {
    const auto& bk = slot_bank(slot);
    int cnt = 0;
    for (int lane = 0; lane < bk.n_lanes; ++lane) {
        if (bk.active.ptr[lane] != 0U &&
            (bk.max_ply.ptr[lane] <= 0 || bk.ply_done.ptr[lane] < bk.max_ply.ptr[lane])) {
            ++cnt;
        }
    }
    return cnt;
}

inline int BeliefSearchPool::count_nonhero_active(int slot) const {
    const auto& bk = slot_bank(slot);
    int cnt = 0;
    for (int lane = 0; lane < bk.n_lanes; ++lane) {
        if (bk.active.ptr[lane] != 0U && bk.actor_seat.ptr[lane] != bk.root_seat.ptr[lane]) {
            ++cnt;
        }
    }
    return cnt;
}

inline int BeliefSearchPool::compute_step_chunk(int n_work) const noexcept {
    if (n_work <= kStepSerialMaxWork) {
        return std::max(1, n_work);
    }
    const int n_threads = pool_.num_threads();
    const int eff_t = std::max(1, std::min(n_threads, (n_work + 15) / 16));
    if (eff_t < n_threads) {
        // WorkPool::parallel_for_dynamic caps woken workers to ceil(n_work / chunk)
        // - 1. Sizing chunk = ceil(n_work / eff_t) caps active threads to <= eff_t
        // so tail plies (e.g. 49..272 lanes on an 18T pool) never thrash idle
        // workers on tiny chunks.
        return std::max(1, (n_work + eff_t - 1) / eff_t);
    }
    if (n_work <= 384) {
        return 2;
    }
    if (n_work <= 1024) {
        return 4;
    }
    return std::max(4, belief_detail::compute_chunk(n_work, n_threads, (n_work <= 2048) ? 8 : 16));
}

inline int BeliefSearchPool::select_cached_bucket(int n_act) const noexcept {
    if (n_act <= 0) {
        return 0;
    }
    int b_s = -1;
    int max_b = 0;
    for (const int bi : cached_step_buckets_) {
        if (bi > max_b) {
            max_b = bi;
        }
        if (bi >= n_act && (b_s < 0 || bi < b_s)) {
            b_s = bi;
        }
    }
    return (b_s >= 0) ? b_s : max_b;
}

inline FlatPartBuffer& BeliefSearchPool::get_coalesce_pub_buf(int dst_bucket) {
    for (auto& entry : coalesce_pub_cache_) {
        if (entry->layout.b_maj == dst_bucket && entry->layout.b_min == 0 &&
            entry->layout.wire_version == wire_version_ &&
            entry->layout.packed_tok_pub == packed_tok_pub_) {
            return *entry;
        }
    }
    auto buf = std::make_unique<FlatPartBuffer>();
    buf->init(dst_bucket, 0, wire_version_, packed_tok_pub_);
    auto* lc_d = reinterpret_cast<i32*>(
        buf->flat_u32.ptr + buf->layout.meta_i32.start + static_cast<std::size_t>(dst_bucket)
    );
    std::fill_n(lc_d, static_cast<std::size_t>(dst_bucket), 1);
    buf->dirty_maj = 0;
    FlatPartBuffer& ref = *buf;
    coalesce_pub_cache_.push_back(std::move(buf));
    return ref;
}

}  // namespace hydra3::tpu_host
