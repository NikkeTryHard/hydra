#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "prefetcher_decl.hpp"

namespace hydra3::tpu_host {

inline BcTpuPrefetcher::BcTpuPrefetcher(BcTpuPrefetcherConfig cfg)
    : cfg_(std::move(cfg)),
      batch_size_(cfg_.batch_size),
      wire_version_(cfg_.wire_version),
      max_events_(cfg_.max_events),
      max_cands_(cfg_.max_cands),
      drop_forced_(cfg_.is_val ? false : cfg_.drop_forced),
      privq_batch_size_(cfg_.is_val ? 0 : cfg_.privq_batch_size),
      augment_mode_(cfg_.is_val ? 0 : cfg_.augment_mode),
      eff_chunk_dec_(std::max<std::size_t>(1U, cfg_.chunk_decisions)),
      encode_pool_(std::max(1, cfg_.encode_workers)) {
    if (batch_size_ <= 0) {
        throw std::invalid_argument("BcTpuPrefetcher: batch_size must be > 0");
    }
    if (wire_version_ != mahcu::kWireVersionV72 && wire_version_ != mahcu::kWireVersionV73 &&
        wire_version_ != kTpuWireVersionV8) {
        throw std::invalid_argument(
            "BcTpuPrefetcher: wire_version must be 6 "
            "(v7.2), 7 (v7.3), or 8 (v6_ext16)"
        );
    }
    if (max_events_ <= 0) {
        throw std::invalid_argument("BcTpuPrefetcher: max_events must be > 0");
    }
    if (max_cands_ <= 0 || max_cands_ > mahcu::kActionDescriptorCountV71) {
        throw std::invalid_argument("BcTpuPrefetcher: max_cands must be in [1, 125]");
    }
    if (!cfg_.is_val && cfg_.epochs <= 0) {
        throw std::invalid_argument("BcTpuPrefetcher: epochs must be >= 1");
    }
    if (cfg_.privq_batch_size < 0) {
        throw std::invalid_argument("privq_batch_size must be >= 0");
    }
    if (!cfg_.is_val && cfg_.privq_batch_size > 0 && !cfg_.critic_subsample_kyoku) {
        throw std::invalid_argument("privq_batch_size > 0 requires critic_subsample_kyoku=true");
    }
    if (cfg_.augment_mode < 0 || cfg_.augment_mode > 2) {
        throw std::invalid_argument("BcTpuPrefetcher: augment_mode must be in [0, 2]");
    }

    std::string tbl_err;
    if (!mahcu::load_tables(cfg_.tables_dir, table_set_, tbl_err)) {
        throw std::runtime_error(
            "BcTpuPrefetcher: failed to load MahCu tables from " + cfg_.tables_dir + ": " + tbl_err
        );
    }
    tables_ = table_set_.view;
    rules_ = mahcu::RuleConfig::tenhou_houou();
    meta_ = mahcu::V72EncodeMeta{};
    meta_.privq_factorization_a = cfg_.privq_factorization_a;

    const bc_detail::ResolvedCorpusArgs cargs =
        bc_detail::resolve_corpus_dirs(cfg_.train_dirs, cfg_.val_dirs);
    H3BcManifestSummary msum{};
    manifest_.reset(h3_bc_index_corpus_filtered(
        cargs.root_dir.c_str(),
        cfg_.seed,
        0U,
        cfg_.manifest_cache.empty() ? nullptr : cfg_.manifest_cache.c_str(),
        cargs.allow_dirs_csv.empty() ? nullptr : cargs.allow_dirs_csv.c_str(),
        cargs.val_dirs_csv.empty() ? nullptr : cargs.val_dirs_csv.c_str(),
        cfg_.tenhou_00a9_only ? 1 : 0,
        &msum
    ));
    if (manifest_.get() == nullptr) {
        throw std::runtime_error(
            std::string("BcTpuPrefetcher: h3_bc_index_corpus_filtered failed: ") +
            h3_bc_last_error()
        );
    }
    summary_.train_games = msum.train_count;
    summary_.val_games = msum.val_count;

    if (!cfg_.is_val && summary_.train_games == 0U) {
        throw std::runtime_error("BcTpuPrefetcher: corpus manifest contains 0 training games");
    }

    const bool alloc_actor_priv_extra = (privq_batch_size_ == 0);
    for (int s = 0; s < kSlots; ++s) {
        slots_[static_cast<std::size_t>(s)]
            .allocate(batch_size_, wire_version_, max_events_, max_cands_, alloc_actor_priv_extra);
        slot_cand_overflow_[static_cast<std::size_t>(s)] = 0ULL;
        slot_state_[static_cast<std::size_t>(s)] = SlotState::kFree;
    }
    if (privq_batch_size_ > 0) {
        for (int s = 0; s < kPrivqSlots; ++s) {
            pq_slots_[static_cast<std::size_t>(s)]
                .allocate(privq_batch_size_, wire_version_, max_events_, max_cands_);
            pq_slot_cand_overflow_[static_cast<std::size_t>(s)] = 0ULL;
            pq_slot_state_[static_cast<std::size_t>(s)] = SlotState::kFree;
        }
    }

    if (cfg_.is_val && summary_.val_games == 0U) {
        actor_eof_ = true;
        prod_eof_ = true;
        return;
    }

    chunk_buf_.resize(eff_chunk_dec_);
    producer_ = std::thread([this]() {
        produce_loop();
    });
}

inline BcTpuPrefetcher::~BcTpuPrefetcher() noexcept {
    close();
}

inline BcTpuManifestSummary BcTpuPrefetcher::manifest_summary() const noexcept {
    return summary_;
}

inline int BcTpuPrefetcher::batch_size() const noexcept {
    return batch_size_;
}

inline int BcTpuPrefetcher::wire_version() const noexcept {
    return wire_version_;
}

inline int BcTpuPrefetcher::max_events() const noexcept {
    return max_events_;
}

inline int BcTpuPrefetcher::max_cands() const noexcept {
    return max_cands_;
}

inline bool BcTpuPrefetcher::drop_forced() const noexcept {
    return drop_forced_;
}

inline int BcTpuPrefetcher::privq_batch_size() const noexcept {
    return privq_batch_size_;
}

inline int BcTpuPrefetcher::augment_mode() const noexcept {
    return augment_mode_;
}

inline const BcTpuSlotBuffers& BcTpuPrefetcher::slot_buffers(int slot_id) const {
    if (slot_id < 0 || slot_id >= kSlots) {
        throw std::out_of_range("BcTpuPrefetcher: invalid slot_id");
    }
    return slots_[static_cast<std::size_t>(slot_id)];
}

inline const BcTpuPrivqSlotBuffers& BcTpuPrefetcher::privq_slot_buffers(int slot_id) const {
    if (slot_id < 0 || slot_id >= kPrivqSlots) {
        throw std::out_of_range("BcTpuPrefetcher: invalid privq slot_id");
    }
    return pq_slots_[static_cast<std::size_t>(slot_id)];
}

inline std::uint64_t BcTpuPrefetcher::slot_cand_overflow(int slot_id) const {
    if (slot_id < 0 || slot_id >= kSlots) {
        throw std::out_of_range("BcTpuPrefetcher: invalid slot_id");
    }
    return slot_cand_overflow_[static_cast<std::size_t>(slot_id)];
}

inline std::uint64_t BcTpuPrefetcher::privq_slot_cand_overflow(int slot_id) const {
    if (slot_id < 0 || slot_id >= kPrivqSlots) {
        throw std::out_of_range("BcTpuPrefetcher: invalid privq slot_id");
    }
    return pq_slot_cand_overflow_[static_cast<std::size_t>(slot_id)];
}

inline std::uint64_t BcTpuPrefetcher::cand_overflow_total() const noexcept {
    return cand_overflow_total_.load(std::memory_order_acquire);
}

inline int BcTpuPrefetcher::pop_batch_slot() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this]() {
        return stop_ || ready_count_ > 0 || actor_eof_ || prod_eof_ || static_cast<bool>(prod_err_);
    });
    if (stop_) {
        return -1;
    }
    if (ready_count_ > 0) {
        const int slot_id = ready_queue_[static_cast<std::size_t>(ready_head_)];
        ready_head_ = (ready_head_ + 1) % kSlots;
        --ready_count_;
        slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kInUse;
        return slot_id;
    }
    if (prod_err_) {
        std::exception_ptr err = prod_err_;
        prod_err_ = nullptr;
        lk.unlock();
        std::rethrow_exception(err);
    }
    return -1;
}

inline void BcTpuPrefetcher::release_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= kSlots) {
        throw std::out_of_range("BcTpuPrefetcher::release_slot: slot_id out of range");
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
            return;
        }
        if (slot_state_[static_cast<std::size_t>(slot_id)] != SlotState::kInUse) {
            throw std::logic_error("BcTpuPrefetcher::release_slot: slot is not currently held");
        }
        slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
    }
    cv_.notify_all();
}

inline int BcTpuPrefetcher::pop_privq_batch_slot(bool wait) {
    if (privq_batch_size_ <= 0) {
        return -1;
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (wait) {
        cv_.wait(lk, [this]() {
            return stop_ || pq_ready_count_ > 0 || prod_eof_ || static_cast<bool>(prod_err_);
        });
    }
    if (stop_) {
        return -1;
    }
    if (pq_ready_count_ > 0) {
        const int slot_id = pq_ready_queue_[static_cast<std::size_t>(pq_ready_head_)];
        pq_ready_head_ = (pq_ready_head_ + 1) % kPrivqSlots;
        --pq_ready_count_;
        pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kInUse;
        return slot_id;
    }
    if (prod_err_) {
        std::exception_ptr err = prod_err_;
        prod_err_ = nullptr;
        lk.unlock();
        std::rethrow_exception(err);
    }
    return -1;
}

inline void BcTpuPrefetcher::release_privq_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= kPrivqSlots) {
        throw std::out_of_range("BcTpuPrefetcher::release_privq_slot: slot_id out of range");
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
            return;
        }
        if (pq_slot_state_[static_cast<std::size_t>(slot_id)] != SlotState::kInUse) {
            throw std::logic_error(
                "BcTpuPrefetcher::release_privq_slot: slot is not currently held"
            );
        }
        pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
    }
    cv_.notify_all();
}

inline void BcTpuPrefetcher::close() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    {
        std::lock_guard<std::mutex> slk(stream_mu_);
        if (active_stream_ != nullptr) {
            h3_bc_v72_stream_cancel(active_stream_);
        }
    }
    cv_.notify_all();
    if (producer_.joinable()) {
        producer_.join();
    }
    close_epoch_stream();
    manifest_.reset();
}

inline bool BcTpuPrefetcher::is_stopped() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stop_;
}

inline bool BcTpuPrefetcher::has_free_actor_slot_locked() const noexcept {
    for (int s = 0; s < kSlots; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
            return true;
        }
    }
    return false;
}

inline int BcTpuPrefetcher::try_acquire_free_actor_slot_locked() noexcept {
    for (int off = 0; off < kSlots; ++off) {
        const int s = (next_write_hint_ + off) % kSlots;
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
            slot_state_[static_cast<std::size_t>(s)] = SlotState::kFilling;
            next_write_hint_ = (s + 1) % kSlots;
            return s;
        }
    }
    return -1;
}

inline bool BcTpuPrefetcher::has_free_privq_slot_locked() const noexcept {
    for (int s = 0; s < kPrivqSlots; ++s) {
        if (pq_slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
            return true;
        }
    }
    return false;
}

inline int BcTpuPrefetcher::try_acquire_free_privq_slot_locked() noexcept {
    for (int off = 0; off < kPrivqSlots; ++off) {
        const int s = (pq_next_write_hint_ + off) % kPrivqSlots;
        if (pq_slot_state_[static_cast<std::size_t>(s)] == SlotState::kFree) {
            pq_slot_state_[static_cast<std::size_t>(s)] = SlotState::kFilling;
            pq_next_write_hint_ = (s + 1) % kPrivqSlots;
            return s;
        }
    }
    return -1;
}

inline int BcTpuPrefetcher::acquire_free_privq_slot() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this]() {
        return stop_ || has_free_privq_slot_locked();
    });
    if (stop_) {
        return -1;
    }
    return try_acquire_free_privq_slot_locked();
}

inline int BcTpuPrefetcher::try_acquire_free_privq_slot() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) {
        return -1;
    }
    return try_acquire_free_privq_slot_locked();
}

inline void BcTpuPrefetcher::return_unused_slot(int slot_id) noexcept {
    if (slot_id < 0 || slot_id >= kSlots) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
    }
    cv_.notify_all();
}

inline void BcTpuPrefetcher::return_unused_privq_slot(int slot_id) noexcept {
    if (slot_id < 0 || slot_id >= kPrivqSlots) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
    }
    cv_.notify_all();
}

inline void BcTpuPrefetcher::publish_ready_slot(int slot_id) noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
            return;
        }
        const int tail = (ready_head_ + ready_count_) % kSlots;
        ready_queue_[static_cast<std::size_t>(tail)] = slot_id;
        ++ready_count_;
        slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kReady;
    }
    cv_.notify_all();
}

inline void BcTpuPrefetcher::publish_ready_privq_slot(int slot_id) noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kFree;
            return;
        }
        const int tail = (pq_ready_head_ + pq_ready_count_) % kPrivqSlots;
        pq_ready_queue_[static_cast<std::size_t>(tail)] = slot_id;
        ++pq_ready_count_;
        pq_slot_state_[static_cast<std::size_t>(slot_id)] = SlotState::kReady;
    }
    cv_.notify_all();
}

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
