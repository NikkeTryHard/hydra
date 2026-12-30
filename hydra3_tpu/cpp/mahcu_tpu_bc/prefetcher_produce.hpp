#pragma once
#ifdef HYDRA3_HAS_BC_RUST

#include "prefetcher_pad.hpp"

namespace hydra3::tpu_host {

inline void BcTpuPrefetcher::consume_privq_prefix(
    std::vector<H3BcV72RawDecision>& pq_accum,
    std::size_t& pq_head,
    std::size_t count
) {
    pq_head += count;
    if (pq_head >= pq_accum.size()) {
        pq_accum.clear();
        pq_head = 0U;
    } else if (pq_head * 2U >= pq_accum.size() || pq_head >= 4096U) {
        pq_accum.erase(pq_accum.begin(), pq_accum.begin() + static_cast<std::ptrdiff_t>(pq_head));
        pq_head = 0U;
    }
}

inline bool BcTpuPrefetcher::flush_privq_batch(
    const H3BcV72RawDecision* src,
    int count,
    bool blocking
) {
    struct PrivqFillingGuard {
        BcTpuPrefetcher* self = nullptr;
        int slot_id = -1;

        ~PrivqFillingGuard() {
            if (self != nullptr && slot_id >= 0) {
                self->return_unused_privq_slot(slot_id);
            }
        }

        void dismiss() noexcept {
            slot_id = -1;
        }
    };

    if (count <= 0) {
        return false;
    }
    const int pq_slot_id = blocking ? acquire_free_privq_slot() : try_acquire_free_privq_slot();
    if (pq_slot_id < 0) {
        return false;
    }
    PrivqFillingGuard pfg{this, pq_slot_id};
    auto& pq_sl = pq_slots_[static_cast<std::size_t>(pq_slot_id)];

    const auto t_e0 = std::chrono::steady_clock::now();
    const SliceEncodeStats enc_stats = encode_privq_slice_parallel(src, count, pq_sl);
    if (count < privq_batch_size_) {
        pad_privq_tail_rows(pq_sl, count);
    }
    const auto t_e1 = std::chrono::steady_clock::now();
    const double encode_ms = std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

    if (is_stopped()) {
        return false;
    }
    pq_sl.valid_count = count;
    pq_sl.mismatches = enc_stats.mismatches;
    pq_sl.encode_ms = encode_ms;
    pq_slot_cand_overflow_[static_cast<std::size_t>(pq_slot_id)] = enc_stats.cand_overflow_count;
    if (enc_stats.cand_overflow_count != 0ULL) {
        cand_overflow_total_.fetch_add(enc_stats.cand_overflow_count, std::memory_order_release);
    }
    pfg.dismiss();
    publish_ready_privq_slot(pq_slot_id);
    return true;
}

inline void BcTpuPrefetcher::drain_full_privq_nonblocking(
    std::vector<H3BcV72RawDecision>& pq_accum,
    std::size_t& pq_head
) {
    const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
    while ((pq_accum.size() - pq_head) >= pq_bs && !is_stopped()) {
        if (!flush_privq_batch(pq_accum.data() + pq_head, privq_batch_size_, false)) {
            break;
        }
        consume_privq_prefix(pq_accum, pq_head, pq_bs);
    }
}

inline int BcTpuPrefetcher::acquire_free_slot_with_privq_drain(
    std::vector<H3BcV72RawDecision>& pq_accum,
    std::size_t& pq_head
) {
    while (true) {
        if (privq_batch_size_ > 0) {
            drain_full_privq_nonblocking(pq_accum, pq_head);
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_) {
            return -1;
        }
        const int actor_sid = try_acquire_free_actor_slot_locked();
        if (actor_sid >= 0) {
            return actor_sid;
        }
        const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
        cv_.wait(lk, [this, &pq_accum, pq_head, pq_bs]() {
            if (stop_) {
                return true;
            }
            if (has_free_actor_slot_locked()) {
                return true;
            }
            if (privq_batch_size_ > 0 && (pq_accum.size() - pq_head) >= pq_bs &&
                has_free_privq_slot_locked()) {
                return true;
            }
            return false;
        });
    }
}

inline bool BcTpuPrefetcher::refill_chunk(double& rust_ms, bool& epoch_done) {
    const auto t_r0 = std::chrono::steady_clock::now();
    H3BcV72ChunkDst dst{};
    dst.decisions = chunk_buf_.data();
    dst.decisions_cap = chunk_buf_.size();
    H3BcChunkMeta meta{};
    const int rc = h3_bc_v72_stream_next(prod_stream_, &dst, &meta);
    const auto t_r1 = std::chrono::steady_clock::now();
    rust_ms += std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
    if (is_stopped()) {
        return false;
    }
    if (rc < 0) {
        throw std::runtime_error(
            std::string("BcTpuPrefetcher: h3_bc_v72_stream_next failed: ") + h3_bc_last_error()
        );
    }
    if (rc == 0) {
        epoch_done = true;
        return false;
    }
    chunk_len_ = meta.decisions;
    chunk_off_ = 0U;
    return true;
}

inline void BcTpuPrefetcher::produce_loop() noexcept {
    struct FillingGuard {
        BcTpuPrefetcher* self = nullptr;
        int slot_id = -1;

        ~FillingGuard() {
            if (self != nullptr && slot_id >= 0) {
                self->return_unused_slot(slot_id);
            }
        }

        void dismiss() noexcept {
            slot_id = -1;
        }
    };

    try {
        const int n_epochs = cfg_.is_val ? 1 : cfg_.epochs;
        std::vector<H3BcV72RawDecision> actor_raw;
        actor_raw.reserve(static_cast<std::size_t>(batch_size_));
        std::vector<H3BcV72RawDecision> privq_accum;
        std::size_t pq_head = 0U;
        if (privq_batch_size_ > 0) {
            privq_accum.reserve(static_cast<std::size_t>(privq_batch_size_) * 2U);
        }
        std::uint64_t carry_dropped_forced = 0ULL;

        for (int ep = 0; ep < n_epochs; ++ep) {
            if (is_stopped()) {
                break;
            }
            if (!open_epoch_stream(ep)) {
                break;
            }
            chunk_len_ = 0U;
            chunk_off_ = 0U;
            bool epoch_done = false;

            while (!epoch_done && !is_stopped()) {
                const int slot_id = acquire_free_slot_with_privq_drain(privq_accum, pq_head);
                if (slot_id < 0) {
                    break;
                }
                FillingGuard fg{this, slot_id};
                auto& sl = slots_[static_cast<std::size_t>(slot_id)];
                actor_raw.clear();
                std::uint64_t batch_dropped_forced = carry_dropped_forced;
                carry_dropped_forced = 0ULL;
                double rust_ms = 0.0;
                double encode_ms = 0.0;

                while (actor_raw.size() < static_cast<std::size_t>(batch_size_) && !epoch_done &&
                       !is_stopped()) {
                    if (chunk_off_ >= chunk_len_) {
                        if (!refill_chunk(rust_ms, epoch_done)) {
                            break;
                        }
                        if (chunk_len_ == 0U) {
                            continue;
                        }
                    }
                    while (chunk_off_ < chunk_len_ &&
                           actor_raw.size() < static_cast<std::size_t>(batch_size_)) {
                        const H3BcV72RawDecision& raw = chunk_buf_[chunk_off_++];
                        if (drop_forced_ && raw.forced != 0U) {
                            ++batch_dropped_forced;
                            continue;
                        }
                        actor_raw.push_back(raw);
                        if (privq_batch_size_ > 0 && raw.critic_keep != 0U && raw.forced == 0U) {
                            privq_accum.push_back(raw);
                        }
                    }
                }

                // Absorb any forced rows immediately trailing a full Actor batch so
                // exact- multiple epochs never drop trailing dropped_forced counts at
                // EOF.
                if (drop_forced_ && !actor_raw.empty() && !epoch_done && !is_stopped()) {
                    while (!epoch_done && !is_stopped()) {
                        if (chunk_off_ >= chunk_len_) {
                            if (!refill_chunk(rust_ms, epoch_done)) {
                                break;
                            }
                            if (chunk_len_ == 0U) {
                                continue;
                            }
                        }
                        if (chunk_buf_[chunk_off_].forced != 0U) {
                            ++batch_dropped_forced;
                            ++chunk_off_;
                        } else {
                            break;
                        }
                    }
                }

                if (is_stopped()) {
                    break;
                }
                if (actor_raw.empty()) {
                    carry_dropped_forced += batch_dropped_forced;
                    break;
                }

                const int filled = static_cast<int>(actor_raw.size());
                const auto t_e0 = std::chrono::steady_clock::now();
                const SliceEncodeStats enc_stats =
                    encode_slice_parallel(actor_raw.data(), filled, sl, 0);
                if (filled < batch_size_) {
                    pad_tail_rows(sl, filled);
                }
                const auto t_e1 = std::chrono::steady_clock::now();
                encode_ms += std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

                sl.valid_count = filled;
                sl.mismatches = enc_stats.mismatches;
                sl.dropped_forced = batch_dropped_forced;
                sl.rust_ms = rust_ms;
                sl.encode_ms = encode_ms;
                slot_cand_overflow_[static_cast<std::size_t>(slot_id)] =
                    enc_stats.cand_overflow_count;

                if (privq_batch_size_ > 0) {
                    drain_full_privq_nonblocking(privq_accum, pq_head);
                }
                if (is_stopped()) {
                    break;
                }
                if (enc_stats.cand_overflow_count != 0ULL) {
                    cand_overflow_total_.fetch_add(
                        enc_stats.cand_overflow_count,
                        std::memory_order_release
                    );
                }
                fg.dismiss();
                publish_ready_slot(slot_id);
            }

            close_epoch_stream();
        }

        // Publish Actor EOF immediately before blocking-draining remaining
        // compacted PrivQ batches so consumers that drain Actor to EOF before
        // draining trailing PrivQ never deadlock against a full PrivQ ring buffer.
        {
            std::lock_guard<std::mutex> lk(mu_);
            actor_eof_ = true;
        }
        cv_.notify_all();

        if (privq_batch_size_ > 0 && !is_stopped()) {
            const auto pq_bs = static_cast<std::size_t>(privq_batch_size_);
            while ((privq_accum.size() - pq_head) >= pq_bs && !is_stopped()) {
                if (!flush_privq_batch(privq_accum.data() + pq_head, privq_batch_size_, true)) {
                    break;
                }
                consume_privq_prefix(privq_accum, pq_head, pq_bs);
            }
            const std::size_t rem = privq_accum.size() - pq_head;
            if (rem > 0U && rem < pq_bs && !is_stopped()) {
                (void)flush_privq_batch(privq_accum.data() + pq_head, static_cast<int>(rem), true);
                privq_accum.clear();
                pq_head = 0U;
            }
        }
    } catch (...) {
        close_epoch_stream();
        std::lock_guard<std::mutex> lk(mu_);
        if (!stop_ && !prod_err_) {
            prod_err_ = std::current_exception();
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        actor_eof_ = true;
        prod_eof_ = true;
    }
    cv_.notify_all();
}

}  // namespace hydra3::tpu_host
#endif  // HYDRA3_HAS_BC_RUST
