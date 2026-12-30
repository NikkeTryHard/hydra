#pragma once

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

// Double-buffered pinned host chunk prefetcher wrapping h3_bc_v72_stream_next.
class BcChunkPrefetcher {
public:
    BcChunkPrefetcher(const H3BcManifest* manifest, const H3BcV72StreamOpts& opts)
        : cap_(std::max<Sz>(1U, opts.chunk_decisions)) {
        for (int i = 0; i < 2; ++i) {
            ck(cudaMallocHost(&bufs_[i], cap_ * sizeof(H3BcV72RawDecision)),
               "bc_v72 pin chunk buf");
        }
        stream_ = h3_bc_v72_stream_open(manifest, &opts);
        if (stream_ == nullptr) {
            free_bufs();
            throw std::runtime_error(
                std::string("h3_bc_v72_stream_open failed: ") + h3_bc_last_error()
            );
        }
        producer_ = std::thread([this]() {
            produce_loop();
        });
    }

    ~BcChunkPrefetcher() {
        stop_and_close();
    }

    BcChunkPrefetcher(const BcChunkPrefetcher&) = delete;
    BcChunkPrefetcher& operator=(const BcChunkPrefetcher&) = delete;

    // Acquires next filled chunk. Returns false on clean EOF or cancel.
    bool acquire(const H3BcV72RawDecision*& ptr_out, Sz& len_out) {
        if (held_slot_ >= 0) {
            release_held();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return cancel_ || ready_count_ > 0 || prod_done_;
        });
        if (cancel_) {
            return false;
        }
        if (ready_count_ == 0) {
            if (!err_msg_.empty()) {
                throw std::runtime_error(err_msg_);
            }
            return false;
        }
        const int slot = read_idx_;
        read_idx_ ^= 1;
        --ready_count_;
        held_slot_ = slot;
        ptr_out = bufs_[slot];
        len_out = lens_[slot];
        return true;
    }

    void release_held() {
        std::lock_guard<std::mutex> lk(mu_);
        if (held_slot_ >= 0) {
            slot_busy_[held_slot_] = false;
            held_slot_ = -1;
            cv_.notify_all();
        }
    }

    // Signals producer and any blocked acquire() caller to stop immediately.
    void cancel() noexcept {
        bool do_cancel = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!cancel_) {
                cancel_ = true;
                do_cancel = true;
            }
        }
        if (do_cancel && stream_ != nullptr) {
            h3_bc_v72_stream_cancel(stream_);
        }
        cv_.notify_all();
    }

private:
    void produce_loop() {
        int write_idx = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, write_idx]() {
                    return cancel_ || !slot_busy_[write_idx];
                });
                if (cancel_) {
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
            }
            H3BcV72ChunkDst dst{};
            dst.decisions = bufs_[write_idx];
            dst.decisions_cap = cap_;
            H3BcChunkMeta meta{};
            const int rc = h3_bc_v72_stream_next(stream_, &dst, &meta);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (cancel_) {
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (rc == 1) {
                    lens_[write_idx] = meta.decisions;
                    slot_busy_[write_idx] = true;
                    ++ready_count_;
                    write_idx ^= 1;
                    cv_.notify_all();
                } else {
                    if (rc < 0) {
                        err_msg_ =
                            std::string("h3_bc_v72_stream_next failed: ") + h3_bc_last_error();
                    }
                    prod_done_ = true;
                    cv_.notify_all();
                    return;
                }
            }
        }
    }

    void free_bufs() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (bufs_[i] != nullptr) {
                (void)cudaFreeHost(bufs_[i]);
                bufs_[i] = nullptr;
            }
        }
    }

    void stop_and_close() noexcept {
        cancel();
        if (producer_.joinable()) {
            producer_.join();
        }
        if (stream_ != nullptr) {
            h3_bc_v72_stream_close(stream_);
            stream_ = nullptr;
        }
        free_bufs();
    }

    Sz cap_ = 0U;
    H3BcV72RawDecision* bufs_[2] = {nullptr, nullptr};
    Sz lens_[2] = {0U, 0U};
    bool slot_busy_[2] = {false, false};
    int read_idx_ = 0;
    int ready_count_ = 0;
    int held_slot_ = -1;
    bool cancel_ = false;
    bool prod_done_ = false;
    std::string err_msg_;
    H3BcV72Stream* stream_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread producer_;
};

// Consumer cursor over BcChunkPrefetcher yielding exact-sized global microbatches (<= max_take).
class BcChunkCursor {
public:
    explicit BcChunkCursor(BcChunkPrefetcher& pf) : pf_(pf) {}

    BcChunkPrefetcher& prefetcher() noexcept {
        return pf_;
    }

    // Populates `out` with up to `want` decisions (stops early only on clean EOF).
    Sz next_batch(std::vector<H3BcV72RawDecision>& out, Sz want) {
        out.clear();
        out.reserve(want);
        while (out.size() < want) {
            if (cur_off_ >= cur_len_) {
                if (!pf_.acquire(cur_ptr_, cur_len_)) {
                    cur_ptr_ = nullptr;
                    cur_len_ = 0U;
                    cur_off_ = 0U;
                    break;
                }
                cur_off_ = 0U;
                if (cur_len_ == 0U) {
                    pf_.release_held();
                    cur_ptr_ = nullptr;
                    continue;
                }
            }
            const Sz take = std::min(want - out.size(), cur_len_ - cur_off_);
            out.insert(out.end(), cur_ptr_ + cur_off_, cur_ptr_ + cur_off_ + take);
            cur_off_ += take;
            if (cur_off_ >= cur_len_) {
                pf_.release_held();
                cur_ptr_ = nullptr;
                cur_len_ = 0U;
                cur_off_ = 0U;
            }
        }
        return out.size();
    }

private:
    BcChunkPrefetcher& pf_;
    const H3BcV72RawDecision* cur_ptr_ = nullptr;
    Sz cur_len_ = 0U;
    Sz cur_off_ = 0U;
};

// Asynchronous 3-slot microbatch prefetcher over BcChunkCursor so Rust chunk refills
// and raw-decision copies overlap GPU compute completely off the main launch thread.
class AsyncBcPrefetcher {
public:
    static constexpr int kQueueSlots = 3;

    AsyncBcPrefetcher(BcChunkCursor& cursor, Sz batch_want)
        : cursor_(cursor), batch_want_(batch_want) {
        for (int i = 0; i < kQueueSlots; ++i) {
            slots_[i].buf.reserve(batch_want_);
        }
        worker_ = std::thread([this]() {
            produce_loop();
        });
    }

    ~AsyncBcPrefetcher() noexcept {
        stop();
    }

    AsyncBcPrefetcher(const AsyncBcPrefetcher&) = delete;
    AsyncBcPrefetcher& operator=(const AsyncBcPrefetcher&) = delete;

    // Pops next sequential microbatch into `out` via O(1) swap. Returns 0 on clean EOF.
    Sz pop(std::vector<H3BcV72RawDecision>& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() {
            return count_ > 0 || done_;
        });
        if (count_ == 0) {
            out.clear();
            return 0U;
        }
        Slot& sl = slots_[head_];
        std::exception_ptr err = sl.err;
        const Sz got = sl.got;
        const bool is_eof = sl.eof;
        sl.err = nullptr;
        sl.got = 0U;
        sl.eof = false;
        if (!err && !is_eof) {
            out.swap(sl.buf);
        } else {
            out.clear();
        }
        head_ = (head_ + 1) % kQueueSlots;
        --count_;
        lk.unlock();
        cv_.notify_all();
        if (err) {
            std::rethrow_exception(err);
        }
        return is_eof ? 0U : got;
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cursor_.prefetcher().cancel();
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

private:
    struct Slot {
        std::vector<H3BcV72RawDecision> buf;
        Sz got = 0U;
        bool eof = false;
        std::exception_ptr err = nullptr;
    };

    void produce_loop() {
        for (;;) {
            int dst_idx = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() {
                    return stop_ || count_ < kQueueSlots;
                });
                if (stop_) {
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                dst_idx = tail_;
            }
            Sz got = 0U;
            std::exception_ptr err = nullptr;
            try {
                got = cursor_.next_batch(slots_[dst_idx].buf, batch_want_);
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) {
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (err) {
                    slots_[dst_idx].got = 0U;
                    slots_[dst_idx].eof = true;
                    slots_[dst_idx].err = err;
                    tail_ = (tail_ + 1) % kQueueSlots;
                    ++count_;
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                if (got == 0U) {
                    slots_[dst_idx].got = 0U;
                    slots_[dst_idx].eof = true;
                    slots_[dst_idx].err = nullptr;
                    tail_ = (tail_ + 1) % kQueueSlots;
                    ++count_;
                    done_ = true;
                    cv_.notify_all();
                    return;
                }
                slots_[dst_idx].got = got;
                slots_[dst_idx].eof = false;
                slots_[dst_idx].err = nullptr;
                tail_ = (tail_ + 1) % kQueueSlots;
                ++count_;
                cv_.notify_all();
            }
        }
    }

    BcChunkCursor& cursor_;
    Sz batch_want_ = 0U;
    Slot slots_[kQueueSlots];
    int head_ = 0;
    int tail_ = 0;
    int count_ = 0;
    bool stop_ = false;
    bool done_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

struct BcTrainerContext;

struct BcEpochStream {
    H3BcV72StreamOpts sopts{};
    BcChunkPrefetcher prefetcher;
    BcChunkCursor cursor;
    AsyncBcPrefetcher async_pf;
    bool has_primed = false;
    bool epoch_eof = false;
    int primed_slot = 0;
    Sz primed_got = 0U;

    static H3BcV72StreamOpts make_opts(
        const V72BcConfig& cfg,
        int ep,
        Sz eff_chunk_dec,
        Sz eff_reservoir
    );
    BcEpochStream(
        const H3BcManifest* manifest,
        const V72BcConfig& cfg,
        int ep,
        Sz global_mb,
        Sz eff_chunk_dec,
        Sz eff_reservoir
    );
    bool prime_next_batch(BcTrainerContext& ctx, int target_slot);
};

#endif

}  // namespace hydra3::v72
