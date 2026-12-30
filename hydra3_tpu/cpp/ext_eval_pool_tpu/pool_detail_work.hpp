#pragma once

namespace hydra3::tpu_ext {
namespace ext_pool_detail {
class ExtWorkPool {
public:
    explicit ExtWorkPool(int n_threads) : n_(std::max(1, n_threads)) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int t = 1; t < n_; ++t) {
                workers_.emplace_back([this, t] {
                    worker_main(t);
                });
            }
        }
    }

    ~ExtWorkPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1U, std::memory_order_release);
            epoch_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }
    }

    ExtWorkPool(const ExtWorkPool&) = delete;
    ExtWorkPool& operator=(const ExtWorkPool&) = delete;

    template <typename Fn>
    void parallel_for_indexed(int total, int chunk, const Fn& fn) {
        if (total <= 0) {
            return;
        }
        const int eff_chunk = std::max(1, chunk);
        if (n_ <= 1 || total <= eff_chunk) {
            fn(0, 0, total);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(
                expected,
                true,
                std::memory_order_acq_rel,
                std::memory_order_acquire
            )) {
            throw std::logic_error("ExtWorkPool: concurrent or nested reentrancy detected");
        }

        struct BusyGuard {
            std::atomic<bool>& flag;

            ~BusyGuard() {
                flag.store(false, std::memory_order_release);
            }
        } guard{busy_};

        job_ctx_ = static_cast<const void*>(&fn);
        job_trampoline_ = [](const void* ctx, int wid, int lo, int hi) {
            (*static_cast<const Fn*>(ctx))(wid, lo, hi);
        };
        total_ = total;
        chunk_ = eff_chunk;
        first_exc_ = nullptr;
        next_.store(0, std::memory_order_relaxed);
        remaining_.store(n_ - 1, std::memory_order_release);

        epoch_.fetch_add(1U, std::memory_order_release);
        epoch_.notify_all();

        run_loop(0);

        int rem = remaining_.load(std::memory_order_acquire);
        for (int spin = 0; rem > 0 && spin < 256; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
            rem = remaining_.load(std::memory_order_acquire);
        }
        while (rem > 0) {
            remaining_.wait(rem, std::memory_order_acquire);
            rem = remaining_.load(std::memory_order_acquire);
        }
        if (first_exc_) {
            std::exception_ptr ex = first_exc_;
            first_exc_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    template <typename Fn>
    void parallel_for_dynamic(int total, int chunk, const Fn& fn) {
        parallel_for_indexed(total, chunk, [&](int /*wid*/, int lo, int hi) {
            fn(lo, hi);
        });
    }

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

private:
    void worker_main(int wid) {
        std::uint32_t seen = 0U;
        while (true) {
            std::uint32_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int spin = 0; spin < 256 && cur == seen; ++spin) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            while (cur == seen) {
                epoch_.wait(seen, std::memory_order_acquire);
                cur = epoch_.load(std::memory_order_acquire);
            }
            seen = cur;
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            run_loop(wid);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining_.notify_one();
            }
        }
    }

    void run_loop(int wid) noexcept {
        const int tot = total_;
        const int ch = chunk_;
        const void* ctx = job_ctx_;
        auto tramp = job_trampoline_;
        try {
            while (true) {
                const int lo = next_.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= tot) {
                    break;
                }
                const int hi = std::min(lo + ch, tot);
                tramp(ctx, wid, lo, hi);
            }
        } catch (...) {
            next_.store(tot, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    int n_ = 1;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<std::uint32_t> epoch_{0U};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> next_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::mutex exc_mu_;
    std::exception_ptr first_exc_{};
    int total_ = 0;
    int chunk_ = 8;
    const void* job_ctx_ = nullptr;
    void (*job_trampoline_)(const void*, int, int, int) = nullptr;
};

struct alignas(64) WorkerCombatAccum {
    std::array<std::array<std::uint64_t, kExtCombatSlots>, 2> cb{};
};

struct alignas(64) WorkerSh3CacheTag {
    int last_job = -1;
};

struct MortalSh3D1Owner {
    int job_idx = 0;
    int cand_idx = 0;
};

struct MortalEncodeTarget {
    const int* lanes = nullptr;
    const int* dst_slots = nullptr;
    int n_nn = 0;
    std::uint32_t* obs_bin = nullptr;
    float* obs_cont = nullptr;
    float* obs_unpacked = nullptr;
    std::uint8_t* mask46 = nullptr;
};

struct HeroEncodeTarget {
    const int* lanes = nullptr;
    const int* dst_slots = nullptr;
    const std::uint8_t* slot_policy = nullptr;
    int n_hero = 0;
    int wire_version = mahcu::kWireVersionV72;
    int wire_version_b = mahcu::kWireVersionV72;
    int max_events = mahcu::kMaxEventsV72;
    mahcu::u16* tok_pad128 = nullptr;
    mahcu::u16* tok_ext = nullptr;
    mahcu::u16* cand_feat = nullptr;
    mahcu::u32* events_u32 = nullptr;
    mahcu::i32* event_lens = nullptr;
    mahcu::i8* desc_bk = nullptr;
    std::int32_t* cand_actions = nullptr;
    mahcu::i32* legal_counts = nullptr;
};

struct EpsCopyChunk {
    std::byte* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t copy_bytes = 0;
    std::byte* pad_dst = nullptr;
    std::size_t pad_bytes = 0;
};

inline constexpr std::size_t align128_elems(std::size_t n) noexcept {
    return (n + 127U) & ~std::size_t{127U};
}

}  // namespace ext_pool_detail
}  // namespace hydra3::tpu_ext
