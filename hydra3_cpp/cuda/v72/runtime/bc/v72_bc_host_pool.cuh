#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "v72_bc_detail.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

class BcHostPool {
public:
    explicit BcHostPool(int num_threads) {
        const int n = std::max(1, num_threads);
        if (n <= 1) {
            return;
        }
        workers_.reserve(static_cast<Sz>(n - 1));
        for (int t = 1; t < n; ++t) {
            workers_.emplace_back([this, t]() {
                worker_loop(t);
            });
        }
    }

    ~BcHostPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    BcHostPool(const BcHostPool&) = delete;
    BcHostPool& operator=(const BcHostPool&) = delete;

    template <typename Fn>
    void parallel_for(int count, const Fn& fn) {
        if (count <= 0) {
            return;
        }
        const int n_threads = static_cast<int>(workers_.size()) + 1;
        const int active = std::min(n_threads, count / 64);
        if (active <= 1) {
            for (int i = 0; i < count; ++i) {
                fn(i);
            }
            return;
        }
        auto range_fn = [&fn, count, active](int tid) {
            const int beg = (count * tid) / active;
            const int end = (count * (tid + 1)) / active;
            for (int i = beg; i < end; ++i) {
                fn(i);
            }
        };

        std::exception_ptr err_main = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_workers_ = active - 1;
            done_workers_ = 0;
            worker_err_ = nullptr;
            task_ = [&range_fn](int tid) {
                range_fn(tid);
            };
            ++gen_;
        }
        cv_.notify_all();
        try {
            range_fn(0);
        } catch (...) {
            err_main = std::current_exception();
        }
        std::exception_ptr err_worker = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this]() {
                return done_workers_ == active_workers_;
            });
            err_worker = worker_err_;
            task_ = nullptr;
        }
        if (err_main) {
            std::rethrow_exception(err_main);
        }
        if (err_worker) {
            std::rethrow_exception(err_worker);
        }
    }

private:
    void worker_loop(int tid) {
        U64 seen_gen = 0ULL;
        for (;;) {
            std::function<void(int)> local_task;
            bool run_this = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen_gen]() {
                    return stop_ || gen_ != seen_gen;
                });
                if (stop_) {
                    return;
                }
                seen_gen = gen_;
                if (tid <= active_workers_) {
                    local_task = task_;
                    run_this = true;
                }
            }
            if (!run_this) {
                continue;
            }
            std::exception_ptr err = nullptr;
            try {
                local_task(tid);
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (err && !worker_err_) {
                    worker_err_ = err;
                }
                ++done_workers_;
                if (done_workers_ == active_workers_) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void(int)> task_;
    std::exception_ptr worker_err_ = nullptr;
    U64 gen_ = 0ULL;
    int active_workers_ = 0;
    int done_workers_ = 0;
    bool stop_ = false;
};

#endif

}  // namespace hydra3::v72
