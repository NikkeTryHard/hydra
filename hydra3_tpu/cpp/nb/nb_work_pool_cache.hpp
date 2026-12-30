#pragma once

#include "../tpu_work_pool.hpp"
#include "nb_common.hpp"

namespace hydra3::tpu_nb {

class JointDfaWorkPoolCache {
public:
    static JointDfaWorkPoolCache& instance();

    std::unique_ptr<hydra3::tpu_host::WorkPool> acquire(int n_threads) {
        std::lock_guard<std::mutex> lk(mu_);
        for (std::size_t i = 0U; i < idle_pools_.size(); ++i) {
            if (idle_pools_[i] && idle_pools_[i]->num_threads() == n_threads) {
                auto p = std::move(idle_pools_[i]);
                idle_pools_[i] = std::move(idle_pools_.back());
                idle_pools_.pop_back();
                return p;
            }
        }
        return std::make_unique<hydra3::tpu_host::WorkPool>(n_threads);
    }

    void release(std::unique_ptr<hydra3::tpu_host::WorkPool> pool) noexcept {
        if (!pool) {
            return;
        }
        std::unique_ptr<hydra3::tpu_host::WorkPool> doomed;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (shutdown_ || idle_pools_.size() >= 4U) {
                doomed = std::move(pool);
            } else {
                idle_pools_.push_back(std::move(pool));
            }
        }
    }

    void shutdown() noexcept {
        std::vector<std::unique_ptr<hydra3::tpu_host::WorkPool>> doomed;
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
            doomed.swap(idle_pools_);
        }
    }

private:
    std::mutex mu_;
    std::vector<std::unique_ptr<hydra3::tpu_host::WorkPool>> idle_pools_;
    bool shutdown_ = false;
};

struct JointDfaPoolLease {
    std::unique_ptr<hydra3::tpu_host::WorkPool> pool;

    explicit JointDfaPoolLease(int n_threads)
        : pool(JointDfaWorkPoolCache::instance().acquire(n_threads)) {}

    ~JointDfaPoolLease() {
        JointDfaWorkPoolCache::instance().release(std::move(pool));
    }

    JointDfaPoolLease(const JointDfaPoolLease&) = delete;
    JointDfaPoolLease& operator=(const JointDfaPoolLease&) = delete;
};

void shutdown_joint_dfa_work_pools_atexit();

inline int resolve_joint_num_threads(int requested, int work_items, const char* fn_name) {
    if (requested < 0) {
        throw std::invalid_argument(std::string(fn_name) + ": num_threads must be >= 0");
    }
    int n = requested;
    if (n == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n = (hw > 0U) ? static_cast<int>(hw) : 1;
    }
    if (work_items <= 1) {
        return 1;
    }
    return std::min(n, work_items);
}

}  // namespace hydra3::tpu_nb
