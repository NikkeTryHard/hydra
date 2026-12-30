#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/v72/agari_order_certified.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"

namespace hydra3::v72 {

using Sz = std::size_t;
using U64 = std::uint64_t;

namespace {
void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}
}  // namespace

V72PonderEngine::~V72PonderEngine() {
    shutdown();
}

void V72PonderEngine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const V72ModelConfig& fast_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds,
    int max_rollout_lanes
) {
    shutdown();
    try {
        host_tables_view_ = host_tables.view;
        engine_.init(
            actor_cfg,
            privq_cfg,
            bnet_cfg,
            fast_cfg,
            host_tables,
            max_worlds,
            max_rollout_lanes
        );
        ck(cudaStreamCreateWithFlags(&live_stream_, cudaStreamNonBlocking), "ponder live stream");
        ck(cudaStreamCreateWithFlags(&ponder_stream_, cudaStreamNonBlocking), "ponder bg stream");
        stop_worker_.store(false, std::memory_order_release);
        job_gen_.store(0ULL, std::memory_order_release);
        initialized_ = true;
        worker_ = std::thread(&V72PonderEngine::worker_loop, this);
    } catch (...) {
        shutdown();
        throw;
    }
}

void V72PonderEngine::shutdown() noexcept {
    // Unconditionally clean up even partially initialized resources when init() threw mid-way.
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);
    stop_worker_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(work_mu_);
        has_pending_ = false;
        pending_ = {};
    }
    work_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        engine_.free_all();
        if (live_stream_ != nullptr) {
            (void)cudaStreamDestroy(live_stream_);
            live_stream_ = nullptr;
        }
        if (ponder_stream_ != nullptr) {
            (void)cudaStreamDestroy(ponder_stream_);
            ponder_stream_ = nullptr;
        }
    }
    clear_cache();
    initialized_ = false;
}

void V72PonderEngine::clear_cache() {
    std::lock_guard<std::mutex> lk(cache_mu_);
    cache_.clear();
}

void V72PonderEngine::store_cache(U64 key, const V72SearchR34Result& val, int cap) {
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cap > 0 && static_cast<int>(cache_.size()) >= cap) {
        cache_.erase(cache_.begin());
    }
    cache_[key] = val;
}

void V72PonderEngine::worker_loop() {
    while (true) {
        PendingJob job{};
        {
            std::unique_lock<std::mutex> lk(work_mu_);
            work_cv_.wait(lk, [&] {
                return stop_worker_.load(std::memory_order_acquire) || has_pending_;
            });
            if (stop_worker_.load(std::memory_order_acquire)) {
                return;
            }
            job = std::move(pending_);
            has_pending_ = false;
        }
        if (job.actor == nullptr) {
            continue;
        }
        const U64 my_gen = job.gen;
        for (const auto& cand : job.cands) {
            if (stop_worker_.load(std::memory_order_acquire) ||
                job_gen_.load(std::memory_order_acquire) != my_gen) {
                ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
            // Skip already-cached states
            {
                std::lock_guard<std::mutex> clk(cache_mu_);
                if (cache_.find(cand.public_hash) != cache_.end()) {
                    continue;
                }
            }
            V72SearchR34Result res{};
            bool ok = false;
            {
                std::lock_guard<std::mutex> glk(gpu_mu_);
                if (stop_worker_.load(std::memory_order_acquire) ||
                    job_gen_.load(std::memory_order_acquire) != my_gen) {
                    ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                    break;
                }
                try {
                    const ScopedActiveAgariRuleConfig rc_guard(job.cfg.rules);
                    res = engine_.search_state(
                        *job.actor,
                        job.privq,
                        job.bnet,
                        job.fast,
                        cand.state,
                        job.cfg.search,
                        ponder_stream_
                    );
                    ok = true;
                } catch (...) {
                    // Speculative pondering is best-effort: discard failed candidates cleanly
                    // instead of allowing a transient CUDA/runtime exception to terminate the
                    // process.
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
            store_cache(cand.public_hash, res, job.cfg.max_cache_entries);
            ponder_evals_.fetch_add(1ULL, std::memory_order_relaxed);
            if (job_gen_.load(std::memory_order_acquire) != my_gen) {
                ponder_preemptions_.fetch_add(1ULL, std::memory_order_relaxed);
                break;
            }
        }
    }
}

void V72PonderEngine::start_ponder_async(
    const mahcu::State& base_state,
    int hero_seat,
    const V72ModelParams* actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg
) {
    if (!initialized_ || actor == nullptr || !cfg.enable_background_thread) {
        return;
    }
    auto cands = v72_build_ponder_candidates(
        base_state,
        hero_seat,
        host_tables_view_,
        cfg.max_callable_candidates,
        cfg.max_draw_candidates,
        cfg.rules
    );
    if (cands.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(work_mu_);
        const U64 next_gen = job_gen_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        pending_.gen = next_gen;
        pending_.cands = std::move(cands);
        pending_.actor = actor;
        pending_.privq = privq_opt;
        pending_.bnet = bnet_opt;
        pending_.fast = fast_opt;
        pending_.cfg = cfg;
        has_pending_ = true;
    }
    work_cv_.notify_one();
}

int V72PonderEngine::ponder_sync_budget(
    const mahcu::State& base_state,
    int hero_seat,
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg,
    int max_candidates
) {
    if (!initialized_ || max_candidates <= 0) {
        return 0;
    }
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);
    auto cands = v72_build_ponder_candidates(
        base_state,
        hero_seat,
        host_tables_view_,
        cfg.max_callable_candidates,
        cfg.max_draw_candidates,
        cfg.rules
    );
    int done = 0;
    for (const auto& cand : cands) {
        if (done >= max_candidates) {
            break;
        }
        {
            std::lock_guard<std::mutex> clk(cache_mu_);
            if (cache_.find(cand.public_hash) != cache_.end()) {
                continue;
            }
        }
        V72SearchR34Result res{};
        {
            std::lock_guard<std::mutex> glk(gpu_mu_);
            const ScopedActiveAgariRuleConfig rc_guard(cfg.rules);
            res = engine_.search_state(
                actor,
                privq_opt,
                bnet_opt,
                fast_opt,
                cand.state,
                cfg.search,
                ponder_stream_
            );
        }
        store_cache(cand.public_hash, res, cfg.max_cache_entries);
        ponder_evals_.fetch_add(1ULL, std::memory_order_relaxed);
        ++done;
    }
    return done;
}

V72SearchR34Result V72PonderEngine::search_or_hit(
    const mahcu::State& live_state,
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72ModelParams* fast_opt,
    const V72PonderConfig& cfg,
    bool* cache_hit_out
) {
    const auto t0 = std::chrono::steady_clock::now();
    // Preempt any speculative background candidate immediately via monotonic job_gen_ bump
    job_gen_.fetch_add(1ULL, std::memory_order_acq_rel);

    const U64 key = v72_public_state_hash(live_state, live_state.current_player & 3);
    {
        std::lock_guard<std::mutex> clk(cache_mu_);
        const auto it = cache_.find(key);
        if (it != cache_.end()) {
            const V72SearchR34Result hit = it->second;
            cache_hits_.fetch_add(1ULL, std::memory_order_relaxed);
            if (cache_hit_out != nullptr) {
                *cache_hit_out = true;
            }
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            last_query_ms_.store(ms, std::memory_order_relaxed);
            return hit;
        }
    }

    cache_misses_.fetch_add(1ULL, std::memory_order_relaxed);
    if (cache_hit_out != nullptr) {
        *cache_hit_out = false;
    }
    V72SearchR34Result res{};
    {
        std::lock_guard<std::mutex> glk(gpu_mu_);
        const ScopedActiveAgariRuleConfig rc_guard(cfg.rules);
        res = engine_.search_state(
            actor,
            privq_opt,
            bnet_opt,
            fast_opt,
            live_state,
            cfg.search,
            live_stream_
        );
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_query_ms_.store(ms, std::memory_order_relaxed);
    return res;
}

V72PonderStats V72PonderEngine::stats() const noexcept {
    V72PonderStats s{};
    s.cache_hits = cache_hits_.load(std::memory_order_relaxed);
    s.cache_misses = cache_misses_.load(std::memory_order_relaxed);
    s.ponder_evals_done = ponder_evals_.load(std::memory_order_relaxed);
    s.ponder_preemptions = ponder_preemptions_.load(std::memory_order_relaxed);
    s.last_query_ms = last_query_ms_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace hydra3::v72
