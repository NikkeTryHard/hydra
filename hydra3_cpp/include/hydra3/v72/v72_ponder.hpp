#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <iosfwd>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::v72 {

struct V72PonderConfig {
    V72SearchR34Config search{};
    mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    int max_callable_candidates = 6;  // Priority 0: Shimocha/Toimen/Kamicha callable discards
    int max_draw_candidates = 10;  // Priority 1: Top-10 non-trivial unseen hero draws
    int max_cache_entries = 256;
    bool enable_background_thread = true;
};

struct V72PonderStats {
    std::uint64_t cache_hits = 0ULL;
    std::uint64_t cache_misses = 0ULL;
    std::uint64_t ponder_evals_done = 0ULL;
    std::uint64_t ponder_preemptions = 0ULL;
    double last_query_ms = 0.0;
};

struct V72PonderCandidate {
    int priority = 0;  // 0 = callable opp discard, 1 = hero draw
    int tile_37 = -1;
    int source_seat = -1;
    bool is_tsumogiri = false;
    std::uint64_t public_hash = 0ULL;
    mahcu::State state{};
};

// Strictly zero-leakage 64-bit hash over hero's own hand + public table observables ONLY.
// Modifying any opponent's hidden hand, deck order, or ura-dora NEVER changes this hash!
[[nodiscard]] std::uint64_t v72_public_state_hash(
    const mahcu::State& state,
    int hero_seat = -1
) noexcept;

// Generates priority-ordered speculative candidates for Rung-5 opponent-turn pondering:
//   Priority 0: Unseen tiles hero can immediately Ron / Pon / OpenKan / Chi if opp discards them
//               (both tsumogiri and tedashi variants, prioritizing tsumogiri=true for Riichi opps).
//   Priority 1: Top-P unseen live tiles hero may draw next (only when no opponent discard is
//               still pending so 0%-hit speculative draw states are never generated).
[[nodiscard]] std::vector<V72PonderCandidate> v72_build_ponder_candidates(
    const mahcu::State& base_state,
    int hero_seat,
    const mahcu::Tables& host_tables,
    int max_callable = 6,
    int max_draws = 10,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
);

// Thread-safe Rung-5 Opponent-Turn Pondering Engine wrapping V72SearchR34Engine.
// Pre-computes Rung 1..4 decisions on a background CUDA stream while waiting for opponents,
// serves < 0.5 ms zero-tell cache hits on hero's turn, and preempts cleanly on live turns.
class V72PonderEngine {
public:
    V72PonderEngine() = default;
    ~V72PonderEngine();

    V72PonderEngine(const V72PonderEngine&) = delete;
    V72PonderEngine& operator=(const V72PonderEngine&) = delete;
    V72PonderEngine(V72PonderEngine&&) = delete;
    V72PonderEngine& operator=(V72PonderEngine&&) = delete;

    void init(
        const V72ModelConfig& actor_cfg,
        const V72ModelConfig& privq_cfg,
        const BNetV72Config& bnet_cfg,
        const V72ModelConfig& fast_cfg,
        const mahcu::TableSet& host_tables,
        int max_worlds = 256,
        int max_rollout_lanes = 256
    );
    void shutdown() noexcept;

    // Launches non-blocking background pondering over priority candidates of `base_state`.
    void start_ponder_async(
        const mahcu::State& base_state,
        int hero_seat,
        const V72ModelParams* actor,
        const V72ModelParams* privq_opt,
        const BNetV72Params* bnet_opt,
        const V72ModelParams* fast_opt,
        const V72PonderConfig& cfg
    );

    // Runs up to `max_candidates` synchronous speculative searches immediately (used by
    // deterministic `"op": "ponder"` RPCs and unit tests). Returns number of candidates cached.
    int ponder_sync_budget(
        const mahcu::State& base_state,
        int hero_seat,
        const V72ModelParams& actor,
        const V72ModelParams* privq_opt,
        const BNetV72Params* bnet_opt,
        const V72ModelParams* fast_opt,
        const V72PonderConfig& cfg,
        int max_candidates = 1
    );

    // Preempts any active pondering, checks O(1) public-state cache (< 0.5 ms hit!), and falls
    // back to live Rung 0..4 search on cache miss.
    V72SearchR34Result search_or_hit(
        const mahcu::State& live_state,
        const V72ModelParams& actor,
        const V72ModelParams* privq_opt,
        const BNetV72Params* bnet_opt,
        const V72ModelParams* fast_opt,
        const V72PonderConfig& cfg,
        bool* cache_hit_out = nullptr
    );

    void clear_cache();
    [[nodiscard]] V72PonderStats stats() const noexcept;

    [[nodiscard]] std::uint64_t current_job_gen() const noexcept {
        return job_gen_.load(std::memory_order_acquire);
    }

private:
    struct PendingJob {
        std::uint64_t gen = 0ULL;
        std::vector<V72PonderCandidate> cands;
        const V72ModelParams* actor = nullptr;
        const V72ModelParams* privq = nullptr;
        const BNetV72Params* bnet = nullptr;
        const V72ModelParams* fast = nullptr;
        V72PonderConfig cfg{};
    };

    void worker_loop();
    void store_cache(std::uint64_t key, const V72SearchR34Result& val, int cap);

    V72SearchR34Engine engine_;
    mahcu::Tables host_tables_view_{};
    cudaStream_t live_stream_ = nullptr;
    cudaStream_t ponder_stream_ = nullptr;
    bool initialized_ = false;

    mutable std::mutex cache_mu_;
    std::unordered_map<std::uint64_t, V72SearchR34Result> cache_;

    std::mutex gpu_mu_;
    std::mutex work_mu_;
    std::condition_variable work_cv_;
    PendingJob pending_;
    bool has_pending_ = false;
    std::atomic<std::uint64_t> job_gen_{0ULL};
    std::atomic<bool> stop_worker_{false};
    std::thread worker_;

    std::atomic<std::uint64_t> cache_hits_{0ULL};
    std::atomic<std::uint64_t> cache_misses_{0ULL};
    std::atomic<std::uint64_t> ponder_evals_{0ULL};
    std::atomic<std::uint64_t> ponder_preemptions_{0ULL};
    std::atomic<double> last_query_ms_{0.0};
};

// Isolated v7.2 production MJAI JSONL server entrypoint (`hydra3 mjai-serve-v72`).
int cmd_mjai_serve_v72(const std::vector<std::string>& args);
int run_mjai_serve_v72_io(
    const std::vector<std::string>& args,
    std::istream& in,
    std::ostream& out
);

}  // namespace hydra3::v72
