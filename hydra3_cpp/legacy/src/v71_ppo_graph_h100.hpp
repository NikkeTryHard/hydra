#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace hydra3::v71::ppo_detail {

[[nodiscard]] inline bool h100_ppo_graphs_enabled(cudaStream_t stream) noexcept {
    if (stream == nullptr || stream == cudaStreamLegacy) {
        return false;
    }
    static const bool kEnabled = []() noexcept -> bool {
        const char* const env = std::getenv("HYDRA3_H100_PPO_GRAPHS");
        return (env == nullptr) || !(env[0] == '0' && env[1] == '\0');
    }();
    return kEnabled;
}

// Reusable Hopper-only RAII CUDA graph LRU cache for PPO actor and privileged critic training.
// Warm on 1st hit (runs body eagerly so cuBLASLt/CUTLASS plan caches populate without wasted work),
// capture + launch on 2nd hit, pure cudaGraphLaunch on hits 3..N, automatic eager fallback on error.
template <typename Key, std::size_t kMaxEntries>
class H100MicroGraphCache {
public:
    H100MicroGraphCache() = default;

    ~H100MicroGraphCache() noexcept {
        clear();
    }

    H100MicroGraphCache(const H100MicroGraphCache&) = delete;
    H100MicroGraphCache& operator=(const H100MicroGraphCache&) = delete;
    H100MicroGraphCache(H100MicroGraphCache&&) = delete;
    H100MicroGraphCache& operator=(H100MicroGraphCache&&) = delete;

    void clear() noexcept {
        for (Entry& e : entries_) {
            if (e.exec != nullptr) {
                (void)cudaGraphExecDestroy(e.exec);
                e.exec = nullptr;
            }
            e = Entry{};
        }
        capture_disabled_ = false;
    }

    template <typename Fn>
    void run(const Key& key, cudaStream_t stream, Fn&& body) {
        if (capture_disabled_ || !h100_ppo_graphs_enabled(stream)) {
            body();
            return;
        }
        Entry* slot = find(key);
        if (slot != nullptr && slot->exec != nullptr) {
            slot->last_used = ++tick_;
            const cudaError_t err = cudaGraphLaunch(slot->exec, stream);
            if (err == cudaSuccess) {
                ++replays_;
                return;
            }
            disable_capture("launch", err);
            body();
            return;
        }
        if (slot == nullptr) {
            slot = alloc_slot(stream);
            slot->key = key;
            slot->occupied = true;
            slot->last_used = ++tick_;
            body();
            return;
        }
        slot->last_used = ++tick_;
        if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
            disable_capture("pre-capture sync", sync_err);
            body();
            return;
        }
        cudaGraphExec_t exec = nullptr;
        cudaError_t err = cudaSuccess;
        if (!try_capture(stream, body, exec, err)) {
            disable_capture("capture", err);
            body();
            return;
        }
        const cudaError_t launch_err = cudaGraphLaunch(exec, stream);
        if (launch_err != cudaSuccess) {
            (void)cudaGraphExecDestroy(exec);
            disable_capture("first-launch", launch_err);
            body();
            return;
        }
        slot->exec = exec;
        ++captures_;
        ++replays_;
    }

    [[nodiscard]] std::uint64_t captures() const noexcept {
        return captures_;
    }

    [[nodiscard]] std::uint64_t replays() const noexcept {
        return replays_;
    }

private:
    struct Entry {
        Key key{};
        cudaGraphExec_t exec = nullptr;
        std::uint64_t last_used = 0U;
        bool occupied = false;
    };

    std::array<Entry, kMaxEntries> entries_{};
    std::uint64_t tick_ = 0U;
    std::uint64_t captures_ = 0U;
    std::uint64_t replays_ = 0U;
    bool capture_disabled_ = false;

    [[nodiscard]] Entry* find(const Key& key) noexcept {
        for (Entry& e : entries_) {
            if (e.occupied && e.key == key) {
                return &e;
            }
        }
        return nullptr;
    }

    [[nodiscard]] Entry* alloc_slot(cudaStream_t stream) noexcept {
        std::size_t victim = 0U;
        for (std::size_t i = 0U; i < kMaxEntries; ++i) {
            if (!entries_[i].occupied) {
                return &entries_[i];
            }
            if (entries_[i].last_used < entries_[victim].last_used) {
                victim = i;
            }
        }
        Entry& slot = entries_[victim];
        if (slot.exec != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaGraphExecDestroy(slot.exec);
            slot.exec = nullptr;
        }
        slot = Entry{};
        return &slot;
    }

    template <typename Fn>
    [[nodiscard]] static bool try_capture(
        cudaStream_t stream,
        Fn&& body,
        cudaGraphExec_t& out_exec,
        cudaError_t& out_err
    ) {
        out_exec = nullptr;
        out_err = cudaSuccess;
        const cudaError_t begin_err =
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (begin_err != cudaSuccess) {
            out_err = begin_err;
            (void)cudaGetLastError();
            return false;
        }
        bool seq_ok = true;
        try {
            body();
        } catch (...) {
            seq_ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        const cudaError_t sticky_err = cudaGetLastError();
        if (!seq_ok || end_err != cudaSuccess || sticky_err != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
            }
            out_err = (sticky_err != cudaSuccess)
                ? sticky_err
                : ((end_err != cudaSuccess) ? end_err : cudaErrorUnknown);
            (void)cudaGetLastError();
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        cudaError_t inst_err =
            cudaGraphInstantiate(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
        if (inst_err != cudaSuccess) {
            (void)cudaGetLastError();
            exec = nullptr;
            inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
        }
        (void)cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
            }
            out_err = (inst_err != cudaSuccess) ? inst_err : cudaErrorUnknown;
            (void)cudaGetLastError();
            return false;
        }
        out_exec = exec;
        return true;
    }

    void disable_capture(const char* phase, cudaError_t err) noexcept {
        if (!capture_disabled_) {
            std::fprintf(
                stderr,
                "[hydra3] H100MicroGraphCache disabling capture: %s failed (%d: %s)\n",
                phase,
                static_cast<int>(err),
                cudaGetErrorString(err)
            );
            capture_disabled_ = true;
        }
    }
};

}  // namespace hydra3::v71::ppo_detail
