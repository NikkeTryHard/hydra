#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace hydra3 {

// RAII background telemetry sampler. It polls /proc/stat and NVML (loaded with
// dlopen) every 100 ms and writes NDJSON lines to stderr without synchronizing CUDA.
class HardwareSampler {
public:
    explicit HardwareSampler(std::uint64_t generation, bool enabled = true, int gpu_index = 0);
    ~HardwareSampler();

    HardwareSampler(const HardwareSampler&) = delete;
    HardwareSampler& operator=(const HardwareSampler&) = delete;
    HardwareSampler(HardwareSampler&&) = delete;
    HardwareSampler& operator=(HardwareSampler&&) = delete;

    void stop() noexcept;

private:
    void run_loop();

    std::uint64_t generation_ = 0U;
    int gpu_index_ = 0;
    bool active_ = false;
    std::atomic<bool> stop_flag_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
};

}  // namespace hydra3
