#include "hydra3/telemetry.hpp"

#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <format>
#include <fstream>
#include <print>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hydra3 {

namespace {

struct NvmlUtilization {
    unsigned int gpu;
    unsigned int memory;
};

struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct NvmlApi {
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using GetHandleFn = int (*)(unsigned int, void**);
    using GetUtilFn = int (*)(void*, NvmlUtilization*);
    using GetMemFn = int (*)(void*, NvmlMemory*);
    using GetTempFn = int (*)(void*, unsigned int, unsigned int*);
    using GetPowerFn = int (*)(void*, unsigned int*);
    using GetClockFn = int (*)(void*, unsigned int, unsigned int*);

    void* lib = nullptr;
    void* dev = nullptr;
    InitFn init = nullptr;
    ShutdownFn shutdown = nullptr;
    GetHandleFn get_handle = nullptr;
    GetUtilFn get_util = nullptr;
    GetMemFn get_mem = nullptr;
    GetTempFn get_temp = nullptr;
    GetPowerFn get_power = nullptr;
    GetClockFn get_clock = nullptr;
    bool initialized = false;

    NvmlApi() = default;
    NvmlApi(const NvmlApi&) = delete;
    NvmlApi& operator=(const NvmlApi&) = delete;
    NvmlApi(NvmlApi&&) = delete;
    NvmlApi& operator=(NvmlApi&&) = delete;

    template <typename Fn>
    static Fn load_sym(void* handle, const char* name) noexcept {
        return reinterpret_cast<Fn>(::dlsym(handle, name));
    }

    bool open(int gpu_index) noexcept {
        lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) {
            return false;
        }
        init = load_sym<InitFn>(lib, "nvmlInit_v2");
        shutdown = load_sym<ShutdownFn>(lib, "nvmlShutdown");
        get_handle = load_sym<GetHandleFn>(lib, "nvmlDeviceGetHandleByIndex_v2");
        get_util = load_sym<GetUtilFn>(lib, "nvmlDeviceGetUtilizationRates");
        get_mem = load_sym<GetMemFn>(lib, "nvmlDeviceGetMemoryInfo");
        get_temp = load_sym<GetTempFn>(lib, "nvmlDeviceGetTemperature");
        get_power = load_sym<GetPowerFn>(lib, "nvmlDeviceGetPowerUsage");
        get_clock = load_sym<GetClockFn>(lib, "nvmlDeviceGetClockInfo");
        if (init == nullptr || shutdown == nullptr || get_handle == nullptr ||
            get_util == nullptr) {
            close();
            return false;
        }
        if (init() != 0) {
            close();
            return false;
        }
        initialized = true;
        if (get_handle(static_cast<unsigned int>(gpu_index), &dev) != 0 || dev == nullptr) {
            close();
            return false;
        }
        return true;
    }

    void close() noexcept {
        if (initialized && shutdown != nullptr) {
            (void)shutdown();
        }
        initialized = false;
        dev = nullptr;
        if (lib != nullptr) {
            (void)::dlclose(lib);
            lib = nullptr;
        }
    }

    ~NvmlApi() {
        close();
    }
};

struct CpuSample {
    std::string name;
    std::uint64_t total = 0U;
    std::uint64_t idle = 0U;
};

std::vector<CpuSample> read_cpu_ticks() {
    std::vector<CpuSample> out;
    std::ifstream in("/proc/stat");
    std::string line;
    while (std::getline(in, line)) {
        if (!line.starts_with("cpu")) {
            break;
        }
        std::istringstream iss(line);
        std::string name;
        iss >> name;
        std::uint64_t fields[8]{0, 0, 0, 0, 0, 0, 0, 0};
        std::uint64_t total = 0U;
        for (int i = 0; i < 8; ++i) {
            if (!(iss >> fields[i])) {
                break;
            }
            total += fields[i];
        }
        out.push_back(CpuSample{std::move(name), total, fields[3] + fields[4]});
    }
    return out;
}

}  // namespace

HardwareSampler::HardwareSampler(std::uint64_t generation, bool enabled, int gpu_index)
    : generation_(generation), gpu_index_(gpu_index), active_(enabled) {
    if (active_) {
        worker_ = std::thread(&HardwareSampler::run_loop, this);
    }
}

HardwareSampler::~HardwareSampler() {
    stop();
}

void HardwareSampler::stop() noexcept {
    if (!active_) {
        return;
    }
    {
        const std::scoped_lock<std::mutex> lock(mu_);
        stop_flag_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    active_ = false;
}

void HardwareSampler::run_loop() {
    NvmlApi nvml{};
    const bool has_gpu = nvml.open(gpu_index_);
    auto prev = read_cpu_ticks();

    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_flag_.load(std::memory_order_acquire)) {
        if (cv_.wait_for(lock, std::chrono::milliseconds(100), [this] {
                return stop_flag_.load(std::memory_order_acquire);
            })) {
            break;
        }
        lock.unlock();

        const auto ts_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch()
        )
                               .count();
        const auto cur = read_cpu_ticks();

        std::string json = std::format(
            R"({{"event":"hardware","generation":{},"timestamp_ns":{},"cpu_busy_pct":{{)",
            generation_,
            ts_ns
        );
        const std::size_t n = std::min(cur.size(), prev.size());
        for (std::size_t i = 0U; i < n; ++i) {
            if (i > 0U) {
                json.push_back(',');
            }
            json.push_back('"');
            json += cur[i].name;
            json += "\":";
            const std::uint64_t dt =
                (cur[i].total > prev[i].total) ? (cur[i].total - prev[i].total) : 0U;
            const std::uint64_t di =
                (cur[i].idle > prev[i].idle) ? (cur[i].idle - prev[i].idle) : 0U;
            if (dt > 0U) {
                const std::uint64_t di_clamped = std::min(di, dt);
                const double pct =
                    100.0 * (1.0 - static_cast<double>(di_clamped) / static_cast<double>(dt));
                json += std::format("{:.1f}", pct);
            } else {
                json += "null";
            }
        }
        prev = cur;
        json += R"(},"gpu":)";
        if (has_gpu) {
            NvmlUtilization util{0U, 0U};
            NvmlMemory mem{0ULL, 0ULL, 0ULL};
            unsigned int temp_c = 0U;
            unsigned int power_mw = 0U;
            unsigned int sm_mhz = 0U;
            const bool ok_u = (nvml.get_util(nvml.dev, &util) == 0);
            const bool ok_m = (nvml.get_mem != nullptr && nvml.get_mem(nvml.dev, &mem) == 0);
            const bool ok_t =
                (nvml.get_temp != nullptr && nvml.get_temp(nvml.dev, 0U, &temp_c) == 0);
            const bool ok_p =
                (nvml.get_power != nullptr && nvml.get_power(nvml.dev, &power_mw) == 0);
            const bool ok_c =
                (nvml.get_clock != nullptr && nvml.get_clock(nvml.dev, 1U, &sm_mhz) == 0);
            if (ok_u) {
                json += std::format(
                    R"({{"busy_pct":{},"memory_busy_pct":{},"vram_used_mib":{:.1f},"temp_c":{},"power_w":{:.1f},"sm_mhz":{}}})",
                    util.gpu,
                    util.memory,
                    ok_m ? (static_cast<double>(mem.used) / (1024.0 * 1024.0)) : 0.0,
                    ok_t ? temp_c : 0U,
                    ok_p ? (static_cast<double>(power_mw) * 1e-3) : 0.0,
                    ok_c ? sm_mhz : 0U
                );
            } else {
                json += "null";
            }
        } else {
            json += "null";
        }
        json += "}\n";
        std::print(stderr, "{}", json);
        (void)std::fflush(stderr);

        lock.lock();
    }
}

}  // namespace hydra3
