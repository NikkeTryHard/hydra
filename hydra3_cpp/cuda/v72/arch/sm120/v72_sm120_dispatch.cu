#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "hydra3/v72/arch/sm120_opt.hpp"

namespace hydra3::v72::sm120 {

bool v72_use_sm120_opt() noexcept {
    static const bool env_disabled = []() noexcept -> bool {
        const char* env = std::getenv("HYDRA3_V72_DISABLE_SM120");
        return (env != nullptr && env[0] == '1');
    }();
    if (env_disabled) {
        return false;
    }

    static std::atomic<int> dev_cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const int cached = dev_cache[dev].load(std::memory_order_relaxed);
    if (cached != 0) {
        return cached > 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev_cache[dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    const bool ok = (major == 12);
    dev_cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

}  // namespace hydra3::v72::sm120
