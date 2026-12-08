#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>

#include "hydra3/g4_profile.hpp"

namespace hydra3 {

namespace {
std::atomic<int> g_h100_ddp_reserved_sms{0};
}  // namespace

void set_h100_ddp_reserved_sms(int count) noexcept {
    g_h100_ddp_reserved_sms.store(std::clamp(count, 0, 32), std::memory_order_release);
}

int query_h100_ddp_reserved_sms() noexcept {
    return g_h100_ddp_reserved_sms.load(std::memory_order_acquire);
}

const DeviceProfile& query_device_profile() noexcept {
    static const DeviceProfile kProfile = []() noexcept {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
        auto query_attr = [dev](cudaDeviceAttr attr, int fallback) noexcept -> int {
            int value = fallback;
            if (cudaDeviceGetAttribute(&value, attr, dev) != cudaSuccess) {
                (void)cudaGetLastError();
                return fallback;
            }
            return value;
        };
        const int sm_count = query_attr(cudaDevAttrMultiProcessorCount, 48);
        const int cc_major = query_attr(cudaDevAttrComputeCapabilityMajor, 0);
        const int cc_minor = query_attr(cudaDevAttrComputeCapabilityMinor, 0);
        const int l2_raw = query_attr(cudaDevAttrL2CacheSize, 0);
        const int persist_raw = query_attr(cudaDevAttrMaxPersistingL2CacheSize, 0);
        const int window_raw = query_attr(cudaDevAttrMaxAccessPolicyWindowSize, 0);

        std::size_t free_bytes = 0U;
        std::size_t total_bytes = 0U;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            total_bytes = 0U;
        }

        const char* const force_env = std::getenv("HYDRA3_FORCE_G4_PROFILE");
        const bool force_g4 = (force_env != nullptr) && (force_env[0] == '1');

        const std::size_t l2_bytes = (l2_raw > 0) ? static_cast<std::size_t>(l2_raw) : 0U;
        const std::size_t max_persist_l2 =
            (persist_raw > 0) ? static_cast<std::size_t>(persist_raw) : 0U;
        const std::size_t max_window = (window_raw > 0) ? static_cast<std::size_t>(window_raw) : 0U;

        return make_device_profile(
            sm_count,
            l2_bytes,
            max_persist_l2,
            max_window,
            total_bytes,
            force_g4,
            cc_major,
            cc_minor
        );
    }();
    return kProfile;
}

}  // namespace hydra3
