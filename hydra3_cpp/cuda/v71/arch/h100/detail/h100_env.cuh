#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/device_profile.hpp"

namespace hydra3::v71::kernels::detail {

// Hopper-specific device/DDP query helpers (isolated under arch/h100/detail/).

[[nodiscard]] inline int query_cur_bwd_sm_count() noexcept {
    const int sm = query_cur_sm_count();
    const int res = hydra3::query_h100_ddp_reserved_sms();
    return std::max(1, sm - res);
}

[[nodiscard]] inline bool query_cur_is_hopper() noexcept {
    static thread_local int cached_dev = -1;
    static thread_local bool cached_hopper = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev != cached_dev) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cached_hopper = (major == 9);
        cached_dev = dev;
    }
    return cached_hopper;
}

}  // namespace hydra3::v71::kernels::detail
