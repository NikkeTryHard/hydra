#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72 {
namespace {

std::atomic<std::uint8_t> g_selected_gpu_target{static_cast<std::uint8_t>(V72GpuTarget::Unset)};

struct CudaDeviceFacts {
    int dev = 0;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    std::size_t vram_bytes = 0U;
    std::string name;
};

CudaDeviceFacts query_cuda_device_facts(int dev) {
    int cur = dev;
    if (cur < 0) {
        const cudaError_t err = cudaGetDevice(&cur);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("Hydra3 v7.2 failed to query active CUDA device: ") +
                cudaGetErrorString(err)
            );
        }
    }
    cudaDeviceProp prop{};
    const cudaError_t err = cudaGetDeviceProperties(&prop, cur);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("Hydra3 v7.2 failed to query CUDA device properties: ") +
            cudaGetErrorString(err)
        );
    }
    CudaDeviceFacts f{};
    f.dev = cur;
    f.cc_major = prop.major;
    f.cc_minor = prop.minor;
    f.sm_count = prop.multiProcessorCount;
    f.vram_bytes = prop.totalGlobalMem;
    f.name = prop.name;
    return f;
}

std::string format_device_facts(const CudaDeviceFacts& f) {
    const double gib = static_cast<double>(f.vram_bytes) / (1024.0 * 1024.0 * 1024.0);
    return "'" + f.name + "' (dev=" + std::to_string(f.dev) + ", cc=" + std::to_string(f.cc_major) +
        "." + std::to_string(f.cc_minor) + ", SMs=" + std::to_string(f.sm_count) +
        ", VRAM=" + std::to_string(static_cast<int>(gib)) + " GiB)";
}

V72GpuTarget classify_device_exact(const CudaDeviceFacts& f) {
    constexpr std::size_t kGiB = std::size_t{1024U} * 1024U * 1024U;
    // NVIDIA GeForce RTX 5070 (GB205, sm_120, 48 SMs, 12 GiB)
    if (f.cc_major == 12 && f.name.find("5070") != std::string::npos && f.sm_count <= 64) {
        return V72GpuTarget::Rtx5070;
    }
    // NVIDIA RTX PRO 6000 Blackwell Workstation/Server Edition (sm_120, >=128 SMs)
    if (f.cc_major == 12 && f.sm_count >= 128 &&
        (f.name.find("PRO 6000") != std::string::npos ||
         f.name.find("6000") != std::string::npos)) {
        return V72GpuTarget::RtxPro6000;
    }
    // NVIDIA GH200 Grace Hopper (sm_90a, >=90 GiB HBM3)
    if (f.cc_major == 9 &&
        (f.name.find("GH200") != std::string::npos || f.vram_bytes >= 90U * kGiB)) {
        return V72GpuTarget::Gh200;
    }
    // NVIDIA H100 (sm_90a, >=70 GiB HBM3)
    if (f.cc_major == 9 && f.name.find("H100") != std::string::npos && f.vram_bytes >= 70U * kGiB) {
        return V72GpuTarget::H100;
    }
    throw std::runtime_error(
        "Hydra3 v7.2 unsupported GPU hardware " + format_device_facts(f) +
        ": no explicit v7.2 GPU profile exists for this device (supported: "
        "rtx5070, rtxpro6000, gh200, h100)"
    );
}

}  // namespace

V72GpuTarget v72_gpu_target_from_name(std::string_view name) {
    if (name == "rtx5070") {
        return V72GpuTarget::Rtx5070;
    }
    if (name == "rtxpro6000") {
        return V72GpuTarget::RtxPro6000;
    }
    if (name == "gh200") {
        return V72GpuTarget::Gh200;
    }
    if (name == "h100") {
        return V72GpuTarget::H100;
    }
    throw std::invalid_argument(
        "Hydra3 v7.2 invalid --gpu target '" + std::string(name) +
        "' (expected one of: rtx5070, rtxpro6000, gh200, h100)"
    );
}

const char* v72_gpu_target_name(V72GpuTarget target) noexcept {
    switch (target) {
        case V72GpuTarget::Rtx5070:
            return "rtx5070";
        case V72GpuTarget::RtxPro6000:
            return "rtxpro6000";
        case V72GpuTarget::Gh200:
            return "gh200";
        case V72GpuTarget::H100:
            return "h100";
        case V72GpuTarget::Unset:
            return "unset";
    }
    return "unset";
}

V72GpuTarget v72_detect_exact_gpu_target(int dev) {
    return classify_device_exact(query_cuda_device_facts(dev));
}

void v72_select_gpu_target(V72GpuTarget target) {
    if (target == V72GpuTarget::Unset) {
        throw std::invalid_argument(
            "Hydra3 v7.2 requires an explicit --gpu target (rtx5070 | rtxpro6000 | gh200 | h100)"
        );
    }
    const CudaDeviceFacts facts = query_cuda_device_facts(-1);
    const V72GpuTarget actual = classify_device_exact(facts);
    if (actual != target) {
        throw std::runtime_error(
            std::string("Hydra3 v7.2 GPU target mismatch: requested --gpu ") +
            v72_gpu_target_name(target) + ", but active CUDA device is " +
            format_device_facts(facts) + " (exact target: --gpu " + v72_gpu_target_name(actual) +
            ")"
        );
    }
    g_selected_gpu_target.store(static_cast<std::uint8_t>(target), std::memory_order_release);
}

void v72_select_gpu_target_by_name(std::string_view name) {
    if (name.empty()) {
        std::string hint;
        try {
            const V72GpuTarget detected = v72_detect_exact_gpu_target(-1);
            hint =
                std::string(" — detected device requires: --gpu ") + v72_gpu_target_name(detected);
        } catch (const std::exception& ex) {
            hint = std::string(" — ") + ex.what();
        }
        throw std::invalid_argument(
            "Hydra3 v7.2 refuses to run without explicit --gpu <rtx5070|rtxpro6000|gh200|h100>" +
            hint
        );
    }
    v72_select_gpu_target(v72_gpu_target_from_name(name));
}

V72GpuTarget v72_require_gpu_target() {
    const auto raw = g_selected_gpu_target.load(std::memory_order_acquire);
    const auto target = static_cast<V72GpuTarget>(raw);
    if (target == V72GpuTarget::Unset) {
        throw std::runtime_error(
            "Hydra3 v7.2 refuses to run: no explicit GPU target selected "
            "(pass --gpu <rtx5070|rtxpro6000|gh200|h100>)"
        );
    }
    return target;
}

void v72_reset_gpu_target_for_tests() noexcept {
    g_selected_gpu_target.store(
        static_cast<std::uint8_t>(V72GpuTarget::Unset),
        std::memory_order_release
    );
}

}  // namespace hydra3::v72
