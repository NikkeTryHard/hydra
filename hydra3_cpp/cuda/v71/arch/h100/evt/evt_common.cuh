#pragma once

#if defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) && (HYDRA3_ENABLE_H100_CUTLASS_EVT != 0)

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>

#include "cute/tensor.hpp"
#include "cutlass/arch/arch.h"
#include "cutlass/array.h"
#include "cutlass/bfloat16.h"
#include "cutlass/cluster_launch.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/functional.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/kernel_launch.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_conversion.h"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/device_profile.hpp"
#include "v71/arch/h100/detail/h100_env.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

inline constexpr float kInvSqrt2 = 0.70710678118654752440F;
inline constexpr float kInvSqrt2Pi = 0.39894228040143267794F;
inline constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
inline constexpr int kMaxCachedDevs = 16;

using TilePingpong = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop = cute::Shape<cute::_256, cute::_128, cute::_64>;
using TileCoop128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster2x1x1 = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Cluster1x1x1 = cute::Shape<cute::_1, cute::_1, cute::_1>;

// Abramowitz & Stegun 7.1.26 exact-erff GELU & dGELU matching gelu.cu
// (max abs error <= 2e-7 vs IEEE erff, 0 calls, 0 branches, STACK: 0).
__device__ __forceinline__ float rcp_approx_f32(float x) noexcept {
    float y = 0.0F;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float erfc_half_tail_f32(float ax, float e) noexcept {
    const float t = rcp_approx_f32(fmaf(0.3275911F * kInvSqrt2, ax, 1.0F));
    const float p = fmaf(
        fmaf(fmaf(fmaf(1.061405429F, t, -1.453152027F), t, 1.421413741F), t, -0.284496736F),
        t,
        0.254829592F
    );
    return p * (0.5F * t * e);
}

__device__ __forceinline__ float exact_gelu_fwd_f32(float x) noexcept {
    const float e = __expf(-0.5F * x * x);
    const float tail = erfc_half_tail_f32(fabsf(x), e);
    return x * ((x >= 0.0F) ? (1.0F - tail) : tail);
}

__device__ __forceinline__ float exact_gelu_bwd_f32(float dy, float x) noexcept {
    const float e = __expf(-0.5F * x * x);
    const float tail = erfc_half_tail_f32(fabsf(x), e);
    const float cdf = (x >= 0.0F) ? (1.0F - tail) : tail;
    return dy * fmaf(x, kInvSqrt2Pi * e, cdf);
}

[[nodiscard]] inline bool is_al16(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & std::uintptr_t{15U}) == 0U);
}

[[nodiscard]] inline int parse_env_int(const char* name, int def_val, int lo, int hi) noexcept {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return def_val;
    }
    const std::string_view sv(env);
    int parsed = def_val;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
    if (ec != std::errc{} || ptr != (sv.data() + sv.size())) {
        return def_val;
    }
    return (parsed >= lo && parsed <= hi) ? parsed : def_val;
}

[[nodiscard]] inline int resolve_evt_mode() noexcept {
    static const int kMode = []() noexcept -> int {
        const char* env = std::getenv("HYDRA3_H100_FFN_EVT");
        if (env == nullptr || env[0] == '\0') {
            env = std::getenv("HYDRA3_H100_FFN_EVT_MODE");
        }
        if (env == nullptr || env[0] == '\0') {
            return 2;
        }
        const std::string_view sv(env);
        int parsed = 2;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
        if (ec != std::errc{} || ptr != (sv.data() + sv.size())) {
            return 2;
        }
        return (parsed >= 0 && parsed <= 6) ? parsed : 2;
    }();
    return kMode;
}

[[nodiscard]] inline int resolve_evt_mask() noexcept {
    static const int kMask = parse_env_int("HYDRA3_H100_FFN_EVT_MASK", 3, 0, 3);
    return kMask;
}

[[nodiscard]] inline int resolve_evt_raster() noexcept {
    static const int kRaster = parse_env_int("HYDRA3_H100_FFN_EVT_RASTER", 1, 0, 2);
    return kRaster;
}

[[nodiscard]] inline int resolve_evt_swizzle() noexcept {
    static const int kSwizzle = parse_env_int("HYDRA3_H100_FFN_EVT_SWIZZLE", 1, 1, 16);
    return kSwizzle;
}

template <class SchedulerArgs>
[[nodiscard]] inline SchedulerArgs make_scheduler_args() noexcept {
    using RasterOpts = decltype(SchedulerArgs::raster_order);
    SchedulerArgs sargs{};
    const int raster = resolve_evt_raster();
    sargs.raster_order = (raster == 1)
        ? RasterOpts::AlongN
        : ((raster == 2) ? RasterOpts::AlongM : RasterOpts::Heuristic);
    sargs.max_swizzle_size = resolve_evt_swizzle();
    return sargs;
}

template <class GemmKernel>
[[nodiscard]] bool ensure_kernel_ready(
    int dev,
    cudaStream_t stream,
    cutlass::KernelHardwareInfo& out_hw
) noexcept {
    if (dev < 0 || dev >= kMaxCachedDevs) {
        return false;
    }

    struct DevEntry {
        std::atomic<int> state{0};  // 0 = uninit, 1 = ready, -1 = failed
        int sm_count = 0;
        int max_active_clusters = 0;
    };

    static std::array<DevEntry, kMaxCachedDevs> cache{};
    static std::mutex init_mu;

    auto& entry = cache[static_cast<std::size_t>(dev)];
    int st = entry.state.load(std::memory_order_acquire);
    if (st == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lock(init_mu);
        st = entry.state.load(std::memory_order_relaxed);
        if (st == 0) {
            bool ok = true;
            constexpr int kSmemBytes = GemmKernel::SharedStorageSize;
            const void* const kptr =
                reinterpret_cast<const void*>(cutlass::device_kernel<GemmKernel>);
            if constexpr (kSmemBytes >= (48 << 10)) {
                if (cudaFuncSetAttribute(
                        kptr,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kSmemBytes
                    ) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            constexpr bool kStatic1x1x1 =
                cute::is_static_v<typename GemmKernel::DispatchPolicy::ClusterShape> &&
                (cute::size(typename GemmKernel::DispatchPolicy::ClusterShape{}) == 1);
            if (ok && !kStatic1x1x1) {
                if (cudaFuncSetAttribute(kptr, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) !=
                    cudaSuccess) {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (ok) {
                const auto hw =
                    cutlass::KernelHardwareInfo::make_kernel_hardware_info<GemmKernel>(dev);
                if (hw.sm_count > 0) {
                    entry.sm_count = hw.sm_count;
                    entry.max_active_clusters = hw.max_active_clusters;
                } else {
                    ok = false;
                }
            }
            st = ok ? 1 : -1;
            entry.state.store(st, std::memory_order_release);
        }
    }
    if (st != 1) {
        return false;
    }
    out_hw.device_id = dev;
    out_hw.sm_count = entry.sm_count;
    out_hw.max_active_clusters = entry.max_active_clusters;
    return true;
}

template <class Gemm>
[[nodiscard]] bool launch_gemm_zero_ws(
    const typename Gemm::Arguments& args,
    cudaStream_t stream
) noexcept {
    using GemmKernel = typename Gemm::GemmKernel;
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    if (Gemm::get_workspace_size(args) != 0U) {
        return false;
    }
    auto params = GemmKernel::to_underlying_arguments(args, nullptr);
    constexpr bool kStatic1x1x1 =
        cute::is_static_v<typename GemmKernel::DispatchPolicy::ClusterShape> &&
        (cute::size(typename GemmKernel::DispatchPolicy::ClusterShape{}) == 1);
    const dim3 block = GemmKernel::get_block_shape();
    const dim3 grid = Gemm::get_grid_shape(params);
    if constexpr (kStatic1x1x1) {
        cutlass::device_kernel<GemmKernel>
            <<<grid, block, static_cast<std::size_t>(GemmKernel::SharedStorageSize), stream>>>(
                params
            );
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    } else {
        const dim3 cluster(
            cute::size<0>(typename GemmKernel::DispatchPolicy::ClusterShape{}),
            cute::size<1>(typename GemmKernel::DispatchPolicy::ClusterShape{}),
            cute::size<2>(typename GemmKernel::DispatchPolicy::ClusterShape{})
        );
        if (cutlass::ClusterLauncher::check_cluster_dims(grid, cluster) !=
            cutlass::Status::kSuccess) {
            return false;
        }
        auto launch_cfg = cutlass::ClusterLauncher::make_cluster_launch_config(
            grid,
            cluster,
            block,
            static_cast<std::size_t>(GemmKernel::SharedStorageSize),
            stream,
            false
        );
        const void* const kptr = reinterpret_cast<const void*>(cutlass::device_kernel<GemmKernel>);
        void* kparams[] = {&params};
        const cudaError_t err = cudaLaunchKernelExC(&launch_cfg.launch_config, kptr, kparams);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
}

}  // namespace hydra3::v71::kernels::h100_ffn_evt_detail

#endif
