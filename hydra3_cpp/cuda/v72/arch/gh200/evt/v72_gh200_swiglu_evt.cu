#include "hydra3/v72/arch/gh200_evt.hpp"

#if !defined(HYDRA3_ENABLE_GH200_CUTLASS_EVT) || (HYDRA3_ENABLE_GH200_CUTLASS_EVT == 0)

namespace hydra3::v72::gh200 {

bool v72_gh200_evt_available() noexcept {
    return false;
}

bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig&,
    const GateUpSwigluFwdEvtViews&,
    cudaStream_t
) {
    return false;
}

bool try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
    const WdownDxSwigluBwdEvtConfig&,
    const WdownDxSwigluBwdEvtViews&,
    cudaStream_t
) {
    return false;
}

}  // namespace hydra3::v72::gh200

#else

#ifndef CUTLASS_ENABLE_GDC_FOR_SM90
#define CUTLASS_ENABLE_GDC_FOR_SM90 1
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>

#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/arch/mma_sm90_gmma.hpp"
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
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::evt_detail {

inline constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
inline constexpr int kMaxCachedDevs = 16;

using TilePP64x128 = cute::Shape<cute::_64, cute::_128, cute::_64>;
using TilePP128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop256 = cute::Shape<cute::_256, cute::_128, cute::_64>;
using EpiTile64x64 = cute::Shape<cute::_64, cute::_64>;
using Cluster2x1x1 = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Cluster1x1x1 = cute::Shape<cute::_1, cute::_1, cute::_1>;

__device__ __forceinline__ float sigmoidf_fast(float x) noexcept {
    return __frcp_rn(1.0F + __expf(-x));
}

// SwiGLU forward compute op: silu(gate) * up (matches v72_swiglu_fwd_vec8_kernel bit-for-bit).
template <class T>
struct V72Gh200SwiGluFwdOp {
    __device__ __forceinline__ T operator()(T g, T u) const noexcept {
        const float gf = static_cast<float>(g);
        const float uf = static_cast<float>(u);
        return static_cast<T>(gf * sigmoidf_fast(gf) * uf);
    }
};

template <class T, int N>
struct V72Gh200SwiGluFwdOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& u
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float gf = static_cast<float>(g[i]);
            const float uf = static_cast<float>(u[i]);
            out[i] = static_cast<T>(gf * sigmoidf_fast(gf) * uf);
        }
        return out;
    }
};

// Shared sigmoid(gate) op for SwiGLU backward DAG (1 expf + 1 rcp per element across d_gate & d_up).
template <class T>
struct V72Gh200SigmoidOp {
    __device__ __forceinline__ T operator()(T g) const noexcept {
        return static_cast<T>(sigmoidf_fast(static_cast<float>(g)));
    }
};

template <class T, int N>
struct V72Gh200SigmoidOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& g
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(sigmoidf_fast(static_cast<float>(g[i])));
        }
        return out;
    }
};

// SwiGLU backward d_up = d_act * gate * sigmoid(gate).
template <class T>
struct V72Gh200SwiGluDupOp {
    __device__ __forceinline__ T operator()(T dy, T g, T s) const noexcept {
        return static_cast<T>(
            static_cast<float>(dy) * static_cast<float>(g) * static_cast<float>(s)
        );
    }
};

template <class T, int N>
struct V72Gh200SwiGluDupOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& dy,
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& s
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(
                static_cast<float>(dy[i]) * static_cast<float>(g[i]) * static_cast<float>(s[i])
            );
        }
        return out;
    }
};

// SwiGLU backward d_gate = d_act * up * s * (1 + gate * (1 - s)).
template <class T>
struct V72Gh200SwiGluDgateOp {
    __device__ __forceinline__ T operator()(T dy, T g, T s, T u) const noexcept {
        const float dyf = static_cast<float>(dy);
        const float gf = static_cast<float>(g);
        const float sf = static_cast<float>(s);
        const float uf = static_cast<float>(u);
        const float dsilu = sf * fmaf(gf, 1.0F - sf, 1.0F);
        return static_cast<T>(dyf * uf * dsilu);
    }
};

template <class T, int N>
struct V72Gh200SwiGluDgateOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& dy,
        const cutlass::Array<T, N>& g,
        const cutlass::Array<T, N>& s,
        const cutlass::Array<T, N>& u
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float dyf = static_cast<float>(dy[i]);
            const float gf = static_cast<float>(g[i]);
            const float sf = static_cast<float>(s[i]);
            const float uf = static_cast<float>(u[i]);
            const float dsilu = sf * fmaf(gf, 1.0F - sf, 1.0F);
            out[i] = static_cast<T>(dyf * uf * dsilu);
        }
        return out;
    }
};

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

// Env override HYDRA3_GH200_SWIGLU_EVT:
//   unset (-1) = auto: OFF (0) for all (W, F) shapes — live GH200 Pass-2 (Slurm 3835360) proved
//                standalone cuBLASLt + v72_swiglu_{fwd,bwd}_f512 (97-98% HBM3e) beats
//                SWIGLU_EVT=5 by 243.6 ms/steady gen. Use explicit 1..6 for future v7.4 A/B.
//   0          = force OFF for all shapes (standard cuBLASLt + standalone SwiGLU).
//   1          = PingPong 128x128 2x1/1x1 (2-pass Fwd, EpiAuto Bwd).
//   2          = Coop 256x128 2x1/1x1.
//   3          = PingPong 128x128 1x1.
//   4          = Coop 128x128 2x1/1x1.
//   5          = Explicit single-pass W256/F512 Fwd + BwdPP64x128_E64_1x1 Bwd.
//   6          = A/B knob: single-pass W256/F512 Fwd + BwdPP128_1x1 Bwd.
[[nodiscard]] inline int resolve_evt_mode() noexcept {
    static const int kMode = []() noexcept -> int {
        const char* env = std::getenv("HYDRA3_GH200_SWIGLU_EVT");
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        return parse_env_int("HYDRA3_GH200_SWIGLU_EVT", -1, 0, 6);
    }();
    return kMode;
}

[[nodiscard]] inline int resolve_evt_mask() noexcept {
    static const int kMask = parse_env_int("HYDRA3_GH200_SWIGLU_EVT_MASK", 3, 0, 3);
    return kMask;
}

[[nodiscard]] inline bool resolve_evt_pdl() noexcept {
    static const bool kPdl = parse_env_int("HYDRA3_GH200_SWIGLU_EVT_PDL", 1, 0, 1) != 0;
    return kPdl;
}

[[nodiscard]] inline int resolve_evt_raster() noexcept {
    static const int kRaster = parse_env_int("HYDRA3_GH200_SWIGLU_EVT_RASTER", 1, 0, 2);
    return kRaster;
}

[[nodiscard]] inline int resolve_evt_swizzle() noexcept {
    static const int kSwizzle = parse_env_int("HYDRA3_GH200_SWIGLU_EVT_SWIZZLE", 1, 1, 16);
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
        std::atomic<int> state{0};
        int sm_count = 0;
        int max_active_clusters = 0;
    };

    static std::array<DevEntry, kMaxCachedDevs> cache{};
    static std::mutex init_mu;

    auto& entry = cache[static_cast<std::size_t>(dev)];
    int st = entry.state.load(std::memory_order_acquire);
    if (st == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) &&
            (cap != cudaStreamCaptureStatusNone);
        std::lock_guard<std::mutex> lock(init_mu);
        st = entry.state.load(std::memory_order_relaxed);
        if (st == 0) {
            cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped =
                capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
            if (capturing && !swapped) {
                (void)cudaGetLastError();
                return false;
            }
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
            if (swapped) {
                (void)cudaThreadExchangeStreamCaptureMode(&cap_mode);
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
[[nodiscard]] bool launch_gemm_zero_ws_pdl(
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
    const dim3 block = GemmKernel::get_block_shape();
    const dim3 grid = Gemm::get_grid_shape(params);
    const bool use_pdl = resolve_evt_pdl();
    const void* const kptr = reinterpret_cast<const void*>(cutlass::device_kernel<GemmKernel>);
    void* kparams[] = {&params};

    constexpr bool kStatic1x1x1 =
        cute::is_static_v<typename GemmKernel::DispatchPolicy::ClusterShape> &&
        (cute::size(typename GemmKernel::DispatchPolicy::ClusterShape{}) == 1);
    if constexpr (kStatic1x1x1) {
        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = grid;
        lcfg.blockDim = block;
        lcfg.dynamicSmemBytes = static_cast<std::size_t>(GemmKernel::SharedStorageSize);
        lcfg.stream = stream;
        cudaLaunchAttribute pdl_attr{};
        if (use_pdl) {
            pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            pdl_attr.val.programmaticStreamSerializationAllowed = 1;
            lcfg.attrs = &pdl_attr;
            lcfg.numAttrs = 1U;
        }
        const cudaError_t err = cudaLaunchKernelExC(&lcfg, kptr, kparams);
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
            use_pdl
        );
        launch_cfg.launch_config.attrs = launch_cfg.launch_attribute;
        const cudaError_t err = cudaLaunchKernelExC(&launch_cfg.launch_config, kptr, kparams);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
}

// Single-pass persistent Hopper sm_90a WGMMA + TMA fused GateUp + SwiGLU forward for W=256, F=512:
//   - Tile: BM=128 (2 math WGs x 64 rows), BN_pair=64 (64 gate + 64 up = 128 WGMMA cols), K=256 (4 x 64)
//   - One MMA_64x128x16_F32BF16BF16_SS computes matching gate[0..31] and up[32..63] in the same
//     thread registers from a single SMEM read of X (zero warp shuffles, 64 acc regs << 232 -> STACK:0).
//   - Double-buffered X[2][128, 256] (128 KiB) stays pinned in SMEM across consecutive n_tiles of
//     the same m_tile (cuts X TMA traffic by up to 8x) while prefetching next_m_tile behind compute.
//   - Inference (kSaveGateUp=false): writes act[M, 512] ONLY -> -72.6% HBM traffic vs baseline!
//   - Training  (kSaveGateUp=true):  writes gate_up[M, 1024] + act[M, 512] in one pass -> -36.3% HBM!
inline constexpr int kSpMaxOptInSmemBytes = 232448;
inline constexpr int kSpBM = 128;
inline constexpr int kSpBNPair = 64;
inline constexpr int kSpBK = 64;
inline constexpr int kSpNTiles = 8;  // F=512 / 64
inline constexpr int kSpKSlabs = 4;  // W=256 / 64
inline constexpr int kSpXSlots = 2;
inline constexpr std::uint32_t kSpXSlabBytes = 128U * 64U * 2U;  // 16 KiB
inline constexpr std::uint32_t kSpXSlotBytes = 4U * kSpXSlabBytes;  // 64 KiB
inline constexpr std::uint32_t kSpWStageBytes = 128U * 64U * 2U;  // 16 KiB (64 gate + 64 up)
inline constexpr std::uint32_t kSpOutTileBytes = 64U * 64U * 2U;  // 8 KiB
inline constexpr std::uint32_t kSpMbarBlockBytes = 1024U;

template <bool kSaveGateUp>
inline constexpr int kSpWStages = kSaveGateUp ? 3 : 4;

template <bool kSaveGateUp>
inline constexpr int kSpOutBufsPerWg = kSaveGateUp ? 3 : 2;

template <bool kSaveGateUp>
[[nodiscard]] constexpr std::size_t sp_fwd_smem_bytes() noexcept {
    return static_cast<std::size_t>(kSpXSlots) * kSpXSlotBytes +
        static_cast<std::size_t>(kSpWStages<kSaveGateUp>) * kSpWStageBytes +
        static_cast<std::size_t>(2 * kSpOutBufsPerWg<kSaveGateUp>) * kSpOutTileBytes +
        static_cast<std::size_t>(kSpMbarBlockBytes);
}

static_assert(sp_fwd_smem_bytes<false>() == 230400U);
static_assert(sp_fwd_smem_bytes<true>() == 230400U);
static_assert(sp_fwd_smem_bytes<false>() <= static_cast<std::size_t>(kSpMaxOptInSmemBytes));
static_assert(sp_fwd_smem_bytes<true>() <= static_cast<std::size_t>(kSpMaxOptInSmemBytes));

// Hopper WGMMA descriptor upper bits for 128B-swizzled K-major BF16 (SBO=1024B -> 64, LBO=1, B128=1).
inline constexpr std::uint64_t kSpWgmmaDescHi128B =
    (1ULL << 16U) | ((static_cast<std::uint64_t>(1024U >> 4U) & 0x3FFFULL) << 32U) | (1ULL << 62U);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HYDRA3_V72_SP_SM90A 1
#else
#define HYDRA3_V72_SP_SM90A 0
#endif

#if HYDRA3_V72_SP_SM90A

__device__ __forceinline__ std::uint32_t sp_bf162_to_u32(__nv_bfloat162 v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ std::uint32_t sp_swiglu_fwd_bf162(
    __nv_bfloat162 g,
    __nv_bfloat162 u
) noexcept {
    const float2 fg = __bfloat1622float2(g);
    const float2 fu = __bfloat1622float2(u);
    const __nv_bfloat162 y =
        __floats2bfloat162_rn(fg.x * sigmoidf_fast(fg.x) * fu.x, fg.y * sigmoidf_fast(fg.y) * fu.y);
    return sp_bf162_to_u32(y);
}

__device__ __forceinline__ void sp_pdl_wait() noexcept {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void sp_pdl_launch_dependents() noexcept {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

template <int kRegs>
__device__ __forceinline__ void sp_warpgroup_reg_dealloc() noexcept {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kRegs>
__device__ __forceinline__ void sp_warpgroup_reg_alloc() noexcept {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kBarId, int kThreads>
__device__ __forceinline__ void sp_named_bar_sync() noexcept {
    asm volatile("bar.sync %0, %1;\n" : : "n"(kBarId), "n"(kThreads) : "memory");
}

__device__ __forceinline__ void sp_wg_bar_sync(int math_wg) noexcept {
    if (math_wg == 0) {
        sp_named_bar_sync<1, 128>();
    } else {
        sp_named_bar_sync<2, 128>();
    }
}

__device__ __forceinline__ void sp_fence_proxy_async_cta() noexcept {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void sp_prefetch_tensormap(const CUtensorMap* desc) noexcept {
    asm volatile("prefetch.tensormap [%0];\n" : : "l"(desc) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_init(std::uint32_t mbar, std::uint32_t count) noexcept {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(mbar), "r"(count) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_arrive_expect_tx(
    std::uint32_t mbar,
    std::uint32_t tx_bytes
) noexcept {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(mbar), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void sp_mbarrier_arrive_cta(std::uint32_t mbar) noexcept {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" : : "r"(mbar) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_wait_parity(
    std::uint32_t mbar,
    std::uint32_t phase
) noexcept {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_V72_SP_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_V72_SP_WAIT_%=;\n\t"
        "}\n"
        :
        : "r"(mbar), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void sp_tma_load_2d_cta(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar
) noexcept {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar)
        : "memory"
    );
}

__device__ __forceinline__ void sp_tma_store_2d_cta(
    std::uint32_t smem_src,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1
) noexcept {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
                 :
                 : "l"(tensor_map), "r"(smem_src), "r"(coord0), "r"(coord1)
                 : "memory");
}

__device__ __forceinline__ void sp_stmatrix_x4(
    std::uint32_t smem_addr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) noexcept {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
}

__device__ __forceinline__ std::uint64_t sp_make_wgmma_desc_128b(std::uint32_t smem_addr) noexcept {
    const std::uint64_t lo = static_cast<std::uint64_t>((smem_addr & 0x3FFFFU) >> 4U);
    return kSpWgmmaDescHi128B | lo;
}

__device__ __forceinline__ void sp_wgmma_fence_operands_64(float (&acc)[64]) noexcept {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        cute::warpgroup_fence_operand(acc[i]);
    }
}

template <bool kScaleD>
__device__ __forceinline__ void sp_wgmma_m64n128k16_bf16(
    float (&d)[64],
    std::uint64_t desc_a,
    std::uint64_t desc_b
) noexcept {
    using Atom = cute::SM90::GMMA::
        MMA_64x128x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
    constexpr auto kScale =
        kScaleD ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero;
    Atom::fma(
        desc_a,
        desc_b,
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        d[10],
        d[11],
        d[12],
        d[13],
        d[14],
        d[15],
        d[16],
        d[17],
        d[18],
        d[19],
        d[20],
        d[21],
        d[22],
        d[23],
        d[24],
        d[25],
        d[26],
        d[27],
        d[28],
        d[29],
        d[30],
        d[31],
        d[32],
        d[33],
        d[34],
        d[35],
        d[36],
        d[37],
        d[38],
        d[39],
        d[40],
        d[41],
        d[42],
        d[43],
        d[44],
        d[45],
        d[46],
        d[47],
        d[48],
        d[49],
        d[50],
        d[51],
        d[52],
        d[53],
        d[54],
        d[55],
        d[56],
        d[57],
        d[58],
        d[59],
        d[60],
        d[61],
        d[62],
        d[63],
        kScale
    );
}

template <bool kSaveGateUp>
__device__ __forceinline__ void run_gateup_swiglu_fwd_w256_f512_sm90a(
    std::uint8_t* smem_raw,
    const CUtensorMap& tma_x,
    const CUtensorMap& tma_w,
    const CUtensorMap& tma_act,
    [[maybe_unused]] const CUtensorMap* tma_gu_opt,
    int m_rows,
    int num_ctas
) noexcept {
    constexpr int kWStg = kSpWStages<kSaveGateUp>;
    constexpr int kOutBufs = kSpOutBufsPerWg<kSaveGateUp>;

    const std::uint32_t sX_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw));
    const std::uint32_t sW_base = sX_base + static_cast<std::uint32_t>(kSpXSlots) * kSpXSlotBytes;
    const std::uint32_t sOut_base = sW_base + static_cast<std::uint32_t>(kWStg) * kSpWStageBytes;
    const std::uint32_t mbar_base =
        sOut_base + static_cast<std::uint32_t>(2 * kOutBufs) * kSpOutTileBytes;

    // Mbarrier layout (all 8B-aligned inside 1 KiB tail block):
    //   [0..7]                  : x_full_mbar[2][4]
    //   [8..9]                  : x_empty_mbar[2]
    //   [10..10+kWStg-1]        : w_full_mbar[kWStg]
    //   [10+kWStg..10+2*kWStg-1]: w_empty_mbar[kWStg]
    auto x_full_mbar = [&](int slot, int ks) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(slot * kSpKSlabs + ks) * 8U;
    };
    auto x_empty_mbar = [&](int slot) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(kSpXSlots * kSpKSlabs + slot) * 8U;
    };
    auto w_full_mbar = [&](int stg) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(kSpXSlots * (kSpKSlabs + 1) + stg) * 8U;
    };
    auto w_empty_mbar = [&](int stg) noexcept -> std::uint32_t {
        return mbar_base +
            static_cast<std::uint32_t>(kSpXSlots * (kSpKSlabs + 1) + kWStg + stg) * 8U;
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int cid = static_cast<int>(blockIdx.x);
    const int m_tiles = (m_rows + kSpBM - 1) / kSpBM;
    const int total_tiles = m_tiles * kSpNTiles;
    const int t_begin = static_cast<int>((static_cast<std::int64_t>(cid) * total_tiles) / num_ctas);
    const int t_end =
        static_cast<int>((static_cast<std::int64_t>(cid + 1) * total_tiles) / num_ctas);

    if (tid == 0) {
        sp_prefetch_tensormap(&tma_x);
        sp_prefetch_tensormap(&tma_w);
        sp_prefetch_tensormap(&tma_act);
        if constexpr (kSaveGateUp) {
            sp_prefetch_tensormap(tma_gu_opt);
        }
#pragma unroll
        for (int s = 0; s < kSpXSlots; ++s) {
#pragma unroll
            for (int ks = 0; ks < kSpKSlabs; ++ks) {
                sp_mbarrier_init(x_full_mbar(s, ks), 1U);
            }
            sp_mbarrier_init(x_empty_mbar(s), 8U);
        }
#pragma unroll
        for (int s = 0; s < kWStg; ++s) {
            sp_mbarrier_init(w_full_mbar(s), 1U);
            sp_mbarrier_init(w_empty_mbar(s), 8U);
        }
        sp_fence_proxy_async_cta();
    }
    __syncthreads();

    if (wg == 0) {
        sp_warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            sp_pdl_wait();
            int x_slot = 0;
            std::uint32_t x_phase = 0U;
            int w_stage = 0;
            std::uint32_t w_phase = 0U;

            for (int t = t_begin; t < t_end; ++t) {
                const int m_tile = t >> 3;
                const int n_tile = t & 7;
                const bool first_x = (t == t_begin) || (n_tile == 0);
                const bool last_x = ((t + 1) == t_end) || (n_tile == 7);

                if (first_x) {
                    sp_mbarrier_wait_parity(x_empty_mbar(x_slot), x_phase ^ 1U);
                    const std::int32_t m_crd = static_cast<std::int32_t>(m_tile * kSpBM);
                    const std::uint32_t sx_slot_dst =
                        sX_base + static_cast<std::uint32_t>(x_slot) * kSpXSlotBytes;
#pragma unroll
                    for (int ks = 0; ks < kSpKSlabs; ++ks) {
                        const std::uint32_t fmb = x_full_mbar(x_slot, ks);
                        sp_mbarrier_arrive_expect_tx(fmb, kSpXSlabBytes);
                        sp_tma_load_2d_cta(
                            sx_slot_dst + static_cast<std::uint32_t>(ks) * kSpXSlabBytes,
                            &tma_x,
                            static_cast<std::int32_t>(ks * kSpBK),
                            m_crd,
                            fmb
                        );
                    }
                }

                const std::int32_t n_col = static_cast<std::int32_t>(n_tile * kSpBNPair);
#pragma unroll
                for (int ks = 0; ks < kSpKSlabs; ++ks) {
                    sp_mbarrier_wait_parity(w_empty_mbar(w_stage), w_phase ^ 1U);
                    const std::uint32_t fmb = w_full_mbar(w_stage);
                    const std::uint32_t sw_dst =
                        sW_base + static_cast<std::uint32_t>(w_stage) * kSpWStageBytes;
                    const std::int32_t k_crd = static_cast<std::int32_t>(ks * kSpBK);
                    sp_mbarrier_arrive_expect_tx(fmb, kSpWStageBytes);
                    sp_tma_load_2d_cta(sw_dst, &tma_w, k_crd, n_col, fmb);
                    sp_tma_load_2d_cta(sw_dst + 8192U, &tma_w, k_crd, 512 + n_col, fmb);
                    if (++w_stage == kWStg) {
                        w_stage = 0;
                        w_phase ^= 1U;
                    }
                }

                if (last_x) {
                    if (++x_slot == kSpXSlots) {
                        x_slot = 0;
                        x_phase ^= 1U;
                    }
                }
            }
        }
        sp_pdl_launch_dependents();
        return;
    }

    sp_warpgroup_reg_alloc<232>();
    const int math_wg = wg - 1;
    const int local_tid = tid & 127;
    const int wg_warp = local_tid >> 5;
    const int lane = local_tid & 31;
    const int st_row = wg_warp * 16 + (lane & 15);
    const std::uint32_t sOut_wg_base =
        sOut_base + static_cast<std::uint32_t>(math_wg * kOutBufs) * kSpOutTileBytes;

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        acc[i] = 0.0F;
    }

    int x_slot = 0;
    std::uint32_t x_phase = 0U;
    int w_stage = 0;
    std::uint32_t w_phase = 0U;
    [[maybe_unused]] int out_stage = 0;

    for (int t = t_begin; t < t_end; ++t) {
        const int m_tile = t >> 3;
        const int n_tile = t & 7;
        const bool first_x = (t == t_begin) || (n_tile == 0);
        const bool last_x = ((t + 1) == t_end) || (n_tile == 7);

        const std::uint32_t sx_wg_base = sX_base +
            static_cast<std::uint32_t>(x_slot) * kSpXSlotBytes +
            static_cast<std::uint32_t>(math_wg) * 8192U;

        int prev_w_stage = 0;
#pragma unroll
        for (int ks = 0; ks < kSpKSlabs; ++ks) {
            if (first_x) {
                sp_mbarrier_wait_parity(x_full_mbar(x_slot, ks), x_phase);
            }
            const int cur_w_stage = w_stage;
            sp_mbarrier_wait_parity(w_full_mbar(cur_w_stage), w_phase);
            if (++w_stage == kWStg) {
                w_stage = 0;
                w_phase ^= 1U;
            }

            const std::uint64_t desc_a = sp_make_wgmma_desc_128b(
                sx_wg_base + static_cast<std::uint32_t>(ks) * kSpXSlabBytes
            );
            const std::uint64_t desc_b = sp_make_wgmma_desc_128b(
                sW_base + static_cast<std::uint32_t>(cur_w_stage) * kSpWStageBytes
            );

            sp_wgmma_fence_operands_64(acc);
            cute::warpgroup_arrive();
            if (ks == 0) {
                sp_wgmma_m64n128k16_bf16<false>(acc, desc_a, desc_b);
            } else {
                sp_wgmma_m64n128k16_bf16<true>(acc, desc_a, desc_b);
            }
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 2ULL, desc_b + 2ULL);
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 4ULL, desc_b + 4ULL);
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 6ULL, desc_b + 6ULL);
            cute::warpgroup_commit_batch();
            sp_wgmma_fence_operands_64(acc);

            if (ks > 0) {
                cute::warpgroup_wait<1>();
                if (lane == 0) {
                    sp_mbarrier_arrive_cta(w_empty_mbar(prev_w_stage));
                }
            }
            prev_w_stage = cur_w_stage;
        }
        cute::warpgroup_wait<0>();
        sp_wgmma_fence_operands_64(acc);
        if (lane == 0) {
            sp_mbarrier_arrive_cta(w_empty_mbar(prev_w_stage));
            if (last_x) {
                sp_mbarrier_arrive_cta(x_empty_mbar(x_slot));
            }
        }
        if (last_x) {
            if (++x_slot == kSpXSlots) {
                x_slot = 0;
                x_phase ^= 1U;
            }
        }

        const int wg_row_base = m_tile * kSpBM + math_wg * 64;
        if (wg_row_base < m_rows) {
            if (local_tid == 0) {
                if constexpr (kSaveGateUp) {
                    cute::tma_store_wait<0>();
                } else {
                    cute::tma_store_wait<1>();
                }
            }
            sp_wg_bar_sync(math_wg);

            const std::uint32_t sAct_base = [&]() noexcept -> std::uint32_t {
                if constexpr (kSaveGateUp) {
                    return sOut_wg_base + 2U * kSpOutTileBytes;
                } else {
                    return sOut_wg_base + static_cast<std::uint32_t>(out_stage) * kSpOutTileBytes;
                }
            }();

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int b = p * 8;
                const __nv_bfloat162 g01 = __floats2bfloat162_rn(acc[b + 0], acc[b + 1]);
                const __nv_bfloat162 g23 = __floats2bfloat162_rn(acc[b + 2], acc[b + 3]);
                const __nv_bfloat162 g45 = __floats2bfloat162_rn(acc[b + 4], acc[b + 5]);
                const __nv_bfloat162 g67 = __floats2bfloat162_rn(acc[b + 6], acc[b + 7]);

                const __nv_bfloat162 u01 = __floats2bfloat162_rn(acc[32 + b + 0], acc[32 + b + 1]);
                const __nv_bfloat162 u23 = __floats2bfloat162_rn(acc[32 + b + 2], acc[32 + b + 3]);
                const __nv_bfloat162 u45 = __floats2bfloat162_rn(acc[32 + b + 4], acc[32 + b + 5]);
                const __nv_bfloat162 u67 = __floats2bfloat162_rn(acc[32 + b + 6], acc[32 + b + 7]);

                const std::uint32_t a0 = sp_swiglu_fwd_bf162(g01, u01);
                const std::uint32_t a1 = sp_swiglu_fwd_bf162(g23, u23);
                const std::uint32_t a2 = sp_swiglu_fwd_bf162(g45, u45);
                const std::uint32_t a3 = sp_swiglu_fwd_bf162(g67, u67);

                const int st_c8 = (p * 2) + (lane >> 4);
                const std::uint32_t st_off =
                    static_cast<std::uint32_t>(st_row * 128 + ((st_c8 ^ (st_row & 7)) * 16));
                sp_stmatrix_x4(sAct_base + st_off, a0, a1, a2, a3);
                if constexpr (kSaveGateUp) {
                    sp_stmatrix_x4(
                        sOut_wg_base + st_off,
                        sp_bf162_to_u32(g01),
                        sp_bf162_to_u32(g23),
                        sp_bf162_to_u32(g45),
                        sp_bf162_to_u32(g67)
                    );
                    sp_stmatrix_x4(
                        sOut_wg_base + kSpOutTileBytes + st_off,
                        sp_bf162_to_u32(u01),
                        sp_bf162_to_u32(u23),
                        sp_bf162_to_u32(u45),
                        sp_bf162_to_u32(u67)
                    );
                }
            }

            sp_fence_proxy_async_cta();
            sp_wg_bar_sync(math_wg);

            if (local_tid == 0) {
                const std::int32_t n_col = static_cast<std::int32_t>(n_tile * kSpBNPair);
                const std::int32_t m_crd = static_cast<std::int32_t>(wg_row_base);
                sp_tma_store_2d_cta(sAct_base, &tma_act, n_col, m_crd);
                if constexpr (kSaveGateUp) {
                    sp_tma_store_2d_cta(sOut_wg_base, tma_gu_opt, n_col, m_crd);
                    sp_tma_store_2d_cta(
                        sOut_wg_base + kSpOutTileBytes,
                        tma_gu_opt,
                        512 + n_col,
                        m_crd
                    );
                }
                cute::tma_store_arrive();
            }
            if constexpr (!kSaveGateUp) {
                out_stage ^= 1;
            }
        }
    }

    if (local_tid == 0) {
        cute::tma_store_wait<0>();
    }
    sp_wg_bar_sync(math_wg);
    sp_pdl_launch_dependents();
}

#endif  // HYDRA3_V72_SP_SM90A

__global__ void __launch_bounds__(384, 1) v72_gh200_gateup_swiglu_fwd_w256_f512_infer_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_act,
    int m_rows,
    int num_ctas
) {
#if HYDRA3_V72_SP_SM90A
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    run_gateup_swiglu_fwd_w256_f512_sm90a<false>(
        smem_raw,
        tma_x,
        tma_w,
        tma_act,
        nullptr,
        m_rows,
        num_ctas
    );
#else
    (void)tma_x;
    (void)tma_w;
    (void)tma_act;
    (void)m_rows;
    (void)num_ctas;
    __trap();
#endif
}

__global__ void __launch_bounds__(384, 1) v72_gh200_gateup_swiglu_fwd_w256_f512_train_kernel(
    const __grid_constant__ CUtensorMap tma_x,
    const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_act,
    const __grid_constant__ CUtensorMap tma_gu,
    int m_rows,
    int num_ctas
) {
#if HYDRA3_V72_SP_SM90A
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    run_gateup_swiglu_fwd_w256_f512_sm90a<true>(
        smem_raw,
        tma_x,
        tma_w,
        tma_act,
        &tma_gu,
        m_rows,
        num_ctas
    );
#else
    (void)tma_x;
    (void)tma_w;
    (void)tma_act;
    (void)tma_gu;
    (void)m_rows;
    (void)num_ctas;
    __trap();
#endif
}

[[nodiscard]] inline bool encode_tma_2d_bf16_sw128(
    CUtensorMap& map,
    const void* gmem_ptr,
    int dim0_inner,
    int dim1_outer,
    int box0_inner,
    int box1_outer
) noexcept {
    if (gmem_ptr == nullptr || dim0_inner <= 0 || dim1_outer <= 0 || box0_inner <= 0 ||
        box1_outer <= 0) {
        return false;
    }
    if (!detail::al16(gmem_ptr) || ((dim0_inner & 7) != 0)) {
        return false;
    }
    const cuuint64_t global_dims[2] = {
        static_cast<cuuint64_t>(dim0_inner),
        static_cast<cuuint64_t>(dim1_outer),
    };
    const cuuint64_t global_strides[1] = {
        static_cast<cuuint64_t>(dim0_inner) * static_cast<cuuint64_t>(2U)
    };
    const cuuint32_t box_dims[2] = {
        static_cast<cuuint32_t>(box0_inner),
        static_cast<cuuint32_t>(box1_outer),
    };
    const cuuint32_t elem_strides[2] = {1U, 1U};
    return cuTensorMapEncodeTiled(
               &map,
               CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
               2U,
               const_cast<void*>(gmem_ptr),
               global_dims,
               global_strides,
               box_dims,
               elem_strides,
               CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

template <bool kSaveGateUp>
[[nodiscard]] bool ensure_singlepass_fwd_ready(
    int dev,
    cudaStream_t stream,
    int& out_sm_count
) noexcept {
    if (dev < 0 || dev >= kMaxCachedDevs) {
        return false;
    }

    struct DevEntry {
        std::atomic<int> state{0};
        int sm_count = 0;
    };

    static std::array<DevEntry, kMaxCachedDevs> cache{};
    static std::mutex init_mu;

    auto& entry = cache[static_cast<std::size_t>(dev)];
    int st = entry.state.load(std::memory_order_acquire);
    if (st == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess) &&
            (cap != cudaStreamCaptureStatusNone);
        std::lock_guard<std::mutex> lock(init_mu);
        st = entry.state.load(std::memory_order_relaxed);
        if (st == 0) {
            cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped =
                capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
            if (capturing && !swapped) {
                (void)cudaGetLastError();
                return false;
            }
            (void)cuInit(0U);
            bool ok = true;
            constexpr int kSmemBytes = static_cast<int>(sp_fwd_smem_bytes<kSaveGateUp>());
            const void* const kptr = kSaveGateUp
                ? reinterpret_cast<const void*>(v72_gh200_gateup_swiglu_fwd_w256_f512_train_kernel)
                : reinterpret_cast<const void*>(v72_gh200_gateup_swiglu_fwd_w256_f512_infer_kernel);
            if (cudaFuncSetAttribute(
                    kptr,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kSmemBytes
                ) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
            }
            if (ok) {
                (void)
                    cudaFuncSetAttribute(kptr, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                int sm = 0;
                if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) ==
                        cudaSuccess &&
                    sm > 0) {
                    entry.sm_count = sm;
                } else {
                    (void)cudaGetLastError();
                    ok = false;
                }
            }
            if (swapped) {
                (void)cudaThreadExchangeStreamCaptureMode(&cap_mode);
            }
            st = ok ? 1 : -1;
            entry.state.store(st, std::memory_order_release);
        }
    }
    if (st != 1) {
        return false;
    }
    out_sm_count = entry.sm_count;
    return true;
}

[[nodiscard]] bool launch_singlepass_gateup_swiglu_fwd_w256_f512(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    int dev,
    cudaStream_t stream
) noexcept {
    const bool save_gu = (v.gate_up_bf16_out != nullptr);
    int sm_count = 0;
    if (save_gu) {
        if (!ensure_singlepass_fwd_ready<true>(dev, stream, sm_count)) {
            return false;
        }
    } else {
        if (!ensure_singlepass_fwd_ready<false>(dev, stream, sm_count)) {
            return false;
        }
    }

    CUtensorMap tma_x{};
    CUtensorMap tma_w{};
    CUtensorMap tma_act{};
    if (!encode_tma_2d_bf16_sw128(tma_x, v.x_bf16, 256, cfg.rows, kSpBK, kSpBM) ||
        !encode_tma_2d_bf16_sw128(tma_w, v.w_gate_up_bf16, 256, 1024, kSpBK, kSpBNPair) ||
        !encode_tma_2d_bf16_sw128(tma_act, v.act_bf16_out, 512, cfg.rows, kSpBNPair, 64)) {
        return false;
    }

    const int m_tiles = (cfg.rows + kSpBM - 1) / kSpBM;
    const int total_tiles = m_tiles * kSpNTiles;
    const int num_ctas = std::min(total_tiles, sm_count);
    if (num_ctas <= 0) {
        return false;
    }

    cudaLaunchConfig_t lcfg{};
    lcfg.gridDim = dim3(static_cast<unsigned int>(num_ctas), 1U, 1U);
    lcfg.blockDim = dim3(384U, 1U, 1U);
    lcfg.dynamicSmemBytes = save_gu ? sp_fwd_smem_bytes<true>() : sp_fwd_smem_bytes<false>();
    lcfg.stream = stream;

    cudaLaunchAttribute pdl_attr{};
    if (resolve_evt_pdl()) {
        pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        pdl_attr.val.programmaticStreamSerializationAllowed = 1;
        lcfg.attrs = &pdl_attr;
        lcfg.numAttrs = 1U;
    }

    cudaError_t err = cudaSuccess;
    if (save_gu) {
        CUtensorMap tma_gu{};
        if (!encode_tma_2d_bf16_sw128(tma_gu, v.gate_up_bf16_out, 1024, cfg.rows, kSpBNPair, 64)) {
            return false;
        }
        err = cudaLaunchKernelEx(
            &lcfg,
            v72_gh200_gateup_swiglu_fwd_w256_f512_train_kernel,
            tma_x,
            tma_w,
            tma_act,
            tma_gu,
            cfg.rows,
            num_ctas
        );
    } else {
        err = cudaLaunchKernelEx(
            &lcfg,
            v72_gh200_gateup_swiglu_fwd_w256_f512_infer_kernel,
            tma_x,
            tma_w,
            tma_act,
            cfg.rows,
            num_ctas
        );
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// P5.1 Step 1: Up GEMM = up[M, F] = bf16_rn(X[M, W] @ W_up[F, W]^T)
// Writes directly to gate_up[:, F:] (stride 2*F) in training or up_scratch (stride F) in eval.
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct UpGemmKernel {
    using ElementA = cutlass::bfloat16_t;
    using ElementB = cutlass::bfloat16_t;
    using ElementC = void;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 8;

    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::no_op, cutlass::bfloat16_t, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        TileShape,
        ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator,
        ElementCompute,
        ElementC,
        LayoutC,
        kAlign,
        ElementD,
        LayoutD,
        kAlign,
        EpilogueSchedule,
        EvtCallbacks>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        ElementA,
        LayoutA,
        kAlign,
        ElementB,
        LayoutB,
        kAlign,
        ElementAccumulator,
        TileShape,
        ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    [[nodiscard]] static bool run(
        int m,
        int f,
        int w,
        const __nv_bfloat16* x_bf16,
        const __nv_bfloat16* w_up_bf16,
        __nv_bfloat16* up_out_bf16,
        std::int64_t up_row_stride,
        int dev,
        cudaStream_t stream
    ) noexcept {
        cutlass::KernelHardwareInfo hw{};
        if (!ensure_kernel_ready<GemmKernel>(dev, stream, hw)) {
            return false;
        }
        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideC = typename GemmKernel::StrideC;
        using StrideD = typename GemmKernel::StrideD;

        const StrideA dA{static_cast<std::int64_t>(w), cute::_1{}, std::int64_t{0}};
        const StrideB dB{static_cast<std::int64_t>(w), cute::_1{}, std::int64_t{0}};
        const StrideC dC{up_row_stride, cute::_1{}, std::int64_t{0}};
        const StrideD dD{up_row_stride, cute::_1{}, std::int64_t{0}};
        const typename EvtCallbacks::Arguments evt_args{{}, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, f, w, 1},
            {reinterpret_cast<const cutlass::bfloat16_t*>(x_bf16),
             dA,
             reinterpret_cast<const cutlass::bfloat16_t*>(w_up_bf16),
             dB},
            {evt_args, nullptr, dC, reinterpret_cast<cutlass::bfloat16_t*>(up_out_bf16), dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws_pdl<Gemm>(gemm_args, stream);
    }
};

// P5.1 Step 2: Gate + SwiGLU EVT = gate = bf16_rn(X @ W_gate^T),
//              [optional Sm90AuxStore -> gate_up[:, :F]],
//              act = bf16_rn(silu(gate) * up) [C TMA-loaded from up]
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct GateSwigluFwdEvtKernel {
    using ElementA = cutlass::bfloat16_t;
    using ElementB = cutlass::bfloat16_t;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 8;

    using EpiDesc = cutlass::epilogue::collective::detail::EpilogueDescriptor<
        TileShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementC,
        ElementD,
        EpilogueSchedule>;
    using AuxStoreDesc = cutlass::epilogue::collective::detail::
        AuxStoreDescriptor<EpiDesc, cutlass::layout::RowMajor, cutlass::bfloat16_t>;

    using GateRound = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::no_op, cutlass::bfloat16_t, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch>;
    using AuxStoreGate = cutlass::epilogue::fusion::Sm90AuxStore<
        AuxStoreDesc::Stages,
        typename AuxStoreDesc::EpilogueTile,
        typename AuxStoreDesc::Element,
        kRound,
        typename AuxStoreDesc::Stride,
        typename AuxStoreDesc::SmemLayoutAtom,
        typename AuxStoreDesc::CopyOpR2S,
        kAlign,
        true>;
    using StoreGate = cutlass::epilogue::fusion::Sm90EVT<AuxStoreGate, GateRound>;
    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::
            Sm90Compute<V72Gh200SwiGluFwdOp, cutlass::bfloat16_t, float, kRound>,
        StoreGate,
        cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        TileShape,
        ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator,
        ElementCompute,
        ElementC,
        LayoutC,
        kAlign,
        ElementD,
        LayoutD,
        kAlign,
        EpilogueSchedule,
        EvtCallbacks>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        ElementA,
        LayoutA,
        kAlign,
        ElementB,
        LayoutB,
        kAlign,
        ElementAccumulator,
        TileShape,
        ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    [[nodiscard]] static bool run(
        int m,
        int f,
        int w,
        const __nv_bfloat16* x_bf16,
        const __nv_bfloat16* w_gate_bf16,
        const __nv_bfloat16* up_in_bf16,
        std::int64_t up_row_stride,
        __nv_bfloat16* gate_aux_out_opt,
        __nv_bfloat16* act_out_bf16,
        int dev,
        cudaStream_t stream
    ) noexcept {
        cutlass::KernelHardwareInfo hw{};
        if (!ensure_kernel_ready<GemmKernel>(dev, stream, hw)) {
            return false;
        }
        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideC = typename GemmKernel::StrideC;
        using StrideD = typename GemmKernel::StrideD;
        using StrideAux = typename AuxStoreDesc::Stride;

        const StrideA dA{static_cast<std::int64_t>(w), cute::_1{}, std::int64_t{0}};
        const StrideB dB{static_cast<std::int64_t>(w), cute::_1{}, std::int64_t{0}};
        const StrideC dC{up_row_stride, cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(f), cute::_1{}, std::int64_t{0}};
        const StrideAux dAux{static_cast<std::int64_t>(2 * f), cute::_1{}, std::int64_t{0}};

        const typename GateRound::Arguments gate_round_args{{}, {}};
        const typename AuxStoreGate::Arguments aux_args{
            reinterpret_cast<cutlass::bfloat16_t*>(gate_aux_out_opt),
            dAux
        };
        const typename StoreGate::Arguments store_gate_args{gate_round_args, aux_args};
        const typename EvtCallbacks::Arguments evt_args{store_gate_args, {}, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, f, w, 1},
            {reinterpret_cast<const cutlass::bfloat16_t*>(x_bf16),
             dA,
             reinterpret_cast<const cutlass::bfloat16_t*>(w_gate_bf16),
             dB},
            {evt_args,
             reinterpret_cast<const cutlass::bfloat16_t*>(up_in_bf16),
             dC,
             reinterpret_cast<cutlass::bfloat16_t*>(act_out_bf16),
             dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws_pdl<Gemm>(gemm_args, stream);
    }
};

// P5.2 Backward: W_down dX + SwiGLU Backward DAG EVT (100% eliminates d_act HBM & v72_swiglu_bwd!)
//   d_act  = d_out[M, W] @ W_down[W, F]          (FP32 acc, stays in registers)
//   gate   = C TMA-load from gate_up[:, :F]      (stride 2*F)
//   up     = AuxLoad TMA from gate_up[:, F:]     (stride 2*F)
//   d_up   = AuxStore TMA to d_gate_up[:, F:]    (stride 2*F) = bf16_rn(d_act * gate * sig(gate))
//   d_gate = D TMA-store to d_gate_up[:, :F]     (stride 2*F) = bf16_rn(d_act * up * dsilu(gate))
template <
    class TileShape,
    class ClusterShape,
    class KernelSchedule,
    class EpilogueSchedule,
    class EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto>
struct WdownDxSwigluBwdEvtKernel {
    using ElementA = cutlass::bfloat16_t;
    using ElementB = cutlass::bfloat16_t;
    using ElementC = cutlass::bfloat16_t;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::RowMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 8;

    using EpiDesc = cutlass::epilogue::collective::detail::
        EpilogueDescriptor<TileShape, EpilogueTileType, ElementC, ElementD, EpilogueSchedule>;
    using AuxLoadDesc = cutlass::epilogue::collective::detail::
        AuxLoadDescriptor<EpiDesc, cutlass::layout::RowMajor, cutlass::bfloat16_t>;
    using AuxStoreDesc = cutlass::epilogue::collective::detail::
        AuxStoreDescriptor<EpiDesc, cutlass::layout::RowMajor, cutlass::bfloat16_t>;

    using AccFetch = cutlass::epilogue::fusion::Sm90AccFetch;
    using GateFetch = cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>;
    using SigCompute =
        cutlass::epilogue::fusion::Sm90Compute<V72Gh200SigmoidOp, float, float, kRound>;
    using DupCompute =
        cutlass::epilogue::fusion::Sm90Compute<V72Gh200SwiGluDupOp, float, float, kRound>;
    using AuxStoreDup = cutlass::epilogue::fusion::Sm90AuxStore<
        AuxStoreDesc::Stages,
        typename AuxStoreDesc::EpilogueTile,
        typename AuxStoreDesc::Element,
        kRound,
        typename AuxStoreDesc::Stride,
        typename AuxStoreDesc::SmemLayoutAtom,
        typename AuxStoreDesc::CopyOpR2S,
        kAlign,
        false>;
    using AuxLoadUp = cutlass::epilogue::fusion::Sm90AuxLoad<
        AuxLoadDesc::Stages,
        typename AuxLoadDesc::EpilogueTile,
        typename AuxLoadDesc::Element,
        typename AuxLoadDesc::Stride,
        typename AuxLoadDesc::SmemLayoutAtom,
        typename AuxLoadDesc::CopyOpS2R,
        kAlign,
        false>;
    using DgateCompute = cutlass::epilogue::fusion::
        Sm90Compute<V72Gh200SwiGluDgateOp, cutlass::bfloat16_t, float, kRound>;

    using EdgeTuple = cute::tuple<
        cute::seq<>,
        cute::seq<>,
        cute::seq<1>,
        cute::seq<0, 1, 2>,
        cute::seq<3>,
        cute::seq<>,
        cute::seq<0, 1, 2, 5>>;

    using EvtCallbacks = cutlass::epilogue::fusion::Sm90TopologicalVisitor<
        float,
        EdgeTuple,
        AccFetch,
        GateFetch,
        SigCompute,
        DupCompute,
        AuxStoreDup,
        AuxLoadUp,
        DgateCompute>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        TileShape,
        ClusterShape,
        EpilogueTileType,
        ElementAccumulator,
        ElementCompute,
        ElementC,
        LayoutC,
        kAlign,
        ElementD,
        LayoutD,
        kAlign,
        EpilogueSchedule,
        EvtCallbacks>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        ElementA,
        LayoutA,
        kAlign,
        ElementB,
        LayoutB,
        kAlign,
        ElementAccumulator,
        TileShape,
        ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    [[nodiscard]] static bool run(
        const WdownDxSwigluBwdEvtConfig& cfg,
        const WdownDxSwigluBwdEvtViews& v,
        int dev,
        cudaStream_t stream
    ) noexcept {
        cutlass::KernelHardwareInfo hw{};
        if (!ensure_kernel_ready<GemmKernel>(dev, stream, hw)) {
            return false;
        }
        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideC = typename GemmKernel::StrideC;
        using StrideD = typename GemmKernel::StrideD;
        using StrideAuxLoad = typename AuxLoadDesc::Stride;
        using StrideAuxStore = typename AuxStoreDesc::Stride;

        const std::int64_t f2 = static_cast<std::int64_t>(2 * cfg.ff);
        const StrideA dA{static_cast<std::int64_t>(cfg.width), cute::_1{}, std::int64_t{0}};
        const StrideB dB{cute::_1{}, static_cast<std::int64_t>(cfg.ff), std::int64_t{0}};
        const StrideC dC{f2, cute::_1{}, std::int64_t{0}};
        const StrideD dD{f2, cute::_1{}, std::int64_t{0}};
        const StrideAuxLoad dUp{f2, cute::_1{}, std::int64_t{0}};
        const StrideAuxStore dDup{f2, cute::_1{}, std::int64_t{0}};

        const typename AuxStoreDup::Arguments aux_dup_args{
            reinterpret_cast<cutlass::bfloat16_t*>(v.d_gate_up_bf16_out + cfg.ff),
            dDup
        };
        const typename AuxLoadUp::Arguments aux_up_args{
            reinterpret_cast<const cutlass::bfloat16_t*>(v.gate_up_bf16 + cfg.ff),
            cutlass::bfloat16_t{0.0F},
            dUp
        };
        const typename EvtCallbacks::Arguments
            evt_args{{}, {}, {}, {}, aux_dup_args, aux_up_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {cfg.rows, cfg.ff, cfg.width, 1},
            {reinterpret_cast<const cutlass::bfloat16_t*>(v.d_out_bf16),
             dA,
             reinterpret_cast<const cutlass::bfloat16_t*>(v.w_down_bf16),
             dB},
            {evt_args,
             reinterpret_cast<const cutlass::bfloat16_t*>(v.gate_up_bf16),
             dC,
             reinterpret_cast<cutlass::bfloat16_t*>(v.d_gate_up_bf16_out),
             dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws_pdl<Gemm>(gemm_args, stream);
    }
};

// Instantiations: PingPong 128x128 (2x1 & 1x1), Coop 128x128 (2x1 & 1x1), Coop 256x128 (2x1 & 1x1).
using UpPP128_2x1 = UpGemmKernel<
    TilePP128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using UpPP128_1x1 = UpGemmKernel<
    TilePP128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using UpCoop128_2x1 = UpGemmKernel<
    TileCoop128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using UpCoop128_1x1 = UpGemmKernel<
    TileCoop128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using UpCoop256_2x1 = UpGemmKernel<
    TileCoop256,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using UpCoop256_1x1 = UpGemmKernel<
    TileCoop256,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

using GatePP128_2x1 = GateSwigluFwdEvtKernel<
    TilePP128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using GatePP128_1x1 = GateSwigluFwdEvtKernel<
    TilePP128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using GateCoop128_2x1 = GateSwigluFwdEvtKernel<
    TileCoop128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using GateCoop128_1x1 = GateSwigluFwdEvtKernel<
    TileCoop128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using GateCoop256_2x1 = GateSwigluFwdEvtKernel<
    TileCoop256,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using GateCoop256_1x1 = GateSwigluFwdEvtKernel<
    TileCoop256,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

using BwdPP64x128_E64_1x1 = WdownDxSwigluBwdEvtKernel<
    TilePP64x128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized,
    EpiTile64x64>;
using BwdPP128_2x1 = WdownDxSwigluBwdEvtKernel<
    TilePP128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using BwdPP128_1x1 = WdownDxSwigluBwdEvtKernel<
    TilePP128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using BwdCoop128_2x1 = WdownDxSwigluBwdEvtKernel<
    TileCoop128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using BwdCoop128_1x1 = WdownDxSwigluBwdEvtKernel<
    TileCoop128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using BwdCoop256_2x1 = WdownDxSwigluBwdEvtKernel<
    TileCoop256,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using BwdCoop256_1x1 = WdownDxSwigluBwdEvtKernel<
    TileCoop256,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

}  // namespace hydra3::v72::gh200::evt_detail

namespace hydra3::v72::gh200 {

bool v72_gh200_evt_available() noexcept {
    return (evt_detail::resolve_evt_mode() > 0) && detail::query_cur_is_hopper();
}

bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    cudaStream_t stream
) {
    using namespace evt_detail;
    const int mode = resolve_evt_mode();
    if (mode <= 0 || ((resolve_evt_mask() & 1) == 0) || !detail::query_cur_is_hopper()) {
        return false;
    }
    const bool is_w256_f512 = (cfg.width == 256 && cfg.ff == 512);
    if (cfg.rows <= 0 || cfg.ff <= 0 || cfg.width <= 0 || ((cfg.ff & 7) != 0) ||
        ((cfg.width & 7) != 0)) {
        return false;
    }
    if (v.x_bf16 == nullptr || v.w_gate_up_bf16 == nullptr || v.act_bf16_out == nullptr) {
        return false;
    }
    if (v.x_bf16 == v.act_bf16_out || v.x_bf16 == v.gate_up_bf16_out ||
        v.act_bf16_out == v.gate_up_bf16_out || v.w_gate_up_bf16 == v.act_bf16_out ||
        v.w_gate_up_bf16 == v.gate_up_bf16_out) {
        return false;
    }
    if (!detail::al16(v.x_bf16) || !detail::al16(v.w_gate_up_bf16) ||
        !detail::al16(v.gate_up_bf16_out) || !detail::al16(v.act_bf16_out)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    // Explicit modes 5/6 use single-pass Hopper WGMMA+TMA for W=256, F=512
    // (never touches up_scratch_bf16, eliminates 2nd X read & up HBM roundtrip).
    if (is_w256_f512 && (mode == 5 || mode == 6)) {
        return launch_singlepass_gateup_swiglu_fwd_w256_f512(cfg, v, dev, stream);
    }

    __nv_bfloat16* up_buf =
        (v.gate_up_bf16_out != nullptr) ? (v.gate_up_bf16_out + cfg.ff) : v.up_scratch_bf16;
    if (up_buf == nullptr || v.x_bf16 == up_buf || v.act_bf16_out == up_buf ||
        !detail::al16(up_buf)) {
        return false;
    }
    const std::int64_t up_stride =
        (v.gate_up_bf16_out != nullptr) ? static_cast<std::int64_t>(2 * cfg.ff) : cfg.ff;
    const __nv_bfloat16* w_gate = v.w_gate_up_bf16;
    const __nv_bfloat16* w_up =
        v.w_gate_up_bf16 + static_cast<std::size_t>(cfg.ff) * static_cast<std::size_t>(cfg.width);

    auto run_pair = [&](auto up_tag, auto gate_tag) -> bool {
        using UpK = decltype(up_tag);
        using GateK = decltype(gate_tag);
        if (!UpK::
                run(cfg.rows, cfg.ff, cfg.width, v.x_bf16, w_up, up_buf, up_stride, dev, stream)) {
            return false;
        }
        return GateK::run(
            cfg.rows,
            cfg.ff,
            cfg.width,
            v.x_bf16,
            w_gate,
            up_buf,
            up_stride,
            v.gate_up_bf16_out,
            v.act_bf16_out,
            dev,
            stream
        );
    };

    if (mode == 2) {
        const int m_tiles = (cfg.rows + 255) / 256;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return run_pair(UpCoop256_2x1{}, GateCoop256_2x1{});
        }
        return run_pair(UpCoop256_1x1{}, GateCoop256_1x1{});
    }
    if (mode == 4) {
        const int m_tiles = (cfg.rows + 127) / 128;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return run_pair(UpCoop128_2x1{}, GateCoop128_2x1{});
        }
        return run_pair(UpCoop128_1x1{}, GateCoop128_1x1{});
    }
    const int m_tiles = (cfg.rows + 127) / 128;
    if ((mode == 1 || mode == 5 || mode == 6) && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
        return run_pair(UpPP128_2x1{}, GatePP128_2x1{});
    }
    return run_pair(UpPP128_1x1{}, GatePP128_1x1{});
}

bool try_launch_v72_wdown_dx_swiglu_bwd_evt_gh200(
    const WdownDxSwigluBwdEvtConfig& cfg,
    const WdownDxSwigluBwdEvtViews& v,
    cudaStream_t stream
) {
    using namespace evt_detail;
    const int mode = resolve_evt_mode();
    if (mode <= 0 || ((resolve_evt_mask() & 2) == 0) || !detail::query_cur_is_hopper()) {
        return false;
    }
    const bool is_w256_f512 = (cfg.width == 256 && cfg.ff == 512);
    if (cfg.rows <= 0 || cfg.ff <= 0 || cfg.width <= 0 || ((cfg.ff & 7) != 0) ||
        ((cfg.width & 7) != 0)) {
        return false;
    }
    if (v.d_out_bf16 == nullptr || v.w_down_bf16 == nullptr || v.gate_up_bf16 == nullptr ||
        v.d_gate_up_bf16_out == nullptr) {
        return false;
    }
    if (v.d_out_bf16 == v.d_gate_up_bf16_out || v.gate_up_bf16 == v.d_gate_up_bf16_out) {
        return false;
    }
    if (!detail::al16(v.d_out_bf16) || !detail::al16(v.w_down_bf16) ||
        !detail::al16(v.gate_up_bf16) || !detail::al16(v.d_gate_up_bf16_out)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // Explicit mode 5 uses dedicated W=256, F=512 BwdPP64x128_E64_1x1
    // (6 mainloop stages, 128B full-line TMA, 64 acc regs -> STACK:0).
    if (is_w256_f512 && mode == 5) {
        return BwdPP64x128_E64_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 6) {
        return BwdPP128_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 2) {
        const int m_tiles = (cfg.rows + 255) / 256;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return BwdCoop256_2x1::run(cfg, v, dev, stream);
        }
        return BwdCoop256_1x1::run(cfg, v, dev, stream);
    }
    if (mode == 4) {
        const int m_tiles = (cfg.rows + 127) / 128;
        if (m_tiles >= 2 && ((m_tiles & 1) == 0)) {
            return BwdCoop128_2x1::run(cfg, v, dev, stream);
        }
        return BwdCoop128_1x1::run(cfg, v, dev, stream);
    }
    const int m_tiles = (cfg.rows + 127) / 128;
    if ((mode == 1 || mode == 5) && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
        return BwdPP128_2x1::run(cfg, v, dev, stream);
    }
    return BwdPP128_1x1::run(cfg, v, dev, stream);
}

}  // namespace hydra3::v72::gh200

#endif
