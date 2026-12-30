#pragma once

#include "v72_gh200_swiglu_evt_ops.cuh"

namespace hydra3::v72::gh200::evt_detail {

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

}  // namespace hydra3::v72::gh200::evt_detail
