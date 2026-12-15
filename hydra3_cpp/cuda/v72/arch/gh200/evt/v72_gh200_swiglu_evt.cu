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

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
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
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::evt_detail {

inline constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
inline constexpr int kMaxCachedDevs = 16;

using TilePP128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop256 = cute::Shape<cute::_256, cute::_128, cute::_64>;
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

// 0=off (default: cuBLASLt w_gate_up/w_down + vec8 SwiGLU beat PingPong EVT by 1.7x-2.0x on gh065),
// 1=PingPong 128x128 2x1/1x1, 2=Coop 256x128 2x1/1x1, 3=PingPong 128x128 1x1, 4=Coop 128x128.
[[nodiscard]] inline int resolve_evt_mode() noexcept {
    static const int kMode = parse_env_int("HYDRA3_GH200_SWIGLU_EVT", 0, 0, 4);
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
        const cudaError_t err = cudaLaunchKernelExC(&launch_cfg.launch_config, kptr, kparams);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
}

// ============================================================================
// P5.1 Step 1: Up GEMM = up[M, F] = bf16_rn(X[M, W] @ W_up[F, W]^T)
// Writes directly to gate_up[:, F:] (stride 2*F) in training or up_scratch (stride F) in eval.
// ============================================================================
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

// ============================================================================
// P5.1 Step 2: Gate + SwiGLU EVT = gate = bf16_rn(X @ W_gate^T),
//              [optional Sm90AuxStore -> gate_up[:, :F]],
//              act = bf16_rn(silu(gate) * up) [C TMA-loaded from up]
// ============================================================================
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

// ============================================================================
// P5.2 Backward: W_down dX + SwiGLU Backward DAG EVT (100% eliminates d_act HBM & v72_swiglu_bwd!)
//   d_act  = d_out[M, W] @ W_down[W, F]          (FP32 acc, stays in registers)
//   gate   = C TMA-load from gate_up[:, :F]      (stride 2*F)
//   up     = AuxLoad TMA from gate_up[:, F:]     (stride 2*F)
//   d_up   = AuxStore TMA to d_gate_up[:, F:]    (stride 2*F) = bf16_rn(d_act * gate * sig(gate))
//   d_gate = D TMA-store to d_gate_up[:, :F]     (stride 2*F) = bf16_rn(d_act * up * dsilu(gate))
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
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

    using EpiDesc = cutlass::epilogue::collective::detail::EpilogueDescriptor<
        TileShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementC,
        ElementD,
        EpilogueSchedule>;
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
    return detail::query_cur_is_hopper() && (evt_detail::resolve_evt_mode() != 0);
}

bool try_launch_v72_gateup_swiglu_fwd_evt_gh200(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    cudaStream_t stream
) {
    using namespace evt_detail;
    if (!detail::query_cur_is_hopper()) {
        return false;
    }
    const int mode = resolve_evt_mode();
    if (mode == 0 || ((resolve_evt_mask() & 1) == 0)) {
        return false;
    }
    if (cfg.rows <= 0 || cfg.ff <= 0 || cfg.width <= 0 || ((cfg.ff & 7) != 0) ||
        ((cfg.width & 7) != 0)) {
        return false;
    }
    if (v.x_bf16 == nullptr || v.w_gate_up_bf16 == nullptr || v.act_bf16_out == nullptr) {
        return false;
    }
    __nv_bfloat16* up_buf =
        (v.gate_up_bf16_out != nullptr) ? (v.gate_up_bf16_out + cfg.ff) : v.up_scratch_bf16;
    if (up_buf == nullptr) {
        return false;
    }
    const std::int64_t up_stride =
        (v.gate_up_bf16_out != nullptr) ? static_cast<std::int64_t>(2 * cfg.ff) : cfg.ff;
    if (v.x_bf16 == v.act_bf16_out || v.x_bf16 == v.gate_up_bf16_out || v.x_bf16 == up_buf ||
        v.act_bf16_out == v.gate_up_bf16_out || v.act_bf16_out == up_buf) {
        return false;
    }
    if (!detail::al16(v.x_bf16) || !detail::al16(v.w_gate_up_bf16) ||
        !detail::al16(v.gate_up_bf16_out) || !detail::al16(v.act_bf16_out) ||
        !detail::al16(up_buf)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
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
    if (mode == 1 && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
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
    if (!detail::query_cur_is_hopper()) {
        return false;
    }
    const int mode = resolve_evt_mode();
    if (mode == 0 || ((resolve_evt_mask() & 2) == 0)) {
        return false;
    }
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
    if (mode == 1 && m_tiles >= 2 && ((m_tiles & 1) == 0)) {
        return BwdPP128_2x1::run(cfg, v, dev, stream);
    }
    return BwdPP128_1x1::run(cfg, v, dev, stream);
}

}  // namespace hydra3::v72::gh200

#endif
