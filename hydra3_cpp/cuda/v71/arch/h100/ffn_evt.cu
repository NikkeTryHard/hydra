#include "hydra3/v71/arch/h100_ffn_evt.cuh"

#if !defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) || (HYDRA3_ENABLE_H100_CUTLASS_EVT == 0)

namespace hydra3::v71::kernels {

bool try_launch_v71_ff0_fwd_bias_gelu_h100(const H100Ff0GeluEvtArgs&, cudaStream_t) {
    return false;
}

bool try_launch_v71_ff2_dx_dgelu_dbias_h100(const H100Ff2DgeluEvtArgs&, cudaStream_t) {
    return false;
}

}  // namespace hydra3::v71::kernels

#else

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

constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr float kInvSqrt2Pi = 0.39894228040143267794F;
constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;
constexpr int kMaxCachedDevs = 16;

// Abramowitz & Stegun 7.1.26 exact-erff GELU & dGELU matching v71_h100_fused.cu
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

template <class T>
struct V71H100Ff0GeluEvtOp {
    __device__ __forceinline__ T operator()(T x) const noexcept {
        return static_cast<T>(exact_gelu_fwd_f32(static_cast<float>(x)));
    }
};

template <class T, int N>
struct V71H100Ff0GeluEvtOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& x
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(exact_gelu_fwd_f32(static_cast<float>(x[i])));
        }
        return out;
    }
};

template <class T>
struct V71H100Ff2DgeluEvtOp {
    __device__ __forceinline__ T operator()(T dy, T x) const noexcept {
        return static_cast<T>(exact_gelu_bwd_f32(static_cast<float>(dy), static_cast<float>(x)));
    }
};

template <class T, int N>
struct V71H100Ff2DgeluEvtOp<cutlass::Array<T, N>> {
    __device__ __forceinline__ cutlass::Array<T, N> operator()(
        const cutlass::Array<T, N>& dy,
        const cutlass::Array<T, N>& x
    ) const noexcept {
        cutlass::Array<T, N> out;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            out[i] = static_cast<T>(
                exact_gelu_bwd_f32(static_cast<float>(dy[i]), static_cast<float>(x[i]))
            );
        }
        return out;
    }
};

// Deterministic FP32 reduction across tile-row partials produced by V71Sm90SubtileRowReduction.
// Uses 16 columns x 8-way M-split per 128-thread CTA (88 CTAs for F=1408 -> ~80% H100 SM fill)
// with coalesced 64B reads and deterministic tree sum in SMEM (~2.5 us vs 20 us for 11 CTAs).
__global__ void __launch_bounds__(128, 8) v71_ff2_dbias_finalize_h100_kernel(
    const float* __restrict__ partials,
    float* __restrict__ dbias_f32,
    int m_tiles,
    int n_pad,
    int n,
    bool accumulate
) {
    constexpr int kColsPerBlock = 16;
    constexpr int kMSplits = 8;
    __shared__ float s_sum[kMSplits][kColsPerBlock];
    const int tid = static_cast<int>(threadIdx.x);
    const int c_loc = tid & (kColsPerBlock - 1);
    const int m_lane = tid >> 4;
    const int col = static_cast<int>(blockIdx.x) * kColsPerBlock + c_loc;
    float acc = 0.0F;
    if (col < n) {
        const std::size_t stride = static_cast<std::size_t>(n_pad);
        const float* p = partials + col;
        for (int mt = m_lane; mt < m_tiles; mt += kMSplits) {
            acc += p[static_cast<std::size_t>(mt) * stride];
        }
    }
    s_sum[m_lane][c_loc] = acc;
    __syncthreads();
    if (m_lane == 0 && col < n) {
        const float s0 = (s_sum[0][c_loc] + s_sum[1][c_loc]) + (s_sum[2][c_loc] + s_sum[3][c_loc]);
        const float s1 = (s_sum[4][c_loc] + s_sum[5][c_loc]) + (s_sum[6][c_loc] + s_sum[7][c_loc]);
        const float sum = s0 + s1;
        dbias_f32[col] = accumulate ? (dbias_f32[col] + sum) : sum;
    }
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
    if constexpr (kStatic1x1x1) {
        return Gemm::run(params, stream) == cutlass::Status::kSuccess;
    } else {
        const dim3 block = GemmKernel::get_block_shape();
        const dim3 grid = Gemm::get_grid_shape(params);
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

// ============================================================================
// Kernel B: FF0 Forward = pre = bf16_rn(x @ W1^T + b1), act = bf16_rn(GELU(pre))
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct Ff0GeluEvtKernel {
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

    using EpiDesc = cutlass::epilogue::collective::detail::EpilogueDescriptor<
        TileShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementC,
        ElementD,
        EpilogueSchedule>;
    using AuxDesc = cutlass::epilogue::collective::detail::
        AuxStoreDescriptor<EpiDesc, cutlass::layout::RowMajor, cutlass::bfloat16_t>;

    using RowBias = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0,
        TileShape,
        float,
        float,
        cute::Stride<cute::_0, cute::_1, cute::_0>,
        4,
        true>;
    using PreAdd = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::plus, cutlass::bfloat16_t, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch,
        RowBias>;
    using AuxStorePre = cutlass::epilogue::fusion::Sm90AuxStore<
        AuxDesc::Stages,
        typename AuxDesc::EpilogueTile,
        typename AuxDesc::Element,
        kRound,
        typename AuxDesc::Stride,
        typename AuxDesc::SmemLayoutAtom,
        typename AuxDesc::CopyOpR2S,
        kAlign,
        true>;
    using StorePre = cutlass::epilogue::fusion::Sm90EVT<AuxStorePre, PreAdd>;
    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::
            Sm90Compute<V71H100Ff0GeluEvtOp, cutlass::bfloat16_t, float, kRound>,
        StorePre>;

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
        const H100Ff0GeluEvtArgs& a,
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
        using StrideAux = typename AuxDesc::Stride;

        const StrideA dA{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideB dB{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideC dC{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideAux dAux{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};

        const typename RowBias::Arguments bias_args{a.b1_f32, 0.0F, {}};
        const typename PreAdd::Arguments pre_add_args{{}, bias_args, {}};
        const typename AuxStorePre::Arguments aux_args{
            reinterpret_cast<cutlass::bfloat16_t*>(a.pre_bf16_out),
            dAux
        };
        const typename StorePre::Arguments store_pre_args{pre_add_args, aux_args};
        const typename EvtCallbacks::Arguments evt_args{store_pre_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {reinterpret_cast<const cutlass::bfloat16_t*>(a.x_bf16),
             dA,
             reinterpret_cast<const cutlass::bfloat16_t*>(a.w1_bf16),
             dB},
            {evt_args, nullptr, dC, reinterpret_cast<cutlass::bfloat16_t*>(a.act_bf16_out), dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws<Gemm>(gemm_args, stream);
    }
};

// Zero-spill per-subtile FP32 row reduction EVT visitor for SM90 WGMMA (64x128x16) +
// EpilogueTile N=32. Reduces each (epi_m, epi_n) subtile immediately with 0 loop-carried
// float registers (accumulating epi_m rows in 128 B SharedStorage) and writes deterministic
// FP32 tile partials into partials[m_tile * n_pad + n_tile * TileN + col].
template <class CtaTileShapeMNK, class EpilogueTileMN>
struct V71Sm90SubtileRowReduction {
    static constexpr int kTileM = cute::size<0>(CtaTileShapeMNK{});
    static constexpr int kTileN = cute::size<1>(CtaTileShapeMNK{});
    static constexpr int kEpiM = cute::size<0>(EpilogueTileMN{});
    static constexpr int kEpiN = cute::size<1>(EpilogueTileMN{});
    static constexpr int kNumEpiM = kTileM / kEpiM;
    static constexpr int kNumEpiN = kTileN / kEpiN;
    static constexpr int kNumWarps = kEpiM / 16;

    static_assert(kEpiN == 32, "V71Sm90SubtileRowReduction requires EpilogueTile N == 32");
    static_assert(kTileM % kEpiM == 0 && kTileN % kEpiN == 0 && kEpiM % 16 == 0);
    static_assert(kTileM <= 511 && kTileN <= 255 && kNumWarps * 32 <= 256);

    // Per-epi_n dedicated scratch eliminates smem_buffer aliasing and cuts BAR.SYNCs 6x (24 -> 4).
    struct SharedStorage {
        alignas(16) float s_red
            [static_cast<std::size_t>(kNumEpiN) * static_cast<std::size_t>(kNumWarps * kEpiN)];
    };

    struct Arguments {
        float* ptr_partials = nullptr;
        int n_pad = 0;
    };

    using Params = Arguments;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(
        ProblemShape const&,
        Arguments const& args,
        void*
    ) {
        return args;
    }

    template <class ProblemShape>
    static bool can_implement(ProblemShape const&, Arguments const&) {
        return true;
    }

    template <class ProblemShape>
    static std::size_t get_workspace_size(ProblemShape const&, Arguments const&) {
        return 0U;
    }

    template <class ProblemShape>
    static cutlass::Status initialize_workspace(
        ProblemShape const&,
        Arguments const&,
        void*,
        cudaStream_t,
        cutlass::CudaHostAdapter* = nullptr
    ) {
        return cutlass::Status::kSuccess;
    }

    CUTLASS_HOST_DEVICE V71Sm90SubtileRowReduction() {}

    CUTLASS_HOST_DEVICE V71Sm90SubtileRowReduction(
        Params const& p,
        SharedStorage const& smem_storage
    )
        : params(p), s_red_ptr(const_cast<float*>(smem_storage.s_red)) {}

    Params params;
    float* s_red_ptr = nullptr;

    CUTLASS_DEVICE bool is_producer_load_needed() const {
        return false;
    }

    CUTLASS_DEVICE bool is_C_load_needed() const {
        return false;
    }

    template <class... Args>
    CUTLASS_DEVICE auto get_producer_load_callbacks(
        cutlass::epilogue::fusion::detail::ProducerLoadArgs<Args...> const&
    ) {
        return cutlass::epilogue::fusion::EmptyProducerLoadCallbacks{};
    }

    struct ConsumerStoreCallbacks : cutlass::epilogue::fusion::EmptyConsumerStoreCallbacks {
        float* partials_row;
        float* s_red_base;
        std::uint32_t packed_meta;  // bits 0..8: rem_m, bits 9..16: rem_n, bits 17..24: tid
        float a0;
        float a1;
        float a2;
        float a3;
        float a4;
        float a5;
        float a6;
        float a7;

        CUTLASS_DEVICE ConsumerStoreCallbacks(float* p_row, float* sr, std::uint32_t meta)
            : partials_row(p_row),
              s_red_base(sr),
              packed_meta(meta),
              a0(0.0F),
              a1(0.0F),
              a2(0.0F),
              a3(0.0F),
              a4(0.0F),
              a5(0.0F),
              a6(0.0F),
              a7(0.0F) {}

        CUTLASS_DEVICE bool begin_sync_needed() const {
            return true;
        }

        template <typename ElementAccumulator, int FragmentSize>
        CUTLASS_DEVICE cutlass::Array<float, FragmentSize> visit(
            cutlass::Array<ElementAccumulator, FragmentSize> const& /*frg_acc*/,
            int /*epi_v*/,
            int epi_m,
            int epi_n,
            cutlass::Array<float, FragmentSize> const& frg_in
        ) {
            static_assert(FragmentSize == 16, "Expected 16-element WGMMA epilogue fragment");
            if (partials_row == nullptr) {
                return frg_in;
            }
            const int rem_m = static_cast<int>(packed_meta & 0x1FFU);
            const int rem_n = static_cast<int>((packed_meta >> 9U) & 0xFFU);
            const int m_base = epi_m * kEpiM;
            const int n_base = epi_n * kEpiN;
            const bool m0_ok = m_base < rem_m;
            const bool m1_ok = (m_base + 8) < rem_m;
            auto pair_sum = [&](int i0, int i1, int n_off) CUTLASS_LAMBDA_FUNC_INLINE {
                if ((n_base + n_off) >= rem_n) {
                    return 0.0F;
                }
                const float v0 = m0_ok ? frg_in[i0] : 0.0F;
                const float v1 = m1_ok ? frg_in[i1] : 0.0F;
                return v0 + v1;
            };
            // CollectiveEpilogue nests epi_m inside epi_n: accumulate across epi_m in registers
            // so warp/SMEM reduction runs once per epi_n instead of every subtile.
            if (epi_m == 0) {
                a0 = pair_sum(0, 2, 0);
                a1 = pair_sum(1, 3, 1);
                a2 = pair_sum(4, 6, 8);
                a3 = pair_sum(5, 7, 9);
                a4 = pair_sum(8, 10, 16);
                a5 = pair_sum(9, 11, 17);
                a6 = pair_sum(12, 14, 24);
                a7 = pair_sum(13, 15, 25);
            } else {
                a0 += pair_sum(0, 2, 0);
                a1 += pair_sum(1, 3, 1);
                a2 += pair_sum(4, 6, 8);
                a3 += pair_sum(5, 7, 9);
                a4 += pair_sum(8, 10, 16);
                a5 += pair_sum(9, 11, 17);
                a6 += pair_sum(12, 14, 24);
                a7 += pair_sum(13, 15, 25);
            }
            return frg_in;
        }

        template <class STensor, class SyncFn, class VTensor>
        CUTLASS_DEVICE void reduce(
            STensor&& /*smem_buffer*/,
            SyncFn const& sync_fn,
            int epi_m,
            int epi_n,
            bool /*is_last_iteration*/,
            VTensor /*visit_results*/
        ) {
            if (partials_row == nullptr || epi_m != (kNumEpiM - 1)) {
                return;
            }
            auto warp_red_m = [](float v) CUTLASS_LAMBDA_FUNC_INLINE {
                v += __shfl_down_sync(0xFFFFFFFFU, v, 16);
                v += __shfl_down_sync(0xFFFFFFFFU, v, 8);
                v += __shfl_down_sync(0xFFFFFFFFU, v, 4);
                return v;
            };
            const float r0 = warp_red_m(a0);
            const float r1 = warp_red_m(a1);
            const float r2 = warp_red_m(a2);
            const float r3 = warp_red_m(a3);
            const float r4 = warp_red_m(a4);
            const float r5 = warp_red_m(a5);
            const float r6 = warp_red_m(a6);
            const float r7 = warp_red_m(a7);

            float* const s_red = s_red_base + epi_n * (kNumWarps * kEpiN);
            const int tid = static_cast<int>((packed_meta >> 17U) & 0xFFU);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (lane < 4) {
                float* sw = s_red + warp * kEpiN;
                const int col2 = lane * 2;
                sw[col2 + 0] = r0;
                sw[col2 + 1] = r1;
                sw[col2 + 8] = r2;
                sw[col2 + 9] = r3;
                sw[col2 + 16] = r4;
                sw[col2 + 17] = r5;
                sw[col2 + 24] = r6;
                sw[col2 + 25] = r7;
            }
            sync_fn();
            if (tid < kEpiN) {
                float sum = s_red[tid];
#pragma unroll
                for (int w = 1; w < kNumWarps; ++w) {
                    sum += s_red[w * kEpiN + tid];
                }
                partials_row[epi_n * kEpiN + tid] = sum;
            }
        }
    };

    template <bool ReferenceSrc, class... Args>
    CUTLASS_DEVICE auto get_consumer_store_callbacks(
        cutlass::epilogue::fusion::detail::ConsumerStoreArgs<Args...> const& args
    ) {
        // Compile-time verification of the exact WGMMA 64x128x16 + STSM_N coordinate mapping.
        auto ref_layout_mn = [&]() {
            auto mn_shape = cute::shape(typename decltype(args.tiled_copy)::Tiler_MN{});
            if constexpr (ReferenceSrc) {
                return cute::right_inverse(args.tiled_copy.get_layoutS_TV()).with_shape(mn_shape);
            } else {
                return cute::right_inverse(args.tiled_copy.get_layoutD_TV()).with_shape(mn_shape);
            }
        }();
        using NumWarps = cute::Int<decltype(args.tiled_copy)::TiledNumThr::value / 32>;
        static_assert(NumWarps::value == kNumWarps, "Unexpected epilogue warp count");
        auto tv2lane = cute::Layout<
            cute::Shape<cute::_32, NumWarps, cute::_1>,
            cute::Stride<cute::_1, cute::_0, cute::_0>>{};
        auto ref2lane = cute::composition(tv2lane, ref_layout_mn);
        auto lane_mn = cute::make_layout(
            cute::filter(cute::get<0>(ref2lane)),
            cute::filter(cute::get<1>(ref2lane))
        );
        static_assert(cute::size<0>(lane_mn) == 8 && cute::size<1>(lane_mn) == 4);
        static_assert(lane_mn(cute::_1{}, cute::_0{}) == 4 && lane_mn(cute::_0{}, cute::_1{}) == 1);

        auto tv2warp = cute::Layout<
            cute::Shape<cute::_32, NumWarps, cute::_1>,
            cute::Stride<cute::_0, cute::_1, cute::_0>>{};
        auto ref2warp = cute::composition(tv2warp, ref_layout_mn);
        auto warp_mn = cute::make_layout(
            cute::filter(cute::get<0>(ref2warp)),
            cute::filter(cute::get<1>(ref2warp))
        );
        static_assert(cute::size<0>(warp_mn) == kNumWarps && cute::size<1>(warp_mn) == 1);

        auto check_c = [](auto idx, int em, int en) constexpr {
            return (cute::get<0>(idx) == em) && (cute::get<1>(idx) == en);
        };
        using TiledCopyT = cute::remove_cvref_t<decltype(args.tiled_copy)>;
        using TilerMN = typename TiledCopyT::Tiler_MN;
        constexpr auto layout_tv = TiledCopyT::get_layoutS_TV();
        constexpr auto tiler_m = cute::get<0>(TilerMN{});
        constexpr auto tiler_n = cute::get<1>(TilerMN{});
        auto tv_to_mn = [&](auto tid_c) constexpr {
            auto crd = cute::idx2crd(layout_tv(tid_c, cute::_0{}), cute::shape(TilerMN{}));
            return cute::make_tuple(tiler_m(cute::get<0>(crd)), tiler_n(cute::get<1>(crd)));
        };
        static_assert(check_c(tv_to_mn(cute::_0{}), 0, 0) && check_c(tv_to_mn(cute::_1{}), 0, 2));
        static_assert(check_c(tv_to_mn(cute::_2{}), 0, 4) && check_c(tv_to_mn(cute::_3{}), 0, 6));
        static_assert(check_c(tv_to_mn(cute::_4{}), 1, 0));
        static_assert(check_c(tv_to_mn(cute::Int<32>{}), 16, 0));

        auto c_sub = cute::coalesce(args.tCcD(cute::_, cute::_, cute::_, cute::_0{}, cute::_0{}));
        static_assert(cute::size(c_sub) == 16);
        static_assert(check_c(c_sub(cute::_0{}), 0, 0) && check_c(c_sub(cute::_1{}), 0, 1));
        static_assert(check_c(c_sub(cute::_2{}), 8, 0) && check_c(c_sub(cute::_3{}), 8, 1));
        static_assert(check_c(c_sub(cute::_4{}), 0, 8) && check_c(c_sub(cute::_5{}), 0, 9));
        static_assert(check_c(c_sub(cute::_6{}), 8, 8) && check_c(c_sub(cute::_7{}), 8, 9));
        static_assert(check_c(c_sub(cute::_8{}), 0, 16) && check_c(c_sub(cute::Int<9>{}), 0, 17));
        static_assert(
            check_c(c_sub(cute::Int<10>{}), 8, 16) && check_c(c_sub(cute::Int<11>{}), 8, 17)
        );
        static_assert(
            check_c(c_sub(cute::Int<12>{}), 0, 24) && check_c(c_sub(cute::Int<13>{}), 0, 25)
        );
        static_assert(
            check_c(c_sub(cute::Int<14>{}), 8, 24) && check_c(c_sub(cute::Int<15>{}), 8, 25)
        );
        if constexpr (kNumEpiM > 1) {
            auto cm1 = args.tCcD(cute::_0{}, cute::_0{}, cute::_0{}, cute::_1{}, cute::_0{});
            static_assert(cute::get<0>(cm1) == kEpiM && cute::get<1>(cm1) == 0);
        }
        if constexpr (kTileN > kEpiN) {
            auto cn1 = args.tCcD(cute::_0{}, cute::_0{}, cute::_0{}, cute::_0{}, cute::_1{});
            static_assert(cute::get<0>(cn1) == 0 && cute::get<1>(cn1) == kEpiN);
        }

        auto [M, N, K, L] = args.problem_shape_mnkl;
        auto [m, n, k, l] = args.tile_coord_mnkl;
        (void)K;
        (void)L;
        (void)k;
        (void)l;
        const bool cta_valid = (params.ptr_partials != nullptr) &&
            (static_cast<int>(m) * kTileM < static_cast<int>(M)) &&
            (static_cast<int>(n) * kTileN < static_cast<int>(N));
        float* partials_row = cta_valid
            ? (params.ptr_partials +
               static_cast<std::size_t>(m) * static_cast<std::size_t>(params.n_pad) +
               static_cast<std::size_t>(n) * static_cast<std::size_t>(kTileN))
            : nullptr;
        const int raw_rm = static_cast<int>(cute::get<0>(args.residue_tCcD));
        const int raw_rn = static_cast<int>(cute::get<1>(args.residue_tCcD));
        const int cl_rm = (raw_rm < 0) ? 0 : ((raw_rm > kTileM) ? kTileM : raw_rm);
        const int cl_rn = (raw_rn < 0) ? 0 : ((raw_rn > kTileN) ? kTileN : raw_rn);
        const std::uint32_t meta = static_cast<std::uint32_t>(cl_rm) |
            (static_cast<std::uint32_t>(cl_rn) << 9U) |
            (static_cast<std::uint32_t>(args.thread_idx) << 17U);
        return ConsumerStoreCallbacks(partials_row, s_red_ptr, meta);
    }
};

// ============================================================================
// Kernel A: FF2 Backward = d_pre = ExactDGelu(d_out @ W2, pre_bf16) + FP32 row partials
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct Ff2DgeluEvtKernel {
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
    static constexpr int kTileM = cute::size<0>(TileShape{});
    static constexpr int kTileN = cute::size<1>(TileShape{});

    using EpiDesc = cutlass::epilogue::collective::detail::EpilogueDescriptor<
        TileShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementC,
        ElementD,
        EpilogueSchedule>;

    using DgeluCompute = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<V71H100Ff2DgeluEvtOp, float, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch,
        cutlass::epilogue::fusion::Sm90SrcFetch<cutlass::bfloat16_t>>;

    using RowReduceDbias = V71Sm90SubtileRowReduction<TileShape, typename EpiDesc::EpilogueTile>;

    using DgeluReduce = cutlass::epilogue::fusion::Sm90EVT<RowReduceDbias, DgeluCompute>;

    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::no_op, cutlass::bfloat16_t, float, kRound>,
        DgeluReduce>;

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
        const H100Ff2DgeluEvtArgs& a,
        int dev,
        cudaStream_t stream
    ) noexcept {
        const int m_tiles = (a.m + kTileM - 1) / kTileM;
        const int n_pad = ((a.n + kTileN - 1) / kTileN) * kTileN;
        const std::size_t need_bytes =
            static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(n_pad) * sizeof(float);
        float* partials = nullptr;
        if (a.dbias_f32 != nullptr) {
            if (a.workspace == nullptr || a.workspace_bytes < need_bytes || !is_al16(a.workspace)) {
                return false;
            }
            partials = static_cast<float*>(a.workspace);
        }
        cutlass::KernelHardwareInfo hw{};
        if (!ensure_kernel_ready<GemmKernel>(dev, stream, hw)) {
            return false;
        }
        const int reserved_sms = hydra3::query_h100_ddp_reserved_sms();
        if (reserved_sms > 0) {
            constexpr int kClusterSize =
                static_cast<int>(cute::size(typename GemmKernel::DispatchPolicy::ClusterShape{}));
            hw.sm_count = std::max(kClusterSize, hw.sm_count - reserved_sms);
            if (hw.max_active_clusters > 0) {
                hw.max_active_clusters =
                    std::min(hw.max_active_clusters, std::max(1, hw.sm_count / kClusterSize));
            }
        }
        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideC = typename GemmKernel::StrideC;
        using StrideD = typename GemmKernel::StrideD;

        const StrideA dA{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideB dB{cute::_1{}, static_cast<std::int64_t>(a.n), std::int64_t{0}};
        const StrideC dC{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};

        const typename DgeluCompute::Arguments dgelu_args{{}, {}, {}};
        const typename RowReduceDbias::Arguments red_args{partials, n_pad};
        const typename DgeluReduce::Arguments dgelu_red_args{dgelu_args, red_args};
        const typename EvtCallbacks::Arguments evt_args{dgelu_red_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {reinterpret_cast<const cutlass::bfloat16_t*>(a.d_out_bf16),
             dA,
             reinterpret_cast<const cutlass::bfloat16_t*>(a.w2_bf16),
             dB},
            {evt_args,
             reinterpret_cast<const cutlass::bfloat16_t*>(a.pre_bf16),
             dC,
             reinterpret_cast<cutlass::bfloat16_t*>(a.d_pre_bf16_out),
             dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        if (!launch_gemm_zero_ws<Gemm>(gemm_args, stream)) {
            return false;
        }
        if (a.dbias_f32 != nullptr) {
            constexpr unsigned int kThreads = 128U;
            constexpr unsigned int kColsPerBlock = 16U;
            const unsigned int blocks =
                (static_cast<unsigned int>(a.n) + kColsPerBlock - 1U) / kColsPerBlock;
            v71_ff2_dbias_finalize_h100_kernel<<<blocks, kThreads, 0U, stream>>>(
                partials,
                a.dbias_f32,
                m_tiles,
                n_pad,
                a.n,
                a.accumulate_dbias
            );
            if (cudaGetLastError() != cudaSuccess) {
                return false;
            }
        }
        return true;
    }
};

using TilePingpong = cute::Shape<cute::_128, cute::_128, cute::_64>;
using TileCoop = cute::Shape<cute::_256, cute::_128, cute::_64>;
using TileCoop128 = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster2x1x1 = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Cluster1x1x1 = cute::Shape<cute::_1, cute::_1, cute::_1>;

using Ff0Pingpong2x1 = Ff0GeluEvtKernel<
    TilePingpong,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Ff0Pingpong1x1 = Ff0GeluEvtKernel<
    TilePingpong,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Ff0Coop2x1 = Ff0GeluEvtKernel<
    TileCoop,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff0Coop1x1 = Ff0GeluEvtKernel<
    TileCoop,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff0Coop128_2x1 = Ff0GeluEvtKernel<
    TileCoop128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff0Coop128_1x1 = Ff0GeluEvtKernel<
    TileCoop128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

using Ff2Pingpong2x1 = Ff2DgeluEvtKernel<
    TilePingpong,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Ff2Pingpong1x1 = Ff2DgeluEvtKernel<
    TilePingpong,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Ff2Coop2x1 = Ff2DgeluEvtKernel<
    TileCoop,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff2Coop1x1 = Ff2DgeluEvtKernel<
    TileCoop,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff2Coop128_2x1 = Ff2DgeluEvtKernel<
    TileCoop128,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Ff2Coop128_1x1 = Ff2DgeluEvtKernel<
    TileCoop128,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

}  // namespace hydra3::v71::kernels::h100_ffn_evt_detail

namespace hydra3::v71::kernels {

bool try_launch_v71_ff0_fwd_bias_gelu_h100(const H100Ff0GeluEvtArgs& args, cudaStream_t stream) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper()) {
        return false;
    }
    const int mode = resolve_evt_mode();
    if (mode == 0 || ((resolve_evt_mask() & 1) == 0)) {
        return false;
    }
    if (args.m <= 0 || args.n <= 0 || args.k <= 0 || ((args.n & 7) != 0) || ((args.k & 7) != 0)) {
        return false;
    }
    if (args.x_bf16 == nullptr || args.w1_bf16 == nullptr || args.act_bf16_out == nullptr) {
        return false;
    }
    if (args.x_bf16 == args.act_bf16_out || args.x_bf16 == args.pre_bf16_out ||
        args.pre_bf16_out == args.act_bf16_out) {
        return false;
    }
    if (!is_al16(args.x_bf16) || !is_al16(args.w1_bf16) || !is_al16(args.b1_f32) ||
        !is_al16(args.pre_bf16_out) || !is_al16(args.act_bf16_out)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (mode == 5 || mode == 6) {
        const int m_tiles_128 = (args.m + 127) / 128;
        if (mode == 5 && m_tiles_128 >= 2 && ((m_tiles_128 & 1) == 0)) {
            return Ff0Coop128_2x1::run(args, dev, stream);
        }
        return Ff0Coop128_1x1::run(args, dev, stream);
    }
    if (mode == 2 || mode == 4) {
        const int m_tiles_256 = (args.m + 255) / 256;
        if (mode == 2 && m_tiles_256 >= 2 && ((m_tiles_256 & 1) == 0)) {
            return Ff0Coop2x1::run(args, dev, stream);
        }
        return Ff0Coop1x1::run(args, dev, stream);
    }
    const int m_tiles_128 = (args.m + 127) / 128;
    if (mode == 1 && m_tiles_128 >= 2 && ((m_tiles_128 & 1) == 0)) {
        return Ff0Pingpong2x1::run(args, dev, stream);
    }
    return Ff0Pingpong1x1::run(args, dev, stream);
}

bool try_launch_v71_ff2_dx_dgelu_dbias_h100(const H100Ff2DgeluEvtArgs& args, cudaStream_t stream) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper()) {
        return false;
    }
    const int mode = resolve_evt_mode();
    if (mode == 0 || ((resolve_evt_mask() & 2) == 0)) {
        return false;
    }
    if (args.m <= 0 || args.n <= 0 || args.k <= 0 || ((args.n & 7) != 0) || ((args.k & 7) != 0)) {
        return false;
    }
    if (args.d_out_bf16 == nullptr || args.w2_bf16 == nullptr || args.pre_bf16 == nullptr ||
        args.d_pre_bf16_out == nullptr) {
        return false;
    }
    if (args.d_out_bf16 == args.d_pre_bf16_out || args.pre_bf16 == args.d_pre_bf16_out) {
        return false;
    }
    if (!is_al16(args.d_out_bf16) || !is_al16(args.w2_bf16) || !is_al16(args.pre_bf16) ||
        !is_al16(args.d_pre_bf16_out) || !is_al16(args.dbias_f32)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (mode == 5 || mode == 6) {
        const int m_tiles_128 = (args.m + 127) / 128;
        if (mode == 5 && m_tiles_128 >= 2 && ((m_tiles_128 & 1) == 0)) {
            return Ff2Coop128_2x1::run(args, dev, stream);
        }
        return Ff2Coop128_1x1::run(args, dev, stream);
    }
    if (mode == 2 || mode == 4) {
        const int m_tiles_256 = (args.m + 255) / 256;
        if (mode == 2 && m_tiles_256 >= 2 && ((m_tiles_256 & 1) == 0)) {
            return Ff2Coop2x1::run(args, dev, stream);
        }
        return Ff2Coop1x1::run(args, dev, stream);
    }
    const int m_tiles_128 = (args.m + 127) / 128;
    if (mode == 1 && m_tiles_128 >= 2 && ((m_tiles_128 & 1) == 0)) {
        return Ff2Pingpong2x1::run(args, dev, stream);
    }
    return Ff2Pingpong1x1::run(args, dev, stream);
}

}  // namespace hydra3::v71::kernels

#endif
