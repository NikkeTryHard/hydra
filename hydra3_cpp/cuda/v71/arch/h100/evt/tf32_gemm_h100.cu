#include "hydra3/v71/arch/h100_tf32_gemm.cuh"

#if !defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) || (HYDRA3_ENABLE_H100_CUTLASS_EVT == 0)

namespace hydra3::v71::kernels {

bool try_launch_v71_tf32_gemm_tn_h100(const H100Tf32GemmArgs&, cudaStream_t) {
    return false;
}

bool try_launch_v71_tf32_gemm_nn_h100(const H100Tf32GemmArgs&, cudaStream_t) {
    return false;
}

bool try_launch_v71_tf32_gemm_nt_h100(const H100Tf32GemmArgs&, cudaStream_t) {
    return false;
}

}  // namespace hydra3::v71::kernels

#else

#include "v71/arch/h100/evt/evt_common.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

[[nodiscard]] inline bool tf32_cutlass_enabled() noexcept {
    static const int kEnabled = parse_env_int("HYDRA3_H100_TF32_CUTLASS", 1, 0, 1);
    return kEnabled != 0;
}

// Fast 32x32 bank-conflict-free FP32 matrix transpose: dst[cols, rows] = src[rows, cols]^T.
// Uses 32x8 threads per 32x32 tile (4 rows/thread -> 8 CTAs/SM, ~90% HBM2e SOL, STACK: 0).
__global__ void __launch_bounds__(256, 4) v71_transpose_f32_h100_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    __shared__ float s_tile[32][33];
    const int bx = static_cast<int>(blockIdx.x) * 32;
    const int by = static_cast<int>(blockIdx.y) * 32;
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int x_in = bx + tx;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int y_in = by + ty + i;
        if (y_in < rows && x_in < cols) {
            s_tile[ty + i][tx] =
                src[static_cast<std::size_t>(y_in) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(x_in)];
        }
    }
    __syncthreads();
    const int x_out = by + tx;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        const int y_out = bx + ty + i;
        if (y_out < cols && x_out < rows) {
            dst[static_cast<std::size_t>(y_out) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(x_out)] = s_tile[tx][ty + i];
        }
    }
}

[[nodiscard]] inline bool launch_transpose_f32_h100(
    const float* src,
    float* dst,
    int rows,
    int cols,
    cudaStream_t stream
) noexcept {
    const dim3 block(32U, 8U, 1U);
    const dim3 grid(
        static_cast<unsigned int>((cols + 31) / 32),
        static_cast<unsigned int>((rows + 31) / 32),
        1U
    );
    v71_transpose_f32_h100_kernel<<<grid, block, 0U, stream>>>(src, dst, rows, cols);
    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

using TileTf32Pingpong = cute::Shape<cute::_128, cute::_128, cute::_32>;
using TileTf32Coop = cute::Shape<cute::_256, cute::_128, cute::_32>;
using TileTf32Dw = cute::Shape<cute::_64, cute::_128, cute::_32>;

// ============================================================================
// TN Hopper WGMMA TF32: D[M, N] = A[M, K] @ B[N, K]^T (+ optional RowBias[N])
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct Tf32TnBiasKernel {
    using ElementA = float;
    using ElementB = float;
    using ElementC = void;
    using ElementD = float;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 4;

    using RowBias = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0,
        TileShape,
        float,
        float,
        cute::Stride<cute::_0, cute::_1, cute::_0>,
        4,
        true>;
    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::plus, float, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch,
        RowBias>;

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
        const H100Tf32GemmArgs& a,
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

        const StrideA dA{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideB dB{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideC dC{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};

        const typename RowBias::Arguments bias_args{a.bias, 0.0F, {}};
        const typename EvtCallbacks::Arguments evt_args{{}, bias_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {a.a, dA, a.b, dB},
            {evt_args, nullptr, dC, a.d, dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws<Gemm>(gemm_args, stream);
    }
};

// ============================================================================
// NT Hopper WGMMA TF32 (dW): D[M, N] = A[K, M]^T @ B[K, N] + beta * D[M, N]
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct Tf32NtDwKernel {
    using ElementA = float;
    using ElementB = float;
    using ElementC = float;
    using ElementD = float;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::ColumnMajor;
    using LayoutB = cutlass::layout::RowMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 4;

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
        EpilogueSchedule>::CollectiveOp;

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

    using GemmKernel = cutlass::gemm::kernel::
        GemmUniversal<cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    [[nodiscard]] static bool run(
        const H100Tf32GemmArgs& a,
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

        const StrideA dA{cute::_1{}, static_cast<std::int64_t>(a.m), std::int64_t{0}};
        const StrideB dB{cute::_1{}, static_cast<std::int64_t>(a.n), std::int64_t{0}};
        const StrideC dC{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};

        const float beta = a.accumulate ? 1.0F : 0.0F;
        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {a.a, dA, a.b, dB},
            {{1.0F, beta}, a.accumulate ? a.d : nullptr, dC, a.d, dD},
            hw
        };
        return launch_gemm_zero_ws<Gemm>(gemm_args, stream);
    }
};

using Tf32TnPingpong1x1 = Tf32TnBiasKernel<
    TileTf32Pingpong,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Tf32TnCoop2x1 = Tf32TnBiasKernel<
    TileTf32Coop,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Tf32TnCoop1x1 = Tf32TnBiasKernel<
    TileTf32Coop,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Tf32NtWs1x1 = Tf32NtDwKernel<
    TileTf32Dw,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecialized,
    cutlass::epilogue::TmaWarpSpecialized>;

}  // namespace hydra3::v71::kernels::h100_ffn_evt_detail

namespace hydra3::v71::kernels {

bool try_launch_v71_tf32_gemm_tn_h100(const H100Tf32GemmArgs& args, cudaStream_t stream) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper() || !tf32_cutlass_enabled()) {
        return false;
    }
    if (args.accumulate || args.m < 128 || args.n <= 0 || args.k <= 0 || ((args.n & 3) != 0) ||
        ((args.k & 3) != 0)) {
        return false;
    }
    if (args.a == nullptr || args.b == nullptr || args.d == nullptr || args.a == args.d ||
        args.b == args.d) {
        return false;
    }
    if (!is_al16(args.a) || !is_al16(args.b) || !is_al16(args.bias) || !is_al16(args.d)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (args.m >= 2048 && args.n >= 256) {
        const int m_tiles_256 = (args.m + 255) / 256;
        if (m_tiles_256 >= 2 && ((m_tiles_256 & 1) == 0)) {
            return Tf32TnCoop2x1::run(args, dev, stream);
        }
        return Tf32TnCoop1x1::run(args, dev, stream);
    }
    return Tf32TnPingpong1x1::run(args, dev, stream);
}

bool try_launch_v71_tf32_gemm_nn_h100(const H100Tf32GemmArgs& args, cudaStream_t stream) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper() || !tf32_cutlass_enabled()) {
        return false;
    }
    if (args.accumulate || args.bias != nullptr || args.m < 128 || args.n <= 0 || args.k <= 0 ||
        ((args.n & 3) != 0) || ((args.k & 3) != 0)) {
        return false;
    }
    if (args.a == nullptr || args.b == nullptr || args.d == nullptr || args.scratch == nullptr ||
        args.a == args.d || args.b == args.d) {
        return false;
    }
    if (!is_al16(args.a) || !is_al16(args.b) || !is_al16(args.d) || !is_al16(args.scratch)) {
        return false;
    }
    const std::size_t b_bytes =
        static_cast<std::size_t>(args.k) * static_cast<std::size_t>(args.n) * sizeof(float);
    if (b_bytes == 0U || b_bytes > args.scratch_bytes) {
        return false;
    }
    auto* const b_t = static_cast<float*>(args.scratch);
    if (!launch_transpose_f32_h100(args.b, b_t, args.k, args.n, stream)) {
        return false;
    }
    H100Tf32GemmArgs tn = args;
    tn.b = b_t;
    tn.scratch = nullptr;
    tn.scratch_bytes = 0U;
    return try_launch_v71_tf32_gemm_tn_h100(tn, stream);
}

bool try_launch_v71_tf32_gemm_nt_h100(const H100Tf32GemmArgs& args, cudaStream_t stream) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper() || !tf32_cutlass_enabled()) {
        return false;
    }
    if (args.bias != nullptr || args.m < 64 || args.n < 128 || args.k < 256 ||
        ((args.m & 3) != 0) || ((args.n & 3) != 0) || ((args.k & 3) != 0)) {
        return false;
    }
    if (args.a == nullptr || args.b == nullptr || args.d == nullptr || args.a == args.d ||
        args.b == args.d) {
        return false;
    }
    if (!is_al16(args.a) || !is_al16(args.b) || !is_al16(args.d)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return Tf32NtWs1x1::run(args, dev, stream);
}

}  // namespace hydra3::v71::kernels

#endif
