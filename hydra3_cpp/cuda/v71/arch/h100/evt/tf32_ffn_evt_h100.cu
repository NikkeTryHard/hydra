#include "hydra3/v71/arch/h100_tf32_gemm.cuh"

#if !defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) || (HYDRA3_ENABLE_H100_CUTLASS_EVT == 0)

namespace hydra3::v71::kernels {

bool try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(const H100Tf32Ff0GeluEvtArgs&, cudaStream_t) {
    return false;
}

bool try_launch_v71_ff2_dx_dgelu_dbias_tf32_h100(const H100Tf32Ff2DgeluEvtArgs&, cudaStream_t) {
    return false;
}

}  // namespace hydra3::v71::kernels

#else

#include "v71/arch/h100/evt/evt_common.cuh"
#include "v71/arch/h100/evt/subtile_row_reduce.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

[[nodiscard]] inline bool tf32_ffn_evt_enabled() noexcept {
    static const int kEnabled = parse_env_int("HYDRA3_H100_TF32_CUTLASS", 1, 0, 1);
    return kEnabled != 0;
}

template <class T>
struct V71H100Tf32Ff0GeluOp {
    __device__ __forceinline__ T operator()(T x) const noexcept {
        return static_cast<T>(exact_gelu_fwd_f32(static_cast<float>(x)));
    }
};

template <class T, int N>
struct V71H100Tf32Ff0GeluOp<cutlass::Array<T, N>> {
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
struct V71H100Tf32Ff2DgeluOp {
    __device__ __forceinline__ T operator()(T dy, T x) const noexcept {
        return static_cast<T>(exact_gelu_bwd_f32(static_cast<float>(dy), static_cast<float>(x)));
    }
};

template <class T, int N>
struct V71H100Tf32Ff2DgeluOp<cutlass::Array<T, N>> {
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

__global__ void __launch_bounds__(256, 4) v71_tf32_evt_transpose_w_kernel(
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

__global__ void __launch_bounds__(128, 8) v71_ff2_dbias_finalize_f32_h100_kernel(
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

using TileTf32EvtPingpong = cute::Shape<cute::_128, cute::_128, cute::_32>;
using TileTf32EvtCoop = cute::Shape<cute::_256, cute::_128, cute::_32>;
using EpiTileTf32Pingpong = cute::Shape<cute::_64, cute::_32>;
using EpiTileTf32Coop = cute::Shape<cute::_128, cute::_32>;

// ============================================================================
// FF0 Forward TF32 EVT: pre = X @ W1^T + b1 (opt), act = exact_erff_GELU(pre)
// ============================================================================
template <class TileShape, class ClusterShape, class KernelSchedule, class EpilogueSchedule>
struct Tf32Ff0GeluEvtKernel {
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

    using EpiDesc = cutlass::epilogue::collective::detail::EpilogueDescriptor<
        TileShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementC,
        ElementD,
        EpilogueSchedule>;
    using AuxDesc = cutlass::epilogue::collective::detail::
        AuxStoreDescriptor<EpiDesc, cutlass::layout::RowMajor, float>;

    using RowBias = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0,
        TileShape,
        float,
        float,
        cute::Stride<cute::_0, cute::_1, cute::_0>,
        4,
        true>;
    using PreAdd = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::plus, float, float, kRound>,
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
        cutlass::epilogue::fusion::Sm90Compute<V71H100Tf32Ff0GeluOp, float, float, kRound>,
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
        const H100Tf32Ff0GeluEvtArgs& a,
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
        const typename AuxStorePre::Arguments aux_args{a.pre_f32_out, dAux};
        const typename StorePre::Arguments store_pre_args{pre_add_args, aux_args};
        const typename EvtCallbacks::Arguments evt_args{store_pre_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {a.x_f32, dA, a.w1_f32, dB},
            {evt_args, nullptr, dC, a.act_f32_out, dD},
            hw,
            make_scheduler_args<typename GemmKernel::TileSchedulerArguments>()
        };
        return launch_gemm_zero_ws<Gemm>(gemm_args, stream);
    }
};

// ============================================================================
// FF2 Backward TF32 EVT: d_pre = dGELU(d_out @ W2, pre) + deterministic dbias
// Reads transposed W2_T[N, K] (ColumnMajor [K, N]) staged in workspace[0..wt_bytes).
// ============================================================================
template <
    class TileShape,
    class EpilogueTile,
    class ClusterShape,
    class KernelSchedule,
    class EpilogueSchedule>
struct Tf32Ff2DgeluEvtKernel {
    using ElementA = float;
    using ElementB = float;
    using ElementC = float;
    using ElementD = float;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 4;
    static constexpr int kTileM = cute::size<0>(TileShape{});
    static constexpr int kTileN = cute::size<1>(TileShape{});

    using DgeluCompute = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<V71H100Tf32Ff2DgeluOp, float, float, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch,
        cutlass::epilogue::fusion::Sm90SrcFetch<float>>;
    using RowReduceDbias = V71Sm90SubtileRowReduction<TileShape, EpilogueTile>;
    using DgeluReduce = cutlass::epilogue::fusion::Sm90EVT<RowReduceDbias, DgeluCompute>;
    using EvtCallbacks = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::no_op, float, float, kRound>,
        DgeluReduce>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90,
        cutlass::arch::OpClassTensorOp,
        TileShape,
        ClusterShape,
        EpilogueTile,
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
        const H100Tf32Ff2DgeluEvtArgs& a,
        int dev,
        cudaStream_t stream
    ) noexcept {
        const std::size_t wt_raw =
            static_cast<std::size_t>(a.k) * static_cast<std::size_t>(a.n) * sizeof(float);
        const std::size_t wt_aligned = (wt_raw + 255U) & ~std::size_t{255U};
        const int m_tiles = (a.m + kTileM - 1) / kTileM;
        const int n_pad = ((a.n + kTileN - 1) / kTileN) * kTileN;
        const std::size_t part_bytes = (a.dbias_f32 != nullptr)
            ? (static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(n_pad) * sizeof(float))
            : 0U;
        if (a.workspace == nullptr || a.workspace_bytes < (wt_aligned + part_bytes) ||
            !is_al16(a.workspace)) {
            return false;
        }
        auto* const w2_t = static_cast<float*>(a.workspace);
        float* const partials = (a.dbias_f32 != nullptr)
            ? reinterpret_cast<float*>(static_cast<std::uint8_t*>(a.workspace) + wt_aligned)
            : nullptr;

        cutlass::KernelHardwareInfo hw{};
        if (!ensure_kernel_ready<GemmKernel>(dev, stream, hw)) {
            return false;
        }
        {
            const dim3 block(32U, 8U, 1U);
            const dim3 grid(
                static_cast<unsigned int>((a.n + 31) / 32),
                static_cast<unsigned int>((a.k + 31) / 32),
                1U
            );
            v71_tf32_evt_transpose_w_kernel<<<grid, block, 0U, stream>>>(a.w2_f32, w2_t, a.k, a.n);
            if (cudaGetLastError() != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }

        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideC = typename GemmKernel::StrideC;
        using StrideD = typename GemmKernel::StrideD;

        const StrideA dA{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideB dB{static_cast<std::int64_t>(a.k), cute::_1{}, std::int64_t{0}};
        const StrideC dC{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};
        const StrideD dD{static_cast<std::int64_t>(a.n), cute::_1{}, std::int64_t{0}};

        const typename DgeluCompute::Arguments dgelu_args{{}, {}, {}};
        const typename RowReduceDbias::Arguments red_args{partials, n_pad};
        const typename DgeluReduce::Arguments dgelu_red_args{dgelu_args, red_args};
        const typename EvtCallbacks::Arguments evt_args{dgelu_red_args, {}};

        const typename Gemm::Arguments gemm_args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {a.m, a.n, a.k, 1},
            {a.d_out_f32, dA, w2_t, dB},
            {evt_args, a.pre_f32, dC, a.d_pre_f32_out, dD},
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
            v71_ff2_dbias_finalize_f32_h100_kernel<<<blocks, kThreads, 0U, stream>>>(
                partials,
                a.dbias_f32,
                m_tiles,
                n_pad,
                a.n,
                a.accumulate_dbias
            );
            if (cudaGetLastError() != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        return true;
    }
};

using Tf32Ff0Pingpong1x1 = Tf32Ff0GeluEvtKernel<
    TileTf32EvtPingpong,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Tf32Ff0Coop2x1 = Tf32Ff0GeluEvtKernel<
    TileTf32EvtCoop,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Tf32Ff0Coop1x1 = Tf32Ff0GeluEvtKernel<
    TileTf32EvtCoop,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

using Tf32Ff2Pingpong1x1 = Tf32Ff2DgeluEvtKernel<
    TileTf32EvtPingpong,
    EpiTileTf32Pingpong,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong,
    cutlass::epilogue::TmaWarpSpecialized>;
using Tf32Ff2Coop2x1 = Tf32Ff2DgeluEvtKernel<
    TileTf32EvtCoop,
    EpiTileTf32Coop,
    Cluster2x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;
using Tf32Ff2Coop1x1 = Tf32Ff2DgeluEvtKernel<
    TileTf32EvtCoop,
    EpiTileTf32Coop,
    Cluster1x1x1,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative,
    cutlass::epilogue::TmaWarpSpecializedCooperative>;

}  // namespace hydra3::v71::kernels::h100_ffn_evt_detail

namespace hydra3::v71::kernels {

bool try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(
    const H100Tf32Ff0GeluEvtArgs& args,
    cudaStream_t stream
) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper() || !tf32_ffn_evt_enabled()) {
        return false;
    }
    if (args.m < 128 || args.n <= 0 || args.k <= 0 || ((args.n & 3) != 0) || ((args.k & 3) != 0)) {
        return false;
    }
    if (args.x_f32 == nullptr || args.w1_f32 == nullptr || args.act_f32_out == nullptr) {
        return false;
    }
    if (args.x_f32 == args.act_f32_out || args.x_f32 == args.pre_f32_out ||
        args.pre_f32_out == args.act_f32_out) {
        return false;
    }
    if (!is_al16(args.x_f32) || !is_al16(args.w1_f32) || !is_al16(args.b1_f32) ||
        !is_al16(args.pre_f32_out) || !is_al16(args.act_f32_out)) {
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
            return Tf32Ff0Coop2x1::run(args, dev, stream);
        }
        return Tf32Ff0Coop1x1::run(args, dev, stream);
    }
    return Tf32Ff0Pingpong1x1::run(args, dev, stream);
}

bool try_launch_v71_ff2_dx_dgelu_dbias_tf32_h100(
    const H100Tf32Ff2DgeluEvtArgs& args,
    cudaStream_t stream
) {
    using namespace h100_ffn_evt_detail;
    if (!detail::query_cur_is_hopper() || !tf32_ffn_evt_enabled()) {
        return false;
    }
    if (args.m < 128 || args.n <= 0 || args.k <= 0 || ((args.n & 3) != 0) || ((args.k & 3) != 0)) {
        return false;
    }
    if (args.d_out_f32 == nullptr || args.w2_f32 == nullptr || args.pre_f32 == nullptr ||
        args.d_pre_f32_out == nullptr) {
        return false;
    }
    if (args.d_out_f32 == args.d_pre_f32_out || args.pre_f32 == args.d_pre_f32_out) {
        return false;
    }
    if (!is_al16(args.d_out_f32) || !is_al16(args.w2_f32) || !is_al16(args.pre_f32) ||
        !is_al16(args.d_pre_f32_out) || !is_al16(args.dbias_f32)) {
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
            return Tf32Ff2Coop2x1::run(args, dev, stream);
        }
        return Tf32Ff2Coop1x1::run(args, dev, stream);
    }
    return Tf32Ff2Pingpong1x1::run(args, dev, stream);
}

}  // namespace hydra3::v71::kernels

#endif
