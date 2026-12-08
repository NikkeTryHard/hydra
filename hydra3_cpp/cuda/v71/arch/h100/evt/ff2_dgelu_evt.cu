#include "hydra3/v71/arch/h100_ffn_evt.cuh"

#if !defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) || (HYDRA3_ENABLE_H100_CUTLASS_EVT == 0)

namespace hydra3::v71::kernels {

bool try_launch_v71_ff2_dx_dgelu_dbias_h100(const H100Ff2DgeluEvtArgs&, cudaStream_t) {
    return false;
}

}  // namespace hydra3::v71::kernels

#else

#include "v71/arch/h100/evt/evt_common.cuh"
#include "v71/arch/h100/evt/subtile_row_reduce.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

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
