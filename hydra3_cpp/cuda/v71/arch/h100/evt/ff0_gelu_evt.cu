#include "hydra3/v71/arch/h100_ffn_evt.cuh"

#if !defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) || (HYDRA3_ENABLE_H100_CUTLASS_EVT == 0)

namespace hydra3::v71::kernels {

bool try_launch_v71_ff0_fwd_bias_gelu_h100(const H100Ff0GeluEvtArgs&, cudaStream_t) {
    return false;
}

}  // namespace hydra3::v71::kernels

#else

#include "v71/arch/h100/evt/evt_common.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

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
        static const bool kExplicitEvtEnv = []() noexcept {
            const char* e0 = std::getenv("HYDRA3_H100_FFN_EVT");
            const char* e1 = std::getenv("HYDRA3_H100_FFN_EVT_MODE");
            return (e0 != nullptr && e0[0] != '\0') || (e1 != nullptr && e1[0] != '\0');
        }();
        // Inference/eval (pre_bf16_out == nullptr, B <= 256 / M < 12000): 128x128 1x1x1
        // avoids 256x128 2x1x1 cluster wave quantization (-130ms on eval 64b, bit-identical)
        // while keeping Stage-1A BC & Stage-2 RL training (pre_bf16_out != nullptr) untouched.
        if (!kExplicitEvtEnv && mode == 2 && args.pre_bf16_out == nullptr && args.m < 12000) {
            return Ff0Coop128_1x1::run(args, dev, stream);
        }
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

}  // namespace hydra3::v71::kernels

#endif
