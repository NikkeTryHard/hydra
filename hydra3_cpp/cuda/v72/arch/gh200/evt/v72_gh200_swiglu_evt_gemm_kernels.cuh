#pragma once

#include "v72_gh200_swiglu_evt_config.cuh"

namespace hydra3::v72::gh200::evt_detail {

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
