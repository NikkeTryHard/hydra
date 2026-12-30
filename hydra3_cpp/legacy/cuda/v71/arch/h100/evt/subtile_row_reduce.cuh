#pragma once

#if defined(HYDRA3_ENABLE_H100_CUTLASS_EVT) && (HYDRA3_ENABLE_H100_CUTLASS_EVT != 0)

#include "v71/arch/h100/evt/evt_common.cuh"

namespace hydra3::v71::kernels::h100_ffn_evt_detail {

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

}  // namespace hydra3::v71::kernels::h100_ffn_evt_detail

#endif
