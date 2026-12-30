#include "hydra3/v72/arch/gh200_evt.hpp"

#if defined(HYDRA3_ENABLE_GH200_CUTLASS_EVT) && (HYDRA3_ENABLE_GH200_CUTLASS_EVT != 0)

#include "v72_gh200_swiglu_evt_device.cuh"
#include "v72_gh200_swiglu_evt_launch.cuh"

namespace hydra3::v72::gh200::evt_detail {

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

}  // namespace hydra3::v72::gh200::evt_detail

#endif
