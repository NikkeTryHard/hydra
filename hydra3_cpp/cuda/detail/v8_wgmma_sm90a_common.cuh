#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace hydra3::kernels::v8::detail {

inline constexpr int kSm90aBK = 128;
inline constexpr int kSm90aStages128 = 6;
inline constexpr int kSm90aStages64 = 5;
inline constexpr std::uint32_t kSm90aSmemSbo128B = 1024U;
inline constexpr std::uint32_t kSm90aMbarBlockBytes = 1024U;

// Hopper WGMMA matrix descriptor upper bits for 128B-swizzled K-major FP8:
//   [32..45] SBO >> 4 = 1024 >> 4 = 64
//   [62..63] layout_type = 1 (128B swizzle)
//   LBO = 0, base_offset = 0 (all stage buffers are 1024-byte aligned).
inline constexpr std::uint64_t kSm90aDescHi128B =
    ((static_cast<std::uint64_t>(kSm90aSmemSbo128B >> 4U) & 0x3FFFULL) << 32U) | (1ULL << 62U);

[[nodiscard]] constexpr std::size_t sm90a_1d2d_smem_bytes(int bm, int bn, int stages) noexcept {
    const auto u_bm = static_cast<std::size_t>(bm);
    const auto u_bn = static_cast<std::size_t>(bn);
    const auto u_bk = static_cast<std::size_t>(kSm90aBK);
    const auto u_stages = static_cast<std::size_t>(stages);
    const std::size_t stage_bytes = (u_bm * u_bk) + (u_bn * u_bk) + u_bm;
    // Epilogue staging buffer holds one warpgroup BF16 output tile (64 x BN x 2B).
    const std::size_t sc_bytes = 64U * u_bn * sizeof(__nv_bfloat16);
    return (u_stages * stage_bytes) + sc_bytes + static_cast<std::size_t>(kSm90aMbarBlockBytes);
}

[[nodiscard]] constexpr std::size_t sm90a_1d1d_dw_smem_bytes(int bm, int bn, int stages) noexcept {
    const auto u_bn = static_cast<std::size_t>(bn);
    const auto u_stages = static_cast<std::size_t>(stages);
    return sm90a_1d2d_smem_bytes(bm, bn, stages) + (u_stages * u_bn);
}

static_assert(sm90a_1d2d_smem_bytes(128, 128, 6) == 214784U);
static_assert(sm90a_1d2d_smem_bytes(64, 64, 5) == 91456U);
static_assert(sm90a_1d1d_dw_smem_bytes(128, 128, 6) == 215552U);
static_assert(sm90a_1d1d_dw_smem_bytes(64, 64, 5) == 91776U);
static_assert(
    sm90a_1d1d_dw_smem_bytes(128, 128, 6) <= static_cast<std::size_t>(kV8Sm90aOptInSmemBytes)
);

#if HYDRA3_V8_SM90A

__device__ __forceinline__ float ue8m0_to_f32_sm90a(std::uint8_t e) {
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23U);
}

__device__ __forceinline__ void pdl_wait_sm90a() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents_sm90a() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <int kRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc_sm90a() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kRegs>
__device__ __forceinline__ void warpgroup_reg_alloc_sm90a() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kBarId, int kThreads>
__device__ __forceinline__ void named_bar_sync_sm90a() {
    asm volatile("bar.sync %0, %1;\n" : : "n"(kBarId), "n"(kThreads) : "memory");
}

__device__ __forceinline__ std::uint32_t cluster_cta_rank_sm90a() {
    std::uint32_t rank = 0U;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    return rank;
}

__device__ __forceinline__ void fence_mbarrier_init_cluster_sm90a() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta_sm90a() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void cluster_sync_sm90a() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void prefetch_tensormap_sm90a(const CUtensorMap* desc) {
    asm volatile("prefetch.tensormap [%0];\n" : : "l"(desc) : "memory");
}

__device__ __forceinline__ void mbarrier_init_sm90a(std::uint32_t mbar, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(mbar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx_sm90a(
    std::uint32_t mbar,
    std::uint32_t tx_bytes
) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(mbar), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cta_sm90a(std::uint32_t mbar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" : : "r"(mbar) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cluster_sm90a(
    std::uint32_t mbar_cta,
    std::uint32_t target_rank
) {
    std::uint32_t remote = 0U;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(remote)
                 : "r"(mbar_cta), "r"(target_rank));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n"
                 :
                 : "r"(remote)
                 : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity_sm90a(
    std::uint32_t mbar,
    std::uint32_t phase
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_SM90_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_SM90_WAIT_%=;\n\t"
        "}\n"
        :
        : "r"(mbar), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d_cta_sm90a(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar)
        : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d_mcast_sm90a(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar,
    std::uint16_t cta_mask
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile."
        "mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar), "h"(cta_mask)
        : "memory"
    );
}

__device__ __forceinline__ void red_global_add_v2_f32_sm90a(float* ptr, float x, float y) {
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ std::uint64_t make_wgmma_desc_128b_sm90a(std::uint32_t smem_addr) {
    const std::uint64_t lo = static_cast<std::uint64_t>((smem_addr & 0x3FFFFU) >> 4U);
    return kSm90aDescHi128B | lo;
}

__device__ __forceinline__ void wgmma_fence_sm90a() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group_sm90a() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_wait_group_0_sm90a() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <int kNumAccum>
__device__ __forceinline__ void wgmma_fence_operands_sm90a(float (&acc)[kNumAccum]) {
#pragma unroll
    for (int i = 0; i < kNumAccum; ++i) {
        asm volatile("" : "+f"(acc[i]));
    }
}

#define HYDRA3_V8_WGMMA_F8_OUT(d, base)                                                         \
    "+f"((d)[(base) + 0]), "+f"((d)[(base) + 1]), "+f"((d)[(base) + 2]), "+f"((d)[(base) + 3]), \
        "+f"((d)[(base) + 4]), "+f"((d)[(base) + 5]), "+f"((d)[(base) + 6]), "+f"((d)[(base) + 7])

#define HYDRA3_V8_WGMMA_F32_OUT(d)                                                             \
    HYDRA3_V8_WGMMA_F8_OUT(d, 0), HYDRA3_V8_WGMMA_F8_OUT(d, 8), HYDRA3_V8_WGMMA_F8_OUT(d, 16), \
        HYDRA3_V8_WGMMA_F8_OUT(d, 24)

#define HYDRA3_V8_WGMMA_F64_OUT(d)                                                            \
    HYDRA3_V8_WGMMA_F32_OUT(d), HYDRA3_V8_WGMMA_F8_OUT(d, 32), HYDRA3_V8_WGMMA_F8_OUT(d, 40), \
        HYDRA3_V8_WGMMA_F8_OUT(d, 48), HYDRA3_V8_WGMMA_F8_OUT(d, 56)

template <V8Fp8ElemType kAType, bool kScaleD>
__device__ __forceinline__ void wgmma_m64n64k32_fp8_sm90a(
    float (&d)[32],
    std::uint64_t desc_a,
    std::uint64_t desc_b
) {
    constexpr int kScaleImm = kScaleD ? 1 : 0;
    if constexpr (kAType == V8Fp8ElemType::E4M3) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
            "%32, %33, %34, 1, 1;\n"
            : HYDRA3_V8_WGMMA_F32_OUT(d)
            : "l"(desc_a), "l"(desc_b), "n"(kScaleImm)
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e5m2.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
            "%32, %33, %34, 1, 1;\n"
            : HYDRA3_V8_WGMMA_F32_OUT(d)
            : "l"(desc_a), "l"(desc_b), "n"(kScaleImm)
        );
    }
}

template <V8Fp8ElemType kAType, bool kScaleD>
__device__ __forceinline__ void wgmma_m64n128k32_fp8_sm90a(
    float (&d)[64],
    std::uint64_t desc_a,
    std::uint64_t desc_b
) {
    constexpr int kScaleImm = kScaleD ? 1 : 0;
    if constexpr (kAType == V8Fp8ElemType::E4M3) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
            "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
            "%64, %65, %66, 1, 1;\n"
            : HYDRA3_V8_WGMMA_F64_OUT(d)
            : "l"(desc_a), "l"(desc_b), "n"(kScaleImm)
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e5m2.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
            "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
            "%64, %65, %66, 1, 1;\n"
            : HYDRA3_V8_WGMMA_F64_OUT(d)
            : "l"(desc_a), "l"(desc_b), "n"(kScaleImm)
        );
    }
}

#undef HYDRA3_V8_WGMMA_F64_OUT
#undef HYDRA3_V8_WGMMA_F32_OUT
#undef HYDRA3_V8_WGMMA_F8_OUT

template <int kBN, V8Fp8ElemType kAType>
__device__ __forceinline__ void wgmma_k128_step_sm90a(
    float (&acc)[kBN / 2],
    std::uint64_t desc_a_base,
    std::uint64_t desc_b_base
) {
    wgmma_fence_operands_sm90a(acc);
    wgmma_fence_sm90a();
    if constexpr (kBN == 128) {
        wgmma_m64n128k32_fp8_sm90a<kAType, false>(acc, desc_a_base, desc_b_base);
        wgmma_m64n128k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 2ULL, desc_b_base + 2ULL);
        wgmma_m64n128k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 4ULL, desc_b_base + 4ULL);
        wgmma_m64n128k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 6ULL, desc_b_base + 6ULL);
    } else {
        wgmma_m64n64k32_fp8_sm90a<kAType, false>(acc, desc_a_base, desc_b_base);
        wgmma_m64n64k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 2ULL, desc_b_base + 2ULL);
        wgmma_m64n64k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 4ULL, desc_b_base + 4ULL);
        wgmma_m64n64k32_fp8_sm90a<kAType, true>(acc, desc_a_base + 6ULL, desc_b_base + 6ULL);
    }
    wgmma_commit_group_sm90a();
    wgmma_fence_operands_sm90a(acc);
    wgmma_wait_group_0_sm90a();
}

#endif  // HYDRA3_V8_SM90A

inline bool sm90a_stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
        status != cudaStreamCaptureStatusNone;
}

template <typename KernelFn>
inline void sm90a_set_optin_smem(KernelFn fn, std::size_t smem_bytes) noexcept {
    const void* ptr = reinterpret_cast<const void*>(fn);
    const int bytes = static_cast<int>(smem_bytes);
    (void)cudaFuncSetAttribute(ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    (void)cudaFuncSetAttribute(ptr, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

inline bool encode_tma_2d_fp8_swizzle128_sm90a(
    CUtensorMap& map,
    const void* gmem_ptr,
    int dim_k_inner,
    int dim_outer,
    int box_outer
) noexcept {
    if (gmem_ptr == nullptr || dim_k_inner <= 0 || dim_outer <= 0 || box_outer <= 0) {
        return false;
    }
    if ((reinterpret_cast<std::uintptr_t>(gmem_ptr) & 15U) != 0U || (dim_k_inner & 15) != 0) {
        return false;
    }
    const cuuint64_t global_dims[2] = {
        static_cast<cuuint64_t>(dim_k_inner),
        static_cast<cuuint64_t>(dim_outer),
    };
    const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(dim_k_inner)};
    const cuuint32_t box_dims[2] = {
        static_cast<cuuint32_t>(kSm90aBK),
        static_cast<cuuint32_t>(box_outer),
    };
    const cuuint32_t elem_strides[2] = {1U, 1U};
    return cuTensorMapEncodeTiled(
               &map,
               CU_TENSOR_MAP_DATA_TYPE_UINT8,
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

template <typename KernelFn, typename... Args>
inline void launch_sm90a_kernel_ex(
    KernelFn kernel_fn,
    dim3 grid,
    dim3 block,
    std::size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    int cluster_x,
    Args&&... args
) {
    cudaLaunchConfig_t launch_cfg{};
    launch_cfg.gridDim = grid;
    launch_cfg.blockDim = block;
    launch_cfg.dynamicSmemBytes = smem_bytes;
    launch_cfg.stream = stream;

    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    if (enable_pdl) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    if (cluster_x > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
        attrs[num_attrs].val.clusterDim.y = 1U;
        attrs[num_attrs].val.clusterDim.z = 1U;
        ++num_attrs;
    }
    launch_cfg.attrs = (num_attrs > 0) ? attrs : nullptr;
    launch_cfg.numAttrs = static_cast<unsigned int>(num_attrs);
    const cudaError_t err =
        cudaLaunchKernelEx(&launch_cfg, kernel_fn, static_cast<Args&&>(args)...);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("v8 sm_90a cudaLaunchKernelEx failed: ") + cudaGetErrorString(err)
        );
    }
}

}  // namespace hydra3::kernels::v8::detail
