#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::gh200::event_gru_detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

inline constexpr int k3 = 3 * hydra3::v72::detail::kDim;  // 384
inline constexpr int kRecGames =
    16;  // 16 games/CTA -> 128 CTAs at B=2048 = 0.97 single wave on 132 GH200 SMs
inline constexpr int kRecWarps = 8;  // 2 adjacent length-sorted games/warp
inline constexpr int kRecThreads = kRecWarps * 32;  // 256 (max 255 regs/thr @ 1 CTA/SM)

__host__ __device__ __forceinline__ bool eg_ws_fits_bf16_weights(
    const EventGruConfig& cfg
) noexcept {
    // BF16 workspace layout packs c2_act/x_gates/d_pre_h/nh_or_dc2 into the first half of each
    // existing FP32 buffer and stages W_x/W_h [128, 384] BF16 (49,152 elems) in the free upper
    // halves (3*T*B*128 >= 49,152 <=> T*B >= 128). For tiny unit-test shapes (T*B < 128), we
    // stream-allocate 96/192 KB via cudaMallocAsync so ALL shapes execute the exact same BF16
    // TensorCore path with zero stride or rollout-vs-PPO ep0_init_kl divergence.
    return (static_cast<Sz>(cfg.batch) * static_cast<Sz>(cfg.max_len)) >= Sz{128U};
}

struct ScopedStreamBf16 {
    Bf16* ptr = nullptr;
    cudaStream_t stream = nullptr;

    ScopedStreamBf16() = default;
    ScopedStreamBf16(const ScopedStreamBf16&) = delete;
    ScopedStreamBf16& operator=(const ScopedStreamBf16&) = delete;

    void alloc(Sz elems, cudaStream_t s) {
        stream = s;
        void* raw = nullptr;
        hydra3::v72::detail::check_cuda(
            cudaMallocAsync(&raw, elems * sizeof(Bf16), stream),
            "v72_event_gru_gh200_tmp_w_alloc"
        );
        ptr = static_cast<Bf16*>(raw);
    }

    ~ScopedStreamBf16() {
        if (ptr != nullptr) {
            (void)cudaFreeAsync(ptr, stream);
        }
    }
};

__device__ __forceinline__ U32 pack_bf16x2_gh200(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float2 unpack_bf16x2_gh200(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ void st_global_f4_gh200(float* dst, float4 v) noexcept {
    hydra3::v72::gh200::detail::st_global_v4_u32(
        dst,
        make_uint4(
            __float_as_uint(v.x),
            __float_as_uint(v.y),
            __float_as_uint(v.z),
            __float_as_uint(v.w)
        )
    );
}

// Single-MUFU Hopper tanh/sigmoid/SiLU (<2e-6 error, avoids slow IEEE fdiv/libdevice tanhf).
__device__ __forceinline__ float fast_tanh_gh200(float x) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y = 0.0F;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float fast_sigmoid_gh200(float x) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    return fmaf(0.5F, fast_tanh_gh200(0.5F * x), 0.5F);
#else
    return hydra3::v72::detail::sigmoidf_fast(x);
#endif
}

__device__ __forceinline__ float fast_silu_gh200(float x) noexcept {
    return x * fast_sigmoid_gh200(x);
}

__device__ __forceinline__ float fast_dsilu_from_sig_gh200(float x, float s) noexcept {
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ U32 pack_conv_ev_gh200(U32 packed) noexcept {
    int rs = 0;
    int kd = 0;
    int t37 = 37;
    int pr = 0;
    int tb = 0;
    int cg = 0;
    hydra3::v72::detail::unpack_event(packed, rs, kd, t37, pr, tb, cg);
    if (kd == 0) {
        return 0U;
    }
    return 1U | (static_cast<U32>(rs) << 1U) | (static_cast<U32>(kd) << 3U) |
        (static_cast<U32>(t37) << 7U) | (static_cast<U32>(tb) << 13U) |
        (static_cast<U32>(pr) << 16U) | (static_cast<U32>(cg) << 17U);
}

__device__ __forceinline__ std::uint16_t encode_rec_ev_gh200(U32 packed) noexcept {
    const int rs = static_cast<int>(packed & 3U);
    int kd = static_cast<int>((packed >> 2U) & 15U);
    if (kd > 9) {
        kd = 0;
    }
    if (kd == 0) {
        return 0U;
    }
    const int t37 = static_cast<int>((packed >> 6U) & 63U);
    const int face = hydra3::v72::detail::tile37_to_face(static_cast<U32>(t37));
    const unsigned int f_enc = (face >= 0) ? static_cast<unsigned int>(face) : 63U;
    const unsigned int le8 = (kd <= 8) ? 1U : 0U;
    return static_cast<std::uint16_t>(
        1U | (le8 << 1U) | (static_cast<unsigned int>(rs) << 2U) | (f_enc << 4U)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16_gh200(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    U32 a0,
    U32 a1,
    U32 a2,
    U32 a3,
    U32 b0,
    U32 b1
) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// CUDA-Graph-safe descending counting sort of game indices by clamped event_lens[b] in [0..96].
// Returns ws.len_perm when active, or nullptr when event_lens / sort buffers are unavailable.
const std::int32_t* maybe_sort_event_lens_gh200(
    const EventGruConfig& cfg,
    const std::int32_t* event_lens,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

}  // namespace hydra3::v72::gh200::event_gru_detail
