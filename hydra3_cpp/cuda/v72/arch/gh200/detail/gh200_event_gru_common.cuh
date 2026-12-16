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
    4;  // 4 games/CTA -> 256 CTAs at B=1024 -> 2 CTAs/SM across 132 GH200 SMs
inline constexpr int kRecWarps =
    8;  // 2 warps/game (0 idle warps!) -> 16 active warps/SM (25.0% OCC)
inline constexpr int kRecThreads = kRecWarps * 32;  // 256
inline constexpr int kRecFwdRegKs =
    3;  // 36 weight regs + 5 conflict-free uint4 SMEM K-steps (60 KiB)
inline constexpr int kRecFwdSmemKs = 8 - kRecFwdRegKs;
inline constexpr int kRecBwdRegKs =
    12;  // 48 weight regs + 12 conflict-free uint4 SMEM K-steps (48 KiB)
inline constexpr int kRecBwdSmemKs = 24 - kRecBwdRegKs;
inline constexpr std::size_t kRecFwdDynSmemBytes =
    static_cast<std::size_t>(kRecFwdSmemKs * kRecWarps * 3 * 32) * sizeof(uint4);  // 61,440 B
inline constexpr std::size_t kRecBwdDynSmemBytes =
    static_cast<std::size_t>(kRecBwdSmemKs * kRecWarps * 32) * sizeof(uint4);  // 49,152 B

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

}  // namespace hydra3::v72::gh200::event_gru_detail
