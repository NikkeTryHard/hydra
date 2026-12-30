#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "shared/attn_math_common.cuh"

namespace hydra3::v72::gh200::detail {

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

[[nodiscard]] inline bool al16(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

[[nodiscard]] inline bool al8(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U);
}

[[nodiscard]] inline int query_cur_sm_count() noexcept {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return 132;
    }
    int sm = cached[dev].load(std::memory_order_relaxed);
    if (sm <= 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sm <= 0) {
            (void)cudaGetLastError();
            sm = 132;
        }
        cached[dev].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

[[nodiscard]] inline bool query_cur_is_hopper() noexcept {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    int flag = cached[dev].load(std::memory_order_relaxed);
    if (flag == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            maj = 0;
        }
        flag = (maj == 9) ? 2 : 1;
        cached[dev].store(flag, std::memory_order_relaxed);
    }
    return flag == 2;
}

[[nodiscard]] inline dim3 make_balanced_persistent_grid(
    int batch,
    int heads,
    int occ,
    int sm_count
) noexcept {
    const int eff_sm = std::max(1, sm_count);
    const int max_bph = std::min(batch, std::max(1, (eff_sm * occ) / std::max(1, heads)));
    const int iters = (batch + max_bph - 1) / max_bph;
    const int opt_bph = (batch + iters - 1) / iters;
    return dim3(static_cast<unsigned int>(opt_bph), static_cast<unsigned int>(heads));
}

// Compile-time 39x39 Mahjong static graph edge LUT (1,521 bytes -> 1-cycle constant cache lookup,
// replacing 20-40x branchy graph_edge_type_39x39() calls per thread in attention fwd & bwd).
struct Gh200EdgeLut39 {
    std::uint8_t e[39 * 39];
};

constexpr Gh200EdgeLut39 make_gh200_edge_lut_39() noexcept {
    Gh200EdgeLut39 tbl{};
    for (int r = 0; r < 39; ++r) {
        for (int c = 0; c < 39; ++c) {
            tbl.e[r * 39 + c] = hydra3::kernels::v8::detail::graph_edge_type_39x39(r, c);
        }
    }
    return tbl;
}

constexpr Gh200EdgeLut39 make_gh200_edge_lut_39_directed24() noexcept {
    Gh200EdgeLut39 tbl{};
    for (int r = 0; r < 39; ++r) {
        for (int c = 0; c < 39; ++c) {
            tbl.e[r * 39 + c] = hydra3::kernels::v8::detail::graph_edge_type_39x39_directed24(r, c);
        }
    }
    return tbl;
}

// 16B async copy bypassing L1 (.cg) with 256B L2 sector prefetch on sm_90+.
// Hardware zero-fills all 16B when ok == false.
__device__ __forceinline__ void cp_async_cg_16_l2_256b(
    void* smem_dst,
    const void* gmem_src,
    bool ok
) noexcept {
    const std::uint32_t s_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                 "l"(gmem_src),
                 "r"(src_bytes)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                 "l"(gmem_src),
                 "r"(src_bytes)
                 : "memory");
#endif
}

// Hopper fire-and-forget vector FP32 global reduction (requires 16B alignment on addr).
__device__ __forceinline__ void red_global_add_v4_f32(
    float* addr,
    float a,
    float b,
    float c,
    float d
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};\n" ::"l"(addr),
                 "f"(a),
                 "f"(b),
                 "f"(c),
                 "f"(d)
                 : "memory");
#else
    atomicAdd(addr + 0, a);
    atomicAdd(addr + 1, b);
    atomicAdd(addr + 2, c);
    atomicAdd(addr + 3, d);
#endif
}

// Forced 128-bit vector global store (prevents ptxas scalarization into 4x STG.E.32).
__device__ __forceinline__ void st_global_v4_u32(void* dst, uint4 v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst),
                 "r"(v.x),
                 "r"(v.y),
                 "r"(v.z),
                 "r"(v.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

// Non-blocking L1 sector prefetch (0 registers consumed on sm_90+).
__device__ __forceinline__ void prefetch_global_l1(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("prefetch.global.L1 [%0];\n" ::"l"(ptr));
#else
    (void)ptr;
#endif
}

// Hopper warp-level 2x (8x8) BF16 shared-memory matrix store (lanes 0..7 -> mat0, 8..15 -> mat1).
__device__ __forceinline__ void stmatrix_x2(
    void* smem_ptr,
    std::uint32_t r0,
    std::uint32_t r1
) noexcept {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("stmatrix.sync.aligned.m8n8.x2.shared::cta.b16 [%0], {%1, %2};\n" ::"r"(addr),
                 "r"(r0),
                 "r"(r1)
                 : "memory");
#else
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int group = lane >> 2;
    const std::uint32_t word_off = static_cast<std::uint32_t>(lane & 3) * 4U;
    auto store_mat = [&](int src_base, std::uint32_t val) {
        const std::uint32_t row_addr = __shfl_sync(0xFFFFFFFFU, addr, src_base + group);
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(row_addr + word_off), "r"(val) : "memory");
    };
    store_mat(0, r0);
    store_mat(8, r1);
#endif
}

}  // namespace hydra3::v72::gh200::detail
