#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using Sz = std::size_t;
using h100_vec::gelu_f_h100;
using h100_vec::is_al;

constexpr int kBm = 128;
constexpr int kBn = 128;
constexpr int kBk = 8;
constexpr int kSmemK =
    12;  // 8 + 4 pad (48B/row = 12 banks) -> 0 bank conflicts on LDS.128 & 16B aligned
constexpr int kStages = 3;  // 3 * 2 * 128 * 12 * 4B = 36,864 B (< 48 KiB static limit -> 2 CTAs/SM)
constexpr int kThreads = 256;  // 8 warps (4x2 grid) -> 2 CTAs/SM = 16 warps/SM = 4 warps/partition
constexpr int kGroupM = 8;

__device__ __forceinline__ Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__device__ __forceinline__ void cp_async_cg_16(
    void* smem_ptr,
    const void* gmem_ptr,
    int src_bytes
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
#else
    float4 v = (src_bytes == 16) ? __ldg(reinterpret_cast<const float4*>(gmem_ptr))
                                 : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    *reinterpret_cast<float4*>(smem_ptr) = v;
#endif
}

__device__ __forceinline__ void cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
#endif
}

__device__ __forceinline__ void fma4x4_k4(
    float (&c)[8][8],
    int r0,
    int c0,
    const float4 (&a)[4],
    const float4 (&b)[4]
) noexcept {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float ax = a[i].x;
        c[r0 + i][c0 + 0] = fmaf(ax, b[0].x, c[r0 + i][c0 + 0]);
        c[r0 + i][c0 + 1] = fmaf(ax, b[1].x, c[r0 + i][c0 + 1]);
        c[r0 + i][c0 + 2] = fmaf(ax, b[2].x, c[r0 + i][c0 + 2]);
        c[r0 + i][c0 + 3] = fmaf(ax, b[3].x, c[r0 + i][c0 + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float ay = a[i].y;
        c[r0 + i][c0 + 0] = fmaf(ay, b[0].y, c[r0 + i][c0 + 0]);
        c[r0 + i][c0 + 1] = fmaf(ay, b[1].y, c[r0 + i][c0 + 1]);
        c[r0 + i][c0 + 2] = fmaf(ay, b[2].y, c[r0 + i][c0 + 2]);
        c[r0 + i][c0 + 3] = fmaf(ay, b[3].y, c[r0 + i][c0 + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float az = a[i].z;
        c[r0 + i][c0 + 0] = fmaf(az, b[0].z, c[r0 + i][c0 + 0]);
        c[r0 + i][c0 + 1] = fmaf(az, b[1].z, c[r0 + i][c0 + 1]);
        c[r0 + i][c0 + 2] = fmaf(az, b[2].z, c[r0 + i][c0 + 2]);
        c[r0 + i][c0 + 3] = fmaf(az, b[3].z, c[r0 + i][c0 + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float aw = a[i].w;
        c[r0 + i][c0 + 0] = fmaf(aw, b[0].w, c[r0 + i][c0 + 0]);
        c[r0 + i][c0 + 1] = fmaf(aw, b[1].w, c[r0 + i][c0 + 1]);
        c[r0 + i][c0 + 2] = fmaf(aw, b[2].w, c[r0 + i][c0 + 2]);
        c[r0 + i][c0 + 3] = fmaf(aw, b[3].w, c[r0 + i][c0 + 3]);
    }
}

// Computes one kBk=8 stage directly from non-transposed row-major SMEM [128][12] via zero-bank-conflict
// LDS.128 loads (16 per k_sub in {0, 4}) and 512 FFMA with full .reuse operand caching and STACK: 0.
__device__ __forceinline__ void compute_bk8_cpasync(
    const float (&s_a)[kBm][kSmemK],
    const float (&s_b)[kBn][kSmemK],
    int r_base,
    int c_base,
    float (&c)[8][8]
) noexcept {
#pragma unroll 1
    for (int ks = 0; ks < kBk; ks += 4) {
        float4 a[4];
        float4 b0[4];
        float4 b1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = *reinterpret_cast<const float4*>(&s_a[r_base + i * 4][ks]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            b0[j] = *reinterpret_cast<const float4*>(&s_b[c_base + j * 8][ks]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            b1[j] = *reinterpret_cast<const float4*>(&s_b[c_base + 32 + j * 8][ks]);
        }
        fma4x4_k4(c, 0, 0, a, b0);
        fma4x4_k4(c, 0, 4, a, b1);

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = *reinterpret_cast<const float4*>(&s_a[r_base + 16 + i * 4][ks]);
        }
        fma4x4_k4(c, 4, 0, a, b0);
        fma4x4_k4(c, 4, 4, a, b1);
    }
}

__device__ __forceinline__ void swizzled_tile_coords(
    int bid,
    int m_tiles,
    int n_tiles,
    int& tm,
    int& tn
) noexcept {
    const int group_size = kGroupM * n_tiles;
    const int group_id = bid / group_size;
    const int first_m = group_id * kGroupM;
    const int gm = min(kGroupM, m_tiles - first_m);
    const int in_group = bid - group_id * group_size;
    tm = first_m + (in_group % gm);
    tn = in_group / gm;
}

// Native Hopper Pure-IEEE-FP32 TN SGEMM (128x128x8, 4-stage cp.async.cg.L2::128B, 256 threads):
//   - Zero-register-traffic 16B async DMA directly into row-major [128][12] SMEM (3 tiles in flight,
//     1 __syncthreads() per k-tile, hardware zero-fill on tail rows), zero bank conflicts on all
//     LDS.128 across 4x8 warp lane grids, 2 CTAs/SM = 16 warps/SM (4 warps/partition), L2-swizzled
//     CTA ordering, optional fused bias + exact-erff GELU epilogue (REG:128 STACK:0).
template <bool kHasBias, bool kApplyGelu, bool kWritePre>
__global__ __launch_bounds__(
    kThreads,
    2
) void v71_sgemm_tn_fp32_h100_kernel(H100Fp32GemmArgs args, int m_tiles, int n_tiles) {
    alignas(16) __shared__ float s_a[kStages][kBm][kSmemK];
    alignas(16) __shared__ float s_b[kStages][kBn][kSmemK];

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tid >> 1;  // 0..127
    const int k4 = (tid & 1) << 2;  // 0 or 4

    int tm = 0;
    int tn = 0;
    swizzled_tile_coords(static_cast<int>(blockIdx.x), m_tiles, n_tiles, tm, tn);

    const int gm_a = tm * kBm + row0;
    const int gn_b = tn * kBn + row0;
    const int a_bytes = (gm_a < args.m) ? 16 : 0;
    const int b_bytes = (gn_b < args.n) ? 16 : 0;

    const Sz k_sz = sz(args.k);
    const float* a_ptr = (a_bytes != 0) ? (args.a + sz(gm_a) * k_sz + sz(k4)) : args.a;
    const float* b_ptr = (b_bytes != 0) ? (args.b + sz(gn_b) * k_sz + sz(k4)) : args.b;

    // Prologue: enqueue first (kStages - 1) = 3 tiles into stages 0, 1, 2 (args.k >= 64 -> >= 8 tiles).
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        const Sz kt = sz(s * kBk);
        cp_async_cg_16(&s_a[s][row0][k4], a_ptr + kt, a_bytes);
        cp_async_cg_16(&s_b[s][row0][k4], b_ptr + kt, b_bytes);
        cp_async_commit();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_base =
        (warp >> 1) * 32 + (lane >> 3);  // 4 lanes strided by 1 row -> 0 bank conflicts
    const int c_base =
        (warp & 1) * 64 + (lane & 7);  // 8 lanes strided by 1 col -> 0 bank conflicts

    float c[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[i][j] = 0.0F;
        }
    }

    // Wait for stage 0 while stage 1 remains in flight; stage 2 is free to write.
    cp_async_wait<kStages - 2>();
    __syncthreads();

    const int num_kt = args.k >> 3;
    const int main_iters = num_kt - (kStages - 1);
    int st_rd = 0;
    int st_wr = kStages - 1;
#pragma unroll 1
    for (int t = 0; t < main_iters; ++t) {
        const Sz kt_next = sz((t + (kStages - 1)) * kBk);
        cp_async_cg_16(&s_a[st_wr][row0][k4], a_ptr + kt_next, a_bytes);
        cp_async_cg_16(&s_b[st_wr][row0][k4], b_ptr + kt_next, b_bytes);
        cp_async_commit();

        compute_bk8_cpasync(s_a[st_rd], s_b[st_rd], r_base, c_base, c);

        cp_async_wait<kStages - 2>();
        __syncthreads();
        st_wr = st_rd;
        st_rd = (st_rd + 1 == kStages) ? 0 : (st_rd + 1);
    }

    // Drain final (kStages - 1) = 2 stages.
    compute_bk8_cpasync(s_a[st_rd], s_b[st_rd], r_base, c_base, c);
    cp_async_wait<0>();
    __syncthreads();
    st_rd = (st_rd + 1 == kStages) ? 0 : (st_rd + 1);

    compute_bk8_cpasync(s_a[st_rd], s_b[st_rd], r_base, c_base, c);

    // Recompute tile base in epilogue to keep mainloop register count <= 128.
    swizzled_tile_coords(static_cast<int>(blockIdx.x), m_tiles, n_tiles, tm, tn);
    const int m0_cta = tm * kBm;
    const int n0_cta = tn * kBn + c_base;
    const Sz n_sz = sz(args.n);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = m0_cta + r_base + i * 4;
        if (gm < args.m) {
            const Sz row_off = sz(gm) * n_sz;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = n0_cta + j * 8;
                if (gn < args.n) {
                    float v = c[i][j];
                    if constexpr (kHasBias) {
                        v += __ldg(args.bias + gn);
                    }
                    const Sz off = row_off + sz(gn);
                    if constexpr (kWritePre) {
                        args.pre_out[off] = v;
                    }
                    if constexpr (kApplyGelu) {
                        v = gelu_f_h100(v);
                    }
                    args.c[off] = v;
                }
            }
        }
    }
}

// 0 = disabled (cuBLASLt), 1 = all eligible FP32 GEMMs, 2 = fused FF0+GELU only.
[[nodiscard]] int h100_fp32_sgemm_mode() noexcept {
    static const int kMode = []() noexcept {
        const char* env = std::getenv("HYDRA3_H100_FP32_SGEMM");
        if (env == nullptr || env[0] == '\0') {
            return 1;
        }
        if (env[0] == '0') {
            return 0;
        }
        if (env[0] == '2') {
            return 2;
        }
        return 1;
    }();
    return kMode;
}

}  // namespace

bool try_launch_v71_sgemm_tn_fp32_h100(
    const H100Fp32GemmArgs& args,
    bool apply_gelu,
    cudaStream_t stream
) {
    const int mode = h100_fp32_sgemm_mode();
    if (mode == 0 || (mode == 2 && !apply_gelu)) {
        return false;
    }
    const bool ok = (args.m >= 1024) && (args.n >= 128) && (args.k >= 64) && ((args.n & 3) == 0) &&
        ((args.k & 7) == 0) && (args.a != nullptr) && (args.b != nullptr) && (args.c != nullptr) &&
        is_al(args.a, 15U) && is_al(args.b, 15U) && is_al(args.bias, 15U) && is_al(args.c, 15U) &&
        is_al(args.pre_out, 15U);
    if (!ok) {
        return false;
    }
    const int m_tiles = (args.m + kBm - 1) / kBm;
    const int n_tiles = (args.n + kBn - 1) / kBn;
    const auto grid = static_cast<unsigned int>(m_tiles * n_tiles);
    const bool has_bias = (args.bias != nullptr);
    const bool write_pre = apply_gelu && (args.pre_out != nullptr);

    if (apply_gelu) {
        if (has_bias) {
            if (write_pre) {
                v71_sgemm_tn_fp32_h100_kernel<true, true, true>
                    <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
            } else {
                v71_sgemm_tn_fp32_h100_kernel<true, true, false>
                    <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
            }
        } else if (write_pre) {
            v71_sgemm_tn_fp32_h100_kernel<false, true, true>
                <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
        } else {
            v71_sgemm_tn_fp32_h100_kernel<false, true, false>
                <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
        }
    } else if (has_bias) {
        v71_sgemm_tn_fp32_h100_kernel<true, false, false>
            <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
    } else {
        v71_sgemm_tn_fp32_h100_kernel<false, false, false>
            <<<grid, kThreads, 0U, stream>>>(args, m_tiles, n_tiles);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
