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
constexpr int kBk = 16;
constexpr int kSmemPad = 132;  // 128 + 4 -> 16B aligned rows, zero LDS.128 bank conflicts
constexpr int kThreads = 256;  // 8 warps (4x2 grid) -> 2 CTAs/SM = 16 warps/SM = 4 warps/partition
constexpr int kGroupM = 8;

__device__ __forceinline__ Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__device__ __forceinline__ void fma4_outer(
    float (&c)[8][8],
    int r0,
    int c0,
    const float4& a,
    const float4& b
) noexcept {
    c[r0 + 0][c0 + 0] = fmaf(a.x, b.x, c[r0 + 0][c0 + 0]);
    c[r0 + 0][c0 + 1] = fmaf(a.x, b.y, c[r0 + 0][c0 + 1]);
    c[r0 + 0][c0 + 2] = fmaf(a.x, b.z, c[r0 + 0][c0 + 2]);
    c[r0 + 0][c0 + 3] = fmaf(a.x, b.w, c[r0 + 0][c0 + 3]);

    c[r0 + 1][c0 + 0] = fmaf(a.y, b.x, c[r0 + 1][c0 + 0]);
    c[r0 + 1][c0 + 1] = fmaf(a.y, b.y, c[r0 + 1][c0 + 1]);
    c[r0 + 1][c0 + 2] = fmaf(a.y, b.z, c[r0 + 1][c0 + 2]);
    c[r0 + 1][c0 + 3] = fmaf(a.y, b.w, c[r0 + 1][c0 + 3]);

    c[r0 + 2][c0 + 0] = fmaf(a.z, b.x, c[r0 + 2][c0 + 0]);
    c[r0 + 2][c0 + 1] = fmaf(a.z, b.y, c[r0 + 2][c0 + 1]);
    c[r0 + 2][c0 + 2] = fmaf(a.z, b.z, c[r0 + 2][c0 + 2]);
    c[r0 + 2][c0 + 3] = fmaf(a.z, b.w, c[r0 + 2][c0 + 3]);

    c[r0 + 3][c0 + 0] = fmaf(a.w, b.x, c[r0 + 3][c0 + 0]);
    c[r0 + 3][c0 + 1] = fmaf(a.w, b.y, c[r0 + 3][c0 + 1]);
    c[r0 + 3][c0 + 2] = fmaf(a.w, b.z, c[r0 + 3][c0 + 2]);
    c[r0 + 3][c0 + 3] = fmaf(a.w, b.w, c[r0 + 3][c0 + 3]);
}

__device__ __forceinline__ void store_smem_half(
    float (&s_a)[kBk][kSmemPad],
    float (&s_b)[kBk][kSmemPad],
    int row,
    int k4,
    const float4& ra,
    const float4& rb
) noexcept {
    s_a[k4 + 0][row] = ra.x;
    s_a[k4 + 1][row] = ra.y;
    s_a[k4 + 2][row] = ra.z;
    s_a[k4 + 3][row] = ra.w;

    s_b[k4 + 0][row] = rb.x;
    s_b[k4 + 1][row] = rb.y;
    s_b[k4 + 2][row] = rb.z;
    s_b[k4 + 3][row] = rb.w;
}

template <int kStart, int kEnd, bool kPreloadNext>
__device__ __forceinline__ void compute_k_slice_db(
    const float (&s_a)[kBk][kSmemPad],
    const float (&s_b)[kBk][kSmemPad],
    int rm0,
    int rn0,
    float4& a0_cur,
    float4& a1_cur,
    float4& b0_cur,
    float4& b1_cur,
    float (&c)[8][8]
) noexcept {
#pragma unroll
    for (int k = kStart; k < kEnd; ++k) {
        float4 a0_nxt{};
        float4 a1_nxt{};
        float4 b0_nxt{};
        float4 b1_nxt{};
        if constexpr (kPreloadNext) {
            a0_nxt = *reinterpret_cast<const float4*>(&s_a[k + 1][rm0]);
            a1_nxt = *reinterpret_cast<const float4*>(&s_a[k + 1][rm0 + 16]);
            b0_nxt = *reinterpret_cast<const float4*>(&s_b[k + 1][rn0]);
            b1_nxt = *reinterpret_cast<const float4*>(&s_b[k + 1][rn0 + 32]);
        } else if (k + 1 < kEnd) {
            a0_nxt = *reinterpret_cast<const float4*>(&s_a[k + 1][rm0]);
            a1_nxt = *reinterpret_cast<const float4*>(&s_a[k + 1][rm0 + 16]);
            b0_nxt = *reinterpret_cast<const float4*>(&s_b[k + 1][rn0]);
            b1_nxt = *reinterpret_cast<const float4*>(&s_b[k + 1][rn0 + 32]);
        }
        fma4_outer(c, 0, 0, a0_cur, b0_cur);
        fma4_outer(c, 0, 4, a0_cur, b1_cur);
        fma4_outer(c, 4, 0, a1_cur, b0_cur);
        fma4_outer(c, 4, 4, a1_cur, b1_cur);
        if constexpr (kPreloadNext) {
            a0_cur = a0_nxt;
            a1_cur = a1_nxt;
            b0_cur = b0_nxt;
            b1_cur = b1_nxt;
        } else if (k + 1 < kEnd) {
            a0_cur = a0_nxt;
            a1_cur = a1_nxt;
            b0_cur = b0_nxt;
            b1_cur = b1_nxt;
        }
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

// Native Hopper Pure-IEEE-FP32 TN SGEMM (128x128x16, 256 threads, 8x8 FFMA tile, 2 CTAs/SM):
//   - 64B coalesced row loads (4 consecutive threads/row), 2x fewer __syncthreads() barriers,
//     33.8 KiB 2-stage transposed SMEM, split-half LDG prefetch overlapping 512+512 FFMA while
//     holding only 8 prefetch registers, full double-buffered LDS.128 register pipeline hiding
//     15/16 k-steps seamlessly, L2-swizzled CTA order, and optional fused bias + exact-erff GELU
//     epilogue (REG:128 STACK:0).
template <bool kHasBias, bool kApplyGelu, bool kWritePre>
__global__ __launch_bounds__(
    kThreads,
    2
) void v71_sgemm_tn_fp32_h100_kernel(H100Fp32GemmArgs args, int m_tiles, int n_tiles) {
    alignas(16) __shared__ float s_a[2][kBk][kSmemPad];
    alignas(16) __shared__ float s_b[2][kBk][kSmemPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tid >> 2;  // 0..63
    const int row1 = row0 + 64;  // 64..127
    const int k4 = (tid & 3) << 2;  // 0, 4, 8, 12

    int tm = 0;
    int tn = 0;
    swizzled_tile_coords(static_cast<int>(blockIdx.x), m_tiles, n_tiles, tm, tn);

    const int gm_a0 = tm * kBm + row0;
    const int gm_a1 = gm_a0 + 64;
    const int gn_b0 = tn * kBn + row0;
    const int gn_b1 = gn_b0 + 64;
    const unsigned int ok_mask = (gm_a0 < args.m ? 1U : 0U) | (gm_a1 < args.m ? 2U : 0U) |
        (gn_b0 < args.n ? 4U : 0U) | (gn_b1 < args.n ? 8U : 0U);

    const Sz k_sz = sz(args.k);
    const float* a_ptr0 = ((ok_mask & 1U) != 0U) ? (args.a + sz(gm_a0) * k_sz + sz(k4)) : args.a;
    const float* a_ptr1 = ((ok_mask & 2U) != 0U) ? (args.a + sz(gm_a1) * k_sz + sz(k4)) : args.a;
    const float* b_ptr0 = ((ok_mask & 4U) != 0U) ? (args.b + sz(gn_b0) * k_sz + sz(k4)) : args.b;
    const float* b_ptr1 = ((ok_mask & 8U) != 0U) ? (args.b + sz(gn_b1) * k_sz + sz(k4)) : args.b;
    const float4 zero4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    {
        const float4 ra0 =
            ((ok_mask & 1U) != 0U) ? __ldg(reinterpret_cast<const float4*>(a_ptr0)) : zero4;
        const float4 rb0 =
            ((ok_mask & 4U) != 0U) ? __ldg(reinterpret_cast<const float4*>(b_ptr0)) : zero4;
        const float4 ra1 =
            ((ok_mask & 2U) != 0U) ? __ldg(reinterpret_cast<const float4*>(a_ptr1)) : zero4;
        const float4 rb1 =
            ((ok_mask & 8U) != 0U) ? __ldg(reinterpret_cast<const float4*>(b_ptr1)) : zero4;
        store_smem_half(s_a[0], s_b[0], row0, k4, ra0, rb0);
        store_smem_half(s_a[0], s_b[0], row1, k4, ra1, rb1);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rm0 = (warp >> 1) * 32 + (lane >> 3) * 4;
    const int rn0 = (warp & 1) * 64 + (lane & 7) * 4;

    float c[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[i][j] = 0.0F;
        }
    }

    int st = 0;
#pragma unroll 1
    for (int kt = kBk; kt < args.k; kt += kBk) {
        const Sz kt_sz = sz(kt);
        const int nxt = st ^ 1;

        const float4 ra0 =
            ((ok_mask & 1U) != 0U) ? __ldg(reinterpret_cast<const float4*>(a_ptr0 + kt_sz)) : zero4;
        const float4 rb0 =
            ((ok_mask & 4U) != 0U) ? __ldg(reinterpret_cast<const float4*>(b_ptr0 + kt_sz)) : zero4;

        float4 a0_cur = *reinterpret_cast<const float4*>(&s_a[st][0][rm0]);
        float4 a1_cur = *reinterpret_cast<const float4*>(&s_a[st][0][rm0 + 16]);
        float4 b0_cur = *reinterpret_cast<const float4*>(&s_b[st][0][rn0]);
        float4 b1_cur = *reinterpret_cast<const float4*>(&s_b[st][0][rn0 + 32]);

        compute_k_slice_db<0, 8, true>(
            s_a[st],
            s_b[st],
            rm0,
            rn0,
            a0_cur,
            a1_cur,
            b0_cur,
            b1_cur,
            c
        );
        store_smem_half(s_a[nxt], s_b[nxt], row0, k4, ra0, rb0);

        const float4 ra1 =
            ((ok_mask & 2U) != 0U) ? __ldg(reinterpret_cast<const float4*>(a_ptr1 + kt_sz)) : zero4;
        const float4 rb1 =
            ((ok_mask & 8U) != 0U) ? __ldg(reinterpret_cast<const float4*>(b_ptr1 + kt_sz)) : zero4;

        compute_k_slice_db<8, 16, false>(
            s_a[st],
            s_b[st],
            rm0,
            rn0,
            a0_cur,
            a1_cur,
            b0_cur,
            b1_cur,
            c
        );
        store_smem_half(s_a[nxt], s_b[nxt], row1, k4, ra1, rb1);

        __syncthreads();
        st = nxt;
    }

    {
        float4 a0_cur = *reinterpret_cast<const float4*>(&s_a[st][0][rm0]);
        float4 a1_cur = *reinterpret_cast<const float4*>(&s_a[st][0][rm0 + 16]);
        float4 b0_cur = *reinterpret_cast<const float4*>(&s_b[st][0][rn0]);
        float4 b1_cur = *reinterpret_cast<const float4*>(&s_b[st][0][rn0 + 32]);
        compute_k_slice_db<0, 8, true>(
            s_a[st],
            s_b[st],
            rm0,
            rn0,
            a0_cur,
            a1_cur,
            b0_cur,
            b1_cur,
            c
        );
        compute_k_slice_db<8, 16, false>(
            s_a[st],
            s_b[st],
            rm0,
            rn0,
            a0_cur,
            a1_cur,
            b0_cur,
            b1_cur,
            c
        );
    }

    // Recompute tile base in epilogue to keep mainloop register count <= 128.
    swizzled_tile_coords(static_cast<int>(blockIdx.x), m_tiles, n_tiles, tm, tn);
    const int m0_cta = tm * kBm;
    const int gn0 = tn * kBn + rn0;
    const int gn1 = gn0 + 32;
    const bool col0_ok = (gn0 < args.n);
    const bool col1_ok = (gn1 < args.n);

    float4 bias0 = zero4;
    float4 bias1 = zero4;
    if constexpr (kHasBias) {
        if (col0_ok) {
            bias0 = __ldg(reinterpret_cast<const float4*>(args.bias + gn0));
        }
        if (col1_ok) {
            bias1 = __ldg(reinterpret_cast<const float4*>(args.bias + gn1));
        }
    }

    const Sz n_sz = sz(args.n);
    auto emit_quad = [&](int row_idx, const float* row_c, int col_off, bool col_ok, float4 bv) {
        if (!col_ok) {
            return;
        }
        float4 v = make_float4(row_c[0], row_c[1], row_c[2], row_c[3]);
        if constexpr (kHasBias) {
            v.x += bv.x;
            v.y += bv.y;
            v.z += bv.z;
            v.w += bv.w;
        }
        const Sz off = sz(row_idx) * n_sz + sz(col_off);
        if constexpr (kWritePre) {
            *reinterpret_cast<float4*>(args.pre_out + off) = v;
        }
        if constexpr (kApplyGelu) {
            v.x = gelu_f_h100(v.x);
            v.y = gelu_f_h100(v.y);
            v.z = gelu_f_h100(v.z);
            v.w = gelu_f_h100(v.w);
        }
        *reinterpret_cast<float4*>(args.c + off) = v;
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = m0_cta + rm0 + i;
        if (r0 < args.m) {
            emit_quad(r0, &c[i][0], gn0, col0_ok, bias0);
            emit_quad(r0, &c[i][4], gn1, col1_ok, bias1);
        }
        const int r1 = m0_cta + rm0 + 16 + i;
        if (r1 < args.m) {
            emit_quad(r1, &c[4 + i][0], gn0, col0_ok, bias0);
            emit_quad(r1, &c[4 + i][4], gn1, col1_ok, bias1);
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
        ((args.k & 15) == 0) && (args.a != nullptr) && (args.b != nullptr) && (args.c != nullptr) &&
        is_al(args.a, 15U) && is_al(args.b, 15U) && is_al(args.bias, 15U) && is_al(args.c, 15U) &&
        is_al(args.pre_out, 15U);
    if (!ok) {
        return false;
    }
    const int m_tiles = (args.m + kBm - 1) / kBm;
    const int n_tiles = (args.n + kBn - 1) / kBn;
    const int grid_ctas = m_tiles * n_tiles;
    // Fall back to cuBLASLt split-K when CTA count severely under-fills Hopper's 114 SMs
    // (e.g. B=64 scorer M=1024 N=512 -> 32 CTAs = 28% SM occupancy).
    if (grid_ctas <= 32) {
        return false;
    }
    const auto grid = static_cast<unsigned int>(grid_ctas);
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
