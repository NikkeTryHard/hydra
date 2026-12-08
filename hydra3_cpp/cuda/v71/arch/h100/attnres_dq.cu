#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"

namespace hydra3::v71::kernels {

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kWidth = 512;
constexpr int kTileM = 16;
constexpr int kTileN = 128;
constexpr int kTileK = 32;
constexpr int kThreads = 128;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kMinBlocks = 8;
#else
constexpr int kMinBlocks = 4;
#endif

[[nodiscard]] constexpr __host__ __device__ Sz uz(int x) noexcept {
    return static_cast<Sz>(x);
}

[[nodiscard]] constexpr __host__ __device__ Sz uz_u(unsigned int x) noexcept {
    return static_cast<Sz>(x);
}

[[nodiscard]] inline __host__ __device__ bool is_aligned(
    const void* p,
    std::uintptr_t mask
) noexcept {
    return (p != nullptr) && ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

// 16x32 BF16 row-major SMEM swizzle (4 chunks of 8 BF16 = 64B = 16 banks/row):
// Since odd rows naturally start at bank 16, XORing c8 with ((r >> 1) & 3) spreads all
// 8 rows of each ldmatrix.m8n8.x4 phase across all 32 banks with zero bank conflicts.
__device__ __forceinline__ int swiz_a(int r, int c8) {
    return c8 ^ ((r >> 1) & 3);
}

// 32x128 BF16 row-major SMEM swizzle (16 chunks of 8 BF16 = 256B/row):
// XORing c8 with (k & 7) is a bijection on [0..15] and maps all 8 rows of each
// ldmatrix.m8n8.x2.trans phase onto distinct 4-bank groups with zero bank conflicts.
__device__ __forceinline__ int swiz_b(int k, int c8) {
    return c8 ^ (k & 7);
}

// Async-copy one [32, 128] BF16 tile of v_src_bf16[r_base..r_base+31, n_tile_col..+127]
// into swizzled SMEM via 16B cp.async.cg.L2::256B.L2::cache_hint(evict_first).
// Hardware zero-fills out-of-range rows (r >= r_end).
__device__ __forceinline__ void load_s_b_async(
    Bf16 (&s_b_stage)[kTileK][kTileN],
    const Bf16* v_src_bf16,
    int r_base,
    int r_end,
    int n_tile_col,
    int tid,
    std::uint64_t ev_pol
) {
    auto* const dst_u4 = reinterpret_cast<uint4*>(s_b_stage);
    const auto* const src_u4 = reinterpret_cast<const uint4*>(v_src_bf16);
    const int n_col_u4 = n_tile_col >> 3;
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int i = tid + iter * kThreads;
        const int k = i >> 4;
        const int c8 = i & 15;
        const int r = r_base + k;
        const bool ok = (r < r_end);
        const Sz g_off = ok ? (uz(r) * 64U + uz(n_col_u4 + c8)) : 0U;
        h100_ptx::cp_async_cg_16_l2_256b<true>(
            dst_u4 + k * 16 + swiz_b(k, c8),
            src_u4 + g_off,
            ok,
            ev_pol
        );
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Load 4 BF16 elements of coeff_bf16[q, r_base + c4*4 .. +3] into a uint2 register.
// Uses a single vectorized 64-bit __ldg when coeff_bf16 is 8B aligned, rows % 4 == 0,
// and rk0 + 3 < r_end (true for all full tiles on training batches); falls back to
// bounds-checked scalar uint16 __ldg with zero-fill on arbitrary odd/tail rows.
__device__ __forceinline__ uint2 load_a_reg(
    const Bf16* coeff_bf16,
    int r_base,
    int r_end,
    Sz rows_sz,
    int ndq,
    int tid,
    bool vec_coeff
) {
    const int q = tid >> 3;
    const int k0 = (tid & 7) * 4;
    uint2 packed = make_uint2(0U, 0U);
    if (q < ndq) {
        const auto* const c_row =
            reinterpret_cast<const std::uint16_t*>(coeff_bf16) + uz(q) * rows_sz;
        const int rk0 = r_base + k0;
        if (vec_coeff && (rk0 + 3 < r_end)) {
            packed = __ldg(reinterpret_cast<const uint2*>(c_row + uz(rk0)));
        } else {
            const std::uint16_t h0 =
                (rk0 + 0 < r_end) ? __ldg(c_row + uz(rk0 + 0)) : std::uint16_t{0U};
            const std::uint16_t h1 =
                (rk0 + 1 < r_end) ? __ldg(c_row + uz(rk0 + 1)) : std::uint16_t{0U};
            const std::uint16_t h2 =
                (rk0 + 2 < r_end) ? __ldg(c_row + uz(rk0 + 2)) : std::uint16_t{0U};
            const std::uint16_t h3 =
                (rk0 + 3 < r_end) ? __ldg(c_row + uz(rk0 + 3)) : std::uint16_t{0U};
            packed.x = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16U);
            packed.y = static_cast<std::uint32_t>(h2) | (static_cast<std::uint32_t>(h3) << 16U);
        }
    }
    return packed;
}

__device__ __forceinline__ void store_a_smem(
    Bf16 (&s_a_stage)[kTileM][kTileK],
    uint2 packed,
    int tid
) {
    const int q = tid >> 3;
    const int c4 = tid & 7;
    const int c8 = c4 >> 1;
    const int sub4 = (c4 & 1) * 4;
    *reinterpret_cast<uint2*>(s_a_stage[q] + swiz_a(q, c8) * 8 + sub4) = packed;
}

// Hopper 8-CTA/SM Tensor-Core BF16->FP32 Tile-Aligned Split-K AttnRes dQ GEMM:
//   dq_out[ndq, 512] += coeff_bf16[ndq, rows] @ v_src_bf16[rows, 512]
// Tile: BM=16 (zero-padded ndq <= 16), BN=128 (4 warps x 32 cols), BK=32 (2 k16 MMA steps).
// 2-stage double-buffered SMEM (18,432 B + 1 KiB reserve = 19.0 KiB -> 8 CTAs/SM <= 164 KiB).
// Tile-aligned BK=32 split-K eliminates all internal partial tiles; next-tile s_a global load
// is issued before the MMA loop to overlap with Tensor Core execution.
__global__ __launch_bounds__(kThreads, kMinBlocks) void v71_attnres_dq_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResDqBf16G4Views v
) {
    alignas(16) __shared__ Bf16 s_a[2][kTileM][kTileK];
    alignas(16) __shared__ Bf16 s_b[2][kTileK][kTileN];

    const int rows = cfg.rows;
    const Sz rows_sz = uz(rows);
    const Sz tot_tiles = uz((rows + kTileK - 1) / kTileK);
    const Sz split_k = uz_u(gridDim.y);
    const Sz tile_beg = (tot_tiles * uz_u(blockIdx.y)) / split_k;
    const Sz tile_end = (tot_tiles * uz_u(blockIdx.y + 1U)) / split_k;
    const int r_beg = static_cast<int>(tile_beg * uz(kTileK));
    const int r_end = min(rows, static_cast<int>(tile_end * uz(kTileK)));
    if (r_beg >= r_end) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ndq = v.num_dq;
    const int n_tile_col = static_cast<int>(blockIdx.x) * kTileN;
    const int n_tiles = static_cast<int>(tile_end - tile_beg);
    const bool vec_coeff = is_aligned(v.coeff_bf16, 7U) && ((rows & 3) == 0);
    const std::uint64_t ev_pol = h100_ptx::make_evict_first_policy();

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0F;
        acc[nt][1] = 0.0F;
        acc[nt][2] = 0.0F;
        acc[nt][3] = 0.0F;
    }

    // Prologue: load first BK=32 tile into stage 0.
    load_s_b_async(s_b[0], v.v_src_bf16, r_beg, r_end, n_tile_col, tid, ev_pol);
    const uint2 a_init = load_a_reg(v.coeff_bf16, r_beg, r_end, rows_sz, ndq, tid, vec_coeff);
    store_a_smem(s_a[0], a_init, tid);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const int a_row = lane & 15;
    const int a_co = lane >> 4;
    const int b_lr = lane & 15;

    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (t + 1 < n_tiles);
        const int r_nxt = r_beg + (t + 1) * kTileK;
        uint2 a_nxt = make_uint2(0U, 0U);
        if (has_nxt) {
            load_s_b_async(s_b[nxt], v.v_src_bf16, r_nxt, r_end, n_tile_col, tid, ev_pol);
            a_nxt = load_a_reg(v.coeff_bf16, r_nxt, r_end, rows_sz, ndq, tid, vec_coeff);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t a0 = 0U;
            std::uint32_t a1 = 0U;
            std::uint32_t a2 = 0U;
            std::uint32_t a3 = 0U;
            const int a_c8 = ks * 2 + a_co;
            hydra3::kernels::detail::ldmatrix_x4(
                a0,
                a1,
                a2,
                a3,
                s_a[cur][a_row] + swiz_a(a_row, a_c8) * 8
            );

            const int b_row = ks * 16 + b_lr;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                std::uint32_t b0 = 0U;
                std::uint32_t b1 = 0U;
                const int b_c8 = warp * 4 + nt;
                hydra3::kernels::detail::ldmatrix_x2_trans(
                    b0,
                    b1,
                    s_b[cur][b_row] + swiz_b(b_row, b_c8) * 8
                );
                hydra3::kernels::detail::mma_m16n8k16_bf16(
                    acc[nt][0],
                    acc[nt][1],
                    acc[nt][2],
                    acc[nt][3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1
                );
            }
        }

        if (has_nxt) {
            store_a_smem(s_a[nxt], a_nxt, tid);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c_off = (lane & 3) * 2;
    const int n_base = n_tile_col + warp * 32;
    const bool dq_al16 = is_aligned(v.dq_out, 15U);
    if (dq_al16) {
        const bool even_lane = ((lane & 1) == 0);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = n_base + nt * 8 + c_off;
            const float a02 = __shfl_xor_sync(0xFFFFFFFFU, acc[nt][0], 1);
            const float a03 = __shfl_xor_sync(0xFFFFFFFFU, acc[nt][1], 1);
            const float a12 = __shfl_xor_sync(0xFFFFFFFFU, acc[nt][2], 1);
            const float a13 = __shfl_xor_sync(0xFFFFFFFFU, acc[nt][3], 1);
            if (even_lane && r0 < ndq &&
                (acc[nt][0] != 0.0F || acc[nt][1] != 0.0F || a02 != 0.0F || a03 != 0.0F)) {
                h100_ptx::red_global_add_v4_f32(
                    v.dq_out + uz(r0) * uz(kWidth) + uz(col),
                    acc[nt][0],
                    acc[nt][1],
                    a02,
                    a03
                );
            }
            if (even_lane && r1 < ndq &&
                (acc[nt][2] != 0.0F || acc[nt][3] != 0.0F || a12 != 0.0F || a13 != 0.0F)) {
                h100_ptx::red_global_add_v4_f32(
                    v.dq_out + uz(r1) * uz(kWidth) + uz(col),
                    acc[nt][2],
                    acc[nt][3],
                    a12,
                    a13
                );
            }
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = n_base + nt * 8 + c_off;
            if (r0 < ndq && (acc[nt][0] != 0.0F || acc[nt][1] != 0.0F)) {
                h100_ptx::red_global_add_v2_f32(
                    v.dq_out + uz(r0) * uz(kWidth) + uz(col),
                    acc[nt][0],
                    acc[nt][1]
                );
            }
            if (r1 < ndq && (acc[nt][2] != 0.0F || acc[nt][3] != 0.0F)) {
                h100_ptx::red_global_add_v2_f32(
                    v.dq_out + uz(r1) * uz(kWidth) + uz(col),
                    acc[nt][2],
                    acc[nt][3]
                );
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attnres_dq_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width == kWidth) && (v.num_dq >= 1) &&
        (v.num_dq <= kTileM) && (v.coeff_bf16 != nullptr) && is_aligned(v.v_src_bf16, 15U) &&
        is_aligned(v.dq_out, 7U);
    if (!ok) {
        return false;
    }
    const int sm = std::max(1, detail::query_cur_bwd_sm_count());
    const int tot_tiles = (cfg.rows + kTileK - 1) / kTileK;
    const int split_k = std::max(1, std::min(tot_tiles, sm));
    const dim3 grid(static_cast<unsigned int>(kWidth / kTileN), static_cast<unsigned int>(split_k));
    v71_attnres_dq_bf16_h100_kernel<<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(
        cfg,
        v
    );
    return true;
}

}  // namespace hydra3::v71::kernels
