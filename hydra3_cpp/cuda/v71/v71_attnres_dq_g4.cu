#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {
namespace {

constexpr int kFastWidth = 512;
constexpr int kFastThreads = 256;
constexpr int kFastTileR = 32;
constexpr int kMaxFastQ = 17;
constexpr int kMinRowsPerCta = 16;
constexpr int kGenThreads = 256;
constexpr int kGenTileR = 256;

[[nodiscard]] constexpr __host__ __device__ std::size_t uz(int x) noexcept {
    return static_cast<std::size_t>(x);
}

[[nodiscard]] constexpr __host__ __device__ std::size_t uz_u(unsigned int x) noexcept {
    return static_cast<std::size_t>(x);
}

__device__ __forceinline__ float2 unpack_bf16x2(unsigned int raw) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

// Vectorized zero-splitK BF16 AttnRes dQ reduction (width == 512, num_dq <= 17).
// Each thread owns 2 adjacent columns (256 threads * 2 = 512 cols, 100% coalesced 128B/warp),
// accumulates exact FP32 sums in registers across an even contiguous row partition, and performs
// a single atomicAdd epilogue per output element (zero workspace memset, zero splitKreduce).
// Uses streaming evict-first (.cs) loads for v_src so warm L2 hits stay fast without evicting
// L2-pinned dy_bank slices used by subsequent pull_postnorm_bwd stages.
template <int kMaxQ, int kMinBlocks>
__global__ __launch_bounds__(kFastThreads, kMinBlocks) void v71_attnres_dq_bf16_g4_fast_kernel(
    SublayerAttnResConfig cfg,
    AttnResDqBf16G4Views v
) {
    __shared__ float s_c[kMaxQ][kFastTileR];

    const int tid = static_cast<int>(threadIdx.x);
    const int rows = cfg.rows;
    const int num_dq = v.num_dq;
    const std::size_t rows_sz = uz(rows);
    const int r_beg = static_cast<int>((rows_sz * uz_u(blockIdx.x)) / uz_u(gridDim.x));
    const int r_end = static_cast<int>((rows_sz * uz_u(blockIdx.x + 1U)) / uz_u(gridDim.x));
    if (r_beg >= r_end) {
        return;
    }

    float acc0[kMaxQ];
    float acc1[kMaxQ];
#pragma unroll
    for (int q = 0; q < kMaxQ; ++q) {
        acc0[q] = 0.0F;
        acc1[q] = 0.0F;
    }

    const auto* v_u32 = reinterpret_cast<const unsigned int*>(v.v_src_bf16);
    for (int r_base = r_beg; r_base < r_end; r_base += kFastTileR) {
        const int tile_len = min(kFastTileR, r_end - r_base);
        for (int idx = tid; idx < kMaxQ * kFastTileR; idx += kFastThreads) {
            const int q = idx / kFastTileR;
            const int dr = idx & (kFastTileR - 1);
            const bool ok = (q < num_dq) && (dr < tile_len);
            s_c[q][dr] = ok
                ? __bfloat162float(__ldg(v.coeff_bf16 + uz(q) * rows_sz + uz(r_base + dr)))
                : 0.0F;
        }
        __syncthreads();

        const unsigned int* v_tile = v_u32 + uz(r_base) * 256U + uz(tid);
        unsigned int raw_cur = __ldcs(v_tile);
#pragma unroll 1
        for (int dr = 0; dr < tile_len; ++dr) {
            const unsigned int raw_nxt =
                (dr + 1 < tile_len) ? __ldcs(v_tile + uz(dr + 1) * 256U) : raw_cur;
            const float2 vf = unpack_bf16x2(raw_cur);
#pragma unroll
            for (int q = 0; q < kMaxQ; ++q) {
                const float c = s_c[q][dr];
                acc0[q] = fmaf(c, vf.x, acc0[q]);
                acc1[q] = fmaf(c, vf.y, acc1[q]);
            }
            raw_cur = raw_nxt;
        }
        if (r_base + kFastTileR < r_end) {
            __syncthreads();
        }
    }

    const int c0 = tid * 2;
#pragma unroll
    for (int q = 0; q < kMaxQ; ++q) {
        if (q < num_dq) {
            float* dst = v.dq_out + uz(q) * uz(kFastWidth) + uz(c0);
            if (acc0[q] != 0.0F) {
                atomicAdd(dst, acc0[q]);
            }
            if (acc1[q] != 0.0F) {
                atomicAdd(dst + 1, acc1[q]);
            }
        }
    }
}

// Generic zero-spill fallback for arbitrary (rows, width, num_dq) or unaligned pointers.
__global__ __launch_bounds__(kGenThreads, 4) void v71_attnres_dq_bf16_g4_generic_kernel(
    SublayerAttnResConfig cfg,
    AttnResDqBf16G4Views v
) {
    __shared__ float s_coeff[kGenTileR];

    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x) * kGenThreads + tid;
    const int rows = cfg.rows;
    const int width = cfg.width;
    const int num_dq = v.num_dq;
    const std::size_t rows_sz = uz(rows);
    const std::size_t width_sz = uz(width);
    const int r_beg = static_cast<int>((rows_sz * uz_u(blockIdx.z)) / uz_u(gridDim.z));
    const int r_end = static_cast<int>((rows_sz * uz_u(blockIdx.z + 1U)) / uz_u(gridDim.z));
    if (r_beg >= r_end) {
        return;
    }

    for (int q = static_cast<int>(blockIdx.y); q < num_dq; q += static_cast<int>(gridDim.y)) {
        float acc = 0.0F;
        const __nv_bfloat16* c_row = v.coeff_bf16 + uz(q) * rows_sz;
        for (int r_base = r_beg; r_base < r_end; r_base += kGenTileR) {
            const int tile_len = min(kGenTileR, r_end - r_base);
            if (tid < tile_len) {
                s_coeff[tid] = __bfloat162float(__ldg(c_row + uz(r_base + tid)));
            }
            __syncthreads();

            if (col < width) {
                for (int dr = 0; dr < tile_len; ++dr) {
                    const float vv =
                        __bfloat162float(v.v_src_bf16[uz(r_base + dr) * width_sz + uz(col)]);
                    acc = fmaf(s_coeff[dr], vv, acc);
                }
            }
            __syncthreads();
        }
        if (col < width && acc != 0.0F) {
            atomicAdd(v.dq_out + uz(q) * width_sz + uz(col), acc);
        }
    }
}

}  // namespace

void launch_v71_attnres_dq_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || v.num_dq <= 0) {
        return;
    }
    if (v.coeff_bf16 == nullptr || v.v_src_bf16 == nullptr || v.dq_out == nullptr) {
        throw std::invalid_argument("v71_attnres_dq_bf16_g4 invalid args");
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_attnres_dq_bf16_h100(cfg, v, s)) {
        return;
    }

    const bool use_fast = (cfg.width == kFastWidth) && (v.num_dq <= kMaxFastQ) &&
        ((reinterpret_cast<std::uintptr_t>(v.v_src_bf16) & 3U) == 0U);
    if (use_fast) {
        const int sm = std::max(1, detail::query_cur_sm_count());
        const int blocks =
            std::max(1, std::min((cfg.rows + kMinRowsPerCta - 1) / kMinRowsPerCta, sm * 4));
        const unsigned int grid = static_cast<unsigned int>(blocks);
        if (v.num_dq <= 4) {
            v71_attnres_dq_bf16_g4_fast_kernel<4, 6><<<grid, kFastThreads, 0U, s>>>(cfg, v);
        } else if (v.num_dq <= 8) {
            v71_attnres_dq_bf16_g4_fast_kernel<8, 5><<<grid, kFastThreads, 0U, s>>>(cfg, v);
        } else if (v.num_dq <= 12) {
            v71_attnres_dq_bf16_g4_fast_kernel<12, 4><<<grid, kFastThreads, 0U, s>>>(cfg, v);
        } else {
            v71_attnres_dq_bf16_g4_fast_kernel<17, 4><<<grid, kFastThreads, 0U, s>>>(cfg, v);
        }
        return;
    }

    const unsigned int col_blocks =
        static_cast<unsigned int>((cfg.width + kGenThreads - 1) / kGenThreads);
    const unsigned int q_blocks = static_cast<unsigned int>(std::min(v.num_dq, 65535));
    const unsigned int row_blocks =
        static_cast<unsigned int>(std::max(1, std::min((cfg.rows + 127) / 128, 32)));
    const dim3 grid(col_blocks, q_blocks, row_blocks);
    v71_attnres_dq_bf16_g4_generic_kernel<<<grid, kGenThreads, 0U, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
