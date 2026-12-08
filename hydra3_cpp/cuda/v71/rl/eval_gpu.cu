#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/rl.hpp"

namespace hydra3::v71::kernels {

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using ull = unsigned long long;

constexpr int kEvalThr = 128;

__device__ __forceinline__ unsigned int kind_bit_u32(int kd) noexcept {
    switch (kd) {
        case 0:
            return 8U;
        case 1:
        case 2:
            return 1U;
        case 3:
            return 2U;
        case 4:
        case 5:
        case 6:
            return 4U;
        default:
            return 0U;
    }
}

__device__ __forceinline__ void record_combat_gpu(
    const V71EvalGpuViews& v,
    u32 du,
    int bk,
    ull* combat_u64
) noexcept {
    const int focal = static_cast<int>(v.slot[du]) & 3;
    const int seat = static_cast<int>(v.seat[du]);
    const int lc = static_cast<int>(v.legal_count[du]);
    const u64 off = static_cast<u64>(v.offsets[du]);
    const u64 cr = (off + static_cast<u64>(bk)) * 16ULL;
    const int ck = static_cast<int>(v.desc_i8[cr + 1ULL]);
    const int sr = static_cast<int>(v.desc_i8[cr + 2ULL]);
    const int side_i = (seat == focal) ? 0 : 1;
    ull* const sc = combat_u64 + side_i * kEvalSideCombatSlots;

    if (ck == 9) {
        atomicAdd(sc + 0, 1ULL);
        if (sr >= 0 && sr < 4) {
            const int h_side = (((seat + sr) & 3) == focal) ? 0 : 1;
            atomicAdd(combat_u64 + h_side * kEvalSideCombatSlots + 2, 1ULL);
        }
    } else if (ck == 10) {
        atomicAdd(sc + 1, 1ULL);
    }
    if (lc <= 1) {
        return;
    }

    unsigned int lf = 0U;
    for (int k = 0; k < lc; ++k) {
        const int kd = static_cast<int>(v.desc_i8[(off + static_cast<u64>(k)) * 16ULL + 1ULL]);
        lf |= kind_bit_u32(kd);
    }
    if (ck == 1) {
        atomicAdd(sc + 9, 1ULL);
    } else if (ck == 2) {
        atomicAdd(sc + 10, 1ULL);
    }
    const ull tc = (ck >= 4 && ck <= 6) ? 1ULL : 0ULL;
    if ((lf & 12U) == 12U) {
        atomicAdd(sc + 5, 1ULL);
        if (tc != 0ULL) {
            atomicAdd(sc + 6, tc);
        }
        const int rb = min(static_cast<int>(v.round_id[du]) >> 1, 3);
        atomicAdd(sc + 11 + rb, 1ULL);
        if (tc != 0ULL) {
            atomicAdd(sc + 15 + rb, tc);
        }
        if ((v.step_flags[du] & kStepFlagOppRiichi) != 0U) {
            atomicAdd(sc + 7, 1ULL);
            if (tc != 0ULL) {
                atomicAdd(sc + 8, tc);
            }
        }
    }
    if ((lf & 3U) == 3U) {
        atomicAdd(sc + 3, 1ULL);
        if (ck == 3) {
            atomicAdd(sc + 4, 1ULL);
        }
    }
}

}  // namespace

__global__ void __launch_bounds__(kEvalThr, 4) v71_eval_partition_kernel(
    V71EvalGpuViews v,
    u32 cap_dec
) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 na = min(v.d_dec_cursor[0], cap_dec);
    if (d >= na) {
        return;
    }
    const u32 lc = static_cast<u32>(v.legal_count[d]);
    const u32 sl = static_cast<u32>(v.slot[d]);
    if (lc == 1U) {
        const u64 cr = static_cast<u64>(v.offsets[d]) * 16ULL;
        v.ext_actions[sl] = static_cast<std::int32_t>(static_cast<u8>(v.desc_i8[cr]));
        record_combat_gpu(v, d, 0, v.d_combat_u64);
    } else if (lc > 1U) {
        const bool is_cand = ((sl & 3U) == static_cast<u32>(v.seat[d]));
        if (is_cand) {
            const u32 pos = atomicAdd(v.d_counts + 0, 1U);
            atomicAdd(v.d_counts + 1, lc);
            v.d_cand_rows[pos] = d;
        } else {
            const u32 pos = atomicAdd(v.d_counts + 2, 1U);
            atomicAdd(v.d_counts + 3, lc);
            v.d_ref_rows[pos] = d;
        }
    }
}

__global__ void __launch_bounds__(kEvalThr, 4) v71_eval_argmax_combat_kernel(
    V71EvalGpuViews v,
    const u32* __restrict__ rows,
    const u32* __restrict__ sub_off,
    const u8* __restrict__ sub_lc,
    const float* __restrict__ logits,
    int ns
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= ns) {
        return;
    }
    const u32 du = rows[i];
    const u32 base = sub_off[i];
    const int lc = static_cast<int>(sub_lc[i]);
    int bk = 0;
    float bv = -INFINITY;
    for (int k = 0; k < lc; ++k) {
        const float z = logits[base + static_cast<u32>(k)];
        if (isfinite(z) && z > bv) {
            bv = z;
            bk = k;
        }
    }
    const u64 cr = (static_cast<u64>(v.offsets[du]) + static_cast<u64>(bk)) * 16ULL;
    v.ext_actions[v.slot[du]] = static_cast<std::int32_t>(static_cast<u8>(v.desc_i8[cr]));
    record_combat_gpu(v, du, bk, v.d_combat_u64);
}

void launch_v71_eval_partition(const V71EvalGpuViews& v, int cap_dec, cudaStream_t stream) {
    if (cap_dec <= 0) {
        return;
    }
    const auto grid = static_cast<unsigned int>((cap_dec + kEvalThr - 1) / kEvalThr);
    v71_eval_partition_kernel<<<grid, kEvalThr, 0U, stream>>>(v, static_cast<u32>(cap_dec));
    cuda_check(cudaGetLastError(), "v71_eval_partition_kernel");
}

void launch_v71_eval_argmax_combat(
    const V71EvalGpuViews& v,
    const u32* rows,
    const u32* sub_off,
    const u8* sub_lc,
    const float* logits,
    int ns,
    cudaStream_t stream
) {
    if (ns <= 0) {
        return;
    }
    const auto grid = static_cast<unsigned int>((ns + kEvalThr - 1) / kEvalThr);
    v71_eval_argmax_combat_kernel<<<grid, kEvalThr, 0U, stream>>>(
        v,
        rows,
        sub_off,
        sub_lc,
        logits,
        ns
    );
    cuda_check(cudaGetLastError(), "v71_eval_argmax_combat_kernel");
}

}  // namespace hydra3::v71::kernels
