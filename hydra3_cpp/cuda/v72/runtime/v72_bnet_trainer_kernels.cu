#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_bnet.hpp"
#include "hydra3/v72/v72_bnet_trainer.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"
#include "v72_bnet_trainer_detail.cuh"

namespace hydra3::v72 {
namespace {

__device__ __forceinline__ U64 bnet_tr_sm64(U64 x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

}  // namespace

__global__ void __launch_bounds__(128, 6) v72_bnet_tr_compact_desc_kernel(BNetCompactArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games) {
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok = (act < kMaxActV71) &&
            (a.dense_desc[(static_cast<Sz>(g) * kMaxActV71 + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        base = (lc > 0U) ? atomicAdd(&a.d_tc_and_maxev[0], lc) : 0U;
        if (a.ev_lens != nullptr) {
            const int ev = a.ev_lens[g];
            if (ev > 0) {
                atomicMax(&a.d_tc_and_maxev[1], static_cast<U32>(ev));
            }
        }
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
        prefix += c[p];
    }
}

__global__ void __launch_bounds__(256, 4) v72_bnet_tr_ood_sample_kernel(BNetOodSampleArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int n = static_cast<int>(a.lc[g]);
    if (n <= 0) {
        a.actions_out[g] = 0;
        return;
    }
    const U32 off = a.offsets[g];
    const float* lg = a.logits + off;
    U64 st = bnet_tr_sm64(a.rng_seed ^ (static_cast<U64>(g) * 0x9E3779B97F4A7C15ULL));
    const float u_ood = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F);
    int chosen = 0;
    if (u_ood < a.ood_eps) {
        st = bnet_tr_sm64(st);
        chosen = static_cast<int>(st % static_cast<U64>(n));
    } else if (a.inv_temp <= 0.0F) {
        float best = lg[0];
        for (int i = 1; i < n; ++i) {
            if (lg[i] > best) {
                best = lg[i];
                chosen = i;
            }
        }
    } else {
        float mx = lg[0] * a.inv_temp;
        for (int i = 1; i < n; ++i) {
            mx = fmaxf(mx, lg[i] * a.inv_temp);
        }
        float sum = 0.0F;
        for (int i = 0; i < n; ++i) {
            sum += __expf(lg[i] * a.inv_temp - mx);
        }
        st = bnet_tr_sm64(st);
        float u = static_cast<float>(st >> 40U) * (1.0F / 16777216.0F) * sum;
        float acc = 0.0F;
        chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            acc += __expf(lg[i] * a.inv_temp - mx);
            if (u <= acc) {
                chosen = i;
                break;
            }
        }
    }
    a.actions_out[g] = static_cast<std::int32_t>(
        a.desc_i8[(static_cast<Sz>(off) + static_cast<Sz>(chosen)) * 16U]
    );
}

__global__ void __launch_bounds__(32, 1) v72_bnet_tr_accum_nf_kernel(
    const U32* d_nf_flag,
    U32* d_nf_accum
) {
    if (threadIdx.x == 0U && blockIdx.x == 0U && d_nf_flag[0] != 0U) {
        d_nf_accum[0] += 1U;
    }
}

}  // namespace hydra3::v72
