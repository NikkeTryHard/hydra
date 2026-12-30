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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/wall.hpp"
#include "v72_distill_detail.cuh"
#include "v72_distill_trainer_detail.cuh"
#include "v72_rl_common.cuh"

namespace hydra3::v72 {

// 1 warp per game: scans [B, 125, 16] dense i8 descriptors (illegal rows have row[0] == -1),
// reserves contiguous slice via atomicAdd(d_tc2[0], lc), tracks max_evlen in d_tc2[1].
__global__ void __launch_bounds__(128, 6) v72_compact_dense_desc_kernel(
    const std::int8_t* dense_desc,  // [B, 125, 16]
    const std::int32_t* event_lens,  // optional [B]
    std::int8_t* compact_desc,  // [cap_cands, 16]
    U32* offsets_out,  // [B]
    std::uint8_t* lc_out,  // [B]
    U32* d_tc2,  // [2] {total_cands, max_evlen}
    int games,
    U32 cap_cands
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= games) {
        return;
    }

    const auto* src_u4 = reinterpret_cast<const uint4*>(
        dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxActV71) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;

    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int a = p * 32 + lane;
        const bool ok =
            (a < kMaxActV71) && (dense_desc[(static_cast<Sz>(g) * kMaxActV71 + a) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];

    U32 base = 0U;
    if (lane == 0) {
        if (event_lens != nullptr) {
            const int ev = event_lens[g];
            if (ev > 0) {
                atomicMax(d_tc2 + 1, static_cast<U32>(ev));
            }
        }
        base = (lc > 0U) ? atomicAdd(d_tc2, lc) : 0U;
        if (base + lc > cap_cands) {
            lc_out[g] = 0U;
            offsets_out[g] = 0U;
        } else {
            offsets_out[g] = base;
            lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > cap_cands) {
        return;
    }

    auto* dst_u4 = reinterpret_cast<uint4*>(compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int a = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[a];
        }
        prefix += c[p];
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_u16_to_f32_kernel(const std::uint16_t* src_u16, float* dst_f32, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 u = *reinterpret_cast<const uint4*>(src_u16 + idx);
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<U32*>(&b0) = u.x;
        *reinterpret_cast<U32*>(&b1) = u.y;
        *reinterpret_cast<U32*>(&b2) = u.z;
        *reinterpret_cast<U32*>(&b3) = u.w;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        *reinterpret_cast<float4*>(dst_f32 + idx) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst_f32 + idx + 4U) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (Sz i = idx; i < numel; ++i) {
            Bf16 h;
            *reinterpret_cast<std::uint16_t*>(&h) = src_u16[i];
            dst_f32[i] = __bfloat162float(h);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_unpack_b2_wait_danger_kernel(
    const U64* b2_wait_u64,  // [B, 3]
    const U64* b2_danger_u64,  // [B, 3]
    float* b2_wait_out,  // [B, 3, 34]
    float* b2_danger_out,  // [B, 3, 34]
    int games
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(games) * 102U;
    if (idx >= total) {
        return;
    }
    const Sz go = idx / 34U;
    const unsigned int f = static_cast<unsigned int>(idx - go * 34U);
    b2_wait_out[idx] = (((b2_wait_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
    b2_danger_out[idx] = (((b2_danger_u64[go] >> f) & 1ULL) != 0ULL) ? 1.0F : 0.0F;
}

// Extracts soft 4-class placement distribution from v7.1 teacher's trained value_4c head.
// Seat 0 receives softmax(value_4c); seats 1..3 are zeroed (ignored by soft rank4 CE).
// Note: v7.1 public actors never train critic.out_hl (`run_value_hl=false`), so HL-Gauss
// is intentionally NOT distilled from v7.1 teachers.
__global__ void __launch_bounds__(256, 4) v72_teacher_v71_soft_rank4_kernel(
    const float* teacher_val4c,  // [B, 4]
    float* rank4_soft_out,  // [B, 4, 4]
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const float* v4 = teacher_val4c + static_cast<Sz>(g) * 4U;
    float mx = v4[0];
#pragma unroll
    for (int r = 1; r < 4; ++r) {
        mx = fmaxf(mx, v4[r]);
    }
    float e[4];
    float sm = 0.0F;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        e[r] = expf(v4[r] - mx);
        sm += e[r];
    }
    const float inv_s = 1.0F / fmaxf(sm, 1.0e-12F);
    float* dst = rank4_soft_out + static_cast<Sz>(g) * 16U;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        dst[r] = e[r] * inv_s;
    }
#pragma unroll
    for (int i = 4; i < 16; ++i) {
        dst[i] = 0.0F;
    }
}

// Extracts full 4-seat soft placement probs & expected kyoku point delta from a v7.2 teacher
// (`[B, 4, 4]`, `[B, 21]` on symmetric [-24000, +24000] pts).
__global__ void __launch_bounds__(256, 4) v72_teacher_v72_soft_targets_kernel(
    const float* teacher_rank4,  // [B, 4, 4]
    const float* teacher_valhl,  // [B, 21]
    float* rank4_soft_out,  // [B, 4, 4]
    float* hlgauss_out,  // [B]
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    for (int s = 0; s < 4; ++s) {
        const float* v4 = teacher_rank4 + (static_cast<Sz>(g) * 4U + static_cast<Sz>(s)) * 4U;
        float mx = v4[0];
#pragma unroll
        for (int r = 1; r < 4; ++r) {
            mx = fmaxf(mx, v4[r]);
        }
        float e[4];
        float sm = 0.0F;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            e[r] = expf(v4[r] - mx);
            sm += e[r];
        }
        const float inv_s = 1.0F / fmaxf(sm, 1.0e-12F);
        float* dst = rank4_soft_out + (static_cast<Sz>(g) * 4U + static_cast<Sz>(s)) * 4U;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            dst[r] = e[r] * inv_s;
        }
    }
    const float* vh = teacher_valhl + static_cast<Sz>(g) * 21U;
    float mx = vh[0];
    for (int k = 1; k < 21; ++k) {
        mx = fmaxf(mx, vh[k]);
    }
    float sm = 0.0F;
    float ev = 0.0F;
    constexpr float kBinW = (kV72HlGaussMax - kV72HlGaussMin) / 21.0F;
    for (int k = 0; k < 21; ++k) {
        const float e = expf(vh[k] - mx);
        sm += e;
        const float center = kV72HlGaussMin + (static_cast<float>(k) + 0.5F) * kBinW;
        ev += e * center;
    }
    hlgauss_out[g] = ev / fmaxf(sm, 1.0e-12F);
}

// Samples legal action via Philox Gumbel-max at temperature `tau` from teacher logits -> fused-Riichi id.
__global__ void __launch_bounds__(256, 4) v72_sample_teacher_action_kernel(DistillSampleArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const int lc = static_cast<int>(a.lc_arr[g]);
    if (lc <= 0) {
        a.actions_out[g] = 0;
        return;
    }
    const U32 off = a.offsets[g];
    int best_k = 0;
    float best_score = -1.0e30F;
    for (int k = 0; k < lc; ++k) {
        float sc = a.logits[off + static_cast<U32>(k)];
        if (a.inv_tau > 0.0F) {
            sc = sc * a.inv_tau +
                philox_gumbel(
                     static_cast<U32>(k),
                     static_cast<U32>(g),
                     a.rng_step,
                     a.rng_stream_id,
                     a.rng_seed
                );
        }
        if (sc > best_score) {
            best_score = sc;
            best_k = k;
        }
    }
    const Sz row_off = (static_cast<Sz>(off) + static_cast<Sz>(best_k)) * 16U;
    a.actions_out[g] =
        static_cast<std::int32_t>(static_cast<std::uint8_t>(a.compact_desc[row_off]));
}

}  // namespace hydra3::v72
